"""Prepare the mixed-precision text checkpoint for serving."""

from __future__ import annotations

import json
import os
from contextlib import ExitStack
from pathlib import Path

INDEX = "model.safetensors.index.json"
MXFP8_BLOCK = 32


def _mxfp8_values(weight, scale):
    """transformers' `Fp8Dequantize._dequantize_one` for E8M0 scales, in FP32: each E4M3 value times
    2^(byte - 127) of its block of 32 inputs."""
    import torch

    factors = (scale.to(torch.float32) - 127.0).exp2()
    return (
        weight.to(torch.float32).unflatten(-1, (-1, MXFP8_BLOCK)) * factors.unsqueeze(-1)
    ).flatten(-2)


class _Tensors:
    """A sharded safetensors checkpoint's tensors by key, each shard opened once per device."""

    def __init__(self, checkpoint: Path, index: dict):
        self.checkpoint, self.index, self.handles, self.stack = checkpoint, index, {}, ExitStack()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stack.close()

    def get(self, key: str, device: str = "cpu"):
        from safetensors import safe_open

        shard = self.index[key]
        if (shard, device) not in self.handles:
            self.handles[shard, device] = self.stack.enter_context(
                safe_open(str(self.checkpoint / shard), framework="pt", device=device)
            )
        return self.handles[shard, device].get_tensor(key)


def nvfp4_only(quantization: dict) -> dict:
    """A ModelOpt MIXED_PRECISION config with only its NVFP4 layers: SGLang resolves every other
    linear to no quantization (`ModelOptMixedPrecisionConfig.get_quant_method`)."""
    layers = quantization["quantized_layers"]
    return {
        **quantization,
        "quantized_layers": {
            name: info for name, info in layers.items() if info.get("quant_algo") == "NVFP4"
        },
    }


def derive_serving_checkpoint(source: Path, target: Path, *, torch) -> dict:
    """Write NVIDIA's MiniMax-M3 checkpoint at `source` to `target` (a new directory) with every MXFP8 tensor in BF16."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    source, target = Path(source), Path(target)
    index = json.loads((source / INDEX).read_text())
    weight_map = index["weight_map"]
    scales = {key for key in weight_map if key.endswith(".weight_scale_inv")}
    rewritten = sorted({weight_map[key] for key in scales})
    target.mkdir(parents=True)
    converted = 0
    with _Tensors(source, weight_map) as tensors:
        for shard in rewritten:
            out = {}
            with safe_open(str(source / shard), framework="pt") as handle:
                metadata = handle.metadata()
                for key in handle.keys():  # noqa: SIM118 (safetensors handle)
                    if key in scales:
                        continue
                    tensor = handle.get_tensor(key)
                    if f"{key}_scale_inv" in weight_map:
                        exact = _mxfp8_values(tensor, tensors.get(f"{key}_scale_inv"))
                        tensor = exact.to(torch.bfloat16)
                        if not torch.equal(tensor.to(torch.float32), exact):
                            raise ValueError(f"{key}: its MXFP8 values are not exact in BF16")
                        converted += 1
                    out[key] = tensor
            save_file(out, str(target / shard), metadata=metadata)
    special = {INDEX, "config.json", "hf_quant_config.json", "preprocessor_config.json", *rewritten}
    linked = sorted(
        path.name for path in source.iterdir() if path.name not in special and path.suffix != ".py"
    )
    for name in linked:
        os.symlink((source / name).resolve(), target / name)
    index["weight_map"] = {key: shard for key, shard in weight_map.items() if key not in scales}
    (target / INDEX).write_text(json.dumps(index, indent=2) + "\n")
    config = json.loads((source / "config.json").read_text())
    if "quantization_config" in config:
        config["quantization_config"] = nvfp4_only(config["quantization_config"])
    config.pop("auto_map", None)
    config["language_model_only"] = True
    (target / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    if (source / "hf_quant_config.json").exists():
        quant = json.loads((source / "hf_quant_config.json").read_text())
        quant["quantization"] = nvfp4_only(quant["quantization"])
        (target / "hf_quant_config.json").write_text(json.dumps(quant, indent=2) + "\n")
    return {"converted": converted, "rewritten": rewritten, "linked": linked}
