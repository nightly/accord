"""GPT-OSS experts kept in MXFP4 and dequantized one layer at a time."""

from __future__ import annotations

from pathlib import Path

_compiled = {}


def _unpack(blocks, scales, lut):
    """transformers' `convert_moe_packed_tensors` arithmetic: per byte the low then the high nibble
    looked up in the FP4 table, times 2 ** (scale - 127) per 32 values, then rows and columns
    swapped. Every step is exact."""
    import torch

    nibbles = torch.stack((blocks & 0x0F, blocks >> 4), dim=-1).to(torch.int64)
    values = torch.ldexp(lut[nibbles].flatten(-2), (scales.to(torch.int32) - 127).unsqueeze(-1))
    return values.reshape(blocks.shape[0], blocks.shape[1], -1).transpose(1, 2).contiguous()


def dequantize(blocks, scales):
    """MXFP4 experts to BF16, bitwise as transformers converts them, in the dequantized layout."""
    import torch
    from transformers.integrations.mxfp4 import FP4_VALUES

    lut = torch.tensor(FP4_VALUES, dtype=torch.bfloat16, device=blocks.device)
    if blocks.device.type != "cuda":
        return _unpack(blocks, scales, lut)
    if "unpack" not in _compiled:
        _compiled["unpack"] = torch.compile(_unpack, dynamic=False)
    return _compiled["unpack"](blocks, scales, lut)


def _packed_class(experts_class):
    class PackedExperts(experts_class):
        """`experts_class` with its two projections stored as MXFP4 blocks and scales."""

        def forward(self, *args, **kwargs):
            state = self.__dict__
            state["gate_up_proj"] = dequantize(self.gate_up_proj_blocks, self.gate_up_proj_scales)
            state["down_proj"] = dequantize(self.down_proj_blocks, self.down_proj_scales)
            try:
                return super().forward(*args, **kwargs)
            finally:
                del state["gate_up_proj"], state["down_proj"]

    PackedExperts.__name__ = f"Packed{experts_class.__name__}"
    return PackedExperts


def pack_gpt_oss_experts(model, packed) -> int:
    """Store every GPT-OSS experts module's projections as MXFP4."""
    count = 0
    classes = {}
    for name, module in model.named_modules():
        if type(module).__name__ != "GptOssExperts":
            continue
        for projection in ("gate_up_proj", "down_proj"):
            for part in ("blocks", "scales"):
                tensor = packed[f"{name}.{projection}_{part}"]
                device = module.gate_up_proj_bias.device
                module.register_buffer(f"{projection}_{part}", tensor.to(device), persistent=False)
            del module._parameters[projection]
        cls = classes.setdefault(type(module), _packed_class(type(module)))
        module.__class__ = cls
        count += 1
    return count


def read_packed_experts(checkpoint: Path, names) -> dict:
    """The MXFP4 expert tensors of a GPT-OSS checkpoint, by the model's module paths in `names`."""
    import json

    from safetensors import safe_open

    index = json.loads((Path(checkpoint) / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    wanted = {}
    for name in names:  # a module path such as model.layers.3.mlp.experts
        for projection in ("gate_up_proj", "down_proj"):
            for part in ("blocks", "scales"):
                key = f"{name}.{projection}_{part}"
                wanted.setdefault(index[key], []).append(key)
    tensors = {}
    for shard, keys in wanted.items():
        with safe_open(str(Path(checkpoint) / shard), framework="pt") as handle:
            for key in keys:
                tensors[key] = handle.get_tensor(key)
    return tensors


def load_packed_gpt_oss(checkpoint: Path, *, torch, device, dtype, attn_implementation=None):
    """A GPT-OSS model from its MXFP4 checkpoint with packed experts."""
    import json

    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    checkpoint = Path(checkpoint)
    config = AutoConfig.from_pretrained(checkpoint)
    if hasattr(config, "quantization_config"):  # the experts are handled here, not by a quantizer
        delattr(config, "quantization_config")
    options = (
        {"dtype": dtype}
        if attn_implementation is None
        else {"dtype": dtype, "attn_implementation": attn_implementation}
    )
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, **options)
    experts = [
        name for name, module in model.named_modules() if type(module).__name__ == "GptOssExperts"
    ]
    projections = {
        f"{name}.{projection}" for name in experts for projection in ("gate_up_proj", "down_proj")
    }
    packed_keys = {
        f"{projection}_{part}" for projection in projections for part in ("blocks", "scales")
    }
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    state, packed = {}, {}
    for shard in sorted(set(index.values())):
        with safe_open(str(checkpoint / shard), framework="pt", device=str(device)) as handle:
            for key in handle.keys():  # noqa: SIM118 (safetensors handle)
                (packed if key in packed_keys else state)[key] = handle.get_tensor(key)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if unexpected or set(missing) != projections or set(packed) != packed_keys:
        raise ValueError(
            f"unexpected GPT-OSS checkpoint layout: missing {sorted(set(missing) - projections)}, "
            f"unexpected {sorted(unexpected)}"
        )
    pack_gpt_oss_experts(model, packed)
    for name, module in list(model.named_modules()):
        if name.endswith("rotary_emb"):
            parent, _, child = name.rpartition(".")
            setattr(model.get_submodule(parent), child, type(module)(config=config, device=device))
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise ValueError("a GPT-OSS tensor was not loaded")
    return model
