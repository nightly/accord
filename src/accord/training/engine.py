"""Sampling with a local SGLang server and replaying each token’s expert choices."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import httpx

LAYER = re.compile(r"\.layers\.(\d+)\.")


def values_from_keys(text_config) -> tuple[int, ...]:
    """The layers whose attention values are `k_proj`'s output: Gemma 4's non-sliding layers with
    `attention_k_eq_v` (transformers' `use_alternative_attention`)."""
    if not getattr(text_config, "attention_k_eq_v", False):
        return ()
    return tuple(i for i, kind in enumerate(text_config.layer_types) if kind != "sliding_attention")


class Engine:
    """One LoRA update per group. The server and trainer share a local directory."""

    def __init__(self, url, directory, text_config, eos, seed):
        self.client = httpx.Client(base_url=url, timeout=1800)
        self.directory = Path(directory).resolve()
        self.shared = set(values_from_keys(text_config))
        self.routes = (
            text_config.num_hidden_layers,
            getattr(text_config, "num_experts_per_tok", None) or text_config.top_k_experts,
        )
        self.eos, self.seed, self.name = eos, seed, None

    def post(self, path, body):
        reply = self.client.post(path, json=body).raise_for_status().json()
        if reply.get("success") is False:
            raise RuntimeError(reply.get("message", path))
        return reply

    def sync(self, model, step):
        from peft import get_peft_model_state_dict
        from safetensors.torch import save_file

        if self.name:
            self.post("/unload_lora_adapter", {"lora_name": self.name})
            shutil.rmtree(self.directory / self.name)
        self.step = step
        self.name = f"policy-{step}"
        path = self.directory / self.name
        path.mkdir(parents=True, exist_ok=True)
        tensors = {
            k: v.detach().float().cpu().contiguous()
            for k, v in get_peft_model_state_dict(model).items()
        }
        for key, value in list(tensors.items()):
            layer = LAYER.search(key)
            if ".self_attn.k_proj." in key and layer and int(layer[1]) in self.shared:
                # On full-attention Gemma layers K and V share their projection.
                tensors[key.replace(".k_proj.", ".v_proj.")] = value.clone()
        save_file(tensors, path / "adapter_model.safetensors", metadata={"format": "pt"})
        config = model.peft_config["default"].to_dict()
        config["target_modules"] = sorted({k.split(".lora_")[0].split(".")[-1] for k in tensors})
        (path / "adapter_config.json").write_text(json.dumps(config, default=str))
        self.post("/load_lora_adapter", {"lora_name": self.name, "lora_path": str(path)})

    def request(self, tokens, budget, start, number):
        params = {
            "temperature": 0.7,
            "top_p": 0.95,
            "top_k": -1,
            "max_new_tokens": budget,
            "stop_token_ids": self.eos,
            "sampling_seed": (self.seed * 1_000_003 + self.step * 10_007 + number) % 2**31,
        }
        response = self.post(
            "/generate",
            {
                "input_ids": tokens,
                "sampling_params": params,
                "return_logprob": True,
                "return_routed_experts": True,
                "routed_experts_start_len": start,
                "lora_path": self.name,
            },
        )
        info = response["meta_info"]
        entries = info["output_token_logprobs"]
        segment = [int(token) for _, token, _ in entries]
        logps = [float(lp) for lp, _, _ in entries]
        matched = (info.get("finish_reason") or {}).get("matched")
        if isinstance(matched, int) and matched in self.eos and segment[-1:] != [matched]:
            segment.append(matched)
            logps.append(0.0)
        routes = self._routes(response, start)
        if len(routes) != len(tokens) + len(segment) - 1 - start:
            raise RuntimeError("Returned routes do not align with the generated tokens")
        return segment, logps, routes

    def _routes(self, response, start):
        """The response's routes, (positions, layers, experts per token) as unsigned bytes."""
        import base64

        import numpy as np

        encoded = response["meta_info"].get("routed_experts")
        if encoded is None:
            raise RuntimeError(
                "routing replay: the server returned no routes; start it with "
                "--enable-return-routed-experts"
            )
        routes = np.frombuffer(base64.b64decode(encoded), dtype=np.int32).reshape(-1, *self.routes)
        if routes.size and (routes.min() < 0 or routes.max() > 255):
            raise RuntimeError("routing replay: expert ids outside 0-255")
        return routes.astype(np.uint8)
