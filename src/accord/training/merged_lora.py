"""Decode with LoRA folded into the base weights."""

from __future__ import annotations

from contextlib import contextmanager


def _mergeable(module):
    """The single vanilla adapter of a LoRA linear over a plain floating-point weight."""
    (adapter,) = module.active_adapters
    if module.disable_adapters or module.merged:
        raise ValueError("decode_merged_lora needs active, unmerged adapters")
    if (
        adapter in module.lora_variant
        or module.fan_in_fan_out
        or module.lora_B[adapter].bias is not None
    ):
        raise ValueError(
            "decode_merged_lora merges plain LoRA only (no DoRA, fan-in-fan-out or LoRA bias)"
        )
    if not module.base_layer.weight.is_floating_point():
        raise ValueError("decode_merged_lora needs an unquantized base weight")
    dropout = module.lora_dropout[adapter]
    if dropout.training and getattr(dropout, "p", 0.0) > 0:
        raise ValueError("decode_merged_lora cannot fold an active LoRA dropout; disable dropout")
    return adapter


@contextmanager
def merged_lora(model, *, torch, host_copy=False):
    """Within the block, every plain LoRA linear of `model` runs as one merged matmul."""
    from peft.tuners.lora import Linear

    layers = [
        (module, _mergeable(module)) for module in model.modules() if isinstance(module, Linear)
    ]
    saved = []
    try:
        with torch.no_grad():
            for module, adapter in layers:
                weight = module.base_layer.weight
                if host_copy:
                    saved.append(
                        torch.empty(
                            weight.shape,
                            dtype=weight.dtype,
                            device="cpu",
                            pin_memory=weight.is_cuda,
                        ).copy_(weight)
                    )
                else:
                    saved.append(weight.detach().clone())
                with torch.autocast(
                    weight.device.type, enabled=False
                ):  # decoding runs under BF16 autocast
                    update = (
                        module.lora_B[adapter].weight.float()
                        @ module.lora_A[adapter].weight.float()
                    )
                weight.copy_(weight.float().add_(update, alpha=module.scaling[adapter]))
                module._disable_adapters = True
        yield len(layers)
    finally:
        with torch.no_grad():
            for (module, _), weight in zip(layers, saved, strict=False):
                module.base_layer.weight.copy_(weight)
                module._disable_adapters = False
