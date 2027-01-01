"""Call llama.cpp's GGUF converter, preserving Qwen's value-head order."""

import runpy
import sys
from pathlib import Path


def patch_qwen_lora_reorder(qwen_class) -> None:
    """Apply Qwen value-head permutations to LoRA factors independently."""

    original = qwen_class._reorder_v_heads

    def reorder(tensor, dim, num_k_heads, num_v_per_k, head_dim):
        get_factors = getattr(tensor, "get_lora_A_B", None)
        if get_factors is None:
            return original(tensor, dim, num_k_heads, num_v_per_k, head_dim)

        lora_a, lora_b = get_factors()
        normalised_dim = dim if dim >= 0 else dim + len(tensor.shape)
        if normalised_dim == 0:
            lora_b = original(lora_b, 0, num_k_heads, num_v_per_k, head_dim)
        elif normalised_dim == len(tensor.shape) - 1:
            lora_a = original(lora_a, -1, num_k_heads, num_v_per_k, head_dim)
        else:
            raise NotImplementedError(
                f"cannot reorder LoRA factor along intermediate dimension {dim}"
            )
        return type(tensor)(lora_a, lora_b)

    qwen_class._reorder_v_heads = staticmethod(reorder)


if __name__ == "__main__":
    _, model, converter, *args = sys.argv
    root = Path(converter).resolve().parent
    sys.path[:0] = [str(root), str(root / "gguf-py")]
    if model == "qwen":
        from conversion.qwen import _LinearAttentionVReorderBase

        patch_qwen_lora_reorder(_LinearAttentionVReorderBase)
    sys.argv = [converter, *args]
    runpy.run_path(converter, run_name="__main__")
