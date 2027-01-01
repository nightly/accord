"""Gemma 4 LoRA in SGLang 0.5.21."""

MODULES = {
    "qkv_proj": ("self_attn", "qkv_proj"),
    "o_proj": ("self_attn", "o_proj"),
    "gate_up_proj": ("mlp", "gate_up_proj"),
    "down_proj": ("mlp", "down_proj"),
}


def get_hidden_dim(self, module_name, layer_idx):
    """(input, output) sizes of a layer's LoRA target, from the layer itself."""
    text = self.config.text_config
    if module_name == "gate_up_proj_moe":
        return text.hidden_size, 2 * text.moe_intermediate_size
    if module_name == "down_proj_moe":
        return text.moe_intermediate_size, text.hidden_size
    if module_name not in MODULES:
        raise NotImplementedError(module_name)
    block, leaf = MODULES[module_name]
    module = getattr(getattr(self.language_model.layers[layer_idx], block), leaf)
    module = getattr(module, "base_layer", module)
    return module.input_size, module.output_size


def gated_init_lora_modules(init):
    """`init` with a Gemma 4 model's `named_modules` filtered by its `should_apply_lora`."""

    def init_lora_modules(self):
        model = self.base_model
        if type(model).__name__ != "Gemma4ForConditionalGeneration":
            return init(self)
        named_modules = model.named_modules

        def gated(*args, **kwargs):
            for name, module in named_modules(*args, **kwargs):
                if model.should_apply_lora(name) or "embed_tokens" in name or "lm_head" in name:
                    yield name, module

        model.named_modules = gated
        try:
            return init(self)
        finally:
            del model.named_modules

    return init_lora_modules


def dense_for_lora(has_moe_module):
    """`LoRAMemoryPool._has_moe_module`, false for Gemma 4."""

    def _has_moe_module(base_model):
        if type(base_model).__name__ == "Gemma4ForConditionalGeneration":
            return False
        return has_moe_module(base_model)

    return staticmethod(_has_moe_module)


def own_widths(dense_local_dim):
    """`LoRAMemoryPool._dense_local_dim`, none for Gemma 4 (its sizes come from `get_hidden_dim`)."""

    def _dense_local_dim(self, module_name, base_model, layer_idx, axis):
        if type(base_model).__name__ == "Gemma4ForConditionalGeneration":
            return None
        return dense_local_dim(self, module_name, base_model, layer_idx, axis)

    return _dense_local_dim


def capturer_top_k(init):
    def __init__(self, model_config, *args, **kwargs):
        text = model_config.hf_text_config
        if not hasattr(text, "num_experts_per_tok") and hasattr(text, "top_k_experts"):
            text.num_experts_per_tok = text.top_k_experts
        init(self, model_config, *args, **kwargs)

    return __init__


def patch(module):
    if module.__name__ == "sglang.srt.state_capturer.routed_experts":
        module.RoutedExpertsCapturer.__init__ = capturer_top_k(
            module.RoutedExpertsCapturer.__init__
        )
    elif module.__name__ == "sglang.srt.lora.lora_manager":
        module.LoRAManager.init_lora_modules = gated_init_lora_modules(
            module.LoRAManager.init_lora_modules
        )
    elif module.__name__ == "sglang.srt.lora.mem_pool":
        pool = module.LoRAMemoryPool
        pool._has_moe_module = dense_for_lora(pool._has_moe_module)
        pool._dense_local_dim = own_widths(pool._dense_local_dim)
    else:
        module.Gemma4ForConditionalGeneration.get_hidden_dim = get_hidden_dim
