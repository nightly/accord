"""Frozen text models with a single LoRA adapter."""

from pathlib import Path

from ..settings import MODELS
from .scoring import chunked_policy_scores


def load(name, *, sft=False, base=False, resume=None):
    import torch
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoModelForMultimodalLM, AutoTokenizer

    from .packed_experts import load_packed_gpt_oss

    config = MODELS[name]
    repo = config["repo"]
    revision = config["revision"]
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
    if name == "gpt":
        path = snapshot_download(
            repo, revision=revision, allow_patterns=["*.json", "*.safetensors"]
        )
        model = load_packed_gpt_oss(
            path, torch=torch, device="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        if sft or base:
            tokenizer.chat_template = Path("configs/harmony.jinja").read_text()
    else:
        loader = AutoModelForMultimodalLM if name == "gemma" else AutoModelForCausalLM
        model = loader.from_pretrained(
            repo,
            revision=revision,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": 0},
        )
    model.config.use_cache = False
    if base:
        return model.eval(), tokenizer
    if resume:
        model = PeftModel.from_pretrained(model, resume, is_trainable=True)
    else:
        rank = config["rank"]
        options = LoraConfig(
            task_type="CAUSAL_LM",
            r=rank,
            lora_alpha=2 * rank,
            target_modules=config["targets"],
            lora_dropout=0.05 if sft else 0.0,
            exclude_modules=r".*\.(experts|router|vision_tower|audio_tower)\..*",
        )
        model = get_peft_model(model, options)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, tokenizer


def logps(model, tokens, temperature=1.0):
    """Teacher-forced next-token log probabilities with bounded vocabulary memory."""
    import torch

    ids = torch.tensor([tokens], device=model.device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        scores, _, _ = chunked_policy_scores(
            model,
            model.get_output_embeddings(),
            {"input_ids": ids, "attention_mask": torch.ones_like(ids), "use_cache": False},
            torch=torch,
            logits_to_keep=len(tokens) - 1,
            temperature=temperature,
            chunk_tokens=1024,
            logits_dtype=torch.float32,
        )
    return scores[0]
