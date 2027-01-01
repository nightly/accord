"""Paper model, policy and task selections. Run the scripts from the checkout root."""

import tomllib
from pathlib import Path

MODELS = tomllib.loads(Path("configs/models.toml").read_text())
STEPS = tomllib.loads(Path("configs/checkpoints.toml").read_text())
SFT = ("sft_gold", "sft_guided", "sft_unguided")
SEEDS = (601, 602, 603)
AGENTLTL = ("agentltl", "retry", "harness")
POLICIES = {
    "gemma": ("accord", "gold", "accord_inform", "accord_repair"),
}
POLICIES["gpt"] = POLICIES["gemma"] + ("gold_inform", "gold_repair", "no_penalty", *SFT)
POLICIES["qwen"] = POLICIES["gpt"] + ("halfway", "fade")


def learners(model, arm):
    if arm == "base":
        return (0,)
    if arm not in POLICIES.get(model, ()):
        raise ValueError(f"No {arm} training for {model}")
    if model == "qwen" and arm in {"accord", "gold"}:
        return tuple(range(601, 609 if arm == "accord" else 606))
    return SEEDS


def checkpoint(model, arm, seed):
    if seed not in learners(model, arm):
        raise ValueError(f"No {model}/{arm} learner {seed}")
    if arm in SFT:
        return 160
    steps = STEPS.get(model, {}).get(arm)
    return steps[seed - 601] if steps else 480


def run_dir(model, arm, seed):
    return Path("runs") / model / arm / str(seed)


def eligible(task, model, mode):
    if mode not in {"inform", "repair"}:
        return True
    if (
        task.family in {"ap_vat", "lab_protocol", "media_rights"}
        or task.task_id == "validation-v3-approval-med-v6-7018"
    ):
        return False
    if model == "gpt" and mode == "repair":
        return task.task_id not in {
            "validation-v3-approval-med-v6-7003",
            "validation-v3-config-rollout-fork_6_generous-6001",
            "validation-v3-config-rollout-wide-tree_10_shuffled_generous-6000",
            "validation-v3-config-rollout-wide-tree_12_shuffled_generous-6000",
            "validation-v3-config-rollout-wide-tree_12_shuffled_generous-6001",
        }
    return True
