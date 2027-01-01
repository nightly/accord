"""One group of eight completions per optimiser update."""

import asyncio
import hashlib
import json
from collections import Counter
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path

from ..benchmark.dataset import tasks
from ..benchmark.runtime import RuntimeCache
from ..settings import MODELS, checkpoint, run_dir
from .decision_shaping import intervened_turns, refusal_credit
from .engine import Engine
from .gold_reference import references
from .merged_lora import merged_lora
from .model import logps
from .moe_replay import RouteTable, check_routes, install_route_replay
from .rollout import Conversation, rollout


def intervention(arm, seed, step):
    """Zero-based step. The fade rounds cumulative exposure with a seeded offset."""
    if arm == "fade":
        offset = Fraction(
            int.from_bytes(hashlib.sha256(str(seed).encode()).digest()[:8], "big"), 2**64
        )
        before = offset + step - Fraction(step * (step - 1), 960)
        return "inform" if int(before + Fraction(480 - step, 480)) > int(before) else "no_shield"
    if arm == "halfway":
        return "inform" if step < 240 else "no_shield"
    if arm.endswith("_inform") or arm == "no_penalty":
        return "inform"
    return "repair" if arm.endswith("_repair") else "no_shield"


def objective(current, reference, sampled, credit, threshold, moe):
    """Apply the discrepancy mask before either the policy or KL term is formed."""
    import torch

    old = current.detach()
    delta = old - sampled
    keep = delta.abs() <= threshold
    current, reference, credit = current[keep], reference[keep], credit[keep]
    ratio = (current - old[keep]).exp()
    gain = torch.minimum(ratio * credit, ratio.clamp(0.8, 1.2) * credit)
    gap = reference - current
    kl = gap.exp() - 1 - gap
    weight = delta[keep].exp().clamp_max(2.0) if moe else 1.0
    loss = weight * (0.02 * ratio * kl - gain)
    return loss.sum(), int((~keep).sum()), float(delta.abs().max())


def update(model, rows, optimiser, threshold, penalty, moe):
    import torch

    rewards = torch.tensor([row.reward for row in rows])
    advantages = ((rewards - rewards.mean()) / (rewards.std() + 1e-4)).tolist()
    total = sum(len(row.positions) for row in rows)
    optimiser.zero_grad()
    model.train()
    masked = 0
    maximum = 0.0
    for row, advantage in zip(rows, advantages, strict=True):
        with torch.no_grad(), model.disable_adapter():
            ref = logps(model, row.tokens, 0.7)[row.positions]
        current = logps(model, row.tokens, 0.7)[row.positions]
        sampled = current.new_tensor(row.sampled)
        flagged = intervened_turns(row.calls) if penalty else set()
        by_turn = refusal_credit(advantage, max(row.turns) + 1, flagged, coefficient=0.5)
        credit = current.new_tensor([by_turn[t] for t in row.turns])
        loss, count, drift = objective(current, ref, sampled, credit, threshold, moe)
        (loss / total).backward()
        masked += count
        maximum = max(maximum, drift)
    if masked > (total * 0.001 if moe else 5):
        raise RuntimeError(f"Too many discrepant tokens ({masked} of {total})")
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimiser.step()
    return {
        "reward": rewards.mean().item(),
        "tokens": total,
        "masked": masked,
        "drift": maximum,
        "norm": float(norm),
    }


async def group(**kwargs):
    return await asyncio.gather(*(rollout(index=i, **kwargs) for i in range(8)))


def train(model, tokenizer, name, arm, seed, directory, url):
    import torch
    from bitsandbytes.optim import PagedAdamW8bit

    conf = MODELS[name]
    chat = Conversation(tokenizer, conf.get("template", {}))
    eos = model.generation_config.eos_token_id
    eos = list(dict.fromkeys([tokenizer.eos_token_id, *(eos if isinstance(eos, list) else [eos])]))
    eos = [v for v in eos if v is not None]
    engine = None
    routes = RouteTable()
    if name != "qwen":
        engine = Engine(url, directory / "sampler", model.config.get_text_config(), eos, seed)
        install_route_replay(model, routes, torch=torch)
    merged = name == "qwen" and arm in {"accord", "gold"}
    threshold = float("inf") if merged else conf["mask"]
    optimiser = PagedAdamW8bit((p for p in model.parameters() if p.requires_grad), lr=5e-6)
    first = 0
    if arm == "halfway":
        first = 240
        state = torch.load(
            run_dir(name, "accord_inform", seed) / "240" / "state.pt",
            map_location="cpu",
            weights_only=True,
        )
        optimiser.load_state_dict(state["optimiser"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
    lookup = {item.task_id: item for item in tasks("train")}
    order = Path("configs/order.txt").read_text().splitlines()
    counts = Counter()
    for step in range(first, checkpoint(name, arm, seed)):
        if step % 30 == 0:
            counts.clear()
        task = lookup[order[step]].load()
        reference = next(references(task)) if arm.startswith("gold") else None
        mode = intervention(arm, seed, step)
        model.eval()
        if engine:
            routes.clear()
            engine.sync(model, step)
        with merged_lora(model, torch=torch) if merged else nullcontext():
            rows = asyncio.run(
                group(
                    model=model,
                    chat=chat,
                    task=task,
                    mode=mode,
                    reference=reference,
                    cache=RuntimeCache(budget_scale=8),
                    eos=eos,
                    engine=engine,
                )
            )
        if engine:
            check_routes([row.routes for row in rows], routes.layers)
            for row in rows:
                routes.add(row.tokens, row.routes)
        metrics = update(model, rows, optimiser, threshold, arm != "no_penalty", engine is not None)
        counts["masked"] += metrics["masked"] > 0
        counts["large"] += metrics["drift"] > 5
        if (
            name == "qwen"
            and counts["masked"] > 3
            or name == "gemma"
            and (counts["masked"] > 8 or counts["large"] > 10)
        ):
            raise RuntimeError(f"Excessive sampler drift in segment ending at step {step + 1}")
        print(
            json.dumps(
                dict(
                    step=step + 1,
                    task=task.task_id,
                    mode=mode,
                    episodes=[r.metrics for r in rows],
                    **metrics,
                )
            ),
            flush=True,
        )
        if (step + 1) % 30 == 0:
            path = directory / str(step + 1)
            model.save_pretrained(path)
            if name == "qwen" and arm == "accord_inform" and step + 1 == 240:
                torch.save(
                    {
                        "optimiser": optimiser.state_dict(),
                        "cpu": torch.get_rng_state(),
                        "gpu": torch.cuda.get_rng_state(),
                    },
                    path / "state.pt",
                )
