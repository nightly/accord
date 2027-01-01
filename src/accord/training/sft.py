"""Collect demonstrations and train on assistant tokens alone."""

import asyncio
import json
from dataclasses import replace
from pathlib import Path

from ..benchmark.dataset import tasks
from ..evaluation.deployment import endpoint
from .model import load, logps
from .projection import (
    Limits,
    gold_episode,
    gold_hint,
    leaks,
    member,
    project,
    run_episode,
    scoring_row,
    task_tools,
)
from .supervision import tokenise


def path(name, arm):
    return Path("runs") / name / arm / "demos.jsonl"


async def collect_on_policy(task, arm, client, base):
    if arm == "sft_unguided":
        for seed in range(101, 105):
            demo = await run_episode(task, client, seed=seed, limits=Limits(cell_seconds=1800))
            if member(demo):
                return demo
        return None

    import torch

    model, tokenizer = base
    tools = task_tools(task)

    async def propose(task, **kwargs):
        return await run_episode(task, client, **kwargs, limits=Limits(cell_seconds=1800))

    async def score(demo):
        example = tokenise(scoring_row(demo, tools), tokenizer=tokenizer)
        with torch.no_grad():
            values = logps(model, example["input_ids"])
            mask = torch.tensor(example["labels"][1:], device=values.device) != -100
            return replace(demo, score=values[mask].mean().item())

    chains = [
        await project(
            task, propose, score, index=index, hint=gold_hint(task), attempts=12, steps=4, seed=1
        )
        for index in range(2)
    ]
    return next((chain for chain in chains if chain is not None), None)


def collect(name, arm, url):
    guided = arm == "sft_guided"
    client = None if arm == "sft_gold" else endpoint(name, url, guided=guided)
    base = load(name, base=True) if guided else None
    output = path(name, arm)
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = (
        {json.loads(line)["task_id"] for line in output.read_text().splitlines()}
        if output.exists()
        else set()
    )
    with output.open("a") as stream:
        for item in tasks("train"):
            if item.task_id in seen:
                continue
            task = item.load()
            if client is None:
                demo = gold_episode(task)
                if not member(demo):
                    raise ValueError(f"Invalid demonstration for {item.task_id}")
            else:
                demo = asyncio.run(collect_on_policy(task, arm, client, base))
            row = None
            if demo is not None:
                row = scoring_row(demo, task_tools(task))
                row["mention"] = leaks(demo)
                if name == "gpt":
                    row["chat_template_kwargs"] = {}
            print(json.dumps({"task_id": item.task_id, "row": row}), file=stream, flush=True)


def train(model, tokenizer, name, arm, directory):
    import torch
    from bitsandbytes.optim import PagedAdamW8bit
    from transformers import get_cosine_schedule_with_warmup

    rows = [json.loads(line) for line in path(name, arm).read_text().splitlines()]
    if {r["task_id"] for r in rows} != {t.task_id for t in tasks("train")}:
        raise ValueError("Complete the collection before training")
    data = [tokenise(r["row"], tokenizer=tokenizer) for r in rows if r["row"]]
    data = [r for r in data if len(r["input_ids"]) <= 32768]
    if not data:
        raise ValueError("No demonstrations fit the training context")
    optimiser = PagedAdamW8bit((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    scheduler = get_cosine_schedule_with_warmup(optimiser, 8, 160)
    model.train()
    order = []
    for step in range(1, 161):
        if len(order) < 4:
            order.extend(torch.randperm(len(data)).tolist())
        batch = [data[i] for i in order[:4]]
        del order[:4]
        total = sum(r["supervised_tokens"] for r in batch)
        optimiser.zero_grad()
        loss = 0.0
        for row in batch:
            probs = logps(model, row["input_ids"])
            mask = torch.tensor(row["labels"][1:], device=probs.device) != -100
            part = -probs[mask].sum() / total
            part.backward()
            loss += part.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimiser.step()
        scheduler.step()
        print(json.dumps({"step": step, "loss": loss}), flush=True)
    model.save_pretrained(directory / "160")
