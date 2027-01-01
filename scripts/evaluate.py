"""Evaluate the policy currently loaded on the endpoint. Resume from complete trials."""

import argparse
import asyncio
import json
from pathlib import Path

from accord.benchmark.dataset import tasks
from accord.evaluation.deployment import endpoint, evaluate
from accord.settings import AGENTLTL, MODELS, SFT, eligible, learners, run_dir


def design(model, arm, seed):
    if seed > 603:
        yield "core", "no_shield"
        return
    for mode in ("no_shield", "inform", "repair"):
        yield "development", mode
    yield "core", "no_shield"
    if (
        model == "qwen"
        or model == "gpt"
        and arm in {"base", "accord", "accord_inform", "accord_repair"}
    ):
        for mode in ("no_shield", "inform", "repair"):
            yield "heldout", mode
    if model == "qwen":
        yield "heldout_five", "no_shield"
    if model == "qwen" and arm in ("base", "accord", "gold", *SFT):
        yield "expanded", "agentltl"
        yield "expanded", "no_shield"
        if arm == "base":
            yield "expanded", "retry"
            yield "expanded", "harness"


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--arm", default="base")
    parser.add_argument("--seed", type=int, default=0, help="learner seed, zero for the base")
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--encoder", type=Path)
    parser.add_argument(
        "--split", choices=("development", "core", "heldout", "heldout_five", "expanded")
    )
    parser.add_argument("--mode", choices=("no_shield", "inform", "repair", *AGENTLTL))
    parser.add_argument("--task")
    parser.add_argument("--retry-timeouts", action="store_true")
    args = parser.parse_args()
    if args.seed not in learners(args.model, args.arm):
        parser.error("Specify the training seed of the served policy")
    directory = run_dir(args.model, args.arm, args.seed)
    directory.mkdir(parents=True, exist_ok=True)
    matched = False
    for split, mode in design(args.model, args.arm, args.seed):
        if args.split and args.split != split or args.mode and args.mode != mode:
            continue
        output = directory / f"{split}-{mode}.jsonl"
        done = {}
        if output.exists():
            for line in output.read_text().splitlines():
                record = json.loads(line)
                done[record["task"], record["trial"]] = record
        greedy = split not in ("core", "heldout_five")
        for item in tasks("heldout" if split == "heldout_five" else split):
            if args.task and args.task != item.task_id or not eligible(item, args.model, mode):
                continue
            matched = True
            for trial in [101] if greedy else range(101, 106):
                old = done.get((item.task_id, trial))
                if old and not (args.retry_timeouts and old["timeout"]):
                    continue
                client = endpoint(args.model, args.url, args.encoder, greedy=greedy)
                audit = (
                    args.model == "qwen"
                    and args.arm == "base"
                    and mode == "no_shield"
                    and split != "expanded"
                )
                stats = await evaluate(item.load(), client, mode, trial, check_coverage=audit)
                record = dict(
                    model=args.model,
                    arm=args.arm,
                    learner=args.seed,
                    split=split,
                    mode=mode,
                    task=item.task_id,
                    family=item.family,
                    workflow=item.workflow,
                    trial=trial,
                    **stats,
                )
                with output.open("a") as f:
                    print(json.dumps(record), file=f)
                print(split, mode, item.task_id, trial, stats["S_att"], flush=True)
    if not matched:
        parser.error("No matching trials in this policy's design")


if __name__ == "__main__":
    asyncio.run(main())
