"""Summarise completed policies or compare two matched sets of trials."""

import argparse
import json
from pathlib import Path

from accord.evaluation.analysis import agentltl, aggregate, follow_up, paired, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--against", nargs="+", type=Path)
    parser.add_argument("--metric", default="S_att")
    parser.add_argument("--welch", action="store_true")
    parser.add_argument(
        "--first", action="store_true", help="Use initial results before timeout reruns"
    )
    parser.add_argument(
        "--complete", action="store_true", help="Drop tasks with timeouts on either side"
    )
    parser.add_argument(
        "--agentltl", action="store_true", help="Analyse the 16 fixed Qwen policies"
    )
    parser.add_argument(
        "--matched",
        choices=["inform", "repair"],
        help="Restrict both conditions to the shield's eligible tasks",
    )
    args = parser.parse_args()
    if args.agentltl:
        print(json.dumps(agentltl(args.metric, args.first, args.complete), indent=2))
        return
    if not args.files or args.welch and not args.against:
        parser.error("Supply result files, and --against for a Welch comparison")
    left = read(args.files, args.first, args.matched)
    right = read(args.against or [], args.first, args.matched)
    if args.complete:
        skip = {r["task"] for data in (left, right) for r in data.values() if r["timeout"]}
        left, right = (
            {k: v for k, v in data.items() if k[1] not in skip} for data in (left, right)
        )
    result = aggregate(left)
    if right:
        result["comparison"] = (
            follow_up(left, right) if args.welch else paired(left, right, args.metric)
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
