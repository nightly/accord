"""Run deterministic CPU analyses. The full study is expensive. Select a task or shard."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from accord.benchmark import compile_task
from accord.benchmark.dataset import tasks
from accord.evaluation import controls, diagnostics, replay
from accord.policy_io import compile_trace


def neighbours(items):
    # The file stores a task family and scenario distinct from the reporting strata.
    families = {}
    for item in items:
        record = json.loads(item.path.read_text())
        families[item.task_id] = (record["family"], record["scenario"])
    other = {}
    for task, (family, scenario) in families.items():
        peers = sorted(k for k, (f, _) in families.items() if k != task and f == family)
        same = [k for k in peers if families[k][1] == scenario] or peers
        other[task] = next((k for k in same if k > task), same[0])
    lookup = {item.task_id: item for item in items}
    return {k: lookup[v] for k, v in other.items()}


def analyse(task, study, peers):
    if study == "monitor":
        return list(diagnostics.monitor(task))
    if study == "locality":
        return diagnostics.locality(task, peers[task.task_id].load())
    if study in ("controlled", "blocked"):
        return controls.run(task, study)
    if study == "coverage":
        context, *_ = compile_task(task)
        return {
            f.fixture_id: replay.coverage(
                task, compile_trace(f.steps, context.task, context.signature)
            )
            for f in (*task.gold.admissible_traces, *task.gold.violating_traces)
        }
    return replay.measure(task, diagnostics=study == "renaming")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "study",
        choices=("monitor", "shield", "renaming", "locality", "coverage", "controlled", "blocked"),
    )
    parser.add_argument("--task")
    parser.add_argument("--shard", default="0/1", help="zero-based index/count")
    args = parser.parse_args()
    index, count = map(int, args.shard.split("/"))
    if not 0 <= index < count:
        parser.error("Expected 0 <= index < count")
    items = list(tasks("train" if args.study == "controlled" else "main"))
    selected = [i for i in items[index::count] if not args.task or i.task_id == args.task]
    if not selected:
        parser.error("No task matched the requested study and shard")
    out = Path("runs/replay") / args.study
    out.mkdir(exist_ok=True, parents=True)
    peers = neighbours(items) if args.study == "locality" else {}
    summary = Counter()
    similarities = defaultdict(list)
    for item in selected:
        path = out / (item.task_id + ".json")
        if path.exists():
            result = json.loads(path.read_text())
        else:
            result = analyse(item.load(), args.study, peers)
            if args.study in ("shield", "renaming"):
                for row in (result, *result["fixtures"].values()):
                    if "error" in row:
                        raise RuntimeError(f"{item.task_id}: {row['error']}")
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result))
            tmp.replace(path)
        if args.study in ("shield", "renaming"):
            for row in result["fixtures"].values():
                summary[row["label"]] += 1
                summary["violations"] += len(row["failed"])
                if row["violates"]:
                    summary["violating_histories"] += 1
                    summary["missed_by_outcome"] += int(row["outcome"] == 1)
                if "renamed" in row:
                    summary["renamed"] += 1
                    summary["changed"] += int(
                        not (row["renamed_same_decisions"] and row["renamed_same_counters"])
                    )
        elif args.study == "monitor":
            summary["rules"] += len(result)
            summary["violations"] += sum(r["bad"] is not None for r in result)
            scored = [r for r in result if r["scored"]]
            summary["scored"] += len(scored)
            summary["scored_violations"] += sum(r["bad"] is not None for r in scored)
            summary["early_scored"] += sum(r["early"] for r in scored)
        elif args.study == "blocked":
            summary.update(r["decision"] for r in result)
            summary["novel"] += sum(r.get("novel", 0) for r in result)
            summary["refused"] += sum(r["refused"] for r in result)
            summary["penalised"] += sum(
                r["refused"] and r["training_compliance"] < 1 for r in result
            )
        elif args.study == "coverage":
            summary.update(r["original"] for r in result.values())
            summary.update(f"corrupted_{r['corrupted']}" for r in result.values() if r["corrupted"])
        elif args.study == "locality":
            for name in ("control", "inside", "after"):
                summary[name] += sum(len(r[name]["moved"]) for r in result.values())
        else:
            summary.update(r["kind"] for r in result)
            scores = defaultdict(list)
            for r in result:
                scores[r["kind"]].append(r["similarity"])
                similarities[r["kind"]].append(r["similarity"])
            for bad in scores["violation"]:
                for good in scores["alternative"]:
                    summary["pairs"] += 1
                    summary["violation_higher"] += bad > good
        print(item.task_id, dict(summary), flush=True)
    if similarities:
        print("Median similarity", {k: median(v) for k, v in similarities.items()})
        if summary["pairs"]:
            print("Share favouring violations", summary["violation_higher"] / summary["pairs"])


if __name__ == "__main__":
    main()
