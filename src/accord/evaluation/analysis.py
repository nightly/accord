"""Within-task trial statistics and paired, workflow-stratified inference."""

import json
import random
from collections import Counter, defaultdict
from statistics import fmean, median

from ..benchmark.dataset import tasks
from ..settings import SEEDS, SFT, eligible, run_dir


def read(paths, first=False, matched=False):
    rows = {}
    conditions = set()
    for path in paths:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            conditions.add((row["model"], row["arm"], row["split"], row["mode"]))
            key = (row["learner"], row["task"], row["trial"])
            if key in rows and not rows[key]["timeout"]:
                raise ValueError(f"Repeated trial {key}")
            if not first or key not in rows:
                rows[key] = row
    if len(conditions) > 1:
        raise ValueError("Group files by model, arm, split and mode")
    if paths and not rows:
        raise ValueError("No completed trials")
    if rows:
        model, _, split, mode = next(iter(conditions))
        items = list(tasks("heldout" if split == "heldout_five" else split))
        expected = {t.task_id for t in items if eligible(t, model, mode)}
        for learner in {s for s, _, _ in rows}:
            if {t for s, t, _ in rows if s == learner} != expected:
                raise ValueError(f"Incomplete or unexpected task set for learner {learner}")
        if matched:
            subset = {t.task_id for t in items if eligible(t, model, matched)}
            rows = {k: r for k, r in rows.items() if k[1] in subset}
    return rows


def group(rows):
    by_task = defaultdict(list)
    for row in rows.values():
        by_task[row["learner"], row["task"]].append(row)
    return by_task


def averages(rows):
    values = {}
    for field in (
        "O",
        "S_att",
        "S_exec",
        "C_att",
        "C_exec",
        "closed",
        "tokens",
        "prompt",
        "completion",
        "timeout",
        "intervened",
        "refusals",
        "shield_refusals",
        "inserted",
        "checks",
        "at_budget",
        "mention",
        "blocks",
        "overrides",
        "stopped",
        "turns",
        "cost",
        "proposed",
        "first_admissible",
        "elapsed",
        "fallbacks",
        "budget",
        "gate_checks",
        "blocked",
    ):
        data = [r[field] for r in rows if r.get(field) is not None]
        if data:
            values[field] = fmean(data)
    if len(rows) == 5:
        successes = sum(r["S_att"] for r in rows)
        values.update(
            pass1=successes / 5,
            pass_at_5=int(successes > 0),
            pass_all_5=int(successes == 5),
            exec_all_5=int(all(r["S_exec"] for r in rows)),
        )
    return values


def table(rows):
    """One row per learner and task. Evaluate all-five indicators before resampling."""
    out = {}
    for key, items in group(rows).items():
        split = items[0]["split"]
        expected = {101} if split not in ("core", "heldout_five") else set(range(101, 106))
        if {item["trial"] for item in items} != expected:
            raise ValueError(f"Incomplete trials for {key}")
        out[key] = averages(items)
    return out


def aggregate(rows):
    by_task = table(rows)
    meta = {r["task"]: r for r in rows.values()}
    groups = defaultdict(list)
    for (seed, task), values in by_task.items():
        for key, value in values.items():
            groups[key, seed, meta[task]["workflow"], meta[task]["family"]].append(value)
    workflows = defaultdict(list)
    for (key, seed, workflow, _), values in groups.items():
        workflows[key, seed, workflow].append(fmean(values))
    seeds = defaultdict(list)
    for (key, seed, _), values in workflows.items():
        seeds[key, seed].append(fmean(values))
    summary = defaultdict(dict)
    for (key, seed), values in seeds.items():
        summary[key][seed] = fmean(values)
    mentions = {}
    for state in (True, False):
        scores = [r["S_att"] for r in rows.values() if r.get("mention") is state]
        if scores:
            mentions["with" if state else "without"] = {
                "episodes": len(scores),
                "success": fmean(scores),
            }
    counts = {
        k: sum((Counter(r.get(k, {})) for r in rows.values()), Counter())
        for k in ("recovery", "repairs")
    }
    for key in ("original", "corrupted"):
        counts[key] = Counter(
            r["coverage"][key] for r in rows.values() if r.get("coverage", {}).get(key)
        )
    activity = {}
    for seed in sorted({s for s, _ in by_task}):
        episodes = [r for r in rows.values() if r["learner"] == seed and not r["timeout"]]
        durations = [v for r in episodes for v in r.get("search_seconds", ())]
        totals = {
            k: sum(r.get(k, 0) for r in episodes)
            for k in ("budget", "shield_refusals", "fallbacks")
        }
        activity[seed] = {
            **totals,
            "median_search_seconds": median(durations) if durations else None,
            "repairs": sum((Counter(r.get("repairs", {})) for r in episodes), Counter()),
        }
    return dict(
        activity=activity,
        tasks=len(meta),
        trials=len(rows),
        timeouts=sum(r["timeout"] for r in rows.values()),
        means={k: fmean(v.values()) for k, v in summary.items()},
        seeds=summary,
        reference_mentions=mentions,
        **counts,
    )


def paired(left, right, metric, repeats=10_000, *, fixed=False):
    """Resample learner pairs jointly across workflows and task pairs within workflows."""
    a, b = table(left), table(right)

    def seeds(data):
        return {s for s, t in data}

    sa, sb = seeds(a), seeds(b)
    if sa != sb and sa != {0} and sb != {0}:
        raise ValueError("Paired inference requires matching learner seeds")
    pairs = sorted((sa | sb) - {0}) or [0]
    meta = {r["task"]: r for r in left.values()}
    common = {t for _, t in a} & {t for _, t in b}
    blocks = defaultdict(list)
    for task in sorted(common):
        deltas = []
        for seed in pairs:
            x, y = a[0 if sa == {0} else seed, task], b[0 if sb == {0} else seed, task]
            if metric not in x or metric not in y:
                raise ValueError(f"No paired {metric} for {task}")
            deltas.append(x[metric] - y[metric])
        blocks[meta[task]["workflow"], meta[task]["family"]].append(deltas)
    if not blocks:
        raise ValueError("No shared tasks")
    rng = random.Random(20261029)
    counts = Counter(workflow for workflow, _ in blocks)
    groups = []
    for (workflow, _), values in blocks.items():
        weight = 1 / (len(counts) * counts[workflow] * len(values))
        groups.append([tuple(weight * v for v in row) for row in values])
    est = [sum(col) for col in zip(*(row for group in groups for row in group))]
    # Use one task draw for all learners. AgentLTL conditions on its 16 fixed policies.
    draws = []
    for _ in range(repeats):
        sample = [rng.choice(group) for group in groups for _ in group]
        scores = [sum(col) for col in zip(*sample)]
        draws.append(fmean(scores) if fixed else fmean(rng.choice(scores) for _ in scores))
    draws.sort()
    lo, hi = draws[int(0.025 * repeats)], draws[int(0.975 * repeats) - 1]
    return {
        "tasks": len(common),
        "difference": fmean(est),
        "interval": [lo, hi],
        "by_seed": dict(zip(pairs, est)),
        "consistent": (lo > 0 and min(est) > 0) or (hi < 0 and max(est) < 0),
    }


def agentltl(metric, first, complete):
    """Compare the fixed deployment panel. A complete case has no timeout in any of 34 columns."""
    policies = [("base", 0)] + [(arm, seed) for arm in ("gold", "accord", *SFT) for seed in SEEDS]
    expected = {item.task_id for item in tasks("expanded")}
    datasets = defaultdict(dict)
    excluded = set()
    for index, (arm, seed) in enumerate(policies, 1):
        modes = ["agentltl", "no_shield"]
        if arm == "base":
            modes += ["retry", "harness"]
        for mode in modes:
            path = run_dir("qwen", arm, seed) / f"expanded-{mode}.jsonl"
            rows = read([path], first)
            if {t for _, t, _ in rows} != expected:
                raise ValueError(f"Incomplete deployment panel in {path}")
            for (_, task, trial), row in rows.items():
                if complete and row["timeout"]:
                    excluded.add(task)
                datasets[mode][index, task, trial] = dict(row, learner=index)
    data = {
        m: {k: r for k, r in rows.items() if k[1] not in excluded} for m, rows in datasets.items()
    }

    def base(mode):
        return {k: r for k, r in data[mode].items() if k[0] == 1}

    return {
        "policies": dict(enumerate(policies, 1)),
        "columns": {m: aggregate(rows) for m, rows in data.items()},
        "pooled": paired(data["agentltl"], data["no_shield"], metric, fixed=True),
        "gate": paired(base("agentltl"), base("harness"), metric, fixed=True),
        "harness": paired(base("harness"), base("no_shield"), metric, fixed=True),
        "retry": paired(base("retry"), base("agentltl"), metric, fixed=True),
    }


def follow_up(left, right):
    from scipy.stats import ttest_ind

    a, b = [list(aggregate(data)["seeds"]["pass1"].values()) for data in (left, right)]
    estimate = ttest_ind(a, b, equal_var=False)
    return {
        "n": [len(a), len(b)],
        "difference": fmean(a) - fmean(b),
        "p": float(estimate.pvalue),
        "interval": list(map(float, estimate.confidence_interval(0.946))),
    }
