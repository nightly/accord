"""Fixed-history reward, Repair and refused-proposal experiments."""

import asyncio
from itertools import islice

from ..training.environment import Environment
from ..training.gold_reference import canonical_events, gold_similarity, references
from .deployment import score


def starts(fixture):
    return [s for s in fixture.steps if s.kind == "start"]


async def drive(task, steps, mode, stop=False):
    env = Environment(task, mode)
    for step in steps:
        if step.operation == "finish_task":
            env._finish(**step.arguments)
        else:
            await env._call_observed(step.operation, dict(step.arguments))
        env._observe_tool_turn(1)
        if env.is_terminal or (
            stop and env._call_log[-1]["decision"] in {"blocked", "replaced", "repaired"}
        ):
            break
    return env


def reference(task):
    return min(
        (f for f in task.gold.admissible_traces if f.expected_outcome and not f.violates),
        key=lambda f: f.fixture_id,
    )


async def controlled(task):
    """Compare compliant alternatives, redundant reads and violating procedures."""
    ref = reference(task)
    gold = list(islice(references(task), 2))
    histories = [("reference", starts(ref))]
    histories.extend(
        ("alternative" if f.expected_outcome else "wrong_answer", starts(f))
        for f in task.gold.admissible_traces
        if f != ref
    )
    histories.extend(("violation", starts(f)) for f in task.gold.violating_traces)
    seq = starts(ref)
    reads = {op.template.name for op in task.operations if op.effect in {"pure", "read"}}
    first = next((s for s in seq if s.operation in reads), None)
    if first:
        for k in (1, 3, 10):
            histories.append((f"redundant_{k}", [*seq[:-1], *[first] * k, seq[-1]]))
    rows = []
    for kind, steps in histories:
        env = await drive(task, steps, "no_shield")
        reward, metrics = env.score()
        events = canonical_events(env._prepared.gateway.history.snapshot(), task.expected_answer)
        similarities = [gold_similarity(events, other)[1] for other in gold]
        rows.append(
            dict(
                kind=kind,
                **metrics,
                reward=reward,
                similarity=similarities[0],
                best_of_two=max(similarities),
            )
        )
    return rows


async def blocked(task):
    """Insert the first refused proposal before the corresponding reference call."""
    ref = starts(reference(task))
    known = {
        (s.operation, tuple(sorted(s.arguments.items())))
        for f in task.gold.admissible_traces
        for s in starts(f)
    }
    rows = []
    for fixture in task.gold.violating_traces:
        steps = starts(fixture)
        repair = await drive(task, steps, "repair", stop=True)
        decision = repair._call_log[-1]
        if decision["decision"] not in {"blocked", "replaced", "repaired"}:
            raise ValueError(f"Expected a refusal for {fixture.fixture_id}")
        index = len(repair._call_log) - 1
        k = min(index, len(ref) - 1)
        env = await drive(task, [*ref[:k], steps[index], *ref[k:]], "inform")
        _, training = env.score()
        row = dict(
            fixture=fixture.fixture_id,
            index=index,
            decision=decision["decision"],
            refused=env._call_log[k]["decision"] == "blocked",
            training_compliance=training.get("compliance"),
            **score(env._prepared, task),
        )
        if "replacement" in decision:
            op, args = decision["replacement"]
            row["novel"] = (op, tuple(sorted(args.items()))) not in known
        rows.append(row)
    return rows


def run(task, study):
    return asyncio.run((blocked if study == "blocked" else controlled)(task))
