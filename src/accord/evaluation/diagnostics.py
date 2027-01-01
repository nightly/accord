"""First irrevocable verdicts and task-locality diagnostics."""

from collections import defaultdict
from dataclasses import replace

from accord.benchmark.validation import compile_task
from accord.domain import Constant, Event, Sorts, Trace
from accord.logic import Verdict
from accord.logic.semantics import Evaluator
from accord.logic.syntax import Always, is_past_formula
from accord.policies import OperationalRole
from accord.policy_io import compile_trace
from accord.runtime import CheckerKind, admit_rule


def prefixes(rules, events, context, interpretation):
    states = {r.rule_id: r.checker.initial(r.program) for r in rules}
    verdicts = defaultdict(list)
    trace = Trace(context.signature, configured_constants=frozenset(context.configured_constants))
    for event in events:
        trace = trace.append(event)
        for r in rules:
            preview = r.checker.preview(r.program, states[r.rule_id], trace, event, interpretation)
            states[r.rule_id] = preview.after
            verdicts[r.rule_id].append(preview.verdict.verdict)
    return verdicts


def first_bad(verdicts):
    return verdicts.index(Verdict.FALSE) if Verdict.FALSE in verdicts else None


def monitor(task):
    context, _spec, rules, interpretation = compile_task(task)
    alternatives = defaultdict(list)
    for rule in rules:
        for kind in CheckerKind:
            if kind == rule.checker.kind:
                continue
            try:
                peer = admit_rule(
                    replace(rule.rule, roles=frozenset({OperationalRole.MONITOR})),
                    context.task,
                    context.signature,
                    preferred=kind,
                )
            except ValueError:
                continue
            if peer.capabilities.bad_exact:
                alternatives[kind].append(peer)
    for fixture in (*task.gold.admissible_traces, *task.gold.violating_traces):
        events = compile_trace(fixture.steps, context.task, context.signature)
        results = prefixes(rules, events, context, interpretation)
        other = [
            prefixes(peers, events, context, interpretation) for peers in alternatives.values()
        ]
        for rule in rules:
            rid = rule.rule_id
            expected = rid in fixture.violates
            deployed = results[rid]
            if deployed[-1] != (Verdict.FALSE if expected else Verdict.TRUE):
                raise ValueError(f"Closure disagrees for {task.task_id}/{fixture.fixture_id}/{rid}")
            bad = first_bad(deployed)
            if expected:
                formula = rule.rule.formula
                if isinstance(formula, Always) and is_past_formula(formula.operand):
                    reference = semantic_first_bad(formula, events, context, interpretation)
                else:
                    reference = min(
                        (first_bad(r[rid]) for r in other if rid in r and Verdict.FALSE in r[rid]),
                        default=None,
                    )
                if reference != bad:
                    raise ValueError(
                        f"First bad prefix disagrees for {task.task_id}/{fixture.fixture_id}/{rid}"
                    )
            yield {
                "fixture": fixture.fixture_id,
                "rule": rid,
                "bad": bad,
                "early": bad is not None and bad < len(events) - 1,
                "scored": OperationalRole.TERMINAL_SCORE in rule.rule.roles,
            }


def semantic_first_bad(formula, events, context, interpretation):
    """For `G psi` with past psi."""
    trace = Trace(context.signature, configured_constants=frozenset(context.configured_constants))
    for i, event in enumerate(events):
        trace = trace.append(event)
        if not Evaluator(trace, interpretation).check(formula.operand, i):
            return i
    return None


PREFIX = "other-"


def renamed(fixture):
    """U's steps with every call identifier, argument and result value and resource prefixed, so that U introduces
    only objects T has never seen (operations and keys are the workflow's own and stay)."""
    steps = []
    for step in fixture.steps:
        if step.kind not in ("start", "return", "fail"):
            steps.append(step)
            continue
        steps.append(
            replace(
                step,
                call=PREFIX + step.call,
                arguments={k: PREFIX + v for k, v in step.arguments.items()},
                results={k: PREFIX + v for k, v in step.results.items()},
                reads=tuple(PREFIX + r for r in step.reads),
                writes=tuple(PREFIX + w for w in step.writes),
            )
        )
    return steps


def other_events(context, other_task, fixture, as_own=False):
    """U's episode under U's task constant, or (the control) under T's own, as if T had made U's calls."""
    task = context.task if as_own else Constant(Sorts.TASK, other_task.task_id)
    steps = renamed(fixture)
    if as_own:
        steps = [s for s in steps if s.kind not in ("begin", "end")]
    events = compile_trace(steps, task, context.signature)
    return [Event(PREFIX + e.event_id, e.facts) for e in events]


def locality(task, other):
    context, _, rules, interpretation = compile_task(task)
    clean = next(f for f in other.gold.admissible_traces if f.expected_outcome and not f.violates)
    inserted = other_events(context, other, clean)
    control = other_events(context, other, clean, as_own=True)
    record = {}
    for fixture in (*task.gold.admissible_traces, *task.gold.violating_traces):
        events = compile_trace(fixture.steps, context.task, context.signature)
        alone = prefixes(rules, events, context, interpretation)
        first_return = next(
            (i for i, e in enumerate(events) if any(f.predicate == "Return" for f in e.facts)), 0
        )
        row = {
            "violates": sorted(fixture.violates),
            "events": len(events),
            "inserted": len(inserted),
        }
        for placement, combined, own in (
            (
                "inside",
                [*events[: first_return + 1], *inserted, *events[first_return + 1 :]],
                [
                    *range(first_return + 1),
                    *range(first_return + 1 + len(inserted), len(events) + len(inserted)),
                ],
            ),
            # The known positive: U's calls (without its begin and closure) attributed to T, inside T's episode.
            (
                "control",
                [*events[: first_return + 1], *control, *events[first_return + 1 :]],
                [
                    *range(first_return + 1),
                    *range(first_return + 1 + len(control), len(events) + len(control)),
                ],
            ),
            ("after", [*events, *inserted], list(range(len(events)))),
        ):
            try:
                verdicts = prefixes(rules, combined, context, interpretation)
            except Exception as exc:  # noqa: BLE001
                row[placement] = {"error": f"{type(exc).__name__}: {exc}"[:400]}
                continue
            moved = []
            for r in rules:
                rid = r.rule.rule_id
                mine = [verdicts[rid][i] for i in own]
                if placement in ("inside", "control") and mine != alone[rid]:
                    moved.append(rid)
                if placement == "after" and (
                    mine != alone[rid]
                    or any(v != alone[rid][-1] for v in verdicts[rid][len(events) :])
                ):
                    moved.append(rid)
            row[placement] = {
                "moved": moved,
                "rules": len(rules),
                "closure_after": {r.rule.rule_id: verdicts[r.rule.rule_id][-1] for r in rules}
                if placement == "after"
                else None,
            }
        record[fixture.fixture_id] = row
    return record
