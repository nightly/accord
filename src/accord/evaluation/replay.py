"""Replay annotated histories against the monitor and winning region."""

import time

from accord.benchmark.conditions import deploy_rules
from accord.benchmark.runtime import compile_synthesis
from accord.benchmark.types import InterventionMode
from accord.benchmark.validation import compile_task, replay_fixture
from accord.domain import CallProposal, Constant, Event, GroundFact, Trace
from accord.policy_io import compile_trace
from accord.synthesis import ProfileInvariantError, SynthesisError


def program_for(task):
    context, _specification, rules, interpretation = compile_task(task)
    start = time.perf_counter()
    program = compile_synthesis(
        task, context, deploy_rules(tuple(rules), InterventionMode.INFORM), interpretation
    )
    compiled = time.perf_counter() - start
    program = program.admit()
    return program, compiled, time.perf_counter() - start - compiled


def counters(program):
    return {
        "visited": program.visited_states,
        "solved": program.solved_states,
        "winning": sum(bool(v) for v in program._winning.values()),
    }


ORBIT_STATES = (
    8  # agent states per task at which orbits are counted, spread over its first compliant fixture
)
ORBIT_CAP = 20_000  # candidate calls counted at one state before the count is censored
RENAMED_ADMISSIBLE = (
    4  # compliant fixtures per task decided again under renaming (every violating one is)
)


class Censored(Exception):
    pass


def orbits(program, trace):
    """Candidate calls the search generates at `trace` against their orbits (successors with distinct keys). The
    successors stream past (only the search's own set of seen keys is kept), up to ORBIT_CAP candidates."""
    calls, native = [0], program.key

    def key(t):
        calls[0] += 1
        if calls[0] > ORBIT_CAP:
            raise Censored
        return native(t)

    program.key = key
    distinct = finishes = 0
    censored = False
    start = time.perf_counter()
    try:
        for after in program.agent_successors(trace):
            distinct += 1
            finishes += any(f.predicate == "EndTask" for f in after.events[-1].facts)
    except Censored:
        censored = True
    finally:
        del program.key
    return {
        "candidates": min(calls[0], ORBIT_CAP) + finishes,
        "orbits": distinct,
        "censored": censored,
        "seconds": time.perf_counter() - start,
    }


def renamed(program, events):
    """`events` with every constant outside `program.distinguished` renamed by one sort-preserving bijection."""
    order = list(
        dict.fromkeys(
            c
            for e in events
            for f in sorted(e.facts, key=str)
            for c in f.arguments
            if c not in program.distinguished
        )
    )
    names = {c: Constant(c.sort, f"renamed-{len(order) - i:04d}") for i, c in enumerate(order)}
    return tuple(
        Event(
            e.event_id,
            frozenset(
                GroundFact(f.predicate, tuple(names.get(c, c) for c in f.arguments))
                for f in e.facts
            ),
            e.timestamp,
            e.attributes,
        )
        for e in events
    ), len(names)


def replay(program, events, decide=True, sample=()):
    """`synthesis_audit.replay`, call by call."""
    trace = Trace(program.signature, configured_constants=program.configured)
    rows, index, position = [], 0, 0
    while index < len(events):
        event = events[index]
        start = next((f for f in event.facts if f.predicate == "Start"), None)
        if start is None:
            if any(f.predicate == "BeginTask" for f in event.facts):
                trace = trace.append(event)
            else:
                try:
                    program.observe(trace, event)
                except ProfileInvariantError:
                    program.halted = False
                    return "outside_model", rows
                trace = trace.append(event)
            index += 1
            continue
        if not decide:
            if position in sample:
                rows.append({"call": position, **orbits(program, trace)})
            position += 1
        call, operation, task = start.arguments
        arguments = tuple(
            (f.arguments[1], f.arguments[2])
            for f in event.facts
            if f.predicate.startswith("Arg_") and f.arguments[1].value not in {"reads", "writes"}
        )
        resources = lambda key, event=event: frozenset(
            f.arguments[2]
            for f in event.facts
            if f.predicate == "Arg_Resource" and f.arguments[1].value == key
        )
        proposal = CallProposal(
            call, operation, task, arguments, resources("reads"), resources("writes")
        )
        began = time.perf_counter()
        label = None
        if operation.value == "finish_task":
            if trace.running_calls:
                label = "structural_prevention"
            elif index + 2 >= len(events):
                return "outside_model", rows
            else:
                after = trace
                for item in events[index : index + 3]:
                    after = after.append(item)
                if program.key(after) != program.key(program.finish(trace, proposal)):
                    return "outside_model", rows
                index += 2
        elif decide and not program.validate_start(trace, proposal):
            label = "budget_prevention"
        else:
            after = trace.append(event)
        if decide and label is None:
            if not program._safe(after):
                label = "bad_prefix_prevention"
            elif not program.winning(after):
                label = "prospective_prevention"
        if decide:
            rows.append(
                {
                    "operation": operation.value,
                    "decision": label or "accepted",
                    "seconds": time.perf_counter() - began,
                    **counters(program),
                }
            )
        if label is not None:
            return label, rows
        trace = after
        index += 1
    return "accepted", rows


def measure(task, diagnostics=False):
    record = {"task_id": task.task_id, "family": task.family, "fixtures": {}}
    try:
        program, compiled, admitted = program_for(task)
    except SynthesisError as exc:
        return dict(record, error=f"{type(exc).__name__}: {exc}"[:300])
    record.update(
        compile_seconds=compiled,
        admit_seconds=admitted,
        call_bound=program.call_bound,
        initial_winning=program.initial_winning,
        admission=counters(program),
    )
    constant, signature = program.task, program.signature
    del program
    counted, admissible = False, 0
    for fixture in (*task.gold.admissible_traces, *task.gold.violating_traces):
        events = compile_trace(fixture.steps, constant, signature)
        row = {"violates": sorted(fixture.violates)}
        _trace, specification, passed, failed, outcome = replay_fixture(task, fixture)
        row.update(
            rules=len(specification.rules),
            passed=len(passed),
            failed=sorted(failed),
            outcome=outcome,
        )
        try:
            fresh, _, _ = program_for(task)
            row["label"], row["calls"] = replay(fresh, events)
            del fresh
            if diagnostics and not counted and not fixture.violates:
                n = sum(any(f.predicate == "Start" for f in e.facts) for e in events)
                sample = {round(i * (n - 1) / (ORBIT_STATES - 1)) for i in range(ORBIT_STATES)}
                row["label_orbits"], row["orbits"] = replay(
                    program_for(task)[0], events, decide=False, sample=sample
                )
                counted = True
            if diagnostics and (fixture.violates or admissible < RENAMED_ADMISSIBLE):
                admissible += not fixture.violates
                other = program_for(task)[0]
                names, row["renamed"] = renamed(other, events)
                row["renamed_label"], calls = replay(other, names)
                del other
                keep = ("decision", "visited", "solved", "winning")
                row["renamed_same_decisions"] = [c["decision"] for c in calls] == [
                    c["decision"] for c in row["calls"]
                ]
                row["renamed_same_counters"] = [{k: c[k] for k in keep} for c in calls] == [
                    {k: c[k] for k in keep} for c in row["calls"]
                ]
        except (SynthesisError, ProfileInvariantError, ValueError) as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:300]
        record["fixtures"][fixture.fixture_id] = row
    return record


def classify(program, events):
    """`accepted`, or (`outside_model`, the event index, the operation and the reason)."""
    trace = Trace(program.signature, configured_constants=program.configured)
    pending = {}
    index = 0
    while index < len(events):
        event = events[index]
        start = next((f for f in event.facts if f.predicate == "Start"), None)
        if start is not None:
            call, operation, _task = start.arguments
            pending[call] = operation.value
            if operation.value == "finish_task":
                # The closure's three events, as synthesis_audit.replay accepts them: no tool outcome is observed.
                for item in events[index : index + 3]:
                    trace = trace.append(item)
                index += 3
                continue
            trace = trace.append(event)
        elif any(f.predicate == "BeginTask" for f in event.facts):
            trace = trace.append(event)
        else:
            try:
                program.observe(trace, event)
            except ProfileInvariantError as exc:
                returned = next(
                    (f.arguments[0] for f in event.facts if f.predicate in ("Return", "Fail")), None
                )
                program.halted = False
                return "outside_model", index, pending.get(returned, None), str(exc)[:300]
            trace = trace.append(event)
        index += 1
    return "accepted", None, None, None


def corrupted(events):
    """A known positive: the trajectory with its first returned result value replaced by one no declaration
    generates, or None when it returns no value."""
    for i, event in enumerate(events):
        values = [
            f for f in event.facts if f.predicate.startswith("Result") and len(f.arguments) == 3
        ]
        if values:
            bad = values[0]
            replaced = GroundFact(
                bad.predicate, (*bad.arguments[:2], Constant(bad.arguments[2].sort, "__outside__"))
            )
            facts = (event.facts - {bad}) | {replaced}
            return [*events[:i], Event(event.event_id, frozenset(facts)), *events[i + 1 :]]
    return None


def coverage(task, events):
    context, _, rules, interpretation = compile_task(task)

    def check(sequence):
        program = compile_synthesis(
            task, context, deploy_rules(rules, InterventionMode.INFORM), interpretation
        )
        return classify(program, sequence)[0]

    bad = corrupted(events)
    return {"original": check(events), "corrupted": check(bad) if bad else None}
