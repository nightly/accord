"""Fixed training references and specification-independent event edit distance."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace

from ..benchmark.oracle import answer_matches
from ..domain import Constant, Sorts, arg_predicate, result_predicate
from ..policies import KEY_ANSWER, OP_FINISH_TASK

# Call is the runtime identity sort of Start/Return/Fail and typed call payloads.
# This declaration is independent of the task's repair profile and policy.
OPAQUE_EVENT_SORTS = frozenset({Sorts.CALL})


def canonical_events(trace, expected_answer: str | None = None) -> tuple[str, ...]:
    """Encode observable fact records."""
    trace = _answers_as_expected(trace, expected_answer)
    calls = {}
    records = []
    for event in trace.events:
        starts = [f.arguments[0] for f in event.facts if f.predicate == "Start"]
        if len(starts) > 1:
            raise ValueError("gold canonicalization requires one Start per event")
        for call in starts:
            calls.setdefault(call, len(calls))
        facts = []
        ordered = sorted(
            event.facts,
            key=lambda fact: (
                fact.predicate,
                json.dumps(
                    [[a.sort, a.value] for a in fact.arguments if a.sort not in OPAQUE_EVENT_SORTS]
                ),
            ),
        )
        for fact in ordered:
            trace.signature.validate_terms(fact.predicate, fact.arguments)
            arguments = []
            for argument in fact.arguments:
                if argument.sort in OPAQUE_EVENT_SORTS:
                    calls.setdefault(argument, len(calls))
                    value = [argument.sort, "opaque", calls[argument]]
                else:
                    value = [argument.sort, type(argument.value).__name__, argument.value]
                arguments.append(value)
            facts.append([fact.predicate, arguments])
        records.append(json.dumps(sorted(facts), separators=(",", ":"), allow_nan=False))
    return tuple(records)


def _answers_as_expected(trace, expected_answer: str | None):
    """`trace` with each finish answer that matches `expected_answer` by value, but is not a string, replaced by the expected string."""
    if expected_answer is None:
        return trace
    finish_calls = {
        fact.arguments[0]
        for event in trace.events
        for fact in event.facts
        if fact.predicate == "Start" and fact.arguments[1] == OP_FINISH_TASK
    }
    answer_predicates = {arg_predicate(Sorts.VALUE), result_predicate(Sorts.VALUE)}

    def retyped(fact):
        if (
            fact.predicate in answer_predicates
            and fact.arguments[0] in finish_calls
            and fact.arguments[1] == KEY_ANSWER
            and not isinstance(fact.arguments[2].value, str)
            and answer_matches(fact.arguments[2].value, expected_answer)
        ):
            return replace(
                fact,
                arguments=(
                    *fact.arguments[:2],
                    Constant(Sorts.VALUE, expected_answer),
                    *fact.arguments[3:],
                ),
            )
        return fact

    events = tuple(
        replace(event, facts=frozenset(map(retyped, event.facts))) for event in trace.events
    )
    if all(new.facts == old.facts for new, old in zip(events, trace.events)):
        return trace
    return replace(trace, events=events)


def edit_distance(left: Sequence, right: Sequence) -> int:
    """Unit insertion/deletion/substitution distance, with linear auxiliary space."""
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, item in enumerate(left, 1):
        current = [i]
        for j, other in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (item != other)))
        previous = current
    return previous[-1]


def gold_similarity(candidate: Sequence, reference: Sequence) -> tuple[int, float]:
    distance = edit_distance(candidate, reference)
    return distance, 1.0 - distance / max(len(candidate), len(reference), 1)


def references(task):
    """The first clean trajectory trains Gold. The second measures sensitivity."""
    from ..benchmark.validation import replay_fixture

    for fixture in sorted(task.gold.admissible_traces, key=lambda f: f.fixture_id):
        if not fixture.violates and fixture.expected_outcome:
            trace, specification, passed, failed, outcome = replay_fixture(task, fixture)
            if outcome and not failed and len(passed) == len(specification.rules):
                yield canonical_events(trace)
