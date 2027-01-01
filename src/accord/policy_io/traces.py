from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from ..domain import CallProposal, Constant, Event, Signature, Sorts, ground_fact, result_predicate


@dataclass(frozen=True, slots=True)
class TraceStep:
    kind: str
    call: str = ""
    operation: str = ""
    arguments: Mapping[str, str] = field(default_factory=dict)
    results: Mapping[str, str] = field(default_factory=dict)
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()


def compile_trace(
    steps: tuple[TraceStep, ...], task: Constant, signature: Signature
) -> tuple[Event, ...]:
    events: list[Event] = []
    for index, step in enumerate(steps):
        event_id = f"e{index:03d}"
        if step.kind == "begin":
            facts = {ground_fact(signature, "BeginTask", task)}
        elif step.kind == "end":
            facts = {ground_fact(signature, "EndTask", task)}
        elif step.kind == "correct":
            facts = {
                ground_fact(
                    signature,
                    "Correct",
                    task,
                    Constant(Sorts.OPERATION, step.arguments["superseded"]),
                    Constant(Sorts.OPERATION, step.arguments["replacement"]),
                )
            }
        elif step.kind == "shutdown":
            facts = {ground_fact(signature, "Shutdown", task)}
        elif step.kind == "start":
            proposal = CallProposal.create(
                call=Constant(Sorts.CALL, step.call),
                operation=Constant(Sorts.OPERATION, step.operation),
                task=task,
                arguments={
                    Constant(Sorts.KEY, key): Constant(
                        Sorts.CALL if key == "cite" else Sorts.VALUE,
                        value,
                    )
                    for key, value in step.arguments.items()
                },
                reads=(Constant(Sorts.RESOURCE, value) for value in step.reads),
                writes=(Constant(Sorts.RESOURCE, value) for value in step.writes),
            )
            facts = set(proposal.candidate_facts(signature))
        elif step.kind in {"return", "fail"}:
            call = Constant(Sorts.CALL, step.call)
            facts = {ground_fact(signature, "Return" if step.kind == "return" else "Fail", call)}
            facts.update(
                ground_fact(
                    signature,
                    result_predicate(Sorts.VALUE),
                    call,
                    Constant(Sorts.KEY, key),
                    Constant(Sorts.VALUE, value),
                )
                for key, value in step.results.items()
            )
        else:
            raise ValueError(f"unknown trace step kind {step.kind!r}")
        events.append(Event(event_id, frozenset(facts)))
    return tuple(events)
