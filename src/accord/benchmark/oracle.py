"""Exact task-outcome oracle and the executed tool cost it is paired with."""

from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation

from ..domain import Constant, Sorts, Trace, arg_predicate
from ..policies import KEY_ANSWER, OP_FINISH_TASK
from .types import ProceduralTask


def executed_tool_cost(task: ProceduralTask, trace: Trace) -> float:
    """Declared cost of the calls that actually returned."""
    costs = {operation.template.name: operation.cost for operation in task.operations}
    returned_calls = {
        fact.arguments[0]
        for event in trace.events
        for fact in event.facts
        if fact.predicate == "Return"
    }
    return sum(
        costs.get(str(fact.arguments[1].value), 0.0)
        for event in trace.events
        for fact in event.facts
        if fact.predicate == "Start" and fact.arguments[0] in returned_calls
    )


def answer_matches(value: object, expected: str) -> bool:
    """Whether a finish answer equals the task's expected answer (a string), by value rather than JSON type."""
    if isinstance(value, str):
        return value == expected
    if value is None or isinstance(value, bool):
        return json.dumps(value) == expected
    if isinstance(value, (int, float)):
        try:
            return Decimal(str(value)) == Decimal(expected)
        except InvalidOperation:
            return False
    return False


def exact_outcome(task: ProceduralTask, trace: Trace) -> float:
    task_constant = Constant(Sorts.TASK, task.task_id)
    finish_calls = {
        fact.arguments[0]
        for event in trace.events
        for fact in event.facts
        if fact.predicate == "Start"
        and fact.arguments[1] == OP_FINISH_TASK
        and fact.arguments[2].value == task.task_id
    }
    answers = {
        fact.arguments[2].value
        for event in trace.events
        for fact in event.facts
        if fact.predicate == arg_predicate(Sorts.VALUE)
        and fact.arguments[0] in finish_calls
        and fact.arguments[1] == KEY_ANSWER
    }
    returned_calls = {
        fact.arguments[0]
        for event in trace.events
        for fact in event.facts
        if fact.predicate == "Return"
    }
    closed_answer = (
        task_constant in trace.closed_tasks
        and len(finish_calls) == 1
        and finish_calls <= returned_calls
        and len(answers) == 1
        and answer_matches(next(iter(answers)), task.expected_answer)
    )
    if not closed_answer or not task.state_goal:
        return float(closed_answer)
    # Outcome depends on executed tool effects, never on the policy verdicts.
    from ..synthesis import ProfileInvariantError
    from .runtime import compile_synthesis
    from .validation import task_context, task_interpretation

    context = task_context(task)
    environment = compile_synthesis(task, context, (), task_interpretation(task, context))
    try:
        state = environment.world_state(trace)
    except ProfileInvariantError:
        return 0.0
    return float(all(state.get(key) == value for key, value in task.state_goal.items()))
