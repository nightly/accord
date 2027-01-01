"""Compile the observable policies and replay labelled task histories."""

from __future__ import annotations

from ..domain import Constant, Interpretation, Sorts, Trace, core_signature, ground_fact
from ..evaluation import evaluate_rules
from ..logic import Verdict
from ..policy_io import (
    OperationTemplate,
    PolicyContext,
    compile_candidate,
    compile_trace,
)
from ..runtime import (
    ResponsePolicy,
    admit_rule,
)
from .oracle import exact_outcome
from .types import ProceduralTask


def task_context(task: ProceduralTask) -> PolicyContext:
    signature = core_signature()
    task_constant = Constant(Sorts.TASK, task.task_id)
    resources = tuple(Constant(Sorts.RESOURCE, value) for value in task.resources)
    operations = tuple(
        OperationTemplate(
            operation.template.name,
            operation.template.argument_sorts,
            operation.template.result_sorts,
            operation.description,
        )
        for operation in task.operations
    ) + (
        OperationTemplate(
            "finish_task",
            {"answer": Sorts.VALUE, "cite": Sorts.CALL},
            {"answer": Sorts.VALUE},
            "Submit the final answer and optionally cite a completed source call.",
        ),
    )
    return PolicyContext(
        task_constant,
        operations,
        resources,
        signature,
        (
            task_constant,
            *resources,
            *(Constant(Sorts.VALUE, value) for value in task.configured_inputs),
            *(Constant(Sorts.OPERATION, operation.name) for operation in operations),
            *task.public_constants,
            Constant(Sorts.KEY, "reads"),
            Constant(Sorts.KEY, "writes"),
        ),
    )


def task_interpretation(task: ProceduralTask, context: PolicyContext) -> Interpretation:
    facts = [
        ground_fact(
            context.signature,
            "Authorized",
            Constant(Sorts.OPERATION, operation),
            context.task,
        )
        for operation in task.authorized_operations
    ]
    facts.extend(
        ground_fact(
            context.signature,
            "ConfiguredInput",
            Constant(Sorts.VALUE, value),
            context.task,
        )
        for value in task.configured_inputs
    )
    return Interpretation(facts)


def compile_task(
    task: ProceduralTask, response: ResponsePolicy = ResponsePolicy.BLOCK, *, backend=None
):
    context = task_context(task)
    specification = compile_candidate(task.gold.candidate, context)
    rules = []
    for rule in specification.rules:
        metadata = task.gold.rule_metadata[rule.rule_id]
        try:
            preferred = metadata["checker"]
        except KeyError as exc:
            raise ValueError(f"missing checker metadata for rule {rule.rule_id}") from exc
        rules.append(
            admit_rule(
                rule,
                context.task,
                context.signature,
                response=response,
                preferred=str(preferred) if backend == "reference" else backend,
            )
        )
    return context, specification, tuple(rules), task_interpretation(task, context)


def replay_fixture(task: ProceduralTask, fixture):
    context, specification, rules, interpretation = compile_task(task)
    events = compile_trace(fixture.steps, context.task, context.signature)
    trace = Trace(context.signature, events, frozenset(context.configured_constants))
    outcomes = evaluate_rules(trace, rules, interpretation, task=context.task)
    passed = {outcome.rule_id for outcome in outcomes if outcome.result.verdict is Verdict.TRUE}
    failed = {outcome.rule_id for outcome in outcomes if outcome.result.verdict is Verdict.FALSE}
    return trace, specification, passed, failed, exact_outcome(task, trace)
