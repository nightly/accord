"""Violated ground obligations."""

from __future__ import annotations

from collections.abc import Iterable

from ..domain import Constant, Sorts, Trace
from ..logic.semantics import Evaluator
from ..logic.syntax import Always, ForAll, Formula, Implies, forall, free_variables, substitute

# Whether each measure version also splits guarded end-of-task duties.
MEASURE_VERSIONS = {"violated-instance-count-v1": False, "violated-instance-count-v2": True}


def _leading_forall(formula: Formula) -> tuple[list, Formula]:
    variables = []
    while isinstance(formula, ForAll):
        variables.append(formula.variable)
        formula = formula.body
    return variables, formula


def rule_instances(
    formula: Formula, values: Iterable[Constant], *, split_guarded: bool = True
) -> list[tuple[str, Formula]]:
    """Instance rules of `formula`, labelled by the substituted Value."""

    if not isinstance(formula, Always):
        return [("<rule>", formula)]
    guard = None
    variables, body = _leading_forall(formula.operand)
    if not variables and split_guarded and isinstance(body, Implies):
        guard, (variables, body) = body.premise, _leading_forall(body.consequence)
    bound = free_variables(guard) if guard is not None else frozenset()
    chosen = next((v for v in variables if v.sort == Sorts.VALUE and v not in bound), None)
    if chosen is None or not isinstance(body, Implies):
        return [("<rule>", formula)]
    rest = [v for v in variables if v != chosen]

    def instance(value: Constant) -> Formula:
        ground = forall(rest, substitute(body, {chosen: value}))
        return Always(ground if guard is None else Implies(guard, ground))

    ordered = sorted((c for c in values if c.sort == Sorts.VALUE), key=lambda c: str(c.value))
    return [(str(value.value), instance(value)) for value in ordered]


def violated_instances(
    trace: Trace, rules, interpretation, *, version: str = "violated-instance-count-v2"
) -> dict[str, int]:
    """Number of violated instances of each weighted rule on a closed history."""

    split_guarded = MEASURE_VERSIONS[version]
    evaluator = Evaluator(trace, interpretation)
    values = trace.active_domain(Sorts.VALUE, len(trace) - 1, interpretation.constants)
    return {
        rule.rule_id: sum(
            not evaluator.check(instance)
            for _label, instance in rule_instances(
                rule.formula, values, split_guarded=split_guarded
            )
        )
        for rule in rules
    }
