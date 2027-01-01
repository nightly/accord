"""Structural certificates for distinct historical Start witnesses."""

from functools import lru_cache
from itertools import combinations

from ..domain import Constant, Sorts, Variable
from .syntax import Always, And, Atom, Equals, Exists, ForAll, Implies, Not, Once, Or


def _conjuncts(formula):
    if isinstance(formula, And):
        return tuple(part for child in formula.operands for part in _conjuncts(child))
    return (formula,)


def _start_group(formula):
    """A union of Start operations for exactly one call and task."""
    if isinstance(formula, Atom) and formula.predicate == "Start" and len(formula.terms) == 3:
        call, operation, task = formula.terms
        if isinstance(operation, Constant) and operation.sort == Sorts.OPERATION:
            return call, frozenset({operation}), task
    if isinstance(formula, Or):
        groups = [_start_group(child) for child in formula.operands]
        if groups and all(group is not None for group in groups):
            call, _, task = groups[0]
            if all(group[0] == call and group[2] == task for group in groups):
                return call, frozenset(op for group in groups for op in group[1]), task
    return None


def _witnesses(formula, task, current=None):
    variables = []
    while isinstance(formula, Exists):
        variables.append(formula.variable)
        formula = formula.body
    if (
        not variables
        or len(variables) > 32
        or any(not isinstance(v, Variable) or v.sort != Sorts.CALL for v in variables)
        or len(set(variables)) != len(variables)
        or current in variables
    ):
        return None
    operations, seen, unequal = set(), set(), set()
    for part in _conjuncts(formula):
        if isinstance(part, Once):
            group = _start_group(part.operand)
            if group is None:
                return None
            call, selected, scope = group
            if call not in variables or scope != task:
                return None
            operations.add(selected)
            seen.add(call)
        elif isinstance(part, Not) and isinstance(part.operand, Equals):
            unequal.add(frozenset((part.operand.left, part.operand.right)))
        else:
            return None
    all_variables = variables + ([current] if current is not None else [])
    required = {frozenset(pair) for pair in combinations(all_variables, 2)}
    if seen != set(variables) or len(operations) != 1 or unequal != required:
        return None
    return next(iter(operations)), len(variables)


def recognize(formula, task):
    if not isinstance(formula, Always):
        return None
    body = formula.operand
    if isinstance(body, ForAll) and isinstance(body.body, Implies):
        current, implication = body.variable, body.body
        if not isinstance(current, Variable) or current.sort != Sorts.CALL:
            return None
        if not isinstance(implication.consequence, Not):
            return None
        witness = _witnesses(implication.consequence.operand, task, current)
        if witness is None:
            return None
        operations, count = witness
        if len(operations) != 1:
            return None
        operation = next(iter(operations))
        if implication.premise != Atom("Start", (current, operation, task)):
            return None
        return operation, "maximum", count
    if isinstance(body, Implies) and body.premise == Atom("EndTask", (task,)):
        witness = _witnesses(body.consequence, task)
        if witness is not None and len(witness[0]) == 1:
            return next(iter(witness[0])), "minimum", witness[1]
    return None


@lru_cache(maxsize=1024)
def witness_plan(formula):
    """Recognize an existential count, optionally excluding one bound call."""
    variables = []
    body = formula
    while isinstance(body, Exists):
        variables.append(body.variable)
        body = body.body
    if not variables:
        return None
    extras = {
        term
        for part in _conjuncts(body)
        if isinstance(part, Not) and isinstance(part.operand, Equals)
        for term in (part.operand.left, part.operand.right)
        if term not in variables
    }
    if len(extras) > 1:
        return None
    excluded = next(iter(extras), None)
    if excluded is not None and (
        not isinstance(excluded, (Variable, Constant)) or excluded.sort != Sorts.CALL
    ):
        return None
    for part in _conjuncts(body):
        group = _start_group(part.operand) if isinstance(part, Once) else None
        if group is not None:
            task = group[2]
            if not isinstance(task, Constant) or task.sort != Sorts.TASK:
                return None
            recognized = _witnesses(formula, task, excluded)
            if recognized is not None:
                operations, _count = recognized
                return body, tuple(variables), operations, task, excluded
    return None
