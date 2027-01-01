"""Range-guarded FO safety formulas over current register observations.

A slot named ``item`` exposes ``item(x)`` exactly while it holds x. Every
quantified variable must have a positive slot guard. Consequently identities
absent from all slots cannot affect truth, even in an expanding semantic domain.
"""

from itertools import product

from ..domain import Constant, Variable
from ..logic.syntax import Always, And, Atom, Equals, ForAll, Implies, Not, Or, Truth
from .game import SynthesisError


def admit_slot_formula(formula, slots, distinguished):
    if not isinstance(formula, Always):
        raise SynthesisError("register safety requires G of a guarded local formula")
    body, variables = formula.operand, []
    while isinstance(body, ForAll):
        variables.append(body.variable)
        body = body.body
    if variables:
        if not isinstance(body, Implies):
            raise SynthesisError("register quantifiers require positive slot guards")
        guards = body.premise.operands if isinstance(body.premise, And) else (body.premise,)
        guarded = {
            g.terms[0]
            for g in guards
            if isinstance(g, Atom) and g.predicate in slots and len(g.terms) == 1
        }
        if not set(variables) <= guarded:
            raise SynthesisError("every quantified variable needs a positive slot guard")

    def check(node):
        if isinstance(node, Atom):
            if (
                node.predicate not in slots
                or len(node.terms) != 1
                or node.terms[0].sort != slots[node.predicate]
            ):
                raise SynthesisError("register atoms must name a typed occupied slot")
            terms = node.terms
        elif isinstance(node, Equals):
            terms = (node.left, node.right)
        elif isinstance(node, (And, Or)):
            for child in node.operands:
                check(child)
            return
        elif isinstance(node, Not):
            check(node.operand)
            return
        elif isinstance(node, Implies):
            check(node.premise)
            check(node.consequence)
            return
        elif isinstance(node, Truth):
            return
        else:
            raise SynthesisError(
                "register safety excludes historical, future, and unguarded quantifier dependence"
            )
        for term in terms:
            if isinstance(term, Variable) and term not in variables:
                raise SynthesisError("unbound register-policy variable")
            if isinstance(term, Constant) and term not in distinguished:
                raise SynthesisError("register-policy constants must be distinguished")

    check(body)
    return tuple(variables), body


def holds_slot_formula(compiled, registers, distinguished):
    variables, body = compiled
    values = set(registers.values()) | set(distinguished)
    for binding in product(*([c for c in values if c.sort == v.sort] for v in variables)):
        env = dict(zip(variables, binding, strict=True))

        def term(value, env=env):
            return env[value] if isinstance(value, Variable) else value

        def evaluate(node):
            if isinstance(node, Truth):
                return node.value
            if isinstance(node, Atom):
                return registers.get(node.predicate) == term(node.terms[0])
            if isinstance(node, Equals):
                return term(node.left) == term(node.right)
            if isinstance(node, Not):
                return not evaluate(node.operand)
            if isinstance(node, And):
                return all(evaluate(child) for child in node.operands)
            if isinstance(node, Or):
                return any(evaluate(child) for child in node.operands)
            if isinstance(node, Implies):
                return not evaluate(node.premise) or evaluate(node.consequence)
            raise AssertionError(type(node))

        if not evaluate(body):
            return False
    return True
