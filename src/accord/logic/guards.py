"""Enumerate quantifier bindings using event guards and the active domain."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from functools import lru_cache
from itertools import product

from ..domain.model import (
    Constant,
    GroundFact,
    PredicateKind,
    Variable,
)
from .syntax import (
    And,
    Atom,
    Exists,
    ForAll,
    Formula,
    Historically,
    Implies,
    Not,
    Once,
    Or,
    Since,
    Yesterday,
)


class GuardedBindings:
    def _guarded_quantifier_assignments(
        self,
        formula: ForAll | Exists,
        position: int,
        valuation: Mapping[Variable, Constant],
    ) -> tuple[Formula, tuple[dict[Variable, Constant], ...]] | None:
        """Restrict safe quantified formulas to bindings from a required event atom.

        Policy formulas are range-restricted but the finite-domain semantics are
        intentionally general.  For a universal implication, assignments that do
        not match a required positive event atom in its premise make the premise
        false.  For an existential conjunction, assignments that do not match a
        required positive event atom cannot satisfy the body.  Joining against the
        current event therefore preserves truth while avoiding a Cartesian product
        over every call, operation, agent, and task in the prefix.
        """

        if not self.guarded_expansion:
            return None
        if isinstance(formula, Exists) and "Start" in self.trace.signature.predicates:
            from .counting import witness_plan

            plan = witness_plan(formula)
            start = self.trace.signature.get("Start")
            if (
                plan is not None
                and start.kind is PredicateKind.EVENT
                and start.argument_sorts == ("Call", "Operation", "Task")
            ):
                body, variables, operations, task, excluded = plan
                if excluded is None or isinstance(excluded, Constant) or excluded in valuation:
                    omitted = (
                        excluded if isinstance(excluded, Constant) else valuation.get(excluded)
                    )
                    calls = {
                        fact.arguments[0]
                        for event in self.trace.events[: position + 1]
                        for fact in event.facts
                        if fact.predicate == "Start"
                        and fact.arguments[1] in operations
                        and fact.arguments[2] == task
                        and fact.arguments[0] != omitted
                    }
                    if len(calls) < len(variables):
                        return body, ()
                    chosen = sorted(calls, key=lambda call: repr(call.value))[: len(variables)]
                    return body, ({**valuation, **dict(zip(variables, chosen, strict=True))},)
        quantifier_type = type(formula)
        variables: list[Variable] = []
        body: Formula = formula
        while isinstance(body, quantifier_type):
            variables.append(body.variable)
            body = body.body

        from .normalization import analysis_normal_form

        recognized = analysis_normal_form(body)
        if isinstance(formula, ForAll):
            if isinstance(body, Implies):
                required = analysis_normal_form(body.premise)
            elif isinstance(recognized, Or):
                # Canonical implication: !a | !b | response. Missing a
                # necessary positive fact of a & b makes this disjunction true.
                premises = tuple(x.operand for x in recognized.operands if isinstance(x, Not))
                if not premises:
                    return None
                required = And(premises)
            else:
                # A positive universal body needs counterexamples too.
                return None
        else:
            required = recognized
        guards = self._required_event_guards(required, (position,), {*variables, *valuation})
        variable_set = set(variables)
        candidates = [
            (atom, positions)
            for atom, positions in guards
            if any(term in variable_set for term in atom.terms if isinstance(term, Variable))
        ]
        if not candidates:
            return None
        candidates.sort(
            key=lambda item: (
                -len(
                    {
                        term
                        for term in item[0].terms
                        if isinstance(term, Variable) and term in variable_set
                    }
                )
            )
        )

        # The quantified variables start unbound, even where an outer binder used the same names.
        partials = {
            self._binding_key({k: v for k, v in valuation.items() if k not in variable_set})
        }
        for guard, positions in candidates:
            next_partials: set[tuple[tuple[Variable, Constant], ...]] = set()
            facts = self._facts_at(guard.predicate, positions)
            for partial_items in partials:
                partial = dict(partial_items)
                for fact in facts:
                    bindings = dict(partial)
                    local: dict[Variable, Constant] = {}
                    matches = True
                    for term, value in zip(guard.terms, fact.arguments, strict=True):
                        if isinstance(term, Constant):
                            matches = term == value
                        elif term in bindings:
                            matches = bindings[term] == value
                        elif term in variable_set:
                            bindings[term] = value
                        elif term in local:
                            matches = local[term] == value
                        else:
                            # Variables introduced by a nested existential are
                            # local to this necessary guard. They constrain a
                            # repeated term within the atom but are deliberately
                            # not leaked into the outer quantifier valuation.
                            local[term] = value
                        if not matches:
                            break
                    if matches:
                        next_partials.add(self._binding_key(bindings))
            partials = next_partials
            if not partials:
                break

        assignments: list[dict[Variable, Constant]] = []
        for partial_items in sorted(
            partials,
            key=lambda items: tuple(
                (variable.uid, value.sort, repr(value.value)) for variable, value in items
            ),
        ):
            partial = dict(partial_items)
            remaining = [variable for variable in variables if variable not in partial]
            domains = [
                self._covered(required, variable, position, partial) for variable in remaining
            ]
            for values in product(*domains):
                assignments.append(
                    {
                        **partial,
                        **dict(zip(remaining, values, strict=True)),
                    }
                )
        return body, tuple(assignments)

    @staticmethod
    def _binding_key(
        bindings: Mapping[Variable, Constant],
    ) -> tuple[tuple[Variable, Constant], ...]:
        return tuple(sorted(bindings.items(), key=lambda item: item[0].uid))

    def _facts_at(
        self,
        predicate: str,
        positions: tuple[int, ...],
    ) -> tuple[GroundFact, ...]:
        indexed = self._event_facts.get(predicate)
        if indexed is None:
            indexed = tuple(
                (position, fact)
                for position, event in enumerate(self.trace.events)
                for fact in event.facts
                if fact.predicate == predicate
            )
            self._event_facts[predicate] = indexed
        allowed = frozenset(positions)
        return tuple(fact for position, fact in indexed if position in allowed)

    def _quantified_domain(
        self,
        formula: ForAll | Exists,
        position: int,
        valuation: Mapping[Variable, Constant],
    ) -> tuple[Constant, ...]:
        """The active domain of the quantified variable, less values that cannot decide it."""
        domain = self._active_domain(formula.variable.sort, position)
        necessary = _necessary_part(formula) if self.guarded_expansion else None
        if necessary is None:
            return domain
        required, rebound = necessary
        outer = {k: v for k, v in valuation.items() if k not in rebound}
        return self._covered(required, formula.variable, position, outer, domain)

    def _covered(self, required, variable, position, valuation, domain=None):
        """`variable`'s active domain at `position`, less the values no event fact lets satisfy
        `required` (see `_quantified_domain`), in the domain's order."""
        if domain is None:
            domain = self._active_domain(variable.sort, position)
        values = self._cover(required, variable, (position,), valuation, {})
        return domain if values is None else tuple(value for value in domain if value in values)

    def _cover(
        self,
        formula: Formula,
        variable: Variable,
        positions: tuple[int, ...],
        valuation: Mapping[Variable, Constant],
        facts: dict,
    ) -> set[Constant] | None:
        """Values of `variable` that some valuation satisfying `formula` at one of `positions` could take, from the event facts it needs."""
        if isinstance(formula, Atom):
            if (
                variable not in formula.terms
                or self.trace.signature.get(formula.predicate).kind is not PredicateKind.EVENT
            ):
                return None
            found = facts.get((formula.predicate, id(positions)))
            if (
                found is None
            ):  # the positions tuple is kept alive with them, so its id is not reused
                found = facts[formula.predicate, id(positions)] = (
                    positions,
                    self._facts_at(formula.predicate, positions),
                )
            values = set()
            for fact in found[1]:
                bound, local = {}, {}
                for term, value in zip(formula.terms, fact.arguments, strict=True):
                    if isinstance(term, Constant):
                        expected = term
                    elif term == variable:
                        expected = bound.setdefault(variable, value)
                    elif term in valuation:
                        expected = valuation[term]
                    else:
                        expected = local.setdefault(term, value)
                    if expected != value:
                        break
                else:
                    values.add(bound[variable])
            return values
        if isinstance(formula, And):
            covers = [
                cover
                for cover in (
                    self._cover(x, variable, positions, valuation, facts) for x in formula.operands
                )
                if cover is not None
            ]
            return set.intersection(*covers) if covers else None
        if isinstance(formula, Or):
            values = set()
            for operand in formula.operands:
                cover = self._cover(operand, variable, positions, valuation, facts)
                if cover is None:
                    return None
                values |= cover
            return values
        if isinstance(formula, Exists):
            if formula.variable == variable:
                return None
            inner = {k: v for k, v in valuation.items() if k != formula.variable}
            return self._cover(formula.body, variable, positions, inner, facts)
        if isinstance(formula, (Once, Since)):
            past = tuple(range(max(positions, default=-1) + 1))
            operand = formula.operand if isinstance(formula, Once) else formula.right
            return self._cover(operand, variable, past, valuation, facts)
        if isinstance(formula, Historically):
            return self._cover(formula.operand, variable, positions, valuation, facts)
        if isinstance(formula, Yesterday):
            previous = tuple(sorted({p - 1 for p in positions if p > 0}))
            return self._cover(formula.operand, variable, previous, valuation, facts)
        return None

    def _required_event_guards(
        self,
        formula: Formula,
        positions: tuple[int, ...],
        outer: Collection[Variable] = (),
    ) -> tuple[tuple[Atom, tuple[int, ...]], ...]:
        """Find positive event atoms that every satisfying valuation must witness."""
        signature = self.trace.signature
        return tuple(
            (atom, _shifted(positions, steps))
            for atom, steps, rebound in _guard_shape(formula)
            if signature.get(atom.predicate).kind is PredicateKind.EVENT
            and not any(variable in rebound for variable in outer)
        )


@lru_cache(maxsize=4096)
def _necessary_part(formula: ForAll | Exists) -> tuple[Formula, frozenset[Variable]] | None:
    """What an instance of the quantifier needs to decide it (see `_quantified_domain`)."""
    from .normalization import analysis_normal_form

    body, rebound = formula.body, set()
    while isinstance(body, type(formula)):
        if body.variable == formula.variable:
            return None
        rebound.add(body.variable)
        body = body.body
    if isinstance(formula, Exists):
        return analysis_normal_form(body), frozenset(rebound)
    if isinstance(body, Implies):
        return analysis_normal_form(body.premise), frozenset(rebound)
    recognized = analysis_normal_form(body)
    if isinstance(recognized, Or):
        premises = tuple(x.operand for x in recognized.operands if isinstance(x, Not))
        if premises:
            return And(premises), frozenset(rebound)
    return None


@lru_cache(maxsize=8192)
def _guard_shape(formula: Formula) -> tuple[tuple[Atom, tuple[str, ...], frozenset[Variable]], ...]:
    """`Evaluator._required_event_guards` without positions."""
    if isinstance(formula, Atom):
        return ((formula, (), frozenset()),)
    if isinstance(formula, And):
        return tuple(guard for operand in formula.operands for guard in _guard_shape(operand))
    if isinstance(formula, Exists):
        return tuple(
            (atom, steps, rebound | {formula.variable})
            for atom, steps, rebound in _guard_shape(formula.body)
        )
    if isinstance(formula, Historically):
        return _guard_shape(formula.operand)
    if isinstance(formula, (Once, Since, Yesterday)):
        step = "previous" if isinstance(formula, Yesterday) else "once"
        operand = formula.right if isinstance(formula, Since) else formula.operand
        return tuple(
            (atom, (step, *steps), rebound) for atom, steps, rebound in _guard_shape(operand)
        )
    return ()


def _shifted(positions: tuple[int, ...], steps: tuple[str, ...]) -> tuple[int, ...]:
    for step in steps:
        if step == "once":
            positions = tuple(range(max(positions, default=-1) + 1))
        else:
            positions = tuple(sorted({position - 1 for position in positions if position > 0}))
    return positions
