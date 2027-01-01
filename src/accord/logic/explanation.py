"""Choose witnesses and counterexamples for observed-prefix evaluation."""

from __future__ import annotations

from collections.abc import Mapping

from ..domain.model import (
    Constant,
    GroundFact,
    Variable,
)
from .syntax import (
    Always,
    And,
    Atom,
    BoundedAlways,
    BoundedEventually,
    BoundedOnce,
    BoundedUntil,
    Equals,
    Eventually,
    Exists,
    ForAll,
    Formula,
    Historically,
    Implies,
    Next,
    Not,
    Once,
    Or,
    Release,
    Since,
    Triggered,
    Truth,
    Until,
    WeakNext,
    WeakUntil,
    WeakYesterday,
    Yesterday,
)
from .verdict import EvaluationResult


class Explanation:
    def _explain_true(
        self,
        formula: Formula,
        position: int,
        valuation: Mapping[Variable, Constant],
    ) -> EvaluationResult:
        """Select a deterministic witness for a formula known to be true."""

        if isinstance(
            formula,
            (
                WeakUntil,
                WeakYesterday,
                Triggered,
                BoundedEventually,
                BoundedAlways,
                BoundedUntil,
                BoundedOnce,
            ),
        ):
            return EvaluationResult(
                True,
                position,
                valuation,
                (self.trace.event(position).event_id,),
                "bounded/dual temporal evaluation at observed position",
            )
        event_id = self.trace.event(position).event_id
        if isinstance(formula, Truth):
            return EvaluationResult(True, position, valuation, (event_id,), "encountered ⊤")
        if isinstance(formula, Atom):
            resolved = tuple(self._resolve(term, valuation) for term in formula.terms)
            return EvaluationResult(
                True,
                position,
                valuation,
                (event_id,),
                f"fact {GroundFact(formula.predicate, resolved)} holds at event {event_id}",
            )
        if isinstance(formula, Equals):
            left = self._resolve(formula.left, valuation)
            return EvaluationResult(
                True,
                position,
                valuation,
                (event_id,),
                f"equality holds with value {left}",
            )
        if isinstance(formula, Not):
            return EvaluationResult(
                True,
                position,
                valuation,
                (event_id,),
                f"operand is false at event {event_id}",
            )
        if isinstance(formula, And):
            witnesses = [self._explain_true(item, position, valuation) for item in formula.operands]
            ids: list[str] = []
            merged = dict(valuation)
            for witness in witnesses:
                merged.update(witness.valuation)
                for identifier in witness.event_ids:
                    if identifier not in ids:
                        ids.append(identifier)
            return EvaluationResult(
                True,
                position,
                merged,
                tuple(ids) or (event_id,),
                "all conjuncts hold",
            )
        if isinstance(formula, Or):
            for item in formula.operands:
                if self._eval(item, position, valuation):
                    return self._explain_true(item, position, valuation)
        if isinstance(formula, Implies):
            if not self._eval(formula.premise, position, valuation):
                return EvaluationResult(
                    True,
                    position,
                    valuation,
                    (event_id,),
                    "implication holds because its premise is false",
                )
            return self._explain_true(formula.consequence, position, valuation)
        if isinstance(formula, Next):
            return self._explain_true(formula.operand, position + 1, valuation)
        if isinstance(formula, WeakNext):
            if position + 1 >= len(self.trace):
                return EvaluationResult(
                    True,
                    position,
                    valuation,
                    (event_id,),
                    "weak next holds at the final position",
                )
            return self._explain_true(formula.operand, position + 1, valuation)
        if isinstance(formula, Eventually):
            for future in range(position, len(self.trace)):
                if self._eval(formula.operand, future, valuation):
                    return self._explain_true(formula.operand, future, valuation)
        if isinstance(formula, Always):
            ids = tuple(event.event_id for event in self.trace.events[position:])
            return EvaluationResult(
                True,
                position,
                valuation,
                ids,
                "global condition holds on the complete suffix",
            )
        if isinstance(formula, Until):
            for endpoint in range(position, len(self.trace)):
                if self._eval(formula.right, endpoint, valuation) and all(
                    self._eval(formula.left, middle, valuation)
                    for middle in range(position, endpoint)
                ):
                    ids = tuple(
                        event.event_id for event in self.trace.events[position : endpoint + 1]
                    )
                    return EvaluationResult(
                        True,
                        endpoint,
                        valuation,
                        ids,
                        f"until endpoint occurs at position {endpoint}",
                    )
        if isinstance(formula, Release):
            ids = tuple(event.event_id for event in self.trace.events[position:])
            return EvaluationResult(
                True,
                position,
                valuation,
                ids,
                "release condition holds on the remaining suffix",
            )
        if isinstance(formula, Yesterday):
            return self._explain_true(formula.operand, position - 1, valuation)
        if isinstance(formula, Once):
            for past in range(position, -1, -1):
                if self._eval(formula.operand, past, valuation):
                    return self._explain_true(formula.operand, past, valuation)
        if isinstance(formula, Historically):
            ids = tuple(event.event_id for event in self.trace.events[: position + 1])
            return EvaluationResult(
                True,
                position,
                valuation,
                ids,
                "historical condition holds on the complete prefix",
            )
        if isinstance(formula, Since):
            for start in range(position, -1, -1):
                if self._eval(formula.right, start, valuation) and all(
                    self._eval(formula.left, middle, valuation)
                    for middle in range(start + 1, position + 1)
                ):
                    ids = tuple(event.event_id for event in self.trace.events[start : position + 1])
                    return EvaluationResult(
                        True,
                        start,
                        valuation,
                        ids,
                        f"since witness begins at position {start}",
                    )
        if isinstance(formula, ForAll):
            return EvaluationResult(
                True,
                position,
                valuation,
                (event_id,),
                f"all {formula.variable.sort} active-domain instances satisfy the body",
            )
        if isinstance(formula, Exists):
            guarded = self._guarded_quantifier_assignments(
                formula,
                position,
                valuation,
            )
            if guarded is not None:
                body, assignments = guarded
                for child_env in assignments:
                    if self._eval(body, position, child_env):
                        return self._explain_true(body, position, child_env)
            else:
                for value in self._quantified_domain(formula, position, valuation):
                    child_env = {**valuation, formula.variable: value}
                    if self._eval(formula.body, position, child_env):
                        return self._explain_true(formula.body, position, child_env)
        return EvaluationResult(
            True,
            position,
            valuation,
            (event_id,),
            f"formula holds at event {event_id}: {formula}",
        )

    def _explain_false(
        self,
        formula: Formula,
        position: int,
        valuation: Mapping[Variable, Constant],
    ) -> EvaluationResult:
        if isinstance(
            formula,
            (
                WeakUntil,
                WeakYesterday,
                Triggered,
                BoundedEventually,
                BoundedAlways,
                BoundedUntil,
                BoundedOnce,
            ),
        ):
            return EvaluationResult(
                False,
                position,
                valuation,
                (self.trace.event(position).event_id,),
                "bounded/dual temporal evaluation at observed position",
            )
        event_id = self.trace.event(position).event_id

        if isinstance(formula, Truth):
            return EvaluationResult(False, position, valuation, (event_id,), "encountered ⊥")

        if isinstance(formula, Atom):
            resolved = tuple(self._resolve(term, valuation) for term in formula.terms)
            return EvaluationResult(
                False,
                position,
                valuation,
                (event_id,),
                (
                    f"required fact {GroundFact(formula.predicate, resolved)} "
                    f"is false at event {event_id}"
                ),
            )

        if isinstance(formula, Equals):
            left = self._resolve(formula.left, valuation)
            right = self._resolve(formula.right, valuation)
            return EvaluationResult(
                False,
                position,
                valuation,
                (event_id,),
                f"equality failed: {left} != {right}",
            )

        if isinstance(formula, Not):
            witness = self._explain_true(formula.operand, position, valuation)
            return EvaluationResult(
                False,
                witness.position,
                witness.valuation,
                witness.event_ids,
                f"negated formula held: {witness.message}",
            )

        if isinstance(formula, And):
            for operand in formula.operands:
                if not self._eval(operand, position, valuation):
                    return self._explain_false(operand, position, valuation)

        if isinstance(formula, Or):
            return EvaluationResult(
                False,
                position,
                valuation,
                (event_id,),
                f"every disjunct was false at event {event_id}",
            )

        if (
            isinstance(formula, Implies)
            and self._eval(formula.premise, position, valuation)
            and not self._eval(formula.consequence, position, valuation)
        ):
            child = self._explain_false(formula.consequence, position, valuation)
            return EvaluationResult(
                False,
                child.position,
                child.valuation,
                child.event_ids,
                f"implication premise held, but consequence failed: {child.message}",
            )

        if isinstance(formula, Next):
            if position + 1 >= len(self.trace):
                return EvaluationResult(
                    False,
                    position,
                    valuation,
                    (event_id,),
                    "strong next is false at the final trace position",
                )
            return self._explain_false(formula.operand, position + 1, valuation)

        if isinstance(formula, WeakNext):
            return self._explain_false(formula.operand, position + 1, valuation)

        if isinstance(formula, Eventually):
            ids = tuple(event.event_id for event in self.trace.events[position:])
            return EvaluationResult(
                False,
                position,
                valuation,
                ids,
                f"eventuality was never satisfied from position {position} to trace end",
            )

        if isinstance(formula, Always):
            for future in range(position, len(self.trace)):
                if not self._eval(formula.operand, future, valuation):
                    child = self._explain_false(formula.operand, future, valuation)
                    return EvaluationResult(
                        False,
                        child.position,
                        child.valuation,
                        child.event_ids,
                        f"global condition failed: {child.message}",
                    )

        if isinstance(formula, Until):
            ids = tuple(event.event_id for event in self.trace.events[position:])
            return EvaluationResult(
                False,
                position,
                valuation,
                ids,
                "until condition had no endpoint with a valid left prefix",
            )

        if isinstance(formula, Release):
            ids = tuple(event.event_id for event in self.trace.events[position:])
            return EvaluationResult(
                False,
                position,
                valuation,
                ids,
                "release condition failed on the remaining suffix",
            )

        if isinstance(formula, Yesterday):
            if position == 0:
                return EvaluationResult(
                    False,
                    position,
                    valuation,
                    (event_id,),
                    "yesterday is false at the first trace position",
                )
            return self._explain_false(formula.operand, position - 1, valuation)

        if isinstance(formula, Once):
            ids = tuple(event.event_id for event in self.trace.events[: position + 1])
            return EvaluationResult(
                False,
                position,
                valuation,
                ids,
                "past eventuality never held up to the current position",
            )

        if isinstance(formula, Historically):
            for past in range(position + 1):
                if not self._eval(formula.operand, past, valuation):
                    child = self._explain_false(formula.operand, past, valuation)
                    return EvaluationResult(
                        False,
                        child.position,
                        child.valuation,
                        child.event_ids,
                        f"historical condition failed: {child.message}",
                    )

        if isinstance(formula, Since):
            ids = tuple(event.event_id for event in self.trace.events[: position + 1])
            return EvaluationResult(
                False,
                position,
                valuation,
                ids,
                "since condition had no valid past witness",
            )

        if isinstance(formula, ForAll):
            guarded = self._guarded_quantifier_assignments(
                formula,
                position,
                valuation,
            )
            if guarded is not None:
                body, assignments = guarded
                for child_env in assignments:
                    if not self._eval(body, position, child_env):
                        child = self._explain_false(body, position, child_env)
                        return EvaluationResult(
                            False,
                            child.position,
                            child.valuation,
                            child.event_ids,
                            f"guarded universal instance failed: {child.message}",
                        )
            else:
                for value in self._quantified_domain(formula, position, valuation):
                    child_env = {**valuation, formula.variable: value}
                    if not self._eval(formula.body, position, child_env):
                        child = self._explain_false(formula.body, position, child_env)
                        return EvaluationResult(
                            False,
                            child.position,
                            child.valuation,
                            child.event_ids,
                            f"universal instance {formula.variable.name}={value.value!r} failed: "
                            f"{child.message}",
                        )

        if isinstance(formula, Exists):
            domain = self._active_domain(formula.variable.sort, position)
            return EvaluationResult(
                False,
                position,
                valuation,
                (event_id,),
                f"no {formula.variable.sort} value in the active domain "
                f"satisfied existential {formula.variable.name} (domain size={len(domain)})",
            )

        # The formula was known to be false, so reaching here means only that a
        # more specific explanation is unavailable.
        return EvaluationResult(
            False,
            position,
            valuation,
            (event_id,),
            f"formula failed at event {event_id}: {formula}",
        )
