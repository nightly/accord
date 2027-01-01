"""Immutable observation indexes and streaming history-evaluable circuits."""

from bisect import bisect_left
from dataclasses import dataclass, field
from functools import lru_cache

from immutables import Map

from ..domain import Constant, GroundFact, Interpretation, PredicateKind
from ..persistent import EMPTY_JOURNAL
from .semantics import Evaluator
from .syntax import (
    And,
    Atom,
    BoundedOnce,
    Exists,
    Historically,
    Not,
    Once,
    Or,
    Since,
    Triggered,
    WeakYesterday,
    Yesterday,
    free_variables,
    is_past_formula,
    substitute,
)
from .verdict import EvaluationResult


def frozen(mapping):
    return mapping if isinstance(mapping, Map) else Map(mapping)


@dataclass(frozen=True)
class TraceIndex:
    position: int = -1
    introductions: Map = field(default_factory=Map)
    first_seen: Map = field(default_factory=Map)
    current: Map = field(default_factory=Map)
    history: Map = field(default_factory=Map)
    call_to_task: Map = field(default_factory=Map)
    rigid: Map = field(default_factory=Map)
    # Positive atomic past relations: first, latest and current consecutive run.
    occurrences: Map = field(default_factory=Map)
    configuration: object = None

    def active_domain(self, sort, position):
        return tuple(
            sorted(
                (c for p, c in self.introductions.get(sort, ()) if p <= position),
                key=lambda c: (repr(c.value), c.sort),
            )
        )

    def step(self, event, configured=(), interpretation=None):
        interpretation = interpretation or Interpretation()
        configuration = (
            frozenset(configured),
            interpretation.facts,
            tuple(sorted(interpretation._handlers.items())),
        )
        if self.configuration is not None and configuration != self.configuration:
            raise ValueError("observation context configuration changed")
        introductions, seen = self.introductions, self.first_seen
        current, history, owners = {}, self.history, self.call_to_task
        occurrences, rigid = self.occurrences, self.rigid
        position = self.position + 1

        def introduce(c, when):
            nonlocal introductions, seen
            if c not in seen:
                seen = seen.set(c, when)
                introductions = introductions.set(
                    c.sort, introductions.get(c.sort, EMPTY_JOURNAL).append((when, c))
                )

        if self.configuration is None:
            for c in (*configured, *interpretation.constants):
                introduce(c, -1)
            for fact in interpretation.facts:
                rigid = rigid.set(fact.predicate, rigid.get(fact.predicate, ()) + (fact,))
        for fact in event.facts:
            current.setdefault(fact.predicate, []).append(fact)
            for c in fact.arguments:
                introduce(c, position)
            if fact.predicate == "Start":
                owners = owners.set(fact.arguments[0], fact.arguments[2])
            previous = occurrences.get(fact)
            first = previous[0] if previous else position
            run = previous[2] + 1 if previous and previous[1] == position - 1 else 1
            occurrences = occurrences.set(fact, (first, position, run))
        for predicate, facts in current.items():
            history = history.set(
                predicate, history.get(predicate, EMPTY_JOURNAL).append((position, tuple(facts)))
            )
        return TraceIndex(
            position,
            introductions,
            seen,
            frozen({p: tuple(v) for p, v in current.items()}),
            history,
            owners,
            rigid,
            occurrences,
            configuration,
        )


@lru_cache(maxsize=65536)
def exists_pattern(formula):
    """`(d, anchor, clauses)` when `formula` is `∃d. ⋀ clauses`, else None.

    Each clause is a disjunction of literals `(atom, once, positive)`: an atom whose only
    variable is d, under O when `once`, negated unless `positive`. `anchor` is a positive atom
    without O that forms a clause by itself, and binds d. "A call of op returned these
    values" is `∃d. Return(d) ∧ O Start(d, op, task) ∧ Result_Value(d, key, value) ∧ ...`,
    with alternatives as disjunctions and absent values negated.
    """
    if not isinstance(formula, Exists):
        return None
    variable, pending, clauses = formula.variable, [formula.body], []
    while pending:
        conjunct = pending.pop()
        if isinstance(conjunct, And):
            pending.extend(reversed(conjunct.operands))
            continue
        literals, clause = [conjunct], []
        while literals:
            literal = literals.pop()
            if isinstance(literal, Or):
                literals.extend(reversed(literal.operands))
                continue
            positive = not isinstance(literal, Not)
            inner = literal if positive else literal.operand
            once = isinstance(inner, Once)
            atom = inner.operand if once else inner
            if not isinstance(atom, Atom) or variable not in atom.terms:
                return None
            if any(term != variable and not isinstance(term, Constant) for term in atom.terms):
                return None
            clause.append((atom, once, positive))
        clauses.append(tuple(clause))
    anchor = next((c[0][0] for c in clauses if len(c) == 1 and not c[0][1] and c[0][2]), None)
    return (variable, anchor, tuple(clauses)) if anchor is not None else None


def _conjuncts(formula):
    return (
        [c for operand in formula.operands for c in _conjuncts(operand)]
        if isinstance(formula, And)
        else [formula]
    )


@lru_cache(maxsize=65536)
def branched_pattern(formula):
    """The branches `((E1, (P11, ...)), ...)` of `O ∃d."""
    if not isinstance(formula, Once) or not isinstance(formula.operand, Exists):
        return None
    variable, conjuncts = formula.operand.variable, _conjuncts(formula.operand.body)
    splits = [
        c
        for c in conjuncts
        if isinstance(c, Or)
        and any(variable not in free_variables(p) for b in c.operands for p in _conjuncts(b))
    ]
    if len(splits) != 1:
        return None
    shared = tuple(c for c in conjuncts if c is not splits[0])
    branches = []
    for branch in splits[0].operands:
        parts = _conjuncts(branch)
        inner = tuple(
            exists_pattern(p.operand) if isinstance(p, Once) else None
            for p in parts
            if variable not in free_variables(p)
        )
        flat = exists_pattern(
            Exists(variable, And((*shared, *(p for p in parts if variable in free_variables(p)))))
        )
        if flat is None or None in inner:
            return None
        branches.append((flat, inner))
    return tuple(branches)


@lru_cache(maxsize=65536)
def call_pattern(formula):
    """`("once", pattern)` for `O E`, `("since", right, lefts)` for `¬(L1 ∨ ... ∨ Ln) S R`
    (each of E, R and Li an `exists_pattern`), `("branches", branches)` for a `branched_pattern`,
    else None. The shield seeds all three forms."""
    if isinstance(formula, Once):
        pattern = exists_pattern(formula.operand)
        if pattern is not None:
            return "once", pattern
        branches = branched_pattern(formula)
        return None if branches is None else ("branches", branches)
    if not isinstance(formula, Since) or not isinstance(formula.left, Not):
        return None
    right, pending, lefts = exists_pattern(formula.right), [formula.left.operand], []
    while pending:
        part = pending.pop()
        if isinstance(part, Or):
            pending.extend(reversed(part.operands))
        else:
            lefts.append(exists_pattern(part))
    if right is None or any(left is None for left in lefts):
        return None
    return "since", right, tuple(lefts)


@lru_cache(maxsize=65536)
def _free_order(formula):
    return tuple(free_variables(formula))


@lru_cache(maxsize=65536)
def _grounded(formula, variables, values):
    return substitute(
        formula, {v: c for v, c in zip(variables, values, strict=True) if c is not None}
    )


def ground_formula(formula, valuation):
    """`substitute(formula, valuation)`, shared between calls with the same values for `formula`'s free variables (the only entries `substitute` reads)."""
    variables = _free_order(formula)
    return _grounded(formula, variables, tuple(valuation.get(v) for v in variables))


@dataclass(frozen=True)
class PastCircuit:
    values: object = field(default_factory=lambda: frozen({}))
    windows: object = field(default_factory=lambda: frozen({}))
    seeds: int = 0


class IncrementalEvaluator(Evaluator):
    def __init__(self, trace, interpretation=None, *, index=None, past=None):
        # Contexts validate their immutable interpretation once. The reference
        # evaluator retains its independent validation path.
        super().__init__(trace, interpretation)
        self.index = index
        self.previous = past or PastCircuit()
        self.values = {}
        self.memory = set(self.previous.values)
        self.windows = {}
        self.seeds = self.previous.seeds
        self.position = len(trace) - 1
        # Updating dormant tracked subexpressions is essential for X and guards.
        for formula in self.previous.values:
            self._eval(formula, self.position, {})

    def _active_domain(self, sort, position):
        if self.index is not None:
            key = (sort, position)
            if key not in self._active_domains:
                self._active_domains[key] = self.index.active_domain(sort, position)
            return self._active_domains[key]
        return super()._active_domain(sort, position)

    def _facts_at(self, predicate, positions):
        if self.index is None:
            return super()._facts_at(predicate, positions)
        if positions == (self.position,):
            return self.index.current.get(predicate, ())
        journal = self.index.history.get(predicate, ())
        if positions and positions[0] == 0 and positions[-1] == len(positions) - 1:
            # Every position up to the last (under O, S): no set of them to build.
            last = positions[-1]
            return tuple(f for p, facts in journal if p <= last for f in facts)
        allowed = frozenset(positions)
        return tuple(f for p, facts in journal if p in allowed for f in facts)

    def previous_value(self, formula, default):
        if self.position == 0:
            return default
        if formula in self.previous.values:
            return self.previous.values[formula]
        self.seeds += 1
        indexed = self._indexed_call_pattern(formula, self.position - 1)
        if indexed is not None:
            return indexed
        # The variable may have appeared only now. Evaluating the grounded
        # formula previously still uses the old active domains for its binders.
        return super()._eval(formula, self.position - 1, {})

    def _indexed_call_pattern(self, formula, position):
        """A `call_pattern` formula at a past position, from the trace index."""
        shape = self._indexed_shape(formula)
        if shape is None:
            return None
        if shape[0] == "once":
            return next(self._pattern_positions(shape[1], position), None) is not None
        if shape[0] == "branches":  # O (E ∧ ⋀ O P): E's latest position at or after each P's first
            for flat, inner in shape[1]:
                latest = None
                for latest in self._pattern_positions(flat, position):
                    pass
                if latest is not None and all(
                    next(self._pattern_positions(p, latest), None) is not None for p in inner
                ):
                    return True
            return False
        latest = None
        for latest in self._pattern_positions(shape[1], position):
            pass
        if latest is None:
            return False
        return not any(
            q > latest for left in shape[2] for q in self._pattern_positions(left, position)
        )

    def _indexed_shape(self, formula):
        """The formula's `call_pattern` if the index (at this evaluator's position) can answer it."""
        shape = call_pattern(formula)
        if shape is None or self.index is None or self.index.position != self.position:
            return None
        patterns = (
            (shape[1],)
            if shape[0] == "once"
            else (shape[1], *shape[2])
            if shape[0] == "since"
            else tuple(p for flat, inner in shape[1] for p in (flat, *inner))
        )
        signature = self.trace.signature
        if any(
            signature.get(atom.predicate).kind is not PredicateKind.EVENT
            for _, _, clauses in patterns
            for clause in clauses
            for atom, _, _ in clause
        ):
            return None
        return shape

    def _operands_now(self, formula):
        """A `call_pattern` formula's operands at this evaluator's position, from the index."""
        shape = self._indexed_shape(formula)
        if shape is None:
            return None
        if shape[0] == "once":
            return self._holds_now(shape[1])
        if shape[0] == "branches":

            def by_now(pattern):
                return next(self._pattern_positions(pattern, self.position), None) is not None

            return any(
                self._holds_now(flat) and all(map(by_now, inner)) for flat, inner in shape[1]
            )
        return not any(self._holds_now(left) for left in shape[2]), self._holds_now(shape[1])

    def _holds_now(self, pattern):
        """Whether the `exists_pattern` holds at this evaluator's position: its facts there only."""
        return (
            next(self._pattern_positions(pattern, self.position, self.position), None) is not None
        )

    def _pattern_positions(self, pattern, position, start=0):
        """The positions start <= q <= position at which the `exists_pattern` holds, in order."""
        variable, anchor, clauses = pattern
        history, occurrences = self.index.history, self.index.occurrences
        seen = self.index.first_seen

        def unseen(atom):  # names a constant that no event had by `position`
            return any(
                isinstance(t, Constant) and seen.get(t, position + 1) > position for t in atom.terms
            )

        # A grounding on a value that appears only now (each call brings new ones) cannot hold
        # before: then the anchor, or every literal of a positive clause, names an unseen constant.
        if unseen(anchor) or any(
            all(positive and unseen(atom) for atom, _, positive in clause) for clause in clauses
        ):
            return

        def ground(atom, constant):
            return GroundFact(
                atom.predicate, tuple(constant if t == variable else t for t in atom.terms)
            )

        def facts_at(predicate, q):
            journal = history.get(predicate, ())
            i = bisect_left(journal, q, key=lambda entry: entry[0])
            return journal[i][1] if i < len(journal) and journal[i][0] == q else ()

        def holds(literal, constant, q):
            atom, once, positive = literal
            fact = ground(atom, constant)
            if once:
                return (occurrences.get(fact, (q + 1,))[0] <= q) == positive
            return (fact in facts_at(atom.predicate, q)) == positive

        def witnessed(q, facts):
            for fact in facts:
                bound = None
                for term, value in zip(anchor.terms, fact.arguments, strict=True):
                    if term == variable:
                        if bound is not None and bound != value:
                            break
                        bound = value
                    elif term != value:
                        break
                else:
                    if bound.sort == variable.sort and all(
                        any(holds(literal, bound, q) for literal in clause) for clause in clauses
                    ):
                        return True
            return False

        journal = history.get(anchor.predicate, ())
        for i in range(bisect_left(journal, start, key=lambda entry: entry[0]), len(journal)):
            q, facts = journal[i]
            if q > position:
                return
            if witnessed(q, facts):
                yield q

    def _eval(self, formula, position, valuation):
        if position != self.position or not is_past_formula(formula):
            return super()._eval(formula, position, valuation)
        if isinstance(formula, Atom):
            value = self._eval_atom(formula, position, valuation)
            if formula in self.memory:
                self.values[formula] = value
            return value
        grounded = ground_formula(formula, valuation) if valuation else formula
        if grounded in self.values:
            return self.values[grounded]
        f = grounded
        summarized = (
            self._atomic_past(f, position)
            if isinstance(
                f, (Once, Historically, Yesterday, WeakYesterday, BoundedOnce, Since, Triggered)
            )
            else None
        )
        if summarized is not None:
            self.values[f] = summarized
            return summarized
        if isinstance(
            f, (Yesterday, WeakYesterday, Once, Historically, Since, Triggered, BoundedOnce)
        ):
            self.memory.add(f)
        if isinstance(f, (Yesterday, WeakYesterday)):
            self.memory.add(f.operand)
            value = self.previous_value(f.operand, isinstance(f, WeakYesterday))
            self._eval(f.operand, position, {})
        elif isinstance(f, (Once, Historically)):
            now = self._operands_now(f)
            if now is None:
                now = self._eval(f.operand, position, {})
            before = self.previous_value(f, isinstance(f, Historically))
            value = now or before if isinstance(f, Once) else now and before
        elif isinstance(f, (Since, Triggered)):
            now = self._operands_now(f)
            if now is None:
                now = self._eval(f.left, position, {}), self._eval(f.right, position, {})
            left, right = now
            before = self.previous_value(f, isinstance(f, Triggered))
            value = (
                right or (left and before) if isinstance(f, Since) else right and (left or before)
            )
        elif isinstance(f, BoundedOnce):
            now = self._eval(f.operand, position, {})
            age = self.previous.windows.get(f)
            if age is None:
                age = f.bound + 1
                for i in range(position - 1, max(-1, position - f.bound - 1), -1):
                    if super()._eval(f.operand, i, {}):
                        age = position - 1 - i
                        break
                self.seeds += int(position > 0 and f.bound > 0)
            age = 0 if now else min(f.bound + 1, age + 1)
            self.windows[f] = age
            value = age <= f.bound
        else:
            value = super()._eval(f, position, {})
        self.values[f] = value
        return value

    def _atomic_past(self, formula, position):
        """All atomic bindings are summarized from birth, including unseen ones."""
        # Reject unsupported binary shapes before looking up either atom. Their
        # ordinary recurrence needs no event-occurrence lookup at all.
        if isinstance(formula, (Since, Triggered)) and not (
            isinstance(formula.left, Atom) and isinstance(formula.right, Atom)
        ):
            return None
        from ..domain import GroundFact, PredicateKind

        if self.index is None or position != self.index.position:
            return None

        def record(atom):
            if not isinstance(atom, Atom) or atom.free_variables:
                return None
            if self.trace.signature.get(atom.predicate).kind is not PredicateKind.EVENT:
                return None
            return self.index.occurrences.get(
                GroundFact(atom.predicate, atom.terms), (position + 1, -1, 0)
            )

        if isinstance(formula, (Once, Historically, Yesterday, WeakYesterday, BoundedOnce)):
            info = record(formula.operand)
            if info is None:
                return None
            first, latest, run = info
            if isinstance(formula, Once):
                return first <= position
            if isinstance(formula, Historically):
                return latest == position and run == position + 1
            if isinstance(formula, BoundedOnce):
                self.memory.add(formula)
                self.windows[formula] = (
                    min(formula.bound + 1, position - latest) if latest >= 0 else formula.bound + 1
                )
                return latest >= max(0, position - formula.bound)
            if position == 0:
                return isinstance(formula, WeakYesterday)
            return latest == position - 1 or (latest == position and run >= 2)
        if isinstance(formula, (Since, Triggered)):
            left, right = record(formula.left), record(formula.right)
            if left is None or right is None:
                return None
            if isinstance(formula, Since):
                run = left[2] if left[1] == position else 0
                return right[1] >= max(0, position - run)
            run = right[2] if right[1] == position else 0
            return bool(run) and (run == position + 1 or left[1] >= position - run + 1)
        return None

    def explain(self, formula, position=0, valuation=None):
        if position != self.position or not is_past_formula(formula):
            return super().explain(formula, position, valuation)
        satisfied = self._eval(formula, position, valuation or {})
        return EvaluationResult(
            satisfied,
            position,
            valuation or {},
            (self.trace.event(position).event_id,),
            "incremental history condition is " + str(satisfied).lower(),
        )

    def freeze(self):
        return PastCircuit(
            frozen({f: self.values[f] for f in self.memory}), frozen(self.windows), self.seeds
        )


@dataclass(frozen=True)
class TemporalContext:
    """Shared committed observations."""

    index: TraceIndex = field(default_factory=TraceIndex)
    past: PastCircuit = field(default_factory=PastCircuit)

    @property
    def position(self):
        return self.index.position

    def evaluator(self, trace, event, interpretation=None):
        index = self.index.step(event, trace.configured_constants, interpretation)
        return IncrementalEvaluator(trace, interpretation, index=index, past=self.past)

    @classmethod
    def freeze(cls, evaluator):
        return cls(evaluator.index, evaluator.freeze())
