"""Bounded native LTL satisfiability over an overapproximating observation alphabet.

A satisfiable abstraction is not a realizability certificate for FO/event traces.
Only emptiness (and emptiness of the complement) transfers without one.
"""

from dataclasses import dataclass
from time import monotonic

from .compiler import formula_key
from .syntax import (
    BOTTOM,
    TOP,
    Always,
    And,
    BoundedAlways,
    BoundedEventually,
    BoundedUntil,
    Eventually,
    Formula,
    Implies,
    Next,
    Not,
    Or,
    Release,
    Truth,
    Until,
    WeakUntil,
    children,
)


class SolverUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class SolverLimits:
    max_states: int = 100_000
    timeout_seconds: float = 30.0

    def __post_init__(self):
        if self.max_states < 1 or self.timeout_seconds <= 0:
            raise ValueError("positive solver limits required")


@dataclass(frozen=True)
class Literal(Formula):
    key: tuple
    positive: bool = True


class TemporalSolver:
    def __init__(self, limits=None):
        self.limits = limits or SolverLimits()
        self.cache = {}

    def satisfiable(self, formula, *, _tick=None):
        key = formula_key(formula)
        if key in self.cache:
            return self.cache[key]
        deadline = monotonic() + self.limits.timeout_seconds
        work = 0

        def tick():
            nonlocal work
            if _tick is not None:
                _tick()
                return
            work += 1
            if work > self.limits.max_states:
                raise SolverUnavailable("tableau state/expansion limit")
            if monotonic() >= deadline:
                raise SolverUnavailable("tableau timeout")

        # Boolean decomposition is exact for the same free observation alphabet
        # as the tableau. Disjunction needs one satisfiable branch. Conjuncts
        # over disjoint abstract atoms have independent infinite-word models;
        # combine their valuations pointwise. Shared atoms must stay together.
        disjuncts = None
        conjuncts = None
        if isinstance(formula, Or):
            disjuncts = formula.operands
        elif isinstance(formula, Not) and isinstance(formula.operand, And):
            disjuncts = tuple(Not(c) for c in formula.operand.operands)
        elif isinstance(formula, And):
            conjuncts = formula.operands
        elif isinstance(formula, Not) and isinstance(formula.operand, Or):
            conjuncts = tuple(Not(c) for c in formula.operand.operands)
        pieces = disjuncts
        if conjuncts is not None:

            def support(f):
                tick()
                if isinstance(f, Truth):
                    return set()
                if isinstance(
                    f,
                    (
                        Not,
                        And,
                        Or,
                        Implies,
                        Next,
                        Eventually,
                        Always,
                        Until,
                        Release,
                        WeakUntil,
                        BoundedEventually,
                        BoundedAlways,
                        BoundedUntil,
                    ),
                ):
                    return set().union(*(support(c) for c in children(f)))
                return {formula_key(f)}

            groups = []
            for child in conjuncts:
                atoms, members = support(child), [child]
                separate = []
                for other_atoms, other_members in groups:
                    if atoms & other_atoms:
                        atoms |= other_atoms
                        members.extend(other_members)
                    else:
                        separate.append((other_atoms, other_members))
                groups = [*separate, (atoms, members)]
            if len(groups) > 1:
                pieces = tuple(
                    members[0] if len(members) == 1 else And(tuple(members))
                    for _atoms, members in groups
                )
        if pieces is not None:
            tick()
            answers = (self.satisfiable(piece, _tick=tick) for piece in pieces)
            answer = any(answers) if disjuncts is not None else all(answers)
            if len(self.cache) >= 8192:
                self.cache.clear()
            self.cache[key] = answer
            return answer

        def nnf(f, negative=False):
            tick()
            if isinstance(f, Truth):
                return Truth(f.value != negative)
            if isinstance(f, Not):
                return nnf(f.operand, not negative)
            if isinstance(f, Implies):
                return nnf(Or((Not(f.premise), f.consequence)), negative)
            if isinstance(f, (And, Or)):
                op = (Or if isinstance(f, And) else And) if negative else type(f)
                return op(tuple(nnf(c, negative) for c in f.operands))
            if isinstance(f, Next):
                return Next(nnf(f.operand, negative))
            if isinstance(f, Eventually):
                return nnf(Until(TOP, f.operand), negative)
            if isinstance(f, Always):
                return nnf(Release(BOTTOM, f.operand), negative)
            if isinstance(f, WeakUntil):
                return nnf(Release(f.right, Or((f.left, f.right))), negative)
            if isinstance(f, (BoundedEventually, BoundedAlways, BoundedUntil)):
                right = f.right if isinstance(f, BoundedUntil) else f.operand
                if not f.bound:
                    return nnf(right, negative)
                from dataclasses import replace

                later = Next(replace(f, bound=f.bound - 1))
                expansion = (
                    And((right, later))
                    if isinstance(f, BoundedAlways)
                    else Or((right, And((f.left, later)) if isinstance(f, BoundedUntil) else later))
                )
                return nnf(expansion, negative)
            if isinstance(f, (Until, Release)):
                op = (Release if isinstance(f, Until) else Until) if negative else type(f)
                return op(nnf(f.left, negative), nnf(f.right, negative))
            return Literal(formula_key(f), not negative)

        try:
            root = nnf(formula)
            # Intern the finite NNF closure once. Tableau sets then hash small
            # integers, not recursively hash whole nested temporal formulas on
            # every membership test and graph edge. This is structural identity,
            # without merging any logically distinct obligations.
            nodes, edges, identifiers = [], [], {}
            literals = {}

            def intern(f):
                tick()
                operands = tuple(intern(c) for c in children(f))
                payload = (
                    (f.key, f.positive)
                    if isinstance(f, Literal)
                    else ((f.value,) if isinstance(f, Truth) else ())
                )
                identity = (type(f), payload, operands)
                if identity in identifiers:
                    return identifiers[identity]
                index = len(nodes)
                identifiers[identity] = index
                nodes.append(f)
                edges.append(operands)
                if isinstance(f, Literal):
                    literals[(f.key, f.positive)] = index
                return index

            top, bottom = intern(TOP), intern(BOTTOM)
            root = intern(root)
            opposites = {
                index: literals.get((f.key, not f.positive))
                for index, f in enumerate(nodes)
                if isinstance(f, Literal)
            }
            eventualities = tuple(
                (index, edges[index][1]) for index, f in enumerate(nodes) if isinstance(f, Until)
            )

            def expand(seed):
                stack = [(frozenset(seed), frozenset(), frozenset())]
                completed = set()
                while stack:
                    tick()
                    todo, old, nxt = stack.pop()
                    if not todo:
                        completed.add((old, nxt))
                        continue
                    index = next(iter(todo))
                    f = nodes[index]
                    todo = todo - {index}
                    if index in old or index == top:
                        stack.append((todo, old, nxt))
                        continue
                    if index == bottom:
                        continue
                    if isinstance(f, Literal) and opposites[index] in old:
                        continue
                    old = old | {index}
                    if isinstance(f, Literal):
                        stack.append((todo, old, nxt))
                    elif isinstance(f, And):
                        stack.append((todo | set(edges[index]), old, nxt))
                    elif isinstance(f, Or):
                        stack.extend((todo | {c}, old, nxt) for c in edges[index])
                    elif isinstance(f, Next):
                        stack.append((todo, old, nxt | {edges[index][0]}))
                    elif isinstance(f, Until):
                        left, right = edges[index]
                        stack.append((todo | {right}, old, nxt))
                        stack.append((todo | {left}, old, nxt | {index}))
                    elif isinstance(f, Release):
                        left, right = edges[index]
                        stack.append((todo | {right, left}, old, nxt))
                        stack.append((todo | {right}, old, nxt | {index}))
                return completed

            initial = expand((root,))
            graph = {}
            pending = list(initial)
            expansions = {}
            while pending:
                state = pending.pop()
                if state in graph:
                    continue
                tick()
                seed = state[1]
                if seed not in expansions:
                    expansions[seed] = expand(seed)
                targets = expansions[seed]
                graph[state] = targets
                pending.extend(t for t in targets if t not in graph)
            # Iterative Kosaraju: no recursion proportional to the graph size.
            order, seen = [], set()
            for root_state in graph:
                stack = [(root_state, False)]
                while stack:
                    v, done = stack.pop()
                    if done:
                        order.append(v)
                    elif v not in seen:
                        seen.add(v)
                        stack.append((v, True))
                        stack.extend((w, False) for w in graph[v] if w not in seen)
            reverse = {v: set() for v in graph}
            for v, targets in graph.items():
                for w in targets:
                    reverse[w].add(v)
            seen.clear()
            answer = False
            for v in reversed(order):
                if v in seen:
                    continue
                component, stack = set(), [v]
                while stack:
                    tick()
                    w = stack.pop()
                    if w in seen:
                        continue
                    seen.add(w)
                    component.add(w)
                    stack.extend(reverse[w] - seen)
                cyclic = len(component) > 1 or v in graph[v]
                if cyclic and all(
                    any(u not in old or right in old or right == top for old, _ in component)
                    for u, right in eventualities
                ):
                    answer = True
                    break
            if len(self.cache) >= 8192:
                self.cache.clear()
            self.cache[key] = answer
            return answer
        except (RecursionError, MemoryError) as exc:
            raise SolverUnavailable(type(exc).__name__) from exc

    def settle(self, formula):
        from .verdict import Verdict, VerdictResult

        try:
            if not self.satisfiable(formula):
                return VerdictResult(
                    Verdict.FALSE, reason="empty temporal continuation abstraction"
                )
            if not self.satisfiable(Not(formula)):
                return VerdictResult(
                    Verdict.TRUE, reason="empty complement continuation abstraction"
                )
        except SolverUnavailable as exc:
            return VerdictResult(Verdict.PENDING, reason=f"settlement unavailable: {exc}")
        return VerdictResult(Verdict.PENDING, reason="both abstract continuation polarities remain")
