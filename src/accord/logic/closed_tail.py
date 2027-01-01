"""Certified task_closed_tail_v1 and exact ultimately periodic tail evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from ..domain import Constant, Event, Interpretation, PredicateKind, Signature, Trace
from .syntax import (
    Always,
    And,
    Atom,
    BoundedAlways,
    BoundedEventually,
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
    Truth,
    Until,
    WeakUntil,
    Yesterday,
    children,
    is_past_formula,
    substitute,
)
from .verdict import EvaluationResult, Verdict, VerdictResult


@dataclass(frozen=True)
class TailCertificate:
    profile: str = "task_closed_tail_v1"
    evidence: tuple[str, ...] = ()
    reason: str = ""

    @property
    def certified(self):
        return not self.reason


def necessary_start_witnesses(node, task):
    """Start ownership justified by truth, never by an optional OR branch."""
    if isinstance(node, Atom) and node.predicate == "Start" and node.terms[2] == task:
        return (node,)
    if isinstance(node, And):
        return tuple(a for child in node.operands for a in necessary_start_witnesses(child, task))
    if isinstance(node, Or):
        # Either source operation may own a returned record. Ownership of the
        # same Call in the same task must hold in EVERY alternative; operation
        # identity is irrelevant to the closed-task no-future-touch invariant.
        branches = [necessary_start_witnesses(child, task) for child in node.operands]
        if not branches:
            return ()
        common = set.intersection(*({a.terms[0] for a in branch} for branch in branches))
        return tuple(a for a in branches[0] if a.terms[0] in common)
    if isinstance(node, (Once, Yesterday, Historically)):
        return necessary_start_witnesses(node.operand, task)
    if isinstance(node, Since):
        return necessary_start_witnesses(node.right, task)
    if isinstance(node, Exists):
        return necessary_start_witnesses(node.body, task)
    return ()


def certify_closed_tail(formula: Formula, task: Constant | None, signature: Signature):
    from .progression import validate_progression_profile

    validate_progression_profile(formula)
    evidence = []
    if task is None:
        return TailCertificate(reason="no task scope")

    def anchors(node):
        return {a.terms[0] for a in necessary_start_witnesses(node, task)}

    def local(node, calls):
        return (
            isinstance(node, Atom)
            and signature.get(node.predicate).kind is PredicateKind.EVENT
            and (
                task in node.terms
                or (
                    node.terms
                    and node.terms[0] in calls
                    and (
                        node.predicate in {"Start", "Return", "Fail"}
                        or node.predicate.startswith(("Arg_", "Result_"))
                    )
                )
            )
        )

    def atoms(node):
        if isinstance(node, Atom):
            yield node
        elif isinstance(node, And):
            for child in node.operands:
                yield from atoms(child)

    def visit(node, calls=frozenset()):
        if isinstance(node, (ForAll, Exists)):
            variables, body = [], node
            while isinstance(body, type(node)):
                variables.append(body.variable)
                body = body.body
            if isinstance(node, ForAll):
                if isinstance(body, Implies):
                    guard = body.premise
                elif isinstance(body, Or):
                    premises = tuple(x.operand for x in body.operands if isinstance(x, Not))
                    guard = And(premises)
                    rest = Or(tuple(x for x in body.operands if not isinstance(x, Not)))
                    body = Implies(guard, rest)
                else:
                    raise ValueError("universal requires a guarded implication")  # noqa: TRY004
            else:
                guard = body
            observed = tuple(atoms(guard))
            guarded_calls = calls | anchors(guard)
            if not any(local(a, guarded_calls) for a in observed):
                raise ValueError("quantifier requires a necessary task-local current guard")
            covered = {v for a in observed for v in a.terms}
            if not set(variables) <= covered:
                raise ValueError("quantifier tuple is not range restricted")
            evidence.append("range-restricted current task guard")
            visit(body, calls)
            return
        if isinstance(node, Or) and any(isinstance(x, Not) for x in node.operands):
            premise = And(tuple(x.operand for x in node.operands if isinstance(x, Not)))
            consequence = Or(tuple(x for x in node.operands if not isinstance(x, Not)))
            visit(Implies(premise, consequence), calls)
            return
        if isinstance(node, Implies):
            visit(node.premise, calls)
            visit(node.consequence, calls | anchors(node.premise))
            return
        if isinstance(node, And):
            scoped = calls | anchors(node)
            for child in node.operands:
                visit(child, scoped)
            return
        if isinstance(node, Atom):
            if local(node, calls):
                evidence.append("closed-task touch/call ownership invariant: " + str(node))
            elif signature.get(node.predicate).kind is not PredicateKind.RIGID:
                raise ValueError("unproven post-closure observation: " + str(node))
            return
        if isinstance(node, (Truth, Equals)):
            return
        for child in children(node):
            visit(child, calls)

    from .normalization import analysis_normal_form

    try:
        visit(analysis_normal_form(formula))
    except ValueError as exc:
        return TailCertificate(reason=str(exc))
    return TailCertificate(evidence=tuple(dict.fromkeys(evidence)))


def evaluate_closed_tail(
    continuation: Formula,
    trace: Trace,
    interpretation: Interpretation | None = None,
    *,
    limits=None,
    context=None,
) -> VerdictResult:
    """Evaluate a certified continuation at the FIRST position following closure.

    Freeze the domain only in this evaluation device. Guard certification proves
    that fresh external values cannot affect any exposed quantifier on the tail.
    All grounded past subexpressions form a finite deterministic recurrence state.
    Detect its cycle, then solve U/F by least and R/G by greatest fixed points.
    """
    from time import monotonic

    from .tableau import SolverLimits, SolverUnavailable

    limits = limits or SolverLimits()
    deadline = monotonic() + limits.timeout_seconds
    work = 0

    def tick():
        nonlocal work
        work += 1
        if work > limits.max_states or monotonic() >= deadline:
            raise SolverUnavailable("closed-tail work/time limit")

    interpretation = interpretation or Interpretation()
    leaves = set()

    def collect(node):
        tick()
        if is_past_formula(node):
            leaves.add(node)
        elif isinstance(node, (ForAll, Exists)):
            return  # guard is false everywhere on the tail
        else:
            for child in children(node):
                collect(child)

    collect(continuation)
    memory = set()

    def empty_event_value(node):
        """Prove constants on every virtual empty event."""
        if isinstance(node, Truth):
            return node.value
        if isinstance(node, Atom):
            return (
                False if trace.signature.get(node.predicate).kind is PredicateKind.EVENT else None
            )
        if isinstance(node, Not):
            value = empty_event_value(node.operand)
            return None if value is None else not value
        if isinstance(node, (And, Or)):
            values = [empty_event_value(child) for child in node.operands]
            decisive = isinstance(node, Or)
            if any(value is decisive for value in values):
                return decisive
            if all(value is not None for value in values):
                return not decisive
        elif isinstance(node, Implies):
            left, right = empty_event_value(node.premise), empty_event_value(node.consequence)
            if left is False or right is True:
                return True
            if left is True and right is False:
                return False
        elif isinstance(node, (ForAll, Exists)):
            value = empty_event_value(node.body)
            if value is isinstance(node, ForAll):
                return value
        return None

    def past_nodes(node):
        variables = sorted(node.free_variables, key=lambda v: v.uid)
        domains = [
            trace.active_domain(v.sort, len(trace) - 1, interpretation.constants) for v in variables
        ]
        for values in product(*domains):
            tick()
            memory.add(substitute(node, dict(zip(variables, values, strict=True))))
        if isinstance(node, (ForAll, Exists)) and empty_event_value(node) is not None:
            # Retain this node's value at the final real event (Y may need it),
            # but its descendants can never affect any later value. Expanding
            # their free bound variables would add a needless Cartesian product.
            return
        for child in children(node):
            past_nodes(child)

    for leaf in leaves:
        past_nodes(leaf)
    memory = tuple(sorted(memory, key=repr))
    from .incremental import IncrementalEvaluator, TraceIndex

    if context is None:
        index = TraceIndex()
        for event in trace.events:
            tick()
            index = index.step(event, trace.configured_constants, interpretation)
        past = None
    else:
        from .incremental import PastCircuit, frozen

        index = context.index
        past = PastCircuit(
            frozen({f: context.past.values[f] for f in memory if f in context.past.values}),
            frozen({f: context.past.windows[f] for f in memory if f in context.past.windows}),
            context.past.seeds,
        )
        if index.position != len(trace) - 1:
            raise ValueError("closed-tail context position differs from trace")
    initial = IncrementalEvaluator(trace, interpretation, index=index)
    # The supplied past snapshot is AT the final event, not its predecessor.
    # Reuse its cells through an evaluator at the first virtual event below.
    if past is None:
        for node in memory:
            initial.check(node, len(trace) - 1)
        past = initial.freeze()
    seen, rows = {}, []
    virtual = trace
    ids = {e.event_id for e in trace.events}
    while True:
        tick()
        if len(rows) >= limits.max_states or monotonic() >= deadline:
            raise SolverUnavailable("closed-tail recurrence limit")
        identifier = "__closed_tail__" + str(len(rows))
        while identifier in ids:
            identifier += "_"
        ids.add(identifier)
        event = Event(identifier, frozenset())
        virtual = virtual.append(event)
        index = index.step(event, trace.configured_constants, interpretation)
        evaluator = IncrementalEvaluator(virtual, interpretation, index=index, past=past)
        position = len(virtual) - 1
        values = tuple(evaluator.check(node, position=position) for node in memory)
        past = evaluator.freeze()
        key = (values, frozenset(past.windows.items()))
        if key in seen:
            loop = seen[key]
            break
        seen[key] = len(rows)
        rows.append({leaf: evaluator.check(leaf, position=position) for leaf in leaves})
    n = len(rows)
    successor = tuple(range(1, n)) + (loop,)
    cache = {}

    def truth(node):
        tick()
        if node in cache:
            return cache[node]
        if node in leaves:
            result = tuple(row[node] for row in rows)
        elif isinstance(node, (ForAll, Exists)):
            result = (isinstance(node, ForAll),) * n
        elif isinstance(node, Not):
            result = tuple(not x for x in truth(node.operand))
        elif isinstance(node, (And, Or)):
            values = [truth(child) for child in node.operands]
            op = all if isinstance(node, And) else any
            result = tuple(op(v[i] for v in values) for i in range(n))
        elif isinstance(node, Implies):
            a, b = truth(node.premise), truth(node.consequence)
            result = tuple(not a[i] or b[i] for i in range(n))
        elif isinstance(node, Next):
            a = truth(node.operand)
            result = tuple(a[j] for j in successor)
        elif isinstance(node, (BoundedEventually, BoundedAlways, BoundedUntil)):
            greatest = isinstance(node, BoundedAlways)
            b = truth(node.right if isinstance(node, BoundedUntil) else node.operand)
            a = truth(node.left) if isinstance(node, BoundedUntil) else (True,) * n
            result = b
            for _ in range(node.bound):
                tick()
                updated = tuple(
                    (b[i] and result[successor[i]])
                    if greatest
                    else (b[i] or (a[i] and result[successor[i]]))
                    for i in range(n)
                )
                if updated == result:
                    break
                result = updated
        elif isinstance(node, WeakUntil):
            a, b = truth(node.left), truth(node.right)
            result = (True,) * n
            while True:
                tick()
                updated = tuple(b[i] or (a[i] and result[successor[i]]) for i in range(n))
                if updated == result:
                    break
                result = updated
        elif isinstance(node, (Eventually, Always, Until, Release)):
            greatest = isinstance(node, (Always, Release))
            if isinstance(node, (Eventually, Always)):
                a, b = ((not greatest,) * n), truth(node.operand)
            else:
                a, b = truth(node.left), truth(node.right)
            result = (greatest,) * n
            while True:
                tick()
                updated = tuple(
                    (b[i] and (a[i] or result[successor[i]]))
                    if greatest
                    else (b[i] or (a[i] and result[successor[i]]))
                    for i in range(n)
                )
                if updated == result:
                    break
                result = updated
        else:
            raise TypeError(type(node).__name__)
        cache[node] = result
        return result

    satisfied = truth(continuation)[0]
    reason = "task_closed_tail_v1: exact virtual-tail evaluation"
    witness = EvaluationResult(
        satisfied, len(trace) - 1, event_ids=(trace.events[-1].event_id,), message=reason
    )
    return VerdictResult(Verdict.TRUE if satisfied else Verdict.FALSE, witness, reason)


def closure_origin_changes(node, trace, interpretation=None, *, limits=None, context=None):
    """Explain settlement on active Boolean structure, retaining alternatives.

    Temporal/quantified templates are evaluated as units: their dormant source
    children are not independently activated by this diagnostic traversal.
    """
    from .provenance import OriginChange
    from .syntax import BOTTOM, TOP

    value = (
        evaluate_closed_tail(
            node.formula, trace, interpretation, limits=limits, context=context
        ).verdict
        is Verdict.TRUE
    )
    result = [
        OriginChange(
            node.origin,
            "satisfied" if value else "violated",
            node.formula,
            TOP if value else BOTTOM,
        )
    ]
    if isinstance(node.formula, (And, Or, Not)):
        for child in node.children:
            changes = closure_origin_changes(
                child, trace, interpretation, limits=limits, context=context
            )
            if isinstance(node.formula, Not):
                from dataclasses import replace

                changes = tuple(
                    replace(
                        c, status="condition_false" if c.status == "violated" else "condition_true"
                    )
                    if c.status in {"violated", "satisfied"}
                    else c
                    for c in changes
                )
            if isinstance(node.formula, Or) and value and changes[0].after == BOTTOM:
                from dataclasses import replace

                changes = tuple(replace(c, status="unnecessary") for c in changes)
            result.extend(changes)
    return tuple(result)
