"""Sufficient formula shape for permutation-invariant batches of pure settlements."""

from dataclasses import dataclass

from ..domain import Constant, Sorts
from ..logic import (
    Always,
    And,
    Atom,
    Equals,
    Eventually,
    Exists,
    ForAll,
    Implies,
    Not,
    Once,
    Or,
    Since,
    Truth,
)


def _boolean_children(node):
    if isinstance(node, (And, Or)):
        return node.operands
    if isinstance(node, Not):
        return (node.operand,)
    if isinstance(node, Implies):
        return (node.premise, node.consequence)
    return None


def _local(node):
    if isinstance(node, (Atom, Equals, Truth)):
        return True
    children = _boolean_children(node)
    return children is not None and all(_local(child) for child in children)


def _requires_lifecycle_guard(node):
    """A guard that only an agent action can satisfy: a Start or a task closure.

    Settlements contribute Return, Fail and Result_* facts only, and the game
    never takes an agent action while calls are pending, so neither a new Start
    nor an EndTask can occur inside a settlement batch. Such a guard is
    therefore false at every position the batch introduces.
    """
    if isinstance(node, Atom):
        return node.predicate in {"Start", "EndTask"}
    if isinstance(node, And):
        return any(_requires_lifecycle_guard(child) for child in node.operands)
    if isinstance(node, Or):
        return bool(node.operands) and all(
            _requires_lifecycle_guard(child) for child in node.operands
        )
    return False


def _observes_settlements(node):
    """True when this local query reads a fact a settlement can contribute."""
    if isinstance(node, Atom):
        return node.predicate in {"Return", "Fail"} or node.predicate.startswith("Result_")
    children = _boolean_children(node)
    return children is not None and any(_observes_settlements(child) for child in children)


def _fixed_history_query(node):
    """A nested past query whose truth no settlement order can change."""
    return _local(node) and not _observes_settlements(node)


def _event_query(node, *, sorts=(Sorts.CALL,)):
    if isinstance(node, Exists):
        # Call domains are fixed by their Starts throughout a settlement batch.
        # Value and Key domains grow, so admitting them needs a guard that no
        # position inside the batch can satisfy; see `_guarded_evidence_query`.
        return (sorts is None or node.variable.sort in sorts) and _event_query(
            node.body, sorts=sorts
        )
    if isinstance(node, Once):
        return _fixed_history_query(node.operand)
    if isinstance(node, (Atom, Equals, Truth)):
        return True
    children = _boolean_children(node)
    return children is not None and all(_event_query(child, sorts=sorts) for child in children)


def _guarded_evidence_query(node):
    """As `_event_query`, but any sort may be bound.

    Only reachable from a lifecycle-guarded rule. Such a rule is evaluated where
    its guard holds, the guard is false at every position a batch introduces, and
    the next position where it holds sees the union of the whole batch's results.
    The domain those quantifiers range over is therefore the same in every order.
    """
    return _event_query(node, sorts=None)


def guarded_settlement_sinces(formula):
    """The `¬I S E` queries of a lifecycle-guarded rule, or None when the rule is not of that shape."""
    if not isinstance(formula, Always):
        return None
    body = formula.operand
    while isinstance(body, ForAll):
        body = body.body
    if not isinstance(body, Implies) or not _requires_lifecycle_guard(body.premise):
        return None
    sinces = []

    def admitted(node):
        if isinstance(node, (ForAll, Exists)):
            return admitted(node.body)
        if isinstance(node, Once):
            return _guarded_evidence_query(node.operand)
        if isinstance(node, Since):
            if not isinstance(node.left, Not) or not _guarded_evidence_query(node.right):
                return False
            interrupting = _return_operations(node.left.operand)
            if interrupting is None:
                return False
            sinces.append((interrupting, _return_operations(node.right)))
            return True
        if isinstance(node, (Atom, Equals, Truth)):
            return True
        children = _boolean_children(node)
        return children is not None and all(admitted(child) for child in children)

    return tuple(sinces) if admitted(body.premise) and admitted(body.consequence) else None


def _conjuncts(node):
    if isinstance(node, And):
        return tuple(part for child in node.operands for part in _conjuncts(child))
    return (node,)


def _start_operations(node, call):
    """A conservative finite operation set required by a local Start guard."""
    if isinstance(node, Atom) and node.predicate == "Start" and len(node.terms) == 3:
        c, operation, _ = node.terms
        if c == call and isinstance(operation, Constant):
            return frozenset({str(operation.value)})
    if isinstance(node, (And, Or)):
        children = [_start_operations(child, call) for child in node.operands]
        known = [child for child in children if child is not None]
        if known and (isinstance(node, And) or len(known) == len(children)):
            return frozenset().union(*known)
    return None


def _response_stages(node):
    """Return one operation set per sequential response stage, outermost first."""
    if not isinstance(node, Eventually):
        return None
    parts = _conjuncts(node.operand)
    here = set()
    following = ()
    witnessed = False
    for part in parts:
        if isinstance(part, Eventually):
            if following:
                # Two sibling eventual chains would interleave; their relative
                # stage depth is then not a single sequential position.
                return None
            nested = _response_stages(part)
            if nested is None:
                return None
            following = nested
            continue
        if not isinstance(part, Exists) or part.variable.sort != Sorts.CALL:
            return None
        call, body = part.variable, part.body
        if not _event_query(body) or Atom("Return", (call,)) not in _conjuncts(body):
            return None
        guards = [
            _start_operations(term.operand, call)
            for term in _conjuncts(body)
            if isinstance(term, Once)
        ]
        guards = [guard for guard in guards if guard is not None]
        if not guards:
            return None
        here.update(frozenset().union(*guards))
        witnessed = True
    if not witnessed:
        return None
    return (frozenset(here), *following)


@dataclass(frozen=True)
class ResponseChain:
    """A restricted trigger/response chain with a known sequential stage order."""

    stages: tuple[frozenset[str], ...]
    trigger_operations: frozenset[str] | None

    @property
    def operations(self):
        return frozenset().union(*self.stages) if self.stages else frozenset()

    def stage_indices(self, names):
        return {i for i, ops in enumerate(self.stages) if ops & names}


def response_settlement_chain(formula):
    """The restricted response chain of this formula, or None when unrecognized.

    Every Value binder must be fixed by this trigger's own result. Otherwise
    permutations could expose different domains to the trigger's quantifiers.
    Response stages inspect only local returns and fixed Start history.
    """
    if not isinstance(formula, Always):
        return None
    body = formula.operand
    variables = []
    while isinstance(body, ForAll):
        variables.append(body.variable)
        body = body.body
    calls = [v for v in variables if v.sort == Sorts.CALL]
    if len(calls) != 1 or any(v.sort not in {Sorts.CALL, Sorts.VALUE} for v in variables):
        return None
    if not isinstance(body, Implies) or not _event_query(body.premise):
        return None
    call = calls[0]
    terms = _conjuncts(body.premise)
    if Atom("Return", (call,)) not in terms:
        return None
    bound = {
        term.terms[2]
        for term in terms
        if isinstance(term, Atom)
        and term.predicate == "Result_Value"
        and len(term.terms) == 3
        and term.terms[0] == call
        and isinstance(term.terms[1], Constant)
    }
    if any(v not in bound for v in variables if v.sort == Sorts.VALUE):
        return None
    stages = _response_stages(body.consequence)
    if stages is None:
        return None
    # A known trigger operation set is required only by the relaxed pending-stage
    # reduction. Leaving it unknown keeps the pure-settlement reduction available.
    guards = [_start_operations(term.operand, call) for term in terms if isinstance(term, Once)]
    guards = [guard for guard in guards if guard is not None]
    return ResponseChain(stages, frozenset().union(*guards) if guards else None)


def response_settlement_operations(formula):
    """Operations to exclude from a pure batch for a restricted response chain."""
    chain = response_settlement_chain(formula)
    return None if chain is None else chain.operations


def _return_operations(node):
    """Operations whose return could make this `exists c:Call. (Return(c) & ...)` query true, or None."""
    if isinstance(node, Exists):
        if node.variable.sort != Sorts.CALL:
            return None
        call, body = node.variable, node.body
        if not _event_query(body) or Atom("Return", (call,)) not in _conjuncts(body):
            return None
        guards = [
            _start_operations(term.operand, call)
            for term in _conjuncts(body)
            if isinstance(term, Once)
        ]
        guards = [guard for guard in guards if guard is not None]
        return frozenset().union(*guards) if guards else None
    return None


def _inflight_call(node, call):
    """True for the `(¬(Return(c) | Fail(c))) S (exists op. Start(c, op, task))` shape."""
    if not isinstance(node, Since) or not isinstance(node.left, Not):
        return False
    settled = _conjuncts_or(node.left.operand)
    if {Atom("Return", (call,)), Atom("Fail", (call,))} != set(settled):
        return False
    started = node.right
    while isinstance(started, Exists):
        started = started.body
    return (
        isinstance(started, Atom)
        and started.predicate == "Start"
        and len(started.terms) == 3
        and started.terms[0] == call
    )


def _conjuncts_or(node):
    if isinstance(node, Or):
        return tuple(part for child in node.operands for part in _conjuncts_or(child))
    return (node,)


def concurrency_exclusion_keys(formula):
    """Return the two `Arg_Resource` keys a concurrent-access exclusion forbids."""
    if not isinstance(formula, Always):
        return None
    body = formula.operand
    calls, resources = [], []
    while isinstance(body, ForAll):
        (calls if body.variable.sort == Sorts.CALL else resources).append(body.variable)
        body = body.body
    if len(calls) != 2 or len(resources) != 1:
        return None
    if not isinstance(body, Implies) or body.consequence != Truth(False):
        return None
    terms = _conjuncts(body.premise)
    if not all(any(_inflight_call(t, call) for t in terms) for call in calls):
        return None
    keys = {}
    for term in terms:
        if not isinstance(term, Once) or not isinstance(term.operand, Atom):
            continue
        atom = term.operand
        if atom.predicate != "Arg_Resource" or len(atom.terms) != 3:
            continue
        holder, key, resource = atom.terms
        if resource != resources[0] or not isinstance(key, Constant) or holder not in calls:
            continue
        keys[holder] = str(key.value)
    if len(keys) != 2:
        return None
    return tuple(keys[call] for call in calls)
