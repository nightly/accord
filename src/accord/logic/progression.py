"""Formula-level progression for the paper's executable FO-LTL+P profile."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum

from ..domain.model import Constant, Event, Interpretation, Signature, Sorts, Trace
from .closed_tail import (
    TailCertificate,
    certify_closed_tail,
    closure_origin_changes,
    evaluate_closed_tail,
)
from .provenance import ContinuationNode, OriginChange, bind, source_tree
from .semantics import Evaluator
from .syntax import (
    BOTTOM,
    TOP,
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
    Implies,
    Next,
    Not,
    Or,
    Release,
    Truth,
    Until,
    WeakNext,
    WeakUntil,
    formula_size,
    is_past_formula,
)
from .validation import validate_formula
from .verdict import EvaluationResult, Verdict, VerdictResult


class ProgressionCertificationError(ValueError):
    """A formula is outside the executable progression profile."""


class ProgressionInvariantError(RuntimeError):
    """A progression state is inconsistent with its committed trace."""


class ProgressionKind(str, Enum):
    GOOD = "good"
    BAD = "bad"
    UPDATED = "updated"
    UNCHANGED = "unchanged"


@dataclass(frozen=True, slots=True)
class ProgressionProgram:
    """Static certificate for one closed formula in the progression profile."""

    rule_id: str
    formula: Formula
    signature: Signature = field(compare=False, repr=False)
    task: Constant | None = None
    closure: TailCertificate = field(
        default_factory=lambda: TailCertificate(reason="not certified")
    )


@dataclass(frozen=True, slots=True)
class ProgressionConfiguration:
    """Immutable continuation formula after a committed finite history."""

    rule_id: str
    formula: Formula
    continuation: Formula
    last_position: int = -1
    witness: EvaluationResult | None = None
    provenance: ContinuationNode | None = None

    @property
    def size(self) -> int:
        return formula_size(self.continuation)


@dataclass(frozen=True, slots=True)
class ProgressionTransition:
    before: ProgressionConfiguration
    event: Event
    after: ProgressionConfiguration
    kind: ProgressionKind
    observations: tuple[EvaluationResult, ...] = ()
    changes: tuple[OriginChange, ...] = ()


@dataclass(frozen=True, slots=True)
class _Derivative:
    continuation: Formula
    observations: tuple[EvaluationResult, ...] = ()
    node: ContinuationNode | None = None
    changes: tuple[OriginChange, ...] = ()


def validate_progression_profile(formula: Formula) -> None:
    """Require the paper profile: future operators may not occur below past ones."""

    if formula.free_variables:
        names = ", ".join(f"{variable.name}:{variable.sort}" for variable in formula.free_variables)
        raise ProgressionCertificationError(
            f"progression formulas must be closed; free variables: {names}"
        )

    def visit(node: Formula) -> None:
        if is_past_formula(node):
            return
        if isinstance(node, WeakNext):
            raise ProgressionCertificationError(
                "weak next is a finite-trace operator outside the progression profile"
            )
        if isinstance(node, Not):
            visit(node.operand)
            return
        if isinstance(node, (And, Or)):
            for operand in node.operands:
                visit(operand)
            return
        if isinstance(node, Implies):
            visit(node.premise)
            visit(node.consequence)
            return
        if isinstance(node, (Next, Eventually, Always, BoundedEventually, BoundedAlways)):
            visit(node.operand)
            return
        if isinstance(node, (Until, Release, WeakUntil, BoundedUntil)):
            visit(node.left)
            visit(node.right)
            return
        if isinstance(node, (ForAll, Exists)):
            visit(node.body)
            return
        raise ProgressionCertificationError(
            f"future operators beneath {type(node).__name__} are outside the progression profile"
        )

    visit(formula)


def certify_progression_program(
    rule_id: str,
    formula: Formula,
    signature: Signature,
    task: Constant | None = None,
) -> ProgressionProgram:
    """Validate a formula and bind its derivative program to one signature."""

    if not rule_id.strip():
        raise ProgressionCertificationError("progression rule identifier must be non-empty")
    if task is not None and task.sort != Sorts.TASK:
        raise ProgressionCertificationError("progression task identity must have Task sort")
    issues = validate_formula(formula, signature)
    if issues:
        detail = "; ".join(f"{issue.code}: {issue.message}" for issue in issues)
        raise ProgressionCertificationError(detail)
    validate_progression_profile(formula)
    return ProgressionProgram(
        rule_id, formula, signature, task, certify_closed_tail(formula, task, signature)
    )


def initial_progression_configuration(
    program: ProgressionProgram,
) -> ProgressionConfiguration:
    continuation = canonicalize_progression(program.formula)
    return ProgressionConfiguration(
        program.rule_id, program.formula, continuation, provenance=source_tree(program.formula)
    )


_CANONICAL_MISSING = object()


def canonicalize_progression(formula: Formula) -> Formula:
    """Apply deterministic, language-preserving structural simplifications."""
    cached = formula.__dict__.get("_progression_canonical", _CANONICAL_MISSING)
    if cached is not _CANONICAL_MISSING:
        return formula if cached is None else cached
    result = _canonicalize_progression(formula)
    # None denotes an unchanged node without creating a reference cycle.
    # Formula dataclass serialization excludes this process-local cache.
    formula.__dict__["_progression_canonical"] = None if result is formula else result
    return result


def _canonicalize_progression(formula: Formula) -> Formula:
    if isinstance(formula, (Truth, Atom, Equals)):
        return formula
    if isinstance(formula, Not):
        child = canonicalize_progression(formula.operand)
        if child == TOP:
            return BOTTOM
        if child == BOTTOM:
            return TOP
        if isinstance(child, Not):
            return child.operand
        return Not(child)
    if isinstance(formula, And):
        items: list[Formula] = []
        for operand in formula.operands:
            child = canonicalize_progression(operand)
            if child == BOTTOM:
                return BOTTOM
            if child == TOP:
                continue
            items.extend(child.operands if isinstance(child, And) else (child,))
        return _canonical_boolean(items, conjunction=True)
    if isinstance(formula, Or):
        items = []
        for operand in formula.operands:
            child = canonicalize_progression(operand)
            if child == TOP:
                return TOP
            if child == BOTTOM:
                continue
            items.extend(child.operands if isinstance(child, Or) else (child,))
        return _canonical_boolean(items, conjunction=False)
    if isinstance(formula, Implies):
        return canonicalize_progression(Or((Not(formula.premise), formula.consequence)))
    if isinstance(formula, (BoundedEventually, BoundedAlways, BoundedUntil, WeakUntil)):
        from .syntax import children, rebuild

        return rebuild(formula, (canonicalize_progression(c) for c in children(formula)))
    if isinstance(formula, Next):
        return Next(canonicalize_progression(formula.operand))
    if isinstance(formula, Eventually):
        child = canonicalize_progression(formula.operand)
        if child in {TOP, BOTTOM}:
            return child
        return Eventually(child)
    if isinstance(formula, Always):
        child = canonicalize_progression(formula.operand)
        if child in {TOP, BOTTOM}:
            return child
        return Always(child)
    if isinstance(formula, Until):
        left = canonicalize_progression(formula.left)
        right = canonicalize_progression(formula.right)
        if right == TOP:
            return TOP
        if right == BOTTOM:
            return BOTTOM
        if left == BOTTOM:
            return right
        return Until(left, right)
    if isinstance(formula, Release):
        left = canonicalize_progression(formula.left)
        right = canonicalize_progression(formula.right)
        if right == BOTTOM:
            return BOTTOM
        if right == TOP:
            return TOP
        if left == TOP:
            return right
        return Release(left, right)
    if isinstance(formula, (ForAll, Exists)):
        return type(formula)(formula.variable, canonicalize_progression(formula.body))
    if is_past_formula(formula):
        return formula
    raise ProgressionInvariantError(
        f"progression continuation contains unsupported {type(formula).__name__}"
    )


def progress_formula(
    formula: Formula,
    trace: Trace,
    *,
    position: int | None = None,
    interpretation: Interpretation | None = None,
) -> Formula:
    """Return the continuation formula after consuming one trace position."""

    validate_progression_profile(formula)
    selected = len(trace) - 1 if position is None else position
    trace._check_position(selected)
    evaluator = Evaluator(trace, interpretation)
    return _derive(formula, evaluator, selected).continuation


def progression_step(
    program: ProgressionProgram,
    configuration: ProgressionConfiguration,
    proposed_trace: Trace,
    event: Event,
    interpretation: Interpretation | None = None,
    *,
    evaluator: Evaluator | None = None,
    limits=None,
) -> ProgressionTransition:
    """Purely progress one candidate event without mutating committed state."""

    if configuration.rule_id != program.rule_id or configuration.formula != program.formula:
        raise ProgressionInvariantError("configuration belongs to a different program")
    expected_position = configuration.last_position + 1
    if len(proposed_trace) != expected_position + 1:
        raise ProgressionInvariantError(
            "proposed trace must extend the committed configuration by exactly one event"
        )
    if proposed_trace.event(expected_position) != event:
        raise ProgressionInvariantError("transition event is not the proposed trace suffix")
    if proposed_trace.signature is not program.signature:
        raise ProgressionInvariantError("proposed trace uses a different certified signature")

    evaluator = evaluator or Evaluator(proposed_trace, interpretation)
    derivative = _derive(
        configuration.provenance.formula
        if configuration.provenance
        else configuration.continuation,
        evaluator,
        expected_position,
        configuration.provenance,
    )
    witness = configuration.witness
    if configuration.continuation not in {TOP, BOTTOM} and derivative.continuation in {TOP, BOTTOM}:
        witness = _terminal_witness(derivative, event, expected_position)
    after = ProgressionConfiguration(
        program.rule_id,
        program.formula,
        derivative.continuation,
        expected_position,
        witness,
        derivative.node,
    )
    if configuration.continuation != TOP and after.continuation == TOP:
        kind = ProgressionKind.GOOD
    elif configuration.continuation != BOTTOM and after.continuation == BOTTOM:
        kind = ProgressionKind.BAD
    elif configuration.continuation != after.continuation:
        kind = ProgressionKind.UPDATED
    else:
        kind = ProgressionKind.UNCHANGED
    transition = ProgressionTransition(
        configuration, event, after, kind, derivative.observations, derivative.changes
    )
    if (
        after.continuation not in (TOP, BOTTOM)
        and program.closure.certified
        and any(
            fact.predicate == "EndTask" and fact.arguments == (program.task,)
            for fact in event.facts
        )
    ):
        from .incremental import IncrementalEvaluator, TemporalContext

        context = (
            TemporalContext.freeze(evaluator)
            if isinstance(evaluator, IncrementalEvaluator)
            else None
        )
        if after.continuation not in (TOP, BOTTOM):
            transition = replace(
                transition,
                changes=transition.changes
                + closure_origin_changes(
                    after.provenance, proposed_trace, interpretation, limits=limits, context=context
                ),
            )
        return settle_progression_transition(
            transition,
            evaluate_closed_tail(
                after.continuation, proposed_trace, interpretation, limits=limits, context=context
            ),
        )
    return transition


def progression_configuration_verdict(
    configuration: ProgressionConfiguration,
) -> VerdictResult:
    """Recognize syntactically settled continuation formulas."""
    if configuration.continuation == TOP:
        return VerdictResult(Verdict.TRUE, configuration.witness, "continuation is true")
    if configuration.continuation == BOTTOM:
        return VerdictResult(Verdict.FALSE, configuration.witness, "continuation is false")
    return VerdictResult(Verdict.PENDING, reason="continuation has not settled")


def settle_progression_transition(
    transition: ProgressionTransition,
    result: VerdictResult,
) -> ProgressionTransition:
    """Record a separately certified semantic settlement on a staged transition."""

    if result.verdict is Verdict.PENDING:
        return transition
    continuation = TOP if result.verdict is Verdict.TRUE else BOTTOM
    after = ProgressionConfiguration(
        transition.after.rule_id,
        transition.after.formula,
        continuation,
        transition.after.last_position,
        transition.after.witness or result.witness,
        ContinuationNode(continuation, transition.after.provenance.origin)
        if transition.after.provenance
        else source_tree(continuation),
    )
    kind = (
        ProgressionKind.UNCHANGED
        if transition.before.continuation == continuation
        else ProgressionKind.GOOD
        if result.verdict is Verdict.TRUE
        else ProgressionKind.BAD
    )
    return ProgressionTransition(
        transition.before,
        transition.event,
        after,
        kind,
        transition.observations,
        transition.changes,
    )


def replay_progression_program(
    program: ProgressionProgram,
    trace: Trace,
    interpretation: Interpretation | None = None,
) -> tuple[ProgressionConfiguration, tuple[ProgressionTransition, ...]]:
    """Replay a committed trace through the pure derivative transition."""

    configuration = initial_progression_configuration(program)
    transitions: list[ProgressionTransition] = []
    for position, event in enumerate(trace.events):
        prefix = Trace(trace.signature, trace.events[: position + 1], trace.configured_constants)
        transition = progression_step(program, configuration, prefix, event, interpretation)
        transitions.append(transition)
        configuration = transition.after
    return configuration, tuple(transitions)


def _derive(
    formula: Formula, evaluator: Evaluator, position: int, node: ContinuationNode | None = None
) -> _Derivative:
    """One derivative implementation carries logical and diagnostic structure."""
    node = node or source_tree(formula)
    origin = node.origin
    changes = []
    if origin.activation_position < 0:
        origin = replace(
            origin,
            activation_position=position,
            activation_event_id=evaluator.trace.event(position).event_id,
        )
        changes.append(OriginChange(origin, "activated", formula, formula))

    def derive(child):
        return _derive(child.formula, evaluator, position, child)

    def result(tree, observations=(), updates=()):
        logical = canonicalize_progression(tree.formula)
        updates = tuple(changes) + tuple(updates)
        if formula not in (TOP, BOTTOM) and logical in (TOP, BOTTOM):
            updates += (
                OriginChange(
                    origin, "satisfied" if logical == TOP else "violated", formula, logical
                ),
            )
        return _Derivative(logical, tuple(observations), tree, updates)

    def combine(op, parts):
        logicals = [p.continuation for p in parts]
        logical = canonicalize_progression(op(tuple(logicals)))
        obs = tuple(o for p in parts for o in p.observations)
        updates = []
        kept = []
        for part in parts:
            unnecessary = (
                op is Or
                and logical == TOP
                and part.continuation != TOP
                and part.node.origin != origin
            )
            failed_alternative = op is Or and logical != BOTTOM and part.continuation == BOTTOM
            updates.extend(
                replace(c, status="unnecessary")
                if unnecessary
                else replace(c, status="alternative_failed")
                if failed_alternative and c.status == "violated"
                else c
                for c in part.changes
            )
            if unnecessary:
                updates.append(
                    OriginChange(
                        part.node.origin, "unnecessary", part.node.formula, part.node.formula
                    )
                )
            if part.continuation != (TOP if op is And else BOTTOM):
                if isinstance(part.node.formula, op):
                    kept.extend(part.node.children)
                else:
                    kept.append(part.node)
        if logical in (TOP, BOTTOM):
            tree = ContinuationNode(logical, origin)
        elif len(kept) == 1:
            tree = kept[0]
        else:
            tree = ContinuationNode(op(tuple(p.formula for p in kept)), origin, tuple(kept))
        return result(tree, obs, updates)

    if isinstance(formula, Truth):
        return result(ContinuationNode(formula, origin))
    if is_past_formula(formula):
        observation = evaluator.explain(formula, position)
        return result(
            ContinuationNode(TOP if observation.satisfied else BOTTOM, origin), (observation,)
        )
    if isinstance(formula, Not):
        child = derive(node.children[0])
        logical = canonicalize_progression(Not(child.continuation))
        tree = (
            ContinuationNode(logical, origin)
            if logical in (TOP, BOTTOM)
            else ContinuationNode(Not(child.node.formula), origin, (child.node,))
        )
        polarity_changes = tuple(
            replace(c, status="condition_false" if c.status == "violated" else "condition_true")
            if c.status in {"violated", "satisfied"}
            else c
            for c in child.changes
        )
        return result(tree, child.observations, polarity_changes)
    if isinstance(formula, (And, Or)):
        return combine(type(formula), tuple(derive(child) for child in node.children))
    if isinstance(formula, Implies):
        premise, consequence = node.children
        negated = ContinuationNode(Not(premise.formula), origin, (premise,))
        return combine(Or, (derive(negated), derive(consequence)))
    if isinstance(formula, (BoundedEventually, BoundedAlways, BoundedUntil)):
        retained_formula = replace(formula, bound=formula.bound - 1) if formula.bound else None
        if isinstance(formula, (BoundedEventually, BoundedAlways)):
            current = derive(node.children[0])
            if retained_formula is None:
                return current
            retained_node = replace(node, formula=retained_formula, origin=origin)
            retained = _Derivative(retained_formula, (), retained_node)
            return combine(
                Or if isinstance(formula, BoundedEventually) else And, (current, retained)
            )
        right = derive(node.children[1])
        if retained_formula is None:
            return right
        left = derive(node.children[0])
        retained_node = replace(node, formula=retained_formula, origin=origin)
        inner_formula = And((left.node.formula, retained_formula))
        inner = _Derivative(
            canonicalize_progression(inner_formula),
            left.observations,
            ContinuationNode(inner_formula, origin, (left.node, retained_node)),
            left.changes,
        )
        return combine(Or, (right, inner))
    if isinstance(formula, Next):
        return result(node.children[0])
    retained = _Derivative(canonicalize_progression(formula), (), replace(node, origin=origin))
    if isinstance(formula, (Eventually, Always)):
        return combine(
            Or if isinstance(formula, Eventually) else And, (derive(node.children[0]), retained)
        )
    if isinstance(formula, (Until, Release, WeakUntil, BoundedUntil)):
        left, right = (derive(c) for c in node.children)
        inner_op, outer_op = (And, Or) if isinstance(formula, (Until, WeakUntil)) else (Or, And)
        # Boolean composition uses the same canonicalizer; the retained temporal
        # template remains intact for its next activation.
        inner_formula = inner_op((left.node.formula, retained.node.formula))
        inner = _Derivative(
            canonicalize_progression(inner_formula),
            left.observations,
            ContinuationNode(inner_formula, origin, (left.node, retained.node)),
            left.changes,
        )
        return combine(outer_op, (right, inner))
    if isinstance(formula, (ForAll, Exists)):
        guarded = evaluator.guarded_quantifier_expansion(formula, position)
        if guarded is not None:
            _body, assignments = guarded
            template = node
            while isinstance(template.formula, type(formula)):
                template = template.children[0]
        else:
            template = node.children[0]
            constants = evaluator._active_domain(formula.variable.sort, position)
            assignments = ({formula.variable: c} for c in constants)
        return combine(
            And if isinstance(formula, ForAll) else Or,
            tuple(derive(bind(template, dict(a))) for a in assignments),
        )
    raise ProgressionInvariantError(f"unsupported continuation {type(formula).__name__}")


def _canonical_boolean(items: list[Formula], *, conjunction: bool) -> Formula:
    from .compiler import formula_key

    keyed = {formula_key(item): item for item in items}
    unique = set(keyed.values())
    for item in tuple(unique):
        complement = item.operand if isinstance(item, Not) else Not(item)
        if formula_key(complement) in keyed:
            return BOTTOM if conjunction else TOP
    absorbed = Or if conjunction else And
    unique = {
        item
        for item in unique
        if not (isinstance(item, absorbed) and any(formula_key(c) in keyed for c in item.operands))
    }
    ordered = sorted(unique, key=_formula_key)
    if not ordered:
        return TOP if conjunction else BOTTOM
    if len(ordered) == 1:
        return ordered[0]
    return And(tuple(ordered)) if conjunction else Or(tuple(ordered))


def _formula_key(formula: Formula) -> tuple:
    from .compiler import formula_key

    return formula_key(formula)


def _terminal_witness(
    derivative: _Derivative,
    event: Event,
    position: int,
) -> EvaluationResult:
    satisfied = derivative.continuation == TOP
    for observation in derivative.observations:
        if observation.satisfied is satisfied:
            return observation
    return EvaluationResult(
        satisfied,
        position,
        event_ids=(event.event_id,),
        message="formula progression reached a definitive continuation",
    )
