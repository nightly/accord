"""Certified spawned-response monitoring for task-scoped response rules.

The module deliberately implements a syntactic certificate, not a general
FO-LTL-to-automata compiler.  A certified program is progressed by temporal
derivatives whose states are canonical continuation formulas.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType

from ..domain.model import (
    Constant,
    Event,
    Interpretation,
    PredicateKind,
    Signature,
    Sorts,
    Trace,
    Variable,
)
from .semantics import Evaluator
from .syntax import (
    BOTTOM,
    TOP,
    Always,
    And,
    Atom,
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
    Since,
    Truth,
    Until,
    Yesterday,
    is_past_formula,
    substitute,
)
from .validation import validate_formula
from .verdict import EvaluationResult, Verdict, VerdictResult


class SpawnedCertificationError(ValueError):
    """A formula is outside the exact spawned-response fragment."""


class MonitorInvariantError(RuntimeError):
    """Certified runtime state is inconsistent with its committed trace."""


class ObligationStatus(str, Enum):
    ACTIVE = "active"
    DISCHARGED = "discharged"
    VIOLATED = "violated"


class ProgressKind(str, Enum):
    CLOCK = "clock"
    MILESTONE_CANDIDATE = "milestone_candidate"
    DISCHARGE = "discharge"
    VIOLATION = "violation"
    NEUTRAL = "neutral"


@dataclass(frozen=True, slots=True)
class SpawnedProgram:
    """Static certificate and guarded binding plan for one response rule."""

    rule_id: str
    formula: Formula
    task: Constant
    signature: Signature = field(compare=False, repr=False)
    variables: tuple[Variable, ...]
    quantified_rule: ForAll | None
    trigger: Formula
    response: Formula
    guard_atoms: tuple[Atom, ...]
    response_milestones: tuple[Formula, ...]
    task_locality_evidence: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SpawnedObligation:
    """One trigger-position/valuation child of a spawned program."""

    obligation_id: str
    rule_id: str
    birth_position: int
    birth_event: Event
    valuation: Mapping[Variable, Constant]
    original_response: Formula
    continuation: Formula
    status: ObligationStatus
    witness: EvaluationResult | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "valuation", MappingProxyType(dict(self.valuation)))


@dataclass(frozen=True, slots=True)
class MonitorConfiguration:
    """Immutable committed state for one spawned program."""

    rule_id: str
    last_position: int = -1
    obligations: tuple[SpawnedObligation, ...] = ()


@dataclass(frozen=True, slots=True)
class ObligationChange:
    obligation_id: str
    before: Formula
    after: Formula
    kind: ProgressKind
    witness: EvaluationResult | None = None


@dataclass(frozen=True, slots=True)
class MonitorTransition:
    before: MonitorConfiguration
    event: Event
    after: MonitorConfiguration
    spawned: tuple[SpawnedObligation, ...] = ()
    progressed: tuple[ObligationChange, ...] = ()
    discharged: tuple[SpawnedObligation, ...] = ()
    violated: tuple[SpawnedObligation, ...] = ()


@dataclass(frozen=True, slots=True)
class _Derivative:
    continuation: Formula
    observations: tuple[EvaluationResult, ...] = ()
    clocked: bool = False


def certify_spawned_program(
    rule_id: str,
    formula: Formula,
    task: Constant,
    signature: Signature,
) -> SpawnedProgram:
    """Compile a task-scoped triggered response into a static certificate."""

    if not rule_id.strip():
        raise SpawnedCertificationError("spawned rule identifier must be non-empty")
    if task.sort != Sorts.TASK:
        raise SpawnedCertificationError("spawned programs require a Task constant")
    issues = validate_formula(formula, signature)
    if issues:
        detail = "; ".join(f"{issue.code}: {issue.message}" for issue in issues)
        raise SpawnedCertificationError(detail)
    named_tasks = {
        term
        for atom in _all_atoms_deep(formula)
        for term in atom.terms
        if isinstance(term, Constant) and term.sort == Sorts.TASK
    }
    if named_tasks != {task}:
        raise SpawnedCertificationError(
            "spawned rule must name exactly its certified task identity"
        )
    if not isinstance(formula, Always):
        raise SpawnedCertificationError("spawned response rule must have outer form G(...)")

    variables: list[Variable] = []
    body = formula.operand
    quantified_rule: ForAll | None = body if isinstance(body, ForAll) else None
    while isinstance(body, ForAll):
        variables.append(body.variable)
        body = body.body
    if not isinstance(body, Implies):
        raise SpawnedCertificationError("spawned response rule must contain a guarded implication")
    trigger, response = body.premise, body.consequence
    if not is_past_formula(trigger):
        raise SpawnedCertificationError("spawn trigger must be local/past-only")

    guards = _required_event_guards(trigger, signature)
    if not guards:
        raise SpawnedCertificationError("spawn trigger requires a positive event guard")
    covered = {
        term
        for guard in guards
        for term in guard.terms
        if isinstance(term, Variable) and term in variables
    }
    missing = [variable for variable in variables if variable not in covered]
    if missing:
        names = ", ".join(f"{item.name}:{item.sort}" for item in missing)
        raise SpawnedCertificationError(f"unguarded outer variables: {names}")
    if variables and quantified_rule is None:  # pragma: no cover - construction invariant
        raise SpawnedCertificationError("missing universal binding plan")
    if not _mentions_task(trigger, task):
        raise SpawnedCertificationError("spawn trigger is not anchored to the program task")

    milestones: list[Formula] = []
    _certify_response(response, task, signature, milestones)
    _certify_lifecycle_compatibility(trigger, milestones, frozenset(variables))
    if formula.free_variables:
        raise SpawnedCertificationError("spawned response rules must be closed")

    evidence = tuple(
        sorted(
            {
                "pending milestones are false after certified task closure",
                "recognized lifecycle observations are mutually compatible",
                *(f"task-local milestone: {milestone}" for milestone in milestones),
            }
        )
    )
    return SpawnedProgram(
        rule_id,
        formula,
        task,
        signature,
        tuple(variables),
        quantified_rule,
        trigger,
        response,
        tuple(guards),
        tuple(milestones),
        evidence,
    )


def validate_spawned_shape(formula: Formula) -> None:
    """Validate the task-independent portion of a spawned certificate.

    Task locality, event kinds, and guarded-variable coverage are deliberately
    completed by :func:`certify_spawned_program` once a signature and task are
    available.  Explicit spawned registration never treats this preliminary
    check as a fallback path.
    """

    if not isinstance(formula, Always):
        raise SpawnedCertificationError("spawned response rule must have outer form G(...)")
    body = formula.operand
    while isinstance(body, ForAll):
        body = body.body
    if not isinstance(body, Implies):
        raise SpawnedCertificationError("spawned response rule must contain a guarded implication")
    if not is_past_formula(body.premise):
        raise SpawnedCertificationError("spawn trigger must be local/past-only")
    _validate_response_shape(body.consequence)


def initial_configuration(program: SpawnedProgram) -> MonitorConfiguration:
    return MonitorConfiguration(program.rule_id)


def canonicalize(formula: Formula) -> Formula:
    """Apply only structural Boolean identities and terminal reductions."""

    if isinstance(formula, (Truth, Atom)):
        return formula
    if isinstance(formula, And):
        items: list[Formula] = []
        for operand in formula.operands:
            child = canonicalize(operand)
            if child == BOTTOM:
                return BOTTOM
            if child == TOP:
                continue
            items.extend(child.operands if isinstance(child, And) else (child,))
        return _canonical_boolean(items, conjunction=True)
    if isinstance(formula, Or):
        items = []
        for operand in formula.operands:
            child = canonicalize(operand)
            if child == TOP:
                return TOP
            if child == BOTTOM:
                continue
            items.extend(child.operands if isinstance(child, Or) else (child,))
        return _canonical_boolean(items, conjunction=False)
    if isinstance(formula, Next):
        return Next(canonicalize(formula.operand))
    if isinstance(formula, Eventually):
        child = canonicalize(formula.operand)
        if child in {TOP, BOTTOM}:
            return child
        return Eventually(child)
    if isinstance(formula, Until):
        left = canonicalize(formula.left)
        right = canonicalize(formula.right)
        if right == TOP:
            return TOP
        if right == BOTTOM:
            return BOTTOM
        if left == BOTTOM:
            return right
        return Until(left, right)
    if is_past_formula(formula):
        return formula
    raise MonitorInvariantError(
        f"certified continuation contains unsupported {type(formula).__name__}"
    )


def step(
    program: SpawnedProgram,
    configuration: MonitorConfiguration,
    proposed_trace: Trace,
    event: Event,
    interpretation: Interpretation | None = None,
) -> MonitorTransition:
    """Purely derive one proposed monitor transition without mutating state."""

    if configuration.rule_id != program.rule_id:
        raise MonitorInvariantError("configuration belongs to a different spawned program")
    expected_position = configuration.last_position + 1
    if len(proposed_trace) != expected_position + 1:
        raise MonitorInvariantError(
            "proposed trace must extend the committed configuration by exactly one event"
        )
    if proposed_trace.event(expected_position) != event:
        raise MonitorInvariantError("transition event is not the proposed trace suffix")
    if proposed_trace.signature is not program.signature:
        # Signatures are mutable registries, so identity is part of the certificate.
        raise MonitorInvariantError("proposed trace uses a different certified signature")

    evaluator = Evaluator(proposed_trace, interpretation)
    obligations: list[SpawnedObligation] = []
    changes: list[ObligationChange] = []
    discharged: list[SpawnedObligation] = []
    violated: list[SpawnedObligation] = []

    for child in configuration.obligations:
        if child.status is not ObligationStatus.ACTIVE:
            obligations.append(child)
            continue
        derivative = _derive(child.continuation, evaluator, expected_position)
        updated = _updated_child(child, derivative)
        obligations.append(updated)
        change = ObligationChange(
            child.obligation_id,
            child.continuation,
            updated.continuation,
            _progress_kind(updated, derivative),
            updated.witness,
        )
        changes.append(change)
        if updated.status is ObligationStatus.DISCHARGED:
            discharged.append(updated)
        elif updated.status is ObligationStatus.VIOLATED:
            violated.append(updated)

    spawned: list[SpawnedObligation] = []
    for ordinal, valuation in enumerate(_trigger_valuations(program, evaluator, expected_position)):
        instantiated = substitute(program.response, valuation)
        derivative = _derive(instantiated, evaluator, expected_position)
        status = _status(derivative.continuation)
        witness = _terminal_witness(derivative) if status is not ObligationStatus.ACTIVE else None
        child = SpawnedObligation(
            f"{program.rule_id}@{expected_position}:{ordinal}",
            program.rule_id,
            expected_position,
            event,
            valuation,
            instantiated,
            derivative.continuation,
            status,
            witness,
        )
        obligations.append(child)
        spawned.append(child)
        if status is ObligationStatus.DISCHARGED:
            discharged.append(child)
        elif status is ObligationStatus.VIOLATED:
            violated.append(child)

    if _closes_task(event, program.task):
        closed: list[SpawnedObligation] = []
        for child in obligations:
            if child.status is not ObligationStatus.ACTIVE:
                closed.append(child)
                continue
            witness = EvaluationResult(
                False,
                expected_position,
                child.valuation,
                (child.birth_event.event_id, event.event_id),
                "task closed while the certified task-local continuation remained pending",
            )
            updated = SpawnedObligation(
                child.obligation_id,
                child.rule_id,
                child.birth_position,
                child.birth_event,
                child.valuation,
                child.original_response,
                BOTTOM,
                ObligationStatus.VIOLATED,
                witness,
            )
            closed.append(updated)
            violated.append(updated)
            spawned_index = next(
                (
                    index
                    for index, spawned_child in enumerate(spawned)
                    if spawned_child.obligation_id == child.obligation_id
                ),
                None,
            )
            if spawned_index is not None:
                spawned[spawned_index] = updated
                continue
            change_index = next(
                (
                    index
                    for index, change in enumerate(changes)
                    if change.obligation_id == child.obligation_id
                ),
                None,
            )
            replacement = ObligationChange(
                child.obligation_id,
                (changes[change_index].before if change_index is not None else child.continuation),
                BOTTOM,
                ProgressKind.VIOLATION,
                witness,
            )
            if change_index is None:
                changes.append(replacement)
            else:
                changes[change_index] = replacement
        obligations = closed

    after = MonitorConfiguration(program.rule_id, expected_position, tuple(obligations))
    return MonitorTransition(
        configuration,
        event,
        after,
        tuple(spawned),
        tuple(changes),
        tuple(discharged),
        tuple(violated),
    )


def configuration_verdict(
    configuration: MonitorConfiguration,
    *,
    task_closed: bool,
) -> VerdictResult:
    """Extract the three-valued rule verdict from a committed configuration."""

    for child in configuration.obligations:
        if child.status is ObligationStatus.VIOLATED:
            return VerdictResult(Verdict.FALSE, child.witness, "spawned obligation violated")
    if task_closed:
        if any(child.status is ObligationStatus.ACTIVE for child in configuration.obligations):
            raise MonitorInvariantError("task closed with a pending certified continuation")
        return VerdictResult(Verdict.TRUE)
    return VerdictResult(Verdict.PENDING)


def replay_spawned_program(
    program: SpawnedProgram,
    trace: Trace,
    interpretation: Interpretation | None = None,
) -> tuple[MonitorConfiguration, tuple[MonitorTransition, ...]]:
    """Replay a trace through the pure transition function for offline checks."""

    configuration = initial_configuration(program)
    transitions: list[MonitorTransition] = []
    for position, event in enumerate(trace.events):
        prefix = Trace(trace.signature, trace.events[: position + 1], trace.configured_constants)
        transition = step(program, configuration, prefix, event, interpretation)
        transitions.append(transition)
        configuration = transition.after
    return configuration, tuple(transitions)


def _derive(formula: Formula, evaluator: Evaluator, position: int) -> _Derivative:
    from .progression import _derive as derive
    from .syntax import children

    result = derive(formula, evaluator, position)

    def clocked(node):
        if isinstance(node, Next):
            return True
        if is_past_formula(node):
            return False
        return any(clocked(c) for c in children(node))

    return _Derivative(result.continuation, result.observations, clocked(formula))


def _updated_child(child: SpawnedObligation, derivative: _Derivative) -> SpawnedObligation:
    status = _status(derivative.continuation)
    witness = _terminal_witness(derivative) if status is not ObligationStatus.ACTIVE else None
    return SpawnedObligation(
        child.obligation_id,
        child.rule_id,
        child.birth_position,
        child.birth_event,
        child.valuation,
        child.original_response,
        derivative.continuation,
        status,
        witness,
    )


def _status(continuation: Formula) -> ObligationStatus:
    if continuation == TOP:
        return ObligationStatus.DISCHARGED
    if continuation == BOTTOM:
        return ObligationStatus.VIOLATED
    return ObligationStatus.ACTIVE


def _terminal_witness(derivative: _Derivative) -> EvaluationResult | None:
    satisfied = derivative.continuation == TOP
    for witness in derivative.observations:
        if witness.satisfied is satisfied:
            return witness
    return derivative.observations[0] if derivative.observations else None


def _progress_kind(child: SpawnedObligation, derivative: _Derivative) -> ProgressKind:
    if child.status is ObligationStatus.DISCHARGED:
        return ProgressKind.DISCHARGE
    if child.status is ObligationStatus.VIOLATED:
        return ProgressKind.VIOLATION
    if any(witness.satisfied for witness in derivative.observations):
        return ProgressKind.MILESTONE_CANDIDATE
    if derivative.clocked:
        return ProgressKind.CLOCK
    return ProgressKind.NEUTRAL


def _trigger_valuations(
    program: SpawnedProgram,
    evaluator: Evaluator,
    position: int,
) -> tuple[Mapping[Variable, Constant], ...]:
    if program.quantified_rule is None:
        return ({},) if evaluator.check(program.trigger, position) else ()
    candidates = evaluator.guarded_bindings(program.quantified_rule, position)
    return tuple(
        valuation
        for valuation in candidates
        if evaluator.check(program.trigger, position, valuation)
    )


def _canonical_boolean(items: list[Formula], *, conjunction: bool) -> Formula:
    unique = sorted(set(items), key=_formula_key)
    if not unique:
        return TOP if conjunction else BOTTOM
    if len(unique) == 1:
        return unique[0]
    return And(tuple(unique)) if conjunction else Or(tuple(unique))


def _formula_key(formula: Formula) -> tuple:
    from .compiler import formula_key

    return formula_key(formula)


def _required_event_guards(formula: Formula, signature: Signature) -> tuple[Atom, ...]:
    if isinstance(formula, Atom):
        return (formula,) if signature.get(formula.predicate).kind is PredicateKind.EVENT else ()
    if isinstance(formula, And):
        return tuple(
            guard
            for operand in formula.operands
            for guard in _required_event_guards(operand, signature)
        )
    if isinstance(formula, Exists):
        return _required_event_guards(formula.body, signature)
    if isinstance(formula, (Once, Historically, Yesterday)):
        return _required_event_guards(formula.operand, signature)
    if isinstance(formula, Since):
        return _required_event_guards(formula.right, signature)
    return ()


def _certify_response(
    formula: Formula,
    task: Constant,
    signature: Signature,
    milestones: list[Formula],
) -> None:
    if is_past_formula(formula):
        if _is_task_local_milestone(formula, task, signature):
            milestones.append(formula)
            return
        if isinstance(formula, (And, Or)):
            for operand in formula.operands:
                _certify_response(operand, task, signature, milestones)
            return
        raise SpawnedCertificationError(
            f"response leaf is not a positive task-local milestone: {formula}"
        )
    if isinstance(formula, (And, Or)):
        for operand in formula.operands:
            _certify_response(operand, task, signature, milestones)
        return
    if isinstance(formula, (Next, Eventually)):
        _certify_response(formula.operand, task, signature, milestones)
        return
    if isinstance(formula, Until):
        _certify_response(formula.left, task, signature, milestones)
        _certify_response(formula.right, task, signature, milestones)
        return
    raise SpawnedCertificationError(f"unsupported response operator {type(formula).__name__}")


def _validate_response_shape(formula: Formula) -> None:
    if is_past_formula(formula):
        return
    if isinstance(formula, (And, Or)):
        for operand in formula.operands:
            _validate_response_shape(operand)
        return
    if isinstance(formula, (Next, Eventually)):
        _validate_response_shape(formula.operand)
        return
    if isinstance(formula, Until):
        _validate_response_shape(formula.left)
        _validate_response_shape(formula.right)
        return
    raise SpawnedCertificationError(f"unsupported response operator {type(formula).__name__}")


def _is_task_local_milestone(
    formula: Formula,
    task: Constant,
    signature: Signature,
) -> bool:
    """Recognize positive direct or lifecycle-anchored observations."""

    if isinstance(formula, Exists):
        return _is_task_local_milestone(formula.body, task, signature)
    if isinstance(formula, Or):
        return bool(formula.operands) and all(
            _is_task_local_milestone(item, task, signature) for item in formula.operands
        )
    if isinstance(formula, Atom):
        return (
            signature.get(formula.predicate).kind is PredicateKind.EVENT
            and formula.predicate not in {"BeginTask", "EndTask"}
            and task in formula.terms
        )
    if not isinstance(formula, And):
        return False

    atoms = tuple(_positive_current_atoms(formula))
    anchors = tuple(_lifecycle_anchors(formula, task))
    if not atoms:
        return False
    current_starts = {
        atom.terms[0]
        for atom in atoms
        if atom.predicate == "Start" and len(atom.terms) == 3 and atom.terms[2] == task
    }
    anchored_calls = {anchor.terms[0] for anchor in anchors} | current_starts
    has_terminal: set[object] = set()
    kinds_by_call: dict[object, set[str]] = {}
    for atom in atoms:
        if signature.get(atom.predicate).kind is not PredicateKind.EVENT:
            return False
        if task in atom.terms:
            continue
        if not atom.terms or atom.terms[0] not in anchored_calls:
            return False
        call = atom.terms[0]
        if atom.predicate in {"Return", "Fail"}:
            has_terminal.add(call)
            kinds_by_call.setdefault(call, set()).add(atom.predicate)
        elif atom.predicate.startswith("Result_") or (
            atom.predicate.startswith("Arg_") and call in current_starts
        ):
            pass
        else:
            return False
    if any(len(kinds) > 1 for kinds in kinds_by_call.values()):
        return False
    return all(
        not atom.predicate.startswith("Result_") or atom.terms[0] in has_terminal for atom in atoms
    )


def _positive_current_atoms(formula: Formula) -> tuple[Atom, ...]:
    if isinstance(formula, Atom):
        return (formula,)
    if isinstance(formula, And):
        return tuple(
            atom for operand in formula.operands for atom in _positive_current_atoms(operand)
        )
    if isinstance(formula, Exists):
        return _positive_current_atoms(formula.body)
    # Past anchors do not constitute the current observation.
    return ()


def _lifecycle_anchors(formula: Formula, task: Constant) -> tuple[Atom, ...]:
    from .closed_tail import necessary_start_witnesses

    return necessary_start_witnesses(formula, task)


def _all_atoms(formula: Formula) -> tuple[Atom, ...]:
    if isinstance(formula, Atom):
        return (formula,)
    if isinstance(formula, (And, Or)):
        return tuple(atom for item in formula.operands for atom in _all_atoms(item))
    if isinstance(formula, Exists):
        return _all_atoms(formula.body)
    return ()


def _certify_lifecycle_compatibility(
    trigger: Formula,
    milestones: list[Formula],
    outer_variables: frozenset[Variable],
) -> None:
    """Reject simple call-lifecycle contradictions across response leaves."""

    trigger_state: dict[object, str] = {}
    for atom in _all_atoms_with_temporal(trigger):
        if not atom.terms:
            continue
        call = atom.terms[0]
        if not isinstance(call, Constant) and call not in outer_variables:
            continue
        if atom.predicate == "Start":
            trigger_state[call] = "started"
        elif atom.predicate in {"Return", "Fail"}:
            trigger_state[call] = "terminated"

    starts: dict[object, list[tuple[object, ...]]] = {}
    terminals: dict[object, list[str]] = {}
    for milestone in milestones:
        for atom in _positive_current_atoms(milestone):
            if not atom.terms:
                continue
            call = atom.terms[0]
            if not isinstance(call, Constant) and call not in outer_variables:
                continue
            if atom.predicate == "Start":
                if trigger_state.get(call) in {"started", "terminated"}:
                    raise SpawnedCertificationError(
                        "response would restart a call already observed by its trigger"
                    )
                starts.setdefault(call, []).append(tuple(atom.terms[1:]))
            elif atom.predicate in {"Return", "Fail"}:
                if trigger_state.get(call) == "terminated":
                    raise SpawnedCertificationError(
                        "response would terminate a call already ended by its trigger"
                    )
                terminals.setdefault(call, []).append(atom.predicate)
    if any(len(descriptions) > 1 for descriptions in starts.values()):
        raise SpawnedCertificationError(
            "response contains incompatible Start milestones for one call"
        )
    if any(len(kinds) > 1 for kinds in terminals.values()):
        raise SpawnedCertificationError(
            "response contains repeated or incompatible terminal milestones for one call"
        )
    if set(starts) & set(terminals):
        raise SpawnedCertificationError(
            "response mixes Start and terminal milestones for one outer call"
        )


def _mentions_task(formula: Formula, task: Constant) -> bool:
    return any(task in atom.terms for atom in _all_atoms_with_temporal(formula))


def _all_atoms_with_temporal(formula: Formula) -> tuple[Atom, ...]:
    if isinstance(formula, Atom):
        return (formula,)
    if isinstance(formula, (And, Or)):
        return tuple(atom for item in formula.operands for atom in _all_atoms_with_temporal(item))
    if isinstance(formula, (Once, Historically, Yesterday)):
        return _all_atoms_with_temporal(formula.operand)
    if isinstance(formula, Since):
        return _all_atoms_with_temporal(formula.left) + _all_atoms_with_temporal(formula.right)
    if isinstance(formula, Exists):
        return _all_atoms_with_temporal(formula.body)
    return ()


def _all_atoms_deep(formula: Formula) -> tuple[Atom, ...]:
    if isinstance(formula, Atom):
        return (formula,)
    if isinstance(formula, (And, Or)):
        return tuple(atom for item in formula.operands for atom in _all_atoms_deep(item))
    if isinstance(formula, Implies):
        return _all_atoms_deep(formula.premise) + _all_atoms_deep(formula.consequence)
    if isinstance(
        formula,
        (Next, Eventually, Always, Once, Historically, Yesterday, Not),
    ):
        return _all_atoms_deep(formula.operand)
    if isinstance(formula, (Until, Since)):
        return _all_atoms_deep(formula.left) + _all_atoms_deep(formula.right)
    if isinstance(formula, (ForAll, Exists)):
        return _all_atoms_deep(formula.body)
    return ()


def _closes_task(event: Event, task: Constant) -> bool:
    return any(fact.predicate == "EndTask" and fact.arguments == (task,) for fact in event.facts)
