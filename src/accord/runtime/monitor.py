"""Progression-backed bad-prefix screening for one tool-using agent."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Protocol

from ..domain import (
    CallProposal,
    Constant,
    Event,
    Interpretation,
    Signature,
    Sorts,
    Trace,
)
from ..logic import EvaluationResult, Evaluator, Formula, Verdict, VerdictResult, is_past_formula
from ..logic.progression import (
    ProgressionConfiguration,
    ProgressionProgram,
    certify_progression_program,
    initial_progression_configuration,
    progression_configuration_verdict,
    progression_step,
    validate_progression_profile,
)
from ..logic.spawned import (
    MonitorConfiguration,
    SpawnedProgram,
    certify_spawned_program,
    initial_configuration,
    step,
)
from ..logic.spawned import (
    configuration_verdict as spawned_configuration_verdict,
)
from ..logic.syntax import Always, And, Atom, Exists, ForAll, Implies, Once, Or, Since
from ..policies import OperationalRole, RuleScope, WeightedRule


class ResponsePolicy(str, Enum):
    BLOCK = "block"


class ShieldDecisionKind(str, Enum):
    ALLOW = "allow"
    PREVENT = "prevent"


class CandidateKind(str, Enum):
    OPERATION = "operation"
    CALL_RETURN = "call_return"
    CALL_FAIL = "call_fail"
    TASK_BEGIN = "task_begin"
    TASK_END = "task_end"
    CONTROL_EVENT = "control_event"


class CheckerKind(str, Enum):
    SAFETY_INVARIANT = "safety_invariant"
    SPAWNED_RESPONSE = "spawned_response"
    PROGRESSION = "progression"
    COMPILED = "compiled"


@dataclass(frozen=True, slots=True)
class MonitorCapabilities:
    good_sound: bool
    good_exact: bool
    bad_sound: bool
    bad_exact: bool
    closure_exact: bool
    shielding_eligible: bool = False

    def require(self, rule: WeightedRule) -> None:
        if not self.good_sound or not self.bad_sound:
            raise ValueError("monitoring requires sound definitive verdicts")
        if OperationalRole.TERMINAL_SCORE in rule.roles and rule.scope is not RuleScope.TASK:
            raise ValueError("terminal scoring requires task scope")
        if OperationalRole.TERMINAL_SCORE in rule.roles and not self.closure_exact:
            raise ValueError("terminal scoring requires closure-exact settlement")
        if (
            OperationalRole.BAD_PREFIX_RESPONSE in rule.roles
            and rule.scope is RuleScope.TASK
            and not self.closure_exact
        ):
            raise ValueError("task-scoped bad-prefix response requires closure-exact settlement")
        if OperationalRole.EXACT_ATTEMPT_AUDIT in rule.roles and not self.bad_exact:
            raise ValueError("exact attempt audit requires Bad-exact settlement")


class MonitorInvariantError(RuntimeError):
    """A certified backend failed one of its advertised guarantees."""


@dataclass(frozen=True, slots=True)
class MonitorPreview:
    after: object
    verdict: VerdictResult
    diagnostic: object


class ContinuationBackend(Protocol):
    kind: CheckerKind

    def certify(
        self,
        rule_id: str,
        formula: Formula,
        task: Constant | None,
        signature: Signature,
    ) -> tuple[object, MonitorCapabilities]: ...

    def initial(self, program: object) -> object: ...

    def preview(
        self,
        program: object,
        state: object,
        proposed_trace: Trace,
        event: Event,
        interpretation: Interpretation,
    ) -> MonitorPreview: ...


class CertifiedMonitor(Protocol):
    """One rule bound to a certified backend program and capability set."""

    rule: WeightedRule
    response: ResponsePolicy
    checker: ContinuationBackend
    program: object
    capabilities: MonitorCapabilities
    admission_diagnostics: tuple[str, ...]
    applies_to: Callable[[Candidate], bool]

    @property
    def rule_id(self) -> str: ...

    def verdict(
        self,
        trace: Trace,
        interpretation: Interpretation,
        task: Constant,
    ) -> VerdictResult: ...


@dataclass(frozen=True, slots=True)
class Candidate:
    event: Event
    task: Constant
    kind: CandidateKind
    proposal: CallProposal | None = None


@dataclass(frozen=True, slots=True)
class AttemptWitness:
    rule_id: str
    valuation: Mapping[str, Constant]
    event_ids: tuple[str, ...]
    detail: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "valuation", MappingProxyType(dict(self.valuation)))


@dataclass(frozen=True, slots=True)
class CandidateAttempt:
    attempt_id: str
    history_length: int
    candidate: Candidate
    decision: ShieldDecisionKind
    response: ResponsePolicy | None = None
    witnesses: tuple[AttemptWitness, ...] = ()
    winning_successor: bool | None = None
    origin: str = "agent"
    """`agent` for the policy's own proposals, `repair` for calls a Repair shield executes."""


@dataclass(frozen=True, slots=True)
class SafetyProgram:
    rule_id: str
    formula: Always
    task: Constant
    signature: Signature = field(compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class SafetyConfiguration:
    rule_id: str
    last_position: int = -1
    result: VerdictResult = field(default_factory=lambda: VerdictResult(Verdict.PENDING))


@dataclass(frozen=True, slots=True)
class SafetyTransition:
    before: SafetyConfiguration
    event: Event
    after: SafetyConfiguration


class SafetyInvariantChecker:
    kind = CheckerKind.SAFETY_INVARIANT

    def validate(self, formula: Formula) -> None:
        if not isinstance(formula, Always) or not is_past_formula(formula.operand):
            raise ValueError("safety checker requires G psi with local/past psi")

    def certify(
        self,
        rule_id: str,
        formula: Formula,
        task: Constant | None,
        signature: Signature,
    ) -> tuple[SafetyProgram, MonitorCapabilities]:
        self.validate(formula)
        if task is None:
            raise ValueError("closure-exact safety certification requires a task")
        named_tasks = {
            term
            for item in _formula_atoms(formula)
            for term in item.terms
            if isinstance(term, Constant) and term.sort == Sorts.TASK
        }
        if named_tasks != {task}:
            raise ValueError("safety rule must name exactly its certified task")
        body = formula.operand
        while isinstance(body, ForAll):
            body = body.body
        if not isinstance(body, Implies) or not _has_quiescent_guard(body.premise, task):
            raise ValueError(
                "safety closure certificate requires a task-local quiescent event guard"
            )
        return (
            SafetyProgram(rule_id, formula, task, signature),
            MonitorCapabilities(True, False, True, True, True),
        )

    def initial(self, program: object) -> SafetyConfiguration:
        assert isinstance(program, SafetyProgram)
        return SafetyConfiguration(program.rule_id)

    def preview(
        self,
        program: object,
        state: object,
        proposed_trace: Trace,
        event: Event,
        interpretation: Interpretation,
    ) -> MonitorPreview:
        assert isinstance(program, SafetyProgram)
        assert isinstance(state, SafetyConfiguration)
        if state.result.verdict in {Verdict.TRUE, Verdict.FALSE}:
            after = SafetyConfiguration(program.rule_id, state.last_position + 1, state.result)
        else:
            position = state.last_position + 1
            evaluator = Evaluator(proposed_trace, interpretation)
            if not evaluator.check(program.formula.operand, position=position):
                child = evaluator.explain(program.formula.operand, position=position)
                witness = EvaluationResult(
                    False,
                    child.position,
                    child.valuation,
                    child.event_ids,
                    f"global condition failed: {child.message}",
                )
                result = VerdictResult(Verdict.FALSE, witness)
            elif _closes(event, program.task):
                result = VerdictResult(Verdict.TRUE, reason="certified task-local safety closure")
            else:
                result = VerdictResult(Verdict.PENDING)
            after = SafetyConfiguration(program.rule_id, position, result)
        transition = SafetyTransition(state, event, after)
        return MonitorPreview(after, after.result, transition)

    def verdict(
        self,
        trace: Trace,
        formula: Formula,
        interpretation: Interpretation,
        *,
        task: Constant | None,
        task_closed: bool,
    ) -> VerdictResult:
        if task is None:
            raise ValueError("safety verdict requires a task")
        program, _capabilities = self.certify("offline-safety-rule", formula, task, trace.signature)
        return _replay_backend(self, program, trace, interpretation).verdict


class SpawnedResponseChecker:
    """Exact replay checker for explicitly certified spawned programs."""

    kind = CheckerKind.SPAWNED_RESPONSE

    def validate(self, formula: Formula) -> None:
        validate_progression_profile(formula)

    def certify(
        self,
        rule_id: str,
        formula: Formula,
        task: Constant | None,
        signature: Signature,
    ) -> tuple[SpawnedProgram, MonitorCapabilities]:
        if task is None:
            raise ValueError("spawned-response certification requires a task")
        return (
            certify_spawned_program(rule_id, formula, task, signature),
            MonitorCapabilities(True, False, True, True, True),
        )

    def initial(self, program: object) -> MonitorConfiguration:
        assert isinstance(program, SpawnedProgram)
        return initial_configuration(program)

    def preview(
        self,
        program: object,
        state: object,
        proposed_trace: Trace,
        event: Event,
        interpretation: Interpretation,
    ) -> MonitorPreview:
        assert isinstance(program, SpawnedProgram)
        assert isinstance(state, MonitorConfiguration)
        transition = step(program, state, proposed_trace, event, interpretation)
        verdict = spawned_configuration_verdict(
            transition.after,
            task_closed=program.task in proposed_trace.closed_tasks,
        )
        return MonitorPreview(transition.after, verdict, transition)

    def verdict(
        self,
        trace: Trace,
        formula: Formula,
        interpretation: Interpretation,
        *,
        task: Constant | None,
        task_closed: bool,
    ) -> VerdictResult:
        if task is None:
            raise ValueError("spawned-response verdicts require a task")
        program, _capabilities = self.certify(
            "offline-spawned-rule", formula, task, trace.signature
        )
        return _replay_backend(self, program, trace, interpretation).verdict


class ProgressionChecker:
    """Formula-level progression with explicit syntactic settlement boundaries."""

    kind = CheckerKind.PROGRESSION

    def validate(self, formula: Formula) -> None:
        validate_progression_profile(formula)

    def certify(
        self,
        rule_id: str,
        formula: Formula,
        task: Constant | None,
        signature: Signature,
    ) -> tuple[ProgressionProgram, MonitorCapabilities]:
        program = certify_progression_program(rule_id, formula, signature, task)
        return (
            program,
            MonitorCapabilities(True, False, True, False, program.closure.certified),
        )

    def initial(self, program: object) -> ProgressionConfiguration:
        assert isinstance(program, ProgressionProgram)
        return initial_progression_configuration(program)

    def preview(
        self,
        program: object,
        state: object,
        proposed_trace: Trace,
        event: Event,
        interpretation: Interpretation,
    ) -> MonitorPreview:
        assert isinstance(program, ProgressionProgram)
        assert isinstance(state, ProgressionConfiguration)
        transition = progression_step(program, state, proposed_trace, event, interpretation)
        verdict = progression_configuration_verdict(transition.after)
        return MonitorPreview(transition.after, verdict, transition)

    def verdict(
        self,
        trace: Trace,
        formula: Formula,
        interpretation: Interpretation,
        *,
        task: Constant | None,
        task_closed: bool,
    ) -> VerdictResult:
        del task_closed
        program, _capabilities = self.certify(
            "offline-progression-rule", formula, task, trace.signature
        )
        return _replay_backend(self, program, trace, interpretation).verdict


class CompiledChecker:
    kind = CheckerKind.COMPILED

    def certify(self, rule_id, formula, task, signature, *, limits=None, settlement=True):
        from ..logic.continuation import ContinuationPlan

        plan = ContinuationPlan(
            rule_id, formula, signature, task, limits=limits, settlement=settlement
        )
        return plan, plan.capabilities

    def initial(self, program):
        return program.initial()

    def preview(self, program, state, proposed_trace, event, interpretation):
        transition = state.step(proposed_trace, event, interpretation)
        return MonitorPreview(transition.after, transition.after.verdict(), transition)

    def verdict(self, trace, formula, interpretation, *, task, task_closed):
        program, _ = self.certify("offline-compiled", formula, task, trace.signature)
        return _replay_backend(self, program, trace, interpretation).verdict


def _is_task_completion_eventuality(formula, task):
    """Only F exists c. Return(c) & O Start(c, a fixed operation, this task)."""
    from ..logic import Eventually, Once

    if (
        task is None
        or not isinstance(formula, Eventually)
        or not isinstance(formula.operand, Exists)
    ):
        return False
    variable, body = formula.operand.variable, formula.operand.body
    if not isinstance(body, And) or len(body.operands) != 2:
        return False
    returned = [
        x
        for x in body.operands
        if isinstance(x, Atom) and x.predicate == "Return" and x.terms == (variable,)
    ]
    starts = [
        x.operand
        for x in body.operands
        if isinstance(x, Once) and isinstance(x.operand, Atom) and x.operand.predicate == "Start"
    ]
    return bool(
        returned
        and starts
        and starts[0].terms[0] == variable
        and isinstance(starts[0].terms[1], Constant)
        and starts[0].terms[2] == task
    )


COMPILED_CHECKER = CompiledChecker()
SAFETY_INVARIANT_CHECKER = SafetyInvariantChecker()
SPAWNED_RESPONSE_CHECKER = SpawnedResponseChecker()
PROGRESSION_CHECKER = ProgressionChecker()


def _formula_atoms(formula: Formula) -> tuple[Atom, ...]:
    if isinstance(formula, Atom):
        return (formula,)
    if isinstance(formula, (And, Or)):
        return tuple(atom for child in formula.operands for atom in _formula_atoms(child))
    if isinstance(formula, Implies):
        return (*_formula_atoms(formula.premise), *_formula_atoms(formula.consequence))
    if isinstance(formula, (ForAll, Exists)):
        return _formula_atoms(formula.body)
    if isinstance(formula, Since):
        return (*_formula_atoms(formula.left), *_formula_atoms(formula.right))
    operand = getattr(formula, "operand", None)
    return _formula_atoms(operand) if isinstance(operand, Formula) else ()


def _has_quiescent_guard(formula: Formula, task: Constant) -> bool:
    if isinstance(formula, Atom):
        return (
            (formula.predicate == "Start" and len(formula.terms) == 3 and formula.terms[2] == task)
            or (
                formula.predicate in {"BeginTask", "EndTask", "Shutdown"}
                and formula.terms == (task,)
            )
            or (
                formula.predicate == "Correct"
                and len(formula.terms) == 3
                and formula.terms[0] == task
            )
        )
    if isinstance(formula, And):
        if any(_has_quiescent_guard(child, task) for child in formula.operands):
            return True

        # A settlement is task-local when the same call has an earlier Start
        # in this task. Trace validation forbids both reusing call IDs and any
        # settlement after its task closes. Inspect only positive conjuncts in
        # this lexical scope; an unrelated past Start does not anchor Return.
        def conjuncts(node):
            if isinstance(node, And):
                return tuple(item for child in node.operands for item in conjuncts(child))
            return (node,)

        required = conjuncts(formula)
        settled = {
            node.terms[0]
            for node in required
            if isinstance(node, Atom)
            and node.predicate in {"Return", "Fail"}
            and len(node.terms) == 1
        }
        return any(
            isinstance(earlier, Atom)
            and earlier.predicate == "Start"
            and len(earlier.terms) == 3
            and earlier.terms[0] in settled
            and earlier.terms[2] == task
            for node in required
            if isinstance(node, Once)
            for earlier in conjuncts(node.operand)
        )
    if isinstance(formula, Or):
        return bool(formula.operands) and all(
            _has_quiescent_guard(child, task) for child in formula.operands
        )
    if isinstance(formula, Exists):
        return _has_quiescent_guard(formula.body, task)
    # A universal inside a premise can be vacuously true on an empty domain;
    # it does not supply a necessary current event. Leading rule universals
    # are stripped by SafetyInvariantChecker before this guard analysis.
    return False


def _closes(event: Event, task: Constant) -> bool:
    return any(fact.predicate == "EndTask" and fact.arguments == (task,) for fact in event.facts)


def _replay_backend(
    backend: ContinuationBackend,
    program: object,
    trace: Trace,
    interpretation: Interpretation,
) -> MonitorPreview:
    if getattr(program, "signature", trace.signature) is not trace.signature:
        if program.signature.predicates != trace.signature.predicates:
            raise ValueError("offline replay signature differs from certified signature")
        # Offline callers may deserialize an equivalent signature registry.
        # Re-certify a fresh plan; never attach a live state to another plan.
        if backend.kind is CheckerKind.COMPILED:
            program, _ = backend.certify(
                program.rule_id,
                program.formula,
                program.task,
                trace.signature,
                limits=program.solver.limits,
            )
        else:
            program, _ = backend.certify(
                program.rule_id, program.formula, program.task, trace.signature
            )
    state = backend.initial(program)
    initial = (
        state.verdict()
        if callable(getattr(state, "verdict", None))
        else getattr(state, "result", VerdictResult(Verdict.PENDING))
    )
    latest = MonitorPreview(state, initial, None)
    prefix = Trace(trace.signature, (), trace.configured_constants)
    for event in trace.events:
        prefix = prefix.append(event)
        latest = backend.preview(program, state, prefix, event, interpretation)
        state = latest.after
    return latest


def _all_candidates(_: Candidate) -> bool:
    return True


@dataclass(frozen=True, slots=True)
class EnforcementRule:
    rule: WeightedRule
    response: ResponsePolicy
    checker: ContinuationBackend
    program: object
    capabilities: MonitorCapabilities
    admission_diagnostics: tuple[str, ...] = ()
    applies_to: Callable[[Candidate], bool] = field(
        default=_all_candidates,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "response", ResponsePolicy(self.response))
        object.__setattr__(self, "admission_diagnostics", tuple(self.admission_diagnostics))
        if not callable(self.applies_to):
            raise TypeError("applies_to must be callable")
        self.capabilities.require(self.rule)

    @property
    def rule_id(self) -> str:
        return self.rule.rule_id

    def verdict(
        self, trace: Trace, interpretation: Interpretation, task: Constant
    ) -> VerdictResult:
        del task
        result = _replay_backend(self.checker, self.program, trace, interpretation).verdict
        if (
            self.capabilities.closure_exact
            and self.rule.scope is RuleScope.TASK
            and (program_task := getattr(self.program, "task", None)) is not None
            and any(_closes(event, program_task) for event in trace.events)
            and result.verdict is Verdict.PENDING
        ):
            raise MonitorInvariantError(f"closure-exact monitor {self.rule_id!r} remained Pending")
        return result


def admit_rule(
    rule: WeightedRule,
    task: Constant,
    signature: Signature,
    *,
    response: ResponsePolicy = ResponsePolicy.BLOCK,
    preferred: CheckerKind | str | ContinuationBackend | None = None,
    solver_limits=None,
    settlement_policy="preserve",
    applies_to: Callable[[Candidate], bool] = _all_candidates,
) -> EnforcementRule:
    """Bind monitor capabilities."""

    if settlement_policy not in {"preserve", "role_minimum"}:
        raise ValueError("unknown settlement policy")
    backends: tuple[ContinuationBackend, ...] = (
        COMPILED_CHECKER,
        SAFETY_INVARIANT_CHECKER,
        SPAWNED_RESPONSE_CHECKER,
        PROGRESSION_CHECKER,
    )
    if preferred is not None:
        kind = preferred.kind if hasattr(preferred, "kind") else CheckerKind(preferred)
        backends = tuple(backend for backend in backends if backend.kind is kind)
    from ..logic.tableau import SolverUnavailable

    failures = []
    candidates = []
    bound_task = task if rule.scope is RuleScope.TASK else None
    for backend in backends:
        try:
            if backend.kind is CheckerKind.COMPILED:
                program, capabilities = backend.certify(
                    rule.rule_id,
                    rule.formula,
                    bound_task,
                    signature,
                    limits=solver_limits,
                    settlement=(
                        settlement_policy == "preserve"
                        or OperationalRole.EXACT_ATTEMPT_AUDIT in rule.roles
                    ),
                )
            else:
                program, capabilities = backend.certify(
                    rule.rule_id, rule.formula, bound_task, signature
                )
            capabilities.require(rule)
        except (TypeError, ValueError, SolverUnavailable) as exc:
            failures.append(f"{backend.kind.value}: {exc}")
            continue
        cost = getattr(program, "estimated_cost", None)
        if cost is None:
            from ..logic.compiler import NodePool, analyze

            pool = NodePool()
            pool.intern(rule.formula)
            profile = analyze(rule.formula)
            # Reference evaluators rescan history; reference future monitors also
            # materialize bindings. These are work units, not latency predictions.
            history_work = 64 if profile.temporal_depth else 1
            binding_work = 32 if profile.quantifier_depth else 1
            cost = len(pool.nodes) * history_work * binding_work
        preservation = (
            tuple(
                CheckerKind(k)
                for k in ("compiled", "safety_invariant", "spawned_response", "progression")
            ).index(backend.kind)
            if settlement_policy == "preserve"
            else 0
        )
        candidates.append(
            ((preservation, cost), backend.kind.value, backend, program, capabilities)
        )
    if candidates:
        _, _, backend, program, capabilities = min(candidates, key=lambda c: c[:2])
        return EnforcementRule(
            rule, response, backend, program, capabilities, tuple(failures), applies_to
        )
    detail = "; ".join(failures) if failures else "no matching backend"
    raise ValueError(f"rule {rule.rule_id!r} could not be admitted: {detail}")
