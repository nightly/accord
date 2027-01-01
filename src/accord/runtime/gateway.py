"""Stage, record and atomically commit admitted lifecycle events."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass, replace
from itertools import count
from threading import RLock
from types import MappingProxyType

from ..domain import (
    CallProposal,
    Constant,
    Event,
    GroundFact,
    History,
    Sorts,
    Trace,
    ground_fact,
    result_predicate,
)
from ..logic import Verdict, VerdictResult
from ..policies import RuleScope, TaskSpecification
from .feedback import (
    InterventionCapture,
    InterventionRecord,
    RuleViolationFeedback,
)
from .monitor import (
    AttemptWitness,
    Candidate,
    CandidateAttempt,
    CandidateKind,
    CheckerKind,
    EnforcementRule,
    MonitorInvariantError,
    MonitorPreview,
    ResponsePolicy,
    ShieldDecisionKind,
    _closes,
)
from .shield import Shield, ShieldDecision

OperationOutput = Mapping[str | Constant, Hashable | Constant]
OperationExecutor = Callable[[CallProposal], OperationOutput]
AsyncOperationExecutor = Callable[[CallProposal], Awaitable[OperationOutput]]


@dataclass(frozen=True, slots=True)
class GatewayResult:
    decision: ShieldDecision
    proposal: CallProposal | None = None
    executed: bool = False
    output: OperationOutput | None = None
    error: Exception | None = None
    intervention: InterventionRecord | None = None


@dataclass(frozen=True, slots=True)
class MonitorTransitionRecord:
    """Uniform preview/commit record for every continuation backend."""

    rule_id: str
    backend: CheckerKind
    before: object
    after: object
    verdict: VerdictResult
    diagnostic: object


CONCURRENT_CALL_LIMIT = 3


# Limit overlap to bound the number of settlement orders to consider.
class ExecutionGateway:
    """The only path from validated proposals to observable side effects."""

    def __init__(
        self,
        history: History,
        shield: Shield,
        *,
        task_specification: TaskSpecification | None = None,
        monitor_rules: Iterable[EnforcementRule] | None = None,
        intervention_capture: InterventionCapture = InterventionCapture.FEEDBACK,
        call_bound: int | None = None,
        concurrent_call_limit: int | None = None,
    ) -> None:
        self.history = history
        self.shield = shield
        self.call_bound = call_bound
        # Resolved here rather than as a default argument so the module constant
        # stays the single place the limit is set, and so a diagnostic can sweep
        # it without rebuilding the class.
        limit = CONCURRENT_CALL_LIMIT if concurrent_call_limit is None else concurrent_call_limit
        if limit < 1:
            raise ValueError("at least one call must be admissible at a time")
        self.concurrent_call_limit = limit
        if shield.winning_program is not None:
            program = shield.winning_program
            if history.snapshot().events:
                raise ValueError("a synthesis gateway must be created before task execution")
            program.admit()
            if history.signature.predicates != program.signature.predicates:
                raise ValueError("gateway signature differs from synthesis")
            if history.snapshot().configured_constants != program.configured:
                raise ValueError("gateway constants differ from the admitted synthesis profile")
            if tuple(r.rule for r in shield.rules) != tuple(r.rule for r in program.rules):
                raise ValueError("gateway rules differ from the admitted synthesis profile")
            if not program.winning(history.snapshot()):
                raise ValueError("gateway must start in the winning region")
            if call_bound is not None and call_bound != program.call_bound:
                raise ValueError("gateway call bound differs from synthesis")
            self.call_bound = program.call_bound
        if call_bound is not None and (
            not isinstance(call_bound, int) or isinstance(call_bound, bool) or call_bound < 0
        ):
            raise ValueError("ordinary-call bound must be nonnegative")
        self.task_specification = task_specification
        self.intervention_capture = InterventionCapture(intervention_capture)
        self._attempts: list[CandidateAttempt] = []
        self._interventions: list[InterventionRecord] = []
        self._events = count(1)
        self._records = count(1)
        self._lock = RLock()
        diagnostic_rules = tuple(monitor_rules) if monitor_rules is not None else shield.rules
        diagnostic_ids = [rule.rule_id for rule in diagnostic_rules]
        if len(diagnostic_ids) != len(set(diagnostic_ids)):
            raise ValueError("diagnostic monitor rule identifiers must be unique")
        task_rules = tuple(rule for rule in diagnostic_rules if rule.rule.scope is RuleScope.TASK)
        if task_rules and task_specification is None:
            raise ValueError("task-scoped monitors require a task specification")
        if task_specification is not None:
            declared = {rule.rule_id: rule for rule in task_specification.rules}
            for monitor in task_rules:
                if declared.get(monitor.rule_id) != monitor.rule:
                    raise ValueError(
                        f"monitor rule {monitor.rule_id!r} is not in the task specification"
                    )
                certified_task = getattr(monitor.program, "task", task_specification.task)
                if certified_task != task_specification.task:
                    raise ValueError(
                        f"monitor rule {monitor.rule_id!r} is certified for another task"
                    )
        self._monitors = {rule.rule_id: rule for rule in diagnostic_rules}
        self._monitor_configurations = {
            rule.rule_id: rule.checker.initial(rule.program) for rule in diagnostic_rules
        }
        from ..persistent import Journal

        self._committed_transitions = Journal()

    @property
    def attempts(self) -> tuple[CandidateAttempt, ...]:
        return tuple(self._attempts)

    @property
    def interventions(self) -> tuple[InterventionRecord, ...]:
        return tuple(self._interventions)

    @property
    def committed_transitions(
        self,
    ) -> tuple[MonitorTransitionRecord, ...]:
        """Committed stateful-monitor transitions in history order."""

        with self._lock:
            return tuple(self._committed_transitions)

    @property
    def monitor_configurations(
        self,
    ) -> Mapping[str, object]:
        with self._lock:
            return MappingProxyType(dict(self._monitor_configurations))

    def begin_task(self, task: Constant) -> GatewayResult:
        candidate = Candidate(
            Event(
                self._event_id("begin"),
                frozenset({ground_fact(self.history.signature, "BeginTask", task)}),
            ),
            task,
            CandidateKind.TASK_BEGIN,
        )
        return self._commit_lifecycle(candidate)

    def observe_control_event(
        self,
        task: Constant,
        facts: Iterable[GroundFact],
    ) -> GatewayResult:
        """Commit one authenticated, position-local controller observation."""

        observations = frozenset(facts)
        if not observations or any(
            f.predicate not in {"Correct", "Shutdown"} or not f.arguments or f.arguments[0] != task
            for f in observations
        ):
            raise ValueError("controller observations must be task-local Correct or Shutdown facts")
        candidate = Candidate(
            Event(self._event_id("control"), observations),
            task,
            CandidateKind.CONTROL_EVENT,
        )
        result = self._commit_lifecycle(candidate)
        if not result.decision.allowed:
            raise RuntimeError("an authenticated controller event was rejected by the shield")
        return result

    def end_task(self, task: Constant) -> GatewayResult:
        with self._lock:
            candidate = Candidate(
                Event(
                    self._event_id("end"),
                    frozenset({ground_fact(self.history.signature, "EndTask", task)}),
                ),
                task,
                CandidateKind.TASK_END,
            )
            trace = self.history.snapshot()
            transitions: tuple[MonitorTransitionRecord, ...] = ()
            if trace.running_calls:
                decision = ShieldDecision(
                    ShieldDecisionKind.PREVENT,
                    response=ResponsePolicy.BLOCK,
                    reason="task closure requires all admitted calls to settle",
                )
            else:
                decision, transitions = self._stage(trace, candidate)
            self._record_attempt(candidate, decision)
            intervention = self._capture(candidate, decision)
            if decision.allowed:
                self._commit_staged(candidate, transitions)
                return GatewayResult(decision, executed=True)
            return GatewayResult(decision, intervention=intervention)

    def admit(self, proposal: CallProposal, *, origin: str = "agent") -> GatewayResult:
        """Screen and commit a start without running its executor."""

        with self._lock:
            trace = self.history.snapshot()
            known_calls = {
                fact.arguments[0]
                for event in trace.events
                for fact in event.facts
                if fact.predicate == "Start"
            }
            if proposal.call in known_calls:
                raise ValueError(f"call {proposal.call.value!r} was already proposed")
            candidate = Candidate(
                Event(self._event_id("start"), proposal.candidate_facts(self.history.signature)),
                proposal.task,
                CandidateKind.OPERATION,
                proposal,
            )
            decision, transitions = self._stage(trace, candidate)
            self._record_attempt(candidate, decision, origin)
            intervention = self._capture(candidate, decision)
            if not decision.allowed:
                return GatewayResult(decision, proposal, intervention=intervention)
            self._commit_staged(candidate, transitions)
            return GatewayResult(decision, proposal)

    def complete(
        self,
        proposal: CallProposal,
        *,
        output: OperationOutput | None = None,
        error: Exception | None = None,
    ) -> GatewayResult:
        if output is not None and error is not None:
            raise ValueError("a call cannot both return and fail")
        predicate = "Fail" if error is not None else "Return"
        facts = {ground_fact(self.history.signature, predicate, proposal.call)}
        if error is None:
            for raw_key, raw_value in (output or {}).items():
                key = raw_key if isinstance(raw_key, Constant) else Constant(Sorts.KEY, raw_key)
                value = (
                    raw_value
                    if isinstance(raw_value, Constant)
                    else Constant(Sorts.VALUE, raw_value)
                )
                facts.add(
                    ground_fact(
                        self.history.signature,
                        result_predicate(value.sort),
                        proposal.call,
                        key,
                        value,
                    )
                )
        candidate = Candidate(
            Event(self._event_id(predicate.lower()), frozenset(facts)),
            proposal.task,
            CandidateKind.CALL_FAIL if error is not None else CandidateKind.CALL_RETURN,
            proposal,
        )
        result = self._commit_lifecycle(candidate)
        return GatewayResult(
            result.decision,
            proposal,
            executed=True,
            output=output,
            error=error,
            intervention=result.intervention,
        )

    def submit(
        self,
        proposal: CallProposal,
        executor: OperationExecutor | None = None,
    ) -> GatewayResult:
        admitted = self.admit(proposal)
        if not admitted.decision.allowed:
            return admitted
        if executor is None:
            return admitted
        try:
            output = executor(proposal)
        except Exception as exc:  # noqa: BLE001 - backend failures are observable
            return self.complete(proposal, error=exc)
        return self.complete(proposal, output=output)

    def finish_task(
        self,
        proposal: CallProposal,
        *,
        output: OperationOutput,
        origin: str = "agent",
    ) -> GatewayResult:
        """Atomically screen and commit the reserved finish call and task closure."""

        with self._lock:
            if proposal.operation.value != "finish_task":
                raise ValueError("finish_task requires the reserved finish_task operation")
            trace = self.history.snapshot()
            known_calls = {
                fact.arguments[0]
                for event in trace.events
                for fact in event.facts
                if fact.predicate == "Start"
            }
            if proposal.call in known_calls:
                raise ValueError(f"call {proposal.call.value!r} was already proposed")
            start = Candidate(
                Event(self._event_id("finish"), proposal.candidate_facts(self.history.signature)),
                proposal.task,
                CandidateKind.OPERATION,
                proposal,
            )
            if trace.running_calls:
                decision = ShieldDecision(
                    ShieldDecisionKind.PREVENT,
                    response=ResponsePolicy.BLOCK,
                    reason="finish_task requires all admitted calls to settle",
                )
                self._record_attempt(start, decision, origin)
                return GatewayResult(
                    decision, proposal, intervention=self._capture(start, decision)
                )

            returned_facts = {ground_fact(self.history.signature, "Return", proposal.call)}
            for raw_key, raw_value in output.items():
                key = raw_key if isinstance(raw_key, Constant) else Constant(Sorts.KEY, raw_key)
                value = (
                    raw_value
                    if isinstance(raw_value, Constant)
                    else Constant(Sorts.VALUE, raw_value)
                )
                returned_facts.add(
                    ground_fact(
                        self.history.signature,
                        result_predicate(value.sort),
                        proposal.call,
                        key,
                        value,
                    )
                )
            returned = Candidate(
                Event(self._event_id("finish-return"), frozenset(returned_facts)),
                proposal.task,
                CandidateKind.CALL_RETURN,
                proposal,
            )
            ended = Candidate(
                Event(
                    self._event_id("end"),
                    frozenset({ground_fact(self.history.signature, "EndTask", proposal.task)}),
                ),
                proposal.task,
                CandidateKind.TASK_END,
                proposal,
            )
            candidates = (start, returned, ended)
            if self.shield.winning_program is not None:
                from ..synthesis import ProfileInvariantError

                program = self.shield.winning_program
                if program.halted:
                    raise ProfileInvariantError("synthesis profile halted")
                if proposal.task != program.task:
                    raise ProfileInvariantError("finish_task belongs to another task")
                args = dict(proposal.arguments)
                if (
                    set(args) - {Constant(Sorts.KEY, "answer"), Constant(Sorts.KEY, "cite")}
                    or Constant(Sorts.KEY, "answer") not in args
                    or args[Constant(Sorts.KEY, "answer")].sort != Sorts.VALUE
                    or (
                        Constant(Sorts.KEY, "cite") in args
                        and args[Constant(Sorts.KEY, "cite")].sort != Sorts.CALL
                    )
                    or proposal.reads
                    or proposal.writes
                ):
                    raise ProfileInvariantError("finish_task differs from declared atomic model")
                actual = trace
                for item in candidates:
                    actual = actual.append(item.event)
                expected = program.finish(trace, proposal)
                if program.key(actual) != program.key(expected):
                    raise ProfileInvariantError("finish_task output differs from its answer")
                decision = self.shield.winning_decision(actual)
                if not decision.allowed:
                    self._record_attempt(start, decision, origin)
                    return GatewayResult(
                        decision, proposal, intervention=self._capture(start, decision)
                    )
            decisions: list[ShieldDecision] = []
            transition_batches: list[tuple[MonitorTransitionRecord, ...]] = []
            preview = trace
            preview_configurations = dict(self._monitor_configurations)
            for candidate in candidates:
                decision, transitions = self._stage(
                    preview,
                    candidate,
                    configurations=preview_configurations,
                    atomic_finish=self.shield.winning_program is not None,
                )
                decisions.append(decision)
                if not decision.allowed:
                    self._record_attempt(start, decision, origin)
                    return GatewayResult(
                        decision,
                        proposal,
                        intervention=self._capture(start, decision),
                    )
                transition_batches.append(transitions)
                for transition in transitions:
                    preview_configurations[transition.rule_id] = transition.after
                preview = preview.append(candidate.event)
            final_decision = replace(
                decisions[-1],
                winning_successor=True if self.shield.winning_program is not None else None,
            )
            self._record_attempt(start, final_decision, origin)
            self._commit_staged_batch(candidates, tuple(transition_batches))
            return GatewayResult(final_decision, proposal, executed=True, output=output)

    async def submit_async(
        self,
        proposal: CallProposal,
        executor: AsyncOperationExecutor | OperationExecutor | None = None,
    ) -> GatewayResult:
        admitted = self.admit(proposal)
        if not admitted.decision.allowed or executor is None:
            return admitted
        try:
            output = executor(proposal)
            if inspect.isawaitable(output):
                output = await output
        except Exception as exc:  # noqa: BLE001 - backend failures are observable
            return self.complete(proposal, error=exc)
        return self.complete(proposal, output=output)

    def _commit_lifecycle(self, candidate: Candidate) -> GatewayResult:
        with self._lock:
            trace = self.history.snapshot()
            environment = candidate.kind in {
                CandidateKind.CALL_RETURN,
                CandidateKind.CALL_FAIL,
                CandidateKind.CONTROL_EVENT,
            }
            program = self.shield.winning_program
            if environment:
                # The event has already happened. Validate structure, retain it
                # even if the environment certificate or a diagnostic fails.
                trace.append(candidate.event)
                try:
                    if program is not None:
                        program.observe(trace, candidate.event)
                    decision, transitions = self._stage(trace, candidate, observation=True)
                except Exception:
                    self.history.append(candidate.event)
                    if program is not None:
                        program.halted = True
                    raise
            else:
                decision, transitions = self._stage(trace, candidate)
            intervention = self._capture(candidate, decision)
            if decision.allowed:
                self._commit_staged(candidate, transitions)
                return GatewayResult(decision, candidate.proposal, executed=True)
            return GatewayResult(decision, candidate.proposal, intervention=intervention)

    def _stage(
        self,
        trace: Trace,
        candidate: Candidate,
        *,
        configurations: Mapping[str, object] | None = None,
        atomic_finish: bool = False,
        observation: bool = False,
    ) -> tuple[
        ShieldDecision,
        tuple[MonitorTransitionRecord, ...],
    ]:
        if (
            self.call_bound is not None
            and candidate.kind is CandidateKind.OPERATION
            and candidate.proposal.operation.value != "finish_task"
        ):
            used = sum(
                f.predicate == "Start" and f.arguments[1].value != "finish_task"
                for e in trace.events
                for f in e.facts
            )
            if used >= self.call_bound:
                return ShieldDecision(
                    ShieldDecisionKind.PREVENT,
                    response=ResponsePolicy.BLOCK,
                    reason="ordinary-call budget exhausted",
                ), ()
        states = self._monitor_configurations if configurations is None else configurations
        proposed = trace.append(candidate.event)
        transitions = []
        verdicts = {}
        from ..logic.incremental import TemporalContext
        from ..logic.state import ContinuationState

        compiled = [state for state in states.values() if isinstance(state, ContinuationState)]
        evaluator = None
        if compiled:
            context = compiled[0].context
            if any(state.context != context for state in compiled):
                raise MonitorInvariantError("compiled rules have incompatible observation contexts")
            evaluator = context.evaluator(proposed, candidate.event, self.shield.interpretation)
        for rule_id, monitor in self._monitors.items():
            if isinstance(states[rule_id], ContinuationState):
                transition = states[rule_id].step(
                    proposed, candidate.event, self.shield.interpretation, evaluator=evaluator
                )
                preview = MonitorPreview(transition.after, transition.after.result, transition)
            else:
                preview = monitor.checker.preview(
                    monitor.program,
                    states[rule_id],
                    proposed,
                    candidate.event,
                    self.shield.interpretation,
                )
            if (
                monitor.capabilities.closure_exact
                and monitor.rule.scope is RuleScope.TASK
                and _closes(candidate.event, getattr(monitor.program, "task", None))
                and preview.verdict.verdict is Verdict.PENDING
            ):
                raise MonitorInvariantError(
                    f"closure-exact monitor {rule_id!r} remained Pending at EndTask"
                )
            verdicts[rule_id] = preview.verdict
            transitions.append(
                MonitorTransitionRecord(
                    rule_id,
                    monitor.checker.kind,
                    states[rule_id],
                    preview.after,
                    preview.verdict,
                    preview.diagnostic,
                )
            )
        if evaluator is not None:
            context = TemporalContext.freeze(evaluator)
            shared = []
            for record in transitions:
                if isinstance(record.after, ContinuationState):
                    after = replace(record.after, context=context)
                    record = replace(
                        record, after=after, diagnostic=replace(record.diagnostic, after=after)
                    )
                shared.append(record)
            transitions = shared
        decision = (
            ShieldDecision(ShieldDecisionKind.ALLOW)
            if atomic_finish or observation
            else self.shield.decide(
                trace,
                candidate,
                verdict_overrides=verdicts,
            )
        )
        return decision, tuple(transitions)

    def _commit_staged(
        self,
        candidate: Candidate,
        transitions: tuple[MonitorTransitionRecord, ...],
    ) -> None:
        for transition in transitions:
            current = self._monitor_configurations[transition.rule_id]
            if transition.before != current:
                raise RuntimeError("staged monitor transition is no longer current")
        self.history.append(candidate.event)
        for transition in transitions:
            self._monitor_configurations[transition.rule_id] = transition.after
        self._committed_transitions = self._committed_transitions.extend(transitions)

    def _commit_staged_batch(
        self,
        candidates: tuple[Candidate, ...],
        batches: tuple[tuple[MonitorTransitionRecord, ...], ...],
    ) -> None:
        preview = dict(self._monitor_configurations)
        for transitions in batches:
            for transition in transitions:
                if transition.before != preview[transition.rule_id]:
                    raise RuntimeError("staged monitor batch is no longer current")
                preview[transition.rule_id] = transition.after
        self.history.append_batch(candidate.event for candidate in candidates)
        self._monitor_configurations = preview
        for transitions in batches:
            self._committed_transitions = self._committed_transitions.extend(transitions)

    def _record_attempt(
        self, candidate: Candidate, decision: ShieldDecision, origin: str = "agent"
    ) -> None:
        self._attempts.append(
            CandidateAttempt(
                f"attempt-{next(self._records):06d}",
                len(self.history),
                candidate,
                decision.kind,
                decision.response,
                tuple(
                    AttemptWitness(
                        failure.enforcement.rule_id,
                        (
                            failure.result.witness.public_valuation
                            if failure.result.witness is not None
                            else {}
                        ),
                        (
                            failure.result.witness.event_ids
                            if failure.result.witness is not None
                            else ()
                        ),
                        failure.result.reason,
                    )
                    for failure in decision.failures
                ),
                winning_successor=decision.winning_successor,
                origin=origin,
            )
        )

    def _capture(
        self,
        candidate: Candidate,
        decision: ShieldDecision,
    ) -> InterventionRecord | None:
        if decision.allowed or self.intervention_capture is InterventionCapture.NONE:
            return None
        feedback = tuple(
            RuleViolationFeedback(
                rule_id=str(item["rule_id"]),
                response=str(item["response"]),
                formula=str(item["formula"]),
                constraint=str(item["constraint"]),
                grounded_constraint=str(item["grounded_constraint"]),
                message=str(item["message"]),
                remediation=str(item["remediation"]),
                valuation=dict(item["valuation"]),
                event_ids=tuple(map(str, item["event_ids"])),
                detail=str(item["detail"]),
            )
            for item in decision.feedback
        )
        record = InterventionRecord(
            f"intervention-{next(self._records):06d}",
            candidate.task,
            {
                "event_id": candidate.event.event_id,
                "kind": candidate.kind.value,
                "call": (candidate.proposal.call.value if candidate.proposal is not None else None),
                "operation": (
                    candidate.proposal.operation.value if candidate.proposal is not None else None
                ),
            },
            decision.kind.value,
            decision.response.value if decision.response is not None else "",
            decision.reason,
            feedback,
        )
        if self.intervention_capture is InterventionCapture.JOURNAL:
            self._interventions.append(record)
        return record

    def _event_id(self, kind: str) -> str:
        return f"{kind}-{next(self._events):06d}"
