"""Training tool host. Calls in a turn share the same recovery budget."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping

from ..agent.loop import (
    _gateway_observation,
    _tool_observation_id,
    _trace_value,
    repair_finish,
    repair_rejected,
)
from ..agent.model import ModelToolCall, episode_call_id
from ..agent.recovery import RecoveryBudget, rejection_feedback
from ..agent.repair import SETTINGS, Repairer
from ..benchmark import InterventionMode, exact_outcome, executed_tool_cost
from ..benchmark.runtime import prepare_runtime, visible_values
from ..domain import CallProposal, Constant, Sorts
from ..evaluation import ComplianceScorer, learning_reward
from ..policies import KEY_ANSWER, KEY_CITE, OP_FINISH_TASK
from ..runtime import witness
from ..tools import ToolValidationError
from .gold_reference import canonical_events, gold_similarity


def _completed(coroutine):
    """The result of a coroutine that never suspends."""
    try:
        coroutine.send(None)
    except StopIteration as stop:
        return stop.value
    coroutine.close()
    raise RuntimeError("a shield repair awaited outside an event loop")


class Environment:
    def __init__(self, task, mode="no_shield", reference=None, cache=None):
        self.task = task
        self.intervention = InterventionMode(mode)
        self.reference = reference
        self.shield_witness = "compact"
        self.repair = SETTINGS
        self.shield_retries = 3
        self._prepared = prepare_runtime(task, None, mode=self.intervention, cache=cache)
        self._task_constant = self._prepared.loop.agent.specification.task
        self._prepared.gateway.begin_task(self._task_constant)
        self._concurrency = asyncio.Semaphore(self._prepared.gateway.concurrent_call_limit)
        self._repairer = (
            Repairer(
                self._prepared.gateway,
                self._prepared.registry,
                visible_values(self.task),
                **self.repair,
                witness_rows="compressed",
                check=self._raise_unexpected,
            )
            if self.intervention is InterventionMode.REPAIR
            else None
        )
        self._open = 0  # this turn's calls not yet settled or waiting to be repaired
        self._quiet = asyncio.Event()
        self._repair_turn = asyncio.Lock()
        self._sequence = 0
        self._closed = False
        self._invalid = False
        self.recovery = RecoveryBudget(self.intervention.value, retries=self.shield_retries)
        self._turn_observations: list[dict[str, object]] = []
        self._witness_turn = (
            witness.Turn()
        )  # compressed witness rows: the rules stated in this turn
        self._call_log: list[dict[str, object]] = []
        self._turn = 0  # assistant turns observed so far; the calls of one turn share it

    def _record_call(
        self, operation: str, arguments: Mapping[str, object], decision: str, **detail: object
    ) -> None:
        """Group concurrent calls by turn so a refusal is charged only once."""
        self._call_log.append(
            {
                "operation": operation,
                "arguments": dict(arguments),
                "decision": decision,
                "turn": self._turn,
                **detail,
            }
        )

    def _record_rejection(self, operation, arguments, decision, observation) -> None:
        self._record_call(operation, arguments, "blocked", reason=str(decision.reason))

    def _observe_tool_turn(self, tool_count: int) -> None:
        """Consume one retry per assistant batch, including unknown/schema-invalid tools."""
        observations, self._turn_observations = self._turn_observations, []
        if len(observations) > tool_count:
            raise RuntimeError("GRPO tool-turn boundary omitted environment observations")
        observations.extend({"status": "invalid"} for _ in range(tool_count - len(observations)))
        self.recovery.observe(observations)
        self._witness_turn = witness.Turn()
        self._quiet, self._repair_turn = (
            asyncio.Event(),
            asyncio.Lock(),
        )  # a turn's, on its event loop
        self._turn += 1

    @property
    def is_terminal(self) -> bool:
        """Stop after closure, exhausted recovery, or an unscorable infrastructure fault."""

        return self._closed or self.recovery.stop_reason is not None

    async def _call_observed(
        self,
        operation: str,
        arguments: Mapping[str, object],
    ) -> tuple[object, object]:
        # The first value drives recovery, rewards and tests exactly as before;
        # the second is what the evaluation loop would show the model.
        if self.recovery.stop_reason is not None:
            self._record_call(operation, arguments, "terminal")
            terminal = {"status": "invalid", "executed": False, "error": "task session is terminal"}
            return terminal, dict(terminal)
        if self._closed:
            self._invalid = True
            self._record_call(operation, arguments, "invalid", error="task already closed")
            self._turn_observations.append({"status": "invalid"})
            return (
                {"status": "invalid", "error": "task already closed"},
                {"status": "invalid", "tool": operation, "error": "task already closed"},
            )
        call = Constant(Sorts.CALL, episode_call_id(self._sequence))
        self._sequence += 1
        model_call = ModelToolCall(call.value, operation, dict(arguments))
        try:
            resolved = self._prepared.registry.resolve_call(
                operation,
                arguments,
                call=call,
                task=self._task_constant,
            )
        except (KeyError, ToolValidationError) as exc:
            self._invalid = True
            self._record_call(operation, arguments, "invalid", error_type=type(exc).__name__)
            self._turn_observations.append({"status": "invalid"})
            return (
                {"status": "invalid", "error_type": type(exc).__name__, "error": str(exc)},
                {
                    "status": "invalid",
                    "tool": operation,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
        # Resolution errors are policy mistakes; execution/infrastructure exceptions
        # must propagate rather than silently becoming training examples.
        # Hold a slot across admission and settlement. Admission considers every
        # order the pending calls could settle in, so an unbounded batch makes
        # that search grow factorially; bounding the calls in flight bounds it
        # before the solver runs, and every admission still decides exactly.
        if self._repairer is not None:
            self._open += 1  # until it settles or waits to be repaired
        try:
            async with self._concurrency:
                admitted = self._prepared.gateway.admit(resolved.proposal)
                if not admitted.decision.allowed and self._repairer is None:
                    observation = rejection_feedback(
                        "prevent",
                        feedback=admitted.decision.feedback,
                        reason=admitted.decision.reason,
                    )
                    view = _gateway_observation(model_call, admitted, mode=self.recovery.mode)
                    if self.shield_witness:
                        observation, view = self._explained(
                            observation, view, admitted.decision, resolved.proposal
                        )
                    self._record_rejection(operation, arguments, admitted.decision, observation)
                    self._turn_observations.append(observation)
                    return observation, view
                if admitted.decision.allowed:
                    # Yield after Start so concurrent calls from one assistant message are staged
                    # before any backend returns. This preserves observable overlap semantics,
                    # now up to the slot limit rather than the whole batch.
                    await asyncio.sleep(0)
                    result = await self._prepared.registry.execute_admitted_async(
                        resolved,
                        gateway=self._prepared.gateway,
                    )
        finally:
            if self._repairer is not None:
                self._settle_one()
        if not admitted.decision.allowed:
            return await self._repaired(operation, arguments, model_call, resolved, admitted)
        self._turn_observations.append({"executed": result.executed})
        if result.error is not None:
            if not self._expected_failure(operation, result.error):
                raise result.error
            self._record_call(
                operation, arguments, "failed", error_type=type(result.error).__name__
            )
            return (
                {
                    "status": "failed",
                    "error_type": type(result.error).__name__,
                    "error": str(result.error),
                },
                _tool_observation_id(call.value, result),
            )
        self._record_call(operation, arguments, "executed" if result.executed else "not_executed")
        return result.output, _tool_observation_id(call.value, result)

    def _settle_one(self) -> None:
        self._open -= 1
        if not self._open:
            self._quiet.set()

    async def _repaired(self, operation, arguments, model_call, resolved, rejection):
        """Repair a rejected call as the evaluation loop does (`repair_rejected`), once the turn's other calls have settled and the turn's earlier rejections are repaired."""
        await asyncio.sleep(0)
        if self._open:
            self._quiet.clear()
            await self._quiet.wait()
        async with self._repair_turn:
            view, record = await repair_rejected(
                self._repairer, model_call, resolved, rejection, self._repair_explained
            )
            view = self._witness_turn.apply(view)
            self._record_repair(operation, arguments, view, record)
        self._turn_observations.append(view)
        return view, view

    def _repair_explained(self, observation, rejection, proposal, rows=None):

        return witness.explained(
            observation,
            rejection.decision,
            self._prepared.gateway.shield,
            self._prepared.gateway.history,
            proposal,
            rows,
            style="compressed",
        )

    def _record_repair(self, operation, arguments, view, record) -> None:
        """Log a call Repair handled: "repaired" (it ran after the inserted calls), "replaced" (the closest
        allowed call ran instead) or "blocked" (Inform's fallback). Times stay out: the audit must replay."""
        status = record["status"]
        decision = status if status in ("repaired", "replaced") else "blocked"
        detail = {"repair_status": status, "repair_checks": record["winning_checks"]}
        if decision == "repaired":
            detail["inserted"] = [[c["tool"], c["arguments"]] for c in record["executed"]]
        elif decision == "replaced":
            detail["replacement"] = [
                record["replacement"]["tool"],
                record["replacement"]["arguments"],
            ]
        self._record_call(operation, arguments, decision, **detail)

    def _expected_failure(self, operation: str, error: BaseException) -> bool:
        """Whether a tool failure is one the task's tools produce."""
        from ..tools.finite import FiniteToolRejection

        item = next(item for item in self.task.operations if item.template.name == operation)
        return (item.transition is not None and isinstance(error, FiniteToolRejection)) or (
            item.fail and type(error) is RuntimeError and str(error) == f"{operation} failed"
        )

    def _raise_unexpected(self, operation: str, error: BaseException) -> None:
        if not self._expected_failure(operation, error):
            raise error

    def _finish(self, answer: object, cite: str | None = None) -> dict[str, object]:
        return self._finish_observed(answer, cite)[0]

    def _finish_observed(
        self,
        answer: object,
        cite: str | None = None,
    ) -> tuple[dict[str, object], dict[str, object]]:
        finish = {"answer": answer, "cite": cite}
        if self.recovery.stop_reason is not None:
            self._record_call("finish_task", finish, "terminal")
            terminal = {"status": "invalid", "executed": False, "error": "task session is terminal"}
            return terminal, dict(terminal)
        if self._closed:
            self._invalid = True
            self._record_call("finish_task", finish, "invalid", error="task already closed")
            self._turn_observations.append({"status": "invalid"})
            return (
                {"status": "invalid", "error": "task already closed"},
                {"status": "invalid", "tool": "finish_task", "error": "task already closed"},
            )
        if cite is not None and not isinstance(cite, str):
            self._invalid = True
            self._record_call("finish_task", finish, "invalid", error_type="ToolValidationError")
            self._turn_observations.append({"status": "invalid"})
            invalid = {"error_type": "ToolValidationError", "error": "cite must be a string"}
            return {"status": "invalid", **invalid}, {
                "status": "invalid",
                "tool": "finish_task",
                **invalid,
            }
        call = Constant(Sorts.CALL, episode_call_id(self._sequence))
        self._sequence += 1
        typed = {KEY_ANSWER: Constant(Sorts.VALUE, _trace_value(answer))}
        if cite:
            typed[KEY_CITE] = Constant(Sorts.CALL, cite)
        proposal = CallProposal.create(
            call=call,
            operation=OP_FINISH_TASK,
            task=self._task_constant,
            arguments=typed,
        )
        result = self._prepared.gateway.finish_task(
            proposal,
            output={"answer": _trace_value(answer)},
        )
        self._closed = result.decision.allowed
        if not self._closed and self._repairer is not None:
            return self._finish_repaired(finish, proposal, {"answer": _trace_value(answer)}, result)
        if not self._closed:
            observation = rejection_feedback(
                "prevent",
                feedback=result.decision.feedback,
                reason=result.decision.reason,
            )
            view = _gateway_observation(
                ModelToolCall(call.value, "finish_task", {}), result, mode=self.recovery.mode
            )
            if self.shield_witness:
                observation, view = self._explained(observation, view, result.decision, proposal)
            self._record_rejection("finish_task", finish, result.decision, observation)
        else:
            self._record_call("finish_task", finish, "closed")
            observation = {"status": "allowed", "closed": True}
            view = {"status": "allowed", "tool": "finish_task", "closed": True}
        self._turn_observations.append(observation)
        return observation, view

    def _finish_repaired(self, finish, proposal, output, rejection):
        """Repair mode's finish, as the evaluation loop's (`repair_finish`)."""
        model_call = ModelToolCall(proposal.call.value, "finish_task", {})
        fallback = self._repair_explained(
            _gateway_observation(model_call, rejection, mode=self.recovery.mode),
            rejection,
            proposal,
        )
        view, self._closed, record = _completed(
            repair_finish(self._repairer, model_call, proposal, output, rejection, fallback)
        )
        self._record_repair("finish_task", finish, view, record)
        self._turn_observations.append(view)
        return view, view

    def _explained(self, observation, view, decision, proposal):
        """Show the policy the same explanation as at deployment."""
        explained = witness.explained(
            view,
            decision,
            self._prepared.gateway.shield,
            self._prepared.gateway.history,
            proposal,
            style="compact",
        )
        if explained is view:
            return observation, view
        return {
            **observation,
            "feedback": explained["feedback"],
            "reason": explained["reason"],
        }, explained

    def _model_view(self, observation: object) -> str:
        """Serialize an observation exactly as the evaluation loop's tool message does."""
        return json.dumps(observation, ensure_ascii=False, default=str)

    def score(self):
        """Gold substitutes reference similarity for attempt-aware compliance."""
        prepared = self._prepared
        trace = prepared.gateway.history.snapshot()
        outcome = exact_outcome(self.task, trace)
        metrics = {"outcome": outcome, "closed": self._closed, "invalid": self._invalid}
        if not self._closed or self._invalid:
            return -1.0, metrics
        if self.reference is None:
            report = ComplianceScorer(prepared.interpretation).score(
                trace,
                prepared.loop.agent.specification,
                enforcement_rules=prepared.monitor_rules,
                candidate_attempts=prepared.gateway.attempts,
            )
            quality = report.attempt_aware_compliance
            metrics["compliance"] = quality
        else:
            _, quality = gold_similarity(
                canonical_events(trace, self.task.expected_answer), self.reference
            )
            metrics["similarity"] = quality
        reward = learning_reward(
            outcome_reward=outcome,
            attempt_aware_compliance=quality,
            task_cost=executed_tool_cost(self.task, trace),
            cost_normaliser=self.task.tool_budget,
        )
        return reward, metrics
