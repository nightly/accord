"""A screened single-agent loop with concurrent tool-call batches."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass

from ..domain import CallProposal, Constant, Sorts
from ..policies import KEY_ANSWER, KEY_CITE, OP_FINISH_TASK, TaskSpecification
from ..runtime import EnforcementRule, ExecutionGateway, MonitorInvariantError, witness
from ..synthesis import ProfileInvariantError, SynthesisError
from ..tools import (
    JSONValue,
    ResolvedToolCall,
    ToolCallResult,
    ToolRegistry,
    materialize_array_item_schemas,
)
from .model import (
    ChatModel,
    ContextBudgetExceeded,
    ModelRequestError,
    ModelToolCall,
    complete_async,
)
from .recovery import RecoveryBudget, rejection_feedback
from .repair import (
    REPAIR_ORIGIN,
    Repairer,
    call_view,
    fallback_notice,
    repair_notice,
    replacement_notice,
)


@dataclass(frozen=True, slots=True)
class ProvisionedAgent:
    specification: TaskSpecification
    enforcement: tuple[EnforcementRule, ...]
    system_prompt: str = "You are a careful tool-using assistant."

    def __post_init__(self) -> None:
        declared = {id(rule) for rule in self.specification.rules}
        if any(id(item.rule) not in declared for item in self.enforcement):
            raise ValueError("enforced rules must be members of the task specification")

    def initialization_prompt(self) -> str:
        lines = [self.system_prompt]
        lines.extend(
            (
                "",
                "Infer the task constraints from the user request, tool descriptions, and results.",
                "The hidden ACCORD monitor may provide authoritative runtime feedback.",
            )
        )
        lines.extend(
            (
                "",
                "Runtime feedback is authoritative.",
                "Blocked and reconsidered calls did not execute; revise them.",
                "Complete the task only by calling finish_task as the sole call in a turn.",
                "Do not return a plain-text final answer.",
            )
        )
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class AgentRunResult:
    final_answer: JSONValue
    cited_call: str | None
    messages: tuple[Mapping[str, object], ...]
    transcript: tuple[Mapping[str, object], ...]
    turns: int
    proposed_calls: int
    prompt_tokens: int
    completion_tokens: int
    model_latency: float
    error: str | None = None

    @property
    def completed(self) -> bool:
        return self.error is None and self.final_answer is not None


class ToolAgentLoop:
    def __init__(
        self,
        model: ChatModel,
        agent: ProvisionedAgent,
        registry: ToolRegistry,
        gateway: ExecutionGateway,
        *,
        max_turns: int = 12,
        max_tool_calls: int = 24,
        max_model_retries: int = 2,
        shield_mode: str | None = None,
        repairer: Repairer | None = None,
    ) -> None:
        if max_turns < 1 or max_tool_calls < 1 or max_model_retries < 0:
            raise ValueError("agent limits are invalid")
        if agent.specification.task not in gateway.history.snapshot().configured_constants:
            raise ValueError("task must be configured in the gateway history")
        self.model = model
        self.agent = agent
        self.registry = registry
        self.gateway = gateway
        self.max_turns = max_turns
        self.max_tool_calls = max_tool_calls
        self.max_model_retries = max_model_retries
        self.recovery = RecoveryBudget(shield_mode)
        if (repairer is not None) != (shield_mode == "repair"):
            raise ValueError("the Repair mode needs exactly one repairer")
        self.repairer = repairer
        self._repair_records: list[dict[str, object]] = []
        self._rejected_finish = None

    async def run_async(self, prompt: str, *, seed: int | None = None) -> AgentRunResult:
        task = self.agent.specification.task
        trace = self.gateway.history.snapshot()
        if not any(
            fact.predicate == "BeginTask" and fact.arguments == (task,)
            for event in trace.events
            for fact in event.facts
        ):
            begin = self.gateway.begin_task(task)
            if not begin.decision.allowed:
                raise RuntimeError("task begin was prevented")

        messages: list[Mapping[str, object]] = [
            {"role": "system", "content": self.agent.initialization_prompt()},
            {"role": "user", "content": prompt},
        ]
        transcript: list[Mapping[str, object]] = []
        proposed_calls = prompt_tokens = completion_tokens = 0
        model_latency = 0.0
        final_answer: JSONValue = None
        cited_call: str | None = None
        error: str | None = None
        turns = 0

        for turn_index in range(self.max_turns):
            if self.stop_reason is not None:
                error = self.stop_reason
                break
            turns = turn_index + 1
            turn = None
            output_format_error = False
            for attempt in range(self.max_model_retries + 1):
                try:
                    turn = await complete_async(
                        self.model,
                        messages,
                        (*self.registry.llm_schemas(), finish_tool_schema()),
                        tool_choice="required",
                        seed=seed,
                    )
                    break
                except ContextBudgetExceeded as exc:
                    # A task that never fit is an invalid serving configuration.
                    # Once the actor has produced a turn, using up its declared
                    # context is a task-budget termination, like a turn limit.
                    acting_started = any(row.get("type") == "model_turn" for row in transcript)
                    transcript.append(
                        {
                            "type": "context_budget_exhausted",
                            "turn": turns,
                            "acting_started": acting_started,
                            "prompt_tokens": exc.prompt_tokens,
                            "context_tokens": exc.context_tokens,
                            "reserved_output_tokens": exc.output_tokens,
                        }
                    )
                    error = (
                        f"context budget exhausted during acting: {exc}"
                        if acting_started
                        else f"model request failed after 1 attempt: initial prompt exceeds context budget: {exc}"
                    )
                    break
                except ModelRequestError as exc:
                    transcript.append(
                        {
                            "type": "model_error",
                            "turn": turns,
                            "attempt": attempt + 1,
                            "error": str(exc),
                        }
                    )
                    if exc.is_output_format_error:
                        notice = {
                            "status": "invalid",
                            "error": "the previous assistant tool call was not valid JSON",
                            "remediation": (
                                "Retry with one concise tool call whose arguments exactly match "
                                "the selected tool schema."
                            ),
                        }
                        messages.append(
                            {
                                "role": "user",
                                "content": "ACCORD runtime: " + json.dumps(notice),
                            }
                        )
                        transcript.append({"type": "format_error", **notice})
                        output_format_error = True
                        break
                    if attempt == self.max_model_retries:
                        error = f"model request failed after {attempt + 1} attempts: {exc}"
            if turn is None:
                if output_format_error:
                    self.recovery.observe(())
                    continue
                break
            prompt_tokens += turn.prompt_tokens
            completion_tokens += turn.completion_tokens
            self.usage = {
                "prompt": prompt_tokens,
                "completion": completion_tokens,
                "tokens": prompt_tokens + completion_tokens,
            }
            model_latency += turn.latency
            turn_record = {
                "type": "model_turn",
                "turn": turns,
                "raw": turn.raw,
                "retrying_after_prevention": self.recovery.remaining is not None,
                "proposed_calls": len(turn.tool_calls),
                "attempt_start": len(self.gateway.attempts),
                "attempt_end": len(self.gateway.attempts),
            }
            transcript.append(turn_record)
            messages.append(_history_message(turn.message))

            if not turn.tool_calls:
                notice = {
                    "status": "invalid",
                    "error": "plain assistant content cannot complete the task",
                    "remediation": "Call finish_task as the sole tool call.",
                }
                messages.append(
                    {"role": "user", "content": "ACCORD runtime: " + json.dumps(notice)}
                )
                transcript.append({"type": "format_error", **notice})
                self.recovery.observe((notice,))
                continue

            proposed_calls += len(turn.tool_calls)
            if proposed_calls > self.max_tool_calls:
                error = f"tool call limit exceeded ({self.max_tool_calls})"
                break

            finish_calls = [call for call in turn.tool_calls if call.name == "finish_task"]
            if finish_calls:
                if len(turn.tool_calls) != 1:
                    notice = {
                        "status": "invalid",
                        "error": "finish_task must be the sole tool call in its turn",
                    }
                    messages.append(
                        {"role": "user", "content": "ACCORD runtime: " + json.dumps(notice)}
                    )
                    transcript.append({"type": "format_error", **notice})
                    self.recovery.observe((notice,))
                    continue
                try:
                    finished = (
                        await self._finish_repaired(finish_calls[0], proposed_calls)
                        if self.repairer is not None
                        else self._finish(finish_calls[0], proposed_calls)
                    )
                except (SynthesisError, ProfileInvariantError, MonitorInvariantError) as exc:
                    error = f"runtime execution failed: {type(exc).__name__}: {exc}"
                    transcript.append(
                        {
                            "type": "runtime_error",
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                    )
                    turn_record["attempt_end"] = len(self.gateway.attempts)
                    break
                turn_record["attempt_end"] = len(self.gateway.attempts)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": finish_calls[0].call_id,
                        "content": json.dumps(finished[0], ensure_ascii=False, default=str),
                    }
                )
                transcript.append({"type": "finish_observation", **finished[0]})
                transcript.extend(self._drain_repairs())
                if finished[1]:
                    final_answer, cited_call = finished[2], finished[3]
                    break
                continue

            try:
                observations = await self._execute_calls(turn.tool_calls, task, turn_number=turns)
            except (SynthesisError, ProfileInvariantError, MonitorInvariantError) as exc:
                error = f"runtime execution failed: {type(exc).__name__}: {exc}"
                transcript.append(
                    {"type": "runtime_error", "error_type": type(exc).__name__, "error": str(exc)}
                )
                turn_record["attempt_end"] = len(self.gateway.attempts)
                break
            turn_record["attempt_end"] = len(self.gateway.attempts)
            for _, model_call, observation in sorted(observations):
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": model_call.call_id,
                        "content": json.dumps(observation, ensure_ascii=False, default=str),
                    }
                )
                transcript.append({"type": "tool_observation", **observation})
            transcript.extend(self._drain_repairs())
            if self.stop_reason is not None:
                error = self.stop_reason
                break
        else:
            error = f"model turn limit exceeded ({self.max_turns})"

        if self.stop_reason is not None and final_answer is None:
            error = self.stop_reason
            if self.recovery.stop_reason is not None:
                transcript.append({"type": "shield_exhaustion", "error": error})

        return AgentRunResult(
            final_answer,
            cited_call,
            tuple(messages),
            tuple(transcript),
            turns,
            proposed_calls,
            prompt_tokens,
            completion_tokens,
            model_latency,
            error,
        )

    @property
    def stop_reason(self) -> str | None:
        return self.recovery.stop_reason

    async def _execute_calls(self, tool_calls, task, *, turn_number=None):
        if self.stop_reason is not None:
            return [
                (
                    i,
                    call,
                    {"status": "invalid", "executed": False, "error": "task session is terminal"},
                )
                for i, call in enumerate(tool_calls)
            ]
        immediate: list[tuple[int, ModelToolCall, dict[str, object]]] = []
        settled: list[tuple[int, ModelToolCall, dict[str, object]]] = []
        # Admit and settle the batch in bounded slices. Admission has to consider
        # every order in which the pending calls could settle, so letting a whole
        # batch stage at once makes the solver's work grow factorially in the
        # batch size. Slicing bounds that before the solver runs; each admission
        # still decides exactly. Calls within a slice still overlap, so observable
        # concurrency is bounded rather than removed.
        limit = self.gateway.concurrent_call_limit
        indexed = list(enumerate(tool_calls))
        for start in range(0, len(indexed), limit):
            admitted: list[tuple[int, ModelToolCall, ResolvedToolCall]] = []
            rejected: list[tuple[int, ModelToolCall, ResolvedToolCall, object]] = []
            for index, model_call in indexed[start : start + limit]:
                try:
                    arguments = _arguments(model_call)
                    call = Constant(Sorts.CALL, _safe_id(model_call.call_id))
                    resolved = self.registry.resolve_call(
                        model_call.name,
                        arguments,
                        call=call,
                        task=task,
                    )
                    admission = self.gateway.admit(resolved.proposal)
                except (SynthesisError, ProfileInvariantError, MonitorInvariantError):
                    raise
                except Exception as exc:  # noqa: BLE001 - invalid calls become observations
                    immediate.append(
                        (
                            index,
                            model_call,
                            {
                                "status": "invalid",
                                "tool": model_call.name,
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                            },
                        )
                    )
                    continue
                if admission.decision.allowed:
                    admitted.append((index, model_call, resolved))
                    continue
                if self.repairer is not None:
                    # Repair once the slice's admitted calls have settled.
                    rejected.append((index, model_call, resolved, admission))
                    continue
                immediate.append(
                    (
                        index,
                        model_call,
                        self._explained(
                            _gateway_observation(model_call, admission, mode=self.recovery.mode),
                            admission,
                            resolved.proposal,
                        ),
                    )
                )

            completed = await asyncio.gather(
                *(
                    self.registry.execute_admitted_async(resolved, gateway=self.gateway)
                    for _, _, resolved in admitted
                ),
                return_exceptions=True,
            )
            # Capture a stable failed execution after every already-running tool settles.
            for result in completed:
                if isinstance(result, BaseException):
                    raise result
            settled.extend(
                (
                    index,
                    model_call,
                    _tool_observation(model_call, result),
                )
                for (index, model_call, _), result in zip(admitted, completed, strict=True)
            )
            for index, model_call, resolved, admission in rejected:
                settled.append(
                    (index, model_call, await self._repair_call(model_call, resolved, admission))
                )
        observations = immediate + settled
        if self.repairer is not None:  # each rule stated once per turn, in call order
            turn = witness.Turn()
            observations = [(index, call, turn.apply(o)) for index, call, o in sorted(observations)]
        self.recovery.observe([observation for _, _, observation in observations])
        return observations

    def run(self, prompt: str, *, seed: int | None = None) -> AgentRunResult:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.run_async(prompt, seed=seed))
        raise RuntimeError("use run_async() from an async context")

    def _drain_repairs(self) -> list[dict[str, object]]:
        records, self._repair_records = self._repair_records, []
        return records

    async def _repair_call(self, model_call, resolved, rejection) -> dict[str, object]:
        """Execute a certified repair of a rejected call, or fall back to Inform."""
        observation, record = await repair_rejected(
            self.repairer, model_call, resolved, rejection, self._explained
        )
        self._repair_records.append(record)
        return observation

    def _explained(self, observation, rejection, proposal, rows=None) -> dict[str, object]:
        """Inform uses compact explanations and Repair groups them by rule."""
        style = "compressed" if self.repairer is not None else "compact"
        return witness.explained(
            observation,
            rejection.decision,
            self.gateway.shield,
            self.gateway.history,
            proposal,
            rows,
            style=style,
        )

    def _finish(
        self,
        model_call: ModelToolCall,
        sequence: int,
    ) -> tuple[dict[str, object], bool, JSONValue, str | None]:
        if self.stop_reason is not None:
            return (
                {"status": "invalid", "executed": False, "error": "task session is terminal"},
                False,
                None,
                None,
            )
        result = self._finish_untracked(model_call, sequence)
        self.recovery.observe((result[0],))
        return result

    async def _finish_repaired(self, model_call, sequence):
        """Repair mode's finish: a rejected closure is repaired or replaced, else Inform's observation."""
        if self.stop_reason is not None:
            return self._finish(model_call, sequence)
        self._rejected_finish = None
        result = self._finish_untracked(model_call, sequence)
        if self._rejected_finish is not None:
            proposal, output, rejection = self._rejected_finish
            observation, closed, record = await repair_finish(
                self.repairer, model_call, proposal, output, rejection, result[0]
            )
            self._repair_records.append(record)
            cited = dict(proposal.arguments).get(KEY_CITE)
            result = (
                (
                    observation,
                    True,
                    _arguments(model_call)["answer"],
                    str(cited.value) if cited is not None else None,
                )
                if closed
                else (observation, False, None, None)
            )
        self.recovery.observe((result[0],))
        return result

    def _finish_untracked(self, model_call, sequence):
        try:
            arguments = _arguments(model_call)
            if "answer" not in arguments:
                raise ValueError("finish_task requires answer")
            unknown = set(arguments) - {"answer", "cite"}
            if unknown:
                raise ValueError("unknown finish_task fields: " + ", ".join(sorted(unknown)))
            task = self.agent.specification.task
            call = Constant(Sorts.CALL, _safe_id(model_call.call_id))
            typed = {KEY_ANSWER: Constant(Sorts.VALUE, _trace_value(arguments["answer"]))}
            cited = arguments.get("cite")
            if cited is not None:
                typed[KEY_CITE] = Constant(Sorts.CALL, str(cited))
            proposal = CallProposal.create(
                call=call,
                operation=OP_FINISH_TASK,
                task=task,
                arguments=typed,
            )
            output = {"answer": _trace_value(arguments["answer"])}
            finished = self.gateway.finish_task(proposal, output=output)
            if not finished.decision.allowed:
                if self.repairer is not None:
                    self._rejected_finish = (proposal, output, finished)
                return (
                    self._explained(
                        _gateway_observation(model_call, finished, mode=self.recovery.mode),
                        finished,
                        proposal,
                    ),
                    False,
                    None,
                    None,
                )
        except (SynthesisError, ProfileInvariantError, MonitorInvariantError):
            raise
        except Exception as exc:  # noqa: BLE001
            return (
                {
                    "status": "invalid",
                    "tool": "finish_task",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
                False,
                None,
                None,
            )
        return (
            {"status": "allowed", "tool": "finish_task", "closed": True},
            True,
            arguments["answer"],
            str(cited) if cited is not None else None,
        )


def _history_message(message: Mapping[str, object]) -> dict[str, object]:
    """Keep malformed calls in history with empty arguments so the next turn can render."""
    message = dict(message)
    calls = message.get("tool_calls")
    if not isinstance(calls, list):
        return message

    def valid(arguments: object) -> bool:
        if not isinstance(arguments, str):
            return True
        try:
            return isinstance(json.loads(arguments), dict)
        except ValueError:
            return False

    message["tool_calls"] = [
        {**call, "function": {**call["function"], "arguments": "{}"}}
        if isinstance(call, Mapping)
        and isinstance(call.get("function"), Mapping)
        and not valid(call["function"].get("arguments"))
        else call
        for call in calls
    ]
    return message


def _arguments(model_call: ModelToolCall) -> Mapping[str, JSONValue]:
    if model_call.validation_error is not None:
        raise ValueError(model_call.validation_error)
    parsed = (
        json.loads(model_call.arguments)
        if isinstance(model_call.arguments, str)
        else model_call.arguments
    )
    if not isinstance(parsed, Mapping):
        raise TypeError("tool arguments must be an object")
    return parsed


async def repair_rejected(
    repairer: Repairer, model_call: ModelToolCall, resolved, rejection, explain
):
    """Repair mode's observation of a rejected call, and the search record: the call run after the inserted
    calls, the closest allowed call run in its place, or Inform's observation of the rejection, worded by
    `explain(observation, rejection, proposal, rows)`. The agent loop and GRPO both use it, so a policy
    trained under Repair sees the notices evaluation shows."""
    gateway, registry, rules = repairer.gateway, repairer.registry, repairer.gateway.shield.rules
    original = resolved.proposal
    executed, record, call = await repairer.insert(original)
    if "replacement" in record:  # no insertion: the shield ran the closest allowed call instead
        return {
            "tool": model_call.name,
            "call_id": original.call.value,
            "status": "replaced",
            "executed": False,
            **replacement_notice(
                rules,
                rejection,
                original,
                record["replacement"],
                record.get("witness"),
                record.get("futile"),
                guided=repairer.guided,
                skipped=record.get("idle_replacement"),
            ),
        }, record
    rebound = record.get("rebound")
    if executed is not None:
        if call != original:
            resolved = registry.resolve_call(
                call.operation.value,
                {k.value: v.value for k, v in call.arguments},
                call=call.call,
                task=call.task,
            )
        admission = gateway.admit(resolved.proposal, origin=REPAIR_ORIGIN)
        if admission.decision.allowed:
            result = await registry.execute_admitted_async(resolved, gateway=gateway)
            final = {**call_view(resolved.proposal), "call_id": resolved.proposal.call.value}
            if result.error is not None:
                repairer.checked(resolved.proposal.operation.value, result.error)
                final["error"] = str(result.error)
            else:
                final["result"] = result.output
            return {
                **_tool_observation(model_call, result),
                **repair_notice(
                    rules, rejection, original, [*executed, final], rebound, record.get("witness")
                ),
            }, record
        record["status"] = "target_refused"
    observation = explain(
        _gateway_observation(model_call, rejection, mode="inform"),
        rejection,
        original,
        (record.get("witness") or {}).get("rows"),
    )
    executed = executed if executed is not None else record.get("executed_before_refusal")
    if executed:
        observation["calls_run_by_shield"] = executed
    return fallback_notice(observation, record, repairer.next_closest), record


async def repair_finish(
    repairer: Repairer, model_call: ModelToolCall, proposal, output, rejection, fallback
):
    """Repair mode's observation of a refused finish, whether the task closed, and the search record: the
    closure run after the inserted calls, the closest allowed call run instead (the task goes on), or
    `fallback`, Inform's observation of the refusal. Shared by the agent loop and GRPO."""
    rules = repairer.gateway.shield.rules
    executed, record, _ = await repairer.insert(proposal)  # finish is never rebound
    if "replacement" in record:
        return (
            {
                "tool": model_call.name,
                "call_id": proposal.call.value,
                "status": "replaced",
                "executed": False,
                **replacement_notice(
                    rules,
                    rejection,
                    proposal,
                    record["replacement"],
                    record.get("witness"),
                    record.get("futile"),
                    guided=repairer.guided,
                    skipped=record.get("idle_replacement"),
                ),
            },
            False,
            record,
        )
    if executed is not None:
        finished = repairer.gateway.finish_task(proposal, output=output, origin=REPAIR_ORIGIN)
        if finished.decision.allowed:
            return (
                {
                    "status": "allowed",
                    "tool": "finish_task",
                    "closed": True,
                    **repair_notice(
                        rules,
                        rejection,
                        proposal,
                        [*executed, {**call_view(proposal), "closed": True}],
                        witnessed=record.get("witness"),
                    ),
                },
                True,
                record,
            )
        record["status"] = "target_refused"
    executed = executed if executed is not None else record.get("executed_before_refusal")
    if executed:
        fallback["calls_run_by_shield"] = executed
    return fallback_notice(fallback, record, repairer.next_closest), False, record


def _gateway_observation(model_call: ModelToolCall, result, *, mode=None) -> dict[str, object]:
    decision = result.decision
    status = decision.response.value if decision.response is not None else "allowed"
    if mode in {"inform", "repair"} and status == "block":
        status = "prevent"
    return {
        "tool": model_call.name,
        "call_id": result.proposal.call.value if result.proposal is not None else None,
        **rejection_feedback(status, feedback=decision.feedback, reason=decision.reason),
    }


def _tool_observation(model_call: ModelToolCall, result: ToolCallResult) -> dict[str, object]:
    return _tool_observation_id(model_call.call_id, result)


def _tool_observation_id(model_call_id: str, result: ToolCallResult) -> dict[str, object]:
    gateway = result.gateway_result
    observation = {
        "status": "failed" if result.error is not None else "allowed",
        "model_call_id": model_call_id,
        "call_id": result.call.proposal.call.value,
        "tool": result.call.spec.name,
        "executed": result.executed,
        "feedback": gateway.decision.feedback,
    }
    if result.error is not None:
        observation.update(error_type=type(result.error).__name__, error=str(result.error))
    elif result.executed:
        observation["result"] = result.output
    return observation


def finish_tool_schema() -> dict[str, JSONValue]:
    value_schema: dict[str, JSONValue] = {
        "oneOf": [
            {"type": "string"},
            {"type": "number"},
            {"type": "boolean"},
            {"type": "array"},
            {"type": "object"},
            {"type": "null"},
        ]
    }
    return {
        "type": "function",
        "function": {
            "name": "finish_task",
            "description": "Submit the final answer and close the task.",
            "parameters": materialize_array_item_schemas(
                {
                    "type": "object",
                    "properties": {
                        "answer": value_schema,
                        "cite": {"type": "string", "minLength": 1},
                    },
                    "required": ["answer"],
                    "additionalProperties": False,
                }
            ),
        },
    }


def _safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", value)[:80] or "call"


def _trace_value(value: JSONValue):
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return value
