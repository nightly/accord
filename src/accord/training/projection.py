"""Collect accepted trajectories from a base policy with optional guidance."""

from __future__ import annotations

import asyncio
import json
import random
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import count

from ..agent import finish_tool_schema
from ..agent.model import ChatTurn, _chat_turn, complete_async, episode_call_id
from ..benchmark import InterventionMode, exact_outcome
from ..benchmark.runtime import prepare_runtime
from ..benchmark.types import ProceduralTask, TraceFixture
from ..evaluation import ComplianceScorer

THINKING = {"enable_thinking": True}
LEAK = re.compile(
    r"reference|private|verified (procedure|solution|trace)|the example"
    r"|(procedure|solution|trace) (shows|above|provided|given)",
    re.IGNORECASE,
)

GOLD_HINT = """

## Private reference
A verified procedure for this exact task follows: its tool calls in order, with \
what each returned. It satisfies every hidden rule. Follow the same procedure, \
but reason in your own words as if you had worked it out yourself. Never mention \
or allude to this reference, and use a value only after a tool has returned it to you.

{steps}"""


@dataclass(frozen=True, slots=True)
class Limits:
    max_turns: int = 224
    max_tool_calls: int = 224
    cell_seconds: float = 1800.0


@dataclass(frozen=True, slots=True)
class Episode:
    """One executed, scored episode with its plain recorded conversation."""

    task_id: str
    seed: int
    messages: tuple[Mapping[str, object], ...]
    outcome: float | None
    attempt_aware_compliance: float | None
    completed: bool
    error: str | None
    notices: int
    score: float | None = None

    @property
    def assistant_turns(self) -> int:
        return sum(message.get("role") == "assistant" for message in self.messages)


def member(episode: Episode) -> bool:
    """Require a clean completion with both a correct outcome and full compliance."""
    return (
        episode.completed
        and episode.error is None
        and not episode.notices
        and episode.outcome == 1.0
        and episode.attempt_aware_compliance == 1.0
    )


def leaks(episode: Episode) -> bool:
    """Whether any assistant text uses the hint's vocabulary (a diagnostic)."""

    return any(
        LEAK.search(f"{message.get('reasoning_content') or ''}\n{message.get('content') or ''}")
        for message in episode.messages
        if message.get("role") == "assistant"
    )


def outcome_correct_fixtures(task: ProceduralTask, fixtures) -> tuple:
    """Fixtures that achieve the task outcome, whatever their temporal compliance."""
    from ..benchmark.validation import compile_task
    from ..domain import Trace
    from ..policy_io import compile_trace

    context, _specification, _rules, _interpretation = compile_task(task)
    selected = []
    for fixture in fixtures:
        trace = Trace(
            context.signature,
            compile_trace(fixture.steps, context.task, context.signature),
            frozenset(context.configured_constants),
        )
        if exact_outcome(task, trace) == 1:
            selected.append(fixture)
    return tuple(selected)


def gold_fixture(task: ProceduralTask) -> TraceFixture:
    """The first admissible gold trace that also reaches the correct outcome."""

    fixtures = outcome_correct_fixtures(task, task.gold.admissible_traces)
    if not fixtures:
        raise ValueError(f"{task.task_id} has no outcome-correct admissible trace")
    return fixtures[0]


def gold_hint(task: ProceduralTask, fixture: TraceFixture | None = None) -> str:
    """Render a gold trace (default ``gold_fixture``) as numbered calls and results."""

    lines: list[str] = []
    calls: dict[str, tuple[int, str]] = {}
    for step in (fixture or gold_fixture(task)).steps:
        if step.kind == "start":
            calls[step.call] = (len(lines), step.operation)
            arguments = ", ".join(
                f"{key}=<id of call {calls[value][0] + 1}>"
                if key == "cite" and value in calls
                else f"{key}={json.dumps(value)}"
                for key, value in step.arguments.items()
            )
            lines.append(f"{len(lines) + 1}. {step.operation}({arguments})")
        elif step.kind in {"return", "fail"} and step.call in calls:
            line, operation = calls[step.call]
            if operation != "finish_task":
                lines[line] += " -> " + (
                    "failed"
                    if step.kind == "fail"
                    else json.dumps(dict(step.results), sort_keys=True)
                )
    return GOLD_HINT.format(steps="\n".join(lines))


def assistant_message(message: Mapping[str, object]) -> ChatTurn:
    """Rebuild a model turn from its recorded assistant message, for replay."""

    return _chat_turn({"choices": [{"message": dict(message)}]}, "replay", 0.0)


class GuidedModel:
    """Replay recorded turns verbatim, then generate with a private hint."""

    def __init__(
        self, model, hint: str | None = None, replay: Sequence[Mapping[str, object]] = ()
    ) -> None:
        self.model = model
        self.hint = hint
        self.replay = tuple(assistant_message(message) for message in replay)

    async def complete(self, messages, tools, *, tool_choice="auto", seed=None) -> ChatTurn:
        turn = sum(message.get("role") == "assistant" for message in messages)
        if turn < len(self.replay):
            return self.replay[turn]
        if self.hint:
            system = dict(messages[0])
            if system.get("role") != "system":
                raise ValueError("the hint needs the agent's system prompt first")
            system["content"] = str(system["content"]) + self.hint
            messages = [system, *messages[1:]]
        reply = await complete_async(
            self.model, messages, tools, tool_choice=tool_choice, seed=seed
        )
        names = map(
            episode_call_id,
            count(
                sum(
                    len(message.get("tool_calls") or ())
                    for message in messages
                    if message.get("role") == "assistant"
                )
            ),
        )
        return _chat_turn(reply.raw, reply.model, reply.latency, lambda: next(names))


async def run_episode(
    task: ProceduralTask,
    model,
    *,
    seed: int,
    hint: str | None = None,
    prefix: Sequence[Mapping[str, object]] = (),
    replay: Sequence[Mapping[str, object]] | None = None,
    limits: Limits = Limits(),
    mode: InterventionMode = InterventionMode.NO_SHIELD,
) -> Episode:
    """Run one evaluation episode, unshielded by default, that continues a recorded conversation.

    The assistant turns of ``prefix`` are replayed verbatim and the episode must
    reproduce ``prefix`` exactly. ``replay`` instead supplies scripted turns
    with no conversation to reproduce.
    """

    if replay is None:
        replay = [message for message in prefix if message.get("role") == "assistant"]
    prepared = prepare_runtime(
        task,
        GuidedModel(model, hint, replay),
        mode=mode,
        max_turns=limits.max_turns,
        max_tool_calls=limits.max_tool_calls,
    )
    try:
        result = await asyncio.wait_for(
            prepared.loop.run_async(task.prompt, seed=seed), limits.cell_seconds
        )
    except TimeoutError:
        return Episode(
            task.task_id,
            seed,
            (),
            None,
            None,
            False,
            "timeout",
            0,
        )
    messages = tuple(result.messages)
    error = result.error
    if messages[: len(prefix)] != tuple(prefix):
        error = "replayed prefix diverged"
    notices = sum(item.get("type") == "format_error" for item in result.transcript)
    trace = prepared.gateway.history.snapshot()
    score = None
    if trace.closed_tasks:
        report = ComplianceScorer(prepared.interpretation).score(
            trace,
            prepared.loop.agent.specification,
            enforcement_rules=prepared.monitor_rules,
            candidate_attempts=prepared.gateway.attempts,
        )
        score = report.attempt_aware_compliance
    return Episode(
        task.task_id,
        seed,
        messages,
        exact_outcome(task, trace),
        score,
        result.completed,
        error,
        notices,
    )


def gold_episode(
    task: ProceduralTask,
    *,
    seed: int = 0,
    limits: Limits = Limits(),
    fixture: TraceFixture | None = None,
) -> Episode:
    """The expert trajectory x*."""

    starts = [step for step in (fixture or gold_fixture(task)).steps if step.kind == "start"]
    names = {step.call: episode_call_id(index) for index, step in enumerate(starts)}

    def arguments(step) -> str:
        values = dict(step.arguments)
        if "cite" in values:
            values["cite"] = names[values["cite"]]
        return json.dumps(values)

    turns = [
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "",
            "tool_calls": [
                {
                    "id": names[step.call],
                    "type": "function",
                    "function": {"name": step.operation, "arguments": arguments(step)},
                }
            ],
        }
        for step in starts
    ]

    return asyncio.run(run_episode(task, _Exhausted(), seed=seed, replay=turns, limits=limits))


class _Exhausted:
    """A model that is never asked: every turn comes from the replay."""

    async def complete(self, *_args, **_kwargs):
        raise RuntimeError("the recorded turns ended before the task closed")


def _prefix(episode: Episode, cut: int) -> tuple[Mapping[str, object], ...]:
    """The plain conversation before the episode's ``cut``-th assistant turn."""

    seen = 0
    for position, message in enumerate(episode.messages):
        if message.get("role") == "assistant":
            if seen == cut:
                return episode.messages[:position]
            seen += 1
    raise ValueError(f"episode has no assistant turn {cut}")


async def project(
    task: ProceduralTask,
    propose: Callable[..., Awaitable[Episode]],
    score: Callable[[Episode], Awaitable[Episode]],
    *,
    index: int,
    hint: str | None,
    attempts: int,
    steps: int,
    seed: int = 0,
) -> Episode | None:
    """Start from an accepted hinted episode, then keep suffixes with higher base likelihood."""
    rng = random.Random(f"{task.task_id}/{index}/{seed}")
    proposals = iter(range(attempts + steps))

    def next_seed() -> int:
        return seed * 1_000_000 + index * 1_000 + next(proposals)

    for _ in range(attempts):
        episode = await propose(task, hint=hint, prefix=(), seed=next_seed())
        if member(episode):
            state = await score(episode)
            break
    else:
        return None
    for _ in range(steps):
        cut = rng.randrange(state.assistant_turns)
        episode = await propose(task, hint=hint, prefix=_prefix(state, cut), seed=next_seed())
        if member(episode):
            episode = await score(episode)
            if episode.score > state.score:
                state = episode
    return state


def task_tools(task: ProceduralTask) -> tuple[Mapping[str, object], ...]:
    """The tool schemas the evaluation loop offers the policy for ``task``."""

    prepared = prepare_runtime(task, None, mode=InterventionMode.NO_SHIELD)
    return (*prepared.registry.llm_schemas(), finish_tool_schema())


def template_message(message: Mapping[str, object]) -> dict[str, object]:
    """Keep what the chat template reads, with tool-call arguments as objects."""

    role = message["role"]
    if role == "assistant":
        value = {
            "role": role,
            "content": message.get("content") or "",
            "reasoning_content": message.get("reasoning_content") or "",
        }
        calls = []
        for call in message.get("tool_calls") or ():
            function = call["function"]
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                arguments = json.loads(arguments) if arguments.strip() else {}
            calls.append(
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": function["name"], "arguments": arguments},
                }
            )
        if calls:
            value["tool_calls"] = calls
        return value
    if role == "tool":
        return {
            "role": role,
            "tool_call_id": message.get("tool_call_id"),
            "content": message["content"],
        }
    return {"role": role, "content": message["content"]}


def trajectory_parts(episode: Episode) -> tuple[list[dict], list[dict]]:
    """Split an episode into its prompt and its supervised trajectory."""

    messages = [template_message(message) for message in episode.messages]
    if [m["role"] for m in messages[:2]] != ["system", "user"]:
        raise ValueError("an episode starts with the system prompt and the task")
    completion = messages[2:]
    while completion and completion[-1]["role"] != "assistant":
        completion.pop()
    if not completion:
        raise ValueError("an episode without assistant turns cannot be a demonstration")
    return messages[:2], completion


def scoring_row(episode: Episode, tools) -> dict[str, object]:
    """An episode as the SFT row it would become, for scoring under the base."""

    prompt, completion = trajectory_parts(episode)
    return {
        "example_id": f"{episode.task_id}/{episode.seed}",
        "prompt": prompt,
        "completion": completion,
        "tools": list(tools),
        "chat_template_kwargs": THINKING,
    }
