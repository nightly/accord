"""Generate one tool conversation without re-tokenising any sampled assistant text."""

import asyncio
from dataclasses import dataclass, field

from ..agent import finish_tool_schema
from .environment import Environment
from .templates import accept_harmony_call_layouts, keep_tool_arguments_as_text


@dataclass
class Rollout:
    tokens: list[int]
    positions: list[int] = field(default_factory=list)
    turns: list[int] = field(default_factory=list)
    sampled: list[float] = field(default_factory=list)
    routes: object = None
    reward: float = -1.0
    calls: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


class Conversation:
    def __init__(self, tokenizer, kwargs):
        from trl.chat_template_utils import (
            add_response_schema,
            get_training_chat_template,
            is_chat_template_prefix_preserving,
        )

        if not getattr(tokenizer, "response_template", None) and not getattr(
            tokenizer, "response_schema", None
        ):
            add_response_schema(tokenizer)
        keep_tool_arguments_as_text(tokenizer)
        accept_harmony_call_layouts(tokenizer)
        self.template = (
            None
            if is_chat_template_prefix_preserving(tokenizer)
            else get_training_chat_template(tokenizer)
        )
        self.tokenizer = tokenizer
        self.kwargs = kwargs

    def render(self, messages, generate=True, tools=None):
        return self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=True,
            return_dict=False,
            chat_template=self.template,
            add_generation_prompt=generate,
            **self.kwargs,
        )

    def suffix(self, observations):
        # As in TRL, splice at the last assistant stop token. Retain the template's newline.
        call = {"type": "function", "function": {"name": observations[0]["name"], "arguments": {}}}
        start = [
            {"role": "user", "content": "dummy"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
        ]
        prefix = self.render(start, False)
        full = self.render(start + observations)
        ends = [i + 1 for i, tok in enumerate(prefix) if tok == self.tokenizer.eos_token_id]
        k = ends[-1] if ends else len(prefix)
        if full[:k] != prefix[:k]:
            raise ValueError("The tool template changed an earlier turn")
        return full[k:]


async def tools_for_turn(env, calls, known):
    results = []
    pending = []
    for call in calls:
        fn = call.get("function", {})
        name, args = fn.get("name", "unknown"), fn.get("arguments", {})
        if not isinstance(args, dict) or name not in known:
            results.append((name, {"error": "Invalid tool name or arguments"}))
        elif name == "finish_task":
            if "answer" not in args or set(args) - {"answer", "cite"}:
                env._invalid = True
                view = {
                    "tool": name,
                    "status": "invalid",
                    "error": "finish_task requires answer and optional cite",
                }
            else:
                _, view = env._finish_observed(**args)
            results.append((name, view))
        else:
            pending.append((name, env._call_observed(name, args)))
    replies = await asyncio.gather(*(job for _, job in pending))
    results.extend((name, view) for (name, _), (_, view) in zip(pending, replies, strict=True))
    env._observe_tool_turn(len(calls))
    return [
        {"role": "tool", "name": name, "content": env._model_view(view)} for name, view in results
    ]


def sample(model, tokens, budget, eos):
    """Cache autoregressive states for the turn. Keep only the sampled token's score."""
    import torch
    from transformers import GenerationConfig

    class Recorder:
        def __init__(self):
            self.last = None
            self.scores = []

        def record(self, ids):
            if self.last is not None:
                self.scores.append(self.last.gather(1, ids[:, -1:]).squeeze())

        def __call__(self, input_ids, scores):
            self.record(input_ids)
            self.last = (scores.float() / 0.7).log_softmax(-1)
            return scores

    recorder = Recorder()
    ids = torch.tensor([tokens], device=model.device)
    settings = GenerationConfig(
        do_sample=True,
        max_new_tokens=budget,
        temperature=0.7,
        top_p=0.95,
        top_k=0,
        eos_token_id=eos,
        pad_token_id=eos[0],
        use_cache=True,
    )
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            generation_config=settings,
            logits_processor=[recorder],
        )
    recorder.record(out)
    return out[0, len(tokens) :].tolist(), torch.stack(recorder.scores).tolist()


async def rollout(model, chat, task, mode, reference, cache, eos, engine=None, index=0):
    import numpy as np
    from trl.chat_template_utils import parse_response

    env = Environment(task, mode, reference, cache)
    runtime = env._prepared
    tools = [*runtime.registry.llm_schemas(), finish_tool_schema()]
    known = {tool["function"]["name"] for tool in tools}
    prompt = chat.render(
        [
            {"role": "system", "content": runtime.loop.agent.initialization_prompt()},
            {"role": "user", "content": task.prompt},
        ],
        tools=tools,
    )
    row = Rollout(list(prompt))
    limit = min(32768, len(prompt) + 16384)
    if len(prompt) >= limit:
        raise ValueError("Prompt exceeds the training context")
    routes = []
    while len(row.tokens) < limit:
        budget = limit - len(row.tokens)
        if engine:
            segment, prob, route = await asyncio.to_thread(
                engine.request,
                row.tokens,
                budget,
                sum(len(r) for r in routes),
                index + 8 * env._turn,
            )
            routes.append(route)
        else:
            segment, prob = sample(model, row.tokens, budget, eos)
        if not segment:
            raise RuntimeError("The sampler returned an empty turn")
        msg = parse_response(chat.tokenizer, segment, prefix=row.tokens) or {}
        row.positions.extend(range(len(row.tokens) - 1, len(row.tokens) + len(segment) - 1))
        row.turns.extend([env._turn] * len(segment))
        row.sampled.extend(prob)
        row.tokens.extend(segment)
        calls = msg.get("tool_calls")
        if not calls:
            break
        observations = await tools_for_turn(env, calls, known)
        if env.is_terminal:
            break
        suffix = chat.suffix(observations)
        if len(row.tokens) + len(suffix) >= limit:
            break
        row.tokens.extend(suffix)
    if routes:
        row.routes = np.concatenate(routes)
    row.reward, row.metrics = env.score()
    row.calls = env._call_log
    return row
