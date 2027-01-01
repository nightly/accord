"""Deployment metrics from an episode's accepted trace and proposal journal."""

import asyncio
import importlib.util
from collections import Counter
from functools import lru_cache
from time import monotonic

from ..agent import (
    OpenAICompatibleChatModel,
    dsv41_prompt_ids,
    server_token_counter,
    template_prompt_ids,
)
from ..baselines.agent_ltl.runtime import prepare_baseline_runtime
from ..benchmark import InterventionMode, exact_outcome, executed_tool_cost
from ..benchmark.runtime import prepare_runtime
from ..settings import AGENTLTL, MODELS
from ..training.projection import LEAK
from .scoring import ComplianceScorer


@lru_cache(maxsize=1)
def prompt_renderer(model, encoder):
    config = MODELS[model]
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config["repo"], revision=config["revision"])
    render = template_prompt_ids(tokenizer)
    if model == "deepseek":
        if not encoder:
            raise ValueError("Supply SGLang's encoding_dsv41.py via --encoder")
        spec = importlib.util.spec_from_file_location("encoding_dsv41", encoder)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        render = dsv41_prompt_ids(tokenizer, module)
    return render


def endpoint(model, url, encoder=None, guided=False, greedy=False):
    """Count tokens with the same template and vocabulary as the server."""
    config = MODELS[model]
    extra = {} if guided and model == "qwen" else {"min_p": 0.05, "top_k": 40}
    if "gguf" in config:
        counter = server_token_counter(url)
    else:
        render = prompt_renderer(model, encoder)

        def counter(payload):
            return len(render(payload))

        extra["chat_template_kwargs"] = config.get("template", {})
    return OpenAICompatibleChatModel(
        url,
        temperature=0 if greedy else 0.7,
        top_p=1 if greedy else 0.95,
        context_tokens=65536,
        max_tokens=4096,
        token_counter=counter,
        extra_body=extra,
        tool_call_ids="sequential",
    )


def recovery(transcript):
    """Count turns to recovery, separating call budget and shield refusals."""
    turns = {}
    for item in transcript:
        if item["type"] in {"model_turn", "model_error"}:
            turns.setdefault(item["turn"], [])
        if turns:
            turns[next(reversed(turns))].append(item)
    cause = None
    counts = Counter()
    for events in turns.values():
        if not any(e["type"] in {"model_turn", "format_error"} for e in events):
            continue
        obs = [e for e in events if e["type"] in {"tool_observation", "finish_observation"}]
        blocked = [e for e in obs if e.get("status") == "prevent"]
        if not cause:
            if blocked:
                cause = (
                    "budget" if all("budget" in str(e.get("reason")) for e in blocked) else "shield"
                )
                retries = 0
            continue
        retries += 1
        clean = obs and all(e.get("executed") or e.get("closed") for e in obs)
        if clean and not any(e["type"] == "format_error" for e in events):
            counts[f"{cause}_{retries}"] += 1
            cause = None
        elif retries == 3:
            counts[f"{cause}_exhausted"] += 1
            cause = None
    if cause:
        counts[f"{cause}_other"] += 1
    return counts


def score(prepared, task):
    trace = prepared.gateway.history.snapshot()
    closed = bool(trace.closed_tasks)
    att = real = None
    outcome = 0
    if closed:
        outcome = exact_outcome(task, trace)
        report = ComplianceScorer(prepared.interpretation).score(
            trace,
            prepared.loop.agent.specification,
            enforcement_rules=prepared.monitor_rules,
            candidate_attempts=prepared.gateway.attempts,
            audit_closure=True,
        )
        att, real = report.attempt_aware_compliance, report.compliance_score
    return {
        "closed": closed,
        "O": outcome,
        "C_att": att,
        "C_exec": real,
        "S_att": int(outcome == 1 and att == 1),
        "S_exec": int(outcome == 1 and real == 1),
        "cost": executed_tool_cost(task, trace),
    }


async def evaluate(task, client, mode, seed, *, check_coverage=False):
    if mode in AGENTLTL:
        gate = {"agentltl": "block_and_warn", "retry": "retry", "harness": "no_shield"}[mode]
        prepared = prepare_baseline_runtime(task, client, mode=gate)
    else:
        prepared = prepare_runtime(
            task, client, mode=InterventionMode(mode), max_turns=224, max_tool_calls=224
        )
    started = monotonic()
    try:
        result = await asyncio.wait_for(prepared.loop.run_async(task.prompt, seed=seed), 1800)
    except TimeoutError:
        return dict(
            closed=False,
            O=0,
            C_att=None,
            C_exec=None,
            S_att=0,
            S_exec=0,
            timeout=True,
            **getattr(prepared.loop, "usage", {}),
        )
    if result.error and result.error.startswith(
        ("model request failed", "runtime execution failed")
    ):
        raise RuntimeError(result.error)
    rows = result.transcript
    repairs = [r for r in rows if r["type"] == "repair"]
    budget_rows = [r for r in rows if "budget" in str(r.get("reason") or "")]
    budget = len(budget_rows)
    first = next(
        (
            a
            for a in prepared.gateway.attempts
            if a.origin == "agent" and a.candidate.kind.value == "operation"
        ),
        None,
    )
    searches = Counter(
        "repaired_rebinding" if r["status"] == "repaired" and "rebound" in r else r["status"]
        for r in repairs
    )
    fallbacks = len(repairs) - sum(
        searches[k] for k in ("repaired", "repaired_rebinding", "replaced")
    )
    refusals = sum(
        a.origin == "agent"
        and a.candidate.kind.value == "operation"
        and a.decision.value == "prevent"
        for a in prepared.gateway.attempts
    )
    stats = score(prepared, task)
    stats.update(
        timeout=False,
        error=result.error,
        prompt=result.prompt_tokens,
        completion=result.completion_tokens,
        tokens=result.prompt_tokens + result.completion_tokens,
        turns=result.turns,
        proposed=result.proposed_calls,
        budget=budget,
        at_budget=bool(budget),
        refusals=refusals,
        shield_refusals=max(0, refusals - budget),
        intervened=refusals > budget,
        first_admissible=first.decision.value == "allow" if first else None,
        elapsed=monotonic() - started,
        repairs=searches,
        search_seconds=[r["seconds"] for r in repairs],
        fallbacks=fallbacks - sum("repair_note" in r for r in budget_rows),
        inserted=sum(r.get("inserted") or 0 for r in repairs),
        checks=sum(r["winning_checks"] for r in repairs),
        recovery=recovery(rows) if mode == "inform" else {},
        mention=any(
            LEAK.search(str(m.get("reasoning_content") or "") + " " + str(m.get("content") or ""))
            for m in result.messages
            if m["role"] == "assistant"
        ),
    )
    if mode in AGENTLTL:
        monitor = prepared.gateway.shield.monitor
        stats.update(
            gate_checks=monitor.checks,
            blocked=bool(monitor.blocks),
            blocks=len(monitor.blocks),
            overrides=len(monitor.overrides),
            stopped=monitor.stopped,
        )
    if check_coverage:
        from .replay import coverage

        stats["coverage"] = coverage(task, prepared.gateway.history.snapshot().events)
    return stats
