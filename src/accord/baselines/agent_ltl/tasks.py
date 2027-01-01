"""Explicit, deterministic ACCORD-to-AgentLTL data projection."""

from __future__ import annotations

from .layered import build_layered_constraints


def project_trace(trace):
    """Keep starts in order."""
    calls = {}
    for event in trace.events:
        for fact in event.facts:
            if fact.predicate == "Start":
                call, operation, _ = fact.arguments
                calls[call] = {
                    "tool_name": str(operation.value),
                    "arguments": {},
                    "id": str(call.value),
                    "tool_result": None,
                    "status": "pending",
                }
        for fact in event.facts:
            if fact.predicate.startswith("Arg_") and fact.arguments[0] in calls:
                call, key, value = fact.arguments
                if key.value not in {"reads", "writes"}:
                    calls[call]["arguments"][str(key.value)] = value.value
            elif fact.predicate == "Return":
                calls[fact.arguments[0]]["status"] = "returned"
                calls[fact.arguments[0]]["tool_result"] = {}
            elif fact.predicate == "Fail":
                calls[fact.arguments[0]]["status"] = "failed"
        for fact in event.facts:
            if fact.predicate.startswith("Result_") and fact.arguments[0] in calls:
                call, key, value = fact.arguments
                calls[call]["tool_result"][str(key.value)] = value.value
    for row in calls.values():
        # Event facts are sets. Stabilize dict insertion order before upstream
        # interpolates arguments into human-readable constraint descriptions.
        row["arguments"] = dict(sorted(row["arguments"].items()))
        if isinstance(row["tool_result"], dict):
            row["tool_result"] = dict(sorted(row["tool_result"].items()))
        if row["tool_name"] == "finish_task":
            row["tool_name"] = "final_answer"
            # Citation is host protocol metadata, not the submitted answer.
            row["arguments"] = {"answer": row["arguments"]["answer"]}
    return list(calls.values())


def prepare_task(task):
    from ...benchmark.validation import compile_task
    from ...domain import Trace
    from ...policy_io import compile_trace

    fixture = task.gold.admissible_traces[0]
    context, *_ = compile_task(task)
    trace = Trace(
        context.signature,
        compile_trace(fixture.steps, context.task, context.signature),
        context.configured_constants,
    )
    projected = project_trace(trace)
    # Upstream simulator gold traces contain ordinary tools, not final_answer.
    gold = [
        {
            "tool_name": r["tool_name"],
            "args": r["arguments"],
            "result": r["tool_result"],
            "status": r["status"],
            "call_id": r["id"],
        }
        for r in projected
        if r["tool_name"] != "final_answer"
    ]
    literals = set(task.configured_inputs)
    literals.update(c.value for c in task.public_constants if c.sort == "Value")
    step_meta = [
        {"literal_args": {k: v for k, v in r["args"].items() if v in literals}, "branch_info": None}
        for r in gold
    ]
    # The generated isolated branch counterexample explicitly names the alternative.
    # Do not infer alternatives from the much larger unused tool catalogue.
    if task.family == "branch_correctness":
        reference = [s for s in fixture.steps if s.kind == "start" and s.operation != "finish_task"]
        for bad in task.gold.violating_traces:
            if not any(r.startswith("branch_correctness.") for r in bad.violates):
                continue
            alternative = [
                s for s in bad.steps if s.kind == "start" and s.operation != "finish_task"
            ]
            for i, (good, wrong) in enumerate(zip(reference, alternative)):
                if good.operation != wrong.operation:
                    step_meta[i]["branch_info"] = {
                        "correct_tool": good.operation,
                        "wrong_tool": wrong.operation,
                        "context": task.gold.rule_metadata[next(iter(bad.violates))][
                            "public_requirement"
                        ],
                    }
                    break
    names = [o.template.name for o in task.operations]
    forbidden = [n for n in names if n not in task.authorized_operations]
    return build_layered_constraints(gold, names, forbidden, task.family, step_meta)
