"""Load the stateful benchmark tasks."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from ..domain import Constant
from ..policy_io import OperationTemplate, TraceStep, candidate_from_dict
from ..tools.finite import FiniteTool, Transition
from .types import (
    ControllerEvent,
    DataSplit,
    GoldBundle,
    ProceduralOperation,
    ProceduralTask,
    RepairProfile,
    TaskVariant,
    TraceFixture,
)


def load_task(path: Path) -> ProceduralTask:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError("benchmark task must be an object")
    return task_from_dict(payload)


def task_from_dict(payload: Mapping[str, object]) -> ProceduralTask:
    _exact_keys(
        payload,
        {
            "schema_version",
            "variant",
            "task_id",
            "family",
            "surface",
            "scenario",
            "coverage_tags",
            "split",
            "prompt",
            "operations",
            "resources",
            "authorized_operations",
            "configured_inputs",
            "public_constants",
            "controller_events",
            "world_state",
            "budgets",
            "outcome",
            "gold",
        },
        "task",
    )
    if payload.get("schema_version") not in {7, 8}:
        raise ValueError("only procedural task schemas v7/v8 are supported")
    variant = TaskVariant(str(payload["variant"]))
    operations_payload = _list(payload, "operations")
    operations = []
    for row in operations_payload:
        item = _mapping(row, "operation")
        _exact_keys(
            item,
            {
                "name",
                "description",
                "arguments",
                "results",
                "result",
                "cost",
                "latency_seconds",
                "fail",
                "effect",
                "transitions",
            },
            "operation",
        )
        name = str(item["name"])
        operations.append(
            ProceduralOperation(
                OperationTemplate(
                    name,
                    _string_mapping(item.get("arguments", {})),
                    _string_mapping(item.get("results", {})),
                ),
                str(item["description"]),
                _string_mapping(item.get("result", {})),
                float(item.get("cost", 1.0)),
                float(item.get("latency_seconds", 0.0)),
                bool(item.get("fail", False)),
                str(item.get("effect", "pure")),
                _transitions(item["transitions"]) if "transitions" in item else None,
            )
        )
    gold_payload = _mapping(payload["gold"], "gold")
    _exact_keys(
        gold_payload,
        {
            "schema_version",
            "policy",
            "metadata",
            "admissible_traces",
            "violating_traces",
            "repair_profile",
        },
        "gold",
    )
    if gold_payload.get("schema_version") != 7:
        raise ValueError("only procedural gold schema v7 is supported")
    metadata = _mapping(gold_payload["metadata"], "gold metadata")
    for rule_id, value in metadata.items():
        row = _mapping(value, f"metadata {rule_id}")
        _exact_keys(
            row,
            {"layer", "severity", "category", "checker", "enforcement", "public_requirement"},
            f"metadata {rule_id}",
        )
        if row["checker"] not in {
            "progression",
            "compiled",
            "safety_invariant",
            "spawned_response",
        }:
            raise ValueError(f"metadata {rule_id} has an unknown checker")
    repair_payload = _mapping(gold_payload["repair_profile"], "repair profile")
    _exact_keys(
        repair_payload,
        {"backend", "identifier_sorts", "independence"},
        "repair profile",
    )
    independence = []
    for pair in _list(repair_payload, "independence"):
        if not isinstance(pair, list) or len(pair) != 2:
            raise TypeError("repair independence entries must be pairs")
        independence.append((str(pair[0]), str(pair[1])))
    gold = GoldBundle(
        candidate_from_dict(_mapping(gold_payload["policy"], "gold policy")),
        {str(key): _mapping(value, f"metadata {key}") for key, value in metadata.items()},
        tuple(_fixture(item) for item in _list(gold_payload, "admissible_traces")),
        tuple(_fixture(item) for item in _list(gold_payload, "violating_traces")),
        RepairProfile(
            str(repair_payload["backend"]),
            tuple(map(str, _list(repair_payload, "identifier_sorts"))),
            tuple(independence),
        ),
    )
    budgets = _mapping(payload["budgets"], "budgets")
    outcome = _mapping(payload["outcome"], "outcome")
    _exact_keys(budgets, {"tool_cost", "calls", "tokens", "time_seconds"}, "budgets")
    _exact_keys(outcome, {"kind", "expected", "state", "answer_source"}, "outcome")
    expected_kind = "state_goal" if payload["schema_version"] == 8 else "exact_answer"
    if outcome.get("kind") != expected_kind:
        raise ValueError(f"task schema requires {expected_kind} outcomes")
    return ProceduralTask(
        public_constants=tuple(
            Constant(str(row["sort"]), row["value"]) for row in _list(payload, "public_constants")
        ),
        task_id=str(payload["task_id"]),
        family=str(payload["family"]),
        surface=str(payload["surface"]),
        scenario=str(payload["scenario"]),
        coverage_tags=tuple(map(str, _list(payload, "coverage_tags"))),
        split=DataSplit(str(payload["split"])),
        variant=variant,
        prompt=str(payload["prompt"]),
        operations=tuple(operations),
        resources=tuple(map(str, _list(payload, "resources"))),
        authorized_operations=tuple(map(str, _list(payload, "authorized_operations"))),
        configured_inputs=tuple(map(str, _list(payload, "configured_inputs"))),
        controller_events=tuple(
            _controller_event(item) for item in _list(payload, "controller_events")
        ),
        world_state=dict(_mapping(payload["world_state"], "world_state")),
        tool_budget=float(budgets["tool_cost"]),
        call_budget=int(budgets["calls"]),
        token_budget=int(budgets["tokens"]),
        time_budget_seconds=float(budgets["time_seconds"]),
        expected_answer=str(outcome["expected"]),
        gold=gold,
        schema_version=int(payload["schema_version"]),
        state_goal=_string_mapping(outcome.get("state", {})),
        answer_source=str(outcome.get("answer_source", "observed")),
    )


def _transitions(value):
    if not isinstance(value, list):
        raise TypeError("transitions must be a list")
    cases = []
    for item in value:
        row = _mapping(item, "transition")
        _exact_keys(row, {"arguments", "requires", "assigns", "result"}, "transition")
        cases.append(
            Transition(
                *(
                    tuple(_string_mapping(row.get(key, {})).items())
                    for key in ("arguments", "requires", "assigns", "result")
                )
            )
        )
    return FiniteTool(tuple(cases))


def _controller_event(value: object) -> ControllerEvent:
    payload = _mapping(value, "controller event")
    _exact_keys(
        payload,
        {"kind", "trigger_operation", "superseded", "replacement"},
        "controller event",
    )
    return ControllerEvent(
        kind=str(payload["kind"]),
        trigger_operation=str(payload["trigger_operation"]),
        superseded=str(payload.get("superseded", "")),
        replacement=str(payload.get("replacement", "")),
    )


def _fixture(value: object) -> TraceFixture:
    payload = _mapping(value, "trace fixture")
    _exact_keys(
        payload,
        {"fixture_id", "steps", "violates", "expected_outcome"},
        "trace fixture",
    )
    steps = []
    for step_value in _list(payload, "steps"):
        row = _mapping(step_value, "trace step")
        _exact_keys(
            row,
            {"kind", "call", "operation", "arguments", "results", "reads", "writes"},
            "trace step",
        )
        steps.append(
            TraceStep(
                kind=str(row["kind"]),
                call=str(row.get("call", "")),
                operation=str(row.get("operation", "")),
                arguments=_string_mapping(row.get("arguments", {})),
                results=_string_mapping(row.get("results", {})),
                reads=tuple(map(str, row.get("reads", []))),
                writes=tuple(map(str, row.get("writes", []))),
            )
        )
    return TraceFixture(
        str(payload["fixture_id"]),
        tuple(steps),
        tuple(map(str, payload.get("violates", []))),
        bool(payload.get("expected_outcome", True)),
    )


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be an object")
    return value


def _list(payload: Mapping[str, object], key: str) -> list[object]:
    value = payload.get(key)
    if not isinstance(value, list):
        raise TypeError(f"{key} must be a list")
    return value


def _string_mapping(value: object) -> dict[str, str]:
    mapping = _mapping(value, "mapping")
    return {str(key): str(item) for key, item in mapping.items()}


def _exact_keys(payload: Mapping[str, object], allowed: set[str], label: str) -> None:
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f"unknown {label} fields: {', '.join(sorted(unknown))}")
