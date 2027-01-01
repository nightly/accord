"""Registration, validation, and shielded dispatch for tools."""

from __future__ import annotations

import inspect
import json
from collections.abc import Hashable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import cast

from ..domain import CallProposal, Constant, Sorts
from ..runtime import ExecutionGateway, GatewayResult, OperationOutput
from .spec import JSONValue, ResourceAccess, ToolSpec, materialize_array_item_schemas


@dataclass(frozen=True, slots=True)
class ResolvedToolCall:
    spec: ToolSpec
    arguments: Mapping[str, JSONValue]
    resources: ResourceAccess
    proposal: CallProposal
    _arguments_json: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        arguments = deepcopy(dict(self.arguments))
        object.__setattr__(self, "arguments", MappingProxyType(arguments))
        object.__setattr__(
            self,
            "_arguments_json",
            json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False),
        )

    def execution_arguments(self) -> dict[str, JSONValue]:
        return cast(dict[str, JSONValue], json.loads(self._arguments_json))


@dataclass(frozen=True, slots=True)
class ToolCallResult:
    call: ResolvedToolCall
    gateway_result: GatewayResult
    output: JSONValue = None

    @property
    def executed(self) -> bool:
        return self.gateway_result.executed

    @property
    def error(self) -> Exception | None:
        return self.gateway_result.error


class ToolRegistry:
    """Canonical catalogue and the only dispatch path for normalized tools."""

    def __init__(self, tools: Iterable[ToolSpec] = ()) -> None:
        self._tools: dict[str, ToolSpec] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: ToolSpec) -> ToolSpec:
        if tool.name in self._tools or tool.name == "finish_task":
            raise ValueError(f"tool {tool.name!r} is reserved or already registered")
        self._tools[tool.name] = tool
        return tool

    def register_many(self, tools: Iterable[ToolSpec]) -> None:
        for tool in tools:
            self.register(tool)

    def get(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise KeyError(f"unknown tool {name!r}") from exc

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    @property
    def tools(self) -> Mapping[str, ToolSpec]:
        return MappingProxyType(self._tools)

    def llm_schemas(self) -> tuple[dict[str, JSONValue], ...]:
        return tuple(
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": materialize_array_item_schemas(spec.input_schema),
                },
            }
            for spec in self._tools.values()
        )

    def resolve_call(
        self,
        name: str,
        arguments: Mapping[str, JSONValue],
        *,
        call: Constant,
        task: Constant,
    ) -> ResolvedToolCall:
        spec = self.get(name)
        validated = spec.validate_input(arguments)
        resources = spec.resolve_resources(validated)
        proposal = CallProposal.create(
            call=call,
            operation=Constant(Sorts.OPERATION, spec.name),
            task=task,
            arguments={
                Constant(Sorts.KEY, key): Constant(Sorts.VALUE, _trace_value(value))
                for key, value in validated.items()
            },
            reads=(Constant(Sorts.RESOURCE, resource) for resource in resources.reads),
            writes=(Constant(Sorts.RESOURCE, resource) for resource in resources.writes),
        )
        return ResolvedToolCall(spec, validated, resources, proposal)

    def execute(
        self,
        name: str,
        arguments: Mapping[str, JSONValue],
        *,
        gateway: ExecutionGateway,
        call: Constant,
        task: Constant,
    ) -> ToolCallResult:
        resolved = self.resolve_call(name, arguments, call=call, task=task)
        captured: list[JSONValue] = []

        def backend(_: CallProposal) -> OperationOutput:
            output = resolved.spec.execute(resolved.execution_arguments())
            if inspect.isawaitable(output):
                raise TypeError("async tool requires execute_async")
            validated = resolved.spec.validate_output(output)
            captured.append(validated)
            return _trace_output(validated)

        result = gateway.submit(resolved.proposal, backend)
        return ToolCallResult(resolved, result, captured[0] if captured else None)

    async def execute_async(
        self,
        name: str,
        arguments: Mapping[str, JSONValue],
        *,
        gateway: ExecutionGateway,
        call: Constant,
        task: Constant,
    ) -> ToolCallResult:
        resolved = self.resolve_call(name, arguments, call=call, task=task)
        admitted = gateway.admit(resolved.proposal)
        if not admitted.decision.allowed:
            return ToolCallResult(resolved, admitted)
        return await self.execute_admitted_async(resolved, gateway=gateway)

    async def execute_admitted_async(
        self,
        resolved: ResolvedToolCall,
        *,
        gateway: ExecutionGateway,
    ) -> ToolCallResult:
        self._ensure_registered(resolved)
        try:
            output = resolved.spec.execute(resolved.execution_arguments())
            if inspect.isawaitable(output):
                output = await output
            validated = resolved.spec.validate_output(output)
        except Exception as exc:  # noqa: BLE001 - tool failures are observations
            result = gateway.complete(resolved.proposal, error=exc)
            return ToolCallResult(resolved, result)
        result = gateway.complete(resolved.proposal, output=_trace_output(validated))
        return ToolCallResult(resolved, result, validated)

    def _ensure_registered(self, call: ResolvedToolCall) -> None:
        if self.get(call.spec.name) is not call.spec:
            raise ValueError("resolved call does not belong to this registry")


def _trace_value(value: JSONValue) -> Hashable:
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return value


def _trace_output(output: JSONValue) -> dict[str, Hashable]:
    if isinstance(output, dict):
        return {key: _trace_value(value) for key, value in output.items()}
    return {"value": _trace_value(output)}
