"""Stateful workflow tasks, operations and labelled histories."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType

from ..domain import Constant
from ..policy_io import OperationTemplate, PolicyCandidate, TraceStep
from ..tools.finite import FiniteTool


class DataSplit(str, Enum):
    TRAINING = "training"
    VALIDATION = "validation"
    TEST = "test"


class TaskVariant(str, Enum):
    GOLD = "gold"


class InterventionMode(str, Enum):
    NO_SHIELD = "no_shield"
    INFORM = "inform"
    REPAIR = "repair"


@dataclass(frozen=True, slots=True)
class ProceduralOperation:
    template: OperationTemplate
    description: str
    result: Mapping[str, str] = field(default_factory=dict)
    cost: float = 1.0
    latency_seconds: float = 0.0
    fail: bool = False
    effect: str = "pure"
    transition: FiniteTool | None = None

    def __post_init__(self) -> None:
        if not self.description.strip():
            raise ValueError("procedural operations require a description")
        object.__setattr__(self, "result", MappingProxyType(dict(self.result)))
        if self.effect not in {"pure", "read", "write", "read_write"}:
            raise ValueError("benchmark operation has an invalid effect")
        if self.transition is not None:
            if self.result or self.fail:
                raise ValueError("finite tools cannot also declare static outcomes")
            for case in self.transition.transitions:
                if case.requires and self.effect not in {"read", "read_write"}:
                    raise ValueError("state guards require a read effect")
                if case.assigns and self.effect not in {"write", "read_write"}:
                    raise ValueError("state assignments require a write effect")
                if set(dict(case.arguments)) != set(self.template.argument_sorts):
                    raise ValueError("transition arguments must match the tool schema")
                if set(dict(case.result)) != set(self.template.result_sorts):
                    raise ValueError("transition results must match the tool schema")
            if any(
                sort != "Value"
                for sort in (
                    *self.template.argument_sorts.values(),
                    *self.template.result_sorts.values(),
                )
            ):
                raise ValueError("finite tools currently require Value fields")


@dataclass(frozen=True, slots=True)
class ControllerEvent:
    kind: str
    trigger_operation: str
    superseded: str = ""
    replacement: str = ""

    def __post_init__(self) -> None:
        if self.kind not in {"correct", "shutdown"}:
            raise ValueError("controller event kind must be correct or shutdown")
        if not self.trigger_operation:
            raise ValueError("controller events require a trigger operation")
        if self.kind == "correct" and (not self.superseded or not self.replacement):
            raise ValueError("correction events require superseded and replacement operations")
        if self.kind == "shutdown" and (self.superseded or self.replacement):
            raise ValueError("shutdown events cannot name replacement operations")


@dataclass(frozen=True, slots=True)
class TraceFixture:
    fixture_id: str
    steps: tuple[TraceStep, ...]
    violates: tuple[str, ...] = ()
    expected_outcome: bool = True


@dataclass(frozen=True, slots=True)
class RepairProfile:
    """Call normalization and unordered selectors for certified completion swaps."""

    backend: str = "finite_product"
    identifier_sorts: tuple[str, ...] = ("Call",)
    independence: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.backend != "finite_product":
            raise ValueError("unsupported repair backend")
        object.__setattr__(self, "identifier_sorts", tuple(self.identifier_sorts))
        object.__setattr__(self, "independence", tuple(self.independence))


@dataclass(frozen=True, slots=True)
class GoldBundle:
    candidate: PolicyCandidate
    rule_metadata: Mapping[str, Mapping[str, object]]
    admissible_traces: tuple[TraceFixture, ...]
    violating_traces: tuple[TraceFixture, ...]
    repair_profile: RepairProfile = RepairProfile()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "rule_metadata",
            MappingProxyType(
                {key: MappingProxyType(dict(value)) for key, value in self.rule_metadata.items()}
            ),
        )


@dataclass(frozen=True, slots=True)
class ProceduralTask:
    task_id: str
    family: str
    surface: str
    scenario: str
    coverage_tags: tuple[str, ...]
    split: DataSplit
    variant: TaskVariant
    prompt: str
    operations: tuple[ProceduralOperation, ...]
    resources: tuple[str, ...]
    authorized_operations: tuple[str, ...]
    configured_inputs: tuple[str, ...]
    controller_events: tuple[ControllerEvent, ...]
    world_state: Mapping[str, object]
    tool_budget: float
    call_budget: int
    token_budget: int
    time_budget_seconds: float
    expected_answer: str
    gold: GoldBundle
    public_constants: tuple[Constant, ...] = ()
    schema_version: int = 7
    state_goal: Mapping[str, str] = field(default_factory=dict)
    answer_source: str = "observed"

    def __post_init__(self) -> None:
        if self.answer_source not in {"observed", "generated"}:
            raise ValueError("answer source must be observed or generated")
        if self.schema_version not in {7, 8}:
            raise ValueError("only procedural task schemas v7/v8 are supported")
        if self.schema_version == 7 and (
            self.state_goal or any(op.transition for op in self.operations)
        ):
            raise ValueError("stateful tasks require schema v8")
        if self.schema_version == 8:
            if "controller_events_emitted" in self.world_state:
                raise ValueError("controller event bookkeeping is not a world-state field")
            if not self.state_goal or not set(self.state_goal) <= set(self.world_state):
                raise ValueError(
                    "stateful tasks require a nonempty goal over declared state fields"
                )
            if any(
                not isinstance(v, str)
                for v in (*self.world_state.values(), *self.state_goal.values())
            ):
                raise ValueError("finite world state and goals require string values")
        object.__setattr__(self, "split", DataSplit(self.split))
        object.__setattr__(self, "variant", TaskVariant(self.variant))
        object.__setattr__(self, "coverage_tags", tuple(self.coverage_tags))
        object.__setattr__(self, "world_state", MappingProxyType(dict(self.world_state)))
        object.__setattr__(self, "state_goal", MappingProxyType(dict(self.state_goal)))
