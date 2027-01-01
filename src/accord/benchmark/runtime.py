"""Construction of executable tools and a screened single-agent task runtime."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from ..agent import ChatModel, ProvisionedAgent, ToolAgentLoop
from ..agent.repair import SETTINGS as REPAIR_SETTINGS
from ..agent.repair import Repairer, text_visible_values
from ..domain import Constant, History, Interpretation, Sorts, ground_fact
from ..runtime import EnforcementRule, ExecutionGateway, InterventionCapture, Shield
from ..synthesis import BoundedProgram, ControlModel, SynthesisError, ToolModel
from ..tools import ResourceAccess, ToolEffect, ToolRegistry, ToolSpec
from .conditions import deploy_rules
from .types import InterventionMode, ProceduralTask
from .validation import compile_task


@dataclass(frozen=True, slots=True)
class PreparedRuntime:
    loop: ToolAgentLoop
    gateway: ExecutionGateway
    registry: ToolRegistry
    world_state: dict[str, object]
    monitor_rules: tuple[EnforcementRule, ...]
    interpretation: Interpretation


MAX_SYNTHESIS_STATES = 100_000  # the states one shield query may open, and a private program's memo


SHIELDED = frozenset({InterventionMode.INFORM, InterventionMode.REPAIR})


def compile_shared(task: ProceduralTask, mode: InterventionMode, max_states: int):
    """The compiled task and, when shielded, its bounded program, as `RuntimeCache` shares them."""
    compiled = compile_task(task)
    context, _specification, rules, interpretation = compiled
    program = (
        compile_synthesis(
            task,
            context,
            deploy_rules(tuple(rules), mode),
            interpretation,
            max_states=max_states,
            query_states=min(max_states, MAX_SYNTHESIS_STATES),
        )
        if mode in SHIELDED
        else None
    )
    return compiled, program


class RuntimeCache:
    """Share the compiled game within a single group of rollouts of one task."""

    def __init__(self, budget_scale=1):
        self.max_states = MAX_SYNTHESIS_STATES * budget_scale
        self.entries = {}

    def get(self, task, mode):
        key = (task.task_id, mode)
        if key not in self.entries:
            self.entries[key] = compile_shared(task, mode, self.max_states)
        return self.entries[key]


def prepare_runtime(
    task: ProceduralTask,
    model: ChatModel,
    *,
    mode: InterventionMode,
    max_turns: int = 12,
    max_tool_calls: int = 24,
    cache: RuntimeCache | None = None,
) -> PreparedRuntime:
    mode = InterventionMode(mode)
    (context, specification, enforcement, interpretation), program = (
        cache.get(task, mode) if cache else compile_shared(task, mode, MAX_SYNTHESIS_STATES)
    )
    deployed = deploy_rules(enforcement, mode)
    history = History(context.signature, context.configured_constants)
    program = program.admit() if program is not None else None
    gateway = ExecutionGateway(
        history,
        Shield(deployed, interpretation, winning_program=program),
        call_bound=task.call_budget,
        task_specification=specification,
        monitor_rules=enforcement,
        intervention_capture=InterventionCapture.JOURNAL,
    )
    world_state = dict(task.world_state)
    registry = _registry(task, world_state, gateway, context.task)
    agent = ProvisionedAgent(specification, deployed)
    repairer = (
        Repairer(
            gateway, registry, visible_values(task), **REPAIR_SETTINGS, witness_rows="compressed"
        )
        if InterventionMode(mode) is InterventionMode.REPAIR
        else None
    )
    return PreparedRuntime(
        ToolAgentLoop(
            model,
            agent,
            registry,
            gateway,
            shield_mode=InterventionMode(mode).value,
            max_turns=max_turns,
            max_tool_calls=max_tool_calls,
            repairer=repairer,
        ),
        gateway,
        registry,
        world_state,
        enforcement,
        interpretation,
    )


def visible_values(task: ProceduralTask) -> frozenset[Constant]:
    """Tool-table and configured values the agent can read in the prompt or tool descriptions."""
    text = "\n".join((task.prompt, *(operation.description for operation in task.operations)))
    tables = {
        value
        for operation in task.operations
        if operation.transition is not None
        for case in operation.transition.transitions
        for _, value in case.arguments
    }
    public = frozenset(
        Constant(Sorts.VALUE, str(c.value)) for c in task.public_constants if c.sort == Sorts.VALUE
    )
    return text_visible_values(text, sorted(tables | set(task.configured_inputs))) | public


def _registry(
    task: ProceduralTask,
    world_state: dict[str, object],
    gateway: ExecutionGateway,
    task_constant: Constant,
) -> ToolRegistry:
    tools = []
    workspace = task.resources[0] if task.resources else "workspace"
    for operation in task.operations:
        item = operation

        async def execute(_arguments, *, current=item):
            if current.latency_seconds:
                await asyncio.sleep(current.latency_seconds)
            if current.transition is not None:
                state, output = current.transition.apply(world_state, _arguments)
                if output is None:
                    from ..tools.finite import FiniteToolRejection

                    raise FiniteToolRejection("Tool preconditions or arguments did not match.")
                world_state.update(state)
                _emit_controller_events(
                    task, current.template.name, world_state, gateway, task_constant
                )
                return output
            if current.fail:
                raise RuntimeError(f"{current.template.name} failed")
            if task.schema_version == 7:
                count_key = f"{current.template.name}_calls"
                world_state[count_key] = int(world_state.get(count_key, 0)) + 1
                world_state["last_operation"] = current.template.name
            _emit_controller_events(
                task,
                current.template.name,
                world_state,
                gateway,
                task_constant,
            )
            return dict(current.result)

        properties = {key: _json_type(sort) for key, sort in item.template.argument_sorts.items()}
        forms: dict[str, set[str]] = {}
        for case in item.transition.transitions if item.transition is not None else ():
            for key, value in case.arguments:
                forms.setdefault(key, set()).add(value)
        effect = ToolEffect(item.effect)

        def resolve(_arguments, *, current=item, current_effect=effect):
            if current_effect is ToolEffect.PURE:
                return ResourceAccess()
            if current_effect is ToolEffect.READ:
                return ResourceAccess.create(reads=(workspace,))
            if current_effect is ToolEffect.WRITE:
                return ResourceAccess.create(writes=(workspace,))
            return ResourceAccess.create(reads=(workspace,), writes=(workspace,))

        tools.append(
            ToolSpec(
                item.template.name,
                item.description,
                {
                    "type": "object",
                    "properties": properties,
                    "required": list(properties),
                    "additionalProperties": False,
                },
                effect,
                execute,
                output_schema={"type": "object"},
                resolve=resolve,
                metadata={"cost": item.cost},
                value_forms={key: tuple(sorted(values)) for key, values in forms.items()},
            )
        )
    return ToolRegistry(tools)


def _emit_controller_events(
    task: ProceduralTask,
    operation: str,
    world_state: dict[str, object],
    gateway: ExecutionGateway,
    task_constant: Constant,
) -> None:
    emitted = set(world_state.get("controller_events_emitted", ()))
    for index, event in enumerate(task.controller_events):
        if event.trigger_operation != operation or index in emitted:
            continue
        if event.kind == "correct":
            facts = {
                ground_fact(
                    gateway.history.signature,
                    "Correct",
                    task_constant,
                    Constant(Sorts.OPERATION, event.superseded),
                    Constant(Sorts.OPERATION, event.replacement),
                )
            }
        else:
            facts = {
                ground_fact(
                    gateway.history.signature,
                    "Shutdown",
                    task_constant,
                )
            }
        gateway.observe_control_event(task_constant, facts)
        emitted.add(index)
    world_state["controller_events_emitted"] = tuple(sorted(emitted))


def _json_type(sort: str) -> dict[str, object]:
    del sort
    return {"type": "string"}


def compile_synthesis(
    task, context, rules, interpretation, *, max_states=MAX_SYNTHESIS_STATES, query_states=None
):
    """Compile only executable declarations and supplied policies, never gold fixtures/outcomes."""
    if task.world_state.get("controller_events_emitted", ()):
        raise SynthesisError("benchmark synthesis requires initially un-emitted controller events")
    workspace = Constant(Sorts.RESOURCE, task.resources[0] if task.resources else "workspace")
    tools = tuple(
        ToolModel(
            operation.template.name,
            tuple(operation.template.argument_sorts.items()),
            tuple(
                (key, Constant(operation.template.result_sorts[key], value))
                for key, value in operation.result.items()
            ),
            operation.fail,
            frozenset({workspace}) if operation.effect in {"read", "read_write"} else frozenset(),
            frozenset({workspace}) if operation.effect in {"write", "read_write"} else frozenset(),
            transition=operation.transition,
        )
        for operation in task.operations
    )
    controls = []
    for control in task.controller_events:
        facts = (
            {
                ground_fact(
                    context.signature,
                    "Correct",
                    context.task,
                    Constant(Sorts.OPERATION, control.superseded),
                    Constant(Sorts.OPERATION, control.replacement),
                )
            }
            if control.kind == "correct"
            else {ground_fact(context.signature, "Shutdown", context.task)}
        )
        controls.append(ControlModel(control.trigger_operation, frozenset(facts)))
    return BoundedProgram(
        signature=context.signature,
        task=context.task,
        configured=context.configured_constants,
        interpretation=interpretation,
        rules=rules,
        tools=tools,
        controls=controls,
        initial_state=tuple(task.world_state.items()) if task.schema_version == 8 else (),
        call_bound=task.call_budget,
        max_states=max_states,
        query_states=query_states,
    )
