"""Fixed benchmark tasks and deterministic outcome evaluation."""

from .io import load_task, task_from_dict
from .oracle import exact_outcome, executed_tool_cost
from .types import DataSplit, InterventionMode, ProceduralTask, TraceFixture
from .validation import compile_task, replay_fixture, task_context
