"""Certified count-only refinement of the finite-call completion game."""

from dataclasses import dataclass

from ..domain import Constant, PredicateKind
from ..logic.compiler import fingerprint
from ..logic.counting import recognize


@dataclass(frozen=True)
class CountPlan:
    # Operation, minimum at closure, maximum at every prefix.
    bounds: tuple[tuple[Constant, int, int], ...]
    formulas: tuple[str, ...]
    certificate: str = "task_start_count_completion_v1"

    @classmethod
    def compile(cls, program):
        if not program.rules or program.controls:
            return None
        if any(
            program.signature.get(name).kind is not PredicateKind.EVENT
            for name in ("Start", "EndTask")
        ):
            return None
        bounds = {}
        for rule in program.rules:
            recognized = recognize(rule.rule.formula, program.task)
            if recognized is None:
                return None
            operation, kind, count = recognized
            if operation.value not in program._by_name:
                return None
            minimum, maximum = bounds.get(operation, (0, program.call_bound))
            bounds[operation] = (
                max(minimum, count) if kind == "minimum" else minimum,
                min(maximum, count) if kind == "maximum" else maximum,
            )
        return cls(
            tuple(
                (op, low, high)
                for op, (low, high) in sorted(bounds.items(), key=lambda x: str(x[0]))
            ),
            tuple(fingerprint(rule.rule.formula) for rule in program.rules),
        )

    def state(self, program, trace):
        # Reconstruct only small sufficient statistics; never reuse concrete
        # bindings, trace snapshots, diagnostics, or monitor states by this key.
        if trace.signature is not program.signature:
            return None
        counts = dict.fromkeys((op for op, _, _ in self.bounds), 0)
        used = 0
        for event in trace.events:
            for fact in event.facts:
                if fact.predicate != "Start":
                    continue
                call, operation, task = fact.arguments
                if task != program.task:
                    return None
                if operation.value == "finish_task" and call in trace.running_calls:
                    # Finish is atomic in the model. An external partial finish
                    # must retain the general path's invalid-model handling.
                    return None
                if operation.value != "finish_task":
                    if operation.value not in program._by_name:
                        return None
                    used += 1
                if operation in counts:
                    counts[operation] += 1
        if used > program.call_bound:
            return None
        return program.task in trace.closed_tasks, used, tuple(counts.values())

    def safe(self, state):
        closed, _, counts = state
        return all(
            count <= high and (not closed or count >= low)
            for count, (_, low, high) in zip(counts, self.bounds, strict=True)
        )

    def winning(self, program, state):
        closed, used, counts = state
        if not self.safe(state):
            return False
        if closed:
            return True
        # All declared pending operations settle. Results, failures, arguments,
        # and citations are unobserved by this certified fragment. Fresh Value
        # arguments and a finish answer are always available in this model.
        deficits = [
            max(0, low - count) for count, (_, low, _) in zip(counts, self.bounds, strict=True)
        ]
        return all(low <= high for _, low, high in self.bounds) and sum(deficits) <= max(
            0, program.call_bound - used
        )
