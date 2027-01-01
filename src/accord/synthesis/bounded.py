"""Automatic finite-call synthesis from formulas and declarative tool semantics.

The relational state is a bounded event table. Identity renaming fixes every
constant consulted by the model. The finite game is evaluated on demand by
exact backward induction: every recursive edge consumes a bounded lifecycle
event, and closed states have safe absorbing loops. A returned Boolean is an
exact winning-region membership answer, not a bounded lookahead heuristic.
"""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from time import perf_counter

from ..domain import (
    GroundFact,
    Trace,
)
from ..logic import Always, Verdict, is_past_formula
from .game import SynthesisError
from .transitions import TransitionSystem


class BoundedProgram(TransitionSystem):
    """Safety-game specialization of the shared finite-call environment."""

    def __init__(self, *, strategy="auto", **kwargs):
        from .counting import CountPlan
        from .reachability import ReturnReachability

        if strategy not in {"auto", "general"}:
            raise ValueError("synthesis strategy must be auto or general")
        started = perf_counter()
        super().__init__(**kwargs)
        self.count_plan = CountPlan.compile(self) if strategy == "auto" else None
        self.return_reachability = ReturnReachability(self) if strategy == "auto" else None
        self._membership_depth = 0
        self.deepest_search = 0  # most states open at once in one query (diagnostic)
        self._membership_seconds = 0.0
        self._admission_seconds = 0.0
        self._compile_seconds = perf_counter() - started
        # Boolean sufficient-state reuse is local to this runtime. Never share
        # mutable monitor state or experiment warmup through this cache.
        self.digest = hashlib.sha256(
            (
                self.digest
                + ":return_stage_order_v5:return_trigger_landmarks_v1:pending_stage_settlements_v5:static_mentions_v1:"
                + strategy
                + ":count_completion_v1:required_calls_v3:"
                + str(self.count_plan is not None)
                + (":stale_repeats_last_v1" if self.stale_repeats_last else "")
            ).encode()
        ).hexdigest()

    def _certify_rules(self):
        from ..runtime.monitor import CheckerKind

        task = self.task
        self.projections = []
        for rule in self.rules:
            if getattr(rule.program, "task", None) != task:
                raise SynthesisError(f"{rule.rule_id}: synthesis requires the certified task")
            if rule.checker.kind is CheckerKind.SAFETY_INVARIANT:
                if not isinstance(rule.rule.formula, Always) or not is_past_formula(
                    rule.rule.formula.operand
                ):
                    raise SynthesisError(f"{rule.rule_id}: expected certified G past invariant")
            elif rule.checker.kind is CheckerKind.SPAWNED_RESPONSE:
                self.projections.append(
                    {
                        "rule_id": rule.rule_id,
                        "kind": "task_closure_safety",
                        "source": str(rule.rule.formula),
                        "contract": "No irreversible response violation; EndTask requires all spawned responses discharged.",
                    }
                )
            elif rule.capabilities.closure_exact:
                self.projections.append(
                    {
                        "rule_id": rule.rule_id,
                        "kind": "bounded_task_completion_v1",
                        "source": str(rule.rule.formula),
                        "contract": "No definitive Bad prefix; every enforced formula is Good at task closure in the declared bounded environment.",
                    }
                )
            else:
                raise SynthesisError(
                    f"{rule.rule_id}: bounded task completion requires closure-exact settlement"
                )

    def _safe(self, trace):
        if self.count_plan is not None:
            state = self.count_plan.state(self, trace)
            if state is not None:
                return self.count_plan.safe(state)
        key = self.key(trace)
        if key not in self._safe_cache:
            if not trace.events:
                safe = True
            else:
                safe = self._safe(trace.prefix()) and self._monitors_safe(trace)
            self._safe_cache[key] = safe
        return self._safe_cache[key]

    @property
    def visited_states(self) -> int:
        """States the search has visited, against `max_states`."""
        return len(self._visited)

    @property
    def solved_states(self) -> int:
        """States the search has solved (its memo)."""
        return len(self._winning)

    def winning(self, trace: Trace) -> bool:
        outer = self._membership_depth == 0
        started = perf_counter() if outer else 0.0
        self._membership_depth += 1
        try:
            if outer:
                self._open_budget()
            return self._winning_impl(trace)
        finally:
            self._membership_depth -= 1
            if outer:
                self._membership_seconds += perf_counter() - started

    def _open_budget(self) -> None:
        """Set where this outer query's search gives up."""
        window = self.state_window
        if window is not None and window[0] == self._window:
            return  # Repair's budget goes on
        self._window = None if window is None else window[0]
        if len(self._visited) >= self.max_states:
            self.clear_memo()
        room = self.max_states if self.query_states is None else self.query_states
        if window is not None:
            room = int(window[1] * min(room, self.max_states - len(self._visited)))
        self._state_limit = len(self._visited) + room

    def clear_memo(self) -> None:
        """Drop the decided states, the visited set, safety results and monitor states: caches only."""
        self._winning, self._visited, self._safe_cache = {}, set(), {}
        if hasattr(self, "_monitor_states"):
            self._monitor_states = {}
        self.memo_clears += 1

    @contextmanager
    def held_budget(self, share: float):
        """One state budget, `share` of what a query may open, for every query inside (Repair's search)."""
        self._windows += 1
        self.state_window = (self._windows, share)
        try:
            yield
        finally:
            self.state_window = None

    def _winning_impl(self, trace: Trace) -> bool:
        """Depth-first membership with an explicit stack of open states.

        `_evaluate` yields each child state and receives its membership, so a
        search may descend to the call bound without Python recursion. The work
        and its order are those of the recursive definition: the same cache and
        visited-set updates, lazily advanced successor generators, short-circuit
        `all` and `any`, and reduction counters. An open state keeps its
        `_state_memo` entry until it is decided, because its children derive
        their keys from it.
        """
        stack = []  # (evaluation, trace, key) of each open state, innermost last
        try:
            value = self._open(trace, stack)
            while stack:
                self.deepest_search = max(self.deepest_search, len(stack))
                evaluation, opened, key = stack[-1]
                try:
                    child = evaluation.send(value)
                except StopIteration as decided:
                    stack.pop()
                    del self._state_memo[id(opened)]
                    value = self._winning[key] = decided.value
                    continue
                value = self._open(child, stack)
            return value
        except BaseException:
            for _, opened, _ in stack:  # as the recursive frames' finally blocks did
                del self._state_memo[id(opened)]
            raise

    def _open(self, trace: Trace, stack) -> bool | None:
        """A state's membership from the caches, or None after opening it for evaluation."""
        if self.count_plan is not None:
            state = self.count_plan.state(self, trace)
            if state is not None:
                key = ("count_completion_v1", state)
                if key not in self._winning:
                    if len(self._visited) >= self._state_limit:
                        raise SynthesisError(
                            "bounded synthesis state limit exceeded; membership remains unknown"
                        )
                    self._visited.add(key)
                    self._winning[key] = self.count_plan.winning(self, state)
                return self._winning[key]
        key_state = self._key_state(trace)
        key = key_state[0]
        if key in self._winning:
            return self._winning[key]
        if key not in self._visited:
            if len(self._visited) >= self._state_limit:
                raise SynthesisError(
                    "bounded synthesis state limit exceeded; membership remains unknown"
                )
            self._visited.add(key)
        self._state_memo[id(trace)] = {"key_state": key_state}
        stack.append((self._evaluate(trace), trace, key))
        return None

    def _evaluate(self, trace: Trace):
        """A state's membership, as a generator that yields each child state and receives its membership."""
        if not self._safe(trace):
            return False
        if self.task in trace.closed_tasks:
            return all(v.verdict is Verdict.TRUE for v in self.monitor_verdicts(trace))
        if self.return_reachability is not None and self.return_reachability.impossible(
            self, trace
        ):
            return False
        if not trace.events:
            return (yield self.append(trace, {GroundFact("BeginTask", (self.task,))}))
        # The scheduler may deliver any enabled environment observation
        # before the next proposal. When pending work exists, waiting is a
        # controllable option. Every edge strictly extends the bounded table.
        successors = self.environment_successors(trace)
        reduction = self._settlement_reduction_kind(trace)
        if reduction is not None:
            # Pending effects commute, so every order reaches one world.
            # Admitted rules either ignore settlements, accumulate unordered
            # evidence for later Starts, or discharge one response stage
            # whose obligations were already active. Every order therefore
            # reaches an equivalent completion state before the next agent
            # choice, without an intermediate violation.
            self._settlement_reductions += 1
            if reduction == "pending_stage":
                self._pending_stage_reductions += 1
            result = yield next(successors)
        else:
            result = True
            for after in successors:  # all(), short-circuiting
                if not (yield after):
                    result = False
                    break
        if result and not trace.running_calls:
            result = False
            for after in self.agent_successors(trace):  # any(), short-circuiting
                if (yield after):
                    result = True
                    break
        return result

    def admit(self):
        started = perf_counter()
        before = self._membership_seconds
        try:
            initial = Trace(self.signature, configured_constants=self.configured)
            self.initial_winning = self.winning(initial)
            if not self.initial_winning:
                raise SynthesisError("initial state is outside the joint safety winning region")
            self.initial_winning = True
            return self
        finally:
            self._admission_seconds += perf_counter() - started
            self._membership_seconds = before

    @property
    def metadata(self):
        return {
            "profile": "bounded_event_table_v1",
            "initial_winning": self.initial_winning,
            "quotient_materialized": False,
            "solver": "certified_start_counts" if self.count_plan else "exact_backward_membership",
            "settlement_order_reductions": self._settlement_reductions,
            "pending_stage_settlement_reductions": self._pending_stage_reductions,
            "count_certificate": (
                {"kind": self.count_plan.certificate, "formulas": self.count_plan.formulas}
                if self.count_plan
                else None
            ),
            "necessary_return_pruning": (
                {
                    "kind": "relaxed_world_return_landmarks_v1",
                    "requirements": len(self.return_reachability.requirements),
                    "rejections": self.return_reachability.rejections,
                    "capacity_rejections": self.return_reachability.capacity_rejections,
                    "call_budget_rejections": self.return_reachability.call_budget_rejections,
                    "since_rules": len(self.return_reachability.since_rules),
                    "witness_budget_rejections": self.return_reachability.witness_budget_rejections,
                    "policy_rejections": self.return_reachability.policy_rejections,
                }
                if self.return_reachability is not None
                else None
            ),
            "timings": {
                "compile_seconds": self._compile_seconds,
                "admission_seconds": self._admission_seconds,
                "online_membership_seconds": self._membership_seconds,
                "cache_scope": "runtime_instance",
            },
            "model_digest": self.digest,
            "ordinary_call_bound": self.call_bound,
            "object_bound": self.bound,
            "solved_state_count": self.solved_states,
            "enforced_projections": list(self.projections),
        }
