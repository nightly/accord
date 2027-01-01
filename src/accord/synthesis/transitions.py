"""Legal starts, interleaved tool outcomes and atomic task closure."""

from __future__ import annotations

from collections import Counter
from itertools import product

from ..domain import (
    CallProposal,
    Constant,
    GroundFact,
    Sorts,
)
from .environment import (
    FiniteCallEnvironment,
    _constant_counts,
    _frozen,
    _mentions,
    finish_agnostic,
)
from .game import ProfileInvariantError


class TransitionSystem(FiniteCallEnvironment):
    def environment_successors(self, trace):
        started = self._starts(trace)
        state = self.world_state(trace)
        emitted = {frozenset(e.facts) for e in trace.events}
        for call in sorted(trace.running_calls, key=lambda c: repr(c.value)):
            op = self._by_name.get(str(started[call].value))
            if op is None:
                raise ProfileInvariantError("unexpected pending operation")
            _after_state, result = self.tool_outcome(op, trace, call, state)
            failed = result is None
            pending_controls = [
                c for c in self.controls if c.trigger == op.name and c.facts not in emitted
            ]
            if pending_controls and not failed:
                # A selected executor emits its controller observations in order.
                yield self.append(trace, pending_controls[0].facts)
            else:
                facts = {GroundFact("Fail" if failed else "Return", (call,))}
                if not failed:
                    facts.update(
                        GroundFact(f"Result_{v.sort}", (call, Constant(Sorts.KEY, k), v))
                        for k, v in result
                    )
                yield self.append(trace, facts)

    def _settlement_reduction_kind(self, trace):
        """Return "pure", "pending_stage", or None for this pending batch."""
        if not self._settlement_order_invariant or len(trace.running_calls) < 2:
            return None
        starts = self._starts(trace)
        pending = {}
        for call in trace.running_calls:
            tool = self._by_name.get(str(starts[call].value))
            if tool is None or any(c.trigger == tool.name for c in self.controls):
                return None
            if any(value.sort != Sorts.VALUE for _, value in tool.result):
                return None
            pending[call] = tool
        if not self._order_independent_effects(trace, pending):
            return None
        if not self._no_concurrent_resource_conflict(pending):
            return None
        names = {tool.name for tool in pending.values()}
        if any(
            names & interrupting and (evidence is None or names & evidence)
            for interrupting, evidence in self._settlement_sinces
        ):
            # A pending interruption and pending evidence would make a Since order-sensitive.
            return None
        if not names & self._settlement_response_operations:
            return "pure"
        for chain in self._settlement_chains:
            if chain.trigger_operations is None or names & chain.trigger_operations:
                return None
            if len(chain.stage_indices(names)) > 1:
                return None
        return "pending_stage"

    def _can_reduce_settlement_orders(self, trace):
        return self._settlement_reduction_kind(trace) is not None

    def _no_concurrent_resource_conflict(self, pending):
        """True when no pending pair holds footprints a concurrency rule forbids.

        Such a rule is satisfied only while both calls are in flight, which every
        settlement order reaches. When no pending pair holds a conflicting pair of
        footprints on one resource, the guard is false for every pair in every
        order, so the rule cannot distinguish them. A conflicting pair is a real
        violation, and keeping complete exploration lets the shield establish it.
        """
        footprints = {"reads": [], "writes": []}
        for tool in pending.values():
            footprints["reads"].append(tool.reads)
            footprints["writes"].append(tool.writes)
        for left_key, right_key in self._settlement_exclusions:
            left, right = footprints.get(left_key), footprints.get(right_key)
            if left is None or right is None:
                return False
            for index, holder in enumerate(left):
                for other_index, other in enumerate(right):
                    if index != other_index and holder & other:
                        return False
        return True

    def _order_independent_effects(self, trace, pending):
        """True when the pending finite effects pairwise commute.

        A call's matched case is fixed by its complete argument tuple and the
        guards of the cases sharing those arguments. When no pending call writes
        a key another one guards on or assigns, every call keeps its own case,
        result and assignment in every order, and the batch reaches one world.
        """
        footprints = []
        for call, tool in pending.items():
            if tool.transition is None:
                continue
            arguments = tuple(
                sorted(
                    (fact.arguments[1].value, fact.arguments[2].value)
                    for event in trace.events
                    for fact in event.facts
                    if fact.predicate == "Arg_Value" and fact.arguments[0] == call
                )
            )
            cases = [c for c in tool.transition.transitions if c.arguments == arguments]
            footprints.append(
                (
                    frozenset(k for case in cases for k, _ in case.requires),
                    frozenset(k for case in cases for k, _ in case.assigns),
                )
            )
        for index, (reads, writes) in enumerate(footprints):
            for other_reads, other_writes in footprints[index + 1 :]:
                if writes & other_writes or writes & other_reads or other_writes & reads:
                    return False
        return True

    def tool_outcome(self, tool, trace, call, state):
        if tool.transition is None:
            return dict(state), None if tool.fail else tool.result
        arguments = {
            fact.arguments[1].value: fact.arguments[2].value
            for event in trace.events
            for fact in event.facts
            if fact.predicate == "Arg_Value" and fact.arguments[0] == call
        }
        after, result = tool.transition.apply(state, arguments)
        return after, (
            None
            if result is None
            else tuple((key, Constant(Sorts.VALUE, value)) for key, value in sorted(result.items()))
        )

    def world_state(self, trace):
        """Replay atomic settlements."""
        return dict(self.memoized(trace, "world", lambda: self._world_state(trace)))

    def _world_state(self, trace):
        state = dict(self.initial_state)
        if not any(tool.transition is not None for tool in self.tools):
            return state
        events = trace.events
        parent = getattr(trace, "_parent", None)
        inherited = (
            self._state_memo.get(id(parent), {}).get("world") if parent is not None else None
        )
        if inherited is not None:
            state, events = dict(inherited), events[len(parent.events) :]
        started = self._starts(trace)
        for event in events:
            for fact in event.facts:
                if fact.predicate not in {"Return", "Fail"}:
                    continue
                call = fact.arguments[0]
                name = started.get(call)
                if name is None or name.value == "finish_task":
                    continue
                tool = self._by_name.get(name.value)
                if tool is None:
                    raise ProfileInvariantError("settlement uses an undeclared tool")
                after, result = self.tool_outcome(tool, trace, call, state)
                expected = frozenset(
                    GroundFact(f"Result_{v.sort}", (call, Constant(Sorts.KEY, key), v))
                    for key, v in (result or ())
                )
                actual = frozenset(
                    f
                    for f in event.facts
                    if f.predicate.startswith("Result_") and f.arguments[0] == call
                )
                if (result is None) != (fact.predicate == "Fail") or actual != expected:
                    raise ProfileInvariantError("settlement differs from finite tool semantics")
                state = after
        return state

    def finish(self, trace, proposal):
        trace = self.append(trace, proposal.candidate_facts(self.signature))
        answer = dict(proposal.arguments)[Constant(Sorts.KEY, "answer")]
        trace = self.append(
            trace,
            {
                GroundFact("Return", (proposal.call,)),
                GroundFact("Result_Value", (proposal.call, Constant(Sorts.KEY, "answer"), answer)),
            },
        )
        return self.append(trace, {GroundFact("EndTask", (self.task,))})

    def agent_successors(self, trace):
        reachability = getattr(self, "return_reachability", None)
        can_close = reachability is None or reachability.closure_possible(self, trace)
        if not trace.running_calls and can_close:
            if self._finish_agnostic is None:
                self._finish_agnostic = all(finish_agnostic(r.rule.formula) for r in self.rules)
            answers = self._values(trace, Sorts.VALUE)
            if self._finish_agnostic:
                # One existing and the fresh answer represent every finish exactly.
                answers = [*answers[:-1][:1], answers[-1]]
            # Finishing first supplies a short winning proof where one exists.
            for call, answer in product(self._call_choices(trace), answers):
                cites = (
                    [None]
                    if self._finish_agnostic
                    else [None, *self._values(trace, Sorts.CALL), call]
                )
                for cite in cites:
                    args = [(Constant(Sorts.KEY, "answer"), answer)]
                    if cite is not None:
                        args.append((Constant(Sorts.KEY, "cite"), cite))
                    p = CallProposal(
                        call,
                        Constant(Sorts.OPERATION, "finish_task"),
                        self.task,
                        tuple(args),
                    )
                    yield self.finish(trace, p)
        if self.starts_used(trace) >= self.call_bound:
            return

        from ..logic.spawned import ObligationStatus
        from ..runtime.monitor import CheckerKind, _replay_backend

        obligations = []
        for rule, state in zip(self.rules, self.monitor_states(trace), strict=True):
            if rule.checker.kind is CheckerKind.COMPILED:
                from ..logic.syntax import substitute

                # Generic continuations also carry pending work (e.g. a bound
                # witness). Previously only relational responses guided search.
                obligations.append(state.plan.pool.nodes[state.control])
                obligations.extend(
                    substitute(
                        state.plan.pool.nodes[r.control],
                        dict(
                            zip(state.plan.generators[r.generator].variables, binding, strict=True)
                        ),
                    )
                    for r in state.relations
                    for binding, _ in r.rows
                )
            elif rule.checker.kind is CheckerKind.SPAWNED_RESPONSE:
                preview = _replay_backend(rule.checker, rule.program, trace, self.interpretation)
                obligations.extend(
                    child.continuation
                    for child in preview.after.obligations
                    if child.status is ObligationStatus.ACTIVE
                )
        # Grounded outstanding responses guide search before static mentions.
        # This changes order only: every equality class is still represented.
        # The rule-formula component depends only on the rules and the tool
        # name, so it is computed once rather than on every agent choice.
        if self._static_mentions is None:
            self._static_mentions = {
                tool.name: sum(
                    _mentions(r.rule.formula, Constant(Sorts.OPERATION, tool.name))
                    for r in self.rules
                )
                for tool in self.tools
            }
        started_counts = Counter(op.value for op in self._starts(trace).values())
        mentions = _constant_counts(obligations)
        ordered = sorted(
            self.tools,
            key=lambda tool: (
                -mentions[Constant(Sorts.OPERATION, tool.name)],
                started_counts[tool.name],
                -self._static_mentions[tool.name],
            ),
        )
        world = self.world_state(trace)
        seen_worlds = self._seen_worlds(trace) if self.novel_worlds_first else ()
        # Rank all successful finite cases before any tool's full Cartesian
        # alphabet. Otherwise one tool's failed calls can bury useful actions
        # of a different tool. Repetition is deprioritized, never removed.
        prior_arguments = {}
        for event in trace.events:
            for fact in event.facts:
                if fact.predicate == "Arg_Value":
                    call, key, value = fact.arguments
                    prior_arguments.setdefault(call, {})[key.value] = value.value
        used = {}
        for call, operation in self._starts(trace).items():
            identity = (operation.value, tuple(sorted(prior_arguments.get(call, {}).items())))
            used[identity] = used.get(identity, 0) + 1
        start_worlds = self._start_worlds(trace) if self.stale_repeats_last else {}
        preferred = []
        from .reachability import matches, pending_formulas, return_priorities, start_priorities

        formulas = pending_formulas(self, trace)
        pending = [pair for formula in formulas for pair in return_priorities(formula, self.task)]
        if reachability is not None and reachability.since_rules:
            from .obligations import ordering_hints

            # Calls every compliant completion still needs (the right fix, a
            # fresh canary): order only, so decisions are unchanged. The monitor's
            # own pending returns are already ranked above, nearest stage first.
            _, required, seeds = reachability.required(self, trace)
            pending.extend(ordering_hints({c: a for c, a in required.items() if c not in seeds}))
        pending_starts = [
            hint for formula in formulas for hint in start_priorities(formula, self.task)
        ]
        if reachability is None:
            missing_closure = []
        elif trace.events:
            missing_closure = list(reachability.unmet(self, trace))
        else:
            missing_closure = list(reachability.requirements)
        for rank, tool in enumerate(ordered):
            if tool.transition is not None:
                enabled_arguments = {
                    case.arguments
                    for case in tool.transition.transitions
                    if all(world.get(key) == value for key, value in case.requires)
                }
                for case in tool.transition.transitions:
                    enabled = all(world.get(key) == value for key, value in case.requires)
                    if not enabled and case.arguments in enabled_arguments:
                        # This action would succeed in a different world case,
                        # not expose the failure needed to permit recovery.
                        continue
                    arguments = dict(case.arguments)
                    values = tuple(Constant(sort, arguments[key]) for key, sort in tool.arguments)
                    depths = [
                        depth
                        for depth, requirement in pending
                        if matches(requirement, tool.name, case.arguments, case.result)
                    ]
                    start_depths = [
                        depth
                        for depth, name, args in pending_starts
                        if name == tool.name and all(pair in case.arguments for pair in args)
                    ]
                    if start_depths:
                        stage = (-1, min(start_depths), int(not enabled))
                    elif depths:
                        stage = (0, min(depths), int(not enabled))
                    elif any(
                        matches(r, tool.name, case.arguments, case.result) for r in missing_closure
                    ):
                        stage = (1, 0, int(not enabled))
                    elif enabled:
                        stage = (2, int(not any(world.get(k) != v for k, v in case.assigns)), 0)
                    else:
                        continue
                    # A required read may need to fail before policy permits
                    # recovery. Try its finite argument cases before irrelevant
                    # successful calls; the full alphabet below is unchanged.
                    revisit = (
                        bool(seen_worlds)
                        and enabled
                        and any(world.get(k) != v for k, v in case.assigns)
                        and (_frozen({**world, **dict(case.assigns)}) in seen_worlds)
                    )
                    stale = (tool.name, case.arguments) in start_worlds and start_worlds[
                        tool.name, case.arguments
                    ] == (_frozen({k: v for k, v in world.items() if k not in self._written(tool)}))
                    priority = (
                        *((int(stale),) if self.stale_repeats_last else ()),
                        *((int(revisit),) if self.novel_worlds_first else ()),
                        stage[0],
                        *(
                            (int((tool.name, case.arguments) in used),)
                            if self.fresh_calls_first
                            else ()
                        ),
                        *stage[1:],
                        used.get((tool.name, case.arguments), 0),
                        rank,
                        -sum(mentions[value] for value in values),
                    )
                    preferred.append((priority, tool, values))
        preferred.sort(key=lambda entry: entry[0])

        def candidates():
            for _priority, tool, values in preferred:
                yield tool, values
            for tool in ordered:
                pools = [
                    sorted(
                        self._values(trace, sort, sum(s == sort for _, s in tool.arguments)),
                        key=lambda value: -mentions[value],
                    )
                    for _, sort in tool.arguments
                ]
                for values in product(*pools):
                    yield tool, values

        seen = set()
        for tool, values in candidates():
            for call in self._call_choices(trace):
                proposal = CallProposal(
                    call,
                    Constant(Sorts.OPERATION, tool.name),
                    self.task,
                    tuple(
                        (Constant(Sorts.KEY, k), v)
                        for (k, _), v in zip(tool.arguments, values, strict=True)
                    ),
                    tool.reads,
                    tool.writes,
                )
                after = self.append(trace, proposal.candidate_facts(self.signature))
                key = self.key(after)
                if key not in seen:
                    seen.add(key)
                    yield after

    def _seen_worlds(self, trace):
        """The world states this trace has passed through, as `_world_state` replays them."""

        def compute():
            seen, state = {_frozen(self.initial_state)}, dict(self.initial_state)
            started = self._starts(trace)
            for event in trace.events:
                for fact in event.facts:
                    if fact.predicate == "Return" and started.get(fact.arguments[0]) is not None:
                        tool = self._by_name.get(started[fact.arguments[0]].value)
                        if tool is not None and tool.transition is not None:
                            state, _ = self.tool_outcome(tool, trace, fact.arguments[0], state)
                            seen.add(_frozen(state))
            return frozenset(seen)

        return self.memoized(trace, "seen_worlds", compute)

    def _start_worlds(self, trace):
        """For each (operation, arguments) this trace has started, the world at its latest start without the keys
        its tool writes, as `_world_state` replays settlements."""

        def compute():
            starts, arguments = self._starts(trace), {}
            for event in trace.events:
                for fact in event.facts:
                    if fact.predicate == "Arg_Value":
                        call, key, value = fact.arguments
                        arguments.setdefault(call, {})[key.value] = value.value
            worlds, state = {}, dict(self.initial_state)
            for event in trace.events:
                for fact in event.facts:
                    if fact.predicate == "Start" and fact.arguments[0] in starts:
                        call = fact.arguments[0]
                        tool = self._by_name.get(starts[call].value)
                        written = self._written(tool) if tool is not None else frozenset()
                        identity = (
                            starts[call].value,
                            tuple(sorted(arguments.get(call, {}).items())),
                        )
                        worlds[identity] = _frozen(
                            {k: v for k, v in state.items() if k not in written}
                        )
                for fact in event.facts:
                    if fact.predicate == "Return" and starts.get(fact.arguments[0]) is not None:
                        tool = self._by_name.get(starts[fact.arguments[0]].value)
                        if tool is not None and tool.transition is not None:
                            state, _ = self.tool_outcome(tool, trace, fact.arguments[0], state)
            return worlds

        return self.memoized(trace, "start_worlds", compute)

    def _written(self, tool):
        """The world keys any of `tool`'s transitions assigns."""
        if tool.name not in self._written_keys:
            cases = tool.transition.transitions if tool.transition is not None else ()
            self._written_keys[tool.name] = frozenset(k for case in cases for k, _ in case.assigns)
        return self._written_keys[tool.name]

    def validate_start(self, trace, proposal):
        if proposal.task != self.task or proposal.operation.value not in self._by_name:
            raise ProfileInvariantError("proposal is outside the declared tool model")
        tool = self._by_name[proposal.operation.value]
        args = {k: v.sort for k, v in proposal.arguments}
        if (
            args != {Constant(Sorts.KEY, key): sort for key, sort in tool.arguments}
            or len(args) != len(proposal.arguments)
            or proposal.reads != tool.reads
            or proposal.writes != tool.writes
        ):
            raise ProfileInvariantError(
                "proposal fields/resources differ from the declared tool model"
            )
        return self.starts_used(trace) < self.call_bound

    def observe(self, trace, event):
        if not any(
            after.events[-1].facts == event.facts for after in self.environment_successors(trace)
        ):
            self.halted = True
            raise ProfileInvariantError(
                "observed outcome is outside the admitted environment model"
            )
