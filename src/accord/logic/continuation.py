"""Compiled continuation plans: shared control, binding relations, and staged memory."""

from dataclasses import dataclass, replace

from immutables import Map

from ..domain import GroundFact, PredicateKind
from ..persistent import Journal
from .compiler import formula_key
from .incremental import TemporalContext
from .plan import CompiledPlan
from .progression import (
    ProgressionConfiguration,
    _derive,
    progression_configuration_verdict,
    progression_step,
)
from .provenance import Origin, OriginChange
from .state import (
    ContinuationState,
    ContinuationTransition,
    Relation,
    _BoundEvaluator,
    _RelationUpdate,
)
from .syntax import (
    BOTTOM,
    TOP,
    And,
    Atom,
    BoundedEventually,
    Eventually,
    Exists,
    ForAll,
    Or,
    children,
    is_past_formula,
    substitute,
)
from .tableau import SolverUnavailable
from .verdict import EvaluationResult, Verdict, VerdictResult


class ContinuationPlan(CompiledPlan):
    def step(self, state, trace, event, interpretation=None, *, evaluator=None):
        if (
            state.plan is not self
            or len(trace) != state.last_position + 2
            or trace.events[-1] != event
            or trace.signature is not self.signature
        ):
            raise ValueError("continuation preview must extend its own certified state once")
        if evaluator is None:
            evaluator = state.context.evaluator(trace, event, interpretation)
        if state.result.decided:
            return ContinuationTransition(
                state, event, replace(state, context=TemporalContext.freeze(evaluator))
            )
        if bool(self.generators):
            return self._step_relational(state, trace, event, evaluator)
        if self.dag_supported:
            return self._step_dag(state, trace, event, evaluator)
        configuration = ProgressionConfiguration(
            self.rule_id,
            self.formula,
            self.pool.nodes[state.control],
            state.last_position,
            state.result.witness,
            state.provenance,
        )
        transition = progression_step(
            self.program,
            configuration,
            trace,
            event,
            interpretation,
            evaluator=evaluator,
            limits=self.solver.limits,
        )
        result = progression_configuration_verdict(transition.after)
        if not result.decided and self.use_solver:
            node = self.pool.intern(transition.after.continuation)
            result = (
                self.automaton.verdicts[node]
                if self.automaton is not None
                else self.solver.settle(transition.after.continuation)
            )
            if self.exact and "unavailable" in result.reason:
                raise SolverUnavailable(result.reason)
        if result.decided and result.witness is None:
            result = replace(
                result,
                witness=EvaluationResult(
                    result.verdict is Verdict.TRUE,
                    len(trace) - 1,
                    event_ids=(event.event_id,),
                    message=result.reason,
                ),
            )
        control = self.pool.intern(
            TOP
            if result.verdict is Verdict.TRUE
            else BOTTOM
            if result.verdict is Verdict.FALSE
            else transition.after.continuation
        )
        after = ContinuationState(
            self,
            control,
            TemporalContext.freeze(evaluator),
            provenance=transition.after.provenance,
            result=result,
        )
        return ContinuationTransition(
            state, event, after, transition.changes, transition.observations
        )

    def _step_dag(self, state, trace, event, evaluator):
        from .closed_tail import closure_origin_changes, evaluate_closed_tail
        from .provenance import DeferredDerivative, DeferredSequence

        position = len(trace) - 1
        interpretation = evaluator.interpretation
        target = (
            self.automaton.step(state.control, evaluator, position)
            if self.automaton is not None
            else self.executor.step(state.control, lambda f: evaluator.check(f, position))
        )
        formula = self.pool.nodes[target]
        context = TemporalContext.freeze(evaluator)
        diagnostic = DeferredDerivative(
            self.pool.nodes[state.control],
            state.provenance,
            trace,
            interpretation,
            state.context,
        )
        closure = self.closure.certified and any(
            f.predicate == "EndTask" and f.arguments == (self.task,) for f in event.facts
        )
        if formula in (TOP, BOTTOM):
            result = VerdictResult(
                Verdict.TRUE if formula == TOP else Verdict.FALSE,
                reason="continuation is " + str(formula == TOP).lower(),
            )
        elif closure and self.quiescent_invariant:
            result = VerdictResult(
                Verdict.TRUE, reason="certified invariant quiescent at task closure"
            )
        elif closure and self.quiescent_dual:
            result = VerdictResult(
                Verdict.FALSE, reason="negated invariant false on the quiescent tail"
            )
        elif closure:
            result = evaluate_closed_tail(
                formula,
                trace,
                interpretation,
                limits=self.solver.limits,
                context=TemporalContext.freeze(evaluator),
            )
        elif self.use_solver:
            result = (
                self.automaton.verdicts[target] if self.automaton else self.solver.settle(formula)
            )
        else:
            result = VerdictResult(Verdict.PENDING, reason="continuation has not settled")
        if self.exact and "unavailable" in result.reason:
            raise SolverUnavailable(result.reason)
        if result.decided:
            result = replace(
                result,
                witness=EvaluationResult(
                    result.verdict is Verdict.TRUE,
                    position,
                    event_ids=(event.event_id,),
                    message=result.reason,
                ),
            )
            target = self.pool.intern(TOP if result.verdict is Verdict.TRUE else BOTTOM)

        def changes():
            derivative = diagnostic.resolve()
            yield from derivative.changes
            if (
                closure
                and formula not in (TOP, BOTTOM)
                and (self.quiescent_invariant or self.quiescent_dual)
            ):
                yield OriginChange(
                    derivative.node.origin,
                    "satisfied" if result.verdict is Verdict.TRUE else "violated",
                    derivative.continuation,
                    TOP if result.verdict is Verdict.TRUE else BOTTOM,
                )
            if (
                closure
                and formula not in (TOP, BOTTOM)
                and not (self.quiescent_invariant or self.quiescent_dual)
            ):
                yield from closure_origin_changes(
                    derivative.node,
                    trace,
                    interpretation,
                    limits=self.solver.limits,
                    context=context,
                )

        after = ContinuationState(self, target, context, provenance=diagnostic, result=result)
        return ContinuationTransition(
            state,
            event,
            after,
            DeferredSequence(changes),
            DeferredSequence(lambda: diagnostic.resolve().observations),
        )

    def _watch_atoms(self, template, control=None):
        key = template if control is None else control
        if key in self._watch_cache:
            return self._watch_cache[key]
        if not isinstance(template, (Eventually, BoundedEventually)):
            return None

        def positive(f):
            if isinstance(f, Atom) and self.signature.get(f.predicate).kind is PredicateKind.EVENT:
                return (f,)
            if isinstance(f, (And, Or)) and f.operands:
                parts = [positive(c) for c in f.operands]
                if all(p is not None for p in parts):
                    return tuple(a for part in parts for a in part)
            return None

        result = positive(template.operand)
        if len(self._watch_cache) >= 8192:
            self._watch_cache.clear()
        self._watch_cache[key] = result
        return result

    def _step_relational(self, state, trace, event, evaluator):
        position = len(trace) - 1
        relations = {(r.generator, r.control): r for r in state.relations}
        changes, observations, visited = [], [], 0
        unchanged_deadlines = []
        outputs = []

        def edit(relation, key, origins=None):
            if isinstance(relation, Relation):
                relation = _RelationUpdate(relation)
            binding, deadline = key
            old = relation.entries.get(key, ())
            atoms = self._watch_atoms(self.pool.nodes[relation.control], relation.control)
            variables = self.generators[relation.generator].variables
            valuation = dict(zip(variables, binding, strict=True))
            watches, due = relation.watches, relation.due
            if bool(old) != bool(origins):
                facts = {
                    GroundFact(atom.predicate, tuple(valuation.get(t, t) for t in atom.terms))
                    for atom in atoms or ()
                }
                for fact in facts:
                    keys = watches.get(fact, Map())
                    keys = keys.set(key, None) if origins else keys.delete(key)
                    if keys:
                        watches[fact] = keys
                    else:
                        del watches[fact]
                if deadline >= 0:
                    keys = due.get(deadline, Map())
                    keys = keys.set(key, None) if origins else keys.delete(key)
                    if keys:
                        due[deadline] = keys
                    else:
                        del due[deadline]
            if origins:
                relation.entries[key] = origins
            else:
                del relation.entries[key]
            relation.origin_count += len(origins or ()) - len(old)
            return relation

        def put(generator, control, key, origins):
            identity = (generator, control)
            relation = relations.get(identity)
            if relation is None:
                relation = Relation(control, generator=generator)
            existing = relation.entries.get(key, ())
            combined = (
                existing + tuple(origins)
                if isinstance(existing, tuple) and len(existing) + len(origins) <= 64
                else Journal.of(existing).extend(origins)
            )
            relations[identity] = edit(relation, key, combined)

        def advance(generator, control, key, origins):
            nonlocal visited
            visited += 1
            binding, deadline = key
            template = self.pool.nodes[control]
            if deadline >= 0:
                template = replace(template, bound=deadline - position)
            valuation = dict(zip(self.generators[generator].variables, binding, strict=True))
            atoms = self._watch_atoms(template, control)
            if (
                atoms is not None
                and (deadline < 0 or deadline > position)
                and not any(
                    GroundFact(a.predicate, tuple(valuation.get(t, t) for t in a.terms))
                    in event.facts
                    for a in atoms
                )
            ):
                outputs.append((generator, control, key, origins))
                if deadline >= 0:
                    changes.extend(
                        OriginChange(
                            o, "updated", template, replace(template, bound=template.bound - 1)
                        )
                        for o in origins
                    )
                return
            if atoms is not None and isinstance(template.operand, Atom):
                # The unmatched/undue case returned above. A matching positive
                # atom settles F immediately, including its deadline event.
                fact = GroundFact(
                    template.operand.predicate,
                    tuple(valuation.get(t, t) for t in template.operand.terms),
                )
                if fact in event.facts:
                    observations.append(evaluator.explain(template.operand, position, valuation))
                    changes.extend(OriginChange(o, "satisfied", template, TOP) for o in origins)
                    return
            derivative = _derive(template, _BoundEvaluator(evaluator, valuation), position)
            observations.extend(derivative.observations)
            target = derivative.continuation
            if target != TOP:
                if deadline >= 0 and isinstance(target, BoundedEventually):
                    outputs.append((generator, control, key, origins))
                else:
                    outputs.append((generator, self.pool.intern(target), (binding, -1), origins))
            if target != template:
                status = (
                    "satisfied" if target == TOP else "violated" if target == BOTTOM else "updated"
                )
                changes.extend(OriginChange(o, status, template, target) for o in origins)

        for relation in state.relations:
            atoms = self._watch_atoms(self.pool.nodes[relation.control], relation.control)
            if atoms is None:
                affected = set(relation.entries)
            else:
                affected = set(relation.due.get(position, ()))
                for fact in event.facts:
                    affected.update(relation.watches.get(fact, ()))
            if relation.due:
                unchanged_deadlines.append((relation, frozenset(affected)))
            for key in sorted(affected, key=repr):
                origins = relation.entries[key]
                identity = (relation.generator, relation.control)
                relations[identity] = edit(relations[identity], key)
                advance(relation.generator, relation.control, key, origins)
        for i, generator in enumerate(self.generators):
            response_control = generator.response_control
            candidates = (
                evaluator.guarded_bindings(generator.quantified, position)
                if generator.quantified is not None
                else ({},)
            )
            for binding in candidates:
                trigger = generator.trigger
                triggered = (
                    GroundFact(trigger.predicate, tuple(binding.get(t, t) for t in trigger.terms))
                    in event.facts
                    if isinstance(trigger, Atom)
                    and self.signature.get(trigger.predicate).kind is PredicateKind.EVENT
                    else evaluator.check(trigger, position, binding)
                )
                if triggered:
                    origin = Origin(
                        generator.source_path + (0,) * (len(generator.variables) + 1) + (1,),
                        position,
                        tuple(binding.items()),
                        event.event_id,
                    )
                    response = generator.response
                    deadline = (
                        position + response.bound
                        if isinstance(response, BoundedEventually)
                        and self._watch_atoms(response) is not None
                        else -1
                    )
                    advance(
                        i,
                        response_control,
                        (tuple(binding[v] for v in generator.variables), deadline),
                        (origin,),
                    )
        for generator, control, key, origins in outputs:
            put(generator, control, key, origins)
        relations = {
            key: r.freeze() if isinstance(r, _RelationUpdate) else r for key, r in relations.items()
        }
        # The generic remainder remains a joint conjunct, never an independent
        # feasibility claim. Generator roots are retained for future births.
        remainder = self.pool.nodes[state.control]
        if state.last_position < 0:
            remainder = self.remainder
        elif self.generators:
            # State control stores only the generic remainder after the first event.
            remainder = self.pool.nodes[state.control]
        derivative = _derive(remainder, evaluator, position, state.provenance)
        observations.extend(derivative.observations)
        changes.extend(derivative.changes)
        after = ContinuationState(
            self,
            self.pool.intern(derivative.continuation),
            TemporalContext.freeze(evaluator),
            tuple(r for _, r in sorted(relations.items()) if r.entries),
            provenance=derivative.node,
        )
        if derivative.continuation == BOTTOM or any(
            self.pool.nodes[r.control] == BOTTOM for r in after.relations
        ):
            result = VerdictResult(
                Verdict.FALSE, reason="mandatory relational response became false"
            )
        elif self.closure.certified and any(
            f.predicate == "EndTask" and f.arguments == (self.task,) for f in event.facts
        ):
            result = self._closed_relations(after, trace, evaluator)
        else:
            complex_rows = any(
                self._watch_atoms(self.pool.nodes[r.control], r.control) is None
                for r in after.relations
            )
            should_solve = self.use_solver and (
                self.exact
                or (
                    (complex_rows or self.remainder != TOP)
                    and sum(len(r.entries) for r in after.relations) <= 16
                )
            )
            result = (
                self.solver.settle(after.denotation())
                if should_solve
                else VerdictResult(Verdict.PENDING, reason="relational continuation remains")
            )
        if result.decided and result.witness is None:
            result = replace(
                result,
                witness=EvaluationResult(
                    result.verdict is Verdict.TRUE,
                    position,
                    event_ids=(event.event_id,),
                    message=result.reason,
                ),
            )
        if self.exact and "unavailable" in result.reason:
            raise SolverUnavailable(result.reason)
        from .provenance import DeferredSequence

        def complete_changes():
            yield from changes
            for relation, affected in unchanged_deadlines:
                original = self.pool.nodes[relation.control]
                for (binding, deadline), origins in relation.entries.items():
                    if deadline >= 0 and (binding, deadline) not in affected:
                        before = replace(original, bound=deadline - position)
                        target = replace(original, bound=deadline - position - 1)
                        yield from (OriginChange(o, "updated", before, target) for o in origins)

        return ContinuationTransition(
            state,
            event,
            replace(after, result=result),
            DeferredSequence(complete_changes) if unchanged_deadlines else tuple(changes),
            tuple(observations),
            visited,
        )

    def _closed_relations(self, state, trace, evaluator):
        from .closed_tail import evaluate_closed_tail

        if self.quiescent_invariant:
            return VerdictResult(
                Verdict.TRUE, reason="certified invariant quiescent at task closure"
            )

        def closed(formula):
            return evaluate_closed_tail(
                formula,
                trace,
                evaluator.interpretation,
                limits=self.solver.limits,
                context=TemporalContext.freeze(evaluator),
            )

        for generator in self.generators:
            result = closed(generator.source)
            if result.verdict is Verdict.FALSE:
                return result
        result = closed(self.pool.nodes[state.control])
        if result.verdict is Verdict.FALSE:
            return result
        for relation in state.relations:
            template = self.pool.nodes[relation.control]
            if self._watch_atoms(template) is not None:
                return VerdictResult(
                    Verdict.FALSE, reason="closed task has outstanding positive responses"
                )
            variables = self.generators[relation.generator].variables
            cache = {}
            for binding, _ in relation.entries:
                ground = substitute(template, dict(zip(variables, binding, strict=True)))
                key = self._tail_state_key(ground, evaluator)
                if key not in cache:
                    cache[key] = closed(ground)
                result = cache[key]
                if result.verdict is Verdict.FALSE:
                    return result
        return VerdictResult(
            Verdict.TRUE, reason="task_closed_tail_v2: relational conjunction holds"
        )

    def _tail_state_key(self, formula, evaluator):
        # Bound identities may share a tail evaluation only when every historical
        # recurrence cell, bounded age, and rigid/equality value agrees. Quantified
        # histories retain their concrete key: a Boolean aggregate is insufficient.
        nodes = []

        def collect(f):
            if isinstance(f, (ForAll, Exists)):
                raise TypeError("quantified tail requires concrete identity")
            if is_past_formula(f):
                nodes.append(f)
            for child in children(f):
                collect(child)

        try:
            collect(formula)
        except TypeError:
            return formula_key(formula)
        values = tuple(evaluator.check(f, len(evaluator.trace) - 1) for f in nodes)
        ages = tuple(evaluator.windows.get(f) for f in nodes)
        return values, ages


@dataclass(frozen=True)
class StandaloneMonitor:
    state: ContinuationState

    def step(self, trace, event, interpretation=None):
        transition = self.state.step(trace, event, interpretation)
        return StandaloneMonitor(transition.after), transition
