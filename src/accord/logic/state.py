"""Compiled continuation plans: shared control, binding relations, and staged memory."""

from dataclasses import dataclass, field, replace

from immutables import Map

from ..persistent import Journal
from .compiler import Certificate, formula_key
from .incremental import TemporalContext
from .progression import (
    canonicalize_progression,
)
from .syntax import (
    BOTTOM,
    TOP,
    And,
    substitute,
)
from .verdict import Verdict, VerdictResult


@dataclass(frozen=True)
class StateSize:
    control_nodes: int
    binding_rows: int
    provenance_origins: int
    past_cells: int
    past_recurrence_cells: int = 0
    past_window_cells: int = 0
    cache_entries: int = 0
    retained_control_nodes: int = 0
    observation_summaries: int = 0


@dataclass(frozen=True)
class GeneratorPlan:
    variables: tuple
    quantified: object
    trigger: object
    response: object
    source: object
    source_path: tuple
    response_control: int
    certificate: Certificate


@dataclass(frozen=True)
class Relation:
    control: int
    entries: object = field(default_factory=Map)
    generator: int = 0
    watches: Map = field(default_factory=Map)
    due: Map = field(default_factory=Map)
    origin_count: int = 0

    def __post_init__(self):
        if not isinstance(self.entries, Map):
            entries = Map(((b, -1), Journal.of(origins)) for b, origins in self.entries)
            object.__setattr__(self, "entries", entries)
            object.__setattr__(self, "origin_count", sum(map(len, entries.values())))

    @property
    def rows(self):
        from .compiler import value_key

        return tuple(
            (b, origins)
            for (b, deadline), origins in sorted(
                self.entries.items(),
                key=lambda item: (
                    tuple((v.sort, value_key(v.value)) for v in item[0][0]),
                    item[0][1],
                ),
            )
        )


class _RelationUpdate:
    """Private transient builder: publish once after processing the event delta."""

    def __init__(self, relation):
        self.control, self.generator = relation.control, relation.generator
        self.entries = relation.entries.mutate()
        self.watches = relation.watches.mutate()
        self.due = relation.due.mutate()
        self.origin_count = relation.origin_count

    def freeze(self):
        return Relation(
            self.control,
            self.entries.finish(),
            self.generator,
            self.watches.finish(),
            self.due.finish(),
            self.origin_count,
        )


@dataclass(frozen=True)
class ContinuationState:
    plan: object = field(compare=False, repr=False)
    control: int
    context: TemporalContext = field(default_factory=TemporalContext)
    relations: tuple[Relation, ...] = ()
    provenance: object = None
    result: VerdictResult = field(default_factory=lambda: VerdictResult(Verdict.PENDING))

    @property
    def index(self):
        return self.context.index

    @property
    def past(self):
        return self.context.past

    @property
    def last_position(self):
        return self.index.position

    @property
    def rule_id(self):
        return self.plan.rule_id

    def step(self, trace, event, interpretation=None, *, evaluator=None):
        return self.plan.step(self, trace, event, interpretation, evaluator=evaluator)

    def verdict(self):
        return self.result

    def denotation(self):
        pool = self.plan.pool
        if self.result.decided:
            return TOP if self.result.verdict is Verdict.TRUE else BOTTOM
        operands = [pool.nodes[self.control]]
        if self.last_position >= 0:
            operands.extend(g.source for g in self.plan.generators)
        for relation in self.relations:
            variables = (
                self.plan.generators[relation.generator].variables if self.plan.generators else ()
            )
            for binding, deadline in relation.entries:
                template = pool.nodes[relation.control]
                if deadline >= 0:
                    template = replace(template, bound=deadline - self.last_position - 1)
                operands.append(substitute(template, dict(zip(variables, binding, strict=True))))
        return canonicalize_progression(And(tuple(operands)))

    def key(self):
        # Monitor identity only: NOT a sufficient environment/game search key.
        return (
            formula_key(self.plan.formula),
            formula_key(self.plan.pool.nodes[self.control]),
            tuple(
                sorted(
                    (
                        (
                            formula_key(
                                self.plan.pool.nodes[r.control],
                                self.plan.generators[r.generator].variables
                                if self.plan.generators
                                else (),
                            ),
                            tuple(
                                sorted(
                                    (
                                        (
                                            tuple((v.sort, repr(v.value)) for v in b),
                                            deadline - self.last_position if deadline >= 0 else -1,
                                        )
                                        for b, deadline in r.entries
                                    )
                                )
                            ),
                        )
                        for r in self.relations
                    ),
                    key=lambda row: row[0],
                )
            ),
            (
                self.index.position,
                self.index.first_seen,
                self.index.occurrences,
                self.index.configuration,
            ),
            frozenset((formula_key(f), v) for f, v in self.past.values.items()),
            frozenset((formula_key(f), v) for f, v in self.past.windows.items()),
            self.result.verdict,
        )

    def size(self):
        seen, pending = set(), [self.control, *(r.control for r in self.relations)]
        pending.extend(self.plan.pool.intern(g.source) for g in self.plan.generators)
        while pending:
            n = pending.pop()
            if n not in seen:
                seen.add(n)
                pending.extend(self.plan.pool.edges[n])
        return StateSize(
            len(seen),
            sum(len(r.entries) for r in self.relations),
            sum(r.origin_count for r in self.relations),
            len(self.past.values) + len(self.past.windows),
            len(self.past.values),
            len(self.past.windows),
            len(self.plan.solver.cache) + len(self.plan.executor.cache),
            len(self.plan.pool.nodes),
            len(self.index.occurrences),
        )


@dataclass(frozen=True)
class ContinuationTransition:
    before: ContinuationState
    event: object
    after: ContinuationState
    changes: tuple = ()
    observations: tuple = ()
    rows_visited: int = 0


class _BoundEvaluator:
    def __init__(self, evaluator, bindings):
        self.evaluator = evaluator
        self.bindings = bindings
        self.trace = evaluator.trace

    def explain(self, formula, position):
        return self.evaluator.explain(formula, position, self.bindings)
