"""Typed terms, observable events, histories, and single-agent call proposals."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from itertools import count
from threading import RLock
from types import MappingProxyType
from typing import Any
from weakref import WeakSet

from immutables import Map

from ..persistent import Journal, WorkingSet


class Sorts:
    """The paper's object signature and bundled example refinements."""

    TASK = "Task"
    CALL = "Call"
    OPERATION = "Operation"
    KEY = "Key"
    VALUE = "Value"
    RESOURCE = "Resource"
    ARTIFACT = "Artifact"

    CORE = (TASK, CALL, OPERATION, KEY, VALUE)
    REFINEMENTS = (RESOURCE, ARTIFACT)


def _hash_slot(cls):
    """Keep a frozen dataclass's generated hash in a `_hash` slot that `fields()` does not list."""
    del cls.__dataclass_fields__["_hash"]
    return cls


@_hash_slot
@dataclass(frozen=True, slots=True)
class Constant:
    sort: str
    value: Hashable
    _hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.sort:
            raise ValueError("constant sort must be non-empty")
        try:
            object.__setattr__(self, "_hash", hash((self.sort, self.value)))
        except TypeError as exc:
            raise TypeError("constant values must be hashable") from exc

    def __hash__(self) -> int:
        return self._hash

    def __reduce__(self):
        return Constant, (self.sort, self.value)

    def __str__(self) -> str:
        return f"{self.value!r}:{self.sort}"


_variable_ids = count()


@dataclass(frozen=True, slots=True)
class Variable:
    name: str
    sort: str
    uid: int = field(default_factory=lambda: next(_variable_ids), repr=False)

    def __post_init__(self) -> None:
        if not self.name or not self.sort:
            raise ValueError("variable name and sort must be non-empty")

    def __str__(self) -> str:
        return self.name


Term = Constant | Variable


class PredicateKind(str, Enum):
    EVENT = "event"
    RIGID = "rigid"


@dataclass(frozen=True, slots=True)
class PredicateSpec:
    name: str
    argument_sorts: tuple[str, ...]
    kind: PredicateKind


class Signature:
    def __init__(self, predicates: Iterable[PredicateSpec] = ()) -> None:
        self._predicates: dict[str, PredicateSpec] = {}
        for predicate in predicates:
            self.register(predicate.name, predicate.argument_sorts, predicate.kind)

    def register(
        self,
        name: str,
        argument_sorts: Sequence[str],
        kind: PredicateKind | str,
    ) -> Signature:
        if not name:
            raise ValueError("predicate name must be non-empty")
        spec = PredicateSpec(name, tuple(argument_sorts), PredicateKind(kind))
        existing = self._predicates.get(name)
        if existing is not None and existing != spec:
            raise ValueError(f"predicate {name!r} is already registered differently")
        self._predicates[name] = spec
        return self

    def get(self, name: str) -> PredicateSpec:
        try:
            return self._predicates[name]
        except KeyError as exc:
            raise KeyError(f"unknown predicate {name!r}") from exc

    def __contains__(self, name: object) -> bool:
        return name in self._predicates

    @property
    def predicates(self) -> Mapping[str, PredicateSpec]:
        return MappingProxyType(self._predicates)

    def validate_terms(self, name: str, terms: Sequence[Term]) -> None:
        spec = self.get(name)
        if len(terms) != len(spec.argument_sorts):
            raise TypeError(
                f"{name} expects {len(spec.argument_sorts)} arguments, got {len(terms)}"
            )
        for index, (term, expected) in enumerate(zip(terms, spec.argument_sorts, strict=True)):
            if term.sort != expected:
                raise TypeError(f"{name} argument {index} expects sort {expected}, got {term.sort}")

    def clone(self) -> Signature:
        return Signature(self._predicates.values())


@_hash_slot
@dataclass(frozen=True, slots=True)
class GroundFact:
    predicate: str
    arguments: tuple[Constant, ...] = ()
    _hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_hash", hash((self.predicate, self.arguments)))

    def __hash__(self) -> int:
        return self._hash

    def __reduce__(self):
        return GroundFact, (self.predicate, self.arguments)

    def __str__(self) -> str:
        values = ", ".join(repr(argument.value) for argument in self.arguments)
        return f"{self.predicate}({values})"


@dataclass(frozen=True, slots=True)
class Event:
    event_id: str
    facts: frozenset[GroundFact]
    timestamp: float | None = None
    attributes: Mapping[str, Any] = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self) -> None:
        if not self.event_id:
            raise ValueError("event_id must be non-empty")
        object.__setattr__(self, "attributes", MappingProxyType(dict(self.attributes)))


RigidHandler = Callable[[tuple[Constant, ...]], bool]


class Interpretation:
    """Trusted, trace-independent rigid facts and predicate handlers."""

    def __init__(
        self,
        facts: Iterable[GroundFact] = (),
        handlers: Mapping[str, RigidHandler] | None = None,
    ) -> None:
        self._validated_signatures = WeakSet()
        self._facts = frozenset(facts)
        self._handlers = dict(handlers or {})
        self._constants = frozenset(argument for fact in self._facts for argument in fact.arguments)

    @property
    def facts(self) -> frozenset[GroundFact]:
        return self._facts

    @property
    def constants(self) -> frozenset[Constant]:
        return self._constants

    @property
    def has_handlers(self) -> bool:
        return bool(self._handlers)

    def holds(self, fact: GroundFact) -> bool:
        if fact in self._facts:
            return True
        handler = self._handlers.get(fact.predicate)
        return bool(handler(fact.arguments)) if handler is not None else False

    def with_facts(self, *facts: GroundFact) -> Interpretation:
        return Interpretation(self._facts.union(facts), self._handlers)

    def validate(self, signature: Signature) -> None:
        if signature in self._validated_signatures:
            return
        for fact in self._facts:
            if signature.get(fact.predicate).kind is not PredicateKind.RIGID:
                raise TypeError(f"interpretation fact {fact.predicate} is not rigid")
            signature.validate_terms(fact.predicate, fact.arguments)
        for predicate in self._handlers:
            if signature.get(predicate).kind is not PredicateKind.RIGID:
                raise TypeError(f"interpretation handler {predicate} is not rigid")
        self._validated_signatures.add(signature)


def arg_predicate(sort: str) -> str:
    if not sort:
        raise ValueError("payload sort must be non-empty")
    return f"Arg_{sort}"


def result_predicate(sort: str) -> str:
    if not sort:
        raise ValueError("payload sort must be non-empty")
    return f"Result_{sort}"


def _call_task_updates(event: Event) -> tuple[tuple[Constant, Constant], ...]:
    return tuple(
        (fact.arguments[0], fact.arguments[2]) for fact in event.facts if fact.predicate == "Start"
    )


def _subject_calls(event: Event) -> frozenset[Constant]:
    calls: set[Constant] = set()
    for fact in event.facts:
        if fact.predicate == "Start" or (
            fact.predicate in {"Return", "Fail"}
            or fact.predicate.startswith("Arg_")
            or fact.predicate.startswith("Result_")
        ):
            calls.add(fact.arguments[0])
    return frozenset(calls)


@dataclass(frozen=True, slots=True)
class Trace:
    """A finite committed prefix of the paper's infinite execution."""

    signature: Signature
    events: tuple[Event, ...] = ()
    configured_constants: frozenset[Constant] = frozenset()

    _validation: tuple = field(default=(), init=False, repr=False, compare=False)
    # The trace this one was appended to, when it is known. Validation is a left
    # fold, so a prefix cannot be recovered from the final state; keeping the
    # parent makes `prefix()` free instead of revalidating every event.
    _parent: object = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "events", Journal.of(self.events))
        state = (Map(),) * 8
        for event in self.events:
            state = self._validate_event(event, state)
        object.__setattr__(self, "_validation", state)

    def _validate_event(self, event, state):
        (
            event_ids,
            call_tasks,
            started_calls,
            terminated_calls,
            begun_tasks,
            closed_tasks,
            running,
            running_counts,
        ) = state
        event_ids = WorkingSet(event_ids)
        started_calls = WorkingSet(started_calls)
        terminated_calls = WorkingSet(terminated_calls)
        begun_tasks = WorkingSet(begun_tasks)
        closed_tasks = WorkingSet(closed_tasks)
        if event.event_id in event_ids:
            raise ValueError(f"duplicate event id {event.event_id!r}")
        event_ids.add(event.event_id)
        for fact in event.facts:
            self._validate_ground_fact(fact, PredicateKind.EVENT)

        for call, task in _call_task_updates(event):
            if call in started_calls:
                raise ValueError(f"call {call.value!r} may start only once")
            assigned = call_tasks.get(call)
            if assigned is not None and assigned != task:
                raise ValueError(f"call {call.value!r} cannot move between tasks")
            call_tasks = call_tasks.set(call, task)
            started_calls.add(call)
            running = running.set(call, task)
            running_counts = running_counts.set(task, running_counts.get(task, 0) + 1)

        begins = {fact.arguments[0] for fact in event.facts if fact.predicate == "BeginTask"}
        if begins & begun_tasks:
            raise ValueError("a task may have only one BeginTask event")
        begun_tasks.update(begins)
        unbegun = {task for _call, task in _call_task_updates(event) if task not in begun_tasks}
        if unbegun:
            raise ValueError("a call cannot start before its task begins")

        for fact in event.facts:
            if fact.predicate in {"Return", "Fail"}:
                call = fact.arguments[0]
                if call not in started_calls:
                    raise ValueError(f"call {call.value!r} cannot terminate before Start")
                if call in terminated_calls:
                    raise ValueError(f"call {call.value!r} may terminate only once")
                terminated_calls.add(call)
                task = running[call]
                running = running.delete(call)
                running_counts = running_counts.set(task, running_counts[task] - 1)
            elif fact.predicate.startswith("Arg_"):
                call = fact.arguments[0]
                if not any(
                    item.predicate == "Start" and item.arguments[0] == call for item in event.facts
                ):
                    raise ValueError("typed arguments must share their Start event")
            elif fact.predicate.startswith("Result_"):
                call = fact.arguments[0]
                if not any(
                    item.predicate == "Return" and item.arguments[0] == call for item in event.facts
                ):
                    raise ValueError("typed results must share their Return event")

        touched = {
            argument
            for fact in event.facts
            for argument in fact.arguments
            if argument.sort == Sorts.TASK
        }
        touched.update(call_tasks[call] for call in _subject_calls(event) if call in call_tasks)
        if touched & closed_tasks:
            raise ValueError(f"event {event.event_id!r} occurs after task closure")

        ended = {fact.arguments[0] for fact in event.facts if fact.predicate == "EndTask"}
        if ended - begun_tasks:
            raise ValueError("a task cannot end before BeginTask")
        if ended & closed_tasks:
            raise ValueError("a task may have only one EndTask event")
        if any(running_counts.get(task, 0) for task in ended):
            raise ValueError("task cannot end with running calls")
        closed_tasks.update(ended)

        return (
            event_ids.root,
            call_tasks,
            started_calls.root,
            terminated_calls.root,
            begun_tasks.root,
            closed_tasks.root,
            running,
            running_counts,
        )

    def _validate_ground_fact(
        self,
        fact: GroundFact,
        expected_kind: PredicateKind | None = None,
    ) -> None:
        spec = self.signature.get(fact.predicate)
        if expected_kind is not None and spec.kind is not expected_kind:
            raise TypeError(
                f"predicate {fact.predicate} has kind {spec.kind.value}, "
                f"expected {expected_kind.value}"
            )
        self.signature.validate_terms(fact.predicate, fact.arguments)

    def __len__(self) -> int:
        return len(self.events)

    def append(self, event: Event) -> Trace:
        validation = self._validate_event(event, self._validation)
        result = object.__new__(Trace)
        object.__setattr__(result, "signature", self.signature)
        object.__setattr__(result, "events", self.events.append(event))
        object.__setattr__(result, "configured_constants", self.configured_constants)
        object.__setattr__(result, "_validation", validation)
        object.__setattr__(result, "_parent", self)
        return result

    def prefix(self) -> Trace:
        """This trace without its last event.

        A trace built by `append` already knows its parent, so this is free.
        Otherwise it is rebuilt, which revalidates and is what the parent link
        exists to avoid on the search's hot path.
        """
        if not self.events:
            raise IndexError("the empty trace has no prefix")
        parent = self._parent
        if parent is not None:
            return parent
        return Trace(self.signature, self.events[:-1], self.configured_constants)

    def active_domain(
        self,
        sort: str,
        position: int,
        extra_constants: Iterable[Constant] = (),
    ) -> tuple[Constant, ...]:
        self._check_position(position)
        values = {constant for constant in self.configured_constants if constant.sort == sort}
        values.update(constant for constant in extra_constants if constant.sort == sort)
        for event in self.events[: position + 1]:
            for fact in event.facts:
                values.update(argument for argument in fact.arguments if argument.sort == sort)
        return tuple(sorted(values, key=lambda item: (repr(item.value), item.sort)))

    def event(self, position: int) -> Event:
        self._check_position(position)
        return self.events[position]

    def _check_position(self, position: int) -> None:
        if position < 0 or position >= len(self.events):
            raise IndexError(f"position {position} outside trace of length {len(self.events)}")

    @property
    def closed_tasks(self) -> frozenset[Constant]:
        return frozenset(self._validation[5])

    @property
    def running_calls(self) -> frozenset[Constant]:
        return frozenset(self._validation[6])


class History:
    """Thread-safe append-only owner of one canonical history."""

    def __init__(self, signature: Signature, configured_constants: Iterable[Constant] = ()) -> None:
        self._signature = signature
        self._configured_constants = frozenset(configured_constants)
        self._trace = Trace(signature, configured_constants=self._configured_constants)
        self._lock = RLock()

    @property
    def signature(self) -> Signature:
        return self._signature

    def append(self, event: Event) -> int:
        with self._lock:
            self._trace = self._trace.append(event)
            return len(self._trace) - 1

    def append_batch(self, events: Iterable[Event]) -> tuple[int, ...]:
        """Publish only after every event in the batch passes validation."""
        with self._lock:
            candidate = self._trace
            first = len(candidate)
            for event in events:
                candidate = candidate.append(event)
            self._trace = candidate
            return tuple(range(first, len(candidate)))

    def snapshot(self) -> Trace:
        with self._lock:
            return self._trace

    def __len__(self) -> int:
        with self._lock:
            return len(self._trace)


READS_KEY = Constant(Sorts.KEY, "reads")
WRITES_KEY = Constant(Sorts.KEY, "writes")


@dataclass(frozen=True, slots=True)
class CallProposal:
    """External metadata describing one proposed operation start."""

    call: Constant
    operation: Constant
    task: Constant
    arguments: tuple[tuple[Constant, Constant], ...] = ()
    reads: frozenset[Constant] = frozenset()
    writes: frozenset[Constant] = frozenset()

    def __post_init__(self) -> None:
        for value, sort in (
            (self.call, Sorts.CALL),
            (self.operation, Sorts.OPERATION),
            (self.task, Sorts.TASK),
        ):
            if value.sort != sort:
                raise TypeError(f"{value} must have sort {sort}")
        if any(key.sort != Sorts.KEY for key, _ in self.arguments):
            raise TypeError("proposal argument keys must have Key sort")
        if any(resource.sort != Sorts.RESOURCE for resource in self.reads | self.writes):
            raise TypeError("reads and writes must contain Resource constants")
        if len(self.arguments) != len(set(self.arguments)):
            raise ValueError("proposal payload facts must be unique")

    @classmethod
    def create(
        cls,
        *,
        call: Constant,
        operation: Constant,
        task: Constant,
        arguments: Mapping[Constant, Constant] | Iterable[tuple[Constant, Constant]] | None = None,
        reads: Iterable[Constant] = (),
        writes: Iterable[Constant] = (),
    ) -> CallProposal:
        raw_items = arguments.items() if isinstance(arguments, Mapping) else (arguments or ())
        items = tuple(
            sorted(
                raw_items,
                key=lambda item: (repr(item[0].value), item[1].sort, repr(item[1].value)),
            )
        )
        return cls(call, operation, task, items, frozenset(reads), frozenset(writes))

    def payload(self) -> tuple[tuple[Constant, Constant], ...]:
        resources = (
            *((READS_KEY, resource) for resource in self.reads),
            *((WRITES_KEY, resource) for resource in self.writes),
        )
        return self.arguments + tuple(resources)

    def payload_facts(self, signature: Signature) -> frozenset[GroundFact]:
        return frozenset(
            ground_fact(signature, arg_predicate(value.sort), self.call, key, value)
            for key, value in self.payload()
        )

    def candidate_facts(self, signature: Signature) -> frozenset[GroundFact]:
        return frozenset(
            {
                ground_fact(signature, "Start", self.call, self.operation, self.task),
                *self.payload_facts(signature),
            }
        )


def ground_fact(signature: Signature, predicate: str, *arguments: Constant) -> GroundFact:
    fact = GroundFact(predicate, tuple(arguments))
    signature.validate_terms(predicate, fact.arguments)
    return fact


def core_signature(refinement_sorts: Iterable[str] = Sorts.REFINEMENTS) -> Signature:
    """Build the five-sort execution signature plus selected typed refinements."""

    event = PredicateKind.EVENT
    rigid = PredicateKind.RIGID
    specs = [
        PredicateSpec("BeginTask", (Sorts.TASK,), event),
        PredicateSpec("EndTask", (Sorts.TASK,), event),
        PredicateSpec("Start", (Sorts.CALL, Sorts.OPERATION, Sorts.TASK), event),
        PredicateSpec("Return", (Sorts.CALL,), event),
        PredicateSpec("Fail", (Sorts.CALL,), event),
        PredicateSpec(
            "Correct",
            (Sorts.TASK, Sorts.OPERATION, Sorts.OPERATION),
            event,
        ),
        PredicateSpec("Shutdown", (Sorts.TASK,), event),
        PredicateSpec("Authorized", (Sorts.OPERATION, Sorts.TASK), rigid),
        PredicateSpec("ConfiguredInput", (Sorts.VALUE, Sorts.TASK), rigid),
        PredicateSpec("Sensitive", (Sorts.VALUE,), rigid),
    ]
    logical_sorts = tuple(dict.fromkeys((*Sorts.CORE, *refinement_sorts)))
    if any(not sort for sort in logical_sorts):
        raise ValueError("logical sort names must be non-empty")
    for sort in logical_sorts:
        specs.append(PredicateSpec(arg_predicate(sort), (Sorts.CALL, Sorts.KEY, sort), event))
        specs.append(PredicateSpec(result_predicate(sort), (Sorts.CALL, Sorts.KEY, sort), event))
    return Signature(specs)
