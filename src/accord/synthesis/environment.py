"""Automatic finite-call synthesis from formulas and declarative tool semantics.

The relational state is a bounded event table. Identity renaming fixes every
constant consulted by the model. The finite game is evaluated on demand by
exact backward induction: every recursive edge consumes a bounded lifecycle
event, and closed states have safe absorbing loops. A returned Boolean is an
exact winning-region membership answer, not a bounded lookahead heuristic.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields, is_dataclass

from ..domain import (
    Constant,
    Event,
    GroundFact,
    Interpretation,
    Signature,
    Sorts,
    Trace,
    Variable,
)
from ..logic import Atom, Next, Verdict
from ..logic.syntax import And, Historically, Once, Or, WeakYesterday, Yesterday
from ..tools.finite import FiniteTool
from .game import SynthesisError, constant_key
from .settlements import (
    concurrency_exclusion_keys,
    guarded_settlement_sinces,
    response_settlement_chain,
)


@dataclass(frozen=True)
class ToolModel:
    name: str
    arguments: tuple[tuple[str, str], ...] = ()
    result: tuple[tuple[str, Constant], ...] = ()
    fail: bool = False
    reads: frozenset[Constant] = frozenset()
    writes: frozenset[Constant] = frozenset()
    transition: FiniteTool | None = None

    def __post_init__(self):
        object.__setattr__(self, "arguments", tuple(self.arguments))
        object.__setattr__(self, "result", tuple(self.result))
        object.__setattr__(self, "reads", frozenset(self.reads))
        object.__setattr__(self, "writes", frozenset(self.writes))
        if not isinstance(self.name, str) or not self.name or not isinstance(self.fail, bool):
            raise SynthesisError("tool models require a name and a Boolean failure declaration")
        if any(c.sort != Sorts.RESOURCE for c in self.reads | self.writes):
            raise SynthesisError("resource footprints require Resource constants")


@dataclass(frozen=True)
class ControlModel:
    trigger: str
    facts: frozenset[GroundFact]

    def __post_init__(self):
        object.__setattr__(self, "facts", frozenset(self.facts))


def constants(value) -> frozenset[Constant]:
    if isinstance(value, Constant):
        return frozenset({value})
    if is_dataclass(value):
        return frozenset(c for f in fields(value) for c in constants(getattr(value, f.name)))
    if isinstance(value, (tuple, list, frozenset)):
        return frozenset(c for item in value for c in constants(item))
    return frozenset()


def _mentions(value, constant):
    """How often a constant occurs, ignoring delayed Next stages.

    Used only to order enumeration, so every equality class is still
    represented whatever this returns.
    """
    if isinstance(value, Next):
        return 0
    if isinstance(value, Constant):
        return int(value == constant)
    if is_dataclass(value):
        return sum(_mentions(getattr(value, f.name), constant) for f in fields(value))
    if isinstance(value, tuple):
        return sum(_mentions(item, constant) for item in value)
    return 0


_FINISH_CONSTANTS = frozenset(
    {
        Constant(Sorts.OPERATION, "finish_task"),
        Constant(Sorts.KEY, "answer"),
        Constant(Sorts.KEY, "cite"),
    }
)
_PAST = (Once, Yesterday, WeakYesterday, Historically)


def _walk(value):
    yield value
    if isinstance(value, (Constant, Variable)):
        return
    if is_dataclass(value):
        for f in fields(value):
            yield from _walk(getattr(value, f.name))
    elif isinstance(value, tuple):
        for item in value:
            yield from _walk(item)


def _names_call(formula, call):
    """The formula holds only of a call with a named operation or key."""
    if isinstance(formula, Atom):
        return (
            formula.predicate in ("Start", "Arg_Value", "Result_Value")
            and len(formula.terms) > 1
            and formula.terms[0] == call
            and isinstance(formula.terms[1], Constant)
        )
    if isinstance(formula, _PAST):
        return _names_call(formula.operand, call)
    if isinstance(formula, Or):
        return all(_names_call(o, call) for o in formula.operands)
    if isinstance(formula, And):
        return any(_names_call(o, call) for o in formula.operands)
    return False


def _returns_named(formula):
    if isinstance(formula, Atom):
        return formula.predicate != "Return"
    if isinstance(formula, And):
        for operand in formula.operands:
            if isinstance(operand, Atom) and operand.predicate == "Return":
                if not any(_names_call(o, operand.terms[0]) for o in formula.operands):
                    return False
            elif not _returns_named(operand):
                return False
        return True
    if isinstance(formula, (Constant, Variable)):
        return True
    if is_dataclass(formula):
        return all(_returns_named(getattr(formula, f.name)) for f in fields(formula))
    if isinstance(formula, tuple):
        return all(_returns_named(item) for item in formula)
    return True


def finish_agnostic(formula) -> bool:
    """No finish proposal can satisfy an atom of this formula.

    A finish adds Start/Arg_Value/Return/Result_Value facts for its own call, with
    the finish_task operation and the answer and cite keys. If the formula never
    names those constants, has no Key or Operation variable, and conjoins every
    Return(x) with an atom naming x's operation or key, none of those facts
    satisfies any atom. Finishes then differ only in whether the answer adds a new
    value to the quantifier domain, so one existing and one fresh answer represent
    every (answer, cite) choice exactly.
    """
    for node in _walk(formula):
        if isinstance(node, Constant) and node in _FINISH_CONSTANTS:
            return False
        if isinstance(node, Variable) and node.sort in (Sorts.KEY, Sorts.OPERATION):
            return False
    return _returns_named(formula)


def _constant_counts(values):
    """Occurrences of every constant across ``values``, traversed exactly as
    ``_mentions`` does, so ``counts[c] == sum(_mentions(v, c) for v in values)``."""
    counts = Counter()
    stack = list(values)
    while stack:
        value = stack.pop()
        if isinstance(value, Next):
            continue
        if isinstance(value, Constant):
            counts[value] += 1
        elif is_dataclass(value):
            stack.extend(getattr(value, f.name) for f in fields(value))
        elif isinstance(value, tuple):
            stack.extend(value)
    return counts


def _frozen(state):
    return frozenset(dict(state).items())


def _ignores_settlements(value):
    """Reject formulas that observe settlements or domains enlarged by their results."""
    if isinstance(value, Atom) and (
        value.predicate in {"Return", "Fail"} or value.predicate.startswith("Result_")
    ):
        return False
    if isinstance(value, Variable) and value.sort in {Sorts.VALUE, Sorts.KEY}:
        return False
    if is_dataclass(value):
        return all(_ignores_settlements(getattr(value, f.name)) for f in fields(value))
    if isinstance(value, (tuple, list, frozenset)):
        return all(_ignores_settlements(item) for item in value)
    return True


class FiniteCallEnvironment:
    novel_worlds_first = True
    fresh_calls_first = True
    stale_repeats_last = True

    def __init__(
        self,
        *,
        signature: Signature,
        task: Constant,
        configured: Iterable[Constant],
        interpretation: Interpretation,
        rules: Iterable,
        tools: Iterable[ToolModel],
        controls: Iterable[ControlModel] = (),
        initial_state: Iterable[tuple[str, str]] = (),
        call_bound: int,
        max_states: int = 100_000,
        query_states: int | None = None,
    ):
        from ..runtime.monitor import _all_candidates, admit_rule

        if interpretation.has_handlers:
            raise SynthesisError("synthesis requires finite rigid facts, not Python handlers")
        if not isinstance(call_bound, int) or isinstance(call_bound, bool) or call_bound < 0:
            raise SynthesisError("ordinary-call bound must be a nonnegative integer")
        if max_states < 1 or query_states is not None and query_states < 1:
            raise SynthesisError("state limit must be positive")
        self.signature, self.task = signature, task
        self.configured = frozenset(configured)
        self.interpretation = interpretation
        supplied = tuple(rules)
        if any(r.applies_to is not _all_candidates for r in supplied):
            raise SynthesisError("synthesis does not admit arbitrary candidate filters")
        try:
            self.rules = tuple(
                admit_rule(r.rule, task, signature, response=r.response, preferred=r.checker.kind)
                for r in supplied
            )
        except (TypeError, ValueError) as exc:
            raise SynthesisError(
                f"monitor certification failed during synthesis admission: {exc}"
            ) from exc
        self.tools = tuple(tools)
        self.controls = tuple(controls)
        initial_state = tuple(initial_state)
        if len(dict(initial_state)) != len(initial_state) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in initial_state
        ):
            raise SynthesisError("finite initial state requires unique string fields")
        self.initial_state = tuple(sorted(initial_state))
        self.call_bound, self.max_states = call_bound, max_states
        # Each outer query may open `query_states` new states (`max_states` when None), and the memo is
        # cleared once it holds `max_states`: see `_open_budget`.
        self.query_states = query_states
        self.state_window = None  # (id, share) while Repair holds one budget across its queries
        self._window = None
        self._windows = 0
        self._state_limit = max_states  # the visited-state count at which the search gives up
        self.memo_clears = 0
        if len({t.name for t in self.tools}) != len(self.tools) or any(
            t.name == "finish_task" for t in self.tools
        ):
            raise SynthesisError("ordinary tool names must be unique and exclude finish_task")
        if len({r.rule_id for r in self.rules}) != len(self.rules):
            raise SynthesisError("synthesis rule identifiers must be unique")
        self._certify_rules()
        for tool in self.tools:
            if tool.transition is not None:
                if tool.result or tool.fail:
                    raise SynthesisError("finite transitions cannot also declare static outcomes")
                for case in tool.transition.transitions:
                    if case.requires and not tool.reads or case.assigns and not tool.writes:
                        raise SynthesisError(
                            "finite state access requires declared read/write resources"
                        )
                    if set(dict(case.arguments)) != set(dict(tool.arguments)):
                        raise SynthesisError("transition arguments must match the tool schema")
                    state_keys = set(dict(case.requires)) | set(dict(case.assigns))
                    if not state_keys <= set(dict(initial_state)):
                        raise SynthesisError("transition refers to an undeclared world-state field")
                    for key, _value in case.result:
                        signature.validate_terms(
                            "Result_Value",
                            (
                                Constant(Sorts.CALL, "check"),
                                Constant(Sorts.KEY, key),
                                Constant(Sorts.VALUE, "check"),
                            ),
                        )
            if len(dict(tool.arguments)) != len(tool.arguments) or len(dict(tool.result)) != len(
                tool.result
            ):
                raise SynthesisError("tool fields must be unique")
            for key, sort in tool.arguments:
                if sort != Sorts.VALUE:
                    raise SynthesisError(
                        "bounded tool arguments currently require Value fields; use the register profile for other data sorts"
                    )
                signature.validate_terms(
                    f"Arg_{sort}",
                    (
                        Constant(Sorts.CALL, "check"),
                        Constant(Sorts.KEY, key),
                        Constant(sort, "check"),
                    ),
                )
            for key, c in tool.result:
                signature.validate_terms(
                    f"Result_{c.sort}", (Constant(Sorts.CALL, "check"), Constant(Sorts.KEY, key), c)
                )
        names = {tool.name for tool in self.tools}
        if len({c.facts for c in self.controls}) != len(self.controls):
            raise SynthesisError(
                "controller observations must be distinct for the bounded event-table profile"
            )
        for control in self.controls:
            if control.trigger not in names or not control.facts:
                raise SynthesisError("controller event needs a declared trigger and facts")
            for fact in control.facts:
                if fact.predicate not in {"Correct", "Shutdown"} or fact.arguments[0] != task:
                    raise SynthesisError(
                        "only task-local correction/shutdown observations are supported"
                    )
                signature.validate_terms(fact.predicate, fact.arguments)
        self.distinguished = (
            self.configured
            | interpretation.constants
            | {task}
            | frozenset(c for rule in self.rules for c in constants(rule.rule.formula))
            | constants(self.tools)
            | constants(self.controls)
            | {
                Constant(Sorts.VALUE, value)
                for tool in self.tools
                if tool.transition is not None
                for case in tool.transition.transitions
                for _key, value in (*case.arguments, *case.requires, *case.assigns, *case.result)
            }
            | {
                Constant(Sorts.KEY, key)
                for tool in self.tools
                if tool.transition is not None
                for case in tool.transition.transitions
                for key, _value in case.result
            }
            | {Constant(Sorts.OPERATION, t.name) for t in self.tools}
            | {Constant(Sorts.OPERATION, "finish_task")}
            | {Constant(Sorts.KEY, k) for t in self.tools for k, _ in (*t.arguments, *t.result)}
            | {Constant(Sorts.KEY, k) for k in ("answer", "cite", "reads", "writes")}
        )
        self._fixed_keys = {constant: constant_key(constant) for constant in self.distinguished}
        self._order_keys = {
            constant: (constant.sort, repr(constant.value)) for constant in self.distinguished
        }
        self.bound = (call_bound + 1) * (
            1 + max((len(t.arguments) for t in self.tools), default=0) + 2
        )
        self._winning = {}
        self._safe_cache = {}
        self._visited = set()
        self._by_name = {t.name: t for t in self.tools}
        self._settlement_response_operations = set()
        self._settlement_sinces = []  # (interrupting, evidence) operations of each guarded `¬I S E`
        self._settlement_exclusions = []
        self._settlement_chains = []
        self._settlement_order_invariant = True
        for rule in self.rules:
            formula = rule.rule.formula
            if _ignores_settlements(formula):
                continue
            sinces = guarded_settlement_sinces(formula)
            if sinces is not None:
                # A Since is order-sensitive exactly when the batch can both interrupt and witness it.
                self._settlement_sinces.extend(sinces)
                continue
            exclusion = concurrency_exclusion_keys(formula)
            if exclusion is not None:
                # Satisfied only by a conflicting pair held at the same time.
                self._settlement_exclusions.append(exclusion)
                continue
            chain = response_settlement_chain(formula)
            if chain is None:
                self._settlement_order_invariant = False
                break
            self._settlement_response_operations.update(chain.operations)
            self._settlement_chains.append(chain)
        self._settlement_reductions = 0
        self._pending_stage_reductions = 0
        self._static_mentions = None
        self._finish_agnostic = None
        self._written_keys = {}  # tool name -> the world keys its transitions assign (`_written`)
        self._rejections = [0] * len(self.rules)  # how often each rule ended `_monitors_safe`
        self._rejection_order = list(range(len(self.rules)))
        # Per-state results shared by the checks of one winning-region
        # evaluation; entries live only while that state is being evaluated.
        self._state_memo = {}
        self.halted = False
        self.initial_winning = None
        payload = {
            "version": 1,
            "task": repr(task),
            "bound": call_bound,
            "initial_state": self.initial_state,
            "tools": [
                {
                    "name": t.name,
                    "arguments": sorted(t.arguments),
                    "result": sorted((k, str(v)) for k, v in t.result),
                    "fail": t.fail,
                    "reads": sorted(map(str, t.reads)),
                    "writes": sorted(map(str, t.writes)),
                    "transition": asdict(t.transition) if t.transition is not None else None,
                }
                for t in self.tools
            ],
            "controls": [
                {"trigger": c.trigger, "facts": sorted(map(str, c.facts))} for c in self.controls
            ],
            "signature": sorted(
                (s.name, s.argument_sorts, s.kind.value) for s in signature.predicates.values()
            ),
            "rules": [str(r.rule.formula) for r in self.rules],
            "temporal_compiler": "temporal_compiler_v2",
            "completion_contract": "bounded_task_completion_v1",
            "rigid": sorted(map(str, interpretation.facts)),
            "configured": sorted(map(str, self.configured)),
        }
        self.digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def _certify_rules(self):
        self.projections = []

    def monitor_states(self, trace):
        """Memoize pure monitor transitions."""
        if not hasattr(self, "_monitor_states"):
            self._monitor_states = {}
        # Concrete states carry identities: do not reuse them under an
        # isomorphism key without transporting every binding and witness.
        key = trace.events
        if key not in self._monitor_states:
            if not trace.events:
                states = tuple(r.checker.initial(r.program) for r in self.rules)
            else:
                previous = self.monitor_states(trace.prefix())
                states = tuple(
                    r.checker.preview(
                        r.program, state, trace, trace.events[-1], self.interpretation
                    ).after
                    for r, state in zip(self.rules, previous, strict=True)
                )
            self._monitor_states[key] = states
        return self._monitor_states[key]

    def monitor_verdicts(self, trace):
        states = self.monitor_states(trace)
        return tuple(
            self._verdict(rule, state, trace)
            for rule, state in zip(self.rules, states, strict=True)
        )

    def _verdict(self, rule, state, trace):
        if hasattr(state, "verdict"):
            return state.verdict()
        if hasattr(state, "result"):
            return state.result
        return rule.verdict(trace, self.interpretation, self.task)

    def _monitors_safe(self, trace):
        """Whether no rule's verdict is FALSE after the trace's last event (`monitor_verdicts`)."""
        previous = self.monitor_states(trace.prefix())  # also creates the table
        if trace.events in self._monitor_states:
            return all(v.verdict is not Verdict.FALSE for v in self.monitor_verdicts(trace))
        states = [None] * len(self.rules)
        for i in self._rejection_order:
            rule = self.rules[i]
            state = rule.checker.preview(
                rule.program, previous[i], trace, trace.events[-1], self.interpretation
            ).after
            if self._verdict(rule, state, trace).verdict is Verdict.FALSE:
                self._rejections[i] += 1
                self._rejection_order.sort(
                    key=lambda j: -self._rejections[j]
                )  # stable: ties keep rule order
                return False
            states[i] = state
        self._monitor_states[trace.events] = tuple(states)
        return True

    def key(self, trace: Trace):
        return self._key_state(trace)[0]

    def _key_state(self, trace: Trace):
        """The canonical event-table key plus the labelling state that produced it.

        Labels are assigned by first occurrence, left to right, so a trace that
        extends a parent under evaluation continues from the parent's state.
        """
        parent = getattr(trace, "_parent", None)
        inherited = (
            self._state_memo.get(id(parent), {}).get("key_state") if parent is not None else None
        )
        if inherited is not None and len(trace.events) == len(parent.events) + 1:
            rows, renamed, counts = inherited
            renamed, counts = dict(renamed), dict(counts)
            events = trace.events[-1:]
        else:
            rows, renamed, counts = (), {}, {}
            events = trace.events
        # Every event has a fixed unique predicate/key position in this profile.
        # Read/write facts use fixed resources; no unordered fresh-data relation
        # is accepted. First occurrence thus canonically labels the event table.

        def label(c):
            if c in self.distinguished:
                return (c.sort, "constant", self._fixed_keys[c])
            if c not in renamed:
                i = counts.get(c.sort, 0)
                renamed[c] = (c.sort, "object", i)
                counts[c.sort] = i + 1
            return renamed[c]

        order_keys = self._order_keys

        def order_key(c):
            key = order_keys.get(c)
            return (c.sort, "") if key is None else key

        new_rows = []
        for event in events:
            facts = sorted(
                event.facts,
                key=lambda f: (f.predicate, tuple(order_key(c) for c in f.arguments)),
            )
            new_rows.append(
                tuple((f.predicate, tuple(label(c) for c in f.arguments)) for f in facts)
            )
        return rows + tuple(new_rows), renamed, counts

    def append(self, trace, facts):
        identifier = f"synthesis-{len(trace.events)}"
        occupied = {event.event_id for event in trace.events}
        while identifier in occupied:
            identifier += "_"
        return trace.append(Event(identifier, frozenset(facts)))

    def memoized(self, trace, name, compute):
        """Reuse ``compute()`` for ``trace`` while its winning evaluation is open."""
        memo = self._state_memo.get(id(trace))
        if memo is None:
            return compute()
        if name not in memo:
            memo[name] = compute()
        return memo[name]

    def _starts(self, trace):
        return self.memoized(
            trace,
            "starts",
            lambda: {
                f.arguments[0]: f.arguments[1]
                for e in trace.events
                for f in e.facts
                if f.predicate == "Start"
            },
        )

    def _fresh_call(self, trace):
        occupied = {
            c for e in trace.events for f in e.facts for c in f.arguments
        } | self.distinguished
        i = 0
        while (c := Constant(Sorts.CALL, ("synthesis-call", i))) in occupied:
            i += 1
        return c

    def _call_choices(self, trace):
        used = self._starts(trace)
        return [c for c in self._values(trace, Sorts.CALL, 0) if c not in used] + [
            self._fresh_call(trace)
        ]

    def _values(self, trace, sort, fresh_count=1):
        values = {c for e in trace.events for f in e.facts for c in f.arguments if c.sort == sort}
        values.update(c for c in self.distinguished if c.sort == sort)
        result = sorted(values, key=lambda c: repr(c.value))
        i = 0
        for _ in range(fresh_count):
            while (c := Constant(sort, ("synthesis-value", i))) in values:
                i += 1
            values.add(c)
            result.append(c)
        return result

    def starts_used(self, trace):
        return sum(op.value != "finish_task" for op in self._starts(trace).values())
