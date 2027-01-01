"""Insertion-only executable repair of a rejected proposal (stage 1)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import product
from time import perf_counter

from ..domain import CallProposal, Constant, Sorts, Trace, Variable
from ..logic import Atom
from .environment import _walk, constants
from .futility import never_admitted
from .game import SynthesisError

FINISH = "finish_task"


@dataclass(frozen=True, slots=True)
class RepairResult:
    """A search outcome. `steps` is None when no repair was found."""

    status: str
    steps: tuple[CallProposal, ...] | None
    checks: int
    depth: int
    seconds: float
    executed: CallProposal | None = None
    """The call run after the steps: the proposal, or its rebound form."""
    replacement: CallProposal | None = None
    """With `replace`, when no insertion was found."""
    idle: CallProposal | None = None
    """The closest admitted call when it repeats a call already made and would leave the world as it is
    (`changes_nothing`), so it is not the replacement."""
    futile: str | None = None
    """With `futility`: the rule the proposal breaks in every extension of the history (`futility.never_admitted`),
    so no insertion can admit it and the status is `never_admitted` unless a rebinding repairs it."""

    @property
    def found(self) -> bool:
        return self.steps is not None


class _Exhausted(Exception):
    pass


def trace_values(trace: Trace) -> frozenset[Constant]:
    """Values the agent has seen in arguments and results of committed events."""
    return frozenset(
        fact.arguments[2]
        for event in trace.events
        for fact in event.facts
        if fact.predicate in {"Arg_Value", "Result_Value"}
    )


def related_operations(program, operation: str, hop: bool = False) -> frozenset[str] | None:
    """Operations sharing a rule with `operation`, or None when no rule names it."""
    target = Constant(Sorts.OPERATION, operation)
    named = [
        {c.value for c in constants(rule.rule.formula) if c.sort == Sorts.OPERATION}
        for rule in program.rules
    ]
    related = {name for names in named if target.value in names for name in names}
    if hop:
        related |= {name for names in named if names & (related - {FINISH}) for name in names}
    return frozenset(related) if related and operation != FINISH else None


def grounding_links(program) -> dict[tuple[str, str], frozenset[str]]:
    """(operation, argument key) -> result keys some rule requires that argument to equal."""
    links = defaultdict(set)
    for rule in program.rules:
        atoms = [n for n in _walk(rule.rule.formula) if isinstance(n, Atom)]
        starts = {
            a.terms[0]: a.terms[1].value
            for a in atoms
            if a.predicate == "Start" and isinstance(a.terms[1], Constant)
        }
        results = [
            (a.terms[1].value, a.terms[2])
            for a in atoms
            if a.predicate == "Result_Value"
            and isinstance(a.terms[1], Constant)
            and isinstance(a.terms[2], Variable)
        ]
        for a in atoms:
            if (
                a.predicate == "Arg_Value"
                and isinstance(a.terms[1], Constant)
                and isinstance(a.terms[2], Variable)
                and a.terms[0] in starts
            ):
                links[(starts[a.terms[0]], a.terms[1].value)].update(
                    key for key, value in results if value == a.terms[2]
                )
    return {k: frozenset(v) for k, v in links.items() if v}


def _rebound(proposal, trace, links):
    """The proposal with one linked argument set to a value its entity's lookup returned."""
    if proposal.operation.value == FINISH:
        return
    arguments = dict(proposal.arguments)
    called = defaultdict(dict)  # call -> argument key -> value
    results = defaultdict(dict)  # call -> result key -> value
    for event in trace.events:
        for f in event.facts:
            if f.predicate in {"Arg_Value", "Result_Value"}:
                table = called if f.predicate == "Arg_Value" else results
                table[f.arguments[0]][f.arguments[1].value] = f.arguments[2]
    for key, value in sorted(arguments.items(), key=lambda kv: repr(kv[0].value)):
        keys = links.get((proposal.operation.value, key.value))
        if not keys:
            continue
        others = {k.value: v for k, v in arguments.items() if k != key}

        def same_entity(call, others=others):
            # The lookup was called with x's other arguments only: get_order(o) for
            # refund_order(o, m). Sharing one argument is not enough: a duplicate invoice has the
            # same amount, so schedule_payment(i, a) would match an earlier payment of another
            # invoice with amount a.
            arguments = called[call]
            return bool(arguments) and all(others.get(k) == v for k, v in arguments.items())

        observed = sorted(
            {
                fields[k]
                for call, fields in results.items()
                if same_entity(call)
                for k in keys & fields.keys()
                if fields[k].sort == value.sort
            }
            - {value},
            key=repr,
        )
        for other in observed:
            yield replace(
                proposal,
                arguments=tuple(
                    sorted(
                        {**arguments, key: other}.items(),
                        key=lambda item: (repr(item[0].value), item[1].sort, repr(item[1].value)),
                    )
                ),
            )


def _alphabet(program, visible, task, call, operations=None):
    """Every insertable call: declared argument tuples over visible values."""
    for tool in program.tools:
        if operations is not None and tool.name not in operations:
            continue
        if tool.transition is not None:
            tuples = dict.fromkeys(case.arguments for case in tool.transition.transitions)
            choices = [
                tuple(Constant(Sorts.VALUE, dict(pairs)[key]) for key, _ in tool.arguments)
                for pairs in tuples
            ]
        else:
            pools = [
                sorted((v for v in visible if v.sort == sort), key=repr)
                for _, sort in tool.arguments
            ]
            choices = list(product(*pools))
        for values in choices:
            if all(v in visible for v in values):
                yield CallProposal.create(
                    call=call,
                    operation=Constant(Sorts.OPERATION, tool.name),
                    task=task,
                    arguments={
                        Constant(Sorts.KEY, k): v
                        for (k, _), v in zip(tool.arguments, values, strict=True)
                    },
                    reads=tool.reads,
                    writes=tool.writes,
                )


def plan_repair(
    program,
    trace: Trace,
    proposal: CallProposal,
    *,
    visible: frozenset[Constant],
    call_prefix: str,
    max_steps: int = 3,
    max_checks: int = 150,
    state_share: float = 0.25,
    related_only: bool = True,
    rebind: bool = False,
    replace: bool = False,
    next_closest: bool = False,
    hints: frozenset[str] = frozenset(),
    futility: bool = False,
    shallow_rebind: bool = False,
    related_hop: bool = False,
) -> RepairResult:
    """The shortest admitted insertion after which `proposal` is admitted."""
    started = perf_counter()
    checks, budget = 0, max_checks

    def winning(after: Trace) -> bool:
        nonlocal checks
        if checks >= budget:
            raise _Exhausted("check budget exhausted")
        checks += 1
        try:
            return program.winning(after)
        except SynthesisError as exc:
            raise _Exhausted("state budget exhausted") from exc

    admitted_alone: list[
        CallProposal
    ] = []  # first-level calls the search found admitted, in search order

    futile = None

    def result(status, steps, depth, executed=None):
        replacement = idle = None
        if replace and steps is None and admitted_alone:
            mentioned = {value for _, value in proposal.arguments}
            ranked = sorted(
                admitted_alone,
                key=lambda x: (  # stable: ties keep search order
                    -_overlap(hints, x),
                    -len(mentioned & {v for _, v in x.arguments}),
                    x.operation != proposal.operation,
                ),
            )
            replacement = next(
                (
                    x
                    for x in (ranked if next_closest else ranked[:1])
                    if not changes_nothing(program, trace, x)
                ),
                None,
            )
            if replacement is not ranked[0]:
                idle = ranked[0]
        return RepairResult(
            status,
            steps,
            checks,
            depth,
            perf_counter() - started,
            executed,
            replacement,
            idle,
            futile,
        )

    if trace.running_calls:
        return result("pending_calls", None, 0)
    # After the running calls: a running call's return could still satisfy an observation the test reads.
    futile = never_admitted(program, trace, proposal) if futility else None

    def searched(operations):
        nonlocal budget
        search = (
            program,
            trace,
            proposal,
            visible,
            call_prefix,
            max_steps,
            operations,
            winning,
            hints,
        )
        with program.held_budget(state_share):
            found, status, depth = _search(*search, {}, admitted_alone, futile is not None)
            if found is None and rebind and status != "state_budget_exhausted":
                budget = checks + max_checks  # the rebinding pass has its own check budget
                found, status, depth = _search(
                    *search,
                    grounding_links(program),
                    [],
                    futile is not None,
                    0 if futile and shallow_rebind else None,
                )
        if found is None:
            return result("never_admitted" if futile else status, None, depth)
        steps, executed = found
        return result("repaired", steps, len(steps), executed)

    related = related_operations(program, proposal.operation.value) if related_only else None
    first = searched(related)
    wider = (
        related_operations(program, proposal.operation.value, hop=True)
        if related_hop and related
        else related
    )
    if first.found or first.replacement is not None or wider == related:
        return first
    admitted_alone.clear()  # the wider search's first level gives the replacement
    budget = checks + max_checks  # with its own check budget
    return searched(wider)


def changes_nothing(program, trace: Trace, call: CallProposal) -> bool:
    """Whether `call` repeats a call already made in `trace`, with the same operation and arguments, and running it would leave the task's world as it is."""
    if (call.operation, frozenset(call.payload())) not in _started(
        trace
    ):  # Arg_ facts hold reads and writes too
        return False
    after = program.append(trace, call.candidate_facts(program.signature))
    while (
        after.running_calls
    ):  # one running call in a single-world model has exactly one next observation
        after = next(iter(program.environment_successors(after)))
    return program.world_state(after) == program.world_state(trace)


def _started(trace: Trace) -> set:
    """The operation and arguments of each call started in `trace`."""
    calls = {}
    for event in trace.events:
        for fact in event.facts:
            if fact.predicate == "Start":
                calls.setdefault(fact.arguments[0], [None, set()])[0] = fact.arguments[1]
            elif fact.predicate.startswith("Arg_"):
                calls.setdefault(fact.arguments[0], [None, set()])[1].add(fact.arguments[1:])
    return {
        (operation, frozenset(arguments))
        for operation, arguments in calls.values()
        if operation is not None
    }


def _overlap(hints: frozenset[str], call: CallProposal) -> int:
    return len(hints & {v.value for _, v in call.arguments}) if hints else 0


def _search(
    program,
    trace,
    proposal,
    visible,
    call_prefix,
    max_steps,
    operations,
    winning,
    hints,
    links,
    alone,
    futile=False,
    deepest=None,
):
    """(steps, executed) or None, the status and the depth reached."""

    def admits(t: Trace, x: CallProposal) -> bool:
        if x.operation.value == FINISH:
            return winning(program.finish(t, x))
        if not program.validate_start(t, x):
            return False
        return winning(program.append(t, x.candidate_facts(program.signature)))

    def admitted(t: Trace) -> CallProposal | None:
        """The proposal if admitted at t, else its first admitted rebinding."""
        if not futile and admits(t, proposal):
            return proposal
        return (
            next((x for x in _rebound(proposal, t, links) if admits(t, x)), None) if links else None
        )

    def settle(t: Trace) -> Trace:
        # One running call in a single-world model has exactly one next observation.
        while t.running_calls:
            t = next(iter(program.environment_successors(t)))
        return t

    mentioned = {value for _, value in proposal.arguments}
    depth = 0

    def bfs():
        """Shortest insertion admitting the proposal (or a rebinding of it, with links)."""
        nonlocal depth
        if (executed := admitted(trace)) is not None:
            return (), executed
        frontier = [(trace, ())]
        last = deepest if deepest is not None else 1 if futile and not links else max_steps
        for depth in range(1, last + 1):
            call = Constant(Sorts.CALL, f"{call_prefix}-{depth}")
            seen = set()
            following = []
            for state, steps in frontier:
                seen_values = visible | trace_values(state) | mentioned
                # Calls carrying the witness's values, then calls sharing an argument with x, first:
                # order only, every call is tried.
                candidates = sorted(
                    _alphabet(program, seen_values, proposal.task, call, operations),
                    key=lambda p: (
                        -_overlap(hints, p),
                        -len(mentioned & {v for _, v in p.arguments}),
                    ),
                )
                for inserted in candidates:
                    if not program.validate_start(state, inserted):
                        continue
                    begun = program.append(state, inserted.candidate_facts(program.signature))
                    if not winning(begun):
                        continue
                    if depth == 1:
                        alone.append(inserted)
                    settled = settle(begun)
                    key = program.key(settled)
                    if key in seen:
                        continue
                    seen.add(key)
                    if (executed := admitted(settled)) is not None:
                        return (*steps, inserted), executed
                    following.append((settled, (*steps, inserted)))
            # States reached through more of the witness's values are expanded first (stable: unchanged without hints).
            frontier = (
                sorted(following, key=lambda f: -sum(_overlap(hints, x) for x in f[1]))
                if hints
                else following
            )
            if not frontier:
                break
        return None

    try:
        found = bfs()
    except _Exhausted as exc:
        return None, str(exc).replace(" ", "_"), depth
    return found, "no_repair_within_bound" if found is None else "repaired", depth
