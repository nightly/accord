"""Calls that every compliant completion must still make, from Since-form obligations (never a winning proof)."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

from ..domain import Constant, Sorts, Variable
from ..logic import Always, And, Atom, Exists, ForAll, Implies, Not, Once, Or
from ..logic.syntax import Equals, Since


@dataclass(frozen=True)
class CallPattern:
    """One call: an operation, and constraints on its result and argument values."""

    call: Variable
    operations: frozenset
    results: tuple = ()  # (key, Variable | Constant)
    arguments: tuple = ()


@dataclass(frozen=True)
class SinceRule:
    trigger: CallPattern | None  # None: the closing obligation, checked at EndTask
    trigger_start: bool  # the trigger is the call's start (arguments), not its return
    conditions: tuple  # past call patterns binding further variables
    invalidators: tuple  # () for an ``O W`` obligation
    witness: CallPattern
    exclusions: tuple = ()  # (variable, constant): the obligation holds when the variable is the constant


@dataclass(frozen=True)
class RequiredCall:
    """A call every compliant completion still makes, with its known result values."""

    operations: frozenset
    results: frozenset = frozenset()  # (key, Constant)


def _conjuncts(formula):
    if isinstance(formula, And):
        for operand in formula.operands:
            yield from _conjuncts(operand)
    else:
        yield formula


def _operations(formula, call, task):
    """Operations named by a start of ``call``, its past (O) or a disjunction of those."""
    if isinstance(formula, Once):
        return _operations(formula.operand, call, task)
    if isinstance(formula, Or):
        names = [_operations(option, call, task) for option in formula.operands]
        return None if any(n is None for n in names) else frozenset().union(*names)
    if isinstance(formula, Atom) and formula.predicate == "Start" and len(formula.terms) == 3:
        c, op, target = formula.terms
        if c == call and target == task and isinstance(op, Constant):
            return frozenset({op.value})
    return None


def _call_atoms(atoms, call, task):
    """Operations and value constraints of ``call`` in ``atoms``."""
    operations, results, arguments, returned = None, [], [], False
    for atom in atoms:
        names = _operations(atom, call, task)
        if names is not None:
            operations = names if operations is None else operations & names
            continue
        if isinstance(atom, Once) and isinstance(atom.operand, Atom):
            atom = atom.operand
        if not isinstance(atom, Atom):
            return None
        if atom.predicate == "Return" and atom.terms == (call,):
            returned = True
        elif (
            atom.predicate in ("Result_Value", "Arg_Value")
            and len(atom.terms) == 3
            and atom.terms[0] == call
        ):
            _, key, value = atom.terms
            if not isinstance(key, Constant):
                return None
            (results if atom.predicate == "Result_Value" else arguments).append((key.value, value))
        else:
            return None
    if not operations:
        return None
    return operations, tuple(results), tuple(arguments), returned


def _value_options(atom):
    """The options of a disjunction of value atoms (``r(c, k1, x) | r(c, k2, x)``), else the atom alone."""
    if isinstance(atom, Or) and all(
        isinstance(o, Atom) and o.predicate in ("Result_Value", "Arg_Value") for o in atom.operands
    ):
        return atom.operands
    return (atom,)


def call_patterns(formula, task):
    """``exists c."""
    if not isinstance(formula, Exists) or formula.variable.sort != Sorts.CALL:
        return ()
    found = []
    for atoms in product(*(_value_options(atom) for atom in _conjuncts(formula.body))):
        parsed = _call_atoms(atoms, formula.variable, task)
        if parsed is None or not parsed[3]:
            return ()
        operations, results, arguments, _ = parsed
        found.append(CallPattern(formula.variable, operations, results, arguments))
    return tuple(found)


def call_pattern(formula, task):
    """The pattern of a call with no alternatives, or None."""
    patterns = call_patterns(formula, task)
    return patterns[0] if len(patterns) == 1 else None


def _patterns(formula, task):
    options = formula.operands if isinstance(formula, Or) else (formula,)
    patterns = [call_patterns(option, task) for option in options]
    return None if not all(patterns) else tuple(p for group in patterns for p in group)


def _equality(formula):
    if isinstance(formula, Equals):
        if isinstance(formula.left, Variable) and isinstance(formula.right, Constant):
            return formula.left, formula.right
        if isinstance(formula.right, Variable) and isinstance(formula.left, Constant):
            return formula.right, formula.left
    return None


def _obligation(formula, task):
    """``(! I) S W`` or ``O W``, either one possibly after ``x = c |``: (invalidators, witness,
    exclusions), or None."""
    exclusions = []
    if isinstance(formula, Or):
        rest = []
        for option in formula.operands:
            pair = _equality(option)
            (rest if pair is None else exclusions).append(option if pair is None else pair)
        if len(rest) != 1:
            return None
        formula = rest[0]
    if isinstance(formula, Once):
        witness, invalidators = call_pattern(formula.operand, task), ()
    elif isinstance(formula, Since) and isinstance(formula.left, Not):
        witness, invalidators = (
            call_pattern(formula.right, task),
            _patterns(formula.left.operand, task),
        )
    else:
        return None
    if witness is None or invalidators is None:
        return None
    return invalidators, witness, tuple(exclusions)


def _forall(formula):
    variables = []
    while isinstance(formula, ForAll):
        variables.append(formula.variable)
        formula = formula.body
    return variables, formula


def _parts(formula, task):
    """The obligations a consequence conjoins, each with the past call conditions it sits under:
    ``A & B`` is ``A`` and ``B``, ``forall x. A`` (x not a call) is ``A``, and ``(O C1 & O C2) -> A``
    adds C1 and C2 (one choice per alternative) to ``A``'s conditions."""
    if isinstance(formula, And):
        for operand in formula.operands:
            yield from _parts(operand, task)
    elif isinstance(formula, ForAll):
        if formula.variable.sort != Sorts.CALL:
            yield from _parts(formula.body, task)
    elif isinstance(formula, Implies):
        terms = list(_conjuncts(formula.premise))
        alternatives = [
            call_patterns(t.operand, task) if isinstance(t, Once) else () for t in terms
        ]
        if all(alternatives):
            for conditions, part in _parts(formula.consequence, task):
                for chosen in product(*alternatives):
                    yield chosen + conditions, part
    else:
        yield (), formula


def since_rules(rules, task):
    """Closing obligations and preconditions of the recognised shapes."""
    found = []
    for rule in rules:
        formula = rule.rule.formula
        if not isinstance(formula, Always):
            continue
        body = formula.operand
        closing = (
            isinstance(body, Implies)
            and isinstance(body.premise, Atom)
            and body.premise.predicate == "EndTask"
            and body.premise.terms == (task,)
        )
        variables, body = _forall(body.consequence if closing else body)
        if not isinstance(body, Implies):
            continue
        # A conjunction of obligations, some under further conditions, is one rule per obligation.
        obligations = [
            (extra, obligation)
            for extra, part in _parts(body.consequence, task)
            if (obligation := _obligation(part, task)) is not None
        ]
        if not obligations:
            continue
        # A condition with alternatives splits the rule: forall x. (A1 | A2) -> X is (A1 -> X) & (A2 -> X).
        alternatives, trigger_atoms = [], []
        for term in _conjuncts(body.premise):
            patterns = call_patterns(term.operand, task) if isinstance(term, Once) else ()
            if patterns:
                alternatives.append(patterns)
            else:
                trigger_atoms.append(term)
        trigger, start = None, False
        if closing:
            if trigger_atoms:
                continue
        else:
            calls = [v for v in variables if v.sort == Sorts.CALL]
            parsed = _call_atoms(trigger_atoms, calls[0], task) if len(calls) == 1 else None
            if parsed is None:
                continue
            operations, results, arguments, returned = parsed
            start = not returned
            trigger = CallPattern(calls[0], operations, results, arguments)
        for extra, (invalidators, witness, exclusions) in obligations:
            for conditions in product(*alternatives):
                found.append(
                    SinceRule(trigger, start, conditions + extra, invalidators, witness, exclusions)
                )
    return tuple(found)


def call_limits(rules, task):
    """Forbidden results ``(op, key, value)`` of call-local rules."""
    limits = set()
    for rule in rules:
        formula = rule.rule.formula
        if not isinstance(formula, Always):
            continue
        variables, body = _forall(formula.operand)
        if len(variables) != 1 or variables[0].sort != Sorts.CALL or not isinstance(body, Implies):
            continue
        if not (isinstance(body.consequence, Not) and isinstance(body.consequence.operand, Atom)):
            continue
        parsed = _call_atoms(tuple(_conjuncts(body.premise)), variables[0], task)
        atom = body.consequence.operand
        if (
            parsed is None
            or not parsed[3]
            or parsed[1]
            or parsed[2]
            or atom.predicate != "Result_Value"
            or atom.terms[0] != variables[0]
            or not all(isinstance(t, Constant) for t in atom.terms[1:])
        ):
            continue
        for op in parsed[0]:
            limits.add((op, atom.terms[1].value, atom.terms[2].value))
    return frozenset(limits)


@dataclass
class _Record:
    operation: str
    arguments: dict = field(default_factory=dict)
    results: dict = field(default_factory=dict)
    returned: int | None = None


def records(trace):
    """Each call of the history: operation, argument and result values, return position."""
    calls = {}
    for index, event in enumerate(trace.events):
        for fact in event.facts:
            if fact.predicate == "Start" and len(fact.arguments) == 3:
                calls.setdefault(fact.arguments[0], _Record(fact.arguments[1].value))
        for fact in event.facts:
            record = calls.get(fact.arguments[0]) if fact.arguments else None
            if record is None:
                continue
            if fact.predicate == "Arg_Value":
                record.arguments[fact.arguments[1].value] = fact.arguments[2]
            elif fact.predicate == "Result_Value":
                record.results[fact.arguments[1].value] = fact.arguments[2]
            elif fact.predicate == "Return":
                record.returned = index
    return tuple(calls.values())


def _unify(pairs, values, binding):
    out = dict(binding)
    for key, term in pairs:
        value = values.get(key)
        if value is None:
            return None
        if isinstance(term, Variable):
            if out.setdefault(term, value) != value:
                return None
        elif term != value:
            return None
    return out


def _match(pattern, record, binding):
    if record.operation not in pattern.operations or record.returned is None:
        return None
    binding = _unify(pattern.results, record.results, binding)
    return None if binding is None else _unify(pattern.arguments, record.arguments, binding)


def _bindings(conditions, calls, binding):
    if not conditions:
        yield binding
        return
    for record in calls:
        extended = _match(conditions[0], record, binding)
        if extended is not None:
            yield from _bindings(conditions[1:], calls, extended)


def _last(patterns, calls, binding):
    return max(
        (r.returned for p in patterns for r in calls if _match(p, r, binding) is not None),
        default=-1,
    )


def _since_met(rule, calls, binding):
    """``(not I) S W`` holds now: a witness returned, and no invalidator returned after it.

    Since is non-strict at its start, so a call matching both the witness and an invalidator
    still witnesses."""
    witness = _last((rule.witness,), calls, binding)
    return witness >= 0 and witness >= _last(rule.invalidators, calls, binding)


def _ground(pattern, binding):
    """The pattern's known result values under ``binding`` (unknown ones are dropped)."""
    known = []
    for key, term in pattern.results:
        value = binding.get(term) if isinstance(term, Variable) else term
        if value is not None:
            known.append((key, value))
    return frozenset(known)


def _invalidates(required, pattern, binding):
    """``required`` is certainly a call matching ``pattern`` under ``binding``."""
    if not required.operations <= pattern.operations:
        return False
    values = dict(required.results)
    for key, term in pattern.results:
        expected = binding.get(term) if isinstance(term, Variable) else term
        if expected is None or values.get(key) != expected:
            return False
    return not pattern.arguments


def _echoes(tools, operations, name):
    """Every transition of these tools returns argument ``name`` unchanged as result ``name``."""
    for operation in operations:
        tool = next((t for t in tools if t.name == operation), None)
        if tool is None or tool.transition is None:
            return False
        for case in tool.transition.transitions:
            arguments, results = dict(case.arguments), dict(case.result)
            if name not in arguments or arguments[name] != results.get(name):
                return False
    return True


def _excluded(rule, binding):
    return any(binding.get(variable) == constant for variable, constant in rule.exclusions)


def _triggered(rule, call, tools):
    """The trigger's variable binding if the required ``call`` certainly matches it, else None.

    Only the call's known result values are certain, and an argument only through a result that
    every transition of its tools echoes. A constant the call may not match means no trigger."""
    if not call.operations <= rule.trigger.operations:
        return None
    values = dict(call.results)
    pairs = [(name, term, True) for name, term in rule.trigger.arguments]
    if not rule.trigger_start:
        pairs += [(name, term, False) for name, term in rule.trigger.results]
    binding = {}
    for name, term, argument in pairs:
        value = values.get(name)
        if value is None or (argument and not _echoes(tools, call.operations, name)):
            if isinstance(term, Constant):
                return None
            continue
        if isinstance(term, Constant):
            if term != value:
                return None
        elif binding.setdefault(term, value) != value:
            return None
    return binding


def _enablers(tools, world, call):
    """Calls that must return before the required ``call`` can: for each world value that every
    transition case able to return ``call``'s known results requires and ``world`` lacks, the
    calls whose cases set it (their common results known)."""
    if any(t.name in call.operations and t.transition is None for t in tools):
        return
    results = {key: value.value for key, value in call.results}
    matching = [
        case
        for t in tools
        if t.name in call.operations
        for case in t.transition.transitions
        if all(dict(case.result).get(key) == value for key, value in results.items())
    ]
    if not matching:
        return
    for key, value in sorted(set.intersection(*(set(case.requires) for case in matching))):
        if world.get(key) == value:
            continue
        producers = [
            (t.name, case)
            for t in tools
            if t.transition is not None
            for case in t.transition.transitions
            if (key, value) in case.assigns
        ]
        if producers:
            known = set.intersection(*(set(case.result) for _, case in producers))
            yield RequiredCall(
                frozenset(name for name, _ in producers),
                frozenset((k, Constant(Sorts.VALUE, v)) for k, v in known),
            )


def required_calls(rules, calls, tools=(), seeds=(), world=None):
    """Calls still needed after the settled history ``calls`` (a lower bound), each with the required calls that must precede it."""
    closing = [r for r in rules if r.trigger is None]
    preconditions = [r for r in rules if r.trigger is not None]
    required = dict.fromkeys(
        seeds, frozenset()
    )  # RequiredCall -> frozenset of RequiredCall it must follow

    def add(call, after=frozenset()):
        known = required.get(call)
        if known is None or not after <= known:
            required[call] = (known or frozenset()) | after
            return True
        return False

    def causes(rule, binding):
        return frozenset(
            r for r in required if any(_invalidates(r, p, binding) for p in rule.invalidators)
        )

    def witnesses(rule, binding):
        """The rule's groundings on the history: binding, witness call, and whether it is unmet."""
        return [
            (
                full,
                RequiredCall(rule.witness.operations, _ground(rule.witness, full)),
                not _since_met(rule, calls, full),
            )
            for full in _bindings(rule.conditions, calls, binding)
            if not _excluded(rule, full)
        ]

    # Only `required` changes between passes: the groundings, a call's enablers and the
    # preconditions it triggers are computed once.
    closings = [(rule, witnesses(rule, {})) for rule in closing]
    enablers, guards = {}, {}
    changed = True
    while changed:
        changed = False
        for rule, groundings in closings:
            for binding, witness, unmet in groundings:
                before = causes(rule, binding)
                if unmet or before:
                    changed |= add(witness, before)
        for call, after in list(required.items()):
            if world is not None and call not in enablers:
                enablers[call] = tuple(_enablers(tools, world, call))
            for enabler in enablers.get(call, ()):
                changed |= add(enabler)
                changed |= add(call, frozenset({enabler}))
            if call not in guards:
                guards[call] = []
                for rule in preconditions:
                    binding = _triggered(rule, call, tools)
                    if binding is not None:
                        guards[call] += [
                            (rule, grounding) for grounding in witnesses(rule, binding)
                        ]
            for rule, (full, witness, unmet) in guards[call]:
                before = frozenset(
                    r for r in after if any(_invalidates(r, p, full) for p in rule.invalidators)
                )
                if before or unmet:
                    # The witness follows the required calls that would invalidate it and precedes the
                    # call it guards, so a later precondition of that call sees it among its predecessors
                    # (lockout: a lock required before a start makes the start's try-out required again).
                    changed |= add(witness, before)
                    changed |= add(call, frozenset({witness}))
    return required


def capacity(tools, world, operation, limits):
    """Calls of ``operation`` that can still return an allowed result (an over-count), or None if unbounded."""
    tool = next((t for t in tools if t.name == operation), None)
    if tool is None or tool.transition is None:
        return None
    cases = tool.transition.transitions
    counters = {
        key for case in cases for key, value in case.assigns if (key, value) not in case.requires
    }
    for other in tools:
        if (
            other.name != operation
            and other.transition is not None
            and any(
                key in counters for case in other.transition.transitions for key, _ in case.assigns
            )
        ):
            return None  # another tool restores or changes the counter
    allowed = [
        case for case in cases if not any((operation, key, v) in limits for key, v in case.result)
    ]
    if len(counters) != 1 or any(
        next(iter(counters)) not in dict(case.assigns) for case in allowed
    ):
        # Several counters (one per record, say) or a call that leaves the counter alone: the
        # chain of one counter does not bound the calls, and its minimum would under-count.
        return None
    best = None
    for counter in counters:
        if counter not in world:
            return None
        memo, open_values = {}, set()

        def longest(value, counter=counter, memo=memo, open_values=open_values):
            if value in open_values:
                return None  # a cycle: renewable
            if value not in memo:
                open_values.add(value)
                steps = []
                for case in cases:
                    requires, assigns = dict(case.requires), dict(case.assigns)
                    if requires.get(counter, value) != value or counter not in assigns:
                        continue
                    if any((operation, key, v) in limits for key, v in case.result):
                        continue
                    if assigns[counter] == value:
                        return None  # a call that does not consume
                    steps.append(longest(assigns[counter]))
                open_values.discard(value)
                if any(s is None for s in steps):
                    return None
                memo[value] = 1 + max(steps) if steps else 0
            return memo[value]

        count = longest(world[counter])
        if count is None:
            return None
        best = count if best is None else min(best, count)
    return best


def distinct_calls(required, operation):
    """Required calls of ``operation`` that no single call can satisfy together."""
    calls = [r for r in required if r.operations == frozenset({operation})]
    keys = {key for call in calls for key, _ in call.results}
    return max(
        (len({dict(c.results)[k] for c in calls if k in dict(c.results)}) for k in keys),
        default=min(len(calls), 1),
    )


def budget_impossible(tools, world, required, limits):
    """True only if some counter cannot fund the ``required`` calls."""
    for operation in {
        op for call in required for op in call.operations if len(call.operations) == 1
    }:
        room = capacity(tools, world, operation, limits)
        if room is not None and distinct_calls(required, operation) > room:
            return True
    return False


def as_returns(required):
    """Each required call as a `RequiredReturn` with its known result values."""
    from .reachability import RequiredReturn

    return [
        RequiredReturn(
            None, call.operations, (), tuple(sorted((k, v.value) for k, v in call.results))
        )
        for call in required
    ]


def ordering_hints(required):
    """Required calls as `RequiredReturn` ordering hints, those that must follow others last."""
    return [
        (1 if not after else 2, hint)
        for hint, after in zip(as_returns(required), required.values())
    ]


def _constants(pairs):
    return {key: Constant(Sorts.VALUE, value) for key, value in pairs}


def _fits(pattern, entry, binding):
    """``binding`` extended so that the capability ``entry`` matches ``pattern``, or None."""
    _, name, arguments, results = entry
    if name not in pattern.operations:
        return None
    binding = _unify(pattern.results, results, binding)
    return None if binding is None else _unify(pattern.arguments, arguments, binding)


def feasible(capabilities, rules, calls, operations, static=frozenset()):
    """The capabilities a policy-safe future can still return, for ``operations`` and the witnesses their preconditions need."""
    preconditions = [r for r in rules if r.trigger is not None]
    needed, frontier = set(), set(operations)
    while frontier:  # operations whose capabilities can decide those of ``operations``
        needed |= frontier
        frontier = {
            op
            for r in preconditions
            if r.trigger.operations & needed
            for op in r.witness.operations
        } - needed
    past = {}

    def bindings(rule, entry):
        _, name, arguments, results = entry
        if name not in rule.trigger.operations:
            return
        binding = _unify(rule.trigger.arguments, arguments, {})
        if binding is not None and not rule.trigger_start:
            binding = _unify(rule.trigger.results, results, binding)
        if binding is not None:
            for full in _bindings(rule.conditions, calls, binding):
                if not _excluded(rule, full):
                    yield full

    def witnessed(rule, binding, entry, kept):
        key = (id(rule), frozenset(binding.items()))
        if key not in past:
            past[key] = _since_met(rule, calls, binding)
        if (
            past[key]
            or rule.witness.operations & static
            or (not rule.trigger_start and _fits(rule.witness, entry, binding) is not None)
        ):
            return True
        return any(
            _fits(rule.witness, other, binding) is not None
            for op in rule.witness.operations
            for other in kept.get(op, ())
        )

    kept, pending = (
        {},
        [(c, c[0], _constants(c[1]), _constants(c[2])) for c in capabilities if c[0] in needed],
    )
    while pending:
        admitted, waiting = [], []
        for entry in pending:
            safe = all(
                witnessed(rule, binding, entry, kept)
                for rule in preconditions
                for binding in bindings(rule, entry)
            )
            (admitted if safe else waiting).append(entry)
        if not admitted:
            break
        for entry in admitted:
            kept.setdefault(entry[1], []).append(entry)
        pending = waiting
    return {entry[0] for group in kept.values() for entry in group}
