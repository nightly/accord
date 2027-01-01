"""Necessary return reachability, never a sufficient winning certificate."""

from dataclasses import dataclass

from ..domain import Constant, Sorts
from ..logic import Always, And, Atom, Eventually, Exists, Implies, Next, Once, Or
from ..logic.semantics import Evaluator


def conjuncts(formula):
    if isinstance(formula, And):
        for operand in formula.operands:
            yield from conjuncts(operand)
    else:
        yield formula


def pending_ordinary_event(formula, task):
    """A mandatory future ordinary lifecycle event cannot be supplied by finish_task."""
    if isinstance(formula, Atom) and formula.predicate == "Start" and len(formula.terms) == 3:
        _, operation, target = formula.terms
        return (
            target == task
            and isinstance(operation, Constant)
            and operation.sort == Sorts.OPERATION
            and operation.value != "finish_task"
        )
    if isinstance(formula, Exists):
        return pending_ordinary_event(formula.body, task)
    if isinstance(formula, Next):
        return pending_ordinary_event(formula.operand, task)
    if isinstance(formula, Eventually) and pending_ordinary_event(formula.operand, task):
        return True
    if isinstance(formula, And):
        return any(pending_ordinary_event(operand, task) for operand in formula.operands)
    if isinstance(formula, Or):
        return bool(formula.operands) and all(
            pending_ordinary_event(operand, task) for operand in formula.operands
        )
    if not isinstance(formula, Eventually) or not isinstance(formula.operand, Exists):
        return False
    quantifier = formula.operand
    call = quantifier.variable
    terms = tuple(conjuncts(quantifier.body))
    if Atom("Return", (call,)) not in terms:
        return False
    for term in terms:
        if not isinstance(term, Once):
            continue
        for atom in conjuncts(term.operand):
            if isinstance(atom, Atom) and atom.predicate == "Start" and len(atom.terms) == 3:
                c, operation, target = atom.terms
                if (
                    c == call
                    and target == task
                    and isinstance(operation, Constant)
                    and operation.sort == Sorts.OPERATION
                    and operation.value != "finish_task"
                ):
                    return True
    return False


@dataclass(frozen=True)
class RequiredReturn:
    formula: object
    operations: frozenset[str]
    arguments: tuple
    results: tuple


def _start_operations(atom, call, task):
    if isinstance(atom, Or):
        choices = [_start_operations(operand, call, task) for operand in atom.operands]
        return None if any(choice is None for choice in choices) else frozenset().union(*choices)
    if isinstance(atom, Atom) and atom.predicate == "Start" and len(atom.terms) == 3:
        c, operation, target = atom.terms
        if (
            c == call
            and target == task
            and isinstance(operation, Constant)
            and operation.sort == Sorts.OPERATION
        ):
            return frozenset({operation.value})
    return None


def return_requirement(observation, task):
    """Recognize a positive successful-return observation with literal fields."""
    if not isinstance(observation, Once) or not isinstance(observation.operand, Exists):
        return None
    quantifier = observation.operand
    call = quantifier.variable
    if call.sort != Sorts.CALL or observation.free_variables:
        return None
    operations, returned = None, False
    arguments, results = [], []
    for term in conjuncts(quantifier.body):
        historical = isinstance(term, Once)
        atoms = conjuncts(term.operand) if historical else (term,)
        for atom in atoms:
            alternatives = _start_operations(atom, call, task) if historical else None
            if alternatives is not None:
                operations = alternatives if operations is None else operations & alternatives
            elif not isinstance(atom, Atom):
                return None
            elif not historical and atom == Atom("Return", (call,)):
                returned = True
            elif (
                atom.predicate == ("Arg_Value" if historical else "Result_Value")
                and len(atom.terms) == 3
            ):
                c, key, value = atom.terms
                if c != call or not isinstance(key, Constant) or not isinstance(value, Constant):
                    return None
                (arguments if historical else results).append((key.value, value.value))
            else:
                return None
    if returned and operations and "finish_task" not in operations:
        return RequiredReturn(observation, operations, tuple(arguments), tuple(results))
    return None


def required_returns(rules, task):
    for rule in rules:
        formula = rule.rule.formula
        if not isinstance(formula, Always) or not isinstance(formula.operand, Implies):
            continue
        implication = formula.operand
        if implication.premise != Atom("EndTask", (task,)):
            continue
        for observation in conjuncts(implication.consequence):
            requirement = return_requirement(observation, task)
            if requirement is not None:
                yield requirement


def future_returns(formula, task):
    """Necessary positive observations in a mandatory continuation conjunct."""
    if isinstance(formula, (Eventually, Next)):
        yield from future_returns(formula.operand, task)
    elif isinstance(formula, And):
        for operand in formula.operands:
            yield from future_returns(operand, task)
    elif isinstance(formula, Or) and formula.operands:
        # Only patterns required by EVERY alternative are mandatory. A common
        # acknowledgment survives the choice between finishing an earlier write
        # obligation and waiting for another matching write in a nested F chain.
        alternatives = [
            {
                (r.operations, tuple(sorted(r.arguments)), tuple(sorted(r.results))): r
                for r in future_returns(operand, task)
            }
            for operand in formula.operands
        ]
        common = set.intersection(*(set(branch) for branch in alternatives))
        for key in sorted(common, key=repr):
            yield alternatives[0][key]
    elif isinstance(formula, Exists):
        requirement = return_requirement(Once(formula), task)
        if requirement is not None:
            yield requirement


def pending_formulas(program, trace):
    """Ground pending monitor formulas, reused within one state's evaluation."""
    memoized = getattr(program, "memoized", None)
    if memoized is None:
        return tuple(_pending_formulas(program, trace))
    return memoized(trace, "pending_formulas", lambda: tuple(_pending_formulas(program, trace)))


def _pending_formulas(program, trace):
    from ..logic.state import ContinuationState
    from ..logic.syntax import substitute

    for state in program.monitor_states(trace):
        if not isinstance(state, ContinuationState):
            continue
        yield state.plan.pool.nodes[state.control]
        for relation in state.relations:
            variables = state.plan.generators[relation.generator].variables
            template = state.plan.pool.nodes[relation.control]
            for binding, _ in relation.entries:
                ground = substitute(template, dict(zip(variables, binding, strict=True)))
                yield ground


def pending_returns(program, trace):
    for formula in pending_formulas(program, trace):
        yield from future_returns(formula, program.task)


def _staged(formula, hints, *args):
    """``hints`` of a conjunction's operands, its later stages (F or X operands) only when no
    other operand has any: ``F (A & F B)`` needs A next, and B only once A has happened."""
    found = [
        h
        for o in formula.operands
        if not isinstance(o, (Eventually, Next))
        for h in hints(o, *args)
    ]
    if found:
        return found
    return [
        h for o in formula.operands if isinstance(o, (Eventually, Next)) for h in hints(o, *args)
    ]


def return_priorities(formula, task, depth=0):
    """Ordering hints only: what each pending obligation needs next, nearest stage first."""
    if isinstance(formula, (Eventually, Next)):
        yield from return_priorities(formula.operand, task, depth + 1)
    elif isinstance(formula, And):
        yield from _staged(formula, return_priorities, task, depth)
    elif isinstance(formula, Or):
        for operand in formula.operands:
            yield from return_priorities(operand, task, depth)
    elif isinstance(formula, Exists):
        requirement = return_requirement(Once(formula), task)
        if requirement is not None:
            yield depth, requirement


def start_priorities(formula, task, depth=0):
    """Ordering hints for grounded positive starts, never reachability proofs."""
    if isinstance(formula, (Eventually, Next)):
        yield from start_priorities(formula.operand, task, depth + 1)
    elif isinstance(formula, And):
        yield from _staged(formula, start_priorities, task, depth)
    elif isinstance(formula, Or):
        for operand in formula.operands:
            yield from start_priorities(operand, task, depth)
    elif isinstance(formula, Exists):
        call = formula.variable
        operation, arguments = None, []
        for atom in conjuncts(formula.body):
            if not isinstance(atom, Atom):
                return
            if atom.predicate == "Start" and len(atom.terms) == 3:
                c, op, target = atom.terms
                if c != call or target != task or not isinstance(op, Constant):
                    return
                operation = op.value
            elif atom.predicate == "Arg_Value" and len(atom.terms) == 3:
                c, key, value = atom.terms
                if c != call or not isinstance(key, Constant) or not isinstance(value, Constant):
                    return
                arguments.append((key.value, value.value))
            else:
                return
        if operation is not None:
            yield depth, operation, tuple(arguments)


def relaxed_capabilities(tools, world):
    """Overapproximate successful finite cases reachable after any call sequence."""
    possible = {key: {value} for key, value in world.items()}
    remaining = [
        (tool.name, case)
        for tool in tools
        if tool.transition is not None
        for case in tool.transition.transitions
    ]
    enabled = []
    while True:
        deferred = []
        for name, case in remaining:
            if all(value in possible.get(key, ()) for key, value in case.requires):
                enabled.append((name, case.arguments, case.result))
                for key, value in case.assigns:
                    possible.setdefault(key, set()).add(value)
            else:
                deferred.append((name, case))
        if len(deferred) == len(remaining):
            break
        remaining = deferred
    return tuple(enabled)


def matches(requirement, name, arguments, results):
    return (
        name in requirement.operations
        and all(pair in arguments for pair in requirement.arguments)
        and all(pair in results for pair in requirement.results)
    )


def capacity_impossible(tools, world, requirements, capabilities):
    """Hall deficiency in permanently consumed guards is a necessary failure.

    A token is a currently present (field, value) which no transition can
    restore. A witness consumes it only if its guard requires that value and
    its effect changes it. For each guard-value group, relax each required
    witness to consuming just one eligible token. Distinct required witnesses
    need distinct tokens. If a case could witness two requirements, omit those
    requirements from this check. Static witnesses are likewise omitted.
    """
    cases = [
        (tool.name, case)
        for tool in tools
        if tool.transition is not None
        for case in tool.transition.transitions
    ]
    restored = {pair for _, case in cases for pair in case.assigns}
    tokens = set(world.items()) - restored
    capabilities = set(capabilities)
    choices = []
    for requirement in requirements:
        if any(
            tool.name in requirement.operations and tool.transition is None and not tool.fail
            for tool in tools
        ):
            choices.append(set())
            continue
        choices.append(
            {
                i
                for i, (name, case) in enumerate(cases)
                if (name, case.arguments, case.result) in capabilities
                and matches(requirement, name, case.arguments, case.result)
            }
        )
    uses = {}
    for choice in choices:
        for case in choice:
            uses[case] = uses.get(case, 0) + 1
    groups = {}
    for choice in choices:
        if not choice or any(uses[case] > 1 for case in choice):
            continue
        per_case = []
        for index in choice:
            case = cases[index][1]
            assigned = dict(case.assigns)
            consumed = {
                pair
                for pair in case.requires
                if pair in tokens and pair[0] in assigned and assigned[pair[0]] != pair[1]
            }
            per_case.append(consumed)
        # Every possible witness must consume at least one token in the group.
        values = set.intersection(*({value for _, value in c} for c in per_case))
        for value in values:
            groups.setdefault(value, []).append(
                {key for c in per_case for key, v in c if v == value}
            )

    def deficient(edges):
        owners = {}

        def augment(item, seen):
            for token in sorted(edges[item]):
                if token in seen:
                    continue
                seen.add(token)
                if token not in owners or augment(owners[token], seen):
                    owners[token] = item
                    return True
            return False

        return any(not augment(item, set()) for item in range(len(edges)))

    return any(deficient(edges) for edges in groups.values())


class ReturnReachability:
    def __init__(self, program):
        self.requirements = tuple(required_returns(program.rules, program.task))
        self.cache = {}
        self.rejections = 0
        self.capacity_rejections = 0
        from .landmarks import return_triggers

        self.triggers = return_triggers(program.rules, program.task)
        self.landmark_bounds = {}
        self.capacity = {}
        self.call_budget_rejections = 0
        from .obligations import call_limits, since_rules

        self.since_rules = since_rules(program.rules, program.task)
        self.call_limits = call_limits(program.rules, program.task)
        self.witness_budget_rejections = 0
        self.expansions = {}
        self.policy_rejections = 0

    def required(self, program, trace):
        """The settled history's call records, the calls every compliant completion still makes,
        and which of those seeded them: the monitor's pending returns and unmet closing
        requirements. The rest are the recognised obligations' witnesses, those of the
        preconditions of every required call, and the calls its transition guards need."""
        from .obligations import RequiredCall, records, required_calls

        def compute():
            calls = records(trace)
            seeds = {
                RequiredCall(
                    r.operations, frozenset((k, Constant(Sorts.VALUE, v)) for k, v in r.results)
                )
                for r in (*self.unmet(program, trace), *pending_returns(program, trace))
            }
            return (
                calls,
                required_calls(
                    self.since_rules, calls, program.tools, seeds, program.world_state(trace)
                ),
                seeds,
            )

        memoized = getattr(program, "memoized", None)
        return compute() if memoized is None else memoized(trace, "required_calls", compute)

    def unmet(self, program, trace):
        """Requirements not yet satisfied at the end of ``trace`` (non-empty).

        Each requirement is a closed past ``Once(Exists ...)`` observation, so
        once satisfied it stays satisfied in every extension: a successor need
        only re-check what its parent (still under evaluation) left unmet.
        """

        def compute():
            parent = getattr(trace, "_parent", None)
            inherited = (
                getattr(program, "_state_memo", {}).get(id(parent), {}).get("unmet_requirements")
                if parent is not None
                else None
            )
            evaluator = Evaluator(trace, program.interpretation)
            if inherited is None:
                return tuple(r for r in self.requirements if not evaluator.check_at_end(r.formula))
            new = range(len(parent.events), len(trace.events))
            return tuple(
                r
                for r in inherited
                if not (
                    any(evaluator.check(r.formula.operand, p) for p in new)
                    if isinstance(r.formula, Once)
                    else evaluator.check_at_end(r.formula)
                )
            )

        memoized = getattr(program, "memoized", None)
        return compute() if memoized is None else memoized(trace, "unmet_requirements", compute)

    def closure_possible(self, program, trace):
        memo = getattr(program, "_state_memo", {}).get(id(trace), {})
        return return_closure_possible(
            self.requirements,
            program.monitor_states(trace),
            trace,
            program.interpretation,
            program.task,
            unmet=memo.get("unmet_requirements"),
        )

    def impossible(self, program, trace):
        if not trace.events:
            return False
        calls = None
        missing = list(self.unmet(program, trace))
        if self.since_rules and not trace.running_calls:
            from .obligations import as_returns, budget_impossible

            calls, required, _ = self.required(program, trace)
            if budget_impossible(
                program.tools, program.world_state(trace), required, self.call_limits
            ):
                self.witness_budget_rejections += 1
                return True
            missing.extend(as_returns(required))
        # These are still pending in the monitor, even if a similar observation
        # occurred earlier. They require a future witness, not a historical one.
        missing.extend(pending_returns(program, trace))
        if not missing:
            return False
        world = tuple(sorted(program.world_state(trace).items()))
        if world not in self.cache:
            self.cache[world] = relaxed_capabilities(program.tools, dict(world))
        for requirement in missing:
            # Static successful tools accept arbitrary schema-valid arguments.
            if any(
                tool.name in requirement.operations
                and tool.transition is None
                and not tool.fail
                and all(
                    pair in {(k, v.value) for k, v in tool.result} for pair in requirement.results
                )
                for tool in program.tools
            ):
                continue
            if any(
                matches(requirement, name, arguments, results)
                for name, arguments, results in self.cache[world]
            ):
                continue
            self.rejections += 1
            return True
        from .landmarks import expand_requirements, identity, required_calls

        key = (world, frozenset(identity(r) for r in missing))
        if key not in self.landmark_bounds:
            self.expansions[key] = expand_requirements(
                program.tools, dict(world), missing, self.cache[world], self.triggers, program.task
            )
            self.landmark_bounds[key] = required_calls(
                program.tools, self.expansions[key], self.cache[world]
            )
        available = max(0, program.call_bound - program.starts_used(trace)) + len(
            trace.running_calls
        )
        if self.landmark_bounds[key] > available:
            self.call_budget_rejections += 1
            return True
        # A function of the world and the requirements' identities, in order (a repeated
        # requirement changes the result).
        consumed = (world, tuple(identity(r) for r in missing))
        if consumed not in self.capacity:
            self.capacity[consumed] = capacity_impossible(
                program.tools, dict(world), missing, self.cache[world]
            )
        if self.capacity[consumed]:
            self.capacity_rejections += 1
            return True
        if calls is not None and self.policy_infeasible(
            program, calls, self.expansions[key], self.cache[world]
        ):
            self.policy_rejections += 1
            return True
        return False

    def policy_infeasible(self, program, calls, requirements, capabilities):
        """Some required return has no capability that the recognised preconditions still allow."""
        from .obligations import feasible

        static = frozenset(
            tool.name for tool in program.tools if tool.transition is None and not tool.fail
        )
        finite = [r for r in requirements if not r.operations & static]
        if not finite:
            return False
        kept = feasible(
            capabilities,
            self.since_rules,
            calls,
            {op for r in finite for op in r.operations},
            static,
        )
        return any(not any(matches(r, *cap) for cap in kept) for r in finite)


def return_closure_possible(requirements, configurations, trace, interpretation, task, unmet=None):
    """Necessary closure condition shared by synthesis and exact edit search.

    ``unmet`` may carry the already evaluated unsatisfied ``requirements``."""
    if not trace.events:
        return not requirements
    if unmet is not None:
        if unmet:
            return False
    elif requirements:
        evaluator = Evaluator(trace, interpretation)
        if any(not evaluator.check_at_end(r.formula) for r in requirements):
            return False
    from ..logic.state import ContinuationState

    # Compiled control and relation rows denote a conjunction. Inspect only
    # mandatory positive shapes; disjunctions and other backends are ignored.
    for state in configurations:
        if not isinstance(state, ContinuationState):
            continue
        nodes = [state.plan.pool.nodes[state.control]]
        nodes.extend(state.plan.pool.nodes[r.control] for r in state.relations if r.entries)
        if any(pending_ordinary_event(node, task) for node in nodes):
            return False
    return True
