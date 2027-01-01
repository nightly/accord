"""Conservative return landmarks implied by mandatory future finite effects."""

from ..domain import Constant, Sorts, Variable
from ..logic import Always, Atom, ForAll, Implies, Once
from ..logic.syntax import substitute
from .reachability import RequiredReturn, _start_operations, conjuncts, future_returns, matches


def identity(requirement):
    return (
        requirement.operations,
        tuple(sorted(requirement.arguments)),
        tuple(sorted(requirement.results)),
    )


def return_triggers(rules, task):
    """Recognize only universal, positive Return/Start/payload triggers."""
    triggers = []
    for rule in rules:
        formula = rule.rule.formula
        if not isinstance(formula, Always):
            continue
        body, variables = formula.operand, []
        while isinstance(body, ForAll):
            variables.append(body.variable)
            body = body.body
        if not isinstance(body, Implies):
            continue
        terms = tuple(conjuncts(body.premise))
        calls = [
            t.terms[0]
            for t in terms
            if isinstance(t, Atom) and t.predicate == "Return" and len(t.terms) == 1
        ]
        if len(calls) != 1 or calls[0] not in variables or calls[0].sort != Sorts.CALL:
            continue
        call = calls[0]
        operations, arguments, results, valid = None, [], [], True
        for term in terms:
            historical = isinstance(term, Once)
            for atom in conjuncts(term.operand) if historical else (term,):
                choices = _start_operations(atom, call, task) if historical else None
                if choices is not None:
                    operations = choices if operations is None else operations & choices
                elif not historical and atom == Atom("Return", (call,)):
                    continue
                elif (
                    isinstance(atom, Atom)
                    and atom.predicate == ("Arg_Value" if historical else "Result_Value")
                    and len(atom.terms) == 3
                ):
                    c, key, value = atom.terms
                    if (
                        c != call
                        or not isinstance(key, Constant)
                        or key.sort != Sorts.KEY
                        or not isinstance(value, (Constant, Variable))
                        or value.sort != Sorts.VALUE
                    ):
                        valid = False
                        break
                    (arguments if historical else results).append((key.value, value))
                else:
                    valid = False
                    break
        if valid and operations:
            triggers.append(
                (frozenset(variables), call, operations, arguments, results, body.consequence)
            )
    return tuple(triggers)


def consequences(triggers, capability, task):
    name, arguments, results = capability
    required = {}
    for variables, call, operations, arg_patterns, result_patterns, consequence in triggers:
        if name not in operations:
            continue
        bindings = {call: Constant(Sorts.CALL, "__landmark_return__")}
        valid = True
        for patterns, values in ((arg_patterns, dict(arguments)), (result_patterns, dict(results))):
            for key, term in patterns:
                if key not in values:
                    valid = False
                    break
                value = Constant(Sorts.VALUE, values[key])
                if isinstance(term, Constant):
                    valid &= term == value
                elif term in bindings:
                    valid &= bindings[term] == value
                else:
                    bindings[term] = value
        if valid and variables <= bindings.keys():
            for requirement in future_returns(substitute(consequence, bindings), task):
                required[identity(requirement)] = requirement
    return required


def expand_requirements(tools, world, requirements, capabilities, triggers, task):
    """Intersect all possible witness consequences."""
    required = {identity(r): r for r in requirements}
    pending = list(required.values())
    cases = [
        (tool.name, case)
        for tool in tools
        if tool.transition is not None
        for case in tool.transition.transitions
    ]
    while pending:
        requirement = pending.pop()
        # Static argument domains are unbounded here; leave those alternatives
        # unexpanded rather than pretending the finite capabilities exhaust them.
        if any(
            tool.name in requirement.operations and tool.transition is None and not tool.fail
            for tool in tools
        ):
            continue
        possible = [cap for cap in capabilities if matches(requirement, *cap)]
        if not possible:
            continue
        alternatives = [consequences(triggers, cap, task) for cap in possible]
        common = set.intersection(*(set(a) for a in alternatives))
        additions = [alternatives[0][key] for key in common]
        matching_cases = [
            case for name, case in cases if matches(requirement, name, case.arguments, case.result)
        ]
        guards = (
            set.intersection(*(set(case.requires) for case in matching_cases))
            if matching_cases
            else set()
        )
        for key, value in sorted(guards):
            if world.get(key) == value:
                continue
            producers = [(name, case) for name, case in cases if (key, value) in case.assigns]
            if not producers:
                continue  # Existing reachability check handles unavailable values.
            arguments = set.intersection(*(set(case.arguments) for _, case in producers))
            results = set.intersection(*(set(case.result) for _, case in producers))
            additions.append(
                RequiredReturn(
                    None,
                    frozenset(name for name, _ in producers),
                    tuple(sorted(arguments)),
                    tuple(sorted(results)),
                )
            )
        for addition in additions:
            key = identity(addition)
            if key not in required:
                required[key] = addition
                pending.append(addition)
    return tuple(required.values())


def required_calls(tools, requirements, capabilities):
    """Admissible set-cover bounds."""
    masks = []
    static = tuple(tool for tool in tools if tool.transition is None and not tool.fail)
    for requirement in requirements:
        mask = sum(
            1 << index for index, cap in enumerate(capabilities) if matches(requirement, *cap)
        )
        for index, tool in enumerate(static, start=len(capabilities)):
            if tool.name in requirement.operations and all(
                pair in {(k, v.value) for k, v in tool.result} for pair in requirement.results
            ):
                mask |= 1 << index
        if not mask:
            return 0
        masks.append(mask)
    if not masks:
        return 0
    used, disjoint = 0, 0
    for mask in sorted(set(masks), key=lambda mask: (mask.bit_count(), mask)):
        if not mask & used:
            used |= mask
            disjoint += 1
    largest_cover = max(
        sum(bool(mask & (1 << index)) for mask in masks) for index in range(max(masks).bit_length())
    )
    return max(disjoint, (len(masks) + largest_cover - 1) // largest_cover)
