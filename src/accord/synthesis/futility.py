from itertools import product
from weakref import WeakKeyDictionary

from ..logic import (
    Always,
    And,
    Atom,
    Equals,
    Evaluator,
    Exists,
    ForAll,
    Formula,
    Historically,
    Implies,
    Not,
    Once,
    Or,
)
from ..logic.syntax import Truth, substitute
from .reachability import conjuncts, matches, relaxed_capabilities, return_requirement

TRUE, FALSE, OPEN = "true", "false", "open"
ALTERNATIVES = 64  # an observation with more alternatives than this is left open

_CAPABILITIES: WeakKeyDictionary = WeakKeyDictionary()


def never_admitted(program, trace, proposal) -> str | None:
    """The id of a rule that `proposal`'s start breaks in every extension of `trace`, or None. None as well while calls
    are running: their returns could still bring what a rule asks for."""
    if (
        trace.running_calls
        or proposal.operation.value == "finish_task"
        or not program.validate_start(trace, proposal)
    ):
        return None
    started = program.append(trace, proposal.candidate_facts(program.signature))
    position = len(started.events) - 1
    evaluator = Evaluator(started, program.interpretation)
    capable = _capable(program, program.world_state(trace))
    for admitted in program.rules:
        formula = admitted.rule.formula
        if not isinstance(formula, Always):
            continue
        body = formula.operand
        found = evaluator.explain(body, position)
        if found.satisfied:
            continue
        if _fate(body, dict(found.valuation), position, evaluator, program.task, capable) == FALSE:
            return admitted.rule.rule_id
    return None


def _capable(program, world):
    """Whether some tool can return what a `reachability.RequiredReturn` asks, from `world` on."""
    key = tuple(sorted(world.items()))
    cache = _CAPABILITIES.setdefault(program, {})
    if key not in cache:
        cache[key] = relaxed_capabilities(program.tools, dict(world))
    capabilities = cache[key]

    def capable(requirement):
        # Static successful tools accept any schema-valid arguments (as `ReturnReachability.impossible`).
        return any(
            tool.name in requirement.operations
            and tool.transition is None
            and not tool.fail
            and all(pair in {(k, v.value) for k, v in tool.result} for pair in requirement.results)
            for tool in program.tools
        ) or any(matches(requirement, *c) for c in capabilities)

    return capable


def _fate(formula: Formula, valuation, position, evaluator, task, capable) -> str:
    """TRUE or FALSE when `formula` keeps that value at `position` whatever is inserted before it, else OPEN."""
    if isinstance(formula, (Atom, Equals, Truth)):
        return TRUE if evaluator.check(formula, position, valuation) else FALSE
    if isinstance(formula, Not):
        return {TRUE: FALSE, FALSE: TRUE, OPEN: OPEN}[
            _fate(formula.operand, valuation, position, evaluator, task, capable)
        ]
    if isinstance(formula, Implies):
        return _fate(
            Or((Not(formula.premise), formula.consequence)),
            valuation,
            position,
            evaluator,
            task,
            capable,
        )
    if isinstance(formula, (And, Or)):
        fates = [_fate(f, valuation, position, evaluator, task, capable) for f in formula.operands]
        decisive, other = (FALSE, TRUE) if isinstance(formula, And) else (TRUE, FALSE)
        return decisive if decisive in fates else other if all(f == other for f in fates) else OPEN
    if isinstance(formula, Historically):
        if position > 0 and not evaluator.check(formula, position - 1, valuation):
            return FALSE
        return (
            FALSE
            if _fate(formula.operand, valuation, position, evaluator, task, capable) == FALSE
            else OPEN
        )
    if isinstance(formula, Once):
        if position > 0 and evaluator.check(formula, position - 1, valuation):
            return TRUE
        alternatives = _alternatives(substitute(formula, valuation), task)
        if alternatives is not None:  # ψ needs a return where it holds, which the start never has
            return OPEN if any(capable(r) for r in alternatives) else FALSE
        return (
            TRUE
            if _fate(formula.operand, valuation, position, evaluator, task, capable) == TRUE
            else OPEN
        )
    if isinstance(formula, ForAll) and not evaluator.check(formula, position, valuation):
        found = evaluator.explain(formula, position, valuation)
        value = found.valuation.get(formula.variable)
        if (
            value is not None
            and _fate(
                formula.body,
                {**valuation, formula.variable: value},
                position,
                evaluator,
                task,
                capable,
            )
            == FALSE
        ):
            return FALSE
    return OPEN


def _alternatives(observation, task):
    """The `RequiredReturn`s of `O ∃c. ...` with its disjunctions spread out, or None when one is not recognised."""
    if not isinstance(observation, Once) or not isinstance(observation.operand, Exists):
        return None
    quantifier = observation.operand
    choices = [
        list(term.operands) if isinstance(term, Or) else [term]
        for term in conjuncts(quantifier.body)
    ]
    count = 1
    for options in choices:
        count *= len(options)
    if count > ALTERNATIVES:
        return None
    out = []
    for picked in product(*choices):
        requirement = return_requirement(
            Once(Exists(quantifier.variable, And(tuple(picked)))), task
        )
        if requirement is None:
            return None
        out.append(requirement)
    return out
