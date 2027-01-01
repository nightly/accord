"""Canonical, typed concrete syntax for FO-LTL+P formulas."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from ..domain.model import Constant, Sorts, Variable
from .syntax import (
    BOTTOM,
    TOP,
    Always,
    And,
    Atom,
    BoundedAlways,
    BoundedEventually,
    BoundedOnce,
    BoundedUntil,
    Equals,
    Eventually,
    Exists,
    ForAll,
    Formula,
    Historically,
    Implies,
    Next,
    Not,
    Once,
    Or,
    Release,
    Since,
    Triggered,
    Until,
    WeakUntil,
    WeakYesterday,
    Yesterday,
)


class FormulaParseError(ValueError):
    """A concrete formula is not well formed."""


_TOKEN = re.compile(
    r"\s*(?:(?P<string>\"(?:\\.|[^\"\\])*\")|"
    r"(?P<bound><=)|(?P<number>[0-9]+)|(?P<arrow>->)|(?P<neq>!=)|(?P<ident>[A-Za-z_][A-Za-z0-9_]*)|"
    r"(?P<symbol>[()!,.:=&|]))"
)
_SORTS = frozenset((*Sorts.CORE, *Sorts.REFINEMENTS))


@dataclass(frozen=True, slots=True)
class _Token:
    kind: str
    value: str
    offset: int


def parse_formula(text: str) -> Formula:
    """Parse the canonical ASCII FO-LTL+P surface syntax."""

    parser = _Parser(text)
    formula = parser.formula()
    parser.expect("eof")
    return formula


def format_formula(formula: Formula) -> str:
    """Render a formula in the unambiguous syntax accepted by :func:`parse_formula`."""

    if formula == TOP:
        return "true"
    if formula == BOTTOM:
        return "false"
    if isinstance(formula, Atom):
        return f"{formula.predicate}({', '.join(_format_term(item) for item in formula.terms)})"
    if isinstance(formula, Equals):
        return f"({_format_term(formula.left)} = {_format_term(formula.right)})"
    if isinstance(formula, Not):
        return f"(! {format_formula(formula.operand)})"
    if isinstance(formula, And):
        return "(" + " & ".join(format_formula(item) for item in formula.operands) + ")"
    if isinstance(formula, Or):
        return "(" + " | ".join(format_formula(item) for item in formula.operands) + ")"
    if isinstance(formula, Implies):
        return f"({format_formula(formula.premise)} -> {format_formula(formula.consequence)})"
    if isinstance(formula, (BoundedEventually, BoundedAlways, BoundedOnce)):
        op = {BoundedEventually: "F", BoundedAlways: "G", BoundedOnce: "O"}[type(formula)]
        return f"({op}<={formula.bound} {format_formula(formula.operand)})"
    if isinstance(formula, BoundedUntil):
        return (
            f"({format_formula(formula.left)} U<={formula.bound} {format_formula(formula.right)})"
        )
    unary = {
        Next: "X",
        Eventually: "F",
        Always: "G",
        Yesterday: "Y",
        WeakYesterday: "Z",
        Once: "O",
        Historically: "H",
    }
    for kind, operator in unary.items():
        if isinstance(formula, kind):
            return f"({operator} {format_formula(formula.operand)})"
    binary = {Until: "U", Release: "R", Since: "S", WeakUntil: "W", Triggered: "T"}
    for kind, operator in binary.items():
        if isinstance(formula, kind):
            return f"({format_formula(formula.left)} {operator} {format_formula(formula.right)})"
    if isinstance(formula, (ForAll, Exists)):
        quantifier = "forall" if isinstance(formula, ForAll) else "exists"
        return (
            f"({quantifier} {formula.variable.name}:{formula.variable.sort}. "
            f"{format_formula(formula.body)})"
        )
    raise TypeError(f"cannot format {type(formula).__name__}")


def _format_term(term: Constant | Variable) -> str:
    if isinstance(term, Variable):
        return term.name
    return f"{term.sort}({json.dumps(term.value, ensure_ascii=False)})"


class _Parser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens = self._tokenize(text)
        self.index = 0
        self.bound: list[dict[str, Variable]] = [{}]

    @staticmethod
    def _tokenize(text: str) -> tuple[_Token, ...]:
        tokens: list[_Token] = []
        position = 0
        while position < len(text):
            match = _TOKEN.match(text, position)
            if match is None:
                if text[position:].isspace():
                    position = len(text)
                    break
                raise FormulaParseError(
                    f"unexpected character at offset {position}: {text[position : position + 12]!r}"
                )
            kind = next(name for name, value in match.groupdict().items() if value is not None)
            tokens.append(_Token(kind, match.group(kind), position))
            position = match.end()
        tokens.append(_Token("eof", "", len(text)))
        return tuple(tokens)

    @property
    def current(self) -> _Token:
        return self.tokens[self.index]

    def accept(self, value: str) -> bool:
        if self.current.value != value and self.current.kind != value:
            return False
        self.index += 1
        return True

    def expect(self, value: str) -> _Token:
        token = self.current
        if not self.accept(value):
            raise FormulaParseError(
                f"expected {value!r} at offset {token.offset}, found {token.value!r}"
            )
        return token

    def formula(self) -> Formula:
        return self.implication()

    def implication(self) -> Formula:
        left = self.disjunction()
        if self.accept("->"):
            return Implies(left, self.implication())
        return left

    def disjunction(self) -> Formula:
        items = [self.conjunction()]
        while self.accept("|"):
            items.append(self.conjunction())
        return items[0] if len(items) == 1 else Or(tuple(items))

    def conjunction(self) -> Formula:
        items = [self.temporal_binary()]
        while self.accept("&"):
            items.append(self.temporal_binary())
        return items[0] if len(items) == 1 else And(tuple(items))

    def temporal_binary(self) -> Formula:
        left = self.unary()
        operators = {"U": Until, "R": Release, "S": Since, "W": WeakUntil, "T": Triggered}
        if self.current.value in operators:
            operator = operators[self.current.value]
            self.index += 1
            if self.accept("<="):
                if operator is not Until:
                    raise FormulaParseError("only U supports a binary bound")
                bound = int(self.expect("number").value)
                return BoundedUntil(left, self.temporal_binary(), bound)
            return operator(left, self.temporal_binary())
        return left

    def unary(self) -> Formula:
        operators = {
            "!": Not,
            "X": Next,
            "F": Eventually,
            "G": Always,
            "Y": Yesterday,
            "Z": WeakYesterday,
            "O": Once,
            "H": Historically,
        }
        if self.current.value in operators:
            operator = operators[self.current.value]
            self.index += 1
            if self.accept("<="):
                bounded = {Eventually: BoundedEventually, Always: BoundedAlways, Once: BoundedOnce}
                if operator not in bounded:
                    raise FormulaParseError("only F/G/O support a unary bound")
                bound = int(self.expect("number").value)
                return bounded[operator](self.unary(), bound)
            return operator(self.unary())
        if self.current.value in {"forall", "exists"}:
            return self.quantified()
        return self.primary()

    def quantified(self) -> Formula:
        quantifier = self.current.value
        self.index += 1
        name = self.expect("ident").value
        self.expect(":")
        sort = self.expect("ident").value
        if sort not in _SORTS:
            raise FormulaParseError(f"unknown sort {sort!r}")
        self.expect(".")
        variable = Variable(name, sort)
        self.bound.append({**self.bound[-1], name: variable})
        try:
            body = self.formula()
        finally:
            self.bound.pop()
        return ForAll(variable, body) if quantifier == "forall" else Exists(variable, body)

    def primary(self) -> Formula:
        if self.accept("("):
            formula = self.formula()
            self.expect(")")
            return formula
        if self.accept("true"):
            return TOP
        if self.accept("false"):
            return BOTTOM
        if self.current.kind != "ident":
            raise FormulaParseError(
                f"expected formula at offset {self.current.offset}, found {self.current.value!r}"
            )
        name = self.current.value
        if self.tokens[self.index + 1].value in {"=", "!="}:
            left = self.term()
            return self.equality_tail(left)
        if name in _SORTS:
            left = self.term()
            return self.equality_tail(left)
        self.index += 1
        self.expect("(")
        terms: list[Constant | Variable] = []
        if not self.accept(")"):
            terms.append(self.term())
            while self.accept(","):
                terms.append(self.term())
            self.expect(")")
        return Atom(name, tuple(terms))

    def equality_tail(self, left: Constant | Variable) -> Formula:
        negated = self.accept("!=")
        if not negated:
            self.expect("=")
        result: Formula = Equals(left, self.term())
        return Not(result) if negated else result

    def term(self) -> Constant | Variable:
        name = self.expect("ident").value
        variable = self.bound[-1].get(name)
        if variable is not None and self.current.value != "(":
            return variable
        if name not in _SORTS:
            raise FormulaParseError(f"unbound variable or unknown sort constructor {name!r}")
        self.expect("(")
        token = self.expect("string")
        self.expect(")")
        return Constant(name, json.loads(token.value))
