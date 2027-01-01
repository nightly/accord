"""Diagnostic identities on the generic derivative's Boolean/temporal tree."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

from .closed_tail import children
from .syntax import Formula, substitute


@dataclass(frozen=True)
class Origin:
    source_path: tuple[int, ...]
    activation_position: int
    bindings: tuple = ()
    activation_event_id: str | None = None


@dataclass(frozen=True)
class ContinuationNode:
    formula: Formula
    origin: Origin
    children: tuple[ContinuationNode, ...] = ()


@dataclass(frozen=True)
class OriginChange:
    origin: Origin
    status: str
    before: Formula
    after: Formula


def source_tree(formula, path=(), position=-1, bindings=()):
    if not path and position == -1 and not bindings:
        return _root_tree(formula)
    return _build_tree(formula, path, position, bindings)


@lru_cache(maxsize=4096)
def _root_tree(formula):
    """A formula's unactivated tree, shared."""
    return _build_tree(formula, (), -1, ())


def _build_tree(formula, path, position, bindings):
    return ContinuationNode(
        formula,
        Origin(path, position, bindings),
        tuple(
            _build_tree(child, path + (i,), position, bindings)
            for i, child in enumerate(children(formula))
        ),
    )


def bind(node, bindings):
    return ContinuationNode(
        substitute(node.formula, bindings),
        replace(node.origin, bindings=node.origin.bindings + tuple(bindings.items())),
        tuple(bind(child, bindings) for child in node.children),
    )


class DeferredDerivative:
    """A recoverable diagnostic edge."""

    def __init__(self, formula, previous, trace, interpretation, context):
        self.formula = formula
        self.previous = previous
        self.trace = trace
        self.interpretation = interpretation
        self.context = context
        self._resolved = None

    def resolve(self):
        from .incremental import IncrementalEvaluator
        from .progression import _derive

        pending, item = [], self
        while isinstance(item, DeferredDerivative) and item._resolved is None:
            pending.append(item)
            item = item.previous
        node = item._resolved.node if isinstance(item, DeferredDerivative) else item
        for item in reversed(pending):
            event = item.trace.events[-1]
            evaluator = IncrementalEvaluator(
                item.trace,
                item.interpretation,
                index=item.context.index.step(
                    event, item.trace.configured_constants, item.interpretation
                ),
                past=item.context.past,
            )
            item._resolved = _derive(
                node.formula if node else item.formula, evaluator, len(item.trace) - 1, node
            )
            node = item._resolved.node
        return self._resolved


class DeferredSequence:
    """Read-only diagnostics materialized only when a consumer requests them."""

    def __init__(self, produce):
        self.produce = produce
        self._value = None

    def value(self):
        if self._value is None:
            self._value = tuple(self.produce())
        return self._value

    def __iter__(self):
        return iter(self.value())

    def __len__(self):
        return len(self.value())

    def __getitem__(self, key):
        return self.value()[key]

    def __add__(self, other):
        return self.value() + tuple(other)
