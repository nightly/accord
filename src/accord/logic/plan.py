"""Compiled continuation plans: shared control, binding relations, and staged memory."""

from dataclasses import replace

from ..domain import PredicateKind
from .compiler import Certificate, NodePool, analyze
from .progression import (
    canonicalize_progression,
    certify_progression_program,
)
from .provenance import source_tree
from .state import ContinuationState, GeneratorPlan
from .syntax import (
    Always,
    And,
    Atom,
    Exists,
    ForAll,
    Implies,
    children,
    is_past_formula,
)
from .tableau import SolverLimits, TemporalSolver
from .verdict import Verdict, VerdictResult


class CompiledPlan:
    def __init__(self, rule_id, formula, signature, task=None, *, limits=None, settlement=True):
        self.program = certify_progression_program(rule_id, formula, signature, task)
        self.rule_id, self.formula, self.signature, self.task = rule_id, formula, signature, task
        self.closure = self.program.closure
        self.profile = analyze(formula)
        self.pool = NodePool()
        self.root = self.pool.intern(canonicalize_progression(formula))
        self.solver = TemporalSolver(limits or SolverLimits())
        self.use_solver = settlement
        self.generators = []
        self._watch_cache = {}
        self.certificates = []
        remainder = []

        def compile_part(part, path=()):
            if isinstance(part, And):
                for i, child in enumerate(part.operands):
                    compile_part(child, path + (i,))
            elif not self._relational(part, path):
                remainder.append(part)

        compile_part(formula)
        self.generators = tuple(self.generators)
        self.remainder = canonicalize_progression(And(tuple(remainder)))
        self.root = self.pool.intern(
            canonicalize_progression(
                And(tuple(g.source for g in self.generators) + (self.remainder,))
            )
        )

        # Arbitrary zero-arity EVENT valuations are realizable: they mention no
        # lifecycle objects and cannot violate Trace's call/task constraints.
        def free_alphabet(node):
            if isinstance(node, Atom):
                return (
                    not node.terms
                    and node.predicate not in {"Start", "Return", "Fail", "BeginTask", "EndTask"}
                    and not node.predicate.startswith(("Arg_", "Result_"))
                    and signature.get(node.predicate).kind is PredicateKind.EVENT
                )
            if isinstance(node, (ForAll, Exists)) or (
                is_past_formula(node) and children(node) and not isinstance(node, (And,))
            ):
                # Boolean connectives are handled below; past memory needs a
                # separate realizability proof, so never certify it here.
                from .syntax import PAST, Equals

                if isinstance(node, (ForAll, Exists, Equals, *PAST)):
                    return False
            return all(free_alphabet(c) for c in children(node))

        from .syntax import PAST, Equals

        def has_excluded(node):
            return isinstance(node, (Equals, ForAll, Exists, *PAST)) or any(
                has_excluded(c) for c in children(node)
            )

        self.exact = settlement and not has_excluded(formula) and free_alphabet(formula)
        if self.exact:
            # Discharge both initial queries before advertising this capability.
            self.solver.satisfiable(formula)
            from .syntax import Not

            self.solver.satisfiable(Not(formula))
            self.certificates.append(
                Certificate("free_event_alphabet_v1", ("zero-arity independent event predicates",))
            )
        if self.closure.certified:
            self.certificates.append(Certificate(self.closure.profile, self.closure.evidence))
        from .strategies import DagExecutor, PlanCost, compile_automaton, strategy_name

        self.executor = DagExecutor(self.pool)
        self.automaton = None
        try:
            self.executor.dependencies(self.root)
            self.dag_supported = not self.generators
        except ValueError:
            self.dag_supported = False
        if (
            self.exact
            and not self.generators
            and self.profile.classes & {"safety", "cosafety", "obligation"}
        ):
            self.automaton = compile_automaton(self.root, self.executor, self.solver)
        self.strategy = strategy_name(self.profile, bool(self.generators), self.automaton)
        self.cost = PlanCost(
            len(self.pool.nodes),
            int(self.profile.history_evaluable),
            sum(self._watch_atoms(g.response) is not None for g in self.generators),
            sum(self._watch_atoms(g.response) is None for g in self.generators),
            2 * int(self.use_solver and self.automaton is None),
        )
        self.estimated_cost = self.cost.estimate
        self.selection_reason = f"{self.strategy}: {self.cost}"
        self._certify_capabilities()

    def _certify_capabilities(self):
        import hashlib
        import json

        from ..runtime.monitor import (
            MonitorCapabilities,
            SafetyInvariantChecker,
            SpawnedResponseChecker,
            _is_task_completion_eventuality,
        )
        from .compiler import fingerprint, value_key
        from .syntax import Not, atom

        bad_exact = good_exact = self.exact
        self.quiescent_invariant = False
        self.quiescent_dual = False
        for checker in (SafetyInvariantChecker(), SpawnedResponseChecker()):
            try:
                _, known = checker.certify(self.rule_id, self.formula, self.task, self.signature)
            except (TypeError, ValueError):
                continue
            bad_exact |= known.bad_exact
            if isinstance(checker, SafetyInvariantChecker) and known.closure_exact:
                self.quiescent_invariant = True
                if not self.closure.certified:
                    from .closed_tail import TailCertificate

                    self.closure = TailCertificate(
                        "task_quiescent_invariant_v2",
                        (
                            "certified G(history) with a necessary task-local quiescent guard",
                            "after closure every guard is false; no new violation is possible",
                        ),
                    )
                    self.program = replace(self.program, closure=self.closure)
                    self.certificates.append(
                        Certificate(self.closure.profile, self.closure.evidence)
                    )
            self.certificates.append(
                Certificate(
                    "compiled_refines_" + checker.kind.value + "_v2",
                    (
                        "same event derivative and task-local closure contract",
                        "relational denotation preserves the certified continuation",
                    ),
                    guarantees=frozenset({"bad_exact"}),
                )
            )
        if isinstance(self.formula, Not):
            try:
                _, known = SafetyInvariantChecker().certify(
                    self.rule_id, self.formula.operand, self.task, self.signature
                )
            except (TypeError, ValueError):
                pass
            else:
                from .closed_tail import TailCertificate

                good_exact |= known.bad_exact
                self.quiescent_dual = True
                self.closure = TailCertificate(
                    "task_quiescent_dual_v2",
                    (
                        "Good(Not invariant) iff Bad(invariant) under the same compatible tails",
                        "an unviolated quiescent invariant is true after closure",
                    ),
                )
                self.program = replace(self.program, closure=self.closure)
                self.certificates.append(
                    Certificate(
                        self.closure.profile,
                        self.closure.evidence,
                        guarantees=frozenset({"good_exact", "closure_exact"}),
                    )
                )
        if _is_task_completion_eventuality(self.formula, self.task):
            opening = Always(Implies(atom("BeginTask", self.task), self.formula))
            _, known = SpawnedResponseChecker().certify(
                self.rule_id, opening, self.task, self.signature
            )
            bad_exact |= known.bad_exact
            self.certificates.append(
                Certificate(
                    "compiled_task_opening_completion_v2",
                    (
                        "successful task completion requires task opening",
                        "opening-response and eventual completion have identical Bad prefixes in scope",
                    ),
                    guarantees=frozenset({"bad_exact"}),
                )
            )
        self._final_capabilities = MonitorCapabilities(
            True, good_exact, True, bad_exact, self.closure.certified
        )
        if self.quiescent_dual:
            self.strategy = "cosafety_quiescent_dual"
        elif self.quiescent_invariant and not self.generators:
            self.strategy = "history_invariant"
        self.selection_reason = f"{self.strategy}: {self.cost}"
        digest = hashlib.sha256(
            json.dumps(
                sorted(
                    (p.name, p.argument_sorts, p.kind.value)
                    for p in self.signature.predicates.values()
                )
            ).encode()
        ).hexdigest()
        scope = () if self.task is None else (self.task.sort, value_key(self.task.value))
        self.certificates = tuple(
            replace(
                c,
                formula_fingerprint=fingerprint(self.formula),
                signature_digest=digest,
                scope=scope,
                implementation="temporal_compiler_v2/" + self.strategy,
                guarantees=c.guarantees
                or (
                    frozenset({"good_exact", "bad_exact"})
                    if c.kind == "free_event_alphabet_v1"
                    else frozenset({"closure_exact"})
                    if c.kind == self.closure.profile
                    else frozenset()
                ),
            )
            for c in self.certificates
        )
        generator_certificates = (
            c for c in self.certificates if c.kind == "relational_generator_v1"
        )
        self.generators = tuple(
            replace(g, certificate=c)
            for g, c in zip(self.generators, generator_certificates, strict=True)
        )
        self.profile = replace(self.profile, certificates=self.certificates)

    def _relational(self, formula, path=()):
        if not isinstance(formula, Always):
            return
        body, variables = formula.operand, []
        while isinstance(body, ForAll):
            variables.append(body.variable)
            body = body.body
        if not isinstance(body, Implies) or not is_past_formula(body.premise):
            return

        def quantifiers(f):
            if is_past_formula(f):
                return False  # grounded outer bindings; inner historical domains stay local
            return isinstance(f, (ForAll, Exists)) or any(quantifiers(c) for c in children(f))

        if quantifiers(body.consequence):
            return

        def atoms(f):
            if isinstance(f, Atom) and self.signature.get(f.predicate).kind is PredicateKind.EVENT:
                return (f,)
            return tuple(a for c in f.operands for a in atoms(c)) if isinstance(f, And) else ()

        guards = atoms(body.premise)
        if variables and not set(variables) <= {t for a in guards for t in a.terms}:
            return
        certificate = Certificate(
            "relational_generator_v1",
            (
                "necessary current guards cover all universally bound variables",
                "response quantifiers are confined to history-evaluable leaves",
            ),
        )
        self.generators.append(
            GeneratorPlan(
                tuple(variables),
                formula.operand if variables else None,
                body.premise,
                body.consequence,
                formula,
                path,
                self.pool.intern(body.consequence),
                certificate,
            )
        )
        self.certificates.append(certificate)
        return True

    @property
    def capabilities(self):
        return self._final_capabilities

    def initial(self):
        result = self.solver.settle(self.formula) if self.exact else VerdictResult(Verdict.PENDING)
        return ContinuationState(
            self,
            self.root,
            provenance=None if bool(self.generators) else source_tree(self.formula),
            result=result,
        )
