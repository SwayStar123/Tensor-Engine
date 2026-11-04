"""Planted wrong exponents: the gate's power. A mutant shifts one primitive kind's forward, backward or delta rule by
a fixed exponent along one axis, for every op of that kind.

Under a mutant the network executed is the parameterization the mutated derivation renders and the predictions are
the mutated derivation's: what a buggy engine would ship and claim, so the planted error is observable wherever it
changes a prediction or a rendered rule (a misread scale the solver compensates for moves the executed network instead).
A mutant that changes neither is absorbed (unobservable at this graph, optimizer and axis); one the engine refuses to
derive is rejected. Both are counted, with the reason, never dropped.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from functools import partial

from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Mono
from tensor_engine.model_zoo.models import deep_transformer, mlp, transformer
from tensor_engine.parameterize import parameterize
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.solve import derive_for

from . import gate as gate_module

RULES = ("forward", "backward", "delta")
EXECUTED = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")


@dataclass(frozen=True)
class Mutant:
    kind: str
    rule: str
    offset: Fraction
    axis: str = "width"

    def __str__(self) -> str:
        return f"{self.kind}.{self.rule}{'+' if self.offset > 0 else ''}{self.offset}@{self.axis}"


@contextmanager
def planted(mutant: Mutant):
    """Every term (forward, delta) or input gradient (backward) of ``mutant.kind``'s rule times axis^offset, on the
    registered primitive instance; restored on exit."""
    if mutant.rule not in RULES:
        raise ValueError(f"unknown rule {mutant.rule!r} (one of {RULES})")
    primitive = PRIMITIVES[mutant.kind]
    if mutant.rule in vars(primitive):
        raise RuntimeError(f"{mutant.kind}.{mutant.rule} is already planted")
    original = getattr(primitive, mutant.rule)
    shift = Mono.of(**{mutant.axis: mutant.offset})

    def shifted(*args, **kwargs):
        return [None if term is None else term + shift for term in original(*args, **kwargs)]
    object.__setattr__(primitive, mutant.rule, shifted)
    try:
        yield
    finally:
        object.__delattr__(primitive, mutant.rule)


def _predictions(d, optimizer) -> dict:
    """Everything a mutant can change that the executed network or the gate reads: per tensor its forward, gradient and
    change exponents, per parameter its rendered (executed) rule."""
    rules = parameterize(d, optimizer)
    out = {("forward", n): m for n, m in d.forward.items()}
    out |= {("grad", n): m for n, m in d.grad.items()}
    out |= {("delta", n): m for n, m in d.delta.items()}
    out |= {("param", n): (d.params[n].grad, tuple(getattr(r, f) for f in EXECUTED)) for n, r in rules.items()}
    return out


def footprint(graph, before: dict, after: dict) -> set[str]:
    """Names a mutant can show at: those whose prediction or rendered rule changed, and every tensor downstream of a
    parameter whose rule changed (its executed scale moves even where the prediction does not)."""
    changed = {key for key in before.keys() | after.keys() if before.get(key) != after.get(key)}
    names = {name for _, name in changed}
    moved = {name for quantity, name in changed if quantity == "param"}
    for op in graph.ops:            # graph order: inputs before outputs
        if (op.param is not None and op.param.name in moved) or any(t.name in names for t in op.inputs):
            names.add(op.output.name)
    return names


def at_op(graph, mutant: Mutant) -> set[str]:
    """The names of the mutated ops themselves: their outputs and parameters, and for a backward mutant their inputs
    (whose gradients the rule sets)."""
    names = set()
    for op in graph.ops:
        if op.kind == mutant.kind:
            names.add(op.output.name)
            names |= {op.param.name} if op.param is not None else set()
            names |= {t.name for t in op.inputs} if mutant.rule == "backward" else set()
    return names


@dataclass(frozen=True)
class Recovery:
    mutant: Mutant
    run: str
    outcome: str
    mismatches: tuple[str, ...] = ()        # the gate's mismatch rows
    at_footprint: bool = False              # a mismatch is on a name the mutant changed (`footprint`)
    at_op: bool = False                     # a mismatch is at a mutated op (`at_op`)
    reason: str = ""
    stats: tuple = ()                       # the measured trusted `gate.SlopeStat`s (re-judged at another band)


def _rejected(mutant: Mutant, run: gate_module.Run, error: Exception) -> Recovery:
    return Recovery(mutant, run.name, "rejected", reason=f"{type(error).__name__}: {error}"[:300])


def recover(mutant: Mutant, run: gate_module.Run, gate: gate_module.Gate) -> Recovery:
    """Plant ``mutant``, derive, and judge ``run``'s executed network with ``gate``."""
    graph, optimizer = run.graph(), gate_module.OPTIMIZERS[run.optimizer]
    options = {"init_independent_of": run.kwargs.get("init_independent_of", ("depth",))}
    before = _predictions(derive_for(graph, optimizer, **options), optimizer)
    with planted(mutant):
        try:
            after = _predictions(derive_for(graph, optimizer, **options), optimizer)
        except RuntimeError as error:   # the engine's refusal (DerivationError, a failed rule check) is the outcome
            return _rejected(mutant, run, error)
        if after == before:
            return Recovery(mutant, run.name, "absorbed", reason="no prediction or rendered rule changed")
        try:
            stats = tuple(run.trusted_slopes())
        except DerivationError as error:    # e.g. the gradient-scale re-derivation the comparison reads
            return _rejected(mutant, run, error)
    bad = [v for v in gate.judge(stats) if v.verdict == "mismatch"]
    where, mutated = footprint(graph, before, after), at_op(graph, mutant)
    return Recovery(mutant, run.name, "recovered" if bad else "missed", tuple(map(str, bad)),
                    any(v.name in where for v in bad), any(v.name in mutated for v in bad),
                    f"footprint {sorted(where)}", stats)


HALF = Fraction(1, 2)
_TRANSFORMER = {"vocab": 512, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 64}
_MEASURE = {"ratios": (1, 2, 4, 8), "seeds": gate_module.CASE_SEEDS}
# (name, graph, axis, the kinds planted on it, `gate.slopes` kwargs, documented deviations as `Run.expected`). The
# head's per-step change approaches its limit only from below at these widths (tests/test_conformance.py,
# test_transformer_width). No sequence-axis config: at init with random targets the position sums of the gradients
# are incoherent, so the unmutated derivation's training-scale changes already fail along seq (findings 2026-11-04).
CONFIGS = (
    ("mlp", mlp, "width", ("act", "linear", "bias"),
     {**_MEASURE, "base": {"in": 32, "hidden": 64, "out": 32}, "batch": 4, "seq": 4}, frozenset()),
    ("transformer_glu", partial(transformer, glu=True), "width", ("norm", "softmax", "attend", "add", "mul", "contract"),
     {**_MEASURE, "base": _TRANSFORMER, "batch": 2, "seq": 4, "gradient_scale": "init"},
     frozenset({("delta", "unembed")})),
    ("deep_transformer", deep_transformer, "width", ("residual", "stream"),
     {**_MEASURE, "base": _TRANSFORMER, "base_depth": {"stream": 2}, "batch": 2, "seq": 4, "gradient_scale": "init"},
     frozenset({("delta", "unembed")})),
)
PLANT_OPTIMIZERS = ("sgd", "adam", "muon")


def planted_set():
    """Every (config, optimizer, mutant) of `CONFIGS`: each kind's three rules at +-1/2 along the config's axis, under
    SGD, Adam and Muon."""
    for name, _, axis, kinds, _, _ in CONFIGS:
        for opt in PLANT_OPTIMIZERS:
            for kind in kinds:
                for rule in RULES:
                    for offset in (HALF, -HALF):
                        yield name, opt, Mutant(kind, rule, offset, axis)


def config(name: str, optimizer: str) -> gate_module.Run:
    """The config ``name`` of `CONFIGS` under ``optimizer`` (a `gate.OPTIMIZERS` name)."""
    _, graph, axis, _, kwargs, expected = next(c for c in CONFIGS if c[0] == name)
    return gate_module.Run(name, axis, optimizer, graph, kwargs, expected)


def power(recoveries) -> tuple[int, int, tuple[float, float]]:
    """(recovered, observable, its Clopper-Pearson interval): observable are the mutants neither absorbed nor
    rejected."""
    outcomes = [r.outcome for r in recoveries]
    k, n = outcomes.count("recovered"), outcomes.count("recovered") + outcomes.count("missed")
    return k, n, gate_module.clopper_pearson(k, n)
