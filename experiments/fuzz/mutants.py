"""Planted wrong exponents: the gate's power. A mutant shifts one primitive kind's forward, backward or delta rule by
a fixed exponent along one axis, for every op of that kind.

Under a mutant the network executed is the parameterization the mutated derivation renders and the predictions are
the mutated derivation's: what a buggy engine would ship and claim, so the planted error is observable wherever it
changes a prediction or a rendered rule (a misread scale the solver compensates for moves the executed network instead).
A mutant that changes neither is absorbed (unobservable at this graph, optimizer and axis); one the engine refuses to
derive is rejected. Both are counted, with the reason, never dropped. A mutant is recovered only if the gate fires at
its `footprint` on a row the unmutated run does not fire on (`baseline`); a fire elsewhere is a miss (counted
separately).

``python -m experiments.fuzz.mutants [--offsets 1/2,1/4] [--workers N] [--out results/fuzz/gate/power.json]`` runs
`planted_set` and
writes the power per offset with its Clopper-Pearson interval.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import traceback
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from tensor_engine import primitives
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Mono
from tensor_engine.graph import Graph, along_scale
from tensor_engine.model_zoo.models import deep_transformer, mlp, transformer
from tensor_engine.parameterization import parameterize
from tensor_engine.solve import derive_for

from . import gate as gate_module
from .graphs import OPTIMIZERS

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
    registered primitive instance; restored on exit. On a `Graph.along` copy the shift is mapped as the copy's scales
    are, so the mutated rule commutes with it as a real rule does (`solve._reach` re-runs the sweep on a ray)."""
    if mutant.rule not in RULES:
        raise ValueError(f"unknown rule {mutant.rule!r} (one of {RULES})")
    primitive = primitives.PRIMITIVES[mutant.kind]
    if mutant.rule in vars(primitive):
        raise ValueError(f"{mutant.kind}.{mutant.rule} is already planted")
    original, original_along = getattr(primitive, mutant.rule), Graph.along
    shift = Mono.of(**{mutant.axis: mutant.offset})
    copies, mapped = [], {}         # the copies are kept alive, so their ops' ids stay unique

    def along(graph, rates, axis="t"):
        g = original_along(graph, rates, axis)
        copies.append(g)
        mapped.update({id(op): along_scale(shift, rates, axis) for op in g.ops})
        return g

    def shifted(op, *args, **kwargs):
        s = mapped.get(id(op), shift)
        return [None if term is None else term + s for term in original(op, *args, **kwargs)]
    object.__setattr__(primitive, mutant.rule, shifted)
    Graph.along = along
    try:
        yield
    finally:
        object.__delattr__(primitive, mutant.rule)
        Graph.along = original_along


def _predictions(d, optimizer) -> dict:
    """Everything a mutant can change that the executed network or the gate reads: per tensor its forward, gradient and
    change exponents, per parameter its rendered (executed) rule."""
    rules = parameterize(d, optimizer)
    out = {("forward", n): m for n, m in d.forward.items()}
    out |= {("grad", n): m for n, m in d.grad.items()}
    out |= {("delta", n): m for n, m in d.delta.items()}
    out |= {("param", n): (d.params[n].grad if n in d.params else None, tuple(getattr(r, f) for f in EXECUTED))
            for n, r in rules.items()}     # a rendered rule of a parameter the derivation dropped has no gradient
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
    outcome: str                            # recovered, missed, absorbed or rejected
    fired: tuple[str, ...] = ()             # the gate's firing rows (`gate.FIRES`), at the footprint or not
    at_op: bool = False                     # a fire is at a mutated op (`at_op`)
    reason: str = ""
    stats: tuple = ()                       # the measured trusted `gate.SlopeStat`s (sequential at the judging gate)


def _refusal(error: Exception) -> bool:
    """Whether ``error`` is the engine refusing a mutated rule: a `DerivationError`, or the plain RuntimeError of a
    primitive's rule check (`primitives.check_forward_homogeneity`)."""
    origin = traceback.extract_tb(error.__traceback__)[-1].filename
    return isinstance(error, DerivationError) or (type(error) is RuntimeError and origin == primitives.__file__)


def _rejected(mutant: Mutant, run: gate_module.Run, error: Exception) -> Recovery:
    if not _refusal(error):
        raise error
    return Recovery(mutant, run.name, "rejected", reason=f"{type(error).__name__}: {error}"[:300])


def _key(v: gate_module.Verdict) -> tuple[str, str, int]:
    return v.quantity, v.name, v.step


def baseline(run: gate_module.Run, gate: gate_module.Gate) -> frozenset:
    """The rows the unmutated ``run`` fires on under ``gate``: a mutant's fire there is no evidence of it."""
    return frozenset(_key(v) for v in gate.judge(run.trusted_slopes(gate)) if v.verdict in gate_module.FIRES)


def recover(mutant: Mutant, run: gate_module.Run, gate: gate_module.Gate, unmutated: frozenset) -> Recovery:
    """Plant ``mutant``, derive, and judge ``run``'s executed network with ``gate``; ``unmutated``: its `baseline`."""
    graph, optimizer = run.graph(), OPTIMIZERS[run.optimizer]
    options = {"init_independent_of": run.kwargs.get("init_independent_of", ("depth",))}
    before = _predictions(derive_for(graph, optimizer, **options), optimizer)
    with planted(mutant):
        try:
            after = _predictions(derive_for(graph, optimizer, **options), optimizer)
        except RuntimeError as error:
            return _rejected(mutant, run, error)
        if after == before:
            return Recovery(mutant, run.name, "absorbed", reason="no prediction or rendered rule changed")
        try:
            stats = tuple(run.trusted_slopes(gate))
        except RuntimeError as error:   # e.g. the gradient-scale re-derivation the comparison reads
            return _rejected(mutant, run, error)
    bad = [v for v in gate.judge(stats) if v.verdict in gate_module.FIRES]
    where, mutated = footprint(graph, before, after), at_op(graph, mutant)
    evidence = [v for v in bad if v.name in where and _key(v) not in unmutated]
    return Recovery(mutant, run.name, "recovered" if evidence else "missed",
                    tuple(map(str, bad)), any(v.name in mutated for v in bad), f"footprint {sorted(where)}", stats)


HALF = Fraction(1, 2)
QUARTER = Fraction(1, 4)
DETECTION = 0.5         # an offset is detected when its power's Clopper-Pearson lower bound reaches this
_TRANSFORMER = {"vocab": 512, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 64}
_MEASURE = {"ratios": gate_module.extended((1, 2, 4))}
# (name, graph, axis, the kinds planted on it, `gate.slopes` kwargs, documented deviations as `Run.expected`). The
# head's per-step change approaches its limit only from below at these widths (tests/test_conformance.py,
# test_transformer_width). No sequence-axis config: at init with random targets the position sums of the gradients
# are incoherent, so the unmutated derivation's training-scale changes already fail along seq (findings 2026-11-04).
CONFIGS = (
    ("mlp", mlp, "width", ("act", "linear", "bias"),
     {**_MEASURE, "base": {"in": 32, "hidden": 64, "out": 32}, "batch": 4, "seq": 4}, frozenset()),
    ("transformer_glu", partial(transformer, glu=True), "width",
     ("norm", "softmax", "attend", "add", "mul", "contract"),
     {**_MEASURE, "base": _TRANSFORMER, "batch": 2, "seq": 4, "gradient_scale": "init"},
     frozenset({("delta", "unembed")})),
    ("deep_transformer", deep_transformer, "width", ("residual", "stream"),
     {**_MEASURE, "base": _TRANSFORMER, "base_depth": {"stream": 2}, "batch": 2, "seq": 4, "gradient_scale": "init"},
     frozenset({("delta", "unembed")})),
)
PLANT_OPTIMIZERS = ("sgd", "adam", "muon")


def planted_set(offsets=(HALF, QUARTER)):
    """Every (config, optimizer, mutant) of `CONFIGS`: each kind's three rules at +-each of ``offsets`` along the
    config's axis, under SGD, Adam and Muon."""
    for name, _, axis, kinds, _, _ in CONFIGS:
        for opt in PLANT_OPTIMIZERS:
            for kind in kinds:
                for rule in RULES:
                    for offset in offsets:
                        for signed in (offset, -offset):
                            yield name, opt, Mutant(kind, rule, signed, axis)


def config(name: str, optimizer: str) -> gate_module.Run:
    """The config ``name`` of `CONFIGS` under ``optimizer`` (a `graphs.OPTIMIZERS` name)."""
    _, graph, axis, _, kwargs, expected = next(c for c in CONFIGS if c[0] == name)
    return gate_module.Run(name, axis, optimizer, graph, kwargs, expected)


def power(recoveries) -> tuple[int, int, tuple[float, float]]:
    """(recovered, observable, its Clopper-Pearson interval): observable are the mutants neither absorbed nor
    rejected."""
    outcomes = Counter(r.outcome for r in recoveries)
    k, n = outcomes["recovered"], outcomes["recovered"] + outcomes["missed"]
    return k, n, gate_module.clopper_pearson(k, n)


def summary(recoveries) -> dict:
    """Per |offset|: the outcome counts, the misses that fired off the footprint, and the power; and the detection
    limit, the smallest |offset| whose power's lower bound reaches `DETECTION` (None if none does)."""
    by_offset: dict[Fraction, list[Recovery]] = {}
    for r in recoveries:
        by_offset.setdefault(abs(r.mutant.offset), []).append(r)
    out = {}
    for offset, rs in sorted(by_offset.items()):
        k, n, ci = power(rs)
        out[str(offset)] = {**Counter(r.outcome for r in rs), "fired_elsewhere": sum(
            r.outcome == "missed" and bool(r.fired) for r in rs), "power": k / n if n else None, "ci": ci}
    detected = [offset for offset, rs in by_offset.items() if power(rs)[1] and power(rs)[2][0] >= DETECTION]
    return {"offsets": out, "detection_limit": str(min(detected)) if detected else None}


def _baseline(task) -> frozenset:
    torch.set_num_threads(1)
    return baseline(config(*task), gate_module.CALIBRATED)


def _recover(task) -> Recovery:
    torch.set_num_threads(1)
    name, opt, mutant, unmutated = task
    return recover(mutant, config(name, opt), gate_module.CALIBRATED, unmutated)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="planted-mutant power of the calibrated gate")
    parser.add_argument("--offsets", default="1/2,1/4", help="comma-separated |offset|s")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("results/fuzz/gate/power.json"))
    args = parser.parse_args(argv)
    gate = gate_module.CALIBRATED
    planted = list(planted_set(tuple(Fraction(o) for o in args.offsets.split(","))))
    recoveries = []
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        runs = sorted({(name, opt) for name, opt, _ in planted})
        baselines = dict(zip(runs, pool.map(_baseline, runs)))
        for r in pool.imap(_recover, [(name, opt, m, baselines[name, opt]) for name, opt, m in planted]):
            recoveries.append(r)
            print(f"{r.run} {r.mutant}: {r.outcome}", flush=True)
    result = {"gate": {"tolerance": gate.tolerance, "provenance": gate.provenance}, **summary(recoveries),
              "unmutated_fires": {f"{name}/{opt}": sorted(map(list, b)) for (name, opt), b in baselines.items()},
              "mutants": [{"run": r.run, "mutant": str(r.mutant), "outcome": r.outcome, "at_op": r.at_op,
                           "fired": r.fired, "reason": r.reason} for r in recoveries]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("offsets", "detection_limit")}, indent=1))


if __name__ == "__main__":
    main()
