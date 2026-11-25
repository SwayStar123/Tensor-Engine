"""Plants of the experiment scripts' own checks: provenance refusals, report gates and numerical self-checks."""
from __future__ import annotations

import dataclasses
import json
import math
import random
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import torch

import experiments.hf_pergroup as hp
import experiments.hf_transfer as h
from experiments import (coord_check_axes, coupled_optimum, coupled_widths, frontier_mhc_depth, hdit_transfer,
                         p06_jupiter, p37_checks, precision_lint, precision_stagnation, tp_engine_check)
from experiments.demos import kappa_check
from experiments.fuzz import gate, graphs, optimum, run
from experiments.hdit_jupiter import pin, stage
from experiments.release.coord import lack_of_fit_threshold
from tensor_engine import ADAM, MUON, derive_for, parameterize
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.exponents import Mono
from tensor_engine.formats import BF16
from tensor_engine.model_zoo.models import mlp
from tensor_engine.parameterization import MultiplierFree
from tensor_engine.sde import Undetermined
from tests.plants import Plant
from tests.plants.experiments import _fires, _quantities
from tests.test_fuzz_optim import synthetic
from tests.test_hf_pergroup import P, now, write_phase_a


def _tmp(call):
    """``call`` on a fresh directory."""
    with TemporaryDirectory() as root:
        return call(Path(root))


def _patched(target, name: str, value, call):
    with mock.patch.object(target, name, value):
        return call()


def _messages(start: str):
    """Reads a failure list as fired when a failure starts with ``start``."""
    return lambda failures: any(f.startswith(start) for f in failures)


# ---------------------------------------------------------------- provenance refusals

def _record(tree: str, settings: dict | None = None) -> dict:
    return {"settings": settings or {"steps": 1}, "code": {"tree": tree}}


TREE = h.tree_hash()


def _identity(root: Path, current: dict, stored: dict | None = None, runs: bool = False):
    if stored is not None:
        coupled_optimum.check_identity(root, stored)
    if runs:
        (root / "runs").mkdir(parents=True)
    return coupled_optimum.check_identity(root, current)


IDENTITY = {"commit": "a", "edits": "b", "steps": 1}
CONTROLS = {"arch": "mlp", "widths": [64, 128], "steps": 10, "seeds": 3, "grid": [-8, -7]}


def _pinned(root: Path, tree: str) -> str:
    (root / "pin.json").write_text(json.dumps({"tree": tree}))
    return pin.check(root)


def _unaccepted(root: Path, accepted: str | None) -> str | None:
    if accepted is not None:
        (root / "ACCEPT_SEEDS").write_text(accepted)
    return stage.unaccepted(root, {"seeds": 6, "delta": 0.05, "spread": 0.02}, [], lambda point: 0.0)


def _hdit_runs(*trees: str) -> dict:
    return {("engine", i): {(0, 1): {"code": {"tree": tree}}} for i, tree in enumerate(trees)}


@cache
def _phase_a() -> TemporaryDirectory:
    """Phase A on bowls whose engine proxy optimum is determined, and one whose engine optimum sits at the grid's edge
    (`tests/test_hf_pergroup.py`), kept for the session."""
    held = TemporaryDirectory()
    write_phase_a(Path(held.name) / "ok", "vit", P)
    write_phase_a(Path(held.name) / "edge", "vit", P, engine_land=lambda k, s: -k * h.LOG2_STEP)
    return held


def _inputs(base: str = "ok", model: str = "vit", p=P, source: str = "cifar", out: str | None = None) -> int:
    root = Path(_phase_a().name)
    return hp.check_inputs(model, p, now(source), root / (out or "out"), root / base)


VAL = {(j, s): 1.0 for j in range(-3, 14) for s in h.SEEDS}


def _fit(why: str | None, best: int | None) -> h.Fit:
    return h.Fit([-1, 0, 1], best, None, why, [None] * 3)


def _direction(why: str, best: int, *diverged: tuple) -> str | None:
    return hp.direction(_fit(why, best), {**VAL, **dict.fromkeys(diverged, math.inf)})


def _target(reading: str, fit: h.Fit, per_seed=(), diverged=()) -> str | None:
    """`target_reading` at floor 0.01, ``per_seed`` the gains (the frozen write's Δ or the vector's g)."""
    gains = {"mean": sum(per_seed) / len(per_seed) if per_seed else 0.0, "per_seed": list(per_seed), "min_j": -3}
    return hp.target_reading(hp.Target("vit", "write", 128, 0.01, reading), fit,
                             {**VAL, **dict.fromkeys(diverged, math.inf)}, gains, gains)


def _members(root: Path, saved: dict, current: dict) -> None:
    hp.roles_path(root, "vit").write_text(json.dumps(saved))
    return hp.check_members(root, "vit", current)


def _out(root: Path, p=P, source: str = "cifar") -> None:
    h._check_out(root, P, "vit", "cifar")
    return h._check_out(root, p, "vit", source)


@cache
def _rules(optimizer) -> dict:
    return parameterize(derive_for(mlp(2), optimizer), optimizer)


def _coupled_l2() -> dict:
    rules = _rules(ADAM)
    return {**rules, "W_h1": dataclasses.replace(rules["W_h1"], gradient_coupled_l2=True)}


# ---------------------------------------------------------------- report gates

def _decomposition(transposed: bool) -> None:
    gen = torch.Generator().manual_seed(0)
    x, comb, post, branch = (torch.randn(*shape, generator=gen) for shape in ((2, 4, 3), (2, 4, 4), (2, 4), (2, 3)))
    mixed = frontier_mhc_depth.stream_apply(comb.transpose(-1, -2) if transposed else comb, x)
    out = mixed + frontier_mhc_depth.branch_part(post, branch)
    return frontier_mhc_depth.check_decomposition([{"inp": (x,), "comb": comb, "post": post, "branch": branch,
                                                    "out": out}])


def _outcomes(fail: str | None):
    """`graphs.check` of a recipe that derives, its build or derivation crashing or refused (``fail``)."""
    def crash(*args, **kwargs):
        raise ZeroDivisionError("planted")

    def refuse(*args, **kwargs):
        raise graphs.RecipeError("planted")

    recipe = graphs.random_recipe(random.Random(13))
    patch = {"build": ("build", crash), "derive": ("derive_for", crash), "refused": ("build", refuse)}.get(fail)
    call = lambda: graphs.check(recipe, (ADAM,))  # noqa: E731
    return call() if patch is None else _patched(graphs, *patch, call)


def _crashed(outcomes) -> bool:
    return any(o.status == "crashed" for o in outcomes)


BAND = optimum.Band(((optimum.FUZZ_STEPS, 0.05), (optimum.SCALE_UP * optimum.FUZZ_STEPS, 0.01)))


def _trend(small: float, **small_kwargs) -> str | None:
    """The trend of a mismatch at the larger run, its smaller run's residual ``small``."""
    found = dataclasses.replace(synthetic(small, optimum.FUZZ_STEPS), **small_kwargs)
    return optimum.Comparison(found, synthetic(0.2, optimum.SCALE_UP * optimum.FUZZ_STEPS), BAND).trend


def _run_verdicts(offset: float) -> list:
    return run.verdicts({"stats": [run.encode_stat(s) for s in _quantities(offset)]}, gate.CALIBRATED)


def _kappa(offset: float | None):
    """`kappa_check.check` on one group whose limit is 1 +- 0.1 and whose executed kappa is ``offset`` errors away
    (None: the execution refused), beside a refused group."""
    limit = SimpleNamespace(kappa=1.0, se=0.01, error=0.1, bias=0.0, step_error=0.0, a_error=0.0, b_error=0.0,
                            stated=())

    def executed(*args, **kwargs):
        if offset is None:
            raise UnsupportedMeasurementError("planted")
        return SimpleNamespace(kappa=1.0 + offset * 0.1, se=0.001)

    with mock.patch.object(kappa_check, "first_steps",
                           lambda *args, **kwargs: {"g": limit, "refused": Undetermined("planted")}), \
            mock.patch.object(kappa_check, "executed", executed):
        return kappa_check.check("dense", [1], 4)


def _outside(result: dict) -> bool:
    return any(not e["inside"] for e in result["groups"]["g"]["executed"].values())


def _inside(result: dict) -> bool:
    return all(e.get("inside") is not False for e in result["groups"]["g"]["executed"].values())


def _tp(slowed: bool):
    """`tp_engine_check.check` on Adam's MLP, its hidden matrix's lr a width factor below the engine's if ``slowed``."""
    def wrong(d, o):
        rules = parameterize(d, o)
        return {**rules, "W_h1": dataclasses.replace(rules["W_h1"], lr=rules["W_h1"].lr + Mono.of(width=-1))}

    call = lambda: tp_engine_check.check("mlp", "adam", 2, 16, 64, 0)  # noqa: E731
    return _patched(tp_engine_check, "parameterize", wrong, call) if slowed else call()


def _real(result) -> bool:
    return any(row.kind == "real" for row in result[1])


@cache
def _measured():
    """`tests/test_precision_lint_executed.py`'s case."""
    setup = (lambda: mlp(2, biases=False), {"in": 32, "hidden": 32, "out": 16}, {})
    return precision_lint.measure("mlp", "adam", "mup", (BF16,), range(3), LINT_WIDTHS, setup)


LINT_WIDTHS = (1, 4, 16)


def _stagnation(param: str | None = None, key: str = "", by_width=lambda w, v: v):
    """`check_stagnation` with ``param``'s ``key`` moved to ``by_width(width, value)``."""
    d, rows, _ = _measured()
    rows = [{**r, key: by_width(r["width"], r[key])} if r["param"] == param else r for r in rows]
    return precision_lint.check_stagnation("mlp", rows, d, ADAM, MultiplierFree(), BF16, LINT_WIDTHS)


def _range(row: tuple | None = None, by_width=lambda w, v: v, drop: bool = False):
    """`check_range` with ``row``'s rms moved to ``by_width(width, value)`` (or its rows dropped)."""
    d, _, rows = _measured()
    rows = [r for r in rows if not (drop and tuple(r["row"]) == row)]
    rows = [{**r, "rms": by_width(r["width"], r["rms"])} if tuple(r["row"]) == row else r for r in rows]
    return precision_lint.check_range("mlp", rows, d, ADAM, MultiplierFree(), LINT_WIDTHS)


def _failures(start: str):
    return lambda result: _messages(start)(result[1])


def _clean(result) -> bool:
    return result[1] == []


def _stall_rows(onsets=(256, 1024), local=0.0, fp32=0.0, transfer=0.0, gap=0.3) -> list[dict]:
    """Stalled fractions at every width of the two bf16 Adam runs (half stalled from ``onsets``) and the two SGD runs
    (their transfer ``gap`` off at the known-gap widths); ``local`` / ``fp32`` / ``transfer`` move Adam's first row."""
    rows = []
    for run_, fmt, onset in (("adam", "bf16", onsets[0]), ("adam lr x2", "bf16", onsets[1]), ("sgd", "bf16", None),
                             ("sgd", "fp16", None)):
        for width in precision_stagnation.WIDTHS:
            measured = 0.6 if onset and width >= onset else 0.1
            first = run_ == "adam" and width == precision_stagnation.WIDTHS[0]
            known = width in precision_stagnation.KNOWN_GAPS.get((run_, fmt, "fc2.weight"), ())
            rows.append({"run": run_, "format": fmt, "param": "fc2.weight", "width": width, "seed": 0,
                         "entries": 10_000, "base_entries": 10_000, "ratio_transfer": 1.0, "ratio_measured": 1.0,
                         "measured": measured, "local": measured + local * first,
                         "transfer": measured + transfer * first + gap * known,
                         "fp32_measured": fp32 * first, "fp32_local": 0.0})
    return rows


def _stall(predicted=(200.0, 600.0), **rows):
    onsets = [{"run": r, "format": "bf16", "predicted": p} for r, p in zip(("adam", "adam lr x2"), predicted)]
    return precision_stagnation._check(_stall_rows(**rows), onsets)


def _seeds(*seeds: int) -> str | None:
    return p06_jupiter._require_registered_seeds(dict.fromkeys(seeds))


# ---------------------------------------------------------------- p37's numerical self-checks

def _p37(call, name: str | None = None, value=None):
    """``call`` with p37_checks' ``name`` replaced by ``value`` (a wrong formula or an input outside the claim)."""
    return call() if name is None else _patched(p37_checks, name, value, call)


def _wrong_kernel(mu):
    """Rows not orthogonal to ``mu``: a projection whose kernel is not the line."""
    j = next(i for i, x in enumerate(mu) if x != 0)
    return [[mu[j] * (k == i) + mu[i] * (k == j) for k in range(len(mu))] for i in range(len(mu)) if i != j]


def _indefinite(d, spd=p37_checks.rand_spd):
    return [[-x for x in row] for row in spd(d)]


def _max_moments(rows, moments=p37_checks.sample_moments):
    """A nonlinear location (the coordinate max) in place of the mean."""
    _, cov = moments(rows)
    return [max(col) for col in zip(*rows)], cov


def _uncoupled(a):
    """`transpose` as the identity: the covariance moved as A S A, not A S Aᵀ."""
    return [list(row) for row in a]


def _elementwise(a, b):
    return [[x * y for x, y in zip(r, s)] for r, s in zip(a, b)]


def _level_mc(threshold_scale: float = 1.0, reps: int = 1000):
    scaled = lambda eta, p, n: threshold_scale * lack_of_fit_threshold(eta, p, n)  # noqa: E731
    return _p37(lambda: p37_checks.check_level_mc(reps), "lack_of_fit_threshold", scaled)


LEVEL_APEX = "Thm 9 (27) level, apex of a single-ray cone"
DETECTOR = "detector: one cone at q(p) at a single ray's apex exceeds the level"
OFF_ANNIHILATOR = [*p37_checks.B_SCALAR[:-1], p37_checks.B_SCALAR[-1] + 1]


def _all(record) -> bool:
    return all(record.values())


def _record_refuted(record) -> bool:
    return not all(record.values())


PLANTS = {
    "experiments.coord_check_axes:check_same": (
        Plant(lambda: coord_check_axes.check_same(_record(TREE), {"steps": 2}, "r"),
              lambda: coord_check_axes.check_same(_record(TREE), {"steps": 1}, "r"), raises=ValueError),
        Plant(lambda: coord_check_axes.check_same(_record("0" * 64), {"steps": 1}, "r"),
              lambda: coord_check_axes.check_same(_record(TREE), {"steps": 1}, "r"), raises=ValueError)),
    "experiments.coord_check_axes:check_uniform": (
        Plant(lambda: coord_check_axes.check_uniform([]), lambda: coord_check_axes.check_uniform([_record(TREE)]),
              raises=ValueError),
        Plant(lambda: coord_check_axes.check_uniform([_record(TREE), _record(TREE, {"steps": 2})]),
              lambda: coord_check_axes.check_uniform([_record(TREE), _record(TREE)]), raises=ValueError)),
    "experiments.coupled_optimum:check_controls": Plant(
        lambda: coupled_optimum.check_controls(CONTROLS, {**CONTROLS, "grid": [-8]}),
        lambda: coupled_optimum.check_controls(CONTROLS, dict(CONTROLS)), raises=ValueError),
    "experiments.coupled_widths:check_controls": Plant(
        lambda: coupled_widths.check_controls(CONTROLS, {**CONTROLS, "steps": 20}),
        lambda: coupled_widths.check_controls(CONTROLS, dict(CONTROLS)), raises=ValueError),
    "experiments.coupled_optimum:check_scheme": Plant(lambda: coupled_optimum.check_scheme(1000, [0] * 100, [0] * 100),
                                                      lambda: coupled_optimum.check_scheme(999, [0] * 100, [0] * 100),
                                                      raises=ValueError),
    "experiments.coupled_optimum:check_identity": tuple(
        Plant(lambda fault=fault: _tmp(fault), lambda: _tmp(lambda root: _identity(root, IDENTITY, IDENTITY)),
              raises=ValueError)
        for fault in (lambda root: _identity(root, {**IDENTITY, "edits": None}),
                      lambda root: _identity(root, {**IDENTITY, "commit": "c"}, IDENTITY),
                      lambda root: _identity(root, IDENTITY, runs=True))),
    "experiments.fuzz.run:check_config": Plant(
        lambda: run.check_config([{"seed": 1, "config": {"a": 1}}, {"seed": 2, "config": {"a": 2}}], {"a": 1}, Path()),
        lambda: run.check_config([{"seed": 1, "config": {"a": 1}}], {"a": 1}, Path()), raises=ValueError),
    "experiments.hdit_jupiter.pin:check": Plant(lambda: _tmp(lambda root: _pinned(root, "0" * 64)),
                                                lambda: _tmp(lambda root: _pinned(root, TREE)), raises=RuntimeError),
    "experiments.hdit_jupiter.stage:unaccepted": (
        Plant(lambda: _tmp(lambda root: _unaccepted(root, None)), lambda: _tmp(lambda root: _unaccepted(root, "6\n"))),
        Plant(lambda: _tmp(lambda root: _unaccepted(root, "5\n")), lambda: _tmp(lambda root: _unaccepted(root, "6")))),
    "experiments.hdit_transfer:check_trees": (
        Plant(lambda: hdit_transfer.check_trees(_hdit_runs("a", "b")), lambda: hdit_transfer.check_trees(
            _hdit_runs("a", "a")), raises=ValueError),
        Plant(lambda: hdit_transfer.check_trees(_hdit_runs("a"), "b"), lambda: hdit_transfer.check_trees(
            _hdit_runs("a"), "a"), raises=ValueError)),
    "experiments.hf_pergroup:check_inputs": tuple(
        Plant(fault, _inputs, raises=ValueError)
        for fault in (lambda: _inputs(out="ok"), lambda: _inputs(p=dataclasses.replace(P, steps=5)),
                      lambda: _inputs(model="llama"), lambda: _inputs(source="other"), lambda: _inputs("edge"))),
    "experiments.hf_pergroup:direction": (
        Plant(lambda: _direction("edge", 1), lambda: _direction("edge", -1), fired=lambda d: d == "up",
              silent=lambda d: d == "down"),
        Plant(lambda: _direction("diverged neighbour", 0, (1, 2)),
              lambda: _direction("diverged neighbour", 0, (1, 2), (-1, 3)), fired=lambda d: d == "up",
              silent=lambda d: d is None),
        Plant(lambda: _direction("diverged neighbour", 0, (-1, 3)), lambda: _direction("not convex", 0, (-1, 3)),
              fired=lambda d: d == "down", silent=lambda d: d is None)),
    "experiments.hf_pergroup:target_reading": (
        Plant(lambda: _target(hp.FROZEN_WRITE, _fit("edge", -1), (0.02, 0.03, 0.04)),
              lambda: _target(hp.FROZEN_WRITE, _fit("edge", -1), (0.02, 0.03, -0.001)),
              fired=lambda r: r.startswith("optimum below"), silent=lambda r: r.startswith("not distinguishable")),
        Plant(lambda: _target(hp.FROZEN_WRITE, _fit("edge", -1), (-0.02, -0.03, -0.04)),
              lambda: _target(hp.FROZEN_WRITE, _fit("edge", 1), (-0.02, -0.03, -0.04)),
              fired=lambda r: r == "frozen best at this horizon", silent=lambda r: r is None),
        Plant(lambda: _target(hp.VECTOR_HIGH, _fit("edge", 3), (0.02, 0.03, 0.04)),
              lambda: _target(hp.VECTOR_HIGH, _fit("edge", 2), (0.02, 0.03, 0.04)),
              fired=lambda r: r == "improves at high multipliers",
              silent=lambda r: r == "no improvement at high multipliers"),
        Plant(lambda: _target(hp.VECTOR_UP, _fit("edge", hp.BOUND)), lambda: _target(hp.VECTOR_UP, _fit("edge", 12)),
              fired=lambda r: r.startswith("no optimum up to"), silent=lambda r: r is None),
        Plant(lambda: _target(hp.VECTOR_UP, _fit("diverged neighbour", 0), diverged=[(1, 1)]),
              lambda: _target(hp.VECTOR_UP, _fit("diverged neighbour", 0), diverged=[(-1, 1)]),
              fired=lambda r: r.startswith("best at 2^0"), silent=lambda r: r is None)),
    "experiments.hf_pergroup:check_members": Plant(
        lambda: _tmp(lambda root: _members(root, {"in": ["a"]}, {"in": ["a", "b"]})),
        lambda: _tmp(lambda root: _members(root, {"in": ["a"]}, {"in": ["a"]})), raises=ValueError),
    "experiments.hf_transfer:_check_out": (
        Plant(lambda: _tmp(lambda root: _out(root, p=dataclasses.replace(P, steps=5))), lambda: _tmp(_out),
              raises=ValueError),
        Plant(lambda: _tmp(lambda root: _out(root, source="other")), lambda: _tmp(_out), raises=ValueError)),
    "experiments.hf_transfer:check_adamw_executable": (
        Plant(lambda: h.check_adamw_executable(_rules(MUON)), lambda: h.check_adamw_executable(_rules(ADAM)),
              raises=RuntimeError),
        Plant(lambda: h.check_adamw_executable(_coupled_l2()), lambda: h.check_adamw_executable(_rules(ADAM)),
              raises=RuntimeError)),
    "experiments.p06_jupiter:_require_registered_seeds": (
        Plant(lambda: _seeds(*p06_jupiter.SEEDS[:-1]), lambda: _seeds(*p06_jupiter.SEEDS)),
        Plant(lambda: _seeds(*p06_jupiter.SEEDS, 99), lambda: _seeds(*p06_jupiter.SEEDS))),
    "experiments.frontier_mhc_depth:check_decomposition": Plant(lambda: _decomposition(True),
                                                                lambda: _decomposition(False), raises=AssertionError),
    "experiments.fuzz.graphs:check": (
        Plant(lambda: _outcomes("build"), lambda: _outcomes("refused"), fired=_crashed),
        Plant(lambda: _outcomes("derive"), lambda: _outcomes(None), fired=_crashed)),
    "experiments.fuzz.optimum:Comparison.trend": (
        Plant(lambda: _trend(0.2), lambda: _trend(0.0), fired=lambda t: t == "persistent",
              silent=lambda t: t == "growing"),
        Plant(lambda: _trend(0.2), lambda: _trend(0.2, boundary="planted"), fired=lambda t: t == "persistent",
              silent=lambda t: t is None),
        Plant(lambda: _trend(0.2), lambda: _trend(0.2, degenerate=1.0), fired=lambda t: t == "persistent",
              silent=lambda t: t is None)),
    "experiments.fuzz.run:verdicts": Plant(lambda: _run_verdicts(0.5), lambda: _run_verdicts(0.0), fired=_fires),
    "experiments.demos.kappa_check:check": (
        Plant(lambda: _kappa(10.0), lambda: _kappa(0.0), fired=_outside, silent=_inside),
        Plant(lambda: _kappa(10.0), lambda: _kappa(None), fired=_outside, silent=_inside)),
    "experiments.tp_engine_check:check": Plant(lambda: _tp(True), lambda: _tp(False), fired=_real,
                                               silent=lambda r: not _real(r)),
    "experiments.precision_lint:check_stagnation": (
        Plant(lambda: _stagnation("W_in", "null", lambda w, v: v + 0.1 * math.log2(w)), _stagnation,
              fired=_failures("bf16 W_in: unflagged"), silent=_clean, slow=True),
        Plant(lambda: _stagnation("W_h1", "stall", lambda w, v: v - 0.2 * (w == 4)), _stagnation,
              fired=_failures("bf16 W_h1: flagged"), silent=_clean, slow=True),
        Plant(lambda: _stagnation("W_in", "ratio", lambda w, v: v * w), _stagnation,
              fired=_failures("ratio bf16 W_in"), silent=_clean, slow=True),
        Plant(lambda: _stagnation("W_in", "stall", lambda w, v: v + 0.1 * math.log2(w)), _stagnation,
              fired=_failures("bf16: lint flags"), silent=_clean, slow=True)),
    "experiments.precision_lint:check_range": (
        Plant(lambda: _range(("weight", "W_h1", "init"), drop=True), _range,
              fired=_failures("('weight', 'W_h1', 'init'): not measured"), silent=_clean, slow=True),
        Plant(lambda: _range(("activation", "W_in", "init"), lambda w, v: 0.0 if w == 4 else v), _range,
              fired=_failures("('activation', 'W_in', 'init'): exact zeros"), silent=_clean, slow=True),
        Plant(lambda: _range(("activation", "W_in", "init"), lambda w, v: v * w), _range,
              fired=_failures("exponent ('activation', 'W_in', 'init')"), silent=_clean, slow=True),
        Plant(lambda: _range(("activation", "W_in", "init"), lambda w, v: v * w ** 4), _range,
              fired=_failures("range sets differ"), silent=_clean, slow=True)),
    "experiments.precision_stagnation:_check": (
        Plant(lambda: _stall(local=0.2), _stall, fired=_messages("local")),
        Plant(lambda: _stall(fp32=0.5), _stall, fired=_messages("fp32 null")),
        Plant(lambda: _stall(transfer=0.2), _stall, fired=_messages("transfer")),
        Plant(lambda: _stall(predicted=(600.0, 600.0)), _stall, fired=_messages("onset adam:")),
        Plant(lambda: _stall(onsets=(256, 256), predicted=(200.0, 200.0)), _stall, fired=_messages("onsets do not")),
        Plant(lambda: _stall(gap=0.0), _stall, fired=_messages("known gap"))),
    "experiments.p37_checks:check_line_identity": (
        Plant(lambda: _p37(p37_checks.check_line_identity, "kernel_rows", _wrong_kernel),
              lambda: _p37(p37_checks.check_line_identity)),
        Plant(lambda: _p37(p37_checks.check_line_identity, "rand_spd", _indefinite),
              lambda: _p37(p37_checks.check_line_identity), raises=AssertionError)),
    "experiments.p37_checks:check_hotelling_reduction": Plant(
        lambda: _p37(p37_checks.check_hotelling_reduction, "sample_moments", _max_moments),
        lambda: _p37(p37_checks.check_hotelling_reduction)),
    "experiments.p37_checks:check_shortcut": Plant(lambda: _p37(p37_checks.check_shortcut, "rand_spd", _indefinite),
                                                   lambda: _p37(p37_checks.check_shortcut)),
    "experiments.p37_checks:check_convex_weights": Plant(
        lambda: _p37(p37_checks.check_convex_weights, "abs", lambda x: x),
        lambda: _p37(p37_checks.check_convex_weights)),
    "experiments.p37_checks:check_coherent_invariance": Plant(
        lambda: _p37(p37_checks.check_coherent_invariance, "transpose", _uncoupled),
        lambda: _p37(p37_checks.check_coherent_invariance)),
    "experiments.p37_checks:check_sqrt_formula": Plant(
        lambda: _p37(p37_checks.check_sqrt_formula, "matmul", _elementwise),
        lambda: _p37(p37_checks.check_sqrt_formula)),
    "experiments.p37_checks:check_gram": Plant(lambda: _p37(p37_checks.check_gram, "abs", lambda x: x),
                                               lambda: _p37(p37_checks.check_gram)),
    "experiments.p37_checks:check_level_mc": (
        Plant(lambda: _level_mc(0.5, 200), _level_mc, fired=lambda r: not r[LEVEL_APEX], silent=_all, slow=True),
        Plant(lambda: _level_mc(10.0, 200), _level_mc, fired=lambda r: not r[DETECTOR], silent=_all, slow=True)),
    "experiments.p37_checks:check_plug_in": Plant(
        lambda: _p37(p37_checks.check_plug_in, "B_SCALAR", OFF_ANNIHILATOR), lambda: _p37(p37_checks.check_plug_in),
        fired=_record_refuted, silent=_all),
    "experiments.p37_checks:check_scalar_hull": Plant(
        lambda: _p37(p37_checks.check_scalar_hull, "B_SCALAR", OFF_ANNIHILATOR),
        lambda: _p37(p37_checks.check_scalar_hull), fired=_record_refuted, silent=_all),
    "experiments.p37_checks:check_cone_counterexample": Plant(
        lambda: _p37(p37_checks.check_cone_counterexample, "comb", lambda n, k: int(k == 0)),
        lambda: _p37(p37_checks.check_cone_counterexample), fired=_record_refuted, silent=_all),
}

NOT_CHECKS = {
    "experiments.coord_check_axes:Fit.check": "builds the `validate.Check` its gate judges",
    "experiments.xarch_coord_check:canonical": "a module name comparable across sizes",
    "experiments.hf_transfer:paired_line": "formats a paired comparison",
    "experiments.hf_transfer:diagnostic_reading": "names the registered reading of two `equivalent` verdicts decided "
                                                  "upstream",
    "experiments.hf_pergroup:reading": "names the registered reading of three gap verdicts decided upstream",
    "experiments.precision_rounding:main.<locals>.check": "appends a failure its caller decided",
}
