"""The first-step displacement row ("update", `validate._update_checks`) and the own row read at the first step: a
wrong learning rate shows in the class it is planted on, by the plant, on both executors."""
from dataclasses import replace
from functools import cache

import pytest
import torch
from torch import nn

from tensor_engine import ADAFACTOR, Mono, parameterize
from tensor_engine.bounds import UPPER
from tensor_engine.calculus import ADAM, LION, MUON, SGD, SHAMPOO, SOAP, Sphere, step_one_rank
from tensor_engine.coverage import ALTERNATIVE, SIDES, _outcome, _Shifts, identified
from tensor_engine.frontend import trace
from tensor_engine.model_zoo import torch_models as zoo
from tensor_engine.model_zoo.models import mlp, parallel_block
from tensor_engine.solve import derive_for
from tensor_engine.verification import Outcome
from tensor_engine import validate
from tensor_engine.validate import (SMALL_SIZES, conformance, engine_slope, expected_quantities, first_scales,
                                    first_update, measured, module_conformance, own_change, param_uses)

OPTIMIZERS = {o.name: o for o in (SGD, ADAM, LION, ADAFACTOR, MUON, SOAP, SHAMPOO)}
BASE = {"in": 16, "hidden": 16, "out": 16}
KWARGS = dict(ratios=(1, 2, 4), base=BASE, batch=8, seq=1, seeds=12)     # 8 rows: a first gradient below the fans
HIDDEN, MODULE_HIDDEN = "W_h1", "fc2.weight"
EXAMPLE = lambda model: (torch.randn(8, 32),)  # noqa: E731


def _planted(name: str, sign: int):
    """An edit of the rendered rules: ``name``'s lr exponent off by ``sign`` / 2 along width."""
    def edit(rules):
        return {**rules, name: replace(rules[name], lr=rules[name].lr + Mono.of(width=sign / 2))} if sign else rules
    return edit


@cache
def _graph_checks(optimizer: str, sign: int = 0) -> dict:
    checks = conformance(mlp(), OPTIMIZERS[optimizer], "width", **KWARGS, edit_rules=_planted(HIDDEN, sign))
    return {(c.quantity, c.name): c for c in checks}


@cache
def _module(optimizer: str, sign: int = 0):
    opt = OPTIMIZERS[optimizer]
    traced = trace(zoo.MLP, EXAMPLE, (16, 32), {"x": "BF"})
    derivation = derive_for(traced.graph, opt)
    rules = parameterize(derivation, opt)
    rules = _planted(MODULE_HIDDEN, sign)(rules)
    return derivation, module_conformance(zoo.MLP, EXAMPLE, traced, derivation, rules, opt, seeds=6)


def _level(checks) -> float:
    return validate.ERROR_RATE / validate.n_tests(list(checks))


@pytest.mark.parametrize("optimizer", [*OPTIMIZERS, "sphere"])
def test_step_entry_inverts_lr(optimizer):
    """lr is the stored update less `Optimizer.step_entry` at the step's sizing gradient, so the derived first step read
    there is the update itself wherever the first step runs the rank the rules read. The Muon preset's polar rule
    reads a full rank (`Orthogonal.assumes`: rank-free lr), which an 8-row first gradient below the fans does not
    have: its first step is smaller (`step_one_rank`)."""
    opt = Sphere(ADAM) if optimizer == "sphere" else OPTIMIZERS[optimizer]
    graph = validate.at_measurement(mlp(zero_bias=False), BASE, {}, batch=8, seq=1)
    d = derive_for(graph, opt, init_independent_of=("depth",))
    stepped = [(name, r) for name, r in d.params.items() if r.mu is not None]
    assert stepped
    for name, r in stepped:
        alpha, g = Mono(), opt.step_gradient(r)
        assert opt.lr(r, alpha) == (r.mu - alpha) - opt.step_entry(r, alpha, g)
        first = first_update(d, name, opt, alpha, g)
        transform = opt.transform_for(r.param, r.geometry)
        if r.param.is_matrix and getattr(transform, "rank", None) == "full" and step_one_rank(r.geometry).size \
                != r.geometry.read_fan_in.min(r.geometry.fan_out):
            assert first.get("width") < r.mu.get("width")
        else:
            assert first == r.mu


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("optimizer", list(OPTIMIZERS))
def test_planted_lr_fires_update(optimizer, sign):
    """An lr off by +-1/2 along width on the hidden matrix fails its update row, by exactly the plant (the stored step
    is linear in lr), and moves no other class's update row."""
    planted, correct = _graph_checks(optimizer, sign), _graph_checks(optimizer)
    check = planted["update", HIDDEN]
    assert check.failure(SMALL_SIZES, _level(planted.values())) is not None
    # up to float32 rounding of the stored step
    assert check.error - correct["update", HIDDEN].error == pytest.approx(sign / 2, abs=1e-4)
    for key, c in planted.items():
        if key[0] == "update" and key[1] != HIDDEN:
            assert c.measured == pytest.approx(correct[key].measured, abs=1e-9)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("optimizer", ["adam", "sgd", "muon"])
def test_planted_lr_module_path(optimizer, sign):
    checks = {(c.quantity, c.name): c for c in _module(optimizer, sign)[1]["width"]}
    check = checks["update", MODULE_HIDDEN]
    assert check.failure(SMALL_SIZES, _module(optimizer, sign)[1].level) is not None
    assert check.error * sign > 0


@pytest.mark.parametrize("optimizer", ["sgd", "adam", "lion", "muon"])
def test_correct_model_update_passes(optimizer):
    """Unplanted, every update row is two-sided (the step law is exact) and passes, on both executors."""
    graph = _graph_checks(optimizer)
    rows = [c for (q, _), c in graph.items() if q == "update"]
    assert {c.name for c in rows} == {n for q, n in expected_quantities(mlp(), first_step=True) if q == "update"}
    for c in rows:
        assert c.undetermined is None and c.side is None
        assert c.failure(SMALL_SIZES, _level(graph.values())) is None
    if optimizer != "lion":
        result = _module(optimizer)[1]
        for c in result["width"]:
            if c.quantity == "update":
                assert c.undetermined is None and c.side is None and c.failure(SMALL_SIZES, result.level) is None


class ZeroHeadMLP(zoo.MLP):
    def __init__(self, width: int):
        super().__init__(width)
        nn.init.zeros_(self.head.weight)


def test_zero_step_unchecked():
    """A zero-initialised readout leaves the layers below it no first gradient: their update rows are unchecked with
    the onset's reason, not compared and not raised."""
    traced = trace(ZeroHeadMLP, EXAMPLE, (16, 32), {"x": "BF"})
    derivation = derive_for(traced.graph, ADAM)
    result = module_conformance(ZeroHeadMLP, EXAMPLE, traced, derivation, parameterize(derivation, ADAM), ADAM,
                                seeds=3)
    for name in ("fc1.weight", "fc2.weight"):
        assert "structurally zero" in result.unchecked["width"]["update", name]
        assert ("update", name) not in measured(result["width"])
    assert ("update", "head.weight") in measured(result["width"])


def test_sphere_update_side():
    """On a sphere with normalised steps the retraction drops the step's radial part: a matrix's update row is an
    upper bound; a vector, off the sphere, stays two-sided."""
    checks = conformance(mlp(), Sphere(ADAM), "width", **KWARGS)
    rows = {c.name: c for c in checks if c.quantity == "update"}
    assert rows[HIDDEN].side == UPPER and "retraction" in rows[HIDDEN].bound.why
    assert rows["b_h1"].side is None
    assert all(c.failure(SMALL_SIZES, _level(checks)) is None for c in rows.values())


def test_coverage_update_identifies_lr():
    """lr moves the update row's derived exponent one for one, so a passing two-sided row closes both lr sides."""
    derivation, result = _module("adam")
    shifts = _Shifts(derivation, "width", result.ratios["width"])
    moved = shifts.moved(MODULE_HIDDEN, "lr", "update", MODULE_HIDDEN)
    assert moved == pytest.approx({1: ALTERNATIVE, -1: -ALTERNATIVE})
    check = next(c for c in result["width"] if (c.quantity, c.name) == ("update", MODULE_HIDDEN))
    assert identified(check, moved) == set(SIDES)
    assert _outcome(check, result.level) is Outcome.PASSED


def test_own_reads_first_step_mu():
    """At the first step the own change reads the first step's update (`first_scales`): here SGD's query step, sized
    at the training gradient, is read at the init one, which moves its own change's exponent."""
    base = {"vocab": 32, "d_model": 16, "d_ff": 32, "heads": 2, "kv_heads": 1, "head_dim": 8}
    checks = conformance(parallel_block(), SGD, "width", (1, 2, 4), base, gradient_scale="init", batch=2, seq=8,
                         seeds=2)
    graph = validate.at_measurement(parallel_block(), base, {}, batch=2, seq=8)
    d = derive_for(graph, SGD, init_independent_of=("depth",))
    alpha = parameterize(d, SGD)["W_q"].multiplier
    uses = [op.output.name for op in param_uses(d.graph, "W_q")]
    scales = first_scales(d, "W_q", SGD, alpha, validate.gradient_reading(d, "init")[0].params["W_q"].grad)
    first, sized = (engine_slope(own_change(d, "W_q", "width", uses, s), "width", (1, 2, 4)) for s in (scales, None))
    assert first != sized
    assert next(c for c in checks if (c.quantity, c.name) == ("own", "W_q")).engine == first
