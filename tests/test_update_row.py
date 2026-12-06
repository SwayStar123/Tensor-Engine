"""The first-step displacement row ("update", `validate._update_checks`) and the own row read at the first step: a
wrong learning rate shows in the class it is planted on, by the plant, on both executors."""
import math
from dataclasses import replace
from functools import cache

import pytest
import torch
from torch import nn

from tensor_engine import ADAFACTOR, Mono, parameterize
from tensor_engine.bounds import UPPER
from tensor_engine.calculus import ADAM, LION, MUON, SGD, SHAMPOO, SOAP, Sphere, step_one_rank
from tensor_engine.coverage import ALTERNATIVE, SIDES, _outcome, _Shifts, coverage, identified
from tensor_engine.frontend import trace
from tensor_engine.model_zoo import torch_models as zoo
from tensor_engine.model_zoo.models import mlp, parallel_block
from tensor_engine.solve import derive_for
from tensor_engine.verification import Outcome
from tensor_engine import validate
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
from tensor_engine.validate import (SMALL_SIZES, conformance, engine_slope, expected_quantities, first_scales,
                                    first_update, measured, module_conformance, own_change, param_uses)
from tests import bands

pytestmark = pytest.mark.on_change("tensor_engine/validate.py", "tensor_engine/assumptions.py",
                                   "tensor_engine/torch_model.py", "tensor_engine/torch_optim.py")

OPTIMIZERS = {o.name: o for o in (SGD, ADAM, LION, ADAFACTOR, MUON, SOAP, SHAMPOO)}
BASE = {"in": 16, "hidden": 16, "out": 16}
KWARGS = dict(ratios=(1, 2, 4), base=BASE, batch=8, seq=1, seeds=12)     # 8 rows: a first gradient below the fans
HIDDEN, MODULE_HIDDEN = "W_h1", "fc2.weight"
EXAMPLE = lambda model: (torch.randn(8, 32),)  # noqa: E731


def _planted(name: str, sign: int, coefficient: str = "lr"):
    """An edit of the rendered rules: ``name``'s ``coefficient`` exponent off by ``sign`` / 2 along width."""
    def edit(rules):
        moved = getattr(rules[name], coefficient) + Mono.of(width=sign / 2)
        return {**rules, name: replace(rules[name], **{coefficient: moved})} if sign else rules
    return edit


@cache
def _graph_checks(optimizer: str, sign: int = 0) -> dict:
    opt = Sphere(ADAM) if optimizer == "sphere" else OPTIMIZERS[optimizer]
    checks = conformance(mlp(), opt, "width", **KWARGS, edit_rules=_planted(HIDDEN, sign))
    return {(c.quantity, c.name): c for c in checks}


@cache
def _module(optimizer: str, sign: int = 0, coefficient: str = "lr"):
    opt = OPTIMIZERS[optimizer]
    traced = trace(zoo.MLP, EXAMPLE, (16, 32), {"x": "BF"})
    derivation = derive_for(traced.graph, opt)
    rules = _planted(MODULE_HIDDEN, sign, coefficient)(parameterize(derivation, opt))
    return derivation, rules, module_conformance(zoo.MLP, EXAMPLE, traced, derivation, rules, opt, seeds=6)


def _rows(result) -> dict:
    return {(c.quantity, c.name): c for c in result["width"]}


def _level(checks) -> float:
    return validate.ERROR_RATE / validate.n_tests(list(checks))


@pytest.mark.parametrize("optimizer", [*OPTIMIZERS, "sphere"])
def test_first_update_at_the_sizing_gradient_is_the_update(optimizer):
    """The derived first step read at the gradient lr is sized at (`Optimizer.step_gradient`) is the update itself
    wherever the first step runs the rank the rules read. The Muon preset's polar rule
    reads a full rank (`Orthogonal.assumes`: rank-free lr), which an 8-row first gradient below the fans does not
    have: its first step is smaller (`step_one_rank`)."""
    opt = Sphere(ADAM) if optimizer == "sphere" else OPTIMIZERS[optimizer]
    graph = validate.at_measurement(mlp(zero_bias=False), BASE, {}, batch=8, seq=1)
    d = derive_for(graph, opt, init_independent_of=("depth",))
    stepped = [(name, r) for name, r in d.params.items() if r.mu is not None]
    assert stepped
    for name, r in stepped:
        first = first_update(d, name, opt, Mono(), opt.step_gradient(r))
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
    result = _module(optimizer, sign)[2]
    check = _rows(result)["update", MODULE_HIDDEN]
    assert check.failure(SMALL_SIZES, result.level) is not None
    # up to float32 rounding of the stored step
    assert check.error - _rows(_module(optimizer)[2])["update", MODULE_HIDDEN].error == pytest.approx(sign / 2,
                                                                                                      abs=1e-4)


@pytest.mark.parametrize("optimizer", ["sgd", "adam", "lion", "muon"])
def test_correct_model_update_passes(optimizer):
    """Unplanted, every update row is two-sided (the step law is exact) and passes, on both executors."""
    graph = _graph_checks(optimizer)
    rows = [c for (q, _), c in graph.items() if q == "update"]
    assert {c.name for c in rows} == {n for q, n in expected_quantities(mlp(), first_step=True) if q == "update"}
    for c in rows:
        assert c.undetermined is None and c.side is None
        assert c.failure(SMALL_SIZES, _level(graph.values())) is None
    result = _module(optimizer)[2]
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
    upper bound (its seeds' share is their own, `effective_share`); a vector, off the sphere, stays two-sided. A larger
    lr fails the bound; a smaller one is on its open side, unseen by design."""
    checks = _graph_checks("sphere")
    rows = {name: c for (q, name), c in checks.items() if q == "update"}
    assert rows[HIDDEN].side == UPPER and "retraction" in rows[HIDDEN].bound.why
    assert not rows[HIDDEN].pooled and rows[HIDDEN].share == 1.0      # a paired row's `effective_share`
    assert rows["b_h1"].side is None
    assert all(c.failure(SMALL_SIZES, _level(checks.values())) is None for c in rows.values())
    larger, smaller = _graph_checks("sphere", 1), _graph_checks("sphere", -1)
    assert larger["update", HIDDEN].failure(SMALL_SIZES, _level(larger.values())) is not None
    assert smaller["update", HIDDEN].failure(SMALL_SIZES, _level(smaller.values())) is None
    assert smaller["update", HIDDEN].error < -SMALL_SIZES


def test_coverage_update_identifies_lr():
    """lr moves the update row's derived exponent one for one, so a passing two-sided row closes both lr sides."""
    derivation, rules, result = _module("adam")
    shifts = _Shifts(derivation, rules, "width", result.ratios["width"])
    moved = shifts.moved(MODULE_HIDDEN, "lr", "update", MODULE_HIDDEN)
    assert moved == pytest.approx({1: ALTERNATIVE, -1: -ALTERNATIVE})
    check = next(c for c in result["width"] if (c.quantity, c.name) == ("update", MODULE_HIDDEN))
    assert identified(check, moved) == set(SIDES)
    assert _outcome(check, result.level) is Outcome.PASSED


def test_a_planted_multiplier_fails_the_multiplier_cells_update_reading():
    """The displacement is made effective by the emitted multiplier, and SGD's stored step moves with the stored
    gradient the multiplier scales (which the gradient check, read at the emitted multiplier, keeps): a multiplier off
    by 1/2 moves the update row by the derived shift and charges the multiplier cell, which reads the row with the lr
    cell (`coverage.READS`)."""
    derivation, rules, result = _module("sgd", 1, "multiplier")
    check = _rows(result)["update", MODULE_HIDDEN]
    assert check.failure(SMALL_SIZES, result.level) is not None
    moved = _Shifts(derivation, rules, "width", result.ratios["width"]).moved(MODULE_HIDDEN, "multiplier", "update",
                                                                              MODULE_HIDDEN)
    # up to float32 rounding of the stored step
    assert check.error - _rows(_module("sgd")[2])["update", MODULE_HIDDEN].error == pytest.approx(moved[1], abs=1e-4)
    cell = coverage(derivation, rules, result, ("width",))[MODULE_HIDDEN]["multiplier"]["width"]
    assert cell.status is Outcome.FAILED and f"fails: {check}" in cell.reason


def test_a_planted_multiplier_moves_adams_update_row_by_the_derived_shift():
    """Adam's sign step does not read the multiplier (degree 0): the row moves by the multiplier itself, within its
    seeds' spread (the gradient's eps share moves with it)."""
    derivation, rules, result = _module("adam", 1, "multiplier")
    planted, correct = (_rows(r)["update", MODULE_HIDDEN] for r in (result, _module("adam")[2]))
    moved = _Shifts(derivation, rules, "width", result.ratios["width"]).moved(MODULE_HIDDEN, "multiplier", "update",
                                                                              MODULE_HIDDEN)
    assert abs(planted.error - correct.error - moved[1]) <= bands.z() * math.hypot(planted.se, correct.se)


@pytest.mark.parametrize("per", ["matrix", "row"])
def test_the_radial_retraction_moves_a_first_step_no_farther_than_its_proved_bound(per):
    """An executed raw first step on a sphere: the retracted displacement is within |D| / sqrt(1 - rho) of the weight,
    rho the pre-retraction step over the radius (`validate._retraction_share`, per row on a row sphere)."""
    torch.manual_seed(0)
    weight = torch.nn.Parameter(torch.randn(32, 16) / 4)
    weight.grad = torch.randn(32, 16)
    before = weight.detach().clone()
    opt = EngineOptimizer([{"optimizer": ADAM, "params": [weight], "lr": 0.02, "betas": DEFAULT_BETAS, "eps": 1e-8, "direction": "adam",
                            "sphere": True, "step": "raw", "per": per}])
    rho = validate._retraction_share(opt.param_groups[0], weight, before)
    opt.step()
    norms = (lambda t: t.norm(dim=1)) if per == "row" else (lambda t: t.norm())
    assert 0 < rho < 1
    assert (norms(weight.detach() - before) <= rho * norms(before) / math.sqrt(1 - rho) * (1 + 1e-6)).all()


def _raw_sphere(base_lr: float, sign: int = 0) -> dict:
    checks = conformance(mlp(), Sphere(ADAM, step="raw"), "width", **{**KWARGS, "base_lr": base_lr},
                         edit_rules=_planted(HIDDEN, sign))
    return {(c.quantity, c.name): c for c in checks}


@pytest.mark.parametrize("base_lr", [1e-3, 0.15])
def test_a_raw_sphere_row_is_widened_by_its_retraction_excess(base_lr):
    """A raw step on a sphere: the update row is an upper bound widened by its measured retraction excess (`Bound.slack`)
    and passes, at a small step and at one whose excess is a sizable share of the allowance."""
    correct = _raw_sphere(base_lr)
    check = correct["update", HIDDEN]
    assert check.side == UPPER and 0 < check.bound.slack
    assert check.failure(SMALL_SIZES, _level(correct.values())) is None


def test_a_planted_lr_fails_a_small_raw_sphere_step():
    """At a small pre-retraction share the excess is negligible: a larger lr fails the closed side."""
    planted = _raw_sphere(1e-3, 1)
    assert planted["update", HIDDEN].failure(SMALL_SIZES, _level(planted.values())) is not None


def test_a_raw_sphere_step_reaching_its_radius_is_undetermined():
    assert "excess over the step is not bounded" in _raw_sphere(0.3)["update", HIDDEN].undetermined


@pytest.mark.parametrize("batch", [8, 1])
def test_the_first_steps_action_gain_is_the_update_gain_at_its_rank(batch):
    """The Muon preset's hidden matrix: its first step's gain over its rules' (`_first_gain`) is the flat update's gain
    at the first step's counted rank (8 rows; rank one, one use, at batch 1) less the full rank's (`rules.update_gains`,
    read here at those ranks), nonzero; its own row reads it, with no rank-one lift bound on top, and conforms."""
    from tensor_engine.calculus import ExactRank
    from tensor_engine.rules import update_gains
    from tensor_engine.exponents import mono_max
    graph = validate.at_measurement(mlp(), BASE, {}, batch=batch, seq=1)
    d = derive_for(graph, MUON, init_independent_of=("depth",))
    r = d.params[HIDDEN]
    fi, fo = r.geometry.read_fan_in, r.param.fan_out
    first = MUON.with_settings_for(r.param, r.geometry, moving=True, rank="auto").first_step_probe()
    expected = (mono_max(update_gains(fi, fo, first.structure_for(r.param, r.geometry),
                                      rank=ExactRank(step_one_rank(r.geometry).size)))
                - mono_max(update_gains(fi, fo, MUON.structure_for(r.param, r.geometry), rank=None)))
    assert validate._first_gain(d, HIDDEN, MUON, "width") == expected != Mono()
    checks = {(c.quantity, c.name): c for c in conformance(mlp(), MUON, "width", **{**KWARGS, "batch": batch})}
    own = checks["own", HIDDEN]
    assert own.undetermined is None and own.bound is None and validate.FIRST_STEP_ROW_SPACE in own.stated
    assert own.failure(SMALL_SIZES, _level(checks.values())) is None


def test_the_first_steps_action_gain_refuses_what_it_cannot_read():
    """`_first_gain` with no rank setting is zero whatever the counts; a rank setting on undeclared counts, or a sign
    step whose P_eff grows along the axis (Balanced along a positions axis), is undetermined."""
    from tensor_engine.calculus import Chain
    from tensor_engine.model_zoo.models import mlp_with_positions
    from tensor_engine.sde import Undetermined
    from tensor_engine.update_norms import Balanced
    assert validate._first_gain(derive_for(mlp(), ADAM), HIDDEN, ADAM, "width") == Mono()
    assert validate._first_gain(derive_for(mlp(), MUON), HIDDEN, MUON, "width") == Undetermined(
        "its first step's rank counts are not declared")
    balanced = Chain(Balanced())
    d = derive_for(validate.at_measurement(mlp_with_positions(), BASE, {}, batch=2, seq=4), balanced)
    assert validate._first_gain(d, "W_h", balanced, "positions") == Undetermined(
        "its sign reading's declared P_eff positions grows along positions")


def test_a_first_step_below_the_full_rank_moves_the_own_action_by_its_gain():
    """The Muon preset's polar rule reads a full rank; its 8-row first step runs rank 8 below the fans: a smaller entry
    (`first_update`) and the flat gain at that rank (`_first_gain`), which the polar step's rank-free change cancels:
    its own change reads as the rules' and conforms."""
    graph = validate.at_measurement(mlp(), BASE, {}, batch=8, seq=1)
    d = derive_for(graph, MUON, init_independent_of=("depth",))
    alpha = parameterize(d, MUON)[HIDDEN].multiplier
    uses = [op.output.name for op in param_uses(d.graph, HIDDEN)]
    gain = validate._first_gain(d, HIDDEN, MUON, "width")
    scales = first_scales(d, HIDDEN, MUON, alpha, d.params[HIDDEN].grad, gain)
    assert first_update(d, HIDDEN, MUON, alpha, d.params[HIDDEN].grad) != d.params[HIDDEN].mu
    assert own_change(d, HIDDEN, "width", uses, scales) == own_change(d, HIDDEN, "width", uses)
    checks = _graph_checks("muon")
    own = checks["own", HIDDEN]
    assert own.undetermined is None and own.failure(SMALL_SIZES, _level(checks.values())) is None


def test_own_reads_first_step_mu():
    """At the first step the own change reads the first step's update (`first_scales`): here SGD's query step, sized
    at the training gradient, is read at the init one, which moves its own change's exponent."""
    base = {"vocab": 32, "d_model": 16, "d_ff": 32, "heads": 2, "kv_heads": 1, "head_dim": 8}
    checks = conformance(parallel_block(), SGD, "width", (1, 2, 4), base, gradient_scale="init", batch=1, seq=4,
                         seeds=12)    # 4 rows below the fan: `FIRST_STEP_ALIGNMENT` is confirmed, not undecided
    graph = validate.at_measurement(parallel_block(), base, {}, batch=1, seq=4)
    d = derive_for(graph, SGD, init_independent_of=("depth",))
    alpha = parameterize(d, SGD)["W_q"].multiplier
    uses = [op.output.name for op in param_uses(d.graph, "W_q")]
    scales = first_scales(d, "W_q", SGD, alpha, validate.gradient_reading(d, "init", True)[0].params["W_q"].grad,
                          validate._first_gain(d, "W_q", SGD, "width"))
    first, sized = (engine_slope(own_change(d, "W_q", "width", uses, s), "width", (1, 2, 4)) for s in (scales, None))
    assert first != sized
    assert next(c for c in checks if (c.quantity, c.name) == ("own", "W_q")).engine == first


def test_own_at_sixteen_rows_is_undecided_on_the_alignment():
    """The same block at 16 rows per step (the fan at the base) and 2 seeds: its rows' overlaps move the query's action
    by about -0.1, which 2 seeds cannot place against the allowance: its own row is undetermined, undecided."""
    base = {"vocab": 32, "d_model": 16, "d_ff": 32, "heads": 2, "kv_heads": 1, "head_dim": 8}
    checks = conformance(parallel_block(), SGD, "width", (1, 2, 4), base, gradient_scale="init", batch=2, seq=8,
                         seeds=2)
    own = next(c for c in checks if (c.quantity, c.name) == ("own", "W_q"))
    assert "`first-step alignment`, undecided" in own.undetermined


# each MLP matrix's (fan-out, fan-in) dims; the input set caps every layer's distinct inputs at the input's "in"
MLP_FANS = {"W_in": ("hidden", "in"), "W_h1": ("hidden", "hidden"), "W_out": ("out", "hidden")}


def _counted_crossover(name: str, base: dict, batch: int) -> float | None:
    """Where ``name``'s step-one rank min(uses, fans, distinct inputs) switches along width from a growing fan to the
    smallest fixed count, counted by hand (width grows "hidden"); None where no growing fan is the smallest at base."""
    fans = MLP_FANS[name]
    fixed = min([batch, base["in"], *(base[dim] for dim in fans if dim != "hidden")])
    return fixed / base["hidden"] if "hidden" in fans and base["hidden"] < fixed else None


@pytest.mark.parametrize("batch, ratios, crossing", [(8, (1, 2, 4), True), (2, (1, 2, 4), False),
                                                     (8, (4, 8, 16), False)])
def test_first_step_crossings_are_the_counted_rank_crossovers(batch, ratios, crossing):
    """`validate.first_step_crossings` on the Muon preset's MLP (hidden 4, in / out 16): exactly the matrices whose
    hand-counted step-one rank changes its smallest count inside the ratios, at the counted ratio (8 rows: the hidden
    fans meet them at 2x); none at 2 rows (below every fan) or with the ratios past the crossover."""
    base = {"in": 16, "hidden": 4, "out": 16}
    d = derive_for(validate.at_measurement(mlp(), base, {}, batch=batch, seq=1), MUON, init_independent_of=("depth",))
    stepped = [name for name, r in d.params.items() if r.mu is not None]
    found = {name: [(c.axis, c.claim, c.crossover) for c in validate.first_step_crossings(d, name, MUON, "width",
                                                                                         ratios)]
             for name in stepped}
    expected = dict.fromkeys(stepped, [])
    for name in MLP_FANS:
        if (at := _counted_crossover(name, base, batch)) is not None and min(ratios) < at < max(ratios):
            expected[name] = [("width", "rank reading", pytest.approx(at))]
    assert found == expected and any(found.values()) == crossing


def _full_moe():
    """An MoE whose route selects every expert (k = N = 4) at every size (`route.selects_every_member`)."""
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d, ff = g.dim("vocab"), g.dim("d_model", width=1), g.dim("ff", width=1)
    experts = g.dim("experts", base_size=4)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    scores = g.act(g.linear(x, experts, "W_router"), "sigmoid", "scores")
    gate = g.act(g.grouped(x, experts, ff, "W_gate"), "silu", "gate")
    y = g.grouped(g.mul(gate, g.grouped(x, experts, ff, "W_up"), "glu"), experts, d, "W_down")
    g.loss(g.linear(g.route(scores, y, experts, g.dim("topk", base_size=4), "routed"), vocab, "unembed"),
           CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("sign", [0, 1, -1])
def test_a_full_exposure_experts_lr_is_gated_under_muon(sign):
    """Every expert sees every row: its count is every use, verified, so no row is undetermined and a planted ±1/2 on
    W_up's lr fires its update and own rows (none fires unplanted)."""
    base = {"vocab": 64, "d_model": 32, "ff": 32, "experts": 4, "topk": 4}
    checks = conformance(_full_moe(), MUON, "width", (1, 2, 4), base, batch=2, seq=16, seeds=6,
                         gradient_scale="init", edit_rules=_planted("W_up", sign))
    assert [c for c in checks if c.undetermined is not None] == []
    fired = {tuple(line.split()[:2]) for line in validate.fired(checks, SMALL_SIZES)}
    assert fired >= {("update", "W_up"), ("own", "W_up")} if sign else fired == set()
