"""experiments/hdit_transfer.py: the registered conditions and schedule on synthetic landscapes, the arms on the real
HDiT shapes, the refusals, the analysis on known answers, and a toy end-to-end run of the CLI path."""
from __future__ import annotations

import ast
import dataclasses
import json
import math
import pickle
import re
import statistics
import types
from pathlib import Path

import pytest
import torch
from torch import nn

import experiments.hdit_diffusion as hd
import experiments.hdit_transfer as ht
import tensor_engine
from experiments import hf_transfer as hf
from experiments import verdicts
from tensor_engine import DerivationError, Mono, Undetermined
from tensor_engine.errors import OpenBranchConstants
from tensor_engine.assumptions import Checked, Verdict
from tests.cached import deepcopy
from tests.experiment_helpers import (PROXY, SYNTHETIC, TOY, InlinePool, P, anchor_noise, bowl,  # noqa: F401
                                      landscape_train, synthetic_cifar, toy, toy_bases, toy_engine)

pytestmark = pytest.mark.usefixtures("one_thread")

INF = math.inf
ARMS3, ARMS2 = ("sp", "mup", "engine"), ("sp", "engine")
TAU = verdicts.drift_tolerance(2)            # every registered sweep's target is 2 doublings from the proxy
DELTA = 2 * 0.1 * hf.LOG2_STEP ** 2 / 8      # κ h^2/8 of the noise-free bowl (second derivative 0.2 per octave^2)

# the pre-registered conditions table (wo, wm, lo, lm), outward from the proxy, and each sweep's arms
REGISTERED = {
    "wo": ([(32, 64, 1, 1), (16, 64, 1, 1), (64, 64, 1, 1), (128, 64, 1, 1)], ARMS3),
    "wm": ([(32, 64, 1, 1), (32, 32, 1, 1), (32, 128, 1, 1), (32, 256, 1, 1)], ARMS3),
    "lo": ([(32, 64, 1, 1), (32, 64, 2, 1), (32, 64, 4, 1)], ARMS2),
    "lm": ([(32, 64, 1, 1), (32, 64, 1, 2), (32, 64, 1, 4)], ARMS2),
    "w": ([(32, 64, 1, 1), (16, 32, 1, 1), (64, 128, 1, 1), (128, 256, 1, 1)], ARMS3),
    "l": ([(32, 64, 1, 1), (32, 64, 2, 2), (32, 64, 4, 4)], ARMS2),
    "wo_lm": ([(32, 64, 1, 1), (64, 64, 1, 2), (128, 64, 1, 4)], ARMS2),
    "wm_lo": ([(32, 64, 1, 1), (32, 128, 2, 1), (32, 256, 4, 1)], ARMS2),
    "wm_lm": ([(32, 64, 1, 1), (32, 128, 1, 2), (32, 256, 1, 4)], ARMS2),
}


# ---------------------------------------------------------------- conditions and the budget

def test_condition_table_is_the_registered_one():
    assert list(ht.SWEEPS) == list(REGISTERED) and PROXY == (32, 64, 1, 1)
    for sweep, (conds, arms) in REGISTERED.items():
        assert ht.conditions(P, sweep) == conds, sweep
        assert ht.SWEEPS[sweep].arms == arms, sweep
        assert ht.target(P, sweep) == conds[-1] and conds[0] == PROXY


def test_coordinate_is_the_number_of_doublings_of_the_grown_axes():
    assert list(ht.coordinates(P, "w").values()) == [0, -1, 1, 2]
    assert list(ht.coordinates(P, "wm_lm").values()) == [0, 1, 2]
    for sweep in ("wo", "wm", "w"):                                  # width sweeps span 3 doublings, depth 2
        assert max(ht.coordinates(P, sweep).values()) - min(ht.coordinates(P, sweep).values()) == 3
    for sweep in set(REGISTERED) - {"wo", "wm", "w"}:
        assert max(ht.coordinates(P, sweep).values()) == 2 and min(ht.coordinates(P, sweep).values()) == 0
    with pytest.raises(ValueError, match="not an integer"):
        ht.coordinates(dataclasses.replace(P, proxy=(1, 64, 1, 1)), "wo")


def test_the_proxy_is_hdits_default_ratio_with_head_dim_16():
    model = ht.build_hdit(*PROXY)
    assert model.down[0].attn.n_heads == 2 and model.mid[0].attn.n_heads == 4 and model.down[0].attn.d_head == 16
    assert (len(model.down), len(model.mid)) == (1, 1) and PROXY[1] == 2 * PROXY[0]
    assert ht.build_hdit(16, 64, 1, 1).down[0].attn.n_heads == 1                 # wo 16 has one head


@pytest.mark.parametrize("factor, mup, transfer", [(1.10, (1, 2, 3), (1, 2, 3)), (1.1001, (1,), (1, 2, 3)),
                                                   (1.18, (1,), (1, 2, 3)), (1.1801, (1,), (1,)),
                                                   (0.5, (1, 2, 3), (1, 2, 3))])
def test_budget_drops_follow_the_registered_thresholds(factor, mup, transfer):
    budget = ht.budget_for(factor)
    assert (budget.mup_seeds, budget.baseline_transfer_seeds) == (mup, transfer) and budget.load_factor == factor
    assert ht.arm_seeds(budget, "mup") == mup
    assert ht.arm_seeds(budget, "sp") == ht.arm_seeds(budget, "engine") == (1, 2, 3)
    assert ht.transfer_seeds(budget, "engine") == (1, 2, 3)
    assert ht.transfer_seeds(budget, "sp") == ht.transfer_seeds(budget, "mup") == transfer


def seconds_records(seconds_by_arm, diverged=()):
    """Run records of the proxy's seed-1 grids (arm -> {k: seconds}), as `load_runs` keys them."""
    return {(arm, *PROXY): {(k, 1): {"val": 1.0 + 0.1 * abs(k + 18), "seconds": s, "diverged": (arm, k) in diverged}
                            for k, s in by_k.items()} for arm, by_k in seconds_by_arm.items()}


def test_load_factor_is_the_median_of_the_non_diverged_proxy_seed1_runs_over_53_seconds():
    grid = range(-21, -14)
    runs = seconds_records({"sp": {k: 53.0 for k in grid}, "engine": {k: 106.0 for k in grid}})
    assert ht.load_factor(runs, P) == pytest.approx((53.0 + 106.0) / 2 / 53.0)            # median of 7 x 53, 7 x 106
    slow_but_diverged = {k: 5300.0 if k == -21 else 53.0 for k in grid}
    skipped = seconds_records({"sp": {k: 53.0 for k in grid}, "engine": slow_but_diverged}, diverged={("engine", -21)})
    assert ht.load_factor(skipped, P) == pytest.approx(1.0)                   # the diverged run's seconds are ignored
    missing = seconds_records({"sp": {k: 53.0 for k in grid}, "engine": {k: 53.0 for k in list(grid)[:-1]}})
    assert ht.load_factor(missing, P) is None
    every = seconds_records({"sp": {k: 53.0 for k in grid}, "engine": {k: 53.0 for k in grid}},
                            diverged={(arm, k) for arm in ARMS2 for k in grid})
    with pytest.raises(ValueError, match="diverged"):
        ht.load_factor(every, P)


def test_load_factor_waits_for_and_includes_the_grid_extensions():
    def record(k, seconds):
        return {"val": 1.0 + 0.1 * abs(k + 22), "seconds": seconds, "diverged": False}    # seed 1's best is k = -22
    base = range(-21, -14)                                      # the 7-point grid: its best (-21) is at the edge
    runs = {("sp", *PROXY): {(k, 1): record(k, 100.0) for k in base},
            ("engine", *PROXY): {(k, 1): record(k, 20.0) for k in base}}
    assert ht.load_factor(runs, P) is None                      # SP's extension (-23, -22) has not run
    assert {(pt.arm, pt.k) for pt in ht.proxy_points(runs, P)} == {("sp", -23), ("sp", -22), ("engine", -23),
                                                                  ("engine", -22)}
    for arm in ARMS2:
        runs[(arm, *PROXY)].update({(k, 1): record(k, 20.0) for k in (-23, -22)})
    # the grids are -23 .. -15: sp has 7 runs of 100 s and 2 of 20 s, engine 9 of 20 s (the extension is included)
    assert ht.load_factor(runs, P) == pytest.approx(statistics.median([100.0] * 7 + [20.0] * 11) / 53.0)
    assert ht.load_factor(runs, P) != pytest.approx(statistics.median([100.0] * 7 + [20.0] * 7) / 53.0)


# ---------------------------------------------------------------- the schedule on a synthetic landscape

def run_synthetic(out, monkeypatch, train, p=P, derived=SYNTHETIC):
    monkeypatch.setattr(ht, "train", train)
    ht.execute(InlinePool(), p, out, "unused", derived)
    return ht.load_runs(Path(out), p)


def test_full_schedule_shares_one_proxy_and_mup_reuses_sps_proxy_runs(tmp_path, monkeypatch):
    order = []
    runs = run_synthetic(tmp_path, monkeypatch, landscape_train(order=order))
    assert len(order) == len(set(order))                                         # no point ran twice
    proxy_arms = {pt.arm for pt in order if pt.cond == PROXY}
    assert proxy_arms == {"sp", "engine"}                                        # nothing is run for muP at the proxy
    files = [f.name for f in (tmp_path / "runs").glob("*.json")]
    assert not any(re.search(r"o32_m64_do1_dm1_mup_", name) for name in files)
    assert runs[("mup", *PROXY)] is runs[("sp", *PROXY)]
    budget = ht.read_budget(tmp_path)
    for sweep in ht.SWEEPS:
        assert ht.sweep_points(runs, P, budget, sweep, {}) == [] == ht.transfer_points(runs, P, budget, sweep,
                                                                                       ht.design(runs, P), {})
        fits = ht.sweep_fits(runs, P, budget, sweep, {})
        proxy_fits = {arm: f[0] for arm, f in fits.items()}                      # the proxy is the first condition
        assert proxy_fits["sp"].optimum == pytest.approx(-9.0) and proxy_fits["engine"].optimum == pytest.approx(-9.0)
        if "mup" in fits:
            assert proxy_fits["mup"] == proxy_fits["sp"]                         # SP's runs, SP's fit
    for cond in {c for s in REGISTERED.values() for c in s[0]} - {PROXY}:        # every other condition ran its arms
        assert {pt.arm for pt in order if pt.cond == cond} >= {"sp", "engine"}
    assert any(pt.arm == "mup" for pt in order) and all(pt.cond != PROXY for pt in order if pt.arm == "mup")


def test_proxy_grids_run_first_and_the_budget_is_written_before_any_other_condition(tmp_path, monkeypatch):
    order, state = [], []
    base = landscape_train(order=order)

    def spy(p, point, root, rules, factors, branches):
        state.append((point.cond == PROXY, (tmp_path / "budget.json").exists()))
        return base(p, point, root, rules, factors, branches)

    run_synthetic(tmp_path, monkeypatch, spy)
    assert [pt.cond for pt in order[:14]] == [PROXY] * 14 and {pt.seed for pt in order[:14]} == {1}
    assert {pt.arm for pt in order[:14]} == {"sp", "engine"}                      # 2 x 7 seed-1 grid points
    assert not any(written for _, written in state[:14])                          # the budget waits for all of them
    assert all(written for proxy, written in state if not proxy)                  # and precedes any other condition
    assert json.loads((tmp_path / "budget.json").read_text())["load_factor"] == pytest.approx(1 / 53)


@pytest.mark.parametrize("seconds, mup_seeds, transfer_seeds", [(53.0, {1, 2, 3}, {1, 2, 3}), (60.0, {1}, {1, 2, 3}),
                                                                (64.0, {1}, {1})])
def test_budget_drops_reach_the_schedule_and_never_touch_sp_or_the_engine_in_a_sweep(tmp_path, monkeypatch, seconds,
                                                                                    mup_seeds, transfer_seeds):
    runs = run_synthetic(tmp_path, monkeypatch, landscape_train(seconds=seconds))
    budget = ht.read_budget(tmp_path)
    assert budget.mup_seeds == tuple(sorted(mup_seeds))
    for sweep in ("wo", "w"):
        conds = ht.conditions(P, sweep)
        for cond in conds[1:-1]:                                                  # between the proxy and the target
            assert {s for _, s in runs[("mup", *cond)]} == mup_seeds, (sweep, cond)
        for cond in conds:
            for arm in ARMS2:
                assert {s for _, s in runs[(arm, *cond)]} == {1, 2, 3}, (sweep, arm, cond)
        rows = ht.transfer_summary(runs, P, budget, sweep, ht.sweep_fits(runs, P, budget, sweep, {}), ht.design(runs, P))
        assert rows["transfer"]["engine"]["seeds"] == 3
        assert rows["transfer"]["sp"]["seeds"] == rows["transfer"]["mup"]["seeds"] == len(transfer_seeds)
        assert rows["tuned"]["sp"]["seeds"] == rows["tuned"]["engine"]["seeds"] == 2         # seeds 2, 3: not the chooser
        assert (rows["tuned"]["mup"] or {"seeds": 0})["seeds"] == len(mup_seeds) - 1
        claims = rows["claims"]                     # a seed sets the init draw and the batches: same seeds pair
        assert claims["Engine vs tuned SP"]["seeds"] == [2, 3] and claims["Engine vs tuned SP"]["equivalent"]
        dropped = f"not paired: seeds [1, 2, 3] vs {sorted(transfer_seeds)}"
        assert claims["Engine vs SP transfer"]["why"] == (None if len(transfer_seeds) == 3 else dropped)


def test_a_sequential_design_runs_kappas_looks_then_n_seeds_at_every_claim_point(tmp_path, monkeypatch):
    p = dataclasses.replace(P, sweeps=("lm",), sequential=True)
    runs = run_synthetic(tmp_path, monkeypatch, anchor_noise(landscape_train()), p)
    engine, ks = runs[("engine", *PROXY)], [-19, -18, -17]                # the proxy's anchor: seed 1's -9.0 +- 1
    seeds = range(1, 2 + verdicts.LOOKS[2])                                # the walk stops at look 3
    assert {s for k, s in engine if k in ks} == set(seeds) and {s for k, s in engine if k not in ks} == {1}
    table = lambda seeds: [[engine[(k, s)]["val"] for k in ks] for s in seeds]  # noqa: E731
    first, second, third = (verdicts.curvature_bound(table(verdicts.look_seeds(look)), verdicts.LOOK_LEVEL) for look in (1, 2, 3))
    assert first[1] <= 0 < second[1] < verdicts.PRECISION * second[0]      # look 2: positive but imprecise, so look 3 runs
    assert third[1] >= verdicts.PRECISION * third[0]                        # look 3: precise
    d = ht.design(runs, p)
    assert d["delta"] == pytest.approx(verdicts.tolerance(third[1])) and d["pending"] == []
    sd = math.sqrt(sum(statistics.variance(engine[(k, s)]["val"] for s in seeds) for k in ks) / 3)
    assert d["spread"] == pytest.approx(math.sqrt(2) * sd)                 # SP's seeds agree: the Engine's spread over every seed walked
    n = d["seeds"]
    assert n == verdicts.seed_count(d["delta"], d["spread"]) > 3
    lm = ht.analyze(tmp_path)["sweeps"]["lm"]
    rows = [lm["transfer"]["engine"], lm["transfer"]["sp"], lm["tuned"]["sp"]]
    assert all(r["seed_ids"] == list(range(2, n + 2)) for r in rows)             # n seeds, none of them seed 1
    assert all(c["seeds"] == list(range(2, n + 2)) for c in lm["claims"].values())
    assert lm["claims"]["Engine vs tuned SP"]["equivalent"] and not lm["claims"]["Engine vs SP transfer"]["equivalent"]
    assert ht.phase_points("transfer", runs, p, {}, ht.read_budget(tmp_path)) == []
    assert all(s <= n + 1 for (arm, *cond), rs in runs.items() for _, s in rs if tuple(cond) != PROXY)


def test_conditions_are_centred_on_the_nearest_condition_run_so_far_and_wait_for_its_grid():
    proxy_grid = {(k, 1): bowl(-9.3)(k, 1) for k in range(-21, -14)}
    runs = {("sp", *PROXY): {ks: {"val": v, "test": v} for ks, v in proxy_grid.items()}}
    runs[("mup", *PROXY)] = runs[("sp", *PROXY)]
    starts, dead = ht.centres(runs, P, "wo", "sp")
    assert not dead
    assert starts[PROXY] == -18 and starts[(16, 64, 1, 1)] == starts[(64, 64, 1, 1)] == -19    # seed 1's best, rounded
    assert starts[(128, 64, 1, 1)] is None                      # its nearest condition (64) has no seed-1 grid yet
    budget = ht.budget_for(1.0)
    points = ht.sweep_points(runs, P, budget, "wo", {})
    assert {pt.cond for pt in points if pt.arm == "sp"} == {PROXY, (16, 64, 1, 1), (64, 64, 1, 1)}
    assert sum(pt.cond == PROXY for pt in points if pt.arm == "sp") == 6      # seeds 2 and 3 beside the next grids
    assert {pt.cond for pt in points if pt.arm == "mup"} == {(16, 64, 1, 1), (64, 64, 1, 1)}    # none at the proxy


def test_proxy_points_are_the_missing_seed1_grid_points_of_sp_and_engine_only():
    assert {(pt.arm, pt.seed) for pt in ht.proxy_points({}, P)} == {("sp", 1), ("engine", 1)}
    assert len(ht.proxy_points({}, P)) == 14 and all(pt.cond == PROXY for pt in ht.proxy_points({}, P))
    full = {("sp", *PROXY): {(k, 1): {"val": 1.0 + (k == -18) * -0.1} for k in range(-21, -14)}}
    assert [pt.arm for pt in ht.proxy_points(full, P)] == ["engine"] * 7


def test_transfer_points_use_the_proxy_optimum_and_skip_finished_seeds(tmp_path, monkeypatch):
    runs = run_synthetic(tmp_path, monkeypatch, landscape_train(engine_width=0.0), P)
    budget = ht.read_budget(tmp_path)
    cond = ht.target(P, "wo")
    del runs[("engine", *cond)][(-18, 2)]
    del runs[("sp", *cond)][(-18, 1)]
    points = ht.transfer_points(runs, P, budget, "wo", ht.design(runs, P), {})
    assert sorted(points) == sorted([ht.Point("engine", cond, -18, 2), ht.Point("sp", cond, -18, 1)])


def test_an_arm_with_no_finite_seed1_loss_is_undetermined_and_its_transfer_is_not_run(tmp_path, monkeypatch, capsys):
    runs = run_synthetic(tmp_path, monkeypatch, landscape_train(diverge=("sp",)))
    assert {k for k in runs if k[0] == "sp"} == {("sp", *PROXY)}                  # the proxy grid only
    out = capsys.readouterr().out
    assert "wo sp: no finite seed-1 loss to centre" in out and "wo: proxy optimum undetermined for ['sp', 'mup']" in out
    summary = ht.analyze(tmp_path)
    sweep = summary["sweeps"]["wo"]
    assert [f["why"] for f in sweep["arms"]["sp"]["fits"]] == ["no finite loss", "no centre", "no centre", "no centre"]
    assert sweep["transfer"]["sp"] is None and sweep["engine"] == {"pass": None, "why": hf.UNDECIDED}


# ---------------------------------------------------------------- muP and SP on the real HDiT shapes

HIDDEN, OUTPUT, VECTOR = "hidden", "output", "vector"
INPUT = "input"
FIXED = "input"            # no grown dim ("-" in the table): held at SP, the same lr and init as an input tensor
ROLE_TABLE = [             # name pattern -> role under width_outer, width_mid, both (pre-registration, muP table)
    (r"patch_in\.proj\.weight", (INPUT, FIXED, INPUT)),
    (r"(time_in|mapping\.up_proj|mapping\.down_proj)\.weight", (HIDDEN, FIXED, HIDDEN)),
    (r"(down|up)\.\d+\.(attn|ff)\.norm\.linear\.weight", (HIDDEN, FIXED, HIDDEN)),
    (r"(down|up)\.\d+\.attn\.(qkv_proj|out_proj)\.weight", (HIDDEN, FIXED, HIDDEN)),
    (r"(down|up)\.\d+\.ff\.(up_proj|down_proj)\.weight", (HIDDEN, FIXED, HIDDEN)),
    (r"merge\.proj\.weight", (OUTPUT, INPUT, HIDDEN)),
    (r"mid\.\d+\.(attn|ff)\.norm\.linear\.weight", (OUTPUT, INPUT, HIDDEN)),
    (r"mid\.\d+\.attn\.(qkv_proj|out_proj)\.weight", (FIXED, HIDDEN, HIDDEN)),
    (r"mid\.\d+\.ff\.(up_proj|down_proj)\.weight", (FIXED, HIDDEN, HIDDEN)),
    (r"split\.proj\.weight", (INPUT, OUTPUT, HIDDEN)),
    (r"patch_out\.proj\.weight", (OUTPUT, FIXED, OUTPUT)),
    (r"(mapping_in|mapping\.norm|mapping_out|out_norm)\.weight|.*\.attn\.scale|split\.fac", (VECTOR,) * 3),
]
GROWN = {"wo": (0,), "wm": (1,), "w": (0, 1)}
ZERO_INITS = (r"patch_out\.proj\.weight|.*norm\.linear\.weight|.*attn\.out_proj\.weight|.*ff\.down_proj\.weight|"
              r"mapping\.down_proj\.weight")                 # HDiT's own zero inits


def expected_role(name, sweep):
    [roles] = [r for pattern, r in ROLE_TABLE if re.fullmatch(pattern, name)]            # exactly one row matches
    return roles[list(GROWN).index(sweep)]


@pytest.mark.parametrize("sweep", list(GROWN))
@pytest.mark.parametrize("depths", [(1, 1), (2, 3)])
def test_mup_role_table_tensor_by_tensor_on_the_real_hdit_shapes(sweep, depths):
    roles = ht.width_roles(PROXY, GROWN[sweep], depths)
    params = dict(ht.build_hdit(*PROXY[:2], *depths).named_parameters())
    assert set(roles) == set(params)
    for name, (role, shape) in roles.items():
        assert role == expected_role(name, sweep), (sweep, name)
        assert shape == tuple(params[name].shape)
    assert sum(role == VECTOR for role, _ in roles.values()) == sum(p.ndim == 1 for p in params.values())


def test_a_parameter_whose_shape_does_not_double_with_the_width_raises():
    with pytest.raises(ValueError, match="shape ratios"):
        ht.width_roles((24, 48, 1, 1), (0,), (1, 1))                  # 1 head -> 3 heads: the temperature's ratio is 3


def fan_ins(cond):
    return {n: tuple(p.shape)[1] for n, p in ht.build_hdit(*cond).named_parameters() if p.ndim >= 2}


@pytest.mark.parametrize("cond, sweep", [((128, 64, 1, 1), "wo"), ((16, 64, 1, 1), "wo"), ((32, 256, 1, 1), "wm"),
                                         ((32, 32, 1, 1), "wm"), ((64, 128, 1, 1), "w"), ((16, 32, 1, 1), "w")])
def test_mup_init_and_lr_are_table_3_at_a_non_proxy_condition(cond, sweep):
    sp, sp_optimizer = ht.make_arm(P, "sp", cond, -9.0, 1, None)
    mup, optimizer = ht.make_arm(P, "mup", cond, -9.0, 1, None)
    base, here = fan_ins(PROXY), fan_ins(cond)
    sp_params, mup_params = dict(sp.named_parameters()), dict(mup.named_parameters())
    groups = {name: group for group, name in zip(optimizer.param_groups, mup_params)}
    scaled_roles = set()
    for name, tensor in mup_params.items():
        role = expected_role(name, sweep)
        ntilde = here[name] / base[name] if tensor.ndim >= 2 else 1.0
        init = ntilde ** -0.5 if role == OUTPUT else 1.0
        lr = 1 / ntilde if role in (HIDDEN, OUTPUT) else 1.0
        assert torch.allclose(tensor, sp_params[name] * init), name
        assert groups[name]["lr"] == pytest.approx(2.0 ** -9 * lr), name
        if re.fullmatch(ZERO_INITS, name):
            assert not tensor.any() and not sp_params[name].any(), name            # zero inits stay zero
        elif role == OUTPUT:
            ratio = float(tensor.detach().std() / sp_params[name].detach().std())
            assert ratio == pytest.approx(ntilde ** -0.5, rel=1e-5), name
        if ntilde != 1.0 and role in (HIDDEN, OUTPUT):
            scaled_roles.add(role)
    assert scaled_roles == {HIDDEN, OUTPUT}                                        # the check is not vacuous
    assert all(g["betas"] == hf.BETAS and g["eps"] == hf.EPS for g in optimizer.param_groups)
    assert {g["lr"] for g in sp_optimizer.param_groups} == {2.0 ** -9}


def test_mup_at_the_proxy_is_exactly_sp():
    sp, sp_optimizer = ht.make_arm(P, "sp", PROXY, -9.0, 2, None)
    mup, mup_optimizer = ht.make_arm(P, "mup", PROXY, -9.0, 2, None)
    assert all(torch.equal(a, b) for a, b in zip(sp.parameters(), mup.parameters()))
    for a, b in zip(sp_optimizer.param_groups, mup_optimizer.param_groups):
        assert {k: v for k, v in a.items() if k != "params"} == {k: v for k, v in b.items() if k != "params"}


def test_sp_init_is_gaussian_at_the_module_default_std_and_keeps_zero_inits_and_constants():
    net, optimizer = ht.make_arm(P, "sp", (64, 128, 1, 1), -9.0, 1, None)
    assert {g["lr"] for g in optimizer.param_groups} == {2.0 ** -9}
    kurtosis = []
    for name, module in net.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        weight = module.weight.detach()
        fan_in = weight.shape[1]
        if re.fullmatch(ZERO_INITS, f"{name}.weight"):
            assert not weight.any(), name                                            # HDiT's own zero inits stay zero
            continue
        assert weight.any(), name
        default = nn.Linear(fan_in, weight.shape[0], bias=False).weight.detach()      # the module default's own draw
        assert float(weight.std()) == pytest.approx(float(default.std()), rel=0.1), name
        assert float(weight.std()) == pytest.approx((3 * fan_in) ** -0.5, rel=0.1), name
        if weight.numel() >= 20000:
            kurtosis.append(float(((weight - weight.mean()) ** 4).mean() / weight.var(unbiased=False) ** 2) - 3)
    assert kurtosis and all(abs(k) < 0.3 for k in kurtosis)                         # Gaussian (uniform would be -1.2)
    parameters = dict(net.named_parameters())
    assert torch.equal(parameters["mapping_in.weight"], torch.ones(64))
    assert torch.equal(parameters["down.0.attn.scale"], torch.full((4,), 10.0))
    assert torch.equal(parameters["split.fac"], torch.full((1,), 0.5))
    assert torch.equal(parameters["out_norm.weight"], torch.ones(64))


def test_sp_init_refuses_a_nonzero_matrix_that_is_not_an_nn_linear():
    class Odd(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(3, 3))
    with pytest.raises(ValueError, match="nn.Linear weights only"):
        ht.sp_init_(Odd())


# ---------------------------------------------------------------- the engine arm (toy derivation: two width axes)

@pytest.fixture(autouse=True)
def toy_engine_unless_slow(request):
    """Every test but the slow ones (which use the registered four axes) traces the two width axes."""
    if request.node.get_closest_marker("slow") is None:
        request.getfixturevalue("toy_engine")


def toy_setup(derived):
    return ht.Setup(ht.trace_engine(TOY), derived.factors, derived.branches, derived.rules)


def test_the_report_pins_what_the_engine_rests_on(toy):
    for heading in ("Traced axes (base values)", "Base init", "Stated assumptions", "Coupled entries",
                    "Joint optimality unchecked", "Derived free factors", "Rules"):
        assert heading in toy.report
    assert "width_outer 32, width_mid 64" in toy.report and "merge.proj.weight" in toy.report
    assert toy.report.startswith("Traced axes") and toy.report.endswith("\n")
    traced = ht.trace_engine(TOY)
    for name, (kind, value) in traced.base_init.items():
        assert f"- {name}: {kind} {value!r}\n" in toy.report                       # every init std, at full precision


def test_a_worker_retraces_the_same_engine_init_as_the_driver(toy):
    driver = hd.trace_hdit(ht.engine_bases(TOY))
    worker = ht.trace_engine(TOY)
    assert worker is ht.trace_engine(TOY) and driver is not worker
    assert driver.base_init == worker.base_init
    model = ht.build_hdit(64, 128, 1, 1)
    scale = {"width_outer": 64, "width_mid": 128}
    assert driver.init_plan(model, toy.rules, scale) == worker.init_plan(model, toy.rules, scale)
    # what a worker receives
    rules, factors, branches = pickle.loads(pickle.dumps((toy.rules, toy.factors, toy.branches)))
    assert driver.init_plan(model, rules, scale) == worker.init_plan(model, rules, scale)


def test_engine_groups_hold_the_rules_scaled_values_and_equal_the_base_values_at_the_proxy(toy):
    setup = toy_setup(toy)
    base_lr = 2.0 ** -9
    with pytest.raises(OpenBranchConstants, match=r"merge\.proj\.weight\.init_std"):    # one width alone
        ht.make_arm(TOY, "engine", (16, 64, 1, 1), -9.0, 1, setup)
    for cond in ((64, 128, 1, 1), (16, 32, 1, 1), PROXY):
        scale = dict(zip(ht.AXES[:2], cond[:2]))
        ratios = setup.traced.ratios(scale)
        net, optimizer = ht.make_arm(TOY, "engine", cond, -9.0, 1, setup)
        assert len(optimizer.param_groups) == len(list(net.parameters()))
        for group in optimizer.param_groups:
            rule = setup.rules[setup.traced.engine_name(group["name"])]
            vector = group["params"][0].ndim < 2
            assert group["lr"] == pytest.approx(base_lr * rule.lr.value(ratios)), group["name"]
            assert group["eps"] == pytest.approx(hf.EPS * rule.eps.value(ratios)), group["name"]
            assert group["weight_decay"] == pytest.approx(
                0.0 if vector else hf.WEIGHT_DECAY * rule.weight_decay.value(ratios)), group["name"]
            assert group["betas"] == pytest.approx([1 - (1 - b) * f.value(ratios) for b, f in zip(
                hf.BETAS, (rule.one_minus_beta1, rule.one_minus_beta2))])
            if cond == PROXY:
                assert group["lr"] == pytest.approx(base_lr) and group["eps"] == pytest.approx(hf.EPS)
                assert group["betas"] == pytest.approx(hf.BETAS)
                assert group["weight_decay"] == pytest.approx(0.0 if vector else hf.WEIGHT_DECAY)
        if cond != PROXY:
            assert any(g["lr"] != pytest.approx(base_lr) for g in optimizer.param_groups)


def test_engine_arm_passes_the_derivations_factors_to_apply_multipliers(toy, monkeypatch):
    setup = toy_setup(toy)
    seen = []
    original = type(setup.traced).apply_multipliers

    def spy(self, net, rules, scale, factors=None, branches=None):
        seen.append((rules, scale, factors))
        return original(self, net, rules, scale, factors=factors, branches=branches)

    monkeypatch.setattr(type(setup.traced), "apply_multipliers", spy)
    ht.make_arm(TOY, "engine", (64, 128, 1, 1), -9.0, 1, setup)
    [(rules, scale, factors)] = seen
    assert factors is setup.factors and rules is setup.rules and scale == {"width_outer": 64, "width_mid": 128}


def test_the_engine_arm_refuses_a_condition_that_moves_an_axis_it_did_not_trace(toy):
    with pytest.raises(ValueError, match="did not trace"):
        ht.make_arm(TOY, "engine", (32, 64, 2, 1), -9.0, 1, toy_setup(toy))


def test_engine_init_is_gaussian_near_sp_at_the_proxy_with_the_zero_inits_kept(toy):
    net, _ = ht.make_arm(TOY, "engine", PROXY, -9.0, 1, toy_setup(toy))
    sp, _ = ht.make_arm(TOY, "sp", PROXY, -9.0, 1, None)
    sp_params = dict(sp.named_parameters())
    for name, tensor in net.named_parameters():
        assert bool(tensor.any()) == bool(sp_params[name].any()), name                # zero inits stay zero
        if tensor.ndim >= 2 and tensor.any():
            expected = (3 * tensor.shape[1]) ** -0.5
            assert float(tensor.detach().std()) == pytest.approx(expected, rel=0.1), name    # SP's std up to sampling
    assert any(not torch.equal(a, b) for a, b in zip(net.parameters(), sp.parameters()))     # not exactly SP
    big = dict(net.named_parameters())["mid.0.ff.up_proj.weight"].detach()
    assert abs(float(((big - big.mean()) ** 4).mean() / big.var(unbiased=False) ** 2) - 3) < 0.3


def test_matched_policies_hold_in_every_arm(toy):
    setup = toy_setup(toy)
    cond = (64, 128, 1, 1)
    ratios = setup.traced.ratios(dict(zip(ht.AXES[:2], cond[:2])))
    for arm in ARMS3:
        _, optimizer = ht.make_arm(TOY, arm, cond, -9.0, 1, setup)
        for group in optimizer.param_groups:
            vector = group["params"][0].ndim < 2
            if arm == "engine":
                rule = setup.rules[setup.traced.engine_name(group["name"])]
                expected = hf.WEIGHT_DECAY * rule.weight_decay.value(ratios)
            else:
                expected = hf.WEIGHT_DECAY
                assert group["betas"] == hf.BETAS and group["eps"] == hf.EPS
            assert group["weight_decay"] == pytest.approx(0.0 if vector else expected), (arm, group["params"][0].shape)
    assert any(g["params"][0].ndim >= 2 and g["weight_decay"] > 0 for g in optimizer.param_groups)


def test_every_arm_steps_on_the_raw_gradient_and_sees_the_same_training_batches_for_a_seed(toy, monkeypatch, tmp_path):
    root = synthetic_cifar(tmp_path)
    nets, raw, steps, seen, running = [], {}, [], {}, []
    real_make, real_loss, real_batch, real_step = ht.make_arm, ht.loss_fn, ht.step_batch, torch.optim.AdamW.step

    def make(*args):
        net, optimizer = real_make(*args)
        nets.append(net)
        return net, optimizer

    def loss(output, eps):
        value = real_loss(output, eps)
        if value.requires_grad:                              # the raw gradient of this step, before any backward
            params = list(nets[-1].parameters())
            raw.update(zip(map(id, params), torch.autograd.grad(value, params, retain_graph=True)))
        return value

    def step(self, *args, **kwargs):                         # the gradient the optimizer is handed
        steps.append([torch.equal(p.grad, raw[id(p)]) for g in self.param_groups for p in g["params"]])
        return real_step(self, *args, **kwargs)

    def batch(images, seed, step_index, n):
        out = real_batch(images, seed, step_index, n)
        seen.setdefault((running[0], seed), []).append((step_index, out))
        return out

    def halve(parameters, *args, **kwargs):                  # any clipping reached through torch would change grads
        for p in parameters:
            p.grad.mul_(0.5)
        return torch.tensor(2.0)

    monkeypatch.setattr(ht, "make_arm", make)
    monkeypatch.setattr(ht, "loss_fn", loss)
    monkeypatch.setattr(ht, "step_batch", batch)
    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", halve)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_value_", halve)
    cond = (64, 128, 1, 1)
    for arm in ARMS3:
        running[:] = [arm]
        for seed in (1, 2):
            record = ht.train(TOY, ht.Point(arm, cond, -18, seed), root, toy.rules, toy.factors, toy.branches)
            assert not record["diverged"] and 0 < record["val"] < 10 and 0 < record["test"] < 10
    assert len(steps) == len(ARMS3) * 2 * TOY.steps and all(ok and all(ok) for ok in steps)
    for seed in (1, 2):
        reference = seen["sp", seed]
        assert [step for step, _ in reference] == [0, 1]
        for arm in ("mup", "engine"):
            for (_, a), (_, b) in zip(reference, seen[arm, seed]):
                assert torch.equal(a[0][0], b[0][0]) and torch.equal(a[0][1], b[0][1]) and torch.equal(a[1], b[1])
    assert not torch.equal(seen["sp", 1][0][1][1], seen["sp", 2][0][1][1])                 # the seed changes the data
    assert not torch.equal(seen["sp", 1][0][1][1], seen["sp", 1][1][1][1])                 # so does the step


def test_a_batch_is_a_function_of_seed_and_step_only_not_of_the_init_rng(tmp_path):
    images = hd.load_cifar(synthetic_cifar(tmp_path), 10, 10)
    torch.manual_seed(0)
    first = hd.step_batch(images, 3, 5, 4)
    torch.manual_seed(12345)
    torch.rand(100)
    again = hd.step_batch(images, 3, 5, 4)
    assert torch.equal(first[0][0], again[0][0]) and torch.equal(first[0][1], again[0][1])
    assert torch.equal(first[1], again[1])
    assert not torch.equal(first[1], hd.step_batch(images, 3, 6, 4)[1])
    assert not torch.equal(first[1], hd.step_batch(images, 4, 5, 4)[1])


def test_validation_and_test_batches_are_fixed_and_cover_every_image_once(tmp_path, monkeypatch):
    monkeypatch.setattr(ht, "EVAL_CHUNK", 3)
    data = ht.load_data(synthetic_cifar(tmp_path), 10, 10, "cpu")
    again = ht.eval_chunks(data.images, "val", hf.VAL_SEED, "cpu")
    assert len(data.val) == len(data.test) == 4 and sum(len(e) for _, e in data.val) == 10
    assert all(torch.equal(a[1], b[1]) and torch.equal(a[0][0], b[0][0]) for a, b in zip(data.val, again))
    assert not torch.equal(data.val[0][1], data.test[0][1])
    monkeypatch.setattr(hd, "diffusion_batch", lambda x0, generator: ((x0, x0[:, :1, 0, 0]), x0))   # eps = the image
    for split in ("val", "test"):
        chunks = ht.eval_chunks(data.images, split, 0, "cpu")
        got = [tuple(image.flatten().tolist()) for _, eps in chunks for image in eps]
        want = [tuple(hd.pixels(image).flatten().tolist()) for image in getattr(data.images, split)]
        assert sorted(got) == sorted(want) and len(set(want)) == 10                     # every index, exactly once


# ---------------------------------------------------------------- refusals

@pytest.fixture(scope="module")
def toy_trace():
    return hd.trace_hdit(toy_bases(TOY))


@pytest.fixture
def real_derivation(toy, toy_trace, monkeypatch):
    """`hdit_engine` with a private toy trace and an issue-free stand-in for the derivation."""
    derivation = types.SimpleNamespace(issues=[], unresolved=[], factors=toy.factors, stated=["s"], coupled={},
                                       joint_optimality_unchecked=[])

    def traced_at(bases):
        assert bases == toy_bases(TOY)
        return deepcopy(toy_trace)

    monkeypatch.setattr(hd, "trace_hdit", traced_at)
    monkeypatch.setattr(hd, "derive_for", lambda graph, optimizer: derivation)
    monkeypatch.setattr(ht, "factor_branches", lambda d: dict.fromkeys(d.factors, ()))  # the stand-in records none
    return derivation


def patched(monkeypatch, rules):
    monkeypatch.setattr(hf, "parameterize", lambda derivation, optimizer: rules)


def test_engine_refuses_a_derivation_with_issues(toy, real_derivation, monkeypatch):
    patched(monkeypatch, toy.rules)
    assert ht.derive_engine(TOY).rules == toy.rules
    monkeypatch.setattr(hd, "derive_for", lambda graph, optimizer: types.SimpleNamespace(issues=["synthetic issue"], unresolved=["synthetic issue"]))
    with pytest.raises(RuntimeError, match="derivation issues"):
        ht.derive_engine(TOY)


@pytest.mark.parametrize("change, message", [
    ({"lr": Undetermined("synthetic")}, "undetermined"),
    ({"eps": Undetermined("synthetic")}, "undetermined"),
    ({"weight_decay": Undetermined("synthetic")}, "undetermined"),
    ({"one_minus_beta1": Undetermined("synthetic")}, "undetermined"),
    ({"one_minus_beta2": Undetermined("synthetic")}, "undetermined"),
    ({"plain_step": False}, "cannot execute"),
    ({"gradient_coupled_l2": True}, "cannot execute"),
])
def test_engine_refuses_a_rule_it_cannot_execute_or_the_theory_leaves_undetermined(toy, real_derivation, monkeypatch,
                                                                                   change, message):
    name = next(n for n, rule in toy.rules.items() if rule.lr is not None)
    patched(monkeypatch, {**toy.rules, name: dataclasses.replace(toy.rules[name], **change)})
    with pytest.raises(RuntimeError, match=message) as refusal:
        ht.derive_engine(TOY)
    assert name in str(refusal.value)


def test_engine_accepts_a_frozen_parameter_that_has_no_step(toy, real_derivation, monkeypatch):
    name = next(n for n, rule in toy.rules.items() if rule.lr is not None)
    frozen = dataclasses.replace(toy.rules[name], lr=None, eps=None, weight_decay=None, one_minus_beta1=None,
                                 one_minus_beta2=None, plain_step=False)
    patched(monkeypatch, {**toy.rules, name: frozen})
    assert ht.derive_engine(TOY).rules[name] is frozen


def test_engine_refuses_a_derivation_whose_setup_it_refuses_at_the_proxy(toy, real_derivation, monkeypatch):
    patched(monkeypatch, toy.rules)
    groups = ht.engine_groups

    def refusing_at(cond):
        def engine_groups(p, setup, net, at, lr):
            if at == cond:
                raise DerivationError("synthetic refusal")
            return groups(p, setup, net, at, lr)
        return engine_groups

    monkeypatch.setattr(ht, "engine_groups", refusing_at((64, 128, 1, 1)))
    assert ht.derive_engine(TOY).refused[(64, 128, 1, 1)] == "DerivationError: synthetic refusal"
    monkeypatch.setattr(ht, "engine_groups", refusing_at(PROXY))
    with pytest.raises(RuntimeError, match="refuses its setup at the proxy"):
        ht.derive_engine(TOY)


def test_the_report_pins_the_init_draw_the_factors_and_the_unchecked_notes(toy, real_derivation, monkeypatch, tmp_path):
    patched(monkeypatch, toy.rules)
    pinned = ht.derive_engine(TOY)
    monkeypatch.setattr(ht, "train", landscape_train())
    ht.execute(InlinePool(), TOY, tmp_path, "unused", pinned)
    variants = {}
    traced_at = hd.trace_hdit

    def redrawn(bases):                                                             # another draw of an init std
        traced = traced_at(bases)
        name, (kind, value) = next(iter(traced.base_init.items()))
        traced.base_init[name] = (kind, value * 1.01)
        return traced

    with monkeypatch.context() as patch:
        patch.setattr(hd, "trace_hdit", redrawn)
        variants["draw"] = ht.derive_engine(TOY)
    for name, change in (("factors", {"factors": {"merge.proj": Mono.of(width_mid=-1)}}),
                         ("unchecked", {"joint_optimality_unchecked": [Verdict(Checked.KEPT, None, "synthetic note")]}),
                         ("coupled", {"coupled": {"mu[x]": Verdict(Checked.SAMPLED, ("x",), "synthetic")}})):
        monkeypatch.setattr(hd, "derive_for", lambda graph, optimizer, change=change: types.SimpleNamespace(
            **{**vars(real_derivation), **change}))
        variants[name] = ht.derive_engine(TOY)
    assert "merge.proj: width_mid" in variants["factors"].report and "synthetic note" in variants["unchecked"].report
    assert "mu[x]: synthetic" in variants["coupled"].report
    for name, derived in variants.items():
        assert derived.report != pinned.report, name
        with pytest.raises(ValueError, match="engine.txt differs"):
            ht.execute(InlinePool(), TOY, tmp_path, "unused", derived)
    ht.execute(InlinePool(), TOY, tmp_path, "unused", pinned)                       # the pinned one resumes


def test_the_results_directory_refuses_a_different_protocol_budget_or_engine_report(tmp_path, monkeypatch):
    run_synthetic(tmp_path, monkeypatch, landscape_train())
    monkeypatch.setattr(ht, "train", landscape_train())
    with pytest.raises(ValueError, match="protocol.json differs"):
        ht.execute(InlinePool(), dataclasses.replace(P, steps=299), tmp_path, "unused", SYNTHETIC)
    with pytest.raises(ValueError, match="engine.txt differs"):
        ht.execute(InlinePool(), P, tmp_path, "unused", ht.Derived({}, {}, {}, "another report\n"))
    runs = ht.load_runs(tmp_path, P)
    (tmp_path / "budget.json").write_text(json.dumps(dataclasses.asdict(ht.budget_for(1.5))))
    with pytest.raises(ValueError, match="budget.json differs"):
        ht.write_budget(tmp_path, runs, P)
    (tmp_path / "budget.json").write_text(json.dumps(dataclasses.asdict(ht.budget_for(1 / 53)), indent=1))
    assert ht.write_budget(tmp_path, runs, P) == ht.budget_for(1 / 53)
    ht.execute(InlinePool(), P, tmp_path, "unused", SYNTHETIC)                         # unchanged: resumes


def test_runs_of_different_engine_trees_are_refused_by_the_run_and_the_analysis(tmp_path, monkeypatch):
    run_synthetic(tmp_path, monkeypatch, landscape_train())
    ht.analyze(tmp_path)
    victim = next((tmp_path / "runs").glob("*_engine_*.json"))
    record = json.loads(victim.read_text())
    record["code"]["tree"] = "f" * 40
    victim.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="different tensor_engine trees"):
        ht.analyze(tmp_path)
    with pytest.raises(ValueError, match="different tensor_engine trees"):
        ht.execute(InlinePool(), P, tmp_path, "unused", SYNTHETIC)
    for path in (tmp_path / "runs").glob("*.json"):                                    # all one tree, but not this one
        stale = json.loads(path.read_text())
        stale["code"]["tree"] = "f" * 40
        path.write_text(json.dumps(stale))
    ht.analyze(tmp_path)
    assert [path.name for path in ht.plot(tmp_path)] == ["hdit_loss.png", "hdit_optimum.png"]   # one, if not current
    with pytest.raises(ValueError, match="different tensor_engine trees"):
        ht.execute(InlinePool(), P, tmp_path, "unused", SYNTHETIC)


def test_the_plot_refuses_runs_of_different_engine_trees(tmp_path, monkeypatch):
    run_synthetic(tmp_path, monkeypatch, landscape_train(), dataclasses.replace(P, sweeps=("lm",)))
    victim = next((tmp_path / "runs").glob("*_engine_*.json"))
    record = json.loads(victim.read_text())
    record["code"]["tree"] = "f" * 64
    victim.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="different tensor_engine trees"):
        ht.plot(tmp_path)


def test_a_muP_run_file_at_the_proxy_is_refused_since_the_proxy_is_sps(tmp_path, monkeypatch):
    runs = run_synthetic(tmp_path, monkeypatch, landscape_train(), dataclasses.replace(P, sweeps=("lm",)))
    sp = ht.Point("sp", PROXY, -18, 1)
    stray = {**json.loads(ht.run_path(tmp_path, sp).read_text()), "arm": "mup"}
    ht.run_path(tmp_path, ht.Point("mup", PROXY, -18, 1)).write_text(json.dumps(stray))
    for call in (lambda: ht.load_runs(tmp_path, P), lambda: ht.analyze(tmp_path)):
        with pytest.raises(ValueError, match="muP runs at the proxy"):
            call()
    assert runs[("mup", *PROXY)] is runs[("sp", *PROXY)]


def test_a_mup_with_dropped_seeds_reads_only_seed_1_of_sps_proxy_runs(tmp_path, monkeypatch):
    runs = run_synthetic(tmp_path, monkeypatch, landscape_train(seconds=60.0, seed_shift={"sp": 0.5}),
                         dataclasses.replace(P, sweeps=("wo",)))
    budget = ht.read_budget(tmp_path)
    assert budget.mup_seeds == (1,)
    fits = ht.sweep_fits(runs, P, budget, "wo", {})
    assert fits["sp"][0].optimum == pytest.approx(-9.0) and len(fits["sp"][0].seed_optima) == 3
    assert fits["mup"][0].optimum == pytest.approx(-9.5) and fits["mup"][0].seed_optima == pytest.approx([-9.5])
    assert {s for _, s in runs[("mup", *PROXY)]} == {1, 2, 3}                    # SP's seeds 2 and 3 are there, unread
    spread = ht.proxy_spread(runs, dataclasses.replace(P, sweeps=("wo",)), budget)
    assert spread["sd"]["mup"] is None and spread["sd"]["sp"] == pytest.approx(0.5)


def test_the_cli_refuses_a_data_folder_without_the_cifar_batches_before_deriving(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ht, "run", lambda *args: pytest.fail("a derivation was started"))
    (tmp_path / "data_batch_1").write_bytes(b"")
    with pytest.raises(SystemExit):
        ht.main(["run", "--data", str(tmp_path)])
    err = capsys.readouterr().err
    assert "lacks" in err and "data_batch_2" in err and "data_batch_1" not in err


def test_the_cli_requires_a_data_folder(monkeypatch, capsys):
    monkeypatch.setattr(ht, "run", lambda *args: pytest.fail("a run started without a data folder"))
    with pytest.raises(SystemExit):
        ht.main(["run", "--out", "o"])
    assert "--data" in capsys.readouterr().err


def test_the_cli_builds_the_registered_protocol(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(ht, "run", lambda *args: seen.append(args))
    root = synthetic_cifar(tmp_path)
    ht.main(["run", "--data", root, "--out", "o", "--workers", "2"])
    ht.main(["run", "--data", root, "--steps", "5", "--sweeps", "wo", "lm"])
    assert seen[0] == (P, "o", root, 2) and P.steps == 300 and P.batch == 32
    assert seen[1][0] == dataclasses.replace(P, steps=5, sweeps=("wo", "lm")) and seen[1][3] == 4


def synthetic_report(**changed):
    """An engine.txt with a one-line body per section, `changed` replacing bodies by the section's first word."""
    bodies = {header: changed.get(header.split()[0].lower(), f"- {header} body") for header in ht.REPORT_SECTIONS}
    return "\n\n".join(f"{header}\n{body}" for header, body in bodies.items()) + "\n"


def test_the_real_report_splits_into_its_sections_and_equals_itself(toy):
    sections = ht.report_sections(toy.report)
    assert list(sections) == list(ht.REPORT_SECTIONS)
    assert "\n\n".join(f"{header}\n{body}" for header, body in sections.items()) + "\n" == toy.report
    assert set(ht.compare_reports(toy.report, toy.report).values()) == {"identical"}


@pytest.mark.parametrize("section, keyword", [("Rules", "rules"), ("Stated assumptions", "stated"),
                                              ("Coupled entries", "coupled")])
def test_a_changed_section_is_reported_in_its_section_only(section, keyword):
    pinned, current = synthetic_report(), synthetic_report(**{keyword: "- changed line"})
    outcome = ht.compare_reports(pinned, current)
    assert list(outcome) == list(ht.REPORT_SECTIONS)
    assert [h for h, o in outcome.items() if o != "identical"] == [section]
    assert f"-- {section} body" in outcome[section] and "+- changed line" in outcome[section]
    assert outcome[section].startswith("--- pinned\n+++ current")


def test_a_section_missing_from_one_report_is_a_difference():
    outcome = ht.compare_reports(synthetic_report(), "Rules\n- Rules body\n")
    assert outcome["Rules"] == "identical" and "Stated assumptions" not in ht.report_sections("Rules\nx\n")
    assert "-- Stated assumptions body" in outcome["Stated assumptions"]


def test_the_engine_command_compares_a_fresh_derivation_with_the_pinned_report(tmp_path, monkeypatch, capsys):
    pinned = synthetic_report()
    run_synthetic(tmp_path, monkeypatch, landscape_train(), derived=ht.Derived({}, {}, {}, pinned))
    derived = []
    monkeypatch.setattr(ht, "derive_engine", lambda p: derived.append(p) or ht.Derived(
        {}, {}, {}, synthetic_report(rules="- other rule", stated="- other assumption")))
    ht.main(["engine", "--out", str(tmp_path)])
    text = capsys.readouterr().out
    assert derived == [P]
    for which in ("pinned", "current"):
        assert f"{which} tensor_engine tree: {ht.tree_hash()}\n" in text + "\n"
    blocks = {block.split(":", 1)[0]: block for block in text.split("\n\n")[1:]}
    assert set(blocks) == set(ht.REPORT_SECTIONS)
    for header, block in blocks.items():
        changed = header in ("Rules", "Stated assumptions")
        assert ("identical" not in block) == changed and ("+- other" in block) == changed, header


def test_experiments_use_only_the_public_api():
    for module in (ht, hd):
        for node in ast.walk(ast.parse(Path(module.__file__).read_text())):
            if isinstance(node, ast.Import):
                assert not any(alias.name.split(".")[0] == "tensor_engine" for alias in node.names), module.__name__
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "tensor_engine":
                if node.module == "tensor_engine":
                    assert {alias.name for alias in node.names} <= set(tensor_engine.__all__), module.__name__
                else:
                    assert node.module == "tensor_engine.model_zoo.hdit", node.module


# ---------------------------------------------------------------- the analysis on known landscapes

def analyze_landscape(tmp_path, monkeypatch, **options):
    run_synthetic(tmp_path, monkeypatch, landscape_train(**options))
    return ht.analyze(tmp_path)


def test_analysis_on_a_landscape_with_known_answers(tmp_path, monkeypatch):
    summary = analyze_landscape(tmp_path, monkeypatch, sp_flat_below=True)
    assert json.loads((tmp_path / "summary.json").read_text()) == summary
    wo = summary["sweeps"]["wo"]
    assert wo["x"] == [0, -1, 1, 2] and wo["arms"]["engine"]["slope"] == pytest.approx(0.0, abs=1e-9)
    sp_optima = [-9.0, -9.0, -9.5, -10.0]                                          # x 0, -1, 1, 2: flat below
    assert [f["optimum"] for f in wo["arms"]["sp"]["fits"]] == pytest.approx(sp_optima)
    offsets = [o - round(o / 0.5) * 0.5 for o in sp_optima]                        # from each fit's centre grid point
    assert wo["arms"]["sp"]["slope"] == pytest.approx(verdicts.drift_slope(wo["x"], sp_optima, offsets)) == pytest.approx(-0.35)
    assert wo["arms"]["sp"]["above_proxy"] == pytest.approx(-0.5)                 # without the below-proxy condition
    assert wo["arms"]["engine"]["above_proxy"] == pytest.approx(0.0, abs=1e-9)
    assert wo["engine"] == {"pass": None, "why": hf.UNDECIDED}                      # a fixed optimum: undecided, no test
    assert wo["noisy_proxy"] is False and wo["complete"] is True
    lo = summary["sweeps"]["lo"]
    assert lo["arms"]["sp"]["slope"] == pytest.approx(-0.25) and "above_proxy" not in lo["arms"]["sp"]
    w = summary["sweeps"]["w"]
    assert w["arms"]["sp"]["slope"] == pytest.approx(-0.35) and w["target"] == [128, 256, 1, 1]
    pair = summary["sweeps"]["wm_lm"]                                              # both axes double: -0.5 - 0.25 per x
    assert pair["arms"]["sp"]["slope"] == pytest.approx(-0.75)
    assert summary["overall"] == {"transfers_along_every_axis_and_pair": None, "failing": [], "refused": [],
                                  "incomplete": []}
    assert summary["design"]["delta"] == pytest.approx(DELTA) and summary["design"]["seeds"] is None
    claim = wo["claims"]["Engine vs tuned SP"]
    assert claim["equivalent"] and claim["delta"] == summary["design"]["delta"] and claim["diffs"] == [0.0] * 2
    assert summary["proxy"]["noisy_proxy"] is False and summary["proxy"]["sd"]["engine"] == pytest.approx(0.0, abs=1e-9)
    assert summary["engine_tree"] == ht.tree_hash() and summary["budget"]["load_factor"] == pytest.approx(1 / 53)


def test_a_drift_is_reported_as_its_slope_and_left_undecided(tmp_path, monkeypatch):
    """No calibrated test (`hf.UNDECIDED`): a width or depth drift, or one seed's alone, moves the slope, not a verdict."""
    width = analyze_landscape(tmp_path / "a", monkeypatch, engine_width=-0.5)
    depth = analyze_landscape(tmp_path / "b", monkeypatch, engine_depth=0.5)["sweeps"]
    for name, s in width["sweeps"].items():
        assert s["engine"] == {"pass": None, "why": hf.UNDECIDED}, name
        assert s["arms"]["engine"]["slope"] == pytest.approx(-0.5 if {ht.WO, ht.WM} & set(ht.SWEEPS[name].axes) else 0.0, abs=1e-9), name
    for name in ("lo", "lm", "l", "wo_lm", "wm_lo", "wm_lm"):
        assert depth[name]["engine"]["pass"] is None and depth[name]["arms"]["engine"]["slope"] == pytest.approx(0.5)
    assert width["overall"]["transfers_along_every_axis_and_pair"] is None and width["overall"]["failing"] == []
    straddle = analyze_landscape(tmp_path / "c", monkeypatch, engine_seed_width=(0.0, 0.0, 2.4 * TAU))["sweeps"]["wo"]
    assert straddle["arms"]["engine"]["slope"] == pytest.approx(0.8 * TAU)     # the seed-averaged optimum's line


def test_an_undetermined_engine_optimum_fails_its_sweeps_and_the_overall_rule(tmp_path, monkeypatch):
    summary = analyze_landscape(tmp_path, monkeypatch, diverge=("engine",))
    assert all(s["engine"] == {"pass": False, "why": "undetermined"} for s in summary["sweeps"].values())
    assert summary["overall"]["transfers_along_every_axis_and_pair"] is False
    assert summary["overall"]["failing"] == list(ht.SWEEPS)


def test_a_noisy_proxy_is_labelled_without_changing_a_verdict(tmp_path, monkeypatch):
    summary = analyze_landscape(tmp_path, monkeypatch, seed_shift={"engine": 0.5})
    assert summary["proxy"]["sd"]["engine"] == pytest.approx(0.5) and summary["proxy"]["noisy_proxy"] is True
    assert summary["proxy"]["seed_optima"]["engine"] == pytest.approx([-9.5, -9.0, -8.5])
    assert all(s["noisy_proxy"] for s in summary["sweeps"].values())
    assert all(s["engine"]["pass"] is None for s in summary["sweeps"].values())           # verdicts unchanged
    text = ht.format_summary(summary)
    assert "[noisy proxy]" in text and "Noisy proxy: yes" in text and "SD 0.50" in text


def test_a_proxy_whose_engine_has_no_seed_spread_is_undetermined_not_quiet(tmp_path, monkeypatch):
    summary = analyze_landscape(tmp_path, monkeypatch, diverge=("engine",))
    assert summary["proxy"]["sd"]["engine"] is None and summary["proxy"]["noisy_proxy"] is None
    assert all(s["noisy_proxy"] is None for s in summary["sweeps"].values())
    text = ht.format_summary(summary)
    assert "Noisy proxy: undetermined" in text and "[noisy proxy]" not in text


def test_overall_fails_on_a_complete_failing_sweep_and_is_otherwise_undecided():
    def sweep(passed, complete=True, refused=()):
        return {"complete": complete, "engine": {"pass": passed}, "refused": list(refused)}
    nine = {name: sweep(None) for name in ht.SWEEPS}
    assert ht.overall(nine) == {"transfers_along_every_axis_and_pair": None, "failing": [], "refused": [],
                                "incomplete": []}
    assert ht.overall({**nine, "lm": sweep(False), "lo": sweep(False)}) == {
        "transfers_along_every_axis_and_pair": False, "failing": ["lo", "lm"], "refused": [],
        "incomplete": []}    # in SWEEPS' order
    open_sweep = ht.overall({**nine, "lo": sweep(False, complete=False)})
    assert open_sweep == {"transfers_along_every_axis_and_pair": None, "failing": [], "refused": [],
                          "incomplete": ["lo"]}    # not judged while open
    refused = ht.overall({**nine, "wo": sweep(None, refused=[{"condition": [64, 64, 1, 1], "reason": "r"}])})
    assert refused == {"transfers_along_every_axis_and_pair": None, "failing": [], "refused": ["wo"], "incomplete": []}
    some = {name: nine[name] for name in ("wo", "wm")}
    assert ht.overall(some)["incomplete"] == [name for name in ht.SWEEPS if name not in some]    # the rest have not run


def test_the_report_carries_every_registered_quantity(tmp_path, monkeypatch):
    summary = analyze_landscape(tmp_path, monkeypatch, sp_flat_below=True, engine_width=0.5)
    text = ht.format_summary(summary)
    for needle in ("### wo sweep", "### wm_lm sweep", f"Engine verdict: **undecided** ({hf.UNDECIDED})",
                   "| slope | slope above proxy |", "Slopes: octaves per doubling, descriptive",
                   "Paired claims (from the proxy): Δ",
                   "Engine vs tuned SP:", "Engine vs SP transfer:", "Engine vs muP transfer:",
                   "Tuned engine vs tuned muP:", "Paired test-loss differences", "Signed per-seed optimum shift",
                   "Optimum shift, target - proxy (octaves)", "| engine at proxy lr |", "| sp tuned |",
                   "Noisy proxy: no", "Transfers along every axis and pair: None", "Failing: []",
                   "load factor"):
        assert needle in text, needle
    lo = text.split("### lo sweep")[1].split("###")[0]
    assert "Engine vs muP transfer" not in lo and "slope above proxy" not in lo
    wo = summary["sweeps"]["wo"]
    assert set(wo["claims"]) == set(ht.CLAIMS) and set(summary["sweeps"]["lo"]["claims"]) == {
        "Engine vs tuned SP", "Engine vs SP transfer"}
    assert wo["claims"]["Engine vs tuned SP"]["seeds"] == [2, 3]
    assert wo["claims"]["Engine vs muP transfer"]["diffs"] is not None
    assert len(wo["seed_shift"]["engine"]["values"]) == 3 and wo["seed_shift"]["engine"]["min"] == pytest.approx(1.0)
    assert wo["shift"]["engine"] == pytest.approx(1.0) and wo["shift"]["sp"] == pytest.approx(-1.0)


def test_test_loss_never_reaches_a_selection(tmp_path, monkeypatch):
    results = {}
    for shift in (0.0, 3.0, -2.0):
        runs = run_synthetic(tmp_path / f"s{shift}", monkeypatch, landscape_train(test_shift=shift))
        summary = ht.analyze(tmp_path / f"s{shift}")
        selected = {name: {"arms": s["arms"], "engine": s["engine"],
                           "proxy_lr": {a: r and r["log2_lr"] for a, r in s["transfer"].items()},
                           "tuned_lr": {a: r and r["log2_lr"] for a, r in s["tuned"].items()}}
                    for name, s in summary["sweeps"].items()}
        results[shift] = (selected, {k: sorted(v) for k, v in runs.items()}, summary["sweeps"]["wo"]["tuned"]["sp"])
    for shift in (3.0, -2.0):
        assert results[shift][0] == results[0.0][0] and results[shift][1] == results[0.0][1]
    assert len({round(results[s][2]["mean"], 6) for s in results}) == 3                  # the test losses do differ


def test_only_the_registered_sweeps_listed_in_the_protocol_run(tmp_path, monkeypatch):
    p = dataclasses.replace(P, sweeps=("lm",))
    runs = run_synthetic(tmp_path, monkeypatch, landscape_train(), p)
    assert {k[1:] for k in runs if k[0] == "engine"} == set(ht.conditions(p, "lm"))
    assert not any(k[0] == "mup" and k[1:] != PROXY for k in runs)
    summary = ht.analyze(tmp_path)
    assert list(summary["sweeps"]) == ["lm"] and summary["overall"]["transfers_along_every_axis_and_pair"] is None
    assert set(summary["proxy"]["seed_optima"]) == {"sp", "engine"}
    assert [path.name for path in ht.plot(tmp_path)] == ["hdit_loss.png", "hdit_optimum.png"]


# ---------------------------------------------------------------- run records and a toy end-to-end run

def test_run_files_are_named_by_condition_arm_lr_and_seed_and_carry_the_registered_fields(tmp_path, monkeypatch):
    run_synthetic(tmp_path, monkeypatch, landscape_train(), dataclasses.replace(P, sweeps=("wo_lm",)))
    name = "o64_m64_do1_dm2_engine_k-18_s3.json"
    record = json.loads((tmp_path / "runs" / name).read_text())
    assert set(record) == {"arm", "condition", "log2_lr", "seed", "steps", "val", "test", "diverged", "seconds", "code"}
    assert record["condition"] == [64, 64, 1, 2] and record["log2_lr"] == -9.0 and record["seed"] == 3
    assert set(record["code"]) == {"commit", "dirty", "tree"}
    assert ht.run_path(Path("x"), ht.Point("sp", (16, 32, 1, 1), -19, 1)).name == "o16_m32_do1_dm1_sp_k-19_s1.json"


def test_a_real_run_record_has_the_registered_fields(toy, tmp_path):
    point = ht.Point("engine", (32, 64, 1, 1), -18, 1)
    record = ht.train(TOY, point, synthetic_cifar(tmp_path), toy.rules, toy.factors, toy.branches)
    assert set(record) == {"arm", "condition", "log2_lr", "seed", "steps", "val", "test", "diverged", "seconds", "code"}
    assert record["steps"] == TOY.steps and re.fullmatch("[0-9a-f]{40}", record["code"]["commit"])
    assert record["code"]["tree"] == hf.tree_hash() and isinstance(record["code"]["dirty"], bool)


def test_a_diverging_run_records_no_losses_and_flags_divergence(toy, tmp_path):
    root = synthetic_cifar(tmp_path)
    for arm in ARMS3:
        cond = (64, 128, 1, 1)
        record = ht.train(dataclasses.replace(TOY, steps=10), ht.Point(arm, cond, 40, 1), root, toy.rules, toy.factors, toy.branches)
        assert record["diverged"] is True and record["val"] is None and record["test"] is None


@pytest.mark.parametrize("val, test, diverged", [(1.5, math.nan, False), (math.nan, 2.5, True)])
def test_a_non_finite_test_loss_does_not_void_a_finite_val_loss(toy, monkeypatch, tmp_path, val, test, diverged):
    root = synthetic_cifar(tmp_path)
    data = ht.load_data(root, TOY.val_images, TOY.test_images, TOY.device)
    monkeypatch.setattr(ht, "evaluate", lambda net, chunks: val if chunks is data.val else test)
    record = ht.train(TOY, ht.Point("sp", PROXY, -18, 1), root, toy.rules, toy.factors, toy.branches)
    assert record["val"] == (None if math.isnan(val) else val)
    assert record["test"] == (None if math.isnan(test) else test)
    assert record["diverged"] is diverged


def test_toy_run_resumes_analyzes_and_plots(toy, tmp_path, monkeypatch):
    monkeypatch.setattr(ht, "SWEEPS", {"w": ht.Sweep(("width_outer", "width_mid"), (0, 1), True)})
    p = dataclasses.replace(TOY, sweeps=("w",))
    root = synthetic_cifar(tmp_path)
    out = tmp_path / "out"
    calls = []
    real = ht.train
    monkeypatch.setattr(ht, "train", lambda *args: calls.append(args[1]) or real(*args))
    ht.execute(InlinePool(), p, out, root, toy)
    files = sorted((out / "runs").glob("*.json"))
    assert len(files) == len(calls) == len(set(calls))
    assert {json.loads(f.read_text())["arm"] for f in files} == set(ARMS3)
    assert not any("_mup_" in f.name and "o32_m64" in f.name for f in files)           # muP reuses SP's proxy runs
    assert {pt.arm for pt in calls if pt.cond == PROXY} == {"sp", "engine"}
    assert {json.loads(f.read_text())["seed"] for f in files} == {1, 2, 3}
    for f in files:
        r = json.loads(f.read_text())
        assert not r["diverged"] and 0 < r["val"] < 10 and 0 < r["test"] < 10 and r["steps"] == p.steps
    assert (out / "engine.txt").read_text() == toy.report and ht.read_budget(out).load_factor < 1
    stamps = {f: f.stat().st_mtime_ns for f in files}
    calls.clear()
    ht.execute(InlinePool(), p, out, root, toy)                                         # resume: nothing to run
    assert calls == [] and {f: f.stat().st_mtime_ns for f in files} == stamps
    victim = next(f for f in files if "_engine_" in f.name and "o64" in f.name)
    victim.unlink()
    ht.execute(InlinePool(), p, out, root, toy)                                         # exactly the lost run again
    assert len(calls) == 1 and victim.exists() and {f: f.stat().st_mtime_ns for f in files if f != victim} == {
        f: s for f, s in stamps.items() if f != victim}
    summary = ht.analyze(out)
    assert json.loads((out / "summary.json").read_text()) == summary
    wo = summary["sweeps"]["w"]
    assert wo["complete"] and set(wo["arms"]) == set(ARMS3) and wo["target"] == [64, 128, 1, 1]
    assert wo["engine"]["pass"] is False and set(wo["claims"]) == set(ht.CLAIMS)          # two conditions: no slope
    budget = ht.read_budget(out)
    fits = ht.sweep_fits(ht.load_runs(out, p), p, budget, "w", {})
    for arm in ARMS3:                                                    # a transfer point iff a proxy optimum
        row = wo["transfer"][arm]
        assert (row is None) == (fits[arm][0].optimum is None)
        assert row is None or row["seeds"] == len(ht.transfer_seeds(budget, arm))
    assert wo["tuned"]["sp"]["seeds"] == 2 and wo["tuned"]["engine"]["seeds"] == 2
    assert "### w sweep" in ht.format_summary(summary)
    assert [path.name for path in ht.plot(out) if path.stat().st_size > 0] == ["hdit_loss.png", "hdit_optimum.png"]


def test_the_registered_width_sweeps_never_schedule_an_engine_cell_the_engine_refuses_and_report_it(toy, tmp_path,
                                                                                                      monkeypatch):
    p = dataclasses.replace(TOY, sweeps=("wo", "wm", "w"))         # the toy traces the width axes only
    setup = toy_setup(toy)

    def refused_by_setup(cond):
        try:
            ht.make_arm(p, "engine", cond, -9.0, 1, setup)
        except OpenBranchConstants:
            return True
        return False

    conds = list(dict.fromkeys(c for sweep in p.sweeps for c in ht.conditions(p, sweep)))
    expected = {c for c in conds if refused_by_setup(c)}
    assert expected == {c for sweep in ("wo", "wm") for c in ht.conditions(p, sweep)[1:]}     # one width moves alone
    assert {c for c in toy.refused if c in conds} == expected
    assert all(why.startswith("OpenBranchConstants: merge.proj.weight.init_std") for why in toy.refused.values())
    monkeypatch.setattr(ht, "train", landscape_train())
    ht.execute(InlinePool(), p, tmp_path, "unused", toy)
    assert ht.read_refused(tmp_path) == toy.refused
    runs = ht.load_runs(tmp_path, p)
    assert {c for c in conds if ("engine", *c) in runs} == set(conds) - expected
    assert all((arm, *c) in runs for c in expected for arm in ("sp", "mup"))
    summary = ht.analyze(tmp_path)
    text = ht.format_summary(summary)
    for sweep in ("wo", "wm"):
        s = summary["sweeps"][sweep]
        refused = [tuple(c) for c in s["conditions"][1:]]
        assert s["engine"] == {"pass": None, "why": "refused"}
        assert s["refused"] == [{"condition": list(c), "reason": toy.refused[c]} for c in refused]
        assert [f["why"] for f in s["arms"]["engine"]["fits"][1:]] == ["refused"] * 3
        assert s["transfer"]["engine"] is None and s["transfer"]["sp"] is not None
        for c in refused:
            assert f"Engine refused at {list(c)}, not run: {toy.refused[c]}" in text
    assert summary["sweeps"]["w"]["refused"] == [] and summary["sweeps"]["w"]["engine"]["pass"] is None
    assert summary["sweeps"]["w"]["engine"]["why"] == hf.UNDECIDED
    assert summary["overall"]["refused"] == ["wo", "wm"] and summary["overall"]["failing"] == []
    assert "| engine | (refused) | -9.00 | (refused) | (refused) |" in text and "Engine refused: ['wo', 'wm']" in text
    assert [path.name for path in ht.plot(tmp_path)] == ["hdit_loss.png", "hdit_optimum.png"]


def test_the_spawn_pool_path_runs_a_single_point(toy, tmp_path):
    root = synthetic_cifar(tmp_path)
    out = tmp_path / "out"
    with hf.spawn_pool(1) as pool:
        job = (TOY, root, toy.rules, toy.factors, toy.branches, str(out), ht.Point("sp", PROXY, -18, 1), hf.tree_hash())
        (out / "runs").mkdir(parents=True)
        point, record = pool.submit(ht.execute_job, job).result()
        assert point == job[-2] and ht.run_path(out, point).exists() and not record["diverged"]
        assert record["code"]["tree"] == hf.tree_hash()                     # the worker's hash is the driver's
        with pytest.raises(RuntimeError, match="is not the driver's"):
            pool.submit(ht.execute_job, (*job[:-1], "0" * 64)).result()


def test_every_job_carries_the_launch_tree_hash_and_a_worker_on_another_tree_refuses(tmp_path, monkeypatch):
    jobs = []
    worker = ht.execute_job
    monkeypatch.setattr(ht, "execute_job", lambda job: jobs.append(job) or worker(job))
    run_synthetic(tmp_path, monkeypatch, landscape_train(), dataclasses.replace(P, sweeps=("lm",)))
    # every arm at every condition: the seed-1 grid (centre -18 +- 3) and the three best-1 .. best+1 points at seeds 1-3.
    # Engine's optimum is -9 (k = -18) everywhere; SP's is -9 - 0.25 d for d lm doublings, which ties k = -18 and -19 at
    # d = 1 (the lowest index wins) and is k = -19 at d = 2. The target's transfer points (-18) have all run already.
    best = {("sp", 1): -18, ("sp", 2): -19, ("sp", 4): -19, ("engine", 1): -18, ("engine", 2): -18, ("engine", 4): -18}
    expected = {(arm, (*PROXY[:3], lm), k, s) for (arm, lm), b in best.items() for k, s in
                [(k, 1) for k in range(-21, -14)] + [(k, s) for k in (b - 1, b, b + 1) for s in (1, 2, 3)]}
    points = [job[-2] for job in jobs]
    assert len(points) == len(set(points)) == len(expected) == 78
    assert {(pt.arm, pt.cond, pt.k, pt.seed) for pt in points} == expected
    assert {job[-1] for job in jobs} == {hf.tree_hash()}
    monkeypatch.setattr(ht, "train", lambda *args: pytest.fail("a run started on the wrong tree"))
    with pytest.raises(RuntimeError, match="is not the driver's"):
        worker((*jobs[0][:-1], "0" * 64))


# ---------------------------------------------------------------- the real four-axis derivation

@pytest.fixture(scope="module")
def real():
    """The real 4-axis HDiT derivation (about 90 s), so the tests using it are slow."""
    return ht.derive_engine(P)


@pytest.mark.slow
def test_the_real_derivation_passes_the_refusals_and_is_pinned_by_its_report(real):
    assert real.rules and "Coupled entries" in real.report and "merge.proj.weight" in real.report
    assert ht.trace_engine(P).bases == dict(zip(ht.AXES, PROXY))


@pytest.mark.slow
def test_the_real_engine_groups_equal_the_base_values_at_the_proxy_and_the_rules_elsewhere(real):
    setup = ht.Setup(ht.trace_engine(P), real.factors, real.branches, real.rules)
    base_lr = 2.0 ** -9
    for cond in (PROXY, (64, 128, 2, 2), (16, 32, 1, 4), (128, 256, 4, 1)):     # widths jointly (merge's init)
        scale = dict(zip(ht.AXES, cond))
        ratios = setup.traced.ratios(scale)
        net, optimizer = ht.make_arm(P, "engine", cond, -9.0, 1, setup)
        assert len(optimizer.param_groups) == len(list(net.parameters()))
        for group in optimizer.param_groups:
            rule = real.rules[setup.traced.engine_name(group["name"])]
            vector = group["params"][0].ndim < 2
            assert group["lr"] == pytest.approx(base_lr * rule.lr.value(ratios)), (cond, group["name"])
            assert group["eps"] == pytest.approx(hf.EPS * rule.eps.value(ratios)), (cond, group["name"])
            expected = 0.0 if vector else hf.WEIGHT_DECAY * rule.weight_decay.value(ratios)
            assert group["weight_decay"] == pytest.approx(expected), (cond, group["name"])
            if cond == PROXY:
                assert group["lr"] == pytest.approx(base_lr) and group["eps"] == pytest.approx(hf.EPS)
                assert group["betas"] == pytest.approx(hf.BETAS)
                assert group["weight_decay"] == pytest.approx(0.0 if vector else hf.WEIGHT_DECAY)
        if cond != PROXY:
            assert any(g["lr"] != pytest.approx(base_lr) for g in optimizer.param_groups)
