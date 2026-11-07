"""experiments/hf_transfer.py: analysis on known landscapes, the schedule, and a toy end-to-end run of the CLI path."""
from __future__ import annotations

import dataclasses
import itertools
import json
import math
import pickle
import re
import statistics
import subprocess
import types

import numpy as np
import pytest
import torch
from packaging.version import Version

import experiments.hf_transfer as h
import tensor_engine
from experiments import verdicts
from tensor_engine import Undetermined
from tests.experiment_helpers import InlinePool, bowl

P = h.Protocol()
TOY = h.Protocol(steps=3, head_dim=16, seq=16, llama_batch=2, vit_batch=4, eval_windows=8, val_images=10,
                 test_images=10, proxy=(32, 2), widths=(32, 64), depths=(2, 3), radius=1, max_extensions=0,
                 max_shifts=0)
MATCHED = dataclasses.replace(TOY, matched_policies=True)
FOLLOWUP_P = h.Protocol(**h.FOLLOWUP)
INF = math.inf


def play(landscape, centre=-18, p=P, seeds=h.SEEDS):
    """Run the schedule against a landscape; returns the val losses it asked for and its multi-seed points."""
    val = {}
    while True:
        missing, points = h.plan(val, centre, p, seeds)
        if not missing:
            return val, points
        val.update({ks: landscape(*ks) for ks in missing})


def record(value):
    return {"val": None if value == INF else value, "test": None if value == INF else value + 0.5,
            "clipped_fraction": None}


def fill(runs, key, landscape, centre=-18, p=P):
    val, _ = play(landscape, centre, p, h.arm_seeds(p, key[0]))
    runs[key] = {ks: record(v) for ks, v in val.items()}


# ---------------------------------------------------------------- analysis on known landscapes

def test_vertex_recovers_parabola_and_rejects_concave_or_infinite():
    xs = [-9.5, -9.0, -8.5]
    assert h.vertex(xs, [bowl(-8.8)(k, 2) for k in (-19, -18, -17)]) == pytest.approx(-8.8)
    assert h.vertex(xs, [1.0, 1.2, 1.0]) is None
    assert h.vertex(xs, [1.0, 1.0, 1.0]) is None
    assert h.vertex(xs, [1.0, 0.9, INF]) is None


def test_seed_optimum_vertex_if_interior_else_best_point():
    xs = [-9.5, -9.0, -8.5]
    assert h.seed_optimum(xs, [1.3, 1.0, 1.1]) == pytest.approx(-9.0 + 0.5 * 0.2 / (2 * 0.4))
    assert h.seed_optimum(xs, [1.0, 1.2, 0.9]) == -8.5       # concave: its best of the three
    assert h.seed_optimum(xs, [1.0, 1.1, 1.3]) == -9.5       # vertex outside the points
    assert h.seed_optimum(xs, [INF, 1.0, INF]) == -9.0
    assert h.seed_optimum(xs, [INF, INF, INF]) is None


def test_interior_optimum_is_found_with_the_minimal_schedule():
    val, points = play(bowl(-9.2))
    assert points == [-19, -18, -17]
    assert len(val) == 7 + 2 * 3                              # seed-1 grid, then seeds 2 and 3 at three points
    fit = h.fit_condition(val, -18, P)
    assert fit.optimum == pytest.approx(-9.2)
    assert fit.best == -18 and fit.why is None


def test_grid_extends_toward_an_edge_minimum():
    val, _ = play(bowl(-6.2))                                 # past the seed-1 grid's top edge (log2 lr -7.5)
    lo, hi, missing = h.seed1_grid(val, -18, P)
    assert (lo, hi, missing) == (-21, -11, [])                # one extension of 2 points
    assert h.fit_condition(val, -18, P).optimum == pytest.approx(-6.2)


def test_monotone_landscape_is_undetermined_edge_after_the_extension_caps():
    val, points = play(lambda k, s: -k * h.LOG2_STEP)
    lo, hi, _ = h.seed1_grid(val, -18, P)
    assert hi - lo + 1 == 7 + P.max_extensions * P.extend_by
    assert len(points) == 3 + P.max_shifts
    fit = h.fit_condition(val, -18, P)
    assert fit.optimum is None and fit.why == "edge"


def test_infinite_neighbour_is_undetermined():
    val, _ = play(lambda k, s: bowl(-9.0)(k, s) if k <= -18 else INF)
    fit = h.fit_condition(val, -18, P)
    assert fit.best == -18 and fit.optimum is None and fit.why == "diverged neighbour"


def test_seed_disagreement_shifts_the_three_seed_window_outward_twice():
    def land(k, s):
        return bowl(-9.0 if s == 1 else -7.5)(k, s)
    val, points = play(land)
    assert points == [-19, -18, -17, -16, -15]
    assert h.fit_condition(val, -18, P).optimum == pytest.approx(-8.0)


TAU = verdicts.drift_tolerance(2)                        # both default sweeps span two doublings to their target
KAPPA = 2 * 0.1                                          # bowl()'s second derivative in log2 lr, nats per octave^2
DELTA = KAPPA * h.LOG2_STEP ** 2 / 8                     # a noise-free bowl's κ bound is κ itself


def test_each_sweeps_drift_tolerance_comes_from_its_doublings_to_the_target():
    assert h.doublings(P.proxy, h.target(P, "W"), (h.AXIS["W"],)) == math.log2(512 / 128) == 2
    assert h.doublings(P.proxy, h.target(P, "L"), (h.AXIS["L"],)) == math.log2(8 / 2) == 2
    assert h.doublings((32, 64, 1, 1), (128, 256, 1, 1), (0, 1)) == 2           # a pair grows both axes together
    with pytest.raises(ValueError, match="different doublings"):
        h.doublings((32, 64, 1, 1), (128, 128, 1, 1), (0, 1))
    runs = {(arm, w, 2): {} for arm in h.ARMS["W"] for w in P.widths}
    summary = h.analyze_model(runs, dataclasses.replace(P, widths=(128, 256, 512, 1024), sweeps=("W",)))
    assert summary["W"]["arms"]["engine"]["tolerance"] == verdicts.drift_tolerance(3) == 0.5 / 6


def test_per_seed_optima_and_arm_statistics_on_a_drifting_landscape():
    widths = (64, 128, 256, 512)
    optima = [-9 - 0.3 * math.log2(w / 128) for w in widths]
    fits = []
    for x0 in optima:
        val, _ = play(bowl(x0, seed_shift=0.1), centre=h.grid_index(x0))
        fits.append(h.fit_condition(val, h.grid_index(x0), P))
    stats = h.arm_stats([math.log2(w) for w in widths], fits, TAU)
    assert stats["determined"] and stats["tolerance"] == TAU
    assert stats["slope"] == pytest.approx(-0.3)
    assert stats["bounds"] == pytest.approx([-0.3, -0.3])          # on the line: no residual, no width
    assert stats["negative"] and stats["drifts"] and not stats["fixed"]
    assert fits[0].seed_optima == pytest.approx([optima[0] - 0.1, optima[0], optima[0] + 0.1])


def test_each_optimum_is_weighted_by_its_offset_from_its_fits_centre_point():
    axis, optima, bests = [6.0, 7.0, 8.0, 9.0], [-9.0, -9.2, -8.5, -9.1], [-18, -18, -17, -18]    # offsets 0, -0.2, 0, -0.1
    stats = h.arm_stats(axis, [h.Fit([], k, o, None, [o] * 3) for k, o in zip(bests, optima)], TAU)
    offsets = [0.0, -0.2, 0.0, -0.1]
    assert stats["bounds"] == pytest.approx(list(verdicts.drift_bounds(axis, optima, offsets)))
    assert stats["bounds"] != pytest.approx(list(verdicts.drift_bounds(axis, optima, [0.0] * 4)))
    assert stats["slope"] == pytest.approx(verdicts.drift_slope(axis, optima, offsets))
    assert stats["slope"] != pytest.approx(verdicts.drift_slope(axis, optima, [0.0] * 4))
    assert stats["fixed"] is verdicts.drift_fixed(axis, optima, offsets, TAU)


def test_slope_needs_three_points():
    fits = [h.Fit([], 0, o, None, [o] * 3) for o in (-9.0, -9.5)]
    stats = h.arm_stats([6.0, 7.0], fits, TAU)
    assert stats["slope"] is None and stats["bounds"] is None
    assert not (stats["fixed"] or stats["negative"] or stats["drifts"])


def stats_for(optima, axis=(6.0, 7.0, 8.0)):
    return h.arm_stats(list(axis), [h.Fit([], None if o is None else round(o / h.LOG2_STEP), o, None, [o] * 3) for o in optima], TAU)


def test_the_drift_verdicts_pass_fail_at_their_null_and_fire_on_a_mutant():
    axis = (6.0, 7.0, 8.0, 9.0)
    def line(slope, noise=(0.0,) * 4):
        return [-9.0 + slope * (x - 7) + e for x, e in zip(axis, noise)]
    assert h.engine_verdict(stats_for(line(0.0), axis))["pass"]
    assert not h.engine_verdict(stats_for(line(TAU), axis))["pass"]                    # the null's boundary: |β| = τ
    assert not h.engine_verdict(stats_for(line(-TAU), axis))["pass"]
    assert not h.engine_verdict(stats_for(line(2 * TAU), axis))["pass"]                # a mutant past τ
    wander = (0.3, -0.3, -0.3, 0.3)                                                     # slope 0, a wide residual
    assert stats_for(line(0.0, wander), axis)["slope"] == pytest.approx(0.0)
    assert not h.engine_verdict(stats_for(line(0.0, wander), axis))["pass"]
    def failure(optima):
        return h.engine_verdict(stats_for(optima, axis))["failure"]
    assert failure(line(0.0)) is None and failure(line(2 * TAU)) == "drifts" and failure(line(-2 * TAU)) == "drifts"
    assert failure(line(TAU)) == "unshown" and failure(line(0.0, wander)) == "unshown"    # neither shown fixed nor shown past ±τ
    assert failure([-9.0, None, -9.0, -9.0]) == "undetermined"
    assert stats_for(line(-0.5), axis)["negative"]                                     # SP's falling optimum
    assert not stats_for(line(0.0), axis)["negative"] and not stats_for(line(-0.5, wander), axis)["negative"]


@pytest.mark.parametrize("statistic, slope", [("fixed", TAU), ("fixed", -TAU), ("negative", 0.0)])
def test_each_drift_verdict_holds_its_level_at_its_null(statistic, slope):
    rng = np.random.default_rng(0)
    axis = (6.0, 7.0, 8.0, 9.0)
    draws = 4000
    hits = sum(stats_for([-9.0 + slope * (x - 7) + e for x, e in zip(axis, rng.normal(0, 0.1, 4))], axis)[statistic]
               for _ in range(draws))
    assert hits / draws <= verdicts.LEVEL + 3 * math.sqrt(verdicts.LEVEL * (1 - verdicts.LEVEL) / draws)


def test_width_gate_pass_fail_and_readings():
    flat, drifting = stats_for([-9.0, -9.0, -9.0]), stats_for([-8.5, -9.0, -9.5])
    noisy = stats_for([-9.0, -9.1, -9.0])                  # slope 0, but the residual SE leaves ±τ open (1 df)
    assert not noisy["fixed"] and not noisy["drifts"]
    sp_down = stats_for([-8.0, -9.0, -10.0])
    assert h.gate("W", {"engine": flat, "sp": sp_down, "mup": flat})["pass"]
    sp_up = stats_for([-10.0, -9.0, -8.0])
    assert h.gate("W", {"engine": flat, "sp": sp_up, "mup": flat})["checks"]["sp_drift"] is False
    broken = h.gate("W", {"engine": drifting, "sp": sp_down, "mup": drifting})
    assert not broken["pass"] and broken["reading"] == "finite-size first"
    assert h.gate("W", {"engine": drifting, "sp": sp_down, "mup": flat})["reading"] == "engine finding"
    assert h.gate("W", {"engine": drifting, "sp": sp_down, "mup": noisy})["reading"] is None      # μP inconclusive
    assert h.gate("W", {"engine": flat, "sp": sp_down, "mup": drifting})["reading"] is None
    for mup in (flat, drifting):    # unshown is no finding, whatever μP shows
        unshown = h.gate("W", {"engine": noisy, "sp": sp_down, "mup": mup})
        assert not unshown["pass"] and unshown["failure"] == "unshown" and unshown["reading"] == "unshown"
    undetermined = stats_for([-9.0, None, -9.0])
    assert h.gate("W", {"engine": undetermined, "sp": sp_down, "mup": flat})["pass"] is False


def test_sp_slope_with_two_determined_optima_fails_the_width_gate():
    flat = stats_for([-9.0, -9.0, -9.0])
    two_points = h.arm_stats([6.0, 7.0, 8.0, 9.0], [h.Fit([], 0, o, None, [o] * 3) for o in (-8.0, None, -9.0, None)],
                             TAU)
    assert two_points["slope"] is None
    assert h.gate("W", {"engine": flat, "sp": two_points, "mup": flat})["pass"] is False


def test_depth_gate_has_no_sp_criterion():
    flat = stats_for([-9.0, -9.0, -9.0])
    out = h.gate("L", {"engine": flat, "sp": stats_for([-9.0, -9.0, -9.0])})
    assert out["pass"] and "sp_drift" not in out["checks"]


def row(test, seeds=(1, 2, 3)):
    return {"test": list(test), "seed_ids": list(seeds)}


def test_claims_are_paired_by_seed_and_tested_at_delta():
    base = [1.00, 1.03, 0.98, 1.01, 0.99]
    for gap, matches in ((0.0, True), (DELTA, False), (-DELTA, False), (2 * DELTA, False)):   # pass, null, mutant
        c = h.claim(row([b + gap for b in base], range(1, 6)), row(base, range(1, 6)), DELTA)
        assert c["equivalent"] is matches and c["gap"] == pytest.approx(gap) and c["interval"] == pytest.approx([gap] * 2)
        assert c["non_inferior"] is (gap < DELTA)
    noisy = h.claim(row([1.00, 1.02, 1.01]), row([1.00, 1.00, 1.04]), DELTA)
    diffs = [0.0, 0.02, -0.03]
    assert noisy["diffs"] == pytest.approx(diffs) and noisy["interval"] == pytest.approx(verdicts.interval(diffs))
    assert noisy["equivalent"] is False and noisy["non_inferior"] is False     # the old range rule called these a match
    low, high = verdicts.interval(diffs)                                  # [-0.046, 0.039]: inside ±0.05
    assert h.claim(row([1.00, 1.02, 1.01]), row([1.00, 1.00, 1.04]), 0.05)["equivalent"] is bool(-0.05 < low and high < 0.05)


def test_the_range_rule_flip_is_gone_a_constant_gap_fails_at_any_seed_count():
    gap = 3 * DELTA                                          # worse by 3Δ on every seed; added seeds widen the ranges
    for seeds in (3, 5):
        reference = [1.0 + 0.1 * s for s in range(seeds)]
        c = h.claim(row([r + gap for r in reference], range(1, seeds + 1)), row(reference, range(1, seeds + 1)), DELTA)
        assert c["equivalent"] is False and c["non_inferior"] is False


def test_claims_report_why_they_are_untested_and_handle_divergence():
    assert h.claim(None, row([1.0] * 3), DELTA) is None
    unpaired = h.claim(row([1.0] * 3), row([1.0], (1,)), DELTA)
    assert unpaired["equivalent"] is None and unpaired["why"] == "not paired: seeds [1, 2, 3] vs [1]"
    shared = h.claim(row([9.0, 1.0, 1.1]), row([1.0, 1.0], (2, 3)), DELTA)             # only the seeds both rows ran pair
    assert shared["seeds"] == [2, 3] and shared["diffs"] == pytest.approx([0.0, 0.1]) and shared["why"] is None
    one = h.claim(row([1.0], (1,)), row([1.0], (1,)), DELTA)
    assert one["equivalent"] is None and one["why"] == "not paired: seeds [1] vs [1]"
    no_delta = h.claim(row([1.0, 1.1, 1.2]), row([1.0, 1.1, 1.2]), None)
    assert no_delta["equivalent"] is None and no_delta["why"] == "Δ undetermined" and no_delta["gap"] == 0.0
    ours_diverged = h.claim(row([INF, 1.0, 1.0]), row([1.0] * 3), DELTA)
    assert ours_diverged["equivalent"] is False and ours_diverged["non_inferior"] is False
    theirs_diverged = h.claim(row([1.0] * 4, range(1, 5)), row([INF, 1.0, 1.0, 1.0], range(1, 5)), DELTA)
    assert theirs_diverged["dropped"] == [1] and theirs_diverged["equivalent"] is False and theirs_diverged["non_inferior"]


def proxy_runs(engine, sp=bowl(-9.0)):
    runs = {}
    fill(runs, ("engine", *P.proxy), engine)
    fill(runs, ("sp", *P.proxy), sp)
    return runs


def test_delta_and_the_seed_count_come_from_the_proxys_anchor_without_seed_1():
    clean = h.proxy_design(proxy_runs(bowl(-9.2)), P)
    assert clean["delta"] == pytest.approx(DELTA) and clean["spread"] == 0.0 and clean["seeds"] is None
    assert clean["why"] == f"no seed count: Δ {clean['delta']}, spread 0.0"
    jitter = {(k, s): 0.002 * math.sin(7 * k + 3 * s) for k in range(-21, -14) for s in h.SEEDS}
    def engine(k, s):
        return bowl(-9.0, seed_shift=0.1)(k, s) + jitter[(k, s)]
    def sp(k, s):
        return bowl(-9.0, seed_shift=0.2)(k, s)
    design = h.proxy_design(proxy_runs(engine, sp), P)
    ks = [-19, -18, -17]                                    # seed 1's optima -9.1 and -9.2: best grid point -18
    table = [[engine(k, s) for k in ks] for s in (2, 3)]
    assert design["delta"] == pytest.approx(verdicts.tolerance(verdicts.curvature_bound(table, verdicts.LEVEL)[1]))
    sd = max(math.sqrt(sum(statistics.variance([f(k, s) for s in h.SEEDS]) for k in ks) / 3) for f in (engine, sp))
    assert design["spread"] == pytest.approx(math.sqrt(2) * sd)
    assert design["seeds"] == verdicts.seed_count(design["delta"], design["spread"]) and design["why"] is None


def test_an_undetermined_delta_says_why():
    edge = h.proxy_design(proxy_runs(lambda k, s: -k * h.LOG2_STEP), P)
    assert edge["delta"] is None and "no interior grid point" in edge["why"]
    assert "incomplete" in h.proxy_design({}, P)["why"]
    diverged = h.proxy_design(proxy_runs(lambda k, s: INF if (k, s) == (-17, 2) else bowl(-9.2)(k, s)), P)
    assert diverged["why"] == "the Engine's proxy: a diverged seed among its runs"
    flat = h.proxy_design(proxy_runs(lambda k, s: bowl(-9.2)(k, s) if s == 1 else 1.0 + 0.01 * (s == 3) * (k == -18)),
                          P)
    assert flat["delta"] is None and "not positive" in flat["why"]


def test_sequential_looks_ask_for_seeds_until_the_bound_is_precise():
    ks = [-19, -18, -17]                                     # seed 1's best grid point -18 (-9.0) and neighbours
    noise = lambda s: 0.005 * (-1) ** s                      # the centre's alternating error: κ = 0.1, each seed's draw κ ± 0.04  # noqa: E731
    def engine(k, s):
        return bowl(-9.0, curvature=0.05)(k, s) + (noise(s) if k == -18 and s > 1 else 0.0)
    walk = [verdicts.curvature_bound([[engine(k, s) for k in ks] for s in verdicts.look_seeds(look)], verdicts.LOOK_LEVEL)
            for look in (1, 2, 3)]
    assert walk[0][1] <= 0 < walk[1][1] < verdicts.PRECISION * walk[1][0]    # look 2 is positive but imprecise
    assert walk[2][1] >= verdicts.PRECISION * walk[2][0]                     # look 3 is precise
    second, third = verdicts.look_seeds(2), verdicts.look_seeds(3)
    val = {(k, 1): engine(k, 1) for k in range(-21, -14)} | {(k, s): engine(k, s) for k in ks for s in second}
    sp = {(k, 1): bowl(-9.0)(k, 1) for k in range(-21, -14)} | {(k, s): 1.0 + 0.001 * s for k in ks for s in range(2, 4)}
    pending = h.paired_design(val, sp, -18, P, True)
    assert pending["delta"] is None and sorted(pending["pending"]) == sorted((k, s) for k in ks for s in third[len(second):])
    assert pending["why"].startswith("the Engine's proxy lacks runs")    # a positive, imprecise bound does not stop
    val |= {(k, s): engine(k, s) for k in ks for s in third}
    done = h.paired_design(val, sp, -18, P, True)
    assert done["delta"] == pytest.approx(verdicts.tolerance(walk[2][1])) and done["pending"] == [] and done["seeds"]


def test_sequential_looks_leave_a_flat_curve_undetermined_after_the_last_look():
    ks = [-19, -18, -17]
    seeds = range(1, 2 + verdicts.LOOKS[-1])
    flat = {(k, s): bowl(-9.0)(k, 1) if s == 1 else 1.0 + 0.01 * math.sin(3 * k + 5 * s) for k in range(-21, -14) for s in seeds}
    design = h.paired_design(flat, flat, -18, P, True)
    assert design["delta"] is None and design["pending"] == []
    assert design["why"] == "the curvature bound is not positive after the last look"


def test_vit_run_requires_the_cifar_folder(capsys):
    with pytest.raises(SystemExit):
        h.main(["run", "--model", "vit", "--sweep", "W"])
    assert "--data" in capsys.readouterr().err


def test_width_verdict_needs_both_models_complete():
    def sweep(passed, complete=True):
        return {"W": {"gate": {"pass": passed}, "complete": complete}}
    assert h.width_verdict({"llama": sweep(True), "vit": sweep(True)}) is True
    assert h.width_verdict({"llama": sweep(True), "vit": sweep(False)}) is False
    assert h.width_verdict({"llama": sweep(True)}) is None
    assert h.width_verdict({"llama": sweep(False)}) is None                       # vit has not run
    assert h.width_verdict({"llama": sweep(False), "vit": sweep(True, complete=False)}) is None


def test_width_verdict_is_none_for_a_protocol_without_a_gate():
    ungated = {"W": {"gate": None, "complete": True}}
    assert h.width_verdict({"llama": ungated, "vit": ungated}) is None
    assert h.width_verdict({"llama": ungated, "vit": {"W": {"gate": {"pass": True}, "complete": True}}}) is None


def test_a_sweep_is_complete_only_when_every_arm_has_every_condition():
    runs = {(arm, w, 2): {} for arm in ("sp", "mup", "engine") for w in P.widths}
    for key in runs:
        fill(runs, key, bowl(-9.0), centre=-18)
    summary = h.analyze_model(runs, P)
    assert summary["W"]["complete"] and not summary["L"]["complete"]           # no depth run exists
    del runs[("engine", 512, 2)][(-18, 3)]
    assert not h.analyze_model(runs, P)["W"]["complete"]


def test_next_condition_starts_from_seed1_and_waits_for_the_nearest_condition():
    runs = {("sp", 128, 2): {(k, 1): record(bowl(-9.3)(k, 1)) for k in range(-21, -14)}}
    starts, dead = h.centres(runs, P, "W", "sp")
    assert not dead
    assert starts[(128, 2)] == -18
    assert starts[(64, 2)] == starts[(256, 2)] == -19          # seed 1's best point, rounded
    assert starts[(512, 2)] is None                           # its nearest condition (256) has no seed-1 grid yet
    points = h.sweep_points(runs, P, "W")
    sp = [pt for pt in points if pt.arm == "sp"]
    assert {pt.width for pt in sp} == {64, 128, 256}
    assert sum(pt.width == 128 for pt in sp) == 6              # seeds 2, 3 of the proxy run beside the next grids
    assert {pt.width for pt in points if pt.arm == "mup"} == {128}


def test_transfer_points_use_the_proxy_optimum_and_skip_finished_seeds():
    runs = {}
    for arm, x0 in (("sp", -9.2), ("mup", -9.2), ("engine", -8.2)):
        fill(runs, (arm, 128, 2), bowl(x0))
    runs[("engine", 512, 2)] = {(-16, 1): record(1.0)}
    points = h.transfer_points(runs, P, "W")
    assert {(pt.arm, pt.k) for pt in points} == {("sp", -18), ("mup", -18), ("engine", -16)}
    assert all((pt.width, pt.depth) == (512, 2) for pt in points)
    assert {pt.seed for pt in points if pt.arm != "engine"} == set(P.baseline_transfer_seeds) == {1}
    assert sorted(pt.seed for pt in points if pt.arm == "engine") == [2, 3]     # seed 1 already ran


def test_mup_runs_only_its_budgeted_seeds():
    assert P.mup_seeds == (1,)
    val, points = play(bowl(-9.2), seeds=P.mup_seeds)
    assert points == [-19, -18, -17] and len(val) == 7 and {s for _, s in val} == {1}
    runs = {}
    fill(runs, ("mup", 128, 2), bowl(-9.2))
    assert {s for _, s in runs[("mup", 128, 2)]} == {1}
    assert {pt.seed for pt in h.sweep_points(runs, P, "W") if pt.arm == "mup"} == {1}
    fit = h.fit_condition(val, -18, P, P.mup_seeds)
    assert fit.optimum == pytest.approx(-9.2) and len(fit.seed_optima) == 1
    assert h.arm_stats([6.0, 7.0, 8.0], [fit] * 3, TAU)["fixed"]


@pytest.mark.parametrize("engine_offset, matches", [(0.0, True), (DELTA, False), (0.2, False)])
def test_transfer_summary_claim_uses_test_losses_at_the_proxy_lr(engine_offset, matches):
    runs = {}
    for depth in (2, 4, 8):
        fill(runs, ("sp", 128, depth), bowl(-9.0))
        fill(runs, ("engine", 128, depth), lambda k, s, d=depth: bowl(-9.0)(k, s) + (engine_offset if d == 8 else 0))
    out = h.transfer_summary(runs, P, "L", h.sweep_fits(runs, P, "L"), DELTA)
    assert out["target"] == [128, 8]
    assert out["transfer"]["mup"] == out["transfer"]["sp"]     # mup is not run on the depth sweep
    assert len(out["transfer"]["sp"]["test"]) == 1 and len(out["transfer"]["engine"]["test"]) == 3
    assert out["tuned"]["sp"]["seed_ids"] == out["tuned"]["engine"]["seed_ids"] == [2, 3]    # not seed 1, whose grid chose it
    seeds = [out["transfer"]["sp"]["seeds"], out["transfer"]["engine"]["seeds"], out["tuned"]["sp"]["seeds"]]
    assert seeds == [1, 3, 2]
    engine_row = out["transfer"]["engine"]
    assert engine_row["log2_lr"] == -9.0 and engine_row["mean"] == pytest.approx(1.5 + engine_offset)
    assert out["tuned"]["sp"]["mean"] == pytest.approx(1.5)
    claim = out["claims"]["Engine vs tuned SP"]
    assert claim["equivalent"] is matches and claim["gap"] == pytest.approx(engine_offset) and claim["seeds"] == [2, 3]
    assert out["claims"]["Engine vs muP transfer"]["why"] == "not paired: seeds [1, 2, 3] vs [1]"


def test_a_tuned_point_is_compared_without_the_seed_that_chose_its_grid():
    runs = {}
    for depth in (2, 4, 8):
        fill(runs, ("sp", 128, depth), lambda k, s: bowl(-9.0)(k, s) - 0.3 * (s == 1))    # seed 1 alone sees a lower loss
        fill(runs, ("engine", 128, depth), bowl(-9.0))
    out = h.transfer_summary(runs, P, "L", h.sweep_fits(runs, P, "L"), DELTA)
    tuned, claim = out["tuned"]["sp"], out["claims"]["Engine vs tuned SP"]
    assert tuned["seed_ids"] == [2, 3] and tuned["mean"] == pytest.approx(1.5)
    assert claim["gap"] == pytest.approx(0.0) and claim["equivalent"]


def test_lr_schedule_warms_up_over_two_percent_then_cosines_to_a_tenth():
    factors = [h.lr_factor(step, 400) for step in range(400)]
    assert factors[0] == pytest.approx(1 / 8)                                # 2% of 400 steps = 8 warmup steps
    assert factors[7] == pytest.approx(1.0) and factors[8] == pytest.approx(1.0)
    assert all(a < b for a, b in itertools.pairwise(factors[:8]))             # strictly rising through warmup
    assert all(a > b for a, b in itertools.pairwise(factors[8:]))              # strictly falling after it
    assert factors[8 + 196] == pytest.approx(0.55)                           # halfway through the cosine
    assert 0.1 < factors[-1] < 0.1001


# ---------------------------------------------------------------- arms and the toy end-to-end run

def synthetic_source(model, root):
    if model == "llama":
        path = root / "stories.txt"
        path.write_bytes(np.random.default_rng(0).integers(32, 127, 4000, dtype=np.uint8).tobytes())
        return str(path)
    folder = root / "cifar"
    folder.mkdir()
    rng = np.random.default_rng(0)
    for name in [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]:
        batch = {b"data": rng.integers(0, 256, (10, 3072), dtype=np.uint8), b"labels": list(rng.integers(0, 10, 10))}
        (folder / name).write_bytes(pickle.dumps(batch))
    return str(folder)


@pytest.fixture(params=["llama", "vit"])
def model(request):
    return request.param


@pytest.fixture
def toy_engine(model, monkeypatch):
    """TOY's engine setup for any protocol, for tests whose protocols differ from TOY only in their policies."""
    setup = h.engine(model, TOY)
    monkeypatch.setattr(h, "engine", lambda *args: setup)


def at_width_ratio(mono, ratio):
    """The exponent ``mono`` at width ratio ``ratio`` and every other axis at its base size."""
    return mono.value({axis: ratio if axis == "width" else 1.0 for axis in mono.axes})


@pytest.mark.corpus
def test_mup_arm_init_and_lr_are_the_derived_rules_at_a_non_proxy_width(model):
    traced, _, rules = h.engine(model, TOY)
    sp, _ = h.make_arm(TOY, model, "sp", 96, 2, -9.0, 1)       # width 96 = 3 x the proxy width 32
    mup, optimizer = h.make_arm(TOY, model, "mup", 96, 2, -9.0, 1)
    sp_params, mup_params = dict(sp.named_parameters()), dict(mup.named_parameters())
    groups = {name: group for group, name in zip(optimizer.param_groups, mup_params)}
    init_factors, lr_factors = set(), set()
    for name in mup_params:
        rule = rules[traced.engine_name(name)]
        lr_factor = at_width_ratio(rule.lr, 3)
        lr_factors.add(lr_factor)
        if rule.init_std is None:
            assert not mup_params[name].any() and not sp_params[name].any(), name
        else:
            init_factor = at_width_ratio(rule.init_std, 3)
            init_factors.add(init_factor)
            assert torch.allclose(mup_params[name], sp_params[name] * init_factor), name
            if init_factor != 1.0:
                std_ratio = float(mup_params[name].detach().std() / sp_params[name].detach().std())
                assert std_ratio == pytest.approx(init_factor, rel=1e-5), name
        assert groups[name]["lr"] == pytest.approx(2.0 ** -9 * lr_factor), name
        assert groups[name]["weight_decay"] == (h.WEIGHT_DECAY if mup_params[name].ndim >= 2 else 0.0), name
    assert all(group["betas"] == h.BETAS and group["eps"] == h.EPS for group in optimizer.param_groups)
    assert init_factors > {1.0} and lr_factors > {1.0}      # the comparison scales something: not all factors are 1


# the shape role (`h.width_roles`) of each structural role (`experiments.release.arms.engine_roles`)
SHAPE_ROLES = {"hidden": "hidden", "write": "hidden", "out": "output", "in": "input", "vector": "vector",
               "other": "vector"}


@pytest.mark.corpus
def test_mup_arm_roles_are_the_engine_graph_roles(model):
    """The muP arm's roles, read from shapes under width doubling, are the engine graph's structural roles (width dims
    and residual-stream contacts) on every parameter; the stream writes are among the hidden ones."""
    from experiments.release.arms import engine_roles
    traced, _, _ = h.engine(model, TOY)
    structural = engine_roles(traced)
    shapes = h.width_roles(model, 2, TOY)
    assert {name: SHAPE_ROLES[structural[traced.engine_name(name)]] for name in shapes} == \
        {name: role for name, (role, _) in shapes.items()}
    assert "write" in structural.values()


@pytest.mark.corpus
def test_llama_mup_ntilde_is_exact_for_the_kv_projection_and_the_mlp_down_projection():
    roles = h.width_roles("llama", 2, TOY)
    traced, _, rules = h.engine("llama", TOY)
    mup, optimizer = h.make_arm(TOY, "llama", "mup", 96, 2, -9.0, 1)
    sp, _ = h.make_arm(TOY, "llama", "sp", 96, 2, -9.0, 1)
    mup_params, sp_params = dict(mup.named_parameters()), dict(sp.named_parameters())
    for name, base_shape, shape in (("model.model.layers.1.self_attn.k_proj.weight", (16, 32), (48, 96)),
                                    ("model.model.layers.1.mlp.down_proj.weight", (32, 88), (96, 264))):
        assert roles[name] == ("hidden", base_shape)                     # fan-in 32 -> 96 and 88 -> 264: n~ = 3
        assert tuple(mup_params[name].shape) == shape
        ratio = float(mup_params[name].detach().std() / sp_params[name].detach().std())
        rule = rules[traced.engine_name(name)]
        assert ratio == pytest.approx(at_width_ratio(rule.init_std, 3), rel=1e-5)
        group = next(g for g, (n, _) in zip(optimizer.param_groups, mup.named_parameters()) if n == name)
        assert group["lr"] == pytest.approx(2.0 ** -9 * at_width_ratio(rule.lr, 3))


@pytest.mark.corpus
def test_sp_arm_uses_one_lr_and_decays_only_matrices(model):
    net, optimizer = h.make_arm(TOY, model, "sp", 64, 2, -9.0, 1)
    assert {g["lr"] for g in optimizer.param_groups} == {2.0 ** -9}
    for group, (_, parameter) in zip(optimizer.param_groups, net.named_parameters()):
        assert group["weight_decay"] == (h.WEIGHT_DECAY if parameter.ndim >= 2 else 0.0)


@pytest.mark.corpus
def test_unexpected_width_shape_ratio_raises():
    with pytest.raises(ValueError, match="shape ratios"):
        h.width_roles("llama", 2, h.Protocol(head_dim=16, proxy=(48, 2)))   # kv heads 1 -> 3: ratio 3


@pytest.mark.corpus
def test_engine_arm_passes_the_derivations_factors_to_apply_multipliers(model, monkeypatch):
    traced, derivation, rules = h.engine(model, TOY)
    seen = []
    original = type(traced).apply_multipliers

    def spy(self, net, passed_rules, scale, factors=None):
        seen.append((passed_rules, scale, factors))
        return original(self, net, passed_rules, scale, factors=factors)

    monkeypatch.setattr(type(traced), "apply_multipliers", spy)
    h.make_arm(TOY, model, "engine", 64, 2, -9.0, 1)
    [(passed_rules, scale, factors)] = seen
    assert factors is derivation.factors and passed_rules is rules and scale == {"width": 64, "depth": 2}


@pytest.mark.corpus
def test_engine_groups_hold_the_rules_scaled_values(model):
    traced, _, rules = h.engine(model, TOY)
    ratios = traced.ratios({"width": 64, "depth": 2})
    net, optimizer = h.make_arm(TOY, model, "engine", 64, 2, -9.0, 1)
    base_lr = 2.0 ** -9
    assert len(optimizer.param_groups) == len(list(net.parameters()))
    for group in optimizer.param_groups:
        rule = rules[traced.engine_name(group["name"])]
        assert group["lr"] == pytest.approx(base_lr * rule.lr.value(ratios)), group["name"]
        assert group["eps"] == pytest.approx(h.EPS * rule.eps.value(ratios)), group["name"]
        assert group["weight_decay"] == pytest.approx(h.WEIGHT_DECAY * rule.weight_decay.value(ratios))
        assert group["betas"] == pytest.approx([1 - (1 - b) * f.value(ratios) for b, f in zip(
            h.BETAS, (rule.one_minus_beta1, rule.one_minus_beta2))])
    assert any(group["lr"] != pytest.approx(base_lr) for group in optimizer.param_groups)     # width 64 is scaled


@pytest.mark.corpus
def test_matched_policies_zero_every_1d_decay_and_change_nothing_else(model, toy_engine):
    traced, _, rules = h.engine(model, TOY)
    ratios = traced.ratios({"width": 64, "depth": 2})
    arms = ("sp", "mup", "engine")
    built = {(arm, matched): h.make_arm(dataclasses.replace(TOY, matched_policies=matched), model, arm, 64, 2, -9.0, 1)
             for arm in arms for matched in (False, True)}

    def rule_decay(arm, group):
        if arm != "engine":
            return h.WEIGHT_DECAY
        return h.WEIGHT_DECAY * rules[traced.engine_name(group["name"])].weight_decay.value(ratios)

    for (arm, matched), (_, optimizer) in built.items():
        for group in optimizer.param_groups:
            vector = group["params"][0].ndim < 2
            expected = 0.0 if vector and (matched or arm != "engine") else rule_decay(arm, group)
            assert group["weight_decay"] == pytest.approx(expected), (arm, matched)
    assert any(g["params"][0].ndim < 2 and g["weight_decay"] > 0 for g in built["engine", False][1].param_groups)
    for arm in arms:
        (net, optimizer), (matched_net, matched_optimizer) = built[arm, False], built[arm, True]
        assert all(torch.equal(x, y) for x, y in zip(net.parameters(), matched_net.parameters())), arm
        for group, matched_group in zip(optimizer.param_groups, matched_optimizer.param_groups):
            rest = {k: v for k, v in group.items() if k not in ("params", "weight_decay")}
            assert rest == {k: v for k, v in matched_group.items() if k not in ("params", "weight_decay")}, arm


@pytest.mark.corpus
def test_engine_refuses_a_derivation_with_issues(model, monkeypatch):
    traced = h.engine(model, TOY)[0]

    monkeypatch.setattr(h, "trace", lambda *args, **kwargs: traced)
    monkeypatch.setattr(h, "derive_for", lambda graph, optimizer: types.SimpleNamespace(issues=["synthetic issue"]))
    with pytest.raises(RuntimeError, match="derivation issues"):
        h.engine.__wrapped__(model, TOY)


def patched_engine(model, monkeypatch, **change):
    """`engine` built with one trainable rule changed; returns that rule's name."""
    traced, derivation, rules = h.engine(model, TOY)
    name = next(n for n, rule in rules.items() if rule.lr is not None)
    patched = {**rules, name: dataclasses.replace(rules[name], **change)}
    monkeypatch.setattr(h, "trace", lambda *args, **kwargs: traced)
    monkeypatch.setattr(h, "derive_for", lambda graph, optimizer: derivation)
    monkeypatch.setattr(h, "parameterize", lambda derivation, optimizer: patched)
    return name


@pytest.mark.corpus
@pytest.mark.parametrize("change, message", [
    ({"lr": Undetermined("synthetic")}, "undetermined"),
    ({"eps": Undetermined("synthetic")}, "undetermined"),
    ({"weight_decay": Undetermined("synthetic")}, "undetermined"),
    ({"plain_step": False}, "cannot execute"),
    ({"gradient_coupled_l2": True}, "cannot execute"),
])
def test_engine_refuses_a_rule_it_cannot_execute(model, monkeypatch, change, message):
    name = patched_engine(model, monkeypatch, **change)
    with pytest.raises(RuntimeError, match=message) as refusal:
        h.engine.__wrapped__(model, TOY)
    assert name in str(refusal.value)


@pytest.mark.corpus
def test_engine_accepts_a_frozen_parameter_that_has_no_step(model, monkeypatch):
    patched_engine(model, monkeypatch, lr=None, eps=None, weight_decay=None, one_minus_beta1=None,
                   one_minus_beta2=None, plain_step=False)
    assert h.engine.__wrapped__(model, TOY)[2]


@pytest.mark.corpus
def test_diverging_run_records_no_losses_and_flags_divergence(model, toy_engine, tmp_path):
    source = synthetic_source(model, tmp_path)
    for arm in ("sp", "engine"):
        record = h.train(dataclasses.replace(TOY, steps=10), model, h.Point(arm, 32, 2, 40, 1), source)   # lr 2^20
        assert record["diverged"] is True and record["val"] is None and record["test"] is None


@pytest.mark.corpus
def test_only_sp_and_mup_clip_and_matched_policies_clip_nothing(model, toy_engine, monkeypatch, tmp_path):
    source = synthetic_source(model, tmp_path)
    calls = []
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *args: calls.append(1) or torch.tensor(2.0))
    for arm, clips in (("sp", True), ("mup", True), ("engine", False), (h.DIAGNOSTIC, False)):
        calls.clear()
        record = h.train(TOY, model, h.Point(arm, 32, 2, 0, 1), source)
        assert len(calls) == (TOY.steps if clips else 0)
        assert record["clipped_fraction"] == (1.0 if clips else None), arm
        calls.clear()
        assert h.train(MATCHED, model, h.Point(arm, 32, 2, 0, 1), source)["clipped_fraction"] is None
        assert not calls, arm


@pytest.mark.corpus
def test_sp_records_a_real_clipped_fraction(model, tmp_path):
    record = h.train(TOY, model, h.Point("sp", 32, 2, 0, 1), synthetic_source(model, tmp_path))
    assert 0 < record["clipped_fraction"] <= 1 and not record["diverged"]


@pytest.mark.corpus
@pytest.mark.parametrize("val, test, diverged", [(1.5, math.nan, False), (math.nan, 2.5, True)])
def test_a_non_finite_test_loss_does_not_void_a_finite_val_loss(monkeypatch, tmp_path, val, test, diverged):
    source = synthetic_source("llama", tmp_path)
    data = h.load_data("llama", source, TOY)
    monkeypatch.setattr(h, "evaluate", lambda net, chunks: val if chunks is data.val else test)
    record = h.train(TOY, "llama", h.Point("sp", 32, 2, -18, 1), source)
    assert record["val"] == (None if math.isnan(val) else val)
    assert record["test"] == (None if math.isnan(test) else test)
    assert record["diverged"] is diverged


@pytest.mark.corpus
def test_seed_controls_init_and_the_first_batch_and_nothing_else(model, monkeypatch, tmp_path):
    source = synthetic_source(model, tmp_path)
    for arm in ("sp", "mup", "engine"):
        a, b, c = (h.make_arm(TOY, model, arm, 64, 2, -9.0, seed)[0] for seed in (1, 1, 2))
        same = all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))
        other = any(not torch.equal(x, y) for x, y in zip(a.parameters(), c.parameters()))
        assert same and other, arm
    real = h.load_data(model, source, TOY)
    batches = []

    def record_batch(rng):
        batches.append(real.train_batch(rng))
        return batches[-1]

    monkeypatch.setattr(h, "load_data", lambda *args: dataclasses.replace(real, train_batch=record_batch))
    firsts = []
    for seed in (1, 1, 2):
        batches.clear()
        h.train(TOY, model, h.Point("sp", 32, 2, -18, seed), source)
        firsts.append(batches[0])
    assert all(torch.equal(x, y) for x, y in zip(firsts[0], firsts[1]))
    assert not all(torch.equal(x, y) for x, y in zip(firsts[0], firsts[2]))


TOY_FOLLOWUP = dataclasses.replace(TOY, **{**h.FOLLOWUP, "widths": TOY.widths})


def toy_records(out, model, p):
    """The run records of a toy sweep, each checked: right model and steps, finite losses, clipping per policy."""
    records = [json.loads(f.read_text()) for f in sorted((out / "runs").glob("*.json"))]
    ceiling = 3 * math.log(h.VOCAB if model == "llama" else h.CLASSES)
    for r in records:
        assert r["model"] == model and r["steps"] == p.steps
        assert not r["diverged"] and 0 < r["val"] < ceiling and 0 < r["test"] < ceiling
        assert (r["clipped_fraction"] is None) == (r["arm"] == "engine" or p.matched_policies)
        assert r["seed"] in h.arm_seeds(p, r["arm"]) + h.transfer_seeds(p, r["arm"])
        assert re.fullmatch("[0-9a-f]{40}", r["code"]["commit"]) and isinstance(r["code"]["dirty"], bool)
    return records


@pytest.mark.corpus
def test_toy_sweeps_run_resume_analyze_and_plot(model, tmp_path):
    source = synthetic_source(model, tmp_path)
    out = tmp_path / "out"
    h.execute_sweep(InlinePool(), TOY, model, "W", out, source)
    proxy_files = {f: f.stat().st_mtime_ns for f in (out / "runs").glob("*_w32_d2_*.json")}
    h.execute_sweep(InlinePool(), TOY, model, "L", out, source)
    assert {f: f.stat().st_mtime_ns for f in proxy_files} == proxy_files    # the depth sweep reused the shared proxy
    records = toy_records(out, model, TOY)
    assert {r["arm"] for r in records} == {"sp", "mup", "engine"} and {r["seed"] for r in records} == set(h.SEEDS)
    assert {r["seed"] for r in records if r["arm"] == "mup"} == set(TOY.mup_seeds)
    assert h.read_protocol(out) == TOY

    runs = h.load_runs(out, model)
    for sweep in ("W", "L"):
        assert h.sweep_points(runs, TOY, sweep) == [] and h.transfer_points(runs, TOY, sweep) == []

    summary = h.analyze(out)
    assert json.loads((out / "summary.json").read_text()) == summary
    for sweep, arms in (("W", {"sp", "mup", "engine"}), ("L", {"sp", "engine"})):
        s = summary[model][sweep]
        assert set(s["arms"]) == arms and set(s["transfer"]) == set(s["tuned"]) == {"sp", "mup", "engine"}
        assert s["complete"] and set(s["claims"]) == set(h.CLAIMS)
        assert s["gate"] is None                                          # two conditions per sweep: no slope
    assert summary["transfers_along_width"] is None                       # the other model has not run
    assert "Rules" in (out / f"engine_{model}.txt").read_text()
    assert all(path.stat().st_size > 0 for path in h.plot(out))


@pytest.mark.corpus
def test_toy_followup_runs_unclipped_with_three_seeds_for_every_arm(model, toy_engine, tmp_path):
    source = synthetic_source(model, tmp_path)
    h.execute_sweep(InlinePool(), TOY_FOLLOWUP, model, "W", tmp_path, source)
    records = toy_records(tmp_path, model, TOY_FOLLOWUP)
    assert {r["clipped_fraction"] for r in records} == {None}
    assert {(r["arm"], r["seed"]) for r in records} >= {(arm, s) for arm in h.ARMS["W"] for s in h.SEEDS}
    summary = h.analyze(tmp_path)[model]
    assert list(summary) == ["W"] and summary["W"]["complete"]
    assert [r["seeds"] for r in summary["W"]["tuned"].values()] == [2, 2, 2]               # seeds 2, 3: not the chooser
    assert summary["W"]["claims"]["Tuned engine vs tuned muP"]["seeds"] == [2, 3]
    assert summary["W"]["gate"] is None                                              # two widths: no slope, no gate
    assert all(path.stat().st_size > 0 for path in h.plot(tmp_path))


@pytest.mark.corpus
def test_run_sweep_runs_the_schedule_on_a_spawn_pool(tmp_path):
    source = synthetic_source("vit", tmp_path)
    p = dataclasses.replace(TOY, widths=(32,), sweeps=("W",))
    h.run_sweep(p, "vit", "W", tmp_path / "out", workers=1, source=source)
    runs = h.load_runs(tmp_path / "out", "vit")
    assert set(runs) == {(arm, 32, 2) for arm in h.ARMS["W"]}
    assert h.sweep_points(runs, p, "W") == [] and h.transfer_points(runs, p, "W") == []


def landscape_train(test_shift=0.0, diverge=(), engine_drift=0.0):
    """A noise-free `train`: SP's val optimum drifts down with width, muP's stays put, Engine's drifts by
    `engine_drift` octaves per width doubling (default 0); the test optimum is the val optimum + `test_shift`
    octaves. Arms in `diverge` record no loss."""
    def train(p, model, point, source):
        octaves = math.log2(point.width / 128)
        x0 = {"sp": -9 - 0.5 * octaves, "mup": -9.1, "engine": -9.0 + engine_drift * octaves}[point.arm]
        val, test = bowl(x0)(point.k, point.seed), bowl(x0 + test_shift)(point.k, point.seed) + 0.5
        lost = point.arm in diverge
        return {"model": model, "arm": point.arm, "width": point.width, "depth": point.depth,
                "log2_lr": point.k * h.LOG2_STEP, "seed": point.seed, "steps": p.steps,
                "val": None if lost else val, "test": None if lost else test,
                "diverged": lost, "clipped_fraction": None, "seconds": 0.0}
    return train


STORIES = "stories.txt"


def run_synthetic(out, monkeypatch, train, protocol=P, sweeps=("W", "L")):
    monkeypatch.setattr(h, "train", train)
    monkeypatch.setattr(h, "write_engine_report", lambda *args: None)
    for sweep in sweeps:
        h.execute_sweep(InlinePool(), protocol, "llama", sweep, out, STORIES)
    return h.load_runs(out, "llama")


@pytest.mark.corpus
def test_full_protocol_schedule_gate_and_transfer_on_a_synthetic_landscape(tmp_path, monkeypatch):
    runs = run_synthetic(tmp_path, monkeypatch, landscape_train())
    assert h.sweep_points(runs, P, "W") == [] and h.transfer_points(runs, P, "W") == []
    summary = h.analyze_model(runs, P)
    w = summary["W"]
    assert w["arms"]["engine"]["slope"] == pytest.approx(0.0, abs=1e-9)
    assert w["arms"]["sp"]["slope"] == pytest.approx(-0.5)
    assert w["gate"]["pass"] and w["complete"] and w["design"]["delta"] == pytest.approx(DELTA)
    assert w["transfer"]["engine"]["log2_lr"] == -9.0 and w["transfer"]["sp"]["log2_lr"] == -9.0
    assert w["tuned"]["sp"]["log2_lr"] == -10.0                # tuned SP at d512 sits at its own optimum
    claim = w["claims"]["Engine vs tuned SP"]
    assert claim["equivalent"] and claim["gap"] == pytest.approx(0.0)              # both sit at the loss minimum
    assert w["design"]["seeds"] is None and "spread 0.0" in w["design"]["why"]   # noise-free: no power rule
    assert w["transfer"]["sp"]["mean"] == pytest.approx(1.5 + 0.1)             # SP at the proxy lr: one octave off
    assert {r["seed"] for (arm, _, _), rs in runs.items() if arm == "mup" for r in rs.values()} == {1}
    assert len(w["transfer"]["sp"]["test"]) == len(w["transfer"]["mup"]["test"]) == 1
    assert len(w["transfer"]["engine"]["test"]) == 3 and len(w["tuned"]["sp"]["test"]) == 2
    assert summary["L"]["gate"]["pass"] and "sp_drift" not in summary["L"]["gate"]["checks"]
    assert [w["tuned"][arm] and w["tuned"][arm]["seeds"] for arm in ("sp", "mup", "engine")] == [2, None, 2]    # muP: one seed, the chooser's
    assert w["shift"] == pytest.approx({"sp": -1.0, "mup": 0.0, "engine": 0.0})
    assert w["claims"]["Engine vs muP transfer"]["seeds"] == [[1, 2, 3], [1]]
    assert summary["L"]["tuned"]["mup"] == summary["L"]["tuned"]["sp"] and summary["L"]["shift"]["mup"] is not None


def test_followup_protocol_is_the_matched_width_pair_with_three_seeds_everywhere():
    assert FOLLOWUP_P.matched_policies and FOLLOWUP_P.sweeps == ("W",) and FOLLOWUP_P.widths == (128, 512)
    assert FOLLOWUP_P.mup_seeds == FOLLOWUP_P.baseline_transfer_seeds == h.SEEDS
    assert h.conditions(FOLLOWUP_P, "W") == [(128, 2), (512, 2)]
    assert not h.Protocol().matched_policies and h.Protocol().sweeps == ("W", "L")


def test_cli_followup_builds_the_followup_protocol_and_keeps_steps(monkeypatch):
    seen = []
    monkeypatch.setattr(h, "run_sweep", lambda *args: seen.append(args[0]))
    h.main(["run", "--model", "llama", "--sweep", "W", "--steps", "5"])
    h.main(["run", "--model", "llama", "--sweep", "W", "--steps", "5", "--followup"])
    assert seen == [h.Protocol(steps=5), dataclasses.replace(FOLLOWUP_P, steps=5)]


def test_cli_followup_refuses_a_sweep_outside_the_protocol_before_any_pool_starts(monkeypatch, capsys):
    monkeypatch.setattr(h, "run_sweep", lambda *args: pytest.fail("a pool was started"))
    with pytest.raises(SystemExit):
        h.main(["run", "--model", "llama", "--sweep", "L", "--followup"])
    assert "--followup runs only the sweeps ('W',), not L" in capsys.readouterr().err


def test_protocol_files_from_before_the_new_fields_still_read_as_the_default(tmp_path):
    saved = {k: v for k, v in dataclasses.asdict(P).items() if k not in ("matched_policies", "sweeps")}
    (tmp_path / "protocol.json").write_text(json.dumps(saved))
    assert h.read_protocol(tmp_path) == P


@pytest.mark.corpus
def test_followup_runs_only_the_width_pair_and_never_mixes_with_the_default_protocol(tmp_path, monkeypatch):
    runs = run_synthetic(tmp_path, monkeypatch, landscape_train(), FOLLOWUP_P, ("W",))
    assert set(runs) == {(arm, w, 2) for arm in h.ARMS["W"] for w in (128, 512)}
    assert h.sweep_points(runs, FOLLOWUP_P, "W") == [] and h.transfer_points(runs, FOLLOWUP_P, "W") == []
    for (arm, width, _), rs in runs.items():
        assert {s for _, s in rs} == {1, 2, 3}, (arm, width)
    for arm, k in h.transfer_indices(h.sweep_fits(runs, FOLLOWUP_P, "W")).items():
        assert {s for kk, s in runs[arm, 512, 2] if kk == k} == {1, 2, 3}          # baselines transfer with 3 seeds
    assert h.read_protocol(tmp_path) == FOLLOWUP_P
    with pytest.raises(ValueError, match="different protocol"):
        h.execute_sweep(InlinePool(), P, "llama", "W", tmp_path, STORIES)
    with pytest.raises(ValueError, match="not in the protocol's sweeps"):
        h.execute_sweep(InlinePool(), FOLLOWUP_P, "llama", "L", tmp_path, STORIES)
    assert list(h.analyze(tmp_path)["llama"]) == ["W"]
    assert [path.name for path in h.plot(tmp_path)] == ["llama_loss.png", "llama_optimum.png"]


@pytest.mark.corpus
def test_followup_report_rows_claims_and_shifts_on_a_landscape_with_known_answers(tmp_path, monkeypatch):
    run_synthetic(tmp_path, monkeypatch, landscape_train(engine_drift=0.5), FOLLOWUP_P, ("W",))
    w = h.analyze(tmp_path)["llama"]["W"]
    # val optima at d128 / d512: sp -9 / -10, muP -9.1 / -9.1, engine -9 / -8; the test loss is bowl + 0.5, so a
    # point k octaves-of-lr off the optimum costs 0.1 * k^2 and the muP grid point -9.0 sits 0.1 off -9.1
    expect = {"transfer": {"sp": (-9.0, 1.6), "mup": (-9.0, 1.501), "engine": (-9.0, 1.6)},
              "tuned": {"sp": (-10.0, 1.5), "mup": (-9.0, 1.501), "engine": (-8.0, 1.5)}}
    for table, arms in expect.items():
        for arm, (log2_lr, loss) in arms.items():
            row = w[table][arm]
            seeds = 3 if table == "transfer" else 2                                   # tuned rows skip seed 1
            assert (row["log2_lr"], row["seeds"], row["range"]) == (log2_lr, seeds, pytest.approx(0.0)), (table, arm)
            assert row["mean"] == pytest.approx(loss), (table, arm)
    assert w["shift"] == pytest.approx({"sp": -1.0, "mup": 0.0, "engine": 1.0})
    for arm, expected in (("sp", -1.0), ("mup", 0.0), ("engine", 1.0)):
        assert w["seed_shift"][arm]["values"] == pytest.approx([expected] * 3), arm
    claims = w["claims"]
    assert set(claims) == set(h.CLAIMS)
    assert all(c["delta"] == pytest.approx(DELTA) for c in claims.values())
    assert [claims[n]["seeds"] for n in h.CLAIMS] == [[2, 3], [1, 2, 3], [2, 3]]       # a tuned side drops seed 1
    assert [claims[n]["equivalent"] for n in h.CLAIMS] == [False, False, True]          # |gap| < Δ = 0.00625 only last
    assert claims["Engine vs tuned SP"]["gap"] == pytest.approx(0.1)               # transfer 1.6 vs tuned SP 1.5
    assert claims["Engine vs muP transfer"]["gap"] == pytest.approx(0.099)
    assert claims["Tuned engine vs tuned muP"]["gap"] == pytest.approx(-0.001)
    for name, expected in zip(h.CLAIMS, (0.1, 0.099, -0.001)):
        assert claims[name]["diffs"] == pytest.approx([expected] * len(claims[name]["seeds"])), name
    assert w["gate"] is None and h.analyze(tmp_path)["transfers_along_width"] is None
    text = h.format_summary(h.analyze(tmp_path))
    assert "Gate" not in text and "Transfers along width" not in text
    delta = h.fmt(w["design"]["delta"], 4)
    assert (f"Engine vs tuned SP: does not match (gap +0.1, 90% interval [0.1, 0.1], Δ {delta}, "
            "not worse by Δ: no, seeds [2, 3])") in text
    assert (f"Tuned engine vs tuned muP: matches (gap -0.001, 90% interval [-0.001, -0.001], Δ {delta}, "
            "not worse by Δ: yes, seeds [2, 3])") in text
    assert "Engine vs tuned SP: seed 2 +0.1000, seed 3 +0.1000" in text
    assert "Tuned engine vs tuned muP: seed 2 -0.0010, seed 3 -0.0010" in text
    assert f"Paired claims (from the proxy): Δ {delta}, paired spread 0.0000, power-rule seeds n/a (no seed count" in text
    assert "sp: -1.00, -1.00, -1.00 (min -1.00, max -1.00)" in text
    assert "Optimum shift, target - proxy (octaves): sp -1.00, mup 0.00, engine 1.00" in text
    assert "| engine tuned | -8.0 | 2 | 1.5000 |" in text and "| mup tuned | -9.0 | 2 | 1.5010 |" in text


def test_tuned_row_carries_the_reason_when_its_best_point_is_not_a_bracketed_optimum():
    runs = {}
    for arm in ("sp", "engine"):
        for width in P.widths:
            edge = arm == "sp" and width == P.widths[-1]
            fill(runs, (arm, width, 2), (lambda k, s: -k * h.LOG2_STEP) if edge else bowl(-9.0))
    out = h.transfer_summary(runs, P, "W", h.sweep_fits(runs, P, "W"), DELTA)
    assert out["tuned"]["sp"]["why"] == "edge" and out["tuned"]["engine"]["why"] is None
    assert out["tuned"]["mup"] is None                                    # not run: no row, so no reason
    table = h.transfer_table(out)
    assert any(line.startswith("| sp tuned | ") and "(edge)" in line.split("|")[2] for line in table)
    assert not any("engine tuned" in line and "(" in line for line in table)


def selections(runs, p):
    """Everything the protocol selects from the runs: the grids, the points run, the fits and the proxy lrs."""
    out = {"points": sorted(map(tuple, h.sweep_points(runs, p, "W") + h.transfer_points(runs, p, "W")))}
    analysis = h.analyze_model(runs, p)
    for sweep in ("W", "L"):
        summary = analysis[sweep]
        out[sweep] = {"centres": {arm: sorted(h.centres(runs, p, sweep, arm)[0].items()) for arm in h.ARMS[sweep]},
                      "arms": summary["arms"], "gate": summary["gate"],
                      "proxy_lr": {arm: r and r["log2_lr"] for arm, r in summary["transfer"].items()},
                      "tuned_lr": {arm: r and r["log2_lr"] for arm, r in summary["tuned"].items()}}
    return out


@pytest.mark.corpus
def test_test_loss_never_reaches_a_selection(tmp_path, monkeypatch):
    results = {}
    for shift in (0.0, 3.0, -2.0):                        # the test optimum 0, 3 or -2 octaves from the val optimum
        out = tmp_path / f"shift{shift}"
        runs = run_synthetic(out, monkeypatch, landscape_train(shift))
        results[shift] = (selections(runs, P), {k: sorted(rs) for k, rs in runs.items()}, h.analyze_model(runs, P))
    reference = results[0.0]
    for shift in (3.0, -2.0):
        assert results[shift][0] == reference[0]          # grids, scheduled points, fits, gates, proxy lr, tuned SP
        assert results[shift][1] == reference[1]          # the same (k, seed) points ran
    # the test losses do differ, so the equality above is not vacuous, and the val optimum is not the test optimum
    reported = [results[shift][2]["W"]["tuned"]["sp"]["mean"] for shift in (0.0, 3.0, -2.0)]
    assert len({round(v, 6) for v in reported}) == 3
    assert reference[0]["W"]["tuned_lr"]["sp"] == -10.0 and reference[0]["W"]["proxy_lr"]["engine"] == -9.0


@pytest.mark.corpus
def test_a_condition_with_no_finite_seed1_loss_ends_its_arm_without_raising(tmp_path, monkeypatch, capsys):
    runs = run_synthetic(tmp_path, monkeypatch, landscape_train(diverge=("sp",)), sweeps=("W",))
    dead = h.centres(runs, P, "W", "sp")[1]
    assert dead == {(64, 2), (256, 2), (512, 2)}          # (512, 2) is centred on (256, 2), which has no centre
    assert {k for k in runs if k[0] == "sp"} == {("sp", 128, 2)}
    assert "sp: no finite seed-1 loss to centre [(64, 2), (256, 2), (512, 2)]" in capsys.readouterr().out
    out = h.analyze(tmp_path)["llama"]["W"]
    assert [f["why"] for f in out["arms"]["sp"]["fits"]] == ["no finite loss", "no centre", "no centre", "no centre"]
    assert out["arms"]["engine"]["determined"] and out["tuned"]["sp"] is None and out["gate"]["pass"] is False
    assert out["complete"]
    summary = {"llama": {"W": out}, "clipping": {"llama": {}}, "transfers_along_width": None}
    assert "(no centre)" in h.format_summary(summary)


@pytest.mark.corpus
def test_format_summary_reports_seed_counts(tmp_path, monkeypatch):
    run_synthetic(tmp_path, monkeypatch, landscape_train())
    summary = h.analyze(tmp_path)
    text = h.format_summary(summary)
    assert "3 seeds" not in text and "| point | log2 lr | seeds | mean |" in text
    rows = {}
    for line in text.splitlines():                          # the W sweep's table comes first
        if " at proxy lr |" in line or " tuned |" in line:
            rows.setdefault(line.split("|")[1].strip(), [c.strip() for c in line.split("|")[2:-1]])
    w = summary["llama"]["W"]
    sp_row = rows["sp at proxy lr"]
    assert sp_row[1:3] == ["1", f"{w['transfer']['sp']['mean']:.4f}"]
    assert rows["engine at proxy lr"][1] == "3" and rows["sp tuned"][1] == "2"
    assert "Transfers along width" in text


@pytest.mark.corpus
def test_provenance_is_written_checked_and_never_changes_the_protocol(tmp_path, monkeypatch):
    run_synthetic(tmp_path, monkeypatch, landscape_train(), TOY, ("W",))
    protocol_keys = {f.name for f in dataclasses.fields(h.Protocol)}
    assert set(json.loads((tmp_path / "protocol.json").read_text())) == protocol_keys
    saved = json.loads((tmp_path / "provenance.json").read_text())["llama"]
    assert set(saved["constants"]) == {"BETAS", "EPS", "WEIGHT_DECAY", "CLIP", "WARMUP", "FLOOR", "LOG2_STEP",
                                       "VAL_SEED", "TEST_SEED", "SPLIT_SEED", "EVAL_CHUNK"}
    assert saved["constants"]["BETAS"] == list(h.BETAS) and saved["data"] == STORIES
    assert set(saved["versions"]) == {"torch", "transformers"}
    assert Version(saved["versions"]["torch"]) == Version(torch.__version__)       # the build's local label included
    for name, value in (("EPS", 1e-6), ("CLIP", 2.0), ("SPLIT_SEED", 7)):          # a changed constant refuses
        with monkeypatch.context() as patch:
            patch.setattr(h, name, value)
            with pytest.raises(ValueError, match="provenance"):
                h.execute_sweep(InlinePool(), TOY, "llama", "W", tmp_path, STORIES)
    with monkeypatch.context() as patch:                                          # so does another torch build
        patch.setattr(torch, "__version__", f"{Version(torch.__version__).public}+other")
        with pytest.raises(ValueError, match="provenance"):
            h.execute_sweep(InlinePool(), TOY, "llama", "W", tmp_path, STORIES)
    with pytest.raises(ValueError, match="provenance"):                          # so does another data source
        h.execute_sweep(InlinePool(), TOY, "llama", "W", tmp_path, "other.txt")
    h.execute_sweep(InlinePool(), TOY, "llama", "W", tmp_path, STORIES)         # unchanged: resumes
    (tmp_path / "provenance.json").unlink()                                       # a sweep started before it existed
    h.execute_sweep(InlinePool(), TOY, "llama", "W", tmp_path, STORIES)
    assert json.loads((tmp_path / "provenance.json").read_text())["llama"] == saved


@pytest.mark.corpus
def test_plot_marks_seed_averaged_points_apart_from_seed_1_curves(tmp_path, monkeypatch):
    import matplotlib.figure
    run_synthetic(tmp_path, monkeypatch, landscape_train())
    seen = {}
    original = matplotlib.figure.Figure.savefig

    def spy(self, name, *args, **kwargs):
        if str(name).endswith("llama_loss.png"):
            for ax in self.axes:
                seen[ax.get_title()] = {line.get_label(): len(line.get_xdata()) for line in ax.lines}
        if str(name).endswith("llama_optimum.png"):
            seen["optimum"] = [[line.get_label() for line in ax.lines] for ax in self.axes]
        return original(self, name, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", spy)
    h.plot(tmp_path)
    runs = h.load_runs(tmp_path, "llama")
    for (width, depth), counts in ((c, seen[f"llama W: d{c[0]} L{c[1]}"]) for c in h.conditions(P, "W")):
        for arm in h.ARMS["W"]:
            seed1 = {k for k, s in h.losses(runs, arm, (width, depth)) if s == 1}
            assert counts[f"{arm} seed 1"] == len(seed1) >= 7
        assert counts["engine mean of 3 seeds"] == 3 and counts["sp mean of 3 seeds"] == 3
        assert not any(label.startswith("mup mean") for label in counts)       # muP runs one seed
    assert "engine mean of 3 seeds" in seen["llama L: d128 L8"]
    assert seen["optimum"][0][:3] == ["sp", "mup", "engine"] and seen["optimum"][1][:2] == ["sp", "engine"]


# ---------------------------------------------------------------- paired seeds, signed shifts, clipping, provenance

def paired_runs(p):
    """Every width of every arm on a bowl at -9.0 whose test loss is offset per seed: engine +0.01 s, muP +0.025 on
    seed 2 only, SP none."""
    offsets = {"sp": lambda s: 0.0, "mup": lambda s: 0.025 * (s == 2), "engine": lambda s: 0.01 * s}
    runs = {}
    for arm in h.ARMS["W"]:
        for width in p.widths:
            fill(runs, (arm, width, 2), lambda k, s, a=arm: bowl(-9.0)(k, s) + offsets[a](s), p=p)
    return runs


def test_paired_differences_are_per_seed_and_need_the_same_seeds():
    runs = paired_runs(FOLLOWUP_P)
    out = h.transfer_summary(runs, FOLLOWUP_P, "W", h.sweep_fits(runs, FOLLOWUP_P, "W"), DELTA)
    claims = out["claims"]
    assert claims["Engine vs tuned SP"]["seeds"] == [2, 3]                       # tuned rows skip seed 1
    assert claims["Engine vs tuned SP"]["diffs"] == pytest.approx([0.02, 0.03])
    assert claims["Engine vs muP transfer"]["diffs"] == pytest.approx([0.01, -0.005, 0.03])
    assert claims["Tuned engine vs tuned muP"]["diffs"] == pytest.approx([-0.005, 0.03])
    runs = paired_runs(P)                                          # default protocol: muP transfers with one seed
    default = h.transfer_summary(runs, P, "W", h.sweep_fits(runs, P, "W"), DELTA)["claims"]
    assert default["Engine vs tuned SP"]["diffs"] is not None and default["Engine vs muP transfer"]["diffs"] is None
    assert default["Tuned engine vs tuned muP"] is None                       # muP's one seed is the chooser's: no tuned row
    assert h.paired_line("Engine vs muP transfer", default["Engine vs muP transfer"]) == (
        "Engine vs muP transfer: not paired: seeds [1, 2, 3] vs [1]")
    assert h.paired_line("x", claims["Engine vs muP transfer"]) == "x: seed 1 +0.0100, seed 2 -0.0050, seed 3 +0.0300"


def test_signed_seed_shifts_are_negative_when_every_seed_moves_down():
    p = FOLLOWUP_P
    runs = {}
    for arm in h.ARMS["W"]:
        fill(runs, (arm, 128, 2), bowl(-9.0), p=p)
        fill(runs, (arm, 512, 2), bowl(-9.5, seed_shift=0.2) if arm == "sp" else bowl(-9.0), p=p)
    fits = h.sweep_fits(runs, p, "W")
    out = h.transfer_summary(runs, p, "W", fits, DELTA)
    assert out["shift"]["sp"] == pytest.approx(-0.5)
    assert out["seed_shift"]["sp"]["values"] == pytest.approx([-0.7, -0.5, -0.3])      # seed s optimum -9.5 + (s-2) 0.2
    assert (out["seed_shift"]["sp"]["min"], out["seed_shift"]["sp"]["max"]) == pytest.approx((-0.7, -0.3))
    assert out["seed_shift"]["engine"]["values"] == pytest.approx([0.0] * 3)
    line = h.seed_shift_line("sp", out["seed_shift"]["sp"])
    assert line == "sp: -0.70, -0.50, -0.30 (min -0.70, max -0.30)"


def test_per_seed_shifts_can_straddle_zero_and_skip_an_undetermined_seed():
    fits = [h.Fit([], 0, -9.0, None, [-9.0, -9.0, -9.0]), h.Fit([], 0, -9.1, None, [-9.3, -8.9, None])]
    shift = h.seed_shifts(fits)
    assert shift["values"] == pytest.approx([-0.3, 0.1, None])
    assert (shift["min"], shift["max"]) == pytest.approx((-0.3, 0.1))
    none = h.seed_shifts([h.Fit([], None, None, "edge", [None]), fits[1]])
    assert none == {"values": [None], "min": None, "max": None}


def test_clipping_at_the_target_points_is_listed_per_seed_for_clipped_arms_only():
    runs = {}
    for arm in h.ARMS["W"]:
        for width in FOLLOWUP_P.widths:
            fill(runs, (arm, width, 2), bowl(-9.0), p=FOLLOWUP_P)
    for (arm, _, _), rs in runs.items():
        for (_, seed), r in rs.items():
            r["clipped_fraction"] = {"sp": 0.1 * seed, "mup": 0.5 + 0.1 * seed, "engine": None}[arm]
    out = h.transfer_summary(runs, FOLLOWUP_P, "W", h.sweep_fits(runs, FOLLOWUP_P, "W"), DELTA)
    assert out["tuned"]["sp"]["clipped"] == pytest.approx([0.2, 0.3])
    assert out["transfer"]["mup"]["clipped"] == pytest.approx([0.6, 0.7, 0.8])
    assert out["transfer"]["engine"]["clipped"] == [None] * 3
    lines = h._clipping_lines(out)
    assert "sp tuned (log2 lr -9.0): 0.200, 0.300" in lines
    assert "mup at proxy lr (log2 lr -9.0): 0.600, 0.700, 0.800" in lines
    assert not any(line.startswith("engine") for line in lines)


def test_clipping_statistics_pool_all_conditions_and_lrs_of_an_arm_and_skip_unclipped_arms():
    def clipped(fraction):
        return {**record(1.0), "clipped_fraction": fraction}
    runs = {("sp", 128, 2): {(0, 1): clipped(0.1), (0, 2): clipped(0.5), (1, 1): clipped(0.9)},
            ("sp", 512, 2): {(0, 1): clipped(0.3)}, ("engine", 512, 2): {(0, 1): record(1.0)}}
    assert h.clipping_stats(runs) == {"sp": {"runs": 4, "median": pytest.approx(0.4), "min": 0.1, "max": 0.9}}


@pytest.mark.corpus
def test_a_pooled_clipping_section_and_the_summary_carry_the_statistics(tmp_path, monkeypatch):
    def clipping_train(p, model, point, source):
        return {**landscape_train()(p, model, point, source), "clipped_fraction": 0.25 if point.arm == "sp" else None}
    runs = run_synthetic(tmp_path, monkeypatch, clipping_train, FOLLOWUP_P, ("W",))
    summary = h.analyze(tmp_path)
    sp_runs = sum(len(rs) for (arm, _, _), rs in runs.items() if arm == "sp")
    assert summary["clipping"] == {"llama": {"sp": {"runs": sp_runs, "median": 0.25, "min": 0.25, "max": 0.25}}}
    text = h.format_summary(summary)
    assert "sp: 0.250, 0.250 .. 0.250 (" in text and "sp tuned (log2 lr -10.0): 0.250, 0.250" in text
    assert "| slope | 90% interval | fixed within ±τ | falls |" in text


def test_code_version_records_head_and_whether_tracked_files_are_dirty(tmp_path):
    def git(*args):
        config = ["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        done = subprocess.run(["git", "-C", str(tmp_path), *config, *args], check=True, capture_output=True, text=True)
        return done.stdout.strip()
    git("init")
    (tmp_path / "a.txt").write_text("1")
    git("add", "a.txt")
    git("commit", "-m", "init")
    head = git("rev-parse", "HEAD")
    assert h.code_version.__wrapped__(tmp_path) == {"commit": head, "dirty": False}
    (tmp_path / "untracked.txt").write_text("x")
    assert h.code_version.__wrapped__(tmp_path)["dirty"] is False
    (tmp_path / "a.txt").write_text("2")
    assert h.code_version.__wrapped__(tmp_path) == {"commit": head, "dirty": True}


def test_tree_hash_follows_the_files_of_the_imported_tree_not_caches(tmp_path, monkeypatch):
    (tmp_path / "sub").mkdir()
    (tmp_path / "__init__.py").write_text("a = 1\n")
    (tmp_path / "sub" / "rule.py").write_text("b = 2\n")
    monkeypatch.setattr(tensor_engine, "__file__", str(tmp_path / "__init__.py"))
    first = h.tree_hash.__wrapped__()
    assert re.fullmatch("[0-9a-f]{64}", first) and first == h.tree_hash.__wrapped__()
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "x.pyc").write_bytes(b"cache")
    assert h.tree_hash.__wrapped__() == first
    (tmp_path / "sub" / "rule.py").write_text("b = 3\n")
    changed = h.tree_hash.__wrapped__()
    assert changed != first
    (tmp_path / "sub" / "rule.py").rename(tmp_path / "sub" / "moved.py")                # a path counts, not only bytes
    assert h.tree_hash.__wrapped__() not in (first, changed)


def test_adamw_executability_check_names_every_unexecutable_rule_and_exempts_frozen_parameters():
    def rule(lr=1.0, plain_step=True, gradient_coupled_l2=False):
        return types.SimpleNamespace(lr=lr, plain_step=plain_step, gradient_coupled_l2=gradient_coupled_l2)
    h.check_adamw_executable({"a": rule(), "frozen": rule(lr=None, plain_step=False, gradient_coupled_l2=True)})
    rules = {"a": rule(), "b": rule(plain_step=False), "c": rule(gradient_coupled_l2=True)}
    with pytest.raises(RuntimeError, match="cannot execute.*'b', 'c'"):
        h.check_adamw_executable(rules)


@pytest.mark.parametrize("shape, wide, role", [((8, 8), (16, 16), "hidden"), ((4, 8), (4, 16), "output"),
                                               ((8, 4), (16, 4), "input"), ((8, 4), (8, 4), "input"),
                                               ((8,), (16,), "vector")])
def test_width_role_is_read_from_the_shape_ratios_under_doubling(shape, wide, role):
    assert h.width_role("w", shape, wide) == role


def test_width_role_refuses_a_ratio_other_than_one_or_two():
    with pytest.raises(ValueError, match="w: unsupported width shape ratios \\[1.0, 3.0\\]"):
        h.width_role("w", (4, 8), (4, 24))


def test_loss_row_needs_no_clipped_field_and_carries_none_but_the_hf_row_does():
    bare = {"val": 1.0, "test": 1.5}
    runs = {("sp", 128, 2): {(0, s): dict(bare) for s in h.SEEDS}}
    row = h.loss_row(runs, "sp", (128, 2), 0, h.SEEDS)
    assert row["test"] == [1.5] * 3 and "clipped" not in row
    with pytest.raises(KeyError, match="clipped_fraction"):
        h.clipped_row(runs, "sp", (128, 2), 0, h.SEEDS)
    runs = {("sp", 128, 2): {(0, s): {**bare, "clipped_fraction": 0.1 * s} for s in h.SEEDS}}
    assert h.clipped_row(runs, "sp", (128, 2), 0, h.SEEDS)["clipped"] == pytest.approx([0.1, 0.2, 0.3])
    assert h.tuned_row(runs, "sp", (128, 2), h.Fit([], 0, None, "x", []), h.SEEDS, h.clipped_row)["clipped"]
    assert h.clipped_row(runs, "sp", (128, 2), None, h.SEEDS) is None


def test_runs_recorded_before_the_code_field_still_load(tmp_path):
    point = h.Point("sp", 128, 2, -18, 1)
    path = h.run_path(tmp_path, "llama", point)
    path.parent.mkdir(parents=True)
    old = {"model": "llama", "arm": "sp", "width": 128, "depth": 2, "log2_lr": -9.0, "seed": 1, "steps": 400,
           "val": 1.0, "test": 1.5, "diverged": False, "seconds": 1.0, "clipped_fraction": 0.5}
    path.write_text(json.dumps(old))
    assert h.load_runs(tmp_path, "llama")[("sp", 128, 2)][(-18, 1)] == old


# ---------------------------------------------------------------- the registered diagnostic

@pytest.mark.corpus
def test_diagnostic_arm_has_sp_eps_and_matrix_decay_and_everything_else_the_matched_engines(model, toy_engine):
    reference, reference_optimizer = h.make_arm(MATCHED, model, "engine", 64, 2, -9.0, 1)
    for p in (TOY, MATCHED):                                    # 1-D decay is 0 whether or not the protocol matches
        net, optimizer = h.make_arm(p, model, h.DIAGNOSTIC, 64, 2, -9.0, 1)
        assert all(torch.equal(x, y) for x, y in zip(net.parameters(), reference.parameters()))
        for group, ref in zip(optimizer.param_groups, reference_optimizer.param_groups):
            assert group["eps"] == h.EPS
            assert group["weight_decay"] == (0.0 if group["params"][0].ndim < 2 else h.WEIGHT_DECAY)
            rest = {k: v for k, v in group.items() if k not in ("params", "eps", "weight_decay")}
            assert rest == {k: v for k, v in ref.items() if k not in ("params", "eps", "weight_decay")}
    assert any(g["eps"] != h.EPS for g in reference_optimizer.param_groups)        # the engine's own eps differs
    assert any(g["params"][0].ndim >= 2 and g["weight_decay"] != h.WEIGHT_DECAY
               for g in reference_optimizer.param_groups)


@pytest.mark.corpus
def test_diagnostic_runs_exactly_its_three_points_and_resumes(tmp_path, monkeypatch):
    seen = []

    def fake_train(p, model, point, source):
        seen.append(point)
        return {"model": model, "arm": point.arm, "width": point.width, "depth": point.depth,
                "log2_lr": point.k * h.LOG2_STEP, "seed": point.seed, "steps": p.steps, "val": 1.0, "test": 1.5,
                "diverged": False, "clipped_fraction": None, "seconds": 0.0}
    monkeypatch.setattr(h, "train", fake_train)
    monkeypatch.setattr(h, "write_engine_report", lambda *args: None)
    source = synthetic_source("vit", tmp_path)
    h.execute_diagnostic(InlinePool(), FOLLOWUP_P, tmp_path / "diag", source)
    assert sorted(seen) == [h.Point(h.DIAGNOSTIC, 512, 2, -20, s) for s in (1, 2, 3)]
    assert -20 * h.LOG2_STEP == -10.0
    seen.clear()
    h.execute_diagnostic(InlinePool(), FOLLOWUP_P, tmp_path / "diag", source)
    assert seen == [] and h.read_protocol(tmp_path / "diag") == FOLLOWUP_P


def save_runs(out, model, p, runs):
    """Write run records of in-memory `runs` (fill() records plus the identifying fields) under `out`."""
    (out / "runs").mkdir(parents=True, exist_ok=True)
    (out / "protocol.json").write_text(json.dumps(dataclasses.asdict(p)))
    for (arm, width, depth), rs in runs.items():
        for (k, seed), r in rs.items():
            point = h.Point(arm, width, depth, k, seed)
            full = {**r, "model": model, "arm": arm, "width": width, "depth": depth, "log2_lr": k * h.LOG2_STEP,
                    "seed": seed}
            h.run_path(out, model, point).write_text(json.dumps(full))


def diagnostic_dirs(tmp_path, diag_test, engine_proxy=-10.0):
    """A follow-up directory (engine optimum `engine_proxy`; tuned SP's test loss 0.2 below the engine's) and a
    diagnostic directory whose three seeds have test loss diag_test + 0.001 (s - 2)."""
    runs = {}
    for arm, x0 in (("sp", -9.0), ("mup", -9.0), ("engine", engine_proxy)):
        fill(runs, (arm, 128, 2), bowl(x0), p=FOLLOWUP_P)
    fill(runs, ("sp", 512, 2), lambda k, s: bowl(-11.0)(k, s) - 0.2, p=FOLLOWUP_P)
    fill(runs, ("mup", 512, 2), bowl(-9.0), p=FOLLOWUP_P)
    fill(runs, ("engine", 512, 2), bowl(engine_proxy), centre=h.grid_index(engine_proxy), p=FOLLOWUP_P)
    save_runs(tmp_path / "followup", "vit", FOLLOWUP_P, runs)
    diag = {(h.DIAGNOSTIC, 512, 2): {(h.DIAGNOSTIC_K, s): {"val": 1.0, "test": diag_test + 0.001 * (s - 2),
                                                           "clipped_fraction": None} for s in h.SEEDS}}
    save_runs(tmp_path / "diag", "vit", FOLLOWUP_P, diag)
    return tmp_path / "diag", tmp_path / "followup"


@pytest.mark.parametrize("diag_test, reading, vs_engine, vs_sp", [
    (1.3, "accounts", False, True),                             # at tuned SP's 1.3, away from the engine's 1.5
    (1.5, "does not account", True, False),
    (1.4, "inconclusive", False, False)])
def test_diagnostic_report_reads_the_registered_outcome_beside_the_followup(tmp_path, capsys, diag_test, reading,
                                                                           vs_engine, vs_sp):
    out, compare = diagnostic_dirs(tmp_path, diag_test)
    summary = h.analyze_diagnostic(out, compare)
    assert summary["reading"] == reading
    assert json.loads((out / "summary.json").read_text()) == summary
    row = summary["transfer"][h.DIAGNOSTIC]
    assert (row["log2_lr"], row["seeds"]) == (-10.0, 3) and summary["design"]["delta"] == pytest.approx(DELTA)
    assert row["mean"] == pytest.approx(diag_test)
    assert summary["transfer"]["engine"]["mean"] == pytest.approx(1.5)
    assert summary["tuned"]["sp"]["mean"] == pytest.approx(1.3)
    claims = summary["claims"]
    assert claims["Diagnostic vs engine transfer"]["equivalent"] is vs_engine
    assert claims["Diagnostic vs tuned SP"]["equivalent"] is vs_sp
    assert claims["Diagnostic vs tuned SP"]["seeds"] == [2, 3]                       # tuned SP skips seed 1
    assert claims["Diagnostic vs tuned SP"]["gap"] == pytest.approx(diag_test + 0.0005 - 1.3)    # the diagnostic's seeds 2, 3
    assert claims["Diagnostic vs engine transfer"]["seeds"] == [1, 2, 3]
    h.main(["analyze", "--diagnostic", "--out", str(out), "--compare", str(compare)])
    text = capsys.readouterr().out
    assert f"Reading: {reading}" in text and "| engine_sp_eps_wd at proxy lr | -10.0 | 3 |" in text
    assert "| engine at proxy lr | -10.0 | 3 |" in text and "| sp tuned | " in text
    assert "Diagnostic vs tuned SP: " in text and "Paired, Diagnostic vs engine transfer: seed 1 " in text


def test_diagnostic_reading_follows_the_registered_rule_for_every_combination():
    def claim(equivalent):
        return {"equivalent": equivalent}
    assert h.diagnostic_reading(claim(False), claim(True)) == "accounts"
    assert h.diagnostic_reading(claim(True), claim(False)) == "does not account"
    assert h.diagnostic_reading(claim(True), claim(True)) == "inconclusive"
    assert h.diagnostic_reading(claim(False), claim(False)) == "inconclusive"
    assert h.diagnostic_reading(claim(None), claim(True)) is None                      # an untested claim


def test_diagnostic_report_refuses_a_followup_whose_engine_lr_is_not_the_registered_base(tmp_path):
    out, compare = diagnostic_dirs(tmp_path, 1.3, engine_proxy=-9.0)
    with pytest.raises(ValueError, match="not the follow-up the diagnostic registered"):
        h.analyze_diagnostic(out, compare)


def test_diagnostic_report_is_unavailable_until_all_three_seeds_ran(tmp_path):
    out, compare = diagnostic_dirs(tmp_path, 1.3)
    h.run_path(out, "vit", h.Point(h.DIAGNOSTIC, 512, 2, h.DIAGNOSTIC_K, 3)).unlink()
    summary = h.analyze_diagnostic(out, compare)
    assert summary["reading"] is None and summary["claims"] == {"Diagnostic vs engine transfer": None,
                                                                 "Diagnostic vs tuned SP": None}
    assert "Reading: not available" in "\n".join(h._diagnostic_lines(summary))


def test_cli_diagnostic_runs_the_followup_protocol_in_its_own_directory(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(h, "run_diagnostic", lambda *args: seen.append(args))
    h.main(["run", "--model", "vit", "--diagnostic", "--data", "cifar", "--steps", "5"])
    assert seen == [(dataclasses.replace(FOLLOWUP_P, steps=5), h.DIAGNOSTIC_OUT, 4, "cifar")]
    for argv, message in ((["--model", "vit", "--diagnostic", "--data", "x", "--sweep", "W"], "--diagnostic runs"),
                          (["--model", "vit", "--diagnostic", "--data", "x", "--followup"], "--diagnostic runs"),
                          (["--model", "llama", "--diagnostic"], "--diagnostic runs"),
                          (["--model", "llama"], "--sweep is required")):
        with pytest.raises(SystemExit):
            h.main(["run", *argv])
        assert message in capsys.readouterr().err
    assert len(seen) == 1


# ---------------------------------------------------------------- data splits

def encoded_cifar(root):
    """A CIFAR-like folder whose image i is a constant image of pixel value i: ids 0-49 train pool, 100-109 test."""
    folder = root / "cifar_ids"
    folder.mkdir()
    for i in range(5):
        batch = {b"data": np.repeat(np.arange(10 * i, 10 * i + 10, dtype=np.uint8)[:, None], 3072, axis=1),
                 b"labels": [0] * 10}
        (folder / f"data_batch_{i + 1}").write_bytes(pickle.dumps(batch))
    test = {b"data": np.repeat(np.arange(100, 110, dtype=np.uint8)[:, None], 3072, axis=1), b"labels": [0] * 10}
    (folder / "test_batch").write_bytes(pickle.dumps(test))
    return folder


def image_ids(x):
    return {round((v + 1) * 127.5) for v in x[:, 0, 0, 0].tolist()}


def test_cifar_train_val_test_are_disjoint_and_come_from_their_own_pools(tmp_path):
    p = h.Protocol(vit_batch=4, val_images=12, test_images=7)
    data = h.image_data(p, encoded_cifar(tmp_path))
    val = set().union(*(image_ids(x) for x, _ in data.val))
    test = set().union(*(image_ids(x) for x, _ in data.test))
    rng, train = np.random.default_rng(0), set()
    for _ in range(300):
        train |= image_ids(data.train_batch(rng)[0])
    assert len(val) == 12 and len(test) == 7
    assert val <= set(range(50)) and test <= set(range(100, 110)) and train <= set(range(50))
    assert train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test)
    assert train | val == set(range(50))                                      # train is the whole rest of the pool


def test_text_train_val_test_are_the_contiguous_90_5_5_byte_ranges(tmp_path):
    size = 4000
    raw = np.full(size, ord("A"), dtype=np.uint8)
    raw[int(size * 0.9):int(size * 0.95)] = ord("B")
    raw[int(size * 0.95):] = ord("C")
    source = tmp_path / "stories.txt"
    source.write_bytes(raw.tobytes())
    p = dataclasses.replace(TOY, eval_windows=64, llama_batch=8)
    data = h.text_data(p, source)

    def bytes_of(chunks):
        return {int(v) for x, y in chunks for t in (x, y) for v in t.unique()}
    assert bytes_of(data.val) == {ord("B")} and bytes_of(data.test) == {ord("C")}
    rng = np.random.default_rng(0)
    assert {int(v) for _ in range(200) for t in data.train_batch(rng) for v in t.unique()} == {ord("A")}
    assert sum(len(x) for x, _ in data.val) == sum(len(x) for x, _ in data.test) == p.eval_windows


def test_image_splits_are_fixed_and_sized_by_the_protocol(tmp_path):
    folder = synthetic_source("vit", tmp_path)
    p = h.Protocol(vit_batch=4, val_images=10, test_images=6)
    data = h.image_data(p, folder)
    assert sum(len(y) for _, y in data.val) == 10 and sum(len(y) for _, y in data.test) == 6
    again = h.image_data(p, folder)
    assert torch.equal(data.test[0][0], again.test[0][0]) and torch.equal(data.val[0][0], again.val[0][0])
    with pytest.raises(ValueError, match="test_images"):
        h.image_data(h.Protocol(val_images=10, test_images=11), folder)
    with pytest.raises(ValueError, match="val_images"):
        h.image_data(h.Protocol(val_images=50, test_images=10), folder)
