"""experiments/hf_transfer.py: analysis on known landscapes, the schedule, and a toy end-to-end run of the CLI path."""
from __future__ import annotations

import concurrent.futures
import json
import math
import pickle
import types

import numpy as np
import pytest
import torch

import experiments.hf_transfer as h

P = h.Protocol()
TOY = h.Protocol(steps=3, head_dim=16, seq=16, llama_batch=2, vit_batch=4, eval_windows=8, val_images=10, test_images=10,
                 proxy=(32, 2), widths=(32, 64), depths=(2, 3), radius=1, max_extensions=0, max_shifts=0)
INF = math.inf


def bowl(x0, curvature=0.1, seed_shift=0.0):
    """Loss landscape over the grid index k with a parabola minimum at log2 lr = x0 (seed s shifts it by (s-2)*shift)."""
    return lambda k, s: 1 + curvature * (k * h.LOG2_STEP - x0 - (s - 2) * seed_shift) ** 2


def play(landscape, centre=-18, p=P, seeds=h.SEEDS):
    """Run the schedule against a landscape; returns the val losses it asked for and its multi-seed points."""
    val = {}
    while True:
        missing, points = h.plan(val, centre, p, seeds)
        if not missing:
            return val, points
        val.update({ks: landscape(*ks) for ks in missing})


def record(value):
    return {"val": None if value == INF else value, "test": None if value == INF else value + 0.5}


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
    land = lambda k, s: bowl(-9.0 if s == 1 else -7.5)(k, s)
    val, points = play(land)
    assert points == [-19, -18, -17, -16, -15]
    assert h.fit_condition(val, -18, P).optimum == pytest.approx(-8.0)


def test_per_seed_optima_and_arm_statistics_on_a_drifting_landscape():
    widths = (64, 128, 256, 512)
    optima = [-9 - 0.3 * math.log2(w / 128) for w in widths]
    fits = []
    for x0 in optima:
        val, _ = play(bowl(x0, seed_shift=0.1), centre=h.grid_index(x0))
        fits.append(h.fit_condition(val, h.grid_index(x0), P))
    stats = h.arm_stats([math.log2(w) for w in widths], fits)
    assert stats["determined"]
    assert stats["slope"] == pytest.approx(-0.3)
    assert stats["range"] == pytest.approx(0.9)
    assert stats["seed_slopes"] == pytest.approx([-0.3] * 3)
    assert stats["seed_ranges"] == pytest.approx([0.9] * 3)
    assert fits[0].seed_optima == pytest.approx([optima[0] - 0.1, optima[0], optima[0] + 0.1])


def test_slope_needs_three_points():
    fits = [h.Fit([], 0, o, None, [o] * 3) for o in (-9.0, -9.5)]
    assert h.arm_stats([6.0, 7.0], fits)["slope"] is None
    assert h.ls_slope([1, 2, 3], [0, 1, 2]) == pytest.approx(1.0)


def stats_for(optima, seed_optima=None):
    fits = [h.Fit([], 0, o, None, seed_optima[i] if seed_optima else [o] * 3) for i, o in enumerate(optima)]
    return h.arm_stats([6.0, 7.0, 8.0], fits)


def test_width_gate_pass_fail_and_readings():
    flat, drifting = stats_for([-9.0, -9.1, -9.0]), stats_for([-8.5, -9.0, -9.5])
    sp_down = stats_for([-8.0, -9.0, -10.0])
    assert h.gate("W", {"engine": flat, "sp": sp_down, "mup": flat})["verdict"] == "pass"
    sp_up = stats_for([-10.0, -9.0, -8.0])
    assert h.gate("W", {"engine": flat, "sp": sp_up, "mup": flat})["checks"]["sp_drift"] is False
    broken = h.gate("W", {"engine": drifting, "sp": sp_down, "mup": drifting})
    assert broken["verdict"] == "fail" and broken["reading"] == "finite-size first"
    assert h.gate("W", {"engine": drifting, "sp": sp_down, "mup": flat})["reading"] == "engine finding"
    assert h.gate("W", {"engine": flat, "sp": sp_down, "mup": drifting})["reading"] is None
    undetermined = stats_for([-9.0, None, -9.0])
    assert h.gate("W", {"engine": undetermined, "sp": sp_down, "mup": flat})["pass"] is False


def test_sp_slope_with_two_determined_optima_fails_the_width_gate():
    flat = stats_for([-9.0, -9.1, -9.0])
    two_points = h.arm_stats([6.0, 7.0, 8.0, 9.0], [h.Fit([], 0, o, None, [o] * 3) for o in (-8.0, None, -9.0, None)])
    assert two_points["slope"] is None
    assert h.gate("W", {"engine": flat, "sp": two_points, "mup": flat})["pass"] is False


def test_depth_gate_has_no_sp_criterion():
    flat = stats_for([-9.0, -9.1, -9.0])
    out = h.gate("L", {"engine": flat, "sp": stats_for([-9.0, -9.0, -9.0])})
    assert out["verdict"] == "pass" and "sp_drift" not in out["checks"]


def test_noise_limited_when_per_seed_statistics_straddle_a_threshold():
    per_condition = [[-9.0, -9.0, -9.9], [-9.0, -9.0, -9.0], [-9.0, -9.0, -9.0]]   # [condition][seed]
    engine = stats_for([-9.0, -9.0, -9.0], seed_optima=per_condition)
    assert engine["seed_ranges"] == pytest.approx([0.0, 0.0, 0.9])
    out = h.gate("L", {"engine": engine})
    assert out["pass"] and out["noise_limited"] and out["verdict"] == "pass (noise-limited)"


def test_transfer_claim_rule():
    inside = h.transfer_claim([1.00, 1.02, 1.01], [1.00, 1.00, 1.04])
    assert inside["matches"] and inside["tolerance"] == pytest.approx(0.04)
    outside = h.transfer_claim([1.10, 1.11, 1.12], [1.00, 1.00, 1.01])
    assert not outside["matches"] and outside["gap"] == pytest.approx(1.11 - 3.01 / 3)


def test_width_verdict_needs_both_models():
    passing, failing = {"W": {"gate": {"pass": True}}}, {"W": {"gate": {"pass": False}}}
    assert h.width_verdict({"llama": passing, "vit": passing}) is True
    assert h.width_verdict({"llama": passing}) is None
    assert h.width_verdict({"llama": failing}) is False


def test_next_condition_starts_from_seed1_and_waits_for_the_nearest_condition():
    runs = {("sp", 128, 2): {(k, 1): record(bowl(-9.3)(k, 1)) for k in range(-21, -14)}}
    starts = h.centres(runs, P, "W", "sp")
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
    stats = h.arm_stats([6.0, 7.0, 8.0], [fit] * 3)
    assert len(stats["seed_slopes"]) == len(stats["seed_ranges"]) == 1


@pytest.mark.parametrize("engine_offset, matches", [(0.0, True), (0.2, False)])
def test_transfer_summary_claim_uses_test_losses_at_the_proxy_lr(engine_offset, matches):
    runs = {}
    for depth in (2, 4, 8):
        fill(runs, ("sp", 128, depth), bowl(-9.0))
        fill(runs, ("engine", 128, depth), lambda k, s, d=depth: bowl(-9.0)(k, s) + (engine_offset if d == 8 else 0))
    out = h.transfer_summary(runs, P, "L", h.sweep_fits(runs, P, "L"))
    assert out["target"] == [128, 8]
    assert out["transfer"]["mup"] == out["transfer"]["sp"]     # mup is not run on the depth sweep
    assert len(out["transfer"]["sp"]["test"]) == 1 and len(out["transfer"]["engine"]["test"]) == 3
    assert len(out["sp_tuned"]["test"]) == 3
    assert out["transfer"]["engine"]["log2_lr"] == -9.0 and out["transfer"]["engine"]["mean"] == pytest.approx(1.5 + engine_offset)
    assert out["sp_tuned"]["mean"] == pytest.approx(1.5)
    assert out["claim"]["matches"] is matches and out["claim"]["gap"] == pytest.approx(engine_offset)


def test_lr_schedule_warms_up_over_two_percent_then_cosines_to_a_tenth():
    assert h.lr_factor(0, 500) == pytest.approx(0.1)
    assert h.lr_factor(9, 500) == pytest.approx(1.0) and h.lr_factor(10, 500) == pytest.approx(1.0)
    assert 0.1 <= h.lr_factor(499, 500) < 0.1001
    assert h.lr_factor(255, 500) < h.lr_factor(100, 500)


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
    pytest.importorskip("transformers" if request.param == "llama" else "timm")
    return request.param


def test_mup_init_and_lr_are_sp_scaled_per_tensor(model):
    roles = h.width_roles(model, 2, TOY)
    assert {role for role, _ in roles.values()} >= {"hidden", "output", "input", "vector"}
    sp, _ = h.make_arm(TOY, model, "sp", 64, 2, -9.0, 1)
    mup, optimizer = h.make_arm(TOY, model, "mup", 64, 2, -9.0, 1)
    sp_params = dict(sp.named_parameters())
    for group, (name, parameter) in zip(optimizer.param_groups, mup.named_parameters()):
        role, base_shape = roles[name]
        ntilde = parameter.shape[1] / base_shape[1] if parameter.ndim >= 2 else 1.0
        init_factor = {"hidden": ntilde ** -0.5, "output": 1 / ntilde}.get(role, 1.0)
        lr_factor = 1 / ntilde if role in ("hidden", "output") else 1.0
        assert torch.allclose(parameter, sp_params[name] * init_factor), name
        assert group["lr"] == pytest.approx(2.0 ** -9 * lr_factor), name


def test_unexpected_width_shape_ratio_raises():
    pytest.importorskip("transformers")
    with pytest.raises(ValueError, match="shape ratios"):
        h.width_roles("llama", 2, h.Protocol(head_dim=16, proxy=(48, 2)))   # kv heads 1 -> 3: ratio 3


def test_engine_groups_come_from_traced_param_groups(model, monkeypatch):
    traced = h.engine(model, TOY)[0]
    made = []
    original = type(traced).param_groups

    def spy(self, *args, **kwargs):
        made.append(original(self, *args, **kwargs))
        return made[-1]

    monkeypatch.setattr(type(traced), "param_groups", spy)
    _, optimizer = h.make_arm(TOY, model, "engine", 64, 2, -9.0, 1)
    assert len(made) == 1
    for group, source in zip(optimizer.param_groups, made[0]):
        assert all(group[key] == source[key] for key in ("lr", "eps", "weight_decay", "betas"))
    assert len(optimizer.param_groups) == len(made[0])


def test_engine_refuses_a_derivation_with_issues(model, monkeypatch):
    traced = h.engine(model, TOY)[0]

    monkeypatch.setattr(h, "trace", lambda *args, **kwargs: traced)
    monkeypatch.setattr(h, "derive", lambda graph: types.SimpleNamespace(issues=["synthetic issue"]))
    with pytest.raises(RuntimeError, match="derivation issues"):
        h.engine.__wrapped__(model, TOY)


def test_toy_sweeps_run_resume_analyze_and_plot(model, tmp_path):
    source = synthetic_source(model, tmp_path)
    out = tmp_path / "out"
    h.run_sweep(TOY, model, "W", out, workers=2, source=source)
    proxy_files = {f: f.stat().st_mtime_ns for f in (out / "runs").glob("*_w32_d2_*.json")}
    h.run_sweep(TOY, model, "L", out, workers=2, source=source)
    assert {f: f.stat().st_mtime_ns for f in proxy_files} == proxy_files    # the depth sweep reused the shared proxy
    records = [json.loads(f.read_text()) for f in sorted((out / "runs").glob("*.json"))]
    for r in records:
        assert r["model"] == model and r["steps"] == TOY.steps
        assert r["diverged"] == (r["val"] is None) == (r["test"] is None)
        assert r["diverged"] or (math.isfinite(r["val"]) and math.isfinite(r["test"]))
        assert (r["clipped_fraction"] is None) == (r["arm"] == "engine")
        assert r["seed"] == 1 or r["arm"] != "mup"

    runs = h.load_runs(out, model)
    for sweep in ("W", "L"):
        assert h.sweep_points(runs, TOY, sweep) == [] and h.transfer_points(runs, TOY, sweep) == []

    summary = h.analyze(out)
    assert json.loads((out / "summary.json").read_text()) == summary
    for sweep, arms in (("W", {"sp", "mup", "engine"}), ("L", {"sp", "engine"})):
        assert set(summary[model][sweep]["arms"]) == arms
        assert summary[model][sweep]["gate"]["verdict"] in {"pass", "fail", "pass (noise-limited)", "fail (noise-limited)"}
        assert set(summary[model][sweep]["transfer"]) >= arms | {"mup"}
    assert "Transfers along width" in h.format_summary(summary)
    assert "Rules" in (out / f"engine_{model}.txt").read_text()
    assert all(path.stat().st_size > 0 for path in h.plot(out))


class InlinePool:
    """Executor running jobs in this process, so a patched `train` reaches them."""

    def submit(self, fn, *args):
        future = concurrent.futures.Future()
        future.set_result(fn(*args))
        return future


def synthetic_train(p, model, point, source):
    """A noise-free landscape: SP's optimum drifts down with width, Engine's and muP's stay put."""
    x0 = {"sp": -9 - 0.5 * math.log2(point.width / 128), "mup": -9.1, "engine": -9.0}[point.arm]
    val = bowl(x0)(point.k, point.seed)
    return {"model": model, "arm": point.arm, "width": point.width, "depth": point.depth,
            "log2_lr": point.k * h.LOG2_STEP, "seed": point.seed, "steps": p.steps, "val": val, "test": val + 0.5,
            "diverged": False, "clipped_fraction": None, "seconds": 0.0}


def test_full_protocol_schedule_gate_and_transfer_on_a_synthetic_landscape(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "train", synthetic_train)
    monkeypatch.setattr(h, "write_engine_report", lambda *args: None)
    for sweep in ("W", "L"):
        h.execute_sweep(InlinePool(), P, "llama", sweep, tmp_path)
    runs = h.load_runs(tmp_path, "llama")
    assert h.sweep_points(runs, P, "W") == [] and h.transfer_points(runs, P, "W") == []
    summary = h.analyze_model(runs, P)
    w = summary["W"]
    assert w["arms"]["engine"]["slope"] == pytest.approx(0.0, abs=1e-9)
    assert w["arms"]["sp"]["slope"] == pytest.approx(-0.5)
    assert w["gate"]["verdict"] == "pass"
    assert w["transfer"]["engine"]["log2_lr"] == -9.0 and w["transfer"]["sp"]["log2_lr"] == -9.0
    assert w["sp_tuned"]["log2_lr"] == -10.0                   # tuned SP at d512 sits at its own optimum
    assert w["claim"]["matches"] and w["claim"]["gap"] == pytest.approx(0.0)    # both sit at the loss minimum
    assert w["transfer"]["sp"]["mean"] == pytest.approx(1.5 + 0.1)             # SP at the proxy lr: one octave off
    assert {r["seed"] for (arm, _, _), rs in runs.items() if arm == "mup" for r in rs.values()} == {1}
    assert len(w["transfer"]["sp"]["test"]) == len(w["transfer"]["mup"]["test"]) == 1
    assert len(w["transfer"]["engine"]["test"]) == len(w["sp_tuned"]["test"]) == 3
    assert summary["L"]["gate"]["verdict"] == "pass" and "sp_drift" not in summary["L"]["gate"]["checks"]


def test_image_splits_are_held_out_fixed_and_sized_by_the_protocol(tmp_path):
    folder = synthetic_source("vit", tmp_path)
    p = h.Protocol(vit_batch=4, val_images=10, test_images=6)
    data = h.image_data(p, folder)
    assert sum(len(y) for _, y in data.val) == 10 and sum(len(y) for _, y in data.test) == 6
    again = h.image_data(p, folder)
    assert torch.equal(data.test[0][0], again.test[0][0])               # a fixed seeded subset
    with pytest.raises(ValueError, match="test_images"):
        h.image_data(h.Protocol(val_images=10, test_images=11), folder)
    with pytest.raises(ValueError, match="val_images"):
        h.image_data(h.Protocol(val_images=50, test_images=10), folder)
