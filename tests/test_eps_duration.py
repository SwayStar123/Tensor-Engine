"""experiments/eps_duration: the gauge control, the renderer and the family it relies on, the nulls, the joint fit, the
MLP task and the eps-dominant flow constants, and the detectors."""
import math

import numpy as np
import torch

from experiments import eps_duration as E
from tensor_engine.assumptions import MOVING_BETA_STEP_BOUND
from tensor_engine.sde import clock_bound_record
from tests import references as ref

GRID = np.arange(-2.0, 4.01, 0.5)


def test_gauge_control_is_bitwise():
    a = E.run(1, 1, 0, trajectory=True)
    b = E.run(1, 1, 0, loss_scale=4.0, eps_scale=4.0, trajectory=True)
    assert float((a["path"] - b["path"]).abs().max()) == 0.0


def test_eps_star_moves_by_the_gauge():
    """loss x4 moves a bracketed eps* by log2 4."""
    one = E.STREAMS[:1]
    base = E.curves([(1, 1)], (0,), 1, streams=one)
    scaled = E.curves([(1, 1)], (0,), 1, streams=one, loss_scale=4.0)
    assert E.unbracketed(base, scaled) == []
    assert E.exact(E.shifts(base, scaled), math.log2(4))


def _parabola(centre: float) -> dict:
    return {(1, 1, 0): {"loss": np.exp((E.EPS_GRID - centre) ** 2)[None]}}


def test_unbracketed_optima_fail_the_shift_control():
    """Two extrapolated fits moving by exactly the planted shift must not pass; the same shift inside the grid does."""
    inside = (_parabola(0.3), _parabola(2.3))
    assert E.exact(E.shifts(*inside), 2.0) and E.unbracketed(*inside) == []
    out = (_parabola(E.EPS_GRID[-1] + 1), _parabola(E.EPS_GRID[-1] + 3))
    assert E.shifts(*out) == [None] and not E.exact(E.shifts(*out), 2.0)
    assert len(E.unbracketed(*out)) == 2


def test_run_hands_the_optimizer_the_schedule_and_the_paper_eps_override(monkeypatch):
    """What `run` hands `EngineOptimizer` at a non-base cell, per rule: the run's own model parameters (at the seed's
    init), every group key as `param_groups` renders it for that cell, lr, eps and both betas from the schedule, the
    schedule's step count executed, and the paper rule differing only in eps, by PAPER_EPS."""
    for key in ("lr", "one_minus_beta1", "one_minus_beta2", "steps"):
        assert getattr(E.SCHEDULE, key) == ref.COMPLETE_D_P_SCHEDULE[key], key
    calls, models, build = [], [], E._model

    class Recording(E.EngineOptimizer):
        def __init__(self, groups, *args, **kwargs):
            groups = list(groups)
            self.record = {"steps": 0, "groups": [{k: v for k, v in g.items() if k != "params"} for g in groups],
                           "params": [p for g in groups for p in g["params"]],
                           "init": [p.detach().clone() for g in groups for p in g["params"]]}
            calls.append(self.record)
            super().__init__(groups, *args, **kwargs)

        def step(self):
            self.record["steps"] += 1
            return super().step()

    def recording_model(*args, **kwargs):
        model, ratios = build(*args, **kwargs)
        models.append(model)
        return model, ratios

    monkeypatch.setattr(E, "EngineOptimizer", Recording)
    monkeypatch.setattr(E, "_model", recording_model)
    rb, rd = 4, 8
    for rule in ("engine", "paper"):
        E.run(rb, rd, 0, rule=rule)
    with np.errstate(divide="ignore"):
        E.run(rb, rd, 0, eps_scale=0.0)
    engine, paper, zero_eps = calls
    spec, ratios = E.TASKS["linear"], {"batch": rb, "tokens": rd, "width": 1}
    fresh, _ = build(rb, rd, 0, base_eps=spec.eps0)
    rendered = E.param_groups(fresh, spec.lr0, spec.eps0, optimizer=E.ADAM, base_betas=E.BETAS)
    assert engine["groups"] == [{k: v for k, v in g.items() if k != "params"} for g in rendered]
    init = [p for g in rendered for p in g["params"]]
    for record, model in zip((engine, paper), models):
        assert len(record["params"]) == len(list(model.parameters()))
        assert {id(p) for p in record["params"]} == {id(p) for p in model.parameters()}
        assert len(record["init"]) == len(init)
        assert all(torch.equal(a, b) for a, b in zip(record["init"], init))
        assert all(not torch.equal(p.detach(), a) for p, a in zip(record["params"], record["init"]))
    betas = tuple(1 - (1 - b) * getattr(E.SCHEDULE, f"one_minus_beta{i}").value(ratios) for i, b in ((1, E.BETAS[0]),
                                                                                                    (2, E.BETAS[1])))
    factor = E.PAPER_EPS.value(ratios)
    assert factor != 1.0 and betas != E.BETAS
    decision = clock_bound_record(E.BETAS, spec.eps0)
    assert all(decision in r.decided for r in models[0].rules.values() if r.lr is not None)
    for group in engine["groups"]:
        assert group["moving_beta_bound"] == dict(name=decision.name, outcome=decision.outcome.value,
                                                  claim=decision.claim, reason=decision.reason,
                                                  betas=group["betas"], eps=group["eps"])
    for model in models[1:]:
        assert all(MOVING_BETA_STEP_BOUND in r.assumes for r in model.rules.values() if r.lr is not None)
    assert all("moving_beta_bound" not in group for record in (paper, zero_eps) for group in record["groups"])
    assert all(g["eps"] == 0.0 and "verification" not in g for g in zero_eps["groups"])
    for record in (engine, paper, zero_eps):
        assert record["steps"] == round(E.BASE_STEPS * E.SCHEDULE.steps.value(ratios))
        for group in record["groups"]:
            assert math.isclose(group["lr"], spec.lr0 * E.SCHEDULE.lr.value(ratios), rel_tol=1e-12)
            assert all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(group["betas"], betas))
    assert len(engine["groups"]) == len(paper["groups"])
    for e, p in zip(engine["groups"], paper["groups"]):
        assert math.isclose(e["eps"], spec.eps0 * E.SCHEDULE.eps.value(ratios), rel_tol=1e-12)
        assert math.isclose(p["eps"], e["eps"] * factor, rel_tol=1e-12)
        assert math.isclose(p["eps"], spec.eps0 * E.PAPER["eps"].value(ratios), rel_tol=1e-12)
        assert "verification" in e and "verification" not in p
        assert {k: v for k, v in e.items() if k not in {"eps", "verification", "moving_beta_bound"}} == {
            k: v for k, v in p.items() if k != "eps"}


def _measured_gradients(rd: int) -> tuple[float, float]:
    """On run's sampler (the same draws at every D) and loss at the init: the population gradient's norm and the
    one-sample label-noise gradient's RMS."""
    spec = E.TASKS["linear"]
    model, ratios = E._model(1, rd, 0)
    teacher = spec.teacher(model, 0)
    x, t = E._batch(spec, teacher, *E._family(ratios, False, spec), 4096, torch.Generator().manual_seed(0))
    (y,), _ = model(None, inputs={"x": x})
    params = list(model.parameters())
    (mean,) = torch.autograd.grad(((y - spec.target(teacher, x)) ** 2).sum(-1).mean(), params, retain_graph=True)
    (full,) = torch.autograd.grad(((y - t) ** 2).sum(-1).mean(), params)
    return float(mean.norm()), float((full - mean).norm()) * math.sqrt(len(x))


def test_family_moves_the_label_noise_gradient_and_the_mean_gradient_as_weak():
    """The mean gradient and the label-noise component of the one-sample gradient move along D as WEAK's mean_gradient
    and token_noise. The iterate-dependent random-design noise ((W - W*) x x^T, scaling like the mean gradient) is not
    measured: the family approximates WEAK."""
    (g1, n1), (g16, n16) = _measured_gradients(1), _measured_gradients(16)
    at = lambda rd: {"batch": 1, "tokens": rd, "width": 1}
    assert math.isclose(g16 / g1, E.WEAK.mean_gradient.value(at(16)) / E.WEAK.mean_gradient.value(at(1)), rel_tol=1e-9)
    assert math.isclose(n16 / n1, E.WEAK.token_noise.value(at(16)) / E.WEAK.token_noise.value(at(1)), rel_tol=1e-9)
    assert E._family(at(16), fixed=True, spec=E.TASKS["linear"]) == (1.0, E.SIGMA)


def test_null_slope_is_the_weighted_split_variance():
    """sd over seeds of the half-stream-difference slope = sqrt(w^T C w / n), w_d = (x_d - mean x) / Sxx, C the cells'
    split covariance (sum_d w_d^2 var_d when the cells are independent), on an unequally spaced grid."""
    rng = np.random.default_rng(1)
    x = np.log2([1.0, 2.0, 8.0, 64.0])
    per_stream = [rng.normal(size=(2, len(x))) for _ in range(6)]
    half = np.array([(a - b) / 2 for a, b in per_stream])
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    expected = math.sqrt(w @ np.cov(half.T) @ w / len(per_stream))
    assert math.isclose(E._null_slope(per_stream, x), expected, rel_tol=1e-12)


def _synthetic(k: float, b: float, batches, durations, seeds, jitter: float = 0.0, offset: float = 0.0) -> dict:
    """Curves log L = (grid - offset - (k + jitter (seed - 1)) log2 rd - b log2 rb)^2 + 1 on two identical streams."""
    curve = lambda rb, rd, s: np.exp((GRID - offset - (k + jitter * (s - 1)) * math.log2(rd) - b * math.log2(rb)) ** 2
                                     + 1)
    return {(rb, rd, s): {"loss": np.stack([curve(rb, rd, s)] * 2), "log2_rho": np.zeros((2, len(GRID)))}
            for rb in batches for rd in durations for s in seeds}


def test_detector_fires_both_ways():
    batches, durations, seeds = (1, 4), (1, 4, 16), (0, 1, 2)
    b = float(E.SCHEDULE.eps.get("batch"))
    for k, winner in ((float(E.SCHEDULE.eps.get("tokens")), "engine"),
                      (float(ref.COMPLETE_D_P_SCHEDULE["eps"].get("tokens")), "paper")):
        out = E.weak_verdicts(_synthetic(k, b, batches, durations, seeds), batches, durations, seeds, GRID)
        for rb in batches:
            row = out["per_B"][rb]
            assert abs(row["slope"] - k) < 1e-9
            loser = "paper" if winner == "engine" else "engine"
            assert abs(row["excess"][winner][0]) < 1e-12 < row["excess"][loser][0]


def test_c2a_passes_on_the_engine_family_fails_on_the_papers_and_is_invalid_when_seeds_disagree():
    """C2a through `weak_verdicts` and `finite_gates`: every seed on the engine's family passes, every seed on the
    paper's fails, one seed of each leaves the contrast within K SE of 0 (INVALID)."""
    durations, b = (1, 4, 16, 64), float(E.SCHEDULE.eps.get("batch"))
    engine, paper = float(E.SCHEDULE.eps.get("tokens")), float(E.PAPER["eps"].get("tokens"))
    for ks, status in (((engine, engine), "PASS"), ((paper, paper), "FAIL"), ((engine, paper), "INVALID")):
        cur = {}
        for s, k in enumerate(ks):
            cur |= _synthetic(k, b, (1,), durations, (s,))
        short, long = (E.weak_verdicts(cur, (1,), d, (0, 1), GRID) for d in ((1, 4, 16), (4, 16, 64)))
        assert E.finite_gates(short, long, (1,))["C2a B1"]["status"] == status


def test_c2a_null_is_the_stream_split_of_each_shifted_cross_duration_comparison():
    """Streams f (1 + u), f (1 - u) (stream mean exactly f), u varying over the grid and, as with a shared stream seed,
    correlated across durations at the paper shift: each seed's contrast is the noiseless one minus
    null_0 - null_s / 10, null_h = window mean of (r_hi(c + h) - r_lo(c))^2 / 4 with r = log((1 + u) / (1 - u)), a
    non-zero null_s that differs from the unshifted-window and the independent-cells values."""
    rng = np.random.default_rng(2)
    f, g = np.exp(GRID ** 2), np.exp((GRID - 1.0) ** 2)
    shift, window, seeds = 2, len(GRID) - 2, (0, 1, 2)
    lo, hi, expected = {}, {}, []
    for s in seeds:
        u_lo, u_hi = rng.uniform(-0.3, 0.3, (2, len(GRID)))
        u_hi[shift:shift + window] = 0.8 * u_lo[:window] + 0.2 * u_hi[shift:shift + window]
        lo[s], hi[s] = (np.stack([c * (1 + u), c * (1 - u)]) for c, u in ((f, u_lo), (g, u_hi)))
        r_lo, r_hi = (np.log((1 + u) / (1 - u)) for u in (u_lo, u_hi))
        null = {h: np.mean((r_hi[h:h + window] - r_lo[:window]) ** 2) / 4 for h in (0, shift)}
        independent = (np.mean(r_lo[:window] ** 2) + np.mean(r_hi[shift:shift + window] ** 2)) / 4
        assert min(null[0], independent) > 2 * null[shift] > 0
        expected.append(E.collapse(f, g, 0, window) - E.collapse(f, g, shift, window) / 10 - null[0] + null[shift] / 10)
    out = E.collapse_contrast(lo, hi, seeds, shift, window)
    assert np.allclose(out["per_seed"], expected, rtol=1e-10, atol=0)


def _offset_family(ts) -> dict:
    """The engine's family (every D the same curve, identical streams) with seed s's D x64 losses times e^ts[s]."""
    cur = _synthetic(float(E.SCHEDULE.eps.get("tokens")), float(E.SCHEDULE.eps.get("batch")), (1,), (1, 4, 16, 64),
                     range(len(ts)))
    for s, t in enumerate(ts):
        cur[1, 64, s] = dict(cur[1, 64, s], loss=cur[1, 64, s]["loss"] * math.exp(t))
    return cur


def _c2a_margin(ts, sign: float) -> float:
    """mean + sign K se over seeds of the C2a contrast of `_offset_family` (null 0), from `collapse` directly."""
    shift = E._shift(E.PAPER_SHIFT * math.log2(64 / 4), GRID)
    window = len(GRID) - shift
    cur = _offset_family(ts)
    c = [E.collapse(cur[1, 4, s]["loss"][0], cur[1, 64, s]["loss"][0], 0, window)
         - E.collapse(cur[1, 4, s]["loss"][0], cur[1, 64, s]["loss"][0], shift, window) / 10 for s in range(len(ts))]
    return float(np.mean(c) + sign * E.K * np.std(c, ddof=1) / math.sqrt(len(c)))


def test_c2a_flips_at_k_se_of_the_per_seed_contrast():
    """Seed spread sigma in the D x64 offsets t0 + sigma (-1, 0, 1), bisected on the fixture's mean +- K se: C2a is
    PASS just inside mean + K se < 0 and INVALID just outside; FAIL just inside mean - K se >= 0, INVALID outside."""
    z = np.array([-1.0, 0.0, 1.0])
    for t0, sign, inside in ((0.0, 1.0, "PASS"), (5.0, -1.0, "FAIL")):
        a, b = 1e-3, 50.0
        side = math.copysign(1.0, _c2a_margin(t0 + a * z, sign))
        assert side == -sign and math.copysign(1.0, _c2a_margin(t0 + b * z, sign)) == sign
        while b - a > 1e-6 * b:
            m = (a + b) / 2
            a, b = (m, b) if math.copysign(1.0, _c2a_margin(t0 + m * z, sign)) == side else (a, m)
        for sigma, status in ((a, inside), (b, "INVALID")):
            cur = _offset_family(t0 + sigma * z)
            short, long = (E.weak_verdicts(cur, (1,), d, (0, 1, 2), GRID) for d in ((1, 4, 16), (4, 16, 64)))
            assert E.finite_gates(short, long, (1,))["C2a B1"]["status"] == status, (t0, sigma)


def test_c1_is_invalid_when_an_optimum_sits_on_the_grid_edge():
    """The same exact engine slopes pass C1 with interior optima and are INVALID with edge optima."""
    batches, seeds = (1,), (0, 1, 2)
    k, b = float(E.SCHEDULE.eps.get("tokens")), float(E.SCHEDULE.eps.get("batch"))
    for offset, status in ((0.0, "PASS"), (GRID[-1] - 0.1, "INVALID")):
        cur = _synthetic(k, b, batches, (1, 4, 16, 64), seeds, jitter=0.01, offset=offset)
        short, long = (E.weak_verdicts(cur, batches, d, seeds, GRID) for d in ((1, 4, 16), (4, 16, 64)))
        assert E.finite_gates(short, long, batches)["C1 B1"]["status"] == status


def test_batch_slope_is_per_seed_with_the_stream_split_null():
    """One contrast per seed (mean over D); the null is the stream split of that same contrast."""
    seeds, durations = (0, 1, 2, 3), (1, 4, 16)
    rng = np.random.default_rng(0)
    split = rng.normal(size=len(seeds))
    root_v = {}
    for i, s in enumerate(seeds):
        for d in durations:
            root_v["engine", 1, d, s] = np.zeros(2)
            root_v["engine", 4, d, s] = 2 * (-0.5 + 0.01 * i + np.array([split[i], -split[i]]))
    m, emp, null = E.batch_slope(root_v, seeds, durations)
    per_seed = -0.5 + 0.01 * np.arange(len(seeds))
    assert math.isclose(m, per_seed.mean(), rel_tol=1e-12)
    assert math.isclose(emp, np.std(per_seed, ddof=1) / 2, rel_tol=1e-12)
    assert math.isclose(null, np.std(2 * split, ddof=1) / 2 / 2, rel_tol=1e-12)


def _bowls(k: float, grids: dict, seeds, eps0: float = 0.3) -> dict:
    """Two identical streams of log-quadratic surfaces (with a cross term) whose optimum sits at log2 lr -0.3 and
    log2 eps eps0 + (k + 0.01 seed) log2 rd."""
    out = {}
    for rd, (lr, eps) in grids.items():
        for s in seeds:
            u = (lr[:, None] + 0.3) / (lr[1] - lr[0])
            v = eps[None, :] - eps0 - (k + 0.01 * s) * math.log2(rd)
            loss = np.exp(u ** 2 + v ** 2 + 0.3 * u * v + 1)
            out[1, rd, s] = {"loss": np.stack([loss] * 2), "log2_rho": np.zeros((2, *loss.shape))}
    return out


def test_joint_fit_assigns_the_rules_recovers_the_planted_shift_and_is_invalid_on_an_edge():
    """Through `joint_table` and `joint_verdicts`: an eps* moving at the engine's (paper's) tokens exponent is assigned
    to it; the planted surfaces (shifted by PAPER_SHIFT log2 D on the shifted grid) add exactly PAPER_SHIFT; an optimum
    beyond the grid is INVALID."""
    seeds, x = (0, 1, 2), np.log2(E.DURATIONS_R4)
    engine, paper = float(E.SCHEDULE.eps.get("tokens")), float(E.PAPER["eps"].get("tokens"))
    slopes = {}
    for k, winner in ((engine, "engine"), (paper, "paper")):
        verdicts = {}
        table, bad = E.joint_table(_bowls(k, E.J_GRIDS, seeds), 1, E.DURATIONS_R4, seeds, E.J_GRIDS)
        stats = E.joint_verdicts(table, bad, seeds, "synthetic", verdicts)
        assert bad == [] and stats["label"] == winner
        assert math.isclose(stats["eps"]["slope"], engine + k + 0.01, abs_tol=1e-9)
        assert math.isclose(stats["lr"]["slope"], float(E.SCHEDULE.lr.get("tokens")), abs_tol=1e-9)
        assert verdicts["J1 synthetic"]["status"] == ("PASS" if winner == "engine" else "FAIL")
        slopes[k] = [np.polyfit(x, table[s][1, 0], 1)[0] for s in seeds]
    shifted = {rd: (lr, eps + E.PAPER_SHIFT * math.log2(rd)) for rd, (lr, eps) in E.J_GRIDS.items()}
    planted, bad = E.joint_table(_bowls(engine + E.PAPER_SHIFT, shifted, seeds), 1, E.DURATIONS_R4, seeds, shifted)
    added = [np.polyfit(x, planted[s][1, 0], 1)[0] - a for s, a in zip(seeds, slopes[engine])]
    assert bad == [] and E.exact(added, E.PAPER_SHIFT)
    verdicts = {}
    edge = _bowls(engine, E.J_GRIDS, seeds, eps0=E.J_GRIDS[1][1][-1] + 0.6)
    E.joint_verdicts(*E.joint_table(edge, 1, E.DURATIONS_R4, seeds, E.J_GRIDS), seeds, "edge", verdicts)
    assert verdicts["J1 edge"]["status"] == "INVALID"


def test_mlp_task_on_the_shipped_path():
    """The MLP preset: one rendered group per graph parameter (several), the same teacher at every cell (a fixed
    problem), and Adam's gauge (loss and eps x2) leaves the run bitwise unchanged while every group's sqrt(v_hat) moves
    by exactly one octave (the N3 mechanism)."""
    spec = E.TASKS["mlp_noisy"]
    model, ratios = E._model(1, 1, 0, "mlp_noisy")
    groups = E._groups(model, ratios, 1e-2, 1e-3, "engine")
    assert len(groups) > 1
    assert sorted(g["name"].rsplit("__", 1)[0] for g in groups) == sorted(model.graph.params)
    assert torch.equal(spec.teacher(model, 0)["y"], spec.teacher(E._model(4, 16, 0, "mlp_noisy")[0], 0)["y"])
    job = dict(rb=1, rd=1, seed=0, lr=1e-2, eps=1e-3, task="mlp_noisy", fixed=True, trajectory=True)
    a, b = E.run(**job), E.run(**job, loss_scale=2.0, eps_scale=2.0)
    assert float((a["path"] - b["path"]).abs().max()) == 0.0
    assert len(a["group_log2_root_v"]) == len(groups) and math.isfinite(a["loss"])
    assert all(abs(y - x - 1) < 1e-12 for x, y in zip(a["group_log2_root_v"], b["group_log2_root_v"]))


def test_paper_flow_constants_are_duration_free():
    """The paper rule's rendered steps x lr / eps and steps x (1 - beta1), (ODE*)'s time and momentum rate, are the
    same at D x1 and x64."""
    one, many = (E._flow_constants(*E._model(1, rd, 0)) for rd in (1, 64))
    assert all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(one, many))
