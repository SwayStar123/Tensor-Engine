"""Adam eps along batch B and duration D on the shipped path: what the engine's eps ~ sqrt(v) (B^-1/2 D^0,
`sde.schedule`) rests on, and the premise behind Complete(d)P's eps ~ sqrt(D / B) (`tests.references`).

Both rules share lr, betas and steps and both make eps track sqrt(v); they differ in the premise of how sqrt(v) moves
along D. Two parts (protocol: experiments/eps_duration_preregistration.md):
- weak: the engine's run family `WEAK` (mean gradient ~ D^-1/2 at fixed one-sample noise) realised per cell. Theory
  says the trajectory law is invariant along D under the engine's eps (Malladi's batch rule under Adam's scale gauge).
  This verifies that invariance at finite size and that eps* tracks sqrt(v_hat); it does not decide between the rules,
  because the loss times sqrt(D) is the family on which the paper's eps is the invariant one (the planted control).
- fixed: one loss at every D, the family-independent test of the premise: the D-slope of sqrt(v_hat) on the executed
  optimizer state (the paper's factor is exact only if it equals its eps exponent), and descriptive outcomes.
Task: linear teacher-student regression; the teacher reads the large-scale inputs only, so eps shapes the
preconditioner and eps ~ sqrt(v) at the base optimum. Loss: exact population excess loss / c^2, averaged over run
fractions 0.8 .. 1 (a law-invariant functional).

    python -m experiments.eps_duration [--stage controls|design|finite|fixed|all] [--quick] [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, EngineOptimizer, Graph, TrainingScale, derive_for, parameterize
from tensor_engine.calculus import Elementwise
from tensor_engine.sde import schedule
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from experiments.reporting import quadratic_optimum, slope
from tests import references as ref

WEAK = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
SCHEDULE = schedule(Elementwise(), WEAK)
PAPER = ref.COMPLETE_D_P_SCHEDULE
PAPER_EPS = PAPER["eps"] - SCHEDULE.eps        # the paper's eps over the engine's (exponents subtract)
# Task constants, chosen on DESIGN_SEEDS: without the distractors the joint (lr, eps) optimum is eps -> 0; the 64
# output rows are near-independent replicates; the tail mean beat the final iterate on effect / null (9.2 vs 6.0).
RELEVANT = (8, 0.0, 2.0)        # inputs the teacher reads: count, log2 scale range
DISTRACTORS = (24, -3.0, -1.0)  # inputs it ignores
DIMS = {"in": RELEVANT[0] + DISTRACTORS[0], "out": 64}
SIGMA = 4.0                     # label noise at the base cell
TEACHER = 0.125                 # std of the teacher's displacement from the init on the relevant inputs
TEACHER_SEED = 50_000           # offset: the teacher's draw is independent of the init's
BASE_BATCH, BASE_STEPS = 8, 512
BETAS = (0.9, 0.99)
TAIL = (0.8, 0.85, 0.9, 0.95, 1.0)   # run fractions the loss and sqrt(v_hat) are averaged over
LR0, EPS0 = 0.005 * 2 ** -0.5, 2 ** 0.5   # base (lr, eps) optimum on DESIGN_SEEDS (rho = eps / sqrt(v_hat) ~ 1)
DESIGN_SEEDS = (100, 101, 102, 103, 104, 105)
SEEDS = (300, 301, 302, 303, 304)    # round 3 (rounds 1, 2 used 0..4, 200..204)
STREAMS = (10_000, 11_000)           # two independent data streams per run: their split is the null
EPS_GRID = np.arange(-2.0, 3.01, 0.5)      # log2 (base eps / EPS0)
LR_GRID = np.arange(-3.0, 1.01, 0.5)       # log2 (base lr / LR0), per-cell tuning on the fixed problem
K = 3                                      # decision multiple of SE; 5 seeds = 4 dof
OUT = Path("results/eps_duration")
REGISTERED = {
    "G1": "loss x4 with eps x4: bitwise trajectory; loss x4 alone moves eps* by log2 4; planted PAPER_EPS adds its "
          "tokens exponent to the eps* D-slope (all exact)",
    "F1": "fixed problem, each rule, B x1 and x4: D-slope of log2 sqrt(v_hat) <= K SE above 0 and the paper's eps "
          "tokens exponent >= K SE away (its factor is exact only at that slope)",
    "F2": "fixed problem: B-slope of log2 sqrt(v_hat) within K SE of the engine's eps batch exponent (the observable "
          "resolves a known slope)",
    "F3": "fixed problem, descriptive: paper - engine log loss at the pinned lr and with lr retuned per rule and cell "
          "(interior optima required); retuned-lr shift against the homogeneous-group lr-cut factor",
    "C1": "weak family, finite size, per B: the eps* D-slope (vs the engine's eps tokens exponent) and the engine loss "
          "residual over D x{4,16,64} against D x{1,4,16} on the same seeds; weak error ~ eta^2 ~ 1/K predicts a factor "
          "~4. Pass: a departure resolved at K SE must at least halve, and each is within K SE at D x{4,16,64}",
    "C2": "weak family, D x{4,16,64}: engine-shift collapse excess below 1/10 of the paper-shift excess (mean + K SE)",
    "C3": "weak family: rho = eps / sqrt(v_hat) D-slope within K null SE of 0 under the engine's eps",
}
AMENDED = {  # after review, 2026-11-23 (preregistration, "Amendment")
    "G1, C1": "every eps* used (stream means and the split null's per-stream fits) bracketed, else the gate is INVALID",
    "F2": "one B-slope per seed (mean over D), stream-split null through the same statistic, SE = max(seed, null); "
          "also >= K SE from 0",
    "C1, C3": "also >= K SE from the paper premise's slope (eps*: engine + PAPER_EPS tokens exponent; rho: minus it)",
}


@lru_cache(maxsize=None)
def _engine():
    g = Graph()
    g.loss(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("out"), "W"))
    d = derive_for(g, ADAM)
    return g, d, parameterize(d, ADAM, training=WEAK)


def _scales() -> torch.Tensor:
    return 2.0 ** torch.cat([torch.linspace(lo, hi, n, dtype=torch.float64) for n, lo, hi in (RELEVANT, DISTRACTORS)])


def _family(ratios: dict, fixed: bool) -> tuple[float, float]:
    """(input scale c, label noise): WEAK at these ratios (c^2 = mean_gradient / displacement, c * noise ~
    token_noise), or the base problem at every D if ``fixed``."""
    if fixed:
        return 1.0, SIGMA
    c = (WEAK.mean_gradient.value(ratios) / WEAK.displacement.value(ratios)) ** 0.5
    return c, SIGMA * WEAK.token_noise.value(ratios) / c


def _model(rb: int, rd: int, seed: int):
    torch.manual_seed(seed)
    g, d, rules = _engine()
    ratios = {"batch": rb, "tokens": rd, "width": 1}
    return GraphModel(g, d, rules, Shape(DIMS, ratios, {})).to(torch.float64), ratios


def _groups(model, ratios: dict, lr: float, eps: float, rule: str, eps_scale: float = 1.0) -> list[dict]:
    """The engine's rendered groups; the paper rule multiplies every eps by PAPER_EPS."""
    groups = param_groups(model, lr, eps, optimizer=ADAM, base_betas=BETAS)
    for group in groups:
        group["eps"] *= eps_scale * (PAPER_EPS.value(ratios) if rule == "paper" else 1.0)
    return groups


def run(rb: int, rd: int, seed: int, lr: float = LR0, eps: float = EPS0, rule: str = "engine", loss_scale: float = 1.0,
        eps_scale: float = 1.0, stream: int = STREAMS[0], fixed: bool = False, trajectory: bool = False) -> dict:
    """One run at batch B_0 rb, duration D_0 rd from base ``lr`` / ``eps``."""
    torch.set_num_threads(1)
    model, ratios = _model(rb, rd, seed)
    (w,) = model.parameters()
    teacher = w.detach().clone()
    gen = torch.Generator().manual_seed(TEACHER_SEED + seed)
    teacher[:, :RELEVANT[0]] += TEACHER * torch.randn(DIMS["out"], RELEVANT[0], generator=gen, dtype=torch.float64)
    groups = _groups(model, ratios, lr, eps, rule, eps_scale)
    opt = EngineOptimizer(groups)
    c, noise = _family(ratios, fixed)
    s = _scales()
    steps = BASE_STEPS * rd // rb
    marks = {round(steps * f) for f in TAIL}
    data = torch.Generator().manual_seed(stream + seed)
    loss, root_v, path = [], [], []
    for k in range(1, steps + 1):
        x = c * s * torch.randn(BASE_BATCH * rb, DIMS["in"], generator=data, dtype=torch.float64)
        t = x @ teacher.T + noise * torch.randn(len(x), DIMS["out"], generator=data, dtype=torch.float64)
        (y,), _ = model(None, inputs={"x": x})
        opt.zero_grad()
        (loss_scale * ((y - t) ** 2).sum(-1).mean()).backward()
        opt.step()
        if k in marks:
            state = opt.state[w]
            loss.append(float(((w.detach() - teacher) ** 2 * s ** 2).sum()))
            root_v.append(float(torch.log2((state["v"] / (1 - state["v_beta_product"])).sqrt()).median()))
        if trajectory:
            path.append(w.detach().clone())
    out = {"loss": float(np.mean(loss)), "log2_root_v": float(np.mean(root_v)),
           "log2_rho": float(np.log2(groups[0]["eps"])) - float(np.mean(root_v))}
    if trajectory:
        out["path"] = torch.stack(path)
    return out


def _call(job: dict) -> dict:
    return run(**job)


def _map(jobs: list[dict], workers: int) -> list[dict]:
    if workers == 1:
        return [run(**job) for job in jobs]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(_call, jobs, chunksize=2))


def streamed(jobs: list[dict], workers: int, streams=STREAMS) -> list[dict]:
    """Each job on every stream: {statistic: array over streams}."""
    runs = _map([dict(job, stream=o) for job in jobs for o in streams], workers)
    n = len(streams)
    return [{key: np.array([r[key] for r in runs[k * n:(k + 1) * n]]) for key in ("loss", "log2_root_v", "log2_rho")}
            for k in range(len(jobs))]


def curves(cells, seeds, workers, grid=EPS_GRID, streams=STREAMS, **job) -> dict:
    """{(rb, rd, seed): {statistic: array (streams, grid)}} over the eps grid."""
    keys = [(rb, rd, s) for rb, rd in cells for s in seeds]
    runs = streamed([dict(rb=rb, rd=rd, seed=s, eps=EPS0 * 2.0 ** e, **job) for rb, rd, s in keys for e in grid],
                    workers, streams)
    n = len(grid)
    return {key: {stat: np.stack([r[stat] for r in runs[k * n:(k + 1) * n]], 1) for stat in runs[0]}
            for k, key in enumerate(keys)}


def eps_star(losses: np.ndarray, grid=EPS_GRID) -> tuple[float, bool]:
    """log2 (eps* / EPS0) from a loss curve (stream mean if 2-d), and whether the optimum is bracketed."""
    curve = losses.mean(0) if losses.ndim == 2 else losses
    o = quadratic_optimum(grid, np.log(curve))
    return (o.grid if o.fit is None else o.fit), not o.flag


def unbracketed(*curve_sets, grid=EPS_GRID) -> list[str]:
    """Keys (and stream, for a per-stream fit) whose eps* is not bracketed: stream means, then each stream."""
    bad = []
    for cur in curve_sets:
        for key, c in cur.items():
            fits = [("mean", c["loss"])] + (list(enumerate(c["loss"])) if len(c["loss"]) > 1 else [])
            bad += [f"{key} {which}" for which, losses in fits if not eps_star(losses, grid)[1]]
    return bad


def shifts(ref: dict, moved: dict, grid=EPS_GRID) -> list[float | None]:
    """Per key, eps*(moved) - eps*(ref); None unless both optima are bracketed."""
    out = []
    for key in ref:
        (a, ok_a), (b, ok_b) = eps_star(ref[key]["loss"], grid), eps_star(moved[key]["loss"], grid)
        out.append(b - a if ok_a and ok_b else None)
    return out


def exact(values, target: float) -> bool:
    return all(v is not None and abs(v - target) < 1e-9 for v in values)


def _se(values) -> float:
    return float(np.std(values, ddof=1) / np.sqrt(len(values)))


def _z(value: float, se: float) -> float:
    return value / se if se > 0 else math.copysign(math.inf, value)


def _split_sd(per_stream: list[np.ndarray]) -> float:
    """sd of a two-stream mean from the stream split: sd(a - b) / 2, over seeds."""
    return float(np.std([a - b for a, b in per_stream], ddof=1) / 2)


def _shift(octaves: float, grid) -> int:
    return int(round(octaves / (grid[1] - grid[0])))


def collapse(base: np.ndarray, target: np.ndarray, shift: int, window: int) -> float:
    """Mean squared log-loss difference between base(c) and target(c + shift) over ``window`` grid points."""
    return float(np.mean((np.log(target[shift:shift + window]) - np.log(base[:window])) ** 2))


def weak_verdicts(cur: dict, batches, durations, seeds, grid=EPS_GRID) -> dict:
    """eps* D-slopes per B (engine predicts SCHEDULE's eps tokens exponent, the planted family PAPER's), the engine
    loss residual, and the collapse under each rule's shift, with stream-split nulls."""
    lo, hi = durations[0], durations[-1]
    star = {k: eps_star(c["loss"], grid)[0] for k, c in cur.items()}
    split = {k: [eps_star(c["loss"][i], grid)[0] for i in range(2)] for k, c in cur.items()}
    out = {"per_B": {}}
    i0 = int(np.argmin(np.abs(grid)))
    paper_shift = _shift(float(PAPER_EPS.get("tokens")) * math.log2(hi / lo), grid)
    window = len(grid) - paper_shift
    for rb in batches:
        slopes = [slope(durations, [2.0 ** star[rb, rd, s] for rd in durations]) for s in seeds]
        x = np.log2(durations)
        null_slope = math.sqrt(sum(_split_sd([split[rb, d, s] for s in seeds]) ** 2 for d in (lo, hi))
                               / ((x - x.mean()) ** 2).sum() / len(seeds))
        resid = [math.log(cur[rb, hi, s]["loss"][:, i0].mean() / cur[rb, lo, s]["loss"][:, i0].mean()) for s in seeds]
        null_resid = math.sqrt(sum(_split_sd([np.log(cur[rb, d, s]["loss"][:, i0]) for s in seeds]) ** 2
                                   for d in (lo, hi)) / len(seeds))
        null_level = np.mean([collapse(cur[rb, d, s]["loss"][0], cur[rb, d, s]["loss"][1], 0, window) / 2
                              for d in (lo, hi) for s in seeds])
        excess = {name: [collapse(cur[rb, lo, s]["loss"].mean(0), cur[rb, hi, s]["loss"].mean(0), shift, window)
                         - null_level for s in seeds] for name, shift in (("engine", 0), ("paper", paper_shift))}
        rho = [slope(durations, [2.0 ** cur[rb, rd, s]["log2_rho"][:, i0].mean() for rd in durations]) for s in seeds]
        null_rho = math.sqrt(sum(_split_sd([cur[rb, d, s]["log2_rho"][:, i0] for s in seeds]) ** 2 for d in (lo, hi))
                             / ((x - x.mean()) ** 2).sum() / len(seeds))
        out["per_B"][rb] = {"slope": float(np.mean(slopes)), "slope_se": max(_se(slopes), null_slope),
                            "slopes": slopes, "resid": float(np.mean(resid)), "resid_se": max(_se(resid), null_resid),
                            "excess": {n: (float(np.mean(v)), _se(v)) for n, v in excess.items()},
                            "rho_slope": float(np.mean(rho)), "rho_se": max(_se(rho), null_rho),
                            "unbracketed": unbracketed({(rb, d, s): cur[rb, d, s] for d in durations for s in seeds},
                                                       grid=grid)}
    return out


def _gate(name: str, ok: bool, text: str, verdicts: dict, bad: list[str] = ()) -> None:
    """Record a gate; one resting on an unbracketed eps* is INVALID (never a pass)."""
    status = "INVALID" if bad else "PASS" if ok else "FAIL"
    verdicts[name] = {"pass": bool(ok) and not bad, "status": status, "detail": text, "unbracketed": list(bad)}
    print(f"  {name} {status}: {text}" + (f"; unbracketed eps*: {bad}" if bad else ""))


def stage_controls(workers: int, seeds=SEEDS[:3]) -> dict:
    """G1: Adam's exact scale gauge, and the planted paper factor."""
    a = run(1, 1, seeds[0], trajectory=True)
    b = run(1, 1, seeds[0], loss_scale=4.0, eps_scale=4.0, trajectory=True)
    one = STREAMS[:1]
    base = curves([(1, 1)], seeds, workers, streams=one)
    scaled = curves([(1, 1)], seeds, workers, streams=one, loss_scale=4.0)
    plain = curves([(1, 4)], seeds, workers, streams=one)
    planted = curves([(1, 4)], seeds, workers, streams=one, loss_scale=PAPER_EPS.value({"tokens": 4}))
    planted_shift = shifts(plain, planted)
    out = {"trajectory_max_abs_diff": float((a["path"] - b["path"]).abs().max()),
           "loss_x4_shift": shifts(base, scaled),
           "planted_slope_added": [None if x is None else x / math.log2(4) for x in planted_shift]}
    ok = (out["trajectory_max_abs_diff"] == 0.0 and exact(out["loss_x4_shift"], math.log2(4))
          and exact(out["planted_slope_added"], float(PAPER_EPS.get("tokens"))))
    _gate("G1", ok, str(out), out, unbracketed(base, scaled, plain, planted))
    return out


def stage_design(workers: int, seeds=DESIGN_SEEDS) -> dict:
    """The base cell's (lr, eps) grid on design seeds (chose LR0, EPS0)."""
    lrs, epss = np.arange(-1.0, 1.01, 0.5), np.arange(-2.0, 4.01, 1.0)
    runs = streamed([dict(rb=1, rd=1, seed=s, lr=LR0 * 2.0 ** a, eps=EPS0 * 2.0 ** e)
                     for a in lrs for e in epss for s in seeds], workers)
    mean = np.log([r["loss"].mean() for r in runs]).reshape(len(lrs), len(epss), len(seeds)).mean(-1)
    print("design grid (1, 1): mean log loss; rows log2 lr/LR0 " + str(lrs.tolist()) + ", columns log2 eps/EPS0 "
          + str(epss.tolist()))
    print(np.round(mean, 4))
    return {"lrs": lrs.tolist(), "epss": epss.tolist(), "mean_log_loss": mean.tolist()}


def stage_finite(workers: int, batches=(1, 4), seeds=SEEDS) -> dict:
    """C1-C3: the weak family over D x{1,4,16} and D x{4,16,64} on the same seeds."""
    cur = curves([(rb, rd) for rb in batches for rd in (1, 4, 16, 64)], seeds, workers)
    short = weak_verdicts(cur, batches, (1, 4, 16), seeds)
    long = weak_verdicts(cur, batches, (4, 16, 64), seeds)
    verdicts = finite_gates(short, long, batches)
    every = [x for v in (short, long) for b in batches for x in v["per_B"][b]["slopes"]]
    print(f"  range of all per-(B, seed) eps* slopes: [{min(every):+.4f}, {max(every):+.4f}]")
    return {"short": short, "long": long, "verdicts": verdicts}


def finite_gates(short: dict, long: dict, batches) -> dict:
    """C1-C3 from `weak_verdicts` over the short and long duration ranges. The alternative is the paper's premise
    (sqrt(v) ~ D^PAPER_EPS): eps* slope engine + its tokens exponent, rho slope minus it under the engine's eps."""
    engine = float(SCHEDULE.eps.get("tokens"))
    shift = float(PAPER_EPS.get("tokens"))
    paper = engine + shift
    verdicts = {}
    for rb in batches:
        s, l = short["per_B"][rb], long["per_B"][rb]
        ok = abs(l["slope"] - paper) >= K * l["slope_se"]
        for key, target in (("slope", engine), ("resid", 0.0)):
            before, after = s[key] - target, l[key] - target
            if abs(before) >= K * s[f"{key}_se"]:       # a resolved departure must at least halve
                ok &= abs(after) <= abs(before) / 2
            ok &= abs(after) < K * l[f"{key}_se"]
        _gate(f"C1 B{rb}", ok,
              f"slope {s['slope']:+.4f} (SE {s['slope_se']:.4f}) -> {l['slope']:+.4f} (SE {l['slope_se']:.4f}: "
              f"{_z(l['slope'] - engine, l['slope_se']):+.1f} SE from engine, "
              f"{_z(l['slope'] - paper, l['slope_se']):+.1f} from paper); residual {s['resid']:+.4f} "
              f"(SE {s['resid_se']:.4f}) -> {l['resid']:+.4f} (SE {l['resid_se']:.4f}); per-seed slopes "
              f"{np.round(s['slopes'], 3).tolist()} -> {np.round(l['slopes'], 3).tolist()}", verdicts,
              s["unbracketed"] + l["unbracketed"])
        (me, se_e), (mp, _) = l["excess"]["engine"], l["excess"]["paper"]
        _gate(f"C2 B{rb}", me + K * se_e < mp / 10, f"engine excess {me:+.5f} +- {se_e:.5f}, paper {mp:+.5f}", verdicts)
        _gate(f"C3 B{rb}", abs(l["rho_slope"]) < K * l["rho_se"] <= abs(l["rho_slope"] + shift),
              f"rho D-slope {l['rho_slope']:+.4f} +- {l['rho_se']:.4f}", verdicts)
    return verdicts


def batch_slope(root_v: dict, seeds, durations=(1, 4, 16)) -> tuple[float, float, float]:
    """Engine rule, B x1 -> x4: mean B-slope of log2 sqrt(v_hat), its seed se (one value per seed, the mean over D)
    and the stream-split null se of the same statistic."""
    per_stream = [np.mean([root_v["engine", 4, d, s] - root_v["engine", 1, d, s] for d in durations], 0) / math.log2(4)
                  for s in seeds]
    per_seed = [p.mean() for p in per_stream]
    return float(np.mean(per_seed)), _se(per_seed), _split_sd(per_stream) / math.sqrt(len(seeds))


def _tuned_lr(rd: int, rule: str, workers: int) -> tuple[float, bool]:
    """Fixed problem: the lr (log2 over LR0) minimising mean log loss on design seeds, and whether it is interior."""
    runs = streamed([dict(rb=1, rd=rd, seed=s, lr=LR0 * 2.0 ** a, rule=rule, fixed=True)
                     for a in LR_GRID for s in DESIGN_SEEDS], workers, STREAMS[:1])
    mean = np.log([r["loss"].mean() for r in runs]).reshape(len(LR_GRID), -1).mean(-1)
    i = int(np.argmin(mean))
    return float(LR_GRID[i]), 0 < i < len(LR_GRID) - 1


def stage_fixed(workers: int, seeds=SEEDS) -> dict:
    """F1-F3 on the fixed problem."""
    verdicts, cells = {}, [(rb, rd) for rb in (1, 4) for rd in (1, 4, 16)]
    jobs = [dict(rb=rb, rd=rd, seed=s, rule=rule, fixed=True)
            for rule in ("engine", "paper") for rb, rd in cells for s in seeds]
    runs = {(j["rule"], j["rb"], j["rd"], j["seed"]): r for j, r in zip(jobs, streamed(jobs, workers))}
    root_v = {key: r["log2_root_v"] for key, r in runs.items()}
    paper_exp = float(PAPER["eps"].get("tokens"))
    x = np.log2((1, 4, 16))
    for rule in ("engine", "paper"):
        for rb in (1, 4):
            slopes = [np.polyfit(x, [root_v[rule, rb, rd, s].mean() for rd in (1, 4, 16)], 1)[0] for s in seeds]
            null = math.sqrt(sum(_split_sd([root_v[rule, rb, d, s] for s in seeds]) ** 2 for d in (1, 16))
                             / ((x - x.mean()) ** 2).sum() / len(seeds))
            m, se = float(np.mean(slopes)), max(_se(slopes), null)
            _gate(f"F1 {rule} B{rb}", m <= K * se and paper_exp - m >= K * se,
                  f"sqrt(v_hat) D-slope {m:+.4f}, SE {se:.4f} (emp {_se(slopes):.4f}, null {null:.4f}): "
                  f"{_z(m, se):+.1f} SE from 0, {_z(m - paper_exp, se):+.1f} SE from {paper_exp}", verdicts)
    engine_b = float(SCHEDULE.eps.get("batch"))
    m, emp, null = batch_slope(root_v, seeds)
    se = max(emp, null)
    _gate("F2", abs(m - engine_b) < K * se <= abs(m),
          f"sqrt(v_hat) B-slope {m:+.4f}, SE {se:.4f} (emp {emp:.4f}, null {null:.4f}; predicted {engine_b}): "
          f"{_z(m - engine_b, se):+.1f} SE from it, {_z(m, se):+.1f} SE from 0", verdicts)
    outcome, rho_b = {}, float(np.mean([runs["engine", 1, 1, s]["log2_rho"].mean() for s in seeds]))
    for rd in (1, 4, 16):
        tuned = {rule: _tuned_lr(rd, rule, workers) for rule in ("engine", "paper")}
        jobs = [dict(rb=1, rd=rd, seed=s, rule=rule, lr=LR0 * 2.0 ** a, fixed=True)
                for rule in ("engine", "paper") for a in (0.0, tuned[rule][0]) for s in seeds]
        loss = np.log([r["loss"].mean() for r in streamed(jobs, workers)]).reshape(2, 2, len(seeds))
        lr_cut = math.log2((1 + 2 ** rho_b * PAPER_EPS.value({"tokens": rd})) / (1 + 2 ** rho_b))
        outcome[rd] = {"tuned_log2_lr": tuned, "pinned": (float(np.mean(loss[1, 0] - loss[0, 0])),
                                                           _se(loss[1, 0] - loss[0, 0])),
                       "retuned": (float(np.mean(loss[1, 1] - loss[0, 1])), _se(loss[1, 1] - loss[0, 1])),
                       "lr_shift": tuned["paper"][0] - tuned["engine"][0], "homogeneous_lr_cut": lr_cut}
        print(f"  F3 D x{rd}: {outcome[rd]}")
    verdicts["F3"] = {"pass": all(v for o in outcome.values() for _, v in o["tuned_log2_lr"].values()),
                      "detail": "all retuned optima interior", "outcome": outcome, "log2_rho_base": rho_b}
    print(f"  F3 interior optima: {verdicts['F3']['pass']}; median log2 rho at the base cell {rho_b:+.3f}")
    return {"root_v": {f"{k[0]} {k[1]},{k[2]},{k[3]}": v.tolist() for k, v in root_v.items()}, "verdicts": verdicts}


def stage_rho(workers: int, seed=SEEDS[0]) -> dict:
    """Quick check: log2 rho at EPS0 per rule on three cells (one seed, one stream)."""
    cells = [(1, 1), (1, 4), (2, 1)]
    jobs = [dict(rb=rb, rd=rd, seed=seed, rule=rule) for rule in ("engine", "paper") for rb, rd in cells]
    rho = {(j["rule"], j["rb"], j["rd"]): r["log2_rho"] for j, r in zip(jobs, _map(jobs, workers))}
    out = {rule: {"D": (rho[rule, 1, 4] - rho[rule, 1, 1]) / math.log2(4), "B": rho[rule, 2, 1] - rho[rule, 1, 1]}
           for rule in ("engine", "paper")}
    print(f"rho slopes per doubling: {out}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("controls", "design", "finite", "fixed", "all"), default="all")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="exact / near-deterministic checks only (< 60 s)")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.quick:
        result = {"controls": stage_controls(args.workers, seeds=SEEDS[:1]), "rho": stage_rho(args.workers)}
    else:
        stages = ("controls", "fixed", "finite") if args.stage == "all" else (args.stage,)
        result = {s: globals()[f"stage_{s}"](args.workers) for s in stages}
    result["wall_s"] = time.time() - t0
    result["registered"] = REGISTERED
    result["amended"] = AMENDED
    path = OUT / f"{'quick' if args.quick else args.stage}.json"
    path.write_text(json.dumps(result, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"wrote {path} ({result['wall_s']:.0f} s)")


if __name__ == "__main__":
    main()
