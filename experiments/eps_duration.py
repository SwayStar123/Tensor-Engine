"""Which Adam eps rule along batch B and duration D is right: the engine's eps ~ sqrt(v) (B^-1/2 D^0, `sde.schedule`)
or Complete(d)P's eps ~ sqrt(D / B) (`tests.references.COMPLETE_D_P_SCHEDULE`)? Both share lr, betas and steps.

Shipped path: an engine graph x -> W -> loss, `param_groups` + `EngineOptimizer` Adam (lr / betas / eps rendered per
cell); the paper's rule multiplies each group's eps by PAPER_EPS. Task: linear teacher-student regression; the teacher
reads the large-scale inputs only, the small-scale ones are distractors, so eps shapes the preconditioner and the base
optimum has eps ~ sqrt(v). Each (B, D) cell realises the engine's own run family `WEAK` (mean gradient ~ D^-1/2 at
fixed one-sample noise: curvature c^2 = mean_gradient / displacement, label noise ~ token_noise / c), on which Adam's
trajectory law is invariant along D under the engine's eps and invariant in eps / sqrt(m_D) under the paper's
(Malladi's batch rule under Adam's exact scale gauge). Loss: exact population excess loss / c^2, averaged over the
last TAIL run fraction (a law-invariant functional).

    python -m experiments.eps_duration [--stage design|controls|main|transfer|fixed|all] [--quick] [--workers 3]
"""
from __future__ import annotations

import argparse
import json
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
from tests import references as ref

WEAK = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
SCHEDULE = schedule(Elementwise(), WEAK)
PAPER_EPS = ref.COMPLETE_D_P_SCHEDULE["eps"] - SCHEDULE.eps   # the paper's eps over the engine's (exponents subtract)
# Task constants, chosen on DESIGN_SEEDS (experiment notes): an interior eps optimum needs the distractors (without
# them the joint optimum is eps -> 0); out = 64 rows are near-independent replicates that cut the loss noise.
RELEVANT = (8, 0.0, 2.0)        # inputs the teacher reads: count, log2 scale range
DISTRACTORS = (24, -3.0, -1.0)  # inputs it ignores
DIMS = {"in": RELEVANT[0] + DISTRACTORS[0], "out": 64}
SIGMA = 4.0                     # label noise at the base cell
TEACHER = 0.125                 # std of the teacher's displacement from the init on the relevant inputs
BASE_BATCH, BASE_STEPS = 8, 512
BETAS = (0.9, 0.99)
TAIL = 0.2                      # loss = mean over run fractions 0.8, 0.85, ..., 1
LR0, EPS0 = 0.005 * 2 ** -0.5, 2 ** 0.5   # the base cell's (lr, eps) optimum on DESIGN_SEEDS (eps: on the LR0 row)
DESIGN_SEEDS = (100, 101, 102, 103, 104, 105)
SEEDS = (200, 201, 202, 203, 204)     # confirmatory evaluation seeds (round 1 used 0..4)
STREAMS = (10_000, 11_000)            # data-stream offsets; each loss is their mean
RESAMPLE = (20_000, 21_000)           # the null's fresh streams (same teacher and init)
EPS_GRID = np.arange(-2.0, 4.01, 0.5)          # log2 (base eps / EPS0)
LR_GRID = np.arange(-1.0, 1.01, 0.5)           # log2 (base lr / LR0), per-cell tuning
TUNE_EPS_GRID = np.arange(-2.0, 4.01, 1.0)
BATCHES, DURATIONS = (1, 2, 4), (1, 4, 16)
OUT = Path("results/eps_duration")
# Registered criteria (experiment notes §2): statistic, prediction, and the SE multiple that decides.
REGISTERED = {
    "G1": "loss x4 with eps x4 bitwise; eps* moves log2 4 = 2 octaves (|err| < 1e-9); planted PAPER_EPS adds 1/2",
    "G2": "base cell: log L(eps0 x4) - log L(eps0) and log L(eps0 / 4) - log L(eps0) both >= 3 SE",
    "G3": ">= 80% of (cell, seed) eps* interior",
    "P1": "eps* slope per D doubling (pooled over B): engine 0, paper 1/2; decisive if the other is >= 3 SE away",
    "P2": "curve collapse at D x16 (pooled over B): engine shift excess over the null < 3 SE, paper shift >= 3 SE",
    "P3": "loss residual at D x16: engine arm within 3 SE of 0; paper arm >= 3 SE and within 3 SE of its prediction",
    "S1": "eps* slope per B doubling: -1/2 (both rules) within 3 SE",
    "S2": "rho = eps / sqrt(v_hat): engine D- and B-slope within 0.05 of 0; paper D-slope 1/2",
    "S3": "transfer (B x1): paired paper - engine log loss vs the engine- and paper-invariance predictions",
    "S4": "fixed D, B x2 / x4: engine residual within 3 SE of 0; eps-unscaled control claimed if predicted >= 3 SE",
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
    """(input scale c, label noise): WEAK at these ratios, or the base problem at every D if ``fixed``."""
    if fixed:
        return 1.0, SIGMA
    c = (WEAK.mean_gradient.value(ratios) / WEAK.displacement.value(ratios)) ** 0.5
    return c, SIGMA * WEAK.token_noise.value(ratios) / c


def run(rb: int, rd: int, seed: int, lr: float = LR0, eps: float = EPS0, rule: str = "engine", loss_scale: float = 1.0,
        eps_scale: float = 1.0, stream: int = STREAMS[0], fixed: bool = False, trajectory: bool = False) -> dict:
    """One run at batch B_0 rb, duration D_0 rd from base ``lr`` / ``eps``; ``loss_scale`` and ``eps_scale`` serve the
    gauge control."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    g, d, rules = _engine()
    ratios = {"batch": rb, "tokens": rd, "width": 1}
    model = GraphModel(g, d, rules, Shape(DIMS, ratios, {})).to(torch.float64)
    (w,) = model.parameters()
    teacher = w.detach().clone()
    gen = torch.Generator().manual_seed(seed)
    teacher[:, :RELEVANT[0]] += TEACHER * torch.randn(DIMS["out"], RELEVANT[0], generator=gen, dtype=torch.float64)
    groups = param_groups(model, lr, eps, optimizer=ADAM, base_betas=BETAS)
    for group in groups:
        group["eps"] *= eps_scale * (PAPER_EPS.value(ratios) if rule == "paper" else 1.0)
    opt = EngineOptimizer(groups)
    c, noise = _family(ratios, fixed)
    s = _scales()
    steps = BASE_STEPS * rd // rb
    marks = {round(steps * (1 - TAIL * k / 4)) for k in range(5)}
    data = torch.Generator().manual_seed(stream + seed)
    tail, path = [], []
    for k in range(1, steps + 1):
        x = c * s * torch.randn(BASE_BATCH * rb, DIMS["in"], generator=data, dtype=torch.float64)
        t = x @ teacher.T + noise * torch.randn(len(x), DIMS["out"], generator=data, dtype=torch.float64)
        (y,), _ = model(None, inputs={"x": x})
        opt.zero_grad()
        (loss_scale * ((y - t) ** 2).sum(-1).mean()).backward()
        opt.step()
        if k in marks:
            tail.append(float(((w.detach() - teacher) ** 2 * s ** 2).sum()))
        if trajectory:
            path.append(w.detach().clone())
    state = opt.state[w]
    log_rho = torch.log2(groups[0]["eps"] / (state["v"] / (1 - state["v_beta_product"])).sqrt())
    out = {"loss": float(np.mean(tail)), "log2_rho": float(log_rho.median()),
           "eps_actual": groups[0]["eps"]}
    if trajectory:
        out["path"] = torch.stack(path)
    return out


def _call(job: dict) -> dict:
    return run(**job)


def _map(jobs: list[dict], workers: int) -> list[dict]:
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:   # inherits --quick
        return list(pool.map(_call, jobs, chunksize=2))


def replicated(jobs: list[dict], workers: int, streams=None) -> list[dict]:
    """Each job averaged over the data streams (default STREAMS)."""
    streams = STREAMS if streams is None else streams
    runs = _map([dict(job, stream=o) for job in jobs for o in streams], workers)
    return [{key: float(np.mean([r[key] for r in runs[k * len(streams):(k + 1) * len(streams)]]))
             for key in ("loss", "log2_rho", "eps_actual")} for k in range(len(jobs))]


def curves(cells, seeds, workers, streams=None, **job) -> dict:
    """{(rb, rd, seed): (log loss, log2 rho) arrays over EPS_GRID}."""
    keys = [(rb, rd, s) for rb, rd in cells for s in seeds]
    runs = replicated([dict(rb=rb, rd=rd, seed=s, eps=EPS0 * 2.0 ** e, **job) for rb, rd, s in keys for e in EPS_GRID],
                      workers, streams)
    n = len(EPS_GRID)
    return {key: {"log_loss": np.log([r["loss"] for r in runs[k * n:(k + 1) * n]]),
                  "log2_rho": np.array([r["log2_rho"] for r in runs[k * n:(k + 1) * n]])}
            for k, key in enumerate(keys)}


def argmin_log2(log_loss: np.ndarray, xs: np.ndarray = None) -> tuple[float, bool]:
    """Parabola argmin over the 5 grid points around the discrete minimum, and whether it is interior."""
    xs = EPS_GRID if xs is None else xs
    i = int(np.argmin(log_loss))
    lo, hi = max(i - 2, 0), min(i + 3, len(xs))
    a, b, _ = np.polyfit(xs[lo:hi], log_loss[lo:hi], 2)
    if a <= 0:
        return float(xs[i]), False
    return float(np.clip(-b / (2 * a), xs[lo], xs[hi - 1])), 2 <= i <= len(xs) - 3


def log2_eps_star(rb: int, curve: dict) -> float:
    """log2 of the optimal actual eps (the engine renders EPS0 rb^-1/2 here)."""
    return argmin_log2(curve["log_loss"])[0] + float(np.log2(EPS0 * SCHEDULE.eps.value({"batch": rb, "tokens": 1})))


def _offset(octaves: float) -> int:
    """Grid steps for a shift in octaves."""
    return int(round(octaves / (EPS_GRID[1] - EPS_GRID[0])))


def collapse(base: np.ndarray, target: np.ndarray, shift: int) -> float:
    """Mean squared difference of log loss between base(c) and target(c + shift) over the window both rules share."""
    window = len(EPS_GRID) - _offset(2.0)              # c + shift on the grid for every registered shift <= 2 octaves
    return float(np.mean((target[shift:shift + window] - base[:window]) ** 2))


def _ms(values) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


def _gate(name: str, ok: bool, text: str, verdicts: dict) -> None:
    verdicts[name] = {"pass": bool(ok), "detail": text}
    print(f"  {name} {'PASS' if ok else 'FAIL'}: {text}")


def stage_design(workers: int, seeds=DESIGN_SEEDS, cell=(1, 1), streams=STREAMS) -> dict:
    """The (lr, eps) grid at one cell on design seeds: LR0 / EPS0 at the base cell, the tuned baseline elsewhere."""
    jobs = [dict(rb=cell[0], rd=cell[1], seed=s, lr=LR0 * 2.0 ** a, eps=EPS0 * 2.0 ** e)
            for a in LR_GRID for e in TUNE_EPS_GRID for s in seeds]
    losses = np.array([r["loss"] for r in replicated(jobs, workers, streams)])
    mean = np.log(losses).reshape(len(LR_GRID), len(TUNE_EPS_GRID), len(seeds)).mean(-1)
    a, e = np.unravel_index(int(np.argmin(mean)), mean.shape)
    print(f"design (lr, eps) grid at {cell}, seeds {seeds}: mean log loss, rows log2 lr/LR0, columns log2 eps/EPS0")
    print("       " + " ".join(f"{x:+7.1f}" for x in TUNE_EPS_GRID))
    for x, row in zip(LR_GRID, mean):
        print(f"{x:+6.1f} " + " ".join(f"{v:7.4f}" for v in row))
    best = (float(LR_GRID[a]), float(TUNE_EPS_GRID[e]))
    print(f"argmin (log2 lr/LR0, log2 eps/EPS0) = {best}")
    return {"cell": cell, "mean_log_loss": mean.tolist(), "best": best}


def stage_controls(workers: int, seeds=SEEDS[:3]) -> dict:
    """G1: the exact gauge (bitwise trajectory; eps* moves log2 4 octaves) and a planted D^1/2 factor in the loss."""
    a = run(1, 1, seeds[0], trajectory=True)
    b = run(1, 1, seeds[0], loss_scale=4.0, eps_scale=4.0, trajectory=True)
    one = STREAMS[:1]
    base = curves([(1, 1)], seeds, workers, one)
    scaled = curves([(1, 1)], seeds, workers, one, loss_scale=4.0)
    shift = [argmin_log2(scaled[1, 1, s]["log_loss"])[0] - argmin_log2(base[1, 1, s]["log_loss"])[0] for s in seeds]
    plain = curves([(1, 4)], seeds, workers, one)
    planted = curves([(1, 4)], seeds, workers, one, loss_scale=PAPER_EPS.value({"tokens": 4}))
    added = [(argmin_log2(planted[1, 4, s]["log_loss"])[0] - argmin_log2(plain[1, 4, s]["log_loss"])[0]) / 2
             for s in seeds]                                 # per D doubling
    out = {"trajectory_max_abs_diff": float((a["path"] - b["path"]).abs().max()), "loss_x4_shift": shift,
           "planted_slope_added": added}
    print(f"controls: {out}")
    return out


def stage_rho(workers: int, seed=SEEDS[0]) -> dict:
    """S2 on a small grid: median log2 rho at EPS0 under each rule (one seed, one stream)."""
    cells = [(1, 1), (1, 4), (2, 1)]
    jobs = [dict(rb=rb, rd=rd, seed=seed, rule=rule) for rule in ("engine", "paper") for rb, rd in cells]
    runs = _map(jobs, workers)
    rho = {f"{job['rule']} {job['rb']},{job['rd']}": r["log2_rho"] for job, r in zip(jobs, runs)}
    slopes = {rule: {"D": (rho[f"{rule} 1,4"] - rho[f"{rule} 1,1"]) / 2, "B": rho[f"{rule} 2,1"] - rho[f"{rule} 1,1"]}
              for rule in ("engine", "paper")}
    print(f"rho slopes per doubling: {slopes}")
    return {"rho": rho, "slopes": slopes}


def stage_main(workers: int, seeds=SEEDS) -> dict:
    """Curves on every cell, the resampling null at (rb, 1) and (rb, 16) for every rb, and the registered verdicts."""
    cells = [(rb, rd) for rb in BATCHES for rd in DURATIONS]
    ends = [(rb, rd) for rb in BATCHES for rd in (DURATIONS[0], DURATIONS[-1])]
    cur = curves(cells, seeds, workers)
    null = curves(ends, seeds, workers, RESAMPLE)
    return {"curves": {",".join(map(str, k)): {n: v.tolist() for n, v in c.items()} for k, c in cur.items()},
            "null": {",".join(map(str, k)): {n: v.tolist() for n, v in c.items()} for k, c in null.items()},
            "verdicts": verdicts(cur, null, seeds)}


def verdicts(cur: dict, null: dict, seeds) -> dict:
    """REGISTERED G2, G3, P1-P3, S1, S2 (rho on the full grid), S4 from the curves; SE = max(empirical, null)."""
    out = {}
    n, top = len(seeds), DURATIONS[-1]
    i0 = int(np.argmin(np.abs(EPS_GRID)))
    up = [cur[1, 1, s]["log_loss"][i0 + _offset(2)] - cur[1, 1, s]["log_loss"][i0] for s in seeds]
    down = [cur[1, 1, s]["log_loss"][i0 - _offset(2)] - cur[1, 1, s]["log_loss"][i0] for s in seeds]
    (mu, su), (md, sd) = _ms(up), _ms(down)
    _gate("G2", mu >= 3 * su and md >= 3 * sd, f"x4 {mu:+.4f} ({mu / su:.1f} SE), /4 {md:+.4f} ({md / sd:.1f} SE)", out)
    interior = [argmin_log2(c["log_loss"])[1] for c in cur.values()]
    _gate("G3", np.mean(interior) >= 0.8, f"{sum(interior)}/{len(interior)} interior", out)

    star = {k: log2_eps_star(k[0], c) for k, c in cur.items()}
    redraw = {k: log2_eps_star(k[0], c) for k, c in null.items()}
    star_sd = {k: float(np.std([redraw[k + (s,)] - star[k + (s,)] for s in seeds], ddof=1) / np.sqrt(2))
               for k in {k[:2] for k in null}}
    x = np.log2(DURATIONS)
    sxx = float(((x - x.mean()) ** 2).sum())
    per_seed = [np.mean([np.polyfit(x, [star[rb, rd, s] for rd in DURATIONS], 1)[0] for rb in BATCHES]) for s in seeds]
    m, se_emp = _ms(per_seed)
    se_null = np.sqrt(np.mean([star_sd[rb, 1] ** 2 + star_sd[rb, top] ** 2 for rb in BATCHES]) / sxx
                      / len(BATCHES) / n)
    se = max(se_emp, se_null, 1e-12)
    near, far = (0.0, 0.5) if abs(m) <= abs(m - 0.5) else (0.5, 0.0)
    _gate("P1", abs(m - far) >= 3 * se, f"s_D = {m:+.4f} (se_emp {se_emp:.4f}, null {se_null:.4f}); nearer "
          f"{'engine' if near == 0 else 'paper'}; engine {m / se:+.1f} SE, paper {(m - 0.5) / se:+.1f} SE; "
          f"null sd of log2 eps* {({f'{k[0]},{k[1]}': round(v, 3) for k, v in star_sd.items()})}", out)
    out["P1"].update(slope=m, se=se, per_seed=per_seed)

    h = _offset(0.5 * np.log2(top))
    zero = {rb: [collapse(cur[rb, rd, s]["log_loss"], null[rb, rd, s]["log_loss"], 0)
                 for rd in (1, top) for s in seeds] for rb in BATCHES}
    excess = {rule: [np.mean([collapse(cur[rb, 1, s]["log_loss"], cur[rb, top, s]["log_loss"], shift)
                              - np.mean(zero[rb]) for rb in BATCHES]) for s in seeds]
              for rule, shift in (("engine", 0), ("paper", h))}
    zero_se = float(np.std([np.mean([zero[rb][k] for rb in BATCHES]) for k in range(2 * n)], ddof=1) / np.sqrt(n))
    (me, se_e), (mp, se_p) = _ms(excess["engine"]), _ms(excess["paper"])
    se_e, se_p = max(se_e, zero_se), max(se_p, zero_se)
    _gate("P2", me < 3 * se_e and mp >= 3 * se_p, f"engine shift excess {me:+.5f} ({me / se_e:+.1f} SE), paper shift "
          f"{mp:+.5f} ({mp / se_p:+.1f} SE); null level {np.mean([np.mean(z) for z in zero.values()]):.5f}", out)

    loss_sd = {k: float(np.std([null[k + (s,)]["log_loss"][i0] - cur[k + (s,)]["log_loss"][i0] for s in seeds],
                               ddof=1) / np.sqrt(2)) for k in {k[:2] for k in null}}
    resid_se = np.sqrt(np.mean([loss_sd[rb, 1] ** 2 + loss_sd[rb, top] ** 2 for rb in BATCHES]) / len(BATCHES) / n)
    arm = {name: [np.mean([cur[rb, top, s]["log_loss"][i0 + shift] - cur[rb, 1, s]["log_loss"][i0] for rb in BATCHES])
                  for s in seeds] for name, shift in (("engine", 0), ("paper", h))}
    pred = {"paper": [np.mean([cur[rb, 1, s]["log_loss"][i0 + h] - cur[rb, 1, s]["log_loss"][i0] for rb in BATCHES])
                      for s in seeds],
            "engine_if_paper_right": [np.mean([cur[rb, 1, s]["log_loss"][i0 - h] - cur[rb, 1, s]["log_loss"][i0]
                                               for rb in BATCHES]) for s in seeds]}
    (re, see), (rp, sep) = _ms(arm["engine"]), _ms(arm["paper"])
    gap, seg = _ms(np.subtract(arm["paper"], pred["paper"]))
    see, sep, seg = max(see, resid_se), max(sep, resid_se), max(seg, resid_se)
    _gate("P3", abs(re) < 3 * see and rp >= 3 * sep and abs(gap) < 3 * seg,
          f"engine {re:+.4f} ({re / see:+.1f} SE; paper-right prediction {np.mean(pred['engine_if_paper_right']):+.4f})"
          f", paper {rp:+.4f} ({rp / sep:+.1f} SE), predicted {np.mean(pred['paper']):+.4f} (gap {gap / seg:+.1f} SE)"
          f"; null sd of log L {({f'{k[0]},{k[1]}': round(v, 4) for k, v in loss_sd.items()})}", out)

    xb = np.log2(BATCHES)
    sb = [np.mean([np.polyfit(xb, [star[rb, rd, s] for rb in BATCHES], 1)[0] for rd in DURATIONS]) for s in seeds]
    mb, seb = _ms(sb)
    _gate("S1", abs(mb + 0.5) < 3 * max(seb, se_null), f"s_B = {mb:+.4f} +- {seb:.4f}", out)

    rho = {k: c["log2_rho"][i0] for k, c in cur.items()}
    rd_slope = _ms([np.polyfit(x, [rho[rb, rd, s] for rd in DURATIONS], 1)[0] for rb in BATCHES for s in seeds])
    rb_slope = _ms([np.polyfit(xb, [rho[rb, rd, s] for rb in BATCHES], 1)[0] for rd in DURATIONS for s in seeds])
    paper_rho = _ms([(cur[1, top, s]["log2_rho"][i0 + h] - cur[1, 1, s]["log2_rho"][i0]) / np.log2(top)
                     for s in seeds])
    _gate("S2", abs(rd_slope[0]) < 0.05 and abs(rb_slope[0]) < 0.05 and abs(paper_rho[0] - 0.5) < 0.05,
          f"engine D {rd_slope[0]:+.4f} +- {rd_slope[1]:.4f}, B {rb_slope[0]:+.4f} +- {rb_slope[1]:.4f}; "
          f"paper D {paper_rho[0]:+.4f}", out)

    rows = []
    for rd in (1, top):
        for rb in BATCHES[1:]:
            j = _offset(0.5 * np.log2(rb))
            r = _ms([cur[rb, rd, s]["log_loss"][i0] - cur[1, rd, s]["log_loss"][i0] for s in seeds])
            neg = _ms([cur[rb, rd, s]["log_loss"][i0 + j] - cur[1, rd, s]["log_loss"][i0] for s in seeds])
            p = _ms([cur[1, rd, s]["log_loss"][i0 + j] - cur[1, rd, s]["log_loss"][i0] for s in seeds])[0]
            s_null = np.sqrt(loss_sd[rb, rd] ** 2 + loss_sd[1, rd] ** 2) / np.sqrt(n)
            rows.append((rd, rb, r, neg, p, s_null))
    ok = all(abs(r[0]) < 3 * max(r[1], sn) for _, _, r, _, _, sn in rows)
    _gate("S4", ok, "; ".join(f"D{rd} B{rb}: rule {r[0]:+.4f} ({r[0] / max(r[1], sn):+.1f} SE), eps unscaled "
                              f"{neg[0]:+.4f} (pred {p:+.4f}, {p / max(neg[1], sn):.1f} SE: "
                              f"{'powered' if p >= 3 * max(neg[1], sn) else 'unpowered'})"
                              for rd, rb, r, neg, p, sn in rows), out)
    out["cells"] = {f"{rb},{rd}": {"log2_eps_star": _ms([star[rb, rd, s] for s in seeds]),
                                   "log_loss_at_eps0": _ms([cur[rb, rd, s]["log_loss"][i0] for s in seeds])}
                    for rb in BATCHES for rd in DURATIONS}
    for k, v in out["cells"].items():
        print(f"  cell B,D = {k}: log2 eps* {v['log2_eps_star'][0]:+.3f} +- {v['log2_eps_star'][1]:.3f}, "
              f"log L(eps0) {v['log_loss_at_eps0'][0]:+.4f} +- {v['log_loss_at_eps0'][1]:.4f}")
    return out


def stage_transfer(workers: int, seeds=SEEDS) -> dict:
    """S3: base-tuned (LR0, EPS0) transferred to (1, rd) by each rule, against the per-cell (lr, eps) optimum chosen on
    design seeds; the invariance predictions read the base cell's curve (engine: the paper run is the base run at
    eps x sqrt(rd); paper: the engine run is the base run at eps / sqrt(rd))."""
    i0 = int(np.argmin(np.abs(EPS_GRID)))
    base = curves([(1, 1)], seeds, workers)
    out = {}
    for rd in DURATIONS[1:]:
        a, e = stage_design(workers, cell=(1, rd), streams=STREAMS[:1])["best"]
        jobs = [dict(rb=1, rd=rd, seed=s, rule=rule) for rule in ("engine", "paper") for s in seeds]
        jobs += [dict(rb=1, rd=rd, seed=s, lr=LR0 * 2.0 ** a, eps=EPS0 * 2.0 ** e) for s in seeds]
        loss = np.log([r["loss"] for r in replicated(jobs, workers)]).reshape(3, len(seeds))
        h = _offset(0.5 * np.log2(rd))
        diff = _ms(loss[1] - loss[0])
        pred_engine = _ms([base[1, 1, s]["log_loss"][i0 + h] - base[1, 1, s]["log_loss"][i0] for s in seeds])
        pred_paper = _ms([base[1, 1, s]["log_loss"][i0] - base[1, 1, s]["log_loss"][i0 - h] for s in seeds])
        out[rd] = {"tuned_at": (a, e), "regret_engine": _ms(loss[0] - loss[2]), "regret_paper": _ms(loss[1] - loss[2]),
                   "paper_minus_engine": diff, "pred_engine_invariance": pred_engine,
                   "pred_paper_invariance": pred_paper}
        print(f"  transfer D x{rd}: {out[rd]}")
    return out


def stage_fixed(workers: int, seeds=SEEDS[:3]) -> dict:
    """E3, descriptive: the fixed problem along D (off the engine's family) at rb = 1, each eps rule at the pinned lr
    and with lr retuned per cell and rule (chosen on design seeds)."""
    out = {}
    for rd in DURATIONS:
        cell = {}
        for rule in ("engine", "paper"):
            design = replicated([dict(rb=1, rd=rd, seed=s, lr=LR0 * 2.0 ** a, rule=rule, fixed=True)
                                 for a in LR_GRID for s in DESIGN_SEEDS[:3]], workers, STREAMS[:1])
            mean = np.log([r["loss"] for r in design]).reshape(len(LR_GRID), -1).mean(-1)
            a = float(LR_GRID[int(np.argmin(mean))])
            runs = replicated([dict(rb=1, rd=rd, seed=s, lr=LR0 * 2.0 ** b, rule=rule, fixed=True)
                               for b in (0.0, a) for s in seeds], workers)
            loss = np.log([r["loss"] for r in runs]).reshape(2, len(seeds))
            cell[rule] = {"pinned": loss[0].tolist(), "tuned": loss[1].tolist(), "tuned_log2_lr": a}
        cell["paper_minus_engine"] = {k: _ms(np.subtract(cell["paper"][k], cell["engine"][k]))
                                      for k in ("pinned", "tuned")}
        out[rd] = cell
        print(f"  fixed problem D x{rd}: lr retuned {cell['engine']['tuned_log2_lr']:+.1f} (engine eps), "
              f"{cell['paper']['tuned_log2_lr']:+.1f} (paper eps); paper - engine {cell['paper_minus_engine']}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("design", "controls", "main", "transfer", "fixed", "all"), default="all")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--quick", action="store_true", help="exact / near-deterministic checks only (< 60 s)")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.quick:
        global EPS_GRID
        EPS_GRID = np.arange(-3.0, 6.01, 1.0)
        result = {"controls": stage_controls(args.workers, seeds=SEEDS[:1]), "rho": stage_rho(args.workers)}
    else:
        stages = ("design", "controls", "main", "transfer", "fixed") if args.stage == "all" else (args.stage,)
        result = {s: globals()[f"stage_{s}"](args.workers) for s in stages}
    result["wall_s"] = time.time() - t0
    result["registered"] = REGISTERED
    path = OUT / f"{'quick' if args.quick else args.stage}.json"
    path.write_text(json.dumps(result, indent=1, default=float))
    print(f"wrote {path} ({result['wall_s']:.0f} s)")


if __name__ == "__main__":
    main()
