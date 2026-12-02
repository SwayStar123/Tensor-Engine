"""Adam eps along batch B and duration D on the shipped path: the engine's eps ~ B^-1/2 D^0 (`sde.schedule`; under its
noise-dominated premise rho = eps / sqrt(v_hat) is D-free) against Complete(d)P's sqrt(D / B), Malladi's batch rule
with kappa = m_B / m_D (a differing assumption, `tests.references`). Both share lr, betas and steps. Protocol:
experiments/eps_duration_preregistration.md; criteria: `REGISTERED`, `AMENDED`, `AMENDED_2`, `REGISTERED_R4`,
`AMENDED_3`.
- weak (C): an approximation of the engine's iso-horizon run family `WEAK` (mean gradient ~ D^-1/2 at fixed one-sample
  noise), on which Adam's law is invariant under the engine's eps. Input scaling holds only the label-noise part of the
  per-sample gradient noise fixed; its random-design part ((W - W*) x x^T) scales like the mean gradient. C checks the
  invariance at finite size on this approximation; it does not decide between the rules (the loss times sqrt(D) is the
  family on which the paper's eps is invariant: the planted control G2).
- fixed (F): one loss at every D. F1 is a bias check of the EMA and clocks on this toy's state-independent (label-noise)
  second moment, not a test of a drifting one; F3 is descriptive.
- round 4: J (the jointly loss-optimal (lr, eps) along D), N (MLP tasks: several groups, a second moment that can
  drift), P (eps binding hard: the paper rule's deterministic limit (ODE*) and its D-free loss).
Tasks are data (`TASKS`): graph, teacher, targets and population excess loss. Loss: the population excess, averaged over
run fractions 0.8 .. 1 (a law-invariant functional).

    python -m experiments.eps_duration [--stage controls|design|finite|fixed|all|design_nonlinear|joint|nonlinear|
        eps_dominant] [--task linear|mlp_noisy|mlp_clean] [--quick] [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine.objectives import Objective
from tensor_engine import ADAM, EngineOptimizer, Graph, TrainingScale, derive_for, parameterize
from tensor_engine.calculus import Elementwise
from tensor_engine.sde import schedule
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from experiments.reporting import quadratic_optimum, slope
from tests import references as ref

SQUARED_ERROR = Objective("mse", "sum", "mean", "mean")     # `run`'s loss: summed over features, meaned over the batch

WEAK = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
SCHEDULE = schedule(Elementwise(), WEAK)
PAPER = ref.COMPLETE_D_P_SCHEDULE
PAPER_EPS = PAPER["eps"] - SCHEDULE.eps        # the paper's eps over the engine's (exponents subtract)
PAPER_SHIFT = float(PAPER_EPS.get("tokens"))   # octaves the paper's eps adds per doubling of D
# Task constants, chosen on DESIGN_SEEDS: without the distractors the joint (lr, eps) optimum is eps -> 0; the 64
# output rows are near-independent replicates; the tail mean beat the final iterate on effect / null (9.2 vs 6.0).
RELEVANT = (8, 0.0, 2.0)        # inputs the teacher reads: count, log2 scale range
DISTRACTORS = (24, -3.0, -1.0)  # inputs it ignores
DIMS = {"in": RELEVANT[0] + DISTRACTORS[0], "out": 64}
SIGMA = 4.0                     # label noise at the base cell
TEACHER = 0.125                 # std of the teacher's displacement from the init on the relevant inputs
TEACHER_SEED = 50_000           # offset: the teacher's draw is independent of the init's
BASE_BATCH, BASE_STEPS = 8, 512
BASE_RATIOS = {"batch": 1, "tokens": 1, "width": 1}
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
# round 4
SEEDS_R4 = (400, 401, 402, 403, 404)
DESIGN_SEEDS_R4 = (110, 111, 112, 113, 114, 115)   # the MLP tasks' base (lr, eps) only
MLP_DIMS = {"in": DIMS["in"], "hidden": 32, "out": 16}
MLP_SIGMA = 1.0                 # label noise in units of the teacher's output RMS
MASK = torch.cat([torch.ones(RELEVANT[0]), torch.zeros(DISTRACTORS[0])]).double()   # the inputs the teacher reads
EVAL_SEED, N_EVAL = 60_000, 4096   # the MLP's held-out population sample
DESIGN_LRS = np.arange(-12.0, 0.01, 1.0)   # log2 lr, at negligible eps (`stage_design_nonlinear`)
DURATIONS_R4 = (1, 4, 16)
# J grids per D: log2 over the transferred (lr, eps). eps: 2 octaves beyond both rules' predictions (0 and PAPER_SHIFT
# log2 D); lr: 1.5 below at D x1 plus 1/2 per doubling (theory: lr* ~ D^-1 log D on a fixed problem), 1 above
J_GRIDS = {rd: (np.arange(-1.5 - 0.5 * math.log2(rd), 1.01, 0.5),
                np.arange(-2.0, 2.01 + PAPER_SHIFT * math.log2(rd), 1.0)) for rd in DURATIONS_R4}
P_EPS_SCALE = 16.0              # stage P: base eps multiple putting rho_b >> 1 (eps binding hard)
P_DURATIONS = (1, 4, 16, 64)
P_ODE_STEPS = 2 ** 17           # Euler steps for (ODE*): error O(c1 / steps)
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
AMENDED_2 = {  # after the second review (preregistration, "Amendment 2")
    "null": "every slope's stream-split null is the sd over seeds of the half-stream-difference slope / sqrt(n) "
            "(`_null_slope`: sum over cells of w_d w_d' Cov_dd', streams share their data seed across cells)",
    "G1, G2": "G1 keeps the gauge identity; its planted part becomes G2: the loss x PAPER_EPS across D x{1,4,16} (B x1, "
              "3 seeds, both streams) through `weak_verdicts` adds exactly PAPER_EPS's tokens exponent to every seed's "
              "eps* slope (bracketed, else INVALID)",
    "F3": "the retuned lr is a 0.5-octave grid argmin: lr-discretisation error up to 1/4 octave per rule (J supersedes)",
}
AMENDED_3 = {  # after the PR #423 review (preregistration, "Amendment 3"); C2 stays as registered, C2a beside it
    "C2a": "weak family, D x4 against x64, per B: per seed the contrast engine excess - paper excess / 10; a rule's "
           "excess is the collapse of the stream-mean curves at its shift (both on C2's window) minus that "
           "comparison's own stream-split null, the window mean of ((log a_hi - log b_hi)(c + shift) - "
           "(log a_lo - log b_lo)(c))^2 / 4 (streams a, b share their data seed across D); SE = max(seed se, sd over "
           "seeds of half the per-stream contrast's stream difference / sqrt(n)). PASS: contrast + K SE < 0; FAIL: "
           "contrast >= K SE; INVALID otherwise",
}
REGISTERED_R4 = {
    "J1": "linear fixed problem, B x1 and x4, D x{1,4,16}, grids `J_GRIDS`: per seed, the D-slope of "
          "log2 eps* (2-D quadratic in log loss on the 3x3 cells around the grid minimum of the stream-mean surface) "
          "plus SCHEDULE's eps tokens exponent; SE = max(seed se, `_null_slope`). PASS: within K SE of SCHEDULE's eps "
          "tokens exponent and >= K SE from PAPER's; FAIL: otherwise; INVALID: any fit (mean or per stream) "
          "unbracketed, or both within K SE",
    "J2": "loss x PAPER_EPS across D, eps grid shifted by it (seed 0, stream 0): the J1 eps* slope moves by exactly "
          "PAPER_EPS's tokens exponent (|err| < 1e-9; bracketed, else INVALID)",
    "J3": "descriptive: lr* slope (against SCHEDULE's lr tokens exponent; theory: D^-1 log D), rho* slope, and per D "
          "each rule's regret (log loss at its transferred cell minus the grid minimum)",
    "N1": "MLP with label noise, each rule, B x1 and x4, per group: D-slope of log2 sqrt(v_hat) <= K SE above 0 and "
          "PAPER's eps tokens exponent >= K SE away; INVALID if both within K SE",
    "N2": "MLP with label noise, engine rule, per group: B-slope of log2 sqrt(v_hat) within K SE of SCHEDULE's eps "
          "batch exponent and >= K SE from 0; INVALID if both within K SE",
    "N3": "both MLP tasks, per group: loss and eps x PAPER_EPS across D moves the N1 slope by exactly PAPER_EPS's "
          "tokens exponent (|err| < 1e-9)",
    "N4": "descriptive: the label-free MLP's sqrt(v_hat) D- and B-slopes (the visited noise scale's drift, measured), "
          "and rho D-slopes of both tasks against each rule's (engine 0, paper PAPER_EPS tokens exponent)",
    "P1": "linear, eps x P_EPS_SCALE, pinned transferred (lr, eps), B x1, D x{4,16,64}: the paper rule's D-slope of "
          "log2 tail loss within K SE of 0 and >= K SE from the engine-rule effective-lr exponent (SCHEDULE lr - eps "
          "tokens); INVALID if both within K SE",
    "P2": "same cells, engine rule: D-slope of log2 tail loss <= -K SE (the statistic resolves a falling loss)",
    "P3": "paper rule against (ODE*) (exact population gradient, rendered steps x lr / eps and steps x (1 - beta1)): "
          "|log2 ratio| at D x1 minus at D x64 >= K SE; FAIL if <= -K SE; INVALID otherwise. Ratios at every D reported",
}


@dataclass(frozen=True)
class Task:
    """What a task provides. ``weak``: scaling its inputs approximates `WEAK` (`_family`)."""
    graph: Callable[[], Graph]
    dims: dict
    teacher: Callable           # (student model, seed) -> teacher, the same at every cell
    target: Callable            # (teacher, inputs) -> noiseless targets
    excess: Callable            # (student model, teacher) -> population excess loss
    sigma: float                # label noise
    lr0: float                  # base (lr, eps), chosen on design seeds
    eps0: float
    weak: bool
    joint_batches: tuple[int, ...]


def _linear_graph() -> Graph:
    g = Graph()
    g.loss(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("out"), "W"), SQUARED_ERROR)
    return g


def _linear_teacher(model, seed: int) -> torch.Tensor:
    (w,) = model.parameters()
    teacher = w.detach().clone()
    gen = torch.Generator().manual_seed(TEACHER_SEED + seed)
    teacher[:, :RELEVANT[0]] += TEACHER * torch.randn(DIMS["out"], RELEVANT[0], generator=gen, dtype=torch.float64)
    return teacher


def _linear_target(teacher: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return x @ teacher.T


def _linear_excess(model, teacher: torch.Tensor) -> float:
    (w,) = model.parameters()
    return float(((w.detach() - teacher) ** 2 * _scales() ** 2).sum())


def _mlp_graph() -> Graph:
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("hidden", width=1), "W1")
    g.loss(g.linear(g.act(g.bias(h, "b1"), "relu", name="h"), g.dim("out"), "W2"), SQUARED_ERROR)
    return g


def _mlp_teacher(model, seed: int) -> dict:
    """An independent draw of the student's network (at the base shape) reading the relevant inputs only, scaled to unit
    output RMS on its held-out inputs (the population loss's sample)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(TEACHER_SEED + seed)
        net = GraphModel(model.graph, model.derivation, model.rules, Shape(model.shape.base, BASE_RATIOS, {}))
    gen = torch.Generator().manual_seed(EVAL_SEED + seed)
    teacher = {"net": net.to(torch.float64), "rms": 1.0,
               "x": _scales() * torch.randn(N_EVAL, MLP_DIMS["in"], generator=gen, dtype=torch.float64)}
    y = _mlp_target(teacher, teacher["x"])
    rms = float(y.pow(2).mean().sqrt())
    return dict(teacher, rms=rms, y=y / rms)


def _mlp_target(teacher: dict, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        (y,), _ = teacher["net"](None, inputs={"x": x * MASK})
    return y / teacher["rms"]


def _mlp_excess(model, teacher: dict) -> float:
    with torch.no_grad():
        (y,), _ = model(None, inputs={"x": teacher["x"]})
    return float(((y - teacher["y"]) ** 2).sum(-1).mean())


_MLP = dict(graph=_mlp_graph, dims=MLP_DIMS, teacher=_mlp_teacher, target=_mlp_target, excess=_mlp_excess, weak=False,
            joint_batches=(1,))
TASKS = {
    "linear": Task(_linear_graph, DIMS, _linear_teacher, _linear_target, _linear_excess, SIGMA, LR0, EPS0, True,
                   (1, 4)),
    # design_nonlinear on DESIGN_SEEDS_R4: the grid minimum (its 3x3 fit is not a bowl: an lr-eps ridge), log2 rho
    # per group (W1, b1, W2) 0.74 / -0.96 / -1.64
    "mlp_noisy": Task(sigma=MLP_SIGMA, lr0=2 ** -7, eps0=2 ** -2.519, **_MLP),
    # interpolating (noise shrinks with the loss). An operating point, not a tuned optimum: the loss is a ridge
    # rising to the lr-grid edge (lr x2 with eps x4 within 0.005); this cell is within 0.005 of the best
    "mlp_clean": Task(sigma=0.0, lr0=2 ** -6, eps0=2 ** -3.579, **_MLP),
}


@lru_cache(maxsize=None)
def _engine(task: str):
    g = TASKS[task].graph()
    return g, derive_for(g, ADAM)


@lru_cache
def _engine_rules(task: str, base_eps: float | None):
    _, d = _engine(task)
    return parameterize(d, ADAM, training=WEAK, base_betas=BETAS, base_eps=base_eps)


def _scales() -> torch.Tensor:
    return 2.0 ** torch.cat([torch.linspace(lo, hi, n, dtype=torch.float64) for n, lo, hi in (RELEVANT, DISTRACTORS)])


def _family(ratios: dict, fixed: bool, spec: Task) -> tuple[float, float]:
    """(input scale c, label noise) approximating WEAK at these ratios (c^2 = mean_gradient / displacement, c * noise ~
    token_noise: the label-noise part only), or the base problem at every D if ``fixed``."""
    if fixed:
        return 1.0, spec.sigma
    if not spec.weak:
        raise ValueError("this task does not realise WEAK by input scaling; run it on the fixed problem")
    c = (WEAK.mean_gradient.value(ratios) / WEAK.displacement.value(ratios)) ** 0.5
    return c, spec.sigma * WEAK.token_noise.value(ratios) / c


def _model(rb: int, rd: int, seed: int, task: str = "linear", *, base_eps: float | None = None):
    torch.manual_seed(seed)
    g, d = _engine(task)
    rules = _engine_rules(task, base_eps)
    ratios = {"batch": rb, "tokens": rd, "width": 1}
    return GraphModel(g, d, rules, Shape(TASKS[task].dims, ratios, {})).to(torch.float64), ratios


def _steps(ratios: dict) -> int:
    return round(BASE_STEPS * SCHEDULE.steps.value(ratios))


def _batch(spec: Task, teacher, c: float, noise: float, n: int, gen: torch.Generator):
    """n samples (inputs, noisy targets) from ``gen``."""
    x = c * _scales() * torch.randn(n, spec.dims["in"], generator=gen, dtype=torch.float64)
    return x, spec.target(teacher, x) + noise * torch.randn(n, spec.dims["out"], generator=gen, dtype=torch.float64)


def _groups(model, ratios: dict, lr: float, eps: float, rule: str, eps_scale: float = 1.0) -> list[dict]:
    """The engine's rendered groups; the paper rule multiplies every eps by PAPER_EPS."""
    groups = param_groups(model, lr, eps, optimizer=ADAM, base_betas=BETAS)
    factor = eps_scale * (PAPER_EPS.value(ratios) if rule == "paper" else 1.0)
    if factor != 1.0:
        for group in groups:
            group["eps"] *= factor
            group.pop("verification", None)
    return groups


def run(rb: int, rd: int, seed: int, lr: float | None = None, eps: float | None = None, rule: str = "engine",
        loss_scale: float = 1.0, eps_scale: float = 1.0, stream: int = STREAMS[0], fixed: bool = False,
        trajectory: bool = False, task: str = "linear") -> dict:
    """One run of ``task`` at batch B_0 rb, duration D_0 rd from base ``lr`` / ``eps`` (default: the task's)."""
    torch.set_num_threads(1)
    spec = TASKS[task]
    base_eps = spec.eps0 if eps is None else eps
    model, ratios = _model(rb, rd, seed, task, base_eps=base_eps if rule != "paper" and eps_scale == 1.0 else None)
    teacher = spec.teacher(model, seed)
    groups = _groups(model, ratios, spec.lr0 if lr is None else lr, base_eps, rule, eps_scale)
    params = [p for group in groups for (p,) in [group["params"]]]   # one parameter per group (`param_groups`)
    opt = EngineOptimizer(groups)
    c, noise = _family(ratios, fixed, spec)
    steps = _steps(ratios)
    marks = {round(steps * f) for f in TAIL}
    data = torch.Generator().manual_seed(stream + seed)
    loss, root_v, path = [], [[] for _ in params], []
    for k in range(1, steps + 1):
        x, t = _batch(spec, teacher, c, noise, BASE_BATCH * rb, data)
        (y,), _ = model(None, inputs={"x": x})
        opt.zero_grad()
        (loss_scale * ((y - t) ** 2).sum(-1).mean()).backward()
        opt.step()
        if k in marks:
            loss.append(spec.excess(model, teacher))
            for r, p in zip(root_v, params):
                state = opt.state[p]
                r.append(float(torch.log2((state["v"] / (1 - state["v_beta_product"])).sqrt()).median()))
        if trajectory:
            path.append(torch.cat([p.detach().reshape(-1) for p in params]))
    group_v = [float(np.mean(r)) for r in root_v]
    group_rho = [float(np.log2(group["eps"])) - v for group, v in zip(groups, group_v)]
    out = {"loss": float(np.mean(loss)), "log2_root_v": float(np.mean(group_v)), "log2_rho": float(np.mean(group_rho)),
           "group_log2_root_v": group_v, "group_log2_rho": group_rho}
    if trajectory:
        out["path"] = torch.stack(path)
    return out


def _call(item) -> dict:
    fn, job = item
    return fn(**job)


def _map(jobs: list[dict], workers: int, fn=run) -> list:
    if workers == 1:
        return [fn(**job) for job in jobs]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(_call, [(fn, job) for job in jobs], chunksize=2))


STATS = ("loss", "log2_root_v", "log2_rho", "group_log2_root_v", "group_log2_rho")


def streamed(jobs: list[dict], workers: int, streams=STREAMS) -> list[dict]:
    """Each job on every stream: {statistic: array over streams (x groups for the group statistics)}."""
    runs = _map([dict(job, stream=o) for job in jobs for o in streams], workers)
    n = len(streams)
    return [{key: np.array([r[key] for r in runs[k * n:(k + 1) * n]]) for key in STATS} for k in range(len(jobs))]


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


def _null_slope(per_stream: list[np.ndarray], x) -> float:
    """Stream-split null se of a seed-mean least-squares slope over ``x``: per seed (an array (2 streams, len(x))), the
    slope of half the stream difference, sum_d w_d (a_d - b_d) / 2 with w_d = (x_d - mean x) / Sxx, its sd over seeds
    / sqrt(n). Cross-cell covariance counts: a stream's data seed is the same at every cell."""
    return _split_sd([np.polyfit(x, np.asarray(p).T, 1)[0] for p in per_stream]) / math.sqrt(len(per_stream))


def _slope_stats(rows: list[np.ndarray], x, offset: float = 0.0) -> dict:
    """rows: per seed, (1 + 2 streams, len(x)) values (the stream-mean statistic, then each stream's). The mean
    least-squares slope over seeds (+ ``offset``), SE = max(seed se, `_null_slope`)."""
    slopes = [float(np.polyfit(x, r[0], 1)[0]) + offset for r in rows]
    emp, null = _se(slopes), _null_slope([r[1:] for r in rows], x)
    return {"slope": float(np.mean(slopes)), "se": max(emp, null), "seed_se": emp, "null_se": null, "slopes": slopes}


def _rows(per_stream: np.ndarray) -> np.ndarray:
    """(streams, cells) values -> the `_slope_stats` rows: their stream mean, then each stream."""
    return np.vstack([per_stream.mean(0), per_stream])


def _decide(m: float, se: float, **targets: float) -> str:
    """The one target within K SE of m (the others >= K SE away), else "unresolved" (several) or "neither"."""
    near = [name for name, t in targets.items() if abs(m - t) < K * se]
    return near[0] if len(near) == 1 else "unresolved" if near else "neither"


def _unresolved(label: str) -> list[str]:
    return ["SE unresolved"] if label == "unresolved" else []


def _describe(stats: dict) -> str:
    return (f"{stats['slope']:+.4f}, SE {stats['se']:.4f} (seed {stats['seed_se']:.4f}, null {stats['null_se']:.4f}), "
            f"per seed {np.round(stats['slopes'], 3).tolist()}")


def _shift(octaves: float, grid) -> int:
    return int(round(octaves / (grid[1] - grid[0])))


def collapse(base: np.ndarray, target: np.ndarray, shift: int, window: int) -> float:
    """Mean squared log-loss difference between base(c) and target(c + shift) over ``window`` grid points."""
    return float(np.mean((np.log(target[shift:shift + window]) - np.log(base[:window])) ** 2))


def collapse_contrast(lo: dict, hi: dict, seeds, paper_shift: int, window: int) -> dict:
    """C2a (`AMENDED_3`): per seed, engine minus 1/10 paper collapse excess of ``lo`` (seed -> (streams, grid) losses)
    against ``hi``, each net of the stream split of its own cross-duration comparison (same shift and window, so a
    stream seed shared by both durations counts); SE = max(seed se, stream-split se of the per-stream contrast)."""
    weights = ((0, 1.0), (paper_shift, -0.1))
    per_seed, per_stream = [], []
    for s in seeds:
        a, b = lo[s], hi[s]
        per_seed.append(sum(w * (collapse(a.mean(0), b.mean(0), shift, window)
                                 - collapse(a[0] / a[1], b[0] / b[1], shift, window) / 4) for shift, w in weights))
        per_stream.append(np.array([sum(w * collapse(a[i], b[i], shift, window) for shift, w in weights)
                                    for i in range(2)]))
    emp, null = _se(per_seed), _split_sd(per_stream) / math.sqrt(len(seeds))
    return {"contrast": float(np.mean(per_seed)), "se": max(emp, null), "seed_se": emp, "null_se": null,
            "per_seed": per_seed}


def weak_verdicts(cur: dict, batches, durations, seeds, grid=EPS_GRID) -> dict:
    """eps* D-slopes per B (engine predicts SCHEDULE's eps tokens exponent, the planted family PAPER's), the engine
    loss residual, and the collapse under each rule's shift, with stream-split nulls."""
    lo, hi = durations[0], durations[-1]
    star = {k: eps_star(c["loss"], grid)[0] for k, c in cur.items()}
    split = {k: [eps_star(c["loss"][i], grid)[0] for i in range(2)] for k, c in cur.items()}
    out = {"per_B": {}}
    i0 = int(np.argmin(np.abs(grid)))
    paper_shift = _shift(PAPER_SHIFT * math.log2(hi / lo), grid)
    window = len(grid) - paper_shift
    x = np.log2(durations)
    for rb in batches:
        slopes = [slope(durations, [2.0 ** star[rb, rd, s] for rd in durations]) for s in seeds]
        null_slope = _null_slope([np.array([split[rb, d, s] for d in durations]).T for s in seeds], x)
        resid = [math.log(cur[rb, hi, s]["loss"][:, i0].mean() / cur[rb, lo, s]["loss"][:, i0].mean()) for s in seeds]
        null_resid = _split_sd([np.log(cur[rb, hi, s]["loss"][:, i0] / cur[rb, lo, s]["loss"][:, i0])
                                for s in seeds]) / math.sqrt(len(seeds))
        null_level = np.mean([collapse(cur[rb, d, s]["loss"][0], cur[rb, d, s]["loss"][1], 0, window) / 2
                              for d in (lo, hi) for s in seeds])
        excess = {name: [collapse(cur[rb, lo, s]["loss"].mean(0), cur[rb, hi, s]["loss"].mean(0), shift, window)
                         - null_level for s in seeds] for name, shift in (("engine", 0), ("paper", paper_shift))}
        rho = [slope(durations, [2.0 ** cur[rb, rd, s]["log2_rho"][:, i0].mean() for rd in durations]) for s in seeds]
        null_rho = _null_slope([np.stack([cur[rb, d, s]["log2_rho"][:, i0] for d in durations], 1) for s in seeds], x)
        out["per_B"][rb] = {"slope": float(np.mean(slopes)), "slope_se": max(_se(slopes), null_slope),
                            "slopes": slopes, "resid": float(np.mean(resid)), "resid_se": max(_se(resid), null_resid),
                            "excess": {n: (float(np.mean(v)), _se(v)) for n, v in excess.items()},
                            "contrast": collapse_contrast({s: cur[rb, lo, s]["loss"] for s in seeds},
                                                          {s: cur[rb, hi, s]["loss"] for s in seeds}, seeds,
                                                          paper_shift, window),
                            "rho_slope": float(np.mean(rho)), "rho_se": max(_se(rho), null_rho),
                            "unbracketed": unbracketed({(rb, d, s): cur[rb, d, s] for d in durations for s in seeds},
                                                       grid=grid)}
    return out


def _gate(name: str, ok: bool, text: str, verdicts: dict, bad: list[str] = ()) -> None:
    """Record a gate; one resting on an unbracketed optimum or an unresolved SE is INVALID (never a pass)."""
    status = "INVALID" if bad else "PASS" if ok else "FAIL"
    verdicts[name] = {"pass": bool(ok) and not bad, "status": status, "detail": text, "invalid": list(bad)}
    print(f"  {name} {status}: {text}" + (f"; invalid: {bad}" if bad else ""))


def stage_controls(workers: int, seeds=SEEDS[:3]) -> dict:
    """G1: Adam's exact scale gauge (the planted D-axis control is G2, in `stage_finite`)."""
    a = run(1, 1, seeds[0], trajectory=True)
    b = run(1, 1, seeds[0], loss_scale=4.0, eps_scale=4.0, trajectory=True)
    one = STREAMS[:1]
    base = curves([(1, 1)], seeds, workers, streams=one)
    scaled = curves([(1, 1)], seeds, workers, streams=one, loss_scale=4.0)
    out = {"trajectory_max_abs_diff": float((a["path"] - b["path"]).abs().max()),
           "loss_x4_shift": shifts(base, scaled)}
    ok = out["trajectory_max_abs_diff"] == 0.0 and exact(out["loss_x4_shift"], math.log2(4))
    _gate("G1", ok, str(out), out, unbracketed(base, scaled))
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
    """C1-C3: the weak family over D x{1,4,16} and D x{4,16,64} on the same seeds; G2: the planted family."""
    cur = curves([(rb, rd) for rb in batches for rd in (1, 4, 16, 64)], seeds, workers)
    short = weak_verdicts(cur, batches, (1, 4, 16), seeds)
    long = weak_verdicts(cur, batches, (4, 16, 64), seeds)
    verdicts = finite_gates(short, long, batches)
    every = [x for v in (short, long) for b in batches for x in v["per_B"][b]["slopes"]]
    print(f"  range of all per-(B, seed) eps* slopes: [{min(every):+.4f}, {max(every):+.4f}]")
    planted_control(cur, workers, seeds[:3], verdicts)
    return {"short": short, "long": long, "verdicts": verdicts}


def planted_control(cur: dict, workers: int, seeds, verdicts: dict, durations=(1, 4, 16)) -> None:
    """G2: the loss x PAPER_EPS across the D cells (the family on which the paper's eps is the invariant one) through
    `weak_verdicts` adds PAPER_EPS's tokens exponent to every seed's eps* slope."""
    planted = {(1, 1, s): cur[1, 1, s] for s in seeds}          # PAPER_EPS is 1 at D x1
    for rd in durations[1:]:
        planted |= curves([(1, rd)], seeds, workers, loss_scale=PAPER_EPS.value({"tokens": rd}))
    a, b = (weak_verdicts(c, (1,), durations, seeds)["per_B"][1] for c in ({k: cur[k] for k in planted}, planted))
    added = [y - x for x, y in zip(a["slopes"], b["slopes"])]
    _gate("G2", exact(added, PAPER_SHIFT), f"planted eps* slope {b['slope']:+.6f} (SE {b['slope_se']:.4f}); added per "
          f"seed {np.round(added, 12).tolist()}", verdicts, a["unbracketed"] + b["unbracketed"])


def finite_gates(short: dict, long: dict, batches) -> dict:
    """C1-C3 (C2a beside C2) from `weak_verdicts` over the short and long duration ranges. The alternative is the
    paper's premise (sqrt(v) ~ D^PAPER_EPS): eps* slope engine + its tokens exponent, rho slope minus it under the
    engine's eps."""
    engine = float(SCHEDULE.eps.get("tokens"))
    paper = engine + PAPER_SHIFT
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
        c = l["contrast"]
        label = "pass" if c["contrast"] + K * c["se"] < 0 else "fail" if c["contrast"] >= K * c["se"] else "unresolved"
        _gate(f"C2a B{rb}", label == "pass", f"engine - paper / 10 excess contrast {c['contrast']:+.5f}, SE "
              f"{c['se']:.5f} (seed {c['seed_se']:.5f}, null {c['null_se']:.5f}), per seed "
              f"{np.round(c['per_seed'], 5).tolist()}", verdicts, _unresolved(label))
        _gate(f"C3 B{rb}", abs(l["rho_slope"]) < K * l["rho_se"] <= abs(l["rho_slope"] + PAPER_SHIFT),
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
            null = _null_slope([np.stack([root_v[rule, rb, d, s] for d in (1, 4, 16)], 1) for s in seeds], x)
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
                      "detail": "all retuned optima interior; lr on a 0.5-octave grid (argmin)", "outcome": outcome,
                      "log2_rho_base": rho_b}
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


# ----- round 4 --------------------------------------------------------------------------------------------------------
def stage_design_nonlinear(workers: int, seeds=DESIGN_SEEDS_R4) -> dict:
    """Design seeds, B x1, D x1, each MLP task: the lr scan at negligible eps, then the (lr, eps) grid around its best
    lr with eps relative to the measured median sqrt(v_hat); prints what fixes the task's base (lr, eps)."""
    out = {}
    for task in ("mlp_noisy", "mlp_clean"):
        spec = TASKS[task]
        init = np.mean([spec.excess(m, spec.teacher(m, s)) for s in seeds for m in [_model(1, 1, s, task)[0]]])
        t0 = time.time()
        scan = streamed([dict(rb=1, rd=1, seed=s, lr=2.0 ** a, eps=1e-12, task=task, fixed=True)
                         for a in DESIGN_LRS for s in seeds], workers, STREAMS[:1])
        ms = 1e3 * (time.time() - t0) * workers / (len(scan) * BASE_STEPS)
        shape = (len(DESIGN_LRS), len(seeds))
        scan_loss = np.log([r["loss"].mean() for r in scan]).reshape(shape).mean(-1)
        scan_v = np.array([r["group_log2_root_v"][0] for r in scan]).reshape(*shape, -1).mean(1)
        best = int(np.argmin(scan_loss))
        lrs = DESIGN_LRS[best] + np.arange(-2.0, 2.01, 1.0)
        epss = float(np.median(scan_v[best])) + np.arange(-6.0, 4.01, 1.0)
        grid = streamed([dict(rb=1, rd=1, seed=s, lr=2.0 ** a, eps=2.0 ** e, task=task, fixed=True)
                         for a in lrs for e in epss for s in seeds], workers, STREAMS[:1])
        shape = (len(lrs), len(epss), len(seeds))
        mean = np.log([r["loss"].mean() for r in grid]).reshape(shape).mean(-1)
        rho = np.array([r["group_log2_rho"][0] for r in grid]).reshape(*shape, -1).mean(2)
        i, j = np.unravel_index(np.argmin(mean), mean.shape)
        names = [g["name"] for g in _groups(*_model(1, 1, seeds[0], task, base_eps=1.0), 1.0, 1.0, "engine")]
        print(f"{task} (sigma {spec.sigma}): groups {names}; init excess {init:.4f}; {ms:.2f} ms per step per worker")
        print("  scan at eps 1e-12: log2 lr, mean log loss, per-group mean log2 sqrt(v_hat)")
        for a, l, v in zip(DESIGN_LRS, scan_loss, scan_v):
            print(f"    {a:+.0f} {l:+.4f} {np.round(v, 3).tolist()}")
        print(f"  grid mean log loss: rows log2 lr {lrs.tolist()}, columns log2 eps {epss.tolist()}")
        print(np.round(mean, 4))
        print(f"  minimum at log2 lr {lrs[i]:+.0f}, log2 eps {epss[j]:+.0f} (interior: "
              f"{0 < i < len(lrs) - 1 and 0 < j < len(epss) - 1}); per-group log2 rho there "
              f"{np.round(rho[i, j], 3).tolist()}; along that lr row:\n{np.round(rho[i], 3)}")
        out[task] = {"init_excess": float(init), "ms_per_step": ms, "scan_lrs": DESIGN_LRS.tolist(),
                     "scan_log_loss": scan_loss, "scan_log2_root_v": scan_v, "lrs": lrs, "epss": epss,
                     "mean_log_loss": mean, "log2_rho": rho, "groups": names}
    return out


def surfaces(cells, seeds, workers, grids: dict, task: str, streams=STREAMS, **job) -> dict:
    """{(rb, rd, seed): {"loss" / "log2_rho": array (streams, lr, eps)}} on the fixed problem; ``grids``: rd -> (log2
    lr, log2 eps) over the task's transferred base."""
    spec = TASKS[task]
    keys = [(rb, rd, s) for rb, rd in cells for s in seeds]
    runs = iter(streamed([dict(rb=rb, rd=rd, seed=s, lr=spec.lr0 * 2.0 ** a, eps=spec.eps0 * 2.0 ** e, task=task,
                               fixed=True, **job)
                          for rb, rd, s in keys for a in grids[rd][0] for e in grids[rd][1]], workers, streams))
    out = {}
    for rb, rd, s in keys:
        cell = [next(runs) for _ in range(len(grids[rd][0]) * len(grids[rd][1]))]
        out[rb, rd, s] = {stat: np.stack([r[stat] for r in cell], 1).reshape(len(streams), len(grids[rd][0]), -1)
                          for stat in ("loss", "log2_rho")}
    return out


def joint_optimum(losses: np.ndarray, lr_grid, eps_grid) -> tuple[float, float, tuple[int, int], bool]:
    """(log2 lr*, log2 eps*) of a loss surface (lr, eps): least-squares quadratic in log loss over the 3 x 3 cells around
    the grid minimum (its cross term follows an lr-eps ridge that separate 1-D profiles would bias; it is exact on a
    log-quadratic bowl, so a shifted surface returns exactly the shift); with the minimum's cell, and bracketed iff that
    cell is interior in both axes, the fit is a bowl and its vertex lies inside the window."""
    surface = np.log(losses)
    i, j = (int(a) for a in np.unravel_index(np.argmin(surface), surface.shape))
    at_grid = float(lr_grid[i]), float(eps_grid[j]), (i, j), False
    if not (0 < i < surface.shape[0] - 1 and 0 < j < surface.shape[1] - 1):
        return at_grid
    window = surface[i - 1:i + 2, j - 1:j + 2].ravel()
    if not np.all(np.isfinite(window)):
        return at_grid
    u, v = (a.ravel() for a in np.meshgrid((-1.0, 0.0, 1.0), (-1.0, 0.0, 1.0), indexing="ij"))
    c = np.linalg.lstsq(np.stack([np.ones(9), u, v, u * u, v * v, u * v], 1), window, rcond=None)[0]
    hessian = np.array([[2 * c[3], c[5]], [c[5], 2 * c[4]]])
    if np.any(np.linalg.eigvalsh(hessian) <= 0):
        return at_grid
    du, dv = np.linalg.solve(hessian, -c[1:3])
    return (float(lr_grid[i] + du * (lr_grid[1] - lr_grid[0])), float(eps_grid[j] + dv * (eps_grid[1] - eps_grid[0])),
            (i, j), bool(max(abs(du), abs(dv)) <= 1))


def _optima(cell: dict, lr_grid, eps_grid) -> list[tuple[float, float, float, bool]]:
    """(log2 lr*, log2 eps*, log2 rho*, bracketed) of a cell's stream-mean surface, then of each stream's. rho* is rho at
    the minimum's cell moved by the fit's eps offset (sqrt(v_hat) taken as fixed within a cell)."""
    pairs = [(cell["loss"].mean(0), cell["log2_rho"].mean(0))]
    if len(cell["loss"]) > 1:
        pairs += list(zip(cell["loss"], cell["log2_rho"]))
    out = []
    for loss, rho in pairs:
        lr, eps, (i, j), ok = joint_optimum(loss, lr_grid, eps_grid)
        out.append((lr, eps, float(rho[i, j]) + eps - float(eps_grid[j]), ok))
    return out


def joint_table(surf: dict, rb: int, durations, seeds, grids: dict) -> tuple[dict, list[str]]:
    """Per seed, an array (lr* / eps* / rho*, fit, D) of joint optima (fit 0: the stream mean, then each stream), and the
    fits that are not bracketed."""
    table, bad = {}, []
    for s in seeds:
        fits = [_optima(surf[rb, rd, s], *grids[rd]) for rd in durations]
        table[s] = np.array([[f[:3] for f in per_d] for per_d in fits]).transpose(2, 1, 0)
        bad += [f"B{rb} D{rd} seed {s} fit {k}" for rd, per_d in zip(durations, fits)
                for k, f in enumerate(per_d) if not f[3]]
    return table, bad


def joint_verdicts(table: dict, bad: list[str], seeds, name: str, verdicts: dict, durations=DURATIONS_R4) -> dict:
    """J1 from a `joint_table`, and the J3 slopes (lr* and eps* absolute: plus the schedule's tokens exponents)."""
    x = np.log2(durations)
    engine, paper = float(SCHEDULE.eps.get("tokens")), float(PAPER["eps"].get("tokens"))
    lr_exp = float(SCHEDULE.lr.get("tokens"))
    stats = {key: _slope_stats([table[s][q] for s in seeds], x, offset)
             for q, (key, offset) in enumerate((("lr", lr_exp), ("eps", engine), ("rho", 0.0)))}
    eps, lr = stats["eps"], stats["lr"]
    label = _decide(eps["slope"], eps["se"], engine=engine, paper=paper)
    _gate(f"J1 {name}", label == "engine", f"eps* D-slope {_describe(eps)}: {label} "
          f"({_z(eps['slope'] - engine, eps['se']):+.1f} SE from {engine}, {_z(eps['slope'] - paper, eps['se']):+.1f} "
          f"from {paper})", verdicts, bad + _unresolved(label))
    print(f"  J3 {name}: lr* D-slope {_describe(lr)} ({_z(lr['slope'] - lr_exp, lr['se']):+.1f} SE from the shared "
          f"{lr_exp}); rho* D-slope {_describe(stats['rho'])}")
    return dict(stats, label=label)


def regret(surf: dict, rb: int, rd: int, seeds, grids: dict) -> dict:
    """Per rule, log loss at its transferred (lr, eps) cell minus the grid minimum (stream means): mean, se over seeds."""
    lr_grid, eps_grid = grids[rd]
    i = int(np.argmin(np.abs(lr_grid)))
    logs = [np.log(surf[rb, rd, s]["loss"].mean(0)) for s in seeds]
    out = {}
    for rule, e in (("engine", 0.0), ("paper", PAPER_SHIFT * math.log2(rd))):
        j = int(np.argmin(np.abs(eps_grid - e)))
        values = [l[i, j] - l.min() for l in logs]
        out[rule] = (float(np.mean(values)), _se(values))
    return out


def stage_joint(workers: int, task: str = "linear", seeds=SEEDS_R4) -> dict:
    """J1-J3: the jointly loss-optimal (lr, eps) on the fixed problem along D, each rule's regret, and the planted
    PAPER_EPS through the same fit (J2)."""
    batches = TASKS[task].joint_batches
    surf = surfaces([(rb, rd) for rb in batches for rd in DURATIONS_R4], seeds, workers, J_GRIDS, task)
    verdicts, out = {}, {}
    for rb in batches:
        out[rb] = joint_verdicts(*joint_table(surf, rb, DURATIONS_R4, seeds, J_GRIDS), seeds, f"{task} B{rb}", verdicts)
        out[rb]["regret"] = {rd: regret(surf, rb, rd, seeds, J_GRIDS) for rd in DURATIONS_R4}
        print(f"  J3 {task} B{rb} regret (log loss over the grid minimum): {out[rb]['regret']}")
    s0 = seeds[0]
    shifted = {rd: (lr, eps + PAPER_SHIFT * math.log2(rd)) for rd, (lr, eps) in J_GRIDS.items()}
    plain = {(1, rd, s0): {k: a[:1] for k, a in surf[1, rd, s0].items()} for rd in DURATIONS_R4}
    planted = {(1, 1, s0): plain[1, 1, s0]}                  # PAPER_EPS is 1 at D x1
    for rd in DURATIONS_R4[1:]:
        planted |= surfaces([(1, rd)], (s0,), workers, shifted, task, streams=STREAMS[:1],
                            loss_scale=PAPER_EPS.value({"tokens": rd}))
    (a, bad_a), (b, bad_b) = (joint_table(c, 1, DURATIONS_R4, (s0,), g) for c, g in ((plain, J_GRIDS),
                                                                                       (planted, shifted)))
    x = np.log2(DURATIONS_R4)
    added = float(np.polyfit(x, b[s0][1, 0], 1)[0] - np.polyfit(x, a[s0][1, 0], 1)[0])
    _gate(f"J2 {task}", exact([added], PAPER_SHIFT), f"planted eps* slope added {added:+.12f}", verdicts, bad_a + bad_b)
    return {"verdicts": verdicts, "per_B": out, "planted_added": added}


def stage_nonlinear(workers: int, seeds=SEEDS_R4) -> dict:
    """N1-N4 on the MLP tasks, per group: D-slopes of sqrt(v_hat) and rho under each rule, the B-slope, and the planted
    gauge (loss and eps x PAPER_EPS) through the same statistic."""
    tasks, rules, x = ("mlp_noisy", "mlp_clean"), ("engine", "paper"), np.log2(DURATIONS_R4)
    jobs = [dict(rb=rb, rd=rd, seed=s, rule=rule, task=task, fixed=True)
            for task in tasks for rule in rules for rb in (1, 4) for rd in DURATIONS_R4 for s in seeds]
    runs = {(j["task"], j["rule"], j["rb"], j["rd"], j["seed"]): r for j, r in zip(jobs, streamed(jobs, workers))}
    s0 = seeds[0]
    gauge = [dict(rb=1, rd=rd, seed=s0, task=task, fixed=True, loss_scale=PAPER_EPS.value({"tokens": rd}),
                  eps_scale=PAPER_EPS.value({"tokens": rd})) for task in tasks for rd in DURATIONS_R4[1:]]
    planted = {(j["task"], j["rd"]): r for j, r in zip(gauge, _map(gauge, workers))}
    engine, paper = float(SCHEDULE.eps.get("tokens")), float(PAPER["eps"].get("tokens"))
    engine_b = float(SCHEDULE.eps.get("batch"))
    verdicts, out = {}, {}
    for task in tasks:
        noisy = TASKS[task].sigma > 0
        names = [g["name"] for g in _groups(*_model(1, 1, s0, task, base_eps=1.0), 1.0, 1.0, "engine")]
        for gi, name in enumerate(names):
            for rule in rules:
                for rb in (1, 4):
                    v, rho = (_slope_stats([_rows(np.stack([runs[task, rule, rb, rd, s][f"group_log2_{stat}"][:, gi]
                                                            for rd in DURATIONS_R4], 1)) for s in seeds], x)
                              for stat in ("root_v", "rho"))
                    label = _decide(v["slope"], v["se"], engine=engine, paper=paper)
                    key = f"{task} {name} {rule} B{rb}"
                    text = f"sqrt(v_hat) D-slope {_describe(v)}: {label}"
                    if noisy:
                        _gate(f"N1 {key}", v["slope"] <= K * v["se"] and paper - v["slope"] >= K * v["se"], text,
                              verdicts, _unresolved(label))
                    else:
                        print(f"  N4 {key}: {text}")
                    predicted = engine if rule == "engine" else paper
                    print(f"  N4 {key}: rho D-slope {_describe(rho)} ({_z(rho['slope'] - predicted, rho['se']):+.1f} "
                          f"SE from the rule's {predicted})")
                    out[key] = {"root_v": v, "rho": rho, "label": label}
            root_v = {("engine", rb, rd, s): runs[task, "engine", rb, rd, s]["group_log2_root_v"][:, gi]
                      for rb in (1, 4) for rd in DURATIONS_R4 for s in seeds}
            m, emp, null = batch_slope(root_v, seeds, DURATIONS_R4)
            se = max(emp, null)
            label = _decide(m, se, predicted=engine_b, zero=0.0)
            text = f"sqrt(v_hat) B-slope {m:+.4f}, SE {se:.4f} (seed {emp:.4f}, null {null:.4f}): {label}"
            if noisy:
                _gate(f"N2 {task} {name}", label == "predicted", text, verdicts, _unresolved(label))
            else:
                print(f"  N4 {task} {name}: {text}")
            base = [runs[task, "engine", 1, rd, s0]["group_log2_root_v"][0, gi] for rd in DURATIONS_R4]
            moved = base[:1] + [planted[task, rd]["group_log2_root_v"][gi] for rd in DURATIONS_R4[1:]]
            added = float(np.polyfit(x, moved, 1)[0] - np.polyfit(x, base, 1)[0])
            _gate(f"N3 {task} {name}", exact([added], PAPER_SHIFT), f"planted slope added {added:+.12f}", verdicts)
    return {"verdicts": verdicts, "slopes": out}


def _flow_constants(model, ratios: dict) -> tuple[float, float]:
    """The paper rule's rendered (steps x lr / eps, steps x (1 - beta1)) at eps x P_EPS_SCALE: (ODE*)'s total time and
    momentum rate."""
    (group,) = _groups(model, ratios, LR0, EPS0, "paper", P_EPS_SCALE)
    steps = _steps(ratios)
    return steps * group["lr"] / group["eps"], steps * (1 - group["betas"][0])


def paper_flow(seed: int, rd: int, steps: int = P_ODE_STEPS) -> float:
    """Tail population excess of (ODE*) (the linear task; the paper rule's rho -> inf, noise-free limit): bias-corrected
    heavy-ball flow on the exact population gradient (for a linear model, the sum of the training loss over the inputs
    s_i e_i is its expectation), Euler with ``steps`` steps."""
    torch.set_num_threads(1)
    spec = TASKS["linear"]
    model, ratios = _model(1, rd, seed)
    teacher = spec.teacher(model, seed)
    tau, c1 = _flow_constants(model, ratios)
    (w,) = model.parameters()
    basis = torch.diag(_scales())
    target = spec.target(teacher, basis)
    beta = 1 - c1 / steps
    nu, marks, loss = torch.zeros_like(w), {round(steps * f) for f in TAIL}, []
    for k in range(1, steps + 1):
        (y,), _ = model(None, inputs={"x": basis})
        (grad,) = torch.autograd.grad(((y - target) ** 2).sum(), [w])
        nu.mul_(beta).add_(grad, alpha=1 - beta)
        with torch.no_grad():
            w -= tau / steps * nu / (1 - beta ** k)
        if k in marks:
            loss.append(spec.excess(model, teacher))
    return float(np.mean(loss))


def stage_eps_dominant(workers: int, seeds=SEEDS_R4) -> dict:
    """P1-P3: eps x P_EPS_SCALE (rho_b >> 1), pinned transferred (lr, eps), B x1: tail-loss D-slopes per rule over the
    upper cells, and the paper rule against (ODE*)."""
    jobs = [dict(rb=1, rd=rd, seed=s, rule=rule, eps_scale=P_EPS_SCALE, fixed=True)
            for rule in ("engine", "paper") for rd in P_DURATIONS for s in seeds]
    runs = {(j["rule"], j["rd"], j["seed"]): r for j, r in zip(jobs, streamed(jobs, workers))}
    flow = dict(zip(seeds, _map([dict(seed=s, rd=P_DURATIONS[-1]) for s in seeds], workers, paper_flow)))
    rho_b = float(np.mean([runs["engine", 1, s]["log2_rho"].mean() for s in seeds]))
    upper, verdicts = P_DURATIONS[1:], {}
    log_loss = {key: np.log2(r["loss"]) for key, r in runs.items()}
    stats = {rule: _slope_stats([np.vstack([[np.log2(runs[rule, rd, s]["loss"].mean()) for rd in upper],
                                            np.stack([log_loss[rule, rd, s] for rd in upper], 1)]) for s in seeds],
                                np.log2(upper)) for rule in ("engine", "paper")}
    effective = float(SCHEDULE.lr.get("tokens") - SCHEDULE.eps.get("tokens"))
    label = _decide(stats["paper"]["slope"], stats["paper"]["se"], plateau=0.0, engine_like=effective)
    _gate("P1", label == "plateau", f"paper tail-loss D-slope {_describe(stats['paper'])}: {label} (measured log2 "
          f"rho_b {rho_b:+.2f})", verdicts, _unresolved(label))
    e = stats["engine"]
    _gate("P2", e["slope"] <= -K * e["se"], f"engine tail-loss D-slope {_describe(e)} ({_z(e['slope'], e['se']):+.1f} "
          f"SE from 0, {_z(e['slope'] - effective, e['se']):+.1f} from {effective})", verdicts)
    ratio = {rd: np.array([[np.log2(runs["paper", rd, s]["loss"].mean() / flow[s]),
                            *(log_loss["paper", rd, s] - np.log2(flow[s]))] for s in seeds]) for rd in P_DURATIONS}
    shrink = np.abs(ratio[P_DURATIONS[0]]) - np.abs(ratio[P_DURATIONS[-1]])     # (seed, mean / stream)
    m, emp, null = float(shrink[:, 0].mean()), _se(shrink[:, 0]), _split_sd(list(shrink[:, 1:])) / math.sqrt(len(seeds))
    se = max(emp, null)
    by_d = {rd: (float(r[:, 0].mean()), _se(r[:, 0])) for rd, r in ratio.items()}
    text = (f"|log2 paper / ODE*| D x1 minus D x64 {m:+.4f}, SE {se:.4f} (seed {emp:.4f}, null {null:.4f}); "
            f"log2 ratio per D {by_d}")
    _gate("P3", m >= K * se, text, verdicts, [] if abs(m) >= K * se else ["SE unresolved"])
    spread = {rule: {rd: _split_sd([log_loss[rule, rd, s] for s in seeds]) for rd in P_DURATIONS}
              for rule in ("engine", "paper")}
    print(f"  P descriptive: stream-split sd of log2 tail loss per D {spread}")
    return {"verdicts": verdicts, "stats": stats, "log2_rho_base": rho_b, "flow": flow, "log2_ratio": by_d,
            "split_sd": spread}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("controls", "design", "finite", "fixed", "all", "design_nonlinear", "joint",
                                        "nonlinear", "eps_dominant"), default="all")
    ap.add_argument("--task", choices=tuple(TASKS), default="linear", help="stage joint only")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="exact / near-deterministic checks only (< 60 s)")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.quick:
        result = {"controls": stage_controls(args.workers, seeds=SEEDS[:1]), "rho": stage_rho(args.workers)}
    else:
        stages = ("controls", "fixed", "finite") if args.stage == "all" else (args.stage,)
        result = {s: globals()[f"stage_{s}"](args.workers, **({"task": args.task} if s == "joint" else {}))
                  for s in stages}
    result["wall_s"] = time.time() - t0
    result |= {"registered": REGISTERED, "amended": AMENDED, "amended_2": AMENDED_2, "registered_r4": REGISTERED_R4,
               "amended_3": AMENDED_3}
    name = "quick" if args.quick else f"joint_{args.task}" if args.stage == "joint" else args.stage
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(result, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"wrote {path} ({result['wall_s']:.0f} s)")


if __name__ == "__main__":
    main()
