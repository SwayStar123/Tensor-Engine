"""Learning-rate-free training in angle units on the hypersphere (exploration).

With HyperP geometry and engine rules, every matrix's lr is a relative step (an angle) and the
per-group constants collapse (findings), so one scalar is left: the step angle eta. Estimators:

* "dog": Distance-over-Gradients (Ivgi et al. 2023) in angle units. Steps are normalised per
  matrix, so DoG's sum of squared gradient norms is just the step count:
      eta_t = max(r_eps, max_{s<=t} theta_s) / sqrt(t + 1),
  theta = RMS over sphere matrices of angle(W, W_0). While updates are coherent the distance grows
  with the path and eta grows geometrically; once the motion is random-walk-like (distance ~
  eta sqrt(t)) eta settles: the edge of coherence.
* "dog-momentum": momentum makes consecutive steps coherent even for pure-noise gradients: an EMA
  with coefficient beta has integrated autocorrelation time tau = (1 + beta) / (1 - beta), so a
  random walk of momentum-filtered steps has theta ~ eta sqrt(tau t). Measured at the tuned angle:
  theta_T / (eta sqrt(T)) = 5.5 (d_model 128) and 5.9 (512), vs sqrt(tau) = 6.2 for Muon's 0.95.
  So eta_t = max theta / sqrt(tau (t + 1)): the edge of coherence beyond the momentum horizon,
  with tau from the optimizer, no free constant.
* "sf-curv": schedule-free, angle from curvature feedback (the engine's `CurvatureFeedback`). The
  gradient point y moves (1 - beta) of z's step; the quadratic-model step t* = -g.s / s'Hs along the
  update direction (held-out batch, one Hessian-vector product) sets eta = c t* / (1 - beta).
  Measured: at schedule-free's tuned angle y's step is ~0.5-0.66 t* at both widths, and t* grows with
  eta, so the feedback has its fixed point there. Angle DoG until the first measurement. Schedule:
  `curv_first` (first measurement; gaps grow to `curv_every`) and `curv_rise` (max rise per
  measurement; 0 = always smooth in log space, the original controller with curv_first = curv_every).
* "curv": momentum (not schedule-free) HyperP with the engine's `CurvatureFeedback` (eta = c t*):
  does the curvature pick the level and anneal the angle by itself?
* "tuned": constant eta (5% warmup), the tuned global angle, for reference; "tuned-cosine" decays it.
* "sf-tuned" / "sf-dog": schedule-free (`EngineOptimizer(schedule_free=True)`, averaging on the
  sphere) with a constant angle, or with the DoG estimate on the z path. z takes memoryless steps
  (no momentum), so its random-walk reference is sqrt(t) (tau = 1); evaluated at the average x.

Every other parameter group gets the same eta times its engine ratio (vectors and the free
embedding take relative steps too). Model: engine transformer (RoPE, SwiGLU, RMSNorm) with HyperP's
optimizer split, TinyStories bytes.

    python -m experiments.angle_free
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch

from tensor_engine import derive_for, parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tests.models import deep_transformer
from experiments.geometry_presets import BASE, BASE_DEPTH, SEQ, batch, data

TUNED = {2.0: 2 ** -7.2, 8.0: 2 ** -7.6}      # geometry_presets.py, hyperp, fitted optima
MOMENTUM = 0.95                                 # EngineOptimizer's Muon momentum (hidden matrices)


def momentum_walk(t: int, beta: float = None) -> float:
    """RMS displacement, in units of the step angle, of t momentum-filtered steps of pure noise:
    sqrt(sum_ij beta^|i-j|) = sqrt(t tau - 2 beta (1 - beta^t) / (1 - beta)^2), tau = (1 + beta) / (1 - beta).
    ~ t for t << tau (momentum makes short paths coherent), ~ sqrt(tau t) for t >> tau."""
    beta = MOMENTUM if beta is None else beta
    tau = (1 + beta) / (1 - beta)
    return math.sqrt(t * tau - 2 * beta * (1 - beta ** t) / (1 - beta) ** 2)


def run(width: float, method: str, seed: int, steps: int, split, r_eps: float = 1e-3, eta: float | None = None,
        depth: float = 1.0, preset: str = "hyperp", curv_c: float = 0.6, curv_every: int = 100,
        sphere_average: str = "extrinsic", sf_beta: float = 0.9, curv_first: int = 100, curv_rise: float = 0.0, curv_gap: int | None = None,
        sf_r: float = 0.0, virtual_radius: bool = False):
    geometry = PRESETS[preset]
    graph = deep_transformer(modern=True)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, geometry.optimizer, geometry.gauge)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": width, "depth": depth}, BASE_DEPTH)).cuda()
    groups = param_groups(model, 1.0, 1e-12, optimizer=geometry.optimizer)
    ratio = [g["lr"] for g in groups]                   # engine lr ratio of each group (base lr 1)
    schedule_free = method.startswith("sf-")
    opt = EngineOptimizer(groups, schedule_free=schedule_free, sphere_average=sphere_average, sf_beta=sf_beta,
                          sf_r=sf_r, virtual_radius=virtual_radius)
    opt.ratios = ratio
    probe_rng = np.random.default_rng(777)
    if method in ("curv", "sf-curv"):
        from tensor_engine.torch_optim import CurvatureFeedback
        opt.lr_free, opt.eta_override, opt.t = True, None, 0   # the controller's precondition only;
        controller = CurvatureFeedback(opt, c=curv_c, every=curv_every, first=curv_first,
                                       max_rise=curv_rise or None, min_gap=curv_gap)
        opt.lr_free = False                                     # this loop sets the lr itself
    spheres = [(g["params"][0], g["params"][0].detach().clone()) for g in groups if g["sphere"]]
    if not spheres:     # no sphere (e.g. muP): angles of all matrices, for reporting only
        spheres = [(g["params"][0], g["params"][0].detach().clone()) for g in groups if g["params"][0].dim() > 1]
    rng = np.random.default_rng(seed)
    r_max, trace = r_eps, []
    for t in range(steps):
        if method == "dog":
            lr = r_max / math.sqrt(t + 1)
        elif method == "dog-momentum":
            lr = r_max / momentum_walk(t + 1)
        elif method == "sf-dog":
            lr = r_max / momentum_walk(t + 1, beta=0.0)
        elif method in ("curv", "sf-curv"):
            opt.t = t
            if t >= controller.next_at:
                x_, y_ = batch(split, probe_rng, True)
                controller.maybe_update(lambda: loss_fn(model(x_)[0], y_))
            lr = opt.eta_override if opt.eta_override is not None else                 r_max / momentum_walk(t + 1, beta=0.0 if schedule_free else None)
        elif method == "tuned-cosine":     # warmup, then cosine decay to 10%
            warm = max(1, steps // 20)
            decay = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * max(0, t - warm) / (steps - warm)))
            lr = eta * min(1.0, (t + 1) / warm) * decay
        else:
            lr = eta * min(1.0, (t + 1) / max(1, steps // 20))
        for g, r in zip(opt.param_groups, ratio):
            g["lr"] = lr * r
        tokens, targets = batch(split, rng, False)
        loss = loss_fn(model(tokens)[0], targets)
        if not torch.isfinite(loss):
            return float("nan"), trace
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():     # RMS angle from init of the sphere matrices (of z when schedule-free)
            now = [opt.state[p]["z"].view_as(p) if schedule_free else p for p, _ in spheres]
            cos = torch.stack([(q * p0).sum() / (q.norm() * p0.norm()) for q, (_, p0) in zip(now, spheres)])
            r_max = max(r_max, torch.arccos(cos.clamp(-1.0, 1.0)).pow(2).mean().sqrt().item())
        if t in (0, 50, steps // 20, steps // 10, steps // 4, steps // 2, steps - 1):
            trace.append((t, lr, r_max))
    eval_rng = np.random.default_rng(123)
    with torch.no_grad(), opt.use_average():
        ev = float(np.mean([loss_fn(model(x)[0], y).item() for x, y in (batch(split, eval_rng, True) for _ in range(8))]))
    return ev, trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="2,8")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--steps", type=int, default=488)
    ap.add_argument("--r-eps", default="1e-4,1e-3,1e-2")
    ap.add_argument("--method", default="dog-momentum")
    ap.add_argument("--tuned-log2", default=None, help="log2 angles for the tuned baseline sweep (default: TUNED; empty: none)")
    ap.add_argument("--baseline", default="tuned", choices=("tuned", "tuned-cosine", "sf-tuned"))
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--depth", type=float, default=1.0, help="depth ratio (blocks = 2 x depth)")
    ap.add_argument("--preset", default="hyperp")
    ap.add_argument("--sphere-average", default="extrinsic", choices=("extrinsic", "geodesic", "euclidean", "free"))
    ap.add_argument("--sf-beta", type=float, default=0.9)
    ap.add_argument("--virtual-radius", action="store_true", help="decay sphere angles by the virtual Euclidean radius")
    ap.add_argument("--sf-r", type=float, default=0.0, help="schedule-free polynomial average weighting t^r")
    ap.add_argument("--curv-c", default="0.6", help="comma list of c values for sf-curv")
    ap.add_argument("--curv-first", type=int, default=100, help="first curvature measurement (gaps grow to 100)")
    ap.add_argument("--curv-gap", type=int, default=None, help="min gap between measurements (default: --curv-first)")
    ap.add_argument("--curv-rise", type=float, default=0.0, help="max rise per measurement (0: always smooth)")
    args = ap.parse_args()
    split = data()
    for w in (float(x) for x in args.widths.split(",")):
        t0 = time.time()
        for k in ([float(x) for x in args.tuned_log2.split(",") if x] if args.tuned_log2 is not None else [math.log2(TUNED[w])]):
            seeds = range(args.first_seed, args.first_seed + args.seeds)
            out = [run(w, args.baseline, s, args.steps, split, eta=2 ** k, depth=args.depth, preset=args.preset,
                       sphere_average=args.sphere_average, sf_beta=args.sf_beta, sf_r=args.sf_r,
                       virtual_radius=args.virtual_radius)
                   for s in seeds]
            tuned = [o[0] for o in out]
            r_T = out[0][1][-1][2]
            print(f"{args.preset}/{args.sphere_average}/b{args.sf_beta:g}/r{args.sf_r:g}{'/vr' if args.virtual_radius else ''} d_model {int(BASE['d_model'] * w)} depth x{args.depth:g}: {args.baseline} angle 2^{k:.1f}: loss {np.median(tuned):.4f}"
                  f"   theta_T {r_T:.3f}  C = theta_T/(eta sqrt T) = {r_T / (2 ** k * math.sqrt(args.steps)):.2f}",
                  flush=True)
        for r_eps in (float(x) for x in args.r_eps.split(",") if x):
          for c in (float(x) for x in args.curv_c.split(",")) if args.method in ("sf-curv", "curv") else [0.6]:
            results = [run(w, args.method, s, args.steps, split, r_eps=r_eps, depth=args.depth, curv_c=c,
                           sphere_average=args.sphere_average, curv_first=args.curv_first, curv_rise=args.curv_rise,
                           curv_gap=args.curv_gap,
                           sf_beta=args.sf_beta, sf_r=args.sf_r, virtual_radius=args.virtual_radius)
                       for s in range(args.first_seed, args.first_seed + args.seeds)]
            losses = [r[0] for r in results]
            trace = "  ".join(f"t={t}: lr 2^{math.log2(lr):.1f} r {r:.3f}" for t, lr, r in results[0][1])
            print(f"  {args.method} r_eps {r_eps:g}" + (f" c {c:g}" if "curv" in args.method else "") + f": loss {np.median(losses):.4f}   [{trace}]   {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
