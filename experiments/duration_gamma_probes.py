"""Probes for the duration exponent of the tuned peak lr (todo P1.7; gpt-6-pro p23). (validation)

``edge``: along one run through the shipped path (`GraphModel`, `param_groups`, `EngineOptimizer`), the curvature in the
Adam update metric A = diag(lr ratio / (sqrt(v_hat) + eps)) (p23 Lemma 9), S = top and bottom eigenvalue of A^½ H A^½,
the raw lambda_max(H), the heavy-ball edge ratio r = eta_t S / b with b = 2 (1 + beta1) / (1 - beta1) (Theorem 2) and the
separation parameter eta_t S / (1 - beta1) (Lemma 8.1), on a fixed held-out batch; also S in the next step's metric (the held-out gradient folded into v), which
stays bounded where v_hat is far below the incoming gradient's square (rare bytes) and the frozen metric is not the step.
``spectrum``: the exponent q of the residual-loss-weighted spectral measure mu([0, x]) ~ x^q in that metric (Lemma 5.1).
(a) ``lanczos``: Lanczos on H~ = A^½ H A^½ (GGN and Hessian) from g~ = A^½ g gives Gauss nodes / weights of g~'s
spectral measure. R(t) = int exp(-2 lambda t) mu(d lambda) needs H~^-1 g~, which Gauss quadrature resolves poorly near 0,
so q comes from the frozen flow's squared gradient G(t) = g~' exp(-2 H~ t) g~ = -dR/dt ~ t^-(q+1), at
t = eta_peak I_s T over the given horizons; it converges once the steps exceed ~2 sqrt(2 lambda_top t_max) (reported, with
the half-steps q as a check). Gradient noise is removed by splitting each held-out batch in halves: G(g) - G((g1 - g2) / 2)
is unbiased for the population gradient's G at fixed H. Assumes a frozen metric (Lemma 6.4).
(b) ``dynamics``: L(t) = L_inf + C t^-q fitted to the held-out loss of a large-batch, small constant-lr run, t = sum of
lrs: the nonlinear flow with a moving metric, not the frozen quadratic.

    python -m experiments.duration_gamma_probes edge --steps 1000 --log2-peak -7
    python -m experiments.duration_gamma_probes spectrum --steps 1000 --log2-peak -7 --horizons 1000:-7,4000:-7.5
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

from tensor_engine import derive_for, parameterize
from tensor_engine.calculus import StepForm
from tensor_engine.geometry import PRESETS
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from experiments.geometry_presets import BASE, BASE_DEPTH
from experiments.tinystories import splits, windows

WARMUP = 0.05


def setup(preset, width, depth, seed, seq, betas=(0.9, 0.99)):
    """The shipped model and its engine groups (base lr 1: each group's lr is its ratio to the peak)."""
    geometry = PRESETS[preset]
    graph = deep_transformer(stream=geometry.stream, modern=True)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, geometry.optimizer, geometry.gauge)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": width, "depth": depth}, BASE_DEPTH), unit=geometry.unit,
                       seq_len=seq if geometry.unit else None)
    return model, param_groups(model, 1.0, 1e-12, optimizer=geometry.optimizer, base_betas=betas)


def draw(split, n, seq, rng):
    s = windows(split, n, seq, rng, device="cpu")
    return s[:, :-1], s[:, 1:]


def schedule(kind, t, T):
    warm = max(1, round(WARMUP * T))
    u = max(0, t - warm) / max(1, T - warm)
    decay = {"cosine": 0.5 * (1 + math.cos(math.pi * u)), "linear": 1 - u, "constant": 1.0}[kind]
    return min(1.0, (t + 1) / warm) * decay


def adam_metric(opt, ratios, fold=None):
    """(params, diagonal of A per param, beta1, names of groups left out) of the plain Adam groups (other groups are
    excluded): A = lr ratio / (sqrt(v_hat) + eps), v_hat bias-corrected as the last step did, or with ``fold`` (a
    gradient per param) folded in as the next step would. A = 0 where v_hat = 0: a coordinate whose gradient has
    always been exactly 0 has never moved, and its first step is a sign step, not the frozen metric's."""
    params, diag, beta1, excluded = [], [], set(), []
    for group, ratio in zip(opt.param_groups, ratios):
        plain = (group["transform"].step_form is StepForm.ADAM and not group["sphere"] and group["step"] == "raw"
                 and group["constraint"] is None and not group["weight_decay"])
        if not plain:
            excluded.append(group.get("name", "?"))
            continue
        b2 = group["betas"][1]
        for p in group["params"]:
            state = opt.state[p]
            members = state.get("members", [state])
            if not all("v" in m for m in members):
                raise ValueError(f"group {group.get('name')!r} has taken no step: Adam's metric is undefined")
            (product,) = {m["v_beta_product"] for m in members}
            v = torch.stack([m["v"] for m in members]).reshape(p.shape)
            if fold is not None:
                v, product = b2 * v + (1 - b2) * fold[len(params)] ** 2, b2 * product
            root = (v / (1 - product)).sqrt()
            params.append(p)
            diag.append(torch.where(v > 0, ratio / (root + group["eps"]), 0.0))
        beta1.add(group["betas"][0])
    if len(beta1) != 1:
        raise ValueError(f"Adam groups with beta1 {sorted(beta1)}: no single heavy-ball edge")
    return params, diag, beta1.pop(), excluded


def curvature(logits_fn, targets, params, diag, kind):
    """(v -> A^½ C A^½ v on flat vectors, flat A^½ g) for C the Hessian or the GGN of the mean cross-entropy."""
    logits = logits_fn()
    flat_logits = logits.reshape(-1, logits.shape[-1])
    loss = F.cross_entropy(flat_logits, targets.reshape(-1))
    grads = torch.autograd.grad(loss, params, create_graph=True)
    root = torch.cat([a.reshape(-1) for a in diag]).sqrt()
    shapes = [p.shape for p in params]

    def split(v):
        return [c.reshape(s) for c, s in zip(torch.split(v, [math.prod(s) for s in shapes]), shapes)]

    if kind == "ggn":
        probs = flat_logits.softmax(-1).detach()
        dummy = torch.zeros_like(logits, requires_grad=True)
        transposed = torch.autograd.grad(logits, params, dummy, create_graph=True)

    def apply(v):
        vs = split(root * v.to(root.dtype))
        if kind == "hessian":
            out = torch.autograd.grad(grads, params, vs, retain_graph=True)
        else:
            jv = torch.autograd.grad(transposed, dummy, vs, retain_graph=True)[0].reshape(probs.shape)
            hjv = (probs * jv - probs * (probs * jv).sum(-1, keepdim=True)) / probs.shape[0]
            out = torch.autograd.grad(logits, params, hjv.reshape(logits.shape), retain_graph=True)
        return root * torch.cat([o.reshape(-1) for o in out]).detach()

    return apply, root * torch.cat([g.reshape(-1) for g in grads]).detach()


def scaled_grad(logits, targets, params, diag):
    """Flat A^½ g of the mean cross-entropy."""
    grads = torch.autograd.grad(loss_fn([logits], targets), params)
    return torch.cat([(a.sqrt() * g).reshape(-1) for a, g in zip(diag, grads)])


def lanczos(apply, start, k):
    """(alphas, betas) of k Lanczos steps on the symmetric operator from ``start``, fully reorthogonalised (fewer at an
    invariant subspace); any leading m steps are the m-step run."""
    basis = torch.zeros(k, start.numel(), dtype=torch.float64)
    basis[0] = start.double() / start.norm()
    alphas, betas = [], []
    for j in range(k):
        w = apply(basis[j]).double()
        alphas.append(float(w @ basis[j]))
        for _ in range(2):
            w -= basis[:j + 1].T @ (basis[:j + 1] @ w)
        beta = float(w.norm())
        if j + 1 == k or beta < 1e-10 * max(1.0, max(abs(a) for a in alphas)):
            return np.array(alphas), np.array(betas)
        betas.append(beta)
        basis[j + 1] = w / beta


def gauss(alphas, betas, m=None):
    """Gauss quadrature (nodes, weights summing to 1) of the start vector's spectral measure from the first m steps."""
    m = m or len(alphas)
    nodes, vectors = np.linalg.eigh(np.diag(alphas[:m]) + np.diag(betas[:m - 1], 1) + np.diag(betas[:m - 1], -1))
    return nodes, vectors[0] ** 2


def extremes(apply, n, k, seed=0):
    """(top, bottom) eigenvalue of the operator from Lanczos with a random start."""
    nodes, _ = gauss(*lanczos(apply, torch.randn(n, generator=torch.Generator().manual_seed(seed)), k))
    return float(nodes[-1]), float(nodes[0])


def gradient_decay(nodes, weights, norm2, ts):
    """(G(t) = |g~|^2 sum_j w_j exp(-2 lambda_j t) = -dR/dt over ``ts`` from the nonnegative nodes, the gradient-energy
    share on negative nodes, left out: they grow under the flow and carry no decaying bias)."""
    keep = nodes >= 0
    return np.exp(-2 * np.outer(ts, nodes[keep])) @ weights[keep] * norm2, float(weights[~keep].sum())


def slope_q(ts, G):
    """(q = -d log G / d log t - 1 by least squares over ``ts``, local q between consecutive horizons); None where
    G <= 0."""
    if np.any(G <= 0):
        return None, None
    x, y = np.log(ts), np.log(G)
    return float(-np.polyfit(x, y, 1)[0] - 1), [float(v) - 1 for v in -np.diff(y) / np.diff(x)]


def spectral_q(apply, g, noise, ts, k):
    """q from Lanczos on g (and on the noise-only vector, subtracted), with the k/2-step q as a convergence check."""
    steps = lanczos(apply, g, k)
    G, negative = gradient_decay(*gauss(*steps), float(g @ g), ts)
    G_half = gradient_decay(*gauss(*steps, len(steps[0]) // 2), float(g @ g), ts)[0]
    G_noise = gradient_decay(*gauss(*lanczos(apply, noise, k)), float(noise @ noise), ts)[0]
    q, local = slope_q(ts, G)
    q_clean, local_clean = slope_q(ts, G - G_noise)
    top = float(gauss(*steps)[0][-1])
    return {"q": q, "q_half_steps": slope_q(ts, G_half)[0], "q_debiased": q_clean, "local_q": local,
            "local_q_debiased": local_clean, "G": G.tolist(), "G_noise": G_noise.tolist(), "negative_share": negative,
            "lambda_top": top, "steps_needed": math.ceil(2 * math.sqrt(2 * max(top, 0) * ts[-1])),
            "steps": len(steps[0])}


def fit_power(t, L, grid=np.arange(0.05, 4.0, 0.002)):
    """Fit L = L_inf + C t^-q (C > 0) by profiling q: (q, L_inf, C, 95% profile interval, assuming iid residuals)."""
    t, L = np.asarray(t, float), np.asarray(L, float)
    fits = []
    for q in grid:
        X = np.stack([np.ones_like(t), t ** -q], 1)
        coef, *_ = np.linalg.lstsq(X, L, rcond=None)
        fits.append((float(((X @ coef - L) ** 2).sum()) if coef[1] > 0 else np.inf, q, *coef))
    sse = np.array([f[0] for f in fits])
    best = fits[int(sse.argmin())]
    inside = grid[len(t) * np.log(sse / best[0]) <= stats.chi2.ppf(0.95, 1)]
    return {"q": float(best[1]), "L_inf": float(best[2]), "C": float(best[3]),
            "ci95": [float(inside.min()), float(inside.max())], "edge_of_grid": bool(best[1] in (grid[0], grid[-1]))}


def mean_ci(values):
    v = np.asarray([x for x in values if x is not None], float)
    if len(v) < 2:
        return {"mean": float(v.mean()) if len(v) else None, "ci95": None, "n": len(v)}
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
    return {"mean": float(v.mean()), "ci95": [float(v.mean() - half), float(v.mean() + half)], "n": len(v)}


def train(args, peak, checkpoints, measure, batch=None, kind=None):
    """Run the shipped optimizer for args.steps steps of the schedule; call measure(step, model, opt, ratios, eta_next,
    lr_time) after the given numbers of steps."""
    split = splits(((False, 0.9), (True, 1.0)))
    model, groups = setup(args.preset, args.width, args.depth, args.seed, args.seq)
    ratios = [g["lr"] for g in groups]
    opt = EngineOptimizer(groups)
    rng, lr_time, out = np.random.default_rng(args.seed), 0.0, []
    kind = kind or args.schedule
    for t in range(args.steps + 1):
        eta = peak * schedule(kind, t, args.steps)
        if t in checkpoints:
            out.append(measure(t, model, opt, ratios, eta, lr_time, split))
        if t == args.steps:
            return out
        for g, r in zip(opt.param_groups, ratios):
            g["lr"] = eta * r
        x, y = draw(split[False], batch or args.batch, args.seq, rng)
        loss = loss_fn(model(x)[0], y)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss {loss.item()} at step {t}")
        opt.zero_grad()
        loss.backward()
        opt.step()
        lr_time += eta


def emit(args, record):
    line = json.dumps(record)
    print(line, flush=True)
    if args.out:
        with open(args.out, "a") as f:
            f.write(line + "\n")


def edge(args):
    T, peak = args.steps, 2 ** args.log2_peak
    checkpoints = {int(round(s)) for s in np.geomspace(1, T, 16)} | {T * i // 16 for i in range(1, 17)}
    held = None

    def measure(t, model, opt, ratios, eta, lr_time, split):
        nonlocal held
        start = time.time()
        held = held or draw(split[True], args.heldout, args.seq, np.random.default_rng(456))
        params, diag, beta1, excluded = adam_metric(opt, ratios)
        loss = loss_fn(model(held[0])[0], held[1])
        grads = torch.autograd.grad(loss, params)
        diag_next = adam_metric(opt, ratios, fold=grads)[1]
        n = sum(p.numel() for p in params)

        def S(d):
            return extremes(curvature(lambda: model(held[0])[0][0], held[1], params, d, "hessian")[0], n, args.lanczos)

        (top, bottom), (top_next, bottom_next) = S(diag), S(diag_next)
        b = 2 * (1 + beta1) / (1 - beta1)
        emit(args, {"probe": "edge", "preset": args.preset, "width": args.width, "depth": args.depth, "seed": args.seed,
                    "schedule": args.schedule, "steps": T, "log2_peak": args.log2_peak, "step": t, "eta": eta,
                    "heldout_loss": loss.item(), "S_pre_max": top, "S_pre_min": bottom,
                    "S_pre_next_max": top_next, "S_pre_next_min": bottom_next,
                    "lambda_max_raw": S([torch.ones_like(a) for a in diag])[0],
                    "b": b, "r": eta * top / b, "r_next": eta * top_next / b, "separation": eta * top / (1 - beta1),
                    "unmoved": int(sum((a == 0).sum() for a in diag)),
                    "unmoved_touched": int(sum(((a == 0) & (g != 0)).sum() for a, g in zip(diag, grads))),
                    "excluded_groups": excluded, "seconds": round(time.time() - start, 2)})

    train(args, peak, checkpoints, measure)


def horizons(text, kind):
    """t = eta_peak I_s T for each 'T:log2_peak' (I_s: the schedule's mean over T steps)."""
    pairs = [(int(a), float(b)) for a, b in (h.split(":") for h in text.split(","))]
    return np.array([2 ** k * T * np.mean([schedule(kind, s, T) for s in range(T)]) for T, k in sorted(pairs)])


def spectrum_lanczos(args):
    ts = horizons(args.horizons, args.schedule)
    checkpoints = {int(c) for c in args.checkpoints.split(",")}

    def measure(t, model, opt, ratios, eta, lr_time, split):
        params, diag, _, excluded = adam_metric(opt, ratios)
        rng = np.random.default_rng(789)
        for kind in ("ggn", "hessian"):
            start, per_batch = time.time(), []
            for _ in range(args.samples):
                x, y = draw(split[True], args.heldout, args.seq, rng)
                apply, g = curvature(lambda: model(x)[0][0], y, params, diag, kind)
                h = args.heldout // 2
                halves = [scaled_grad(model(x[s])[0][0], y[s], params, diag) for s in (slice(0, h), slice(h, None))]
                per_batch.append(spectral_q(apply, g, (halves[0] - halves[1]) / 2, ts, args.lanczos))
            emit(args, {"probe": "spectrum_lanczos", "curvature": kind, "preset": args.preset, "width": args.width,
                        "depth": args.depth, "seed": args.seed, "schedule": args.schedule, "steps": args.steps,
                        "log2_peak": args.log2_peak, "step": t, "t": ts.tolist(),
                        "q": mean_ci([b["q"] for b in per_batch]),
                        "q_debiased": mean_ci([b["q_debiased"] for b in per_batch]),
                        "batches": per_batch, "excluded_groups": excluded,
                        "seconds": round(time.time() - start, 2)})

    train(args, 2 ** args.log2_peak, checkpoints, measure)


def spectrum_dynamics(args):
    ts = horizons(args.horizons, args.schedule)
    peak = 2 ** args.log2_peak * args.lr_factor
    records, held = [], draw(splits(((False, 0.9), (True, 1.0)))[True], args.heldout, args.seq,
                             np.random.default_rng(456))

    def measure(t, model, opt, ratios, eta, lr_time, split):
        with torch.no_grad():
            records.append((lr_time, loss_fn(model(held[0])[0], held[1]).item()))

    start = time.time()
    train(args, peak, {int(round(s)) for s in np.geomspace(1, args.steps, 48)}, measure,
          batch=args.batch * args.batch_factor, kind="constant")
    t, L = np.array(records).T
    window = (t >= ts[0]) & (t <= ts[-1])
    emit(args, {"probe": "spectrum_dynamics", "preset": args.preset, "width": args.width, "depth": args.depth,
                "seed": args.seed, "lr": peak, "batch": args.batch * args.batch_factor, "steps": args.steps,
                "window": [float(ts[0]), float(ts[-1])], "covered": [float(t.min()), float(t.max())],
                "fit_window": fit_power(t[window], L[window]) if window.sum() >= 4 else None,
                "fit_all": fit_power(t[1:], L[1:]), "trajectory": records, "seconds": round(time.time() - start, 1)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe", choices=("edge", "spectrum"))
    ap.add_argument("--preset", default="mup")
    ap.add_argument("--width", type=float, default=0.5)
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--seq", type=int, default=32)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--schedule", default="cosine", choices=("cosine", "linear", "constant"))
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--log2-peak", type=float, default=-7.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--heldout", type=int, default=64)
    ap.add_argument("--lanczos", type=int, default=32, help="Lanczos steps (spectrum: >= its reported steps_needed)")
    ap.add_argument("--estimator", default="both", choices=("lanczos", "dynamics", "both"))
    ap.add_argument("--checkpoints", default="1,50,100", help="spectrum: steps at which to measure")
    ap.add_argument("--horizons", default="1000:-7", help="spectrum: T:log2_tuned_peak,... (the q window)")
    ap.add_argument("--samples", type=int, default=4, help="spectrum: held-out batches per checkpoint")
    ap.add_argument("--lr-factor", type=float, default=1 / 8, help="dynamics: constant lr / peak")
    ap.add_argument("--batch-factor", type=int, default=16, help="dynamics: batch / --batch")
    ap.add_argument("--out", default=None, help="append json lines here")
    ap.add_argument("--threads", type=int, default=1, help="torch threads (more oversubscribe a shared CPU)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.probe == "edge":
        edge(args)
    if args.probe == "spectrum" and args.estimator != "dynamics":
        spectrum_lanczos(args)
    if args.probe == "spectrum" and args.estimator != "lanczos":
        spectrum_dynamics(args)


if __name__ == "__main__":
    main()
