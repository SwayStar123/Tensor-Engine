"""Probes for the duration exponent of the tuned peak lr (todo P1.7; gpt-6-pro p23), on the sweep's run
(experiments/duration_gamma.py: model, data, schedule). (validation)

``edge``: S = lambda_max(A^½ H A^½) in the Adam step metric A (p23 Lemma 9) on a held-out batch and the heavy-ball
edge ratio r = eta_t S / b, b = 2 (1 + beta1) / (1 - beta1) (Theorem 2); also in the next step's metric.
``spectrum --estimator lanczos``: q of the residual-weighted measure mu([0, x]) ~ x^q (Lemma 5.1) from Gauss quadrature
of G(t) = g~' exp(-2 H~ t) g~ = -dR/dt ~ t^-(q+1) (R itself needs H~^-1 g~, which quadrature resolves poorly near 0),
with the held-out halves' noise subtracted; frozen metric (Lemma 6.4).
``spectrum --estimator dynamics``: L = L_inf + C t^-q fitted to a constant-lr run (--lr-factor x peak)
at batch --batch-factor x batch (nonlinear flow; low noise only when the batch factor is large).

    python -m experiments.duration_gamma_probes edge --steps 1000 --log2-peak -7
    python -m experiments.duration_gamma_probes spectrum --steps 1000 --log2-peak -7 --lanczos 256 --heldout 512
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install
from experiments.duration_gamma import KEY, _data, eta_at, train
from experiments.duration_stats import ENDPOINT, LEVEL, gamma_of_q
from tensor_engine.ratio_form import executes_adam_update
from tensor_engine.torch_model import loss_fn

EARLY_STOP = 1e-10      # heuristic: Lanczos stops when beta < EARLY_STOP * max(1, max |alpha|) (an invariant subspace)
STEPS_NEEDED = 2        # heuristic: G converges once steps >= STEPS_NEEDED * sqrt(2 lambda_top t_max)
RITZ_TOL = 1e-2         # heuristic: a top Ritz value is converged when its residual bound is <= RITZ_TOL * it
Q_TOL = 0.05            # heuristic: q is converged when it moves by < Q_TOL from half the steps
BOUND = "principal-submatrix lower bound: excluded groups and unmoved coordinates are left out of the operator"


def plain_adam(group):
    """Whether the group's step is torch's Adam in a fixed diagonal metric (no sphere, constraint or decay)."""
    return (executes_adam_update(group["transform"]) and not group["sphere"] and group["step"] == "raw"
            and group["constraint"] is None and not group["weight_decay"])


def adam_metric(opt, ratios, fold=None):
    """(params, diag A per param, beta1, parameter counts) of the plain Adam groups: A = lr ratio / (sqrt(v_hat) + eps),
    v_hat as the last step used it, or with ``fold`` (a gradient per param) folded in as the next step would. A = 0
    where v_hat = 0: a coordinate that has never moved, whose first step is a sign step, not the frozen metric's."""
    params, diag, beta1, excluded = [], [], set(), []
    for group, ratio in zip(opt.param_groups, ratios):
        if not plain_adam(group):
            excluded.append(group)
            continue
        b2 = group["betas"][1]
        for p in group["params"]:
            members = opt.state[p].get("members", [opt.state[p]])
            if not all("v" in m for m in members):
                raise ValueError(f"group {group.get('name')!r} has taken no step: Adam's metric is undefined")
            (product,) = {m["v_beta_product"] for m in members}
            v = torch.stack([m["v"] for m in members]).reshape(p.shape)
            if fold is not None:
                v, product = b2 * v + (1 - b2) * fold[len(params)] ** 2, b2 * product
            params.append(p)
            diag.append(torch.where(v > 0, ratio / ((v / (1 - product)).sqrt() + group["eps"]), 0.0))
        beta1.add(group["betas"][0])
    if not params:
        raise ValueError(f"no plain Adam group (excluded: {[g.get('name') for g in excluded]})")
    if len(beta1) != 1:
        raise ValueError(f"Adam groups with beta1 {sorted(beta1)}: no single heavy-ball edge")
    counts = {"included_params": sum(p.numel() for p in params),
              "excluded_params": sum(p.numel() for g in excluded for p in g["params"]),
              "excluded_groups": [g.get("name", "?") for g in excluded]}
    return params, diag, beta1.pop(), counts


def curvature(logits_fn, targets, params, diag, kind):
    """v -> A^½ C A^½ v on flat vectors, for C the Hessian or the GGN of the mean cross-entropy."""
    logits = logits_fn()
    flat_logits = logits.reshape(-1, logits.shape[-1])
    root = torch.cat([a.reshape(-1) for a in diag]).sqrt()
    shapes = [p.shape for p in params]
    if kind == "hessian":
        grads = torch.autograd.grad(F.cross_entropy(flat_logits, targets.reshape(-1)), params, create_graph=True)
    else:
        probs = flat_logits.softmax(-1).detach()
        dummy = torch.zeros_like(logits, requires_grad=True)
        transposed = torch.autograd.grad(logits, params, dummy, create_graph=True)

    def apply(v):
        chunks = torch.split(root * v.to(root.dtype), [math.prod(s) for s in shapes])
        vs = [c.reshape(s) for c, s in zip(chunks, shapes)]
        if kind == "hessian":
            out = torch.autograd.grad(grads, params, vs, retain_graph=True)
        else:
            jv = torch.autograd.grad(transposed, dummy, vs, retain_graph=True)[0].reshape(probs.shape)
            hjv = (probs * jv - probs * (probs * jv).sum(-1, keepdim=True)) / probs.shape[0]
            out = torch.autograd.grad(logits, params, hjv.reshape(logits.shape), retain_graph=True)
        return root * torch.cat([o.reshape(-1) for o in out]).detach()

    return apply


def half_gradients(model, x, y, params, diag):
    """Flat A^½ g of each half of the batch (their mean is the batch's)."""
    if len(x) % 2:
        raise ValueError(f"held-out batch of {len(x)} windows: the noise estimate needs equal halves")
    h = len(x) // 2
    return [torch.cat([(a.sqrt() * g).reshape(-1) for a, g in zip(diag, torch.autograd.grad(
        loss_fn(model(x[s])[0], y[s]), params))]) for s in (slice(0, h), slice(h, None))]


def lanczos(apply, start, k):
    """(alphas, betas) of up to k Lanczos steps from ``start``, fully reorthogonalised; betas[j] follows step j, so the
    last is the residual norm; any leading m steps are the m-step run."""
    basis = torch.zeros(k, start.numel(), dtype=torch.float64)
    basis[0] = start.double() / start.norm()
    alphas, betas = [], []
    for j in range(k):
        w = apply(basis[j]).double()
        alphas.append(float(w @ basis[j]))
        for _ in range(2):
            w -= basis[:j + 1].T @ (basis[:j + 1] @ w)
        betas.append(float(w.norm()))
        if j + 1 == k or betas[-1] < EARLY_STOP * max(1.0, max(abs(a) for a in alphas)):
            return np.array(alphas), np.array(betas)
        basis[j + 1] = w / betas[-1]


def gauss(alphas, betas, m=None):
    """(nodes, weights summing to 1, Ritz residual bounds beta_m |last eigenvector component|) of the start vector's
    spectral measure from the first m steps."""
    m = m or len(alphas)
    nodes, vectors = np.linalg.eigh(np.diag(alphas[:m]) + np.diag(betas[:m - 1], 1) + np.diag(betas[:m - 1], -1))
    return nodes, vectors[0] ** 2, betas[m - 1] * np.abs(vectors[-1])


def top_eigenvalue(apply, n, k):
    """Top Ritz value and its residual bound from two random starts, and whether both are converged and agree."""
    runs = [gauss(*lanczos(apply, torch.randn(n, generator=torch.Generator().manual_seed(s)), k)) for s in (0, 1)]
    tops, residuals = [float(r[0][-1]) for r in runs], [float(r[2][-1]) for r in runs]
    converged = all(res <= RITZ_TOL * abs(top) for top, res in zip(tops, residuals))
    return {"values": tops, "residuals": residuals,
            "converged": converged and abs(tops[0] - tops[1]) <= RITZ_TOL * max(map(abs, tops))}


def gradient_decay(nodes, weights, norm2, ts):
    """(G(t) = |v|^2 sum_j w_j exp(-2 lambda_j t) over ``ts``, share of |v|^2 on negative nodes: left out, they grow
    under the flow and carry no decaying bias)."""
    keep = nodes >= 0
    return np.exp(-2 * np.outer(ts, nodes[keep])) @ weights[keep] * norm2, float(weights[~keep].sum())


def slope_q(ts, G):
    """q = -d log G / d log t - 1 by least squares over ``ts``; None where G <= 0."""
    if len(ts) < 2:
        raise ValueError(f"{len(ts)} horizon(s): a slope needs at least 2")
    return None if np.any(G <= 0) else float(-np.polyfit(np.log(ts), np.log(G), 1)[0] - 1)


def decay(apply, v, ts, k):
    """(G over ``ts``, G from the first half of the steps, negative share, top node) of v's quadrature (0 for v = 0)."""
    if not v.any():
        return 0 * ts, 0 * ts, 0.0, 0.0
    steps = lanczos(apply, v, k)
    nodes, weights, _ = gauss(*steps)
    G, negative = gradient_decay(nodes, weights, float(v @ v), ts)
    return G, gradient_decay(*gauss(*steps, len(steps[0]) // 2)[:2], float(v @ v), ts)[0], negative, nodes[-1]


def spectral_q(apply, g, noise, ts, k):
    """q from Lanczos on g, debiased by subtracting the noise-only vector's G (unbiased when the curvature batch is
    independent of g's); half-steps values check convergence."""
    G, G_half, negative, top = decay(apply, g, ts, k)
    N, N_half, _, noise_top = decay(apply, noise, ts, k)
    q, q_half, q_clean, q_clean_half = (slope_q(ts, x) for x in (G, G_half, G - N, G_half - N_half))
    needed = math.ceil(STEPS_NEEDED * math.sqrt(2 * max(top, noise_top, 0) * ts[-1]))
    pairs = ((q, q_half), (q_clean, q_clean_half))
    stable = all(a is not None and b is not None and abs(a - b) < Q_TOL for a, b in pairs)
    return {"q": q, "q_half_steps": q_half, "q_debiased": q_clean, "q_debiased_half_steps": q_clean_half,
            "noise_share": float(N[-1] / G[-1]) if G[-1] > 0 else None, "negative_share": negative,
            "lambda_top": float(max(top, noise_top)), "steps_needed": needed, "steps": k,
            "converged": k >= needed and stable}


def fit_power(t, L, grid=np.arange(0.05, 4.0, 0.002)):
    """Least-squares L = L_inf + C t^-q (C > 0) profiled over q; no interval (trajectory residuals are autocorrelated:
    uncertainty comes from seeds)."""
    t, L = np.asarray(t, float), np.asarray(L, float)
    best = None
    for q in grid:
        X = np.stack([np.ones_like(t), t ** -q], 1)
        coef, *_ = np.linalg.lstsq(X, L, rcond=None)
        sse = float(((X @ coef - L) ** 2).sum())
        if coef[1] > 0 and (best is None or sse < best[0]):
            best = (sse, q, *coef)
    if best is None:
        return {"q": None, "reason": "no decaying fit (C <= 0 for every q)"}
    return {"q": float(best[1]), "L_inf": float(best[2]), "C": float(best[3]),
            "edge_of_grid": bool(best[1] in (grid[0], grid[-1]))}


def mean_ci(values):
    """Mean and t-interval over batches; None if any batch has no q (dropping them would bias the mean)."""
    v = [x for x in values if x is not None]
    dropped = len(values) - len(v)
    if dropped or len(v) < 2:
        return {"mean": None, "ci95": None, "n": len(v), "dropped": dropped}
    half = stats.t.ppf(0.975, len(v) - 1) * np.std(v, ddof=1) / math.sqrt(len(v))
    mean = float(np.mean(v))
    return {"mean": mean, "ci95": [mean - half, mean + half], "n": len(v), "dropped": 0}


def key_of(args, **changes):
    return {**{k: getattr(args, k) for k in KEY}, **changes}


def run(key, checkpoints, measure):
    """The sweep's run with measure(t, model, opt, ratios, eta, lr_time) before step t in ``checkpoints`` (and at T)."""
    lr_time = 0.0

    def hook(t, model, opt, ratios, eta):
        nonlocal lr_time
        if t in checkpoints:
            measure(t, model, opt, ratios, eta, lr_time)
        lr_time += eta

    if not np.isfinite(train(key, hook)["val"]):
        raise FloatingPointError(f"run {key} diverged")


def horizons(text, kind):
    """t = summed sweep lr over T steps (= eta_peak I_s T) for each 'T:log2_tuned_peak'."""
    pairs = sorted((int(a), float(b)) for a, b in (h.split(":") for h in text.split(",")))
    ts = np.array([sum(eta_at({"steps": T, "schedule": kind, "log2_peak": k}, s) for s in range(T)) for T, k in pairs])
    if len(ts) < 2:
        raise ValueError(f"--horizons {text!r}: q needs at least 2 horizons")
    return ts


def emit(args, probe, record):
    line = json.dumps({"probe": probe, **key_of(args), **record})
    print(line, flush=True)
    if args.out:                    # one O_APPEND write per record: parallel probes never interleave lines
        fd = os.open(args.out, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, (line + "\n").encode())
        finally:
            os.close(fd)


def edge(args):
    T = args.steps
    checkpoints = {int(round(s)) for s in np.geomspace(1, T, 16)} | {T * i // 16 for i in range(1, 17)}
    tokens = _data(args.seq, 1, args.heldout)[1]["val"][0]
    x, y = tokens[:, :-1], tokens[:, 1:]

    def measure(t, model, opt, ratios, eta, lr_time):
        start = time.time()
        params, diag, beta1, counts = adam_metric(opt, ratios)
        loss = loss_fn(model(x)[0], y)
        grads = torch.autograd.grad(loss, params)
        b = 2 * (1 + beta1) / (1 - beta1)
        record = {"step": t, "eta": eta, "heldout_loss": loss.item(), "b": b}
        for name, d in (("", diag), ("_next", adam_metric(opt, ratios, fold=grads)[1])):
            apply = curvature(lambda: model(x)[0][0], y, params, d, "hessian")
            S = top_eigenvalue(apply, counts["included_params"], args.lanczos)
            record |= {f"S_pre{name}": S, f"r{name}": eta * max(S["values"]) / b}
        emit(args, "edge", record | counts | {
            "unmoved": int(sum((a == 0).sum() for a in diag)),
            "unmoved_touched": int(sum(((a == 0) & (g != 0)).sum() for a, g in zip(diag, grads))),
            "bound": BOUND, "seconds": round(time.time() - start, 2)})

    run(key_of(args), checkpoints, measure)


def spectrum_lanczos(args):
    ts = horizons(args.horizons, args.schedule)
    batches = _data(args.seq, 2 * args.samples, args.heldout)[1]["val"]

    def measure(t, model, opt, ratios, eta, lr_time):
        params, diag, _, counts = adam_metric(opt, ratios)
        for kind in ("ggn", "hessian"):         # the same held-out batches for both: paired
            start, per_batch = time.time(), []
            for curv, grad in zip(batches[::2], batches[1::2]):    # independent: the noise subtraction needs it
                apply = curvature(lambda: model(curv[:, :-1])[0][0], curv[:, 1:], params, diag, kind)
                h0, h1 = half_gradients(model, grad[:, :-1], grad[:, 1:], params, diag)
                result = spectral_q(apply, (h0 + h1) / 2, (h0 - h1) / 2, ts, args.lanczos)
                touched = torch.cat([(a == 0).reshape(-1) for a in diag]) & (h0 + h1 != 0)
                per_batch.append(result | {"unmoved_touched": int(touched.sum())})
            emit(args, "spectrum_lanczos", counts | {
                "curvature": kind, "step": t, "t": ts.tolist(), "q": mean_ci([b["q"] for b in per_batch]),
                "q_debiased": mean_ci([b["q_debiased"] for b in per_batch]),
                "converged": all(b["converged"] for b in per_batch), "batches": per_batch,
                "unmoved": int(sum((a == 0).sum() for a in diag)), "bound": BOUND,
                "seconds": round(time.time() - start, 2)})

    run(key_of(args), {int(c) for c in args.checkpoints.split(",")}, measure)


def spectrum_dynamics(args):
    ts = horizons(args.horizons, args.schedule)
    tokens = _data(args.seq, 1, args.heldout)[1]["val"][0]
    key = key_of(args, schedule="constant", batch=args.batch * args.batch_factor,
                 log2_peak=args.log2_peak + math.log2(args.lr_factor))
    records = []

    def measure(t, model, opt, ratios, eta, lr_time):
        with torch.no_grad():
            records.append((lr_time, loss_fn(model(tokens[:, :-1])[0], tokens[:, 1:]).item()))

    start = time.time()
    run(key, {int(round(s)) for s in np.geomspace(1, args.steps, 128)}, measure)
    t, L = np.array(records).T
    if t.max() < ts[-1]:
        raise ValueError(f"trajectory reaches lr time {t.max():.3g} < the last horizon's {ts[-1]:.3g}: run more --steps")
    window = (t >= ts[0]) & (t <= ts[-1])
    if window.sum() < 4:
        raise ValueError(f"{window.sum()} trajectory points in the window {ts[0]:.3g}..{ts[-1]:.3g} (covered up to "
                         f"{t.max():.3g}): run more --steps")
    emit(args, "spectrum_dynamics", {
        "run": key, "window": [float(ts[0]), float(ts[-1])], "fit": fit_power(t[window], L[window]),
        "trajectory": records, "seconds": round(time.time() - start, 1)})


def on_window(record, points=32):
    """A dynamics record's loss on log-spaced lr times across its window (log-time interpolation)."""
    t, L = np.array(record["trajectory"]).T
    return np.interp(np.log(np.geomspace(*record["window"], points)), np.log(t), L)


def summary(args):
    """Across seeds, per dynamics run (``--out``: comma-separated files): q's t interval and p23 Theorem 5's gamma over it
    for every schedule. The window is the sweep's own lr time, t = 2^k I_s T at the tuned peaks k of --horizons. Then the
    collapse check: Theorem 5's q is a property of the flow, so runs at other lrs or batches must give the same seed-mean
    L(t); each pair's largest gap over the window is printed against the first run's drop across it."""
    groups = {}
    for path in args.out.split(","):
        with open(path) as f:
            for r in map(json.loads, f):
                if r["probe"] == "spectrum_dynamics" and r["fit"]["q"] is not None:
                    run = {k: v for k, v in r["run"].items() if k != "seed"}
                    groups.setdefault(json.dumps({**run, "window": r["window"]}), []).append(r)
    curves = {}
    for key, rows in groups.items():
        qs = np.array([r["fit"]["q"] for r in rows])
        curves[key] = (rows[0]["window"], np.mean([on_window(r) for r in rows], 0))
        if len(qs) < 3:
            print(f"{key}: q per seed {np.round(qs, 3).tolist()} ({len(qs)} seeds < 3, no interval)")
            continue
        half = stats.t.ppf(1 - LEVEL / 2, len(qs) - 1) * qs.std(ddof=1) / np.sqrt(len(qs))
        lo, hi = qs.mean() - half, qs.mean() + half
        print(f"{key}\n  q per seed {np.round(qs, 3).tolist()}: {qs.mean():.3f} [{lo:.3f}, {hi:.3f}] ({len(qs)} seeds, "
              "t interval)\n  Theorem 5 gamma over the q interval: "
              + ", ".join(f"{name} [{gamma_of_q(lo, p):.3f}, {gamma_of_q(hi, p):.3f}]" for name, p in ENDPOINT.items()))
    label = lambda key: "log2 lr {log2_peak}, batch {batch}".format(**json.loads(key))
    keys = list(curves)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            (wa, La), (wb, Lb) = curves[a], curves[b]
            if wa == wb:
                print(f"collapse {label(a)} vs {label(b)}: max |dL| {np.abs(La - Lb).max():.4f} against a drop of "
                      f"{La[0] - La[-1]:.4f} across the window")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe", choices=("edge", "spectrum", "summary"))
    for name, default in (("preset", "mup"), ("width", 0.5), ("depth", 0.5), ("seq", 32), ("batch", 16),
                          ("steps", 1000), ("log2-peak", -7.0), ("seed", 0)):
        ap.add_argument(f"--{name}", type=type(default), default=default)
    ap.add_argument("--schedule", default="cosine", choices=("cosine", "linear", "constant"))
    ap.add_argument("--heldout", type=int, default=64, help="held-out windows per batch (even)")
    ap.add_argument("--lanczos", type=int, default=32, help="Lanczos steps (spectrum: >= its reported steps_needed)")
    ap.add_argument("--estimator", default="lanczos", choices=("lanczos", "dynamics"))
    ap.add_argument("--checkpoints", default="1,50,100", help="spectrum: steps before which to measure")
    ap.add_argument("--horizons", default="1000:-7,4000:-7.5,16000:-8",
                    help="spectrum: T:log2_tuned_peak,... (>= 2; the q window)")
    ap.add_argument("--samples", type=int, default=4, help="spectrum: (curvature, gradient) held-out batch pairs")
    ap.add_argument("--lr-factor", type=float, default=1 / 8, help="dynamics: constant lr / peak")
    ap.add_argument("--batch-factor", type=int, default=16, help="dynamics: batch / --batch")
    ap.add_argument("--out", default=None, help="append json lines here")
    ap.add_argument("--threads", type=int, default=1, help="torch threads (more oversubscribe a shared CPU)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    {"edge": edge, "summary": summary, "lanczos": spectrum_lanczos, "dynamics": spectrum_dynamics}[
        args.probe if args.probe != "spectrum" else args.estimator](args)


if __name__ == "__main__":
    main()
