"""Control where (Q) holds up to linearisation and Adam adaptivity: a one-hidden-layer MLP on a finite pool (the
population; batches drawn with replacement), MSE, target = f0 + a residual with an exact power-law spectral mass
mu([0,x]) = M x^alpha along the init tangent kernel; optional fresh label noise sigma per draw (additive gradient noise,
as (Q) assumes; without it the noise is multiplicative). Predict the optimal SGD and Adam lr from the kernel, then sweep.
"""
import argparse
import json
import math
import time

import numpy as np
import torch

import qrisk

D, POOL, HIDDEN = 16, 2048, 512
BATCH, STEPS, WARMUP, BETA1 = 16, 1000, 50, 0.9


def build():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(D, HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, 1))


def jacobian(net, x):
    params = list(net.parameters())
    rows = []
    for i in range(len(x)):
        g = torch.autograd.grad(net(x[i : i + 1]).sum(), params)
        rows.append(torch.cat([a.reshape(-1) for a in g]))
    return torch.stack(rows).double()


def make_task(alpha, mass, seed=0):
    torch.set_num_threads(4)
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(rng.standard_normal((POOL, D))).float()
    net = build()
    jac = jacobian(net, x)
    lam, vec = torch.linalg.eigh(jac @ jac.T / POOL)
    lam = lam.clamp(min=0).numpy()
    cum = mass * (lam / lam.max()) ** alpha
    mu = np.diff(np.concatenate([[0.0], cum]))
    beta = np.sqrt(2 * POOL * mu) * rng.choice([-1, 1], POOL)
    with torch.no_grad():
        f0 = net(x)[:, 0].double()
    y = f0 + vec @ torch.from_numpy(beta)
    return x, y.float(), jac


def stats(jac, e, precond, sigma):
    """lam, mu, nu of the kernel J P J^T / N (P diagonal), residual e = f - y, population per-sample gradients plus
    the label-noise part sigma^2 E[(u . J_n)^2]."""
    n = len(e)
    phi = jac * precond.sqrt()
    lam, vec = torch.linalg.eigh(phi @ phi.T / n)
    lam = lam.clamp(min=0)
    mu = (vec.T @ e) ** 2 / (2 * n)
    g = jac * e[:, None]                       # per-sample gradients of 1/2 (f - y)^2
    proj = (vec.T @ (phi @ (g * precond.sqrt()).T)) / torch.sqrt(n * lam.clamp(min=1e-30))[:, None]
    proj_j = (vec.T @ (phi @ (jac * precond.sqrt()).T)) / torch.sqrt(n * lam.clamp(min=1e-30))[:, None]
    nu = proj.var(1) + sigma**2 * (proj_j**2).mean(1)
    nu = torch.where(lam > 1e-12 * lam.max(), nu, torch.zeros_like(lam))
    return lam.numpy(), mu.numpy(), nu.numpy()


def predict(jac, e, opt, sigma, sub=None, rng=None):
    if sub is not None:
        idx = torch.from_numpy(rng.choice(len(e), sub, replace=False))
        jac, e = jac[idx], e[idx]
    if opt == "sgd":
        precond, beta1 = torch.ones(jac.shape[1], dtype=jac.dtype), 0.0
    else:
        g = jac * e[:, None]
        var = g.var(0) + sigma**2 * (jac**2).mean(0)
        precond, beta1 = 1 / (torch.sqrt(g.mean(0) ** 2 + var / BATCH) + 1e-8), BETA1
    lam, mu, nu = stats(jac, e, precond, sigma)
    grid = np.logspace(math.log10(1 / lam.max()) - 4, math.log10(1 / lam.max()) + 2, 241)
    risk = qrisk.exact_risk(grid, lam, mu, nu, BATCH, STEPS, WARMUP, beta1)
    c, edge = qrisk.argmin_c(grid, risk)
    cf = qrisk.closed_form(lam, mu, nu, BATCH, STEPS, c)
    return dict(c=c, edge=edge, risk=float(risk.min()), closed=cf["c"], alpha_fit=cf["alpha"],
                curve=list(zip(grid.tolist(), risk.tolist())))


def train(x, y, opt, lr, seed, sigma):
    torch.set_num_threads(1)
    net = build()
    o = (torch.optim.SGD(net.parameters(), lr=lr) if opt == "sgd"
         else torch.optim.Adam(net.parameters(), lr=lr, betas=(BETA1, 0.99), eps=1e-8))
    sched = torch.optim.lr_scheduler.LambdaLR(o, lambda t: min(1.0, (t + 1) / WARMUP))
    gen = torch.Generator().manual_seed(seed)
    for _ in range(STEPS):
        idx = torch.randint(0, POOL, (BATCH,), generator=gen)
        noisy = y[idx] + sigma * torch.randn(BATCH, generator=gen)
        loss = 0.5 * ((net(x[idx])[:, 0] - noisy) ** 2).mean()
        o.zero_grad()
        loss.backward()
        o.step()
        sched.step()
    with torch.no_grad():
        final = float(0.5 * ((net(x)[:, 0] - y) ** 2).mean())
    return final if math.isfinite(final) else math.inf


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--mass", type=float, default=0.5)
    ap.add_argument("--opt", choices=("sgd", "adam"), required=True)
    ap.add_argument("--sigma", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    x, y, jac = make_task(a.alpha, a.mass)
    with torch.no_grad():
        e = build()(x)[:, 0].double() - y.double()
    t0 = time.time()
    rec = {"alpha": a.alpha, "mass": a.mass, "opt": a.opt, "sigma": a.sigma, "full": predict(jac, e, a.opt, a.sigma)}
    rng = np.random.default_rng(1)
    rec["subsample"] = {n: [predict(jac, e, a.opt, a.sigma, n, rng)["c"] for _ in range(3)] for n in (128, 512)}
    rec["predict_seconds"] = round(time.time() - t0, 1)
    print(json.dumps({k: v for k, v in rec["full"].items() if k != "curve"}), rec["subsample"], flush=True)
    if a.sweep:
        centre = rec["full"]["c"]
        grid = [centre * 2 ** (k / 2) for k in range(-8, 9)]
        rec["sweep"] = [dict(lr=lr, seed=s, loss=train(x, y, a.opt, lr, s, a.sigma)) for lr in grid for s in range(3)]
    with open(a.out, "w") as f:
        json.dump(rec, f)
