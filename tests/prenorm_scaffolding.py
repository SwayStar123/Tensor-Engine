"""Shared executed residual stack scaffolding for claim tests."""
from __future__ import annotations

import functools
import math

import numpy as np
import torch

from tensor_engine import ADAM, Assumptions, Mono, derive_for, parameterize
from tensor_engine.torch_optim import EngineOptimizer

from tensor_engine.model_zoo.models import prenorm_mlp_stack

D = torch.float64
ETA, EPS0, BETAS, EPS_NORM = 0.3, 0.1, (0.9, 0.99), 1e-5


INIT_ACTS = ((lambda x: np.maximum(x, 0.0), "relu"), (np.tanh, "tanh"))


def init_stream_moments(L, scale, s0, normalize):
    """Advance both activations on the same seeded matrices, retaining only the per-layer means."""
    moments = {name: [] for _, name in INIT_ACTS}
    for n in (100, 400, 1600):
        for runs in moments.values():
            runs.append([])
        for seed in range(6):
            rng = np.random.default_rng(100 + seed)
            x0 = s0 * rng.standard_normal(n)
            streams = {name: x0 for _, name in INIT_ACTS}
            ms = {name: [np.mean(x0 ** 2)] for name in streams}
            for _ in range(L):
                w = rng.standard_normal((n, n))
                for act, name in INIT_ACTS:
                    x = streams[name]
                    a = normalize(x, ms[name][-1])
                    streams[name] = x + scale * (w @ act(a)) / math.sqrt(n)
                    ms[name].append(np.mean(streams[name] ** 2))
                del w
            for name in streams:
                moments[name][-1].append(ms[name])
    return moments


def checked_weights(n, L):
    """The one-step bound's weights depend only on width and depth. Each SGD run copies them."""
    rng = np.random.default_rng(L)
    weights = [rng.standard_normal((n, n)) for _ in range(L)]
    assert all(np.linalg.norm(w / math.sqrt(n), 2) <= 8 for w in weights)
    return weights


def mean_square(x):
    return float((x ** 2).mean())


ALPHAS = {"1": (None, ()), "1/2": (Mono.of(depth="-1/2"), ("depth",))}


def lin_chg(W, S, Gr, x, dx):
    """`linChg`: shared, local, prop (through W0) and prop_grown (through G) of a linear layer's change."""
    p = dx[2] + dx[3]
    return [S @ x + S @ dx[0] + Gr @ dx[0], W @ dx[1] + Gr @ dx[1] + W @ dx[0], W @ p, Gr @ p]


def derive_adam(alpha: str):
    scale, iio = ALPHAS[alpha]
    d = derive_for(prenorm_mlp_stack(scale), ADAM, Assumptions(), init_independent_of=iio)
    assert d.unresolved == []
    return parameterize(d, ADAM), d


adam_rules = functools.lru_cache(maxsize=None)(derive_adam)


class PrenormStack:
    """The derived-gauge stack x -> W_e -> [N -> W_a -> relu -> W_b] x L (multiplier k) -> N -> W_out, the norms
    without gain (eps EPS_NORM). ``tied``: every block shares one W_a and one W_b."""

    def __init__(self, n, L, alpha, seed, d0=4, tied=False):
        gen = torch.Generator().manual_seed(seed)
        rules, _ = adam_rules(alpha)
        val = lambda m: 1.0 if m is None else m.value({"width": float(n), "depth": float(L)})   # noqa: E731
        self.n, self.L, self.tied = n, L, tied
        self.k = 1.0 / L if alpha == "1" else L ** -0.5
        self.hp = {k: (val(r.init_std), ETA * val(r.lr), EPS0 * val(r.eps)) for k, r in rules.items()}
        sd = {k: v[0] for k, v in self.hp.items()}
        nb = 1 if tied else L
        self.W0 = {"W_e": sd["W_e"] * torch.randn(n, d0, generator=gen, dtype=D),
                   "W_out": sd["W_out"] * torch.randn(1, n, generator=gen, dtype=D)}
        for l in range(nb):
            self.W0[f"W_a{l}"] = sd["W_a"] * torch.randn(n, n, generator=gen, dtype=D)
            self.W0[f"W_b{l}"] = sd["W_b"] * torch.randn(n, n, generator=gen, dtype=D)
        self.x = torch.randn(d0, generator=gen, dtype=D)
        self.p = {k: v.clone().requires_grad_(True) for k, v in self.W0.items()}

    def blk(self, l):
        return 0 if self.tied else l

    @staticmethod
    def norm(x):
        return x / torch.sqrt((x ** 2).mean() + EPS_NORM)

    def forward(self, p):
        x = p["W_e"] @ self.x
        for l in range(self.L):
            j = self.blk(l)
            x = x + self.k * (p[f"W_b{j}"] @ torch.relu(p[f"W_a{j}"] @ self.norm(x)))
        return p["W_out"] @ self.norm(x)

    def train(self, steps):
        group = lambda k: k.rstrip("0123456789")                 # noqa: E731
        groups = [{"optimizer": ADAM, "betas": BETAS, "params": [self.p[k]], "lr": self.hp[group(k)][1], "eps": self.hp[group(k)][2],
                   "direction": "adam"}
                  for k in self.p]
        opt = EngineOptimizer(groups)
        snaps = [{k: v.detach().clone() for k, v in self.p.items()}]
        for _ in range(steps):
            opt.zero_grad()
            torch.log1p(torch.exp(-self.forward(self.p)[0])).backward()
            opt.step()
            snaps.append({k: v.detach().clone() for k, v in self.p.items()})
        return snaps

    def decomposition(self, snaps):
        """The Lean model's channel decomposition (`PNNet.state`, `db`, ...) at the base point W0 with the last step
        dW = W_T - W_(T-1) and the grown part G = W_(T-1) - W_0 of every matrix."""
        W0, T = self.W0, len(snaps) - 1
        dW = {k: snaps[T][k] - snaps[T - 1][k] for k in W0}
        G = {k: snaps[T - 1][k] - snaps[0][k] for k in W0}

        def chg(name, x, dx):
            return lin_chg(W0[name], dW[name], G[name], x, dx)

        zero = torch.zeros(self.n, dtype=D)
        e = W0["W_e"] @ self.x
        de = chg("W_e", self.x, [torch.zeros_like(self.x)] * 4)
        x, s = e, sum(de)
        out = {"s": [], "db": [], "x": []}
        for l in range(self.L):
            j = self.blk(l)
            u = self.norm(x)
            du = [zero, zero, zero, self.norm(x + s) - u]
            a = W0[f"W_a{j}"] @ u
            da = chg(f"W_a{j}", u, du)
            h = torch.relu(a)
            dh = [torch.relu(a + d) - h for d in da]
            b = W0[f"W_b{j}"] @ h
            db = chg(f"W_b{j}", h, dh)
            out["s"].append(s)
            out["x"].append(x)
            out["db"].append(db)
            x, s = x + self.k * b, s + self.k * sum(db)
        out["xL"], out["sL"] = x, s
        return out


def loglog_slope(xs, ys):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if not np.all(np.isfinite(xs) & (xs > 0)) or not np.all(np.isfinite(ys) & (ys > 0)):
        raise ValueError(f"log-log slope needs finite positive values, got ys={ys.tolist()} at xs={xs.tolist()}")
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])
