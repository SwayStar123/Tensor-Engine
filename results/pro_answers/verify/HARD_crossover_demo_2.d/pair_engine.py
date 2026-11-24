"""Focus 1: the answer's matched pair (section 1.4), run on the engine's own rendering of the toy.
Embedding (V x n) -> read (m x n), rules from trace / derive_for / parameterize, steps by EngineOptimizer(ADAM), float64.
Models A, B share the token law and differ only in the split of target energy over four frequency levels, by the null
vector of the moments (1, p, p^2). A2 is the control: A's split with fresh targets.
Usage: pair_engine.py stats | drift <frozen|trained> <A|B|A2> [seeds]"""
import sys

import numpy as np
import torch
from torch import nn

from tensor_engine import ADAM, EngineOptimizer, derive_for, format_table, parameterize, trace

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
COUNT = np.array([2, 8, 64, 4096])
PROB = np.array([0.1, 0.0235, 0.008, 0.1 / 4096])
null = np.linalg.svd(np.vander(PROB, 3, increasing=True).T)[2][-1]
null = null / null[2]
BASE = np.array([0.1, 0.3, 0.3, 0.3])
SHARE = {"A": BASE - 0.29 * null, "B": BASE + 0.97 * min(BASE[1] / -null[1], BASE[3] / -null[3]) * null}
SHARE["A2"] = SHARE["A"]
p = np.repeat(PROB, COUNT)
V, M, P, T, TAU, WIDTHS = len(p), 32, 64, 128, 1.0, (128, 256, 512)


class Toy(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.tok = nn.Embedding(V, width)
        self.out = nn.Linear(width, M, bias=False)

    def forward(self, idx):
        return self.out(self.tok(idx))


traced = trace(Toy, lambda model: (torch.randint(0, V, (4, 6)),), widths=(8, 16), layouts={"idx": "BS"})
derivation = derive_for(traced.graph, ADAM)
rules = parameterize(derivation, ADAM)


def targets(key):
    energy = np.repeat(SHARE[key] / (COUNT * PROB), COUNT)
    return torch.from_numpy(np.random.default_rng(20_000 + (key == "A2")).standard_normal((M, V)) * np.sqrt(energy))


def schedule():
    t = np.arange(1, T + 1)
    warm = max(1, round(0.02 * T))
    return np.where(t <= warm, t / warm, 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (t - warm) / max(1, T - warm))))


def build(width, seed):
    """The engine's init; the embedding is a nested slice of one N(0, 1) draw (the rule's law), pairing the widths."""
    torch.manual_seed(seed)
    model = Toy(width)
    traced.init_(model, rules, {"width": width})
    traced.apply_multipliers(model, rules, {"width": width}, factors=derivation.factors)
    with torch.no_grad():
        model.tok.weight.copy_(torch.from_numpy(np.random.default_rng(seed).standard_normal((V, 512))[:, :width]))
    return model


def final_loss(width, seed, octave, mode, a):
    model = build(width, seed)
    groups = traced.param_groups(model, rules, {"width": width}, base_lr=2.0**octave, base_eps=1e-30,
                                 base_betas=(0.9, 0.95), optimizer=ADAM)
    if mode == "frozen":
        groups = [g for g in groups if g["name"] != "tok.weight"]
    base = [g["lr"] for g in groups]
    opt = EngineOptimizer(groups)
    rng = np.random.default_rng(10_000 + seed)
    tp = torch.from_numpy(p)
    for s in schedule():
        ids = torch.from_numpy(rng.choice(V, size=P, p=p))
        y = a[:, ids].T + TAU * torch.from_numpy(rng.standard_normal((P, M)))
        for g, lr in zip(opt.param_groups, base):
            g["lr"] = lr * s
        opt.zero_grad()
        (0.5 * (model(ids) - y).square().sum()).backward()
        opt.step()
    with torch.no_grad():
        return float(((model.out.weight @ model.tok.weight.T - a).square().sum(0) * tp).sum() / (2 * M))


def optimum(width, seed, mode, a, centre):
    grid = centre + np.arange(-1.5, 1.5001, 0.25)
    with np.errstate(all="ignore"):
        ll = np.log([final_loss(width, seed, o, mode, a) for o in grid])
    ll = np.where(np.isfinite(ll), ll, 1e9)
    k = int(np.argmin(ll))
    j = slice(max(0, k - 2), min(len(grid), k + 3))
    c2, c1, _ = np.polyfit(grid[j], ll[j], 2)
    edge = k in (0, len(grid) - 1) or c2 <= 0
    return (grid[k] if edge else -c1 / (2 * c2)), edge


def stats(key, width, seed, draws=200):
    """rho^2, P_x, P_Gbar, h(1) of the read's first step on the frozen init features (W = 0 convention of the answer)."""
    x = build(width, seed).tok.weight.detach().numpy()
    a = targets(key).numpy()
    rng = np.random.default_rng(777 + seed)
    mean_g = P * (-a * p) @ x
    sx = x.T @ (p[:, None] * x)
    chi = np.einsum("ij,jk,ik->", mean_g, sx, mean_g) / ((mean_g**2).sum() * np.trace(sx)) - 1 / width
    noise = action = 0.0
    for _ in range(draws):
        c = rng.multinomial(P, p)
        u = np.nonzero(c)[0]
        cu = c[u].astype(float)
        g = (cu * (-a[:, u]) - np.sqrt(cu) * TAU * rng.standard_normal((M, len(u)))) @ x[u]
        noise += ((g - mean_g) ** 2).sum() / draws
        sg = np.sign(g)
        action += np.einsum("ij,jk,ik->", sg, sx, sg) / M / draws
    lam = np.linalg.eigvalsh(sx / width)
    return ((mean_g**2).sum() / noise, 1 / (((lam / lam.sum()) ** 2).sum() - 1 / width), 1 / chi,
            (width - 1) / (action / width - 1))


if __name__ == "__main__":
    if sys.argv[1] == "stats":
        print(format_table(rules))
        print("energy shares", {k: np.round(v, 4).tolist() for k, v in SHARE.items()})
        for key in ("A", "B"):
            w = SHARE[key]
            print(key, "population moments (1, p, p^2) of the split:", [float((w * PROB**k).sum()) for k in range(3)])
        for width in WIDTHS:
            r = {key: np.array([stats(key, width, s) for s in range(6)]) for key in ("A", "B")}
            d = r["A"] - r["B"]
            for key in ("A", "B"):
                print(f"n={width} {key}: rho2 %.3f P_x %.1f P_Gbar %.2f h(1) %.1f" % tuple(r[key].mean(0)))
            print(f"n={width} A-B paired: " + "  ".join(f"{m:+.3f}({s:.3f})" for m, s in
                                                      zip(d.mean(0), d.std(0, ddof=1) / np.sqrt(len(d)))), flush=True)
    else:
        mode, key = sys.argv[2], sys.argv[3]
        seeds = range(int(sys.argv[4]) if len(sys.argv) > 4 else 6)
        a = targets(key)
        opts, edges = np.zeros((len(seeds), len(WIDTHS))), []
        for i, width in enumerate(WIDTHS):
            coarse = np.arange(-8.0, 6.01, 1.0)
            with np.errstate(all="ignore"):
                lc = np.array([final_loss(width, 0, o, mode, a) for o in coarse])
            centre = coarse[int(np.nanargmin(np.where(np.isfinite(lc), lc, np.inf)))]
            for j, seed in enumerate(seeds):
                opts[j, i], edge = optimum(width, seed, mode, a, centre)
                if edge:
                    edges.append((width, seed))
            print(f"  {mode} {key} n={width}: log2 base lr* {opts[:, i].mean():+.3f}", flush=True)
        d = np.diff(opts, axis=1)
        se = d.std(0, ddof=1) / np.sqrt(len(d))
        print(f"== {mode} {key} adam (EngineOptimizer) seeds={len(opts)} optima " + " ".join(f"{v:+.3f}" for v in opts.mean(0))
              + " drift " + " ".join(f"{m:+.3f}({s:.3f})" for m, s in zip(d.mean(0), se)) + (f" EDGE {edges}" if edges else ""))
        np.save(f"out/pair_{mode}_{key}.npy", opts)
