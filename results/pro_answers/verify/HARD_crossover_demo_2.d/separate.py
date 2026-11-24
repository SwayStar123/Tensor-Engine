"""Focus 5: can a width-drift test of the lr optimum tell an exponent error from a finite-size effect?
Toy rendered by the engine's rules for embedding -> read (pair_engine.py prints them: embedding init 1, lr 1; read init
n^-1, lr n^-1), Adam (0.9, 0.95), quadratic loss, Zipf tokens, release-shaped schedule; numpy, float64, paired seeds.
`delta` plants an exponent error on the read's lr: lr = base (256 / n)^(1 - delta). delta = 0 is the engine's rule.
Usage: separate.py vocab delta widths(comma) [seeds]"""
import sys

import numpy as np

B1, B2, M, P, T, TAU = 0.9, 0.95, 8, 64, 128, 1.0


def zipf(v):
    p = 1.0 / (np.arange(v) + 3.7)
    return p / p.sum()


def schedule():
    t = np.arange(1, T + 1)
    warm = max(1, round(0.02 * T))
    return np.where(t <= warm, t / warm, 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (t - warm) / max(1, T - warm))))


def adam(state, g, t):
    state[0] = B1 * state[0] + (1 - B1) * g
    state[1] = B2 * state[1] + (1 - B2) * g * g
    return (state[0] / (1 - B1**t)) / (np.sqrt(state[1] / (1 - B2**t)) + 1e-30)


def final_losses(p, a, e0, w0, n, seed, octaves, delta):
    v = len(p)
    rng = np.random.default_rng(10_000 + seed)
    batches = [np.unique(rng.choice(v, size=P, p=p), return_counts=True) for _ in range(T)]
    active = np.unique(np.concatenate([b[0] for b in batches]))
    where = np.full(v, -1)
    where[active] = np.arange(len(active))
    grid = len(octaves)
    eta = (2.0 ** np.asarray(octaves, dtype=float))[:, None, None]
    e = np.broadcast_to(e0[active, :n], (grid, len(active), n)).copy()
    w = np.broadcast_to(w0[:, :n] / n, (grid, M, n)).copy()
    se, sw = [np.zeros_like(e), np.zeros_like(e)], [np.zeros_like(w), np.zeros_like(w)]
    for t, s in enumerate(schedule(), 1):
        u, c = batches[t - 1]
        c = c.astype(float)
        xu = e[:, where[u]]
        d = c * (w @ xu.transpose(0, 2, 1) - a[:, u]) - np.sqrt(c) * TAU * rng.standard_normal((M, len(u)))
        ge = np.zeros_like(e)
        ge[:, where[u]] = d.transpose(0, 2, 1) @ w
        gw = d @ xu
        w -= eta * (256.0 / n) ** (1 - delta) * s * adam(sw, gw, t)
        e -= eta * s * adam(se, ge, t)
    full = np.broadcast_to(e0[:, :n], (grid, v, n)).copy()
    full[:, active] = e
    return ((w @ full.transpose(0, 2, 1) - a) ** 2 * p).sum((1, 2)) / (2 * M)


def optimum(losses, grid):
    ll = np.where(np.isfinite(losses), np.log(losses), 1e9)
    k = int(np.argmin(ll))
    j = slice(max(0, k - 2), min(len(grid), k + 3))
    c2, c1, _ = np.polyfit(grid[j], ll[j], 2)
    edge = k in (0, len(grid) - 1) or c2 <= 0
    return grid[k] if edge else -c1 / (2 * c2), edge


if __name__ == "__main__":
    v, delta = int(sys.argv[1]), float(sys.argv[2])
    widths = [int(x) for x in sys.argv[3].split(",")]
    seeds = range(int(sys.argv[4]) if len(sys.argv) > 4 else 6)
    p = zipf(v)
    a = np.random.default_rng(20_000).standard_normal((M, v))
    opts, edges = np.zeros((len(seeds), len(widths))), []
    for i, n in enumerate(widths):
        centre = None
        for j, seed in enumerate(seeds):
            r = np.random.default_rng(seed)
            e0, w0 = r.standard_normal((v, max(widths))), r.standard_normal((M, max(widths)))
            with np.errstate(all="ignore"):
                if centre is None:
                    coarse = np.arange(-12.0, 4.01, 1.0)
                    centre = coarse[int(np.nanargmin(final_losses(p, a, e0, w0, n, seed, coarse, delta)))]
                grid = centre + np.arange(-1.5, 1.5001, 0.25)
                opts[j, i], edge = optimum(final_losses(p, a, e0, w0, n, seed, grid, delta), grid)
            if edge:
                edges.append((n, seed))
    d = np.diff(opts, axis=1)
    se = d.std(0, ddof=1) / np.sqrt(len(d))
    print(f"V={v} delta={delta:+.2f} widths={widths} seeds={len(opts)}: log2 base lr* " + " ".join(f"{x:+.2f}" for x in opts.mean(0))
          + " | drift per doubling " + " ".join(f"{m:+.3f}({s:.3f})" for m, s in zip(d.mean(0), se)) + (f" EDGE {edges}" if edges else ""),
          flush=True)
