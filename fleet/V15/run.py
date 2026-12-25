"""F200-V15: stationary response of the engine's Newton-Schulz quintic (and exact polar) to G = A + noise/theta,
with and without the engine's Nesterov momentum. See PREREG.md. Usage: python fleet/V15/run.py OUT.json"""
import json
import math
import sys

import numpy as np
import torch

from tensor_engine.calculus import ORTHOGONAL_MOMENTUM, Momentum
from tensor_engine.claims.updates import NEWTON_SCHULZ_BAND
from tensor_engine.newton_schulz import orthogonalise, polar

MU = ORTHOGONAL_MOMENTUM
TAPS = [Momentum.NESTEROV.filter(MU)(k) for k in range(4000)]
S1, S2 = sum(TAPS), sum(w * w for w in TAPS)
MAPS = {"quintic": orthogonalise, "polar": polar}
GRID = np.logspace(-2, 2, 17)
CHAINS, BURN, SAMPLE_AT = 512, 300, (300, 400, 500, 600)
DRAWS = CHAINS * len(SAMPLE_AT)


def signal(kind, n, gen):
    if kind == "flat":
        q, _ = torch.linalg.qr(torch.randn(n, n, dtype=torch.float64, generator=gen))
        return math.sqrt(n) * q
    u = torch.randint(0, 2, (n, 1), generator=gen).double() * 2 - 1
    v = torch.randint(0, 2, (1, n), generator=gen).double() * 2 - 1
    return u @ v


def responses(a, ys, y0s):
    """Per-sample <A, O(Y) - O(Y0)> / ||A||_* for each map."""
    nuc = torch.linalg.svdvals(a).sum()
    return {name: np.array([((o(y) - o(y0)) * a).sum().item() / nuc.item() for y, y0 in zip(ys, y0s)])
            for name, o in MAPS.items()}


def iid(a, theta, gen):
    z = torch.randn(DRAWS, *a.shape, dtype=torch.float64, generator=gen) / theta
    return responses(a, a + z, z)


def chain(g, state, sampled):
    """The engine's Nesterov step over a gradient sequence (a callable of t), sampled at stationarity."""
    for t in range(max(SAMPLE_AT) + 1):
        y = Momentum.NESTEROV.step(g(t), state, MU)
        if t in SAMPLE_AT:
            sampled.append(y.clone())
    return sampled


def momentum_chains(a, gen):
    """Filtered signal and filtered unit noise, each through the engine's step. The filter is linear, so the filtered
    G_t = A + Z_t / theta is their sum at any theta (checked against a direct run on G_t), and one noise chain
    serves the whole grid."""
    noise = [torch.randn(CHAINS, *a.shape, dtype=torch.float64, generator=gen) for _ in range(max(SAMPLE_AT) + 1)]
    ys = torch.stack(chain(lambda t: a, {}, []))
    yn = torch.cat(chain(lambda t: noise[t], {}, []))
    direct = torch.cat(chain(lambda t: a + noise[t][:4] / 0.37, {}, []))
    split = torch.cat([s + n[:4] / 0.37 for s, n in zip(ys, yn.split(CHAINS))])
    assert (direct - split).abs().max() < 1e-10
    return ys.repeat_interleave(CHAINS, 0), yn


def stats(samples):
    return {name: {"mean": float(x.mean()), "se": float(x.std(ddof=1) / math.sqrt(len(x)))}
            for name, x in samples.items()}


def main(out):
    gen = torch.Generator().manual_seed(15)
    ratio = S1 / math.sqrt(S2)
    result = {"S1": S1, "S2": S2, "ratio": ratio, "grid": GRID.tolist(), "draws": DRAWS,
              "band": {k: float(NEWTON_SCHULZ_BAND.value(k)) for k in ("lo", "hi")}, "runs": {}}
    plan = [("flat", 64, "iid", 1.0), ("flat", 64, "momentum", ratio), ("flat", 64, "momentum", S1),
            ("flat", 64, "momentum", math.sqrt((1 + MU) / (1 - MU))), ("flat", 16, "iid", 1.0),
            ("flat", 128, "iid", 1.0), ("rank1", 64, "iid", 1.0), ("rank1", 64, "momentum", ratio)]
    chains = {}
    for kind, n, mode, scale in plan:
        if (kind, n) not in chains:
            a = signal(kind, n, gen)
            chains[kind, n] = (a, momentum_chains(a, gen) if any(p[:3] == (kind, n, "momentum") for p in plan) else None)
        a, (ys, yn) = chains[kind, n][0], chains[kind, n][1] or (None, None)
        key = f"{kind}/n{n}/{mode}/x{scale:.4f}"
        # theta = theta_eff / scale: the run tests whether its response matches the iid one at theta_eff
        rows = [stats(iid(a, t / scale, gen) if mode == "iid" else responses(a, ys + yn * (scale / t), yn * (scale / t)))
                for t in GRID]
        result["runs"][key] = rows
        print(key, [f"{r['quintic']['mean']:.4g}" for r in rows], flush=True)
        with open(out, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
