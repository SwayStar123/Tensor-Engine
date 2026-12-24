"""Depth law of the maximal SGD rate in arXiv 2602.07494's own model (`docs/papers/multipath_transfer.md` 9a).

One linearised SGD step (eta = 1) at init, exact forward tangent, one input, MSE/(2n) against a random target.
`res`: z_l = z_{l-1} + W_l relu(z_{l-1}), Var W = 2/(K n). `seq-relu`: the same plain stack, Var 2/n. `seq-linear`: the
linear plain stack, Var 1/n (control: the label part of its law is K^-3/2). Sbar = mean_l mean_i (dz_l)_i^2 and
eta* = Sbar^-1/2; printed are the mean Sbar over seeds and eta*'s local exponent between successive depths K, for the
gradient of the whole residual out - y (`full`), its label part -y and its output part out.

    python -m experiments.multipath_resnet_lr
    python -m experiments.multipath_resnet_lr --width 1024 --seeds 32 --depths 4 8 16 32 64 --models seq-linear seq-relu
"""
from __future__ import annotations

import argparse

import numpy as np

PARTS = ("full", "label", "out")


def sbar(model: str, K: int, n: int, seed: int) -> list[float]:
    """Sbar of one step, per gradient part in `PARTS`."""
    rng = np.random.default_rng(seed)
    res, linear = model == "res", model == "seq-linear"
    q = 1.0 if linear else 0.5

    def gauss(var: float, shape=(n, n)) -> np.ndarray:
        return rng.standard_normal(shape, dtype=np.float32) * np.float32(np.sqrt(var))

    def act(v: np.ndarray) -> np.ndarray:
        return v if linear else np.maximum(v, 0)

    def gate(v: np.ndarray) -> np.ndarray:
        return np.ones_like(v) if linear else (v > 0).astype(np.float32)

    W = [gauss(1 / (q * n * (K if res else 1))) for _ in range(K)]
    head = gauss(1 / (q * n))
    z = [gauss(1.0, n)]
    for w in W:
        h = w @ act(z[-1])
        z.append(z[-1] + h if res else h)
    y = gauss(1.0, n)
    out = head @ act(z[K])
    values = []
    for r in (out - y, -y, out):
        g = [None] * (K + 1)
        g[K] = gate(z[K]) * (head.T @ (r / n))
        for l in range(K - 1, 0, -1):
            back = gate(z[l]) * (W[l].T @ g[l + 1])
            g[l] = g[l + 1] + back if res else back
        dz = np.zeros(n, dtype=np.float32)
        squares = []
        for l in range(K):
            a = act(z[l])
            h = W[l] @ (gate(z[l]) * dz) - g[l + 1] * (a @ a)
            dz = dz + h if res else h
            squares.append(np.mean(dz.astype(np.float64) ** 2))
        values.append(float(np.mean(squares)))
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--width", type=int, default=2048)
    parser.add_argument("--depths", type=int, nargs="+", default=[4, 8, 16, 32, 64, 128])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--models", nargs="+", default=["res", "seq-linear", "seq-relu"])
    args = parser.parse_args()
    for model in args.models:
        means = np.array([np.mean([sbar(model, K, args.width, s) for s in range(args.seeds)], axis=0)
                            for K in args.depths])
        exps = -0.5 * np.diff(np.log(means), axis=0) / np.diff(np.log(args.depths))[:, None]
        for i, part in enumerate(PARTS):
            print(f"{model:10} {part:5} n={args.width} K={args.depths}")
            print(f"    Sbar           {' '.join(f'{v:.3g}' for v in means[:, i])}")
            print(f"    eta* exponents {' '.join(f'{v:.2f}' for v in exps[:, i])}", flush=True)


if __name__ == "__main__":
    main()
