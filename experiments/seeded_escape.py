"""Seeded escape of a symmetric state: a two-layer linear net whose hidden units are exact copies learns the top
singular pair of A = s1 u1 v1^T + s2 u2 v2^T; the second needs the copies to split. Their zero-sum difference in the
(v2, u2) directions is the engine's product pair (cross gradient -s2, so lambda = ln(1 + lr s2), `onset`), seeded only
by rounding. Measures the escape step (u2^T W2 W1 v2 >= c s2) per arithmetic against ln(1/s)/lambda (`seeded`).

Arithmetic per matmul: products and partial sums rounded to p significand bits (u = 2^-p; exponent range ignored),
summed in a fixed or per-entry shuffled order (emulated atomics); or exact fixed-order sums stochastically rounded at
the output. Master weights stay float64.

    python -m experiments.seeded_escape [--seeds 3] [--width 64]
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import numpy as np

from tensor_engine.onset import linearized_log_growth_factor
from tensor_engine.seeded import escape_steps

S1, S2, LR, INIT, THRESHOLD = 1.0, 0.5, 0.25, 0.05, 0.25
EXACT = 53


@dataclass(frozen=True)
class Arithmetic:
    bits: int = EXACT            # accumulation precision (products and partial sums, round to nearest)
    shuffled: bool = False       # an independent random summation order per output entry
    stochastic: int | None = None  # stochastically round each op output to this many bits
    stored: int | None = None      # round each op output to nearest at this many bits

    @property
    def label(self) -> str:
        order = "shuffled" if self.shuffled else "fixed"
        out = (f" sr{self.stochastic}" if self.stochastic else "") + (f" store{self.stored}" if self.stored else "")
        return f"acc{self.bits} {order}{out}"


def nearest(x, bits):
    if bits >= EXACT:
        return x
    m, e = np.frexp(x)
    return np.ldexp(np.rint(np.ldexp(m, bits)), e - bits)


def stochastic(x, bits, rng):
    m, e = np.frexp(x)
    return np.ldexp(np.floor(np.ldexp(m, bits) + rng.random(x.shape)), e - bits)


def output(x, arith: Arithmetic, rng):
    if arith.stochastic:
        x = stochastic(x, arith.stochastic, rng)
    return nearest(x, arith.stored) if arith.stored else x


def matmul(a, b, arith: Arithmetic, rng):
    """a @ b, each entry a sequential sum over the inner index in the arithmetic's order and precision."""
    terms = nearest(a[:, None, :] * b.T[None, :, :], arith.bits)
    if arith.shuffled:
        terms = np.take_along_axis(terms, np.argsort(rng.random(terms.shape), axis=-1), axis=-1)
    if arith.bits >= EXACT:
        total = np.add.accumulate(terms, axis=-1)[..., -1]
    else:
        total = np.zeros(terms.shape[:2])
        for k in range(terms.shape[-1]):
            total = nearest(total + terms[..., k], arith.bits)
    return output(total, arith, rng)


def problem(width: int, seed: int):
    rng = np.random.default_rng(seed)
    u = np.linalg.qr(rng.normal(size=(width, width)))[0]
    v = np.linalg.qr(rng.normal(size=(width, width)))[0]
    target = S1 * np.outer(u[:, 0], v[:, 0]) + S2 * np.outer(u[:, 1], v[:, 1])
    unit = math.sqrt(INIT * S1 / width)
    w1 = np.tile(unit * v[:, 0], (width, 1))          # hidden units are exact copies
    w2 = np.tile(unit * u[:, :1], (1, width))
    return target, u[:, 1], v[:, 1], w1, w2


def run(width: int, seed: int, arith: Arithmetic, horizon: int, inject: float = 0.0):
    """(escape step or None, whether the copies stayed bitwise identical throughout)."""
    target, u2, v2, w1, w2 = problem(width, seed)
    rng = np.random.default_rng(10_000 + seed)
    if inject:
        sign = np.where(np.arange(width) % 2 == 0, 1.0, -1.0)    # zero-sum across copies
        unit = math.sqrt(S2 / width)
        w1 = w1 + inject * unit * np.outer(sign, v2)
        w2 = w2 + inject * unit * np.outer(u2, sign)
    identical = True
    for step in range(horizon + 1):
        identical = identical and bool(np.all(w1 == w1[:1]) and np.all(w2 == w2[:, :1]))
        if u2 @ w2 @ w1 @ v2 >= THRESHOLD * S2:
            return step, identical
        error = output(nearest(target - matmul(w2, w1, arith, rng), arith.bits), arith, rng)
        g1 = matmul(w2.T, error, arith, rng)
        g2 = matmul(error, w1.T, arith, rng)
        w1, w2 = w1 + LR * g1, w2 + LR * g2
    return None, identical


def slope(xs, ys) -> float:
    return float(np.polyfit(xs, ys, 1)[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--widths", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--horizon", type=int, default=500)
    args = parser.parse_args()
    lam = linearized_log_growth_factor(LR, LR, -S2, -S2)
    seeds = range(args.seeds)
    print(f"lambda = ln(1 + lr s2) = {lam:.5f}; predicted slope dt/dln(1/u) = 1/lambda = {1 / lam:.3f}")

    print("\nnull: fixed order, round to nearest (copies must stay identical, no escape)")
    for bits in (8, 11, 24, EXACT):
        out = [run(args.width, s, Arithmetic(bits), args.horizon) for s in seeds]
        print(f"  acc{bits}: escape {[t for t, _ in out]}, copies identical {[same for _, same in out]}")

    print("\ninjected seed s (exact fixed arithmetic): measured vs escape_steps(lambda, s, sqrt(c))")
    for s in (1e-3, 1e-6, 1e-9, 1e-12):
        measured = [run(args.width, seed, Arithmetic(), args.horizon, inject=s)[0] for seed in seeds]
        print(f"  s={s:g}: measured {measured}, predicted {escape_steps(lam, s, math.sqrt(THRESHOLD)):.2f}")

    families = {"shuffled": lambda b: Arithmetic(b, shuffled=True),
                "stochastic": lambda b: Arithmetic(stochastic=b)}
    for name, make in families.items():
        bits = (8, 11, 24, EXACT) if name == "shuffled" else (8, 11, 24)
        print(f"\n{name}: escape step per format (seeds {list(seeds)})")
        xs, ys = [], []
        for b in bits:
            times = [run(args.width, s, make(b), args.horizon)[0] for s in seeds]
            print(f"  {make(b).label}: ln(1/u) = {b * math.log(2):6.3f}, escape {times}")
            xs += [b * math.log(2)] * len(times)
            ys += times
        anchor = np.mean([y for x, y in zip(xs, ys) if x == 24 * math.log(2)])
        print(f"  slope {slope(xs, ys):.3f} vs 1/lambda {1 / lam:.3f}; anchored at acc24: "
              + ", ".join(f"p={b}: {anchor + (b - 24) * math.log(2) / lam:.1f}" for b in bits))

    print("\nstored: shuffled fp32 accumulation, outputs rounded to nearest at 8 bits")
    stored = [run(args.width, s, Arithmetic(24, shuffled=True, stored=8), args.horizon)[0] for s in seeds]
    print(f"  escape {stored}")

    print("\nseed vs reduction length K = width: t(stochastic 24) - t(shuffled 24); predicted change 1/2 ln(K2/K1)/lambda")
    gaps = {}
    for width in args.widths:
        sr = [run(width, s, Arithmetic(stochastic=24), args.horizon)[0] for s in seeds]
        sh = [run(width, s, Arithmetic(24, shuffled=True), args.horizon)[0] for s in seeds]
        gaps[width] = float(np.mean(sr) - np.mean(sh))
        print(f"  K={width}: stochastic {sr}, shuffled {sh}, gap {gaps[width]:.2f}")
    k1, k2 = args.widths[0], args.widths[-1]
    print(f"  gap change K={k1}->{k2}: {gaps[k2] - gaps[k1]:.2f}, predicted {0.5 * math.log(k2 / k1) / lam:.2f}")


if __name__ == "__main__":
    main()
