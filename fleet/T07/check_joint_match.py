"""F200-T07 check: the fixed-memory joint-match refusal (`sde.NO_JOINT_DRIFT_DIFFUSION_SCALING`).

Run: python fleet/T07/check_joint_match.py   (numpy only; reads tests/golden/derivation, never the engine)

1. golden audit: where the refusal fires.
2. exponent algebra transcribed from formal/TensorEngine/Core/TimeProgram.lean (`prepare`, `rows`): 2m - Gamma under
   the shipped covariance law and under the linearised one.
3. simulation: the integrated covariance of fixed-memory Adam's readout under mean dominance, as a power of s/A.
4. family invariance (no-family lemma) for linear filters, with a planted wrong covariance as negative control.
5. two-model witness: zero-eps Adam at two points of the iso-horizon family.
"""
from __future__ import annotations

import re
import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REFUSAL = "fixed-memory response scalings violate 2 * mean_response - integrated_covariance = batch/tokens"
TOL = 0.25          # slope tolerance, fixed before the first run
failures: list[str] = []


def expect(ok: bool, what: str) -> None:
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        failures.append(what)


# ---------------------------------------------------------------- 1. golden audit
def golden_audit() -> None:
    cells = {"release": 0, "zoo": 0}
    rows = {"release": 0, "zoo": 0}
    sections, scales, twins = {}, {}, {}
    for path in sorted((ROOT / "tests/golden/derivation").glob("*.txt")):
        kind = "release" if path.name.startswith("replica_") else "zoo"
        optimizer = scale = None
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("=== "):
                optimizer = line.split(" / ")[1].strip()
            elif line.startswith("--- rules"):
                found = re.search(r"mean_noise_ratio=([^,)]+)", line)
                scale = found.group(1) if found else "none"
            elif REFUSAL in line:
                rows[kind] += 1
                cells[kind] += line.count(REFUSAL)
                sections[optimizer] = sections.get(optimizer, 0) + 1
                scales[scale] = scales.get(scale, 0) + 1
            elif scale == "100" and optimizer == "adam" and re.match(r"(ln|q_norm|k_norm)\S*\s", line):
                fields = re.split(r"\s{2,}", line.strip())
                if len(fields) >= 9:        # a rules-table row: param, shape, multiplier, init, lr, eps, wd, betas
                    twins[fields[4]] = twins.get(fields[4], 0) + 1
    print(f"refused rows {rows}, cells {cells}; by optimizer section {sections}; by mean_noise_ratio {scales}")
    print(f"same gains under hybrid Adam at mean_noise_ratio=100, lr column: {twins}")
    expect(set(scales) == {"100"}, "every refusal sits under the mean-dominated scale (mean_noise_ratio=100)")
    expect(not any(REFUSAL in v for v in twins), "hybrid Adam never refuses these gains there (drift-only rule)")


# ---------------------------------------------------------------- 2. exponent algebra (TimeProgram.lean prepare/rows)
def mono(batch=0, tokens=0):
    return np.array([F(batch), F(tokens)], dtype=object)


H = mono(1, -1)                         # TimeProgram.H = -(tokens - batch)
A = mono(0, F(-1, 2))                   # iso-horizon family: A = sigma D^-1/2
S = mono(F(-1, 2), 0)                   # stepNoise = sigma B^-1/2


def shipped(pa: F, pb: F, mean_dominated: bool, gain=mono()):
    """`prepare` on fixed memory (v = 0): f = b + k, u = pa f + pb b, m = A + k - f + u, Gamma = 2u."""
    b = A if mean_dominated else S
    f = b + gain
    u = pa * f + pb * b
    m = A + gain - f + u
    return m, 2 * u, u, b


def algebra() -> None:
    grades = [(F(1), F(0)), (F(1), F(-1)), (F(0), F(0)), (F(1), F(-1, 2)), (F(2), F(-1))]
    weak = all((2 * m - g == H).all() for m, g, _, _ in (shipped(pa, pb, False) for pa, pb in grades))
    drift = all((2 * m - g == mono()).all() for m, g, _, _ in (shipped(pa, pb, True) for pa, pb in grades))
    expect(weak, "shipped law, noise-dominated: 2m - Gamma = H for every grade (rule derived)")
    expect(drift, "shipped law, mean-dominated: 2m - Gamma = 1 != H for every grade (the refusal, grade-independent)")
    lin = all((2 * m - 2 * (u - b + S) == H).all() for m, _, u, b in (shipped(pa, pb, True) for pa, pb in grades))
    expect(lin, "linearised covariance Gamma = 2(u - b + stepNoise), mean-dominated: 2m - Gamma = H for every grade")
    second = all((2 * m - (2 * u + 4 * (S - b)) == 2 * H).all()
                 for m, _, u, b in (shipped(pa, pb, True) for pa, pb in grades))
    expect(second, "second-order covariance Gamma = 2u + 4(stepNoise - b): 2m - Gamma = 2H != H (no joint match)")
    m, _, _, _ = shipped(F(1), F(-1), True)
    print(f"   drift-only lr for grade (1,-1) at Delta = 1: H - m = B^{(H - m)[0]} D^{(H - m)[1]}")
    expect(((H - m) == mono(1, -1)).all(), "drift-only lr = B D^-1, hybrid Adam's row for the same gains")


# ---------------------------------------------------------------- 3. simulation
def adam_lrv(x: float, beta1: float, beta2: float, eps: float, *, chains=16384, steps=4096, seed=0):
    """Long-run variance of phi = m / (sqrt(v) + eps), g = 1 + x xi (A = 1, s = x), stationary EMAs.
    Returns (raw, with the zero-DC first-order part L1 - L2 removed, mean of phi)."""
    rng = np.random.default_rng(seed)
    burn = int(40 / (1 - max(beta1, beta2)))
    m = np.ones(chains)
    v = np.ones(chains)
    l1 = np.zeros(chains)
    l2 = np.zeros(chains)
    total = np.zeros(chains)
    reduced = np.zeros(chains)
    for t in range(burn + steps):
        noise = x * rng.standard_normal(chains)
        g = 1 + noise
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        l1 = beta1 * l1 + (1 - beta1) * noise
        l2 = beta2 * l2 + (1 - beta2) * noise
        if t >= burn:
            phi = m / (np.sqrt(v) + eps)
            total += phi
            reduced += phi - (l1 - l2) if eps == 0 else phi
    return total.var() / steps, reduced.var() / steps, total.mean() / steps


def slope(xs, ys):
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def simulation() -> dict:
    xs = np.array([0.05, 0.1, 0.2])
    out = {}
    for b1, b2 in ((0.5, 0.8), (0.8, 0.5), (0.0, 0.9)):
        res = [adam_lrv(x, b1, b2, 0.0) for x in xs]
        raw, red = np.array([r[0] for r in res]), np.array([r[1] for r in res])
        out[(b1, b2)] = red
        print(f"   eps=0 betas=({b1},{b2}): Gamma/x^4 = {np.round(red / xs**4, 3)} (raw {np.round(raw / xs**4, 3)}), "
              f"slope {slope(xs, red):.3f} (raw {slope(xs, raw):.3f})")
        expect(abs(slope(xs, red) - 4) < TOL, f"zero-eps Adam ({b1},{b2}): Gamma ~ (s/A)^4, first order cancels")
        expect(abs(slope(xs, red)) > TOL, "  negative control: the shipped Gamma = 2u (slope 0) is rejected")
        expect(abs(slope(xs, red) - 2) > TOL, "  negative control: the linearised law (slope 2) is rejected here")
    res = [adam_lrv(x, 0.5, 0.8, 1.0) for x in xs]
    raw = np.array([r[0] for r in res])
    out["eps"] = raw
    print(f"   eps=A betas=(0.5,0.8): Gamma/x^2 = {np.round(raw / xs**2, 4)} (theory eps^2/(A+eps)^4 = 0.0625), "
          f"slope {slope(xs, raw):.3f}")
    expect(abs(slope(xs, raw) - 2) < TOL, "co-scaled eps = A: Gamma ~ (s/A)^2 (linearised law holds)")
    expect(abs(raw[0] / xs[0] ** 2 - 1 / 16) < 0.004, "  its constant is the DC susceptibility eps^2/(A+eps)^4")
    return {"xs": xs, **out}


# ---------------------------------------------------------------- 4. family invariance for linear filters
def linear_invariance() -> None:
    """R = Gamma / (m^2 K) for a linear filter: m = G A, Gamma = sum over lags of the autocovariance = G^2 s^2."""
    A_, s_, K = 0.3, 1.0, 256
    ratios, planted = [], []
    for beta in (0.0, 0.5, 0.9, 0.99):
        for corrected in (True, False):
            w = (1 - beta if corrected else 1.0) * beta ** np.arange(4000)
            auto = np.correlate(w, w, mode="full")          # autocovariance over every lag, per unit s^2
            gamma, m = auto.sum() * s_**2, w.sum() * A_
            ratios.append(gamma / (m * m * K))
            planted.append((w @ w) * s_**2 / (m * m * K))     # per-step variance in place of the integrated one
    expect(np.allclose(ratios, s_**2 / (A_**2 * K), rtol=1e-9),
           "linear filters: Gamma/(m^2 K) = s^2/(A^2 K) at every beta and gain (lr cancels identically)")
    expect(np.ptp(planted) / np.mean(planted) > 0.5,
           "negative control: the per-step variance in Gamma's place does move with beta (the check can fail)")


# ---------------------------------------------------------------- 5. two-model witness
def witness(sim: dict) -> None:
    """Family A/s = rho K^-1/2: K2 = 4 K1 doubles x = s/A. R = Gamma/(m^2 K); lr cancels, betas are fixed."""
    xs = sim["xs"]
    for key in ((0.5, 0.8), (0.8, 0.5), (0.0, 0.9)):
        g = sim[key]
        r = (g[2] / g[1]) / 4
        print(f"   zero-eps Adam {key}: R(4K)/R(K) = {r:.3f}")
        expect(abs(r - 4) < 0.6, f"witness {key}: diffusion^2/drift^2 quadruples from K to 4K at every lr (no family)")
    r = (sim["eps"][2] / sim["eps"][1]) / 4
    print(f"   eps=A control: R(4K)/R(K) = {r:.3f}")
    expect(abs(r - 1) < 0.15, "control: with co-scaled eps the same two points share R (joint match exists)")
    worst = sim[(0.5, 0.8)][2] / 1.0
    print(f"   size of the unmatched term at s/A = 0.2: Gamma = {worst:.2e}; R = Gamma/K <= {worst:.1e}/K")


if __name__ == "__main__":
    print("1. golden audit")
    golden_audit()
    print("2. exponent algebra")
    algebra()
    print("3. simulation")
    sim = simulation()
    print("4. family invariance")
    linear_invariance()
    print("5. two-model witness")
    witness(sim)
    print(f"\n{'PASS' if not failures else 'FAIL'}: {len(failures)} failed")
    sys.exit(bool(failures))
