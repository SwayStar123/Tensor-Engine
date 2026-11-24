"""Focus 1 (numpy): the token-input floor, the rate bound, the collapse exclusion, and a worst-case replacement.

    python f1_floor.py TOKENS.npy

A  constants of the declared unigram table on this shard.
B  the floor: 1/P_eff = sum_u (c_u/P) a_u^2 / sum_u a_u^2 <= c_max/P for token-summed cotangents a, checked on an
   executed sign step at finite n. Control: a common feature component breaks it.
C  the answer's uniform off-diagonal map: the mean share a fan of 43 needs.
D  the answer's rate bound on the mean share and its exclusion steps.
E  a worst-case floor at step t (any cotangent, any off-diagonal structure): from Adam's per-coordinate bound alone,
   sqrt(1/P_eff,t) <= (1 + a)/(1 - a) (sqrt(lambda_0) + sqrt(sum_u (c_u/P) b_u^2/(1 - b_u))),  b_u = a sqrt(n)/|e_u|.
"""
import math
import sys

import numpy as np

VOCAB, POSITIONS, STEPS, WARMUP, FINAL, B1, B2 = 50304, 256 * 1024, 512, 0.02, 0.1, 0.9, 0.95


def schedule(step):
    """`experiments.release.train._schedule` at the demo's 512 steps."""
    warm = max(1, round(STEPS * WARMUP))
    if step < warm:
        return (step + 1) / warm
    return FINAL + (1 - FINAL) * (1 + math.cos(math.pi * (step + 1 - warm) / max(1, STEPS - warm))) / 2


def c_adam(t):
    """max |m_hat / sqrt(v_hat)| after t steps (Cauchy-Schwarz; needs B1^2 < B2)."""
    r = B1 * B1 / B2
    return (1 - B1) / (1 - B1**t) * math.sqrt((1 - B2**t) / (1 - B2) * (1 - r**t) / (1 - r))


def moved(t, base):
    """a_t: the most one coordinate stepping at lr ``base`` has moved after t updates."""
    return base * sum(schedule(k) * c_adam(k + 1) for k in range(t))


def fan(p_eff):
    return math.pi * p_eff / 2 - 1


def sign_action(features, counts, cotangent, rng):
    """1/P_eff of an executed sign step: rows g = cotangent-weighted sums of token features (m x n), tested on the
    batch's own uses (P300 (8) solved for 1/P_eff; no 1/n term is removed: that term is the plug-in Gram's, T1.7)."""
    n = features.shape[1]
    step = np.sign(cotangent @ features)
    out = (step @ features.T) ** 2 @ counts
    energy = counts @ (features**2).sum(1)
    return (out.mean() / energy - 1) * math.pi / (2 * (n - 1))


def main():
    tokens = np.load(sys.argv[1])
    rng = np.random.default_rng(3)
    p = np.bincount(tokens, minlength=VOCAB) / len(tokens)
    pi2, pi3, p_max = (p**2).sum(), (p**3).sum(), p.max()
    print(f"A  shard tokens {len(tokens)}: pi_2 {pi2:.7f} (1/pi_2 {1 / pi2:.1f}), pi_2/pi_3 {pi2 / pi3:.2f} "
          f"(h {fan(pi2 / pi3):.1f}), 1/p_max {1 / p_max:.2f} (h {fan(1 / p_max):.1f}), "
          f"tokens with P p >= 1: {(POSITIONS * p >= 1).sum()}")
    for share in (0.042, 0.053):
        print(f"   top eigen-share {share}: P_eff >= {1 / share:.1f}, h >= {fan(1 / share):.1f}")

    print("B  floor on an executed sign step (n = 256, m = 64 rows, 3 seeds); c_max/P of the drawn batch")
    for seed in range(3):
        rng = np.random.default_rng(seed)
        counts = rng.multinomial(POSITIONS, p).astype(float)
        used = np.nonzero(counts)[0]
        c = counts[used]
        e = rng.standard_normal((len(used), 256))
        x = e * math.sqrt(256) / np.linalg.norm(e, axis=1, keepdims=True)
        top = c.max() / POSITIONS
        laws = {"white": np.sqrt(c) * rng.standard_normal((64, len(c))),
                "token-blind mean": np.tile(c, (64, 1)) + 1e-9 * rng.standard_normal((64, len(c))),
                "rare tokens only": (c <= 2) * rng.standard_normal((64, len(c))),
                "adversarial (top token)": (c == c.max()) * np.ones((64, 1))}
        found = {k: sign_action(x, c, a, rng) for k, a in laws.items()}
        ideal = {k: float(((a**2 @ c) / (a**2).sum(1)).mean() / POSITIONS) for k, a in laws.items()}
        print(f"   seed {seed}: 1/P_eff executed (identity): c_max/P {top:.5f}; "
              + "; ".join(f"{k} {found[k]:.5f} ({ideal[k]:.5f})" for k in laws))
        common = rng.standard_normal(256)
        for q in (0.05, 0.2):
            y = math.sqrt(1 - q) * x + math.sqrt(q) * common
            print(f"      control, common component q = {q}: token-blind mean reads "
                  f"{sign_action(y, c, laws['token-blind mean'], rng):.5f}, white "
                  f"{sign_action(y, c, laws['white'], rng):.5f} (bound {top:.5f})")

    print("C  uniform off-diagonal map: mean share s = q + (1 - q) pi_2 at which the fan is 43")
    need = (43 + 1) * 2 / math.pi
    q_white = math.sqrt((1 / need - pi2) / (1 - pi2))
    roots = np.roots([1, 2 * pi2 - 1 / need - pi3, pi3 - pi2 / need])   # (q^2 + 2 q pi2 + pi3)(1+o(q)) = (q + pi2)/need
    q_signal = max(r.real for r in roots)
    exact = lambda q: (q * q + 2 * q * (1 - q) * pi2 + (1 - q) ** 2 * pi3) / (q + (1 - q) * pi2)
    lo, hi = 0.0, 0.5
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if exact(mid) < 1 / need else (lo, mid)
    print(f"   white: q {q_white:.4f}, s {q_white + (1 - q_white) * pi2:.4f};  token-blind mean: q {lo:.4f} "
          f"(small-q root {q_signal:.4f}), s {lo + (1 - lo) * pi2:.4f}")
    s_need = {"signal": lo + (1 - lo) * pi2, "white": q_white + (1 - q_white) * pi2}

    print("D  rate bound sqrt(s_t) <= (sqrt(s_0) + 2a)(1 + a)/(1 - a), s_0 = pi_2")
    for log2 in (-7, -8, -9):
        base = 2.0**log2
        bound = lambda t: ((math.sqrt(pi2) + 2 * moved(t, base)) * (1 + moved(t, base)) / (1 - moved(t, base))) ** 2
        last = {k: max((t for t in range(1, 200) if moved(t, base) < 1 and bound(t) < v), default=0)
                for k, v in s_need.items()}
        vacuous = next(t for t in range(1, 513) if moved(t, base) >= 1 or bound(t) >= 1)
        print(f"   base 2^{log2}: s <= " + ", ".join(f"{bound(t):.4f} (t={t})" for t in (4, 8, 16, 20))
              + f"; a fan of 43 excluded through t = {last['signal']} (signal) / {last['white']} (white); "
              f"vacuous from t = {vacuous}")

    print("E  worst-case floor at step t (any cotangent, any table movement within Adam's per-coordinate bound)")
    for n in (256, 1024):
        counts = np.random.default_rng(0).multinomial(POSITIONS, p).astype(float)
        used = np.nonzero(counts)[0]
        e = np.random.default_rng(1).standard_normal((len(used), n))
        norms = np.linalg.norm(e, axis=1) / math.sqrt(n)
        y = np.sqrt(counts[used])[:, None] * e / norms[:, None] / math.sqrt(n)
        lam0 = np.linalg.eigvalsh(y.T @ y)[-1] / POSITIONS
        weight = counts[used] / POSITIONS
        print(f"   n = {n}: lambda_0 {lam0:.5f} (c_max/P {counts.max() / POSITIONS:.5f}), least row norm / sqrt(n) "
              f"{norms.min():.3f}")
        for log2 in (-7, -8, -9):
            base = 2.0**log2
            def floor(t):
                a = moved(t, base)
                b = a / norms
                if a >= 1 or b.max() >= 1:
                    return 1.0
                spread = math.sqrt(weight @ (b * b / (1 - b)))
                return max(1.0, ((1 - a) / (1 + a)) ** 2 / (math.sqrt(lam0) + spread) ** 2)
            holds = {level: max((t for t in range(1, 513) if floor(t) > level), default=0) for level in (16, 6, 2)}
            print(f"      base 2^{log2}: P_eff >= " + ", ".join(f"{floor(t):.1f} (t={t})" for t in (4, 8, 12, 16, 24, 32))
                  + f"; above 16 / 6 / 2 through t = {holds[16]} / {holds[6]} / {holds[2]}")


if __name__ == "__main__":
    main()
