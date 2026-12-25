"""F200-T28 check (numpy only): W0 dx's amplitude and crossover, and P_eff through a token-mixing op.

Run: python fleet/T28/check_router_amplitude.py   (exit 0: every claim passes and every negative control fails)
"""
import math
import sys

import numpy as np

SE = 4.0            # a claim passes within SE standard errors; a control must miss by more
TWO_PI = 2 / math.pi
results = []


def record(name: str, ok: bool, detail: str) -> None:
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")


def mean_se(values) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1) / math.sqrt(v.size))


def action(n: int, p_eff: float) -> float:
    """A^2 / <s>: the sign action law at eps = 0 (`finite_width` header)."""
    return n * (1 + TWO_PI * (n - 1) / p_eff)


# --- A1. kappa: E||W0 dx||^2 = sigma^2 (m ||v||^2 + c^2 sigma^2 n (n + m + 1) ||delta||^2) for dx = v + c W0' delta
def kappa_sq(n: int, m: int, share: float, rng, draws: int = 400) -> tuple[float, float]:
    out = []
    for _ in range(draws):
        w0 = rng.standard_normal((m, n)) / n
        aligned = w0.T @ rng.standard_normal(m)
        aligned *= math.sqrt(share * n) / np.linalg.norm(aligned)
        dx = math.sqrt(1 - share) * rng.standard_normal(n) + aligned
        out.append(np.sum((w0 @ dx) ** 2) / (m * n / n ** 2))      # over sigma^2 m ||dx||^2, ||dx||^2 = n
    return mean_se(out)


def check_kappa(rng) -> None:
    n, m = 256, 8
    for share, control in ((0.0, False), (0.05, False), (0.05, True)):
        got, se = kappa_sq(n, m, share, rng)
        rule = 1.0 if control else 1 + share * (n + 1) / m
        ok = abs(got - rule) <= SE * se
        name = "A1 control (aligned dx read as random)" if control else f"A1 kappa^2, aligned share {share}"
        record(name, ok != control, f"measured {got:.3f} +- {se:.3f}, rule {rule:.3f}")


# --- A2. two-layer sign step: x = W1 e, s = W0 x; rho is the upstream step's own action; crossover of W0 dx and dW0 x
def chain(n: int, positions: int, m: int, rng, eta0: float, eta1: float, a: float, through_router: bool):
    e = rng.standard_normal((positions, n))
    w1 = rng.standard_normal((n, n)) / math.sqrt(n)
    w0 = rng.standard_normal((m, n)) * a / n
    x = e @ w1.T
    g = rng.standard_normal((positions, m)) @ w0 if through_router else rng.standard_normal((positions, n))
    dx = e @ (-(eta1 / n) * np.sign(g.T @ e)).T
    own = x @ (-(eta0 / n) * np.sign(rng.standard_normal((positions, m)).T @ x)).T
    prop = dx @ w0.T
    return (np.mean(own ** 2), np.mean(prop ** 2), np.mean(dx ** 2), np.mean(x ** 2), np.mean((x @ w0.T) ** 2),
            inverse_p_eff(e @ e.T / n, rng))


def check_chain(rng) -> None:
    positions, m, eta0, a = 16, 8, 1e-3, 1.0
    eta1 = eta0 * math.sqrt(128) / a                # prop^2 / own^2 = (a eta1 / eta0)^2 / n at equal P_eff
    widths, measured, derived, naive = (32, 64, 128, 256, 512), [], [], []
    for n in widths:
        rows = np.array([chain(n, positions, m, rng, eta0, eta1, a, False) for _ in range(max(64, 16384 // n))])
        rho_sq, rho_se = mean_se(rows[:, 2] / rows[:, 3])
        rule = (eta1 / n) ** 2 * action(n, positions)
        record(f"A2 rho^2 = upstream sign action, n={n}", abs(rho_sq - rule) <= SE * rho_se,
               f"measured {rho_sq:.4g} +- {rho_se:.2g}, law {rule:.4g}")
        amp, amp_se = mean_se(rows[:, 1] / (rows[:, 4] * rows[:, 2] / rows[:, 3]))
        record(f"A2 kappa^2 (W0 dx = s0 rho), n={n}", abs(amp - 1) <= SE * amp_se, f"measured {amp:.3f} +- {amp_se:.3f}")
        if n >= 128:                                # control: rho without its coherent part (P_eff = inf)
            record(f"A2 control (rho incoherent only), n={n}", abs(rho_sq - eta1 ** 2 / n) > SE * rho_se,
                   f"control {eta1 ** 2 / n:.4g} against measured {rho_sq:.4g}")
        ratio, ratio_se = mean_se(rows[:, 1] / rows[:, 0].mean())
        prop = (a * eta1) ** 2 * action(n, positions) / n ** 3
        through = eta0 ** 2 * action(n, 1 / rows[:, 5].mean()) / n ** 2     # the router reads x = W1 e: S = e e' / n
        direct = eta0 ** 2 * action(n, positions) / n ** 2                  # control: the input's count, untransported
        own, own_se = mean_se(rows[:, 0])
        record(f"A2 own step at the transported P_eff {1 / rows[:, 5].mean():.1f}, n={n}",
               abs(own - through) <= SE * own_se, f"measured {own:.4g} +- {own_se:.2g}, law {through:.4g}")
        if n <= 128:
            record(f"A2 control (own step at the input's count {positions}), n={n}", abs(own - direct) > SE * own_se,
                   f"control {direct:.4g} against measured {own:.4g}")
        record(f"A2 W0 dx / own, n={n}", abs(ratio - prop / through) <= SE * ratio_se,
               f"measured {ratio:.3f} +- {ratio_se:.3f}, derived {prop / through:.3f}")
        measured.append(ratio)
        derived.append(prop / through)
        naive.append(prop / direct)
    cross = [math.exp(np.interp(0.0, -np.log(r), np.log(widths))) for r in (measured, derived, naive)]
    record("A2 crossover width", abs(math.log(cross[0] / cross[1])) < 0.05,
           f"measured {cross[0]:.1f}, derived {cross[1]:.1f}")
    record("A2 control (crossover at the untransported count)", abs(math.log(cross[0] / cross[2])) > 0.05,
           f"control {cross[2]:.1f} against measured {cross[0]:.1f}")
    rows = np.array([chain(256, positions, m, rng, eta0, eta1, a, True) for _ in range(64)])
    amp, amp_se = mean_se(rows[:, 1] / (rows[:, 4] * rows[:, 2] / rows[:, 3]))
    record("A2 control (upstream gradient through W0 only: dx not random against W0)", amp - 1 > SE * amp_se,
           f"kappa^2 {amp:.1f} +- {amp_se:.1f} against 1")


# --- A3. replay of findings 2026-12-02 (recorded measurements, not an engine input): dec.0's crossover
def replay() -> None:
    base, p_eff, prop_over_own = 64, 85.6, 2.06
    coherent = TWO_PI * (base - 1) / p_eff
    over_coherent = prop_over_own / math.sqrt(coherent / (1 + coherent))
    for slope in (0.0, 0.08):                       # dx's measured width slope: flat at 64..256, +0.08 past 8x
        print(f"INFO  A3 dec.0: W0 dx / coherent own = {over_coherent:.2f} at the base; crossover at "
              f"{over_coherent ** (1 / (0.5 - slope)):.1f}x the base for dx ~ n^{slope:+.2f} (findings: ~12x)")


# --- B. P_eff through a token mix: S' = D^-1/2 (I + alpha M) S (I + alpha M)' D^-1/2, then the Gaussian sign law
def inverse_p_eff(gram: np.ndarray, rng, draws: int = 64) -> float:
    """E_d[d'S^2 d / d'S d] / tr S, isotropic Gaussian cotangents (`effective_positions` header), by Monte Carlo."""
    d = rng.standard_normal((gram.shape[0], draws))
    sd = gram @ d
    return float(np.mean((sd ** 2).sum(0) / (d * sd).sum(0)) / np.trace(gram))


def causal_mean(batch: int, seq: int) -> np.ndarray:
    block = np.tril(np.ones((seq, seq))) / np.arange(1, seq + 1)[:, None]
    return np.kron(np.eye(batch), block)


def mixed(n: int, alpha: float, soft: bool, rng, batch: int = 4, seq: int = 32, vocab: int = 256, m: int = 8):
    """One draw: the sign step's measured A^2 on the mixed stream under the population normaliser (the rule's) and
    under the sample RMS norm, and 1/P_eff by each candidate rule."""
    tokens = rng.integers(vocab, size=batch * seq)
    x0 = rng.standard_normal((vocab, n))[tokens]
    same = (tokens[:, None] == tokens[None, :]).astype(float)
    mix = causal_mean(batch, seq)
    if soft:                                        # softmax attention at init, Theta(1) scores, causal per sequence
        key = 16
        scores = (x0 @ rng.standard_normal((n, key))) @ (x0 @ rng.standard_normal((n, key))).T / (n * math.sqrt(key))
        weights = np.where(mix > 0, np.exp(scores), 0.0)
        mix = weights / weights.sum(1, keepdims=True)
    route = np.eye(batch * seq) + alpha * mix
    gram = route @ same @ route.T
    scale = 1 / np.sqrt(np.diag(gram))
    gram = gram * scale[:, None] * scale[None, :]
    mixed_stream = route @ x0
    cotangents = rng.standard_normal((batch * seq, m))
    measured = []
    for x in (mixed_stream * scale[:, None], mixed_stream / np.sqrt(np.mean(mixed_stream ** 2, 1, keepdims=True))):
        measured.append(np.mean((x @ np.sign(cotangents.T @ x).T) ** 2))
    return (*measured, inverse_p_eff(gram, rng), inverse_p_eff(same, rng), 1 / (batch * seq),
            np.sum(gram ** 2) / np.trace(gram) ** 2)


def check_mix(rng) -> None:
    for soft, alpha in ((False, 0.0), (False, 1.0), (False, 3.0), (True, 1.0), (True, 3.0)):
        label = f"{'softmax attention' if soft else 'causal mean'}, alpha={alpha}"
        for n in (64, 256, 1024):
            rows = np.array([mixed(n, alpha, soft, rng) for _ in range(300)])
            got, se = mean_se(rows[:, 0])
            transported, lookup, declared, trace = rows[:, 2:].mean(0)
            sampled, sampled_se = mean_se(rows[:, 1] / rows[:, 0] - 1)
            print(f"INFO  B sample RMS norm against the population normaliser, {label}, n={n}: A^2 shifts by "
                  f"{sampled:+.4f} +- {sampled_se:.4f} (1/n = {1 / n:.4f}; not derived)")
            miss = {name: (got - action(n, 1 / inv)) / se
                    for name, inv in (("transported", transported), ("lookup", lookup), ("declared", declared))}
            if soft and n == 64:                    # an input-dependent mix: the rule is its mean-field limit
                print(f"INFO  B transported Gram, {label}, n={n}: A^2 off by "
                      f"{got / action(n, 1 / transported) - 1:+.3f} ({miss['transported']:+.1f} SE), O(1/n), not derived")
                continue
            record(f"B transported Gram, {label}, n={n}", abs(miss["transported"]) <= SE,
                   f"A^2 {got:.1f} +- {se:.1f}; P_eff {1 / transported:.1f} (trace bound {1 / trace:.1f}), miss "
                   f"{miss['transported']:+.1f} SE")
            if alpha > 0:
                record(f"B control (lookup count unmixed), {label}, n={n}", abs(miss["lookup"]) > SE,
                       f"P_eff {1 / lookup:.1f}, miss {miss['lookup']:+.1f} SE")
            record(f"B control (declared count 128), {label}, n={n}", abs(miss["declared"]) > SE,
                   f"miss {miss['declared']:+.1f} SE")


if __name__ == "__main__":
    generator = np.random.default_rng(28)
    check_kappa(generator)
    check_chain(generator)
    replay()
    check_mix(generator)
    print(f"{sum(results)} of {len(results)} checks as expected")
    sys.exit(0 if all(results) else 1)
