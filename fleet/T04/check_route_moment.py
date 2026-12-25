"""F200-T04 check: the init moment of a normalised top-k route's output along the expert axes, and where it meets eps.

Model under test (Kimi LatentMoE, `experiments/models/kimi.py`): N = N0 g experts, k = k0 g selected, per-expert hidden
width ff = m / g, v_e = W_out,e h_e (W_out entries i.i.d. zero-mean, variance c^2 / ff), weights w_e = s_e / sum_S s
over the top-k S of the sigmoid scores, routed = sum_S w_e v_e. Claims checked (REPORT.md S1-S5):
  S1 exact   E routed_i^2 = c^2 E[q_h] E[sum_S w_e^2]          (member maps independent, zero-mean)
  S2 exact   1/k <= sum_S w_e^2 <= 1, so E routed_i^2 >= c^2 E[q_h] / (k0 g) at every g
  S3 model   k sum_S w_e^2 -> kappa(a, rho) = E[s^2 | l > t] / E[s | l > t]^2, t = rho Phi^-1(1 - a), a = k / N
  S4 exact   the moment meets eps at g* = M(1) kappa(g*) / (kappa(1) eps) >= c^2 E[q_h] / (k0 eps)
  S5 exact   along N alone (k fixed) the moment has order 0
  S1 needs only member values zero-mean and pairwise uncorrelated given the scores: W_out alone tied keeps it
  (the private sign-symmetric hiddens decorrelate them; not asserted here).
Negative controls (the check must reject both): every member map tied (equal values); unnormalised weights.
Run: python fleet/T04/check_route_moment.py   (numpy only, ~1 min)."""
import math
import sys

import numpy as np

D, M_LATENT, N0, K0, RHO, C_OUT = 128, 64, 4, 2, 1.0, 1.0
GS = (1, 2, 4, 8, 16)
DRAWS, POSITIONS, SIGMAS = 120, 64, 4.0


def situ(a, b, beta1=4.0, beta2=25.0):
    return beta1 * np.tanh(a / beta1) / (1 + np.exp(-a)) * beta2 * np.tanh(b / beta2)


def select(scores, k):
    """Normalised and raw weights of the k largest scores, zero elsewhere."""
    index = np.argpartition(-scores, k - 1, axis=-1)[..., :k]
    raw = np.zeros_like(scores)
    np.put_along_axis(raw, index, np.take_along_axis(scores, index, -1), -1)
    return raw / raw.sum(-1, keepdims=True), raw


def simulate(g, rng, n0=N0, k0=K0, tied=False, normalize=True):
    """Per weight draw: the routed output's mean square, the hidden's q_h, and sum_S w^2 of this draw's scores."""
    n, k, ff = n0 * g, k0 * g, M_LATENT // g
    out = np.empty((DRAWS, 3))
    for t in range(DRAWS):
        x = rng.standard_normal((POSITIONS, D))
        x /= np.sqrt((x * x).mean(-1, keepdims=True))                   # the pre-norm's output: unit RMS rows
        z = x @ rng.standard_normal((D, M_LATENT)) / math.sqrt(D)
        scores = 1 / (1 + np.exp(-RHO * x @ rng.standard_normal((D, n)) / math.sqrt(D)))
        members = 1 if tied else n          # tied: every member holds the same maps, so the same value
        gate = np.broadcast_to(rng.standard_normal((members, ff, M_LATENT)), (n, ff, M_LATENT)) / math.sqrt(M_LATENT)
        up = np.broadcast_to(rng.standard_normal((members, ff, M_LATENT)), (n, ff, M_LATENT)) / math.sqrt(M_LATENT)
        hidden = situ(np.einsum("pm,efm->pef", z, gate), np.einsum("pm,efm->pef", z, up))
        w_out = rng.standard_normal((members, M_LATENT, ff)) * C_OUT / math.sqrt(ff)
        values = np.einsum("pef,eif->pei", hidden, np.broadcast_to(w_out, (n, M_LATENT, ff)))
        weights, raw = select(scores, k)
        routed = np.einsum("pe,pei->pi", weights if normalize else raw, values)
        out[t] = (routed ** 2).mean(), (hidden ** 2).mean(), (weights ** 2).sum(-1).mean()
    return out


def weight_square(n, k, rng, draws=200_000):
    """E sum_S w^2 from the scores' law alone (i.i.d. N(0, RHO^2) logits): independent of `simulate`'s draws."""
    weights, _ = select(1 / (1 + np.exp(-RHO * rng.standard_normal((draws, n)))), k)
    s = (weights ** 2).sum(-1)
    return s.mean(), s.std() / math.sqrt(draws)


def kappa_limit(a):
    """S3's kappa by Gauss-Legendre on the tail l > t (no sampling)."""
    from statistics import NormalDist
    t = RHO * NormalDist().inv_cdf(1 - a)
    u, w = np.polynomial.legendre.leggauss(200)
    l = t + (u + 1) * (12 * RHO - t) / 2
    density = np.exp(-l * l / (2 * RHO * RHO)) * w
    s = 1 / (1 + np.exp(-l))
    return (s * s * density).sum() * density.sum() / (s * density).sum() ** 2


def mean_se(x):
    return x.mean(), x.std(ddof=1) / math.sqrt(len(x))


def identity_holds(g, rng, **kw):
    """S1 at granularity g: measured moment against c^2 q_h E sum w^2, in standard errors."""
    runs = simulate(g, rng, **kw)
    moment, se = mean_se(runs[:, 0])
    q, q_se = mean_se(runs[:, 1])
    s, s_se = weight_square(N0 * g, K0 * g, rng)
    predicted = C_OUT ** 2 * q * s
    band = SIGMAS * math.hypot(se, predicted * math.hypot(q_se / q, s_se / s))
    return abs(moment - predicted) <= band, moment, predicted, band, q


def main():
    rng = np.random.default_rng(20261225)
    failures = []

    def expect(ok, what):
        print(("ok   " if ok else "FAIL ") + what)
        if not ok:
            failures.append(what)

    kappa = kappa_limit(K0 / N0)
    moments, lows = {}, {}
    print(f"kappa_inf(a={K0 / N0}, rho={RHO}) = {kappa:.5f}")
    for g in GS:
        ok, moment, predicted, band, q = identity_holds(g, rng)
        moments[g], lows[g] = moment, C_OUT ** 2 * q / (K0 * g)
        expect(ok, f"S1 g={g}: moment {moment:.5f} = c^2 q_h E sum w^2 {predicted:.5f} (band {band:.5f})")
        expect(moment + band >= lows[g], f"S2 g={g}: moment >= c^2 q_h / k = {lows[g]:.5f}")
        s, s_se = weight_square(N0 * g, K0 * g, rng)
        print(f"     S3 g={g}: k sum w^2 = {K0 * g * s:.5f} (limit {kappa:.5f}, gap {K0 * g * s - kappa:+.5f})")
    gaps = [abs(K0 * g * weight_square(N0 * g, K0 * g, rng)[0] - kappa) for g in (1, 4, 16)]
    expect(gaps[0] > gaps[1] > gaps[2] and gaps[2] < 0.01, f"S3: |k sum w^2 - kappa| falls with k: {gaps}")
    slope = np.polyfit(np.log(GS), np.log([moments[g] for g in GS]), 1)[0]
    expect(abs(slope + 1) < 0.05, f"moment order along granularity {slope:+.3f} (derived -1)")

    # S4: an eps placed at the derived moment of g = 4 is met there and nowhere else on the grid
    eps = moments[1] * weight_square(N0 * 4, K0 * 4, rng)[0] / weight_square(N0, K0, rng)[0]
    expect(moments[2] > eps > moments[8] and abs(moments[4] / eps - 1) < 0.05,
           f"S4: eps={eps:.5f} met at g*=4: M(2)={moments[2]:.5f} M(4)={moments[4]:.5f} M(8)={moments[8]:.5f}")
    conservative = lows[1] / eps
    expect(conservative <= 4, f"S4: the lower bound's location {conservative:.3f} <= the true crossover 4")
    default = float(np.finfo(np.float32).eps)
    print(f"     S4 at RMSNorm's float32 default eps {default:.3g}: g* >= {lows[1] / default:.3g}, "
          f"against the largest build g = latent = {M_LATENT}")

    # S5: N alone (k fixed): order 0, k sum w^2 stays in [1, kappa(1)]
    alone = [K0 * weight_square(N0 * g, K0, rng)[0] for g in GS]
    expect(all(1 <= v <= alone[0] + 1e-3 for v in alone), f"S5: k sum w^2 along N at k={K0}: {np.round(alone, 4)}")

    # negative controls: the same test must reject a tied member map and unnormalised weights
    tied = identity_holds(8, rng, tied=True)
    expect(not tied[0], f"control (all member maps tied) rejected: moment {tied[1]:.5f} vs S1 {tied[2]:.5f}")
    raw = identity_holds(8, rng, normalize=False)
    expect(not raw[0], f"control (unnormalised) rejected: moment {raw[1]:.5f} vs S1 {raw[2]:.5f}")
    print("FAILED" if failures else "PASSED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
