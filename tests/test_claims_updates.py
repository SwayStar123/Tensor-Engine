"""Area Updates: `rules.update_gains` computes from the update claims (tensor_engine/claims/updates.py).

(a) the claims' exponent readings reproduce what the rule computes now, for every update structure;
(b) changing a claim's coefficient changes the rule (no literal of its own). The (b) tests marked
"needs rule integration" pass once rules.update_gains routes through the claims."""
import math
from fractions import Fraction as F

import pytest
import torch

from tensor_engine import Mono, rules
from tensor_engine.claims import (ALIGNED_UPDATE_ACTION, FLAT_UPDATE_ACTION, INDEPENDENT_UPDATE_ACTION,
                                  LINEAR_INIT_FORWARD, NEWTON_SCHULZ_BAND, SIGN_UPDATE_COHERENCE)
from tensor_engine.exponents import ONE
from tests import bands
from tests.patching import patch_claim, with_constants

# fans and position counts over one or several axes (incl. crossovers where neither term dominates)
FANS = [Mono.of(width=1), Mono.of(width=2), Mono.of(width=1, heads=1), Mono.of(width="1/2", depth=1), ONE]
POSITIONS = [ONE, Mono.of(seq=1), Mono.of(width=1), Mono.of(width=3), Mono.of(batch=1, seq=1)]


def _with_terms(claim, terms):
    """``claim`` with other terms, its counts those still among their arguments."""
    arguments = {name for term in terms for name, _ in term}
    counts = tuple(name for name in claim.counts or () if name in arguments)
    return claim.__class__(**{**claim.__dict__, "terms": terms, "counts": counts})


# ----- (a) the claims reproduce the current rule --------------------------------------------------

@pytest.mark.parametrize("fi", FANS)
@pytest.mark.parametrize("fo", FANS)
def test_flat_claim_matches_rule(fi, fo):
    rank = fi.min(fo)
    # without a rank cap (R >= every fan, the default "full"): the claim's first term
    (claimed,) = rules._present(FLAT_UPDATE_ACTION, update=ONE, fan_in=fi, rank=rank, x=ONE)
    assert rules.update_gains(fi, fo, "flat") == [claimed]
    # the full reading: entries of scale u, input RMS x
    u, x = Mono.of(width=-1), Mono.of(depth="-1/2")
    (full,) = rules._present(FLAT_UPDATE_ACTION, update=u, fan_in=fi, rank=rank, x=x)
    assert full == u + claimed + x


@pytest.mark.parametrize("fi", FANS)
@pytest.mark.parametrize("cap", POSITIONS)
def test_flat_claim_rank_cap_reading(fi, cap):
    """With a cap R on the rank (Muon at fewer positions per step than the fans), r = min(R, fi, fo) and
    fi - r/2 = max(fi - min(fi, fo)/2, fi - R/2): two terms. R = 1 is the aligned gain fi, R >= the fans the flat one."""
    fo = Mono.of(width=1)
    terms = FLAT_UPDATE_ACTION.exponent(update=ONE, fan_in=fi, rank=fi.min(fo), cap=cap, x=ONE)
    assert terms == [fi - fi.min(fo) / 2, fi - cap / 2]
    assert rules._prune(FLAT_UPDATE_ACTION.exponent(update=ONE, fan_in=fi, rank=fi.min(fo), cap=ONE, x=ONE)) == [fi]
    big = fi.max(fo) * 2
    assert rules._prune(FLAT_UPDATE_ACTION.exponent(update=ONE, fan_in=fi, rank=fi.min(fo), cap=big, x=ONE)) ==         [fi - fi.min(fo) / 2]


# needs rule integration
@pytest.mark.parametrize("fi", FANS)
@pytest.mark.parametrize("cap", POSITIONS)
def test_flat_rule_with_a_rank_cap(fi, cap):
    fo = Mono.of(width=1)
    claimed = rules._prune(FLAT_UPDATE_ACTION.exponent(update=ONE, fan_in=fi, rank=fi.min(fo), cap=cap, x=ONE))
    assert rules.update_gains(fi, fo, "flat", rank=cap) == claimed
    assert rules.update_gains(fi, fo, "flat", rank=ONE) == rules.update_gains(fi, fo, "aligned")


@pytest.mark.parametrize("fi", FANS)
def test_independent_claim_matches_rule(fi):
    (claimed,) = INDEPENDENT_UPDATE_ACTION.exponent(update=ONE, fan_in=fi, x=ONE)
    for positions in POSITIONS:
        assert rules.update_gains(fi, fi, "independent", positions) == [claimed]
    # same mathematics as the init forward rule (there x is fixed, here random and independent of dW)
    u, x = Mono.of(width=-1), Mono.of(depth=1)
    assert INDEPENDENT_UPDATE_ACTION.exponent(update=u, fan_in=fi, x=x) == \
        LINEAR_INIT_FORWARD.exponent(sigma=u, fan_in=fi, x=x, factor=ONE)


@pytest.mark.parametrize("fi", FANS)
@pytest.mark.parametrize("positions", POSITIONS)
def test_sign_claim_matches_rule(fi, positions):
    claimed = rules._prune(SIGN_UPDATE_COHERENCE.exponent(fan_in=fi, positions=positions))
    assert rules.update_gains(fi, fi, "sign", positions) == claimed
    # and the backward use (fans swapped)
    assert rules.update_gains(fi, Mono.of(width=1), "sign", positions) == claimed


@pytest.mark.parametrize("fi", FANS)
def test_aligned_claim_matches_rule(fi):
    (claimed,) = ALIGNED_UPDATE_ACTION.exponent(update=ONE, fan_in=fi, x=ONE)
    assert rules.update_gains(fi, fi, "aligned") == [claimed]


def test_sign_limits():
    """Coherent (P_eff fixed) gives the aligned gain fan_in; P_eff >= fan_in gives the CLT gain fan_in/2."""
    n = Mono.of(width=1)
    assert rules._prune(SIGN_UPDATE_COHERENCE.exponent(fan_in=n, positions=ONE)) == [n]
    assert rules._prune(SIGN_UPDATE_COHERENCE.exponent(fan_in=n, positions=n * 2)) == [n / 2]
    assert rules._prune(SIGN_UPDATE_COHERENCE.exponent(fan_in=n, positions=n / 2)) == [n * F(3, 4)]


# ----- (b) the rule takes its coefficients from the claims -----------------------------------------

# needs rule integration
def test_flat_rule_uses_its_claim(monkeypatch):
    n, m = Mono.of(width=2), Mono.of(width=1)
    assert rules.update_gains(n, m, "flat") == [n - m / 2]
    changed = _with_terms(FLAT_UPDATE_ACTION, ((("update", F(1)), ("fan_in", F(1)), ("rank", F(-1, 4)),
                                                ("x", F(1))),))
    patch_claim(monkeypatch, rules, "FLAT_UPDATE_ACTION", changed)
    assert rules.update_gains(n, m, "flat") == [n - m / 4]


# needs rule integration
def test_independent_rule_uses_its_claim(monkeypatch):
    n = Mono.of(width=1)
    assert rules.update_gains(n, n, "independent") == [n / 2]
    changed = _with_terms(INDEPENDENT_UPDATE_ACTION, ((("update", F(1)), ("fan_in", F(1, 3)), ("x", F(1))),))
    patch_claim(monkeypatch, rules, "INDEPENDENT_UPDATE_ACTION", changed)
    assert rules.update_gains(n, n, "independent") == [n / 3]


# needs rule integration
def test_sign_rule_uses_its_claim(monkeypatch):
    n, p = Mono.of(width=1), Mono.of(seq=1)
    assert rules.update_gains(n, n, "sign", p) == [n - p / 2, n / 2]
    changed = _with_terms(SIGN_UPDATE_COHERENCE, ((("fan_in", F(1)), ("positions", F(-1, 4))),
                                                  (("fan_in", F(1, 2)),)))
    patch_claim(monkeypatch, rules, "SIGN_UPDATE_COHERENCE", changed)
    assert rules.update_gains(n, n, "sign", p) == [n - p / 4, n / 2]


def test_executed_adam_fixed_direction_is_a_scaled_sign_update():
    """`sign_update_coherence` beyond step 1 (round 3): for g_t = alpha_t G the executed Adam step at eps = 0 is
    rho_t sign(G) with rho_t = m^^alpha / sqrt(v^^alpha), the same for every entry; through the executed linear map it acts
    as rho_t times the sign update."""
    from tensor_engine.torch_ops import linear
    from tensor_engine.calculus import transform_named
    gen = torch.Generator().manual_seed(33)
    G = torch.randn(5, 7, generator=gen, dtype=torch.float64)
    G[0, 0] = 0.0
    x = torch.randn(7, generator=gen, dtype=torch.float64)
    b1, b2 = 0.9, 0.999
    state, ma, va = {}, 0.0, 0.0
    for t in range(1, 40):
        alpha = 0.2 + 3.0 * torch.rand(1, generator=gen, dtype=torch.float64).item()
        if t % 7 == 0:
            alpha = -alpha                                    # sign changes of the schedule are allowed
        u = transform_named("adam").execute(alpha * G, state, t, (b1, b2), 0.0)
        ma = b1 * ma + (1 - b1) * alpha
        va = b2 * va + (1 - b2) * alpha ** 2
        rho = (ma / (1 - b1 ** t)) / math.sqrt(va / (1 - b2 ** t))
        expected = rho * torch.sign(G)
        expected[0, 0] = 0.0                                  # torch: 0 / 0 = nan at a zero entry; Lean: 0
        u = torch.nan_to_num(u, nan=0.0)
        assert torch.allclose(u, expected, rtol=1e-9, atol=1e-12)
        assert torch.allclose(linear(x, u, 1, 1, 0.3), rho * linear(x, torch.sign(G), 1, 1, 0.3), rtol=1e-9, atol=1e-12)


def test_sign_update_coherence_stays_conditional_on_the_response_reading():
    """The exponent reading needs mu^2 of order 1/P_eff, which only the Stated asserts: the bridge is conditional."""
    from tensor_engine.assumptions import CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE
    from tensor_engine.claims import credit
    from tools import formalization_map as fm
    assert credit.BRIDGES[SIGN_UPDATE_COHERENCE.name] == "conditional"
    assert CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE.name in fm.conditions(SIGN_UPDATE_COHERENCE)


def _uniform_unit(gen, *shape):
    """Uniform on [-sqrt 3, sqrt 3]: mean zero, E x^2 = 1, not Gaussian."""
    return (torch.rand(*shape, generator=gen, dtype=torch.float64) * 2 - 1) * 3 ** 0.5


def _laplace(gen, *shape):
    """Laplace(0, 1): a non-Gaussian remainder, nonzero almost surely."""
    magnitude = -torch.log(torch.rand(*shape, generator=gen, dtype=torch.float64))
    return magnitude * torch.sign(torch.rand(*shape, generator=gen, dtype=torch.float64) - 0.5)


def _sign_rows(shared_remainder, n, k, draws=200_000):
    """Draws of y = k sum_j sign(x_j + R_j) x_j through the executed linear map. ``shared_remainder``: one R for every
    j, so the pairs (x_j, G_j) are dependent across j."""
    from tensor_engine.torch_ops import linear
    gen = torch.Generator().manual_seed(41)
    x = _uniform_unit(gen, draws, n)
    update = torch.sign(x + _laplace(gen, draws, 1 if shared_remainder else n)).unsqueeze(1)    # (draws, 1, n)
    return torch.func.vmap(lambda xs, w: linear(xs, w, 1, 1, k))(x, update).squeeze(1)


def _se(draws):
    """Standard error of the mean of ``draws``."""
    return float(draws.std()) / len(draws) ** 0.5


def test_sign_response_identity_holds_off_the_gaussian_model():
    """Conjunct (A) of `sign_update_coherence` and its mean have no Gaussian hypothesis: x uniform, G = x + R with R
    Laplace, pairs independent across j; E y = k n mu and E y^2 = k^2 (n^2 mu^2 + n (1 - mu^2)) with mu = E[x sign G]
    from 4e6 held-out pairs, and Var y sits in the own term's band k^2 [(1 - s) n, n] (scaling, third conjunct) at s
    the held-out mu^2's upper end, below 1. Tolerances: the declared level's normal quantile over the five bands
    (`bands.z`) times the standard errors (the 2e5 draws' and mu's, propagated). One shared R (pairs dependent across
    j) misses E y^2 by more than 10 tolerances. Off the Gaussian model the response constant mu^2 P_eff (P_eff =
    (c^2 + v) / c^2 = 3: c = 1, Laplace(0, 1)'s v = 2) is not the stored 2/pi: the crossover needs its premise
    (`identity_under`)."""
    n, k, held = 16, 0.3, 4_000_000
    gen = torch.Generator().manual_seed(7)
    x = _uniform_unit(gen, held)
    z = x * torch.sign(x + _laplace(gen, held))
    mu, mu_se, quantile = float(z.mean()), _se(z), bands.z(tests=5)
    y = _sign_rows(False, n, k)
    predicted = k ** 2 * (n ** 2 * mu ** 2 + n * (1 - mu ** 2))
    tolerance = quantile * math.hypot(_se(y.square()), k ** 2 * 2 * (n ** 2 - n) * abs(mu) * mu_se)
    assert abs(float(y.square().mean()) - predicted) <= tolerance
    assert abs(float(y.mean()) - k * n * mu) <= quantile * math.hypot(_se(y), k * n * mu_se)
    s = (abs(mu) + quantile * mu_se) ** 2
    spread = quantile * _se((y - y.mean()).square())
    assert s < 1 and k ** 2 * (1 - s) * n - spread <= float(y.var()) <= k ** 2 * n + spread
    assert abs(float(_sign_rows(True, n, k).square().mean()) - predicted) > 10 * tolerance
    gaussian, margin = SIGN_UPDATE_COHERENCE.term_constants[0], quantile * 3 * 2 * abs(mu) * mu_se
    assert not gaussian.lo - margin <= 3 * mu ** 2 <= gaussian.hi + margin


def test_sign_own_term_vanishes_at_full_response():
    """Independent Rademacher x_j with G_j = x_j meet every premise of conjunct (A) and its mean, with mu = 1: through
    the executed linear map y = k n on every draw of the exact law, so E y = k n mu and E y^2 = k^2 (n^2 mu^2 + n (1 -
    mu^2)) hold while Var y = 0, not the order n the change channels' own part reads (`rules.update_gains`): its band
    [(1 - s) n, n] needs mu^2 <= s < 1."""
    import itertools
    from tensor_engine.torch_ops import linear
    k = 0.25
    (own,) = rules.update_gains(Mono.of(width=1), Mono.of(width=1), "sign", part="own")
    assert own.at({"width": F(1)}) > 0
    for n in (2, 3, 5):
        x = torch.tensor(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=torch.float64)    # equally likely
        y = torch.func.vmap(lambda xs: linear(xs, torch.sign(xs).unsqueeze(0), 1, 1, k))(x).squeeze(1)
        mu = float((x * torch.sign(x)).mean())
        assert mu == 1 and torch.equal(y, torch.full_like(y, k * n * mu))
        assert float(y.square().mean()) == k ** 2 * (n ** 2 * mu ** 2 + n * (1 - mu ** 2))
        assert float(y.var(correction=0)) == 0


def test_newton_schulz_band_holds_for_the_scalar_quintic():
    """Both halves of `newton_schulz_band` on a grid of the scalar 5-step polynomial (the executed coefficients, not the
    matrix op): [delta, 1] lands in [lo, hi],
    and p^5(t) >= min(g^5 t, lo) on [0, hi]; delta sits below the linear crossover a^-5."""
    import numpy as np
    from tensor_engine.newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, newton_schulz_polynomial
    delta, lo, hi, g = (float(NEWTON_SCHULZ_BAND.value(k)) for k in ("delta", "lo", "hi", "growth"))
    k = NEWTON_SCHULZ_STEPS
    assert k >= 5 and delta <= NEWTON_SCHULZ[0] ** -k
    band = newton_schulz_polynomial(np.linspace(delta, 1, 200001))
    assert band.min() >= lo and band.max() <= hi
    t = np.linspace(0, hi, 200001)
    assert (newton_schulz_polynomial(t) >= np.minimum(g ** k * t, lo)).all()


def test_newton_schulz_band_drives_spectrum_status_and_the_stated(monkeypatch):
    """`spectrum_status`'s band and the saturated-branch assumption Muon reports read `newton_schulz_band`."""
    import numpy as np
    from tensor_engine import newton_schulz
    from tensor_engine.calculus import Orthogonal
    from tensor_engine.newton_schulz import orthogonal_saturated_branch
    flat = np.full(4, 0.5)                                   # rank 4: p^5(1/2) = 0.765, inside [17/25, 121/100]
    assert newton_schulz.spectrum_status(flat).polar_like
    shipped = orthogonal_saturated_branch()
    assert "delta = 1/500" in shipped.statement and "at most delta^-2 = 250000 directions" in shipped.statement
    assert shipped.consequence == ("newton_schulz_spectral", "newton_schulz_band", "muon_rank_cap")
    changed = with_constants(NEWTON_SCHULZ_BAND, delta=F(1, 100), lo=F(4, 5))
    patch_claim(monkeypatch, newton_schulz, "NEWTON_SCHULZ_BAND", changed)
    assert not newton_schulz.spectrum_status(flat).polar_like
    patched = orthogonal_saturated_branch()
    assert "delta = 1/100" in patched.statement and "[4/5, 121/100]" in patched.statement
    assert "at most delta^-2 = 10000 directions" in patched.statement
    assert patched in Orthogonal().assumes and shipped not in Orthogonal().assumes
