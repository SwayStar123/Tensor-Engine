"""Area Rates: O(1/n) mean-square rates of the MLP at init, tensor_engine/claims/rates.py (`mlp_init_rate`,
`mlp_pair_rate`).

Numerics, float64 on CPU with the executed torch ops (`torch_ops.linear` with the fused factor sigma/sqrt(fan_in),
`torch_ops.act`), the MLP of `Limits.pre`: for relu, tanh and sigmoid (phi(0) != 0) at widths 64..1024,
  * the measured E (ms(h^l) - q_l)^2 is below the claim's bound msConst_l / n, and E|ms(h^l) - q_l| below its
    Jensen consequence sqrt(msConst_l / n);
  * the error scales like n^-1/2 (mean-square like n^-1): the rate is real, not only an upper bound;
  * Lipschitz test functions (sin, |.|) obey testConst_l / n;
  * the degenerate case (x = 0: q_0 = 0) makes h^1 identically 0, as `Rates.pre_eq_zero` says;
  * `mlp_pair_rate` (two inputs, same weights; tanh, sigmoid, sin): the cross term <h, h'>_n is within
    crossConst/n (and the L1 form) of the pair kernel, decaying like n^-1/2, and Lipschitz test functions of the
    pair obey pairTestConst/n; `gauss2` has the stated covariance.
The constants are the claim's evaluator (the expressions its generated Lean states); q_l by Gauss-Hermite quadrature
(the kernel recursion of `Limits.kernel`).
"""
import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import torch_ops
from tensor_engine.claims.rates import MLP_INIT_RATE, MLP_PAIR_RATE
from tests.quadrature import gauss_avg, gauss_pair_avg

# (activation, Lipschitz constant L, sigma)
_ACTS = (("relu", 1.0, math.sqrt(2.0)), ("tanh", 1.0, 1.5), ("sigmoid", 0.25, 2.0))
_NUMPY_ACT = {"relu": lambda z: np.maximum(z, 0.0), "tanh": np.tanh, "sigmoid": lambda z: 1 / (1 + np.exp(-z)),
              "sin": np.sin}


def _kernel(sigma, act, q0, depth):
    """Limits.kernel: q_0 = sigma^2 q0, q_(l+1) = sigma^2 E act(sqrt(q_l) Z)^2."""
    q = [sigma ** 2 * q0]
    for _ in range(depth - 1):
        q.append(sigma ** 2 * gauss_avg(lambda z: _NUMPY_ACT[act](z) ** 2, q[-1]))
    return q


def _div(u, v):
    return u / v if v != 0 else 0.0                                           # Lean's x / 0 = 0


def _recursion(sigma, a, lip, q, n):
    """Rates.postConst / msConst at width n written out by hand from `Rates/Defs.lean` (an independent transcription of
    the recursion, not the claim's evaluator): (post, ms) over the layers of q, with phi(0) = a."""
    post = [0.0]
    for ql in q[:-1]:
        gain = (lip ** 2 + _div(2 * a * lip, math.sqrt(ql))) ** 2
        post.append(8 * a ** 4 + 48 * lip ** 4 * ql ** 2 + (48 * lip ** 4 / n + gain) * sigma ** 4 * post[-1])
    return post, [4 * ql ** 2 + (4 / n + 1) * sigma ** 4 * c for ql, c in zip(q, post)]


def _constants(sigma, act, lip, q, n):
    """Rates.postConst / msConst at width n from the claim's evaluator (the expressions its Lean states), the
    constants the proved bound states; testConst (Rates/Defs.lean) from them."""
    a = abs(float(_NUMPY_ACT[act](np.array(0.0))))
    rate = MLP_INIT_RATE.evaluate(sigma=sigma, lipschitz=lip, phi0=a, kernel=q, width=n)
    post, ms = [float(hi) for _, hi in rate.post], [float(hi) for _, hi in rate.ms]

    def test(lpsi):
        return [lpsi ** 2 * (3 * ql / 2 + _div((1 / (2 * n) + 1) * sigma ** 4 * c, ql)) for ql, c in zip(q, post)]
    return ms, test


def _simulate(sigma, act, x, depth, width, gen):
    """Pre-activations h^1..h^depth of the MLP of Limits.pre (executed torch ops). Several inputs (the rows of x)
    go through the SAME weights, as in mlp_pair_rate."""
    out, a = [], x
    for _ in range(depth):
        fan_in = a.shape[-1]
        w = torch.randn(width, fan_in, generator=gen, dtype=torch.float64)
        h = torch_ops.linear(a, w, 1, 1, factor=sigma / math.sqrt(fan_in))
        out.append(h)
        a = torch_ops.act(h, act)
    return out


def test_claim_has_no_exponent_reading_and_names_the_constants():
    assert MLP_INIT_RATE.terms == ()
    for name in ("Rates.msConst", "Rates.testConst", "Rates.postConst", "Limits.pre", "Limits.law"):
        assert name in MLP_INIT_RATE.lean_identity


def test_evaluator_hand_values():
    """The evaluator on arithmetic done by hand from the generated statement, incl. 2 a L / sqrt(0) = 0 at q_1 = 0."""
    one = MLP_INIT_RATE.evaluate(sigma=1.0, lipschitz=1.0, phi0=0.0, kernel=[1.0, 1.0], width=1)
    assert one.post == [(0, 0), (48, 48)] and one.ms == [(4, 4), (4 + 5 * 48, 4 + 5 * 48)]
    zero = MLP_INIT_RATE.evaluate(sigma=1.0, lipschitz=1.0, phi0=0.5, kernel=[1.0, 0.0, 0.0], width=2)
    c = Fraction(97, 2)
    assert zero.post == [(0, 0), (c, c), (Fraction(1, 2) + 25 * c,) * 2]
    assert zero.ms == [(4, 4), (3 * c, 3 * c), (3 * (Fraction(1, 2) + 25 * c),) * 2]


@pytest.mark.parametrize("sigma", (0.5, 1.5, 2.0))
@pytest.mark.parametrize("lip, phi0", ((1.0, 0.0), (1.0, 0.5), (0.25, 1.0)))
def test_evaluator_agrees_with_the_hand_recursion(sigma, lip, phi0):
    """The claim's evaluator (the tree whose Lean rendering is proved) and the hand-written `_recursion` agree, both
    constants at every layer, over widths and kernels, including q_l = 0 (x / 0 = 0) before and at the last layer. The
    evaluator's interval encloses the hand value up to float rounding, and is itself tight."""
    kernels = ([1.0], [0.3, 2.0, 0.7, 5.0], [1e-3, 1e3, 1e-3], [1.0, 0.0, 0.0], [0.0, 0.0], [2.0, 0.0, 1.5, 0.0],
               [0.0, 0.9, 4.0])
    for q in kernels:
        for n in (1, 7, 64, 1000):
            rate = MLP_INIT_RATE.evaluate(sigma=sigma, lipschitz=lip, phi0=phi0, kernel=q, width=n)
            post, ms = _recursion(sigma, phi0, lip, q, n)
            for (lo, hi), value in list(zip(rate.post, post)) + list(zip(rate.ms, ms)):
                assert lo <= hi
                assert float(lo) <= value * (1 + 1e-12) and value <= float(hi) * (1 + 1e-12), (q, n, lo, hi, value)
                assert float(hi) - float(lo) <= 1e-12 * float(hi), (q, n, lo, hi)


def test_evaluator_is_exact_beyond_float_range():
    """The constants overflow float64 (1e400) and are enclosed exactly, widths and all; a kernel interval is a rigorous
    range (the bound at its ends brackets the value inside), and 2 a L / sqrt(0) = 0 only at the point 0."""
    big = MLP_INIT_RATE.evaluate(sigma=1e100, lipschitz=1, phi0=0, kernel=[1e150] * 3, width=1)
    assert big.ms[-1][1] > 10 ** 400 and big.ms[-1][0] > 10 ** 400
    inner = MLP_INIT_RATE.evaluate(sigma=1.0, lipschitz=1, phi0=0.5, kernel=[1.0, 2.0, 3.0], width=7).ms[-1]
    outer = MLP_INIT_RATE.evaluate(sigma=1.0, lipschitz=1, phi0=0.5, kernel=[(0.9, 1.1), (1.9, 2.1), (2.9, 3.1)],
                                   width=7).ms[-1]
    assert outer[0] < inner[0] <= inner[1] < outer[1]
    with pytest.raises(ValueError, match="contains 0"):
        MLP_INIT_RATE.evaluate(sigma=1.0, lipschitz=1, phi0=0.5, kernel=[1.0, (0, 1.0), 1.0], width=7)


def test_mean_square_rate_numeric():
    """mlp_init_rate (1): E(ms(h^l) - q_l)^2 <= msConst_l / n; the error decays like n^-1/2."""
    depth, seeds, widths = 3, 16, (64, 256, 1024)
    x = torch.randn(10, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    q0 = x.pow(2).mean().item()
    for act, lip, sigma in _ACTS:
        q = np.array(_kernel(sigma, act, q0, depth))
        mse, mae, bound = [], [], []
        for width in widths:
            gen = torch.Generator().manual_seed(100 + width)
            sims = np.array([[h.pow(2).mean().item() for h in _simulate(sigma, act, x, depth, width, gen)]
                             for _ in range(seeds)])                       # (seeds, layers)
            mse.append(np.mean((sims - q) ** 2, axis=0))
            bound.append(np.array(_constants(sigma, act, lip, list(q), width)[0]) / width)
            mae.append(np.mean(np.abs(sims - q), axis=0))
        mse, mae, bound = np.array(mse), np.array(mae), np.array(bound)       # (widths, layers)
        assert np.all(mse[:, 1:] <= bound[:, 1:]), (act, mse / bound)       # layer 1: test_first_layer_...
        assert np.all(mae <= np.sqrt(bound)), (act, mae / np.sqrt(bound))
        logn = np.log(widths)
        for layer in range(depth):
            slope_mae = np.polyfit(logn, np.log(mae[:, layer]), 1)[0]
            slope_mse = np.polyfit(logn, np.log(mse[:, layer]), 1)[0]
            assert -0.8 < slope_mae < -0.3, (act, layer, slope_mae)
            assert -1.5 < slope_mse < -0.6, (act, layer, slope_mse)


def test_first_layer_mse_numeric():
    """mlp_init_rate (1) at the first layer, where the bound is tight (exact E = 2 q²/n vs 4 q²/n + ...): 64 seeds."""
    seeds, widths = 64, (64, 256, 1024)
    x = torch.randn(10, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    q0 = x.pow(2).mean().item()
    for act, lip, sigma in _ACTS:
        q = _kernel(sigma, act, q0, 1)
        for width in widths:
            gen = torch.Generator().manual_seed(900 + width)
            sims = np.array([_simulate(sigma, act, x, 1, width, gen)[0].pow(2).mean().item() for _ in range(seeds)])
            mse = np.mean((sims - q[0]) ** 2)
            bound = _constants(sigma, act, lip, q, width)[0][0] / width
            assert mse <= bound, (act, width, mse / bound)
            assert abs(mse / (2 * q[0] ** 2 / width) - 1) < 0.6, (act, width)   # the exact value 2 q²/n


def test_lipschitz_test_functions_numeric():
    """mlp_init_rate (2): E((1/n) sum psi(h_i) - E psi(sqrt(q_l) Z))^2 <= testConst_l / n for psi = sin, |.|."""
    depth, seeds, widths = 3, 12, (64, 1024)
    x = torch.randn(10, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    q0 = x.pow(2).mean().item()
    tests = ((torch.sin, lambda q: 0.0, 1.0), (torch.abs, lambda q: math.sqrt(2 * q / math.pi), 1.0))
    for act, lip, sigma in _ACTS:
        q = _kernel(sigma, act, q0, depth)
        for width in widths:
            gen = torch.Generator().manual_seed(7 + width)
            sims = [_simulate(sigma, act, x, depth, width, gen) for _ in range(seeds)]   # one draw for both psi
            for psi, limit, lpsi in tests:
                consts = _constants(sigma, act, lip, q, width)[1](lpsi)
                errs = np.array([[(psi(h).mean().item() - limit(ql)) ** 2 for h, ql in zip(hs, q)]
                                 for hs in sims]).mean(axis=0)
                assert np.all(errs <= np.array(consts) / width), (act, width, errs * width / np.array(consts))


def test_degenerate_kernel_numeric():
    """q_0 = 0 (x = 0): h^1 = 0 identically (`Rates.pre_eq_zero`); with sigmoid (phi(0) = 1/2) the next layer's
    q_1 = sigma^2/4 > 0 and the bound still holds."""
    sigma, width, seeds = 2.0, 256, 30
    x = torch.zeros(10, dtype=torch.float64)
    q = _kernel(sigma, "sigmoid", 0.0, 2)
    assert q[0] == 0 and abs(q[1] - sigma ** 2 / 4) < 1e-12
    ms_const, test_const = _constants(sigma, "sigmoid", 0.25, q, width)
    assert ms_const[0] == 0 and test_const(1.0)[0] == 0
    gen = torch.Generator().manual_seed(3)
    errs = []
    for _ in range(seeds):
        h1, h2 = _simulate(sigma, "sigmoid", x, 2, width, gen)
        assert torch.all(h1 == 0)
        errs.append((h2.pow(2).mean().item() - q[1]) ** 2)
    assert np.mean(errs) <= ms_const[1] / width


# ----- mlp_pair_rate: two inputs through the same weights ---------------------------------------------------

_PAIR_ACTS = (("tanh", 1.0, 1.0, 1.5), ("sigmoid", 0.25, 1.0, 2.0), ("sin", 1.0, 1.0, 1.2))   # (act, L, B, sigma)


def _kernel2(sigma, act, x, xp, depth):
    """Rates.kernel2 as (a, c, b) per layer."""
    phi = _NUMPY_ACT[act]
    s2 = sigma ** 2
    ks = [(s2 * float(np.mean(x * x)), s2 * float(np.mean(x * xp)), s2 * float(np.mean(xp * xp)))]
    for _ in range(depth - 1):
        a, c, b = ks[-1]
        ks.append((s2 * gauss_pair_avg(lambda u, v: phi(u) ** 2, a, c, b), s2 * gauss_pair_avg(lambda u, v: phi(u) * phi(v), a, c, b),
                   s2 * gauss_pair_avg(lambda u, v: phi(v) ** 2, a, c, b)))
    return ks


def _chol_gain(a, c, b):
    """Rates.cholGain (Rates/PairDefs.lean)."""
    ca = (1 + math.sqrt(b) / math.sqrt(a)) / math.sqrt(a)
    cb = (1 + 2 * abs(c / math.sqrt(a)) * ca + ca ** 2) / math.sqrt(b - c * c / a) + 2 * math.sqrt(b) + 1 / math.sqrt(b)
    return 3 * (1 / a + ca ** 2 + cb ** 2)


def _pair_constants(sigma, lip, bound, ks, n):
    """Rates.pairConst / crossConst / pairTestConst (Rates/PairDefs.lean), lists over the layers."""
    post = [0.0]
    for (a, c, b) in ks[:-1]:
        post.append(3 * bound ** 4 + 36 * bound ** 2 * lip ** 2 * _chol_gain(a, c, b) * sigma ** 4 * post[-1])
    cross = [8 * (a * a + b * b) + (8 / n + 2) * sigma ** 4 * C for (a, c, b), C in zip(ks, post)]

    def test(lpsi):
        return [lpsi ** 2 * (6 * (a + b) + (2 / (n * a) + 2 / (n * b) + 3 * _chol_gain(a, c, b)) * sigma ** 4 * C)
                for (a, c, b), C in zip(ks, post)]
    return cross, test


def test_pair_kernel_moments_numeric():
    """gauss2 is the Gaussian pair with covariance [[a, c], [c, b]] (`Rates.gauss2_moments`)."""
    a, c, b = 1.7, -0.6, 0.9
    assert abs(gauss_pair_avg(lambda u, v: u * u, a, c, b) - a) < 1e-10
    assert abs(gauss_pair_avg(lambda u, v: u * v, a, c, b) - c) < 1e-10
    assert abs(gauss_pair_avg(lambda u, v: v * v, a, c, b) - b) < 1e-10
    assert MLP_PAIR_RATE.terms == ()
    for name in ("Rates.kernel2", "Rates.crossConst", "Rates.pairTestConst", "Rates.cholGain"):
        assert name in MLP_PAIR_RATE.lean_identity


def test_pair_rate_numeric():
    """mlp_pair_rate: E(<h, h'>_n - Sigma_l.c)^2 <= crossConst/n, the L1 form, decay ~ n^-1/2; Lipschitz test
    functions of the pair (sin(y1 + y2), |y1 - y2|) obey pairTestConst/n. Non-degenerate kernels checked."""
    depth, seeds, widths = 3, 16, (64, 256, 1024)
    g = torch.Generator().manual_seed(11)
    xs = torch.randn(2, 10, generator=g, dtype=torch.float64)
    x, xp = xs[0].numpy(), xs[1].numpy()
    tests = ((lambda u, v: torch.sin(u + v), lambda u, v: np.sin(u + v)),
             (lambda u, v: torch.abs(u - v), lambda u, v: np.abs(u - v)))
    for act, lip, bound, sigma in _PAIR_ACTS:
        ks = _kernel2(sigma, act, x, xp, depth)
        for a, c, b in ks:
            assert a > 0 and b - c * c / a > 0          # the claim's non-degeneracy hypothesis holds here
        limits = [[gauss_pair_avg(fn, *k) for k in ks] for _, fn in tests]
        mae = []
        for width in widths:
            cross, test_const = _pair_constants(sigma, lip, bound, ks, width)
            gen = torch.Generator().manual_seed(500 + width)
            err2, err1, terr = np.zeros(depth), np.zeros(depth), np.zeros((len(tests), depth))
            for _ in range(seeds):
                hs = _simulate(sigma, act, xs, depth, width, gen)
                for layer, h in enumerate(hs):
                    d = (h[0] * h[1]).mean().item() - ks[layer][1]
                    err2[layer] += d * d / seeds
                    err1[layer] += abs(d) / seeds
                    for t, (psi, _) in enumerate(tests):
                        terr[t, layer] += (psi(h[0], h[1]).mean().item() - limits[t][layer]) ** 2 / seeds
            bound2 = np.array(cross) / width
            assert np.all(err2 <= bound2), (act, width, err2 / bound2)
            assert np.all(err1 <= np.sqrt(bound2)), (act, width)
            assert np.all(terr <= np.array(test_const(1.0))[None, :] / width), (act, width, terr)
            mae.append(err1)
        slope = np.polyfit(np.log(widths), np.log(np.array(mae).mean(axis=1)), 1)[0]
        assert -0.8 < slope < -0.3, (act, slope)
