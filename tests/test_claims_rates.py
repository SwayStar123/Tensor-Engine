"""Area Rates: O(1/n) mean-square rates of the MLP at init, tensor_engine/claims/rates.py (`mlp_init_rate`,
`mlp_pair_rate`), and the usable-width claims (`used_once_init_rate`, `residual_init_rate`, `residual_init_window`,
`mlp_init_rate_homogeneous`, `first_layer_rate`, the windows).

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
from tensor_engine.claims import rates
from tensor_engine.claims.rates import (EMBED_LAW, FIRST_LAYER_RATE, MLP_INIT_RATE, MLP_INIT_RATE_HOMOGENEOUS,
                                        MLP_PAIR_RATE, RESIDUAL_INIT_RATE, RMS_WINDOW, USED_ONCE_INIT_RATE)
from tests import bands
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
    return _simulate_cases({act: sigma}, x, depth, width, gen)[act]


def _simulate_cases(cases, x, depth, width, gen):
    """Pre-activations of Limits.pre, sharing each weight draw across activations and input rows."""
    out = {act: [] for act in cases}
    states = dict.fromkeys(cases, x)
    fan_in = x.shape[-1]
    for _ in range(depth):
        w = torch.randn(width, fan_in, generator=gen, dtype=torch.float64)
        for act, sigma in cases.items():
            h = torch_ops.linear(states[act], w, 1, 1, factor=sigma / math.sqrt(fan_in))
            out[act].append(h)
            states[act] = torch_ops.act(h, act)
        del w
        fan_in = width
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
    cases = {act: sigma for act, _, sigma in _ACTS}
    draws = {}
    for width in widths:
        gen = torch.Generator().manual_seed(100 + width)
        draws[width] = [_simulate_cases(cases, x, depth, width, gen) for _ in range(seeds)]
    for act, lip, sigma in _ACTS:
        q = np.array(_kernel(sigma, act, q0, depth))
        mse, mae, bound = [], [], []
        for width in widths:
            sims = np.array([[h.pow(2).mean().item() for h in draw[act]] for draw in draws[width]])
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
    """mlp_init_rate (1) at the first layer, where the bound is tight (exact E = 2 q²/n vs 4 q²/n + ...): 256 seeds."""
    seeds, widths = 256, (64, 256, 1024)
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
            # the exact value 2 q²/n; ms is q chi²_n / n, so ms - q has kurtosis 3 + 12 / n and sixth moment ratio
            # 15 + 260 / n + 480 / n² over the seeds (chi²'s cumulants)
            band = bands.second_moment_rel(seeds, 3 + 12 / width, tests=len(_ACTS) * len(widths),
                                           sixth=15 + 260 / width + 480 / width ** 2)
            assert abs(mse / (2 * q[0] ** 2 / width) - 1) < band, (act, width)


def test_lipschitz_test_functions_numeric():
    """mlp_init_rate (2): E((1/n) sum psi(h_i) - E psi(sqrt(q_l) Z))^2 <= testConst_l / n for psi = sin, |.|."""
    depth, seeds, widths = 3, 12, (64, 1024)
    x = torch.randn(10, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    q0 = x.pow(2).mean().item()
    tests = ((torch.sin, lambda q: 0.0, 1.0), (torch.abs, lambda q: math.sqrt(2 * q / math.pi), 1.0))
    cases = {act: sigma for act, _, sigma in _ACTS}
    kernels = {act: _kernel(sigma, act, q0, depth) for act, _, sigma in _ACTS}
    for width in widths:
        gen = torch.Generator().manual_seed(7 + width)
        draws = [_simulate_cases(cases, x, depth, width, gen) for _ in range(seeds)]
        for act, lip, sigma in _ACTS:
            q = kernels[act]
            for psi, limit, lpsi in tests:
                consts = _constants(sigma, act, lip, q, width)[1](lpsi)
                errs = np.array([[(psi(h).mean().item() - limit(ql)) ** 2 for h, ql in zip(draw[act], q)]
                                 for draw in draws]).mean(axis=0)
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
    cases = {act: sigma for act, _, _, sigma in _PAIR_ACTS}
    draws = {}
    for width in widths:
        gen = torch.Generator().manual_seed(500 + width)
        draws[width] = [_simulate_cases(cases, xs, depth, width, gen) for _ in range(seeds)]
    for act, lip, bound, sigma in _PAIR_ACTS:
        ks = _kernel2(sigma, act, x, xp, depth)
        for a, c, b in ks:
            assert a > 0 and b - c * c / a > 0          # the claim's non-degeneracy hypothesis holds here
        limits = [[gauss_pair_avg(fn, *k) for k in ks] for _, fn in tests]
        mae = []
        for width in widths:
            cross, test_const = _pair_constants(sigma, lip, bound, ks, width)
            err2, err1, terr = np.zeros(depth), np.zeros(depth), np.zeros((len(tests), depth))
            for draw in draws[width]:
                for layer, h in enumerate(draw[act]):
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


# ---- the usable-width claims -----------------------------------------------------------------------------------------
def _hom_recursion(sigma, g1, kappa, q0, n, depth):
    """Rates.homMs at layers 0..depth-1 written out by hand from `Rates/UsedOnceDefs.lean` (not the evaluator)."""
    sq, const, out = q0 ** 2, 0.0, []
    for _ in range(depth):
        out.append(sigma ** 4 * (2 * sq + const))
        const, sq = (sigma ** 4 * (kappa * sq + g1 ** 2 * const), sigma ** 4 * (g1 ** 2 + kappa / n) * sq)
    return out


@pytest.mark.parametrize("sigma", (0.5, 1.0, math.sqrt(2.0)))
def test_homogeneous_evaluator_agrees_with_the_hand_recursion(sigma):
    for n in (1, 16, 1000):
        for q0 in (0.0, 0.7, 3.0):
            ms = MLP_INIT_RATE_HOMOGENEOUS.evaluate(sigma=sigma, gain=0.5, fourth=1.5, q0=q0, width=n, depth=5).ms
            hand = _hom_recursion(sigma, 0.5, 1.25, q0, n, 5)
            for (lo, hi), value in zip(ms, hand):
                assert float(lo) <= value * (1 + 1e-12) and value <= float(hi) * (1 + 1e-12) and lo <= hi, (n, q0)
    one = MLP_INIT_RATE_HOMOGENEOUS.evaluate(sigma=1.0, gain=Fraction(1, 2), fourth=Fraction(3, 2), q0=1, width=1,
                                             depth=3)
    assert one.ms[0] == (2, 2) and one.ms[1] == (Fraction(17, 4),) * 2        # S_1 = 1/4 + 5/4, C_1 = 5/4: 2 S_1 + C_1
    assert "Rates.homMs" in MLP_INIT_RATE_HOMOGENEOUS.lean_identity and MLP_INIT_RATE_HOMOGENEOUS.terms == ()


def test_homogeneous_rate_numeric_and_sharper_than_the_generic_constant():
    """relu (sigma² = 2, the critical gain σ² G(1) = 1): E (ms(h^l) - q_l)² <= homMs_l / n at widths 64..1024 (the
    sample mean minus three standard errors below the bound) with a slack of at most 30x at every layer (the generic
    constant is 1e2-1e4 looser at depth 3), and the generic constant is above the homogeneous one at every layer past
    the first."""
    depth, widths = 3, ((64, 1000), (256, 300), (1024, 80))
    x = torch.randn(10, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    sigma, q0 = math.sqrt(2.0), x.pow(2).mean().item()
    q = _kernel(sigma, "relu", q0, depth)
    for width, seeds in widths:
        gen = torch.Generator().manual_seed(300 + width)
        sims = np.array([[h.pow(2).mean().item() for h in _simulate(sigma, "relu", x, depth, width, gen)]
                         for _ in range(seeds)])
        err = (sims - np.array(q)) ** 2
        mse, se = err.mean(axis=0), err.std(axis=0) / math.sqrt(seeds)
        hom = np.array([float(hi) / width for _, hi in MLP_INIT_RATE_HOMOGENEOUS.evaluate(
            sigma=sigma, gain=0.5, fourth=1.5, q0=q0, width=width, depth=depth).ms])
        generic = np.array([m / width for m in _constants(sigma, "relu", 1.0, q, width)[0]])
        assert np.all(mse - 3 * se <= hom), (width, mse / hom)               # a one-sided 3-sigma test of the bound
        assert np.all(hom <= generic * (1 + 1e-12)) and hom[1] < generic[1] and hom[2] < generic[2]
        assert np.all(mse >= hom / 30), (width, mse / hom)


_UO_DEPTH = 4
_UO_ACTS = (("tanh", 1.0, 1.0), ("relu", 1.0, math.sqrt(2.0)))
_UO_SHAPES = ("chain", "residual")


def _uo_forms(shape):
    return [{}] + [{k - 1: Fraction(1)} if shape == "chain"
                   else {0: Fraction(1), **{j: Fraction(1, 2) for j in range(1, k)}} for k in range(1, _UO_DEPTH)]


def _gvars_program(cases, width, gen):
    """One draw of a used-once program on executed ops: g^0 = s0 z (the embedding), g^k = (σ_k/√n) W^k x^k with fresh
    W^k, x^k = act of the linear form forms[k] of the earlier G-vars (`Limits.gvars`). All cases share the draws."""
    z = torch.randn(width, generator=gen, dtype=torch.float64)
    g = {case: [sigma * z] for case, (sigma, _) in cases.items()}
    for k in range(1, _UO_DEPTH):
        w = torch.randn(width, width, generator=gen, dtype=torch.float64)
        for (shape, act), (sigma, forms) in cases.items():
            rows = g[shape, act]
            x = torch_ops.act(sum(coeff * rows[j] for j, coeff in forms[k].items()), act)
            rows.append(torch_ops.linear(x, w, 1, 1, factor=sigma / math.sqrt(width)))
        del w
    return g


@pytest.fixture(scope="module")
def used_once_rms():
    forms = {shape: [{j: float(w) for j, w in f.items()} for f in _uo_forms(shape)] for shape in _UO_SHAPES}
    cases = {(shape, act): (sigma, forms[shape]) for shape in _UO_SHAPES for act, _, sigma in _UO_ACTS}
    summaries = {}
    for width in (64, 256, 1024):
        gen = torch.Generator().manual_seed(700 + width)
        draws = {case: [] for case in cases}
        for _ in range(200):
            for case, rows in _gvars_program(cases, width, gen).items():
                draws[case].append([g.pow(2).mean().sqrt().item() for g in rows])
        summaries[width] = draws
    return summaries


def _uo_inputs(sigma, act, lip, forms, nodes=301):
    moments = lambda k, q: (
        ((Fraction(1),) * 2, (Fraction(1),) * 2) if k == 0 else
        tuple((Fraction(gauss_avg(lambda z: _NUMPY_ACT[act](z) ** p, float(q[0]), nodes)),) * 2 for p in (2, 4)))
    return dict(sigma=sigma, lipschitz=[0] + [lip] * (len(sigma) - 1), weights=[{}] + forms[1:], moments=moments)


@pytest.mark.parametrize("act, lip, sigma", _UO_ACTS)
@pytest.mark.parametrize("shape", _UO_SHAPES)
def test_used_once_rate_numeric(act, lip, sigma, shape, used_once_rms):
    """used_once_init_rate (2) on executed ops, a plain chain (w = e_(k-1)) and the residual stream
    (w = (1, c, ..., c)): every G-var's RMS has E (rms g^k - sqrt v_k)² <= uoRead_k² / n at widths 64..1024 (the
    sample mean minus three standard errors below the bound, and above it for a bound 8x too small) and the error
    decays like n^-1/2; the claim's own evaluator, the limits v_k are those of the Gaussian recursion."""
    forms = _uo_forms(shape)
    sig = [sigma] * _UO_DEPTH
    out = USED_ONCE_INIT_RATE.evaluate(**_uo_inputs([Fraction(s) for s in sig], act, lip, forms),
                                       readouts=[{k: Fraction(1)} for k in range(_UO_DEPTH)])
    limits = [float(lo) ** 0.5 for lo, _ in out.mean_square]
    errors = []
    for width, draws in used_once_rms.items():
        rms = draws[shape, act]
        errs = np.array([[(value - limit) ** 2 for value, limit in zip(row, limits)] for row in rms])
        err, se = errs.mean(axis=0), errs.std(axis=0) / math.sqrt(len(rms))
        bound = np.array([float(hi) ** 2 for _, hi in out.read]) / width
        assert not np.any(err - 3 * se > bound), (width, err / bound)             # one-sided 3-sigma test of the bound
        assert np.any(err - 3 * se > bound / 8), (width, err / bound)             # a constant 8x too small is rejected
        errors.append(np.sqrt(err))
    slope = np.polyfit(np.log(list(used_once_rms)), np.log(np.array(errors)[:, 1:].mean(axis=1)), 1)[0]
    assert -0.7 < slope < -0.3, slope


def test_used_once_evaluator_hand_values_and_degenerate_input():
    """A constant input has no error (e_0 = 0); relu at v = 1: G = 1/2, E phi⁴ = 3/2, var = 5/4; x / 0 = 0 where
    G = 0."""
    moments = lambda k, q: (((Fraction(1),) * 2, (Fraction(1),) * 2) if k == 0 else
                            ((q[0] / 2, q[1] / 2), (3 * q[0] ** 2 / 2, 3 * q[1] ** 2 / 2)))
    out = USED_ONCE_INIT_RATE.evaluate(sigma=[1, 1], lipschitz=[0, 1], weights=[{}, {0: 1}], moments=moments,
                                       readouts=[{1: 1}])
    assert out.error[0] == (0, 0) and out.limit[0] == (1, 1) and out.limit[1] == (Fraction(1, 2),) * 2
    x1 = math.sqrt(1.25 / 0.5)
    assert float(out.error[1][1]) == pytest.approx(x1, rel=1e-12) and float(out.read[0][1]) == pytest.approx(
        x1 + 1.0, rel=1e-12)
    zero = USED_ONCE_INIT_RATE.evaluate(sigma=[0, 1], lipschitz=[0, 1], weights=[{}, {0: 1}], moments=moments,
                                        readouts=[{1: 1}])
    assert zero.error == [(0, 0), (0, 0)] and zero.read == [(0, 0)] and zero.mean_square == [(0, 0)]


def test_min_width_names_the_functions_that_read_its_claims():
    """For every rate claim, the `min_width` functions its `used_by` names (the backticked list after `min_width (`)
    are exactly those the claim readers registry records as naming it (reading, mentioning, or a reading only the
    relaxed search follows: `_certificates` stores the claim in a `_Certificate`), and each exists. The
    pair rate and the three claims `residual_init_window` is built from are named by no `min_width` function and say
    they are the window's. The certificates' rates and the residual window's width are computed from (evaluated); the
    chain window claims are only named: `min_width` writes their formulas out itself (shrink only)."""
    import re

    from tensor_engine import min_width
    from tensor_engine.claim_readers import mentions, readers, unresolved
    from tensor_engine.claims import rates_general
    window_parts = (RESIDUAL_INIT_RATE, EMBED_LAW, RMS_WINDOW)
    read, only_named = set(), set()
    for claim in rates.CLAIMS + rates_general.CLAIMS:
        computed = {label.removeprefix("min_width.") for label in readers().get(claim.name, ())
                    if label.startswith("min_width.")}
        recorded = computed | {label.removeprefix("min_width.") for label in (*mentions().get(claim.name, ()),
                                                                              *unresolved().get(claim.name, ()))
                               if label.startswith("min_width.")}
        listed = re.match(r"min_width \(((?:`[\w.]+`(?:, )?)+):", claim.used_by)
        named = set(re.findall(r"[\w.]+", listed.group(1))) if listed else set()
        assert named == recorded, (claim.name, named, recorded)
        for name in named:
            target = min_width
            for part in name.split("."):
                target = getattr(target, part)
        if claim in window_parts:
            assert not recorded and claim.used_by.startswith(f"{rates.RESIDUAL_INIT_WINDOW.name} ("), claim.name
        if claim is MLP_PAIR_RATE:
            assert not recorded and not claim.used_by.startswith("min_width"), claim.name
        if computed:
            read.add(claim.name)
        elif recorded:
            only_named.add(claim.name)
    assert {MLP_INIT_RATE.name, FIRST_LAYER_RATE.name, rates.RESIDUAL_INIT_WINDOW.name} <= read
    assert only_named == {rates_general.MSE_WINDOW.name, rates.MSE_WINDOW_INTERVAL.name, rates.GAUSS_ITER_WSUM.name}


def test_first_layer_claim_hand_values_and_numeric():
    """FIRST_LAYER_RATE: M = 2 q_0², enclosed over a range of q_0; the measured E (ms(h^1) - q_0)² is the claim's exact
    chi² value 2 q_0² / n (within three standard errors, 400 seeds) for any activation (the first layer does not see
    it)."""
    assert FIRST_LAYER_RATE.evaluate(kernel=3).ms == [(18, 18)]
    low, high = FIRST_LAYER_RATE.evaluate(kernel=(Fraction(1, 2), Fraction(3, 2))).ms[0]
    assert (low, high) == (Fraction(1, 2), Fraction(9, 2))
    assert "Limits.kernel σ φ (Ops.meanSquare d0 x) 0 ^ 2" in FIRST_LAYER_RATE.lean_identity
    x = torch.randn(10, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    q0 = 2.0 ** 2 * x.pow(2).mean().item()
    for width in (16, 128):
        gen = torch.Generator().manual_seed(width)
        errs = np.array([(_simulate(2.0, "tanh", x, 1, width, gen)[0].pow(2).mean().item() - q0) ** 2
                         for _ in range(400)])
        exact = float(FIRST_LAYER_RATE.evaluate(kernel=q0).ms[0][1]) / width
        se = errs.std() / math.sqrt(len(errs))
        assert abs(errs.mean() - exact) < 3 * se + 1e-12 * exact, (width, errs.mean() / exact)


@pytest.mark.parametrize("r_lo, r_hi, rt, factor, delta, m", [
    (Fraction(1, 2), Fraction(2), Fraction(1), Fraction(3), Fraction(1, 20), Fraction(7)), (Fraction(9, 10), Fraction(11, 10), Fraction(1), Fraction(5, 4), Fraction(1, 100), Fraction(1, 3)),
    (Fraction(1), Fraction(1), Fraction(1), Fraction(2), Fraction(1, 2), Fraction(1, 1000))])
def test_residual_window_width_is_the_least_meeting_the_claims_bound(r_lo, r_hi, rt, factor, delta, m):
    """`residual_init_window`'s evaluator (what `min_width._UsedOnce.width` returns) is the least n at which the Lean
    statement's failure bound M / (n (rlo (1 - 1/(F min(rlo/rt, rt/rhi))))²) is at most delta, and None where the
    statement's window hypothesis 1 < F min(rlo/rt, rt/rhi) fails."""
    def bound(n):
        return m / (n * (r_lo * (1 - 1 / (factor * min(r_lo / rt, rt / r_hi)))) ** 2)
    n = rates.RESIDUAL_INIT_WINDOW.evaluate(r_lo=r_lo, r_hi=r_hi, rt=rt, factor=factor, delta=delta, m=m)
    assert bound(n) <= delta and (n == 1 or bound(n - 1) > delta)
    assert rates.RESIDUAL_INIT_WINDOW.evaluate(r_lo=r_lo, r_hi=r_hi, rt=rt, factor=min(r_lo / rt, rt / r_hi) ** -1,
                                               delta=delta, m=m) is None
