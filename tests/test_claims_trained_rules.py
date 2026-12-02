"""Area TrainedRules (tensor_engine/claims/trained_rules.py): rule-level soundness for a network trained by backprop.

Numerical validation (float64, CPU) of what the Lean theorems state, on a real 2-hidden-layer ReLU MLP trained by the
shipped Adam (`EngineOptimizer`) with the parameterization the engine derives (`derive_for` / `parameterize`):
  * the claims' scales are the engine's derived rules (init std / lr exponents of W_in, W_h1, W_out) and the spectral
    propagation gain the Lean model returns is max(fan_in - fan_out/2, fan_in/2) = the operator-norm gain;
  * `trained_opnorm_gain`: for a Gaussian init matrix, on EVERY input (random, the top singular direction, and the
    changes the trained network actually produced) ms(k W u) <= 64 k^2 sd^2 (n + n^2/m) ms(u);
  * the difference between the 'spectral' and the 'independent' readings: for the readout (fan_in > fan_out) the trained
    network's change attains the spectral gain (ratio to the independent prediction grows ~ width), at init (an input
    independent of W) it does not; for the square hidden layer both coincide;
  * the base point's forward claim (rows of W0 independent of the layer's input) holds at init and FAILS at a grown
    base point: the readout applied to the activations with the TRAINED biases is O(1) (width^0) while at init it is
    width^-1/2 (the engine finding recorded in the report).
"""
from __future__ import annotations

import functools
import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, MUON, derive_for, parameterize, torch_ops
from tensor_engine.claims import (RULE_MODEL_MLP2_ADAM_TRAINED, RULE_MODEL_MLP2_ADAM_TRAINED_GAUSSIAN,
                                  RULE_MODEL_MLP2_MUON_TRAINED, RULE_MODEL_MLP2_MUON_TRAINED_GAUSSIAN,
                                  RULE_MODEL_MLP2_TRAINED, RULE_MODEL_MLP2_TRAINED_GAUSSIAN, TRAINED_CONDITIONING,
                                  TRAINED_GAUSSIAN_EVENT, TRAINED_IN_PROBABILITY, TRAINED_NONVACUOUS,
                                  TRAINED_NONVACUOUS_HISTORY, TRAINED_NONVACUOUS_HISTORY_MUON, TRAINED_OPNORM_GAIN,
                                  PROPAGATION_SPLIT, PROPAGATION_SPLIT_NONVACUOUS, PROPAGATION_ZDOT, TRAINED_OUTPUT_IN_PROBABILITY, TRAINED_PROPAGATION_GAIN)
from tensor_engine.exponents import Mono
from tensor_engine.rules import propagation_gain
from tensor_engine.newton_schulz import orthogonalise
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.calculus import Elementwise

from tensor_engine.model_zoo.models import mlp
from tests import bands
from tests.slope_null import SEEDS_PER_SET, Mean, fresh

D = torch.float64
ETA, EPS0, BETAS = 0.3, 0.1, (0.9, 0.99)


pytestmark = pytest.mark.usefixtures("one_thread")


def _ms(x):
    return float((x ** 2).mean())


def test_claims_registered():
    claims = (TRAINED_OPNORM_GAIN, TRAINED_GAUSSIAN_EVENT, PROPAGATION_SPLIT, PROPAGATION_SPLIT_NONVACUOUS, PROPAGATION_ZDOT, TRAINED_PROPAGATION_GAIN, TRAINED_CONDITIONING,
              TRAINED_IN_PROBABILITY, TRAINED_OUTPUT_IN_PROBABILITY, RULE_MODEL_MLP2_TRAINED,
              RULE_MODEL_MLP2_TRAINED_GAUSSIAN, RULE_MODEL_MLP2_ADAM_TRAINED, RULE_MODEL_MLP2_MUON_TRAINED,
              RULE_MODEL_MLP2_ADAM_TRAINED_GAUSSIAN, RULE_MODEL_MLP2_MUON_TRAINED_GAUSSIAN, TRAINED_NONVACUOUS,
              TRAINED_NONVACUOUS_HISTORY, TRAINED_NONVACUOUS_HISTORY_MUON)
    from tensor_engine.claims import trained_rules
    assert set(claims) == set(trained_rules.CLAIMS)           # every registered claim is listed here
    assert len({c.name for c in claims}) == len(claims)
    for c in claims:
        assert c.lean_identity.strip() and len(c.statement) > 200


def test_spectral_gain_is_the_model_value():
    """`propagation_gain` (the executed rule the Lean model transcribes) is max(fi - fo/2, fi/2) when the whole change is
    built through W^T (share 0; Lean: `propagationGain_ge`), and fi/2 when nothing is; they differ exactly where fi > fo."""
    one, w = Mono.of(), Mono.of(width=1)
    spectral, independent = Mono(), None       # the whole change built / nothing built (`Propagation` shares)
    layers = {"W_in": (one, w), "W_h1": (w, w), "W_out": (w, one)}      # (fan_in, fan_out) of mlp(depth=2)
    expect_spec = {"W_in": 0, "W_h1": 0.5, "W_out": 1}
    expect_ind = {"W_in": 0, "W_h1": 0.5, "W_out": 0.5}
    for name, (fi, fo) in layers.items():
        got = propagation_gain(fi, fo, spectral)
        ind = propagation_gain(fi, fo, independent)
        assert float(got.get("width")) == expect_spec[name], name
        assert float(ind.get("width")) == expect_ind[name], name
        # the operator-norm reading: max(fi - fo/2, fi/2) on the width axis
        fiw, fow = float(fi.get("width")), float(fo.get("width"))
        assert float(got.get("width")) == max(fiw - fow / 2, fiw / 2)
    # the readings differ only for the readout (fan_in > fan_out)
    assert [n for n in layers if expect_spec[n] != expect_ind[n]] == ["W_out"]


def test_propagation_split_is_exact_for_the_canonical_built_part():
    """`propagation_split_exact` through the shipped op: Z Gaussian (p x m), b = k Z^T v, e independent, correlated,
    mean zero: E ms(b + e) = E ms(b) + E ms(e) and E ms(k Z (b + e)) = t0 (coherent term)^2 + t1 (CLT term)^2, the
    terms the claim's exponent coefficients at RMS values (N = e, sigma 0; the share at its exact RMS ratio, so its
    base is 1), t0 = 1 + 1/m inside the claim's enclosure and t1 its constant. The band excludes t0 = 1."""
    g = torch.Generator().manual_seed(23)
    p, m, k, draws = 3, 6, 0.8, 400_000
    v = torch.tensor([1.0, -2.0, 0.5], dtype=D)
    mix = torch.randn(m, m, generator=g, dtype=D) * 0.4
    Z = torch.randn(draws, p, m, generator=g, dtype=D)
    e = torch.randn(draws, m, generator=g, dtype=D) @ mix.T
    b = torch.vmap(lambda w: torch_ops.linear(v, w, 1, 1, factor=k, transpose=True))(Z)
    z = torch.vmap(lambda x, w: torch_ops.linear(x, w, 1, 1, factor=k))(b + e, Z)
    ms_b, ms_e = k ** 2 * float((v * v).sum()), float((mix * mix).sum()) / m        # exact E ms(b), E ms(e)
    ms_dx = ms_b + ms_e
    t0, t1 = PROPAGATION_SPLIT.term_constants
    assert t0.lo <= 1 + Fraction(1, m) <= t0.hi
    values = {"sigma": 0.0, "fan_in": math.log(m), "fan_out": math.log(p), "dx": math.log(ms_dx) / 2,
              "factor": math.log(k), "share": math.log(ms_b / ms_dx) / 2}
    coherent, clt = (math.exp(2 * sum(float(c) * values[n] for n, c in term)) for term in PROPAGATION_SPLIT.terms)
    din, dout = (((b + e) ** 2).mean(1)).numpy(), (z ** 2).mean(1).numpy()
    assert abs(din.mean() - ms_dx) < bands.mean(din, tests=2)
    band = bands.mean(dout, tests=2)
    assert abs(dout.mean() - ((1 + 1 / m) * coherent + float(t1) * clt)) < band
    assert abs(dout.mean() - (coherent + float(t1) * clt)) > band


def test_claim_scales_are_the_derived_rules():
    """The scales `Mlp2TClaims` is stated with (sigma, mu of W_in, W_h1, W_out) are the engine's derivation."""
    rules = parameterize(derive_for(mlp(depth=2, act="relu", biases=True), ADAM), ADAM)
    w = lambda r, n: r.value({"width": float(n)})            # noqa: E731
    for name, init, lr in (("W_in", 0.0, 0.0), ("W_h1", -0.5, -1.0), ("W_out", -1.0, -1.0)):
        r = rules[name]
        assert math.isclose(w(r.init_std, 64), 64 ** init) and math.isclose(w(r.lr, 64), 64 ** lr), name


def test_opnorm_event_and_gain_on_gaussian_matrices():
    """`trained_gaussian_event` / `trained_opnorm_gain`: |Z v|^2 <= 64 (m + n) |v|^2 for all v (we test the top
    singular direction, the worst case), and ms(k W u) <= 64 k^2 sd^2 (n + n^2/m) ms(u) for random u and the
    adversarial u = W^T dy (backprop through W itself) and u = the top right singular vector."""
    gen = torch.Generator().manual_seed(0)
    for m, n in ((8, 256), (64, 64), (256, 8), (1, 512), (512, 1), (128, 128)):
        for sd, k in ((1.0, 1.0), (0.3, 2.0)):
            Z = torch.randn(m, n, generator=gen, dtype=D)
            s_max = float(torch.linalg.matrix_norm(Z, 2))
            assert s_max ** 2 <= 64 * (m + n)            # holds with room (typically (sqrt m + sqrt n)^2)
            W = sd * Z
            U, S, Vh = torch.linalg.svd(Z)
            us = [torch.randn(n, generator=gen, dtype=D), W.T @ torch.randn(m, generator=gen, dtype=D), Vh[0]]
            for u in us:
                y = k * (W @ u)
                bound = 64 * k ** 2 * sd ** 2 * (n + n ** 2 / m) * _ms(u)
                assert _ms(y) <= bound
            # tightness up to a constant for the adversarial direction: the bound is not vacuous
            y = k * (W @ Vh[0])
            assert _ms(y) >= bound_floor(k, sd, m, n) * _ms(Vh[0])


def bound_floor(k, sd, m, n):
    """ms(k W v1)/ms(v1) = k^2 sd^2 s_max^2 n/m >= k^2 sd^2 (n + n^2/m)/8 ... for Gaussian W (s_max^2 ~ (sqrt m + sqrt n)^2)."""
    return k ** 2 * sd ** 2 * (n + n ** 2 / m) / 8


@functools.lru_cache(maxsize=None)
def _derived_rules(opt="adam"):
    optimizer = ADAM if opt == "adam" else MUON
    return parameterize(derive_for(mlp(depth=2, act="relu", biases=True), optimizer), optimizer)


class _Net:
    """The derived-gauge 2-hidden-layer ReLU MLP of `Mlp2.vals`: x (dim d0) -> W_in, b_in, relu -> W_h1, b_h1, relu -> W_out, b_out."""

    def __init__(self, n, seed, d0=4, opt="adam"):
        gen = torch.Generator().manual_seed(seed)
        self.n, self.d0 = n, d0
        self.opt = opt
        rules = _derived_rules(opt)
        val = lambda mono: 1.0 if mono is None else mono.value({"width": float(n)})  # noqa: E731
        self.rules = {k: (val(r.init_std) if r.init_std is not None else 0.0, ETA * val(r.lr), EPS0 * val(r.eps))
                      for k, r in rules.items()}
        self.W0 = {"W_in": self.rules["W_in"][0] * torch.randn(n, d0, generator=gen, dtype=D),
                   "W_h1": self.rules["W_h1"][0] * torch.randn(n, n, generator=gen, dtype=D),
                   "W_out": self.rules["W_out"][0] * torch.randn(1, n, generator=gen, dtype=D)}
        self.x = torch.randn(d0, generator=gen, dtype=D)
        self.p = {k: v.clone().requires_grad_(True) for k, v in self.W0.items()}
        for b, size in (("b_in", n), ("b_h1", n), ("b_out", 1)):
            self.p[b] = torch.zeros(size, dtype=D, requires_grad=True)

    def forward(self, p, W0=None):
        W = p if W0 is None else {**p, **W0}
        h1 = torch.relu(W["W_in"] @ self.x + p["b_in"])
        h2 = torch.relu(W["W_h1"] @ h1 + p["b_h1"])
        return W["W_out"] @ h2 + p["b_out"], h1, h2

    def train(self, steps):
        groups = [{"optimizer": MUON if self.opt == "muon" else ADAM, "betas": BETAS, "params": [self.p[k]], "lr": self.rules[k][1], "eps": self.rules[k][2],
                   "direction": "muon" if self.opt == "muon" and k.startswith("W_") else "adam"} for k in self.p]
        opt = EngineOptimizer(groups)
        snaps = [{k: v.detach().clone() for k, v in self.p.items()}]
        for _ in range(steps):
            opt.zero_grad()
            f = self.forward(self.p)[0][0]
            torch.log1p(torch.exp(-f)).backward()
            opt.step()
            snaps.append({k: v.detach().clone() for k, v in self.p.items()})
        return snaps


def _loglog_slope(widths, vals):
    return float(np.polyfit(np.log(widths), np.log(vals), 1)[0])


def _width_slopes(widths, curves, name) -> Mean:
    """``name``'s log-log slope in the width over as many fresh seed sets as its band needs (`slope_null.fresh`);
    ``curves(k)``: seed set k's curves, each a value per width (the mean over the set's seeds)."""
    return fresh(lambda k: _loglog_slope(widths, curves(k)[name]), 0.0, None)


def _readout_curves(widths, first_seed):
    """One seed set's curves over ``widths`` (the means over its seeds): the changes of the hidden activations and output per
    step, and the readout's, an independent input's and the square layer's gain ratios; every seed holds the Lean bound."""
    ratio_readout, ratio_init, ratio_square = [], [], []
    change_h1, change_h2, change_f = [], [], []
    for n in widths:
        rr, ri, rs, ch1, ch2, chf = [], [], [], [], [], []
        for seed in range(first_seed, first_seed + SEEDS_PER_SET):
            net = _Net(n, seed)
            snaps = net.train(3)
            with torch.no_grad():
                _, h1_a, h2_a = net.forward(snaps[2])
                _, h1_b, h2_b = net.forward(snaps[3])
            dh2, dh1 = h2_b - h2_a, h1_b - h1_a
            with torch.no_grad():
                df = net.forward(snaps[3])[0] - net.forward(snaps[2])[0]
            ch1.append(_ms(dh1))
            ch2.append(_ms(dh2))
            chf.append(_ms(df))
            W_out, W_h1 = net.W0["W_out"], net.W0["W_h1"]
            sd_out, sd_h1 = net.rules["W_out"][0], net.rules["W_h1"][0]
            # the spectral bound holds on the trained change
            assert _ms(W_out @ dh2) <= 64 * sd_out ** 2 * (n + n ** 2 / 1) * _ms(dh2)
            assert _ms(W_h1 @ dh1) <= 64 * sd_h1 ** 2 * (n + n ** 2 / n) * _ms(dh1)
            rr.append(_ms(W_out @ dh2) / (sd_out ** 2 * n * _ms(dh2)))
            rs.append(_ms(W_h1 @ dh1) / (sd_h1 ** 2 * n * _ms(dh1)))
            gen = torch.Generator().manual_seed(100 + seed)
            for _ in range(20):                       # an input independent of W: the ratio's expectation is 1
                fresh = torch.randn(n, generator=gen, dtype=D)
                ri.append(_ms(W_out @ fresh) / (sd_out ** 2 * n * _ms(fresh)))
        change_h1.append(np.mean(ch1))
        change_h2.append(np.mean(ch2))
        change_f.append(np.mean(chf))
        ratio_readout.append(np.mean(rr))
        ratio_init.append(np.mean(ri))
        ratio_square.append(np.mean(rs))
    return {"dh1": change_h1, "dh2": change_h2, "df": change_f, "readout": ratio_readout, "init": ratio_init,
            "square": ratio_square}


def test_trained_network_readout_attains_the_spectral_gain():
    """After real Adam steps, the readout's init matrix acting on the hidden change dh2 (a vector built by backprop
    through W_out itself) has gain ms(W0_out dh2)/ms(dh2) ~ sd^2 n^2 (spectral), bounded by 64 sd^2 (n + n^2) (Lean:
    `trained_opnorm_gain`); the independent prediction sd^2 n is exceeded by a factor growing like the width, while at
    init (dh2 replaced by a fresh random vector of the same size) the ratio is O(1). Square layer: both readings agree."""
    widths = (32, 64, 128, 256)
    curves = functools.cache(lambda k: _readout_curves(widths, SEEDS_PER_SET * k))
    ratio_readout, ratio_square = curves(0)["readout"], curves(0)["square"]
    # the engine's exponents (Mlp2.vals) for the per-step changes: hidden activations and the output change by
    # Theta(1) per step (width^0), so ms(change) has slope 0 in the width (and the Lean upper bound is attained)
    for name in ("dh1", "dh2", "df"):
        assert _width_slopes(widths, curves, name).conforms(0.0), name
    # the readout's trained change correlates with its own init row: gain / independent grows with the width
    assert _loglog_slope(widths, ratio_readout) > 0.5, ratio_readout
    # an input independent of W: the ratio is O(1) (chi-square(1) noise, no growth)
    assert _width_slopes(widths, curves, "init").conforms(0.0)
    # the square hidden layer: no growth with the width (spectral = independent exponent); ratio stays bounded
    assert _loglog_slope(widths, ratio_square) < 0.5, ratio_square


def test_forward_at_a_grown_base_point_is_not_the_init_forward():
    """The base point of `rule_model_mlp2_real` / `Mlp2TClaims` has biases at their grown value. The forward claim for the
    readout (rows of W0_out independent of the layer's input) holds at init (B = 0): E ms(W0_out h2) ~ width^-1.
    At the grown base point (the trained biases, built from W_out's rows by backprop) the same product is of order
    width^0: the claim's hypothesis fails there, and the engine's forward exponent -1/2 is an INIT value (the O(1)
    is the change)."""
    widths = (32, 64, 128, 256)
    at_init, grown = [], []
    for n in widths:
        a, g = [], []
        for seed in range(3):
            net = _Net(n, seed)
            snaps = net.train(4)
            with torch.no_grad():
                trained_b = {**snaps[0], **{k: v for k, v in snaps[4].items() if k.startswith("b_")}}
                _, _, h2_grown = net.forward(trained_b)
                g.append(_ms(net.W0["W_out"] @ h2_grown))
            for s2 in range(30):                      # E over fresh inits at B = 0 (one output entry: chi-square noise)
                fresh = _Net(n, 1000 * seed + s2)
                with torch.no_grad():
                    _, _, h2_init = fresh.forward({k: v.detach() for k, v in fresh.p.items()})
                    a.append(_ms(fresh.W0["W_out"] @ h2_init))
        at_init.append(np.mean(a))
        grown.append(np.mean(g))
    assert -1.5 < _loglog_slope(widths, at_init) < -0.5, at_init          # width^-1 (the engine's forward exponent -1/2)
    assert _loglog_slope(widths, grown) > -0.5, grown                       # width^0 or above
    assert grown[-1] > 10 * at_init[-1]


def _muon_curves(widths, first_seed):
    """One seed set's Muon curves over ``widths`` (the means over its seeds): the readout's gain ratio and the hidden and
    output changes per step; every seed holds the operator-norm bound."""
    ratio, ch2, chf = [], [], []
    for n in widths:
        rr, c2, cf = [], [], []
        for seed in range(first_seed, first_seed + SEEDS_PER_SET):
            net = _Net(n, seed, opt="muon")
            snaps = net.train(3)
            with torch.no_grad():
                _, _, h2_a = net.forward(snaps[2])
                f_a, _, h2_b0 = net.forward(snaps[3])
                f_b = net.forward(snaps[2])[0]
            dh2 = h2_b0 - h2_a
            W_out, sd_out = net.W0["W_out"], net.rules["W_out"][0]
            assert _ms(W_out @ dh2) <= 64 * sd_out ** 2 * (n + n ** 2) * _ms(dh2)
            rr.append(_ms(W_out @ dh2) / (sd_out ** 2 * n * _ms(dh2)))
            c2.append(_ms(dh2))
            cf.append(_ms(f_a - f_b))
        ratio.append(np.mean(rr))
        ch2.append(np.mean(c2))
        chf.append(np.mean(cf))
    return {"ratio": ratio, "dh2": ch2, "df": chf}


def test_muon_trained_network_readout_attains_the_spectral_gain():
    """The same under Muon (`rule_model_mlp2_muon_trained`): the engine's Muon rules for mlp(depth=2), matrices updated by
    the shipped orthogonalised direction. The readout's init matrix acting on the hidden change has the spectral gain
    (ratio to the independent prediction grows ~ width) and respects the operator-norm bound; the per-step hidden and
    output changes are O(1) in width (Mlp2.vals is the same for Muon)."""
    widths = (32, 64, 128, 256)
    curves = functools.cache(lambda k: _muon_curves(widths, SEEDS_PER_SET * k))
    assert _loglog_slope(widths, curves(0)["ratio"]) > 0.5, curves(0)["ratio"]
    assert _width_slopes(widths, curves, "dh2").conforms(0.0)
    assert _width_slopes(widths, curves, "df").conforms(0.0)


# ---------------------------------------------------------------------------------------------------------------------
# `trained_nonvacuous_history` / `trained_nonvacuous_history_muon`: the nonzero-history witness, in torch
# ---------------------------------------------------------------------------------------------------------------------

class _Witness:
    """The Lean witness of `WitnessNet`/`WitnessHist1` at width N: d0 = 1, n1 = n2 = ceil(N) + 1, n3 = 1, input all-ones,
    biases 0, W_in = Z1, W_h1 = N^-1/2 Z2, W_out = N^-1 Z3 (independent standard Gaussians)."""

    def __init__(self, N, Z1, Z2, Z3):
        self.N = N
        self.n1 = math.ceil(N) + 1
        self.W = [Z1.clone(), N ** -0.5 * Z2, N ** -1.0 * Z3]
        self.x = torch.ones(1, dtype=D)

    @classmethod
    def random(cls, N, seed):
        gen = torch.Generator().manual_seed(seed)
        n1 = math.ceil(N) + 1
        return cls(N, torch.randn(n1, 1, generator=gen, dtype=D), torch.randn(n1, n1, generator=gen, dtype=D),
                   torch.randn(1, n1, generator=gen, dtype=D))

    @classmethod
    def single_entry(cls, N, a):
        """The draw `pt N a` of WitnessHist5: a one in the (0,0) entry of Z1 and Z2 and `a` in that of Z3."""
        n1 = math.ceil(N) + 1
        Z1, Z2, Z3 = torch.zeros(n1, 1, dtype=D), torch.zeros(n1, n1, dtype=D), torch.zeros(1, n1, dtype=D)
        Z1[0, 0], Z2[0, 0], Z3[0, 0] = 1.0, 1.0, a
        return cls(N, Z1, Z2, Z3)

    def forward(self, W):
        y1 = W[0] @ self.x
        h1 = torch.relu(y1)
        y2 = W[1] @ h1
        h2 = torch.relu(y2)
        return (W[2] @ h2).sum(), y1, h1, y2, h2

    def closed_form_grads(self):
        """`Witness.grad1/2/3`: delta2_j = (sum_i W3_ij) 1[y2_j > 0], delta1_i = (sum_j delta2_j W2_ji) 1[y1_i > 0]."""
        _, y1, h1, y2, h2 = self.forward(self.W)
        d2 = self.W[2].sum(0) * (y2 > 0).to(D)
        d1 = (self.W[1].T @ d2) * (y1 > 0).to(D)
        return [torch.outer(d1, self.x), torch.outer(d2, h1), torch.outer(torch.ones(1, dtype=D), h2)]

    def autograd_grads(self):
        W = [w.clone().requires_grad_(True) for w in self.W]
        self.forward(W)[0].backward()
        return [w.grad for w in W]


def test_witness_closed_form_gradient_is_the_backprop_gradient():
    """`Witness.grad1/2/3` (the gradients the Lean history uses) are the autograd gradients of l(f) = sum_i z3_i."""
    for N in (8, 33, 100):
        for seed in range(3):
            w = _Witness.random(N, seed)
            for g, a in zip(w.closed_form_grads(), w.autograd_grads()):
                assert torch.allclose(g, a, atol=1e-12)
            assert all(float(g.abs().max()) > 0 for g in w.closed_form_grads())      # a nonzero gradient


def _witness_adam_curves(widths, first_seed, c, eps, betas):
    """One seed set's curves over ``widths`` (the means over its seeds) of the changes of the hidden activations and output
    after one Adam step on the frozen gradient, its epsilon ``eps`` times the gradient's rms (epsilon tracks the quantity
    it is added to: a fixed one passes W_in's ~1/N gradient near N = 1 / eps and shrinks the step); every seed's steps
    are bounded by eta and nonzero."""
    d1, d2, df = [], [], []
    for N in widths:
        a, b, e = [], [], []
        for seed in range(first_seed, first_seed + SEEDS_PER_SET):
            w = _Witness.random(N, seed)
            grads = w.closed_form_grads()
            etas = (c, c / N, c / N)
            W1 = [W - eta * Elementwise().execute(g_, {}, 1, betas, eps * _ms(g_) ** 0.5)
                  for W, eta, g_ in zip(w.W, etas, grads)]
            f0, _, h1_0, _, h2_0 = w.forward(w.W)
            f1, _, h1_1, _, h2_1 = w.forward(W1)
            a.append(_ms(h1_1 - h1_0))
            b.append(_ms(h2_1 - h2_0))
            e.append(float((f1 - f0) ** 2))
            for W_new, W_old, eta in zip(W1, w.W, etas):
                assert float((W_new - W_old).abs().max()) <= eta * 1.0001          # |step| <= eta (adamBound at t = 1)
            assert float((W1[2] - w.W[2]).abs().max()) > 0 and float((W1[0] - w.W[0]).abs().max()) > 0
        d1.append(np.mean(a))
        d2.append(np.mean(b))
        df.append(np.mean(e))
    return {"dh1": d1, "dh2": d2, "df": df}


def test_witness_adam_history_scales_and_frozen_gradient():
    """`histAdamE`: t steps of the shipped Adam direction on the frozen gradient, eta = c (W_in), c/N (W_h1, W_out). On a
    constant gradient the executed direction is g / (|g| + eps) at every count (`adamDir_const`); the steps are bounded
    by eta (adamBound), nonzero, and change the activations at the engine's scales (Theta(1) per step, `Mlp2.vals`). The
    width curves scale epsilon with the gradient's rms (`_witness_adam_curves`), unlike `histAdamE`'s fixed epsilon."""
    c, eps, betas = 0.3, 1e-3, (0.9, 0.99)
    w = _Witness.random(16, 0)
    g = w.closed_form_grads()[0]
    state = {}
    for count in range(1, 6):
        u = Elementwise().execute(g, state, count, betas, eps)
        assert torch.allclose(u, g / (g.abs() + eps), atol=1e-12)
    widths = (32, 64, 128, 256, 512)
    curves = functools.cache(lambda k: _witness_adam_curves(widths, SEEDS_PER_SET * k, c, eps, betas))
    for name in ("dh1", "dh2", "df"):
        assert _width_slopes(widths, curves, name).conforms(0.0), name               # Theta(1): width^0 (Mlp2.vals)


def _witness_muon_curves(widths, first_seed, c):
    """One seed set's curves over ``widths`` (the means over its seeds) of the three layers' step-to-bound ratios and of the
    changes of the second hidden layer and output after one Muon step on the frozen gradients; every seed's steps hold the
    bounds."""
    ratio = {0: [], 1: [], 2: []}
    d2, df = [], []
    for N in widths:
        rs = ([], [], [])
        b, e = [], []
        for seed in range(first_seed, first_seed + SEEDS_PER_SET):
            w = _Witness.random(N, seed)
            etas = (c * math.sqrt(N), c, c / math.sqrt(N))
            steps = [-eta * orthogonalise(g_, 5, 1e-7) for eta, g_ in zip(etas, w.closed_form_grads())]
            for k, (S, eta) in enumerate(zip(steps, etas)):
                m, n = S.shape
                assert float(torch.linalg.matrix_norm(S, 2)) <= 1.21 * eta * 1.0001       # operator norm <= 1.21 eta
                assert float(S.abs().max()) <= 1.21 * eta * 1.0001                          # entries <= 1.21 eta
                bound = (1.21 * eta) ** 2 * min(m, n) / (m * n)
                assert _ms(S) <= bound * 1.0001                                            # the Upper hypothesis
                rs[k].append(_ms(S) / bound)
            W1 = [W + S for W, S in zip(w.W, steps)]
            f0, _, h1_0, _, h2_0 = w.forward(w.W)
            f1, _, h1_1, _, h2_1 = w.forward(W1)
            b.append(_ms(h2_1 - h2_0))
            e.append(float((f1 - f0) ** 2))
        for k in range(3):
            ratio[k].append(np.mean(rs[k]))
        d2.append(np.mean(b))
        df.append(np.mean(e))
    return {"ratio": ratio, "dh2": d2, "df": df}


def test_witness_muon_history_scales():
    """`histMuonE`: plain Muon on the frozen gradient matrices, eta = c sqrt(N) (W_in), c (W_h1), c / sqrt(N) (W_out).
    The executed direction has operator norm <= 1.21 and entries <= 1.21; the flat entry scale (1.21 eta)^2 min(n, m)/(m n)
    bounds ms(step) (`upper_muon1/2/3`: the scales the theorem needs); W_in and W_out saturate it (their gradient is
    rank 1 and so is the direction), while W_h1's gradient (a single input, a single output: rank 1) falls below the
    model's full-rank scale by ~1/width. The activations change by O(1) per step."""
    c = 0.3
    widths = (32, 64, 128, 256)
    curves = functools.cache(lambda k: _witness_muon_curves(widths, SEEDS_PER_SET * k, c))
    ratio = curves(0)["ratio"]
    assert min(ratio[0]) > 0.3 and min(ratio[2]) > 0.3, ratio                  # W_in, W_out: saturated (band 0.68 .. 1.21)
    assert -1.4 < _loglog_slope(widths, ratio[1]) < -0.6, ratio[1]              # W_h1: rank-1 gradient, ~1/width
    assert _width_slopes(widths, curves, "dh2").conforms(0.0)
    assert _width_slopes(widths, curves, "df").conforms(0.0)


def test_witness_steps_are_nonzero_and_depend_on_the_readout_init():
    """`Witness.StepsNonzero` and `grad{1,2,3}_pt` of WitnessHist5/6 in torch: at the single-entry draw pt(a) the
    (0,0) gradients are a N^-3/2, a N^-1, N^-1/2; the Adam and Muon steps of W_in, W_h1, W_out are nonzero at a = 1 and
    the first two vanish at a = 0 (the readout zeroed), with identical Z1, Z2 (so the earlier layers' steps depend on
    Z3); a random Gaussian draw with the same Z1, Z2 and another Z3 changes W_in's step."""
    eps, betas = 1e-3, (0.9, 0.99)
    for N in (4, 17, 64):
        w1, w0 = _Witness.single_entry(N, 1.0), _Witness.single_entry(N, 0.0)
        g1, g0 = w1.closed_form_grads(), w0.closed_form_grads()
        assert torch.allclose(torch.tensor([float(g1[0][0, 0]), float(g1[1][0, 0]), float(g1[2][0, 0])], dtype=D),
                              torch.tensor([N ** -1.5, N ** -1.0, N ** -0.5], dtype=D))
        for g, a in zip(g1, w1.autograd_grads()):
            assert torch.allclose(g, a, atol=1e-12)
        assert float(g0[0].abs().max()) == 0 and float(g0[1].abs().max()) == 0 and float(g0[2][0, 0]) > 0
        for step in (lambda g: Elementwise().execute(g, {}, 1, betas, eps), lambda g: orthogonalise(g, 5, 1e-7)):
            s1, s0 = [step(g) for g in g1], [step(g) for g in g0]
            assert all(float(s[0, 0]) > 0 for s in s1)                       # nonzero at the draw (all three layers)
            assert float(s0[0].abs().max()) == 0 and float(s0[1].abs().max()) == 0     # zero when Z3 is zeroed
        # the earlier layers' steps depend on Z3: same Z1, Z2, a different Z3
        wr = _Witness.random(N, 5)
        other_Z3 = torch.randn(1, wr.n1, dtype=D, generator=torch.Generator().manual_seed(9))
        wr2 = _Witness(N, wr.W[0], N ** 0.5 * wr.W[1], other_Z3)
        s_a = Elementwise().execute(wr.closed_form_grads()[0], {}, 1, betas, eps)
        s_b = Elementwise().execute(wr2.closed_form_grads()[0], {}, 1, betas, eps)
        assert not torch.allclose(s_a, s_b)
