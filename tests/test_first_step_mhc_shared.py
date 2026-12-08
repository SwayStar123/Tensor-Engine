"""First-step conditioning when the gates share a draw across uses."""
import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Graph
from tensor_engine import latent as latent_module
from tensor_engine.along import Along
from tensor_engine.latent import HALF_WIDTH, mixed_law, valued
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import mix as mix_module
from tensor_engine.step_constants import (GAUSSIAN_ROWS, GradientLaw, SharedScale, Stat, StepContext, dense_columns,
                                          step_constants)
from tensor_engine.torch_optim import DEFAULT_BETAS
from tests import bands
from tests.first_step_mhc_cases import (BASE, _assert_listed_misses, _back, _drawn, _fixed_model, _gated_mix, _local,
                                        _predict)


@pytest.mark.parametrize("name", ["sgd", "adam"])
def test_gates_whose_inputs_share_a_component_across_uses_derive_within_budget(name):
    """The gates' inputs share the shift's direction, so their pre-activations share W_post (shift) at every use: read
    as independent draws per use Adam's W_post was 1.32x of measured; drawn in groups of `latent.GROUP` per-use draws
    sharing the common part, it derives within budget (1.004x at 1024 seeds: the slow test below). Every other gain
    against the listed misses."""
    predicted = _predict("written_shared", name, 8, 16)
    assert 0 < max(predicted.quadrature_error.values()) <= HALF_WIDTH
    _assert_listed_misses("written_shared", name, predicted, 8, 16)


@pytest.mark.slow
def test_a_shared_gate_source_matches_the_executed_step_at_many_seeds():
    """`written_shared` under Adam at 1024 seeds (relative SE 1.1%): the latent reading over 8 -> 64 groups of 8
    per-use draws sharing a common draw (conditional expectations over every draw, the root's bias removed by a
    weighted jackknife) puts W_post at 1.004x and S_post at 1.005x of measured, within 15% + 2 SE (round 2's two-level
    Gamma match was 1.18x); every other gain against the listed misses."""
    predicted = _predict("written_shared", "adam", 8, 16)
    _assert_listed_misses("written_shared", "adam", predicted, 8, 16, 1024)


def test_mixed_law_reads_a_shared_sigmoid_gate_scale():
    """The shared level is integrated over the draws, not Gamma-matched: a signal scale s = sigmoid'(4 z), z ~ N(0, 1)
    shared by every use (`written_shared`'s sharpened gate), 128 uses of Gaussian signals and inputs, against Monte
    Carlo of the uses' process (a two-level Gamma match was 13.6% high on this law)."""
    k, size, group = 128, 2, latent_module.GROUP
    s = torch.sigmoid(torch.tensor(4.0 * np.random.default_rng(0).standard_normal(4096))).numpy()
    scale = s * (1 - s) / np.sqrt(np.mean((s * (1 - s)) ** 2))

    def law(value):
        x = Stat(1.0)
        return GradientLaw(size, dense_columns(size, k, x), 1.0, Stat(value), k, True, x)
    mixed = mixed_law([law(float(v)) for v in scale for _ in range(group)], _drawn(1.0, len(scale))[0])
    rng = np.random.default_rng(2)
    sums = np.abs((rng.standard_normal((100000, k)) * rng.standard_normal((100000, k))).sum(1))
    # `scale` is common to both sides: the Monte Carlo spread is that of the iid |sums|
    assert abs(sums.mean() - mixed.grad_l1() / size ** 2 / np.mean(scale)) <= bands.mean(sums)


def test_a_copy_sum_keeps_the_gate_gradients_shared_gaussian_scale():
    """The sum has the entry law of two independent Gaussians multiplied together."""
    delta = _predict("gated_mix", "adam").params[("E_gate", 0)].law.delta
    gaussian = math.sqrt(2 / math.pi)
    assert delta.abs / (delta.rms * gaussian) == pytest.approx((2 / math.pi) / gaussian, rel=1e-12)
    assert delta.kurt == pytest.approx(9.0, rel=1e-12)


def test_a_weighted_sum_multiplies_the_independent_scale_moments():
    """Four independent Gaussian weights add a chi_4 scale to the common Gaussian factor."""
    op = _gated_mix().tensors["mixed"].producer
    ctx = SimpleNamespace(size=lambda dim: BASE[dim.name], numel=lambda dims: math.prod(BASE[d.name] for d in dims))
    sc = StepContext(ctx, 1, 1, frozenset())
    normal = Stat(1.0, along=Along(0.0))
    scale = SharedScale(frozenset({0}), math.sqrt(2 / math.pi), 3.0)
    g = dataclasses.replace(normal, abs_mean=2 / math.pi, kurt=9.0, shared_scale=(scale,))
    weights = dataclasses.replace(normal, row=GAUSSIAN_ROWS)
    _, backward = mix_module.mixed_stream(sc, op, op.inputs, weights, normal, op.attrs["over"], op.attrs["targets"],
                                          32, 1.0)
    _, delta = backward(g)
    assert delta.abs / delta.rms == pytest.approx((2 / math.pi) * 3 * math.sqrt(2 * math.pi) / 8, rel=1e-12)
    assert delta.kurt == pytest.approx(9 * 1.5, rel=1e-12)


@pytest.mark.parametrize("rename", [False, True])
def test_a_renamed_stream_keeps_the_copy_sums_shared_scale(rename):
    """Both layouts give the product of a Gaussian and an independent Gaussian sum."""
    g = Graph()
    v, d, c = g.dim("v"), g.dim("d", width=1), g.dim("c")
    s, t = g.dim("s", base_size=2), g.dim("t", base_size=2)
    ids = g.input("tokens", v)
    left = g.expand(g.linear(ids, d, "left"), (s, d), "left_copies", new=(0,))
    axis = t if rename else s
    if rename:
        left = g.reshape(left, (t, d), "rename")
    right = g.expand(g.linear(ids, d, "right"), (axis, d), "right_copies", new=(0,))
    g.loss(g.linear(g.mul(left, right, "product"), c, "head"), CROSS_ENTROPY)
    m = _fixed_model(g, {"v": 8, "d": 32, "c": 2, "s": 2, "t": 2}, ADAM, base_std={"head": 1e-8})
    delta = step_constants(m, ADAM, betas=DEFAULT_BETAS).params["left", 0].law.delta
    assert delta.abs / delta.rms == pytest.approx(2 / math.pi, rel=1e-12)
    assert delta.kurt == pytest.approx(9.0, rel=1e-12)


def test_a_storage_identical_reshape_remaps_the_shared_axes():
    """The renamed copy sum has product-Gaussian moments for Gaussian cotangents."""
    g = Graph()
    n, renamed, d = g.dim("n"), g.dim("renamed"), g.dim("d", width=1)
    x, b = (g.input(name, d, encoding="dense") for name in ("x", "b"))
    copies = g.expand(x, (n, d), "copies", new=(0,))
    view = g.reshape(copies, (renamed, d), "view")
    factor = g.expand(b, (renamed, d), "factor", new=(0,))
    y = g.mul(view, factor, "y")
    sc = _local({n: 4, renamed: 4, d: 32})
    normal = Stat(1.0, along=Along(0.0))
    copied = dataclasses.replace(normal, along=Along(0.0, np.ones((4, 4))))
    dx, _ = _back(y, [copied, copied], normal, sc)
    (dx,) = _back(view, [copied], dx, sc)
    (dx,) = _back(copies, [normal], dx, sc)
    assert dx.abs / dx.rms == pytest.approx(2 / math.pi, rel=1e-12)
    assert dx.kurt == pytest.approx(9.0, rel=1e-12)


def test_a_fixed_weighted_sum_creates_its_own_scale_mixture():
    """Q is the row's squared weight norm at each draw."""
    g = Graph()
    s, t, d = g.dim("s", base_size=4), g.dim("t", base_size=4), g.dim("d", width=1)
    w = g.sinkhorn(g.input("logits", (s, t), encoding="dense"), s, t, "weights", eps=0.0)
    x = g.input("values", (s, d), encoding="dense")
    y = g.mix(w, x, s, "mix")
    u = np.full((4, 4), 0.25)
    ws = np.array([u] * 4 + [0.75 * np.roll(np.eye(4), i, axis=1) + 0.25 * u for i in range(4)])
    flat = ws.reshape(8, -1)
    r = np.sqrt(np.mean(flat ** 2))
    weights = Stat(r, along=Along(0.25 / r, np.cov(flat, rowvar=False, bias=True) / r ** 2))
    normal = Stat(1.0, along=Along(0.0))
    sc = _local({s: 4, t: 4, d: 32})
    q = np.array([1 / 4, 43 / 64])
    _, dx = _back(y, [dataclasses.replace(weights, fixed_samples=flat), normal], normal, sc)
    assert dx.abs / dx.rms == pytest.approx(math.sqrt(2 / math.pi) * np.sqrt(q).mean() / np.sqrt(q.mean()))
    assert dx.kurt == pytest.approx(3 * (q ** 2).mean() / q.mean() ** 2)

    for matrix in (ws[0], ws[-1]):
        conditioned = valued(matrix.ravel(), normal, sc, (s, t))
        _, dx = _back(y, [conditioned, normal], normal, sc)
        assert dx.rms ** 2 == pytest.approx(np.square(matrix).sum(axis=1).mean())
        assert dx.abs / dx.rms == pytest.approx(math.sqrt(2 / math.pi))
        assert dx.kurt == pytest.approx(3.0)

    _, dx = _back(y, [weights, normal], normal, sc)
    assert dx.abs / dx.rms == pytest.approx(math.sqrt(2 / math.pi))
    assert dx.kurt == 3.0
    assert mix_module.WEIGHTED_SCALE_AT_MEAN in sc.stated
