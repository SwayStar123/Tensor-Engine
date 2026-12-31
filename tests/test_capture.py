"""Input capture of Muon updates (`tensor_engine.capture`): the facts its certificates rest on, checked on the executed
quintic and optimizer, and the certificates the graph rules produce (docs/research/adam_clock_rule.md, sixth and
seventh follow-ups)."""
import dataclasses
import json
import math
from copy import deepcopy

import mpmath
import numpy as np
import pytest
import torch

from tensor_engine import Assumptions, Graph, derive_for, export_rules, load_rules, parameterize
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.assumptions import JOINT_CAPTURE_INDEPENDENCE
from tensor_engine.calculus import ORTHOGONAL_INPUT_CAPTURE, Chain, Elementwise, Grafted, Momentum, Orthogonal
from tensor_engine.capture import (CENTERED_REMAINDER, COTANGENT_MEAN_SHARE, DEPTH_CONE_GEOMETRY,
                                   DEPTH_RESIDUAL_SHARE, DIFFUSE_LAW,
                                   KEY_CONTRAST, MOMENTUM_LEDGER, NORMALISATION_FLOOR, ROW_SPACE_SHARE, Law,
                                   Outcome, input_laws)
from tensor_engine.claims import capture as capture_claims
from tensor_engine.claims.capture import KEY_POSITION_NULL, LEDGER_BOUND, LINEAR_MEAN_DECOMPOSITION
from tensor_engine.exponents import Mono
from tensor_engine.filter_transforms import Corrected
from tensor_engine.frontend import Traced
from tensor_engine.linear_filter import Filter
from tensor_engine.newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, newton_schulz_polynomial, orthogonalise
from tensor_engine.primitives.route import route
from tensor_engine.rules_data import _stated
from tests import bands
from tests.patching import patch_claim, without_facts

A = NEWTON_SCHULZ[0] ** NEWTON_SCHULZ_STEPS


class _RoutedCaptureModule(torch.nn.Module):
    def __init__(self, configuration=None):
        super().__init__()
        if configuration is None:
            self.register_buffer("bias", torch.tensor([-10.0, 10.0]))
        else:
            self.bias = None
        self.configuration = configuration

    def forward(self, x):
        scores = torch.stack((x[:, 0], x[:, 0]), dim=-1)
        values = torch.stack((x, -x), dim=-2)
        return route(scores, values, 1, bias=self.bias, configuration=self.configuration,
                     update_state=self.training and self.configuration is not None)


def _quintic_range(lo, hi, pieces):
    """An enclosure of one Newton-Schulz step's image of [lo, hi] by interval arithmetic."""
    a, b, c = (mpmath.iv.mpf(str(k)) for k in NEWTON_SCHULZ)
    low, high = mpmath.inf, -mpmath.inf
    for i in range(pieces):
        x = mpmath.iv.mpf([lo + (hi - lo) * mpmath.mpf(i) / pieces, lo + (hi - lo) * mpmath.mpf(i + 1) / pieces])
        y = a * x + b * x ** 3 + c * x ** 5
        low, high = min(low, y.a), max(high, y.b)
    return low, high


def test_quintic_bounds():
    """(2/3) t <= f(t) <= min(A t, 5/4) on [0, 1] for the executed five-step quintic f: one step maps [1/4, 5/4] into
    [2/3, 5/4] and multiplies x in (0, 1/4] by at least a + b / 16 > 1, so every iterate either enters [2/3, 5/4] or
    grows geometrically; and p(x) <= a x while x^2 <= -b / c. Hence U^T U >= (4/9) Y^T Y / (|Y|_F + eps)^2."""
    a, b, c = NEWTON_SCHULZ
    low, high = _quintic_range(mpmath.mpf(1) / 4, mpmath.mpf(5) / 4, 4000)
    assert low >= mpmath.mpf(2) / 3 and high <= mpmath.mpf(5) / 4
    assert a + b / 16 > 1 and (5 / 4) ** 2 <= -b / c
    t = np.linspace(1e-9, 1.0, 200001)
    f = newton_schulz_polynomial(t)
    assert (f >= 2 * t / 3).all() and (f <= np.minimum(A * t * (1 + 1e-12), 1.25)).all()
    assert newton_schulz_polynomial(1.0) == pytest.approx(0.6964364094697522, abs=1e-15)


def test_rule_a_frame_capture():
    """The executed orthogonalisation satisfies the frame-capture bounds."""
    from tensor_engine.claims.capture import CAPTURE_FRAME
    lower, upper = (float(CAPTURE_FRAME.value(k)) for k in ("lower", "upper"))
    rng = np.random.default_rng(0)
    for _ in range(200):
        n, r, m = 48, int(rng.integers(1, 7)), 24
        frame = np.linalg.qr(rng.standard_normal((n, r)))[0]
        energy = rng.uniform(0.2, 1.0, r)
        cov = frame @ np.diag(energy) @ frame.T
        c = energy.min() / energy.mean()
        y = rng.standard_normal((m, r)) @ frame.T * rng.uniform(0.01, 10)
        u = orthogonalise(torch.tensor(y), eps=0.0).numpy()
        kappa = np.trace(u @ cov @ u.T) / np.trace(cov)
        assert lower ** 2 * c / r <= kappa <= upper ** 2


@pytest.mark.parametrize("transform, filtered", [
    (Orthogonal(), lambda state, g: g + 0.95 * state["m"]),                         # Muon: Nesterov
    (Orthogonal(form=Momentum.EMA), lambda state, g: state["m"]),                    # NorMuon's EMA
    (Corrected(Orthogonal(form=Momentum.EMA)), lambda state, g: state["inner"]["m"]),  # MARS-Shampoo
], ids=("nesterov", "ema", "mars"))
def test_momentum_ledger(transform, filtered):
    """The executed filtered gradient from a zero state is Y_T - e_T G_0, Y_T = sum_s h_{T-s} G_s the step's filter and
    e its first-step term (`Transform.zero_state_term`; MARS: the correction coefficient times the inner filter, else
    none), and its leak outside the current input frame obeys `LEDGER_BOUND`: ||Y^exec P|| <= sum_s |h_{T-s}| q_s
    sum_{(s, T]} d_k + |e_T| q_0 sum_{(0, T]} d_k <= C max q max d |DC gain|, C the evaluated constant of both at unit
    DC gain."""
    betas = (0.9, 0.99)
    filt, start = transform.momentum_filter(betas), transform.zero_state_term(betas)
    gain = filt.dc_gain
    e = Filter((0.0,)) if start is None else start
    constant = LEDGER_BOUND.evaluate(filt=filt.scaled(1 / gain), start=None if start is None else e.scaled(1 / gain))
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(20):
        n, m, N = 24, 10, 3
        x, state, xs, ds, gs = rng.standard_normal((n, N)), {}, [], [], []
        for T in range(25):
            x = x + rng.uniform(0, 0.3) * rng.standard_normal((n, N))
            D = rng.standard_normal((m, N))
            G = D @ x.T / N
            transform.execute(torch.tensor(G), state, T + 1, betas, 1e-12)
            xs.append(x)
            ds.append(D)
            gs.append(G)
            h = filt(np.arange(T + 1))
            executed = filtered(state, torch.tensor(G)).numpy()
            assert np.allclose(executed, sum(h[T - s] * gs[s] for s in range(T + 1)) - e(T) * gs[0],
                               rtol=1e-10, atol=1e-12)
            q = [np.linalg.norm(d) / math.sqrt(N) for d in ds]
            drift = [0.0] + [np.linalg.norm(xs[k] - xs[k - 1]) / math.sqrt(N) for k in range(1, T + 1)]
            ledger = sum(abs(h[T - s]) * q[s] * sum(drift[s + 1:]) for s in range(T + 1)) \
                + abs(e(T)) * q[0] * sum(drift[1:])
            leak = np.linalg.norm(executed @ (np.eye(n) - x @ np.linalg.pinv(x)))
            assert leak <= ledger * (1 + 1e-9) + 1e-12
            assert ledger <= constant * max(q) * max(drift) * abs(gain) * (1 + 1e-9)
            worst = max(worst, leak / ledger if ledger else 0.0)
    assert worst > 0.1                  # the bound is exercised, not vacuous


def test_depth_cone():
    """The sampled cone bound is attained."""
    rng = np.random.default_rng(2)
    y = rng.standard_normal((6, 9))
    s = np.linalg.svd(y / np.linalg.norm(y), compute_uv=False)
    ratio = newton_schulz_polynomial(s) / s
    assert (ratio >= 2 / 3).all() and (ratio <= A).all()
    tightest = math.inf
    for _ in range(3000):
        n, k = 12, int(rng.integers(1, 13))
        basis = np.linalg.qr(rng.standard_normal((n, k)))[0]
        energy = rng.uniform(1, rng.uniform(1, 20), k)
        kernel = basis @ np.diag(energy) @ basis.T
        r = rng.standard_normal(n)
        rho = np.linalg.norm(basis.T @ r) / np.linalg.norm(r)
        q = energy.max() / energy.min()
        cos = r @ kernel @ r / np.linalg.norm(r) / np.linalg.norm(kernel @ r)
        tightest = min(tightest, cos / (rho * 2 * math.sqrt(q) / (1 + q)))
    assert 1 - 1e-9 <= tightest < 1.01


def test_gated_mean_identity():
    """Initialization independence does not certify a product law after shared-loss updates."""
    from tensor_engine.exponents import ONE
    rng = np.random.default_rng(3)
    n = 20
    mix = rng.standard_normal((n, n)) / math.sqrt(n)
    w_g, w_u = rng.standard_normal(n), rng.standard_normal(n)
    x = rng.standard_normal((100000, n)) @ mix.T
    x = np.concatenate([x, -x])
    silu = lambda t: t / (1 + np.exp(-t))  # noqa: E731
    cov = x.T @ x / len(x)
    assert (silu(x @ w_g) * (x @ w_u)).mean() == pytest.approx(w_g @ cov @ w_u / 2, rel=1e-9)
    g = Graph()
    d, d_ff = g.dim("d", width=1), g.dim("d_ff", width=1)
    x = g.input("x", d, encoding="dense")
    gate = g.linear(x, d_ff, "W_g")
    independent = g.mul(g.act(gate, "silu", name="gate1"), g.linear(x, d_ff, "W_u"), "independent")
    shared = g.mul(g.act(gate, "silu", name="gate2"), gate, "shared")
    g.loss(g.linear(g.add(independent, shared, "sum"), g.dim("out"), "head"))
    laws = input_laws(g, {t: ONE for t in g.tensors})
    assert laws["independent"] is Law.UNKNOWN and laws["shared"] is Law.UNKNOWN
    from tensor_engine.primitives import of
    mul = independent.producer
    assert of(mul).capture(mul, [Law.FRAME, Law.FRAME], {})[0] is Law.FRAME
    assert of(mul).capture(mul, [Law.FRAME, Law.MEAN], {})[0] is Law.MEAN
    assert of(mul).capture(mul, [Law.UNKNOWN, Law.FRAME], {})[0] is Law.UNKNOWN


def test_a_product_of_shared_factors_has_a_mean_only_for_even_powers():
    """x * x >= 0: of a centred Gaussian x its mean (E x^2)^2 is 1/3 of its energy E x^4 = 3, a Theta(1) share (a mean
    law), and so is x^4's (9 of 105); x^3 is centred for a symmetric x but not for a skewed one (no law derived)."""
    rng = np.random.default_rng(0)
    z = rng.standard_normal(2_000_000)
    for k, share in ((2, 1 / 3), (4, 9 / 105)):
        moment, energy = (z ** k).mean(), (z ** (2 * k)).mean()
        influence = 2 * z ** k / moment - z ** (2 * k) / energy      # delta-method draws of log (moment^2 / energy)
        assert moment ** 2 / energy == pytest.approx(share, rel=bands.mean(influence, tests=4))
    skewed = np.exp(z / 2) - math.exp(1 / 8)                    # centred, not symmetric
    assert abs((skewed ** 3).mean()) > bands.mean(skewed ** 3, tests=4)
    assert abs((z ** 3).mean()) < bands.mean(z ** 3, tests=4)
    from tensor_engine.exponents import ONE
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W")
    square = g.mul(h, h, "square")
    cube, fourth = g.mul(square, h, "cube"), g.mul(square, square, "fourth")
    g.loss(g.linear(g.add(g.add(square, cube, "s1"), fourth, "s2"), g.dim("out"), "head"))
    laws = input_laws(g, {t: ONE for t in g.tensors})
    assert laws["W"] is Law.DIFFUSE
    assert (laws["square"], laws["cube"], laws["fourth"]) == (Law.MEAN, Law.UNKNOWN, Law.MEAN)


def test_shared_loss_couples_distinct_gated_projections():
    """Two updates destroy the covariance cancellation available to distinct projections at initialization."""
    torch.manual_seed(4)
    x = torch.randn(1024, 32)
    x = torch.cat((x, -x))
    gate = torch.zeros(32, requires_grad=True)
    up = torch.zeros(32, requires_grad=True)
    with torch.no_grad():
        gate[0] = 1
        up[1] = 1

    def product_mean():
        return (torch.nn.functional.silu(x @ gate) * (x @ up)).mean()

    initial = product_mean().item()
    for _ in range(2):
        loss = -product_mean()
        loss.backward()
        with torch.no_grad():
            gate -= 0.5 * gate.grad
            up -= 0.5 * up.grad
            gate.grad = None
            up.grad = None
    trained = product_mean().item()
    # silu(a) b over the antithetic pair (x, -x) is a b / 2 (silu(t) - silu(-t) = t): the mean of 1024 independent
    # pairs of a product of two independent N(0, 1), over 2
    assert abs(initial) < bands.gaussian_mean(len(x) // 2, 1 / 2)
    assert trained > 0.1


@pytest.mark.parametrize("selection", ["bias", "configuration"])
def test_capture_recorder_observes_executed_route_selection(selection):
    from experiments.muon_capture import _CaptureRecorder, _member_inputs
    from tensor_engine.torch_routing import AuxFreeBias

    configuration = None if selection == "bias" else AuxFreeBias(2, step=0.25)
    if configuration is not None:
        configuration.bias.copy_(torch.tensor([-10.0, 10.0]))
    shared = torch.tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    recorder = _CaptureRecorder(_RoutedCaptureModule(configuration), (shared,), Traced(Graph(), {}))
    recorder.run(shared)
    route_node = next(node for node in recorder.module.graph.nodes if node.target is route)
    selected = recorder.selections[route_node.name]
    routed = _member_inputs(shared, 2, 2, selected)
    assert routed[0] is None
    torch.testing.assert_close(routed[1], shared)


def test_capture_recorder_records_selection_from_state_updating_loss_forward():
    from experiments.muon_capture import _CaptureRecorder
    from tensor_engine.torch_routing import AuxFreeBias

    configuration = AuxFreeBias(2, step=1.0)
    module = _RoutedCaptureModule(configuration)
    module.train()
    shared = torch.tensor([[1.0, 10.0], [2.0, 20.0]])
    recorder = _CaptureRecorder(module, (shared,), Traced(Graph(), {}))
    output = recorder.run(shared)
    loss = output.square().sum()
    route_node = next(node for node in recorder.module.graph.nodes if node.target is route)
    torch.testing.assert_close(recorder.selections[route_node.name],
                               torch.tensor([[True, False], [True, False]]))
    torch.testing.assert_close(output, shared)
    assert loss == 505.0
    torch.testing.assert_close(configuration.bias, torch.tensor([-1.0, 1.0]))
    assert configuration.selection(torch.zeros(2, 2), 1, None).eq(1).all()

    module.eval()
    probe = _CaptureRecorder(module, (shared,), Traced(Graph(), {}))
    probe.run(shared)
    torch.testing.assert_close(configuration.bias, torch.tensor([-1.0, 1.0]))


def test_data_dependent_weighting_does_not_preserve_a_diffuse_law():
    """Correlated route and pool scores bias symmetric values, unlike independent scores."""
    torch.manual_seed(5)
    values = torch.randn(20000, 4)
    routed = values.gather(1, values.argmax(dim=1, keepdim=True)).squeeze(1)
    independent_route = values.gather(1, torch.randn_like(values).argmax(dim=1, keepdim=True)).squeeze(1)
    pooled = (values.softmax(dim=1) * values).sum(dim=1)
    independent_pool = (torch.randn_like(values).softmax(dim=1) * values).sum(dim=1)
    assert routed.mean() > 0.5
    assert pooled.mean() > 0.2
    assert independent_route.mean().abs() < 0.03
    assert independent_pool.mean().abs() < 0.03

    g = Graph()
    experts, d = g.dim("experts", base_size=1), g.dim("d", width=1)
    scores = g.input("scores", experts, encoding="dense")
    members = g.input("members", (experts, d), encoding="dense")
    routed_tensor = g.route(scores, members, experts, Mono(), "routed", top_base_size=1)
    values_tensor = g.input("values", d, encoding="dense")
    pooled_tensor = g.pool(values_tensor, values_tensor, g.dim("block"), "pooled", bias=False)
    routed_read = g.linear(routed_tensor, d, "route_read")
    pooled_read = g.linear(pooled_tensor, d, "pool_read")
    g.loss(g.add(routed_read, pooled_read, "loss"), CROSS_ENTROPY)
    laws = input_laws(g, {t: Mono() for t in g.tensors})
    assert laws["routed"] is Law.UNKNOWN
    assert laws["pooled"] is Law.UNKNOWN
    derivation = derive_for(g, Chain(Orthogonal(rank="one"), "rank_one"))
    assert derivation.capture["route_read"].population.outcome is Outcome.UNDETERMINED
    assert derivation.capture["pool_read"].population.outcome is Outcome.UNDETERMINED
    conditional = derive_for(g, Chain(Orthogonal(rank="one"), "rank_one"),
                             Assumptions(capture_joint_law="independent"))
    assert conditional.capture["route_read"].law is Law.DIFFUSE
    assert conditional.capture["pool_read"].law is Law.DIFFUSE
    assert conditional.capture["route_read"].law_stated == (JOINT_CAPTURE_INDEPENDENCE,)
    assert conditional.capture["pool_read"].law_stated == (JOINT_CAPTURE_INDEPENDENCE,)
    assert JOINT_CAPTURE_INDEPENDENCE in conditional.stated


def _block(act: str, glu: bool, rope: bool, bias: bool = False, mean: bool = False, mask: str = "causal") -> Graph:
    """Build one pre-norm attention and MLP block."""
    g = Graph()
    d_in, d, heads, head_dim, d_ff = (g.dim("d_in", width=1), g.dim("d", width=1), g.dim("heads", width=1),
                                      g.dim("head_dim"), g.dim("d_ff", width=1))
    h = g.linear(g.input("x", d_in, encoding="dense"), d, "W_in")
    if mean:
        h = g.act(h, "gelu", name="act_in")
    a = g.norm(h, "ln_attn")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    if rope:
        q, k = g.rope(q, "rope_q", over=head_dim), g.rope(k, "rope_k", over=head_dim)
    o = g.attend(g.softmax(g.contract(q, k, over=head_dim, name="scores", scale=None), "probs", mask=mask), v, "attn")
    h = g.add(h, g.linear(g.reshape(o, (d,), "merge"), d, "W_o"), "res_attn")
    m = g.norm(h, "ln_mlp")
    up = g.linear(m, d_ff, "W_up")
    if bias:
        up = g.bias(up, "b_up")
    u = g.act(up, act, name="act")
    if glu:
        u = g.mul(u, g.linear(m, d_ff, "W_gate"), "glu")
    g.loss(g.linear(g.add(h, g.linear(u, d, "W_down"), "res_mlp"), g.dim("out"), "head"))
    return g


RANK_ONE = Chain(Orthogonal(rank="one"), "muon_rank_one")


@pytest.mark.parametrize("act, glu, law", [("silu", True, Law.UNKNOWN), ("gelu", False, Law.MEAN),
                                           ("tanh", False, Law.DIFFUSE)])
def test_mlp_down_law(act, glu, law):
    """Activation mean structure determines rank-capped population capture."""
    d = derive_for(_block(act, glu, rope=False), RANK_ONE)
    laws = input_laws(d.graph, {t: d.trained(t) for t in d.graph.tensors})
    down = d.graph.ops[[op.param.name if op.param else None for op in d.graph.ops].index("W_down")]
    assert laws[down.inputs[0].name] is law
    population = d.capture["W_down"].population
    if law is Law.DIFFUSE:
        assert population.outcome is Outcome.UNDETERMINED and population.correction == Mono.of(width=1) / 2
        assert DIFFUSE_LAW in population.stated and DIFFUSE_LAW not in d.stated
        assert ORTHOGONAL_INPUT_CAPTURE in d.param_stated["W_down"]
        assert not any("W_down" in issue and "capture" in issue for issue in d.issues)
        rules = parameterize(d, RANK_ONE)
        assert ORTHOGONAL_INPUT_CAPTURE in rules["W_down"].assumes
        assert rules["W_down"].lr == Mono()
        exported = export_rules(d, rules, optimizer=RANK_ONE, base_sizes={"width": 32})
        contract = ORTHOGONAL_INPUT_CAPTURE.name
        assert contract in {item["name"] for item in exported["parameters"]["W_down"]["rests_on"]}
        assert contract in {item["name"] for item in exported["derivation_rests_on"]}
        alternative = exported["parameters"]["W_down"]["capture"]["population"]
        assert alternative["outcome"] == "undetermined"
        assert alternative["rests_on"] == [_stated(DIFFUSE_LAW)]
    elif law is Law.MEAN:
        assert population.outcome is Outcome.CONDITIONAL
        assert population.stated == (COTANGENT_MEAN_SHARE, CENTERED_REMAINDER, NORMALISATION_FLOOR)
    else:
        assert population.outcome is Outcome.UNDETERMINED
        assert population.stated == ()


def test_bias_leaves_the_mean_undetermined():
    d = derive_for(_block("tanh", False, rope=False, bias=True), RANK_ONE)
    assert d.capture["W_down"].law is Law.UNKNOWN
    assert d.capture["W_down"].population.outcome is Outcome.UNDETERMINED


def test_shared_matrix_mean_capture_requires_a_multi_use_decomposition():
    """A single-use VJP identity does not certify the sum from distinct shared-matrix uses."""
    g = Graph()
    d_in, d, out = g.dim("d_in", width=1), g.dim("d", width=1), g.dim("out")
    hidden = g.linear(g.input("x", d_in, encoding="dense"), d, "W_in")
    mean_input = g.act(hidden, "gelu", "mean_input")
    diffuse_input = g.act(hidden, "tanh", "diffuse_input")
    first = g.linear(mean_input, d, "W_shared")
    second = g.linear(diffuse_input, d, "shared_use", shared="W_shared", scale=Mono.of(width=-1) / 2)
    g.loss(g.linear(g.add(first, second, "sum"), out, "head"))

    derivation = derive_for(g, RANK_ONE)
    uses = [op for op in g.ops if op.param is g.params["W_shared"]]
    assert uses[0].inputs[0] is mean_input
    assert uses[1].inputs[0] is diffuse_input
    assert uses[0].attrs["factor"] == Mono()
    assert uses[1].attrs["factor"] == Mono.of(width=-1) / 2

    certificate = derivation.capture["W_shared"]
    assert certificate.law is Law.MEAN
    assert certificate.population.outcome is Outcome.UNDETERMINED
    assert certificate.population.stated == ()
    assert "multiple use-site VJPs" in certificate.population.reason


def test_convolution_mean_capture_requires_a_patch_decomposition():
    """The plain-linear VJP identity does not certify convolutional patch gradients."""
    g = Graph()
    channels = g.dim("channels", width=1)
    hidden = g.linear(g.input("x", channels, encoding="dense"), channels, "W_in")
    mean_input = g.act(hidden, "gelu", "mean_input")
    g.loss(g.conv(mean_input, channels, g.dim("kernel"), "W_conv"), CROSS_ENTROPY)

    certificate = derive_for(g, RANK_ONE).capture["W_conv"]
    assert certificate.law is Law.MEAN
    assert certificate.population.outcome is Outcome.UNDETERMINED
    assert certificate.population.stated == ()
    assert "proved mean decomposition covers one plain linear use" in certificate.population.reason
    assert LINEAR_MEAN_DECOMPOSITION.name not in certificate.population.reason


def test_grouped_mean_capture_requires_a_grouped_vjp_decomposition():
    """The dense-linear VJP identity does not certify a grouped primitive inherited from Linear."""
    from tensor_engine.primitives.linear import executes_plain_linear

    g = Graph()
    channels, members = g.dim("channels", width=1), g.dim("members")
    hidden = g.linear(g.input("x", channels, encoding="dense"), channels, "W_in")
    mean_input = g.act(hidden, "gelu", "mean_input")
    output = g.grouped(mean_input, members, channels, "W_grouped")
    g.loss(output, CROSS_ENTROPY)

    op = output.producer
    certificate = derive_for(g, RANK_ONE).capture["W_grouped"]
    assert op.kind == "grouped"
    assert not executes_plain_linear(op)
    assert certificate.law is Law.MEAN
    assert certificate.population.outcome is Outcome.UNDETERMINED
    assert certificate.population.stated == ()
    assert "proved mean decomposition covers one plain linear use" in certificate.population.reason


@pytest.mark.parametrize("rope", [False, True])
def test_key_null_derived_and_executed(rope):
    """Unrotated softmax keys have the structurally predicted position null."""
    from tensor_engine.parameterization import parameterize
    from tensor_engine.torch_model import GraphModel, Shape
    g = _block("gelu", False, rope=rope, mean=True)
    d = derive_for(g, RANK_ONE)
    assert d.capture["W_k"].law is Law.MEAN and d.capture["W_k"].position_null is not rope
    assert not d.capture["W_q"].position_null and not d.capture["W_v"].position_null
    key = d.capture["W_k"].population
    assert key.outcome is (Outcome.CONDITIONAL if rope else Outcome.UNDETERMINED)
    assert key.stated == ((COTANGENT_MEAN_SHARE, CENTERED_REMAINDER, NORMALISATION_FLOOR) if rope
                          else (KEY_CONTRAST, DIFFUSE_LAW))
    torch.manual_seed(0)
    base = {"d_in": 32, "d": 32, "heads": 4, "head_dim": 8, "d_ff": 32, "out": 5}
    model = GraphModel(g, d, parameterize(d, RANK_ONE), Shape(base, {"width": 1.0}, {})).double()
    logits, recorded = model(None, record=True, inputs={"x": torch.randn(2, 6, 32, dtype=torch.float64)})
    logits[0].pow(2).sum().backward()
    k_input = next(op for op in g.ops if op.param is not None and op.param.name == "W_k").inputs[0].name
    x = recorded[k_input][0].reshape(-1, 32)
    constant = torch.linalg.lstsq(x, torch.ones(len(x), 1, dtype=torch.float64)).solution[:, 0]
    assert torch.allclose(x @ constant, torch.ones(len(x), dtype=torch.float64))
    share = {name: (model.params[GraphModel.key(name, 0)].grad.reshape(-1, 32) @ constant).norm()
             / model.params[GraphModel.key(name, 0)].grad.norm() for name in ("W_q", "W_k", "W_v")}
    assert share["W_q"] > 1e-3 and share["W_v"] > 1e-3
    assert (share["W_k"] < 1e-10) is not rope


def test_key_position_null_reads_each_proved_fact(monkeypatch):
    """W_k's position null is the contraction's key-shift fact and its mask's softmax shift fact: dropping either
    removes it, dropping the other mask's or the end-to-end chain (read by no rule) leaves it."""
    reads = {"causal": {"causal_softmax_shift_invariant", "contract_key_shift"},
             "none": {"softmax_shift_invariant", "contract_key_shift"}}
    blocks = {mask: _block("gelu", False, rope=False, mean=True, mask=mask) for mask in reads}
    assert all(derive_for(graph, RANK_ONE).capture["W_k"].position_null for graph in blocks.values())
    end_to_end = "key_gradient_annihilates_position_constants"
    assert set(KEY_POSITION_NULL.facts) == set().union(*reads.values()) | {end_to_end}
    for fact in KEY_POSITION_NULL.facts:
        with monkeypatch.context() as patch:
            patch_claim(patch, capture_claims, "KEY_POSITION_NULL", without_facts(KEY_POSITION_NULL, fact))
            for mask, graph in blocks.items():
                position_null = derive_for(graph, RANK_ONE).capture["W_k"].position_null
                assert position_null is (fact not in reads[mask]), (fact, mask)


def test_momentum_ledger_constant_comes_from_the_claim(monkeypatch):
    """The persistence obligation's ledger constant is the claim's evaluator."""
    def certificate():
        return derive_for(_block("gelu", False, rope=False), RANK_ONE).capture["W_q"].persistence

    from tensor_engine.capture import BETAS
    filt = RANK_ONE.transform.momentum_filter(BETAS)
    assert RANK_ONE.transform.zero_state_term(BETAS) is None
    constant = LEDGER_BOUND.evaluate(filt=filt.scaled(1 / filt.dc_gain))
    assert f"momentum ledger {constant:.4g} q d / F" in certificate().reason
    patch_claim(monkeypatch, capture_claims, "LEDGER_BOUND",
                dataclasses.replace(LEDGER_BOUND, evaluator=lambda constants, *, filt, start=None: 2.5))
    assert "momentum ledger 2.5 q d / F" in certificate().reason


def test_persistence_and_depth_obligations():
    """Depth obligations distinguish independent and shared repeated-block parameters."""
    from tensor_engine.calculus import MUON
    from tensor_engine.model_zoo.models import prenorm_mlp_stack
    from tensor_engine.roles import blocks
    capped, full = (derive_for(_block("gelu", False, rope=False), optimizer) for optimizer in (RANK_ONE, MUON))
    assert capped.capture["W_q"].persistence.stated == (MOMENTUM_LEDGER,)
    assert full.capture["W_q"].persistence.outcome is Outcome.DERIVED
    # full rank: a fixed share of the directions
    assert full.capture["W_q"].population.stated == (ROW_SPACE_SHARE, NORMALISATION_FLOOR)
    # A fixed fan-out on the GELU's shared mean.
    assert full.capture["head"].population.stated == (COTANGENT_MEAN_SHARE, CENTERED_REMAINDER, NORMALISATION_FLOOR)
    assert all(c.depth is None for c in full.capture.values())
    stack = derive_for(prenorm_mlp_stack(), MUON)
    repeated = {op.param.name for block in blocks(stack.graph).values() for op in block.ops if op.param is not None}
    assert repeated and all((c.depth is not None) == (name in repeated) for name, c in stack.capture.items())
    assert all(c.depth.stated == (DEPTH_RESIDUAL_SHARE, DEPTH_CONE_GEOMETRY, NORMALISATION_FLOOR)
               for name, c in stack.capture.items() if name in repeated)
    assert ORTHOGONAL_INPUT_CAPTURE in stack.stated
    from tensor_engine.model_zoo.models import deep_transformer
    untied = derive_for(deep_transformer(), MUON, init_independent_of=("depth",))
    tied = derive_for(deep_transformer(tied_depth=True), MUON, init_independent_of=("depth",))
    shared = set(tied.capture) & tied.graph.depth_tied
    assert shared
    assert all(tied.capture[name].depth.outcome is Outcome.UNDETERMINED for name in shared)
    assert all(tied.capture[name].depth.stated == () for name in shared)
    assert all("syntactic sharing" in tied.capture[name].depth.reason for name in shared)
    assert all("depth-varying values or Jacobian transport" in tied.capture[name].depth.reason for name in shared)
    assert all(untied.capture[name].depth.outcome is Outcome.CONDITIONAL for name in shared)
    assert all(untied.capture[name].depth.stated == (DEPTH_RESIDUAL_SHARE, DEPTH_CONE_GEOMETRY, NORMALISATION_FLOOR) for name in shared)


def test_persistence_spans_only_under_a_strict_order():
    """No old momentum leaves the frame when the update's own inputs span the input space, literally R >= fan_in: "full"
    by definition, a rank cap only where fan_in grows strictly slower than it. Equal exponents (rank one against a fixed
    fan_in) do not decide it, and an unordered rank leaves the obligation undetermined: W_h1's outcome is the ledger's
    conditional, undetermined, derived by rank one, a batch-growing rank and "full". W_in is derived on both sides of the
    line (the input's own frame, or spanning), so only its reason says which rule applied."""
    from tensor_engine.model_zoo.models import mlp
    outcomes = {"one": Outcome.CONDITIONAL, Mono.of(batch=1): Outcome.UNDETERMINED, "full": Outcome.DERIVED}
    for rank, expected in outcomes.items():
        capture = derive_for(mlp(), Chain(Orthogonal(rank=rank), "muon")).capture
        assert capture["W_h1"].persistence.outcome is expected, rank
        assert (capture["W_h1"].persistence.stated == (MOMENTUM_LEDGER,)) == (expected is Outcome.CONDITIONAL), rank
        spans = "its own inputs span the input space" in capture["W_in"].persistence.reason
        assert spans == (rank != "one"), rank


def test_executed_shared_update_counterexample():
    """Executed summed descent does not imply descent at every tied use."""
    generator = torch.Generator().manual_seed(3108)
    gradient = torch.randn(6, 4, generator=generator, dtype=torch.float64)
    uses = torch.stack((-gradient, 2 * gradient))
    total = uses.sum(dim=0)
    shared_update = orthogonalise(total, steps=NEWTON_SCHULZ_STEPS, eps=1e-7)
    first_alignment = (uses[0] * shared_update).sum()
    second_alignment = (uses[1] * shared_update).sum()
    summed_alignment = (total * shared_update).sum()
    assert torch.equal(total, gradient)
    assert summed_alignment > 0
    assert first_alignment < 0 < second_alignment


def test_law_lattice():
    from tensor_engine.capture import averaged, join, shifted
    F, M, D, U = Law.FRAME, Law.MEAN, Law.DIFFUSE, Law.UNKNOWN
    assert join(F, F) is F and join(F, D) is M and join(M, D) is M and join(D, D) is D
    assert join(M, M) is U and join(M, U) is U and join(D, U) is U
    assert averaged(F) is M and averaged(D) is D and shifted(D) is U and shifted(F) is F


def test_primitive_laws_on_a_lookup_stream():
    """Primitive laws compose on a lookup stream."""
    from tensor_engine.exponents import ONE
    g = Graph()
    vocab, d, d2 = g.dim("vocab"), g.dim("d", width=1), g.dim("d2", width=1)
    e = g.linear(g.input("tokens", vocab), d, "embed")
    s = g.stream(e, "s", depth=Mono.of(depth=1))
    a = g.norm(s, "ln")
    probs = g.softmax(g.contract(g.linear(a, d, "W_q"), g.linear(a, d, "W_k"), over=d, name="sc", scale=None), "p")
    o = g.attend(probs, g.linear(a, d, "W_v"), "att")
    s = g.residual(s, g.linear(o, d, "W_o"), "res")
    cat = g.concat([g.dropout(e, name="drop"), a], (d2,), "cat")
    out = g.dim("out")
    g.loss(g.add(g.linear(cat, out, "head"), g.linear(g.norm(s, "ln_f"), out, "head2"), "logits"))
    laws = input_laws(g, {t: ONE for t in g.tensors}, {"res": ONE})
    assert laws["embed"] is Law.FRAME and laws["att"] is Law.UNKNOWN and laws["drop"] is Law.MEAN
    assert laws["s"] is Law.UNKNOWN and laws["ln"] is Law.UNKNOWN and laws["cat"] is Law.UNKNOWN


def test_primitive_capture_laws_by_branch():
    """Shipped capture laws on built ops: the term fold's branches (`defn.capture`: passes, shifts, sums and
    energy-weighted joins, products, averaging contractions, position moves) and the kept overrides."""
    from tensor_engine.capture import CaptureScales
    from tensor_engine.exponents import mono_max
    from tensor_engine.primitives import of

    F, M, D, U = Law.FRAME, Law.MEAN, Law.DIFFUSE, Law.UNKNOWN
    g = Graph()
    d, e, heads, head_dim = g.dim("d", width=1), g.dim("e", width=1), g.dim("heads"), g.dim("head_dim")
    x, y = (g.input(name, d, encoding="dense") for name in ("x", "y"))

    def law(t, laws, scales=None, assumptions=Assumptions(), inputs=False):
        op = t.producer
        values = CaptureScales(scales or {s.name: Mono() for s in op.inputs})
        values.assumptions, values.factors = assumptions, None
        values.params = None if op.param is None else {op.param.name: Mono()}
        return of(op).capture(op, laws, values)[1 if inputs else 0]

    every = (F, M, D, U)
    for t in (g.linear(x, e, "W"), g.gain(x, "gain", (d,)), g.scale(x, Mono(), "scale"), g.stop_gradient(x, "stop"),
              g.reshape(x, (d,), "same"), g.stream(x, "s", depth=Mono.of(depth=1))):
        assert [law(t, [a]) for a in every] == list(every)
    for t in (g.bias(x, "b"), g.offset(x, "one", value=1.0)):
        assert [law(t, [a]) for a in every] == [F, M, U, U]
    dropped = g.dropout(x, name="drop")
    assert [law(dropped, [a]) for a in every] == [M, M, D, U]
    for t in (g.position_reduce(x, "average"), g.shortconv(x, g.dim("kernel", kernel=1), "conv")):
        assert [law(t, [a]) for a in every] == [M, M, D, U]
    assert law(g.slice(x, (d,), "first", position_index=(1, 0)), [F]) is U
    prefix = g.scan(x, "prefix", "sum", 1)          # a sum over a row-dependent range of positions: not an average
    assert [law(prefix, [a]) for a in every] == [U, U, U, U]
    pair = g.input("pair", (heads, d), encoding="dense")
    averaged = g.feature_reduce(pair, heads, d, "heads_mean", "mean", (-2,), False)    # a fixed projection: not derived
    assert [law(averaged, [a]) for a in every] == [U, U, U, U]
    rotated = g.rope(g.input("q", (heads, head_dim), encoding="dense"), "rope", over=head_dim)
    assert [law(rotated, [a]) for a in (D, F, M, U)] == [D, U, U, U]

    added = g.add(x, y, "sum")
    assert law(added, [F, D]) is M and law(added, [D, U]) is U
    nothing = g.zero(x, "nothing")          # possibly exactly zero: no frame, so x + 0 claims no mean x lacks
    assert [law(nothing, [a]) for a in every] == [U, U, U, U]
    assert law(g.add(nothing, y, "plus_zero"), [law(nothing, [D]), D]) is not M
    assert law(added, [D, M], {"x": Mono(), "y": Mono.of(width=-1)}) is D
    stack = g.depth_stack(x, "stack", depth=Mono.of(depth=1))
    streamed = g.stream(x, "streamed", depth=Mono.of(depth=1))
    pushed = g.depth_push(stack, y, "push")
    # replaces the stream: its start's premises stay with the fold
    mapped = g.stream_map(streamed, g.norm(streamed, "renorm", gain=False), "mapped")
    assert law(mapped, [U, M]) is M and law(mapped, [U, M], inputs=True) == (0, 1)
    read = g.depth_read(stack, "read", partial=y, zero_init=False)
    for t in (g.residual(streamed, y, "res", scale=Mono()), pushed, read):
        assert law(t, [F, D]) is M and law(t, [D, U]) is U
    lerp = g.lerp(x, y, "lerp", "w")        # x + w (y - x): x's coefficients 1 and w can cancel
    assert [law(lerp, laws) for laws in ([F, D], [D, D], [F, F])] == [U, U, U]
    for t in (pushed, read):
        # the sources are samples of one population: their means can cancel
        assert [law(t, laws) for laws in ([M, M], [F, M], [M, F])] == [U, U, U]

    product = g.mul(x, y, "product")
    for laws, expected in (([U, F], U), ([F, F], F), ([F, M], M), ([D, D], U), ([D, F], U)):
        assert law(product, laws) is expected
    assert law(product, [D, D], assumptions=Assumptions(capture_joint_law="independent")) is D
    assert law(g.mul(x, x, "square"), [D, D]) is M          # x * x >= 0: a mean whatever the joint law

    scores = g.contract(g.linear(x, e, "W_q"), g.linear(x, e, "W_k"), over=e, name="scores", scale=None)
    attended = g.attend(g.softmax(scores, "probs"), g.linear(x, e, "W_v"), "att")
    assert law(attended, [U, F]) is M and law(attended, [F, D]) is D
    n = g.dim("n")
    keyed = g.mix(g.input("w", n, encoding="dense"), g.input("v", n, encoding="dense"), n, "keyed", keys=g.counts.seq)
    # no output feature: the values carry the key label, read at other positions
    assert [law(keyed, [F, a]) for a in (F, D)] == [M, D] and law(keyed, [U, F], inputs=True) == (1,)

    big, small = Mono(), Mono.of(width=-1)
    cat = g.concat([x, y], (g.dim("d2", width=1),), "cat")
    assert law(cat, [D, M], {"x": big, "y": big}) is M
    assert law(cat, [M, M], {"x": big, "y": big}) is U
    assert law(g.concat([x, y], (d,), "cat_positions", along="positions"), [M, M]) is U
    assert law(cat, [D, M], {"x": big, "y": small}) is D
    assert law(cat, [M, D], {"x": big, "y": small}) is M
    envelope = mono_max([Mono.of(width=1), Mono.of(depth=1)])           # piecewise: no single power law
    assert law(cat, [D, M], {"x": envelope, "y": small}) is D
    # the energy squares the envelope scale: 2*max(w, d) leads 2*w, while the raw max(w, d) would cross 2*w
    assert law(cat, [D, M], {"x": envelope, "y": Mono.of(width=1)}, inputs=True) == (0,)

    for kind, kept in (("layer", [F, U, D, U]), ("rms", list(every)), ("l2", list(every))):
        normed = g.norm(x, kind, kind=kind)
        assert [law(normed, [a]) for a in every] == kept and law(normed, [M], inputs=True) == (0,)
    clamped = g.norm(x, "clamped", kind="l2", clamp=True, eps=1e-5)     # a clamp the term fold does not read
    assert law(clamped, [M]) is M and law(clamped, [M], inputs=True) == (0,)
    rows = g.dim("rows")
    balanced = g.sinkhorn(g.input("logits", (rows, rows), encoding="dense"), rows, rows, "balanced")
    assert [law(balanced, [a]) for a in every] == [M, M, M, M]
    copies = g.dim("copies")
    state = g.stream(g.expand(x, (copies, d), "copies", new=(0,)), "hs", Mono.of(depth=1))
    mixing = g.sinkhorn(g.input("mixing_logits", (copies, copies), encoding="dense"), copies, copies, "mixing")
    hyper = g.hyper_residual(state, mixing, g.input("weight", copies, encoding="dense"), y, "hyper", scale=Mono())
    assert law(hyper, [D, M, M, D]) is D
    normalized = g.residual(streamed, y, "normalized", scale=Mono(), normalized="step")
    dominated = {"streamed": Mono.of(width=-1), "y": Mono()}     # the difference y - x still joins the stream's law
    assert law(normalized, [D, F], dominated) is U and law(normalized, [D, F], dominated, inputs=True) == (0, 1)


def test_delta_rule_capture_requires_joint_score_value_independence():
    g = Graph()
    seq, key, value = g.dim("seq"), g.dim("key"), g.dim("value")
    q = g.input("q", (seq, key), encoding="dense")
    k = g.input("k", (seq, key), encoding="dense")
    v = g.input("v", (seq, value), encoding="dense")
    read = g.delta_rule(q, k, v, None, None, "read")
    scales = {name: Mono() for name in g.tensors}

    stated = {}
    laws = input_laws(g, scales, assumptions=Assumptions(), stated=stated)
    assert laws[read.name] is Law.UNKNOWN
    assert stated[read.name] == ()

    laws = input_laws(g, scales, assumptions=Assumptions(capture_joint_law="independent"), stated=stated)
    assert laws[read.name] is Law.DIFFUSE
    assert stated[read.name] == (JOINT_CAPTURE_INDEPENDENCE,)


@pytest.mark.parametrize("fn, scale, input_law, expected", [
    ("relu", Mono(), Law.FRAME, Law.FRAME),
    ("relu", Mono(), Law.DIFFUSE, Law.MEAN),
    ("gelu", Mono(), Law.DIFFUSE, Law.MEAN),
    ("tanh", Mono(), Law.DIFFUSE, Law.DIFFUSE),
    ("gelu", Mono.of(width=1), Law.DIFFUSE, Law.UNKNOWN),
])
def test_activation_capture_metadata(fn, scale, input_law, expected):
    """Exact activation metadata determines zero versus nonzero Gaussian means."""
    from tensor_engine.capture import CaptureScales
    from tensor_engine.primitives import of
    g = Graph()
    op = g.act(g.input("x", g.dim("d", width=1), encoding="dense"), fn, name="y").producer
    scales = CaptureScales({"x": scale})
    scales.assumptions = Assumptions()
    assert of(op).capture(op, [input_law], scales)[0] is expected

    from tensor_engine.activations import ACTIVATIONS
    assert all(a.gaussian_mean_nonzero is None for a in ACTIVATIONS.values() if a.odd)
    assert all(a.gaussian_mean_nonzero is True for a in ACTIVATIONS.values() if not a.odd)


def test_concat_passes_position_shifts():
    """Feature concatenation preserves position shifts; position concatenation does not."""
    from tensor_engine.primitives import of
    from tensor_engine.primitives.base import ANY, KEYS, POSITION
    g = Graph()
    d = g.dim("d", width=1)
    a, b = g.input("a", d, encoding="dense"), g.input("b", d, encoding="dense")
    for along, expected in (("features", {POSITION, KEYS}), ("positions", set())):
        op = g.concat([a, b], (d,) if along == "positions" else (g.dim(f"d2{along}", width=1),), f"c_{along}",
                      along=along).producer
        assert all(kinds == frozenset(expected) for kinds in of(op).invariance(op, frozenset({POSITION, KEYS}), [[], []]))
        assert all(ANY in kinds for kinds in of(op).invariance(op, frozenset({ANY}), [[], []]))


def test_capture_fold_claims_no_law_its_term_leaves_open():
    """`defn.capture` on terms whose law the term does not determine: a summand reached twice (exact zero up to
    `Stop`), a data condition, no data branch, a fill adding a value, a feature pick or a storage move, a constant
    part, a coefficient of stated growth or of unknown scale; and a channel pad of a nonzero value."""
    from types import SimpleNamespace
    from tensor_engine.capture import CaptureScales
    from tensor_engine.defn import term
    from tensor_engine.defn.capture import capture
    from tensor_engine.primitives import of

    F, M, D, U = Law.FRAME, Law.MEAN, Law.DIFFUSE, Law.UNKNOWN
    g = Graph()
    d = g.dim("d", width=1)
    a, b = (g.input(name, d, encoding="dense") for name in ("a", "b"))
    pair = g.add(a, b, "pair").producer
    x, y = (term.Input((term.B, term.P, *term.features((d,))), i) for i in (0, 1))
    f, = term.features((d,))
    storage = term.Label("s", term.STORAGE)

    def laws(expr, inputs, op=pair):
        primitive = SimpleNamespace(defn=lambda _: term.Defn(expr), rule_set=SimpleNamespace(source=None))
        scales = CaptureScales({t.name: Mono() for t in op.inputs})
        scales.assumptions, scales.factors, scales.params = Assumptions(), None, None
        return [capture(primitive, op, list(given), scales)[0] for given in inputs]

    zero, one = term.Const((), 0.), term.Const((), 1.)
    each = [(F, D), (M, D), (D, D)]
    for expr in (term.co("sub", x, x), term.co("sub", x, term.Stop(x)),
                 term.co("where", term.co("gt", x, zero), x, zero), term.co("where", term.co("gt", x, zero), one, zero),
                 term.move(x.labels, term.Gat(f, f, (0,)), x),
                 term.move((term.B, term.P, storage), term.Mod(storage, storage, shift=1), x)):
        assert laws(expr, each) == [U, U, U]
    padded = term.move(x.labels, term.Aff(f, f, lo=1, hi=1, fill=1.), x)
    assert laws(padded, each) == [F, M, U] and laws(term.move(x.labels, term.Aff(f, f, lo=1, hi=1), x), each) == [F, M, D]
    assert laws(term.move(x.labels, term.Cat(f, (f, f)), x, term.Const(x.labels, 1.)), each) == [F, M, U]
    grown = term.co("add", x, term.co("mul", term.Const((), 2., scale=Mono.of(width=1)), y))
    assert laws(grown, [(F, D)]) == [D]
    buffer = term.co("add", x, term.co("mul", term.Buf((), value=lambda ctx: None), y))
    assert laws(buffer, [(F, D)]) == [U]
    rolled = [term.move(x.labels, term.Mod(f, f, shift=1), x) for _ in range(2)]     # two nodes, one value
    top = term.Sel(x.labels, x, f, 1)
    same = term.move(x.labels, term.Mod(f, f), x)
    for expr in (term.co("sub", *rolled), term.co("sub", x, same), term.co("where", top, x, zero),
                 term.co("where", term.Sel(x.labels, y, f, 1), x, zero), term.co("mul", zero, x)):
        assert laws(expr, each) == [U, U, U]
    assert laws(term.co("add", x, term.co("mul", zero, y)), [(D, M)]) == [D]
    assert laws(term.move(x.labels, term.Aff(f, f, lo=1, hi=1, fill=float("-inf")), x), each) == [F, M, U]

    width = g.dim("width", width=1)
    spatial = g.reshape(g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in"), (width,), "spatial")
    spatial.producer.attrs.update(physical_shape=("batch", width, 2, 2), source_batch_axis=0)
    channels = g.spatial_transform(spatial, "channels", ("pad", (0, 0, 0, 0, 1, 1), 0.5),
                                   input_shape=("batch", width, 2, 2), input_sizes=(2, 32, 2, 2)).producer
    scales = CaptureScales({"spatial": Mono()})
    scales.assumptions, scales.factors, scales.params = Assumptions(), None, None
    assert [of(channels).capture(channels, [law], scales)[0] for law in (F, M, D)] == [F, M, U]


def test_undetermined_paths():
    """Unsupported use and rank ordering remain undetermined."""
    from tensor_engine.model_zoo.models import lookup_mlp
    tied = derive_for(lookup_mlp(tied=True), RANK_ONE)
    assert any(c.own.outcome is Outcome.UNDETERMINED and "transposed" in c.own.reason for c in tied.capture.values())
    g = Graph()
    d, e = g.dim("d", width=1), g.dim("e", experts=1)
    g.loss(g.linear(g.act(g.linear(g.input("x", d, encoding="dense"), e, "W_r"), "relu"), g.dim("out"), "W_o"))
    unordered = derive_for(g, Chain(Orthogonal(), "muon"))
    assert unordered.capture["W_r"].population.outcome is Outcome.UNDETERMINED


def test_a_small_mean_does_not_make_a_diffuse_sum_a_mean():
    """Only a leading mean-carrying summand determines a diffuse sum's mean law."""
    from tensor_engine.capture import join_scaled
    from tensor_engine.exponents import Envelope, mono_max
    small, big = Mono.of(width=-1), Mono()
    assert join_scaled([Law.DIFFUSE, Law.MEAN], [big, small]) is Law.DIFFUSE
    assert join_scaled([Law.DIFFUSE, Law.MEAN], [big, big]) is Law.MEAN
    assert join_scaled([Law.MEAN, Law.DIFFUSE], [big, small]) is Law.MEAN
    assert join_scaled([Law.DIFFUSE, Law.DIFFUSE], [big, small]) is Law.DIFFUSE

    piecewise_big = mono_max((Mono.of(width=1), Mono.of(depth=1)))
    assert join_scaled([Law.DIFFUSE, Law.MEAN], [piecewise_big, big]) is Law.DIFFUSE

    crossing = mono_max((Mono.of(width=2), Mono.of(depth=-1)))
    assert join_scaled([Law.DIFFUSE, Law.MEAN], [piecewise_big, crossing]) is Law.MEAN

    equivalent_envelope = Envelope(((big,),))
    assert join_scaled([Law.DIFFUSE, Law.MEAN], [equivalent_envelope, big]) is Law.MEAN


def test_dominated_mean_write_does_not_change_a_growing_diffuse_stream():
    """A vanishing mean write cannot supply rule B to a growing diffuse stream."""
    g = Graph()
    width = g.dim("width", width=1)
    x = g.input("x", width, encoding="dense")
    stream = g.stream(x, "stream", depth=Mono.of(depth=1))
    mean = g.act(x, "gelu", name="mean")
    small_mean = g.scale(mean, Mono.of(width=-1), "small_mean")
    stream = g.residual(stream, small_mean, "write", scale=Mono.of(depth=-1))
    g.loss(g.linear(stream, g.dim("out"), "read"))
    derivation = derive_for(g, RANK_ONE)
    laws = input_laws(g, {name: derivation.trained(name) for name in g.tensors}, derivation.evaluated_factors)
    assert laws["mean"] is Law.MEAN
    assert laws["small_mean"] is Law.MEAN
    assert laws["stream"] is Law.DIFFUSE
    assert laws["write"] is Law.DIFFUSE
    population = derivation.capture["read"].population
    assert population.outcome is Outcome.UNDETERMINED
    assert population.correction == Mono.of(width=1) / 2
    assert population.stated == (DIFFUSE_LAW,)


@pytest.mark.parametrize("kind", ["depth_push", "hyper_residual", "residual"])
def test_stream_write_law_excludes_transport(kind):
    """The new value has a mean even when the diffuse state dominates; join the state only once."""
    from tensor_engine.primitives import of
    g = Graph()
    d, copies = g.dim("width", width=1), g.dim("copies")
    x = g.input("x", d, encoding="dense")
    entry = g.act(x, "gelu", name="entry")
    depth = Mono.of(depth=1)
    if kind == "depth_push":
        out = g.depth_push(g.depth_stack(x, "s", depth), entry, "write")
    elif kind == "hyper_residual":
        state = g.stream(g.expand(x, (copies, d), "copies", new=(0,)), "s", depth)
        matrix = g.sinkhorn(g.input("logits", (copies, copies), encoding="dense"), copies, copies, "mix")
        out = g.hyper_residual(state, matrix, g.input("weight", copies, encoding="dense"), entry, "write", scale=Mono())
    else:
        out = g.residual(g.stream(x, "s", depth), entry, "write", scale=Mono())
    op = out.producer
    scales = dict.fromkeys(g.tensors, Mono())
    co_leading = input_laws(g, scales)["s"]
    scales[entry.name] = Mono.of(width=-1)
    laws = input_laws(g, scales)
    assert laws["s"] is Law.DIFFUSE and laws[entry.name] is Law.MEAN
    inputs = [laws[t.name] for t in op.inputs]
    assert of(op).capture_write(op, inputs, scales)[0] is Law.MEAN
    assert co_leading is Law.MEAN


def test_stream_premises_come_only_from_co_leading_writes():
    """A conditional subleading write does not make the carried stream conditional."""
    for scale, expected in ((Mono.of(width=-1), ()), (Mono(), (JOINT_CAPTURE_INDEPENDENCE,))):
        g = Graph()
        experts, width = g.dim("experts", base_size=1), g.dim("width", width=1)
        stream = g.stream(g.input("x", width, encoding="dense"), "stream", depth=Mono.of(depth=1))
        routed = g.route(g.input("scores", experts, encoding="dense"),
                         g.input("members", (experts, width), encoding="dense"),
                         experts, Mono(), "routed", top_base_size=1)
        g.loss(g.residual(stream, routed, "write", scale=scale), CROSS_ENTROPY)
        stated = {}
        laws = input_laws(g, {name: Mono() for name in g.tensors},
                          assumptions=Assumptions(capture_joint_law="independent"), stated=stated)
        assert laws["stream"] is Law.DIFFUSE
        assert stated["stream"] == expected


def test_parameter_premises_come_only_from_co_leading_uses():
    """A width-suppressed conditional use does not make a shared parameter's law conditional."""
    for scale, expected in ((Mono.of(width=-1), ()), (Mono(), (JOINT_CAPTURE_INDEPENDENCE,))):
        g = Graph()
        experts, width = g.dim("experts", base_size=1), g.dim("width", width=1)
        x = g.input("x", width, encoding="dense")
        direct = g.linear(x, width, "W")
        routed = g.route(g.input("scores", experts, encoding="dense"),
                         g.input("members", (experts, width), encoding="dense"),
                         experts, Mono(), "routed", top_base_size=1)
        routed = g.scale(routed, scale, "small_routed")
        conditional = g.linear(routed, width, "W_routed", shared="W")
        g.loss(g.add(direct, conditional, "loss"), CROSS_ENTROPY)
        derivation = derive_for(g, RANK_ONE, Assumptions(capture_joint_law="independent"))
        assert derivation.capture["W"].law is Law.DIFFUSE
        assert derivation.capture["W"].law_stated == expected


def test_sinkhorn_mean_law_states_its_bounded_logits_premise():
    from tensor_engine import export_rules
    from tensor_engine.primitives.sinkhorn import BOUNDED_LOGITS

    g = Graph()
    streams = g.dim("streams", width=1)
    left = g.input("left", (streams, streams), encoding="dense")
    right = g.input("right", (streams, streams), encoding="dense")
    logits = g.mul(left, right, "logits")
    balanced = g.sinkhorn(logits, streams, streams, "balanced", eps=0)
    g.loss(g.linear(balanced, g.dim("out"), "read"))
    stated = {}
    assumptions = Assumptions(capture_joint_law="independent")
    laws = input_laws(g, {name: Mono() for name in g.tensors}, assumptions=assumptions, stated=stated)
    assert laws[logits.name] is Law.DIFFUSE
    assert stated[logits.name] == (JOINT_CAPTURE_INDEPENDENCE,)
    assert laws[balanced.name] is Law.MEAN
    assert stated[balanced.name] == (BOUNDED_LOGITS,)
    derivation = derive_for(g, RANK_ONE, assumptions)
    assert derivation.capture["read"].law is Law.MEAN
    assert derivation.capture["read"].law_stated == (BOUNDED_LOGITS,)
    exported = export_rules(derivation, parameterize(derivation, RANK_ONE), optimizer=RANK_ONE,
                            base_sizes={"width": 8})
    assert exported["parameters"]["read"]["capture"]["law_rests_on"] == [_stated(BOUNDED_LOGITS)]


def test_irrelevant_selector_premise_and_unknown_result_do_not_propagate():
    from tensor_engine.primitives.sinkhorn import BOUNDED_LOGITS

    g = Graph()
    positions = g.dim("positions", width=1)
    raw = g.input("raw", (positions, positions), encoding="dense")
    selector = g.sinkhorn(raw, positions, positions, "selector", eps=0)
    scores = g.input("scores", (positions, positions), encoding="dense")
    masked = g.keymask(scores, "masked", mode="topk", selector=selector, count=1)
    unknown = g.norm(selector, "unknown", kind="layer")
    stated = {}
    laws = input_laws(g, {name: Mono() for name in g.tensors}, stated=stated)

    assert laws[selector.name] is Law.MEAN
    assert stated[selector.name] == (BOUNDED_LOGITS,)
    assert laws[masked.name] is Law.UNKNOWN          # an infinite fill is no value of the population
    assert stated[masked.name] == ()
    assert laws[unknown.name] is Law.UNKNOWN
    assert stated[unknown.name] == ()


def test_normalized_residual_capture_uses_difference_and_learned_step_scale():
    """The nGPT write is alpha * (branch - stream), before the RMS renormalisation."""
    g = Graph()
    width = g.dim("width", width=1)
    x = g.input("x", width, encoding="dense")
    stream = g.stream(x, "stream", depth=Mono.of(depth=1))
    mean = g.act(x, "gelu", name="mean")
    stream = g.residual(stream, mean, "write", scale=Mono(), normalized="step")
    g.loss(stream, CROSS_ENTROPY)
    scales = {name: Mono() for name in g.tensors}
    scales["mean"] = Mono.of(width=-1)
    laws = input_laws(g, scales, param_scales={"step": Mono.of(width=-1)})
    assert laws["mean"] is Law.MEAN
    assert laws["write"] is Law.DIFFUSE
    assert laws["stream"] is Law.DIFFUSE

    # Once a leading write makes the typical stream mean-carrying, its subtraction can cancel the branch mean.
    laws = input_laws(g, {name: Mono() for name in g.tensors}, param_scales={"step": Mono.of(width=1)})
    assert laws["write"] is Law.UNKNOWN
    assert laws["stream"] is Law.UNKNOWN

    with pytest.raises(ValueError, match="derived scale of step"):
        input_laws(g, {name: Mono() for name in g.tensors})


def test_normalized_residual_renormalisation_can_destroy_a_mean():
    """Sample-wise RMS normalization maps the mean-carrying scalar law {2, -1} to the centred law {1, -1}."""
    from tensor_engine.capture import renormalized
    from tensor_engine.torch_ops import normalized_residual

    assert renormalized(Law.MEAN) is Law.UNKNOWN
    stream = torch.tensor([[[2.0]], [[-1.0]]])
    branch = 2 * stream
    out = normalized_residual(stream, branch, torch.ones(1), eps=0.0)
    assert stream.mean().item() == pytest.approx(0.5)
    assert out.flatten().tolist() == [1.0, -1.0]
    assert out.mean().item() == 0.0


def test_normalized_residual_renormalisation_preserves_a_diffuse_law():
    """Joint symmetry and bounded radial distortion preserve full-rank diffuseness."""
    from tensor_engine.capture import renormalized

    for width in (8, 32, 128):
        # The signed coordinate basis is full-rank, invariant under x -> -x, and has constant sample energy.
        basis = width ** 0.5 * torch.eye(width, dtype=torch.double)
        samples = torch.cat((basis, -basis))
        mean = samples.mean(dim=0)
        covariance = samples.T @ samples / samples.shape[0]
        mean_share = mean.square().sum() / samples.square().sum(dim=1).mean()
        operator_share = torch.linalg.eigvalsh(covariance).max() / covariance.trace()
        sample_energy = samples.square().sum(dim=1)
        assert torch.equal(samples[:width], -samples[width:])
        assert mean_share.item() == 0.0
        assert torch.linalg.matrix_rank(covariance).item() == width
        assert operator_share.item() == pytest.approx(1 / width)
        assert sample_energy.min().item() / sample_energy.mean().item() == pytest.approx(1.0)

        normalized = samples / samples.square().mean(dim=1, keepdim=True).sqrt()
        normalized_mean_share = normalized.mean(dim=0).square().sum() / normalized.square().sum(dim=1).mean()
        normalized_covariance = normalized.T @ normalized / normalized.shape[0]
        normalized_operator_share = torch.linalg.eigvalsh(normalized_covariance).max() / normalized_covariance.trace()
        assert normalized_mean_share.item() == 0.0
        assert torch.linalg.matrix_rank(normalized_covariance).item() == width
        assert normalized_operator_share.item() == pytest.approx(1 / width)
    assert renormalized(Law.DIFFUSE) is Law.DIFFUSE


def test_marginal_sign_symmetry_does_not_preserve_diffuse_capture():
    """A full-rank marginally symmetric diffuse family gains a leading mean after RMS rescaling."""
    for width in (8, 32, 128):
        left = torch.tensor([1.0, -1.0, 2.0, -2.0])[:, None].repeat(1, width // 2) / width
        right = torch.tensor([1.0, 2.0, -1.0, -2.0])[:, None].repeat(1, width // 2) / width
        asymmetric = torch.cat((left, right), dim=1).repeat_interleave(width // 2, dim=0).double()
        basis = torch.eye(width, dtype=torch.double)
        samples = torch.cat((asymmetric, basis, -basis))
        for coordinate in samples.T:
            assert torch.equal(coordinate.sort().values, (-coordinate).sort().values)
        covariance = samples.T @ samples / samples.shape[0]
        operator_share = torch.linalg.eigvalsh(covariance).max() / covariance.trace()
        assert samples.mean(dim=0).square().sum().item() == 0.0
        assert torch.linalg.matrix_rank(covariance).item() == width
        assert width * operator_share.item() < 3.0

        normalized = samples / samples.square().mean(dim=1, keepdim=True).sqrt()
        mean_share = normalized.mean(dim=0).square().sum() / normalized.square().sum(dim=1).mean()
        assert mean_share.item() == pytest.approx(1 / 160)


@pytest.fixture(scope="module")
def rank_one_export():
    d = derive_for(_block("silu", True, rope=False), RANK_ONE)
    rules = parameterize(d, RANK_ONE)
    data = json.loads(json.dumps(export_rules(d, rules, optimizer=RANK_ONE, base_sizes={"width": 32})))
    return d, rules, data


def test_certificates_reach_the_rules_and_the_export(rank_one_export):
    """Muon capture certificates round-trip through rule export."""
    d, rules, data = rank_one_export
    assert {name for name, rule in rules.items() if rule.capture is not None} == set(d.capture)
    assert rules["W_down"].capture.population.correction == Mono.of(width=1) / 2
    loaded = load_rules(data)
    assert loaded.rules == rules


def test_a_malformed_certificate_is_rejected(rank_one_export):
    _, _, data = rank_one_export
    capture = data["parameters"]["W_q"]["capture"]

    malformed = deepcopy(data)
    malformed["parameters"]["W_q"]["capture"]["own"] = None
    with pytest.raises(ValueError, match="W_q.capture.own"):
        load_rules(malformed)

    malformed = deepcopy(data)
    malformed["parameters"]["W_q"]["capture"]["first_update"] = True
    with pytest.raises(ValueError, match="first_update must be a non-boolean int"):
        load_rules(malformed)

    for first_update in (0, -1):
        malformed = deepcopy(data)
        malformed["parameters"]["W_q"]["capture"]["first_update"] = first_update
        with pytest.raises(ValueError, match="first_update must be positive"):
            load_rules(malformed)

    malformed = deepcopy(data)
    malformed["parameters"]["W_q"]["capture"]["own"]["reason"] = 3
    with pytest.raises(ValueError, match="own: reason must be a string"):
        load_rules(malformed)

    malformed = deepcopy(data)
    own = malformed["parameters"]["W_q"]["capture"]["own"]
    own["correction"] = deepcopy(capture["population"]["correction"])
    with pytest.raises(ValueError, match="conditional obligation forbids a correction"):
        load_rules(malformed)

    malformed = deepcopy(data)
    population = malformed["parameters"]["W_q"]["capture"]["population"]
    population["correction"] = {"kind": "max", "terms": [population["correction"]]}
    with pytest.raises(ValueError, match=r"population\.correction: expected monomial"):
        load_rules(malformed)


def test_a_grafts_persistence_is_its_directions():
    """A graft's executed rows are its direction's (a positive multiple each step), so its persistence obligation is
    the direction's filter's, through a wrapper too. A graft onto Adam's direction has no certified capture (the norm's
    shape is not executed): no certificate."""
    from tensor_engine.update_norms import UnitRMS
    graph = _block("gelu", False, rope=False)
    muon = {name: c.persistence for name, c in derive_for(graph, Chain(Orthogonal(), "muon")).capture.items()}
    for opt in (Chain(UnitRMS(Grafted(Elementwise(memory_class="fixed"), Orthogonal())), "graft_rms"),
                Chain(Grafted(Elementwise(memory_class="fixed"), Orthogonal()), "graft")):
        assert {name: c.persistence for name, c in derive_for(graph, opt).capture.items()} == muon, opt.name
    assert derive_for(graph, Chain(Grafted(Orthogonal(), Elementwise()), "adam_direction")).capture == {}
    executed = derive_for(graph, Chain(UnitRMS(Orthogonal()), "muon_rms")).capture
    assert {c.persistence.outcome for c in executed.values()} == {Outcome.DERIVED}
