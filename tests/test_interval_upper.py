"""The upper reading of onset's recurrence on P448's counterexamples (`docs/research/p448_trained_alignment/README.md`
section 3): the engine's reading against the truth, measured by executing the shipped model (`GraphModel`,
`EngineOptimizer`) at widths 2^6 to 2^12 over seeds, each slope's band from its seeds' spread (`slope_null.Mean`).

Model B: x = M u_t (a fresh Gaussian input each step), then RMSNorm, then a frozen readout, under SGD at a hand
parameterization (init n^-3/2, lr n^-3/2): the true gradient of M stays Theta(1); the aligned reading over-reads x and
reads n^-1/2 from step 2. Model C: B with a trained gain behind the norm: the true step-2 gradient is n^1/2, above both
brackets. Model D: a fixed input, a norm and a penalty on x whose step cancels x's init part at one lr multiplier:
there the norm's gradient is n^1/2 above every reading. D1: a depth read of a stack holding one source: its query's
gradient is exactly zero at every step.
"""
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for, parameterize
from tensor_engine import onset as onset_module
from tensor_engine.assumptions import NORMALISER_ATTAINED, NORMALISER_INPUT
from tensor_engine.geometry import PRESETS
from tensor_engine.objectives import CROSS_ENTROPY, Objective
from tensor_engine.onset import _step_order, normaliser_params, onset, orders, peak_gradients, zero_params
from tensor_engine.rules import ParamScales
from tensor_engine.solve import InvalidState, evaluate
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape, _measuring_param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import _mean, _objective, mean_loss
from tests.slope_null import Mean

GAUGE = PRESETS["mup"].gauge
WIDTHS = [2 ** k for k in range(6, 13)]
SEEDS = 10
PENALTY = Objective("mse", "sum", "mean", "mean")      # |x|^2: its gradient 2x per entry


def n(exponent) -> Mono:
    return Mono.of(width=Fraction(exponent))


def width(m: Mono) -> Fraction:
    return m.get("width")


def _hand(g: Graph, scales: dict):
    """``g`` evaluated at hand ``scales`` (the other parameters at SGD's derivation's), run under its contract."""
    d = derive_for(g, SGD)
    e = evaluate(g, {**d.scales, **scales}, d.assumptions, d.evaluated_factors)
    e.contract = d.contract
    return e


def model_c(gain: bool):
    """Model B (``gain`` false) or C: u -> M -> RMSNorm -> [V] -> frozen readout w (init n^-1)."""
    g = Graph()
    d, o = g.dim("d", width=1), g.dim("o")
    y = g.norm(g.linear(g.input("u", d, "dense"), d, "M"), "norm", gain=False, eps=0.0)
    g.loss(g.linear(g.linear(y, d, "V") if gain else y, o, "w"), CROSS_ENTROPY)
    g.freeze("w")
    scales = {"M": ParamScales(n("-3/2"), n("-3/2"), n("-3/2")), "w": ParamScales(n(-1), None, None)}
    if gain:
        scales["V"] = ParamScales(n("-1/2"), n("-1/2"), n("-1/2"))
    return _hand(g, scales)


def model_d():
    """A fixed +-1 input h -> W -> RMSNorm -> frozen readout over a width-sized class dim (fresh targets), and the
    penalty |x|^2 on x: SGD's first step scales x's init part by 1 - kappa lr (kappa = 128 at the base build)."""
    g = Graph()
    d, c = g.dim("d", width=1), g.dim("c", width=1)
    x = g.linear(g.input("h", d, "dense"), d, "W")
    g.loss(g.linear(g.norm(x, "norm", gain=False, eps=0.0), c, "R"), CROSS_ENTROPY)
    g.loss(x, PENALTY)
    g.freeze("R")
    return derive_for(g, SGD)


def one_source_read(zero_init: bool = True):
    """tokens -> embed -> a depth stack holding the embedding alone -> its depth read -> head."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    stack = g.depth_stack(g.linear(g.input("tokens", vocab), d, "embed"), "stack")
    g.loss(g.linear(g.depth_read(stack, "read", zero_init=zero_init), vocab, "head"), CROSS_ENTROPY)
    return g


def _slopes(values: np.ndarray) -> list[Mean]:
    """Per step, the mean over seeds of the log-log width slope of ``values`` (seed, width, step)."""
    logs = np.log2(WIDTHS)
    return [Mean.of([np.polyfit(logs, np.log2(values[s, :, k]), 1)[0] for s in range(values.shape[0])])
            for k in range(values.shape[2])]


def _gradients_of_m(e, steps: int, base_std: float, gain_lr: float = 1.0) -> np.ndarray:
    """RMS gradient of M at each step of SGD on fresh Gaussian inputs, by seed, width and step."""
    rules = parameterize(e, SGD, GAUGE)
    out = np.zeros((SEEDS, len(WIDTHS), steps))
    for i, w in enumerate(WIDTHS):
        for seed in range(SEEDS):
            torch.manual_seed(1000 * seed + i)
            model = GraphModel(e.graph, e, rules, Shape({"d": 64, "o": 2}, AxisRatios({"width": w / 64}), {}),
                               base_std={"w": base_std})
            groups = _measuring_param_groups(model, 1.0, None, optimizer=SGD, base_betas=(0.9, 0.99))
            for group in groups:
                if "V__0" in model.params and any(p is model.params["V__0"] for p in group["params"]):
                    group["lr"] *= gain_lr
            opt = EngineOptimizer(groups)
            targets = torch.zeros((1, 1), dtype=torch.long)
            for k in range(steps):
                logits, _ = model(None, inputs={"u": torch.randn(1, 1, w, dtype=torch.float64)})
                opt.zero_grad()
                mean_loss(e.graph, logits, targets, 1, model.shape.ratios).backward()
                out[seed, i, k] = model.params["M__0"].grad.pow(2).mean().sqrt().item()
                opt.step()
    return out


@pytest.fixture(autouse=True)
def _float64():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def test_model_b_the_upper_reading_bounds_the_executed_gradient():
    e = model_c(gain=False)
    run = orders(e, SGD)
    measured = _slopes(_gradients_of_m(e, 3, 0.01))
    for k, slope in enumerate(measured, 1):
        assert slope.narrow().within(0)                                  # the truth: Theta(1) at every step
        assert slope.value <= width(run.at("grad", "M", k)) + slope.band, (k, slope, run.at("grad", "M", k))


def test_model_c_the_sgd_peak_bounds_the_executed_step_two_gradient():
    e = model_c(gain=True)
    (first, second) = _slopes(_gradients_of_m(e, 2, 0.01, gain_lr=8.0))   # Model C's eta_V n^1/2 at unit eta_V
    assert first.narrow().within(0) and second.value > 0.4             # the truth: n^0, then n^1/2
    assert second.value <= width(peak_gradients(e, SGD)["M"]) + second.band


def test_an_interval_read_with_no_finite_state_reads_the_upper_order_and_states_it(monkeypatch):
    """Where the corners reach no finite state (Kimi K3's depth stack: its keys' norm through each source's init
    order), the recurrence reads each falling input at its upper order and states `NORMALISER_ATTAINED` (Cor 3b (N3))
    on the parameters upstream, rather than refusing; planted here by refusing every state read with a lower bound."""
    real = onset_module.state

    def refusing(*args, low=None, **kwargs):
        if low:
            raise InvalidState("planted: no finite interval state")
        return real(*args, low=low, **kwargs)
    monkeypatch.setattr(onset_module, "state", refusing)
    e = model_c(gain=True)
    run = orders(e, SGD)
    assert set(run.normaliser_inputs.values()) == {NORMALISER_ATTAINED}
    assert NORMALISER_ATTAINED in normaliser_params(e, SGD)["M"]


def _cancelled_norm_input(dead_relu: bool) -> Graph:
    """x = h - h + n^-1/2 Z u (``dead_relu``: relu(-relu(W u)), zero too) into a norm, W frozen: x's init order is
    below what `init_forward` reads, so a change of Z strictly below that order does not certify its read (break-it)."""
    g = Graph()
    d, o = g.dim("d", width=1), g.dim("o")
    u = g.input("u", d, "dense")
    h = g.linear(u, d, "W")
    if dead_relu:
        zero = g.act(g.scale(g.act(h, "relu", name="r1"), base_factor=-1.0, name="neg"), "relu", name="r2")
    else:
        zero = g.add(h, g.scale(h, base_factor=-1.0, name="neg"))
    x = g.add(zero, g.scale(g.linear(u, d, "Z"), Mono.of(width=Fraction(-1, 2)), name="zs"))
    g.loss(g.linear(g.norm(x, "norm", gain=False), o, "R"), CROSS_ENTROPY)
    g.freeze("W")
    return g


@pytest.mark.parametrize("dead_relu", [False, True])
def test_a_change_below_an_unattained_init_order_states_the_premise(dead_relu):
    """The break-it pass measured Z's gradient n^-1/2 (slopes -0.475 +- 0.035, -0.416 +- 0.095) where it is read n^-1:
    the read rests on x's init order, attained nowhere here, so `NORMALISER_INPUT` is stated on Z."""
    assert NORMALISER_INPUT in derive_for(_cancelled_norm_input(dead_relu), SGD).param_stated["Z"]


def test_a_momentum_step_reads_the_largest_gradient_so_far():
    """Momentum carries earlier gradients: a gradient-linear step after a larger gradient is read at that one."""
    r = model_c(gain=True).params["M"]

    def step(g, history):
        return _step_order(SGD, r.param, r.geometry, r.mu, g, n(0), None, history)
    assert step(n(-1), n(0)) == step(n(0), None) == r.mu
    assert step(n(-1), None) == r.mu + n(-1) and step(n(-1), n(-2)) == r.mu + n(-1)


def _model_d_steps(d, lr: float, w: int, seed: int) -> tuple[float, float]:
    """(rms x after step 1, rms of the norm path's gradient at x at step 2) of SGD at base lr ``lr``."""
    g, rules = d.graph, parameterize(d, SGD, GAUGE)
    torch.manual_seed(seed)
    model = GraphModel(g, d, rules, Shape({"d": 64, "c": 64}, AxisRatios({"width": w / 64}), {}))
    opt = EngineOptimizer(_measuring_param_groups(model, lr, None, optimizer=SGD, base_betas=(0.9, 0.99)))
    h = (torch.randint(0, 2, (1, 1, w)) * 2 - 1).double()
    for _ in range(2):
        logits, rec = model(None, inputs={"h": h}, record=True, retain_grad=True)
        x = rec["W"][0]
        targets = {g.loss_inputs[0]: torch.randint(0, w, (1, 1)), g.loss_inputs[1]: torch.zeros_like(x)}

        def loss(ys):
            return _mean(g, ys, 1, lambda t, y: _objective(g, t, y, targets[t], 1), model.shape.ratios)
        (main,) = torch.autograd.grad(loss([logits[0], x.detach()]), x, retain_graph=True)
        opt.zero_grad()
        loss(logits).backward()
        opt.step()
    return x.pow(2).mean().sqrt().item(), main.pow(2).mean().sqrt().item()


def test_model_d_a_critical_lr_cancels_the_norm_input_where_every_reading_is_generic():
    """At the critical base lr 1/128 the penalty's step cancels x's init part: x falls to n^-1/2 and the norm's step-2
    gradient rises to n^0, above the n^-1/2 every coherence reading gives (x read at its init order n^0); at half it
    the generic orders hold. No order reading sees an isolated multiplier: the premise the upper reading rests on there
    is stated (`test_model_d_the_upper_reading_states_the_normaliser_input_premise`)."""
    d = model_d()
    run = orders(d, SGD)
    assert run.at("delta", "W", 1) == run.lower.at("delta", "W", 1) == n(0)       # x: n^0 in both brackets
    for lr, x_order, grad_order in ((1 / 128, Fraction(-1, 2), 0), (1 / 256, 0, Fraction(-1, 2))):
        values = np.array([[_model_d_steps(d, lr, w, seed) for w in WIDTHS] for seed in range(SEEDS)])
        x, grad = _slopes(values)
        assert x.narrow().within(x_order) and grad.narrow().within(grad_order), (lr, x, grad)


def test_model_d_the_upper_reading_states_the_normaliser_input_premise():
    assert NORMALISER_INPUT.name in {s.name for s in model_d().param_stated["W"]}


def test_d1_a_one_source_depth_reads_query_never_moves():
    """A softmax over one source weighs it 1 whatever the query: the structural-zero pass reads the query's gradient
    exactly zero (`DepthRead.flat_at`), so the loss does not use it, and the output does not depend on it: zero or
    random at init, the derivation holds it at its init, never stepped."""
    g = one_source_read()
    on = onset(g, zero_params(g), strict=False)
    assert on.update["read"] is None and "read" in on.unused
    for zero_init in (True, False):
        d = derive_for(one_source_read(zero_init=zero_init), SGD)
        assert d.params["read"].mu is None and not d.graph.params["read"].trainable and "read" in d.unstepped


@pytest.mark.parametrize("zero_init", [True, False])
@pytest.mark.parametrize("optimizer", [SGD, ADAM])
def test_d1_the_executed_query_gradient_is_exactly_zero(optimizer, zero_init):
    g = one_source_read(zero_init=zero_init)
    d = derive_for(g, optimizer)
    rules = parameterize(d, optimizer, GAUGE)
    for w in (16, 256):
        torch.manual_seed(0)
        model = GraphModel(g, d, rules, Shape({"vocab": 32, "d": 16}, AxisRatios({"width": w / 16}), {}))
        opt = EngineOptimizer(_measuring_param_groups(model, 0.05, 1e-8, optimizer=optimizer, base_betas=(0.9, 0.99)))
        query = model.params["read__0"].requires_grad_(True)
        for _ in range(3):
            tokens, targets = torch.randint(0, 32, (2, 4)), torch.randint(0, 32, (2, 4))
            logits, _ = model(tokens)
            opt.zero_grad()
            mean_loss(g, logits, targets, 2, model.shape.ratios).backward()
            assert query.grad.abs().max().item() == 0
            query.grad = None
            opt.step()
