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
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, SGD, SHAMPOO2, Graph, Mono, derive_for, parameterize
from tensor_engine import onset as onset_module
from tensor_engine import solve as solve_module
from tensor_engine.assumptions import (BOX_CORNER_PEAK, EPS_DAMPED_ONSET, FIXED_ID_LAW, INIT_KINK_DENSITY,
                                      NORMALISER_ATTAINED, NORMALISER_INIT_ATTAINED, NORMALISER_INIT_ROWS,
                                      NORMALISER_NO_CANCELLATION, ROW_MEMORY, SYMMETRIC_ACT_INPUT, UNIT_LOSS_GRADIENT,
                                      UPDATE_INPUT_ALIGNMENT, Assumptions, GradientScale)
from tensor_engine.calculus import Kronecker, check_betas
from tensor_engine.geometry import PRESETS
from tensor_engine.model_zoo.models import deep_transformer, transformer
from tensor_engine.objectives import CROSS_ENTROPY, MSE, Objective
from tensor_engine.onset import interval_params, onset, orders, peak_gradients, zero_params
from tensor_engine.provenance import NONCANCELLING
from tensor_engine.rules import ParamScales
from tensor_engine.solve import BoxDiverges, InvalidState, _boxed, _refused, evaluate, state
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape, _measuring_param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import _mean, _objective, mean_loss
from tests.slope_null import Mean
from tests.step_order import step_order
from tests.test_centred_norm_backward import fixed_norm_graph
from tests.tp_models import SHAMPOO2_EVERY_STEP, attention_graph

GAUGE = PRESETS["mup"].gauge
WIDTHS = [2 ** k for k in range(6, 13)]
SEEDS = 10
PENALTY = Objective("mse", "sum", "mean", "mean")      # |x|^2: its gradient 2x per entry


def n(exponent) -> Mono:
    return Mono.of(width=Fraction(exponent))


def width(m: Mono) -> Fraction:
    return m.get("width")


def _hand(g: Graph, scales: dict, optimizer=SGD):
    """``g`` evaluated at hand ``scales`` (the other parameters at ``optimizer``'s derivation's), run under its
    contract."""
    d = derive_for(g, optimizer)
    e = evaluate(g, {**d.scales, **scales}, d.assumptions, d.evaluated_factors)
    e.contract = d.contract
    return e


def model_c(gain: bool, optimizer=SGD):
    """Model B (``gain`` false) or C: u -> M -> RMSNorm -> [V] -> frozen readout w (init n^-1)."""
    g = Graph()
    d, o = g.dim("d", width=1), g.dim("o")
    y = g.norm(g.linear(g.input("u", d, "dense"), d, "M"), "norm", gain=False, eps=0.0)
    g.loss(g.linear(g.linear(y, d, "V") if gain else y, o, "w"), CROSS_ENTROPY)
    g.freeze("w")
    scales = {"M": ParamScales(n("-3/2"), n("-3/2"), n("-3/2")), "w": ParamScales(n(-1), None, None)}
    if gain:
        scales["V"] = ParamScales(n("-1/2"), n("-1/2"), n("-1/2"))
    return _hand(g, scales, optimizer)


def model_c_ids():
    """Model C read through a one-hot id u over a fixed vocab (init n^-1 behind M, lr n^-1/2): M's rows recur."""
    g = Graph()
    d, o = g.dim("d", width=1), g.dim("o")
    y = g.norm(g.linear(g.input("u", g.dim("vocab")), d, "M"), "norm", gain=False, eps=0.0)
    g.loss(g.linear(g.linear(y, d, "V"), o, "w"), CROSS_ENTROPY)
    g.freeze("w")
    return _hand(g, {"M": ParamScales(n(-1), n("-1/2"), n("-1/2")), "w": ParamScales(n(-1), None, None),
                     "V": ParamScales(n("-1/2"), n("-1/2"), n("-1/2"))})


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


def test_model_c_the_sgd_peak_bounds_the_executed_step_two_gradient(monkeypatch):
    """The interval read's peak bounds the measured step-2 slope; the old reading (each input at its upper order alone:
    no lower bound) does not."""
    e = model_c(gain=True)
    (first, second) = _slopes(_gradients_of_m(e, 2, 0.01, gain_lr=8.0))   # Model C's eta_V n^1/2 at unit eta_V
    assert first.narrow().within(0) and second.narrow().within(Fraction(1, 2))     # the truth: n^0, then n^1/2
    assert second.value <= width(peak_gradients(e, SGD)["M"]) + second.band
    monkeypatch.setattr(onset_module, "init_forward", lambda d: {})
    assert second.value > width(peak_gradients(model_c(gain=True), SGD)["M"]) + second.band


def _peaks(e, monkeypatch, **patches) -> dict:
    """`peak_gradients` of ``e`` with ``onset``'s ``patches`` in place."""
    with monkeypatch.context() as m:
        for name, value in patches.items():
            m.setattr(onset_module, name, value)
        e.orders_memo.clear()
        return peak_gradients(e, SGD)


def test_an_id_inputs_box_corner_rises_to_its_attained_change(monkeypatch):
    """M's rows recur (`onset.rows_recur`), so step 1's attained change of M, above its init order, raises its box's
    lower corner: M's peak is the box-free reading, below the init corner's; the read states the gate's premises."""
    e = model_c_ids()
    gated = _peaks(e, monkeypatch)
    assert gated == _peaks(e, monkeypatch, init_forward=lambda d: {})
    assert not _peaks(e, monkeypatch, rows_recur=lambda g, t: False)["M"].le(gated["M"])
    e.orders_memo.clear()
    assert {UPDATE_INPUT_ALIGNMENT, FIXED_ID_LAW, ROW_MEMORY, NORMALISER_NO_CANCELLATION} <= set(
        orders(e, SGD).interval_inputs["M"])


def test_an_ungated_raise_hides_model_cs_step_two_gradient(monkeypatch):
    """Model C's fresh dense u fails the gate; raising its box's corner anyway reads M's peak box-free, which the
    executed step-2 gradient exceeds (`test_model_c_the_sgd_peak_bounds_the_executed_step_two_gradient`)."""
    e = model_c(gain=True)
    gated = _peaks(e, monkeypatch)
    ungated = _peaks(e, monkeypatch, rows_recur=lambda g, t: True)
    assert ungated == _peaks(e, monkeypatch, init_forward=lambda d: {}) and not gated["M"].le(ungated["M"])


@pytest.mark.parametrize("optimizer", [ADAM, SGD])
def test_the_box_peak_reaches_coefficients_only_outside_the_staircase_class(optimizer):
    """Model C's norm input is boxed in both runs, and the run states the box's premises for its upper readers (range
    rows: the step-2 gradient of M is n^1/2, above the box-free reading, break-it 2026-12-12). Under Adam (degree 0:
    the staircase class, `onset._staircase`) no coefficient reads the box's largest value, so `BOX_CORNER_PEAK` reaches
    no parameter; its lower edge's premises size eps and do. Under SGD (degree 1, its peak is the box's max) all do."""
    e = model_c(gain=True, optimizer=optimizer)
    if optimizer is ADAM:
        e = solve_module.eps_sized_for(e, ADAM)
    run = orders(e, optimizer)
    edge = {NORMALISER_INIT_ATTAINED.name, NORMALISER_NO_CANCELLATION.name}
    assert edge | {BOX_CORNER_PEAK.name} <= {s.name for s in run.stated}
    assert run.at("grad", "M", 2) == n("1/2")
    found = {p: {s.name for s in stated} for p, stated in interval_params(e, optimizer).items()}
    expected = edge if optimizer is ADAM else edge | {BOX_CORNER_PEAK.name}
    assert found == {"M": expected, "V": expected}
    if optimizer is ADAM:       # planted: eps below every unboxed reading, so sized at a boxed one, keeps the peak
        e.params["M"].eps_gradient = n(-5)
        assert BOX_CORNER_PEAK.name in {s.name for s in interval_params(e, ADAM)["M"]}


def test_a_box_a_stream_diverges_through_is_dropped_alone_and_states_why(monkeypatch):
    """A state whose stream diverges through some boxes (`solve.BoxDiverges`, Kimi K3's depth stack) drops those boxes
    alone: their inputs are read at their upper order under `NORMALISER_ATTAINED` naming the refusal, every other box
    kept. Planted on Model C's norm input M."""
    real, lows = onset_module.state, []

    def diverging(*args, low=None, **kwargs):
        if low is not None:         # the aligned recurrence's states
            lows.append(dict(low))
        if low and "M" in low:
            raise BoxDiverges("planted: the stream diverges through M's box", frozenset({"M"}))
        return real(*args, low=low, **kwargs)
    monkeypatch.setattr(onset_module, "state", diverging)
    run = orders(model_c(gain=True), SGD)
    (stated,) = run.interval_inputs["M"]
    assert stated.name == NORMALISER_ATTAINED.name and "planted" in stated.statement
    assert lows[-1] and "M" not in lows[-1]


def test_a_refusal_drops_boxes_only_where_every_issue_rests_on_them():
    """`solve._refused`: a stream solve with no finite state names the boxes in its streams, else (K3's depth stack:
    boxes on its blocks' inner ops) those off every stream; a requirement or probe failed at a box names that box; any
    other issue, or one naming no box, is a plain refusal."""
    def refused(issues, unsolved, box_issues=None):
        boxed = {None: {"a"}, "s": {"b"}, "t": {"c"}}
        ctx = SimpleNamespace(boxed=boxed, unsolved=unsolved, box_issues=box_issues or {})
        return _refused(ctx, issues)
    assert refused(["i"], {"i": {"s"}}).tensors == {"b"}
    assert refused(["i"], {"i": {"u"}}).tensors == {"a"}
    assert refused(["i", "c"], {"i": {"s"}}, {"c": frozenset({"x"})}).tensors == {"b", "x"}
    for issues, unsolved, box_issues in ((["i", "r"], {"i": {"s"}}, None), (["c"], {}, {"c": frozenset()})):
        assert type(refused(issues, unsolved, box_issues)) is InvalidState


@pytest.mark.parametrize("peaks", [False, True])
def test_a_rule_peaking_inside_its_box_is_an_issue_on_that_box(peaks):
    """`solve._boxed`'s centre probe: a rule whose reading at the box's centre exceeds its corners' (planted) is an
    issue resting on that box; a monotone one (the clean case) none. A probe, not a proof of max-plus form."""
    x, low = Mono.of(n=1), Mono.of(n=0)
    centre = (x + low) / 2

    def run(xs):
        return [Mono.of(n=2) if peaks and xs[0] == centre else xs[0]]
    ctx = SimpleNamespace(boxed={}, box_issues={}, issues=[])
    ctx.issue = ctx.issues.append
    _boxed(ctx, SimpleNamespace(output=SimpleNamespace(name="y"), kind="planted"), ["x"], None, {0: low}, [x], run, [x])
    assert list(ctx.box_issues.values()) == ([frozenset({"x"})] if peaks else []) and len(ctx.issues) == peaks


def test_a_refusal_that_is_no_box_divergence_refuses(monkeypatch):
    real = onset_module.state

    def refusing(*args, low=None, **kwargs):
        if low:
            raise InvalidState("planted: refused")
        return real(*args, low=low, **kwargs)
    monkeypatch.setattr(onset_module, "state", refusing)
    with pytest.raises(InvalidState, match="planted"):
        orders(model_c(gain=True), SGD)


@pytest.mark.parametrize("frozen", [False, True])
def test_no_premise_where_no_rule_falls_in_a_changed_input(frozen):
    """No normaliser (``frozen`` false: u -> M -> readout), or a norm whose input never changes (a frozen W before it):
    the interval read states nothing."""
    g = Graph()
    d, o = g.dim("d", width=1), g.dim("o")
    x = g.linear(g.input("u", d, "dense"), d, "W")
    if frozen:
        x = g.linear(g.norm(x, "norm", gain=False), d, "V")
        g.freeze("W")
    g.loss(g.linear(x, o, "R"), CROSS_ENTROPY)
    d = derive_for(g, SGD)
    assert not any(orders(d, SGD).interval_inputs.values()) and interval_params(d, SGD) == {}


def test_a_norms_step_change_is_read_through_its_inputs_box():
    """The forward change rules read the box too: Model C's norm, M stepped by n^-5/2, changes by n^-1/2 with x at its
    upper order n^-1, by n^0 with x's lower bound n^-3 (R5: u_dN <= min(0, u_dx - l_x)); the fall is recorded."""
    e = model_c(gain=True)
    scales = {**e.scales, "M": ParamScales(n("-3/2"), n("-5/2"), n("-5/2"))}
    for low, change, bounded in (({}, n("-1/2"), False), ({"M": n(-3)}, n(0), True)):
        fell = {}
        assert state(e, scales, e.assumptions, layers=False, low=low, fell=fell)[0]["norm"] == change
        assert fell == {"M": {bounded}}


def test_a_blocks_own_norm_input_at_its_earliest_layer_is_read_at_its_upper_order_and_states_it():
    """Model C as a residual stream's branch: the earliest layer re-reads the block's own tensors, which have no lower
    bound there, so M's read rests on `NORMALISER_ATTAINED` (Cor 3b (N3)) beside the representative's box premise."""
    g = Graph()
    d, o = g.dim("d", width=1), g.dim("o")
    x = g.stream(g.linear(g.input("u", d, "dense"), d, "E"), "stream", depth=Mono.of(depth=1))
    branch = g.linear(g.norm(g.linear(x, d, "M"), "norm", gain=False, eps=0.0), d, "V")
    g.loss(g.linear(g.residual(x, branch, "res"), o, "w"), CROSS_ENTROPY)
    run = orders(derive_for(g, SGD), SGD)
    assert {NORMALISER_ATTAINED, NORMALISER_NO_CANCELLATION, BOX_CORNER_PEAK} <= set(run.interval_inputs["M"])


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


@pytest.mark.parametrize("optimizer", [SGD, ADAM])
@pytest.mark.parametrize("dead_relu, row_premise", [(False, NONCANCELLING), (True, SYMMETRIC_ACT_INPUT)])
def test_a_change_below_an_unattained_init_order_states_the_premise(dead_relu, row_premise, optimizer):
    """The break-it pass measured Z's gradient n^-1/2 (slopes -0.475 +- 0.035, -0.416 +- 0.095) where it is read n^-1:
    the read rests on x's init order, which the init attainment rows show attained only on a premise this graph
    breaks (h - h cancels; relu(-relu(h)) has no symmetric input). Cor 3b (N1) is read off those rows, so Z states
    `NORMALISER_INIT_ROWS` and the row premise that fails, in the staircase class too (Adam): eps is sized there."""
    d = derive_for(_cancelled_norm_input(dead_relu), optimizer)
    run = orders(d, optimizer)
    in_class = run.bracketed and onset_module._staircase(run) and onset_module._staircase(run.lower)
    assert in_class is (optimizer is ADAM)
    assert NORMALISER_INIT_ROWS in d.param_stated["Z"]
    assert row_premise.name in {s.name for s in d.param_stated["Z"]}      # stated in a variant naming its reads


def test_a_momentum_step_reads_the_largest_gradient_so_far():
    """Momentum carries earlier gradients: a gradient-linear step after a larger gradient is read at that one."""
    r = model_c(gain=True).params["M"]

    def step(g, history):
        return step_order(SGD, r.param, r.geometry, r.mu, g, n(0), None, history)
    assert step(n(-1), n(0)) == step(n(0), None) == r.mu
    assert step(n(-1), None) == r.mu + n(-1) and step(n(-1), n(-2)) == r.mu + n(-1)


def test_a_falling_step_reads_at_its_cap_whatever_its_gradient():
    """A step falling with its gradient (Shampoo2's matrices, degree -1) is largest where its damping meets eps
    (`calculus.FALLING_STEP`): with matched memory (its root refreshed every step) an upper reading of its gradient
    bounds it from below, so it reads at that cap, above the reading at any gradient over eps (P452 T5 referee, B1).
    Reusing a root for 10 steps (Shampoo2's default) it reads the cap times its window's largest gradient over eps's
    size (Thm O10.1 (i))."""
    d = derive_for(transformer(), SHAMPOO2_EVERY_STEP)
    r = next(r for r in d.params.values() if SHAMPOO2_EVERY_STEP.noise_powers(r.param, r.geometry)[0] < 0)
    degree, eps = SHAMPOO2_EVERY_STEP.noise_powers(r.param, r.geometry)[0], n(-1)
    cap = r.mu + n(-1) * degree

    def step(optimizer, g, history=None):
        return step_order(optimizer, r.param, r.geometry, r.mu, g, n(0), eps, history)
    assert step(SHAMPOO2_EVERY_STEP, n(0)) == step(SHAMPOO2_EVERY_STEP, n(-1)) == cap
    assert step(SHAMPOO2_EVERY_STEP, n(0), n(1)) == cap
    assert not step(SHAMPOO2_EVERY_STEP, n(-1)).le(r.mu + n(0) * degree)     # the upper reading alone reads it lower
    assert step(SHAMPOO2, n(-1)) == cap and step(SHAMPOO2, n(0), n(1)) == cap + n(2)
    assert orders(d, SHAMPOO2_EVERY_STEP).converged        # the cap does not over-step the transformer's recurrence


def _executed_falling_steps(transform, gradients, betas, eps):
    """The executed step's size at each of ``gradients`` (1 x 1, so the step is m / (L + eps)), with Thm O10.1's
    bounds there: (ii) C_t K(-1, 2) eps^(-1/2) under matched memory, C_t^2 = sum a_l^2 / b_l over the bias-corrected
    filters (None where b has a zero weight: beta2 = 0), and (i) max |G| / eps, which holds without it."""
    state, out = {}, []
    b1, b2 = betas
    for t, g in enumerate(gradients, 1):
        q = transform.execute(torch.tensor([[g]], dtype=torch.float64), state, t, betas, eps)
        a = [(1 - b1) * b1 ** (t - l) / (1 - b1 ** t) for l in range(1, t + 1)]
        b = [(1 - b2) * b2 ** (t - l) / (1 - b2 ** t) for l in range(1, t + 1)]
        cap = sum(x * x / y for x, y in zip(a, b)) ** 0.5 * 0.5 * eps ** -0.5 if b2 > 0 else None
        out.append((abs(float(q)), cap, max(abs(h) for h in gradients[:t]) / eps))
    return out


@pytest.mark.parametrize("every, betas, gradients, within", [
    (1, (0.9, 0.99), [1e-6] + [1e-3 * 2 ** k for k in range(9)], True),     # matched: under C_t K eps^(d / p)
    (10, (0.9, 0.99), [1e-6] + [1e-3 * 2 ** k for k in range(9)], False),   # a root reused while the gradient grows
    (1, (0.9, 0.0), [1.0] + [1e-6] * 9, False),                             # beta2 = 0: L forgets what m carries
])
def test_an_executed_falling_step_stays_under_its_cap_only_with_matched_memory(every, betas, gradients, within):
    """P452 onset Thm O10.1 on Shampoo2's executed step (d = -1, p = 2): every step is at most max |G| / eps (i), the
    engine's reading without matched memory; with it (`Kronecker.matched_memory`) at most C_t K eps^(-1/2) (ii),
    which a root reused while the gradient grows, or beta2 = 0 < beta1 (refused, `check_betas`) with a falling
    gradient, exceeds."""
    transform, eps = Kronecker(Fraction(1, 2), Fraction(1, 2), every=every), 1e-6
    try:
        check_betas(transform, betas, "W")
        refused = False
    except ValueError:
        refused = True
    assert (transform.matched_memory() and not refused) is within
    steps = _executed_falling_steps(transform, gradients, betas, eps)
    assert all(q <= wide * (1 + 1e-6) for q, _, wide in steps)         # (i), the reading without matched memory
    # (ii), the cap the engine reads under matched memory (at C_t = 1 where beta2 = 0 leaves C_t unbounded)
    caps = [(q, 0.5 * eps ** -0.5 if cap is None else cap) for q, cap, _ in steps]
    assert all(q <= cap * (1 + 1e-6) for q, cap in caps) is within


def test_a_cap_read_above_its_gradient_is_an_upper_reading_downstream():
    """A falling step read at its cap while its gradient sits off eps's size (W_q's step 1: init gradient n^-3/2,
    eps at the training n^-1) is an upper reading (`Core/TimeStep.lean` `stepAttained`): the gradients its change reaches are
    upper readings next step (`Orders.upper`), no attainment step rests on them (`Orders.first`), and their eps
    states `EPS_DAMPED_ONSET`."""
    d = derive_for(attention_graph(scale_heads=False), SHAMPOO2_EVERY_STEP)
    run = orders(d, SHAMPOO2_EVERY_STEP)
    assert "W_q" in run.upper[0]["update"] and "W_o" in run.upper[1]["grad"]
    assert EPS_DAMPED_ONSET in d.param_stated["W_o"]
    steady = {q: {"W": n(0)} for q in ("grad", "update", "tensor_grad", "delta")}
    for marked, first in (((), 1), ((1,), 2), ((2,), None)):     # the steps reading W's update as an upper bound
        held = onset_module.Orders([{"W": n(0)}] * 2, [{"W": n(0)}] * 2, [{}] * 2, [{}] * 2, steady, (), upper=[
            dict.fromkeys(steady, frozenset()) | {"update": frozenset({"W"} if k in marked else ())} for k in (1, 2)])
        assert held.first("update", "W") == first and held.bounded_only("update", "W") == bool(marked)


def test_an_upper_readout_makes_the_gradients_through_it_upper_readings():
    """A readout grown by an upper reading only moves the logits its seed reads and is the weight its backward reads:
    its own gradient (the seed reads the moved logits), the hidden tensors' and the earlier layer's are upper readings
    too (`onset._upper_reads`), as the gradients reading a tensor it moves are (`onset._moved_by`)."""
    g = Graph()
    x = g.input("x", g.dim("in"), encoding="dense")
    h = g.act(g.linear(x, g.dim("hidden", width=1), "W_in"), "relu")
    g.loss(g.linear(h, g.dim("out"), "W_out"), CROSS_ENTROPY)
    upper = onset_module._upper_reads(g, {"W_out"}, ["W_in", "W_out"])
    assert upper["grad"] == {"W_in", "W_out"} and h.name in upper["tensor_grad"]
    assert onset_module._moved_by(g, {"W_out"}) == {"W_in", "W_out"}


def test_the_init_scale_falling_step_reads_one_eps_for_its_memo_and_its_size():
    """A falling step's eps is sized at its training-scale gradient (`solve.training_gradient`) under either gradient
    scale: the executed eps (`Chain.eps`) and the recurrence's (`onset._eps_at`) read that one size, the init reading
    below it states `EPS_DAMPED_ONSET`, and `orders`' memo keys on it (onset referee B's config: W_q's init gradient
    n^-3/2, training n^-1)."""
    for optimizer in (SHAMPOO2, SHAMPOO2_EVERY_STEP):
        sized = {}
        for scale in GradientScale:
            d = derive_for(attention_graph(scale_heads=False), optimizer, Assumptions(gradient_scale=scale))
            r = d.params["W_q"]
            training = orders(d, optimizer).steady["grad"]["W_q"]
            assert r.eps_gradient == training == onset_module._eps_at(d, optimizer, "W_q", r.geometry, training, False)
            assert EPS_DAMPED_ONSET in d.param_stated["W_q"] and not d.unsettled
            sized[scale] = (r.grad, optimizer.eps(r, r.mu - r.mu))
            for damping in (True, False):
                memoised = orders(d, optimizer, damping).update
                d.orders_memo.clear()
                assert orders(d, optimizer, damping).update == memoised
        assert sized[GradientScale.INIT][0] != sized[GradientScale.TRAINING][0]
        assert sized[GradientScale.INIT][1] == sized[GradientScale.TRAINING][1]


@pytest.mark.parametrize("training", [True, False])
def test_a_falling_steps_eps_is_its_training_gradient_without_readings(monkeypatch, training):
    """A falling step's eps needs no reading: refused readings leave it at its training-scale gradient, executed and
    read by the recurrence alike; with no training-scale gradient either it is unsettled, not executed at its init
    gradient (onset referee B's W_q, init gradient n^-3/2, training n^-1); another optimizer's copy is not."""
    monkeypatch.setattr(solve_module, "labelled_eps_readings", lambda *_, **__: None)
    if not training:
        monkeypatch.setattr(solve_module, "training_gradient", lambda *_: None)
    d, steady = (derive_for(attention_graph(scale_heads=False), SHAMPOO2_EVERY_STEP, Assumptions(gradient_scale=scale))
                 for scale in (GradientScale.INIT, GradientScale.TRAINING))
    r, at_training = d.params["W_q"], steady.params["W_q"]
    if training:
        assert r.eps_gradient == n(-1) == at_training.grad != r.grad
        assert r.eps_gradient == onset_module._eps_at(d, SHAMPOO2_EVERY_STEP, "W_q", r.geometry, r.grad, False)
        assert SHAMPOO2_EVERY_STEP.eps(r, r.mu - r.mu) == SHAMPOO2_EVERY_STEP.eps(at_training, r.mu - r.mu)
    else:
        assert r.eps_gradient is None and any("W_q: its falling step's eps" in u for u in d.unsettled)
        # another optimizer's copy drops that reason and, settled, has its steps checked in its own damped recurrence
        held = []
        monkeypatch.setattr(solve_module, "_steps_hold", lambda at, optimizer: held.append((at, optimizer)))
        copy = solve_module.eps_sized_for(d, ADAM)
        assert not copy.unsettled and held == [(copy, ADAM)]


@pytest.mark.parametrize("objective, classes, seeded", [(MSE, 2, True), (CROSS_ENTROPY, 2, False),
                                                       (CROSS_ENTROPY, 1, True)])
def test_a_regressions_seed_is_stated_where_its_derivative_may_vanish(objective, classes, seeded):
    """A fixed-size output's backward seed is read Theta(1): derived under cross-entropy over several classes
    (softmax - e_y), a premise under a regression, whose derivative vanishes at a target equal to the output's zero
    init limit, and under one class, where it is zero; there the gradients over-read and eps sized below them damps
    (P452 Ex Z; T5 referee, B2)."""
    g = Graph()
    d, o = g.dim("d", width=1), g.dim("o", base_size=classes)
    g.loss(g.linear(g.input("u", d, "dense"), o, "W"), objective)
    stated = derive_for(g, ADAM).param_stated["W"]
    assert (UNIT_LOSS_GRADIENT in stated) is seeded and (EPS_DAMPED_ONSET in stated) is seeded


@pytest.mark.parametrize("entries, weak", [(2, True), (3, False)])
def test_eps_states_its_onset_where_the_init_gradient_is_only_an_upper_bound(entries, weak):
    """A fixed two-entry LayerNorm has no tangent, so the gradient upstream of it is only an upper bound by structure
    (`solve.unattained_gradients`); eps sized below it may damp, since the exact scale decides (P452 T5 Thm 1; T5
    referee, B2): `EPS_DAMPED_ONSET` is stated there, not at three entries."""
    d = derive_for(fixed_norm_graph("layer", entries, 1, False, objective=CROSS_ENTROPY), ADAM)
    assert (EPS_DAMPED_ONSET in d.param_stated["embed.weight"]) is weak


def test_eps_readings_not_refined_for_attainment_are_not_certified():
    """An earliest layer's reading and a placed reads' lower bound are not refined for attainment: on an attained
    parameter they alone are read as not certified (`solve.EpsReading.upper`)."""
    g = Graph()
    g.loss(g.linear(g.input("u", g.dim("d", width=1), "dense"), g.dim("o", base_size=2), "W"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    r = d.params["W"]
    d.params["W"] = replace(r, layer_grads=(r.grad, r.grad), unproven=True, proven_grad=r.grad)
    other = solve_module._at_other_scale(d)
    found = solve_module.labelled_eps_readings(d, ADAM, ["W"], other, solve_module._other_scale(d))[0]["W"]
    earliest = [x for x in found if x.earliest]
    assert earliest and all(x.upper for x in earliest)
    (placed,) = [x for x in found if x.upper and not x.earliest]
    assert placed.scale == d.assumptions.gradient_scale.value and placed.step is None


def test_eps_states_its_onset_where_the_gradient_is_an_upper_bound_by_order_alone():
    """The qk-norm gains' attained path is below an unattained one's order (`solve._attained_by_order`), in neither the
    structural nor the seed set: `EPS_DAMPED_ONSET` is stated on them, not on the stream's norm gain."""
    d = derive_for(deep_transformer(), ADAM)
    assert {"q_norm", "k_norm"} <= d.unattained_grads[0] and "ln_attn" not in d.unattained_grads[0]
    assert EPS_DAMPED_ONSET in d.param_stated["q_norm"] and EPS_DAMPED_ONSET not in d.param_stated.get("ln_attn", ())


@pytest.mark.parametrize("product", [True, False])
def test_a_kink_reading_a_product_unit_states_its_density(product):
    """relu of a product of two Gaussian maps (a product unit: log-singular density at 0) is read at step 1 as for a
    bounded density, low by a log; relu of one map is affine in a Gaussian, its density bounded (P452 Prop 5; T5
    referee, B3). The premise reaches the maps' parameters."""
    g = Graph()
    d, o = g.dim("d", width=1), g.dim("o")
    u = g.input("u", d, "dense")
    x = g.linear(u, d, "A")
    g.loss(g.linear(g.act(g.mul(x, g.linear(u, d, "B")) if product else x, "relu"), o, "R"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    assert (INIT_KINK_DENSITY in d.param_stated["A"]) is product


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
    assert NORMALISER_NO_CANCELLATION in model_d().param_stated["W"]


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
