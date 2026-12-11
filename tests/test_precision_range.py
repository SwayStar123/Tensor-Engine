"""Range rule (`precision.range`): stored-tensor exponents under both gauges, the window arithmetic, and conformance
of the entry law's event fractions with real casts to fp16 / bf16 / fp8 and MX blocks."""
import math
from fractions import Fraction
from statistics import NormalDist

import pytest
import torch

from tensor_engine import Exposure, Graph, Mono, compounding, derive, derive_for, parameterize
from tensor_engine.exponents import mono_min
from tensor_engine.onset import orders
from tensor_engine.assumptions import GAUSSIAN_ENTRIES, ROW_MEMORY, ROW_STEP_HITS, DataLaw
from tensor_engine.calculus import ADAM, SGD, SHAMPOO2, Chain, Elementwise, Orthogonal, Sphere
from tensor_engine.errors import DerivationError
from tensor_engine.formats import BF16, E4M3, E5M2, FORMATS, FP16, FP32, MXFP8_E4M3, MXFP8_E5M2
from tensor_engine.model_zoo.models import attention_block, deep_transformer, lookup_mlp, mlp
from tensor_engine.parameterization import MultiplierFree, UnitInit
from tensor_engine.precision.range import (
    EMPTY, INSTANTANEOUS_SQUARE, MEAN_LOSS, READOUT_ENTRIES, ZERO_INIT, Kind, Regime, Stored, Threshold,
    block_fractions, crossings, fixed_scale, fractions, loss_scale, stored_tensors, window)
from tensor_engine.objectives import Objective
from tensor_engine.sde import B, TrainingScale, Undetermined, parameter_moments
from tensor_engine.update_norms import PostSecondMoment
from tensor_engine.validate import ShippedModel, SweepRun, row_memory, row_step_hits

MATCHED_SCALE = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))    # the matched horizon

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16, "e4m3": torch.float8_e4m3fn,
          "e5m2": torch.float8_e5m2}
GRAPHS = {"mlp": mlp(3), "attention": attention_block(), "transformer": deep_transformer()}
N = Mono.of(width=1)
INIT, TRAINED = Regime.INIT, Regime.TRAINED


def by_key(tensors):
    return {t.key: t for t in tensors}


# ----- format boundaries ----------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(FORMATS))
def test_rounding_boundaries_match_torch_casts(name):
    fmt, dtype = FORMATS[name], DTYPES[name]
    finfo = torch.finfo(dtype)
    assert (float(fmt.max), float(fmt.min_normal)) == (finfo.max, finfo.tiny)
    source = torch.float64 if name == "fp32" else torch.float32   # torch rounds float64 to bf16 through float32
    nudge = lambda x, k: torch.nextafter(torch.tensor(float(x), dtype=source),  # noqa: E731
                                         torch.tensor(k * math.inf, dtype=source))
    cast = lambda x: x.to(dtype).to(source).abs().item()  # noqa: E731
    assert cast(nudge(fmt.overflow, -1)) == finfo.max
    assert math.isinf(cast(torch.tensor(float(fmt.overflow), dtype=source))) or (
        name == "e4m3" and cast(torch.tensor(float(fmt.overflow), dtype=source)) == finfo.max)   # E4M3 saturates
    assert cast(nudge(fmt.normal, 1)) == finfo.tiny and cast(nudge(fmt.normal, -1)) < finfo.tiny
    assert cast(torch.tensor(float(fmt.flush), dtype=source)) == 0
    assert cast(nudge(fmt.flush, 1)) == float(fmt.min_subnormal)


# ----- exponents from the derivation, both gauges -----------------------------------------------

@pytest.mark.parametrize("graph", sorted(GRAPHS))
def test_stored_exponents_follow_the_gauge(graph):
    """Checks against independent sources (calculus's eps rule, the other gauge, the zero-init flag); the per-row
    formulas themselves are pinned by hand in `test_mlp_exponents_by_hand`."""
    d = derive(GRAPHS[graph])
    tensors = {gauge.name: by_key(stored_tensors(d, ADAM, gauge)[0])
               for gauge in (MultiplierFree(), UnitInit())}
    for gauge in (MultiplierFree(), UnitInit()):
        rules = parameterize(d, ADAM, gauge)
        stored = tensors[gauge.name]
        for name, r in d.params.items():
            # Adam's eps tracks the stored gradient it is added to (`calculus`) at the smallest reading of its run
            # (`solve.size_eps`): an independent derivation of it, off the stored gradient rows of every regime
            grads = [t.rms for (kind, row, _), t in stored.items() if kind is Kind.GRADIENT and row == name]
            assert rules[name].eps == mono_min(grads), name
            assert isinstance(stored[Kind.WEIGHT, name, INIT].rms, Undetermined) is (r.sigma is None)
    mup, unit = tensors["mup"], tensors["unit"]
    for key, t in mup.items():
        if t.kind in (Kind.ACTIVATION, Kind.BACKWARD, Kind.EFFECTIVE_WEIGHT):     # the gauge moves only stored scale
            assert unit[key].rms == t.rms, key
        if t.kind in (Kind.WEIGHT, Kind.GRADIENT) and not isinstance(t.rms, Undetermined):
            # stored weight x gradient and update / weight are gauge-invariant
            weight, grad = (Kind.WEIGHT, t.name, t.regime), (Kind.GRADIENT, t.name, TRAINED)
            assert mup[weight].rms + mup[grad].rms == unit[weight].rms + unit[grad].rms
            update = (Kind.UPDATE, t.name, TRAINED)
            assert mup[update].rms - mup[weight].rms == unit[update].rms - unit[weight].rms
    # unit scaling makes every nonzero-init stored weight width/depth-free at init; gradients keep width exponents
    assert all(t.rms == Mono() for t in unit.values() if t.kind is Kind.WEIGHT and t.regime is INIT
               and not isinstance(t.rms, Undetermined))
    assert any(t.rms.get("width") != 0 for t in mup.values() if t.kind is Kind.WEIGHT and t.regime is INIT
               and not isinstance(t.rms, Undetermined))
    assert any(t.rms.get("width") < 0 for t in unit.values() if t.kind is Kind.GRADIENT)


def test_mlp_exponents_by_hand():
    d = derive(mlp(2))
    mup = by_key(stored_tensors(d, ADAM)[0])
    unit = by_key(stored_tensors(d, ADAM, UnitInit())[0])
    assert mup[Kind.WEIGHT, "W_h1", INIT].rms == N * "-1/2" and unit[Kind.WEIGHT, "W_h1", INIT].rms == Mono()
    assert mup[Kind.GRADIENT, "W_h1", TRAINED].rms == -N and unit[Kind.GRADIENT, "W_h1", TRAINED].rms == N * "-3/2"
    assert mup[Kind.UPDATE, "W_h1", TRAINED].rms == -N and unit[Kind.UPDATE, "W_h1", TRAINED].rms == N * "-1/2"
    assert unit[Kind.EFFECTIVE_WEIGHT, "W_h1", INIT].rms == N * "-1/2"      # the multiplier n^-1/2 times unit storage
    v = unit[Kind.SECOND_MOMENT, "W_h1", TRAINED]
    assert (v.rms, v.power) == (N * "-3/2", 2)                              # v ~ g^2 entries: (n^-3/2)^2
    # the readout is n^-1/2 at init and Theta(1) once its updates have moved it
    assert mup[Kind.ACTIVATION, "W_out", INIT].rms == N * "-1/2" and mup[Kind.ACTIVATION, "W_out", TRAINED].rms == Mono()
    assert (Kind.ACTIVATION, "h1", TRAINED) not in mup                 # training does not change its scale
    assert mup[Kind.BACKWARD, "h1", TRAINED].rms == -N
    assert (Kind.BACKWARD, "x", TRAINED) not in mup                     # a data input has no computed gradient
    # a zero-init bias: exact zeros at init, its accumulated O(1) updates once trained
    assert mup[Kind.WEIGHT, "b_h1", INIT].rms == ZERO_INIT
    assert mup[Kind.WEIGHT, "b_h1", TRAINED].rms == Mono()


def test_second_moment_only_where_the_transform_keeps_one():
    d = derive(mlp(2))
    tensors, stated = stored_tensors(d, SGD)
    assert {t.kind for t in tensors if t.param == "W_h1"} == {
        Kind.ACTIVATION, Kind.BACKWARD, Kind.EFFECTIVE_WEIGHT, Kind.WEIGHT, Kind.GRADIENT, Kind.UPDATE}
    assert INSTANTANEOUS_SQUARE not in stated
    assert INSTANTANEOUS_SQUARE in stored_tensors(d, ADAM)[1]


def test_a_moment_of_other_than_the_gradient_has_no_gradient_square_row():
    """`Transform.second_moment_statistics`: a post-moment's V averages its inner step's squares (executed: a 10x
    gradient leaves it unchanged where Adam's v grows 100x), Shampoo's Gram statistics sum over a fan; neither row is
    read as g^2."""
    g = torch.randn(16, 16, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    post = PostSecondMoment(Orthogonal())
    for transform, ratio in ((Elementwise(), 100), (post, 1)):
        states = [{}, {}]
        for scale, state in zip((1, 10), states):
            transform.execute(scale * g, state, 1, (0.9, 0.95), 1e-12)
        assert torch.allclose(states[1]["v"], ratio * states[0]["v"])
    for optimizer in (Sphere(Chain(post)), SHAMPOO2):
        d = derive_for(mlp(biases=False), optimizer)
        tensors, stated = stored_tensors(d, optimizer)
        v = by_key(tensors)[Kind.SECOND_MOMENT, "W_h1", TRAINED].rms
        r = d.params["W_h1"]
        reason = optimizer.transform_for(r.param, r.geometry).second_moment_statistics(r.geometry)
        assert isinstance(v, Undetermined) and reason in v.reason
        assert INSTANTANEOUS_SQUARE not in stated


@pytest.mark.parametrize("optimizer", [Sphere(Chain(PostSecondMoment(Orthogonal(orthogonaliser="exact_polar"),
                                                                  block="rows"))),
                                       Sphere(Chain(PostSecondMoment(Orthogonal()))), SHAMPOO2],
                         ids=["polar-row-moment", "post-moment", "gram"])
def test_an_undeclared_moment_law_has_no_format_placement(optimizer):
    """An unknown law of Q(G)^2 or a Gram statistic supplies neither a window nor a calibrated placement."""
    d = derive_for(mlp(biases=False), optimizer)
    rows = [t for t in stored_tensors(d, optimizer)[0] if t.kind is Kind.SECOND_MOMENT]
    assert rows
    for row in rows:
        r = d.params[row.param]
        reason = optimizer.transform_for(r.param, r.geometry).second_moment_statistics(r.geometry)
        assert isinstance(reason, str)
        assert isinstance(row.rms, Undetermined) and reason in row.rms.reason
        assert isinstance(row.law, Undetermined) and reason in row.law.reason
        for fmt in (BF16, FP16):
            assert fixed_scale((row,), fmt, 0.5, 1e-3, 0.05) == {}
            found = crossings((row,), fmt, {row.key: 1.0}, {"width": 64}, 1e-3, 0.05)
            assert found and all(c.size is None and c.why == row.law.reason for c in found)


def _executed_statistics(transform, rows: int, cols: int) -> dict[str, float]:
    """Exact first stored sums on unit entries; beta2=1/2 makes the EMA arithmetic dyadic."""
    g = torch.ones(rows, cols, dtype=torch.float64)
    state = {}
    transform.execute(g, state, 1, (0.5, 0.5), 0.0)
    assert torch.equal(state["r"], torch.full_like(state["r"], cols / 2))
    assert torch.equal(state["c"], torch.full_like(state["c"], rows / 2))
    return {key: 2 * state[key].flatten()[0].item() for key in ("r", "c")}


def test_factored_statistics_are_stored_as_the_sums_the_executor_keeps():
    """Adafactor's executor stores R and C as sums of g^2 over a fan, not as g^2: the stored rows carry each fan's sum,
    whose width ratio is the executed states' (a hidden n x n matrix: both sum n squares; the input matrix's fan-in and
    the readout's fan-out are fixed)."""
    transform = Elementwise(power=2, moment="factored")
    optimizer = Sphere(Chain(transform))
    d = derive_for(mlp(biases=False), optimizer)
    rows = by_key(stored_tensors(d, optimizer)[0])
    widths = (64, 256)
    for name in ("W_in", "W_h1", "W_out"):
        r = d.params[name]
        statistics = {s.label: s.read for s in transform.second_moment_statistics(r.geometry)}
        grad = rows[Kind.GRADIENT, name, TRAINED].rms
        size = {"W_in": lambda n: (n, 8), "W_h1": lambda n: (n, n), "W_out": lambda n: (8, n)}[name]
        executed = [_executed_statistics(transform, *size(n)) for n in widths]
        # the executed (out, in) matrix: R sums each row over the fan-in, C each column over the fan-out
        for label, key in (("row sums", "r"), ("column sums", "c")):
            v = rows[Kind.SECOND_MOMENT, f"{name} {label}", TRAINED]
            assert v.power == 2 and v.rms - grad == statistics[label] * Fraction(1, 2)
            ratio = (widths[1] / widths[0]) ** float(statistics[label].get("width"))
            assert executed[1][key] / executed[0][key] == ratio
        assert (Kind.SECOND_MOMENT, name, TRAINED) not in rows


def test_a_damped_factored_moment_on_a_sparse_lookup_sums_eps_over_its_stored_fan():
    """A lookup's step reads a fixed number of columns, but eps on g^2 (power 2) enters every stored term: R's entry
    sums the read g^2 and the whole vocabulary's eps. Executed on a gradient of the derived scale on 4 read columns,
    with the derived eps. Unit read entries and beta2=1/2 give exact dyadic sums. Removing R's known read term
    isolates its leading stored-fan contribution; C's unread entries isolate the same epsilon contribution."""
    transform = Elementwise(power=2, moment="factored")
    optimizer = Chain(transform)
    d = derive_for(lookup_mlp(vocab_grows=True), optimizer)
    tensors = stored_tensors(d, optimizer)[0]
    grad = by_key(tensors)[Kind.GRADIENT, "embed", TRAINED].rms
    eps = parameterize(d, optimizer)["embed"].eps
    assert eps == 2 * grad and d.params["embed"].geometry.read_fan_in == Mono()     # eps co-scaled; fixed reads
    rows = [t for t in tensors if t.kind is Kind.SECOND_MOMENT and t.param == "embed" and t.regime is TRAINED]
    widths, executed = (256, 1024), []
    for n in widths:
        g = torch.zeros(n, n, dtype=torch.float64)
        magnitude = n ** float(grad.get("width"))
        damping = n ** float(eps.get("width"))
        g[:, :4] = magnitude
        state = {}
        transform.execute(g, state, 1, (0.5, 0.5), damping)
        assert torch.equal(state["r"], torch.full_like(state["r"], (4 * magnitude ** 2 + n * damping) / 2))
        expected_c = torch.full_like(state["c"], n * damping / 2)
        expected_c[..., :4] += n * magnitude ** 2 / 2
        assert torch.equal(state["c"], expected_c)
        executed.append([state["r"].flatten()[0].item() - 2 * magnitude ** 2,
                         state["c"].flatten()[-1].item()])
    assert [row.name for row in rows] == ["embed row sums", "embed column sums"]
    for i, row in enumerate(rows):
        expected = (widths[1] / widths[0]) ** float(row.power * row.rms.get("width"))
        assert executed[1][i] / executed[0][i] == expected, row


def _slope(values, widths) -> float:
    return math.log(values[1] / values[0]) / math.log(widths[1] / widths[0])


@pytest.mark.parametrize("detached_readout", [False, True], ids=["lookup", "detached-readout"])
def test_an_undamped_statistic_on_a_sparse_lookup_holds_its_law_on_its_read_columns(detached_readout):
    """With eps on sqrt(V) (power 1) nothing fills a lookup's unread columns: the gradient's and C's entries there are
    exact zeros, C's read entries each sum n squares. Executed on a gradient of the derived scale on 4 read columns:
    unit read magnitudes and beta2=1/2 make support, nonzero magnitudes and all-entry mean squares exact dyadic
    quantities. Their width ratios must equal the support, conditional-scale and combined declarations exactly."""
    transform = Elementwise(moment="factored")
    optimizer = Chain(transform)
    graph = lookup_mlp(vocab_grows=True, tied=detached_readout)
    if detached_readout:
        graph.loss_inputs[0].producer.attrs["parameter_detached"] = True
    d = derive_for(graph, optimizer)
    tensors = stored_tensors(d, optimizer)[0]
    rows = [by_key(tensors)[Kind.GRADIENT, "embed", TRAINED]] + [
        t for t in tensors if t.kind is Kind.SECOND_MOMENT and t.param == "embed" and t.regime is TRAINED]
    widths, executed = (256, 1024), []
    for n in widths:
        g = torch.zeros(n, n, dtype=torch.float64)
        magnitude = n ** float(rows[0].rms.get("width"))
        g[:, :4] = magnitude
        state = {}
        transform.execute(g, state, 1, (0.5, 0.5), 1e-8)
        assert torch.equal(state["r"], torch.full_like(state["r"], 2 * magnitude ** 2))
        expected_c = torch.zeros_like(state["c"])
        expected_c[..., :4] = n * magnitude ** 2 / 2
        assert torch.equal(state["c"], expected_c)
        samples = []
        for t in (g, state["r"], state["c"]):
            nonzero = t[t.ne(0)]
            assert torch.equal(nonzero, nonzero[0].expand_as(nonzero))
            samples.append((nonzero.numel() / t.numel(), nonzero[0].item(), t.square().mean().item()))
        executed.append(samples)
    assert [row.name for row in rows] == ["embed", "embed row sums", "embed column sums"]
    for i, row in enumerate(rows):
        support, rms = float(row.support.get("width")), float(row.power * row.rms.get("width"))
        for j, exponent in enumerate((support, rms, 2 * rms + support)):
            assert executed[1][i][j] / executed[0][i][j] == (widths[1] / widths[0]) ** exponent, row


@pytest.mark.parametrize("vocab_grows", [True, False], ids=["growing", "fixed"])
@pytest.mark.parametrize("detached_readout", [False, True], ids=["lookup", "detached-readout"])
def test_sparse_lookup_range_consumers_refuse_whole_tensor_rates(vocab_grows, detached_readout):
    """Four ids leave at least 1020/1024 columns below normal at every scale; a conditional 5% window cannot fit."""
    from tensor_engine.torch_model import GraphModel, Shape

    torch.manual_seed(0)
    graph = lookup_mlp(vocab_grows=vocab_grows, tied=detached_readout)
    if detached_readout:
        graph.loss_inputs[0].producer.attrs["parameter_detached"] = True
    d = derive_for(graph, ADAM)
    model = GraphModel(d.graph, d, parameterize(d, ADAM),
                       Shape({"vocab": 1024, "hidden": 64, "out": 8}, {"width": 1.0}, {})).double()
    (logits,), _ = model(torch.tensor([[0], [1], [2], [3]]))
    torch.nn.functional.cross_entropy(logits.reshape(4, -1), torch.zeros(4, dtype=torch.long)).backward()
    embedding = model.params["embed__0"]
    gradient = embedding.grad.clone()
    opt = torch.optim.Adam([embedding], betas=(0.5, 0.5))
    opt.step()
    statistic = opt.state[embedding]["exp_avg_sq"] / 0.5
    rows = by_key(stored_tensors(d, ADAM)[0])
    for kind, sample in ((Kind.GRADIENT, gradient), (Kind.SECOND_MOMENT, statistic)):
        row = rows[kind, "embed", TRAINED]
        assert sample.ne(0).any(0).sum().item() == 4
        bounds = window(FP16, row.power, 1e-3, 0.05)
        assert not bounds.empty
        conditional_base = math.sqrt(bounds.subnormal * bounds.overflow)
        active_rms = sample[sample.ne(0)].abs().pow(2 / row.power).mean().sqrt().item()
        placed_sample = sample * (conditional_base / active_rms) ** row.power
        assert fractions(FP16, conditional_base, row.power).subnormal < 0.05
        assert _events(placed_sample, torch.float16)["subnormal"] >= 1020 / 1024
        assert fixed_scale((row,), FP16, 0.5, 1e-3, 0.05) == {}
        found = crossings((row,), FP16, {row.key: conditional_base}, {"width": 64}, 1e-3, 0.05)
        assert {(c.axis, c.threshold) for c in found} == {("width", threshold) for threshold in Threshold}
        assert all(c.size is None and "sparse-support-range" in c.why for c in found)

    row = rows[Kind.GRADIENT, "embed", TRAINED]
    dense = Stored("dense", Kind.BACKWARD, TRAINED, Mono.of(width=1), "other")
    base = {row.key: 1.0, dense.key: 1.0}
    for group in (None, "embed"):
        for ratio in (1.0, 2.0):
            scale = loss_scale((row, dense), FP16, base, {"width": ratio}, {"width": 64},
                               1e-3, 0.05, TRAINED, group)
            assert scale.low is scale.high is None
            assert scale.closes == (("width", None),)
            assert "sparse-support-range" in scale.why
    control = loss_scale((row, dense), FP16, base, {"width": 1}, {"width": 64},
                         1e-3, 0.05, TRAINED, "other")
    assert control.low < control.high and control.why is None


@pytest.mark.parametrize("support", [Mono.of(width=-1), Undetermined("unknown-support")])
def test_range_consumers_require_a_whole_tensor_support_law(support):
    """The support contract applies to any stored row, including unknown support and constant conditional RMS."""
    row = Stored("arbitrary", Kind.GRADIENT, TRAINED, Mono(), "parameter", support=support)
    assert fixed_scale((row,), FP16, 0.5, 1e-3, 0.05) == {}
    expected = support.reason if isinstance(support, Undetermined) else row.range_law.reason
    found = crossings((row,), FP16, {row.key: 1.0}, {"width": 64}, 1e-3, 0.05)
    assert {(c.axis, c.threshold) for c in found} == {("width", threshold) for threshold in Threshold}
    assert all(c.size is None and c.why == expected for c in found)
    scale = loss_scale((row,), FP16, {row.key: 1.0}, {"width": 1}, {"width": 64}, 1e-3, 0.05, TRAINED)
    assert scale.low is scale.high is None and scale.closes == (("width", None),)
    assert scale.why == expected


def test_loss_scale_refuses_an_unproved_entry_law():
    law = Undetermined("unproved-entry-law")
    row = Stored("arbitrary", Kind.GRADIENT, TRAINED, Mono(), "parameter", law=law)
    scale = loss_scale((row,), FP16, {row.key: 1.0}, {}, {"width": 64}, 1e-3, 0.05, TRAINED)
    assert scale.low is scale.high is None and scale.closes == (("width", None),)
    assert scale.why == law.reason


@pytest.mark.parametrize("undeclared", [False, True], ids=["lookup-beside-a-dense-use", "undeclared-primitive"])
def test_gradient_support_discharge_requires_declared_support(monkeypatch, undeclared):
    from tensor_engine.primitives import of
    from tensor_engine.primitives.base import Primitive

    graph = lookup_mlp(vocab_grows=True, tied=not undeclared)
    if undeclared:
        primitive = of(graph.ops[0])
        monkeypatch.setitem(vars(primitive), "gradient_support", lambda op: Primitive.gradient_support(primitive, op))
    optimizer = Chain(Elementwise(moment="factored"))
    d = derive_for(graph, optimizer)
    assert d.params["embed"].geometry.gradient_support is None
    rows = [t for t in stored_tensors(d, optimizer, training=MATCHED_SCALE)[0]
            if t.param == "embed" and t.kind in (Kind.GRADIENT, Kind.SECOND_MOMENT)]
    assert rows and all(t.range_law is not None for t in rows)
    assert all(isinstance(t.rms, Undetermined) or (t.open is not None and "batch" in t.open.axes) for t in rows)
    statistics = optimizer.second_moment_statistics_for(d.params["embed"].param, d.params["embed"].geometry)
    assert isinstance(statistics, str) and "gradient-support-statistic" in statistics
    assert fixed_scale(rows, FP16, 0.5, 1e-3, 0.05) == {}
    assert all(c.size is None for c in crossings(rows, FP16, {t.key: 1.0 for t in rows},
                                               {"batch": 4}, 1e-3, 0.05))
    scale = loss_scale(rows, FP16, {t.key: 1.0 for t in rows}, {}, {"batch": 4}, 1e-3, 0.05, TRAINED, "embed")
    assert scale.low is scale.high is None and scale.why
    assert ROW_MEMORY in parameterize(d, optimizer, training=MATCHED_SCALE)["embed"].assumes    # its schedule's premise


@pytest.mark.parametrize("gauge", [MultiplierFree(), UnitInit()], ids=lambda g: g.name)
def test_coupled_l2_moments_refuse_the_data_gradients_sparse_scale_and_support(gauge):
    """Rendered coupled decay fills unread columns before the first factored EMA; the data-gradient law cannot
    describe it. Dyadic weights, gradients and beta2 make both stored sums exact."""
    from tensor_engine.torch_bridge import param_groups
    from tensor_engine.torch_optim import EngineOptimizer

    optimizer = Chain(Elementwise(moment="factored"), gradient_coupled_l2=True)
    training = MATCHED_SCALE
    d = derive_for(lookup_mlp(vocab_grows=True), optimizer)
    rules = parameterize(d, optimizer, gauge, training=training)
    tensors, stated = stored_tensors(d, optimizer, gauge, training=training)
    gradient = by_key(tensors)[Kind.GRADIENT, "embed", TRAINED]
    base_point = {axis: low for axis, low, _ in training.axis_ranges}    # batch and tokens at the scale's base
    for n in (64, 256):
        ratios = {"width": n, **base_point}
        magnitude = gradient.rms.value(ratios)
        signs = torch.ones(n, n, dtype=torch.float64)
        signs[:, 1::2] = -1
        weight = torch.nn.Parameter(signs * rules["embed"].init_std.value(ratios))
        groups = param_groups({"embed": weight}, rules, ratios, 2 ** -10, 2 ** -20,
                              base_betas=(0.5, 0.5), base_weight_decay=1.0, optimizer=optimizer, graph=d.graph)
        (group,) = groups
        assert group["gradient_coupled_l2"] and group["weight_decay"] > 0
        assert group["betas"][1] == 0.5
        assert group["weight_decay"] * rules["embed"].init_std.value(ratios) == magnitude
        weight.grad = torch.zeros_like(weight)
        weight.grad[:, :4] = magnitude * signs[:, :4]
        assert weight.grad.ne(0).sum().item() == 4 * n
        executed = EngineOptimizer(groups)
        executed.step()
        state = executed.state[weight]
        assert torch.equal(state["r"], torch.full_like(state["r"], (n + 12) * magnitude ** 2 / 2))
        expected_c = torch.full_like(state["c"], n * magnitude ** 2 / 2)
        expected_c[..., :4] *= 4
        assert torch.equal(state["c"], expected_c)
        assert state["c"].ne(0).all()      # the data-gradient support 4/n no longer describes C

    rows = [t for t in tensors if t.kind is Kind.SECOND_MOMENT and t.param == "embed"]
    assert rows
    for row in rows:
        assert all(isinstance(x, Undetermined) and "coupled-l2-statistic" in x.reason
                   for x in (row.rms, row.support, row.law))
        assert fixed_scale((row,), FP16, 0.5, 1e-3, 0.05) == {}
        found = crossings((row,), FP16, {row.key: 1.0}, {"width": 64}, 1e-3, 0.05)
        assert found and all(c.size is None and "coupled-l2-statistic" in c.why for c in found)
    assert INSTANTANEOUS_SQUARE not in stated


@pytest.mark.parametrize("moment", ["entry", "rows", "columns", "block", "factored"])
@pytest.mark.parametrize("graph", [lookup_mlp(vocab_grows=True), mlp(biases=False)], ids=["lookup", "dense"])
def test_coupled_l2_statistics_are_refused_for_every_partition_and_consumer(moment, graph):
    """The missing joint law applies to every partition, including dense gradients; no moment keeps the raw law."""
    optimizer = Chain(Elementwise(moment=moment), gradient_coupled_l2=True)
    training = MATCHED_SCALE
    d = derive_for(graph, optimizer)
    rows = [t for t in stored_tensors(d, optimizer, training=training)[0] if t.kind is Kind.SECOND_MOMENT]
    assert rows
    for row in rows:
        assert all(isinstance(x, Undetermined) and "coupled-l2-statistic" in x.reason
                   for x in (row.rms, row.support, row.law))
    conditions = compounding.exponents(d, optimizer, training=training)
    assert conditions
    for e in conditions.values():
        assert all(isinstance(x, Undetermined) and "coupled-l2-statistic" in x.reason
                   for x in (e.freeze, e.flush, e.eps))
        assert e.statistic is None


def _lookup_gradient(batch: int, seed: int, detached_readout: bool = False) -> tuple[float, float, float]:
    """The executed mean-loss gradient of `lookup_mlp`'s embedding (vocab 1024) on ``batch`` distinct ids: its read
    column share, nonzero-entry RMS and first factored column-statistic RMS on its support, over 1 - beta2."""
    from tensor_engine.torch_model import GraphModel, Shape
    graph = lookup_mlp(vocab_grows=True, tied=detached_readout)
    if detached_readout:
        graph.loss_inputs[0].producer.attrs["parameter_detached"] = True
    d = derive_for(graph, SGD)
    torch.manual_seed(seed)
    model = GraphModel(d.graph, d, parameterize(d, SGD), Shape({"vocab": 1024, "hidden": 64, "out": 8},
                                                                {"width": 1.0}, {})).double()
    # Equal columns and targets fix the per-token derivative while distinct ids keep disjoint gradient support.
    with torch.no_grad():
        embedding = model.params["embed__0"]
        # Other columns keep a tied readout nonconstant while selected tokens have identical derivatives.
        embedding[:, :32].copy_(embedding[:, :1].clone().expand(-1, 32))
    (logits,), _ = model(torch.arange(batch).view(batch, 1))
    torch.nn.functional.cross_entropy(logits.reshape(batch, -1), torch.zeros(batch, dtype=torch.long)).backward()
    g = model.params["embed__0"].grad
    state = {}
    Elementwise(moment="factored").execute(g, state, 1, (0.9, 0.95), 1e-8)
    c = state["c"] / 0.05
    assert g.ne(0).any(0).sum().item() == batch
    assert c.ne(0).sum().item() == batch
    return (g.ne(0).any(0).double().mean().item(), g[g.ne(0)].square().mean().sqrt().item(),
            c[c.ne(0)].square().mean().sqrt().item())


@pytest.mark.parametrize("detached_readout", [False, True], ids=["lookup", "detached-readout"])
def test_a_lookups_batch_law_rests_on_row_step_hits(detached_readout):
    """Executed: on B distinct ids of 1024 (every read row hit once in the step) the read share grows like B and a
    read entry falls like B^-1, not the minibatch mean's B^-1/2; the stored active column statistics fall like B^-2.
    The engine derives the dense law for the gradient only on `ROW_STEP_HITS` (its statistics on `ROW_MEMORY`), which
    `validate.row_step_hits` and `validate.row_memory` refute there: a uniform law over 1024 ids expects B / 1024 < 1
    hits per row and step, and B / 1024 / (1 - beta2) < 1 within v's memory."""
    batches = (4, 32)
    measured = [[sum(x) / 3 for x in zip(*(_lookup_gradient(b, seed, detached_readout) for seed in range(3)))]
                for b in batches]
    share, read, column = (_slope([m[i] for m in measured], batches) for i in range(3))
    assert (share, read, column) == pytest.approx((1, -1, -2), abs=1e-10)
    def derived(optimizer):
        graph = lookup_mlp(vocab_grows=True, tied=detached_readout)
        if detached_readout:
            graph.loss_inputs[0].producer.attrs["parameter_detached"] = True
        return derive_for(graph, optimizer)
    for optimizer in (Chain(Elementwise(moment="factored")), ADAM):
        d = derived(optimizer)
        rows = [t for t in stored_tensors(d, optimizer, training=MATCHED_SCALE)[0] if t.param == "embed"]
        gradients = [t for t in rows if t.kind is Kind.GRADIENT]
        statistics = [t for t in rows if t.kind is Kind.SECOND_MOMENT]
        assert gradients and all(t.open is None and ROW_STEP_HITS in t.assumes for t in gradients), gradients
        assert statistics and all(t.open is None and ROW_MEMORY in t.assumes for t in statistics), statistics
    adam = derived(ADAM)
    e = compounding.exponents(adam, ADAM, training=MATCHED_SCALE)["embed"]
    assert not isinstance(e.flush, Undetermined) and ROW_STEP_HITS in e.assumes
    model, runs = ShippedModel(adam, ADAM, data=DataLaw(tokens=(1 / 1024,) * 1024)), tuple(
        SweepRun(b, 0.95, 10 ** 9) for b in batches)
    step, memory = row_step_hits(model, runs), row_memory(model, runs)
    assert step.refuted == memory.refuted == ("embed",)
    assert step.margins["embed"] == pytest.approx(tuple(b / 1024 for b in batches))
    assert memory.margins["embed"] == pytest.approx(tuple(b / 1024 / 0.05 for b in batches))


def _first_statistic(transform, sigma: float, eps: float) -> torch.Tensor:
    """The executed first second-moment state over 1 - beta2 on a 4096 x 16 gradient of iid N(0, sigma^2) entries."""
    g = sigma * torch.randn(4096, 16, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    state = {}
    transform.execute(g, state, 1, (0.9, 0.95), eps)
    return state["v"] / 0.05


@pytest.mark.parametrize("transform, eps", [(Elementwise(moment="rows"), 1e-30), (Elementwise(power=2), 1e-3)],
                         ids=["row-mean", "eps-floor"])
def test_a_block_or_floored_statistic_has_no_square_law_window(transform, eps):
    """Executed at the square law's FP16 subnormal bound (5% of a squared Gaussian below the normal boundary): a mean
    of 16 squares (chi^2_16 / 16) or g^2 + eps (a floor above the boundary) puts none there. Their rows keep their
    exponents but no event rates: no crossing, no fixed scale."""
    sigma = window(FP16, 2, 1e-3, 0.05).subnormal
    v = _first_statistic(transform, sigma, eps)
    assert fractions(FP16, sigma, power=2).subnormal == pytest.approx(0.05)
    assert (v.abs() < float(FP16.normal)).double().mean().item() < 0.005
    g = Graph()
    x = g.input("x", g.dim("in", base_size=16), encoding="dense")
    g.loss(g.linear(g.linear(x, g.dim("hidden", width=1, base_size=64), "W_in"), g.dim("out", base_size=8), "W_out"))
    optimizer = Sphere(Chain(transform))
    d = derive_for(g, optimizer)
    row = by_key(stored_tensors(d, optimizer)[0])[Kind.SECOND_MOMENT, "W_in", TRAINED]
    assert row.power == 2 and isinstance(row.rms, Mono)
    assert isinstance(row.law, Undetermined)
    assert ("floors each entry" if eps == 1e-3 else "block law") in row.law.reason
    for fmt in (FP16, E4M3):
        assert fixed_scale((row,), fmt, 0.5, 1e-3, 0.05) == {}
        found = crossings((row,), fmt, {row.key: 1.0}, {"width": 64}, 1e-3, 0.05)
        assert found and all(c.size is None and c.why == row.law.reason for c in found), found


@pytest.mark.parametrize("memory_class", ["fixed", "slow", "hybrid"])
def test_a_temporal_second_moment_has_no_square_law_window(memory_class):
    """Two beta2=1/2 steps store g1^2/4 + g2^2/2, even with one square per spatial entry.
    At the claimed 5% bound its Gaussian probability is <= 0.42% (ellipse area times peak density).
    A product quantile grid executes that law without dividing away the EMA gain."""
    from tensor_engine.torch_optim import EngineOptimizer, update_config

    optimizer = Sphere(Chain(Elementwise(memory_class=memory_class)))
    graph = Graph()
    x = graph.input("x", graph.dim("in", base_size=16), encoding="dense")
    graph.loss(graph.linear(graph.linear(x, graph.dim("hidden", width=1, base_size=64), "W_in"),
                            graph.dim("out", base_size=8), "W_out"))
    d = derive_for(graph, optimizer)
    tensors, stated = stored_tensors(d, optimizer)
    row = by_key(tensors)[Kind.SECOND_MOMENT, "W_in", TRAINED]
    r = d.params["W_in"]
    assert optimizer.second_moment_statistics_for(r.param, r.geometry)[0].counts == (1, 1)
    root_scale = window(FP16, 2, 1e-3, 0.05).subnormal
    sigma = root_scale / math.sqrt(3 / 4)     # the actual root second moment, including both EMA coefficients
    count = 512
    quantiles = torch.tensor([NormalDist().inv_cdf((i + 0.5) / count) for i in range(count)], dtype=torch.float64)
    gradients = (sigma * quantiles[:, None].expand(count, count),
                 sigma * quantiles[None, :].expand(count, count))
    weight = torch.nn.Parameter(torch.ones(count, count, dtype=torch.float64))
    opt = EngineOptimizer([{"optimizer": optimizer, **update_config(optimizer, r.param, r.geometry), "params": [weight],
                            "lr": 0.125, "betas": (0.0, 0.5), "eps": 1e-30}])
    for gradient in gradients:
        weight.grad = gradient
        opt.step()
    v = opt.state[weight]["v"]
    expected = gradients[0].square() / 4 + gradients[1].square() / 2
    # Products, EMA addition and the independent expression: at most eight rounded operations per entry.
    unit_roundoff = torch.finfo(torch.float64).eps / 2
    error = 8 * unit_roundoff / (1 - 8 * unit_roundoff)
    torch.testing.assert_close(v, expected, rtol=error, atol=0)
    gaussian_bound = float(FP16.normal) / sigma ** 2 / (2 * math.sqrt(1 / 8))
    assert gaussian_bound < 0.0042
    # In probability coordinates the ellipse's boundary crosses at most 4*count grid cells.
    grid_error = 4 / count
    assert (v < float(FP16.normal)).double().mean().item() <= gaussian_bound + grid_error < 0.05
    assert fractions(FP16, root_scale, power=2).subnormal == pytest.approx(0.05)
    assert row.power == 2 and isinstance(row.rms, Mono)
    assert INSTANTANEOUS_SQUARE in stated
    assert isinstance(row.law, Undetermined) and "temporal-second-moment-law" in row.law.reason
    for fmt in (FP16, E4M3):
        assert fixed_scale((row,), fmt, 0.5, 1e-3, 0.05) == {}
        found = crossings((row,), fmt, {row.key: root_scale}, {"width": 64, "batch": 1}, 1e-3, 0.05)
        assert {(c.axis, c.threshold) for c in found} == {
            (axis, threshold) for axis in ("width", "batch") for threshold in Threshold}
        assert all(c.size is None and c.why == row.law.reason for c in found)


def test_rows_state_what_their_gradient_order_rests_on():
    """The transformer under Adam: W_q / W_k's trained gradient order rests on the training-built alignment alone
    (`onset.gradient_rests`), so their trained gradient and v rows state it, as do the backward rows of the tensors
    whose gradient does; W_v0's do not (negative control). Every row of a stepped parameter carries its premises
    (`Derivation.param_stated`)."""
    from tensor_engine.onset import gradient_rests
    from tests.derivation_grid import GRAPHS as GRID

    d = derive_for(GRID["transformer"](), ADAM)
    rests = gradient_rests(d, ADAM)
    assert rests.params == {"W_q0", "W_k0", "W_q1", "W_k1"} and rests.tensors
    for t in stored_tensors(d, ADAM)[0]:
        if t.kind in (Kind.GRADIENT, Kind.SECOND_MOMENT, Kind.UPDATE):
            assert set(d.param_stated[t.param]) <= set(t.assumes), t.key
        if t.kind in (Kind.GRADIENT, Kind.SECOND_MOMENT) and t.regime is TRAINED or t.kind is Kind.BACKWARD:
            aligned = (t.param if t.kind is not Kind.BACKWARD else None) in rests.params or (
                t.kind is Kind.BACKWARD and t.name in rests.tensors)
            assert (rests.stated in t.assumes) == aligned, t.key


def test_init_gradient_behind_a_normaliser_is_its_own_row():
    """W_r feeds a norm over a fixed dim: its input is n^-1/2 at init, so the init gradient is n^1/2 larger
    (onset's step 1); both regimes are reported, the init one being the larger."""
    g = Graph()
    vocab, d_model, k = g.dim("vocab"), g.dim("d_model", width=1), g.dim("k")
    h = g.linear(g.input("tokens", vocab), d_model, "embed")
    y = g.norm(g.linear(g.norm(h, "ln"), k, "W_r"), "ln_r")
    g.loss(g.linear(y, vocab, "unembed"))
    d = derive_for(g, SGD)
    stored = by_key(stored_tensors(d, SGD)[0])
    alpha = parameterize(d, SGD)["W_r"].multiplier
    assert stored[Kind.GRADIENT, "W_r", TRAINED].rms == alpha + d.params["W_r"].grad
    assert stored[Kind.GRADIENT, "W_r", INIT].rms == alpha + orders(d, SGD).at("grad", "W_r", 1)
    gap = stored[Kind.GRADIENT, "W_r", INIT].rms - stored[Kind.GRADIENT, "W_r", TRAINED].rms
    assert gap.get("width") == Fraction(1, 2)
    assert (Kind.GRADIENT, "unembed", INIT) not in stored                # no larger init gradient there


def test_batch_and_duration_exponents():
    """Hand-derived batch/token factors under the weak-force convention (mean gradient A ~ D^-1/2, noise sigma ~ 1,
    noise dominant: root second moment b ~ B^-1/2), slow memory for SGD and Adam alike:
    - backward tensors of a mean loss over B tokens: B^-1;
    - stored gradient: its minibatch mean's root second moment, B^-1/2;
    - one step: iso-horizon lr (B D^-1/2 for SGD, B^1/2 D^-1/2 for Adam) times the transform output at the filtered
      states, whose first moment averages its noise over the horizon to A ~ D^-1/2: SGD B D^-1/2 * D^-1/2, Adam
      B^1/2 D^-1/2 * (A / b = B^1/2 D^-1/2); both B / D, one step's share 1 / steps of an O(1) drift."""
    training = MATCHED_SCALE
    step = Mono.of(batch=1, tokens=-1)
    for optimizer in (SGD, ADAM):
        d = derive_for(mlp(2), optimizer)
        tensors, stated = stored_tensors(d, optimizer, training=training)
        stored = by_key(tensors)
        assert stated[:3] == (GAUSSIAN_ENTRIES, READOUT_ENTRIES, MEAN_LOSS)
        assert stated[3].name == "two-moment dominance"
        assert stored[Kind.BACKWARD, "h1", TRAINED].rms == -N - Mono.of(batch=1)
        assert stored[Kind.ACTIVATION, "h1", INIT].rms == Mono()
        assert stored[Kind.GRADIENT, "W_h1", TRAINED].rms == -N + Mono.of(batch="-1/2")
        assert stored[Kind.UPDATE, "W_h1", TRAINED].rms == -N + step
    undetermined = TrainingScale(Mono.of(tokens="-1/2"))     # A/sigma not stated: the dominant moment is open
    open_rows = by_key(stored_tensors(d, ADAM, training=undetermined)[0])
    for kind in (Kind.GRADIENT, Kind.UPDATE):                # width kept, batch and tokens open
        row = open_rows[kind, "W_h1", TRAINED]
        assert row.rms == -N and row.open.axes == {"batch", "tokens"} and isinstance(row.open.why, Undetermined)
    found = {(c.axis, c.threshold): c for c in crossings((open_rows[Kind.UPDATE, "W_h1", TRAINED],), FP16, {
        open_rows[Kind.UPDATE, "W_h1", TRAINED].key: 1e-3}, {"width": 64, "batch": 32}, 1e-6, 1e-2)}
    assert found["width", Threshold.FLUSH].size is not None
    assert {found["batch", t].why for t in Threshold} == {open_rows[Kind.UPDATE, "W_h1", TRAINED].open.why.reason}
    members = [t for t in open_rows.values() if t.loss_scaled and t.param == "W_h1"]
    sizes, base = {"width": 64, "batch": 32}, {t.key: 1e-3 for t in members}
    held, moved = (loss_scale(members, FP16, base, {"width": 2, "batch": batch}, sizes, 1e-6, 1e-2, TRAINED,
                              "W_h1")
                   for batch in (1, 2))
    assert held.low is not None and moved.low is moved.high is None and dict(held.closes)["batch"] is None


# ----- window and crossing arithmetic ----------------------------------------------------------

@pytest.mark.parametrize("power", [1, 2])
@pytest.mark.parametrize("fmt", [FP16, BF16, E4M3, E5M2])
def test_window_bounds_sit_at_the_rates(fmt, power):
    bounds = window(fmt, power, 1e-6, 1e-2)
    assert fractions(fmt, bounds.overflow, power).overflow == pytest.approx(1e-6, rel=1e-9)
    assert fractions(fmt, bounds.subnormal, power).subnormal == pytest.approx(1e-2, rel=1e-9)
    assert fractions(fmt, bounds.flush, power).flush == pytest.approx(1e-2, rel=1e-9)


def test_crossings_reach_the_bounds():
    grows = Stored("grows", Kind.UPDATE, TRAINED, Mono.of(width="1/2", tokens="-1"))
    undetermined = Stored("open", Kind.GRADIENT, TRAINED, Undetermined("A/sigma not stated"))
    base, sizes = {grows.key: 2.0}, {"width": 256, "tokens": 1e6, "depth": 4}
    out = crossings((grows, undetermined), FP16, base, sizes, 1e-6, 1e-2)
    bounds = window(FP16, 1, 1e-6, 1e-2)
    found = {(c.tensor.name, c.axis, c.threshold): c for c in out}
    width = found["grows", "width", Threshold.OVERFLOW]
    assert width.size == pytest.approx(256 * (bounds.overflow / 2) ** 2) and width.why is None
    tokens = found["grows", "tokens", Threshold.FLUSH]
    assert tokens.size == pytest.approx(1e6 * 2 / bounds.flush)
    assert ("grows", "depth", Threshold.OVERFLOW) not in found       # no depth exponent: never crosses along it
    assert {c.why for c in out if c.tensor is undetermined} == {"A/sigma not stated"}
    missing = crossings((grows,), FP16, {}, sizes, 1e-6, 1e-2)
    assert {c.size for c in missing} == {None} and {c.why for c in missing} == {"no base RMS supplied"}
    past = crossings((grows,), FP16, {grows.key: 1e5}, {"width": 256}, 1e-6, 1e-2)[0]
    assert past.size < 256 and past.why == "past the bound at the base already"


def test_fixed_scale_drift_needs_no_base_value():
    d = derive(mlp(2))
    sizes = {"width": 64}
    for gauge, weight_drifts in ((MultiplierFree(), True), (UnitInit(), False)):
        tensors = stored_tensors(d, ADAM, gauge)[0]
        placed = fixed_scale(tensors, E4M3, 0.5, 1e-6, 1e-2)
        out = [c for c in crossings(tensors, E4M3, placed, sizes, 1e-6, 1e-2) if c.tensor.name == "W_h1"]
        assert all((c.size is None) is (c.tensor.kind is Kind.SECOND_MOMENT) for c in out)    # v: temporal law unknown
        assert any(c.tensor.kind is Kind.WEIGHT and c.tensor.regime is INIT for c in out) is weight_drifts
        assert any(c.tensor.kind is Kind.GRADIENT for c in out)     # unit scaling does not hold gradients still
        bounds = window(E4M3, 1, 1e-6, 1e-2)
        half = math.sqrt(bounds.overflow / bounds.subnormal)
        for c in out:
            if c.tensor.power == 1 and c.threshold is Threshold.SUBNORMAL:
                assert c.size == pytest.approx(64 * half ** (-1 / float(c.tensor.rms.get("width"))))


def test_empty_window_is_reported_not_placed():
    """Under the instantaneous-square law v ~ g^2 spans more binades than E4M3 holds at these rates: no per-tensor
    scale fits it (a time-averaged v is narrower; `INSTANTANEOUS_SQUARE`)."""
    v = Stored("W", Kind.SECOND_MOMENT, TRAINED, Mono(), "W", power=2)
    g = Stored("W", Kind.GRADIENT, TRAINED, Mono(), "W")
    assert window(E4M3, 2, 1e-4, 1e-2).empty and not window(E4M3, 1, 1e-4, 1e-2).empty
    placed = fixed_scale((v, g), E4M3, 0.5, 1e-4, 1e-2)
    assert set(placed) == {g.key}
    out = crossings((v, g), E4M3, placed, {"width": 64}, 1e-4, 1e-2)
    assert {(c.tensor.kind, c.size, c.why) for c in out} == {(Kind.SECOND_MOMENT, None, EMPTY)}


def test_loss_scale_window_and_closing_size():
    small = Stored("small", Kind.BACKWARD, TRAINED, Mono.of(width=-1), "W")
    large = Stored("large", Kind.GRADIENT, TRAINED, Mono.of(width="1/2"), "W")
    weight = Stored("W", Kind.WEIGHT, INIT, Mono.of(width=-1), "W")     # not loss scaled: never constrains S
    base = {small.key: 1e-3, large.key: 10.0, weight.key: 1e-9}
    sizes = {"width": 64}
    bounds = window(FP16, 1, 1e-6, 1e-2)
    scale = loss_scale((small, large, weight), FP16, base, {"width": 1.0}, sizes, 1e-6, 1e-2, TRAINED)
    assert scale.low == pytest.approx(bounds.subnormal / 1e-3) and scale.high == pytest.approx(bounds.overflow / 10)
    (axis, closes), = scale.closes
    # rms_large / rms_small = 1e4 (N/64)^(3/2) reaches overflow / subnormal
    assert closes == pytest.approx(64 * (bounds.overflow / bounds.subnormal / 1e4) ** (2 / 3))
    at = loss_scale((small, large), FP16, base, {"width": closes / 64}, sizes, 1e-6, 1e-2, TRAINED)
    assert at.low == pytest.approx(at.high)
    beyond = loss_scale((small, large), FP16, base, {"width": 2 * closes / 64}, sizes, 1e-6, 1e-2, TRAINED)
    assert beyond.low > beyond.high
    assert loss_scale((small, large), FP16, {small.key: 1e-3}, {"width": 1.0}, sizes, 1e-6, 1e-2, TRAINED).low is None
    with pytest.raises(ValueError, match="no loss-scaled tensor"):
        loss_scale((small, large), FP16, base, {"width": 1.0}, sizes, 1e-6, 1e-2, TRAINED, group="other")
    # an init gradient never meets the trained one: at init the window holds small and it (same power: never closes)
    init = Stored("large", Kind.GRADIENT, INIT, Mono.of(width=-1), "W")
    base[init.key] = 1.0
    assert loss_scale((small, large, init), FP16, base, {"width": 1.0}, sizes, 1e-6, 1e-2, INIT).closes == (
        ("width", None),)
    assert loss_scale((small, large, init), FP16, base, {"width": 1.0}, sizes, 1e-6, 1e-2, TRAINED).closes == (
        ("width", closes),)
    with pytest.raises(ValueError, match="power 1"):
        loss_scale((Stored("v", Kind.GRADIENT, TRAINED, Mono(), "W", power=2),), FP16, {}, {}, sizes, 1e-6, 1e-2,
                   TRAINED)


def test_block_fractions_refuse_scales_outside_e8m0():
    with pytest.raises(DerivationError, match="shared exponents outside"):
        block_fractions(MXFP8_E4M3, 2.0 ** -125)


# ----- conformance: the entry law against real casts --------------------------------------------

def _events(x: torch.Tensor, dtype) -> dict[str, float]:
    """Measured from the cast alone: overflow = differs from the same rounding with the exponent range shifted up by
    two binades (|x| >= 1, which stays normal there; also catches E4M3's saturation), subnormal = below torch's
    smallest normal, flush = a nonzero entry cast to zero."""
    cast = x.to(dtype).double()
    ideal = (x / 4).to(dtype).double() * 4
    tiny = torch.finfo(dtype).tiny
    return {"overflow": ((x.abs() >= 1) & (cast != ideal)).double().mean().item(),
            "subnormal": (cast.abs() < tiny).double().mean().item(),
            "flush": ((cast == 0) & (x != 0)).double().mean().item()}


def _agree(measured: float, predicted: float, n: int):
    se = math.sqrt(max(predicted * (1 - predicted), 1 / n) / n)
    assert abs(measured - predicted) <= 5 * se, (measured, predicted, se)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("name", ["fp16", "bf16", "e4m3", "e5m2"])
def test_cast_fractions_follow_the_entry_law_along_a_derived_exponent(name, seed):
    """Entries with the derived RMS of mlp's muP gradient (n^-1) at a base RMS put events inside the sweep."""
    fmt, dtype = FORMATS[name], DTYPES[name]
    d = derive(mlp(2))
    exponent = by_key(stored_tensors(d, ADAM)[0])[Kind.GRADIENT, "W_h1", TRAINED].rms
    n = 400_000
    gen = torch.Generator().manual_seed(seed)
    bounds = window(fmt, 1, 1e-6, 0.05)
    for base in (bounds.overflow, bounds.subnormal, bounds.flush):     # an event at the base, then its drift
        for ratio in (1.0, 2.0, 8.0):
            rms = base * exponent.value({"width": ratio})
            x = torch.randn(n, generator=gen, dtype=torch.float64) * rms
            measured, predicted = _events(x, dtype), fractions(fmt, rms)
            for event in ("overflow", "subnormal", "flush"):
                _agree(measured[event], getattr(predicted, event), n)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_first_adam_second_moment_follows_the_squared_law(seed):
    """torch Adam's exp_avg_sq after one step is (1 - beta2) g^2: the instantaneous-square law, up to that factor."""
    n, gen, beta2 = 400_000, torch.Generator().manual_seed(seed), 0.999
    for rms in (window(FP16, 2, 1e-3, 0.05).overflow, window(FP16, 2, 1e-3, 0.05).subnormal):
        w = torch.zeros(n, dtype=torch.float64, requires_grad=True)
        w.grad = torch.randn(n, generator=gen, dtype=torch.float64) * rms
        opt = torch.optim.Adam([w], betas=(0.9, beta2))
        opt.step()
        v = opt.state[w]["exp_avg_sq"]
        measured = _events(v / (1 - beta2), torch.float16)
        predicted = fractions(FP16, rms, power=2)
        for event in ("overflow", "subnormal", "flush"):
            _agree(measured[event], getattr(predicted, event), n)


def test_fp32_null_has_no_events():
    n, gen = 400_000, torch.Generator().manual_seed(0)
    for rms in (1e-3, 1.0, 1e3):
        x = torch.randn(n, generator=gen, dtype=torch.float64) * rms
        assert _events(x, torch.float32) == {"overflow": 0.0, "subnormal": 0.0, "flush": 0.0}
        assert max(vars(fractions(FP32, rms)).values()) < 1e-30


def _mx_events(x: torch.Tensor, fmt, dtype) -> dict[str, float]:
    """The section 6.3 / Algorithm 1 conversion in torch: X = 2^(floor(log2 amax) - emax), then the events of casting
    V / X (a clamp at the element max changes the value, not whether the entry overflowed)."""
    blocks = x.reshape(-1, fmt.block)
    scale = 2.0 ** (torch.floor(torch.log2(blocks.abs().amax(dim=1, keepdim=True))) - fmt.element.emax)
    return _events((blocks / scale).flatten(), dtype)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("fmt,dtype", [(MXFP8_E4M3, torch.float8_e4m3fn), (MXFP8_E5M2, torch.float8_e5m2)])
def test_mx_block_fractions_match_algorithm_one(fmt, dtype, seed):
    n, gen = 32 * 20_000, torch.Generator().manual_seed(seed)
    for rms in (1e-3, 1.0, 1.37, 300.0):         # block scaling: fractions are periodic in log2 rms, not drifting
        x = torch.randn(n, generator=gen, dtype=torch.float64) * rms
        measured, predicted = _mx_events(x, fmt, dtype), block_fractions(fmt, rms)
        assert predicted.overflow > 20 * math.sqrt(predicted.overflow / n)     # the clamp is resolvable here
        for event in ("overflow", "subnormal", "flush"):
            _agree(measured[event], getattr(predicted, event), n)


def _routed(batch: str) -> Graph:
    """A weight read through a top-2-of-8 route (exposure k / N) under a loss reducing the batch by ``batch``."""
    g = Graph()
    experts = g.dim("experts", base_size=8, experts=1)
    width = g.dim("width")
    values = g.grouped(g.input("x", width), experts, width, "W")
    routed = g.route(g.input("scores", experts, encoding="dense"), values, experts, g.dim("top", base_size=2), "routed")
    g.loss(routed, Objective("cross_entropy", "sum", "mean", batch))
    return g


def _summed_rows(graph, batch: str, training):
    """``graph``'s stored rows (and stated premises) with every loss reducing the batch by ``batch``."""
    graph.objectives = {t: Objective("cross_entropy", "sum", "mean", batch) for t in graph.loss_inputs}
    tensors, stated = stored_tensors(derive_for(graph, ADAM), ADAM, training=training)
    return by_key(tensors), stated


def test_a_batch_summed_objective_carries_its_b_in_the_gradient_not_the_backward():
    """The mean loss puts 1/B on the backward tensors (`MEAN_LOSS`); a sum puts none there and its B on the parameter
    gradient, through the parameter's own moments (`parameter_moments`, the batch law the schedule reads). A routed
    weight's gradient row stays open (its support is not declared full), so the gradient is read on a dense weight."""
    training = TrainingScale.noise_dominated("experts", duration_exponent=Fraction(-1, 2))
    rows, stated = {}, {}
    for batch in ("mean", "sum"):
        rows[batch], stated[batch] = _summed_rows(_routed(batch), batch, training)
    assert MEAN_LOSS in stated["mean"] and MEAN_LOSS not in stated["sum"]
    backward = [key for key in rows["mean"] if key[0] is Kind.BACKWARD]
    assert backward
    for key in backward:
        assert rows["sum"][key].rms == rows["mean"][key].rms + B
        assert MEAN_LOSS in rows["mean"][key].assumes and MEAN_LOSS not in rows["sum"][key].assumes
    dense, laws = {}, {}
    for batch in ("mean", "sum"):
        graph = mlp(2)
        dense[batch], _ = _summed_rows(graph, batch, MATCHED_SCALE)
        laws[batch] = parameter_moments(graph, MATCHED_SCALE, Exposure(), require_first=False)[1]
    shift = laws["sum"] - laws["mean"]
    assert shift != Mono()
    key = (Kind.GRADIENT, "W_h1", TRAINED)
    assert dense["sum"][key].rms == dense["mean"][key].rms + shift
