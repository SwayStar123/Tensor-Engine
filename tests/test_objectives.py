"""The loss boundary's objective (`objectives.Objective`, `Graph.loss`): its law and its reductions over features,
positions and batch are derived from a traced objective's ops or declared, bound by every reader, never defaulted."""
from fractions import Fraction

import numpy as np
import pytest
import torch
from torch import nn

from tensor_engine import (ADAM, CROSS_ENTROPY, MSE, SGD, EngineOptimizer, Graph, Mono, Objective, derive_for,
                           format_table, parameterize, trace, validate)
from tensor_engine.assumptions import EPS_DAMPED_ONSET, SPREAD_CE_TARGETS, UNIT_LOSS_GRADIENT, DataLaw
from tensor_engine.errors import DerivationError, FirstStepRefused, FrontendError, UnsupportedMeasurementError
from tensor_engine.objectives import seed_attained
from tensor_engine.sde import TrainingScale, parameter_schedules
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
from tensor_engine.tp.finite import finite_trace
from tensor_engine.tp.program import LimitModel
from tests import bands

BASE, TARGET = 4, 64
BASE_SIZES = {"in": 8, "hidden": 8}
MATCHED = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
TARGETS = DataLaw(gaussian_target_rms=1.0)      # a squared error's real targets


class _Regressor(nn.Module):
    """Returns ``width`` features per example, the input of an external objective."""
    layouts = {"x": "BF"}

    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)

    def forward(self, x):
        return self.fc2(torch.tanh(self.fc1(x)))

    @staticmethod
    def example(model):
        return (torch.randn(2, 8),)


class _SquaredError(_Regressor):
    """The regressor's squared error, reduced in the module by ``reduce``."""
    layouts = {"x": "BF", "y": "BF"}

    def __init__(self, width, reduce=lambda e: e.mean()):
        super().__init__(width)
        self.reduce = reduce

    def forward(self, x, y):
        return self.reduce((super().forward(x) - y).square())

    @staticmethod
    def example(model):
        return torch.randn(2, 8), torch.randn(2, model.fc2.out_features)


def _derived(build, module=_Regressor, objective=None, optimizer=SGD):
    traced = trace(build, module.example, widths=(BASE, 2 * BASE), layouts=module.layouts, objective=objective)
    derivation = derive_for(traced.graph, optimizer)
    return traced, derivation, parameterize(derivation, optimizer)


def _stepped(module, traced, derivation, rules, state, loss, x, y):
    """The parameters after one float64 SGD step of ``loss`` from ``state`` at width TARGET, and its lr per group."""
    model, scale = module(TARGET).double(), {"width": TARGET}
    model.load_state_dict(state)
    traced.apply_multipliers(model, rules, scale, factors=derivation.factors)
    groups = traced.param_groups(model, rules, scale, base_lr=0.1, base_eps=1e-8, base_betas=(0.9, 0.99),
                                 optimizer=SGD, reference=traced.bases)
    optimizer = EngineOptimizer(groups)
    loss(model, x, y).backward()
    optimizer.step()
    return {name: p.detach().clone() for name, p in model.named_parameters()}, [group["lr"] for group in groups]


def test_a_traced_mse_and_declared_reductions_transfer_to_the_same_update():
    """Trainer A means squared errors over the n features and the batch, traced in the module or declared (MSE);
    trainer B sums them over the features and divides by the fixed n0. A's gradient is n0 / n times B's, so A's lr is
    n / n0 times B's (B's n0 / n times A's) and one step moves both alike (exact chain rule)."""
    traced = _derived(_SquaredError, _SquaredError)
    declared = _derived(_Regressor, objective=MSE)
    summed = _derived(_Regressor, objective=Objective("mse", "sum", "mean", "mean"))
    (t,) = traced[0].graph.loss_inputs
    assert traced[0].graph.objectives[t] == Objective("value", "mean", None, "mean")
    assert UNIT_LOSS_GRADIENT in declared[1].stated and UNIT_LOSS_GRADIENT in summed[1].stated
    for name, rule in traced[2].items():
        mean, total = declared[2][name], summed[2][name]
        assert (rule.init_std, rule.multiplier, rule.lr) == (mean.init_std, mean.multiplier, mean.lr), name
        assert (rule.init_std, rule.multiplier) == (total.init_std, total.multiplier), name
        assert rule.lr - total.lr == Mono.of(width=1), name
    torch.manual_seed(0)
    state = {k: v.double() for k, v in _Regressor(TARGET).state_dict().items()}
    x, y = torch.randn(16, 8, dtype=torch.float64), torch.randn(16, TARGET, dtype=torch.float64)
    after_traced, lr_traced = _stepped(_SquaredError, *traced, state, lambda m, x, y: m(x, y), x, y)
    after_mean, lr_mean = _stepped(_Regressor, *declared, state, lambda m, x, y: (m(x) - y).square().mean(), x, y)
    after_sum, lr_sum = _stepped(_Regressor, *summed, state,
                                 lambda m, x, y: (m(x) - y).square().sum(-1).mean() / BASE, x, y)
    assert lr_traced == lr_mean
    assert [b / a for a, b in zip(lr_traced, lr_sum)] == pytest.approx([BASE / TARGET] * len(lr_sum), rel=1e-12)
    for name, value in after_traced.items():
        assert not torch.equal(value, state[name]), name
        for other in (after_mean, after_sum):
            torch.testing.assert_close(other[name], value, rtol=1e-12, atol=0)


def test_a_traced_batch_sum_scales_the_step_by_the_batch():
    """A traced batch sum folds into the objective (batch "sum"); `sde` reads it as the step's gradient, its mean and
    noise, times B: SGD's lr exponent along the batch drops by one, Adam's lr stays and its eps follows the gradient."""
    sums = {}
    for reduce in ("mean", "sum"):
        build = (lambda op: lambda width: _SquaredError(width, lambda e: getattr(e.mean(-1), op)()))(reduce)
        traced = trace(build, _SquaredError.example, (BASE, 2 * BASE), _SquaredError.layouts)
        (t,) = traced.graph.loss_inputs
        assert traced.graph.objectives[t] == Objective("value", None, None, reduce)
        sums[reduce] = {opt.name: parameter_schedules(derive_for(traced.graph, opt), opt, MATCHED)["fc1.weight"]
                        for opt in (SGD, ADAM)}
    assert sums["sum"]["sgd"].lr - sums["mean"]["sgd"].lr == -Mono.of(batch=1)
    assert sums["sum"]["adam"].lr == sums["mean"]["adam"].lr
    assert sums["sum"]["adam"].eps - sums["mean"]["adam"].eps == Mono.of(batch=1)


def test_a_batch_sum_scales_a_dense_step_by_b_and_leaves_an_exposed_one_undetermined():
    """A batch-sum objective multiplies every gradient by the global B: a dense parameter's SGD lr drops by B; an
    expert, whose schedule reads its exposed batch, gets no iso-horizon family and is left undetermined, never scaled
    by its exposure."""
    from tensor_engine.model_zoo.models import topk_moe
    schedules = {}
    for reduce in ("mean", "sum"):
        graph = topk_moe(growing_experts=True)
        (t,) = graph.loss_inputs
        graph.objectives[t] = Objective("cross_entropy", "sum", "mean", reduce)
        schedules[reduce] = parameter_schedules(derive_for(graph, SGD), SGD, MATCHED)
    exposed = {name for name, s in schedules["mean"].items() if s.exposure.scale.powers}
    assert exposed and exposed < set(schedules["mean"])
    assert all(isinstance(schedules["mean"][name].lr, Mono) for name in schedules["mean"])
    for name, mean in schedules["mean"].items():
        summed = schedules["sum"][name].lr
        if name in exposed:
            assert "no iso-horizon family" in summed.reason, name
        else:
            assert summed - mean.lr == -Mono.of(batch=1), name


def test_a_traced_batch_reduction_is_the_returned_objective():
    """Only a mean or sum over every axis, returned and read by nothing, folds; a contradicting declaration raises."""
    for reduce, match in ((lambda e: e.sum(0), "a mean or sum over every axis"),
                          (lambda e: e.mean() * 2, "read it nowhere")):
        with pytest.raises(FrontendError, match=match):
            trace(lambda width: _SquaredError(width, reduce), _SquaredError.example, (BASE, 2 * BASE),
                  _SquaredError.layouts)
    with pytest.raises(FrontendError, match="declares batch 'sum', the module traces 'mean'"):
        _derived(_SquaredError, _SquaredError, Objective(batch="sum"))


def _positions(objective):
    """A boundary whose positions grow with the sequence (seq)."""
    graph = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1))
    hidden = graph.act(graph.linear(graph.input("x", graph.dim("in"), encoding="dense"),
                                    graph.dim("hidden", width=1), "W"), "tanh")
    graph.loss(graph.linear(hidden, graph.dim("out"), "O"), objective)
    return graph


def test_a_position_sum_scales_the_seed_by_the_positions():
    mean, total = (parameterize(derive_for(_positions(Objective("cross_entropy", "sum", p, "mean")), SGD), SGD)
                   for p in ("mean", "sum"))
    for name, rule in mean.items():
        assert rule.lr - total[name].lr == Mono.of(seq=1), name


@pytest.mark.parametrize("build, match", [
    (lambda: _positions(Objective("cross_entropy", "sum", None, "mean")), "positions per example grow as seq"),
    (lambda: _hand_built(Objective("cross_entropy", None, "mean", "mean")), "feature entries grow as n"),
], ids=["positions", "features"])
def test_an_undeclared_growing_reduction_is_refused(build, match):
    with pytest.raises(ValueError, match=match):
        derive_for(build(), SGD)


def test_an_undeclared_batch_reduction_is_refused_by_batch_rules():
    graph = _hand_built(Objective("cross_entropy", "sum", "mean", None))
    with pytest.raises(DerivationError, match="batch rules read the objectives' batch reduction"):
        parameter_schedules(derive_for(graph, SGD), SGD, MATCHED)


def test_a_boundary_without_feature_entries_takes_no_feature_mean():
    """A dimless boundary (a per-example loss, or a scalar prediction) has no feature entries to mean over; only a
    reduction over the batch tells a traced loss (law "value") from a prediction, so a dimless return's law is the
    caller's to declare."""
    with pytest.raises(FrontendError, match="no feature entries to mean over"):
        _derived(lambda width: _SquaredError(width, lambda e: e.mean(-1)), _SquaredError, MSE)
    traced = _derived(lambda width: _SquaredError(width, lambda e: e.mean(-1)), _SquaredError,
                      Objective("value", None, "mean", "mean"))[0]
    (t,) = traced.graph.loss_inputs
    assert not t.dims and traced.graph.objectives[t].law == "value"


def test_a_tensor_is_one_boundary():
    graph = Graph()
    y = graph.linear(graph.input("x", graph.dim("in")), graph.dim("out"), "W")
    graph.loss(y, CROSS_ENTROPY)
    with pytest.raises(ValueError, match="already a loss boundary"):
        graph.loss(y, MSE)


def _hand_built(objective, out=None):
    """x -> tanh(W_in x) -> W_out, the loss boundary ``out``-sized (default: the growing hidden dim)."""
    graph = Graph()
    d_in, width = graph.dim("in"), graph.dim("hidden", width=1)
    hidden = graph.act(graph.linear(graph.input("x", d_in, encoding="dense"), width, "W_in"), "tanh")
    graph.loss(graph.linear(hidden, width if out is None else out(graph), "W_out"), objective)
    return graph


@pytest.mark.parametrize("classes,attained", [(None, False), (1, False), (2, True)])
def test_cross_entropy_over_one_class_or_no_class_dims_has_no_attained_seed(classes, attained):
    """p - onehot over one class is identically zero; a boundary without dims is one class (`seed_attained`)."""
    graph = Graph()
    out = graph.dim("out", base_size=1)
    y = graph.linear(graph.input("x", graph.dim("in")), out, "W")
    graph.loss(graph.feature_reduce(y, out, (), "s", "sum", (-1,), False) if classes is None
               else graph.linear(y, graph.dim("c", base_size=classes), "U"), CROSS_ENTROPY)
    (t,) = graph.loss_inputs
    assert seed_attained(graph, t) is attained
    if not attained:
        with pytest.raises(DerivationError, match="one-class cross-entropy"):
            derive_for(graph, SGD)


def test_ce_rejects_all_singleton_feature_axes_and_underived_key_support():
    from tensor_engine.objectives import seed

    graph = Graph(seq=Mono.of(tokens=1))
    one = graph.dim("one", base_size=1)
    singleton = graph.input("scalar", (one, one), encoding="dense")
    graph.loss(singleton, CROSS_ENTROPY)
    with pytest.raises(DerivationError, match="one-class"):
        seed(graph, singleton)
    q = graph.input("q", one, encoding="dense")
    scores = graph.contract(q, q, one, "scores")
    window = graph.keymask(scores, "window", "window", count=2)
    unknown = graph.mul(window, scores, "unresolved_mask")
    graph.loss(unknown, CROSS_ENTROPY)
    with pytest.raises(DerivationError, match="visible class count"):
        seed(graph, unknown)


def test_a_fixed_boundary_needs_no_feature_reduction():
    rules = [parameterize(derive_for(_hand_built(Objective("mse", f, "mean", "mean"), lambda g: g.dim("out")), SGD),
                          SGD) for f in (None, "sum", "mean")]
    assert rules[0] == rules[1] == rules[2]
    # mse's derivative vanishes as the output nears its target (P452 Ex Z): its Theta(1) seed is read, not derived
    assert all(UNIT_LOSS_GRADIENT in rule.assumes for rule in rules[0].values())


def test_an_independent_objective_seeds_only_its_own_parameters():
    """W_aux reaches only an auxiliary objective over its own growing dim: its declared mean moves W_aux's lr by n and
    leaves the main loss's parameters as they are."""
    def built(features):
        graph = Graph()
        d_in, width = graph.dim("in"), graph.dim("hidden", width=1)
        x = graph.input("x", d_in, encoding="dense")
        graph.loss(graph.linear(graph.act(graph.linear(x, width, "W_in"), "tanh"), graph.dim("out"), "W_out"),
                   CROSS_ENTROPY)
        graph.loss(graph.linear(x, width, "W_aux"), Objective("mse", features, "mean", "mean"))
        return parameterize(derive_for(graph, SGD), SGD)
    mean, total = built("mean"), built("sum")
    assert mean["W_aux"].lr - total["W_aux"].lr == Mono.of(width=1)
    assert (mean["W_in"], mean["W_out"]) == (total["W_in"], total["W_out"])
    assert UNIT_LOSS_GRADIENT in mean["W_aux"].assumes and UNIT_LOSS_GRADIENT not in mean["W_out"].assumes


def test_the_seed_follows_the_boundary_through_graph_maps():
    """`Graph.along` remaps the boundary's dims, and so its seed; its axes are the graph's."""
    from tensor_engine.objectives import seed
    for objective, power in ((MSE, -1), (CROSS_ENTROPY, Fraction(-1, 2))):
        graph = _hand_built(objective)
        (t,) = graph.loss_inputs
        assert seed(graph, t) == Mono.of(width=power) and "width" in graph.scaling_axes
        along = graph.along({"width": 2})
        assert seed(along, along.loss_inputs[0]) == Mono.of(t=2 * power)


@pytest.mark.parametrize("keys_case", ["fixed", "growing", "singleton", "singleton_scaled", "singleton_remasked"])
def test_scores_cross_entropy_derives_the_seed_over_keys_not_heads(keys_case):
    """At zero scores with K keys, the per-entry cotangent has mean square (1-1/K)/K, for any head count."""
    from tensor_engine.objectives import seed, seed_premise

    grow_keys = keys_case != "fixed"
    singleton = keys_case.startswith("singleton")
    graph = Graph(seq=Mono.of(tokens=int(grow_keys)))
    heads, feature = graph.dim("heads", width=1, base_size=2), graph.dim("feature", base_size=4)
    q, k = (graph.input(name, (heads, feature), encoding="dense") for name in ("q", "k"))
    scores = graph.contract(q, k, feature, "scores")
    if singleton:
        scores = graph.keymask(scores, "diagonal", "window", count=1)
        if keys_case == "singleton_scaled":
            scores = graph.scale(scores, Mono(), name="positive_scale", base_factor=2.0)
        elif keys_case == "singleton_remasked":
            scores = graph.keymask(scores, "wide_window", "window", count=2)
    graph.loss(scores, CROSS_ENTROPY)
    measured = []
    for width, tokens in ((1, 1), (16, 4 if grow_keys else 1)):
        ratios = AxisRatios({"width": width, "tokens": tokens})
        shape = Shape({"heads": 2, "feature": 4}, ratios, {})
        model = GraphModel(graph, None, {}, shape).double()
        keys = 4 * tokens
        data = torch.zeros(1, keys, 2 * width, 4, dtype=torch.float64, requires_grad=True)
        (y,), _ = model(None, inputs={"q": data, "k": data})
        y.retain_grad()
        loss = validate.mean_loss(graph, [y], None, 1, ratios)
        loss.backward()
        if singleton:
            assert torch.isfinite(y).sum(dim=2).eq(1).all()
            assert loss.item() == 0 and not torch.count_nonzero(y.grad) and not torch.count_nonzero(data.grad)
            continue
        per_entry_ms = y.grad.square().mean() * keys ** 2
        torch.testing.assert_close(per_entry_ms, y.new_tensor((1 - 1 / keys) / keys))
        measured.append(float(per_entry_ms) / (1 - 1 / keys))
    if singleton:
        for reader in (seed, seed_premise):
            with pytest.raises(DerivationError, match="one-class"):
                reader(graph, scores)
    else:
        assert seed_premise(graph, scores) == (SPREAD_CE_TARGETS if grow_keys else None)
        assert measured[1] / measured[0] == pytest.approx(seed(graph, scores).value(ratios) ** 2)


def test_a_feature_projection_keeps_the_scores_key_count():
    """A projection reads every feature but does not reduce or replicate key positions."""
    from tensor_engine.objectives import seed_orders

    graph = Graph(seq=Mono.of(tokens=1))
    h, f = graph.dim("heads", base_size=2), graph.dim("features", base_size=4)
    q = graph.input("q", (h, f), encoding="dense")
    scores = graph.contract(q, q, f, "scores")
    projected = graph.linear(scores, graph.dim("channels", width=1), "projection")
    graph.loss(projected, CROSS_ENTROPY)
    assert seed_orders(graph, projected) == (-graph.seq / 2, Mono())


def test_masked_ce_uses_the_visible_key_count_only_once():
    """A growing causal window on a longer sequence: visible RMS and full-array RMS have different orders."""
    from tensor_engine.objectives import seed_orders, seed_premise

    graph = Graph(seq=Mono.of(tokens=2))
    f = graph.dim("f", base_size=2)
    q = graph.input("q", f, encoding="dense")
    window = graph.dim("window", tokens=1, base_size=2)
    scores = graph.keymask(graph.contract(q, q, f, "scores"), "causal", "window", count=window)
    graph.loss(scores, CROSS_ENTROPY)
    rms, peak = seed_orders(graph, scores)
    assert rms == -window.size / 2 and peak == Mono()
    assert seed_premise(graph, scores) == SPREAD_CE_TARGETS
    for ratio in (1, 4):
        shape = Shape({"f": 2, "window": 2}, AxisRatios({"tokens": ratio}), {})
        model = GraphModel(graph, None, {}, shape).double()
        n = 4 * ratio ** 2
        q_data = torch.zeros(1, n, 2, dtype=torch.float64, requires_grad=True)
        (y,), _ = model(None, inputs={"q": q_data})
        y.retain_grad()
        validate.mean_loss(graph, [y], None, 1, shape.ratios).backward()
        visible = torch.isfinite(y)
        assert not torch.count_nonzero(y.grad[~visible])
        counts = visible.sum(dim=2).double()
        torch.testing.assert_close((n * y.grad).square().sum(dim=2), 1 - counts.reciprocal())
        full = counts == shape.size(graph, "window")
        torch.testing.assert_close((n * y.grad[full]).square().sum(dim=1) / (counts[full] - 1),
                                   counts[full].new_full(counts[full].shape, rms.value(shape.ratios) ** 2 / 2))


def test_a_scaled_ce_head_states_target_spread_and_possible_adam_damping():
    rules = parameterize(derive_for(_hand_built(CROSS_ENTROPY), ADAM), ADAM)
    assert {SPREAD_CE_TARGETS, EPS_DAMPED_ONSET} <= set(rules["W_out"].assumes)
    assert f"@ {SPREAD_CE_TARGETS.name}: {SPREAD_CE_TARGETS.statement}" in format_table(rules)


def test_broadcast_scores_do_not_inherit_the_singleton_key_cap():
    """Broadcasting the masked one-key row gives it eight finite keys and a nonzero CE cotangent."""
    from tensor_engine.objectives import seed
    from tensor_engine.primitives.base import loss_key_count

    graph = Graph(seq=Mono.of(tokens=1))
    features = graph.dim("features", base_size=2)
    q, k = (graph.input(name, features, encoding="dense") for name in ("q", "k"))
    cross = graph.contract(q, k, features, "cross", keys=Mono(), key_count=1)
    window = graph.keymask(cross, "window", "window", count=1)
    logits = graph.add(window, graph.contract(q, q, features, "full"), "broadcast")
    graph.loss(logits, CROSS_ENTROPY)
    ratios = AxisRatios({"tokens": 2})
    model = GraphModel(graph, None, {}, Shape({"features": 2}, ratios, {})).double()
    x = torch.zeros(1, 8, 2, dtype=torch.float64, requires_grad=True)
    (y,), _ = model(None, inputs={"q": x, "k": x[:, :1]})
    assert y.shape == (1, 8, 8)
    assert torch.isfinite(y).sum(dim=2).tolist() == [[8, 0, 0, 0, 0, 0, 0, 0]]
    y.retain_grad()
    loss = validate.mean_loss(graph, [y], None, 1, ratios)
    loss.backward()
    assert loss.item() > 0 and torch.count_nonzero(y.grad)
    assert loss_key_count(logits)[0] is None and seed(graph, logits) == Mono()


@pytest.mark.parametrize("grow_classes", [False, True])
def test_cross_entropy_refuses_a_transposed_class_layout(grow_classes):
    """The last physical axis is positions, not classes; do not silently run CE over it."""
    from tensor_engine.objectives import seed, seed_premise

    graph = Graph()
    classes = graph.dim("classes", width=int(grow_classes), base_size=3)
    x = graph.input("x", classes, encoding="dense")
    logits = graph.reshape(x, (classes,), "transposed", order=(0, 2, 1))
    graph.loss(logits, CROSS_ENTROPY)
    assert seed(graph, logits) == Mono()
    assert seed_premise(graph, logits) == (UNIT_LOSS_GRADIENT if grow_classes else None)
    width = 4 if grow_classes else 1
    shape = Shape({"classes": 3}, AxisRatios({"width": width}), {})
    model = GraphModel(graph, None, {}, shape).double()
    (y,), _ = model(None, inputs={"x": torch.zeros(1, 4, 3 * width, dtype=torch.float64)})
    assert y.shape == (1, 3 * width, 4)
    with pytest.raises(UnsupportedMeasurementError, match="unsupported physical class layout"):
        validate._objective(graph, logits, y, torch.zeros(1, 3 * width, dtype=torch.long), 1)


def _models(objective, ratio=4.0, zero=False):
    graph = _hand_built(objective)
    derivation = derive_for(graph, SGD)
    torch.manual_seed(0)
    model = GraphModel(graph, derivation, parameterize(derivation, SGD),
                       Shape(BASE_SIZES, AxisRatios({"width": ratio}), {}))
    if zero:
        with torch.no_grad():
            next(p for k, p in model.params.items() if k.startswith("W_out")).zero_()
    return model


def test_finite_execution_binds_the_law_and_seed():
    """`mean_loss` is the declared law times the seed at the shape: MSE's squared error over n / n0 = 4, its gradient
    zero at zero predictions and targets, where cross-entropy's is not; an undeclared law raises."""
    mean, total, ce = _models(MSE, zero=True), _models(Objective("mse", "sum", "mean", "mean"), zero=True), \
        _models(CROSS_ENTROPY, zero=True)
    x = torch.randn(2, 1, 8)
    targets = torch.zeros(2, 1, 32)
    (y,), records = mean(None, inputs={"x": x}, record=True, retain_grad=True)
    loss = validate.mean_loss(mean.graph, [y], targets, 2, mean.shape.ratios)
    torch.testing.assert_close(loss, (y - targets).square().sum() / 2 / 4)
    loss.backward()
    assert not y.grad.any()
    (y_ce,), _ = ce(None, inputs={"x": x})
    y_ce.retain_grad()
    validate.mean_loss(ce.graph, [y_ce], torch.zeros(2, 1).long(), 2, ce.shape.ratios).backward()
    assert y_ce.grad.abs().sum() > 0
    (y_sum,), _ = total(None, inputs={"x": x})
    torch.testing.assert_close(validate.mean_loss(total.graph, [y_sum], targets + 1, 2, total.shape.ratios),
                               4 * validate.mean_loss(mean.graph, [y], targets + 1, 2, mean.shape.ratios))
    with pytest.raises(ValueError, match="pass the run's axis ratios"):
        validate.mean_loss(mean.graph, [y], targets, 2)
    with pytest.raises(ValueError, match="a squared error's targets"):
        validate.mean_loss(mean.graph, [y], targets[..., :1], 2, mean.shape.ratios)
    undeclared = _hand_built(Objective(features="sum"))
    with pytest.raises(ValueError, match="law is undeclared"):
        validate.mean_loss(undeclared, [y], targets, 2, mean.shape.ratios)


def test_the_recorded_backward_and_the_tp_finite_trace_carry_the_seed():
    """`measure_signals_batched` and `finite_trace` (MSE) run on the mean boundary as the sum's over n / n0 = 4."""
    signals, traces = {}, {}
    targets = torch.randn(2, 1, 32, generator=torch.Generator().manual_seed(1))
    for features in ("mean", "sum"):
        model = _models(Objective("mse", features, "mean", "mean"))
        signals[features] = validate.measure_signals_batched(model.graph, SGD, BASE_SIZES, {"width": 4.0}, batch=2,
                                                             seq=1, seeds=[0, 1], data=TARGETS)
        traces[features] = finite_trace(model.graph, model.derivation, model.rules, SGD, BASE_SIZES, {"width": 4.0},
                                        torch.zeros(2, 1).long(), targets, 1,
                                        inputs={"x": torch.randn(2, 1, 8, generator=torch.Generator().manual_seed(2))})
    assert signals["sum"].keys() == signals["mean"].keys() and any(map(len, signals["sum"].values()))
    for name, layers in signals["sum"].items():
        for mean, total in zip(signals["mean"][name], layers, strict=True):
            np.testing.assert_allclose(mean, total / 4, rtol=1e-9, atol=0, err_msg=name)
    assert traces["sum"]["grads"][0]
    for key, total in traces["sum"]["grads"][0].items():
        torch.testing.assert_close(traces["mean"]["grads"][0][key], total / 4)


def test_first_step_constants_bind_the_mse_law_in_absolute_counts():
    """MSE's first step, a finite prediction in absolute counts (`objectives.reduction_at_shape`): the loss gradient's mean
    square is 4 (ms(y) + ms(t)) s^2 / rows^2 with s = 1/V under the feature mean (the trainer's own MSELoss follows
    it at its executed ms(y)), its curvature 2 V s rms^2. At V = 32 against the sum, under each one's lr (n / n0 = 4 apart): mean square
    V^-2, gain 4 V^-2 and curvature 16 V^-3 times, so the greedy base lr is V / 4 = V0 = 8 times the sum's (the base
    count its base constant absorbs); a cross-entropy's is its own."""
    constants = {f: step_constants(_models(Objective("mse", f, "mean", "mean")), SGD, betas=(0.9, 0.99), batch=4,
                                   data=TARGETS) for f in ("mean", "sum")}
    spaces = {f: c.function_space() for f, c in constants.items()}
    v, v0, ratio = 32, BASE_SIZES["hidden"], 4
    assert constants["mean"].loss_gradient_ms == pytest.approx(constants["sum"].loss_gradient_ms / v ** 2, rel=1e-12)
    assert spaces["mean"]["gain"] == pytest.approx(spaces["sum"]["gain"] * ratio / v ** 2, rel=1e-12)
    assert spaces["mean"]["curvature"] == pytest.approx(spaces["sum"]["curvature"] * ratio ** 2 / v ** 3, rel=1e-12)
    assert spaces["mean"]["greedy"] == pytest.approx(spaces["sum"]["greedy"] * v0, rel=1e-12)
    assert any(s.name == "squared-error targets" for s in constants["mean"].stated)
    model, rows = _models(MSE), 4
    (t,) = model.graph.loss_inputs
    predicted = constants["mean"].forward[t.name][0].rms ** 2
    law = 4 / (rows * v) ** 2
    assert constants["mean"].loss_gradient_ms == pytest.approx(law * (predicted + TARGETS.gaussian_target_rms ** 2),
                                                               rel=1e-12)
    misses = []         # per seed: the executed gradient's ms minus the law at the executed ms(y)
    for seed in range(200):
        torch.manual_seed(seed)
        (y,), _ = model(None, inputs={"x": torch.randn(rows, 1, 8, dtype=torch.float32)})
        y.retain_grad()
        nn.functional.mse_loss(y, torch.randn(y.shape) * TARGETS.gaussian_target_rms).backward()
        ms_y = y.detach().double().square().mean().item()
        misses.append(y.grad.double().square().mean().item() - law * (ms_y + TARGETS.gaussian_target_rms ** 2))
    assert abs(np.mean(misses)) <= bands.mean(misses)
    ce = step_constants(_models(CROSS_ENTROPY), SGD, betas=(0.9, 0.99), batch=4)
    assert ce.law == "cross_entropy" and ce.loss_gradient_ms != pytest.approx(constants["sum"].loss_gradient_ms)
    fixed = _hand_built(Objective("mse", None, "mean", "mean"), lambda g: g.dim("out"))     # derives undeclared
    derivation = derive_for(fixed, SGD)
    model = GraphModel(fixed, derivation, parameterize(derivation, SGD),
                       Shape({**BASE_SIZES, "out": 4}, AxisRatios({"width": 4.0}), {}))
    with pytest.raises(ValueError, match="features reduction is undeclared: a count at a shape reads it"):
        step_constants(model, SGD, betas=(0.9, 0.99), data=TARGETS)


def test_first_step_constants_refuse_a_law_without_derived_moments_or_targets():
    with pytest.raises(FirstStepRefused, match="under law 'value'"):
        step_constants(_models(Objective("value", "sum", "mean", "mean")), SGD, betas=(0.9, 0.99))
    with pytest.raises(ValueError, match="declare DataLaw\\(gaussian_target_rms=...\\)"):
        step_constants(_models(MSE), SGD, betas=(0.9, 0.99))


def test_the_limit_backward_binds_the_law_and_seed():
    """`LimitModel.train`'s first gradients: under MSE the boundary's is 2 (y - t) / (B T) at the seed's order r^-1
    (zero targets); the mean's every order the sum's times r^-1; an explicit cotangent is not rescaled."""
    grads, boundary = {}, {}
    x = torch.randn(2, 1, 8, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    batch, positions = x.shape[:2]
    for features in ("mean", "sum"):
        graph = _hand_built(Objective("mse", features, "mean", "mean"))
        derivation = derive_for(graph, SGD)
        limit = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD, BASE_SIZES, virtual=16)
        (t,) = graph.loss_inputs
        targets = torch.zeros(limit.forward(torch.zeros(2, 1).long(), inputs={"x": x})[(t.name, 0)].shape,
                              dtype=torch.float64)
        run = limit.train(torch.zeros(2, 1).long(), targets, 1, inputs={"x": x})
        grads[features], boundary[features] = run.grads[0], (run.values[0][(t.name, 0)], run.grads[0][(t.name, 0)])
    value, grad = boundary["mean"]
    assert set(grad.terms) == {e - 1 for e in value.terms}
    for e, term in value.terms.items():
        torch.testing.assert_close(grad.terms[e - 1].coef, 2 * term.coef / (batch * positions))
    assert grads["sum"].keys() == grads["mean"].keys() and grads["sum"]
    for key, total in grads["sum"].items():
        assert set(grads["mean"][key].terms) == {e - 1 for e in total.terms}, key
        for e, term in total.terms.items():
            torch.testing.assert_close(grads["mean"][key].terms[e - 1].coef, term.coef)
    explicit = {}
    for features in ("mean", "sum"):
        graph = _hand_built(Objective("mse", features, "mean", "mean"))
        derivation = derive_for(graph, SGD)
        limit = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD, BASE_SIZES, virtual=16)
        (t,) = graph.loss_inputs
        shape = limit.forward(torch.zeros(2, 1).long(), inputs={"x": x})[(t.name, 0)].shape
        cotangent = torch.randn(shape, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
        explicit[features] = limit.train(torch.zeros(2, 1).long(), None, 1, inputs={"x": x},
                                         loss_grads={t.name: cotangent}).grads[0]
    for key, total in explicit["sum"].items():
        assert set(explicit["mean"][key].terms) == set(total.terms), key
        for e, term in total.terms.items():
            torch.testing.assert_close(explicit["mean"][key].terms[e].coef, term.coef)


def test_module_conformance_measures_the_declared_reduction():
    """`validate`'s module loss multiplies the boundary by its seed at each build: the derived gradients' n^-1 is
    measured, not the sum's n^0."""
    traced, derivation, rules = _derived(_Regressor, objective=MSE)
    checks = validate.module_conformance(_Regressor, _Regressor.example, traced, derivation, rules, SGD,
                                         ratios=(1, 4, 16), seeds=24, gradient_scale="init", data_law=TARGETS)["width"]
    grads = {c.name: c.engine for c in checks if c.quantity == "grad"}
    assert grads == pytest.approx({"fc1.weight": -1, "tanh": -1, "fc2.weight": -1}), grads
    assert not validate.misses(checks, validate.SMALL_SIZES)


def test_a_module_backward_reads_its_declared_objective_and_the_probe_only_where_none_is():
    """`UserModule.gradients` (`_ModuleRecorder.loss`): under the declared cross-entropy, and under the stated probe
    with no law declared (`validate._cotangent`, class-centred), the boundary's gradient rows sum to zero over the
    classes, so the readout's gradient sums to zero over its outputs; the two read different gradients."""
    grads = []
    for objective in (CROSS_ENTROPY, Objective(None, "sum", "mean", "mean")):
        traced, derivation, rules = _derived(_Regressor, objective=objective, optimizer=ADAM)
        found = validate.UserModule(_Regressor, _Regressor.example, traced, derivation, rules).gradients(
            [], ["fc2.weight"], 0)
        ((_, weight),) = found.stored["fc2.weight"]
        outputs = weight.grad.sum(0)
        assert outputs.abs().max() < 1e-6 * weight.grad.abs().max(), outputs
        grads.append(weight.grad)
    assert not torch.allclose(*grads), grads


def test_module_conformance_steps_on_the_declared_objective(monkeypatch):
    """Every pass `module_conformance` backpropagates (the measured pass, both steps, the signal probe) reads the
    boundary's cross-entropy (torch's, times its seed) on targets held per seed, and its result states that loss."""
    seen, original = [], validate._HeldObjective.__call__

    def spy(self, y, features, batch):
        loss = original(self, y, features, batch)
        torch.testing.assert_close(loss, nn.functional.cross_entropy(
            y.reshape(-1, y.shape[-1]), self.targets.reshape(-1), reduction="sum") * self.seed)
        seen.append((self, self.targets))
        return loss
    monkeypatch.setattr(validate._HeldObjective, "__call__", spy)
    traced, derivation, rules = _derived(_Regressor, objective=CROSS_ENTROPY, optimizer=ADAM)
    result = validate.module_conformance(_Regressor, _Regressor.example, traced, derivation, rules, ADAM,
                                         ratios=(1, 2, 4), seeds=1, steps=2)
    (boundary,) = derivation.graph.return_inputs
    assert result.loss == f"{boundary.name}'s declared cross_entropy objective"
    held = {}
    for objective, targets in seen:         # one held objective per seed and size, alive while ``seen`` holds it
        held.setdefault(id(objective), []).append(targets)
    assert len(held) == 3 and all(len(passes) >= 3 and all(t is passes[0] for t in passes) for passes in held.values())


def test_the_executors_seed_a_batch_sum():
    """A batch sum's executed loss is B times the mean's: `finite_trace`'s gradients (`validate.mean_loss`) and
    `LimitModel.train`'s, the factor `sde` scales a batch sum's mean gradient and noise by (SGD's lr B^-1)."""
    x = torch.randn(4, 1, 8, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    batch = x.shape[0]
    finite, limit_grads = {}, {}
    for reduction in ("mean", "sum"):
        graph = _hand_built(Objective("mse", "sum", "mean", reduction))
        derivation = derive_for(graph, SGD)
        rules = parameterize(derivation, SGD)
        targets = torch.randn(batch, 1, 32, generator=torch.Generator().manual_seed(1))
        finite[reduction] = finite_trace(graph, derivation, rules, SGD, BASE_SIZES, {"width": 4.0},
                                         torch.zeros(batch, 1).long(), targets, 1, inputs={"x": x.float()})["grads"][0]
        limit = LimitModel(graph, derivation, rules, SGD, BASE_SIZES, virtual=16)
        (t,) = graph.loss_inputs
        shape = limit.forward(torch.zeros(batch, 1).long(), inputs={"x": x})[(t.name, 0)].shape
        limit_grads[reduction] = limit.train(torch.zeros(batch, 1).long(), torch.zeros(shape, dtype=torch.float64), 1,
                                             inputs={"x": x}).grads[0]
    assert finite["sum"] and limit_grads["sum"]
    for key, total in finite["sum"].items():
        torch.testing.assert_close(total, batch * finite["mean"][key])
    for key, total in limit_grads["sum"].items():
        assert set(total.terms) == set(limit_grads["mean"][key].terms), key
        for e, term in total.terms.items():
            torch.testing.assert_close(term.coef, batch * limit_grads["mean"][key].terms[e].coef)


def test_the_module_loss_seeds_a_batch_sum():
    """`UserModule.gradients` under a batch-sum cross-entropy: B = 2 times the batch mean's (the same held targets);
    an auxiliary objective's held loss takes its own batch factor."""
    grads = {}
    for reduction in ("mean", "sum"):
        traced, derivation, rules = _derived(_Regressor, objective=Objective("cross_entropy", "sum", "mean", reduction),
                                             optimizer=ADAM)
        found = validate.UserModule(_Regressor, _Regressor.example, traced, derivation, rules).gradients(
            [], ["fc1.weight", "fc2.weight"], 0)
        grads[reduction] = {name: stored[0][1].grad for name, stored in found.stored.items()}
    for name, total in grads["sum"].items():
        torch.testing.assert_close(total, 2 * grads["mean"][name])
    held = {}
    for reduction in ("mean", "sum"):
        graph = _hand_built(CROSS_ENTROPY)
        auxiliary = graph.linear(graph.input("z", graph.dims["in"], encoding="dense"), graph.dim("aux"), "W_aux")
        graph.loss(auxiliary, Objective("value", "sum", "mean", reduction))
        held[reduction] = validate._HeldObjective(graph, auxiliary, 1.0, 0)(torch.ones(3, 2, 5), 1, 3)
    torch.testing.assert_close(held["sum"], 3 * held["mean"])


def test_the_table_carries_the_unit_loss_gradient_caveat():
    """`format_table` marks the rules resting on `UNIT_LOSS_GRADIENT` (a boundary growing with the width) and states it;
    a fixed cross-entropy boundary's rules carry neither."""
    growing, fixed = (parameterize(derive_for(_hand_built(law, out), SGD), SGD)
                      for law, out in ((MSE, None), (CROSS_ENTROPY, lambda g: g.dim("o"))))
    table = format_table(growing)
    marked = {name for name, rule in growing.items() if UNIT_LOSS_GRADIENT in rule.assumes}
    assert marked and all(line.split()[0].endswith("+") == (line.split()[0].rstrip("*+") in marked)
                          for line in table.splitlines()[2:] if line.split()[0].rstrip("*+") in growing)
    assert f"+ {UNIT_LOSS_GRADIENT.name}: {UNIT_LOSS_GRADIENT.statement}" in table
    assert UNIT_LOSS_GRADIENT.name not in format_table(fixed)
