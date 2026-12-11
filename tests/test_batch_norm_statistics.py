"""Statistics over the batch (BatchNorm in training, an l2 norm over the batch): the derivation states the examples'
coupling exactly where a norm's statistic sums over the batch, the batch rules carry it, the constants that read the
statistic refuse, and the width exponents hold on the user's module (`validate.module_conformance`)."""
from tensor_engine.objectives import CROSS_ENTROPY
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine.errors import DerivationError
from tensor_engine import ADAM, TrainingScale, derive_for, parameterize
from tensor_engine.assumptions import BATCH_COUPLED_STATISTICS, LOSS_INVARIANT_PARAMETER
from tensor_engine.exponents import Mono
from tensor_engine.frontend import trace
from tensor_engine.graph import Graph, Reduction
from tensor_engine.model_zoo import torch_models
from tensor_engine.primitives import of
from tensor_engine.primitives.base import POSITION, Primitive
from tensor_engine.solve import downstream, upstream_params
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_ops import norm
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import (CLASS_QUANTITIES, SMALL_SIZES, _HeldObjective, expected_quantities, fired, measured,
                                    module_conformance)
from tests.cached import cache
from tests.slope_null import Mean, predicted, shifted, slopes


class MLP(nn.Module):
    def __init__(self, width, norm=nn.BatchNorm1d):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.bn = norm(width)
        self.mid = nn.Linear(width, width, bias=False)
        self.bn2 = norm(width)
        self.down = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.down(torch.relu(self.bn2(self.mid(torch.relu(self.bn(self.up(x)))))))


class BatchL2(MLP):
    def forward(self, x):
        return self.down(F.normalize(self.up(x), dim=0))


class CNN(nn.Module):
    def __init__(self, width, norm=nn.BatchNorm2d):
        super().__init__()
        self.conv = nn.Conv2d(3, width, 3, padding=1, bias=False)
        self.bn = norm(width)
        self.mid = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = norm(width)
        self.fc = nn.Linear(width, 4, bias=False)

    def forward(self, x):
        return self.fc(torch.relu(self.bn2(self.mid(torch.relu(self.bn(self.conv(x)))))).mean((2, 3)))


class Biased(nn.Module):
    """A conv with a bias, then ``between`` (a module or None), a norm and a pooled readout."""
    def __init__(self, width, norm=nn.BatchNorm2d, between=None):
        super().__init__()
        self.conv1, self.between, self.bn = nn.Conv2d(3, width, 3, padding=1), between, norm(width)
        self.fc = nn.Linear(width, 10)

    def forward(self, x):
        x = self.conv1(x)
        return self.fc(F.relu(self.bn(x if self.between is None else self.between(x))).mean((2, 3)))


class Flattened(Biased):
    """`Biased` with its positions merged (``flatten``) before a BatchNorm1d."""
    def __init__(self, width):
        super().__init__(width, nn.BatchNorm1d)

    def forward(self, x):
        return self.fc(F.relu(self.bn(self.conv1(x).flatten(2))).mean(-1))


def _rows(batch):
    return lambda model: (torch.randn(batch, 16, generator=torch.Generator().manual_seed(0)),)


def _images(batch):
    return lambda model: (torch.randn(batch, 3, 4, 4, generator=torch.Generator().manual_seed(0)),)


CASES = {
    "batch_norm_1d": (MLP, _rows(8), "BF", True),
    "batch_norm_2d": (CNN, _images(2), "BCHW", True),
    "l2_over_batch": (BatchL2, _rows(8), "BF", True),
    "batch_norm_eval": (lambda width: MLP(width).eval(), _rows(8), "BF", False),
    "layer_norm": (lambda width: MLP(width, nn.LayerNorm), _rows(8), "BF", False),
    "group_norm": (lambda width: CNN(width, lambda c: nn.GroupNorm(2, c)), _images(2), "BCHW", False),
}
"""name -> (build, example, layout, whether a statistic sums over the batch)."""


def _derived(build, example, layout, widths=(16, 32)):
    traced = trace(build, example, widths, {"x": layout}, objective=CROSS_ENTROPY)
    return traced, derive_for(traced.graph, ADAM)


@cache
def _case_derivation(case):
    return _derived(*CASES[case][:3])


@pytest.mark.parametrize("case", CASES)
def test_coupling_is_stated_exactly_for_statistics_over_the_batch(case):
    """The statement is in `Derivation.stated`, on a batch-statistics norm's gains and on every batch rule exactly when
    a norm's statistic sums over the batch: BatchNorm in training, an l2 norm over the batch; not eval BatchNorm (a
    loaded affine map), LayerNorm or GroupNorm (statistics within one example). Without batch rules it is on the rules
    reading a coupled norm's rows: its forward (downstream, read at a fixed batch) or its backward (upstream)."""
    coupled = CASES[case][3]
    traced, d = _case_derivation(case)
    assert (BATCH_COUPLED_STATISTICS in d.stated) is coupled
    gains = [op.param.name for op in traced.graph.ops if op.kind == "norm" and op.param is not None]
    assert all((BATCH_COUPLED_STATISTICS in d.param_stated[name]) is coupled for name in gains)
    rules = parameterize(d, ADAM, training=TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2)))
    assert rules and all((BATCH_COUPLED_STATISTICS in rule.assumes) is coupled for rule in rules.values())
    without = {name for name, rule in parameterize(d, ADAM).items() if BATCH_COUPLED_STATISTICS in rule.assumes}
    norms = [op.output for op in d.graph.ops if BATCH_COUPLED_STATISTICS in of(op).stated(op)]
    readers = upstream_params(norms) | {op.param.name for op in d.graph.ops
                                        if op.param is not None and op.output in downstream(d.graph, norms)}
    assert without == readers & set(rules) and set(gains) <= without if coupled else not without


@pytest.mark.parametrize("case", CASES)
def test_coupling_is_stated_by_the_base_primitive_from_any_batch_reduction(case):
    """The base `Primitive.stated`, which every primitive inherits, states the coupling for an op exactly when one of
    its attributes is a `Reduction` over the batch, whatever the op's kind."""
    traced, _ = _case_derivation(case)
    for op in traced.graph.ops:
        coupled = any(isinstance(v, Reduction) and v.couples_examples for v in op.attrs.values())
        assert (BATCH_COUPLED_STATISTICS in Primitive.stated(of(op), op)) is coupled, op.output.name
        assert (BATCH_COUPLED_STATISTICS in of(op).stated(op)) is coupled, op.output.name
    assert any(BATCH_COUPLED_STATISTICS in of(op).stated(op) for op in traced.graph.ops) is CASES[case][3]


def test_constants_reading_a_batch_statistic_refuse():
    """The init moment prediction and the first-step constants read a norm's statistic as one over its trailing
    features: over the batch they refuse."""
    traced, d = _case_derivation("batch_norm_1d")
    rules = parameterize(d, ADAM)
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    model = GraphModel(traced.graph, d, rules, Shape(base, traced.ratios({"width": 32}), {}), {}).double()
    with pytest.raises(DerivationError, match="reduces executed axes"):
        model.predicted_rms(1)
    with pytest.raises(DerivationError, match="reduces executed axes"):
        step_constants(model, ADAM, batch=8, seq_len=1, betas=DEFAULT_BETAS)


def test_single_group_norm_executes_as_group_norm():
    """One group (a channel axis inside the reduction) is GroupNorm's statistic with a per-channel gain, not
    BatchNorm's: `torch_ops.norm` matches `F.group_norm`, and a `GroupNorm(1, C)` module traces (its graph check)."""
    x, gain = torch.randn(2, 6, 3, 3, dtype=torch.float64), torch.randn(6, dtype=torch.float64)
    assert torch.allclose(norm(x, (1, 2, 3), gain, eps=1e-5, kind="layer", channel_axis=1),
                          F.group_norm(x, 1, gain, eps=1e-5))
    _derived(lambda width: CNN(width, lambda c: nn.GroupNorm(1, c)), _images(2), "BCHW")


@pytest.mark.parametrize("case", ["batch_norm_1d", "batch_norm_eval"])
def test_measurement_holds_the_traced_mode(case):
    """A module whose mode selects its traced function keeps that mode whatever mode the measurement sets."""
    build, _, _, coupled = CASES[case]
    traced, _ = _case_derivation(case)
    for mode in (True, False):
        model = build(16).train(mode)
        traced.hold_modes(model)
        assert (model.bn.training, model.bn2.training, model.up.training) == (coupled, coupled, mode)


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.f, self.bn = nn.Linear(width, width, bias=False), nn.BatchNorm1d(width)

    def forward(self, x):
        return x + self.bn(self.f(x))


class Stack(nn.Module):
    """A depth stack of BatchNorm residual blocks."""
    def __init__(self, width, depth):
        super().__init__()
        self.up, self.down = nn.Linear(16, width, bias=False), nn.Linear(width, 8, bias=False)
        self.blocks = nn.ModuleList(Residual(width) for _ in range(depth))

    def forward(self, x):
        x = self.up(x)
        for block in self.blocks:
            x = block(x)
        return self.down(x)


def test_a_depth_stack_states_the_coupling_and_holds_every_block():
    """Stacked blocks (traced along width and depth): the coupling is stated on the stacked gains, and every block of
    a deeper build, not only the traced one, is held in the traced mode."""
    traced = trace(Stack, _rows(8), None, {"x": "BF"}, axes={"width": (16, 32), "depth": (1, 2)})
    d = derive_for(traced.graph, ADAM)
    gains = [op.param.name for op in traced.graph.ops if op.kind == "norm" and op.param is not None]
    assert gains and all(BATCH_COUPLED_STATISTICS in d.param_stated[name] for name in gains)
    model = Stack(16, 3).eval()
    traced.hold_modes(model)
    assert [block.bn.training for block in model.blocks] == [True] * 3 and not model.up.training


def _slopes(case, base, *, wrong=None):
    """The derivation and `slopes` at ratios (1, 2, 4) of ``base`` in float64; ``wrong``: a parameter whose lr is n
    times the rule's."""
    build, example, layout, _ = CASES[case]
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        traced, d = _derived(build, example, layout, (base, 2 * base))
        rules = parameterize(d, ADAM)
        if wrong is not None:
            rules[wrong] = replace(rules[wrong], lr=rules[wrong].lr + WRONG)
        found = slopes(build, example, traced, d, rules, ADAM, seeds=1, sets=6)
        return traced, d, found
    finally:
        torch.set_default_dtype(previous)


WRONG = Mono.of(width=1)


def _subleading(d, name) -> Fraction | None:
    """The rate n^r of the next term in tensor ``name``'s change relative to its derived one: for a weight's output
    y = W h the init weight's term W_0 dh, which carries W_0's gain forward[y] - forward[h]. None if no weight produces
    ``name`` or that term is not below the derived change."""
    op = d.graph.tensors[name].producer
    if op.param is None or len(op.inputs) != 1:
        return None
    (h,) = op.inputs
    rate = (d.forward[name] - d.forward[h.name] + d.delta[h.name] - d.delta[name]).get("width")
    return rate if rate < 0 else None


@pytest.mark.parametrize("case, base", [("batch_norm_1d", 512), ("batch_norm_2d", 64)])
def test_width_slopes_match_the_engine_under_batch_statistics(case, base):
    """Forward, gradient and one-step change slopes along width of every derived tensor (the norms' and weights'
    outputs, the weights' gradients) lie in the calibrated null band of the engine's exponents. A change outside it
    must be the derived finite-width term: its weight's W_0 dh part, n^r below the derived change (the MLP readout:
    init n^-1, r = -1/2). Both parts move the output down the loss, so they add: the slope sits below the engine's
    exponent, and the measurements at n and n/4 extrapolated at that rate (offset(n/4) = 4^-r offset(n)) land in the
    band of the engine's exponent, a test with at least POWER against the exponent the W_0 dh term alone would give.
    A class's own step and decay (one-sided: bounded by the whole step's change) do not exceed their bound."""
    traced, d, measured = _slopes(case, base)
    inputs = {t.name for t in traced.graph.tensors.values() if t.producer is None}
    means = {key: (float(engine), Mean.of(values)) for key, (engine, values) in measured.items()
             if key[1] not in inputs and key[0] in ("forward", "grad", "param", "delta")}
    above = {key: mean for key, (engine, values) in measured.items() if key[0] in CLASS_QUANTITIES
             and (mean := Mean.of(values)).value > engine and not mean.within(engine)}
    assert not above, above
    assert {("delta", "bn.bias"), ("grad", "bn2.bias"), ("param", "mid.weight"), ("delta", "mid.weight")} <= set(means)
    misses = {key for key, (engine, mean) in means.items() if not mean.within(engine)}
    if misses:
        smaller = _slopes(case, base // 4)[2]
    for key in misses:
        quantity, name = key
        rate = _subleading(d, name) if quantity == "delta" else None
        assert rate is not None, (key, means[key])
        engine, mean = means[key]
        factor = 4 ** -rate
        extrapolated = (mean.scaled(factor) - Mean.of(smaller[key][1])).scaled(1 / (factor - 1))
        competing = engine + rate     # the exponent were the W_0 dh term the whole change
        assert mean.value < engine and not extrapolated.rejects(engine, at=competing), (key, mean, extrapolated)


@pytest.mark.parametrize("case, base", [("batch_norm_1d", 32), ("batch_norm_2d", 16)])
def test_a_wrong_lr_exponent_is_detected(case, base):
    """The hidden weight stepped at n times its lr moves its output at the exponent the engine predicts for that rule
    (`predicted`): outside the band, nearer the wrong exponent than the engine's."""
    _, d, measured = _slopes(case, base, wrong="mid.weight")
    engine, values = measured["delta", "mid.weight"]
    wrong = predicted(d, shifted(d, "mid.weight", WRONG))["delta", "mid.weight"]
    mean = Mean.of(values)
    assert mean.rejects(engine, at=wrong) and abs(mean.value - wrong) < abs(mean.value - engine), (mean, wrong)


# name -> (build, input shape, layout, the biases, whether the norm's centring cancels them)
CENTRED = {
    "batch_norm": (torch_models.CNN, (3, 8, 8), "BCHW", ("conv1", "conv2"), True),
    "unpadded_conv_between": (lambda w: Biased(w, between=nn.Conv2d(w, w, 1, bias=False)), (3, 8, 8), "BCHW",
                              ("conv1",), True),
    "reflect_padded_conv_between": (
        lambda w: Biased(w, between=nn.Conv2d(w, w, 3, padding=1, padding_mode="reflect", bias=False)), (3, 8, 8),
        "BCHW", ("conv1",), True),
    "merged_positions": (Flattened, (3, 8, 8), "BCHW", ("conv1",), True),
    "padded_conv_between": (lambda w: Biased(w, between=nn.Conv2d(w, w, 3, padding=1, bias=False)), (3, 8, 8),
                            "BCHW", ("conv1",), False),
    "group_norm": (lambda w: Biased(w, norm=lambda c: nn.GroupNorm(2, c)), (3, 8, 8), "BCHW", ("conv1",), False)}


@pytest.mark.parametrize("case", CENTRED)
def test_a_shift_a_per_feature_centring_cancels_gets_no_coefficients(case):
    """Blind test P157 (cnn): a conv bias into training-mode BatchNorm, directly or through a map keeping a shift the
    same at every position (an unpadded or reflect-padded conv, a flatten merging the positions), is removed by the
    norm's one mean per channel: its gradient is structurally zero, its executed fp64 gradient is rounding residue, and
    the engine gives it no lr, eps or decay, stating why (not the norm's eps premise: centring is exact). The controls
    keep their coefficients: a zero-padded conv drops taps at the border, a GroupNorm mean spans several channels."""
    build, shape, layout, biases, cancelled = CENTRED[case]
    traced = trace(build, lambda m: (torch.randn(2, *shape),), (32, 64), {"x": layout})
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    model = build(32).double()
    inputs = torch.randn(4, *shape, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    model(inputs).square().sum().backward()
    for name in biases:
        rule, module = rules[f"{name}.bias"], getattr(model, name)
        residue = module.bias.grad.abs().max() / module.weight.grad.abs().max()
        if cancelled:
            assert (rule.lr, rule.eps, rule.weight_decay) == (None, None, None)
            assert LOSS_INVARIANT_PARAMETER in rule.assumes
            assert not [s for s in rule.assumes if s.name.startswith("floored divisor")]
            assert residue < 1e-12, (name, residue)
        else:
            assert None not in (rule.lr, rule.eps, rule.weight_decay) and residue > 1e-3, (name, rule, residue)



def test_a_regroup_passes_a_position_shift_only_carrying_every_feature_axis_whole():
    """`Reshape.invariance` passes a shift the same at every position through a feature regroup, an axis order (a head
    transpose, recorded layout or not) and a merge of the positions (each entry keeps its channel), not through a
    regroup mixing the channel into the positions, by a split or by a row-major regroup to channel-last (the shift then
    varies over them, and a BatchNorm after it keeps it), or an order of another length than the recorded layout."""
    g = Graph()
    width, x = g.dim("width", width=1), g.input("x", g.dim("in"), encoding="dense")

    def regroup(name, layout, shape=None, **attrs):
        h = g.linear(x, width, f"W_{name}")
        h.layout = layout
        y = g.reshape(h, h.dims, name, **attrs)
        if shape is not None:
            y.producer.attrs.update(physical_shape=shape, source_batch_axis=0)
        return y.producer

    h = g.linear(x, width, "W_heads")
    h.layout = ("batch", width)
    heads = g.reshape(h, (g.dim("heads", base_size=2), g.dim("head_dim", width=1)), "heads")
    heads.layout = None                     # an unbind's output, e.g.: canonically (batch, position, heads, head_dim)
    head_transposed = g.reshape(heads, heads.dims, "head_transposed", order=(0, 2, 1, 3)).producer
    assert len(of(head_transposed).axis_links(head_transposed)) == 2     # both features kept
    ops = {"plain": regroup("plain", ("batch", width)),
           "transposed": regroup("transposed", ("batch", width), order=(1, 0)),
           "head_transposed": head_transposed,
           "merged": regroup("merged", ("batch", width, 2, 2), ("batch", width, 4)),
           "mixed": regroup("mixed", ("batch", 2, width, 2), ("batch", width, 4)),
           "channel_last": regroup("channel_last", ("batch", width, 4), ("batch", 4, width)),
           "missized": regroup("missized", ("batch", width), order=(0,))}
    assert ops["transposed"].output.physical_layout == (width, "batch")
    shift = frozenset({POSITION})
    assert {name: POSITION in of(op).invariance(op, shift, [frozenset()])[0] for name, op in ops.items()} == {
        "plain": True, "transposed": True, "head_transposed": True, "merged": True,
        "mixed": False, "channel_last": False, "missized": False}


class PooledReadout(nn.Module):
    """A stem, an affine-free BatchNorm2d, a global average pool and a linear readout (no biases)."""
    def __init__(self, width):
        super().__init__()
        self.stem = nn.Conv2d(3, width, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(width, affine=False)
        self.head = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.head(self.bn(self.stem(x)).mean((2, 3)))


class GatedReadout(nn.Module):
    """A stem, x + x sigmoid(W x) with W zero at init, a BatchNorm1d and a linear readout (no bias)."""
    def __init__(self, width):
        super().__init__()
        self.stem, self.gate = nn.Linear(16, width, bias=False), nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.gate.weight)
        self.bn, self.head = nn.BatchNorm1d(width), nn.Linear(width, 8, bias=False)

    def forward(self, x):
        h = self.stem(x)
        return self.head(self.bn(h + h * torch.sigmoid(self.gate(h))))


READOUTS = {"pooled": (PooledReadout, _images(4), "BCHW"), "gated": (GatedReadout, _rows(4), "BF")}


@pytest.mark.slow
@pytest.mark.parametrize("case", READOUTS)
def test_a_batch_statistic_before_a_linear_readout_keeps_the_stem_live(case):
    """BatchNorm's output sums to zero over the batch (and positions) per channel and the readout's logits are linear
    in it, so a cotangent the same at every example (a plain sum of the logits) back-propagates to a float64
    cancellation residue: the stem's first step rounds to exactly zero. The module loss's probe (`_HeldObjective`, no law)
    varies over the batch, so the stem's gradient is O(1), as the derivation (every parameter stepped) has it, and the
    module's conformance measures every expected quantity with no check failing."""
    build, example, layout = READOUTS[case]
    torch.manual_seed(0)
    model = build(16).double()
    (x,) = example(model)
    grads = {}
    probe = _HeldObjective(SimpleNamespace(objectives={"y": SimpleNamespace(law=None)}), "y", 1.0, 0)
    for name, loss in (("sum", torch.sum), ("module", lambda y: probe(y.unsqueeze(1), 1, 1))):
        model.zero_grad()
        loss(model(x.double())).backward()
        grads[name] = model.stem.weight.grad.norm().item()
    assert grads["sum"] < 1e-12 * grads["module"] and grads["module"] > 1e-3, grads
    traced = trace(build, example, (16, 32), {"x": layout})
    derivation = derive_for(traced.graph, ADAM)
    assert not derivation.unstepped
    checks = module_conformance(build, example, traced, derivation, parameterize(derivation, ADAM), ADAM,
                                seeds=8)       # the first-step alignment verdict (`aligned_rows`) is powered there
    assert expected_quantities(traced.graph) <= measured(checks["width"])
    assert {(c.quantity, c.name): c.undetermined for c in checks["width"] if c.undetermined is not None} == {}
    assert fired(checks["width"], SMALL_SIZES) == []
