"""A first step's readings: an activation sum read aligned through a gradient not yet at its
steady order is an upper bound, its independent reading the floor (`bounds._unbuilt_alignment`), and each parameter
moves its own output at its step-1 update (`validate.first_updates`). The random-architecture fuzzer's attention-scores
bucket, shrunk: SGD, an un-normed residual attention with d_head growing with the width."""
import math
from dataclasses import replace
from fractions import Fraction
from functools import cache
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, SGD, Mono, derive_for, parameterize, trace
from tensor_engine.assumptions import ACTIVATION_ALIGNMENT, Coherence
from tensor_engine.bound_types import change_type
from tensor_engine.bounds import LOWER, UNDETERMINED, UPPER, Bound, _merged, bounds
from tensor_engine.errors import DerivationError
from tensor_engine.model_zoo import torch_models as zoo
from tensor_engine.onset import orders
from tensor_engine.readings import reading
from tensor_engine.sde import Undetermined
from tensor_engine.validate import (CLASS_QUANTITIES, ERROR_RATE, SMALL_SIZES, _cotangent, _HeldObjective,
                                    engine_slope, first_scales, first_step_reading, first_updates, module_conformance,
                                    n_tests, own_bounded, own_change, param_uses)

SEEDS = 12
RATIOS = (4, 8, 16)    # widths 32 .. 128: below them the score change's slope is still steeper than its n^-1/2
SCORES = ("scaled_dot_product_attention_scores", "scaled_dot_product_attention_probs")


class Attention(nn.Module):
    def __init__(self, width, heads=2):
        super().__init__()
        self.heads = heads
        self.embed, self.head = nn.Embedding(32, width), nn.Linear(width, 32, bias=False)
        self.q, self.k, self.v, self.o = (nn.Linear(width, width, bias=False) for _ in range(4))

    def forward(self, tokens):
        x = self.embed(tokens)
        B, T, C = x.shape
        q, k, v = (m(x).view(B, T, self.heads, C // self.heads).transpose(1, 2) for m in (self.q, self.k, self.v))
        y = F.scaled_dot_product_attention(q, k, v)
        return self.head(x + self.o(y.transpose(1, 2).contiguous().view(B, T, C)))


EXAMPLE = lambda model: (torch.randint(0, 32, (4, 8)),)  # noqa: E731


@cache
def _attention():
    traced = trace(Attention, EXAMPLE, (8, 16), {"tokens": "BT"})
    return traced, derive_for(traced.graph, SGD)


@cache
def _measured():
    traced, derivation = _attention()
    result = module_conformance(Attention, EXAMPLE, traced, derivation, parameterize(derivation, SGD), SGD,
                                RATIOS, seeds=SEEDS)
    return derivation, result


def test_a_first_step_reads_the_aligned_score_change_as_an_upper_bound_only():
    """The scores' change reads dq . k aligned (Theta(1)); at the first step no training has aligned them, so it is
    an upper bound above the independent reading's change. That reading is no floor: the change rests on an unattained
    claim above its attained part, which may cancel it (`bound_types.change_type`); the measured slope conforms."""
    derivation, result = _measured()
    independent = reading(derivation, first_step_reading(derivation, SGD)[0],
                          activation_alignment=Coherence.INDEPENDENT)
    checks = {(c.quantity, c.name): c for c in result["width"]}
    level = ERROR_RATE / n_tests(result["width"])
    for name in SCORES:
        check = checks["delta", name]
        assert change_type(derivation, name).floor("width") is None and check.floor is None, check
        assert check.bound.side == UPPER, check
        assert engine_slope(independent.delta[name], "width", result.ratios["width"]) < check.engine, check
        assert check.failure(SMALL_SIZES, level) is None, check


def test_a_first_step_moves_a_gradient_linear_weights_own_output_at_its_step_one_update():
    """W_q's and W_k's first SGD step is sized by their init-scale gradient, below the training-scale one their lr is
    set for: their own change is read at that update and conforms; read at the trained update it fails."""
    derivation, result = _measured()
    checks = {(c.quantity, c.name): c for c in result["width"]}
    level = ERROR_RATE / n_tests(result["width"])
    ratios = result.ratios["width"]
    updates = first_updates(derivation, SGD)
    for name in ("q.weight", "k.weight"):
        uses = [op.output.name for op in param_uses(derivation.graph, name)]
        first, trained = (engine_slope(own_change(derivation, name, "width", uses, scales), "width", ratios)
                          for scales in (updates, None))
        check = checks["own", name]
        assert check.engine == first < trained, check
        assert check.failure(SMALL_SIZES, level) is None, check
        assert replace(check, engine=trained).failure(SMALL_SIZES, level) is not None, check


def _zero_head_mlp(width):
    """zoo.MLP with a zero-init readout (fc1, fc2 get no gradient at step 1) and a frozen fc1 bias."""
    model = zoo.MLP(width)
    nn.init.zeros_(model.head.weight)
    model.fc1.bias.requires_grad_(False)
    return model


def _mlp_example(model):
    return (torch.randn(4, 32),)


@cache
def _graph(build, example, widths, layouts):
    return trace(build, example, widths, dict(layouts)).graph


@pytest.mark.parametrize("optimizer", (SGD, ADAM), ids=lambda o: o.name)
@pytest.mark.parametrize("build, example, widths, layouts", (
    (zoo.MLP, _mlp_example, (16, 32), {"x": "BF"}),
    (lambda width: zoo.GPT(width, n_layer=2, block_size=8), lambda model: (torch.randint(0, 64, (2, 8)),), (32, 64),
     {"idx": "BT"})), ids=("mlp", "gpt"))
def test_a_first_step_keeps_changes_with_no_unbuilt_activation_sum_two_sided(build, example, widths, layouts,
                                                                             optimizer):
    """A two-layer MLP (W2 dh is aligned at step 1 through W2^T g) and the zoo GPT (scores over a fixed head size)
    read no activation sum aligned through an unbuilt gradient: no first-step change is bounded by it."""
    d = derive_for(_graph(build, example, widths, tuple(layouts.items())), optimizer)
    assert not [k for k, b in bounds(d, d, "width", optimizer).items()
                if b.stated is ACTIVATION_ALIGNMENT or b.side == UNDETERMINED]


class BiasedScores(nn.Module):
    """`Attention` whose scores get a learned position bias, whose own step moves the biased scores by Theta(1)."""

    def __init__(self, width, heads=2):
        super().__init__()
        self.heads = heads
        self.embed, self.head = nn.Embedding(32, width), nn.Linear(width, 32, bias=False)
        self.q, self.k, self.v, self.o = (nn.Linear(width, width, bias=False) for _ in range(4))
        self.bias = nn.Parameter(torch.randn(8, 8))

    def forward(self, tokens):
        x = self.embed(tokens)
        B, T, C = x.shape
        q, k, v = (m(x).view(B, T, self.heads, C // self.heads).transpose(1, 2) for m in (self.q, self.k, self.v))
        y = torch.softmax(q @ k.transpose(-2, -1) / (C // self.heads) ** 0.5 + self.bias, -1) @ v
        return self.head(x + self.o(y.transpose(1, 2).contiguous().view(B, T, C)))


def test_a_change_another_term_leads_stays_two_sided_downstream_of_an_unbuilt_sum():
    """Only the unbuilt q . k sum is re-read independently: its own output is bounded, while the biased scores and
    their softmax, led by the bias's own step, keep two-sided checks."""
    graph = trace(BiasedScores, EXAMPLE, (8, 16), {"tokens": "BT"}).graph
    d = derive_for(graph, SGD)
    found = {name for (_, name), b in bounds(d, d, "width", SGD).items() if b.stated is ACTIVATION_ALIGNMENT}
    kinds = {name: t.producer.kind for name, t in graph.tensors.items() if t.producer is not None}
    assert {kinds[name] for name in found} == {"contract"}, found
    assert {"score_bias", "softmax"} <= {kind for name, kind in kinds.items() if name not in found}


@pytest.mark.parametrize("optimizer", (SGD, ADAM), ids=lambda o: o.name)
def test_first_updates_reads_the_step_one_update_and_refuses_a_later_onset(optimizer):
    """Off attention: the readout steps at its steady update at step 1 (a no-op), the frozen bias keeps its scales,
    and fc1 / fc2, whose first gradient comes after the zero readout's first step, do not step at step 1 and refuse a
    first-step own change."""
    d = derive_for(_graph(_zero_head_mlp, _mlp_example, (16, 32), (("x", "BF"),)), optimizer)
    assert orders(d, optimizer).update[0]["head.weight"] == d.scales["head.weight"].mu
    first = first_updates(d, optimizer)
    for name in ("head.weight", "fc1.bias"):
        assert first[name] == d.scales[name], name
    rules = parameterize(d, optimizer)
    for name in ("fc1.weight", "fc2.weight"):
        assert first[name].mu is None, name
        refused = first_scales(d, name, optimizer, rules[name].multiplier, None, Mono())
        assert isinstance(refused, Undetermined) and "no update at step 1" in str(refused), refused


def _fresh():
    """`_attention`'s derivation with an empty memo, so a patched reading is read again."""
    return replace(_attention()[1])


@pytest.mark.parametrize("patched, reason", (("step_one_orders", "step-1 gradients are not derived"),
                                             ("reading", "independent reading is not derived")))
def test_an_unread_first_step_alignment_leaves_the_rows_it_reaches_undetermined(monkeypatch, patched, reason):
    import tensor_engine.bounds as module

    def refuse(*args, **kwargs):
        raise DerivationError("planted")
    d = _fresh()
    monkeypatch.setattr(module, patched, refuse)
    found = bounds(d, d, "width", SGD)
    for name in SCORES:
        assert found["delta", name].side == UNDETERMINED and reason in found["delta", name].why, found["delta", name]


def _rows(d):
    """Synthetic per-seed RMS at ratios 1, 2, 4 for every change row and the class rows of W_q."""
    keys = [("delta", name) for name, m in d.delta.items() if m is not None]
    keys += [(quantity, "q.weight") for quantity in CLASS_QUANTITIES]
    return {r: {key: (1.0 / r, 1.1 / r) for key in keys} for r in (1, 2, 4)}


@pytest.mark.parametrize("first_step", (SGD, None), ids=("same counts", "counts differing"))
def test_a_first_steps_unread_change_leaves_its_change_and_class_rows_undetermined(monkeypatch, first_step):
    """A step 1 whose step-1 reading refuses compares no change or class row, at the derivation's use counts or not:
    the step-1 orders are exponents in every count, so differing counts still read them."""
    reason = "first step's change does not evaluate"
    import tensor_engine.validate as validate

    def refuse(*args, **kwargs):
        raise DerivationError("planted")
    d = _fresh()
    monkeypatch.setattr(validate, "first_step_reading", refuse)
    checks = validate._checks(d.graph, d, None, "width", (1, 2, 4), _rows(d), d.assumptions.gradient_scale,
                              validate.Executed(tuple(np.log([1, 2, 4])), first_step, True, stepped=SGD, probed=SGD,
                                                probed_first=first_step),
                              step=1)
    assert checks and all(math.isnan(c.engine) and reason in c.undetermined for c in checks), checks


def test_opposite_sides_merge_to_undetermined_along_an_axis():
    upper, lower = Bound(UPPER, "aligned"), Bound(LOWER, "lifted")
    assert _merged(("delta", "y"), upper, lower, "width").side == UNDETERMINED
    with pytest.raises(DerivationError, match="both sides"):
        _merged(("delta", "y"), upper, lower)


def test_an_axis_merge_keeps_a_lifted_upper_bounds_own_floor():
    """A typed upper bound already merged with a raising lift keeps its floor (or none) against a floored one; a raw
    lift, which has none of its own, keeps the other's."""
    low, high = Mono.of(width=-1), Mono.of(width=Fraction(-1, 2))
    key, lift = ("delta", "y"), Bound(LOWER, "lifted", lift=Fraction(1))
    for own in (None, low):
        lifted = _merged(key, Bound(UPPER, "typed", floor=own), lift)
        merged = _merged(key, lifted, Bound(UPPER, "unbuilt", floor=high), "width")
        assert (merged.side, merged.lift, merged.floor) == (UPPER, Fraction(1), own)
    assert _merged(key, lift, Bound(UPPER, "unbuilt", floor=high), "width").floor == high


def test_own_refuses_a_leading_use_whose_bound_is_undetermined(monkeypatch):
    import tensor_engine.validate as validate
    d = _fresh()
    (use,) = [op.output.name for op in param_uses(d.graph, "q.weight")]
    real = validate.bounds
    monkeypatch.setattr(validate, "bounds", lambda *args: {**real(*args), ("delta", use): Bound(UNDETERMINED, "x")})
    with pytest.raises(DerivationError, match="undetermined"):
        own_bounded(d, "q.weight", "width", (1, 2, 4), SGD, executed=validate.Executed((), None, True))


def test_the_module_loss_drops_minus_infinity_entries_and_propagates_nan():
    """The probe of a boundary declaring no objective law (`_HeldObjective`): a -inf entry carries no loss."""
    roles = ("batch", "pos", "feat")
    x = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
    masked = torch.where(torch.arange(4) == 1, float("-inf"), x)
    probe = _HeldObjective(SimpleNamespace(objectives={"y": SimpleNamespace(law=None)}), "y", 1.0, 0)
    loss = probe(masked, 1, 2)
    loss.backward()
    expected = (torch.where(torch.arange(4) == 1, 0, x) * _cotangent(x.shape, roles, 0)).sum()
    assert torch.isfinite(loss) and torch.allclose(loss, expected)
    assert (x.grad[..., 1] == 0).all() and (x.grad[..., 0] != 0).all()
    assert torch.isnan(probe(x.detach().index_fill(2, torch.tensor([2]), math.nan), 1, 2))
