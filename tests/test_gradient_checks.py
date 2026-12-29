"""The checks reading a seed's backward (`validate.GradientPass`): `dense_gradient_support` checks
`assumptions.DENSE_GRADIENT_SUPPORT`, `bounded_radial_share` checks `assumptions.BOUNDED_RADIAL_SHARE`. Each confirms the
default models, refutes exactly the sites a structural zero or a magnitude-only consumer breaks (on the shipped model
and on a user's module), and stays inside its null: chance zeros are never refuted, an exactly radial gradient sits
below its rounding floor and a random one far above it."""
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np
import pytest
import torch
from scipy.special import betainc
from torch import nn

from tensor_engine import ADAM, derive, derive_for, parameterize, validate
from tensor_engine.assumptions import (BOUNDED_RADIAL_SHARE, BOUNDED_RADIAL_SHARE_BEYOND_SAMPLE,
                                       DENSE_GRADIENT_SUPPORT, Rung)
from tensor_engine.frontend import trace
from tensor_engine.graph import Graph
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.model_zoo.models import deep_transformer, mlp, readout_into_stack, transformer
from tensor_engine.primitives import of
from tensor_engine.validate import (ERROR_RATE, ShippedModel, Use, UserModule, _chance_tail, _deciding,
                                    bounded_radial_share, dense_gradient_support, radial_floor)
from tests.test_liveness import FUSED, fused_attention_graph

SEEDS = 3
TRANSFORMER = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 16}
MLP = {"in": 16, "hidden": 32, "out": 8}
_LIVE = validate._live     # the real liveness run, wrapped by `claims_one_dead`
FUSED_SIZES = {"in": 8, "d": 4, "out": 4, **FUSED}
DEFAULTS = [(lambda: transformer(qk_norm=True, glu=True), None),
            (lambda: deep_transformer(modern=True, tied=True), {"stream": 2}),
            (lambda: deep_transformer(stream="normalized"), {"stream": 2})]
DEFAULT_IDS = ["transformer_qk_glu", "modern_tied", "normalized"]


def test_both_are_checked_and_their_remainders_are_stated_beside_them():
    for checked in (DENSE_GRADIENT_SUPPORT, BOUNDED_RADIAL_SHARE):
        assert checked.rung is Rung.CHECKABLE and checked.remainder.rung is Rung.STATED
    d = derive(deep_transformer(modern=True))
    names = [s.name for s in d.stated]
    assert BOUNDED_RADIAL_SHARE.name in names and BOUNDED_RADIAL_SHARE_BEYOND_SAMPLE.name in names
    assert all(DENSE_GRADIENT_SUPPORT.remainder in items for items in d.param_stated.values()
               if DENSE_GRADIENT_SUPPORT in items)


@dataclass(frozen=True)
class Edited(ShippedModel):
    """The shipped model with ``edit`` applied to each seed's parameters before its pass."""
    edit: Callable = lambda model: None

    def _taped(self, seed, run, dtype=None):
        def edited(model, inputs):
            with torch.no_grad():
                self.edit(model)
            run(model, inputs)
        return super()._taped(seed, edited, dtype)


def _shipped(graph, base, depth=None, **kwargs):
    return Edited(derive_for(graph, ADAM), ADAM, base, depth, **kwargs)


@pytest.mark.parametrize("graph, depth", DEFAULTS, ids=DEFAULT_IDS)
def test_the_default_models_confirm_both(graph, depth):
    """Law-free: on undeclared inputs a witness still confirms (no site is unmeasured for its law)."""
    model = _shipped(graph(), TRANSFORMER, depth)
    support = dense_gradient_support(model, seeds=SEEDS)
    assert support.confirmed and all(margins == (1.0,) for margins in support.margins.values())
    radial = bounded_radial_share(model, seeds=SEEDS)
    assert radial.confirmed and all(len(margins) == SEEDS for margins in radial.margins.values())


def _dense_mlp(act: str = "tanh", radial: bool = False) -> Graph:
    """Dense x -> W_in -> act (or an RMS norm with ``radial``, then its square) -> W_out."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in, encoding="dense"), n, "W_in")
    h = g.mul(y := g.norm(h, "norm"), y, "square") if radial else g.act(h, act, name="h")
    g.loss(g.linear(h, d_out, "W_out"), CROSS_ENTROPY)
    return g


def _hidden_side(model, name: str) -> int:
    """The axis of parameter ``name``'s stored copy along the hidden width."""
    (p,) = [p for key, p in model.params.items() if key.startswith(f"{name}__")]
    return p.shape.index(MLP["hidden"])


def _zero_hidden_unit(model):
    """W_out reads hidden unit 0 with a zero weight: W_in's row of that unit meets a zero backward."""
    model.params["W_out__0"].select(_hidden_side(model, "W_out"), 0).zero_()


def test_a_structurally_zero_backward_is_refuted_exactly_there():
    """A fused qkv bias: its key slice moves every score of a row alike, which softmax removes, so its gradient is zero
    at every seed and liveness's invariance pass proves it dead: refuted, on the bias alone."""
    found = dense_gradient_support(_shipped(fused_attention_graph(), FUSED_SIZES), seeds=SEEDS)
    assert found.refuted == ("b_qkv",) and not found.partial and not found.unmeasured
    third = FUSED_SIZES["fused"] // 3
    assert found.margins["b_qkv"] == (1 - third / FUSED_SIZES["fused"],)
    assert found.failures["b_qkv"].startswith(f"{third} of {FUSED_SIZES['fused']} required coordinates")
    assert f"liveness proves {third} of {FUSED_SIZES['fused']} coordinates dead" in found.failures["b_qkv"]
    assert found.failures["b_qkv"].endswith("is invariant to its changes); assumes: exact cancellation")


def test_a_structural_zero_refutes_without_assuming_exact_cancellation():
    """A fused bias's unread fourth part (the loss reads the keys too, so no part cancels) is dead by structure alone:
    refuted on a proof that rests on no exact arithmetic."""
    found = dense_gradient_support(_shipped(fused_attention_graph(key_readout=True, parts=4),
                                            {**FUSED_SIZES, "fused": 16}), seeds=SEEDS)
    assert "b_qkv" in found.refuted and "liveness proves 4 of 16 coordinates dead" in found.failures["b_qkv"]
    assert "invariant" not in found.failures["b_qkv"] and "assumes" not in found.failures["b_qkv"]


def claims_one_dead(model, inputs):
    """`validate._live` claiming a coordinate of a live W_in hidden unit (the last) dead; unit 0's row is zero."""
    live = _LIVE(model, inputs)
    params = {key: mask.clone() for key, mask in live.params.items()}
    for key, mask in params.items():
        mask.view(-1)[-1] &= not key.startswith("W_in")
    return replace(live, params=params)


def test_a_proof_the_seeds_contradict_raises(monkeypatch):
    """A coordinate liveness claims dead but a seed witnesses nonzero is a bug in one of the two, never a reading."""
    monkeypatch.setattr(validate, "_live", claims_one_dead)
    with pytest.raises(AssertionError, match="W_in: the seeds witness nonzero coordinates liveness proves dead"):
        dense_gradient_support(_shipped(_dense_mlp(), MLP, edit=_zero_hidden_unit), seeds=SEEDS)


def test_a_zero_the_graph_does_not_make_stays_partial():
    """W_out reads hidden unit 0 with a weight the init sets to 0 at every seed: W_in's row of that unit is zero at
    every seed, but no proof from the graph backs it (the zero is the init's value), so the premise is partial."""
    clean = dense_gradient_support(_shipped(_dense_mlp(), MLP), seeds=SEEDS)
    found = dense_gradient_support(_shipped(_dense_mlp(), MLP, edit=_zero_hidden_unit), seeds=SEEDS)
    assert clean.confirmed and not found.refuted and found.partial.keys() == {"W_in"} and not found.unmeasured
    assert found.margins["W_in"] == (1.0,)
    assert found.partial["W_in"].startswith(f"{MLP['in']} of {MLP['in'] * MLP['hidden']} required coordinates")
    assert "drawn inputs" in found.partial["W_in"] and found.partial["W_in"].endswith("not proved dead (liveness)")


def test_chance_zeros_stay_partial_until_the_seeds_decide_them():
    """A ReLU after a lookup gates each (unit, id) by its init weight's sign: exact zeros at rate 1/2 per seed, never
    structural. Three seeds leave some coordinates zero within chance (partial, naming more seeds that decide); read
    at the seeds named, none is ever refuted, until every one is witnessed."""
    model = _shipped(mlp(1), {"in": 16, "hidden": 16, "out": 8})
    found, seeds = dense_gradient_support(model, seeds=SEEDS), SEEDS
    assert found.partial.keys() == {"W_in"}
    while not found.confirmed:
        assert not found.refuted and found.partial.keys() == {"W_in"}
        decide = int(found.partial["W_in"].split("; ")[-1].removesuffix(" seeds decide"))
        assert seeds < decide <= 64
        found, seeds = dense_gradient_support(model, seeds=decide), decide


def test_chance_is_the_tail_of_as_many_zeros_not_their_expected_count():
    """Expected chance zeros n p^s = 0.5 make one zero chance-like (tail ~0.39) but eight far beyond it (~1e-6)."""
    reads = np.full(500, SEEDS)
    rate = 1e-3 ** (1 / SEEDS)
    assert _chance_tail(reads, rate, 1) == pytest.approx(1 - (1 - 1e-3) ** 500)
    assert _chance_tail(reads, rate, 8) < ERROR_RATE / 1000
    assert _deciding(500, 1, 1.0, ERROR_RATE, SEEDS) == "no number of seeds decides"


def test_the_default_transformer_has_no_chance_zeros():
    """The null rate the refutations are calibrated against, at the operating point: no exact zero at any seed."""
    model = _shipped(transformer(), TRANSFORMER)
    dense = [name for name, r in model.derivation.params.items() if r.geometry.gradient_support == "full"]
    assert dense
    for seed in range(SEEDS):
        for name, stored in model.gradients([], dense, seed).stored.items():
            assert all(bool((leaf.grad != 0).all()) for _, leaf in stored), name


def _columns_equal(model):
    """W_out reads every hidden entry with the same weights: its logits read the square's sum, the norm's magnitude."""
    w = model.params["W_out__0"]
    side = _hidden_side(model, "W_out")
    w.copy_(w.select(side, 0).unsqueeze(side).expand_as(w))


def test_a_magnitude_only_consumer_is_refuted_and_a_direction_read_confirms():
    clean = bounded_radial_share(_shipped(_dense_mlp(radial=True), MLP), seeds=SEEDS)
    radial = bounded_radial_share(_shipped(_dense_mlp(radial=True), MLP, edit=_columns_equal), seeds=SEEDS)
    assert clean.confirmed and min(clean.margins["norm"]) > 1e6
    assert radial.refuted == ("norm",) and max(radial.margins["norm"]) < 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("entries", [2, 16, 1024])
def test_an_exactly_radial_gradient_sits_below_its_floor(dtype, entries):
    """The null of the failure: u = c x per row, formed and recorded in ``dtype``, read by the norm's own statistic."""
    op = next(op for op in _dense_mlp(radial=True).ops if op.kind == "norm")
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(256, entries, generator=generator, dtype=dtype)
    scale = torch.rsqrt(x.pow(2).mean(-1, keepdim=True)) * torch.randn(256, 1, generator=generator, dtype=dtype)
    use = Use((x,), x * scale, lambda xs: torch.ones_like(xs[0]))
    fraction, n = of(op).tangential_fraction(op, use)
    assert n == entries and float(fraction.max()) < radial_floor(entries, dtype)


@pytest.mark.parametrize("graph, depth", DEFAULTS, ids=DEFAULT_IDS)
def test_a_random_gradient_falls_below_the_floor_with_negligible_chance(graph, depth):
    """For an isotropic u the squared tangential share is Beta((n - 1) / 2, 1 / 2): its chance of a fraction below
    the floor (float32: the larger), summed over a default model's statistics and seeds, stays below the error rate."""
    model = _shipped(graph(), TRANSFORMER, depth)
    d = model.derivation
    ops = [op for op in d.graph.ops if BOUNDED_RADIAL_SHARE in of(op).stated(op, d.assumptions)]
    chance = 0.0
    for op, uses in model.gradients(ops, (), 0).uses.items():
        for use in uses:
            fraction, entries = of(op).tangential_fraction(op, use)
            floor = radial_floor(entries, torch.float32)
            chance += fraction.numel() // entries * betainc((entries - 1) / 2, 0.5, floor ** 2)
    assert ops and chance * SEEDS < ERROR_RATE


class NormMLP(nn.Module):
    """up -> RMS norm -> down, or with ``radial`` the norm's mean square times a vector (a magnitude-only read)."""
    def __init__(self, width, radial=False):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.norm = nn.RMSNorm(width)
        self.radial = radial
        self.down = nn.Linear(1 if radial else width, 8, bias=False)

    def forward(self, x):
        y = self.norm(self.up(x))
        return y.pow(2).mean(-1, keepdim=True) * self.down.weight[:, 0] if self.radial else self.down(y)


def _module(radial=False, zero_feature=False, declared=False, build=None) -> UserModule:
    def example(model):
        x = torch.randn(8, 16)
        if zero_feature:
            x[:, 0] = 0
        return (x,)
    build = build or (lambda width: NormMLP(width, radial))
    traced = trace(build, example, (16, 32), {"x": "BF"})
    d = derive_for(traced.graph, ADAM)
    return UserModule(build, example, traced, d, parameterize(d, ADAM), inputs_are_data=declared)


def test_a_module_confirms_both():
    clean = _module()
    assert dense_gradient_support(clean, seeds=SEEDS).confirmed
    radial = bounded_radial_share(clean, seeds=SEEDS)
    assert radial.confirmed and min(radial.margins["norm.weight"]) > 1e3


def test_a_zero_input_feature_is_read_on_declared_data_only():
    """Inputs holding an exact zero at every seed: the zero may be the data's, so only declared data is read, and there
    the zero is the data's, not the graph's: partial, never refuted."""
    found = dense_gradient_support(_module(zero_feature=True, declared=True), seeds=SEEDS)
    assert not found.refuted and found.partial.keys() == {"up.weight"} and found.margins["up.weight"] == (1.0,)
    assert ("on the module's example inputs, declared data; dense input x holds exact zeros; not proved dead"
            in found.partial["up.weight"])
    undeclared = dense_gradient_support(_module(zero_feature=True), seeds=SEEDS)
    assert not undeclared.margins and set(undeclared.unmeasured) == {"up.weight", "down.weight", "norm.weight"}
    assert all(why.startswith("dense input x holds exact zeros at every seed, and the inputs are not declared data")
               for why in undeclared.unmeasured.values())


class MeanOfNorm(nn.Module):
    """up -> affine-free LayerNorm -> its feature mean (identically 0) beside a skip: up's gradient is analytically
    zero, its float rounding not."""
    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.down = nn.Linear(1, 8, bias=False)
        self.skip = nn.Linear(16, 1, bias=False)

    def forward(self, x):
        return self.down(self.norm(self.up(x)).mean(-1, keepdim=True) + self.skip(x))


def test_an_analytically_zero_gradient_is_no_witness():
    """Its float32 rounding leaves nonzero entries at most coordinates; the float64 pass's are ~2^29 smaller. No
    coordinate is witnessed; the zero is a cancellation (a normalised row's mean) no liveness rule proves: partial."""
    module = _module(build=MeanOfNorm)
    (_, leaf), = module.gradients([], ["up.weight"], 0).stored["up.weight"]
    assert bool((leaf.grad != 0).any())
    found = dense_gradient_support(module, seeds=SEEDS)
    assert not found.refuted and found.partial["up.weight"].startswith("256 of 256 required coordinates zero")
    assert set(found.margins) == {"up.weight", "down.weight", "skip.weight"}


def test_a_module_reading_only_its_norms_magnitude_is_refuted():
    found = bounded_radial_share(_module(radial=True), seeds=SEEDS)
    assert found.refuted == ("norm.weight",) and max(found.margins["norm.weight"]) < 1


class Embedded(nn.Module):
    """An `nn.Embedding` table (a column lookup read from held ids) under a linear head."""
    def __init__(self, width):
        super().__init__()
        self.embed = nn.Embedding(50, width)
        self.head = nn.Linear(width, 8, bias=False)

    def forward(self, idx):
        return self.head(torch.tanh(self.embed(idx)))


def _embedded() -> UserModule:
    def example(model):
        return (torch.randint(0, 50, (4, 5)),)
    traced = trace(Embedded, example, (16, 32), {"idx": "BT"})
    d = derive_for(traced.graph, ADAM)
    return UserModule(Embedded, example, traced, d, parameterize(d, ADAM))


def test_a_use_contributes_its_parameters_gradient():
    """`GradientPass.contribution` over a parameter's uses sums to its stored copies' gradients, on both models and on
    a module's lookup from held ids, through which the table's stated column support is checked."""
    embedded = _embedded()
    for model in (_shipped(deep_transformer(modern=True, tied=True), TRANSFORMER, {"stream": 2}), _module(), embedded):
        d = model.derivation
        params = {op.param.name for op in d.graph.ops if op.param is not None and op.param.trainable}
        ops = [op for op in d.graph.ops if op.param is not None and op.param.name in params]
        found = model.gradients(ops, sorted(params), 0)
        for name in params:
            total = [torch.zeros_like(leaf) for _, leaf in found.stored[name]]
            for op in ops:
                for use in found.uses[op] if op.param.name == name else ():
                    total = [t + g for t, g in zip(total, found.contribution(name, use))]
            for t, (_, leaf) in zip(total, found.stored[name]):
                torch.testing.assert_close(t, leaf.grad, msg=name)
    assert DENSE_GRADIENT_SUPPORT in embedded.derivation.param_stated["embed.weight"]
    assert dense_gradient_support(embedded, seeds=SEEDS).confirmed


def test_a_backward_the_graph_zeroes_at_init_is_unmeasured_not_refuted():
    """A zero-initialised read between a site and the loss: its gradient is zero at init by the graph (`onset`)."""
    model = _shipped(readout_into_stack(), {"a": 32, "b": 32, "f": 64, "in": 8, "out": 8}, {"mid": 2})
    support, radial = dense_gradient_support(model, seeds=1), bounded_radial_share(model, seeds=1)
    assert "`onset`" in support.unmeasured["mid.up"] and not support.refuted
    assert radial.unmeasured["mid.norm"] == "no statistic with a nonzero output gradient executed"
    assert not radial.refuted
