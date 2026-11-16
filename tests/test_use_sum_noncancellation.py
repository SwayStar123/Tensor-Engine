"""`validate.use_sum_noncancellation` checks `assumptions.USE_SUM_NONCANCELLATION` on declared data: its sign-flip
null fires at the level on independent symmetric contributions and not beyond, a coherent shared part confirms and
uses cancelling (alternating or odd zero-mean contributions) refute, on the shipped model and on a user's module;
undeclared data is unmeasured and the remainder is stated beside it."""
import math

import numpy as np
import pytest
import torch
from torch import nn

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.assumptions import (USE_SUM_NONCANCELLATION, USE_SUM_NONCANCELLATION_BEYOND_SAMPLE, DataLaw,
                                       Rung)
from tensor_engine.exponents import Mono
from tensor_engine.frontend import trace
from tensor_engine.graph import Graph
from tensor_engine.validate import (ERROR_RATE, ShippedModel, UserModule, _unit_cotangents, coherence_p_value,
                                    use_sum_noncancellation)

TRIALS = 1000
EXAMPLES, UNITS, ENTRIES = 12, 16, 32       # the operating point: batch 4 x 3 seeds, 16 positions
MLP = {"in": 16, "hidden": 32, "out": 8}


def _grams(rng, shared: float = 0.0) -> list[np.ndarray]:
    """Per example, the Gram matrix of its units: independent Gaussian vectors at unequal scales plus ``shared``
    times one common unit vector (0: sign-symmetric, the null)."""
    common = rng.standard_normal(ENTRIES)
    common /= np.linalg.norm(common)
    out = []
    for _ in range(EXAMPLES):
        v = rng.standard_normal((UNITS, ENTRIES)) / math.sqrt(ENTRIES) * rng.uniform(0.2, 2.0, (UNITS, 1))
        v += shared * common
        out.append(v @ v.T)
    return out


def test_the_assumption_is_checked_and_its_remainder_stated_beside_it():
    assert USE_SUM_NONCANCELLATION.rung is Rung.CHECKABLE
    assert use_sum_noncancellation.checks == (USE_SUM_NONCANCELLATION.name,)
    assert USE_SUM_NONCANCELLATION_BEYOND_SAMPLE.rung is Rung.STATED
    d = derive_for(_dense_mlp("relu"), ADAM)
    assert all(USE_SUM_NONCANCELLATION_BEYOND_SAMPLE in d.param_stated[name] for name in ("W_in", "W_out"))
    assert {USE_SUM_NONCANCELLATION, USE_SUM_NONCANCELLATION_BEYOND_SAMPLE} <= set(d.stated)


def test_the_sign_flip_null_fires_at_the_level_on_independent_symmetric_units():
    """The false confirmation rate under the null of the failure is within three binomial sds of the level (or below
    it: a randomisation test is exact or conservative)."""
    rng = np.random.default_rng(1)
    fired = sum(coherence_p_value(_grams(rng), draws=999) <= ERROR_RATE for _ in range(TRIALS))
    sd = math.sqrt(ERROR_RATE * (1 - ERROR_RATE) / TRIALS)
    assert ERROR_RATE / 2 <= fired / TRIALS <= ERROR_RATE + 3 * sd


def test_a_shared_part_a_fraction_of_one_units_is_detected():
    assert coherence_p_value(_grams(np.random.default_rng(2), shared=0.5)) < ERROR_RATE / 100


def _dense_mlp(act: str) -> Graph:
    """Dense x -> W_in -> act -> W_out, every use counted per position (a count growing along seq)."""
    g = Graph(uses=Mono.of(seq=1))
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    g.loss(g.linear(g.act(g.linear(g.input("x", d_in, encoding="dense"), n, "W_in"), act, name="h"), d_out, "W_out"))
    return g


def _shipped(act: str, declared=True) -> ShippedModel:
    """Positions of i.i.d. symmetric inputs, every target one class: each position's cross-entropy gradient shares
    the mean part 1/V - e_0."""
    return ShippedModel(derive_for(_dense_mlp(act), ADAM), ADAM, MLP, inputs_are_data=declared,
                        data=DataLaw(targets=(1.0,) + (0.0,) * (MLP["out"] - 1)))


def test_a_shared_target_sums_coherently_through_relu_and_cancels_through_tanh():
    """The shared output gradient m reaches W_out as m E[h] and W_in as E[(W_out' m * act'(z)) x]: nonzero through
    ReLU (positive mean, odd-correlated gate), zero through tanh (odd output, even derivative) on symmetric inputs."""
    relu = use_sum_noncancellation(_shipped("relu"))
    assert relu.confirmed and set(relu.margins) == {"W_in", "W_out"}
    tanh = use_sum_noncancellation(_shipped("tanh"))
    assert set(tanh.refuted) == {"W_in", "W_out"} and not tanh.unmeasured


def test_undeclared_data_is_unmeasured():
    found = use_sum_noncancellation(_shipped("relu", declared=False))
    assert not found.margins and dict(found.unmeasured) == {
        name: "inputs and targets are not declared data" for name in ("W_in", "W_out")}


class Net(nn.Module):
    def __init__(self, width, seq):
        super().__init__()
        self.seq = seq
        self.up = nn.Linear(16, width, bias=False)
        self.down = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.down(torch.tanh(self.up(x)))


def _module(positions: str) -> UserModule:
    """``positions``: "repeated" (one input at every position: coherent) or "alternating" (it times (-1)^t: the
    mean loss's constant output gradient makes each position's contribution cancel its neighbour's)."""
    def build(width, seq):
        return Net(width, seq)

    def example(model):
        x = torch.randn(8, 1, 16).expand(8, model.seq, 16)
        signs = torch.tensor([(-1.0) ** t for t in range(model.seq)]).view(1, -1, 1)
        return ((x * signs if positions == "alternating" else x).contiguous(),)
    traced = trace(build, example, None, {"x": "BTF"}, axes={"width": (16, 32), "seq": (8, 16)})
    d = derive_for(traced.graph, ADAM)
    return UserModule(build, example, traced, d, parameterize(d, ADAM), inputs_are_data=True)


@pytest.mark.parametrize("positions, holds", [("repeated", True), ("alternating", False)])
def test_a_module_confirms_repeated_positions_and_refutes_alternating_ones(positions, holds):
    found = use_sum_noncancellation(_module(positions))
    assert set(found.margins) == {"up.weight", "down.weight"} and not found.unmeasured
    assert found.confirmed if holds else set(found.refuted) == {"up.weight", "down.weight"}


def test_the_units_partition_each_use_and_their_contributions_sum_to_the_gradient():
    model = _module("repeated")
    ops = [op for op in model.derivation.graph.ops if op.param is not None]
    found = model.gradients(ops, ["up.weight", "down.weight"], 0)
    for op in ops:
        (use,) = found.uses[op]
        units = _unit_cotangents(op, use)
        assert [len(u) for u in units] == [model.traced.bases["seq"]] * use.grad.shape[0]
        torch.testing.assert_close(sum(c for u in units for c in u), use.grad)
        (total,) = [sum(g for u in units for c in u for g in found.contribution(op.param.name, use, c))]
        ((_, leaf),) = found.stored[op.param.name]
        torch.testing.assert_close(total, leaf.grad)
