"""Third adversarial round on `noncancellation._disjoint_support` (`Reshape.read_region`'s `physical_index` reading)
and on exact fixed sums (`ZeroSum` through a scalar `Scale`), each attempt executed through `GraphModel` in float64:
counterexamples (strict xfails, the reason naming the hole), a guard-passing traced graph that holds, and per claim a
control just outside the guard."""
from fractions import Fraction as F

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, Graph, derive_for
from tensor_engine.exponents import Mono
from tensor_engine.frontend import trace
from tensor_engine.onset import loss_ignored
from tensor_engine.parameterization import parameterize
from tensor_engine.torch_model import GraphModel, Shape
from tests.test_noncancellation_breakit import INIT, h_statement

FIXED_SUM = "exact fixed sum"


# ----- disjoint support ------------------------------------------------------------------------------------------
def permuted_reads(recorded: bool) -> Graph:
    """h = W x on (mid, k) (mid of 2, k of 4), permuted to execute as (k, mid) (``recorded``: directly, its layout
    recorded; else after a slice, which drops the record). p is read by a select of k's second half and by entry 1 of
    its last executed axis (`physical_index`, as the frontend's unbind records it), each through one shared readout.
    Executed both read mid entry 1 at every k: the same coordinates."""
    g = Graph()
    mid, k = g.dim("mid", base_size=2), g.dim("k", base_size=4)
    h = g.linear(g.input("x", g.dim("in", width=1), encoding="dense"), (mid, k), "h")
    source = h if recorded else g.slice(h, (mid, k), "s")
    p = g.reshape(source, (mid, k), "p", order=(0, 1, 3, 2))
    kk, out = g.dim("kk", base_size=4), g.dim("out")
    a = g.slice(p, (kk,), "part_a", select={1: (F(1, 2), F(1))})
    b = g.slice(p, (kk,), "part_b")
    b.producer.attrs["physical_index"] = (-1, 1)
    g.loss(g.linear(a, out, "y_a"))
    g.loss(g.linear(b, out, "y_b", shared="y_a"))
    return g


def permuted_parts(g: Graph, d) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """p's gradient and the two reads' contributions at init, width 2, the loss seeding y_b with y_a's seed negated."""
    torch.manual_seed(0)
    model = GraphModel(g, d, parameterize(d, ADAM), Shape({"in": 6, "mid": 2, "k": 4, "kk": 4, "out": 3},
                                                          {"width": 2}, {})).double()
    (y_a, y_b), recorded = model(None, record=True, retain_grad=True,
                                 inputs={"x": torch.randn(2, 5, 12, dtype=torch.double)})
    s = torch.randn_like(y_a)
    ((y_a * s).sum() - (y_b * s).sum()).backward(retain_graph=True)
    p = recorded["p"][0]
    total = p.grad.clone()
    parts = [torch.autograd.grad(recorded[n][0], p, recorded[n][0].grad, retain_graph=True)[0]
             for n in ("part_a", "part_b")]
    return total, parts


@pytest.mark.parametrize("recorded", [False, True])
def test_the_permuted_reads_cancel_executed(recorded):
    """The measurement alone: the two reads' contributions are one nonzero tensor up to sign, so p's gradient is 0."""
    g = permuted_reads(recorded)
    total, (a, b) = permuted_parts(g, derive_for(g, ADAM))
    assert bool(a.any()) and torch.equal(a, -b) and not bool(total.any())


@pytest.mark.xfail(strict=True, reason="`_index_region` reads an unrecorded layout as the dims at the trailing axes, "
                                       "but after a permutation the executed last axis is mid (2), not k (4): it keys "
                                       "entry 1 as k's [1/4, 1/2), disjoint from the select's [1/2, 1), while both "
                                       "execute mid entry 1, so p is certified and its gradient cancels to 0")
def test_an_index_on_an_unrecorded_permuted_layout_is_not_certified():
    g = permuted_reads(False)
    d = derive_for(g, ADAM)
    assert ("grad", "p") not in d.noncancelled and h_statement(d)


def test_support_control_an_index_on_the_recorded_layout_stays_stated():
    """Just outside the guard: the same reads on the recorded layout key entry 1 of mid as [1/2, 1), which meets the
    select's: no certificate, h's statement stays (and executed it cancels: `test_the_permuted_reads_cancel_executed`)."""
    d = derive_for(permuted_reads(True), ADAM)
    assert ("grad", "p") not in d.noncancelled and h_statement(d)


class Quarters(nn.Module):
    """h = W x read by its first and last quarter (`split`), through one readout, the second subtracted."""

    def __init__(self, width: int):
        super().__init__()
        self.h, self.r = nn.Linear(6, 4 * width), nn.Linear(width, 3)

    def forward(self, x):
        parts = self.h(x).split(self.r.in_features, -1)
        return self.r(parts[0]) - self.r(parts[3])


def test_a_traced_split_is_certified_and_disjoint_executed():
    """Guard passed and sound through the frontend: the traced quarters are certified, and executed their
    contributions never meet while each is nonzero (so the subtracted shared readout cannot cancel them)."""
    traced = trace(Quarters, lambda model: (torch.randn(2, 4, 6),), (8, 16), {"x": "BTF"})
    g = traced.graph
    d = derive_for(g, ADAM)
    (name,) = [t for q, t in d.noncancelled if q == "grad"]
    readers = [op.output.name for op in g.ops if g.tensors[name] in op.inputs]
    torch.manual_seed(0)
    model = GraphModel(g, d, parameterize(d, ADAM),
                       Shape(traced.base_sizes, traced.ratios({"width": 16}), {}), {}).double()
    (y,), recorded = model(None, record=True, retain_grad=True, inputs={"x": torch.randn(2, 4, 6, dtype=torch.double)})
    (y * torch.randn_like(y)).sum().backward(retain_graph=True)
    h = recorded[name][0]
    total = h.grad.clone()          # before the per-reader passes, whose retained gradients add to it
    a, b = (torch.autograd.grad(recorded[n][0], h, recorded[n][0].grad, retain_graph=True)[0] for n in readers)
    assert len(readers) == 2 and bool(a.any()) and bool(b.any()) and not bool((a * b).any())
    assert torch.allclose(a + b, total)


# ----- exact fixed sums ------------------------------------------------------------------------------------------
def renormalised_beside_readout(scaled: bool) -> Graph:
    """h = W1 x read by W (y on (k, j, mid), a gainless LayerNorm over mid, ``scaled``: then times 3, averaged over mid,
    then an RMS norm over j with eps 1e-40) and by a readout. The engine drops W's contribution to h's gradient (the
    mean is a structural zero), which W1's coefficients then rest on."""
    g = Graph()
    k, j, mid = g.dim("k", base_size=2), g.dim("j", base_size=3), g.dim("mid", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("hid", width=1), "W1")
    z = g.norm(g.linear(h, (k, j, mid), "W"), "z", gain=False, kind="layer", over=(mid,))
    if scaled:
        z = g.scale(z, Mono(), "c", base_factor=3.0)
    m = g.feature_reduce(z, (mid,), (k, j), "m", "mean", (-1,), False)
    g.loss(g.norm(m, "r", gain=False, kind="rms", over=(j,), eps=1e-40))
    g.loss(g.linear(h, g.dim("out"), "readout"))
    return g


def rests_on_fixed_sum(d, param: str) -> bool:
    """Whether the derivation states the fixed-sum reading globally or for ``param``."""
    return any(s.name == FIXED_SUM for s in (*d.stated, *d.param_stated.get(param, ())))


@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("width", [1, 4, 16])
def test_the_dropped_contribution_reads_h_executed(scaled, width):
    """The measurement alone: W's contribution to h's gradient, which the engine reads as 0, is executed within a
    factor 100 of the readout's (it is the renormalised rounding residue `exact fixed sum` names)."""
    g = renormalised_beside_readout(scaled)
    d = derive_for(g, ADAM, INIT)
    assert "W" in loss_ignored(g) and d.params["W1"].param.trainable
    torch.manual_seed(width)
    model = GraphModel(g, d, parameterize(d, ADAM), Shape({"in": 6, "mid": 8, "hid": 8, "k": 2, "j": 3, "out": 3},
                                                          {"width": width}, {})).double()
    (r, readout), recorded = model(None, record=True, retain_grad=True,
                                   inputs={"x": torch.randn(2, 5, 6, dtype=torch.double)})
    ((r * torch.randn_like(r)).sum() + (readout * torch.randn_like(readout)).sum()).backward(retain_graph=True)
    h = recorded["W1"][0]
    dropped, kept = (torch.autograd.grad(recorded[n][0], h, recorded[n][0].grad, retain_graph=True)[0]
                     for n in ("W", "readout"))
    assert float(dropped.norm()) > 1e-2 * float(kept.norm()) > 0


def test_fixed_sum_control_a_direct_mean_states_the_reading_for_w1():
    """The direct read (no scalar between the norm and the mean): the reading is stated globally, covering W1."""
    assert rests_on_fixed_sum(derive_for(renormalised_beside_readout(False), ADAM, INIT), "W1")


@pytest.mark.xfail(strict=True, reason="through a scalar Scale the fixed-sum reading reaches only the unstepped W's "
                                       "reliance (`Derivation.unstepped`): neither the global statements nor W1's "
                                       "state it, yet W1's coefficients drop W's contribution to h's gradient, "
                                       "executed as large as the readout's")
def test_a_scaled_mean_states_the_reading_for_the_stepped_upstream_parameter():
    d = derive_for(renormalised_beside_readout(True), ADAM, INIT)
    assert FIXED_SUM in {s.name for s in d.unstepped["W"]}
    assert rests_on_fixed_sum(d, "W1")
