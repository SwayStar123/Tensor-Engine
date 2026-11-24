"""Exact reads of the base build at init: `premise_checks.fixed_norm_group_entries` (an undeclared fixed norm group's
executed entries), `premise_checks.buffers_coincide` (per-layer buffers equal in every block) and
`premise_checks.unreached_parameter` (no returned tensor reads the parameter). Each confirms on its default models,
refutes exactly the planted site and leaves unmeasured what it cannot read. No statistic: the reads are exact, so no
null."""
import pytest
import torch
from torch import nn

from tensor_engine import ADAM, BufferFamily, derive_for, parameterize
from tensor_engine.assumptions import FIXED_NORM_GROUP_ENTRIES, UNREACHED_PARAMETER, Rung
from tensor_engine.exponents import Mono
from tensor_engine.frontend import trace
from tensor_engine.graph import Graph
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.torch_model import GraphModel
from tensor_engine.premise_checks import buffers_coincide, fixed_norm_group_entries, unreached_parameter
from tensor_engine.solve import BUFFERS_COINCIDE
from tensor_engine.validate import ShippedModel, UserModule

TRANSFORMER = {"vocab": 64, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 86}


def test_the_checked_statements_carry_their_checks_and_remainders():
    assert FIXED_NORM_GROUP_ENTRIES.rung is Rung.CHECKABLE and UNREACHED_PARAMETER.rung is Rung.CHECKABLE
    coincide = next(s for s in derive_for(buffered_graph(), ADAM).stated if s.check == BUFFERS_COINCIDE)
    assert buffers_coincide.check == BUFFERS_COINCIDE
    assert coincide.rung is Rung.CHECKABLE and coincide.remainder.rung is Rung.STATED


# ----- fixed norm group entries ----------------------------------------------------------------------------------

def undeclared_group_graph(kind: str) -> Graph:
    """A norm over a fixed dim "d" of undeclared extent: the backward reads it as holding enough entries."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("din", base_size=8), encoding="dense"), g.dim("d"), "embed.weight")
    g.loss(g.linear(g.norm(h, "norm", gain=False, kind=kind), g.dim("one", base_size=1), "head.weight"))
    return g


@pytest.mark.parametrize("kind, needed", [("rms", 2), ("l2", 2), ("layer", 3)])
def test_the_group_check_refutes_exactly_below_the_entries_the_backward_reads(kind, needed):
    d = derive_for(undeclared_group_graph(kind), ADAM)
    for size in (1, needed - 1, needed, needed + 5):
        found = fixed_norm_group_entries(ShippedModel(d, ADAM, {"d": size}, {}))
        assert found.margins == {"norm": (size / needed,)} and not found.unmeasured
        assert found.refuted == (() if size >= needed else ("norm",)) and found.confirmed is (size >= needed)


def test_the_group_check_confirms_the_transformer_s_head_norms():
    d = derive_for(deep_transformer(modern=True), ADAM)
    assert FIXED_NORM_GROUP_ENTRIES in d.stated
    found = fixed_norm_group_entries(ShippedModel(d, ADAM, TRANSFORMER, {"stream": 2}, batch=2, seq=8))
    assert set(found.margins) == {"q_norm", "k_norm"} and found.confirmed
    assert all(m == TRANSFORMER["head_dim"] / 2 for ms in found.margins.values() for m in ms)


def test_a_declared_group_states_nothing_and_reads_nothing():
    g = Graph()
    h = g.linear(g.input("x", g.dim("din", base_size=8), encoding="dense"), g.dim("d", base_size=4), "embed.weight")
    g.loss(g.linear(g.norm(h, "norm", gain=False), g.dim("one", base_size=1), "head.weight"))
    d = derive_for(g, ADAM)
    found = fixed_norm_group_entries(ShippedModel(d, ADAM))
    assert FIXED_NORM_GROUP_ENTRIES not in d.stated and not found.margins and not found.unmeasured


def test_an_unbuilt_base_leaves_the_group_unmeasured():
    found = fixed_norm_group_entries(ShippedModel(derive_for(undeclared_group_graph("rms"), ADAM), ADAM))
    assert not found.margins and "no base size for d" in found.unmeasured["norm"]


# ----- per-layer buffers coincide --------------------------------------------------------------------------------

def buffered_graph(family: BufferFamily | None = None) -> Graph:
    """A parameter-free write shifted by a per-layer fixed buffer (`GraphModel.fixed_buffer`): read as coinciding over
    blocks, a coherent sum over depth, attained where ln_f divides by it."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "stream", depth=Mono.of(depth=1))
    w = g.offset(g.norm(g.input("c", d, encoding="dense"), "c_norm", gain=False), "c_shift", table="shift")
    w.producer.attrs.update(buffer="shift", buffer_axis=-1, **({} if family is None else {"buffer_family": family}))
    g.loss(g.linear(g.norm(g.residual(h, w, "res_c", scale=Mono.of(depth=-1)), "ln_f"), g.dim("out"), "W_out"))
    return g


BUFFERED_BASE = {"d": 16, "in": 8, "out": 4}
ONES = BufferFamily("one in every coordinate", lambda op, ctx: torch.ones(ctx.size(op.inputs[0].dims[-1])))


def _shipped_buffers(family, depth: int = 3):
    return ShippedModel(derive_for(buffered_graph(family), ADAM), ADAM, BUFFERED_BASE, {"stream": depth})


def test_a_declared_family_s_buffers_coincide_and_an_unloaded_buffer_is_unmeasured():
    found = buffers_coincide(_shipped_buffers(ONES))
    assert found.margins == {"res_c": (float("inf"),)} and found.confirmed
    unloaded = buffers_coincide(_shipped_buffers(None))
    assert not unloaded.margins and "has not been loaded" in unloaded.unmeasured["res_c"]
    single = buffers_coincide(_shipped_buffers(ONES, depth=1))
    assert "no two to compare" in single.unmeasured["res_c"]


def test_layer_dependent_buffers_refute_the_update_they_feed(monkeypatch):
    executed = GraphModel.fixed_buffer
    monkeypatch.setattr(GraphModel, "fixed_buffer", lambda self, name, layer: executed(self, name, layer) + layer)
    found = buffers_coincide(_shipped_buffers(ONES))
    assert found.refuted == ("res_c",) and found.margins["res_c"][0] < 1


class ShiftedBlock(nn.Module):
    def __init__(self, width, values):
        super().__init__()
        self.register_buffer("shift", values(width))
        self.cnorm = nn.RMSNorm(width, elementwise_affine=False)
        self.hnorm = nn.RMSNorm(width)
        self.mlp = nn.Linear(width, width, bias=False)

    def forward(self, h, c, gate):
        h = h + self.mlp(self.hnorm(h))
        return h + gate * (self.cnorm(c) + self.shift)     # the same write in every block but for its buffer


class Shifted(nn.Module):
    def __init__(self, width, depth, values=torch.ones):
        super().__init__()
        self.inp = nn.Linear(16, width, bias=False)
        self.cin = nn.Linear(16, width, bias=False)
        self.gate = nn.Parameter(torch.ones(width))     # one gate for every block
        self.blocks = nn.ModuleList(ShiftedBlock(width, values) for _ in range(depth))
        self.norm = nn.RMSNorm(width)
        self.out = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        h, c = self.inp(x), self.cin(x)
        for block in self.blocks:
            h = block(h, c, self.gate)
        return self.out(self.norm(h))


def _example(model):
    return (torch.randn(8, 16),)


def shifted_module(values) -> UserModule:
    """`Shifted` traced with equal buffers, run with ``values`` drawn per block (a module changed after tracing)."""
    traced = trace(Shifted, _example, None, {"x": "BF"}, axes={"width": (32, 64), "depth": (1, 2)})
    d = derive_for(traced.graph, ADAM)
    return UserModule(lambda width, depth: Shifted(width, depth, values), _example, traced, d, parameterize(d, ADAM))


def test_a_module_s_block_buffers_are_read_on_its_depth_pair():
    """The module's base build holds one block: the check reads its two-block build, which a per-block draw
    refutes."""
    equal = shifted_module(torch.ones)
    assert BUFFERS_COINCIDE in {s.check for s in equal.derivation.stated}
    found = buffers_coincide(equal)
    assert set(found.margins) == {"add_2"} and found.confirmed
    drawn = buffers_coincide(shifted_module(torch.randn))
    assert drawn.refuted == ("add_2",) and not drawn.unmeasured


def test_a_graph_without_buffered_updates_reads_nothing():
    found = buffers_coincide(ShippedModel(derive_for(deep_transformer(modern=True), ADAM), ADAM, TRANSFORMER,
                                          {"stream": 2}))
    assert not found.margins and not found.unmeasured


# ----- unreached parameter ---------------------------------------------------------------------------------------

class Side(nn.Module):
    """``side`` is computed and dropped (reached by no returned tensor) unless ``reads``."""
    def __init__(self, width, reads=False):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.side = nn.Linear(16, width, bias=False)
        self.down = nn.Linear(width, 8, bias=False)
        self.reads = reads

    def forward(self, x):
        h, s = self.up(x), self.side(x)
        return self.down(h + s if self.reads else h)


def side_module(reads: bool) -> UserModule:
    traced = trace(Side, _example, (32, 64), {"x": "BF"})
    d = derive_for(traced.graph, ADAM)
    return UserModule(lambda width: Side(width, reads), _example, traced, d, parameterize(d, ADAM))


def test_an_unreached_parameter_moves_no_returned_tensor():
    module = side_module(reads=False)
    assert UNREACHED_PARAMETER in module.derivation.unstepped["side.weight"]
    found = unreached_parameter(module)
    assert found.margins == {"side.weight": (float("inf"),)} and found.confirmed


def test_a_frozen_module_leaves_the_gradient_half_unread_so_the_parameter_is_unmeasured():
    """No returned tensor requires grad: the move alone cannot show the parameter unread, so it does not pass."""
    module = side_module(reads=False)
    frozen = UserModule(lambda width: Side(width).requires_grad_(False), _example, module.traced,
                        module.derivation, parameterize(module.derivation, ADAM))
    found = unreached_parameter(frozen)
    assert not found.margins and "no returned tensor requires grad" in found.unmeasured["side.weight"]


def test_a_parameter_the_output_reads_refutes_and_the_shipped_model_is_unmeasured():
    """Run after tracing so that the returned tensor reads it, the parameter refutes; the shipped model builds the
    graph without it."""
    found = unreached_parameter(side_module(reads=True))
    assert found.refuted == ("side.weight",) and "changes a returned tensor" in found.failures["side.weight"]
    shipped = unreached_parameter(ShippedModel(side_module(reads=False).derivation, ADAM))
    assert not shipped.margins and "executes the engine's graph" in shipped.unmeasured["side.weight"]
