"""Conformance of `measurable.analyse` (atoms, parity, slices: claimed exact at every width) against the executor.

The analysis of the executed graph (`GraphModel.graph`) is checked on small float64 models, three ways, by perturbing
stored parameters and comparing every recorded tensor with the unperturbed run (dropout seeded alike in both):

* dependence: redrawing an atom's parameter leaves bit-identical every tensor whose atoms exclude it;
* parity: negating a certified flip's parameter negates every tensor of parity -1 and leaves every tensor without the
  flip bit-identical;
* slices: negating the parameter's slice e along a stored axis negates the tensor's entries at index e along its linked
  axis and leaves the rest bit-identical.

A parameter read at every layer of a repeated block and nowhere else (`provenance.local_sources`) is stored once per
layer (`GraphModel.key`), and a tensor inside the block is recorded once per layer. The analysis' atom or flip P at
such a tensor is the SAME layer's copy, "P@" the other layers' copies. So for local P and the copy of layer l: a tensor
of layer l depends on it iff P is in its atoms, a tensor of another layer iff P@ is, a tensor outside the block (one
record, reading the last layer's copy as P and the others as P@) iff either is. Parity and slices of a local flip are
claimed only for the tensors of the perturbed layer inside the block (other layers carry it as P@, outside tensors mix
the layers). A parameter that is not local has one draw: every stored copy of it is perturbed together.

Exactness: negation and equal-operand arithmetic are bitwise under IEEE rounding at a fixed reduction order, so
comparisons are `torch.equal`, except that a structural -inf (a masked score) is a position, not a value, and stays
-inf when the entries around it are negated.
"""

import pytest
import torch

from tensor_engine import Graph, Mono, measurable, parameterize, roles
from tensor_engine.calculus import SGD
from tensor_engine.primitives import conformance_cases
from tensor_engine.provenance import local_sources
from tensor_engine.solve import derive_for
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
from tensor_engine.validate import at_measurement, draw_inputs
from tests.derivation_grid import GRAPHS

# hdit is left out: its encoder norm's offset is a fixed table (a buffer), which GraphModel does not execute
EXECUTED = ("mlp2_relu", "mlp2_unitbias", "transformer", "transformer_heads_qk_glu", "deep", "deep_modern_tied_pos",
            "deep_biases_posembed", "attn_plain", "moe", "pretrained_deep", "readout_stack", "hourglass",
            "readout_stack_final_norm", "deep_normalized_logit")
BASE = {"heads": 2, "head_dim": 4, "topk": 2, "experts": 4, "ctx": 3}     # d_model = heads * head_dim at the base
# pretrained_deep's one certified flip is the input embedding: it reaches every tensor, none is invariant to it
SIZE, DEPTH, BATCH, SEQ = 8, 2, 2, 3
def build(graph, base=None, base_depth=None, batch=BATCH, seq=SEQ):
    """The shipped model at its base shape (float64, seeded) and a batch of its inputs."""
    base = base or {d.name: d.extent or BASE.get(d.name, SIZE) for d in graph.dims.values()}
    graph = at_measurement(graph, base, base_depth or {}, batch=batch, seq=seq)
    d = derive_for(graph, SGD)
    depth = base_depth or {stream: DEPTH for stream in roles.blocks(d.graph)}
    torch.manual_seed(0)
    model = GraphModel(d.graph, d, parameterize(d, SGD), Shape(base, AxisRatios(), depth)).double()
    return model, draw_inputs(model, batch, seq)


def copies(model, name: str) -> list[str]:
    return [k for k in model.params.keys() if k.rsplit("__", 1)[0] == name]


class Experiment:
    """Runs of one model from its initial parameters, each with some stored parameters edited."""
    def __init__(self, model, inputs):
        self.model, self.inputs = model, inputs
        self.saved = {k: p.detach().clone() for k, p in model.params.items()}
        self.base = self.run(lambda params: None)
        self.drawn_by = {}          # stored key -> the op execution draws it at (`GraphModel.initial_params`'s order)
        for op in model.graph.ops:
            if op.param is not None:
                count = model.shape.blocks(model.graph, model.in_block[op]) if op in model.in_block else 1
                for layer in range(count):
                    self.drawn_by.setdefault(model._key(op, layer), op)
        assert set(self.drawn_by) == set(model.params.keys())

    def run(self, edit) -> dict[str, list[torch.Tensor]]:
        with torch.no_grad():
            for key, p in self.model.params.items():
                p.copy_(self.saved[key])
            edit(self.model.params)
            torch.manual_seed(1)                        # a dropout mask is the same in every run
            return self.model(None, record=True, inputs=self.inputs)[1]

    def keys(self, name: str, layer: int | None) -> list[str]:
        """The stored copies of ``name`` to perturb: its layer's (a local parameter), else every copy (one draw)."""
        return copies(self.model, name) if layer is None else [GraphModel.key(name, layer)]

    def redraw(self, name: str, layer: int | None):
        """Each perturbed stored copy drawn afresh by the op execution draws it at (a known copy redraws equal)."""
        def edit(params):
            for key in self.keys(name, layer):
                params[key].copy_(self.model._init(self.drawn_by[key]))
        return self.run(edit)

    def negate(self, name: str, layer: int | None, axis: int | None = None, index: int = 0):
        """Negate the copies of ``name``, or only their slice ``index`` of stored ``axis``."""
        def edit(params):
            for key in self.keys(name, layer):
                (params[key] if axis is None else params[key].select(axis, index)).neg_()
        return self.run(edit)


@pytest.fixture(scope="module", params=EXECUTED)
def case(request):
    return make_case(request.param, GRAPHS[request.param]())


def make_case(name, graph):
    """(graph name, experiment, facts, layers of each tensor's block (None: outside), layers of each local parameter)."""
    model, inputs = build(graph)
    graph = model.graph
    layers = {op.output.name: None if op not in model.in_block else model.shape.blocks(graph, model.in_block[op])
              for op in graph.ops}
    local = {p: model.shape.blocks(graph, s) for s, block in model.blocks.items() for p in local_sources(graph, block)}
    return name, Experiment(model, inputs), measurable.analyse(graph), layers, local


def fixed_ops_graph():
    """A graph of the kinds no case or grid graph executes: scale, offset and lerp."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("hidden", width=1), "W")
    scaled = g.scale(h, Mono.of(width=-1), name="scaled", base_factor=0.5)
    shifted = g.offset(g.act(scaled, "tanh", name="a"), "shifted", value=1.0)
    g.loss(g.linear(g.lerp(h, shifted, "mix", "w_mix"), g.dim("out"), "W_out"))
    return g


def case_tapes(keep=lambda graph: True):
    """(label, model, tape) of every conformance case's forward and of every executed grid graph's (which reach the
    kinds no case has: gain, residual, rope; and a small graph for lerp, offset, scale) whose unbuilt graph satisfies
    ``keep``, each tape entry (op, layer, inputs, output)."""
    cases = [(f"case {kind}", c.graph, dict(c.kwargs)) for kind, c in sorted(conformance_cases().items())]
    graphs = [(f"graph {name}", GRAPHS[name], {}) for name in EXECUTED] + [("graph fixed_ops", fixed_ops_graph, {})]
    for label, graph, kwargs in cases + graphs:
        graph = graph()
        if not keep(graph):
            continue
        model, inputs = build(graph, kwargs.get("base"), kwargs.get("base_depth"),
                              kwargs.get("batch", BATCH), kwargs.get("seq", SEQ))
        model.tape = []
        with torch.no_grad():
            model(None, inputs=inputs)
        yield label, model, model.tape
