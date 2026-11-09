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
from dataclasses import replace

import pytest
import torch

from tensor_engine import measurable, parameterize, roles
from tensor_engine.calculus import SGD
from tensor_engine.primitives import conformance_cases, of
from tensor_engine.provenance import local_sources
from tensor_engine.solve import derive_for
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
from tensor_engine.validate import _draw_inputs, at_measurement
from tests.derivation_grid import GRAPHS

# hdit is left out: its encoder norm's offset is a fixed table (a buffer), which GraphModel does not execute
EXECUTED = ("mlp2_relu", "mlp2_unitbias", "transformer", "transformer_heads_qk_glu", "deep", "deep_modern_tied_pos",
            "deep_biases_posembed", "attn_plain", "moe", "pretrained_deep", "readout_stack", "hourglass",
            "readout_stack_final_norm", "deep_normalized_logit")
BASE = {"heads": 2, "head_dim": 4, "topk": 2, "experts": 4, "ctx": 3}     # d_model = heads * head_dim at the base
# pretrained_deep's one certified flip is the input embedding: it reaches every tensor, none is invariant to it
NO_INVARIANT_TENSOR = {"pretrained_deep"}
SIZE, DEPTH, BATCH, SEQ = 8, 2, 2, 3
SIDES = ("group_dims", "out_dims", "in_dims")      # `Param.shape`'s order


def build(graph, base=None, base_depth=None, batch=BATCH, seq=SEQ):
    """The shipped model at its base shape (float64, seeded) and a batch of its inputs."""
    base = base or {d.name: d.extent or BASE.get(d.name, SIZE) for d in graph.dims.values()}
    graph = at_measurement(graph, base, base_depth or {}, batch=batch, seq=seq)
    d = derive_for(graph, SGD)
    depth = base_depth or {stream: DEPTH for stream in roles.blocks(d.graph)}
    torch.manual_seed(0)
    model = GraphModel(d.graph, d, parameterize(d, SGD), Shape(base, AxisRatios(), depth)).double()
    return model, _draw_inputs(model, batch, seq)


def copies(model, name: str) -> list[str]:
    return [k for k in model.params.keys() if k.rsplit("__", 1)[0] == name]


class Experiment:
    """Runs of one model from its initial parameters, each with some stored parameters edited."""
    def __init__(self, model, inputs):
        self.model, self.inputs = model, inputs
        self.saved = {k: p.detach().clone() for k, p in model.params.items()}
        self.base = self.run(lambda params: None)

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
        op = next(op for op in self.model.graph.ops if op.param is not None and op.param.name == name)

        def edit(params):
            for key in self.keys(name, layer):
                params[key].copy_(self.model._init(op))
        return self.run(edit)

    def negate(self, name: str, layer: int | None, axis: int | None = None, index: int = 0):
        """Negate the copies of ``name``, or only their slice ``index`` of stored ``axis``."""
        def edit(params):
            for key in self.keys(name, layer):
                (params[key] if axis is None else params[key].select(axis, index)).neg_()
        return self.run(edit)


def negated(a: torch.Tensor, b: torch.Tensor, where: torch.Tensor | None = None) -> bool:
    """b is -a on ``where`` (everywhere by default) and a elsewhere; an entry infinite in both stays as it is."""
    where = torch.ones_like(a, dtype=torch.bool) if where is None else where
    fixed = torch.isinf(a) & (a == b)
    return torch.equal(torch.where(where & ~fixed, -a, a), b)


@pytest.fixture(scope="module", params=EXECUTED)
def case(request):
    """(graph name, experiment, facts, layers of each tensor's block (None: outside), layers of each local parameter)."""
    model, inputs = build(GRAPHS[request.param]())
    graph = model.graph
    layers = {op.output.name: None if op not in model.in_block else model.shape.blocks(graph, model.in_block[op])
              for op in graph.ops}
    local = {p: model.shape.blocks(graph, s) for s, block in model.blocks.items() for p in local_sources(graph, block)}
    return request.param, Experiment(model, inputs), measurable.analyse(graph), layers, local


def records(layers: dict, perturbed: int | None):
    """(tensor name, record index, whether it is in the perturbed layer: None outside the block or for a parameter
    drawn once) of every recorded tensor."""
    for name, count in layers.items():
        if count is None:
            yield from ((name, 0, None),)
        else:
            yield from ((name, i, None if perturbed is None else i == perturbed) for i in range(count))


def may_depend(atoms, p: str, in_layer: bool | None, local: bool) -> bool:
    """Whether a tensor with ``atoms`` may depend on the perturbed copy of ``p`` (module docstring's mapping)."""
    if atoms is None:
        return True
    if not local:
        return p in atoms
    other = p + measurable.OTHER
    return p in atoms or other in atoms if in_layer is None else (p if in_layer else other) in atoms


def test_dependence(case):
    name, exp, facts, layers, local = case
    params = exp.model.graph.params
    atoms_seen = sorted({a for atoms in facts.atoms.values() for a in atoms or () if a in params})
    independent = changed = 0
    for p in atoms_seen:
        for layer in range(local[p]) if p in local else [None]:
            rec = exp.redraw(p, layer)
            for tname, i, in_layer in records(layers, layer):
                before, after = exp.base[tname][i], rec[tname][i]
                if may_depend(facts.atoms[tname], p, in_layer, layer is not None):
                    changed += not torch.equal(before, after)
                else:
                    assert torch.equal(before, after), (name, p, layer, tname, i)
                    independent += 1
    print(f"dependence {name}: atoms {len(atoms_seen)}, independent tensors checked {independent}, "
          f"dependent that changed {changed}")
    assert independent and changed, name


def flip_records(layers: dict, layer: int | None):
    """The records a flip's claims cover: all for a non-local parameter, else the perturbed layer's inside the block."""
    return [(n, i) for n, i, _ in records(layers, layer) if layer is None or layers[n] is not None and i == layer]


def test_parity(case):
    name, exp, facts, layers, local = case
    odd = even = 0
    for flip in sorted(facts.flips):
        for layer in range(local[flip]) if flip in local else [None]:
            rec = exp.negate(flip, layer)
            for tname, i in flip_records(layers, layer):
                parity = facts.parity[tname].get(flip)
                if parity == -1:
                    assert negated(exp.base[tname][i], rec[tname][i]), (name, flip, layer, tname, i)
                    odd += 1
                elif parity is None:
                    assert torch.equal(exp.base[tname][i], rec[tname][i]), (name, flip, layer, tname, i)
                    even += 1
    print(f"parity {name}: flips {len(facts.flips)}, odd tensors checked {odd}, invariant tensors checked {even}")
    assert odd and (even or name in NO_INVARIANT_TENSOR), name


def stored_axis(model, pname: str, side: str, j: int) -> int:
    """The stored axis of axis ``j`` of the parameter's ``side`` (`Param.shape`'s layout, which the stored copies must
    have)."""
    p = model.graph.params[pname]
    assert model.params[copies(model, pname)[0]].dim() == len(p.shape), pname
    return sum(len(getattr(p, s)) for s in SIDES[:SIDES.index(side)]) + j


def test_slices(case):
    name, exp, facts, layers, local = case
    model, checked = exp.model, 0
    for flip, side, j in sorted({(f, side, j) for per in facts.sliced.values() for f, pairs in per.items()
                                 for _, (side, j) in pairs}):
        axis = stored_axis(model, flip, side, j)
        extent = model.params[copies(model, flip)[0]].shape[axis]
        for layer in range(local[flip]) if flip in local else [None]:
            for index in sorted({0, extent - 1}):
                rec = exp.negate(flip, layer, axis, index)
                for tname, i in flip_records(layers, layer):
                    base, new = exp.base[tname][i], rec[tname][i]
                    lead = base.dim() - len(model.graph.tensors[tname].dims)
                    for k, pair in sorted(facts.sliced[tname].get(flip, ())):
                        if pair != (side, j):
                            continue
                        assert base.shape[lead + k] == extent, (name, tname, flip, k)
                        where = torch.zeros(base.shape, dtype=torch.bool)
                        where.select(lead + k, index).fill_(True)
                        assert negated(base, new, where), (name, flip, side, j, layer, index, tname, i, k)
                        checked += 1
    print(f"slices {name}: slice claims checked {checked}")
    assert checked, name


def test_primitives_are_deterministic_unless_noisy():
    """Every conformance case's ops: ``run`` on the same inputs and parameter gives the same output again, unless the
    op declares a noise channel (the only source of a fresh atom in `measurable`)."""
    seen, checked = set(), 0
    for kind, case in sorted(conformance_cases().items()):
        kwargs = dict(case.kwargs)
        model, inputs = build(case.graph(), kwargs.get("base"), kwargs.get("base_depth"),
                              kwargs.get("batch", BATCH), kwargs.get("seq", SEQ))
        model.tape = []
        with torch.no_grad():
            model(None, inputs=inputs)
        for op, layer, xs, out in model.tape:
            seen.add(op.kind)
            if of(op).noise_channel(op) is not None:
                continue
            w = None if op.param is None else model.used_parameter(op, layer)
            ctx = replace(model.ctx, buffer=lambda n, layer=layer: model.fixed_buffer(n, layer))
            with torch.no_grad():
                again = [of(op).run(op, xs, w, ctx) for _ in range(2)]
            assert all(torch.equal(out, a) for a in again), (kind, op.output.name)
            checked += 1
    assert set(conformance_cases()) <= seen
    print(f"determinism: {checked} noise-free ops over {len(seen)} kinds")


def test_joint(case):
    """A tensor with a joint set S (`Facts.joint`) is exactly negated when every parameter of S is: for S with a local
    parameter, its copy at the tensor's layer (in-block tensors of that layer only), else every copy, every tensor."""
    name, exp, facts, layers, local = case
    by_set: dict = {}
    for tname, joint in facts.joint.items():
        if joint and tname in layers:
            by_set.setdefault(joint, []).append(tname)
    checked = widest = 0
    for joint, tensors in sorted(by_set.items(), key=lambda kv: sorted(kv[0])):
        mine = sorted(p for p in joint if p in local)
        for layer in range(min(local[p] for p in mine)) if mine else [None]:
            def edit(params, joint=joint, layer=layer):
                for p in joint:
                    for key in exp.keys(p, layer if p in local else None):
                        params[key].neg_()
            rec = exp.run(edit)
            wanted = set(flip_records(layers, layer))
            for tname in tensors:
                for i in range(1 if layers[tname] is None else layers[tname]):
                    if (tname, i) in wanted:
                        assert negated(exp.base[tname][i], rec[tname][i]), (name, sorted(joint), layer, tname, i)
                        checked += 1
                        widest = max(widest, len(joint))
    print(f"joint {name}: joint claims checked {checked}, largest set {widest}")
    if any(facts.joint.values()):
        assert checked, name


def test_some_joint_set_has_several_parameters(case):
    """The multi-parameter rule is exercised: a graph with a randomly drawn bias has a joint set of size >= 2."""
    name, exp, facts, layers, local = case
    if name == "mlp2_unitbias":
        assert max((len(s) for s in facts.joint.values() if s), default=0) >= 2
