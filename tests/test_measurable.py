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
import math
from collections import Counter
from dataclasses import replace
from statistics import NormalDist

import pytest
import torch

from tensor_engine import Graph, Mono, measurable, parameterize, roles
from tensor_engine.calculus import SGD
from tensor_engine.primitives import PRIMITIVES, conformance_cases, of
from tensor_engine.primitives.base import PARAM
from tensor_engine.provenance import Parity, count_grows, local_sources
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

    def draw(self, seed: int):
        """A run from a fresh init draw of every stored parameter (seeded), the data fixed."""
        def edit(params):
            torch.manual_seed(seed)
            for key, op in self.drawn_by.items():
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
    return make_case(request.param, GRAPHS[request.param]())


def make_case(name, graph, base=None):
    """(graph name, experiment, facts, layers of each tensor's block (None: outside), layers of each local parameter),
    the model at ``base`` sizes."""
    model, inputs = build(graph, base)
    graph = model.graph
    layers = {op.output.name: None if op not in model.in_block else model.shape.blocks(graph, model.in_block[op])
              for op in graph.ops}
    local = {p: model.shape.blocks(graph, s) for s, block in model.blocks.items() for p in local_sources(graph, block)}
    return name, Experiment(model, inputs), measurable.analyse(graph), layers, local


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
    check_dependence(*case)


@pytest.mark.parametrize("gain_first", [True, False])
def test_dependence_on_a_parameter_stored_apart_inside_and_outside_its_block(gain_first):
    """b read outside a repeated block and inside it: execution draws copy 0 at the outside use and the others at the
    block's (`test_measurable_traps._split_storage`); redrawing every copy as execution draws it moves exactly what the
    analysis says may depend on b, and moves the block's branch."""
    from tests.test_measurable_traps import _split_storage
    graph, inside = _split_storage(gain_first)
    name, exp, facts, layers, local = make_case(f"split storage {gain_first}", graph)
    check_dependence(name, exp, facts, layers, local)
    moved = exp.redraw("b", None)
    assert any(not torch.equal(a, b) for a, b in zip(exp.base[inside.name], moved[inside.name]))


def check_dependence(name, exp, facts, layers, local):
    stored = sorted({key.rsplit("__", 1)[0] for key in exp.model.params.keys()})    # every parameter execution stores
    independent = changed = 0
    for p in stored:
        for layer in range(local[p]) if p in local else [None]:
            rec = exp.redraw(p, layer)
            for tname, i, in_layer in records(layers, layer):
                before, after = exp.base[tname][i], rec[tname][i]
                if may_depend(facts.atoms[tname], p, in_layer, layer is not None):
                    changed += not torch.equal(before, after)
                else:
                    assert torch.equal(before, after), (name, p, layer, tname, i)
                    independent += 1
    print(f"dependence {name}: parameters {len(stored)}, independent tensors checked {independent}, "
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
                                 for _, (side, j), _ in pairs}):
        axis = stored_axis(model, flip, side, j)
        extent = model.params[copies(model, flip)[0]].shape[axis]
        for layer in range(local[flip]) if flip in local else [None]:
            for index in sorted({0, extent - 1}):
                rec = exp.negate(flip, layer, axis, index)
                for tname, i in flip_records(layers, layer):
                    base, new = exp.base[tname][i], rec[tname][i]
                    lead = base.dim() - len(model.graph.tensors[tname].dims)
                    for k, pair, _ in sorted(facts.sliced[tname].get(flip, ())):
                        if pair != (side, j):
                            continue
                        assert base.shape[lead + k] == extent, (name, tname, flip, k)
                        where = torch.zeros(base.shape, dtype=torch.bool)
                        where.select(lead + k, index).fill_(True)
                        assert negated(base, new, where), (name, flip, side, j, layer, index, tname, i, k)
                        checked += 1
    print(f"slices {name}: slice claims checked {checked}")
    assert checked, name


def grid_entries(base: torch.Tensor, lead: int, axes: tuple, regrouped: bool, index: int) -> torch.Tensor:
    """The entries one parameter-slice ``index`` indexes: coordinate ``index`` of each of ``axes``, or (regrouped) the
    row-major unravelling of ``index`` over their extents."""
    where = torch.zeros(base.shape, dtype=torch.bool)
    sizes = [base.shape[lead + k] for k in axes]
    coords = ([index] * len(axes) if not regrouped else
              [int(c) for c in torch.unravel_index(torch.tensor(index), sizes)])
    idx = [slice(None)] * base.dim()
    for k, c in zip(axes, coords):
        idx[lead + k] = c
    where[tuple(idx)] = True
    return where


CROSS_DRAWS, CROSS_LEVEL = 200, 1e-3


def cross_moment_t(exp: Experiment, axes: dict[str, set[int]], draws: int = CROSS_DRAWS) -> tuple[float, float]:
    """(the largest |t|, its threshold) over the cells of ``axes`` (tensor -> axes): each record, pair of entries
    (i < j) along an axis and coordinate of the other axes, t = sum p / sqrt(sum p^2) of p = x_i x_j over ``draws``
    independent init draws (seeds 1.., the data fixed). Null (zero raw cross moment given the data): t is N(0, 1) up to
    the CLT over the draws; the threshold is Bonferroni at family level `CROSS_LEVEL` over the cells (valid whatever
    their dependence)."""
    sums: dict[tuple, list] = {}
    for seed in range(1, draws + 1):
        rec = exp.draw(seed)
        for tname, ks in axes.items():
            for i, x in enumerate(rec[tname]):
                for k in ks:
                    x_k = x.movedim(x.dim() - len(exp.model.graph.tensors[tname].dims) + k, -1)
                    assert torch.isfinite(x_k).all(), (tname, seed, "a non-finite sample is no evidence of a null")
                    upper = torch.triu_indices(x_k.shape[-1], x_k.shape[-1], 1)
                    p = x_k[..., upper[0]] * x_k[..., upper[1]]
                    total = sums.setdefault((tname, i, k), [0, 0])
                    total[0], total[1] = total[0] + p, total[1] + p * p
    assert all(torch.isfinite(s).all() and torch.isfinite(sq).all() for s, sq in sums.values()), "non-finite moments"
    t = torch.cat([torch.where(sq > 0, s / sq.sqrt(), 0).reshape(-1) for s, sq in sums.values()])
    return t.abs().max().item(), NormalDist().inv_cdf(1 - CROSS_LEVEL / (2 * t.numel()))


def test_cross_moment_t_rejects_non_finite_samples():
    """A NaN in a rotated record makes its moments NaN, which `torch.where(sq > 0, ...)` would read as t = 0 (a pass):
    `cross_moment_t` must fail instead."""
    from types import SimpleNamespace
    dims = SimpleNamespace(tensors={"r": SimpleNamespace(dims=(None, None))})

    def draw(seed):
        x = torch.randn(1, 3, 4, generator=torch.Generator().manual_seed(seed))
        x[0, 1, 2] = float("nan")
        return {"r": [x]}
    stub = SimpleNamespace(draw=draw, model=SimpleNamespace(graph=dims))
    with pytest.raises(AssertionError, match="non-finite"):
        cross_moment_t(stub, {"r": {1}}, draws=4)


def check_grids(case) -> Counter:
    """Negating a parameter slice negates exactly the entries of every grid fact it indexes (torch.equal on the rest).
    Every uncorrelated axis is an axis of a grid, one an entry copy keeps from an input's uncorrelated axis, or one a
    rotation keeps of an input's alike grid; where a copy justifies one, the entries that change at the output are
    exactly those equal to an entry that changed at the input; where a rotation does, the entries' raw cross moments
    over independent init draws are at their null (`cross_moment_t`). Returns what was checked."""
    name, exp, facts, layers, local = case
    model, found = exp.model, Counter()
    copied, rotations = {}, {}
    for tname, axes in facts.uncorrelated.items():
        op = model.graph.tensors[tname].producer
        if op is None:
            assert not axes, (name, tname)
            continue
        copy, rotated = of(op).entry_maps(op)
        links = of(op).links(op) or {}
        grid = {k for els in facts.grids[tname].values() for a, _, _, _ in els for k in a}
        alike = {k for els in facts.grids[op.inputs[0].name].values() for a, _, like, _ in els if like for k in a}
        kept = {s[1] for axis in facts.uncorrelated[op.inputs[0].name] for s in links.get(("in", 0, axis), ())
                if s[0] == "out"} if copy else set()
        assert axes <= grid | kept | (rotated & alike), (name, tname, axes)
        copied[tname] = bool(kept - grid & axes)
        if rotation := (rotated & alike & axes) - grid - kept:
            rotations[tname] = rotation
    found["rotation"] = sum(map(len, rotations.values()))
    found["copy"] = sum(copied.values())
    if rotations:
        largest, threshold = cross_moment_t(exp, rotations)
        assert largest <= threshold, (name, rotations, largest, threshold)
    for flip, (side, j) in sorted({(f, pair) for per in facts.grids.values() for f, els in per.items()
                                   for _, pair, _, _ in els}):
        axis = stored_axis(model, flip, side, j)
        extent = model.params[copies(model, flip)[0]].shape[axis]
        for layer in range(local[flip]) if flip in local else [None]:
            for index in probed(model.graph.params[flip], side, j, extent):
                rec = exp.negate(flip, layer, axis, index)
                for tname, i in flip_records(layers, layer):
                    base, new = exp.base[tname][i], rec[tname][i]
                    lead = base.dim() - len(model.graph.tensors[tname].dims)
                    for axes, pair, _, regrouped in sorted(facts.grids[tname].get(flip, ())):
                        if pair == (side, j):
                            sizes = [base.shape[lead + k] for k in axes]
                            assert sizes == [extent] * len(sizes) or regrouped and math.prod(sizes) == extent, \
                                (name, tname, axes)
                            assert negated(base, new, grid_entries(base, lead, axes, regrouped, index)), \
                                (name, flip, layer, index, tname, i, axes)
                            found["grids"] += 1
                            found["multi"] += len(axes) > 1
                            found["regrouped"] += regrouped
                    source = model.graph.tensors[tname].producer.inputs[0].name \
                        if model.graph.tensors[tname].producer else None
                    if copied.get(tname) and layers.get(source, 0) == layers[tname]:
                        changed = exp.base[source][i] != rec[source][i]
                        was = exp.base[source][i][changed]
                        assert torch.equal(base != new, torch.isin(base, was)), (name, flip, layer, index, tname, i)
                        found["copy executed"] += bool(changed.any())
    return found


def probed(param, side: str, j: int, extent: int) -> list[int]:
    """The slice indices a grid check negates: every one along a fixed-size axis, else the first, a middle and the last
    (interior indices tell coordinate maps apart that the ends do not)."""
    grows = count_grows(getattr(param, side)[j].size)
    return sorted({0, extent // 2, extent - 1}) if grows else list(range(extent))


def test_grids(case):
    found = check_grids(case)
    print(f"grids {case[0]}: {dict(found)}")
    assert found["grids"], case[0]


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



def test_slices_imply_odd(case):
    """Every slice fact is a parity fact: a tensor sliced by a flip is odd under it."""
    name, exp, facts, layers, local = case
    claims = [(t, flip) for t, per in facts.sliced.items() for flip in per]
    assert all(facts.parity[t].get(flip) == -1 for t, flip in claims), name
    assert claims, name


def fixed_ops_graph():
    """A graph of the kinds no case or grid graph executes: scale, offset and lerp."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("hidden", width=1), "W")
    scaled = g.scale(h, Mono.of(width=-1), name="scaled", base_factor=0.5)
    shifted = g.offset(g.act(scaled, "tanh", name="a"), "shifted", value=1.0)
    g.loss(g.linear(g.lerp(h, shifted, "mix", "w_mix"), g.dim("out"), "W_out"))
    return g


def case_tapes():
    """(label, model, tape) of every conformance case's forward and of every executed grid graph's (which reach the
    kinds no case has: gain, residual, rope; and a small graph for lerp, offset, scale), each tape entry (op, layer, inputs, output)."""
    cases = [(f"case {kind}", c.graph, dict(c.kwargs)) for kind, c in sorted(conformance_cases().items())]
    graphs = [(f"graph {name}", GRAPHS[name], {}) for name in EXECUTED] + [("graph fixed_ops", fixed_ops_graph, {})]
    for label, graph, kwargs in cases + graphs:
        model, inputs = build(graph(), kwargs.get("base"), kwargs.get("base_depth"),
                              kwargs.get("batch", BATCH), kwargs.get("seq", SEQ))
        model.tape = []
        with torch.no_grad():
            model(None, inputs=inputs)
        yield label, model, model.tape


def test_odd_slots_and_flip_sums_hold_numerically():
    """`Primitive.odd_slots`: negating one such slot (an input, or the parameter: `PARAM`) alone negates the output; a
    `flip_sum` op whose `flip_parity` certifies a common odd parity is negated when all its slots are."""
    odd_kinds, sum_kinds, declared, seen = set(), set(), set(), set()
    for kind, model, tape in case_tapes():
        for op, layer, xs, out in tape:
            prim = of(op)
            seen.add(op.kind)
            if prim.noise_channel(op) is not None:
                continue
            w = None if op.param is None else model.used_parameter(op, layer)
            ctx = replace(model.ctx, buffer=lambda n, layer=layer: model.fixed_buffer(n, layer))

            def run(xs, w):
                with torch.no_grad():
                    return prim.run(op, xs, w, ctx)

            def flipped(slots):
                return run([-x if i in slots else x for i, x in enumerate(xs)], -w if PARAM in slots else w)
            odd = tuple(slot for slot in prim.odd_slots(op) if slot != PARAM or w is not None)   # a gain-less norm
            if odd or prim.flip_sum:
                declared.add(op.kind)
            for slot in odd:
                assert negated(out, flipped({slot})), (op.kind, op.output.name, slot)
                odd_kinds.add(op.kind)
            odd_parity = Parity.of({"k": -1})
            if prim.flip_sum and prim.flip_parity(op, [odd_parity] * len(xs), None if w is None else odd_parity
                                                  ).get("k") == -1:
                assert negated(out, flipped(set(range(len(xs))) | ({PARAM} if w is not None else set()))), \
                    (op.kind, op.output.name)
                sum_kinds.add(op.kind)
    print(f"odd-slot kinds exercised: {sorted(odd_kinds)}\nflip-sum kinds exercised: {sorted(sum_kinds)}")
    assert seen == set(PRIMITIVES), set(PRIMITIVES) - seen
    assert declared == odd_kinds | sum_kinds, declared - (odd_kinds | sum_kinds)
    assert odd_kinds and sum_kinds


def _spread(graph, factor: int) -> dict:
    """(tensor, axis) -> the mean participation ratio along that axis over n entries, (sum x^2)^2 / (n sum x^4), of the
    executed tensors (trailing axes: the dims) with every width-growing dim ``factor`` times its base, for each axis an
    alike slice fact names (`Facts.sliced`)."""
    base = {d.name: (d.extent or BASE.get(d.name, SIZE)) * (factor if d.size.get("width") > 0 else 1)
            for d in graph.dims.values()}
    model, inputs = build(graph, base)
    facts = measurable.analyse(model.graph)
    model.tape = []
    with torch.no_grad():
        model(None, inputs=inputs)
    out = {}
    for op, _, _, value in model.tape:
        t = op.output
        for k in {k for per in facts.sliced[t.name].values() for k, _, alike in per if alike}:
            if t.dims[k].size.get("width") <= 0:
                continue
            x = value.movedim(value.dim() - len(t.dims) + k, -1).reshape(-1, value.shape[value.dim() - len(t.dims) + k])
            x = x[(x != 0).any(-1)]
            pr = x.pow(2).sum(-1).pow(2) / (x.shape[-1] * x.pow(4).sum(-1))
            out.setdefault((t.name, k), []).append(pr.mean().item())
    return {key: sum(v) / len(v) for key, v in out.items()}


def _one_hot_gain():
    """A random gain on a one-hot position input: sliced along its width, its energy one entry's (not alike)."""
    g = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1))
    d = g.dim("d", width=1)
    g.init_laws["gn"] = "normal"
    z = g.gain(g.input("pos", d, encoding="position_index"), "gn", (d,))
    g.loss(g.linear(z, g.dim("out"), "U"))
    return g


@pytest.mark.parametrize("name", ["mlp2_relu", "transformer", "deep", "moe"])
def test_alike_slices_keep_their_energy_spread_as_width_grows(name):
    """An alike slice fact certifies entries identically distributed along the axis given the rest: their participation
    ratio over n entries, PR / n, is Theta(1) at every width (1 / kurtosis for i.i.d. entries), where energy held by a
    few entries has PR / n = Theta(1 / n). At 2 and 8 times the base widths the two predict a ratio of 1 and 1/4; the
    check accepts at least their geometric midpoint 1/2. It fires: the one-hot gain's slices (not alike) are each one entry, whose
    PR / n falls by the full 4 (`test_a_one_hot_gains_energy_is_one_entry`)."""
    small, large = _spread(GRAPHS[name](), 2), _spread(GRAPHS[name](), 8)
    assert small and small.keys() == large.keys(), name
    assert all(large[key] / small[key] >= 0.5 for key in small), {k: large[k] / small[k] for k in small}


def test_a_one_hot_gains_energy_is_one_entry():
    """The contrast of the spread check: the gain's output has one nonzero entry per position along its sliced axis,
    PR / n = 1 / n exactly, and no alike slice."""
    g = _one_hot_gain()
    for size in (16, 64):
        base = {"d": size, "out": SIZE}
        model, inputs = build(g, base, batch=BATCH, seq=size)
        facts = measurable.analyse(model.graph)
        assert facts.sliced["gn"] == {"gn": frozenset({(0, ("out_dims", 0), None)})}
        model.tape = []
        with torch.no_grad():
            model(None, inputs=inputs)
        (value,) = [v for op, _, _, v in model.tape if op.output.name == "gn"]
        x = value.reshape(-1, size)
        x = x[(x != 0).any(-1)]
        assert torch.allclose(x.pow(2).sum(-1).pow(2) / (size * x.pow(4).sum(-1)), torch.full((len(x),), 1 / size,
                                                                                            dtype=x.dtype))


def _allocations():
    """(label, graph builder) of every way a parameter's storage keys are drawn: a first use outside a block then
    inside, inside then outside, two streams of different depths, depth-tied sharing, a scan in a block, tied and
    transposed reuse (the grid's tied head), and every executed grid graph."""
    from tests import test_measurable_traps as T
    built = [(f"outside first {o}", lambda o=o: T._split_storage(o)[0]) for o in (True, False)]
    built += [(f"two streams {o}", lambda o=o: T._shared_across_streams(o)[0]) for o in (True, False)]
    built += [(f"inside first {o}", lambda o=o: T._inside_first(o)) for o in (True, False)]
    built += [("depth-tied", T._tied_across_depth), ("scan", T._scanned_block)]
    return built + [(name, GRAPHS[name]) for name in EXECUTED]


@pytest.mark.parametrize("label, make", _allocations(), ids=[label for label, _ in _allocations()])
def test_parameter_values_cover_every_copy_execution_draws(label, make, monkeypatch):
    """`GraphModel.initial_params` itself, observed: the op drawing each stored key (wrapping `GraphModel._init`) at every
    combination of 1 to 3 blocks per stream. The analysis' value of a parameter (`measurable._values`, which does not
    know the depths and so reads every copy a block could draw) is known only if every drawn copy is, and a random
    draw only if every drawn copy is one: may-dependence and flips never miss a copy. Each case with a parameter drawn
    per layer draws more than one copy of it."""
    from tensor_engine.primitives.base import unknown_value
    from itertools import product
    drawing = []
    original = GraphModel._init
    monkeypatch.setattr(GraphModel, "_init", lambda self, op: drawing.append(op) or original(self, op))
    streams = list(roles.blocks(make()))
    per_layer = any(op.param is not None and op.param.name not in make().depth_tied
                    for block in roles.blocks(make()).values() for op in block.ops)
    multi = False
    for depths in product((1, 2, 3), repeat=len(streams)):
        drawing.clear()
        model, _ = build(make(), base_depth=dict(zip(streams, depths)))
        keys = list(model.params.keys())
        assert len(drawing) == len(keys), label
        kinds: dict[str, set] = {}
        for key, op in zip(keys, drawing):
            kinds.setdefault(key.rsplit("__", 1)[0], set()).add(unknown_value(op))
        graph = model.graph
        values = measurable._values(graph, measurable.provenance.zero_params(graph, {}), roles.blocks(graph))
        for name, drawn in kinds.items():
            assert values[name] is not None or drawn == {None}, (label, depths, name, drawn)
            assert values[name] != "random draw" or drawn == {"random draw"}, (label, depths, name, drawn)
        multi |= any(len([k for k in keys if k.startswith(f"{n}__")]) > 1 for n in kinds)
    assert multi == per_layer, label
