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

from tensor_engine import Graph, Mono, core, measurable, parameterize, roles
from tensor_engine.calculus import SGD
from tensor_engine.defn import slots
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import conformance_cases, of
from tensor_engine.primitives.base import parameter_law
from tensor_engine.solve import derive_for
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
from tensor_engine.validate import at_measurement
from tests.cached import cache
from tests.derivation_grid import GRAPHS
from tests.measurable_cases import BASE, BATCH, SEQ, SIZE, build, copies, fixed_ops_graph, make_case

# one grid graph per op set and init-law / stream placement (a graph contained in another adds no claim): the
# transformer and attention block in heads_qk_glu, deep in modern_tied_pos, readout_stack in its final-norm variant
GRID = ("mlp2_relu", "mlp2_unitbias", "transformer_heads_qk_glu", "deep_modern_tied_pos", "deep_biases_posembed",
        "moe", "pretrained_deep", "hourglass", "readout_stack_final_norm", "deep_normalized_logit")
# the signatures (op kind, stored init law, in a block, depth-tied) of `GRID`'s parameters, one graph each
ALLOCATED = ("mlp2_relu", "mlp2_unitbias", "deep_biases_posembed", "moe", "readout_stack_final_norm",
             "deep_normalized_logit")
# pretrained_deep's one certified flip is the input embedding: it reaches every tensor, none is invariant to it
NO_INVARIANT_TENSOR = {"pretrained_deep"}
SIDES = ("group_dims", "out_dims", "in_dims")      # `Param.shape`'s order


def negated(a: torch.Tensor, b: torch.Tensor, where: torch.Tensor | None = None) -> bool:
    """b is -a on ``where`` (everywhere by default) and a elsewhere; an entry infinite in both stays as it is."""
    where = torch.ones_like(a, dtype=torch.bool) if where is None else where
    fixed = torch.isinf(a) & (a == b)
    return torch.equal(torch.where(where & ~fixed, -a, a), b)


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


@pytest.fixture(scope="module", params=GRID)
def case(request):
    return make_case(request.param, GRAPHS[request.param]())


@cache
def _case_tapes():
    """(label, model, tape) of every conformance case's forward, each built once for the tests that read them."""
    return [_tape(f"case {kind}", c.graph(), dict(c.kwargs)) for kind, c in sorted(conformance_cases().items())]


def _tape(label, graph, kwargs):
    model, inputs = build(graph, kwargs.get("base"), kwargs.get("base_depth"),
                          kwargs.get("batch", BATCH), kwargs.get("seq", SEQ))
    model.tape = []
    with torch.no_grad():
        model(None, inputs=inputs)
    return label, model, model.tape


def test_dependence(case):
    check_dependence(*case)


@pytest.mark.parametrize("gain_first", [True, False])
def test_dependence_on_a_parameter_stored_apart_inside_and_outside_its_block(gain_first):
    """b read outside a repeated block and inside it (`test_measurable_traps._split_storage`): redrawing every copy as
    execution draws it moves exactly what the analysis says may depend on b, and moves the block's branch exactly where
    b's stored law (its first use's, `parameter_law`) is a random draw: the gain's ones redraw equal."""
    from tests.test_measurable_traps import _split_storage
    graph, inside = _split_storage(gain_first)
    name, exp, facts, layers, local = make_case(f"split storage {gain_first}", graph)
    check_dependence(name, exp, facts, layers, local)
    moved = exp.redraw("b", None)
    random = parameter_law(inside.producer, synthetic=True) == "normal"
    assert any(not torch.equal(a, b) for a, b in zip(exp.base[inside.name], moved[inside.name])) is random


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


def test_primitives_are_deterministic_unless_noisy():
    """Every conformance case's ops: ``run`` on the same inputs and parameter gives the same output again, unless the
    op declares a noise channel (the only source of a fresh atom in `measurable`)."""
    seen, checked = set(), 0
    for label, model, tape in _case_tapes():
        for op, layer, xs, out in tape:
            seen.add(op.kind)
            if of(op).noise_channel(op) is not None:
                continue
            w = None if op.param is None else model.used_parameter(op, layer)
            ctx = replace(model.ctx, buffer=lambda n, layer=layer, model=model: model.fixed_buffer(n, layer))
            with torch.no_grad():
                again = [of(op).run(op, xs, w, ctx) for _ in range(2)]
            assert all(torch.equal(out, a) for a in again), (label, op.output.name)
            checked += 1
    assert set(conformance_cases()) <= seen
    print(f"determinism: {checked} noise-free ops over {len(seen)} kinds")


def test_slices_imply_odd(case):
    """Every slice fact is a parity fact: a tensor sliced by a flip is odd under it."""
    name, exp, facts, layers, local = case
    claims = [(t, flip) for t, per in facts.sliced.items() for flip in per]
    assert all(facts.parity[t].get(flip) == -1 for t, flip in claims), name
    assert claims, name


def test_slot_parities_against_the_executor():
    from tensor_engine.primitives.base import PARAM
    from tensor_engine.provenance import Parity

    # the grid graphs and fixed_ops add the kinds no case has (gain, residual, rope, lerp, offset, scale)
    grid = [_tape(f"graph {name}", GRAPHS[name](), {}) for name in GRID]
    grid.append(_tape("graph fixed_ops", fixed_ops_graph(), {}))
    for _, model, tape in _case_tapes() + grid:
        for op, layer, xs, out in tape:
            prim = of(op)
            if prim.noise_channel(op) is not None:
                continue
            facts = slots.facts(prim, op)
            w = None if op.param is None else model.used_parameter(op, layer)
            ctx = replace(model.ctx, buffer=lambda n, layer=layer: model.fixed_buffer(n, layer))

            def flip(group):
                inputs = [-x if i in group else x for i, x in enumerate(xs)]
                with torch.no_grad():
                    return prim.run(op, inputs, -w if PARAM in group else w, ctx)

            for i in facts.odd:
                assert negated(out, flip({i})), (op.output.name, i)
            for i in facts.even:
                assert torch.equal(out, flip({i})), (op.output.name, i)
            if facts.joint:
                group = set(range(len(xs))) | ({PARAM} if w is not None else set())
                assert negated(out, flip(group)), op.output.name
                odd = Parity.of({"k": -1})
                assert prim.flip_parity(op, [odd] * len(xs), None if w is None else odd).get("k") == -1


def test_gain_free_projection_has_no_parameter_slot():
    graph = Graph()
    x = graph.input("x", graph.dim("d", width=1), encoding="dense")
    op = graph.norm(x, "projection", gain=False).producer
    # Master now decides certificate parity separately; the primitive still must not invent a parameter.
    assert of(op).odd_slots(op) == (0,)


def test_no_core_does_not_clear_gate_tags_or_silently_disable_score_clipping(monkeypatch):
    graph = Graph()
    d = graph.dim("d", width=1)
    x, y = (graph.input(name, d, encoding="dense") for name in ("x", "y"))
    product = graph.mul(x, y, "product").producer
    score = graph.contract(x, y, d, "score").producer
    assert of(score).bilinear_score(score)
    assert of(product).linear_inputs(product) == (0, 1)
    monkeypatch.setattr(core, "_LIB", None)
    assert not of(product).linear_inputs(product) and not of(product).odd_slots(product)
    assert set(of(product).multiplicative_inputs(product)) == {(0, 1), (1, 0)}
    with pytest.raises(core.CoreError, match="verified core"):
        of(score).bilinear_score(score)


def test_shared_sinkhorn_steps_are_not_unfolded_as_a_tree():
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", (d, d), encoding="dense")
    op = graph.sinkhorn(x, d, d, "sink", iters=20).producer
    assert not of(op).odd_slots(op) and not of(op).linear_inputs(op)


def test_padding_does_not_carry_a_joint_flip_or_an_iid_slice():
    graph = Graph()
    x = graph.input("x", graph.dim("d", width=1), encoding="dense")
    for value in (0., 2.):
        op = graph.spatial_transform(x, f"pad{value}", ("pad", (0, 1), value)).producer
        result = slots.facts(of(op), op)
        assert result.joint == (value == 0.)
        assert not result.plain  # Even a zero-filled move is not a direct coordinate sum.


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
    g.loss(g.linear(z, g.dim("out"), "U"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("name", ["mlp2_relu", "deep", "moe"])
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
    """(label, graph builder) of every way a parameter's storage keys are allocated: a first use outside a block then
    inside, inside then outside, two streams of different depths, depth-tied sharing, a scan in a block, tied and
    transposed reuse (the grid's tied head), and every executed grid graph."""
    from tests import test_measurable_traps as T
    built = [(f"outside first {o}", lambda o=o: T._split_storage(o)[0]) for o in (True, False)]
    built += [(f"two streams {o}", lambda o=o: T._shared_across_streams(o)[0]) for o in (True, False)]
    built += [(f"inside first {o}", lambda o=o: T._inside_first(o)) for o in (True, False)]
    built += [("depth-tied", T._tied_across_depth), ("scan", T._scanned_block)]
    return built + [(name, GRAPHS[name]) for name in ALLOCATED]


@pytest.mark.parametrize("label, make", _allocations(), ids=[label for label, _ in _allocations()])
def test_parameter_values_cover_every_copy_execution_draws(label, make):
    """Every stored copy `GraphModel.initial_params` draws, at every combination of 1 to 3 blocks per stream, read from
    its tensor: the analysis' value of a parameter (`measurable._values`) is known only if every copy is constant, and
    a random draw only if no copy of more than one entry is: may-dependence and flips never miss a copy. Each case
    with a parameter drawn per layer draws more than one copy of it."""
    from itertools import product
    graph = make()
    streams = list(roles.blocks(graph))
    per_layer = any(op.param is not None and op.param.name not in graph.depth_tied
                    for block in roles.blocks(graph).values() for op in block.ops)
    multi = False
    # one derivation: the block counts change only which copies `GraphModel` stores, not the rules it inits them by
    base = {d.name: d.extent or BASE.get(d.name, SIZE) for d in graph.dims.values()}
    d = derive_for(at_measurement(graph, base, {}, batch=BATCH, seq=SEQ), SGD)
    rules = parameterize(d, SGD)
    for depths in product((1, 2, 3), repeat=len(streams)):
        torch.manual_seed(0)
        model = GraphModel(d.graph, d, rules, Shape(base, AxisRatios(), dict(zip(streams, depths)))).double()
        stored: dict[str, list] = {}
        for key, value in model.params.items():
            stored.setdefault(key.rsplit("__", 1)[0], []).append(value.detach().flatten())
        graph = model.graph
        values = measurable._values(graph, measurable.provenance.zero_params(graph, {}))
        for name, drawn in stored.items():
            constant = [x.unique().numel() == 1 for x in drawn]
            assert values[name] is not None or all(constant), (label, depths, name)
            assert values[name] != "random draw" or not any(c and x.numel() > 1 for c, x in zip(constant, drawn)), \
                (label, depths, name)
        multi |= any(len(drawn) > 1 for drawn in stored.values())
    assert multi == per_layer, label


def test_even_input_stays_invariant_under_a_source_flip():
    from tensor_engine.provenance import Parity
    graph = Graph()
    x = graph.input("x", graph.dim("d"), encoding="dense")
    op = graph.act(x, "abs", name="magnitude").producer
    v = torch.tensor([[-2., 1.]])
    prim = of(op)
    assert torch.equal(prim.run(op, [v], None, None), prim.run(op, [-v], None, None))
    assert prim.flip_parity(op, [Parity.of({"k": -1})], None) == {}


def test_the_interpolation_step_modulates_both_terms_but_only_scales_the_write():
    from tests.test_primitives import _stream_graph
    op = _stream_graph(normalized=True).tensors["res"].producer
    assert set(of(op).parameter_multiplied_inputs(op)) == {0, 1}
    assert of(op).parameter_scaled_inputs(op) == (1,)


def test_score_symmetry_reads_the_term_not_builder_attributes(monkeypatch):
    from tensor_engine.defn import term
    graph = Graph()
    d = graph.dim("d", width=1)
    x, y = (graph.input(name, d, encoding="dense") for name in ("x", "y"))
    op = graph.add(x, y, "site").producer
    prim = of(op)
    q = term.position(Mono())
    f = term.feature(d)
    for count in (Mono(), Mono.of(length=1)):
        k = term.Label("key", term.KEY, count=count)
        score = term.ein((term.B, q, k), term.Input((term.B, q, f), 0), term.Input((term.B, k, f), 1))
        monkeypatch.setattr(prim, "defn", lambda _, score=score: term.Defn(score))
        assert prim.bilinear_score(op)
        assert bool(prim.exchangeable_inputs(op)) == (count == q.count)


def test_missing_and_invalid_slot_programs_do_not_claim_absence(monkeypatch):
    from tensor_engine.defn import term
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    op = graph.mul(x, x, "square").producer
    prim = of(op)
    with pytest.raises(core.CoreError, match="invalid scalar program"):
        slots.read(op, term.Input((term.B, term.B), 0))
    monkeypatch.setattr(prim, "defn", lambda _: None)
    assert not prim.odd_slots(op) and not prim.linear_inputs(op)
    assert set(prim.multiplicative_inputs(op)) == {(0, 1), (1, 0)}
    with pytest.raises(core.CoreError, match="term"):
        prim.bilinear_score(op)


def test_mixture_without_a_payload_dimension():
    graph = Graph()
    d, target = graph.dim("d"), graph.dim("target")
    v = graph.input("v", d, encoding="dense")
    w = graph.input("w", (d, target), encoding="dense")
    op = graph.mix(w, v, d, "targeted").producer
    assert of(op).multiplicative_inputs(op) == ((1, 0),)
    # With no target or value suffix this is a symmetric scalar inner product.
    u = graph.input("u", d, encoding="dense")
    dot = graph.mix(u, v, d, "scalar").producer
    assert set(of(dot).multiplicative_inputs(dot)) == {(0, 1), (1, 0)}


def test_gate_values_are_affine_and_their_coefficients_do_not_cancel():
    from tensor_engine.defn import term
    graph = Graph()
    d = graph.dim("d")
    x, y = (graph.input(name, d, encoding="dense") for name in ("x", "y"))
    op = graph.mul(x, y, "product").producer
    ls = term.features((d,))
    a, b = (term.Input(ls, i) for i in range(2))
    co = term.co
    assert slots.read(op, co("mul", co("add", a, b), b)).pairs == ((0, 1),)
    assert slots.read(op, co("mul", co("sq", a), b)).pairs == ((1, 0),)
    ab = co("mul", a, b)
    assert not slots.read(op, co("sub", ab, ab)).pairs
    gain = graph.gain(x, "gain", (d,)).producer
    p = term.Param(ls, (("out_dims", 0),))
    assert not slots.read(gain, co("mul", a, co("sub", p, p))).gates


def test_linear_image_alone_does_not_license_slice_or_addend_shortcuts():
    from tensor_engine.defn import term
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    op = graph.bias(x, "bias").producer
    ls = term.features((d,))
    a = term.Input(ls, 0)
    p = term.Param(ls, (("out_dims", 0),))
    # A shift by a random coefficient times the parameter vanishes at zero but isn't a fixed addend.
    noise = term.Draw(ls, lambda ctx: None)
    assert not slots.read(op, term.co("add", a, term.co("mul", noise, p))).adds
    # Global linearity permits a move; it need not leave each flipped coordinate in place.
    shifted = term.move(ls, term.Mod(ls[0], ls[0], shift=1), a)
    assert not slots.read(op, term.co("add", a, shifted)).plain


def test_unresolved_polynomial_roles_refuse_instead_of_dropping_factors():
    from tensor_engine.defn import term
    g = Graph()
    d = g.dim("d")
    x, y = (g.input(name, d, encoding="dense") for name in ("x", "y"))
    op = g.mul(x, y, "product").producer
    labels = term.features((d,))
    a, b = (term.Input(labels, i) for i in range(2))
    clean = term.co("mul", a, b)
    assert slots.read(op, clean).pairs == ((0, 1), (1, 0))
    # A true mixed coefficient hidden at every witness corner must not look independent.
    expression = clean
    for root in (1, -1, 2):
        expression = term.co("mul", expression, term.co("sub", b, term.Const((), root)))
    with pytest.raises(core.CoreError, match="unwitnessed mixed coefficient"):
        slots.read(op, expression)
    for _ in range(6):
        clean = term.co("sq", clean)
    with pytest.raises(core.CoreError, match="exact expansion budget"):
        slots.read(op, clean)
