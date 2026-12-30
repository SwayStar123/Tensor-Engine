"""Parameter geometry (`param_geometry`) and geometry-keyed optimizer assignments (`calculus.Assignment`)."""
from dataclasses import replace
from copy import deepcopy
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, MUON, Graph, Mono, Sphere, core, derive_for, parameterize
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.calculus import Assignment, Manifold
from tensor_engine.compounding import exponents
from tensor_engine.errors import DerivationError
from tensor_engine.geometry import DEEPSEEK_V41, HYPERP, NGPT
from tensor_engine.graph import along_scale
from tensor_engine.param_geometry import (ParamGeometry, _param_geometry, both_fans_grow, is_class_readout, is_matrix,
                                         param_geometry, reads_ids)
from tensor_engine.primitives.route import moe_block
from tensor_engine.update_norms import Balanced, UnitRMS

from tensor_engine.model_zoo import models as M

n = Mono.of(width=1)
ONE = Mono()


def _lora() -> Graph:
    """Embedding, a frozen base d -> d with a rank-r adapter (A: d -> r, B: r -> d, zero init), head."""
    g = Graph()
    vocab, d, r = g.dim("vocab"), g.dim("d", width=1), g.dim("r")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    base = g.linear(h, d, "W")
    adapter = g.linear(g.linear(h, r, "A"), d, "B", zero_init=True)
    g.loss(g.linear(g.norm(g.add(base, adapter, "sum"), "ln"), vocab, "head"))
    g.freeze("embed", "W")
    return g


def _router() -> Graph:
    """A d -> experts gate (fixed number of experts) whose output is mixed back into the stream."""
    g = Graph()
    vocab, d, experts = g.dim("vocab"), g.dim("d", width=1), g.dim("experts")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    gate = g.act(g.linear(h, experts, "router"), "sigmoid", "gate")
    mixed = g.add(h, g.linear(gate, d, "combine"), "mixed")
    g.loss(g.linear(g.norm(mixed, "ln"), vocab, "head"))
    return g


def test_reference_geometry():
    geo = param_geometry(M.deep_transformer(biases=True, pos_embed=True, qk_norm=False, scale_heads=False))
    assert str(geo["embed"]) == "ℓ1[1]→RMS[n]" and geo["pos_embed"].input_norm == "ℓ1"
    assert str(geo["W_q"]) == "RMS[n]→RMS[n]" and str(geo["unembed"]) == "RMS[n]→RMS[1]"
    assert geo["b_q"].vector and not geo["b_q"].fan_in_grows


def test_tied_embedding_has_its_stored_geometry():
    """The tied (d, vocab) matrix: its stored fans (vocab -> d) and the lookup its stored-orientation use does."""
    geo = param_geometry(M.deep_transformer(tied=True))["embed"]
    assert (geo.fan_in, geo.fan_out, geo.input_norm) == (ONE, n, "ℓ1")


@pytest.mark.parametrize("tied", [False, True])
def test_deepseek_balances_class_rows_and_lookup_columns_at_growing_vocab(tied):
    graph = Graph()
    classes, width = graph.dim("classes", vocab=1), graph.dim("width", width=1)
    x = graph.linear(graph.input("ids", classes), width, "table")
    x = graph.linear(graph.linear(x, classes, "intermediate"), width, "hidden")
    graph.loss(graph.linear(x, classes, "logits", shared="table" if tied else None), CROSS_ENTROPY)
    geometry = param_geometry(graph)
    assert {name for name, p in graph.params.items() if is_class_readout(p, geometry[name])} == (
        {"table"} if tied else {"logits"})
    expected = {"table": Balanced(side="out"), "intermediate": UnitRMS(gamma=0.18), "hidden": UnitRMS(gamma=0.18)}
    if not tied:
        expected["logits"] = Balanced(side="in")
    assert {name: DEEPSEEK_V41.transform_for(p, geometry[name]) for name, p in graph.params.items()} == expected


def test_a_bias_preserves_the_matrix_readout_to_the_loss():
    graph = Graph()
    width, classes = graph.dim("width", width=1), graph.dim("classes")
    x = graph.input("x", width, encoding="dense")
    hidden = graph.linear(x, classes, "hidden")
    logits = graph.linear(hidden, classes, "head")
    graph.loss(graph.bias(logits, "bias"))
    geometry = param_geometry(graph)
    assert {name for name, p in graph.params.items() if is_class_readout(p, geometry[name])} == {"head"}


def test_a_sum_into_the_loss_is_no_class_readout():
    """A residual sum feeding the loss: neither summand's matrix is read as the class readout (only a one-input tail
    such as a bias passes it on)."""
    graph = Graph()
    width, classes = graph.dim("width", width=1), graph.dim("classes")
    x = graph.input("x", classes, encoding="dense")
    branch = graph.linear(graph.linear(x, width, "up"), classes, "down")
    graph.loss(graph.add(x, branch, "sum"))
    geometry = param_geometry(graph)
    assert not any(is_class_readout(p, geometry[name]) for name, p in graph.params.items())


@pytest.mark.parametrize("head_first", [False, True], ids=["table-first", "head-first"])
def test_tied_lookup_and_readout_roles_are_independent_of_orientation(head_first):
    graph = Graph()
    classes, width = graph.dim("classes"), graph.dim("width", width=1)
    ids = graph.input("ids", classes)
    x = graph.input("x", width, encoding="dense")
    if head_first:
        logits = graph.linear(x, classes, "tied")
        graph.linear(ids, width, "lookup", shared="tied")
    else:
        graph.linear(ids, width, "tied")
        logits = graph.linear(x, classes, "head", shared="tied")
    graph.loss(logits)
    p, g = graph.params["tied"], param_geometry(graph)["tied"]
    assert reads_ids(p, g) and is_class_readout(p, g)
    assert DEEPSEEK_V41.transform_for(p, g) == Balanced(side="in" if head_first else "out")


@pytest.mark.parametrize("detach_lookup", [False, True], ids=["detached-readout", "detached-lookup"])
def test_detached_applications_do_not_enlarge_gradient_support(detach_lookup):
    graph = M.lookup_mlp(vocab_grows=True, tied=True)
    lookup, readout = graph.ops[0], graph.loss_inputs[0].producer
    norm = param_geometry(graph)["embed"].norm
    detached, active = (lookup, readout) if detach_lookup else (readout, lookup)
    detached.attrs["parameter_detached"] = True
    graph.base_uses[active.output.name], graph.base_uses[detached.output.name] = 1, 4096
    geometry = param_geometry(graph)["embed"]
    assert geometry.norm == norm                  # both forward applications still constrain its norm
    assert geometry.base_uses == 1
    assert geometry.uses == active.attrs["uses"]
    assert geometry.gradient_support == ("full" if detach_lookup else "columns")
    assert geometry.lookup_only is not detach_lookup
    assert geometry.read_fan_in == (geometry.fan_in if detach_lookup else ONE)


def _concat(head, zero: bool) -> Graph:
    """[tanh(W_a x) (16 entries), a zero part or tanh(W_b x) (64 entries)] into ``head``'s parameter, then a readout."""
    g = Graph()
    n = g.dim("n", width=1, base_size=64)
    x = g.input("x", n, encoding="dense")
    rest = g.zero(x, "z") if zero else g.act(g.linear(x, n, "W_b"), "tanh", "b")
    cat = g.concat([g.act(g.linear(x, g.dim("k", base_size=16), "W_a"), "tanh", "a"), rest],
                   (g.dim("cat", width=1, base_size=80),), "cat")
    g.loss(g.linear(head(g, cat), g.dim("out", base_size=8), "W_out"), CROSS_ENTROPY)
    return g


HEADS = {"gain": (lambda g, h: g.gain(h, "G", dims=h.dims), "G"), "norm": (lambda g, h: g.norm(h, "ln"), "ln"),
         "linear": (lambda g, h: g.linear(h, g.dim("m", width=1, base_size=32), "W"), "W")}


@pytest.mark.parametrize("head, zero", [("gain", True), ("norm", True), ("linear", True), ("linear", False)],
                         ids=["gain", "norm", "linear", "linear-dense-control"])
def test_full_gradient_support_states_its_dense_premise(head, zero):
    """Behind a concat with a zero part the executed backward reaches the head parameter's cat coordinates through the
    16 tanh entries only; with a tanh part instead (the dense control) through all 80. A primitive's "full" declaration
    reads neither, so both read full support and state `DENSE_GRADIENT_SUPPORT` alike (on the parameter's statements,
    so its rule's assumptions): the zero part violates the stated premise, which its check on the model
    (`validate.dense_gradient_support`) refutes, and the control meets it."""
    from tensor_engine.assumptions import DENSE_GRADIENT_SUPPORT
    from tensor_engine.validate import ShippedModel, dense_gradient_support
    from tensor_engine.liveness import executed
    from tensor_engine.precision.range import Kind, stored_tensors

    build, name = HEADS[head]
    graph = _concat(build, zero)
    model, inputs = executed(graph, {dim: d.base_size for dim, d in graph.dims.items()})
    (out,) = model(None, inputs=inputs)[0]
    out.square().sum().backward()
    gradient = model.params[f"{name}__0"].grad
    reached = (gradient != 0).reshape(-1, 80).any(0) if gradient.dim() > 1 else gradient != 0    # per cat coordinate
    assert reached.tolist() == [True] * 16 + [not zero] * 64
    d = derive_for(graph, ADAM)
    assert d.params[name].geometry.gradient_support == "full"
    assert DENSE_GRADIENT_SUPPORT in d.param_stated[name]
    assert DENSE_GRADIENT_SUPPORT in parameterize(d, ADAM)[name].assumes
    rows, stated = stored_tensors(d, ADAM)
    assert DENSE_GRADIENT_SUPPORT in stated
    # its check on the model refutes it behind the zero part (and, behind a zero gain output, the readout's columns
    # too) and confirms the control
    reading = dense_gradient_support(ShippedModel(d, ADAM))
    assert name in reading.refuted if zero else reading.confirmed
    read = [t for t in rows if t.param == name and t.kind in (Kind.GRADIENT, Kind.SECOND_MOMENT)]
    assert {t.kind for t in read} == {Kind.GRADIENT, Kind.SECOND_MOMENT}         # Adam keeps v
    assert all(DENSE_GRADIENT_SUPPORT in t.assumes for t in read)
    assert DENSE_GRADIENT_SUPPORT in exponents(d, ADAM)[name].assumes          # compounding's flush and eps onsets


def test_a_lookups_column_support_states_the_dense_premise():
    """A lookup's declared support is its read columns: its readers rest on every read coordinate receiving signal."""
    from tensor_engine.assumptions import DENSE_GRADIENT_SUPPORT

    d = derive_for(M.lookup_mlp(vocab_grows=True), ADAM)
    assert d.params["embed"].geometry.gradient_support == "columns"
    assert DENSE_GRADIENT_SUPPORT in d.param_stated["embed"]
    assert DENSE_GRADIENT_SUPPORT in exponents(d, ADAM)["embed"].assumes


def test_per_entry_maps_declare_full_support_unless_sliced():
    """Norm gains, gains, lerp weights, nGPT steps and sink logits declare full support (`defn.structure.support`), also
    where two such applications share one (HDiT's q / k scale); a slice of a larger stored parameter does not, nor a
    lookup beside a dense use (a tied embedding: two entry laws on the read columns)."""
    from tensor_engine.primitives import sink_softmax

    hdit = M.hdit_graph()
    geometry = param_geometry(hdit)
    assert {name: geometry[name].gradient_support for name in ("map_in", "fac", "enc.scale")} == {
        "map_in": "full", "fac": "full", "enc.scale": "full"}
    assert param_geometry(M.prenorm_mlp_stack(stream="normalized"))["step"].gradient_support == "full"
    assert param_geometry(sink_softmax.conformance_graph())["sink"].gradient_support == "full"
    assert param_geometry(M.lookup_mlp(vocab_grows=True, tied=True))["embed"].gradient_support is None
    next(op for op in hdit.ops if op.param is not None and op.param.name == "map_in").attrs["param_slice"] = (0, 1)
    assert param_geometry(hdit)["map_in"].gradient_support is None


@pytest.mark.parametrize("change", ["unknown attribute", "silent", "routed member", "grouped bias"])
def test_unread_applications_declare_no_support(change):
    """`defn.structure.support` is an allow-list: an attribute it has not read, a silent op (no output change though the
    parameter moves), a routed member's application (`support_over`) and a grouped parameter declare none."""
    from tensor_engine.primitives import of

    graph = M.mlp()
    name = "b_h1" if change == "grouped bias" else "W_h1"
    op = next(op for op in graph.ops if op.param is not None and op.param.name == name)
    assert of(op).gradient_support(op) == "full"
    if change == "grouped bias":
        op.param.group_dims = (graph.dims["hidden"],)
    else:
        op.attrs[{"unknown attribute": "unread", "silent": "silent", "routed member": "support_over"}[change]] = True
    assert of(op).gradient_support(op) is None
    assert param_geometry(graph)[name].gradient_support is None


def test_adapters_and_routers_by_their_fans():
    """LoRA's A (d -> r) has a fixed fan-out, B (r -> d) a fixed fan-in; a router (d -> experts) a fixed fan-out:
    their geometry is that of a head / a stem, and an assignment treats them so."""
    graph = _lora()
    geo = param_geometry(graph)
    assert str(geo["A"]) == "RMS[n]→RMS[1]" and str(geo["B"]) == "RMS[1]→RMS[n]"
    assert str(param_geometry(_router())["router"]) == "RMS[n]→RMS[1]"
    a, b = graph.params["A"], graph.params["B"]
    assert HYPERP.transform_for(a, geo["A"]) == ADAM.transform and HYPERP.manifold_for(a, geo["A"]) == Manifold()
    assert HYPERP.manifold_for(b, geo["B"]) is None                         # fixed fan-in (and zero init)


def test_dense_growing_input_and_image_stems():
    """HDiT's time_in reads a width-growing dense input: both fans grow (MuonH under HyperP). ViT's patch and
    ResNet's stem projections have a fixed fan-in (3 p^2, 3 k^2): off HyperP's sphere, like a one-hot embedding."""
    from experiments.models import ResNet, ViT
    from tensor_engine.frontend import trace
    geo = param_geometry(M.hdit_graph())
    assert both_fans_grow(None, geo["time_in"]) and geo["time_in"].input_norm == "RMS"
    cifar = lambda m: (torch.randn(2, 3, 32, 32),)        # noqa: E731
    torch.manual_seed(0)
    vit = trace(lambda w: ViT(w, n_layer=1), cifar, (64, 128), {"x": "BCHW"},
                stacks={"blocks": "depth"}).graph
    resnet = trace(lambda w: ResNet(w, n_layer=1), cifar, (16, 32), {"x": "BCHW"},
                   stacks={"blocks": "depth"}).graph
    for graph, stem in ((vit, "patch_embed.weight"), (resnet, "stem.weight")):
        g = param_geometry(graph)[stem]
        assert str(g) == "RMS[1]\u2192RMS[n]"
        assert HYPERP.manifold_for(graph.params[stem], g) is None
        assert HYPERP.transform_for(graph.params[stem], g) == ADAM.transform



def test_assignment_without_a_matching_rule_raises():
    """Both lookups (the update, and a setting for one parameter) refuse a parameter no rule applies to."""
    graph = M.mlp(2)
    geo = param_geometry(graph)
    partial = Assignment([(both_fans_grow, MUON, Manifold())], "partial")
    message = f"assignment 'partial' has no rule for W_in ({geo['W_in']}): add a rule that applies to it"
    with pytest.raises(DerivationError) as error:
        partial.transform_for(graph.params["W_in"], geo["W_in"])
    assert str(error.value) == message
    with pytest.raises(DerivationError) as error:
        partial.with_settings_for(graph.params["W_in"], geo["W_in"], rank="auto")
    assert str(error.value) == message
    assert is_matrix(None, ParamGeometry(n, n)) and not is_matrix(None, ParamGeometry(ONE, n, vector=True))


def test_assignment_predicate_receives_parameter_and_geometry():
    graph = M.mlp(2)
    param = graph.params["W_h1"]
    geometry = param_geometry(graph)[param.name]
    received = []

    def applies(candidate, candidate_geometry):
        received.append((candidate, candidate_geometry))
        return True

    assignment = Assignment([(applies, MUON, None)], "custom")
    assert assignment.transform_for(param, geometry) == MUON.transform
    assert received == [(param, geometry)]


def test_a_base_pretrained_under_an_assignment():
    """`Graph.freeze(pretrained=<assignment>)`: the pretraining copy is derived under the assignment, by geometry
    (the preset and its `Sphere(...)` agree), and fine-tuning with Adam derives."""
    def pretraining(assignment):
        g = _lora()
        g.freeze("embed", "W", pretrained=assignment)
        d = derive_for(g, ADAM)
        assert set(d.pretraining) == {"embed", "W"}
        assert parameterize(d, ADAM)["A"].lr is not None
        return d.pretraining

    assert pretraining(HYPERP) == pretraining(Sphere(MUON, edge=ADAM, exclude_input=True))


GRAPHS = {
    "mlp": lambda: M.mlp(2),
    "transformer": lambda: M.transformer(),
    "deep": lambda: M.deep_transformer(),
    "deep_tied_pos": lambda: M.deep_transformer(modern=True, tied=True, positions=Mono.of(positions=1)),
    "deep_normalized": lambda: M.deep_transformer(stream="normalized", logit_scale=True),
    "deep_biases_posembed": lambda: M.deep_transformer(biases=True, pos_embed=True, qk_norm=False, scale_heads=False),
    "attn_norm_unit": lambda: M.attention_block("norm", unit=True),
    "lora": _lora,
    "router": _router,
}
PRESETS = {"ngpt": (NGPT, Sphere(ADAM, per="row", step="raw"))}


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("graph", GRAPHS)
def test_preset_assignments_equal_the_sphere_constructor(preset, graph):
    """The preset data and `Sphere(...)` give every parameter the same update, structure and rules."""
    assignment, sphere = PRESETS[preset]
    g = GRAPHS[graph]()
    geo = param_geometry(g)
    for name, p in g.params.items():
        for method in ("transform_for", "manifold_for", "structure_for", "rank_for", "noise_powers"):
            assert getattr(assignment, method)(p, geo[name]) == getattr(sphere, method)(p, geo[name]), (name, method)
        assert assignment._update(p, geo[name]) == sphere._update(p, geo[name]), name
    if graph != "router":
        return      # every per-parameter read goes through `_update`, equal above; one graph checks the whole path
    d, by_preset = (derive_for(g, o, init_independent_of=("depth",)) for o in (sphere, assignment))
    assert by_preset.unstepped == d.unstepped
    # each derivation steps its own copy of a graph it prunes (`Param` compares by identity): compare by name
    assert ({n: replace(r, param=n) for n, r in by_preset.params.items()}
            == {n: replace(r, param=n) for n, r in d.params.items()})
    assert parameterize(d, assignment) == parameterize(d, sphere)


@pytest.mark.parametrize("eps", [0.0, 1e-5])
def test_an_invariance_resting_on_a_statement_proves_nothing(eps):
    """A scalar gain before a norm: the loss ignores its scale exactly without eps, and only while eps is negligible
    with one (`NORM_EPS_NEGLIGIBLE`: an eps-sized gradient remains). Liveness takes exact invariances only: the gain is
    dead by invariance without eps and live with it."""
    from tensor_engine.liveness import executed, liveness

    g = Graph()
    d = g.dim("d", width=1, base_size=8)
    h = g.linear(g.input("x", g.dim("in", base_size=8), encoding="dense"), d, "W_in")
    y = g.linear(g.gain(h, "scalar", ()), d, "W")
    g.loss(g.linear(g.norm(y, "ln", kind="rms", eps=eps), g.dim("out", base_size=4), "W_out"))
    model, inputs = executed(g, {name: dim.base_size for name, dim in g.dims.items()})
    live = liveness(model, inputs=inputs)
    assert bool(live.params["scalar__0"].all()) is bool(eps)
    assert ("scalar__0" in live.invariant) is (not eps)


def test_projected_uses_per_example_read_the_recorded_batch():
    """`Graph.along` merges the batch into t, so the batch factor of a count no longer reads off it: a token table read
    once per example reads min(vocab, 1) = 1 row per example along batch and vocab, not min(t, t) (`graph.batch_factor`
    on the factor `Graph.along` records)."""
    g = Graph(uses=Mono.of(batch=1))
    d = g.dim("d", width=1)
    g.loss(g.linear(g.linear(g.input("ids", g.dim("vocab", vocab=1)), d, "embed"), d, "W"))
    rates = {"batch": Fraction(1), "vocab": Fraction(1)}
    embed = param_geometry(g.along(rates))["embed"]
    assert embed.lookup_only and embed.uses == Mono.of(t=1)
    assert embed.uses_per_example == along_scale(param_geometry(g)["embed"].uses_per_example, rates) == Mono()
    assert embed.read_fan_in == Mono()


def _tie(g: Graph) -> None:
    g.tie_depth("W_q")


def _reread(g: Graph) -> None:
    """An in-place edit of one op's attributes."""
    op = next(op for op in g.ops if op.param is not None)
    op.attrs["uses"] = Mono.of(width=2)


@pytest.mark.parametrize("make, edit", [(M.deep_transformer, _tie), (moe_block, _reread)])
def test_cached_reading_agrees_with_a_fresh_one_and_follows_graph_edits(make, edit, monkeypatch):
    g = make()
    first = param_geometry(g)
    assert param_geometry(g) == first == _param_geometry(g)
    assert g.geometry_memo.hits == 1
    assert deepcopy(g).geometry_memo is None
    edit(g)
    edited = param_geometry(g)
    assert edited == _param_geometry(g) != first
    assert g.geometry_memo.hits == 1
    monkeypatch.setattr(core, "_LIB", None)        # the same graph, already read with the core
    without = param_geometry(g)
    assert without == _param_geometry(g) != edited
    assert all(geometry.gradient_support is None for geometry in without.values())
