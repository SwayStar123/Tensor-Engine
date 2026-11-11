"""Alignment derived from the graph (Tensor Programs bookkeeping) vs the engine's configured defaults."""
import math
from dataclasses import dataclass, field, fields, replace
from fractions import Fraction

import pytest

from experiments.tp_engine_check import base_lr
from tensor_engine import (ADAM, MUON, SGD, Assumptions, DerivationError, Graph, Mono, derive, derive_for,
                           limit_reference, parameterize, rules)
from tensor_engine.assumptions import LOSS_INVARIANT_PARAMETER, BroadcastMean, GradientScale, Propagation, name_fields
from tensor_engine.exponents import ONE
from tensor_engine import onset as onset_module
from tensor_engine import validate
from tensor_engine.geometry import HYPERP
from tensor_engine import solve
from tensor_engine.tp.tape import Layout, regroup
from tensor_engine.solve import (BROADCAST_MEAN_PREFIX, UPPER_BOUND_MEAN, _without_pruned, evaluate_resolved,
                                 unstepped_graph)
from tensor_engine.onset import (TRAINED_ALIGNMENT, TRANSIENT_PROPAGATION, invariances, linearized_log_growth_factor,
                                 linearized_logarithmic_onset, onset, orders)
from tensor_engine import provenance
from tensor_engine.provenance import (OWN, Parity, change_coherence, coherence_disagreements, first_steps,
                                      init_coherence, init_provenance, broadcast_parameter_means, odd_product,
                                      par_merge, par_mul, source_mask, update_structures)

from tensor_engine.model_zoo.models import deep_transformer, mlp, tied_roundtrip, transformer
from tests.cached import copied
from .tp_models import attention_graph, lora_stack, mlp_autoencoder_tied, mlp_zero_readout, tied_through_projection

n = Mono.of


def test_parity_algebra():
    assert par_mul({"W": -1}, {"W": -1}) == {}
    assert par_merge({"W": -1}, {}) == {"W": 0}
    assert odd_product({"W": -1}, {"V": -1})
    assert not odd_product({"W": 0}, {"W": -1})


def test_standard_graphs_match_the_engine():
    for g in (mlp(depth=3), transformer(n_layers=2), deep_transformer(), deep_transformer(scale_heads=False),
              deep_transformer(modern=True), attention_graph(cross=True)):
        assert coherence_disagreements(g) == []
        assert all(c.derived == c.configured for c in change_coherence(g))
        for opt in (SGD, ADAM):
            assert all(u.agrees for u in update_structures(g, opt))


def test_broadcast_parameter_means_are_per_use_data_statistics():
    graph = Graph()
    copies, features = graph.dim("copies", width=1), graph.dim("features")
    output = graph.bias(graph.input("x", (copies, features), encoding="dense"), "shifted", dims=(features,))
    graph.loss(output)
    means = dict(broadcast_parameter_means(graph))
    bias = output.producer
    mean = means[bias.output.name]
    assert mean.exponent == Mono()
    assert mean.statistic == f"training-time mean loss-gradient contribution over copies at {bias.output.name}"


def test_shared_parameter_means_are_per_use_before_aggregation():
    graph = Graph()
    copies, features = graph.dim("copies", width=1), graph.dim("features")
    channel = graph.dim("channel")
    vectors = graph.input("vectors", (copies, features, channel), encoding="dense")
    scores = graph.contract(vectors, vectors, over=channel, name="scores")
    centred = graph.bias(scores, "centred", dims=(features,), param_name="shared")
    direct = graph.bias(scores, "direct", dims=(features,), param_name="shared")
    graph.loss(graph.softmax(centred, "probabilities"))
    graph.loss(direct)

    means = dict(broadcast_parameter_means(graph))
    assert means[centred.name] == BroadcastMean(None)
    assert means[direct.name].exponent == Mono()
    assert means[direct.name].statistic is not None

    override = ((direct.name, BroadcastMean(Mono.of(width=-1), "class prior")),)
    derivation = derive_for(graph, ADAM, Assumptions(broadcast_means=override))
    assert derivation.params["shared"].grad == Mono.of(width="1/2")
    stated = [item for item in derivation.param_stated["shared"]
              if item.name.startswith(BROADCAST_MEAN_PREFIX)]
    assert [(item.name, item.statement) for item in stated] == [
        (f"{BROADCAST_MEAN_PREFIX}{direct.name}",
         "class prior is Theta(n^-1); this loss/data statistic is not forced by graph structure")]


def test_broadcast_mean_override_inherits_the_named_statistic():
    graph = Graph()
    copies, features = graph.dim("copies", width=1), graph.dim("features")
    output = graph.bias(graph.input("x", (copies, features), encoding="dense"), "shifted", dims=(features,))
    graph.loss(output)
    bias = output.producer
    assumptions = Assumptions(broadcast_means=((bias.output.name, BroadcastMean(Mono.of(width=-1))),))
    derivation = derive_for(graph, ADAM, assumptions)
    stated = next(item for item in derivation.param_stated[bias.param.name]
                  if item.name == f"{BROADCAST_MEAN_PREFIX}{bias.output.name}")
    assert "mean loss-gradient contribution" in stated.statement
    assert "Theta(n^-1)" in stated.statement


def test_init_gradients_drop_the_default_mean_but_keep_a_supplied_one():
    graph = Graph()
    copies, features = graph.dim("copies", width=1), graph.dim("features")
    output = graph.bias(graph.input("x", (copies, features), encoding="dense"), "shifted", dims=(features,))
    graph.loss(output)
    bias = output.producer
    init = Assumptions(gradient_scale=GradientScale.INIT)
    default = derive_for(graph, ADAM, init).params[bias.param.name].grad
    supplied = ((bias.output.name, BroadcastMean(Mono.of(width=1), "class prior")),)
    kept = derive_for(graph, ADAM, replace(init, broadcast_means=supplied)).params[bias.param.name].grad
    training = derive_for(graph, ADAM, Assumptions()).params[bias.param.name].grad
    assert default == Mono.of(width="1/2")
    assert kept == Mono.of(width=2)
    assert training == Mono.of(width=1)


def test_init_reading_of_a_resolved_training_derivation_matches_init_grads():
    """`damping` re-reads a resolved derivation at init scale: the default mean must drop there too."""
    graph = Graph()
    copies, features = graph.dim("copies", width=1), graph.dim("features")
    output = graph.bias(graph.input("x", (copies, features), encoding="dense"), "shifted", dims=(features,))
    graph.loss(output)
    name = output.producer.param.name
    training = derive_for(graph, ADAM)
    reread = evaluate_resolved(graph, training.scales, replace(training.assumptions, gradient_scale=GradientScale.INIT),
                       training.evaluated_factors)
    direct = derive_for(graph, ADAM, Assumptions(gradient_scale=GradientScale.INIT))
    assert reread.params[name].grad == direct.params[name].grad == Mono.of(width="1/2")


def test_unknown_broadcast_mean_use_is_an_error():
    with pytest.raises(DerivationError, match="broadcast_means names no broadcast parameter use.*missing"):
        derive_for(mlp(depth=2), ADAM,
                   Assumptions(broadcast_means=(("missing", BroadcastMean(Mono())),)))


def test_rules_refuse_unresolved_broadcast_means():
    graph = mlp(depth=2)
    op = next(o for o in graph.ops if o.kind == "bias")
    with pytest.raises(DerivationError, match="broadcast gradient mean was not resolved"):
        rules.param_activation(op, [Mono()], Assumptions())


def test_nonbroadcast_bias_needs_no_mean_assumption():
    derivation = derive_for(mlp(depth=2), ADAM)
    assert not any(item.name.startswith(BROADCAST_MEAN_PREFIX) for item in derivation.stated)


@pytest.mark.parametrize("mask", ["causal", "none"])
def test_softmax_shift_forces_zero_broadcast_mean(mask):
    """The zero is the softmax's shift invariance, proved for both masks (claims.KEY_POSITION_NULL)."""
    graph = Graph()
    features = graph.dim("features")
    heads = graph.dim("heads", width=1)
    head_dim = graph.dim("head_dim")
    hidden = graph.linear(graph.input("x", features, encoding="dense"), (heads, head_dim), "hidden")
    scores = graph.contract(hidden, hidden, over=head_dim, name="scores")
    shifted = graph.bias(scores, "score_shift", dims=(heads,))
    graph.loss(graph.softmax(shifted, "probabilities", mask=mask))
    means = dict(broadcast_parameter_means(graph))
    assert means[shifted.name].exponent is None
    assert means[shifted.name].statistic is None


def test_key_indexed_softmax_bias_retains_broadcast_gradient():
    graph = Graph()
    queries = graph.dim("queries", width=1)
    keys = graph.dim("keys")
    scores = graph.input("scores", (queries, keys), encoding="dense")
    shifted = graph.bias(scores, "key_shift", dims=(keys,), param_name="key_bias")
    graph.loss(graph.softmax(shifted, "probabilities", mask="none"))

    assert shifted.name not in invariances(graph).null_uses
    mean = dict(broadcast_parameter_means(graph))[shifted.name]
    assert mean.exponent == Mono()
    assert mean.statistic == "training-time mean loss-gradient contribution over queries at key_shift"

    derivation = derive_for(graph, ADAM)
    assert derivation.params["key_bias"].grad == Mono.of(width=1)
    stated = {item.name: item.statement for item in derivation.param_stated["key_bias"]}
    assert stated[f"{BROADCAST_MEAN_PREFIX}{shifted.name}"] == (
        "training-time mean loss-gradient contribution over queries at key_shift is at most O(1); "
        "this loss/data statistic is not forced by graph structure" + UPPER_BOUND_MEAN
    )


def _stated_mean(derivation, param, output):
    """The resolved mean at ``output``, which must also be reported as a Stated entry on ``param``."""
    assert any(item.name == f"{BROADCAST_MEAN_PREFIX}{output}" for item in derivation.param_stated[param])
    return dict(derivation.assumptions.broadcast_means)[output]


def _shift_graph(shared: bool):
    graph = Graph()
    copies, features, channel = graph.dim("copies", width=1), graph.dim("features"), graph.dim("channel")
    vectors = graph.input("vectors", (copies, features, channel), encoding="dense")
    scores = graph.contract(vectors, vectors, over=channel, name="scores")
    shifted = graph.bias(scores, "score_shift", dims=(features,), param_name="shift")
    graph.loss(graph.softmax(shifted, "probabilities"))
    if shared:
        graph.loss(graph.bias(scores, "other_shift", dims=(features,), param_name="shift"))
    return graph, shifted


def test_nonzero_mean_on_a_structurally_zero_use_is_stated():
    graph, shifted = _shift_graph(shared=True)
    assert shifted.name in invariances(graph).null_uses
    supplied = Assumptions(broadcast_means=((shifted.name, BroadcastMean(Mono())),))
    derivation = derive_for(graph, ADAM, supplied)
    assert "shift" not in derivation.unstepped
    mean = _stated_mean(derivation, "shift", shifted.name)
    assert mean.exponent == Mono()
    assert mean.statistic == f"user-supplied broadcast mean at {shifted.name}"


def test_assumptions_naming_what_no_loss_reaches_are_reported_as_dropped():
    graph = mlp(depth=2, biases=False)
    unused = graph.linear(graph.tensors["h0"], graph.dims["hidden"], "W_unused")
    supplied = Assumptions(update_ranks=(("W_unused", Mono()),), depth_tied=(unused.name,))
    issues = derive(graph, supplied).issues
    assert issues == ["parameter W_unused does not reach the loss",
                      "assumption update_ranks names W_unused, which no loss reaches; dropped",
                      f"assumption depth_tied names {unused.name}, which no loss reaches; dropped"]


def test_propagation_share_naming_a_dead_use_is_dropped_with_an_issue():
    graph = mlp(depth=2, biases=False)
    unused = graph.linear(graph.tensors["h0"], graph.dims["hidden"], "W_unused")
    derivation = derive(graph, Assumptions(propagation=Propagation(shares=((unused.name, Mono()),))))
    assert (f"assumption propagation.shares names {unused.name}, which no loss reaches; dropped"
            in derivation.issues)


def _supplying(path: tuple[str, ...], value, cls=Assumptions):
    """``cls`` holding ``value`` at ``path``, each nested dataclass built from its field's ``nested`` metadata."""
    if len(path) > 1:
        value = _supplying(path[1:], value, next(f for f in fields(cls) if f.name == path[0]).metadata["nested"])
    return cls(**{path[0]: value})


def test_a_field_declaring_no_names_is_refused_at_any_depth():
    @dataclass(frozen=True)
    class Inner:
        loose: int = 0

    @dataclass(frozen=True)
    class Outer:
        inner: Inner | None = field(default=None, metadata={"nested": Inner})

    with pytest.raises(TypeError, match="Inner.loose declares neither names nor nested metadata"):
        name_fields(Outer)


def test_a_field_declaring_both_names_and_nested_is_refused():
    @dataclass(frozen=True)
    class Inner:
        loose: int = field(default=0, metadata={"names": "param"})

    @dataclass(frozen=True)
    class Outer:
        inner: Inner | None = field(default=None, metadata={"names": "param", "nested": Inner})

    with pytest.raises(TypeError, match="Outer.inner declares both names and nested metadata"):
        name_fields(Outer)


def test_every_name_carrying_field_is_handled_on_a_dead_name(monkeypatch):
    """Each name-carrying field `name_fields` finds (it walks every nested dataclass and refuses an undeclared field)
    is dropped with an issue when it names something the loss does not reach."""
    graph = mlp(depth=2, biases=False)
    unused = graph.linear(graph.tensors["h0"], graph.dims["hidden"], "W_unused")
    monkeypatch.setattr(solve, "_check_assumed_names", lambda *_: None)    # (they refuse names no op has)
    for named in name_fields():
        if named.kind == "random":
            value = (unused,)
        else:
            name = "W_unused" if named.kind == "param" else unused.name
            pair = named.path[-1] in {"structures", "update_ranks", "broadcast_means", "shares"}
            payload = {"structures": "flat", "broadcast_means": BroadcastMean(Mono())}.get(named.path[-1], Mono())
            value = ((name, payload),) if pair else (name,)
        _, issues = _without_pruned(graph, unstepped_graph(graph, None)[0], _supplying(named.path, value))
        assert [issue for issue in issues if f"assumption {'.'.join(named.path)} names " in issue
                and issue.endswith("dropped")], named


def test_mean_on_a_pruned_use_is_accepted_and_states_nothing():
    graph, shifted = _shift_graph(shared=False)
    supplied = Assumptions(broadcast_means=((shifted.name, BroadcastMean(Mono())),))
    derivation = derive_for(graph, ADAM, supplied)
    assert derivation.unstepped["shift"][0] == LOSS_INVARIANT_PARAMETER
    assert derivation.issues == [f"assumption broadcast_means names {shifted.name}, which only an unstepped "
                                 "parameter's dropped op outputs; dropped"]
    assert shifted.name not in derivation.graph.tensors
    assert shifted.name in derivation.source.tensors
    assert not any(shifted.name in item.name for item in derivation.stated)
    with pytest.raises(DerivationError, match="names no broadcast parameter use"):
        derive_for(graph, ADAM, Assumptions(broadcast_means=(("no_such_use", BroadcastMean(Mono())),)))


def test_exact_zero_override_of_a_default_mean_is_stated():
    graph = Graph()
    queries, keys = graph.dim("queries", width=1), graph.dim("keys")
    shifted = graph.bias(graph.input("scores", (queries, keys), encoding="dense"), "key_shift", dims=(keys,),
                         param_name="key_bias")
    graph.loss(graph.softmax(shifted, "probabilities", mask="none"))
    supplied = Assumptions(broadcast_means=((shifted.name, BroadcastMean(None)),))
    derivation = derive_for(graph, ADAM, supplied)
    mean = _stated_mean(derivation, "key_bias", shifted.name)
    assert mean.exponent is None
    assert mean.statistic == f"user-supplied broadcast mean at {shifted.name}"


def _copy_bias_graph():
    graph = Graph()
    copies, features = graph.dim("copies", width=1), graph.dim("features")
    output = graph.bias(graph.input("x", (copies, features), encoding="dense"), "shifted", dims=(features,))
    graph.loss(output)
    return graph, output


def test_override_of_a_training_only_default_applies_at_init_and_is_stated():
    graph, output = _copy_bias_graph()
    name = output.producer.param.name
    init = Assumptions(gradient_scale=GradientScale.INIT)
    default = derive_for(graph, ADAM, init)
    assert default.params[name].grad == Mono.of(width="1/2")
    equal = replace(init, broadcast_means=((output.name, BroadcastMean(Mono(), training_only=True)),))
    derivation = derive_for(graph, ADAM, equal)
    assert derivation.params[name].grad == Mono.of(width=1)
    mean = _stated_mean(derivation, name, output.name)
    assert mean.exponent == Mono() and mean.statistic.startswith("training-time mean loss-gradient")
    assert not mean.training_only


def test_mean_on_a_use_without_copies_is_an_error():
    graph = Graph()
    features = graph.dim("features")
    output = graph.bias(graph.input("x", (features,), encoding="dense"), "shifted", dims=(features,))
    graph.loss(output)
    with pytest.raises(ValueError, match=f"broadcast_means at {output.name}: the use has no broadcast copies"):
        derive_for(graph, ADAM, Assumptions(broadcast_means=((output.name, BroadcastMean(Mono(), "prior")),)))
    derive_for(graph, ADAM)


def test_sliced_bias_copies_are_read_against_the_slice():
    graph = Graph()
    copies, features, fused = graph.dim("copies", width=1), graph.dim("features", width=1), graph.dim("fused", width=1)
    x = graph.input("x", (copies, features), encoding="dense")
    sliced = graph.bias(x, "sliced", dims=(features,), param_name="shared", param_dims=(fused,),
                        param_slice=(Fraction(0), Fraction(1, 2)))
    bare = graph.bias(graph.input("y", (features,), encoding="dense"), "bare", dims=(features,), param_name="own",
                      param_dims=(fused,), param_slice=(Fraction(1, 2), Fraction(1)))
    graph.loss(sliced)
    graph.loss(bare)
    assert sliced.producer.has_copies
    assert not bare.producer.has_copies


def test_mup_head_is_independent_of_its_input_at_init():
    (c,) = init_provenance(mlp(depth=2)).contractions
    assert c.op == "W_out" and not c.coherent


def test_weight_reuse_makes_init_contractions_coherent():
    # the engine now reads this analysis (Assumptions.init_coherent's default): no disagreement; forcing the old CLT
    # reading (init_coherent=()) brings back the two the TP limit found
    assert coherence_disagreements(deep_transformer(tied=True)) == []
    tied = coherence_disagreements(deep_transformer(tied=True), init_coherent=())
    assert [(c.op, c.coherent, c.engine) for c in tied] == [("unembed", True, False)]
    qk = coherence_disagreements(attention_graph(shared_qk=True, scale_heads=False), init_coherent=())
    assert [(c.op, c.coherent) for c in qk] == [("scores", True)]


def test_transpose_after_matrix_is_a_z_dot_site():
    assert init_provenance(mlp_autoencoder_tied()).zdot == ["W_dec"]


READS = {    # a code-sized output of the sum over hidden of a, b (target "s")
    "contract": lambda g, a, b, x, code: g.attend(g.softmax(g.contract(a, b, a.dims, "s"), "probs"),
                                                  g.linear(x, code, "Vv"), "o"),
    "mix": lambda g, a, b, x, code: g.expand(g.mix(a, b, a.dims, "s"), (code,), "o", new=(0,)),
    "delta_rule": lambda g, a, b, x, code: g.delta_rule(a, b, g.linear(x, code, "Vv"), None, None, "s"),
}


def shared_code_sum(read: str, tied: bool = True) -> Graph:
    """A sum over W's growing side of W^T c1 with W^T c2, c1, c2 fixed-size codes of their own weights."""
    g = Graph()
    d_in, n, code = g.dim("in"), g.dim("hidden", width=1), g.dim("code")
    x = g.input("x", d_in)
    z = g.linear(g.act(g.linear(x, n, "V0"), "relu", name="h0"), code, "W")
    a = g.linear(g.linear(x, code, "V1"), n, "Wa", shared="W")
    b = g.linear(g.linear(x, code, "V2"), n, "Wb", shared="W" if tied else None)
    g.loss(g.add(z, READS[read](g, a, b, x, code), "logits"))
    return g


@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
@pytest.mark.parametrize("build,target", [(tied_roundtrip, "Wf")] + [
    (lambda tied, read=read: shared_code_sum(read, tied), "s") for read in READS], ids=["linear", *READS])
def test_a_round_trip_through_a_fixed_side_reads_the_limits_forward_order(build, target, tied, optimizer):
    """Sums over W's growing side of W^T c's, c fixed-size: given c, sum_i W_ki W_ji c_j has the coherent diagonal
    n sigma^2 c_k, though c's sources make the whole product odd. The target's init order is the TP limit's (untied: the
    CLT control)."""
    d = derive_for(build(tied), optimizer)
    result = limit_reference(d, {"in": 8, "hidden": 16, "code": 8, "ctx": 4}, lr=base_lr(d.graph, optimizer), steps=1,
                             robust=0, virtual=32, sample=128)
    (row,) = [r for r in result.rows if (r.quantity, r.name, r.step) == ("forward", target, 0)]
    assert (row.kind, row.engine) == ("agree", row.tp)


def head_scores(merged: bool) -> Graph:
    """Scores of q, k from independent maps onto (heads, hd), heads growing: summed over (heads, hd), or over d_model
    after a reshape merges them (a source of heads read over a dim that does not name it)."""
    g = Graph()
    d_in, hd, code = g.dim("in"), g.dim("hd"), g.dim("code")
    heads, d = g.dim("heads", width=1), g.dim("d_model", width=1)
    x = g.input("x", d_in)
    q, k = (g.linear(x, (heads, hd), name) for name in ("Wq", "Wk"))
    if merged:
        q, k = g.reshape(q, (d,), "q"), g.reshape(k, (d,), "k")
    s = g.contract(q, k, (d,) if merged else (heads, hd), "s")
    g.loss(g.attend(g.softmax(s, "probs"), g.linear(x, code, "Vv"), "o"))
    return g


def test_a_reshape_does_not_change_a_sum_s_coherence(monkeypatch):
    """Merging the summed dims by a reshape leaves the scores' verdict and order as without it, and both are the TP
    limit's (whose sums read a source of heads as varying along the d_model a regroup merges it into,
    `Layout.regrouped`).
    Planted mutant: dropping sources by the summed dims' names reads the merged sum coherent."""
    base = {"in": 8, "heads": 4, "hd": 4, "d_model": 16, "code": 8, "ctx": 4}
    plain, merged = (derive_for(head_scores(m), SGD) for m in (False, True))
    for d in (plain, merged):
        result = limit_reference(d, base, lr=base_lr(d.graph, SGD), steps=1, robust=0, virtual=32, sample=128)
        (row,) = [r for r in result.rows if (r.quantity, r.name, r.step) == ("forward", "s", 0)]
        assert (row.kind, row.engine) == ("agree", row.tp)
    assert merged.forward["s"] == plain.forward["s"]

    def verdict(graph):
        return [c.coherent for c in init_provenance(graph).contractions if c.op == "s"]
    expected = verdict(plain.graph)
    assert verdict(merged.graph) == expected
    graph = head_scores(True)
    by_name = source_mask(k for name, p in graph.params.items() if "d_model" not in {d.name for d in p.shape}
                          for k in (name, name + OWN))
    monkeypatch.setattr(provenance, "without_fixed", lambda parity, out, over: Parity.of(parity).without(by_name))
    assert verdict(graph) != expected


@pytest.mark.parametrize("op", ["scale", "permute"])
def test_an_op_keeping_its_input_s_dims_links_none_of_them(op):
    """A constant scale (or a permutation) of an (a, b) tensor maps no dim onto another: a sum over b of a part odd
    only in a source of a reads as without it (LLN), while a reshape merging (h, f) into d carries a source of h to one
    varying along d (`Layout.regrouped`), which a sum over d reads as a sum over h reads the source, and which is the
    source's own draw: its product with the unmerged source is even."""
    g = Graph()
    d_in, a, b = g.dim("in"), g.dim("a", width=1), g.dim("b", width=1)
    h, f, d = g.dim("h", width=1), g.dim("f"), g.dim("d", width=1)
    x = g.input("x", d_in)
    y = g.linear(x, (a, b), "W")
    y = g.scale(y, Mono.of(), "y") if op == "scale" else g.reshape(y, (b, a), "y", order=(1, 0))
    z = g.reshape(g.linear(x, (h, f), "Q"), (d,), "z")
    g.loss(g.add(g.linear(y, d_in, "head"), g.linear(z, d_in, "h2"), "l"))
    base = {"in": 4, "a": 2, "b": 2, "h": 4, "f": 4, "d": 16}
    layout = Layout(g, base, 8)
    layout.add_source("V", [a])
    layout.add_source("U", [h])
    kept, merged = (regroup(t.producer, base) for t in (y, z))
    assert layout.regrouped({"V": -1}, kept) == {"V": -1}
    assert layout.sum_of(layout.regrouped({"V": -1}, kept), [b])[1:] == layout.sum_of({}, [b])[1:]
    assert layout.sum_of(layout.regrouped({"U": -1}, merged), [d])[1:] == layout.sum_of({"U": -1}, [h])[1:]
    assert layout.sum_of({"U": -1}, [d])[1:] == layout.sum_of({}, [d])[1:]        # a source of h left unmerged
    carried = layout.regrouped({"U": -1}, merged)
    assert layout.sum_of(par_mul(carried, {"U": -1}), [d])[1:] == layout.sum_of({}, [d])[1:]   # one draw: U U is even


def test_a_matrix_with_one_name_on_both_sides_splits_its_index_spaces():
    """attnres merges heads into d_model and W_o (d_model x d_model) reads it: W_o's input side is another index space
    than the residual's, so `spaces.split` gives it its own dim (W_o's sides then differ), the merge maps a source of
    heads onto that space only, and a residual source (unembed) is unchanged by the merge's gradient map. A graph with
    one space per name is returned as is."""
    from tensor_engine.primitives.depth_read import attnres_graph
    from tensor_engine.tp.spaces import SPACE, split

    graph = attnres_graph(layers=1)
    base = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
    split_graph, split_base = split(graph, base)
    merged = f"d_model{SPACE}2"
    w_o = split_graph.params["W_o0"]
    assert [d.name for d in w_o.out_dims + w_o.in_dims] == ["d_model", merged] and split_base[merged] == 16
    assert [d.name for d in split_graph.tensors["merge0"].dims] == [merged]
    layout = Layout(split_graph, split_base, 2)
    layout.add_source("V", [split_graph.dims["heads"]])
    layout.add_source("U", [split_graph.dims["d_model"]])
    segments = regroup(split_graph.tensors["merge0"].producer, split_base)
    assert layout.dims(next(iter(layout.regrouped({"V": -1}, segments)))) == {merged}
    inverse = tuple((after, before) for before, after in segments)
    assert layout.regrouped({"U": -1}, inverse) == {"U": -1}
    plain = mlp(depth=1)
    assert split(plain, {n: 8 for n in plain.dims})[0] is plain

    g = Graph()             # a traced square weight records its stored shape: its axes are the weight's two sides
    b = g.dim("b", width=1)
    h = g.linear(g.linear(g.input("x", g.dim("in")), b, "W_in"), b, "W")
    h.producer.attrs["parameter_shape"] = (b, b)
    g.loss(g.linear(h, g.dim("out"), "W_out"))
    split_graph, _ = split(g, {"in": 4, "b": 8, "out": 4})
    w = split_graph.params["W"]
    assert {d.name for d in w.shape} == {"b", f"b{SPACE}2"}
    assert sorted(d.name for d in split_graph.tensors["W"].producer.attrs["parameter_shape"]) == sorted(
        d.name for d in w.shape)

    g = Graph()             # a transposed use reads the out side: W^T maps W's output space back to its input space
    b = g.dim("b", width=1)
    h = g.linear(g.input("x", g.dim("in")), b, "W_in")
    back = g.linear(g.linear(h, b, "W"), b, "W_t", shared="W", parameter_transpose=True)
    g.loss(g.linear(back, g.dim("out"), "W_out"))
    split_graph, _ = split(g, {"in": 4, "b": 8, "out": 4})
    names = {t: split_graph.tensors[t].dims[0].name for t in ("W_in", "W", "W_t")}
    assert names["W_in"] == names["W_t"] != names["W"]

    g = Graph()             # a dim already named as a split one would be reused: refused
    b, taken = g.dim("b", width=1), g.dim(f"b{SPACE}2", width=1)
    g.loss(g.linear(g.linear(g.linear(g.input("x", g.dim("in")), b, "W_in"), b, "W"), taken, "W_c"))
    with pytest.raises(ValueError, match="separates a dim's name"):
        split(g, {"in": 4, "b": 8, f"b{SPACE}2": 8})


@pytest.mark.parametrize("copies", ["b", "c"])
def test_axes_are_linked_by_position_not_by_name(copies):
    """A vector of a expanded to (copies, a), then a linear of a to b, summed over physical axis 2 (the copies): the
    output's two axes are the copies and W's output rows (two spaces even when both are named b), linked by the
    expand's and the linear's declarations (`Primitive.axis_links`). The sum over the copies reads W's source as not
    varying (a law of large numbers, r^1), over the rows as varying (CLT, r^1/2), and the reduction's ``over`` names
    the copies' space; the same for the copy axis named c. A weight with two axes of one name on one side keeps them
    apart, and a contraction links its operands' summed axes (q, k) but not the values' (v)."""
    from tensor_engine.tp.spaces import split

    g = Graph()
    a, b = g.dim("a", width=1), g.dim("b", width=1)
    c = b if copies == "b" else g.dim("c", width=1)
    x = g.input("x", g.dim("in"), encoding="dense")
    rows = g.linear(g.expand(g.linear(x, a, "W_in"), (c, a), "copied", new=(0,)), b, "W", over=(a,))
    summed = g.feature_reduce(rows, (c,), (b,), "summed", "sum", (2,), False)
    g.loss(g.linear(summed, g.dim("out"), "W_out"))
    split_graph, base = split(g, {"in": 4, "a": 8, "b": 8, "c": 8, "out": 4})
    copy_axis, row_axis = split_graph.tensors["W"].dims
    assert copy_axis != row_axis and split_graph.params["W"].out_dims == (row_axis,)
    assert split_graph.tensors["summed"].producer.attrs["over"] == (copy_axis,)
    layout = Layout(split_graph, base, 2)
    layout.add_source("W", split_graph.params["W"].shape)
    assert layout.sum_of({"W": -1}, [copy_axis])[1:] == (Fraction(1), False)
    assert layout.sum_of({"W": -1}, [row_axis])[1:] == (Fraction(1, 2), True)

    g = Graph()             # a weight's output side of two b axes: each its own space, the reader's prefix the first
    b = g.dim("b", width=1)
    wide = g.linear(g.input("x", g.dim("in")), (b, b), "W_in")
    g.loss(g.linear(g.linear(wide, b, "W", over=(b,)), g.dim("out"), "W_out"))
    split_graph, _ = split(g, {"in": 4, "b": 8, "out": 4})
    first, second = split_graph.params["W_in"].out_dims
    assert first != second and split_graph.params["W"].in_dims == (second,)
    assert split_graph.tensors["W"].dims[0] == first and split_graph.tensors["W"].dims[1] not in (first, second)

    attention, _ = split(*(lambda t: (t, {n: 8 for n in t.dims}))(transformer(n_layers=1)))
    head_dim = {w: attention.params[w].out_dims[-1] for w in ("W_q0", "W_k0", "W_v0")}
    assert head_dim["W_q0"] == head_dim["W_k0"] != head_dim["W_v0"]


def test_traced_selects_and_grouped_convs_link_by_position():
    """Traced: (w, w) unbound along its first axis keeps the second (the frontend names both n8; the kept axis is the
    second's space, not the removed one's), and a grouped conv's merged channels are not its group axis (it splits;
    a depthwise conv's channels are)."""
    import torch
    from torch import nn
    from tensor_engine.frontend import trace
    from tensor_engine.tp.spaces import split

    class Unbind(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.w, self.a, self.b = w, nn.Linear(4, 3 * w * w, bias=False), nn.Linear(w, 3, bias=False)

        def forward(self, x):       # a select along a fixed-extent axis (one of n width coordinates is refused)
            return self.b(self.a(x).view(*x.shape[:2], 3, self.w, self.w).unbind(2)[0])

    graph = trace(Unbind, lambda m: (torch.randn(2, 5, 4),), (8, 16), {"x": "BTC"}).graph
    split_graph, _ = split(graph, {n: 8 for n in graph.dims})
    viewed = next(op for op in split_graph.ops if "physical_index" in op.attrs)
    assert viewed.output.dims == viewed.inputs[0].dims[1:] and viewed.output.dims[0] != viewed.output.dims[1]

    class Conv(nn.Module):
        def __init__(self, w, groups):
            super().__init__()
            self.conv = nn.Conv2d(w, 2 * w, 3, groups=groups or w, bias=False)

        def forward(self, x):
            return self.conv(x)

    for groups in (2, None):
        graph = trace(lambda w: Conv(w, groups), lambda m: (torch.randn(1, m.conv.in_channels, 8, 8),), (8, 16),
                      {"x": "BCHW"}).graph
        conv = next(op for op in split(graph, {n: 8 for n in graph.dims})[0].ops if op.param is not None)
        assert (conv.inputs[0].dims == conv.param.group_dims) == (groups is None)


SIZES = {"a": 2, "b": 4, "c": 5, "in": 3, "d": 8, "h": 2, "taps": 2, "e": 6, "e2": 3}


def _executed_shape(layout) -> tuple:
    from tensor_engine.graph import Dim
    return tuple(2 if e == "batch" else SIZES[e.name] if isinstance(e, Dim) else e if isinstance(e, int) else 3
                 for e in layout)          # a position axis: 3 (its count, a Mono or "position" when canonical)


def _kept_coordinates(op, layout) -> set[tuple[int, int]]:
    """Run the op on an input in its executed ``layout`` whose entries are their own flat index: the (output feature
    axis, input feature axis) pairs along which every output entry sits at its source's coordinate. The output's
    feature axes are where its primitive lays them (`output_layout`), else trailing (`Reshape.run`'s feature reshape)."""
    import torch
    from types import SimpleNamespace
    from tensor_engine.graph import Dim
    from tensor_engine.primitives import of

    shape = _executed_shape(layout)
    x = torch.arange(math.prod(shape)).reshape(shape)
    y = of(op).run(op, [x], None, SimpleNamespace(size=lambda d: SIZES[d.name], runtime_size=None))
    out_layout = of(op).output_layout(op)
    y_at = ([i for i, e in enumerate(out_layout) if isinstance(e, Dim)] if out_layout is not None
            else list(range(y.ndim - len(op.output.dims), y.ndim)))
    x_at = [i for i, e in enumerate(layout) if isinstance(e, Dim)]
    source = torch.stack(torch.unravel_index(y.reshape(-1), shape))          # (input axis, output entry)
    target = torch.stack(torch.unravel_index(torch.arange(y.numel()), y.shape))
    return {(j, k) for j, q in enumerate(y_at) for k, p in enumerate(x_at) if bool((source[p] == target[q]).all())}


def _declared(op) -> set[tuple[int, int]]:
    """The (output axis, input axis) pairs the op's links join (`Primitive.axis_links`)."""
    from tensor_engine.primitives import of
    pairs = set()
    for group in of(op).axis_links(op):
        outs, ins = [s[1] for s in group if s[0] == "out"], [s[2] for s in group if s[0] == "in"]
        pairs |= {(j, k) for j in outs for k in ins}
    return pairs


def test_reshape_links_are_the_executed_index_map():
    """Every declared reshape link (`Reshape.axis_links`, `Unfold.axis_links`) is an axis along which the executed op
    (`run`, on an input whose entries are their flat indices) keeps each entry's coordinate: a feature swap (also of
    two b axes, crosswise), an unbind of one of two b axes, row-major regroups keeping their end dims (a split and a
    merge in the middle), select regroups (the selected axis kept by none; one changing the feature rank), a tensor
    unfold, a traced (B, a, T, b) -> (B, T, a b) keeping none, and a traced ``physical_shape`` moving a past the
    position axis, (B, T, a, b) -> (B, a, T, b), which keeps b only (a's coordinate is not kept: a link by its
    unchanged logical dims would join two spaces). An input whose executed layout is not recorded is read as the
    canonical (batch, position, *dims) only where that keeps every feature, each a distinct dim (a traced regroup of
    the positions): a permutation the canonical reading contradicts (its declared output is not the permuted dims) or
    of repeated dims, a select or a regroup that would move a feature there is refused, and so is a select whose
    declared output is not what it leaves."""
    from fractions import Fraction as F

    g = Graph()
    a, b, c, d = g.dim("a", width=1), g.dim("b", width=1), g.dim("c", width=1), g.dim("d", width=2)
    h, taps = g.dim("h", width=1), g.dim("taps", base_size=2)
    e, e2 = g.dim("e", width=1), g.dim("e2", width=1)

    def source(dims, layout=None):
        t = g.linear(g.input(f"x{len(g.tensors)}", g.dim(f"in{len(g.tensors)}", base_size=3)), dims,
                     f"W{len(g.tensors)}")
        t.layout = layout if layout is not None else t.layout
        return t

    cases = [(g.reshape(source((a, b)), (b, a), "swap", order=(0, 1, 3, 2)).producer, {(0, 1), (1, 0)}),
             (g.reshape(source((b, b)), (b, b), "same", order=(0, 1, 3, 2)).producer, {(0, 1), (1, 0)}),
             (g.reshape(source((c, a, b)), (c, d), "merge").producer, {(0, 0)}),
             (g.reshape(source((c, d, e)), (c, a, b, e), "middle split").producer, {(0, 0), (3, 2)}),
             (g.reshape(source((c, a, b, e)), (c, d, e), "middle merge").producer, {(0, 0), (2, 3)}),
             (g.slice(source((a, b)), (b,), "fewer", select={0: (F(0), F(1, 2))}).producer, {(0, 1)}),
             (g.slice(source((c, a, b)), (c, a, h), "half", select={2: (F(0), F(1, 2))}).producer, {(0, 0), (1, 1)}),
             (g.slice(source((c, h, b, e)), (c, h, b, e2), "past", select={1: (F(0), F(1, 2))}).producer, {(0, 0)}),
             (g.unfold(source((a,), ("batch", 3, a)), (a, taps), "windows",
                       {"kind": "tensor", "dimension": 1, "size": 2, "step": 1}).producer, {(0, 0)})]
    unbind = g.slice(source((b, b)), (b,), "unbind").producer
    unbind.attrs["physical_index"] = (2, 0)
    moved = g.reshape(source((a, b), ("batch", 3, a, b)), (a, b), "moved").producer
    moved.attrs.update(physical_shape=("batch", a, 3, b), source_batch_axis=0)
    merged = g.reshape(source((a, b), ("batch", a, 3, b)), (d,), "merged").producer      # (B, a, T, b) -> (B, T, a b)
    merged.attrs.update(physical_shape=("batch", 3, d), source_batch_axis=0)
    cases += [(unbind, {(0, 1)}), (moved, {(1, 1)}), (merged, set())]
    for op, links in cases:
        kept = _kept_coordinates(op, op.inputs[0].physical_layout)
        assert _declared(op) == links and links <= kept, (op.output.name, _declared(op), kept)
    assert (0, 0) not in _kept_coordinates(moved, moved.inputs[0].physical_layout)
    from tensor_engine.primitives.reshape import _row_major_kept
    assert _row_major_kept(("infer", a, b), ("infer", a, d)) == []     # each side infers its own extent

    positions = g.slice(source((a, b)), (a, b), "positions").producer
    positions.inputs[0].layout = None
    positions.attrs.update(physical_shape=("batch", 3, a, b), source_batch_axis=0)
    assert _declared(positions) == {(0, 0), (1, 1)} <= _kept_coordinates(positions, ("batch", 3, a, b))
    for dims, attrs in (((a, b), {"order": (0, 1, 3, 2)}), ((b, b), {"order": (0, 2, 1, 3)}),
                        ((a, b), {"physical_index": (2, 0)}), ((a, b), {"physical_shape": ("batch", a, 3, b)})):
        op = g.slice(source(dims, ()), dims, f"unrecorded{len(g.tensors)}").producer
        op.inputs[0].layout = None
        op.attrs.update(attrs)
        with pytest.raises(NotImplementedError, match="executed layout is not recorded"):
            _declared(op)
    trailing = g.reshape(source((a, d), ("batch", a, 2, d)), (a, b, a), "trailing").producer     # a non-feature last
    with pytest.raises(NotImplementedError, match="not its trailing axes"):
        _declared(trailing)
    wrong = g.slice(source((a, b)), (a,), "wrong").producer          # executed, axis 2 (a) goes: b is left
    wrong.attrs["physical_index"] = (2, 0)
    with pytest.raises(NotImplementedError, match="does not hold its dims"):
        _declared(wrong)


def test_a_feature_reduction_pairs_each_reduced_dim_with_its_own_axis():
    """``over`` (b, c) reduced at physical axes (4, 3), which select (c, b): each entry names the axis holding its dim,
    so the split graph's ``over`` is those axes' spaces; the retained a is linked to the output, and executed the output
    varies along it exactly as the input's a does."""
    import torch
    from types import SimpleNamespace
    from tensor_engine.primitives import of
    from tensor_engine.tp.spaces import split

    g = Graph()
    a, b, c = g.dim("a", width=1), g.dim("b", width=1), g.dim("c", width=1)
    x = g.linear(g.input("x", g.dim("in")), (a, b, c), "W")
    reduced = g.feature_reduce(x, (b, c), (a,), "reduced", "sum", (4, 3), False)
    g.loss(g.linear(reduced, g.dim("out"), "W_out"))
    op = reduced.producer
    assert _declared(op) == {(0, 0)}
    split_graph, _ = split(g, {"in": 3, "a": 2, "b": 4, "c": 5, "out": 3})
    new = split_graph.tensors["reduced"].producer
    assert new.attrs["over"] == (new.inputs[0].dims[1], new.inputs[0].dims[2])
    shape = (2, 1, 2, 4, 5)
    along = torch.arange(2.0).reshape(1, 1, 2, 1, 1).expand(shape)          # the input's a coordinate
    ctx = SimpleNamespace(factor=lambda op: 1.0, ratios={"width": 1.0}, numel=lambda dims: math.prod(SIZES[d.name] for d in dims))
    y = of(op).run(op, [along], None, ctx)
    torch.testing.assert_close(y / y[..., 1:].mean(), torch.arange(2.0).expand_as(y))


def test_a_fold_of_three_views_is_read_as_one_draw_on_its_first_sum():
    """A source carried by regroups onto b and onto c, multiplied with itself (S S#b S#c, all odd): `along` folds them
    into one view varying along a, b and c before it reads its masks, so a sum over an unrelated dim e is a law of
    large numbers on the first call too (masks read first kept the new view as varying: CLT, mean read as zero)."""
    g = Graph()
    a, b, c, e = (g.dim(n, width=1) for n in "abce")
    layout = Layout(g, {"a": 4, "b": 4, "c": 4, "e": 4}, 8)
    layout.add_source("S", [a])
    parity = par_mul(par_mul({"S": -1}, layout.regrouped({"S": -1}, ((frozenset("a"), frozenset("b")),))),
                     layout.regrouped({"S": -1}, ((frozenset("a"), frozenset("c")),)))
    lln = layout.sum_of({}, [e])
    assert layout.sum_of(parity, [e]) == lln
    assert layout.sum_of(parity, [e]) == lln
    assert layout.sum_of(parity, [a])[2]


def test_a_gaussian_basis_reads_a_column_and_its_view_as_one_draw():
    """A basis column odd in a source of a, against a vector odd in that source's view on b (`Layout.regrouped`), over
    b's coordinates: one draw squared, so their moment is not a parity zero; `along` reads their product, not each
    side (on the column alone it drops the source, which does not vary along b). An independent source of b is."""
    import torch
    from tensor_engine.tp.gaussian import _Basis

    g = Graph()
    a, b = g.dim("a", width=1), g.dim("b", width=1)
    layout = Layout(g, {"a": 4, "b": 4}, 2)
    layout.add_source("S", [a])
    layout.add_source("T", [b])
    view = layout.regrouped({"S": -1}, ((frozenset("a"), frozenset("b")),))
    basis = _Basis(8, torch.float64, zero_odd=True, along=lambda parity: layout.along(parity, [b]))
    x = torch.randn(8, 1, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    basis.extend(x, {"S": -1}, basis.gram_with(x, {"S": -1}), x.T @ x / 8, 1e-9)
    assert basis.odd(view).tolist() == [False]
    assert basis.odd({"T": -1}).tolist() == [True]


def test_muon_hidden_updates_are_finite_rank():
    rows = {u.param: u for u in update_structures(mlp(depth=2), MUON)}
    assert not rows["W_h1"].agrees               # configured flat (rank ~ n); TP: rank B*P
    assert rows["W_in"].agrees and rows["W_out"].agrees     # a fixed side caps the rank either way


def only_transient(orders) -> bool:
    """`orders` states the transient reading and, where some order rests on it, the training-scale alignment only."""
    return orders.stated == (TRANSIENT_PROPAGATION, *((TRAINED_ALIGNMENT,) if orders.trained_alignment else ()))

def test_first_steps_of_zero_init_readout():
    f = first_steps(mlp_zero_readout())
    assert f["update"] == {"W_out": 1, "W_h1": 2, "W_in": 2}
    assert f["delta"]["h1"] == 2 and f["delta"]["W_out"] == 1


def test_rank_bottleneck_onset_from_the_graph():
    """Rank-bottleneck transient orders for normalised and gradient-linear steps."""
    g = lora_stack()
    sign = orders(derive_for(g, ADAM), ADAM, damping=False)
    assert only_transient(sign)
    f = first_steps(g, orders=sign)
    assert {p: f["update_order"][p] for p in ("W_up_A", "W_up_B")} == {"W_up_A": 2, "W_up_B": 1}
    assert f["delta_order"]["unembed"] == f["delta_order"]["W_up_A"] == 2
    assert sign.first("grad", "W_up_B") == 3
    assert sign.at("grad", "W_up_B", 1) == sign.steady["grad"]["W_up_B"] - n(width="1/2")
    adapters = {"W_up_A", "W_up_B", "W_down_A", "W_down_B"}
    for opt, damping in ((SGD, True), (ADAM, True)):
        o = orders(derive_for(g, opt), opt, damping=damping)
        assert only_transient(o)
        assert adapters.isdisjoint(first_steps(g, orders=o)["update_order"])
        # The final two entries are the independently witnessed fixed point, not merely a late transient.
        for quantity in ("grad", "update", "tensor_grad", "delta"):
            states = getattr(o, quantity)
            assert len(states) >= 2 and states[-2] == states[-1]
        for state in o.update[-2:]:
            assert {p: state[p] for p in adapters} == {
                "W_up_A": n(width="-3/2"), "W_up_B": n(width="-1/2"),
                "W_down_A": n(width="-3/2"), "W_down_B": n(width="-1/2"),
            }
        for state in o.grad[-2:]:
            assert {p: state[p] for p in adapters} == {
                "W_up_A": n(width="-1/2", depth="-1"), "W_up_B": n(width="-3/2", depth="-1"),
                "W_down_A": n(width="-1/2", depth="-1"), "W_down_B": n(width="-3/2", depth="-1"),
            }
        for state in o.delta[-2:]:
            assert state["W_up_A"] == state["W_down_A"] == n(width="-1/2")
            assert state["W_up_B"] == state["W_down_B"] == state["unembed"] == n(width="-1")
        for state in o.tensor_grad[-2:]:
            assert state["W_up_A"] == state["W_down_A"] == n(width="-1/2", depth="-1")
            assert state["W_up_B"] == state["W_down_B"] == n(width="-1", depth="-1")


def test_nonproduct_persistent_deficit_does_not_claim_product_onset(monkeypatch):
    from dataclasses import replace
    import importlib

    from tensor_engine.assumptions import GradientScale

    module = importlib.import_module("tensor_engine.onset")
    derivation = derive_for(mlp(depth=2, biases=False), SGD)
    real_state = module.state
    training = real_state(
        derivation, derivation.scales,
        replace(derivation.assumptions, gradient_scale=GradientScale.TRAINING))[2]
    at_init = real_state(
        derivation, derivation.scales,
        replace(derivation.assumptions, gradient_scale=GradientScale.INIT))[2]
    calls = 0

    def deficient_state(derived, scales, assumptions, forward=None):
        nonlocal calls
        calls += 1
        change, tensor_grad, grads = real_state(derived, scales, assumptions, forward)
        if calls > 2:
            for param in training:
                update = derivation.scales[param].mu - n(width=1)
                grads[param] = update - derivation.scales[param].mu + training[param].max(at_init[param])
        return change, tensor_grad, grads

    monkeypatch.setattr(module, "state", deficient_state)
    result = module.orders(derivation, SGD, damping=False)

    assert result.first("update", "W_h1") is None
    assert result.at("update", "W_h1", 100) == result.steady["update"]["W_h1"] - n(width=1)
    assert only_transient(result)
    assert not hasattr(result, "logarithmic_onset_coefficient")


def test_linearised_product_onset_matches_executed_gradient_descent():
    import torch

    left_lr, right_lr, cross_scale = 0.5, 0.125, 0.75
    prediction = linearized_logarithmic_onset(
        0.5, left_lr, right_lr, -cross_scale, -cross_scale)

    left = torch.tensor(math.sqrt(left_lr), dtype=torch.float64, requires_grad=True)
    right = torch.tensor(math.sqrt(right_lr), dtype=torch.float64, requires_grad=True)
    before = (left.item(), right.item())
    loss = -cross_scale * left * right
    left_grad, right_grad = torch.autograd.grad(loss, (left, right))
    after = (left.item() - left_lr * left_grad.item(), right.item() - right_lr * right_grad.item())
    executed_growth = (after[0] / before[0], after[1] / before[1])

    assert prediction.deficit == 0.5
    assert tuple(math.log(value) for value in executed_growth) == pytest.approx(
        (prediction.log_growth_factor, prediction.log_growth_factor))
    assert prediction.log_width_coefficient == pytest.approx(
        prediction.deficit / prediction.log_growth_factor)
    with pytest.raises(ValueError, match="two positive finite learning rates"):
        linearized_log_growth_factor(0.5, 0.0, -0.25, -0.25)
    with pytest.raises(ValueError, match="equal signs"):
        linearized_log_growth_factor(0.5, 0.5, -0.25, 0.25)

    tiny = linearized_logarithmic_onset(0.5, 2 ** -54, 2 ** -54, -1.0, -1.0)
    assert tiny.log_growth_factor == pytest.approx(math.log1p(2 ** -54))
    assert tiny.log_width_coefficient == pytest.approx(0.5 / math.log1p(2 ** -54))


def test_linearised_growth_factor_is_range_safe_before_cancellation():
    underflow_first = linearized_log_growth_factor(1e-300, 1e-300, -1e300, -1e300)
    overflow_first = linearized_log_growth_factor(1e300, 1e300, -1e-300, -1e-300)

    assert underflow_first == pytest.approx(math.log(2.0))
    assert overflow_first == pytest.approx(math.log(2.0))
    huge = linearized_log_growth_factor(1e200, 1e200, 1e200, 1e200)
    assert huge == pytest.approx(2 * math.log(1e200))
    with pytest.raises(ValueError, match="underflows"):
        linearized_log_growth_factor(1e-200, 1e-200, 1e-200, 1e-200)
    with pytest.raises(ValueError, match="coefficient is not representable"):
        linearized_logarithmic_onset(0.5, 1e-160, 1e-160, 1e-160, 1e-160)


def test_linearised_product_onset_predicts_recurrence_log_width_slope():
    import numpy as np

    learning_rate = 0.6
    cross_gradient = -1.0
    prediction = linearized_logarithmic_onset(
        0.5, learning_rate, learning_rate, cross_gradient, cross_gradient)
    widths = 2.0 ** np.arange(10, 41)
    crossing = []
    for width in widths:
        left = right = width ** -prediction.deficit
        for step in range(100):
            if abs((left + right) / 2) >= 0.25:
                crossing.append(step)
                break
            left, right = (left - learning_rate * cross_gradient * right,
                           right - learning_rate * cross_gradient * left)
        else:
            raise AssertionError(f"recurrence did not cross for width {width:g}")
    measured, _ = np.polyfit(np.log(widths), crossing, 1)

    assert measured == pytest.approx(prediction.log_width_coefficient, abs=0.015)
    assert abs(measured - 1.0 / prediction.log_growth_factor) > 0.5


def _crossing_slopes(rng, exponent: float, learning_rate: float, cross_gradient: float, *, experiments: int,
                     samples: int = 192, horizon: int = 12):
    """Restricted-mean crossing-time slope; horizon+1 represents right censoring."""
    import numpy as np

    widths = np.array([64, 128, 256, 512, 1024], dtype=float)
    crossing = []
    censored = []
    for width in widths:
        left = np.zeros((experiments, samples))
        right = np.zeros((experiments, samples))
        time = np.full((experiments, samples), horizon + 1.0)
        for step in range(1, horizon + 1):
            noise = 0.1 * width ** -exponent * rng.normal(size=left.shape)
            left, right = (left - learning_rate * cross_gradient * right + noise,
                           right - learning_rate * cross_gradient * left + noise)
            newly = (time == horizon + 1) & (np.abs((left + right) / 2) >= 0.25)
            time[newly] = step
        crossing.append(time.mean(axis=1))
        censored.append(np.mean(time == horizon + 1, axis=1))
    slopes = np.polyfit(np.log(widths), np.stack(crossing), 1)[0]
    return slopes, np.mean(censored, axis=0)


def _wilson_interval(successes: int, trials: int, z: float = 3.0) -> tuple[float, float]:
    rate = successes / trials
    denominator = 1 + z ** 2 / trials
    centre = (rate + z ** 2 / (2 * trials)) / denominator
    half_width = z * math.sqrt(rate * (1 - rate) / trials + z ** 2 / (4 * trials ** 2)) / denominator
    return centre - half_width, centre + half_width


def _extreme_rank(reference, candidate, rng):
    """Whether each candidate has either extreme rank, with independent tie breaking."""
    import numpy as np

    reference_ties = rng.random(reference.shape)
    candidate_ties = rng.random(candidate.shape)
    below = (reference < candidate[:, None]) | (
        (reference == candidate[:, None]) & (reference_ties < candidate_ties[:, None]))
    rank = 1 + np.sum(below, axis=1)
    return (rank == 1) | (rank == reference.shape[1] + 1)


@pytest.mark.slow
def test_censored_recurrence_detector_has_calibrated_size_and_power():
    """Independent trials calibrate detector size and power for materially censored crossings."""
    import numpy as np

    learning_rate = 0.6
    cross_gradient = -1.0
    prediction = linearized_logarithmic_onset(
        0.5, learning_rate, learning_rate, cross_gradient, cross_gradient)
    samples = 192
    trials, rank_size = 256, 40
    rng = np.random.default_rng(814)
    null, null_censoring = _crossing_slopes(
        rng, prediction.deficit, learning_rate, cross_gradient,
        experiments=trials * rank_size, samples=samples)
    null = null.reshape(trials, rank_size)
    alternative, _ = _crossing_slopes(
        rng, 1.0, learning_rate, cross_gradient, experiments=trials, samples=samples)
    references, null_candidates = null[:, :-1], null[:, -1]
    null_rejections = int(np.sum(_extreme_rank(references, null_candidates, rng)))
    alternative_rejections = int(np.sum(_extreme_rank(references, alternative, rng)))
    null_rate = null_rejections / trials
    power_interval = _wilson_interval(alternative_rejections, trials)

    assert 0.1 < np.mean(null_censoring) < 0.3
    # Exact exchangeable rank size is 2/40; 5..23 is the predeclared central 99% Binomial(256, .05) band.
    assert 5 / trials <= null_rate <= 23 / trials
    assert power_interval[0] > 0.9


MODELS = {"mlp": lambda: mlp(depth=3), "transformer": transformer, "deep": deep_transformer}


@copied
def derived(model, opt):
    """`derive_for` of the named `MODELS` graph, a fresh copy per call."""
    return derive_for(MODELS[model](), opt)


def test_the_shared_derivation_equals_a_fresh_one_and_follows_every_argument():
    hit, fresh = derived("mlp", SGD), derive_for(MODELS["mlp"](), SGD)
    observed = lambda d: repr((d.params, d.scales, d.delta, d.grad))  # noqa: E731
    assert observed(hit) == observed(fresh)
    assert repr(derived("mlp", ADAM).params) != repr(hit.params)
    assert repr(derived("transformer", SGD).params) != repr(hit.params)


@pytest.mark.parametrize("build", MODELS, ids=list)
@pytest.mark.parametrize("opt", [SGD, ADAM, MUON], ids=["sgd", "adam", "muon"])
@pytest.mark.parametrize("damping", [False, True])
def test_orders_reach_the_derivation_without_a_deficit(build, opt, damping):
    """At the derivation's own scales a state is the derivation (`solve.state`), and without a zero-init bottleneck
    every order reaches it at a fixed step."""
    d = derived(build, opt)
    o = orders(d, opt, damping=damping)
    assert o.steady["delta"] == d.delta and o.steady["tensor_grad"] == d.grad
    assert o.steady["grad"] == {p: r.grad for p, r in d.params.items() if r.param.trainable}
    late = [(q, name) for q in ("grad", "update", "tensor_grad", "delta") for name in o.steady[q]
            if o.first(q, name) is None and o.steady[q][name] is not None]
    assert late == []
    assert only_transient(o)


def test_orders_read_zero_inits_from_the_derivation():
    """A readout zeroed by ``init`` (not by the graph) delays the hidden updates to step 2, as a graph's zero init
    does."""
    d = derive_for(mlp(depth=2, biases=False), ADAM, init={"W_out": "zero"})
    o = orders(d, ADAM, damping=False)
    assert (o.first("update", "W_out"), o.first("update", "W_h1"), o.at("update", "W_h1", 1)) == (1, 2, None)


def _bias_after(bias: bool) -> Graph:
    """x -> W_in -> relu -> W_h1 [-> + zero-init b_h1] -> relu -> W_out, W_h1 summing over a dim growing in width and
    depth."""
    g = Graph()
    d_in, m, h_dim, d_out = g.dim("in"), g.dim("mid", width=1, depth=1), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.act(g.linear(g.input("x", d_in), m, "W_in"), "relu", name="h0"), h_dim, "W_h1")
    h = g.bias(h, "b_h1") if bias else h
    g.loss(g.linear(g.act(h, "relu", name="h1"), d_out, "W_out"))
    return g


@pytest.mark.parametrize("opt", [SGD, ADAM], ids=["sgd", "adam"])
def test_step_one_reads_a_zero_bias_on_every_axis(opt):
    """At step 1 the zero-init bias is zero, so the readout's input is the bias-free graph's (width and depth), and the
    readout's step-1 gradient falls below its steady one by exactly that."""
    init = {"W_h1": n(width=-1, depth=-1)}
    d = derive_for(_bias_after(True), opt, init=init)
    twin = derive_for(_bias_after(False), opt, init=init)
    shift = twin.forward["h1"] - d.forward["h1"]
    assert shift.get("depth") < 0 and shift.get("width") < 0
    o = orders(d, opt)
    assert o.at("grad", "W_out", 1) == o.steady["grad"]["W_out"] + shift


def test_a_zero_parameter_limit_drops_vanishing_groups_and_refuses_rising_ones():
    """`onset._vanishing`, zeta -> infinity faster than every axis: a min group with a falling monomial vanishes, a
    rising monomial leaves its group, and a forward rising alone (a division by the zero parameter) or falling in one
    zeta while rising in another has no limit."""
    from tensor_engine.exponents import mono_max, mono_min
    from tensor_engine.onset import _vanishing

    z, w = {"z"}, {"z", "w"}
    assert _vanishing(mono_max([n(width=-1), n(z=-1)]), z) == (n(width=-1), ONE)
    assert _vanishing(mono_min([n(width=1), n(z=1, width=-2)]), z) == (n(width=1), mono_min([n(width=1), n(width=-2)]))
    assert _vanishing(n(z=-1, width=2), z) == (None, n(width=2))
    for rising in (n(z=1), n(z=-1, w=1)):
        with pytest.raises(DerivationError, match="no limit"):
            _vanishing(rising, w)


def test_orders_follow_structural_onset_past_sixteen_steps():
    g = Graph()
    d = g.dim("d")
    inputs = [g.input(f"x{i}", d, encoding="dense") for i in range(36)]
    params = [g.linear(inputs[2 * i], d, f"W{i}", zero_init=True) for i in range(18)]
    y = inputs[-1]
    for i in reversed(range(1, 18)):
        y = g.add(inputs[2 * i + 1], g.mul(params[i], y, f"mul{i}"), f"add{i}")
    g.loss(g.mul(params[0], y, "logits"))

    assert onset(g).update["W17"] == 18
    o = orders(derive_for(g, ADAM), ADAM, damping=False)

    assert o.first("update", "W17") == 18
    assert len(o.update) > 18


def test_orders_reject_an_increasing_order_recurrence(monkeypatch):
    d = derive_for(mlp(depth=2, biases=False), SGD)
    real_state = onset_module.state
    training = real_state(d, d.scales, replace(d.assumptions, gradient_scale=GradientScale.TRAINING))[2]
    at_init = real_state(d, d.scales, replace(d.assumptions, gradient_scale=GradientScale.INIT))[2]
    calls = 0

    def increasing_state(derivation, scales, assumptions, forward=None):
        nonlocal calls
        calls += 1
        assert calls < 1000, "orders did not terminate on a strictly increasing recurrence"
        change, tensor_grad, grads = real_state(derivation, scales, assumptions, forward)
        if calls <= 2:
            return change, tensor_grad, grads
        for p in training:
            grown = scales[p].grown
            steady = d.scales[p].mu
            target = steady - Mono.of(width=1) if grown is None else (grown + steady) / 2
            grads[p] = target - d.scales[p].mu + training[p].max(at_init[p])
        return change, tensor_grad, grads

    monkeypatch.setattr(onset_module, "state", increasing_state)
    with pytest.raises(RuntimeError, match="max-plus recurrence did not reach a fixed point within") as error:
        onset_module.orders(d, SGD, damping=False)
    assert "changing quantities: update W_" in str(error.value)


def test_orders_skip_parameters_the_loss_ignores():
    g = mlp(depth=2, biases=False)
    g.linear(g.tensors["h0"], g.dims["hidden"], "W_unused")
    d = derive_for(g, ADAM)
    assert "W_unused" not in orders(d, ADAM).update[0]


def test_a_sphere_step_breaks_the_saddle():
    """A sphere-normalised step escapes the saddle."""
    g = lora_stack()
    o = orders(derive_for(g, HYPERP), HYPERP, damping=True)
    assert (o.first("update", "W_up_A"), o.first("update", "W_up_B")) == (2, 3)


def test_zero_init_attention_output_delays_qkv():
    f = first_steps(attention_graph(zero_out=True))
    assert {n: f["update"][n] for n in ("W_q", "W_k", "W_v", "W_o")} == {"W_q": 2, "W_k": 2, "W_v": 2, "W_o": 1}


def test_gaussian_product_resets_own_parities():
    """Z-hat^{Wx} (two growing sides) is a leaf of W's Gaussian family, whose law depends on x only through deterministic
    Gram entries, so the own-values flip of the embedding fixes it: a tied head reading its embedding only through W
    and a nonlinearity is CLT (Monte Carlo: (1/n) e . gelu(W e) has RMS ~ n^-1/2), while the exact sign symmetry
    still zeroes moments a flip of the embedding makes odd."""
    (c,) = init_coherence(tied_through_projection())
    assert c.op == "unembed" and not c.coherent
    par = init_provenance(tied_through_projection()).parity
    assert par["W_proj"] == {"W_proj": -1, "W_proj~": -1, "embed": -1}        # x's own-values key reset
    # e + W e: odd under the exact flip of embed (both terms flip), which the own-values keys alone would miss
    assert par_merge({"embed": -1, "embed~": -1}, par["W_proj"])["embed"] == -1


def test_odd_activations_keep_parity_sin_included():
    """A tied head reading h * phi(h) of its own embedding h: for an odd phi (tanh, sin) the product is even under
    the embedding's sign flip, so E[w h phi(h)] = 0 and the head's init contraction is a CLT sum (sigma[E] = n^-1/2, forward 1).
    Both odd and non-odd activations give unit-scale heads; sigma[E] distinguishes the CLT contraction
    for odd sin/tanh (n^-1/2) from the coherent contraction for non-odd silu (n^-1)."""
    import torch

    from tensor_engine import Graph, derive_for

    def tied(fn):
        g = Graph()
        vocab, d = g.dim("vocab"), g.dim("d", width=1)
        h = g.linear(g.input("tokens", vocab), d, "E")
        g.loss(g.linear(g.norm(g.mul(h, g.act(h, fn), "s"), "n", gain=False), vocab, "head", shared="E"))
        return g
    for fn in ("sin", "tanh"):
        (c,) = init_coherence(tied(fn))
        assert not c.coherent, fn
        d = derive_for(tied(fn), ADAM)
        assert d.params["E"].sigma == Mono.of(width="-1/2")
        assert d.forward["s"] == Mono.of(width=-1) and d.delta["s"] == Mono.of(width="-3/2")
        assert d.delta["n"] == Mono.of(width="-1/2") and d.forward["head"] == Mono()
    (c,) = init_coherence(tied("silu"))                    # not odd: h * silu(h) has a nonzero mean
    assert c.coherent
    d = derive_for(tied("silu"), ADAM)
    assert d.params["E"].sigma == Mono.of(width=-1) and d.forward["head"] == Mono()
    w = torch.randn(1_000_000, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    assert abs((w * w * torch.sin(w)).mean().item()) < 5e-3 < (w * w * torch.nn.functional.silu(w)).mean().item()


def test_coherence_diagnostic_accepts_resolved_and_explicit_tensors():
    from copy import deepcopy
    from tensor_engine import derive_for

    graph = deep_transformer(tied=True)
    resolved = derive_for(graph, ADAM).assumptions.init_coherent
    assert coherence_disagreements(graph, resolved) == []
    assert coherence_disagreements(graph, (graph.tensors["unembed"],)) == []
    assert coherence_disagreements(deepcopy(graph), resolved) == []
    foreign = deep_transformer(tied=True).tensors["unembed"]
    assert [(c.op, c.engine) for c in coherence_disagreements(graph, (foreign,))] == [("unembed", False)]


def _readout_logits():
    """Router-style logits W_r h, h = W_in x a fixed fan-in projection: an independent sum (W_r's flip zeroes it)."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("feats"), encoding="dense"), g.dim("d", width=1), "W_in")
    g.loss(g.linear(h, g.dim("experts", base_size=4), "W_r"))
    return g, "W_r"


def _delta_rule_of_relu_values():
    """delta_rule(q, k, v) with v = relu(q * k): its q . k scores are an independent sum, but its output ~ sum (q . k) v
    has E >= E[relu(q_j k_j) q_j k_j] > 0."""
    g = Graph()
    heads, dk = g.dim("heads", base_size=2), g.dim("dk", width=1)
    h = g.linear(g.input("x", g.dim("feats"), encoding="dense"), g.dim("d", width=1), "W_in")
    q, k = g.linear(h, (heads, dk), "W_q"), g.linear(h, (heads, dk), "W_k")
    out = g.delta_rule(q, k, g.act(g.mul(q, k, "qk"), "relu", "v"), None, None, "dr")
    g.loss(g.linear(out, g.dim("classes"), "W_o"))
    return g, "dr"


@pytest.mark.parametrize("build, expected", [(_readout_logits, True), (_delta_rule_of_relu_values, False)])
def test_zero_mean_reads_only_the_independent_sums_that_are_the_output(build, expected):
    """`provenance.zero_mean` reads a `Contraction` read independent as the op's output having mean zero only where
    that sum is the output (`Contraction.of_output`), not an intermediate such as delta_rule's scores."""
    from tensor_engine.provenance import zero_mean
    graph, name = build()
    prov = init_provenance(graph)
    assert [c.coherent for c in prov.contractions if c.op == name] == [False]
    assert zero_mean(name, prov) is expected


def test_a_matrix_is_gaussian_only_along_an_axis_both_sides_grow_on():
    """`kind_of` reads growth along any axis (no axis by name), "nn" only on an axis both sides share: hourglass's merge
    and split map between dims growing on different axes, so along each axis they are initial vectors ("crossed"). Its
    skip `split(m) + h` meets h through its norm: along inner alone h is of fixed size and merge's growing outputs all
    carry |h| (`input_norm_constant`), and so |W_in's output|, which W_a's fixed sum leaves in h; split is odd in its
    own weight, so the sum's second moments hold."""
    from tensor_engine.model_zoo.models import hourglass
    g = hourglass()
    kinds = {name: provenance.kind_of(p) for name, p in g.params.items()}
    assert kinds == {"W_in": "nf", "W_a": "nn", "merge": "crossed", "W_b": "nn", "split": "crossed", "W_out": "fn"}
    along = g.along({axis: Fraction(1) for d in g.dims.values() for axis in d.size.axes})
    assert all(provenance.kind_of(p) == "nn" for p in along.params.values() if p.is_matrix and kinds[p.name] == "crossed")
    found = provenance.correlated_operands(g)[0]
    assert [(c.op, c.sources, c.uncorrelated) for c in found] == [("skip", ("W_a", "W_in"), True)]


# Allowance on an executed init slope (`validate.off`), stated, not derived: the checks' power threshold (k se above it
# fails as underpowered) and the finite-size departure they admit. Where a closed form gives that departure at
# `_ray_base`'s sizes it is at most 0.013 (the transposes' m (m + n + 1), the mean's 1 + 9/d: 0.006).
EXECUTED_SIZES = 0.03


def _ray_base(graph: Graph, rates: dict, fast: int, slow: int, **fixed: int) -> dict:
    """Base sizes for a ray: ``fast`` for the dims growing fastest along it, ``slow`` for the other growing ones,
    ``fixed`` for the rest."""
    rate = {name: d.size.at(rates) for name, d in graph.dims.items() if d.size.axes}
    top = max(rate.values())
    return {**{name: fast if r == top else slow for name, r in rate.items()}, **fixed}


def _executed(graph: Graph, d, name: str, rates: dict, base: dict, selected: bool = False, seeds: int = 16):
    """``d``'s exponent of ``name``'s init RMS along ``rates`` (axis -> rate) as a `validate.Check` of its executed slope:
    GraphModel with each axis of ``rates`` at 1, 4, 16 to its rate (the others at 1), dense inputs N(0, 1), one-hot
    ones uniform tokens; ``selected``: only the coordinate the one-hot input selects (the engine's largest entry)."""
    import numpy as np
    import torch
    from tensor_engine.torch_model import GraphModel, Shape
    rendered = parameterize(d, ADAM)
    inputs = [t for t in graph.tensors.values() if t.producer is None]
    axes = {a: 1.0 for dim in graph.dims.values() for a in dim.size.axes}
    ratios, values = (1, 4, 16), []
    for r in ratios:
        shape = Shape(base, {**axes, **{a: float(r ** rate) for a, rate in rates.items()}}, {})
        values.append([])
        for seed in range(seeds):
            torch.manual_seed(seed)
            model = GraphModel(graph, d, rendered, shape)
            dense = {t.name: torch.randn(4, 16, *(shape.size(graph, dim.name) for dim in t.dims))
                     for t in inputs if t.encoding == "dense"}
            vocab = [shape.size(graph, t.dims[0].name) for t in inputs if t.encoding == "one_hot"]
            tokens = torch.randint(0, min(vocab), (4, 16)) if vocab else None
            with torch.no_grad():
                _, rec = model(tokens, record=True, inputs=dense)
            y = rec[name][0].double()
            values[-1].append((y.gather(-1, tokens[..., None]) if selected else y).pow(2).mean().sqrt().item())
    fit = validate.fit(np.log(np.array(ratios, dtype=float)), values, 1)
    return validate.Check("forward", name, float(d.forward[name].at(rates)), fit.slope, fit.se, seeds)


def _assert_executed(graph: Graph, d, name: str, fast: int, slow: int, rays, selected: bool = False,
                     seeds: int = 16, **fixed: int):
    """``name``'s derived init exponent matches its executed slope along every ray (`_executed`)."""
    for ray in rays:
        rates = {axis: Fraction(r) for axis, r in ray.items()}
        check = _executed(graph, d, name, rates, _ray_base(graph, rates, fast, slow, **fixed), selected, seeds)
        assert validate.off([check], EXECUTED_SIZES) == [], rates


def _norm_carrier(left: str, e_axes: dict | None = None, copied: bool = False) -> Graph:
    """a = A[:, t] over e (``e_axes``, default along experts), z = V W a through n (along width), p = left * z:
    ``left`` "A" reads a, "B" an independent lookup B[:, t]. ``copied``: W maps a copied along n to m (along width).
    Each position looks up its own token, so draws its own column."""
    g = Graph()
    e, n, vocab = g.dim("e", **(e_axes or {"experts": 1})), g.dim("n", width=1), g.dim("vocab")
    tokens = g.input("tokens", vocab)
    a = g.linear(tokens, e, "A")
    h = g.linear(g.expand(a, (e, n), "c", new=(1,)), g.dim("m", width=1), "W") if copied else g.linear(a, n, "W")
    z = g.linear(h, e, "V")
    g.loss(g.linear(g.mul(a if left == "A" else g.linear(tokens, e, "B"), z, "p"), g.dim("classes"), "head"))
    return g


def _product_excess(graph: Graph, left: str, right: str, shape, seeds: int = 32,
                    positions: int = 4096) -> tuple[float, float]:
    """Executed E[left^2 right^2] / (E[left^2] E[right^2]) over the ensemble (1 for independent operands): each moment
    pooled over ``positions`` (each its own token; dense inputs N(0, 1)) of ``seeds`` inits before the ratio, so a
    dependence drawn once per init (a shared gain) counts; and the half-width of its two-sided band at
    `validate.ERROR_RATE` (jackknife over the inits)."""
    import torch
    from scipy import stats
    from tensor_engine.torch_model import GraphModel
    d = derive_for(graph, ADAM)
    dense = [t for t in graph.tensors.values() if t.producer is None and t.encoding == "dense"]
    moments = []
    for seed in range(seeds):
        torch.manual_seed(seed)
        model = GraphModel(graph, d, parameterize(d, ADAM), shape)
        inputs = {t.name: torch.randn(positions // 64, 64, *(shape.size(graph, dim.name) for dim in t.dims))
                  for t in dense}
        with torch.no_grad():
            _, rec = model(torch.randperm(positions).view(-1, 64), record=True, inputs=inputs)
        x, z = (rec[name][0].double().pow(2) for name in (left, right))
        moments.append(torch.stack([(x * z).mean(), x.mean(), z.mean()]))
    m = torch.stack(moments)

    def ratio(rows):
        xz, x, z = rows.mean(0)
        return (xz / (x * z)).item()
    leave_out = torch.tensor([ratio(torch.cat([m[:i], m[i + 1:]])) for i in range(seeds)], dtype=torch.float64)
    se = ((seeds - 1) * (leave_out - leave_out.mean()).pow(2).mean()).sqrt().item()
    return ratio(m), stats.t.ppf(1 - validate.ERROR_RATE / 2, seeds - 1) * se


def test_the_product_excess_counts_a_dependence_drawn_once_per_init():
    """y = g Y, z = g Z with one Gaussian scalar gain g shared (drawn per init) and Y, Z independent lookups: within an
    init g cancels from the normalised ratio, over the ensemble E[g^4] / E[g^2]^2 = 3 is the excess. The engine reads
    the drawn gain as a source both read (`provenance.drawn_lineage`), so p is refused."""
    from tensor_engine.torch_model import Shape
    g = Graph()
    g.init_laws["g"] = "normal"
    m, tokens = g.dim("m", width=1), g.input("tokens", g.dim("vocab"))
    y, z = (g.gain(g.linear(tokens, m, k), "g" + k, dims=(), param_name="g") for k in "YZ")
    g.loss(g.linear(g.mul(y, z, "p"), g.dim("classes"), "head"))
    assert [(c.op, c.sources) for c in provenance.correlated_operands(g)[0]] == [("p", ("g",))]
    shape = Shape({"vocab": 4096, "m": 64, "classes": 4}, {"width": 1.0}, {})
    excess, band = _product_excess(g, "gY", "gZ", shape, seeds=256)
    assert abs(excess - 3) < band and excess - 1 > band, (excess, band)


def _carrier_shape(width: float, granularity: float = 1.0):
    from tensor_engine.torch_model import Shape
    return Shape({"vocab": 4096, "e": 1, "n": 64, "m": 64, "classes": 4},
                 {"width": width, "experts": 1.0, "granularity": granularity}, {})


@pytest.mark.parametrize("width", [1.0, 4.0])
def test_a_norm_over_a_dim_growing_on_another_axis_is_kept_where_it_does_not_concentrate(width):
    """p = a * z, z = V W a: along width alone e is fixed, so z carries |a| (its n coordinates share it): exactly
    E[a_j^2 z_j^2] = (1 + 2/e) E[a_j^2] E[z_j^2] at every n, executed 3x at e = 1. The engine records the meeting and
    refuses the init moment (growth of e along experts does not make |a| concentrate along width)."""
    from tensor_engine.torch_model import GraphModel
    g = _norm_carrier("A")
    found = provenance.correlated_operands(g)[0]
    assert [(c.op, c.sources) for c in found] == [("p", ("A",))]
    d = derive_for(g, ADAM)
    model = GraphModel(g, d, parameterize(d, ADAM), _carrier_shape(width))
    with pytest.raises(NotImplementedError, match=r"^p: mul reads A and V as independent at init, but both read 'A' "):
        model.predicted_rms(64)
    excess, band = _product_excess(g, "A", "V", _carrier_shape(width))
    assert abs(excess - 3) < band and excess - 1 > band, (excess, band)


def test_independent_operands_through_a_dim_growing_on_another_axis_are_read_independent():
    """The control: p = b * z with b an independent lookup reads no meeting; its init moment is predicted, and the
    executed product's moment is the product of its operands'."""
    from tensor_engine.torch_model import GraphModel
    g = _norm_carrier("B")
    assert provenance.correlated_operands(g)[0] == []
    d = derive_for(g, ADAM)
    rms = GraphModel(g, d, parameterize(d, ADAM), _carrier_shape(4.0)).predicted_rms(64)
    assert rms["p"][0] == pytest.approx(rms["B"][0] * rms["V"][0])
    excess, band = _product_excess(g, "B", "V", _carrier_shape(4.0))
    assert abs(excess - 1) < band, (excess, band)


@pytest.mark.parametrize("left, copied, e_axes, ratios, excess", [
    ("A", False, {"width": 1, "granularity": -1}, {"width": 4.0, "granularity": 4.0}, 3),
    ("A", True, None, {"width": 4.0}, 3),
    ("B", True, None, {"width": 4.0}, 1)])
def test_a_norm_is_read_concentrated_only_on_rays_where_its_sum_grows(left, copied, e_axes, ratios, excess):
    """Two ways a summed side growing on some axis leaves |a| a fixed-size statistic that z = V (W .) carries: e =
    width / granularity is fixed on the ray width = granularity while n grows; a copied along n sums n copies of e
    entries (|c|^2 / (e n) = |a|^2 / e). Either way p = a * z executes 1 + 2/e = 3x at e = 1 and is refused; with an
    independent b in place of a (the control) nothing is read, predicted, and it executes 1x."""
    from tensor_engine.torch_model import GraphModel
    g = _norm_carrier(left, e_axes, copied)
    shape = _carrier_shape(ratios["width"], ratios.get("granularity", 1.0))
    found = provenance.correlated_operands(g)[0]
    d = derive_for(g, ADAM)
    model = GraphModel(g, d, parameterize(d, ADAM), shape)
    if excess == 1:
        assert found == [] and model.predicted_rms(64)["p"][0] > 0
    else:
        assert [(c.op, c.sources) for c in found] == [("p", ("A",))]
        with pytest.raises(NotImplementedError, match=r"^p: mul reads A and V as independent at init"):
            model.predicted_rms(64)
    measured, band = _product_excess(g, left, "V", shape)
    assert abs(measured - excess) < band and (excess == 1 or measured - 1 > band), (measured, band)


def _bottleneck(left: str) -> Graph:
    """p = left * z, z = V U W a through a fixed one-entry h = W a (a = A[:, t] over e along experts, y = U h over n
    along width); ``left`` "A" reads a, "B" an independent lookup."""
    g = Graph()
    e, n, vocab = g.dim("e", experts=1), g.dim("n", width=1), g.dim("vocab")
    tokens = g.input("tokens", vocab)
    a = g.linear(tokens, e, "A")
    z = g.linear(g.linear(g.linear(a, g.dim("one", base_size=1), "W"), n, "U"), e, "V")
    g.loss(g.linear(g.mul(a if left == "A" else g.linear(tokens, e, "B"), z, "p"), g.dim("classes"), "head"))
    return g


@pytest.mark.slow
@pytest.mark.parametrize("left", ["A", "B"])
def test_a_fixed_bottleneck_keeps_its_input_s_norm_where_the_sum_is_fixed(left):
    """h = W a over e (along experts) is one entry: its output never grows, but y = U h spreads |a| over n (along
    width), so z carries it: E[a_j^2 z_j^2] = (1 + 2/e) E[a_j^2] E[z_j^2] at every n, executed 3x along width alone
    (e = 1), 1.5x along experts and jointly (e = 4). The norm concentrates only where e grows, so p is refused; with
    an independent b (the control) it is predicted and executes 1x on every ray."""
    from tensor_engine.torch_model import GraphModel, Shape
    g = _bottleneck(left)
    found = provenance.correlated_operands(g)[0]
    assert [(c.op, c.sources) for c in found] == ([("p", ("A",))] if left == "A" else [])
    d = derive_for(g, ADAM)
    for width, experts in ((1.0, 1.0), (4.0, 1.0), (1.0, 4.0), (4.0, 4.0)):
        shape = Shape({"vocab": 16384, "e": 1, "n": 64, "one": 1, "classes": 4}, {"width": width, "experts": experts},
                      {})
        model = GraphModel(g, d, parameterize(d, ADAM), shape)
        if left == "A":
            with pytest.raises(NotImplementedError, match=r"^p: mul reads A and V as independent at init"):
                model.predicted_rms(64)
        else:
            assert model.predicted_rms(64)["p"][0] > 0
        # at e = 1 a within-init moment's noise (E[a^4 b^4] / E[a^2 b^2]^2 = 9 per entry) needs every entry of A
        measured, band = _product_excess(g, left, "V", shape, seeds=64, positions=16384)
        excess = 1 + 2 / experts if left == "A" else 1
        assert abs(measured - excess) < band and (excess == 1 or measured - 1 > band), (width, experts, measured, band)


def test_moe_block_s_down_projection_keeps_its_input_s_norm_where_the_expert_width_is_fixed():
    """moe_block's batched W_down sums ff = width / granularity: on the ray width = granularity ff is fixed while its
    d_model outputs grow, so they all read its input's norm (W_gate's and W_up's sources) and are no Gaussian (a scale
    mixture)."""
    from tensor_engine.primitives.route import moe_block
    prov = init_provenance(moe_block())
    read = {name: {(p.own, p.coupled) for p in pieces} for name, pieces in prov.lineage["W_down"].items()}
    assert read == {"W_down": {(True, None)}, "W_gate": {(False, "scaled")}, "W_up": {(False, "scaled")}}
    assert prov.law.get("W_down") is None


@pytest.mark.parametrize("normed", [False, True])
def test_maps_of_a_renormalised_input_share_no_norm(normed):
    """p = (W1 x) * (W2 x) over f (along experts), x of d = 2 entries (along width): along experts alone d is fixed,
    so both maps carry |x| (E[p^2] = (1 + 2/d) E[(W1 x)^2] E[(W2 x)^2], executed 2x) unless x is renormalised over d
    (`Primitive.renormalised_over`): then each is N(0, |x|^2 / d) whatever x, independent (executed 1x)."""
    from tensor_engine.torch_model import Shape
    g = Graph()
    d, f, vocab = g.dim("d", width=1), g.dim("f", experts=1), g.dim("vocab")
    x = g.linear(g.input("tokens", vocab), d, "E")
    x = g.norm(x, "x") if normed else x
    g.loss(g.linear(g.mul(g.linear(x, f, "W1"), g.linear(x, f, "W2"), "p"), g.dim("classes"), "head"))
    found = provenance.correlated_operands(g)[0]
    assert [(c.op, c.sources) for c in found] == ([] if normed else [("p", ("E",))])
    shape = Shape({"vocab": 4096, "d": 2, "f": 256, "classes": 4}, {"width": 1.0, "experts": 1.0}, {})
    excess, band = _product_excess(g, "W1", "W2", shape)
    assert abs(excess - (1 if normed else 2)) < band, (excess, band)


@pytest.mark.slow
@pytest.mark.parametrize("law", ["normal", None])
def test_a_drawn_norm_gain_is_shared_by_the_maps_of_its_output(law):
    """p = (W1 u) * (W2 u), u = RMSNorm(x) over f = 2 fixed features of a dense N(0, 1) x, m along width. With a gain
    drawn N(0, 1) (traced "normal" law) |u|^2 = 2 (g_1^2 t + g_2^2 (1 - t)), t = x_1^2 / |x|^2 ~ Beta(1/2, 1/2), is
    random: E[p^2] / (E[y^2] E[z^2]) = E|u|^4 / E[|u|^2]^2 = 5/2 along width; u is no renormalised input and both maps
    meet on the gain, so p is refused. With the gain a known one (the control) |u|^2 = 2: read independent, predicted,
    executed 1x."""
    from tensor_engine.torch_model import GraphModel, Shape
    g = Graph()
    if law:
        g.init_laws["u"] = law
    f, m = g.dim("f", base_size=2), g.dim("m", width=1)
    u = g.norm(g.input("x", f, encoding="dense"), "u")
    g.loss(g.linear(g.mul(g.linear(u, m, "W1"), g.linear(u, m, "W2"), "p"), g.dim("classes"), "head"))
    found = provenance.correlated_operands(g)[0]
    assert [(c.op, c.sources) for c in found] == ([("p", ("u", "x"))] if law else [])
    d = derive_for(g, ADAM)
    for width in (1.0, 4.0):
        shape = Shape({"f": 2, "m": 64, "classes": 4}, {"width": width}, {})
        model = GraphModel(g, d, parameterize(d, ADAM), shape)
        if law:
            with pytest.raises(NotImplementedError, match=r"^p: mul reads W1 and W2 as independent at init"):
                model.predicted_rms(64)
        else:
            assert model.predicted_rms(64)["p"][0] > 0
        excess, band = _product_excess(g, "W1", "W2", shape, seeds=256)
        expected = 2.5 if law else 1
        assert abs(excess - expected) < band and (expected == 1 or excess - 1 > band), (width, excess, band)


def _shared_scalar(shared: bool) -> Graph:
    """p = (W1 u) * (W2 u) to m, u = c * b over n (both along experts), b = B[:, t] of n independent entries; c is one
    Gaussian scalar a = A[:, t] copied along n (``shared``) or an independent lookup over n (the control)."""
    g = Graph()
    one, n, m, vocab = g.dim("one", base_size=1), g.dim("n", experts=1), g.dim("m", experts=1), g.dim("vocab")
    tokens = g.input("tokens", vocab)
    c = (g.expand(g.linear(tokens, one, "A"), (one, n), "c", new=(1,)) if shared
         else g.linear(tokens, (one, n), "A"))
    u = g.mul(c, g.linear(tokens, (one, n), "B"), "u")
    g.loss(g.linear(g.mul(g.linear(u, m, "W1"), g.linear(u, m, "W2"), "p"), g.dim("classes"), "head"))
    return g


@pytest.mark.parametrize("shared", [True, False])
def test_a_source_shared_along_a_growing_summed_dim_keeps_the_input_s_norm(shared):
    """u_k = a b_k with one scalar a shared by its n coordinates: |u|^2 / n -> a^2, random, though n grows on every ray
    and u is no exact copy, so W1 u and W2 u meet through it: E[p^2] / (E[y^2] E[z^2]) = E|u|^4 / E[|u|^2]^2 =
    3 (1 + 2 / n), executed 3x. The engine keeps u's lineage in both maps and refuses p's init moment. With a varying
    along n (the control) |u|^2 / n -> 1: read independent, predicted, executed 1 + 8 / n (Var u_k^2 = 8)."""
    from tensor_engine.torch_model import GraphModel, Shape
    g = _shared_scalar(shared)
    found = provenance.correlated_operands(g)[0]
    assert [(c.op, c.sources) for c in found] == ([("p", ("A", "B"))] if shared else [])
    d = derive_for(g, ADAM)
    shape = Shape({"vocab": 4096, "one": 1, "n": 64, "m": 64, "classes": 4}, {"experts": 1.0}, {})
    model = GraphModel(g, d, parameterize(d, ADAM), shape)
    if shared:
        with pytest.raises(NotImplementedError, match=r"^p: mul reads W1 and W2 as independent at init"):
            model.predicted_rms(64)
    else:
        assert model.predicted_rms(64)["p"][0] > 0
    excess, band = _product_excess(g, "W1", "W2", shape)
    expected = 3 * (1 + 2 / 64) if shared else 1 + 8 / 64
    assert abs(excess - expected) < band, (excess, band)
    assert excess > 2 if shared else excess < 1.5, (excess, band)


@pytest.mark.parametrize("n_axes, m_axes, encoding, kind", [
    ({"inner": 1}, {"width": 1}, "dense", "crossed"),
    ({"width": 1}, {"inner": 1}, "dense", "crossed"),
    ({"inner": 1}, {"width": 1, "inner": 1}, "dense", "nn"),
    ({"width": 1}, {"inner": 1}, "one_hot", "crossed"),
])
def test_a_matrix_keeps_its_dependence_through_its_own_transpose(n_axes, m_axes, encoding, kind):
    """z = W^T (W x), W of m x n i.i.d. N(0, sigma^2), the two sides growing along different axes or sharing only some.
    Dense x = ones(n): exactly E[z_j^2] = sigma^4 m (m + n + 1), the diagonal sum_i W_ij^2 x_j a coherent sum over m
    beside the CLT sum. One-hot x = e_t: the largest entry (the engine's reading) z_t = sum_i W_it^2, E[z_t^2] =
    sigma^4 m (m + 2). The derived scale is the closed form's along each axis alone and jointly."""
    g = Graph()
    n, m = g.dim("n", **n_axes), g.dim("m", **m_axes)
    y = g.linear(g.input("x", n, encoding=encoding), m, "W")
    g.loss(g.linear(g.linear(y, n, "z", shared="W"), g.dim("classes"), "head"))
    assert provenance.kind_of(g.params["W"]) == kind
    assert [c.coherent for c in init_coherence(g) if c.op == "z"] == [True]
    d = derive_for(g, ADAM)
    rays = ({"width": 1}, {"inner": 1}, {"width": 1, "inner": 1})
    for rates in rays:
        rates = {axis: Fraction(r) for axis, r in rates.items()}
        sigma, mr, nr = d.params["W"].sigma.at(rates), m.size.at(rates), n.size.at(rates)
        closed = mr + max(mr, 0) if encoding == "one_hot" else mr + max(mr, nr, 0)
        assert d.forward["z"].at(rates) == (4 * sigma + closed) / 2, rates
    _assert_executed(g, d, "z", 64, 4, rays, selected=encoding == "one_hot", classes=4)


def _copies(axis: str, varying: bool) -> Graph:
    g = Graph()
    e, n = g.dim("e", **{axis: 1}), g.dim("n", width=1)
    x = g.input("x", g.dim("one", base_size=1))
    a = g.expand(g.linear(x, e, "A"), (e, n), "copies_A", new=(1,))
    b = g.linear(x, (e, n), "B") if varying else g.expand(g.linear(x, e, "B"), (e, n), "copies_B", new=(1,))
    g.loss(g.linear(g.contract(a, b, n, "out", scale=Mono.of(width=-1)), g.dim("classes"), "head"))
    return g


@pytest.mark.parametrize("axis", ["experts", "width"])
@pytest.mark.parametrize("varying", [False, True])
def test_a_sum_over_copies_of_a_source_is_coherent(axis, varying):
    """out_e = sum_k a_e b_ek / n over n (along width) of copies of a Gaussian vector a (e along ``axis``): with b
    copies of another one, every term is the same, out_e = a_e b_e exactly (coherent), whether e grows along another
    axis or the same one; with b varying along n (i.i.d. b_ek), out_e = a_e sum_k b_ek / n, a CLT sum of size n^-1/2."""
    g = _copies(axis, varying)
    assert [c.coherent for c in init_coherence(g) if c.op == "out"] == [not varying]
    d = derive_for(g, ADAM)
    assert d.forward["out"] == d.forward["A"] + d.forward["B"] - (Mono.of(width=Fraction(1, 2)) if varying else ONE)


@pytest.mark.slow
@pytest.mark.parametrize("axis", ["experts", "width"])
@pytest.mark.parametrize("varying", [False, True])
def test_a_sum_over_copies_of_a_source_is_coherent_as_executed(axis, varying):
    """`test_a_sum_over_copies_of_a_source_is_coherent`'s derived exponent of out matches its executed slope along each
    axis alone and jointly."""
    g = _copies(axis, varying)
    rays = ({"width": 1}, {axis: 1}, {"width": 1, axis: 1}) if axis != "width" else ({"width": 1},)
    _assert_executed(g, derive_for(g, ADAM), "out", 64, 64, rays, seeds=32, one=1, classes=4)


def _partial_copies(varying: bool) -> Graph:
    """out_h = sum_{j,k} a_hjk b_hjk / (e n) over e (along experts) and n (along width) of a = A[:, t] copied along n
    and b = B[:, t] copied along n too, or (``varying``) i.i.d. along it; h is fixed."""
    g = Graph()
    h, e, n = g.dim("h", base_size=2), g.dim("e", experts=1), g.dim("n", width=1)
    tokens = g.input("tokens", g.dim("vocab"))
    a = g.expand(g.linear(tokens, (h, e), "A"), (h, e, n), "copies_A", new=(2,))
    b = (g.linear(tokens, (h, e, n), "B") if varying
         else g.expand(g.linear(tokens, (h, e), "B"), (h, e, n), "copies_B", new=(2,)))
    g.loss(g.linear(g.contract(a, b, (e, n), "out", scale=Mono.of(experts=-1, width=-1)), g.dim("classes"), "head"))
    return g


@pytest.mark.slow
def test_a_sum_over_copies_along_some_of_its_dims_is_refused():
    """With a and b both copies along n, out_h = sum_j a_hj b_hj / e exactly: coherent along n (n equal terms), a CLT
    sum along e, RMS e^-1/2 at every n. Neither the CLT reading ((e n)^-1/2) nor the coherent one (1) is it: the
    executed slope is the CLT reading's plus n's half along width alone and jointly, and each reading's gate fires
    where it is off, so derive refuses."""
    g = _partial_copies(varying=False)
    [record] = [c for c in init_coherence(g) if c.op == "out"]
    assert (record.coherent, record.copied) == (False, ("n",))
    odd = r"odd under A, A \(own values\), B, B \(own values\)"
    with pytest.raises(DerivationError, match=rf"^out: terms of copies along n only, {odd} along the rest: "):
        derive_for(g, ADAM)
    clt, coherent = (derive_for(g, ADAM, Assumptions(init_coherent=given)) for given in ((), (g.tensors["out"],)))
    for ray in ({"width": 1}, {"experts": 1}, {"width": 1, "experts": 1}):
        rates = {axis: Fraction(r) for axis, r in ray.items()}
        base = _ray_base(g, rates, 16, 16, h=2, vocab=64, classes=4)
        read = _executed(g, clt, "out", rates, base, seeds=32)
        truth = replace(read, engine=read.engine + float(rates.get("width", 0)) / 2)
        assert validate.off([truth], EXECUTED_SIZES) == [], rates
        assert bool(validate.fired([read], EXECUTED_SIZES)) == ("width" in ray), rates
        lln = _executed(g, coherent, "out", rates, base, seeds=32)
        assert bool(validate.fired([lln], EXECUTED_SIZES)) == ("experts" in ray), rates


@pytest.mark.slow
def test_a_sum_over_a_copy_and_a_varying_operand_is_a_clt_sum():
    """The control: b i.i.d. along n gives a copy no common term along it, out_h = sum_{j,k} a_hj b_hjk / (e n), a CLT
    sum of size (e n)^-1/2: derived and executed so on every ray."""
    g = _partial_copies(varying=True)
    assert [(c.coherent, c.copied) for c in init_coherence(g) if c.op == "out"] == [(False, ())]
    _assert_executed(g, derive_for(g, ADAM), "out", 16, 16, ({"width": 1}, {"experts": 1}, {"width": 1, "experts": 1}),
                     seeds=32, h=2, vocab=64, classes=4)


def _gated(gated: bool) -> Graph:
    """out_h = sum_{j,k} q_hjk k_hjk / (e n) over e (along experts) and n (along width), h fixed, four independent
    lookups: q = a_hj g(b_hk), k = c_hj g(d_hk), g = relu (``gated``) or, the control, q = a_hj b_hjk, k = c_hj d_hjk."""
    g = Graph()
    h, e, n = g.dim("h", base_size=2), g.dim("e", experts=1), g.dim("n", width=1)
    tokens = g.input("tokens", g.dim("vocab"))

    def operand(left: str, right: str):
        lead = g.expand(g.linear(tokens, (h, e), left), (h, e, n), "copies_" + left, new=(2,))
        if not gated:
            return g.mul(lead, g.linear(tokens, (h, e, n), right), left + right)
        gate = g.act(g.linear(tokens, (h, n), right), "relu", name="relu_" + right)
        return g.mul(lead, g.expand(gate, (h, e, n), "copies_" + right, new=(1,)), left + right)
    out = g.contract(operand("A", "B"), operand("C", "D"), (e, n), "out", scale=Mono.of(experts=-1, width=-1))
    g.loss(g.linear(out, g.dim("classes"), "head"))
    return g


@pytest.mark.slow
def test_a_sum_over_gated_operands_is_refused():
    """q k = (a c)_hj (relu(b) relu(d))_hk: each operand is mean-zero (odd in a or c), with no exact copy axis and
    disjoint sources, but the odd factors are read alike along n and the gates have a mean: exactly out_h =
    mean_j(a c) mean_k(relu(b) relu(d)), E[out_h^2] = (1 / e) (1 / (4 pi^2) + (1 / 4 - 1 / (4 pi^2)) / n), RMS e^-1/2.
    No source odd in the terms is read at distinct entries along e or n, so no CLT reading is proved and derive
    refuses; the CLT reading's ((e n)^-1/2) gate fires along width, executed as it plus n's half."""
    g = _gated(gated=True)
    [record] = [c for c in init_coherence(g) if c.op == "out"]
    assert (record.coherent, record.copied, record.unproved) == (False, (), ("e", "n"))
    with pytest.raises(DerivationError, match=r"^out: no source odd in its terms is read at distinct entries along e, "
                                              r"n \(odd under A, A \(own values\), C, C \(own values\)\): "):
        derive_for(g, ADAM)
    clt = derive_for(g, ADAM, Assumptions(init_coherent=()))
    for ray in ({"width": 1}, {"experts": 1}, {"width": 1, "experts": 1}):
        rates = {axis: Fraction(r) for axis, r in ray.items()}
        base = {"h": 2, "e": 4, "n": 256, "vocab": 64, "classes": 4}
        read = _executed(g, clt, "out", rates, base, seeds=32)
        truth = replace(read, engine=read.engine + float(rates.get("width", 0)) / 2)
        assert validate.off([truth], EXECUTED_SIZES) == [], rates
        assert bool(validate.fired([read], EXECUTED_SIZES)) == ("width" in ray), rates


@pytest.mark.slow
def test_a_sum_over_operands_odd_at_every_coordinate_is_a_clt_sum():
    """The control: with b, d i.i.d. along e and n (odd, no gate), B is read at distinct entries along both, every
    term's product is odd under flipping its own entry: a CLT sum of size (e n)^-1/2, derived and executed so."""
    g = _gated(gated=False)
    assert [(c.coherent, c.unproved) for c in init_coherence(g) if c.op == "out"] == [(False, ())]
    _assert_executed(g, derive_for(g, ADAM), "out", 16, 16, ({"width": 1}, {"experts": 1}, {"width": 1, "experts": 1}),
                     seeds=32, h=2, vocab=64, classes=4)


def test_a_coherent_use_carries_one_entry_of_its_rows():
    """y = W x, z = W^T y (its Z-dot diagonal read coherent), t = W z read coherent (given): z_j = sum_i W_ij y_i
    carries row i of W with coefficient y_i, so its own component is one entry of W times one entry of y, whatever
    z's own (coherent) reading is."""
    g = Graph()
    n, m = g.dim("n", inner=1), g.dim("m", width=1, inner=1)
    y = g.linear(g.input("x", n, encoding="dense"), m, "W")
    z = g.linear(y, n, "z", shared="W")
    t = g.linear(z, m, "t", shared="W")
    g.loss(g.linear(t, g.dim("classes"), "head"))
    d = derive_for(g, ADAM, Assumptions(init_coherent=(z, t)))
    assert d.own_fractions["t"].fraction == d.params["W"].sigma + d.forward["W"] - d.forward["z"]
    _assert_executed(g, d, "t", 64, 4, ({"width": 1}, {"inner": 1}, {"width": 1, "inner": 1}), classes=4)


def test_a_contraction_of_two_operands_with_a_mean_is_coherent():
    """a . b over d of relu(W_a x) and relu(W_b x): both have a nonzero mean, so the sum is coherent (LLN) with no
    copy along d."""
    g = Graph()
    h, d = g.dim("h", base_size=2), g.dim("d", width=1)
    x = g.input("x", g.dim("feats"), encoding="dense")
    a, b = (g.act(g.linear(x, (h, d), "W_" + k), "relu", name=k) for k in "ab")
    g.loss(g.linear(g.contract(a, b, d, "s"), g.dim("classes"), "head"))
    prov = init_provenance(g)
    assert not any(prov.copies.get(k) for k in "ab") and not provenance.zero_mean("a", prov)
    assert [c.coherent for c in prov.contractions if c.op == "s"] == [True]
    rates = {"width": Fraction(1)}
    check = _executed(g, derive_for(g, ADAM), "s", rates, _ray_base(g, rates, 256, 256, h=2, feats=8, classes=4))
    clt = replace(check, engine=check.engine - 0.5)          # the independent reading's exponent: the gate fires
    assert validate.off([check], EXECUTED_SIZES) == [] and validate.fired([clt], EXECUTED_SIZES)
