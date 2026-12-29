"""Alignment derived from the graph (Tensor Programs bookkeeping) vs the engine's configured defaults."""
import math
from dataclasses import dataclass, field, fields, replace
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch

from experiments.tp_engine_check import base_lr
from tensor_engine.errors import CoherentCopySum
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import (ADAM, MUON, SGD, Assumptions, DerivationError, Graph, Mono, derive, derive_for,
                           limit_reference, rules, torch_ops)
from tensor_engine.assumptions import LOSS_INVARIANT_PARAMETER, BroadcastMean, Coherence, GradientScale, Propagation, name_fields
from tensor_engine.exponents import ONE
from tensor_engine.graph import AVERAGED, SUMMED, Reduction
from tensor_engine.primitives import of
from tensor_engine.primitives.route import moe_block
from tensor_engine import onset as onset_module
from tensor_engine.geometry import HYPERP
from tensor_engine import solve
from tensor_engine.tp.tape import Layout, regroup
from tensor_engine.solve import (BROADCAST_MEAN_PREFIX, UPPER_BOUND_MEAN, _without_pruned, evaluate_resolved,
                                 resolve_assumptions, unstepped_graph)
from tensor_engine.onset import (TRAINED_ALIGNMENT, TRANSIENT_PROPAGATION, invariances, linearized_log_growth_factor,
                                 linearized_logarithmic_onset, onset, orders)
from tensor_engine import lineage, provenance
from tensor_engine.provenance import (OWN, Parity, change_coherence, coherence_disagreements, coherent_at_init,
                                      first_steps, init_coherence, init_provenance, broadcast_parameter_means, odd_product,
                                      par_merge, par_mul, source_mask, update_structures)

from tensor_engine.model_zoo.models import deep_transformer, mlp, tied_roundtrip, transformer
from tests.cached import copied
from tests.coherence import coherent
from tests.test_transpose_bounds import CHEBYSHEV, TAIL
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


def _copy_bias_graph(readout: bool = True):
    """A bias over data copies (x over copies x features), read out by a random W_out (its copies' gradients mean-zero
    at init, `provenance.copy_sums`) or not."""
    graph = Graph()
    copies, features = graph.dim("copies", width=1), graph.dim("features")
    output = graph.bias(graph.input("x", (copies, features), encoding="dense"), "shifted", dims=(features,))
    graph.loss(graph.linear(output, graph.dim("out"), "W_out") if readout else output, CROSS_ENTROPY)
    return graph, output


def test_broadcast_parameter_means_are_per_use_data_statistics():
    unread, output = _copy_bias_graph(readout=False)       # data copies no readout reads: their mean at init too
    mean = dict(broadcast_parameter_means(unread))[output.name]
    assert mean.exponent == Mono() and not mean.training_only and "at init too" in mean.statistic
    graph, output = _copy_bias_graph()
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
    graph.loss(graph.softmax(centred, "probabilities"), CROSS_ENTROPY)
    graph.loss(graph.act(direct, "gelu", "activated"),
               CROSS_ENTROPY)   # direct alone is a shift over keys: the cross-entropy ignores it

    means = dict(broadcast_parameter_means(graph))
    assert means[centred.name] == BroadcastMean(None)
    assert means[direct.name].exponent == Mono()
    assert means[direct.name].statistic is not None

    override = ((direct.name, BroadcastMean(Mono.of(width=1), "class prior")),)   # at least the bound's Theta(1)
    derivation = derive_for(graph, ADAM, Assumptions(broadcast_means=override))
    assert derivation.params["shared"].grad == Mono.of(width=2)
    stated = [item for item in derivation.param_stated["shared"]
              if item.name.startswith(BROADCAST_MEAN_PREFIX)]
    assert [(item.name, item.statement) for item in stated] == [
        (f"{BROADCAST_MEAN_PREFIX}{direct.name}",
         "class prior is Theta(n); this loss/data statistic is not forced by graph structure")]


def test_broadcast_mean_override_inherits_the_named_statistic():
    graph = Graph()
    copies, features = graph.dim("copies", width=1), graph.dim("features")
    output = graph.bias(graph.input("x", (copies, features), encoding="dense"), "shifted", dims=(features,))
    graph.loss(output, CROSS_ENTROPY)
    bias = output.producer
    assumptions = Assumptions(broadcast_means=((bias.output.name, BroadcastMean(Mono.of(width=1))),))
    derivation = derive_for(graph, ADAM, assumptions)
    stated = next(item for item in derivation.param_stated[bias.param.name]
                  if item.name == f"{BROADCAST_MEAN_PREFIX}{bias.output.name}")
    assert "mean loss-gradient contribution" in stated.statement
    assert "Theta(n)" in stated.statement


def test_init_gradients_drop_the_default_mean_but_keep_a_supplied_one():
    graph, output = _copy_bias_graph()
    bias = output.producer
    init = Assumptions(gradient_scale=GradientScale.INIT)
    default = derive_for(graph, ADAM, init).params[bias.param.name].grad
    supplied = ((bias.output.name, BroadcastMean(Mono.of(width=1), "class prior")),)
    kept = derive_for(graph, ADAM, replace(init, broadcast_means=supplied)).params[bias.param.name].grad
    training = derive_for(graph, ADAM, Assumptions()).params[bias.param.name].grad
    assert default == Mono.of(width="-1/2")
    assert kept == Mono.of(width=1)
    assert training == Mono()


def test_a_mean_edited_from_a_resolved_one_or_moved_to_another_graph_is_supplied():
    """Only a ray carries a derivation's own means (`BroadcastMean.carried`): a resolved mean the user edits, or reuses
    on a graph whose inference differs, is a supplied one, exact and read at init too."""
    graph, output = _copy_bias_graph()
    name, use = output.producer.param.name, output.producer.output.name
    d = derive_for(graph, ADAM)
    edited = replace(dict(d.assumptions.broadcast_means)[use], exponent=Mono.of(width=1), statistic="class prior")
    supplied = ((use, BroadcastMean(Mono.of(width=1), "class prior")),)
    fresh = derive_for(graph, ADAM, Assumptions(gradient_scale=GradientScale.INIT, broadcast_means=supplied))
    again = derive_for(graph, ADAM, replace(d.assumptions, broadcast_means=((use, edited),),
                                            gradient_scale=GradientScale.INIT))
    assert again.params[name].grad == fresh.params[name].grad
    assert dict(again.assumptions.broadcast_means)[use] == dict(fresh.assumptions.broadcast_means)[use]
    unread, _ = _copy_bias_graph(readout=False)
    resolved = ((use, dict(d.assumptions.broadcast_means)[use]),)     # the bias's: W_out is not in the other graph
    moved = dict(resolve_assumptions(unread, replace(Assumptions(), broadcast_means=resolved)).broadcast_means)[use]
    assert (moved.training_only, moved.bound, moved.carried) == (False, False, False)


def test_init_reading_of_a_resolved_training_derivation_matches_init_grads():
    """`damping` re-reads a resolved derivation at init scale: the default mean must drop there too."""
    graph, output = _copy_bias_graph()
    name = output.producer.param.name
    training = derive_for(graph, ADAM)
    reread = evaluate_resolved(graph, training.scales, replace(training.assumptions, gradient_scale=GradientScale.INIT),
                       training.evaluated_factors)
    direct = derive_for(graph, ADAM, Assumptions(gradient_scale=GradientScale.INIT))
    assert reread.params[name].grad == direct.params[name].grad == Mono.of(width="-1/2")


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
    graph.loss(graph.softmax(shifted, "probabilities", mask=mask), CROSS_ENTROPY)
    means = dict(broadcast_parameter_means(graph))
    assert means[shifted.name].exponent is None
    assert means[shifted.name].statistic is None


def test_key_indexed_softmax_bias_retains_broadcast_gradient():
    graph = Graph()
    queries = graph.dim("queries", width=1)
    keys = graph.dim("keys")
    scores = graph.input("scores", (queries, keys), encoding="dense")
    shifted = graph.bias(scores, "key_shift", dims=(keys,), param_name="key_bias")
    graph.loss(graph.softmax(shifted, "probabilities", mask="none"), CROSS_ENTROPY)

    assert shifted.name not in invariances(graph).null_uses
    mean = dict(broadcast_parameter_means(graph))[shifted.name]
    assert mean.exponent == Mono()
    assert not mean.training_only       # the probabilities, no readout: the mean is read at init too
    assert mean.statistic.startswith("mean loss-gradient contribution over queries at key_shift, at init too")

    derivation = derive_for(graph, ADAM)
    assert derivation.params["key_bias"].grad == Mono.of(width=1)
    stated = {item.name: item.statement for item in derivation.param_stated["key_bias"]}
    assert stated[f"{BROADCAST_MEAN_PREFIX}{shifted.name}"] == f"{mean.statistic} is at most O(1); this " \
        f"loss/data statistic is not forced by graph structure{UPPER_BOUND_MEAN}"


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
    graph.loss(graph.softmax(shifted, "probabilities"), CROSS_ENTROPY)
    if shared:
        other = graph.bias(scores, "other_shift", dims=(features,), param_name="shift")
        graph.loss(graph.act(other, "gelu", "activated"), CROSS_ENTROPY)   # as above: a bare shift over keys is ignored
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
            value = ((unused, ("hidden",)),)
        else:
            name = "W_unused" if named.kind == "param" else unused.name
            pair = named.path[-1] in {"structures", "transforms", "update_ranks", "broadcast_means", "shares",
                                      "across_overlaps", "mean_collisions", "hidden_diagonals", "activation_alignments"}
            payload = {"structures": "flat", "transforms": "plain", "broadcast_means": BroadcastMean(Mono()),
                       "activation_alignments": Coherence.INDEPENDENT}.get(named.path[-1], Mono())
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
    graph, output = _copy_bias_graph()
    name = output.producer.param.name
    derivation = derive_for(graph, ADAM, Assumptions(broadcast_means=((output.name, BroadcastMean(None)),)))
    mean = _stated_mean(derivation, name, output.name)
    assert mean.exponent is None
    assert mean.statistic == f"user-supplied broadcast mean at {output.name}"


def test_exact_zero_override_of_a_default_mean_bound_at_init_is_refused():
    """A softmax shift's copies have a derived upper bound on their mean at init: an exact zero given would read it as
    a CLT sum (`solve._check_copy_sums`)."""
    graph = Graph()
    queries, keys = graph.dim("queries", width=1), graph.dim("keys")
    shifted = graph.bias(graph.input("scores", (queries, keys), encoding="dense"), "key_shift", dims=(keys,),
                         param_name="key_bias")
    graph.loss(graph.softmax(shifted, "probabilities", mask="none"), CROSS_ENTROPY)
    with pytest.raises(CoherentCopySum):
        derive_for(graph, ADAM, Assumptions(broadcast_means=((shifted.name, BroadcastMean(None)),)))


def test_override_of_a_training_only_default_applies_at_init_and_is_stated():
    graph, output = _copy_bias_graph()
    name = output.producer.param.name
    init = Assumptions(gradient_scale=GradientScale.INIT)
    default = derive_for(graph, ADAM, init)
    assert default.params[name].grad == Mono.of(width="-1/2")
    assert dict(broadcast_parameter_means(graph))[output.name].bound           # graph-derived: an upper bound
    equal = replace(init, broadcast_means=((output.name, BroadcastMean(Mono(), training_only=True)),))
    derivation = derive_for(graph, ADAM, equal)
    assert derivation.params[name].grad == Mono()
    mean = _stated_mean(derivation, name, output.name)
    assert mean.exponent == Mono() and mean.statistic.startswith("training-time mean loss-gradient")
    assert not mean.training_only and not mean.bound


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
    graph.loss(sliced, CROSS_ENTROPY)
    graph.loss(bare, CROSS_ENTROPY)
    assert sliced.producer.has_copies
    assert not bare.producer.has_copies


def test_mup_head_is_independent_of_its_input_at_init():
    (c,) = init_provenance(mlp(depth=2)).contractions
    assert c.op == "W_out" and not c.coherent


def _biased_zero_map(bias_zero: bool) -> Graph:
    """A zero-init map (deterministic at init) read by a same-rank bias once, then a gain and a tanh."""
    g = Graph()
    vocab, d = g.dim("vocab", base_size=8), g.dim("d", width=1, base_size=8)
    h = g.bias(g.linear(g.input("tokens", vocab), d, "W_in", zero_init=True), "b", zero_init=bias_zero)
    g.loss(g.linear(g.act(g.gain(h, "g", (d,)), "tanh", name="t"), vocab, "W_out"))
    return g


def test_a_random_bias_on_a_deterministic_input_is_not_deterministic():
    """A random parameter makes its op's output random at init though its lineage hook records no source (todo O8 a)."""
    assert init_provenance(_biased_zero_map(bias_zero=False)).deterministic == {"W_in"}


def test_constant_parameters_on_a_deterministic_input_stay_deterministic():
    assert init_provenance(_biased_zero_map(bias_zero=True)).deterministic == {"W_in", "b", "g", "t", "W_out"}


def test_a_bias_derive_zeroes_is_deterministic():
    graph = _biased_zero_map(bias_zero=False)
    assert init_provenance(graph, {"b": "zero"}).deterministic == {"W_in", "b", "g", "t", "W_out"}


def test_a_pretrained_bias_is_not_deterministic():
    graph = _biased_zero_map(bias_zero=True)
    graph.freeze("b", pretrained=True)
    assert init_provenance(graph).deterministic == {"W_in"}


def test_weight_reuse_makes_init_contractions_coherent():
    # the engine now reads this analysis (Assumptions.init_coherent's default): no disagreement; forcing the old CLT
    # reading (init_coherent=()) brings back the two the TP limit found
    assert coherence_disagreements(deep_transformer(tied=True)) == []
    tied = coherence_disagreements(deep_transformer(tied=True), init_coherent=())
    assert [(c.op, c.coherent == c.over, c.engine) for c in tied] == [("unembed", True, ())]
    qk = coherence_disagreements(attention_graph(shared_qk=True, scale_heads=False), init_coherent=())
    assert [(c.op, c.coherent == c.over) for c in qk] == [("scores", True)]


def test_transpose_after_matrix_is_a_z_dot_site():
    assert init_provenance(mlp_autoencoder_tied()).zdot == {"W_dec": ("h0",)}     # W_enc's input fed the other side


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
    g.loss(g.add(z, READS[read](g, a, b, x, code), "logits"), CROSS_ENTROPY)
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
    g.loss(g.attend(g.softmax(s, "probs"), g.linear(x, code, "Vv"), "o"), CROSS_ENTROPY)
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
    monkeypatch.setattr(provenance, "without_fixed", lambda parity, out: Parity.of(parity).without(by_name))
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
    assert layout.sum_of(layout.regrouped({"V": -1}, kept), [b], [a])[1:] == layout.sum_of({}, [b], [a])[1:]
    assert layout.sum_of(layout.regrouped({"U": -1}, merged), [d], ())[1:] == layout.sum_of({"U": -1}, [h], ())[1:]
    assert layout.sum_of({"U": -1}, [d], [h]) == layout.sum_of({}, [d], [h])      # a source of h left unmerged
    carried = layout.regrouped({"U": -1}, merged)
    assert layout.sum_of(par_mul(carried, {"U": -1}), [d], [h]) == layout.sum_of({}, [d], [h])   # one draw: U U is even


def test_a_matrix_with_one_name_on_both_sides_splits_its_index_spaces():
    """attnres merges heads into d_model and W_o (d_model x d_model) reads it: W_o's input side is another index space
    than the residual's, so `spaces.split` gives it its own dim (W_o's sides then differ), the merge maps a source of
    heads onto that space only, and a residual source (unembed) is unchanged by the merge's gradient map. A graph with
    one space per name is returned as is."""
    from tensor_engine.primitives.depth_read import attnres_graph
    from tensor_engine.errors import LimitRefusal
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
    g.loss(g.linear(g.linear(g.linear(g.input("x", g.dim("in")), b, "W_in"), b, "W"), taken, "W_c"), CROSS_ENTROPY)
    with pytest.raises(LimitRefusal, match="separates a dim's name"):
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
    assert layout.sum_of({"W": -1}, [copy_axis], [row_axis])[1:] == (Fraction(1), False)
    assert layout.sum_of({"W": -1}, [row_axis], [copy_axis])[1:] == (Fraction(1, 2), True)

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
    second's space, not the removed one's), and a grouped conv reads its merged channels as (group, member channel):
    they are not its group axis (it splits; a depthwise conv's channels are)."""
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

    graph = trace(Unbind, lambda m: (torch.randn(2, 5, 4),), (8, 16), {"x": "BTC"}, objective=CROSS_ENTROPY).graph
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
                      {"x": "BCHW"}, objective=CROSS_ENTROPY).graph
        conv = next(op for op in split(graph, {n: 8 for n in graph.dims})[0].ops if op.param is not None)
        merged = conv.inputs[0].producer.inputs[0]
        assert (merged.dims == conv.param.group_dims) == (groups is None)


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
    from tensor_engine.primitives.reshape import row_major_kept
    assert row_major_kept(("infer", a, b), ("infer", a, d)) == []     # each side infers its own extent

    positions = g.slice(source((a, b)), (a, b), "positions").producer
    positions.inputs[0].layout = None
    positions.attrs.update(physical_shape=("batch", 3, a, b), source_batch_axis=0)
    assert _declared(positions) == {(0, 0), (1, 1)} <= _kept_coordinates(positions, ("batch", 3, a, b))
    for dims, attrs in (((a, b), {"order": (0, 1, 3, 2)}), ((b, b), {"order": (0, 2, 1, 3)}),
                        ((a, b), {"physical_index": (2, 0)}), ((a, b), {"physical_shape": ("batch", a, 3, b)})):
        op = g.slice(source(dims, ()), dims, f"unrecorded{len(g.tensors)}").producer
        op.inputs[0].layout = None
        op.attrs.update(attrs)
        with pytest.raises(DerivationError, match="executed layout is not recorded"):
            _declared(op)
    trailing = g.reshape(source((a, d), ("batch", a, 2, d)), (a, b, a), "trailing").producer     # a non-feature last
    with pytest.raises(DerivationError, match="not its trailing axes"):
        _declared(trailing)
    wrong = g.slice(source((a, b)), (a,), "wrong").producer          # executed, axis 2 (a) goes: b is left
    wrong.attrs["physical_index"] = (2, 0)
    with pytest.raises(DerivationError, match="does not hold its dims"):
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
    lln = layout.sum_of({}, [e], [a, b, c])
    assert layout.sum_of(parity, [e], [a, b, c]) == lln
    assert layout.sum_of(parity, [e], [a, b, c]) == lln
    assert layout.sum_of(parity, [a], [b, c])[2]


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
    basis = _Basis(8, torch.float64, zero_odd=True, along=lambda parity: layout.along(parity, [b], ()))
    x = torch.randn(8, 1, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    basis.extend(x, {"S": -1}, basis.gram_with(x, {"S": -1}), x.T @ x / 8, 1e-9)
    assert basis.odd(view).tolist() == [False]
    assert basis.odd({"T": -1}).tolist() == [True]


def test_muon_hidden_updates_are_finite_rank():
    from tensor_engine.assumptions import ExactRank, Structure

    graph = mlp(depth=2)
    rows = {u.param: u for u in update_structures(graph, MUON)}
    assert not rows["W_h1"].agrees               # configured flat (rank ~ n); TP: rank B*P
    assert rows["W_in"].agrees and rows["W_out"].agrees     # a fixed side caps the rank either way
    fixed = MUON.with_settings(rank=ExactRank(ONE))
    hidden = next(u for u in update_structures(graph, fixed) if u.param == "W_h1")
    assert (hidden.configured, hidden.rank, hidden.agrees) == (Structure.FLAT, ONE, True)


def states_transient_and_gradient_regimes(orders, derivation) -> bool:
    """The recurrence reports transient/alignment premises, its interval reads' (`Orders.interval_inputs`) and the
    gradient regimes at both scales."""
    expected = {TRANSIENT_PROPAGATION, *(s for stated in orders.interval_inputs.values() for s in stated)}
    if orders.trained_alignment:
        expected.add(TRAINED_ALIGNMENT)
    for scale in (GradientScale.INIT, GradientScale.TRAINING):
        regimes = provenance.backward_regimes(derivation.graph, replace(derivation.assumptions, gradient_scale=scale),
                                               derivation.scales)
        expected.update(r for name, rs in regimes.items() if derivation.params[name].mu is not None for r in rs)
    return set(orders.stated) == expected

def test_first_steps_of_zero_init_readout():
    f = first_steps(mlp_zero_readout())
    assert f["update"] == {"W_out": 1, "W_h1": 2, "W_in": 2}
    assert f["delta"]["h1"] == 2 and f["delta"]["W_out"] == 1


def test_rank_bottleneck_onset_from_the_graph():
    """Rank-bottleneck transient orders for normalised and gradient-linear steps."""
    g = lora_stack()
    d = derive_for(g, ADAM)
    sign = orders(d, ADAM, damping=False)
    assert states_transient_and_gradient_regimes(sign, d)
    # Adam's eps sits at each adapter's smallest reading (`solve.size_eps`): damping changes no step
    assert orders(d, ADAM) is sign
    f = first_steps(g, orders=sign)
    assert {p: f["update_order"][p] for p in ("W_up_A", "W_up_B")} == {"W_up_A": 2, "W_up_B": 1}
    assert f["delta_order"]["unembed"] == f["delta_order"]["W_up_A"] == 2
    assert sign.first("grad", "W_up_B") == 3
    assert sign.at("grad", "W_up_B", 1) == sign.steady["grad"]["W_up_B"] - n(width="1/2")
    adapters = {"W_up_A", "W_up_B", "W_down_A", "W_down_B"}
    for opt, damping in ((SGD, True),):
        d = derive_for(g, opt)
        o = orders(d, opt, damping=damping)
        assert states_transient_and_gradient_regimes(o, d)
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

    def deficient_state(derived, scales, assumptions, forward=None, layers=True, forward_at=None, earliest=None,
                        **interval):
        nonlocal calls
        calls += 1
        change, tensor_grad, grads, read = real_state(derived, scales, assumptions, forward, layers, forward_at,
                                                      earliest, **interval)
        if calls > 1:       # past the start's training state
            for param in training:
                update = derivation.scales[param].mu - n(width=1)
                grads[param] = update - derivation.scales[param].mu + training[param].max(at_init[param])
        return change, tensor_grad, grads, read

    monkeypatch.setattr(module, "state", deficient_state)
    derivation.orders_memo.clear()      # derive read the real recurrence
    result = module.orders(derivation, SGD, damping=False)

    assert result.first("update", "W_h1") is None
    assert result.at("update", "W_h1", 100) == result.steady["update"]["W_h1"] - n(width=1)
    assert states_transient_and_gradient_regimes(result, derivation)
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
    assert states_transient_and_gradient_regimes(o, d)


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


def test_orders_cut_a_geometric_recurrence_at_no_fixed_step(monkeypatch):
    """A recurrence whose orders still rise at the round limit (each step halves the deficit: a fractional slope,
    converging only geometrically) is cut there: not converged, its changing orders at no fixed step, and no peak is
    read off it."""
    d = derive_for(mlp(depth=2, biases=False), SGD)
    real_state = onset_module.state
    training = real_state(d, d.scales, replace(d.assumptions, gradient_scale=GradientScale.TRAINING))[2]
    at_init = real_state(d, d.scales, replace(d.assumptions, gradient_scale=GradientScale.INIT))[2]
    calls = 0

    def increasing_state(derivation, scales, assumptions, forward=None, layers=True, forward_at=None,
                         earliest=None, **interval):
        nonlocal calls
        calls += 1
        assert calls < 1000, "orders did not terminate on a strictly increasing recurrence"
        change, tensor_grad, grads, read = real_state(derivation, scales, assumptions, forward, layers, forward_at,
                                                      earliest, **interval)
        if calls == 1:       # the start's training state
            return change, tensor_grad, grads, read
        for p in training:
            grown = scales[p].grown
            steady = d.scales[p].mu
            target = steady - Mono.of(width=1) if grown is None else (grown + steady) / 2
            grads[p] = target - d.scales[p].mu + training[p].max(at_init[p])
        return change, tensor_grad, grads, read

    monkeypatch.setattr(onset_module, "state", increasing_state)
    d.orders_memo.clear()       # derive read the real recurrence
    out = onset_module.orders(d, SGD, damping=False)
    assert not out.converged and out.fixed_point() is None
    assert all(out.first("update", p) is None for p in training)
    assert len(out.update) > 3 and out.update[-1] != out.update[-2]
    with pytest.raises(DerivationError, match="cut before its fixed point"):     # a later step may over-step
        onset_module.peak_gradients(d, SGD)


def test_orders_skip_parameters_the_loss_ignores():
    g = mlp(depth=2, biases=False)
    g.linear(g.tensors["h0"], g.dims["hidden"], "W_unused")
    d = derive_for(g, ADAM)
    assert "W_unused" not in orders(d, ADAM).update[0]


def test_a_sphere_step_breaks_the_saddle():
    """A sphere-normalised step escapes the saddle at the undamped recurrence's steps (W_up_B from its first step, no
    longer delayed to 3 by an eps above its init gradient): its eps sits at each adapter's smallest reading."""
    g = lora_stack()
    d = derive_for(g, HYPERP)
    o = orders(d, HYPERP, damping=True)
    assert o is orders(d, HYPERP, damping=False)
    assert (o.first("update", "W_up_A"), o.first("update", "W_up_B")) == (2, 1)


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
    assert c.coherent == c.over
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
    assert coherence_disagreements(graph, coherent(graph, "unembed")) == []
    assert coherence_disagreements(deepcopy(graph), resolved) == []
    foreign = deep_transformer(tied=True).tensors["unembed"]
    assert [(c.op, c.engine) for c in coherence_disagreements(graph, ((foreign, ("d_model",)),))] == [("unembed", ())]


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
    assert [c.coherent for c in prov.contractions if c.op == name] == [()]
    assert zero_mean(name, prov) is expected


def _sum_moments(n: int, m1: float, m2: float, m3: float, m4: float) -> tuple[float, float]:
    """E[T^2], E[T^4] of T = z_1 + ... + z_n, z i.i.d. with raw moments m1..m4."""
    second = n * m2 + n * (n - 1) * m1 ** 2
    fourth = (n * m4 + 4 * n * (n - 1) * m1 * m3 + 3 * n * (n - 1) * m2 ** 2
              + 6 * n * (n - 1) * (n - 2) * m1 ** 2 * m2 + n * (n - 1) * (n - 2) * (n - 3) * m1 ** 4)
    return second, fourth


def _gain_sum(case: str) -> Graph:
    """s = sum_i relu(W x)_i a, a traced "normal" gain: one scalar ("scalar"), one per column k of a (n, k) input summed
    over n ("partial"), or one per summed coordinate ("coordinate")."""
    g = Graph()
    one, n, k = g.dim("one", base_size=1), g.dim("n", width=1), g.dim("k")
    g.init_laws["a"] = "normal"
    h = g.act(g.linear(g.input("x", one), (n, k) if case == "partial" else n, "W"), "relu", name="h")
    y = g.gain(h, "a", {"scalar": (), "partial": (k,), "coordinate": (n,)}[case])
    g.loss(g.feature_reduce(y, (n,), (k,) if case == "partial" else (), "s", "sum", (2,), False))
    return g


@pytest.mark.parametrize("case", ["scalar", "partial", "coordinate"])
def test_a_drawn_gain_sum_keeps_its_unproved_mean_reading_upper_only(case):
    """Missing odd parity does not prove a mean: independent gains give E[S^2]=n/2, RMS exponent 1/2.
    Shared gains give E[S^2]=m1^2 n^2+(m2-m1^2)n. The engine's coherent bound is explicitly unattained;
    executed moments use exact finite-width Chebyshev bands, with m_k the moments of relu(N(0,1))."""
    from tensor_engine.nondegeneracy import row_status, witnesses
    from tensor_engine.primitives.feature_reduce import INIT_MEAN_READING

    d, sets = witnesses(lambda: derive_for(_gain_sum(case), SGD))
    exponent = d.forward["s"].get("width") - d.params["a"].sigma.get("width")
    mean_rows = [row for found in sets for row in found.rows if row.op == "s" and row.init and row.cited
                 and any(key.source == "equicorrelated_sum" and key.index == 0 for key in row.cited)]
    assert mean_rows and all(row_status(row)[0] == "upper_only" for row in mean_rows)
    assert INIT_MEAN_READING in d.stated
    m1, m2, m3, m4 = (2 * math.pi) ** -0.5, 0.5, 2 * (2 * math.pi) ** -0.5, 1.5
    shared = case != "coordinate"
    law_exponent = Fraction(1) if shared else Fraction(1, 2)
    assert exponent == 1  # the reported upper bound, whose dominant witness is classified above
    assert (exponent == law_exponent) is shared
    draws, columns, generator = 4096, 4 if case == "partial" else 1, torch.Generator().manual_seed(11)
    for n in (64, 256, 1024):
        if shared:
            second, fourth = _sum_moments(n, m1, m2, m3, m4)
            fourth *= 3                                     # E[a^4] = 3
        else:
            second, fourth = n * m2, 3 * n * m4 + 3 * n * (n - 1) * m2 ** 2
        h = torch_ops.act(torch.randn(draws, n, columns, generator=generator, dtype=torch.float64), "relu")
        a = torch.randn(draws, n if case == "coordinate" else 1, columns, generator=generator, dtype=torch.float64)
        squares = torch_ops.gain(h, a).sum(1).pow(2).flatten()
        half = math.sqrt((fourth - second ** 2) / (squares.numel() * CHEBYSHEV))
        assert abs(squares.mean().item() - second) <= half, (n, squares.mean().item(), second, half)


def _scalar_gain_survivor(case: str) -> Graph:
    """Review r5's survivors, a scalar drawn gain a: "normgroup" s = mean_n RMSNorm_k(relu(W x) a) over a fixed k = 4;
    "twouse" s = mean_n (W (a x)) (W x) with x of size 1; "lingain" s = mean_n (W (a x)) relu(W x), x dense of size
    4."""
    g = Graph()
    g.init_laws["a"] = "normal"
    n, k = g.dim("n", width=1), g.dim("k", base_size=4)
    if case == "normgroup":
        h = g.act(g.linear(g.input("x", g.dim("one", base_size=1)), (n, k), "W"), "relu", name="h")
        g.loss(g.feature_reduce(g.norm(g.gain(h, "a", ()), "nz", gain=False, over=(k,)), (n,), (k,), "s", "mean",
                                (2,), False))
        return g
    x = g.input("x", g.dim("f", base_size=1 if case == "twouse" else 4), encoding="dense")
    y, other = g.linear(g.gain(x, "a", ()), n, "W"), g.linear(x, n, "W2", shared="W")
    other = other if case == "twouse" else g.act(other, "relu", name="h")
    g.loss(g.feature_reduce(g.mul(y, other, "z"), (n,), (), "s", "mean", (2,), False))
    return g


def _normgroup_confidence(eps, gain_floor, widths, draws):
    """Failure bound for all draws/widths at the unchanged (15/32 - sqrt(TAIL/(2n)))^2 threshold.

    Given K>0 positive coordinates, q0 = sum(relu(z))/(2|relu(z)|) has mean K Gamma(K/2) /
    (2 sqrt(pi) Gamma((K+1)/2)); mixing K ~ Binomial(4, 1/2) gives 5/16 + 11/(12 pi).
    Set q0=0 when K=0.
    For R=1/4, P(0<|relu(z)|<R) <= ((1+sqrt(2/pi) R)^4-1)/16 (box bound, by K).
    On |relu(z)|>=R and |a|>=gain_floor, q >= q0 (1+4 eps/(gain_floor R)^2)^-1/2.
    Hoeffding applies conditionally on a to independent rows,
    with this lower mean and q in [0,1]. Union-bound its tail and P(|a|<gain_floor) over every comparison.
    """
    radius = 1 / 4
    small_radius = ((1 + math.sqrt(2 / math.pi) * radius) ** 4 - 1) / 16
    mean_lower = (5 / 16 + 11 / (12 * math.pi) - small_radius) / math.sqrt(
        1 + 4 * eps / (gain_floor * radius) ** 2)
    if mean_lower < 15 / 32:
        raise ValueError("epsilon attenuation does not establish the normgroup threshold")
    small_gain = math.erf(gain_floor / math.sqrt(2))
    return draws * sum(small_gain + math.exp(-2 * width * (
        mean_lower - 15 / 32 + math.sqrt(TAIL / (2 * width))) ** 2) for width in widths)


def test_normgroup_confidence_accounts_for_small_gaussian_gains():
    """Positive epsilon prevents cancelling a tiny scalar gain, even on a constant unit row."""
    eps, gain_floor, widths, draws = 1e-12, 2e-5, (64, 256, 1024), 1024
    failure = _normgroup_confidence(eps, gain_floor, widths, draws)
    assert 0 < draws * len(widths) * math.erf(gain_floor / math.sqrt(2)) < failure < 0.05
    h, a = torch.ones(1, 1024, 4, dtype=torch.float64), torch.tensor(1e-7, dtype=torch.float64)
    s = torch_ops.norm(torch_ops.gain(h, a), (-1,), eps=eps).mean(1)
    assert s.pow(2).mean().item() < (15 / 32 - math.sqrt(TAIL / (2 * 1024))) ** 2
    with pytest.raises(ValueError, match="epsilon attenuation"):
        _normgroup_confidence(eps, a.item(), widths, draws)


@pytest.mark.parametrize("case", ["normgroup", "twouse", "lingain"])
def test_a_scalar_drawn_gain_leaves_a_coherent_mean_coherent(case):
    """The rule reads each mean coherent (an LLN limit), not a CLT fluctuation odd under a. Executed (shipped ops, unit
    draws, x = 1 (the data fixed), so W x ~ N(0, I_n)): twouse s = a mean_i z_i, z = y^2; lingain z = y relu(y) =
    relu(y)^2; E[s^2] = E[T^2] / n^2, E[s^4] = 3 E[T^4] / n^4 (`_sum_moments`; y^2's moments 1, 3, 15, 105, relu(y)^2's
    half of them): the Chebyshev band holds at n = 64 / 256 / 1024 around a Theta(1) mean. normgroup: Jensen gives
    mean_k s_k^2 >= (mean_i q_i)^2, q_i = mean_k r_ik / sqrt(mean_k r_ik^2 + eps/a^2).
    `_normgroup_confidence` includes attenuation, small Gaussian gains and all 3072 comparisons: failure < 0.05
    (a conservative bound about 0.0491), at the original threshold; it is not an e^-TAIL family bound."""
    (record,) = [c for c in init_provenance(_scalar_gain_survivor(case)).contractions if c.op == "s"]
    assert record.coherent, record
    generator, draws, chunk = torch.Generator().manual_seed(13), 16384, 1024
    widths, eps = (64, 256, 1024), 1e-12
    if case == "normgroup":
        failure = _normgroup_confidence(eps, 2e-5, widths, chunk)
    for n in widths:
        if case == "normgroup":
            a = torch.randn(chunk, 1, 1, generator=generator, dtype=torch.float64)
            h = torch_ops.act(torch.randn(chunk, n, 4, generator=generator, dtype=torch.float64), "relu")
            s = torch_ops.norm(torch_ops.gain(h, a), (-1,), eps=eps).mean(1)
            assert s.pow(2).mean(-1).min().item() >= (15 / 32 - math.sqrt(TAIL / (2 * n))) ** 2, (n, failure)
            continue
        f, total = (1, 0.0) if case == "twouse" else (4, 0.0)
        for _ in range(draws // chunk):
            a = torch.randn(chunk, 1, 1, generator=generator, dtype=torch.float64)
            w = torch.randn(chunk, n, f, generator=generator, dtype=torch.float64)
            x = torch.ones(f, dtype=torch.float64)
            y = (w @ torch_ops.gain(x, a.reshape(chunk, 1, 1)).transpose(-1, -2)).squeeze(-1) * f ** -0.5
            other = w @ x * f ** -0.5                       # one W per draw: a batched product, not `linear`
            other = other if f == 1 else torch_ops.act(other, "relu")
            total += (y * other).mean(-1).pow(2).sum().item()
        moments = (1, 3, 15, 105) if f == 1 else (0.5, 1.5, 7.5, 52.5)
        second, fourth = (m / n ** p for m, p in zip(_sum_moments(n, *moments), (2, 4)))
        half = math.sqrt((3 * fourth - second ** 2) / (draws * CHEBYSHEV))
        assert abs(total / draws - second) <= half < second, (n, total / draws, second, half)


def _sum_gain(d, name: str) -> Fraction:
    """The width exponent sum ``name`` adds to its summand's init scale (each derivation sizes the inits its own
    way)."""
    (op,) = [op for op in d.graph.ops if op.output.name == name]
    return d.forward[name].get("width") - d.forward[op.inputs[0].name].get("width")


def _stated_coherent_over_clt(g: Graph, name: str) -> Fraction:
    """A sum whose entries read one source at several coordinates: read coherent with the upper bound stated; returns its
    gain's width exponent (`_sum_gain`) over the CLT reading's (`_without`: its own entry left out)."""
    from tensor_engine.primitives.feature_reduce import INIT_MEAN_READING
    (record,) = [c for c in init_provenance(g).contractions if c.op == name]
    assert record.coherent and "at several coordinates" in record.reason, record
    d = derive_for(g, SGD)
    assert INIT_MEAN_READING in d.stated
    return _sum_gain(d, name) - _sum_gain(derive_for(g, SGD, _without(g, name)), name)


def _without(g: Graph, name: str) -> Assumptions:
    """The default `init_coherent` but for ``name``'s entry: its sum read CLT, the sums over copies kept (identical
    copies cannot be read below coherent, `solve._check_copy_sums`)."""
    return Assumptions(init_coherent=tuple((g.tensors[t], dims) for t, dims in coherent_at_init(g).items() if t != name))


def test_a_shared_bias_does_not_certify_a_sum_after_an_independent_centred_product():
    """S_j=sum_i(W_ij+b_j)V_ij has E[S_j^2]=2n and E[S_j^4]=18n^2+18n.

    Conditional on W,b, S is Gaussian with variance Q=sum_i(W_i+b)^2; E[Q^2]=6n^2+6n.
    Different summands have zero covariance (independent centred V entries), even though they share b: odd under V's
    own values, read at distinct coordinates along the sum (`provenance.correlated`), the engine reads the executed
    CLT size, not the coherent one n^1/2 above it.
    Chebyshev bands use these exact finite-width moments and independent draw/column pairs.
    """
    from types import SimpleNamespace
    from tensor_engine.primitives import of

    g = Graph()
    one, n, k = g.dim("one", base_size=1), g.dim("n", width=1), g.dim("k", base_size=2)
    w = g.linear(g.input("cw", one), (n, k), "W")
    v = g.linear(g.input("cv", one), (n, k), "V")
    h = g.bias(w, "b", dims=(k,), zero_init=False)
    p = g.mul(h, v, "p")
    prov = init_provenance(g)
    assert prov.parity[p.name]["V"] == -1
    assert "b" in lineage.repeated_along(prov.lineage[p.name], 0, n.base_size)
    total = g.feature_reduce(p, (n,), (k,), "s", "sum", (2,), False)
    g.loss(total)
    (record,) = [c for c in init_provenance(g).contractions if c.op == "s"]
    assert not record.coherent, record
    assert derive_for(g, SGD).forward["s"] == derive_for(g, SGD, Assumptions(init_coherent=())).forward["s"]

    draws, columns, generator = 4096, 2, torch.Generator().manual_seed(23)
    unit_input = torch.ones(1, 1, 1, dtype=torch.float64)
    for width in (8, 16, 32):
        sizes = {"one": 1, "n": width, "k": columns}
        ctx = SimpleNamespace(factor=lambda op: 1.0, ratios={"width": width},
                              numel=lambda dims: math.prod(sizes[dim.name] for dim in dims))

        def execute(weight, other, bias):
            left = of(w.producer).run(w.producer, [unit_input], weight, ctx)
            right = of(v.producer).run(v.producer, [unit_input], other, ctx)
            biased = of(h.producer).run(h.producer, [left], bias, ctx)
            product = of(p.producer).run(p.producer, [biased, right], None, ctx)
            return product, of(total.producer).run(total.producer, [product], None, ctx)

        weights = [torch.randn(draws, width, columns, 1, generator=generator, dtype=torch.float64)
                   for _ in range(2)]
        bias = torch.randn(draws, columns, generator=generator, dtype=torch.float64)
        product, result = torch.vmap(execute)(*weights, bias)
        samples, second = draws * columns, 2 * width
        half = math.sqrt((14 * width ** 2 + 18 * width) / (samples * CHEBYSHEV))
        assert abs(result.square().mean().item() - second) <= half
        assert second + half < width ** 2  # even n^2 is outside the band; the coherent reading is 2n^2
        covariance = (product[..., 0, :] * product[..., 1, :]).mean().item()
        assert abs(covariance) <= math.sqrt(6 / (samples * CHEBYSHEV)) < 2


@pytest.mark.parametrize("square", [False, True])
@pytest.mark.parametrize("seed", [17, 31, 43])
def test_repeated_lineage_reads_a_stated_coherent_sum(square, seed):
    """Negative control: one drawn vector copied along the summed axis (its square too) is a genuinely repeated source,
    E[S^2] = n^2 E[v^2] (n^2 E[v^4]): read coherent, stated, not CLT."""
    from types import SimpleNamespace
    from tensor_engine.primitives import of

    g = Graph()
    copies, channel = g.dim("copies", width=1), g.dim("channel", base_size=2)
    vector = g.linear(g.input("unit", g.dim("unit_dim", base_size=1)), channel, "draw")
    repeated = g.expand(vector, (copies, channel), "repeated", new=(0,))
    value = g.mul(repeated, repeated, "squared") if square else repeated
    total = g.feature_reduce(value, copies, channel, "total", "sum", (2,), False)
    g.loss(total)
    assert _stated_coherent_over_clt(g, "total") == Fraction(1, 2)

    draws, generator = 8192, torch.Generator().manual_seed(seed)
    unit_input = torch.ones(1, 1, 1, dtype=torch.float64)
    for width in (8, 16, 32):
        sizes = {"unit_dim": 1, "copies": width, "channel": 2}
        ctx = SimpleNamespace(size=lambda dim: sizes[dim.name], factor=lambda op: 1.0,
                              ratios={"width": width},
                              numel=lambda dims: math.prod(sizes[dim.name] for dim in dims))

        def execute(weight):
            v = of(vector.producer).run(vector.producer, [unit_input], weight, ctx)
            r = of(repeated.producer).run(repeated.producer, [v], None, ctx)
            z = of(value.producer).run(value.producer, [r, r], None, ctx) if square else r
            return of(total.producer).run(total.producer, [z], None, ctx)

        weights = torch.randn(draws, 2, 1, generator=generator, dtype=torch.float64)
        squares = torch.vmap(execute)(weights).square()
        second, fourth = width ** 2 * (3 if square else 1), width ** 4 * (105 if square else 3)
        # Var(S^2) / (independent draw/column pairs * failure probability), with Gaussian moments through order 8.
        half = math.sqrt((fourth - second ** 2) / (squares.numel() * CHEBYSHEV))
        assert half < second - second / width  # the CLT moment lies outside this derived band
        assert abs(squares.mean().item() - second) <= half, (seed, width, second, half)


@pytest.mark.parametrize("base_size", [None, 1])
@pytest.mark.parametrize("broadcast", [True, False])
def test_a_drawn_bias_broadcast_along_the_sum_is_a_shared_term(broadcast, base_size):
    """s = sum_i (W x)_i + b over n: a drawn bias constant along n adds n b, E[S^2] = n + n^2 (unit draws); one per
    coordinate keeps the sum odd under W's and b's flips, E[S^2] = 2 n. The broadcast case reads coherent (stated, attained:
    n + n^2); the coordinate case keeps its CLT reading. Executed (shipped bias), S is Gaussian, so the mean of
    S^2 lies in the Chebyshev band of variance 2 E[S^2]^2. A reference size of 1 still grows asymptotically."""
    from types import SimpleNamespace
    from tensor_engine.primitives import of

    g = Graph()
    columns = 1 if base_size == 1 else 4
    one, n, k = g.dim("one", base_size=1), g.dim("n", base_size=base_size, width=1), g.dim("k", base_size=columns)
    h = g.linear(g.input("x", one), (n, k), "W")
    x = g.bias(h, "b", dims=(k,) if broadcast else (n, k), zero_init=False)
    read = init_provenance(g)
    assert lineage.repeated_along(read.lineage[x.name], 0, n.extent) == (["b"] if broadcast else [])
    total = g.feature_reduce(x, (n,), (k,), "s", "sum", (2,), False)
    g.loss(total)
    if broadcast:
        assert _stated_coherent_over_clt(g, "s") == Fraction(1, 2)
    else:
        assert not next(c for c in init_provenance(g).contractions if c.op == "s").coherent
        assert _sum_gain(derive_for(g, SGD), "s") == Fraction(1, 2)
    draws, generator = 4096, torch.Generator().manual_seed(12)
    unit_input = torch.ones(1, 1, 1, dtype=torch.float64)
    for width in (64, 256, 1024):
        sizes = {"one": 1, "n": width, "k": columns}
        ctx = SimpleNamespace(factor=lambda op: 1.0, ratios={"width": width},
                              numel=lambda dims: math.prod(sizes[dim.name] for dim in dims))

        def execute(weight, bias):
            projected = of(h.producer).run(h.producer, [unit_input], weight, ctx)
            biased = of(x.producer).run(x.producer, [projected], bias, ctx)
            return of(total.producer).run(total.producer, [biased], None, ctx)

        w = torch.randn(draws, width, columns, 1, generator=generator, dtype=torch.float64)
        b = torch.randn((draws, columns) if broadcast else (draws, width, columns),
                        generator=generator, dtype=torch.float64)
        squares = torch.vmap(execute)(w, b).pow(2).flatten()
        second = width + width ** 2 if broadcast else 2 * width
        half = math.sqrt(2 * second ** 2 / (squares.numel() * CHEBYSHEV))
        assert abs(squares.mean().item() - second) <= half, (width, squares.mean().item(), second, half)


@pytest.mark.parametrize("bias_rank", [1, 2, 3])
@pytest.mark.parametrize("uniform", [False, True])
def test_joint_reduction_reads_partial_source_sharing_per_axis(bias_rank, uniform):
    g = Graph()
    one, k, n = g.dim("one", base_size=1), g.dim("k", width=1), g.dim("n", width=1)
    dims = (k, n, g.dim("c", base_size=2))
    h = g.linear(g.input("x", one), dims, "W")
    y = g.bias(h, "b", dims=dims[-bias_rank:], zero_init=False)
    if uniform:
        y = g.bias(y, "shared", dims=dims[-1:], zero_init=False)
    g.loss(g.feature_reduce(y, (k, n), dims[-1:], "joint", "sum", (2, 3), False))
    if bias_rank < 3 or uniform:                                # coherent along the axes b repeats along
        assert _stated_coherent_over_clt(g, "joint") == (Fraction(1, 2) if bias_rank == 2 and not uniform else 1)
    else:
        (reading,) = [c for c in init_provenance(g).contractions if c.op == "joint"]
        assert not reading.coherent


@pytest.mark.parametrize("axes", [(2, 3), (3, 2)])
def test_a_joint_sum_bounds_partial_sharing_and_matches_successive_execution(axes):
    """sum_ki(W_ki + b_i) has second moment n^2 + n^3 at x=1. The inner sum reads CLT; the outer sum reads its shared
    entries coherent (stated), n^(3/2) overall, and so does a joint sum, per axis (coherent along k, CLT along n).
    Each executed sum is Gaussian, so its sample mean square / second moment is chi2_draws / draws."""
    from copy import deepcopy
    from types import SimpleNamespace
    from tensor_engine.claims import attainment
    from tensor_engine.primitives import of

    g = Graph()
    one = g.dim("one", base_size=1)
    k, n = g.dim("k", width=1), g.dim("n", width=1)
    y = g.bias(g.linear(g.input("x", one), (k, n), "W"), "b", dims=(n,), zero_init=False)
    inner = g.feature_reduce(y, (n,), (k,), "inner", "sum", (3,), False)
    assert not next(c for c in init_provenance(g).contractions if c.op == "inner").coherent
    joint_graph = deepcopy(g)
    serial = g.feature_reduce(inner, (k,), (), "serial", "sum", (2,), False)
    g.loss(serial)
    assert _stated_coherent_over_clt(g, "serial") == Fraction(1, 2)
    assert _sum_gain(derive_for(g, SGD), "serial") + _sum_gain(derive_for(g, SGD), "inner") == Fraction(3, 2)

    joint_y = joint_graph.tensors[y.name]
    joint = joint_graph.feature_reduce(joint_y, joint_y.dims, (), "joint", "sum", axes, False)
    joint_graph.loss(joint)
    assert _stated_coherent_over_clt(joint_graph, "joint") == Fraction(1, 2)
    assert _sum_gain(derive_for(joint_graph, SGD), "joint") == Fraction(3, 2)
    key = ("feature_reduce", "forward", "equicorrelated_sum", 0, "factor+gain+gain+x0")
    assert attainment.attains_table()[key][0] == "upper_only"

    draws, generator = 4096, torch.Generator().manual_seed(19)
    for width in (8, 16, 32):
        sizes = {"one": 1, "k": width, "n": width}
        ctx = SimpleNamespace(factor=lambda op: 1.0, ratios={"width": width},
                              numel=lambda dims: math.prod(sizes[dim.name] for dim in dims))
        h = torch.randn(draws, 1, width, width, generator=generator, dtype=torch.float64)
        b = torch.randn(draws, 1, 1, width, generator=generator, dtype=torch.float64)
        biased = of(y.producer).run(y.producer, [h], b, ctx)
        direct = of(joint.producer).run(joint.producer, [biased], None, ctx)
        first = of(inner.producer).run(inner.producer, [biased], None, ctx)
        successive = of(serial.producer).run(serial.producer, [first], None, ctx)
        torch.testing.assert_close(direct, successive, rtol=1e-12, atol=1e-12)
        second = width ** 2 + width ** 3
        lo = second * (1 - 2 * math.sqrt(TAIL / draws))
        hi = second * (1 + 2 * math.sqrt(TAIL / draws) + 2 * TAIL / draws)
        assert lo <= direct.square().mean().item() <= hi < width ** 4


@pytest.mark.parametrize("sliced", [False, True])
def test_a_drawn_bias_keeps_independent_coordinates_when_broadcast_off_the_sum(sliced):
    """s_k = sum_i(W_ki + b_i) has E[s_k^2]=2n, although b is shared over k. The square mean over k has
    variance 2 n^2 (1+3/k): shared b correlates different k's squares, so only draws count as independent."""
    g = Graph()
    one, k, n = g.dim("one", base_size=1), g.dim("k", base_size=4), g.dim("n", base_size=4, width=1)
    options = {"param_dims": (g.dim("stored", base_size=8, width=1),),
               "param_slice": (Fraction(0), Fraction(1, 2))} if sliced else {}
    y = g.bias(g.linear(g.input("x", one), (k, n), "W"), "b", dims=(n,), zero_init=False, **options)
    g.loss(g.feature_reduce(y, (n,), (k,), "s", "sum", (3,), False))
    init = init_provenance(g)
    (record,) = [c for c in init.contractions if c.op == "s"]
    assert not record.coherent, record
    assert lineage.repeated_along(init.lineage[y.name], 0, k.base_size) == ["b"]
    assert lineage.repeated_along(init.lineage[y.name], 1, n.base_size) == []
    assert _sum_gain(derive_for(g, SGD), "s") == Fraction(1, 2)
    draws, columns, generator = 4096, 4, torch.Generator().manual_seed(17)
    for width in (64, 256, 1024):
        h = torch.randn(draws, columns, width, generator=generator, dtype=torch.float64)
        b = torch.randn(draws, 1, width, generator=generator, dtype=torch.float64)
        squares = torch_ops.bias(h, b).sum(-1).pow(2).mean(-1)
        second = 2 * width
        half = math.sqrt(2 * width ** 2 * (1 + 3 / columns) / (draws * CHEBYSHEV))
        assert abs(squares.mean().item() - second) <= half, (width, squares.mean().item(), second, half)


@pytest.mark.parametrize("axis", [2, 3])
def test_transposed_drawn_bias_reduction_uses_executed_axes(axis):
    """t_ij=W_ji+b_i: sum_j has variance n+n^2; sum_i has variance 2n.

    A single output coordinate per independent draw is Gaussian. Its mean square has the exact chi-square law;
    the Laurent-Massart band uses the population variance, with family failure at most 12 exp(-TAIL).
    """
    from types import SimpleNamespace
    from tensor_engine.primitives import of

    g = Graph()
    one, n = g.dim("one", base_size=1), g.dim("n", width=1)
    h = g.linear(g.input("x", one, encoding="dense"), (n, n), "W")
    y = g.bias(h, "b", dims=(n,), zero_init=False)
    t = g.reshape(y, (n, n), "transpose", order=(0, 1, 3, 2))
    read = init_provenance(g)
    (piece,) = read.lineage[t.name]["b"]
    assert piece.axes == (0,)
    assert lineage.repeated_along(read.lineage[t.name], axis - 2, n.extent) == (["b"] if axis == 3 else [])
    total = g.feature_reduce(t, (n,), (n,), "s", "sum", (axis,), False)
    g.loss(total, CROSS_ENTROPY)
    if axis == 3:
        assert _stated_coherent_over_clt(g, "s") == Fraction(1, 2)       # n + n^2: attained
    else:
        (record,) = [c for c in init_provenance(g).contractions if c.op == "s"]
        assert not record.coherent
        assert _sum_gain(derive_for(g, SGD), "s") == Fraction(1, 2)

    draws, chunk, generator = 4096, 128, torch.Generator().manual_seed(29)
    unit_input = torch.ones(1, 1, 1, dtype=torch.float64)
    for width in (8, 16, 32):
        ctx = SimpleNamespace(factor=lambda op: 1.0, ratios={"width": width},
                              size=lambda dim: 1 if dim == one else width,
                              numel=lambda dims: math.prod(1 if dim == one else width for dim in dims))

        def execute(weight, bias):
            projected = of(h.producer).run(h.producer, [unit_input], weight, ctx)
            biased = of(y.producer).run(y.producer, [projected], bias, ctx)
            transposed = of(t.producer).run(t.producer, [biased], None, ctx)
            result = of(total.producer).run(total.producer, [transposed], None, ctx)
            return transposed, result

        square_sum = 0.0
        for _ in range(draws // chunk):
            weights = torch.randn(chunk, width, width, 1, generator=generator, dtype=torch.float64)
            biases = torch.randn(chunk, width, generator=generator, dtype=torch.float64)
            transposed, result = torch.vmap(execute)(weights, biases)
            expected = weights[..., 0].transpose(-1, -2) + biases.unsqueeze(-1)
            torch.testing.assert_close(transposed[:, 0, 0], expected)
            torch.testing.assert_close(result[:, 0, 0], expected.sum(axis - 1))
            square_sum += result[:, 0, 0, 0].square().sum().item()
        second = width + width ** 2 if axis == 3 else 2 * width
        lo = second * (1 - 2 * math.sqrt(TAIL / draws))
        hi = second * (1 + 2 * math.sqrt(TAIL / draws) + 2 * TAIL / draws)
        assert lo <= square_sum / draws <= hi
        if axis == 3:
            assert lo > 2 * width  # the false CLT reading is outside the band


def _executed_rms_slope(g: Graph, d, name: str):
    """The RMS log-slope of tensor ``name`` along width (`slope_null.Mean` over seed sets), executed in `GraphModel`
    (float64) at ``d``'s init with a unit input ``x``, n = 16 ... 128 (base 8)."""
    from tensor_engine import parameterize
    from tensor_engine.torch_model import GraphModel, Shape
    from tests.slope_null import SETS, Mean, log_slope

    init, unit_input = parameterize(d, SGD), torch.ones(1, 1, 1, dtype=torch.float64)
    widths, draws = (16, 32, 64, 128), 48
    models = [GraphModel(g, d, init, Shape({"one": 1, "n": 8}, {"width": width / 8}, {})).double()
              for width in widths]

    def second_moment(model, seed):
        """E[t^2] over ``draws`` fresh engine inits of ``model`` (`initial_params`), executed under one vmap."""
        torch.default_generator.manual_seed(seed)
        drawn = [model.initial_params() for _ in range(draws)]
        params = {f"params.{key}": torch.stack([p[key] for p in drawn]).detach().double() for key in drawn[0]}
        run = torch.func.vmap(lambda p: torch.func.functional_call(
            model, p, (None,), {"inputs": {"x": unit_input}, "record": True})[1][name][0])
        return run(params).square().mean().item()

    return Mean.of([log_slope(widths, [second_moment(model, k * len(widths) + w) for w, model in enumerate(models)])
                    / 2 for k in range(SETS)])


@pytest.mark.parametrize("transposed", [False, True])
def test_a_mix_reads_a_drawn_bias_repeated_along_any_summed_axis(transposed):
    """s = sum_ij w_ij v_ij, w = W_a + a and v = W_b + c with drawn biases a, c along the last axis (or both transposed,
    the biases then along the first): n sum_j a_j c_j makes E[s^2] ~ n^3 sigma^4 either way. The engine reads it
    coherent (stated, an upper bound n^1/2 above it), whichever summed axis the biases repeat along; executed at the
    derived init, the RMS slope is not above the derived exponent and is above the CLT reading's."""
    g = Graph()
    one, n = g.dim("one", base_size=1), g.dim("n", width=1)
    x = g.input("x", one, encoding="dense")
    sides = []
    for weight, bias in (("Wa", "a"), ("Wb", "c")):
        biased = g.bias(g.linear(x, (n, n), weight), bias, dims=(n,), zero_init=False)
        sides.append(g.reshape(biased, (n, n), f"{weight}T", order=(0, 1, 3, 2)) if transposed else biased)
    g.loss(g.mix(*sides, (n, n), "s"))
    (record,) = [c for c in init_provenance(g).contractions if c.op == "s"]
    assert record.coherent and "a, c at several coordinates" in record.reason, record
    d = derive_for(g, SGD)
    engine = float(d.forward["s"].get("width"))
    clt = float(derive_for(g, SGD, Assumptions(init_coherent=())).forward["s"].get("width"))
    measured = _executed_rms_slope(g, d, "s")
    assert measured.value - measured.band <= engine, (measured, engine)
    assert measured.value > clt and measured.rejects(clt, at=engine), (measured, clt)


def test_a_contraction_reads_copies_along_its_contracted_axis_not_a_free_one_of_the_same_dim():
    """q_ij = (W_q x)_i copied along j, k likewise, contracted over j (the free axis holds the same dim n): every term
    of score_i = sum_j q_ij k_ij is q_i k_i, an LLN sum (n q_i k_i), read coherent from the contracted axis's copies;
    executed at the derived init, the RMS slope sits at the derived exponent, away from the CLT reading's."""
    g = Graph()
    one, n = g.dim("one", base_size=1), g.dim("n", width=1)
    x = g.input("x", one, encoding="dense")
    q, k = (g.expand(g.linear(x, n, f"W_{m}"), (n, n), m, new=(1,)) for m in "qk")
    g.loss(g.contract(q, k, over=(n,), name="scores"), CROSS_ENTROPY)
    (record,) = [c for c in init_provenance(g).contractions if c.op == "scores"]
    assert record.coherent and record.reason == "odd only under sources terms differing along n share (W_k, W_q)", \
        record
    d = derive_for(g, SGD)
    engine = float(d.forward["scores"].get("width"))
    clt = float(derive_for(g, SGD, _without(g, "scores")).forward["scores"].get("width"))
    measured = _executed_rms_slope(g, d, "scores")
    assert measured.conforms(engine), (measured, engine)
    assert measured.rejects(clt, at=engine), (measured, clt)


@pytest.mark.parametrize("transposed, biased, zero", [
    ((True, True), (True, True), False),        # both biases repeated along the contracted axis: coherent
    ((False, False), (True, True), False),      # along the free axis
    ((True, False), (True, True), False),       # one operand's only
    ((True, True), (True, False), False),       # one operand biased
    ((True, True), (True, True), True),         # zero biases
], ids=["TT", "FF", "TF", "T-only", "zero"])
def test_a_contraction_reads_drawn_biases_both_repeated_along_its_sum_as_coherent(transposed, biased, zero):
    """s_i = sum_j a_ij b_ij, a = W_a + alpha and b = W_b + beta (drawn), each transposed or not. With both biases
    repeated along the contracted j (TT), s_i holds n alpha_i beta_i: E[s^2] = sigma^4 (n^2 + 3 n), read coherent
    (`provenance.correlated`); executed, the slope is not above the derived exponent and rejects the CLT reading
    (finite n sits (1 + 3/n)^1/2 below it). Otherwise a's or b's terms along j are uncorrelated with mean zero:
    E[s^2] = 4 n sigma^4 (n sigma^4 unbiased), a CLT sum, executed at the derived exponent."""
    g = Graph()
    one, n = g.dim("one", base_size=1), g.dim("n", width=1)
    x = g.input("x", one, encoding="dense")
    sides = []
    for weight, bias, t, b in zip(("Wa", "Wb"), ("alpha", "beta"), transposed, biased):
        side = g.linear(x, (n, n), weight)
        side = g.bias(side, bias, dims=(n,), zero_init=zero) if b else side
        sides.append(g.reshape(side, (n, n), f"{weight}T", order=(0, 1, 3, 2)) if t else side)
    g.loss(g.contract(*sides, over=(n,), name="s"), CROSS_ENTROPY)
    coherent = all(transposed) and all(biased) and not zero
    (record,) = [c for c in init_provenance(g).contractions if c.op == "s"]
    assert bool(record.coherent) == coherent, record
    d = derive_for(g, SGD)
    engine = float(d.forward["s"].get("width"))
    clt = float(derive_for(g, SGD, Assumptions(init_coherent=())).forward["s"].get("width"))
    measured = _executed_rms_slope(g, d, "s")
    if coherent:
        assert record.reason == "odd only under sources terms differing along n share (alpha, beta)", record
        assert measured.value - measured.band <= engine, (measured, engine)
        assert measured.value > clt and measured.rejects(clt, at=engine), (measured, clt)
    else:
        assert engine == clt and measured.conforms(engine), (measured, engine)


def test_a_feature_reduction_finds_a_unique_dim_in_a_layout_out_of_dims_order():
    """A transpose leaves r's layout (k, n) against its dims (n, k): the reduced physical axis holds k, unique in the
    dims, so it is the k feature axis; the sum over the fixed k keeps r's scale."""
    from tensor_engine.primitives import of
    from tensor_engine.primitives.base import attr_axes

    g = Graph()
    one, n, k = g.dim("one", base_size=1), g.dim("n", width=1), g.dim("k", base_size=3)
    r = g.reshape(g.linear(g.input("x", one, encoding="dense"), (n, k), "W"), (n, k), "T", order=(0, 1, 3, 2))
    assert [a for a in r.physical_layout if a in (n, k)] == [k, n]
    s = g.feature_reduce(r, (k,), (n,), "s", "sum", (2,), False)
    g.loss(s, CROSS_ENTROPY)
    (op,) = [op for op in g.ops if op.output is s]
    assert attr_axes(of(op), op, 0, "over") == (1,)
    d = derive_for(g, SGD)
    assert d.forward["s"] == d.forward["T"]


def test_reshape_lineage_follows_the_executed_feature_links_when_positions_move():
    """An order moving the position axis between two recorded layouts keeps each feature entry (own, b repeated along
    the first axis only); without a recorded layout, two equal dims cannot be told apart (`axis_links`): spread."""
    g = Graph()
    one, n = g.dim("one", base_size=1), g.dim("n", width=1)
    h = g.linear(g.input("x", one), (n, n), "W")
    y = g.bias(h, "b", dims=(n,), zero_init=False)
    moved = g.reshape(y, (n, n), "moved", order=(0, 2, 1, 3))
    assert y.physical_layout is not None and moved.physical_layout is not None
    read = init_provenance(g)
    assert all(p.own for pieces in read.lineage[moved.name].values() for p in pieces)
    assert lineage.repeated_along(read.lineage[moved.name], 0, None) == ["b"]
    assert lineage.repeated_along(read.lineage[moved.name], 1, None) == []
    y.layout = None
    read = init_provenance(g)
    assert all(not p.own for pieces in read.lineage[moved.name].values() for p in pieces)


@pytest.mark.parametrize("per_head", [True, False])
def test_score_bias_table_repeats_only_when_heads_share_a_column(per_head):
    from types import SimpleNamespace
    from tensor_engine.primitives import of

    g = Graph()
    heads, rows = g.dim("heads", base_size=8, width=1), g.dim("rows", base_size=2)
    scores = g.linear(g.input("unit", g.dim("one", base_size=1)), heads, "scores")
    scores.layout = None  # pairwise scores, rather than a canonical activation
    biased = g.score_bias(scores, "table", rows, ((0, 1), (1, 0)),
                          dims=(heads,) if per_head else (), zero_init=False)
    biased.layout = ("batch", 2, 2, heads)
    total = g.feature_reduce(biased, heads, (), "total", "sum", (3,), False)
    read = init_provenance(g)
    (piece,) = read.lineage[biased.name]["table"]
    assert piece.frame == lineage.Frame((heads,) if per_head else (), lineage.WHOLE, (rows,))
    assert lineage.repeated_along(read.lineage[biased.name], 0, heads.extent) == ([] if per_head else ["table"])
    (record,) = [c for c in read.contractions if c.op == "total"]
    assert bool(record.coherent) is (not per_head)

    generator = torch.Generator().manual_seed(47)
    table = torch.randn((2, 8) if per_head else (2,), generator=generator, dtype=torch.float64)
    ctx = SimpleNamespace(factor=lambda op: 1.0, ratios={"width": 1},
                          numel=lambda dims: math.prod(dim.base_size for dim in dims))
    weight = torch.randn(8, 1, generator=generator, dtype=torch.float64)
    projected = of(scores.producer).run(scores.producer, [torch.ones(1, 2, 2, 1, dtype=torch.float64)], weight, ctx)
    values = of(biased.producer).run(biased.producer, [projected], table, ctx)
    result = of(total.producer).run(total.producer, [values], None, ctx)
    row_sums = table.sum(-1) if per_head else 8 * table
    torch.testing.assert_close(result[0], weight.sum() + row_sums[torch.tensor([[0, 1], [1, 0]])])


def test_a_mix_of_score_biases_sharing_one_table_entry_across_heads_is_coherent():
    """s = sum_h (A_h + T_r)(B_h + U_r) over growing heads, T and U score-bias tables read alike by every head (no
    stored axis on heads): n T_r U_r makes E[s^2] = n^2 + 3 n at unit draws, read coherent (the tables' broadcast mixes
    the projections' own-values keys, `Bias.init_parity`). Executed (shipped ops at unit draws, pairwise scores have no
    `GraphModel` layout): the RMS slope, net of the draws' derived scales, is at the derived exponent, not the CLT
    one's."""
    from types import SimpleNamespace
    from tensor_engine.primitives import of
    from tests.slope_null import SETS, Mean, log_slope

    g = Graph()
    heads, rows = g.dim("heads", base_size=8, width=1), g.dim("rows", base_size=2)
    x = g.input("unit", g.dim("one", base_size=1))
    sides = []
    for weight, table in (("Wa", "Ta"), ("Wb", "Tb")):
        scores = g.linear(x, heads, weight)
        scores.layout = None    # pairwise scores, not an activation: `Graph.score_bias` refuses a physical layout
        sides.append(g.score_bias(scores, table, rows, ((0, 1), (1, 0)), dims=(), zero_init=False))
    s = g.mix(*sides, heads, "s")
    g.loss(s)
    (record,) = [c for c in init_provenance(g).contractions if c.op == "s"]
    assert record.coherent and record.reason == "terms read Ta, Tb at several coordinates", record
    d = derive_for(g, SGD)
    drawn = sum(float(d.params[name].sigma.get("width")) for name in ("Wa", "Wb"))
    engine = float(d.forward["s"].get("width")) - drawn
    clt = float(derive_for(g, SGD, Assumptions(init_coherent=())).forward["s"].get("width")) - drawn
    widths, draws, unit = (16, 32, 64, 128), 256, torch.ones(1, 2, 2, 1, dtype=torch.float64)

    def second_moment(width, generator):
        ctx = SimpleNamespace(factor=lambda op: 1.0, ratios={"width": width / 8},
                              numel=lambda dims: math.prod(width if dim == heads else dim.base_size for dim in dims))

        def execute(wa, ta, wb, tb):
            biased = [of(side.producer).run(side.producer, [of(side.producer.inputs[0].producer).run(
                side.producer.inputs[0].producer, [unit], w, ctx)], t, ctx) for side, w, t in zip(sides, (wa, wb),
                                                                                               (ta, tb))]
            return of(s.producer).run(s.producer, biased, None, ctx)

        w = [torch.randn(draws, width, 1, generator=generator, dtype=torch.float64) for _ in range(2)]
        t = [torch.randn(draws, 2, generator=generator, dtype=torch.float64) for _ in range(2)]
        return torch.vmap(execute)(w[0], t[0], w[1], t[1]).square().mean().item()

    measured = Mean.of([log_slope(widths, [second_moment(width, torch.Generator().manual_seed(8 * k + w))
                                           for w, width in enumerate(widths)]) / 2 for k in range(SETS)])
    assert measured.value - measured.band <= engine, (measured, engine)
    assert measured.value > clt and measured.rejects(clt, at=engine), (measured, clt)


@pytest.mark.parametrize("per_head", [True, False])
def test_a_reread_score_bias_table_is_a_gathered_frame(per_head):
    """A drawn table read by two score biases is a source of its own: each read lays its columns on the heads they are
    added along, its rows gathered (read at fixed, untracked rows), so it repeats along heads only when shared by them."""
    g = Graph()
    heads, rows = g.dim("heads", base_size=8, width=1), g.dim("rows", base_size=2)
    scores = g.linear(g.input("unit", g.dim("one", base_size=1)), heads, "scores")
    scores.layout = None
    dims = (heads,) if per_head else ()
    first = g.score_bias(scores, "first", rows, ((0, 1), (1, 0)), dims=dims, zero_init=False, param_name="table")
    second = g.score_bias(first, "second", rows, ((1, 0), (0, 1)), dims=dims, zero_init=False, param_name="table")
    read = init_provenance(g)
    (piece,) = read.lineage[first.name]["table"]
    assert piece.own and piece.frame == lineage.Frame(dims, lineage.WHOLE, (rows,))
    assert lineage.repeated_along(read.lineage[second.name], 0, heads.extent) == ([] if per_head else ["table"])


def test_a_drawn_bias_with_an_unlinked_stored_axis_after_a_linked_one_is_refused(monkeypatch):
    """`Bias.lineage` reads unlinked stored axes as gathered rows, so they must lead: a table whose rows are linked
    and whose heads are not is refused, not read with a hole in its axes. No shipped `axis_links` breaks this invariant
    (the links are patched in): it guards a future primitive."""
    from tensor_engine.primitives.base import same_axes
    from tensor_engine.primitives.score_bias import ScoreBias

    g = Graph()
    heads, rows = g.dim("heads", base_size=8, width=1), g.dim("rows", base_size=2)
    scores = g.linear(g.input("unit", g.dim("one", base_size=1)), heads, "scores")
    scores.layout = None    # pairwise scores, not an activation: `Graph.score_bias` refuses a physical layout
    g.score_bias(scores, "table", rows, ((0, 1), (1, 0)), dims=(heads,), zero_init=False)
    monkeypatch.setattr(ScoreBias, "axis_links",
                        lambda self, op: same_axes(op, [0]) + [[("param", "out_dims", 0), ("in", 0, 3)]])
    with pytest.raises(DerivationError, match="the unlinked ones must lead"):
        init_provenance(g)


def test_physical_index_of_positions_keeps_lineage():
    from types import SimpleNamespace
    from tensor_engine.primitives import of

    g = Graph()
    c = g.dim("c", base_size=4, width=1)
    x = g.input("x", c)
    selected = g._op("reshape", (x,), (c,), "selected", physical_index=(1, 1))
    read = init_provenance(g)
    assert read.lineage[selected.name] == read.lineage[x.name]
    values = torch.arange(12, dtype=torch.float64).reshape(1, 3, 4)
    result = of(selected.producer).run(selected.producer, [values], None, SimpleNamespace(size=lambda d: d.base_size))
    torch.testing.assert_close(result, values[:, 1])


def test_unrecorded_order_keeps_its_canonical_feature_permutation():
    from types import SimpleNamespace
    from tensor_engine.primitives import of

    g = Graph()
    a, b = g.dim("a", base_size=3, width=1), g.dim("b", base_size=2)
    x = g.input("x", (a, b))
    x.layout = None
    y = g.reshape(x, (b, a), "transposed", order=(0, 1, 3, 2))
    read = init_provenance(g)
    assert read.lineage[y.name] == lineage.copied(read.lineage[x.name], (1, 0))
    assert all(p.own for p in read.lineage[y.name][x.name])
    values = torch.arange(6).reshape(1, 1, 3, 2)
    result = of(y.producer).run(y.producer, [values], None, SimpleNamespace(size=lambda d: d.base_size))
    torch.testing.assert_close(result, values.transpose(-1, -2))


@pytest.mark.parametrize("layout", ["recorded", "unrecorded", "merge"])
def test_physical_shape_own_map_requires_recorded_bijective_links(layout):
    from types import SimpleNamespace
    from tensor_engine.primitives import of

    g = Graph()
    a, b, merged = g.dim("a", base_size=4, width=1), g.dim("b", base_size=2), g.dim("merged", base_size=8, width=1)
    x = g.input("x", (a, b))
    x.layout = ("batch", 1, a, b)
    if layout == "unrecorded":
        x.layout = None
    dims = (merged,) if layout == "merge" else (a, b)
    position = 1 if layout == "merge" else "infer"
    y = g._op("reshape", (x,), dims, "view", physical_shape=("batch", position, *dims), source_batch_axis=0)
    read = init_provenance(g)
    pieces = read.lineage[y.name][x.name]
    assert pieces
    assert all(p.own is (layout == "recorded") for p in pieces)
    if layout == "recorded":
        assert read.lineage[y.name] == read.lineage[x.name]

    ctx = SimpleNamespace(size=lambda dim: dim.base_size, ratios={})
    values = torch.arange(8, dtype=torch.float64).reshape(1, 1, 4, 2)
    result = of(y.producer).run(y.producer, [values], None, ctx)
    torch.testing.assert_close(result, values.reshape(1, 1, *[dim.base_size for dim in dims]))


def test_unrecorded_conv_physical_shape_spreads_channel_lineage():
    """NCHW regrouped as (batch, infer, C) reads channel floor((position*C+c)/HW), repeating it along c."""
    from types import SimpleNamespace
    from tensor_engine.primitives import of

    g = Graph()
    one, c, kernel = g.dim("one", base_size=1), g.dim("c", base_size=8, width=1), g.dim("kernel", base_size=1)
    x = g.input("x", one)
    x.layout = None
    conv = g.conv(x, c, kernel, "W")
    conv.producer.attrs["spatial"] = {"kernel_size": (1, 1)}
    assert conv.physical_layout is None
    viewed = g._op("reshape", (conv,), (c,), "view", physical_shape=("batch", "infer", c), source_batch_axis=0)
    total = g.feature_reduce(viewed, c, (), "total", "sum", (2,), False)
    read = init_provenance(g)
    assert all(not p.own for p in read.lineage[viewed.name]["W"])
    assert "W" in lineage.repeated_along(read.lineage[viewed.name], 0, c.extent)
    assert next(r for r in read.contractions if r.op == "total").coherent

    ctx = SimpleNamespace(size=lambda dim: dim.base_size, factor=lambda op: 1.0, ratios={"width": 1},
                          numel=lambda dims: math.prod(dim.base_size for dim in dims))
    weight = torch.arange(8, dtype=torch.float64).reshape(8, 1, 1)
    channels = of(conv.producer).run(conv.producer, [torch.ones(1, 1, 2, 3, dtype=torch.float64)], weight, ctx)
    result = of(viewed.producer).run(viewed.producer, [channels], None, ctx)
    indices = torch.arange(48).reshape(1, 6, 8) // 6
    torch.testing.assert_close(result, weight.flatten()[indices])
    assert indices[0, 0, 0] == indices[0, 0, 1]  # different reduced coordinates read the same random channel
    reduced = of(total.producer).run(total.producer, [result], None, ctx)
    torch.testing.assert_close(reduced, weight.flatten()[indices].sum(-1))


def test_expand_repeating_an_existing_axis_reads_it_as_a_repeat():
    from types import SimpleNamespace
    from tensor_engine.primitives import of

    g = Graph()
    small, large = g.dim("small", base_size=2), g.dim("large", base_size=6, width=1)
    x = g.input("x", small)
    y = g.expand(x, (large,), "repeat", new=())
    read = init_provenance(g)
    assert all(p.own and p.repeats == {0} for p in read.lineage[y.name][x.name])
    assert lineage.repeated_along(read.lineage[y.name], 0, large.extent) == [x.name]
    values = torch.tensor([[[2.0, 5.0]]])
    result = of(y.producer).run(y.producer, [values], None, SimpleNamespace(size=lambda dim: dim.base_size))
    torch.testing.assert_close(result, torch.tensor([[[2.0, 2.0, 2.0, 5.0, 5.0, 5.0]]]))


@pytest.mark.parametrize("self_contract", [False, True])
def test_contract_does_not_attain_from_an_unmapped_reshape(self_contract):
    from types import SimpleNamespace
    from tensor_engine.claims import attainment
    from tensor_engine.exponents import Affine
    from tensor_engine.onset import zero_at_init
    from tensor_engine.primitives import of

    g = Graph()
    n = g.dim("n", base_size=2, width=1)
    x = g.linear(g.input("unit", g.dim("one", base_size=1)), (n, n), "W")
    x.layout = None  # repeated dims have no exact canonical feature map
    moved = g.reshape(x, (n, n), "moved", order=(0, 1, 3, 2))
    scores = g.contract(moved, moved if self_contract else x, (n, n), "scores")
    g.loss(scores)
    read = init_provenance(g)
    assert all(not p.own for p in read.lineage[moved.name]["W"])
    assert next(c for c in read.contractions if c.op == "scores").coherent
    init = attainment.InitStructure(g, *zero_at_init(g), Assumptions())
    key = ("contract", "forward", "contract_self_diagonal", 0, "factor+x0+x1")
    how, reason = attainment.gated(key, attainment.attains_table()[key], lambda: init.met(scores.producer))
    assert how == ("lower" if self_contract else "upper_only")
    assert reason == ("contract_self_diagonal" if self_contract else
                      "contract_self_diagonal needs self-contraction, not derived from the graph for this op")
    found = attainment.Symbolic().run(scores.producer, "forward", None, Assumptions(init_coherent=((scores, ("n", "n")),)),
                                      None, (True, True))
    values = {"x0": ONE, "x1": ONE, "factor": ONE}
    assert attainment.forward_attained(scores.producer, Affine(n.size * 2), values, found,
                                       attainment.attains_table(), init) is self_contract

    ctx = SimpleNamespace(size=lambda dim: dim.base_size, factor=lambda op: 1.0)
    values = torch.tensor([[[[1.0, 1.0], [-1.0, -1.0]]]])
    transposed = of(moved.producer).run(moved.producer, [values], None, ctx)
    result = of(scores.producer).run(scores.producer, [transposed, transposed if self_contract else values], None, ctx)
    torch.testing.assert_close(result, torch.full((1, 1, 1), 4.0 if self_contract else 0.0))


@pytest.mark.parametrize(("extent", "recorded"), [(None, True), (2, True), (1, False)])
def test_a_read_of_copies_records_their_correlation_unless_the_axis_has_one_entry(extent, recorded):
    """Copies of a nonzero mean read by a weighted sum over a fixed dim correlate along it, unless the dim has exactly
    one entry (`lineage.repeated_along`): an unknown or larger extent still records."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n", base_size=extent)
    v = g.act(g.linear(g.input("tokens", vocab), d, "embed"), "sigmoid", name="v")    # a nonzero mean
    x = g.expand(v, (n, d), "copies", new=(0,))
    gate = g.act(g.linear(g.norm(x, "xh", gain=False), (n,), "W_pre"), "sigmoid", name="A")
    g.loss(g.linear(g.mix(gate, x, n, "read"), vocab, "head"))
    assert any(c.op == "read" for c in provenance.correlated_operands(g)[0]) == recorded


def test_a_scope_is_reused_only_at_its_own_zero_set():
    """`provenance.scoped` keeps an open memo at the same zero set and opens its own at another (a nested derive's
    readers never see the enclosing one's); `solve._scoped` (an evaluation) keeps any open one."""
    from tensor_engine import provenance, solve
    with provenance.memoized({"W": "zero"}):
        outer = provenance.memoized_state()
        with provenance.scoped({"W": "zero"}):
            assert provenance.memoized_state() is outer
        with provenance.scoped({}):
            assert provenance.memoized_state()["init"] == {}
        with solve._scoped({}):
            assert provenance.memoized_state() is outer
    with solve._scoped({"V": "zero"}):
        assert provenance.memoized_state()["init"] == {"V": "zero"}


@pytest.mark.parametrize("zero", [True, False])
def test_a_broadcast_mean_is_an_exact_zero_only_where_a_normaliser_its_eps_sets_keeps_no_invariance(zero):
    """A scalar gain before an rms norm: scale invariance makes its gradient zero, but not where the norm's input is
    zero at init (a zero-init W0), so its eps sets it and the trained W0 grows it out of eps
    (`onset.eps_dominated`): the broadcast mean is an exact zero exactly where the gain is `onset.gradient_free`."""
    from tensor_engine.onset import gradient_free
    graph = Graph()
    d, f, k = graph.dim("d", width=1), graph.dim("f", width=1), graph.dim("classes", base_size=8)
    x = graph.linear(graph.input("tok", (graph.dim("tokens", base_size=16),), "one_hot"), (d, f), "W0",
                     zero_init=zero)
    y = graph.gain(x, "g", ())
    z = graph.norm(y, "n", gain=False, over=(f,), kind="rms")
    for t in (x, y, z):
        t.layout = ("batch", ONE, d, f)
    graph.loss(graph.linear(z, (k,), "W_out", over=(d, f)), CROSS_ENTROPY)
    mean = dict(broadcast_parameter_means(graph))["g"]
    assert (mean.exponent is None) == ("g" in gradient_free(graph)) == (not zero)


def _sums_of_one_product():
    """Sums over a growing dim d of terms odd under W_a and W_b (each a CLT sum): a contraction, a fixed-side linear
    (W_out's columns times b), a delta rule's scores, and a feature sum of the same contraction's terms; ``same`` is the
    contraction times that feature sum (one CLT sum squared), ``apart`` the contraction times an independent one."""
    g = Graph()
    d, out = g.dim("d", width=1), g.dim("out", base_size=4)
    x = g.input("x", g.dim("in", base_size=16), encoding="dense")
    a, b, c = (g.linear(x, d, f"W_{n}") for n in "abc")
    summed = g.contract(a, b, over=d, name="summed")
    terms = g.feature_reduce(g.mul(a, b, "ab"), over=d, out=(), name="terms", operation="sum", axes=(-1,),
                             keepdim=False)
    g.mul(summed, terms, "same")
    g.mul(summed, g.feature_reduce(g.mul(a, c, "ac"), over=d, out=(), name="other", operation="sum", axes=(-1,),
                                   keepdim=False), "apart")
    g.linear(b, out, "W_out")
    g.delta_rule(a, b, g.linear(x, d, "W_v"), None, None, "scan")
    return g


@pytest.mark.parametrize("name, sources", [("summed", ("W_a", "W_b")), ("W_out", ("W_b",)),
                                           ("scan", ("W_a", "W_b", "W_v"))])
def test_a_sum_read_clt_keeps_its_terms_parity(name, sources):
    """A source's sign flip maps each sum to plus or minus itself exactly, at any size: a sum over a growing dim, CLT
    or coherent, is odd where its terms are (the CLT limit is a Gaussian fluctuation of that parity, not a constant);
    no one coordinate's own values flip it (mixed); a readout's own weight is read mixed (`Linear.init_parity`)."""
    g = _sums_of_one_product()
    out = init_provenance(g)
    producer = g.tensors[name].producer
    parity = out.parity[producer.output.name]
    assert any(c.op == producer.output.name and c.clt for c in out.contractions)
    assert sorted(parity.odd_keys()) == sorted(sources)
    assert all(parity[s + OWN] == 0 for s in sources)
    assert name != "W_out" or parity["W_out"] == 0


def test_a_clt_sum_times_a_sum_of_its_own_terms_is_not_read_zero_mean():
    """The contraction times a feature sum of its own terms has mean E[(a . b)^2] > 0 (an even product); times a sum of
    terms odd under W_c it is zero mean. Read even, the CLT sum made the first odd under W_a and W_b: a false zero."""
    out = init_provenance(_sums_of_one_product())
    assert not provenance.zero_mean("same", out)
    assert provenance.zero_mean("apart", out)


def _tanh_feature_sum() -> Graph:
    """s = sum_n tanh(W x)_n, x a dense input of fixed size."""
    g = Graph()
    n = g.dim("n", width=1)
    h = g.act(g.linear(g.input("x", g.dim("one", base_size=1), encoding="dense"), n, "W"), "tanh", name="h")
    g.loss(g.feature_reduce(h, (n,), (), "s", "sum", (2,), False))
    return g


def undecided_reductions():
    """Feature reductions recording no init-coherence decision (an op the sweep decides nothing for), while held."""
    from unittest import mock
    from tensor_engine.primitives.feature_reduce import FeatureReduce
    return mock.patch.object(FeatureReduce, "init_parity", lambda self, op, xs, sweep: xs[0])


def test_an_undecided_sum_is_read_coherent_and_stated():
    """A sum no init-coherence decision covers is read coherent (the larger reading), stated as `UNDECIDED_SUMS`; with
    its decision recorded (CLT: odd under W's rows) it is neither."""
    decided = derive_for(_tanh_feature_sum(), ADAM)
    with undecided_reductions():
        g = _tanh_feature_sum()
        undecided = derive_for(g, ADAM)
        assert provenance.undecided_sums(g) == {"s": ("n",)}
    assert [(s.at, s.reasons) for s in undecided.stated if s.name == provenance.UNDECIDED_SUMS.name] == [
        (("s",), ("s: along n",))]
    assert not any(s.name == provenance.UNDECIDED_SUMS.name for s in decided.stated)
    assert (decided.scales["W"].sigma, undecided.scales["W"].sigma) == (Mono.of(width="-1/2"), Mono.of(width=-1))


def test_a_depth_read_records_its_logits_sum_clt():
    """A depth read's query is its own parameter (`Graph._param` refuses a reused name), which no key reads: its logits'
    feature sum is recorded CLT, a random query's and a zero one's (exactly zero logits), and nothing is undecided."""
    from tests.rulecheck_differential_shared import random_query_depth_read_graph
    from tests.derivation_grid import GRAPHS
    for g in (random_query_depth_read_graph(), GRAPHS["attnres"]()):
        reads = [c for c in init_coherence(g) if c.kind == "depth_read"]
        assert reads and all(not c.coherent and c.over for c in reads)
        assert provenance.undecided_sums(g) == {}
        assert provenance.premised_sums(g) == {}
    d = derive_for(random_query_depth_read_graph(), ADAM)
    assert not any(t.name == "read" for t, _ in d.assumptions.init_coherent)


def _pretrained_head() -> Graph:
    """tanh(W_in x) read by a pretrained fixed-side head W_out (growing input, fixed output)."""
    g = Graph()
    h = g.act(g.linear(g.input("x", g.dim("one", base_size=1), encoding="dense"), g.dim("n", width=1), "W_in"),
              "tanh", name="h")
    g.loss(g.linear(h, g.dim("c"), "W_out"), CROSS_ENTROPY)
    g.freeze("W_out", pretrained=True)
    return g


def _pretrained_query() -> Graph:
    from tests.rulecheck_differential_shared import random_query_depth_read_graph
    g = random_query_depth_read_graph()
    g.freeze("read", pretrained=True)
    return g


@pytest.mark.parametrize(("build", "op", "dim"), [(_pretrained_head, "W_out", "n"),
                                                  (_pretrained_query, "read", "hidden")])
def test_a_pretrained_operand_states_its_clt_reading(build, op, dim):
    """A sum a record reads CLT with a pretrained parameter among its operands (a fixed-side linear, a depth read's
    query) rests on `PRETRAINED_SOURCES`, stated wherever ``init_coherent`` leaves it CLT (end to end for the head:
    the pretrained depth read refuses elsewhere, an unattained spread bound)."""
    g = build()
    assert provenance.premised_sums(g) == {op: ((dim,), (provenance.PRETRAINED_SOURCES,))}
    resolved = solve.resolve_assumptions(g, Assumptions())
    assert solve._clt_premises(g, resolved) == (provenance.PRETRAINED_SOURCES,)
    if build is _pretrained_head:
        assert provenance.PRETRAINED_SOURCES in derive_for(g, ADAM).stated


def _supplied(g: Graph, name: str, dims: tuple[str, ...]) -> Assumptions:
    """The derived assumptions with ``name``'s ``init_coherent`` entry supplied as ``dims``."""
    a = solve.resolve_assumptions(g, Assumptions())
    entries = [(t, ds) for t, ds in a.init_coherent if t.name != name] + [(g.tensors[name], dims)]
    return replace(a, init_coherent=tuple(entries))


def _half_decided() -> Graph:
    """s = sum_{n, m} tanh(W x)_{nm}."""
    g = Graph()
    n, m = g.dim("n", width=1), g.dim("m", width=1)
    h = g.act(g.linear(g.input("x", g.dim("one", base_size=1), encoding="dense"), (n, m), "W"), "tanh", name="h")
    g.loss(g.feature_reduce(h, (n, m), (), "s", "sum", (2, 3), False))
    return g


def test_a_supplied_entry_withholds_the_default_statements():
    """A supplied ``init_coherent`` entry other than the derived one is the user's reading: neither `UNDECIDED_SUMS`
    (a sum whose m is recorded CLT and n is undecided, supplied coherent along both) nor a CLT route's premise (a data
    flip read coherent) is stated for it."""
    from unittest import mock
    from tensor_engine.primitives.feature_reduce import FeatureReduce

    def only_m(self, op, xs, sweep):
        (m,) = [d for d in op.inputs[0].dims if d.name == "m"]
        sweep.out.contractions.append(provenance.Contraction(op.output.name, self.kind, (m,), (), (), "m only"))
        return xs[0]
    with mock.patch.object(FeatureReduce, "init_parity", only_m):
        g = _half_decided()
        assert provenance.undecided_sums(g) == {"s": ("n",)}
        derived = solve.resolve_assumptions(g, Assumptions())
        assert [s.name for s in solve._undecided_reads(g, derived)] == [provenance.UNDECIDED_SUMS.name]
        assert solve._undecided_reads(g, _supplied(g, "s", ("n", "m"))) == ()
    g = _data_feature_mean("tanh")
    assert solve._clt_premises(g, solve.resolve_assumptions(g, Assumptions())) == (provenance.INDEPENDENT_DATA,)
    assert solve._clt_premises(g, _supplied(g, "s", ("n",))) == ()


def _rescaled_mlp() -> Graph:
    """`mlp` with W_h1's init law "rescaled": deterministic or not zero-mean (`init_law.base_law`)."""
    g = mlp()
    g.params["W_h1"].init_law = "rescaled"
    return g


def test_a_matrix_side_is_decided_only_by_its_law():
    """A Gaussian matrix's side (i.i.d. zero-mean, random init) and a zero weight's are decided; a pretrained matrix's
    (and the pretrained head's) is read CLT under `PRETRAINED_SOURCES`, stated; a matrix of a rescaled (not zero-mean)
    law is undecided, read coherent and stated."""
    from tests.models_pretrained import pretrained_mlp
    assert provenance.undecided_sums(mlp()) == {} == provenance.premised_sums(mlp())
    assert provenance.undecided_sums(mlp_zero_readout()) == {}
    pretrained = pretrained_mlp()
    assert provenance.undecided_sums(pretrained) == {}
    assert provenance.premised_sums(pretrained) == {name: (("hidden",), (provenance.PRETRAINED_SOURCES,))
                                                     for name in ("W_out", "W_h1")}
    assert provenance.PRETRAINED_SOURCES in derive_for(pretrained, ADAM).stated
    rescaled = _rescaled_mlp()
    assert provenance.undecided_sums(rescaled) == {"W_h1": ("hidden",)}
    d = derive_for(rescaled, ADAM)
    assert dict((t.name, dims) for t, dims in d.assumptions.init_coherent)["W_h1"] == ("hidden",)
    assert any(s.name == provenance.UNDECIDED_SUMS.name for s in d.stated)


def _data_feature_mean(act: str) -> Graph:
    """The mean over growing n of act(x), x dense data; a head reads it."""
    g = Graph()
    n, k = g.dim("n", width=1), g.dim("k")
    h = g.act(g.input("x", (k, n), encoding="dense"), act, name="h")
    g.loss(g.linear(g.feature_reduce(h, (n,), (k,), "s", "mean", (3,), False), g.dim("c"), "W"), CROSS_ENTROPY)
    return g


def _data_position_mean(act: str) -> Graph:
    from tests.test_position_means import _graph
    return _graph("position_reduce", act, "dense", "data")[0]


def _gated_mix(act: str) -> Graph:
    """sum_n gate_n values_nk / n, gate and values act of distinct random maps of a fixed input."""
    g = Graph()
    one, n, k = g.dim("one", base_size=1), g.dim("n", width=1), g.dim("k")
    x = g.input("x", one, encoding="dense")
    gate = g.scale(g.act(g.linear(x, n, "Wa"), act, name="gate"), Mono.of(width=-1), "mean gate")
    values = g.act(g.linear(x, (n, k), "Wb"), act, name="values")
    g.loss(g.linear(g.mix(gate, values, n, "s"), g.dim("out"), "head"), CROSS_ENTROPY)
    return g


def _scores(shared: bool) -> Graph:
    """Per head, q . k over growing hd, k a projection of its own or q itself."""
    g = Graph()
    d, hd, h = g.dim("d", width=1), g.dim("hd", width=1), g.dim("h")
    x = g.linear(g.input("tokens", g.dim("vocab")), d, "embed")
    q = g.linear(x, (h, hd), "W_q")
    k = q if shared else g.linear(x, (h, hd), "W_k")
    g.loss(g.linear(g.act(g.contract(q, k, over=hd, name="s"), "tanh"), g.dim("out"), "head"), CROSS_ENTROPY)
    return g


def _premise(name):
    from tensor_engine.assumptions import CONTRACT_FORWARD_MOMENTS
    from tensor_engine.primitives.mix import ORTHOGONAL_TERMS
    return {"data": provenance.INDEPENDENT_DATA, "mix": ORTHOGONAL_TERMS, "contract": CONTRACT_FORWARD_MOMENTS}[name]


@pytest.mark.parametrize(("build", "op", "premise", "cases"), [
    (_data_feature_mean, "s", "data", ("tanh", "relu")), (_data_position_mean, "out", "data", ("tanh", "relu")),
    (_gated_mix, "s", "mix", ("tanh", "sigmoid")), (_scores, "s", "contract", (False, True))])
def test_a_clt_reading_states_the_premise_of_its_route(build, op, premise, cases):
    """The premise a CLT verdict rests on (a data flip: `INDEPENDENT_DATA`; a weighted sum's or a contraction's
    orthogonal terms) is in `Derivation.stated` exactly where the sweep reads the sum CLT; each first case is CLT,
    each second coherent."""
    read = []
    for case in cases:
        g = build(case)
        (record,) = [c for c in init_coherence(g) if c.op == op]
        stated = derive_for(g, ADAM).stated
        assert bool(record.clt) == (_premise(premise) in stated), (case, record)
        read.append(bool(record.clt))
    assert read == [True, False]


@pytest.mark.parametrize("factor, cancels", [(-1.0, True), (-0.5, False)], ids=["exact", "partial"])
def test_a_sum_its_graph_makes_identically_zero_refutes_noncancellation(factor, cancels):
    """norm(h - h) is zero at every step: "correlated operands do not cancel" is decided failed there and the
    coefficients reading it refused, never stated; a partial cancellation keeps it stated."""
    from tensor_engine.assumptions import Decision, NotDerived
    from tests.plants.premise_violations import cancelled
    d = derive_for(cancelled(factor=factor), ADAM)
    name = provenance.NONCANCELLING.name
    failed = [o for o in d.decided if o.name == name and o.outcome is Decision.FAILED]
    refused = {p for issue in d.issues if isinstance(issue, NotDerived) and name in str(issue) for p in issue.params}
    stated = {op for s in d.stated if s.name == name for op in s.at}
    assert (bool(failed), refused, stated) == ((True, {"W", "head", "wte"}, set()) if cancels else
                                               (False, set(), {"diff"}))


# ----- the dims an init_coherent entry may name, per primitive -------------------------------------------------------

def _bias_coherence(sliced: bool):
    g = Graph()
    d = g.dim("n", base_size=4)
    x = g.input("x", d, encoding="dense")
    if sliced:
        stored = g.dim("stored", base_size=8)
        y = g.bias(x, "b", param_dims=(stored,), param_slice=(Fraction(0), Fraction(1, 2)))
    else:
        y = g.bias(x, "b")
    return solve._check_coherent_tensors(g, Assumptions(init_coherent=((y, (y.producer.param.out_dims[0].name,)),)))


def _depth_coherence():
    g = Graph()
    hidden = g.dim("hidden", width=1, base_size=4)
    x = g.input("x", hidden, encoding="dense")
    y = g.depth_read(g.depth_stack(x, "stack"), "read", zero_init=False)
    g.loss(y)
    dims = provenance.coherent_at_init(g, every=True)[y.name]
    return solve._check_coherent_tensors(g, Assumptions(init_coherent=((y, dims),)))


def _conv_coherence(dim: str):
    g = Graph()
    n, taps = g.dim("n", base_size=4), g.dim("taps", base_size=2)
    y = g.shortconv(g.input("x", n, encoding="dense"), taps, "conv")
    return solve._check_coherent_tensors(g, Assumptions(init_coherent=((y, (dim,)),)))


def _reshape_coherence():
    g = Graph()
    a, b = g.dim("a", base_size=2), g.dim("b", base_size=3)
    x = g.input("x", (a, b), encoding="dense")
    y = g.reshape(x, (g.dim("flat", base_size=6),), "flat")
    return solve._check_coherent_tensors(g, Assumptions(init_coherent=((y, (a.name,)),)))


def _ambiguous_reduce_coherence(both: bool, names: tuple[str, ...], retain_repeated: bool = False):
    from tests.plants.refusals_6 import reordered_feature_reduce
    from tensor_engine.rules import summed_dims, summed_links

    g, y = reordered_feature_reduce(True, both, retain_repeated)
    op = y.producer
    v = torch.arange(36.).reshape(1, 1, 3, 4, 3)
    ctx = SimpleNamespace(numel=lambda dims: math.prod(d.base_size for d in dims),
                          factor=lambda op: 1., ratios={"width": 1})
    torch.testing.assert_close(of(op).run(op, [v], None, ctx), v.sum(dim=op.attrs["reduce_axes"]))
    assert summed_dims(op) == op.attrs["over"]
    if retain_repeated:
        assert summed_links(op) == ((("in", 0, 2),),)
        read = provenance.init_provenance(g).lineage[y.name]["x"]
        assert read and all(piece.diluted == g.dims["unique"].size.get("width") for piece in read)
    else:
        assert not summed_links(op)
    solve.resolve_assumptions(g, Assumptions())
    return solve._check_coherent_tensors(g, Assumptions(init_coherent=((y, names),)))


def _score_bias_coherence():
    g = Graph()
    n, rows = g.dim("n", base_size=2), g.dim("rows", base_size=1)
    x = g.input("x", n, encoding="dense")
    y = g.score_bias(g.contract(x, x, over=n, name="scores"), "b", rows, ((0,),))
    return solve._check_coherent_tensors(g, Assumptions(init_coherent=((y, (rows.name,)),)))


def _pool_coherence(dim: str):
    g = Graph(seq=Mono.of(seq=1))
    n, block = g.dim("n", base_size=4), g.dim("block", seq=1, base_size=2)
    x = g.input("x", n, encoding="dense")
    y = g.pool(x, x, block, "pooled")
    return solve._check_coherent_tensors(g, Assumptions(init_coherent=((y, (dim,)),)))


def _ambiguous_norm_coherence(dims: tuple[str, ...]):
    g = Graph()
    d, a, n = g.dim("repeated", base_size=3), g.dim("unique", base_size=2), g.dim("n", width=1, base_size=2)
    x = g.input("x", (d, d, a, n), encoding="dense")
    x.layout = ("batch", g.counts.seq, d, a, d, n)
    over = Reduction.of(g, (d, a), "norm", executed=((2, 3), 6))
    y = g.norm(x, "norm", gain=False, over=over, eps=0.)
    z = g.feature_softmax(y, n, "softmax")
    v = torch.arange(1., 37.).reshape(1, 1, 3, 2, 3, 2)
    logits = of(y.producer).run(y.producer, [v], None, None)
    got = of(z.producer).run(z.producer, [logits], None, None)
    torch.testing.assert_close(got, torch.softmax(v / v.square().mean((2, 3), keepdim=True).sqrt(), -1))
    return solve._check_coherent_tensors(g, Assumptions(init_coherent=((y, dims),)))


def _stream_init_coherence(mapped: bool):
    g = Graph()
    x = g.input("x", g.dim("d", base_size=2), encoding="dense")
    start = g.stream(x, "stream", Mono.of(depth=1))
    y = g.stream_map(start, start, "mapped") if mapped else start
    v = torch.ones(1, 1, 2)
    assert of(y.producer).run(y.producer, [v] * len(y.producer.inputs), None, None) is v
    return solve._check_coherent_tensors(g, Assumptions(init_coherent=((y, (SUMMED,)),)))


def _route_coherence(full: bool, names: tuple[str, ...]):
    g = moe_block(every_member=full)
    return solve._check_coherent_tensors(g, Assumptions(init_coherent=((g.tensors["routed"], names),)))


# per primitive: (a refused entry, an accepted one)
CASES = {
    "bias": (lambda: _bias_coherence(False), lambda: _conv_coherence("taps")),
    "sliced bias": (lambda: _bias_coherence(True), _depth_coherence),
    "reshape": (_reshape_coherence, _depth_coherence),
    "reduce, a dim named twice": (lambda: _ambiguous_reduce_coherence(False, ("repeated", "repeated")),
                                  lambda: _ambiguous_reduce_coherence(True, ("repeated", "repeated"))),
    "reduce, a retained dim": (lambda: _ambiguous_reduce_coherence(False, ("repeated",), retain_repeated=True),
                               lambda: _ambiguous_reduce_coherence(False, ("unique",), retain_repeated=True)),
    "score bias": (_score_bias_coherence, lambda: _pool_coherence(AVERAGED)),
    "pool": (lambda: _pool_coherence("block"), lambda: _pool_coherence(AVERAGED)),
    "norm": (lambda: _ambiguous_norm_coherence(("n",)), lambda: _ambiguous_norm_coherence(("repeated", "unique"))),
    "stream": (lambda: _stream_init_coherence(False), _depth_coherence),
    "stream map": (lambda: _stream_init_coherence(True), _depth_coherence),
    "route to k": (lambda: _route_coherence(False, ("experts",)), lambda: _route_coherence(False, (AVERAGED,))),
    "route to every member": (lambda: _route_coherence(True, ("experts", AVERAGED)),
                              lambda: _route_coherence(True, ("experts",))),
    "shortconv": (lambda: _conv_coherence("n"), lambda: _conv_coherence("taps")),
}


@pytest.mark.parametrize("case", CASES)
def test_an_init_coherent_entry_names_only_the_dims_its_primitive_sums_or_averages_over(case):
    """`solve._check_coherent_tensors` on each primitive's `rules.coherence_dims`, aliases and counts: a dim it
    neither sums nor averages over, or one named more often than it does, is refused; its own is accepted."""
    refused, accepted = CASES[case]
    with pytest.raises(DerivationError, match="name dims it does not sum or average over"):
        refused()
    assert accepted() is None
