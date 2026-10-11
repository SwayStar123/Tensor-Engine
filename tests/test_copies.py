"""Exchangeable copies (`tensor_engine.copies`): the deviation from the symmetric point, derived from the graph and the
primitives' own rules, never from the op that made the copies."""
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from tensor_engine import copies, derive_for, solve
from tensor_engine.calculus import ADAM, SGD
from tensor_engine.onset import first_block_null
from tensor_engine.parameterize import parameterize
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.torch_model import GraphModel, Shape

from .models import gated_residual, multi_stream

INIT = "init"


def _width(m):
    return None if m is None else m.get("width")


def _derive(graph, **kwargs):
    d = derive_for(graph, ADAM, **kwargs)
    return d, derive_for(graph, ADAM, replace(d.assumptions, gradient_scale=INIT), **kwargs)


# the representative block of the stream-based mHC and the second block of its unrolled generic build
PARAMS = {p: p + "1" for p in ("W_pre", "S_pre", "W_post", "S_post", "W_res", "S_res", "W_up", "W_down", "ln")}
PARAMS.update({p: p for p in ("W_head_pre", "S_head_pre", "head", "embed", "ln_f")})
TENSORS = {t: t + "1" for t in ("A", "C", "B", "read", "ln", "act", "W_down", "xh")}
TENSORS.update({t: t for t in ("xf", "head_pre", "collapse", "ln_f")})


def test_a_multi_stream_residual_from_generic_primitives_derives_as_hyper_residual():
    """The same mHC stack built from expand, per-stream gates, weighted sums (the read, the Sinkhorn mixing as a sum with
    target dims, the collapse) and an elementwise write gives every width exponent of hyper_residual's, at both gradient
    scales, and the same copy onset: nothing in the derivation reads the op kind that made or mixes the copies."""
    hyper, hyper_init = _derive(conformance_graph(), init_independent_of=("depth",))
    generic, generic_init = _derive(multi_stream())
    mismatches = []
    for a, b in PARAMS.items():
        for what, x, y in (("grad", hyper.params[a].grad, generic.params[b].grad),
                           ("init grad", hyper_init.params[a].grad, generic_init.params[b].grad),
                           ("sigma", hyper.params[a].sigma, generic.params[b].sigma),
                           ("mu", hyper.params[a].mu, generic.params[b].mu)):
            if _width(x) != _width(y):
                mismatches.append((a, what, x, y))
    for a, b in TENSORS.items():
        for what, x, y in (("forward", hyper.forward[a], generic.forward[b]), ("delta", hyper.delta[a], generic.delta[b]),
                           ("grad", hyper.grad[a], generic.grad[b]), ("init grad", hyper_init.grad[a], generic_init.grad[b])):
            if _width(x) != _width(y):
                mismatches.append((a, what, x, y))
    assert mismatches == []
    onset_h, onset_g = copies.onset(hyper.graph, hyper, ADAM), copies.onset(generic.graph, generic, ADAM)
    assert {p: onset_g.deficit[b] for p, b in PARAMS.items() if b in onset_g.deficit} == onset_h.deficit
    assert onset_g.deficit["S_res2"] == onset_h.deficit["S_res"]        # every later block alike
    # the first block reads the embedding's exact copies: its read and mixing gates have no gradient at all
    assert first_block_null(generic.graph) == {"W_pre0", "S_pre0", "W_res0", "S_res0"}
    zero = {f"parameter {name}'s gradient is identically zero at the copies' symmetric point (`copies`): its rule is the "
            "copies-broken reading" for name in ("W_pre0", "S_pre0", "W_res0", "S_res0")}
    assert zero <= set(generic.issues)


def test_the_first_blocks_null_gates_execute_with_zero_gradient():
    """The shipped path (derive_for -> parameterize -> GraphModel) of the generic build: the parameters whose loss
    gradient the engine finds identically zero at the copies' symmetric point (the first block's read and Sinkhorn gates)
    are the only ones with a zero gradient (up to the norm's eps), and still get a rule."""
    graph = multi_stream()
    d = derive_for(graph, ADAM)
    for seed in range(3):
        torch.manual_seed(seed)
        model = GraphModel(graph, d, parameterize(d, ADAM), Shape({"vocab": 32, "d": 16, "n": 4, "d_ff": 32},
                                                                  {"width": 1.0}, {}))
        logits = model(torch.randint(0, 32, (2, 8)))[0][0]
        F.cross_entropy(logits.reshape(-1, 32), torch.randint(0, 32, (16,))).backward()
        norms = {name.split(".")[1].rsplit("__", 1)[0]: p.grad.norm().item() for name, p in model.named_parameters()}
        assert {name for name, x in norms.items() if x < 1e-6} == first_block_null(graph)


def test_coefficient_gradients_are_first_or_second_order_in_the_deviation():
    """At init the streams of a later block deviate by the write gates' per-stream fluctuation, r^-1/2 relative: the read
    gates and the collapse (a weighted read into a normalisation) see it once, the Sinkhorn gate (a doubly-stochastic
    mixing of copies into copies) through the stream's and the gradient's deviation, twice; the write gates not at all.
    Against the same reading with the copies fully deviating (DISTINCT_STREAMS' old one)."""
    graph = conformance_graph()
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    a = replace(d.assumptions, gradient_scale=INIT)
    full = {(name, f.axis): d.scales[name].mu for f in copies.flows(graph) for name in f.per_copy}
    at, broken = (solve.evaluate(graph, d.scales, a, d.evaluated_factors, copy_updates=u) for u in (None, full))
    order = {name: _width(at.params[name].grad - broken.params[name].grad) * -2 for name in graph.params}
    assert {p: o for p, o in order.items() if o} == {"W_pre": 1, "S_pre": 1, "W_head_pre": 1, "S_head_pre": 1,
                                                     "W_res": 2, "S_res": 2}


def test_random_static_biases_break_the_symmetry():
    """The control: per-stream static biases drawn at random make the streams differ at full scale, so no gradient is
    reduced (the measured slopes of the symmetric replica go back to the generic -1/2)."""
    graph = conformance_graph(random_biases=True)
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    assert copies.onset(graph, d, ADAM).deficit == {}


def test_onset_of_the_copy_breaking():
    """Step k's gradient (at theta_{k-1}) below its fully deviating reading: undamped sign-like steps break the symmetry
    in two steps (the read gates' all-deviation gradient gives a fully deviating first update; the write gates' first
    sign update deviates as the square root of their gradient's r^-1/2), steps that shrink with their gradient never do
    at leading order (damped Adam, SGD)."""
    graph = conformance_graph()
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    undamped, damped = (copies.onset(graph, d, ADAM, damped=flag).deficit for flag in (False, True))
    widths = {name: [_width(x) for x in steps] for name, steps in undamped.items()}
    assert widths["S_pre"] == widths["S_head_pre"] == [-0.5, -0.25, 0]
    assert widths["S_res"] == [-1, -0.25, 0]
    assert {name: [_width(x) for x in steps] for name, steps in damped.items()}["S_res"] == [-1, -1]
    sgd = derive_for(graph, SGD, init_independent_of=("depth",))
    assert [_width(x) for x in copies.onset(graph, sgd, SGD).deficit["S_res"]][-1] == -1


@pytest.mark.parametrize("broadcast", [False, True])
def test_a_single_stream_gated_residual_needs_no_copy_term(broadcast, monkeypatch):
    """x + g(x) f(x): no copies, no copy flow. A gate broadcast over the features is an expand (copies along the
    features), but no op reads its deviation: the derivation is the one without the copy analysis."""
    graph = gated_residual(broadcast)
    assert bool(copies.flows(graph)) == broadcast
    with_copies, with_copies_init = _derive(graph)
    monkeypatch.setattr(copies, "flows", lambda g: ())
    without, without_init = _derive(graph)
    for a, b in ((with_copies, without), (with_copies_init, without_init)):
        assert {n: (r.sigma, r.mu, r.grad) for n, r in a.params.items()} == \
            {n: (r.sigma, r.mu, r.grad) for n, r in b.params.items()}
        assert (a.forward, a.delta, a.grad) == (b.forward, b.delta, b.grad)
