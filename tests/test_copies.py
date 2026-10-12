"""Exchangeable copies (`tensor_engine.copies`): the deviation from the symmetric point, derived from the graph and the
primitives' own rules, never from the op that made the copies."""
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from tensor_engine import copies, derive_for, solve
from tensor_engine.calculus import ADAM, SGD
from tensor_engine.exponents import Mono
from tensor_engine.onset import first_block_null
from tensor_engine.parameterize import parameterize
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.primitives.sinkhorn import NEGLIGIBLE_EPS, sinkhorn_project
from tensor_engine.torch_model import GraphModel, Shape

from .models import gated_residual, multi_stream

INIT = "init"


def _width(m):
    return None if m is None else m.get("width")


def _without_depth(m):
    return None if m is None else Mono.from_dict({axis: power for axis, power in m.powers if axis != "depth"})


def _derive(graph, **kwargs):
    d = derive_for(graph, ADAM, **kwargs)
    return d, derive_for(graph, ADAM, replace(d.assumptions, gradient_scale=INIT), **kwargs)


def _rename_symbols(graph):
    """Adversarially remove every tensor and parameter name while preserving graph structure."""
    tensors = {}
    for i, tensor in enumerate(graph.tensors.values()):
        old = tensor.name
        tensor.name = f"tensor_{i}"
        tensors[old] = tensor.name
    graph.tensors = {tensor.name: tensor for tensor in graph.tensors.values()}
    params = {}
    for i, param in enumerate(graph.params.values()):
        old = param.name
        param.name = f"parameter_{i}"
        params[old] = param.name
    graph.params = {param.name: param for param in graph.params.values()}
    graph.depth_tied = {params[name] for name in graph.depth_tied}
    return tensors, params


# the representative block of the stream-based mHC and the second block of its unrolled generic build
PARAMS = {p: p + "1" for p in ("W_pre", "S_pre", "W_post", "S_post", "W_res", "S_res", "W_up", "W_down", "ln")}
PARAMS.update({p: p for p in ("W_head_pre", "S_head_pre", "head", "embed", "ln_f")})
TENSORS = {t: t + "1" for t in ("A", "C", "B", "read", "ln", "act", "W_down", "xh")}
TENSORS.update({t: t for t in ("xf", "head_pre", "collapse", "ln_f")})


def test_a_multi_stream_residual_from_generic_primitives_derives_as_hyper_residual(monkeypatch):
    """The same mHC stack built from expand, per-stream gates, weighted sums (the read, the Sinkhorn mixing as a sum with
    target dims, the collapse) and an elementwise write gives every width exponent of hyper_residual's, at both gradient
    scales, and the same copy onset: nothing in the derivation reads the op kind that made or mixes the copies."""
    hyper, hyper_init = _derive(conformance_graph(), init_independent_of=("depth",))
    from tensor_engine.primitives.hyper_residual import HyperResidual
    monkeypatch.setattr(HyperResidual, "copy_backward",
                        lambda *args, **kwargs: pytest.fail("generic derivation consulted hyper_residual"))
    generic_graph = multi_stream()
    tensors, params = _rename_symbols(generic_graph)
    generic, generic_init = _derive(generic_graph, init_independent_of=("depth",))
    onset_g = copies.onset(generic.graph, generic, ADAM)
    monkeypatch.undo()
    mismatches = []
    for a, original in PARAMS.items():
        b = params[original]
        for what, x, y in (("grad", hyper.params[a].grad, generic.params[b].grad),
                           ("init grad", hyper_init.params[a].grad, generic_init.params[b].grad),
                           ("sigma", hyper.params[a].sigma, generic.params[b].sigma),
                           ("mu", hyper.params[a].mu, generic.params[b].mu)):
            if _without_depth(x) != _without_depth(y):
                mismatches.append((a, what, x, y))
    for a, original in TENSORS.items():
        b = tensors[original]
        for what, x, y in (("forward", hyper.forward[a], generic.forward[b]), ("delta", hyper.delta[a], generic.delta[b]),
                           ("grad", hyper.grad[a], generic.grad[b]), ("init grad", hyper_init.grad[a], generic_init.grad[b])):
            if _without_depth(x) != _without_depth(y):
                mismatches.append((a, what, x, y))
    assert mismatches == []
    onset_h = copies.onset(hyper.graph, hyper, ADAM)
    assert {p: onset_g.deficit[params[b]] for p, b in PARAMS.items() if params[b] in onset_g.deficit} == onset_h.deficit
    assert onset_g.deficit[params["S_res2"]] == onset_h.deficit["S_res"]        # every later block alike
    # the first block reads the embedding's exact copies: its read and mixing gates have no gradient at all
    first = {params[name] for name in ("W_pre0", "S_pre0", "W_res0", "S_res0")}
    assert first_block_null(generic.graph) == first
    zero = {f"parameter {name}'s gradient is identically zero at the copies' symmetric point (`copies`): its rule is the "
            "copies-broken reading" for name in first}
    assert zero <= set(generic.issues)


def test_the_first_blocks_copy_constant_residual_is_bounded_and_shrinks():
    """The shipped path (derive_for -> parameterize -> GraphModel) of the generic build: the parameters whose loss
    gradient the fixed-sum approximation removes have a small, nonzero executed residual which shrinks with eps and
    iteration count."""
    graph = multi_stream()
    d = derive_for(graph, ADAM)
    residuals = []
    for eps, iters in ((1e-3, 2), (1e-6, 20)):
        torch.manual_seed(0)
        logits = torch.randn(3, 4, 4, dtype=torch.float64, requires_grad=True)
        projected = sinkhorn_project(logits, iters=iters, eps=eps)
        residual = max((projected.sum(-1) - 1).abs().max().item(),
                       (projected.sum(-2) - 1).abs().max().item())
        residuals.append(residual)
        assert 0 < residual < 8 * eps + 2 ** (-iters)
    assert residuals[1] < residuals[0]

    for seed in range(3):
        torch.manual_seed(seed)
        model = GraphModel(graph, d, parameterize(d, ADAM), Shape({"vocab": 32, "d": 16, "n": 4, "d_ff": 32},
                                                                  {"width": 1.0}, {}))
        logits = model(torch.randint(0, 32, (2, 8)))[0][0]
        F.cross_entropy(logits.reshape(-1, 32), torch.randint(0, 32, (16,))).backward()
        norms = {name.split(".")[1].rsplit("__", 1)[0]: p.grad.norm().item() for name, p in model.named_parameters()}
        null = first_block_null(graph)
        assert all(norms[name] < 1e-5 for name in null)
        assert all(norms[name] > 0 for name in null)
    stated = {s.name: s.statement for s in d.stated}
    assert "eps=1e-06" in stated[NEGLIGIBLE_EPS.name]
    assert "iters=20" in stated[NEGLIGIBLE_EPS.name]


def test_coefficient_gradients_are_first_or_second_order_in_the_deviation():
    """At init the streams of a later block deviate by the write gates' per-stream fluctuation, r^-1/2 relative: the read
    gates and the collapse (a weighted read into a normalisation) see it once, the Sinkhorn gate (a doubly-stochastic
    mixing of copies into copies) through the stream's and the gradient's deviation, twice; the write gates not at all.
    Against the same reading with the copies fully deviating (the generic one)."""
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
    undamped, damped = (copies.onset(graph, d, ADAM, linear_steps=flag).deficit for flag in (False, True))
    widths = {name: [_width(x) for x in steps] for name, steps in undamped.items()}
    assert widths["S_pre"] == widths["S_head_pre"] == [-0.5, -0.25]
    assert widths["S_res"] == [-1, -0.25]
    assert copies.onset(graph, d, ADAM).undetermined_after == 1
    assert {name: [_width(x) for x in steps] for name, steps in damped.items()}["S_res"] == [-1, -1]
    sgd = derive_for(graph, SGD, init_independent_of=("depth",))
    assert [_width(x) for x in copies.onset(graph, sgd, SGD).deficit["S_res"]][-1] == -1


def test_first_sign_step_halves_the_correlation_deficit_power():
    """An actual first Adam/sign update has 1-corr(sign g1, sign g2) proportional to sqrt(1-corr(g1, g2))."""
    torch.manual_seed(0)
    count = 2_000_000
    x = torch.randn(count)
    z = torch.randn(count)
    deficits = torch.tensor([1e-1, 3e-2, 1e-2, 3e-3])
    measured = []
    for deficit in deficits:
        rho = 1 - deficit
        y = rho * x + torch.sqrt(1 - rho.square()) * z
        measured.append(1 - (x.sign() * y.sign()).mean())
    slope = (torch.log(torch.stack(measured)[-1] / measured[0])
             / torch.log(deficits[-1] / deficits[0]))
    assert slope.item() == pytest.approx(0.5, abs=0.04)


def test_zero_initialized_per_copy_matrix_centered_gradient_is_undetermined():
    graph = multi_stream()
    graph.params["W_res1"].zero_init = True
    with pytest.raises(RuntimeError, match="undetermined.*W_res1|W_res1.*undetermined"):
        _derive(graph)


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
