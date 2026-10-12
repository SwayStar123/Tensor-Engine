"""Exchangeable copies (`tensor_engine.copies`): the deviation from the symmetric point, derived from the graph and the
primitives' own rules, never from the op that made the copies."""
from dataclasses import replace

import pytest
import torch

from tensor_engine import copies, derive_for, solve
from tensor_engine.calculus import ADAM, SGD
from tensor_engine.exponents import Mono
from tensor_engine.onset import first_block_null
from tensor_engine.param_geometry import param_geometry
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.errors import DerivationError
from tensor_engine.primitives.sinkhorn import FIXED_SUM_RESIDUAL, constant_sum_residual, sinkhorn_project
from tensor_engine.torch_precond import chain_direction

from .models import gated_residual, multi_stream

INIT = "init"


def _width(m):
    return None if m is None else m.get("width")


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


def test_generic_copy_graph_uses_only_primitive_structure(monkeypatch):
    """A renamed generic graph derives copy flows without consulting the fused primitive."""
    from tensor_engine.primitives.hyper_residual import HyperResidual
    monkeypatch.setattr(HyperResidual, "copy_backward",
                        lambda *args, **kwargs: pytest.fail("generic derivation consulted hyper_residual"))
    graph = multi_stream()
    _rename_symbols(graph)
    derivation, init = _derive(graph, init_independent_of=("depth",))
    assert copies.flows(graph)
    assert copies.onset(graph, derivation, ADAM) is not None
    first = first_block_null(graph)
    assert first
    zero = {f"parameter {name}'s gradient is identically zero at the copies' symmetric point (`copies`): its rule is the "
            "copies-broken reading" for name in first}
    assert zero <= set(derivation.issues)
    assert init.graph is graph


def test_sinkhorn_exact_and_finite_residuals_match_theory():
    """Exact mode has exact sums; finite eps has the analytic regularisation and iteration residual."""
    graph = multi_stream()
    d = derive_for(graph, ADAM)
    exact_logits = torch.zeros(4, 4, dtype=torch.float64, requires_grad=True)
    exact = sinkhorn_project(exact_logits, iters=2, eps=0)
    assert torch.equal(exact.sum(-1), torch.ones(4, dtype=torch.float64))
    assert torch.equal(exact.sum(-2), torch.ones(4, dtype=torch.float64))
    exact.sum().backward()
    assert torch.equal(exact_logits.grad, torch.zeros_like(exact_logits))

    for eps, iters in ((1e-3, 2), (1e-6, 20)):
        logits = torch.zeros(4, 4, dtype=torch.float64)
        projected = sinkhorn_project(logits, iters=iters, eps=eps)
        residual = max((projected.sum(-1) - 1).abs().max().item(),
                       (projected.sum(-2) - 1).abs().max().item())
        assert residual > 0
        assert residual == pytest.approx(constant_sum_residual(4, iters, eps), rel=2e-10, abs=1e-15)
    stated = {s.name: s.statement for s in d.stated}
    assumption = stated[FIXED_SUM_RESIDUAL.name]
    assert "eps = o(delta)" in assumption and "rho^iters = o(delta)" in assumption
    assert "eps=1e-06" in assumption and "iters=20" in assumption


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
    """The first undamped reading is predicted; linear updates can additionally be iterated to a fixed point."""
    graph = conformance_graph()
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    onset = copies.onset(graph, d, ADAM)
    undamped = onset.deficit
    damped = copies.onset(graph, d, ADAM, linear_steps=True).deficit
    widths = {name: [_width(x) for x in steps] for name, steps in undamped.items()}
    assert widths["S_pre"] == widths["S_head_pre"] == [-0.5]
    assert widths["S_res"] == [-1]
    assert onset.undetermined_after == 1
    assert copies.UNDAMPED_STEPS in onset.stated
    assert {name: [_width(x) for x in steps] for name, steps in damped.items()}["S_res"] == [-1, -1]
    sgd = derive_for(graph, SGD, init_independent_of=("depth",))
    assert [_width(x) for x in copies.onset(graph, sgd, SGD).deficit["S_res"]][-1] == -1


def test_gaussian_sign_correlation_has_square_root_deficit():
    """The Gaussian sign-correlation lemma has a square-root correlation deficit."""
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


def test_shipped_adam_transform_first_step_has_the_predicted_copy_power():
    """The shipped undamped Adam path executes the square-root first-step copy power."""
    torch.manual_seed(1)
    count = 100_000
    x, z = torch.randn(count), torch.randn(count)
    measured = []
    deficits = torch.tensor([1e-1, 3e-2, 1e-2, 3e-3])
    for deficit in deficits:
        rho = 1 - deficit
        grads = (x, rho * x + torch.sqrt(1 - rho.square()) * z)
        updates = [chain_direction("adam", grad, {}, 1, (0.9, 0.99), 1e-12) for grad in grads]
        measured.append(1 - (updates[0] * updates[1]).mean())
    slope = torch.log(measured[-1] / measured[0]) / torch.log(deficits[-1] / deficits[0])
    assert slope.item() == pytest.approx(0.5, abs=0.05)
    graph = conformance_graph()
    name = next(iter(graph.params))
    assert ADAM.transform_for(graph.params[name], param_geometry(graph)[name]).copy_power(True) == 0.5


def test_copy_deviation_nonconvergence_is_an_error(monkeypatch):
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 1)
    with pytest.raises(DerivationError, match="copy deviations along n.*fixed point"):
        derive_for(conformance_graph(), ADAM, init_independent_of=("depth",))


def test_trained_copy_deviation_nonconvergence_is_an_error(monkeypatch):
    graph = conformance_graph()
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 1)
    monkeypatch.setattr(solve, "_trained_deviations", lambda *args: {})
    with pytest.raises(DerivationError, match="copy deviations did not reach a fixed point.*last state"):
        solve._sweep(graph, derivation.scales, derivation.assumptions, derivation.evaluated_factors)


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
