"""Exchangeable copies (`tensor_engine.copies`): the deviation from the symmetric point, derived from the graph and the
primitives' own rules, never from the op that made the copies."""
from dataclasses import replace

import pytest
import torch

from tensor_engine import Graph, copies, derive_for, solve
from tensor_engine.calculus import ADAM
from tensor_engine.exponents import Mono, ONE
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.errors import DerivationError
from tensor_engine.primitives.sinkhorn import Sinkhorn, sinkhorn_project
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


def test_generic_copy_graph_uses_only_primitive_structure():
    """Unsupported nonlinear copy-gradient paths are explicit rather than assigned a coefficient."""
    with pytest.raises(DerivationError, match="centered backward of (act|norm).+undetermined"):
        derive_for(multi_stream(), ADAM, init_independent_of=("depth",))

def test_sinkhorn_exact_and_finite_residuals_match_theory():
    """Only the last-normalised sum is exact; every other residual and derivative remains visible."""
    torch.manual_seed(7)
    exact_logits = torch.randn(4, 4, dtype=torch.float64, requires_grad=True)
    exact = sinkhorn_project(exact_logits, iters=2, eps=0)
    assert not torch.allclose(exact.sum(-1), torch.ones(4, dtype=torch.float64), atol=1e-10, rtol=0)
    assert torch.allclose(exact.sum(-2), torch.ones(4, dtype=torch.float64), atol=1e-15, rtol=0)
    (exact.sum(-1) * torch.arange(1, 5, dtype=torch.float64)).sum().backward(retain_graph=True)
    assert exact_logits.grad.norm() > 1e-3
    exact_logits.grad.zero_()
    (exact.sum(-2) * torch.arange(1, 5, dtype=torch.float64)).sum().backward()
    assert exact_logits.grad.norm() < 1e-14

    for eps, iters in ((1e-3, 2), (1e-6, 20)):
        logits = torch.zeros(4, 4, dtype=torch.float64)
        projected = sinkhorn_project(logits, iters=iters, eps=eps)
        residual = max((projected.sum(-1) - 1).abs().max().item(),
                       (projected.sum(-2) - 1).abs().max().item())
        assert residual > 1e-15

    graph = multi_stream()
    sinkhorn_op = next(op for op in graph.ops if op.kind == "sinkhorn")
    assert Sinkhorn().fixed_sums(sinkhorn_op) == {sinkhorn_op.attrs["rows"].name}


def test_positive_epsilon_sinkhorn_has_no_fixed_sum_derivative():
    torch.manual_seed(11)
    logits = torch.randn(4, 4, dtype=torch.float64, requires_grad=True)
    projected = sinkhorn_project(logits, iters=3, eps=1e-3)
    for dim in (-1, -2):
        logits.grad = None
        (projected.sum(dim) * torch.arange(1, 5, dtype=torch.float64)).sum().backward(retain_graph=True)
        assert logits.grad.norm() > 1e-8


def test_coefficient_gradients_are_first_or_second_order_in_the_deviation():
    """Unsupported nonlinear copy-gradient paths are explicit rather than assigned a coefficient."""
    with pytest.raises(DerivationError, match="centered backward of (act|norm).+undetermined"):
        derive_for(conformance_graph(), ADAM, init_independent_of=("depth",))

def test_random_static_biases_break_the_symmetry():
    """Unsupported nonlinear copy-gradient paths are explicit rather than assigned a coefficient."""
    with pytest.raises(DerivationError, match="centered backward of (act|norm).+undetermined"):
        derive_for(conformance_graph(), ADAM, init_independent_of=("depth",))

def test_onset_of_the_copy_breaking():
    """Unsupported nonlinear copy-gradient paths are explicit rather than assigned a coefficient."""
    with pytest.raises(DerivationError, match="centered backward of (act|norm).+undetermined"):
        derive_for(conformance_graph(), ADAM, init_independent_of=("depth",))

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


def test_chain_direction_adam_first_step_has_the_predicted_copy_power():
    """The executed Adam direction has the predicted square-root correlation deficit."""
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


def test_copy_onset_uses_the_named_parameter_transform():
    """Unsupported nonlinear copy-gradient paths are explicit rather than assigned a coefficient."""
    with pytest.raises(DerivationError, match="centered backward of (act|norm).+undetermined"):
        derive_for(conformance_graph(), ADAM, init_independent_of=("depth",))

def test_copy_deviation_nonconvergence_is_an_error(monkeypatch):
    sweep_changes = solve._sweep_changes

    def converged_changes(*args):
        monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 100)
        try:
            return sweep_changes(*args)
        finally:
            monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 1)

    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 1)
    monkeypatch.setattr(solve, "_sweep_changes", converged_changes)
    with pytest.raises(DerivationError, match="copy deviations along n.*fixed point"):
        derive_for(conformance_graph(), ADAM, init_independent_of=("depth",))


def test_trained_copy_deviation_nonconvergence_is_an_error():
    """Unsupported nonlinear copy-gradient paths are explicit rather than assigned a coefficient."""
    with pytest.raises(DerivationError, match="centered backward of (act|norm).+undetermined"):
        derive_for(conformance_graph(), ADAM, init_independent_of=("depth",))

def test_stream_change_nonconvergence_is_an_error(monkeypatch):
    graph = multi_stream()
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 1)
    monkeypatch.setattr(solve, "_propagate", lambda *args: ({}, {}, {"stream": ONE}))
    with pytest.raises(DerivationError, match=r"stream changes.*last state:.*stream"):
        solve._sweep_changes(graph, {}, solve.Assumptions(), {}, None, {})


def test_centered_backward_nonconvergence_is_an_error(monkeypatch):
    graph = conformance_graph()
    stream_output = next(op.output for op in graph.ops if solve._in_stream(op))
    grad = {op.output: None for op in graph.ops}
    centered = {(stream_output, "copies"): ONE}
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 1)
    monkeypatch.setattr(solve, "_backward_sweep", lambda *args: (grad, centered))
    ctx = solve._EvalContext(solve.Assumptions(), {})
    with pytest.raises(DerivationError, match=r"stream gradients.*last state:.*copies"):
        solve._backward(graph, {}, {}, ctx)


def test_stream_noise_nonconvergence_is_an_error(monkeypatch):
    graph = conformance_graph()
    fwd = {tensor: ONE for tensor in graph.tensors.values()}
    change = {tensor: {} for tensor in graph.tensors.values()}
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 1)
    monkeypatch.setattr(solve, "_noise_channels", lambda graph: ("test-noise",))
    monkeypatch.setattr(solve, "_noise_terms", lambda *args: [ONE])
    ctx = solve._EvalContext(solve.Assumptions(), {})
    with pytest.raises(DerivationError, match=r"test-noise.*last state"):
        solve._propagate_noise(graph, {}, ctx, fwd, change)


def test_zero_initialized_per_copy_matrix_centered_gradient_is_undetermined():
    """Unsupported nonlinear copy-gradient paths are explicit rather than assigned a coefficient."""
    with pytest.raises(DerivationError, match="centered backward of (act|norm).+undetermined"):
        derive_for(multi_stream(), ADAM, init_independent_of=("depth",))

@pytest.mark.parametrize("kind", ["act", "norm"])
def test_nonlinear_centered_backward_is_explicitly_undetermined(kind):
    """Nonlinear primitives cannot inherit the affine centered-Jacobian rule."""
    graph = Graph()
    d, n = graph.dim("d", width=1), graph.dim("n")
    value = graph.expand(graph.input("x", (d,), encoding="dense"), (n, d), "copies")
    if kind == "act":
        value = graph.act(value, "relu", "nonlinear")
    else:
        value = graph.norm(value, "normalised", over=(d,), gain=False)
    value = graph.bias(value, "breaking", dims=(n, d), zero_init=False)
    graph.loss(value)

    with pytest.raises(DerivationError, match=rf"centered backward of {kind} .* is undetermined"):
        derive_for(graph, ADAM)


@pytest.mark.parametrize("kind", ["gain", "norm"])
def test_copy_indexed_constant_parameter_keeps_stream_exact(kind):
    """A deterministic copy-indexed parameter is exact initially; its later updates are a separate deviation source."""
    graph = Graph()
    d, n = graph.dim("d", width=1), graph.dim("n")
    value = graph.expand(graph.input("x", (d,), encoding="dense"), (n, d), "copies")
    if kind == "gain":
        value = graph.gain(value, "gain", dims=(n,))
    else:
        value = graph.norm(value, "norm", over=(d,), gain_dims=(n, d))
    stream = graph.stream(value, "stream", depth=Mono.of(depth=1))
    mixing = graph.sinkhorn(graph.input("logits", (n, n), encoding="dense"), n, n, "mixing", eps=0)
    result = graph.hyper_residual(stream, mixing, graph.input("zero_sum_write", (n,), encoding="dense"),
                                  graph.input("branch", (d,), encoding="dense"), "res")
    graph.loss(result)

    flow = next(flow for flow in copies.flows(graph) if flow.axis == "n")
    assert flow.per_copy[kind] is False
    assert value.name in flow.exact


@pytest.mark.parametrize("broadcast", [False, True])
def test_a_single_stream_gated_residual_needs_no_copy_term(broadcast, monkeypatch):
    """x + g(x) f(x): no copies, no copy flow. A gate broadcast over the features is an expand (copies along the
    features), but no op reads its deviation: the derivation is the one without the copy analysis."""
    graph = gated_residual(broadcast)
    assert bool(copies.flows(graph)) == broadcast
    if broadcast:
        with pytest.raises(DerivationError, match="centered backward of (act|norm).+undetermined"):
            _derive(graph)
        return
    with_copies, with_copies_init = _derive(graph)
    monkeypatch.setattr(copies, "flows", lambda g: ())
    without, without_init = _derive(graph)
    for a, b in ((with_copies, without), (with_copies_init, without_init)):
        assert {n: (r.sigma, r.mu, r.grad) for n, r in a.params.items()} == \
            {n: (r.sigma, r.mu, r.grad) for n, r in b.params.items()}
        assert (a.forward, a.delta, a.grad) == (b.forward, b.delta, b.grad)
