"""Two-matrix identity blocks: engine rates and executed SGD interactions.

Initialization width cancellation is shared across depth exponents; step two recomputes every signal.
"""
from fractions import Fraction
from functools import lru_cache
from itertools import product
import math

import pytest
import torch
from scipy.linalg import hadamard

from tensor_engine import Graph, Mono, SGD, claims, derive_for, parameterize, torch_ops
from tensor_engine.parameterization import MultiplierFree, UnitInit

DT = torch.float64
ALPHAS = (Fraction(1, 2), Fraction(1))
pytestmark = pytest.mark.usefixtures("one_thread")


@lru_cache
def _engine(alpha, frozen_boundaries=False):
    graph = Graph()
    d_in, n, d_out = graph.dim("in"), graph.dim("hidden", width=1), graph.dim("out")
    h = graph.stream(graph.linear(graph.input("x", d_in), n, "U"), "stream", depth=Mono.of(depth=1))
    branch = graph.linear(graph.linear(h, n, "W1"), n, "W2")
    graph.loss(graph.linear(graph.residual(h, branch, "res", scale=Mono.of(depth=-alpha)), d_out, "v"))
    if frozen_boundaries:
        graph.freeze("U", "v")
    return graph, derive_for(graph, SGD, init_independent_of=("depth",))


def _linear(x, weight, factor=1.0):
    return torch_ops.linear(x, weight, 1, 1, factor=factor)


@pytest.mark.parametrize("alpha", ALPHAS)
def test_two_matrix_identity_graph_sgd_rates(alpha):
    graph, derivation = _engine(alpha)
    assert derivation.unresolved == []
    assert derivation.lazy() == ({"W1": Mono.of(depth=alpha - 1), "W2": Mono.of(depth=alpha - 1)}
                                 if alpha < 1 else {})
    assert [op.kind for op in graph.ops] == ["linear", "stream", "linear", "linear", "residual", "linear"]
    assert next(op for op in graph.ops if op.kind == "residual").attrs["factor"] == Mono.of(depth=-alpha)
    effective = parameterize(derivation, SGD)
    unit = parameterize(derivation, SGD, UnitInit())
    for name in ("W1", "W2"):
        assert effective[name].init_std == Mono.of(width=Fraction(-1, 2))
        assert effective[name].multiplier == Mono()
        assert effective[name].lr == Mono.of(depth=2 * alpha - 1)
        assert unit[name].init_std == Mono()
        assert unit[name].multiplier == Mono.of(width=Fraction(-1, 2))
        assert unit[name].lr == Mono.of(width=1, depth=2 * alpha - 1)
    assert effective["U"].init_std == Mono() and effective["U"].lr == Mono.of(width=1)
    assert effective["v"].init_std == Mono.of(width=-1) and effective["v"].lr == Mono.of(width=-1)
    assert unit["U"].lr == unit["v"].lr == Mono.of(width=1)


def test_registered_claims_match_generated_statements():
    area = claims.block_depth_two
    assert claims.AREAS[area.AREA] is area
    for claim in area.CLAIMS:
        assert claims.CLAIMS[claim.name] is claim
    assert (claims.GENERATED_DIR / "BlockDepthTwo.lean").read_text() == claims.generated_lean(area.AREA)
    assert (claims.AXIOMS_DIR / "BlockDepthTwo.lean").read_text() == claims.axioms_lean(area.AREA)


@pytest.mark.parametrize("alpha", ALPHAS)
def test_formal_hidden_only_step_has_the_same_engine_rates(alpha):
    _, derivation = _engine(alpha, frozen_boundaries=True)
    assert derivation.unresolved == []
    rules = parameterize(derivation, SGD)
    assert rules["U"].lr is None and rules["v"].lr is None
    for name in ("W1", "W2"):
        assert rules[name].init_std == Mono.of(width=Fraction(-1, 2))
        assert rules[name].lr == Mono.of(depth=2 * alpha - 1)


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_executed_stack_sgd_product_keeps_the_forward_backward_pairing(alpha, seed):
    """SGD_STEP_TWO_LAYER on each block, with the actual full-stack loss gradient in both engine gauges."""
    _, derivation = _engine(alpha)
    n, depth, eta0, c0 = 7, 3, 0.17, 0.8
    sizes = {"width": n, "depth": depth}
    c = c0 * depth ** -float(alpha)
    rng = torch.Generator().manual_seed(seed)
    raw = [torch.randn(n, 1, generator=rng, dtype=DT)]
    raw += [torch.randn(n, n, generator=rng, dtype=DT) for _ in range(2 * depth)]
    raw += [torch.randn(1, n, generator=rng, dtype=DT)]
    names = ["U"] + [name for _ in range(depth) for name in ("W1", "W2")] + ["v"]
    outputs = []
    for gauge in (MultiplierFree(), UnitInit()):
        rules = parameterize(derivation, SGD, gauge)
        params = [(value * rules[name].init_std.value(sizes)).requires_grad_()
                  for value, name in zip(raw, names)]
        factors = [rules[name].multiplier.value(sizes) for name in names]

        def forward(weights):
            x = _linear(torch.ones(1, dtype=DT), weights[0], factors[0])
            states, branches = [x], []
            for layer in range(depth):
                first, second = 2 * layer + 1, 2 * layer + 2
                z = _linear(_linear(x, weights[first], factors[first]), weights[second], factors[second])
                x = torch_ops.residual(x, z, c)
                states.append(x)
                branches.append(z)
            return _linear(x, weights[-1], factors[-1]).squeeze(), states, branches

        f, states, branches = forward(params)
        loss = torch.nn.functional.softplus(-f)
        grads = torch.autograd.grad(loss, params + states[1:])
        steps = [-eta0 * rules[name].lr.value(sizes) * grad for name, grad in zip(names, grads)]
        updated = [weight + step for weight, step in zip(params, steps)]
        outputs.append(forward(updated)[0].detach())
        for layer in range(depth):
            first, second = 2 * layer + 1, 2 * layer + 2
            x, z = states[layer], branches[layer]
            A, B = params[first] * factors[first], params[second] * factors[second]
            dA, dB = steps[first] * factors[first], steps[second] * factors[second]
            delta = n * grads[len(params) + layer]
            eta = eta0 * depth ** float(2 * alpha - 1)
            cross = c * _linear(_linear(x, dA), dB)
            pairing = (delta * z).mean()
            expected = eta ** 2 * c ** 3 * x.square().mean() * pairing * delta
            torch.testing.assert_close(cross, expected, rtol=1e-11, atol=1e-13)
            linear = c * (_linear(_linear(x, dA), B) + _linear(_linear(x, A), dB))
            change = c * (_linear(_linear(x, A + dA), B + dB) - z)
            torch.testing.assert_close(change, linear + cross, rtol=1e-11, atol=1e-13)
        # The formal stack steps the hidden matrices and freezes its two boundaries.
        hidden_step = [params[0], *updated[1:-1], params[-1]]
        tangent_state = states[0]
        tangent_inputs = []
        for layer in range(depth):
            first, second = 2 * layer + 1, 2 * layer + 2
            A, B = params[first] * factors[first], params[second] * factors[second]
            dA, dB = steps[first] * factors[first], steps[second] * factors[second]
            tangent_inputs.append(tangent_state)
            branch = (_linear(_linear(tangent_state, A), B)
                      + _linear(_linear(tangent_state, dA), B)
                      + _linear(_linear(tangent_state, A), dB))
            tangent_state = torch_ops.residual(tangent_state, branch, c)
        propagated_products = torch.zeros_like(tangent_state)
        for layer, tangent_input in enumerate(tangent_inputs):
            first, second = 2 * layer + 1, 2 * layer + 2
            remainder = c * _linear(_linear(tangent_input, steps[first], factors[first]),
                                    steps[second], factors[second])
            for later in range(layer + 1, depth):
                first, second = 2 * later + 1, 2 * later + 2
                remainder = torch_ops.residual(remainder,
                    _linear(_linear(remainder, updated[first], factors[first]),
                            updated[second], factors[second]), c)
            propagated_products = propagated_products + remainder
        hidden_output, hidden_states, _ = forward(hidden_step)
        torch.testing.assert_close(hidden_states[-1] - tangent_state, propagated_products,
                                   rtol=1e-10, atol=1e-13)
        tangent_output = _linear(tangent_state, params[-1], factors[-1]).squeeze()
        torch.testing.assert_close(hidden_output - tangent_output,
            _linear(propagated_products, params[-1], factors[-1]).squeeze(), rtol=1e-10, atol=1e-13)
    torch.testing.assert_close(outputs[0], outputs[1], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_two_executed_steps_recompute_pairings_and_propagate_products(alpha, seed):
    """Autograd checks the learned-pairing decomposition and the actual second-step output telescope."""
    _, derivation = _engine(alpha, frozen_boundaries=True)
    n, depth, eta0, c0 = 9, 4, 0.21, 0.7
    rate = eta0 * parameterize(derivation, SGD)["W1"].lr.value({"width": n, "depth": depth})
    c = c0 * depth ** -float(alpha)
    rng = torch.Generator().manual_seed(seed)
    weights = [(torch.randn(n, n, generator=rng, dtype=DT) / math.sqrt(n)).requires_grad_()
               for _ in range(2 * depth)]
    boundary = torch.ones(n, dtype=DT)

    def forward(matrices):
        x, states = boundary, [boundary]
        for layer in range(depth):
            x = torch_ops.residual(x, _linear(_linear(x, matrices[2 * layer]), matrices[2 * layer + 1]), c)
            states.append(x)
        return _linear(x, boundary.unsqueeze(0), 1 / n).squeeze(), states

    def pairing(A, B, x, d):
        return (_linear(x, A) * _linear(d, B.T)).mean()

    previous = None
    for step in range(2):
        output, states = forward(weights)
        adjoints = [n * d.detach() for d in torch.autograd.grad(output, states[1:], retain_graph=True)]
        loss = torch.nn.functional.softplus(-output)
        slope, *gradients = torch.autograd.grad(loss, [output, *weights])
        updates = [-rate * grad for grad in gradients]
        updated = [weight + update for weight, update in zip(weights, updates)]
        if previous is not None:
            old_weights, old_states, old_adjoints, old_slope = previous
            s = rate * c * old_slope
            for layer in range(depth):
                A, B = old_weights[2 * layer:2 * layer + 2]
                A1, B1 = weights[2 * layer:2 * layer + 2]
                x, d = old_states[layer], old_adjoints[layer]
                dx, dd = states[layer] - x, adjoints[layer] - d
                mass = x.square().mean() * _linear(d, B.T).square().mean()
                mass += _linear(x, A).square().mean() * d.square().mean()
                frozen = (1 + s.square() * x.square().mean() * d.square().mean()) * pairing(A, B, x, d) - s * mass
                correction = pairing(A1, B1, dx, d) + pairing(A1, B1, x, dd) + pairing(A1, B1, dx, dd)
                torch.testing.assert_close(pairing(A1, B1, states[layer], adjoints[layer]),
                                           frozen + correction, rtol=1e-11, atol=1e-13)
        tangent, tangent_inputs = boundary, []
        first_order = torch.zeros((), dtype=DT)
        for layer in range(depth):
            A, B = weights[2 * layer:2 * layer + 2]
            dA, dB = updates[2 * layer:2 * layer + 2]
            x, d = states[layer], adjoints[layer]
            mass = x.square().mean() * _linear(d, B.T).square().mean()
            mass += _linear(x, A).square().mean() * d.square().mean()
            first_order = first_order - rate * c ** 2 * slope * mass
            torch.testing.assert_close(dA, -rate * c * slope * torch.outer(_linear(d, B.T), x) / n,
                                       rtol=1e-11, atol=1e-13)
            torch.testing.assert_close(dB, -rate * c * slope * torch.outer(d, _linear(x, A)) / n,
                                       rtol=1e-11, atol=1e-13)
            tangent_inputs.append(tangent)
            branch = (_linear(_linear(tangent, A), B) + _linear(_linear(tangent, dA), B)
                      + _linear(_linear(tangent, A), dB))
            tangent = torch_ops.residual(tangent, branch, c)
        path_t = torch.zeros((), dtype=DT, requires_grad=True)
        path_output = forward([w.detach() + path_t * dw.detach() for w, dw in zip(weights, updates)])[0]
        path_derivative, = torch.autograd.grad(path_output, path_t)
        torch.testing.assert_close(path_derivative, first_order, rtol=1e-11, atol=1e-13)
        propagated = torch.zeros_like(boundary)
        for layer, tangent_input in enumerate(tangent_inputs):
            remainder = c * _linear(_linear(tangent_input, updates[2 * layer]), updates[2 * layer + 1])
            for later in range(layer + 1, depth):
                remainder = torch_ops.residual(remainder,
                    _linear(_linear(remainder, updated[2 * later]), updated[2 * later + 1]), c)
            propagated = propagated + remainder
        trained_output, trained_states = forward(updated)
        torch.testing.assert_close(trained_states[-1] - tangent, propagated, rtol=1e-10, atol=1e-13)
        torch.testing.assert_close(trained_output - tangent.mean(), propagated.mean(), rtol=1e-10, atol=1e-13)
        previous = ([w.detach() for w in weights], [x.detach() for x in states], adjoints, slope.detach())
        weights = [w.detach().requires_grad_() for w in updated]


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("n", [2, 4, 8])
@pytest.mark.parametrize("depth", [4, 16])
def test_isotropic_readout_has_exact_width_suppression(alpha, n, depth):
    """A local orthogonal-block witness, averaged over every sign readout; no claim about an iid Gaussian stack."""
    _, derivation = _engine(alpha)
    sizes = {"width": n, "depth": depth}
    eta0, c0 = 0.2, 0.8
    eta = eta0 * parameterize(derivation, SGD)["W1"].lr.value(sizes)
    c = c0 * depth ** -float(alpha)
    A = torch.tensor(hadamard(n), dtype=DT) / math.sqrt(n)
    B = A.flip(1)
    x = torch.arange(1, n + 1, dtype=DT)
    x = x / x.square().mean().sqrt()

    def objective(a, b, v):
        y = torch_ops.residual(x, _linear(_linear(x, a), b), c)
        return _linear(y, v.unsqueeze(0), 1 / n).squeeze()

    readouts = torch.tensor(list(product((-1.0, 1.0), repeat=n)), dtype=DT)
    gA, gB = torch.vmap(torch.func.grad(objective, argnums=(0, 1)), in_dims=(None, None, 0))(A, B, readouts)
    dA, dB = -eta * gA, -eta * gB
    cross = c * torch.vmap(lambda a, b: _linear(_linear(x, a), b))(dA, dB)
    linear = c * torch.vmap(lambda a, b: _linear(_linear(x, a), B) + _linear(_linear(x, A), b))(dA, dB)
    assert torch.all(linear.square().sum(1) > 0)
    ratio_sq = cross.square().sum(1) / linear.square().sum(1)
    exact = eta0 ** 2 * c0 ** 2 * depth ** float(2 * alpha - 2) / (4 * n)
    assert ratio_sq.mean().item() == pytest.approx(exact, rel=1e-12, abs=1e-15)
