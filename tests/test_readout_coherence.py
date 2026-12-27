"""The readouts' coherence condition (`provenance.coherent_readouts`, `assumptions.readout_coherence`; Lean
`Soundness.Coherence k`): which contractions state it, and at which base constants the derivation assumes it."""
import functools
import itertools
from dataclasses import replace

import numpy as np
import pytest

from tensor_engine import ADAM, MUON, SGD, SHAMPOO, Graph, Mono, derive_for
from tensor_engine.calculus import Chain, Rotated
from tensor_engine.activations import ACTIVATIONS, resolve
from tensor_engine.assumptions import READOUT_COHERENCE, READOUT_COHERENCE_GENERIC
from tensor_engine.model_zoo.models import mlp
from tensor_engine.update_norms import Balanced
from .patching import register_activation
from .tp_models import mlp_zero_readout

WITNESS = "one_plus_logsigmoid"     # 1 + logsigmoid: strictly increasing, neither odd nor of one sign


@pytest.fixture
def witness(monkeypatch):
    import torch.nn.functional as F
    register_activation(monkeypatch, WITNESS, replace(
        ACTIVATIONS["softplus"], torch=lambda x: 1 + F.logsigmoid(x), numpy=lambda x: 1 - np.logaddexp(0.0, -x),
        functions=(), one_signed=False, nonnegative=False, positive_floor=None, magnitude=(1.0, 1.0, None)), "softplus")
    return WITNESS


def _coherence(graph, optimizer):
    """{stated name: (the readouts it is stated at, why each is generic)} of the readout coherence a derivation
    states."""
    found = [s for s in derive_for(graph, optimizer).stated if s.name in (READOUT_COHERENCE, READOUT_COHERENCE_GENERIC)]
    assert all("(1/n) sum_j Z_W,j dx_j stays bounded away from zero" in s.statement for s in found)
    return {s.name: (s.at, s.reasons) for s in found}


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
@pytest.mark.parametrize("fn", ["softplus", "sigmoid", "relu"])
def test_monotone_one_signed_activations_state_it_at_every_constant(fn, optimizer):
    found = _coherence(mlp(2, fn, biases=False), optimizer)
    assert found == {READOUT_COHERENCE: (("W_out",), ())}


@pytest.mark.parametrize("fn, reason", [
    ("gelu", "gelu is not monotone"), ("silu", "silu is not monotone"),
    # Oddness alone allows negative products for opposite inputs.
    ("identity", "identity feeds a trained matrix and can change sign"),
    ("tanh", "tanh feeds a trained matrix and can change sign"),
    (WITNESS, f"{WITNESS} feeds a trained matrix and can change sign")])
def test_other_activations_state_it_for_generic_constants_with_the_reason(witness, fn, reason):
    found = _coherence(mlp(2, fn, biases=False), SGD)
    assert found == {READOUT_COHERENCE_GENERIC: (("W_out",), (f"W_out: {reason}",))}


def test_only_an_activation_a_trained_matrix_reads_needs_one_sign(witness):
    """At depth 1 the witness feeds only the readout, whose coherence needs it monotone alone; at depth 2 it also feeds
    W_h1, whose own update reads E[phi(h) phi(h')]."""
    assert set(_coherence(mlp(1, witness, biases=False), SGD)) == {READOUT_COHERENCE}
    assert set(_coherence(mlp(2, witness, biases=False), SGD)) == {READOUT_COHERENCE_GENERIC}


def test_a_first_step_that_does_not_keep_the_gradients_signs_makes_it_generic():
    """Muon and Shampoo step along a rank-one G whatever rank they assume (`Transform.keeps_sign`); Sinkhorn at its
    default tau zeroes small rows of G, and one-sided SOAP declares no sign rule (it has no execution to check one)."""
    # An optimizer control must not already fail on a sign-changing activation.
    graph = mlp(2, "relu", biases=False)
    for optimizer in (MUON, SHAMPOO, Chain(Balanced(tau=0.0), "sinkhorn_untrimmed")):
        assert set(_coherence(graph, optimizer)) == {READOUT_COHERENCE}, optimizer.name
    for optimizer in (Chain(Balanced(), "sinkhorn"), Chain(Rotated(True, False, rank="one"), "soap_left")):
        (found,) = _coherence(graph, optimizer).values()
        assert found == (("W_out",), ("W_out: no sign rule for the first step of W_h1, W_in",)), optimizer.name


def _mlp_with(hidden_use):
    """x -> W_in -> tanh -> (``hidden_use``) -> tanh -> W_out."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h0")
    h = g.act(hidden_use(g, h, n), "tanh", name="h1")
    g.loss(g.linear(h, d_out, "W_out"))
    return g


@pytest.mark.parametrize("hidden_use, reason", [
    (lambda g, h, n: g.linear(g.act(g.linear(h, n, "W_h"), "tanh", name="h_mid"), n, "W_h2", shared="W_h"),
     "W_h used more than once per step (no one-use sign rule)"),
    (lambda g, h, n: g.linear(h, n, "W_h", uses=Mono.of(width=1)),
     "W_h used more than once per step (no one-use sign rule)")], ids=["shared", "growing_uses"])
def test_a_matrix_used_more_than_once_per_step_makes_it_generic(hidden_use, reason):
    """A shared matrix or one applied at a growing number of positions has a gradient of rank above one."""
    (found,) = _coherence(_mlp_with(hidden_use), SGD).values()
    # Reuse and a sign-changing input to the trained matrix are independent obstructions.
    assert found == (("W_out",), (f"W_out: {reason}; tanh feeds a trained matrix and can change sign",))


def test_each_readout_states_its_own_reasons():
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in), n, "W_in")
    heads = [g.linear(g.act(h, fn, name=f"h_{fn}"), d_out, f"W_{fn}") for fn in ("tanh", "gelu", "silu")]
    g.loss(g.add(g.add(heads[0], heads[1], "s"), heads[2], "y"))
    assert _coherence(g, SGD) == {READOUT_COHERENCE: (("W_tanh",), ()), READOUT_COHERENCE_GENERIC: (
        ("W_gelu", "W_silu"), ("W_gelu: gelu is not monotone", "W_silu: silu is not monotone"))}


def test_a_zero_initialised_readout_states_nothing():
    """W_out = 0 at init: no init weight acts on the readout's input change, so no coherence is read."""
    assert _coherence(mlp_zero_readout(), SGD) == {}


@functools.cache
def _exponents(fn: str, depth: int, adam: bool, biases: bool) -> dict[str, tuple[float | None, float]]:
    """{parameter: (sigma, mu)} width exponents of ``mlp(depth, fn, biases)`` (sigma None: zero init)."""
    d = derive_for(mlp(depth, fn, biases=biases), ADAM if adam else SGD)
    return {k: (None if r.sigma is None else float(r.sigma.get("width")), float(r.mu.get("width")))
            for k, r in d.scales.items()}


def _readout_sweep(fn: str, depth: int = 2, adam: bool = False, n: int = 1024,
                   seed: int = 0, init_in: float = 0.3, biases: bool = False):
    """(1/n) sum_j Z_out,j (phi(h') - phi(h))_j of the last hidden layer after one step of the Lean model's update
    (`Soundness.step`: normalised SGD c n^mu g / rms(g), or Adam's first step c n^mu g / (|g| + rms(g))), not the
    shipped optimizer: a check of the theory the stated condition rests on, for the MLP at the engine's exponents,
    x = 1, l(y) = (y - 1)^2 / 2, every init constant 1 except W_in's ``init_in``; ``biases``: zero-initialised, trained
    (a name missing from ``step`` has constant 1)."""
    import torch
    phi = resolve(ACTIVATIONS[fn].torch)
    exponents = _exponents(fn, depth, adam, biases)
    layers = ["W_in", *(f"W_h{i}" for i in range(1, depth))]
    names = [*layers, "W_out"]
    g = torch.Generator().manual_seed(seed)
    sizes = [(n, 1), *[(n, n)] * (depth - 1), (1, n)]
    z = {k: torch.randn(*size, generator=g, dtype=torch.float64) for k, size in zip(names, sizes)}
    init = {k: init_in if k == "W_in" else 1.0 for k in names}
    w = {k: (init[k] * n ** exponents[k][0] * z[k]).requires_grad_() for k in names}
    if biases:
        w |= {"b" + k[1:]: torch.zeros(1 if k == "W_out" else n, dtype=torch.float64, requires_grad=True)
              for k in names}

    def last_hidden(p):
        a = torch.ones(1, dtype=torch.float64)
        for k in layers:
            a = phi(p[k] @ a + (p["b" + k[1:]] if biases else 0))
        return a
    before = last_hidden(w)
    loss = ((w["W_out"] @ before + (w["b_out"] if biases else 0)).squeeze() - 1) ** 2 / 2
    grads = dict(zip(w, torch.autograd.grad(loss, list(w.values()))))
    # A step constant first enters after the backward and direction normalisation.
    directions = {}
    for k, grad in grads.items():
        rms = grad.pow(2).mean().sqrt()
        directions[k] = grad / (grad.abs() + rms) if adam else grad / rms

    @torch.no_grad()
    def coefficient(step):
        moved = {k: w[k] - step.get(k, 1.0) * n ** exponents[k][1] * direction for k, direction in directions.items()}
        return (z["W_out"].squeeze() * (last_hidden(moved) - before)).mean().item()
    return coefficient


def test_the_witness_coefficient_changes_sign_with_the_hidden_step_constant(witness):
    """On the Lean model's step: for 1 + logsigmoid the coefficient is positive at W_h1's step constant 1 and negative
    at 10 (W_in's 5), so it vanishes in between (findings_log 2026-10-31: near 3.1), where a larger readout init is
    stable. tanh and softplus keep the sign -l'(0) > 0 over W_in's constants 0.5 and 5, W_h1's 0.3 to 30, SGD and
    Adam, as their stated condition says."""
    import torch
    y = resolve(ACTIVATIONS[witness].torch)(torch.linspace(-8, 8, 4001, dtype=torch.float64))
    assert (y.diff() > 0).all() and y.min() < 0 < y.max() and not torch.allclose(y.flip(0), -y)    # as declared

    coefficient = _readout_sweep(witness)
    assert coefficient({"W_in": 5.0, "W_h1": 1.0}) > 0.3
    assert coefficient({"W_in": 5.0, "W_h1": 10.0}) < -1.0
    for fn in ("tanh", "softplus"):
        for adam in (False, True):
            coefficient = _readout_sweep(fn, adam=adam)
            for first in (0.5, 5.0):
                for hidden in (0.3, 1.0, 3.0, 10.0, 30.0):
                    assert coefficient({"W_in": first, "W_h1": hidden}) > 0.05, (fn, adam, first, hidden)


def test_the_witness_keeps_its_sign_at_depth_one(witness):
    """At depth 1 the witness feeds only the readout, and the stated condition holds at every constant: the coefficient
    stays positive over W_in's step constants 1 to 100 with SGD and Adam (the Lean model's step)."""
    for adam in (False, True):
        coefficient = _readout_sweep(witness, depth=1, adam=adam)
        for first in (1.0, 3.0, 10.0, 30.0, 100.0):
            value = coefficient({"W_in": first})
            assert value > 0.1, (adam, first, value)


@pytest.mark.parametrize("fn, biases", [
    ("relu", False), ("bounded_decay", False), ("hardsigmoid", False), ("relu6", False), ("sqrt_softplus", False),
    ("softplus", False), ("sigmoid", False), ("tanh", True)])
def test_the_coefficient_keeps_its_sign_at_the_derived_exponents_numerically(fn, biases):
    """Numerical evidence for the stated condition, mainly where the Lean proof does not reach (relu and the other
    one-signed kinks, a decreasing phi, biases; softplus and sigmoid are also proved): the readout coefficient stays
    positive (sign -l'(0), x = 1) over W_in init 0.3 and 3, W_in step 0.5 and 5, hidden step 0.3, 3 and 30, SGD and
    Adam, k = 2 and 3, two seeds, n = 512. The floor is small because bounded_decay's slope is. This is the evidence
    the stated text cites."""
    for adam in (False, True):
        for depth in (2, 3):
            for seed, init_in in itertools.product((0, 1), (0.3, 3.0)):
                coefficient = _readout_sweep(fn, depth, adam, 512, seed, init_in, biases)
                for first, hidden in itertools.product((0.5, 5.0), (0.3, 3.0, 30.0)):
                    step = {"W_in": first, **{f"W_h{i}": hidden for i in range(1, depth)}}
                    value = coefficient(step)
                    assert value > 1e-3, (fn, biases, adam, depth, seed, init_in, first, hidden, value)


def test_own_term_needs_a_product_of_one_sign_even_across_opposite_inputs():
    from tensor_engine.primitives import of
    g = Graph()
    d = g.dim("d")
    x = g.input("x", d, encoding="dense")
    odd = g.act(x, "tanh", name="odd").producer
    matrix = g.linear(x, g.dim("out"), "W").producer
    # Both pass a local pullback test, but their values at x and -x have negative product.
    for op in (odd, matrix):
        assert of(op).coherence_sign(op, own=False) is None
        assert of(op).coherence_sign(op, own=True) is not None
