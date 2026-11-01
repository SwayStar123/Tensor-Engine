"""The readouts' coherence condition (`provenance.coherent_readouts`, `assumptions.readout_coherence`; Lean
`Soundness.Coherence k`): which contractions state it, and at which base constants the derivation assumes it."""
from dataclasses import replace

import numpy as np
import pytest

from tensor_engine import ADAM, MUON, SGD, SHAMPOO, Graph, derive_for
from tensor_engine.activations import ACTIVATIONS, resolve
from tensor_engine.assumptions import READOUT_COHERENCE, READOUT_COHERENCE_GENERIC
from tensor_engine.model_zoo.models import mlp
from .tp_models import mlp_zero_readout

WITNESS = "one_plus_logsigmoid"     # 1 + logsigmoid: strictly increasing, neither odd nor of one sign


@pytest.fixture
def witness(monkeypatch):
    import torch.nn.functional as F
    monkeypatch.setitem(ACTIVATIONS, WITNESS, replace(
        ACTIVATIONS["softplus"], torch=lambda x: 1 + F.logsigmoid(x), numpy=lambda x: 1 - np.logaddexp(0.0, -x),
        functions=(), one_signed=False, magnitude=(1.0, 1.0, None)))
    return WITNESS


def _coherence(graph, optimizer):
    """{stated name: statement} of the readout coherence a derivation states."""
    return {s.name: s.statement for s in derive_for(graph, optimizer).stated
            if s.name in (READOUT_COHERENCE, READOUT_COHERENCE_GENERIC)}


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
@pytest.mark.parametrize("fn", ["tanh", "identity", "softplus", "sigmoid", "relu"])
def test_monotone_odd_or_one_signed_activations_state_it_at_every_constant(fn, optimizer):
    found = _coherence(mlp(2, fn, biases=False), optimizer)
    assert set(found) == {READOUT_COHERENCE}
    assert found[READOUT_COHERENCE].startswith("The derivation reads the init weight W of W_out ")
    assert "`Soundness.Coherence k`" in found[READOUT_COHERENCE]


@pytest.mark.parametrize("fn, reason", [
    ("gelu", "gelu is not monotone"), ("silu", "silu is not monotone"),
    (WITNESS, f"{WITNESS} feeds a trained matrix and is neither odd nor of one sign")])
def test_other_activations_state_it_for_generic_constants_with_the_reason(witness, fn, reason):
    found = _coherence(mlp(2, fn, biases=False), SGD)
    assert set(found) == {READOUT_COHERENCE_GENERIC}
    assert found[READOUT_COHERENCE_GENERIC].endswith(f"Per readout:\nW_out: {reason}")


def test_only_an_activation_a_trained_matrix_reads_needs_odd_or_one_sign(witness):
    """At depth 1 the witness feeds only the readout, whose coherence needs it monotone alone; at depth 2 it also feeds
    W_h1, whose own update reads E[phi(h) phi(h')]."""
    assert set(_coherence(mlp(1, witness, biases=False), SGD)) == {READOUT_COHERENCE}
    assert set(_coherence(mlp(2, witness, biases=False), SGD)) == {READOUT_COHERENCE_GENERIC}


def test_a_first_step_that_does_not_keep_the_gradients_signs_makes_it_generic():
    """Muon orthogonalises one sample's rank-one gradient to G / ||G||: it keeps the signs. Shampoo declares no sign
    rule (`Transform.keeps_sign`)."""
    assert set(_coherence(mlp(2, "tanh", biases=False), MUON)) == {READOUT_COHERENCE}
    (statement,) = _coherence(mlp(2, "tanh", biases=False), SHAMPOO).values()
    assert statement.endswith("Per readout:\nW_out: no sign rule for the first step of W_h1, W_in")


def test_each_readout_states_its_own_reasons():
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in), n, "W_in")
    heads = [g.linear(g.act(h, fn, name=f"h_{fn}"), d_out, f"W_{fn}") for fn in ("tanh", "gelu", "silu")]
    g.loss(g.add(g.add(heads[0], heads[1], "s"), heads[2], "y"))
    found = _coherence(g, SGD)
    assert found[READOUT_COHERENCE].startswith("The derivation reads the init weight W of W_tanh acting ")
    assert found[READOUT_COHERENCE_GENERIC].endswith(
        "Per readout:\nW_gelu: gelu is not monotone\nW_silu: silu is not monotone")


def test_a_zero_initialised_readout_states_nothing():
    """W_out = 0 at init: no init weight acts on the readout's input change, so no coherence is read."""
    assert _coherence(mlp_zero_readout(), SGD) == {}


def _readout_coefficient(fn: str, step: dict[str, float], n: int = 1024, seed: int = 0) -> float:
    """(1/n) sum_j Z_out,j (phi(h1') - phi(h1))_j after one step of the Lean model's normalised SGD (`Soundness.step`,
    c n^mu g / rms(g)), not the shipped optimizer: a check of the theory the stated condition rests on, for the
    bias-free depth-2 MLP at the engine's exponents, x = 1, l(y) = (y - 1)^2 / 2, every init constant 1 except W_in's
    0.3."""
    import torch
    phi = resolve(ACTIVATIONS[fn].torch)
    d = derive_for(mlp(2, fn, biases=False), SGD)
    names = ("W_in", "W_h1", "W_out")
    sigma = {k: float(d.scales[k].sigma.get("width")) for k in names}
    mu = {k: float(d.scales[k].mu.get("width")) for k in names}
    g = torch.Generator().manual_seed(seed)
    z = {"W_in": torch.randn(n, 1, generator=g, dtype=torch.float64),
         "W_h1": torch.randn(n, n, generator=g, dtype=torch.float64),
         "W_out": torch.randn(1, n, generator=g, dtype=torch.float64)}
    init = {"W_in": 0.3, "W_h1": 1.0, "W_out": 1.0}
    w = {k: (init[k] * n ** sigma[k] * z[k]).requires_grad_() for k in names}
    x = torch.ones(1, dtype=torch.float64)

    def last_hidden(p):
        return phi(p["W_h1"] @ phi(p["W_in"] @ x))
    before = last_hidden(w)
    loss = ((w["W_out"] @ before).squeeze() - 1) ** 2 / 2
    grads = dict(zip(names, torch.autograd.grad(loss, [w[k] for k in names])))
    with torch.no_grad():
        moved = {k: w[k] - step[k] * n ** mu[k] * grads[k] / grads[k].pow(2).mean().sqrt() for k in names}
        return (z["W_out"].squeeze() * (last_hidden(moved) - before)).mean().item()


def test_the_witness_coefficient_changes_sign_with_the_hidden_step_constant(witness):
    """On the Lean model's step: for 1 + logsigmoid the coefficient is positive at W_h1's step constant 1 and negative
    at 10 (W_in's 5), so it vanishes in between (findings_log 2026-10-31: near 3.1), where a larger readout init is
    stable. tanh and softplus keep the sign -l'(0) > 0 over W_h1's constants 0.3 to 30, as their stated condition
    says."""
    import torch
    y = resolve(ACTIVATIONS[witness].torch)(torch.linspace(-8, 8, 4001, dtype=torch.float64))
    assert (y.diff() > 0).all() and y.min() < 0 < y.max() and not torch.allclose(y.flip(0), -y)    # as declared

    def coefficient(fn, hidden):
        return _readout_coefficient(fn, {"W_in": 5.0, "W_h1": hidden, "W_out": 1.0})
    assert coefficient(witness, 1.0) > 0.3 and coefficient(witness, 10.0) < -1.0
    for fn in ("tanh", "softplus"):
        for hidden in (0.3, 1.0, 3.0, 10.0, 30.0):
            assert coefficient(fn, hidden) > 0.3, (fn, hidden)
