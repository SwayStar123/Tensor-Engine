"""The readouts' coherence condition (`provenance.coherent_readouts`, `assumptions.readout_coherence`; Lean
`Soundness.Coherence k`): which contractions state it, and at which base constants the derivation assumes it."""
from dataclasses import replace

import numpy as np
import pytest

from tensor_engine import ADAM, MUON, SGD, derive_for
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


@pytest.mark.parametrize("fn, reason", [("gelu", "gelu is not monotone"), ("silu", "silu is not monotone"),
                                        (WITNESS, f"{WITNESS} is neither odd nor of one sign")])
def test_other_activations_state_it_for_generic_constants_with_the_reason(witness, fn, reason):
    found = _coherence(mlp(2, fn, biases=False), SGD)
    assert set(found) == {READOUT_COHERENCE_GENERIC}
    assert f". {reason}: no sign argument covers every base constant" in found[READOUT_COHERENCE_GENERIC]


def test_an_update_structure_without_a_sign_rule_makes_it_generic():
    (statement,) = _coherence(mlp(2, "tanh", biases=False), MUON).values()
    assert ". update structure flat (W_h1, W_in) has no sign rule: " in statement


def test_a_zero_initialised_readout_states_nothing():
    """W_out = 0 at init: no init weight acts on the readout's input change, so no coherence is read."""
    assert _coherence(mlp_zero_readout(), SGD) == {}


def _readout_coefficient(fn: str, step: dict[str, float], n: int = 1024, seed: int = 0) -> float:
    """(1/n) sum_j Z_out,j (phi(h1') - phi(h1))_j after one normalised SGD step (Lean `Soundness.step`,
    c n^mu g / rms(g)) of the bias-free depth-2 MLP at the engine's exponents, x = 1, l(y) = (y - 1)^2 / 2, every
    init constant 1 except W_in's 0.3."""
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
    """For 1 + logsigmoid the coefficient is positive at W_h1's step constant 1 and negative at 10 (W_in's 5): it
    vanishes in between (findings_log 2026-10-31: near 3.1), where a larger readout init is stable. tanh and softplus
    keep the sign -l'(0) > 0 at both constants, as their stated condition says."""
    import torch
    y = resolve(ACTIVATIONS[witness].torch)(torch.linspace(-8, 8, 4001, dtype=torch.float64))
    assert (y.diff() > 0).all() and y.min() < 0 < y.max() and not torch.allclose(y.flip(0), -y)    # as declared

    def coefficient(fn, hidden):
        return _readout_coefficient(fn, {"W_in": 5.0, "W_h1": hidden, "W_out": 1.0})
    assert coefficient(witness, 1.0) > 0.3 and coefficient(witness, 10.0) < -1.0
    for fn in ("tanh", "softplus"):
        assert coefficient(fn, 1.0) > 0.3 and coefficient(fn, 10.0) > 0.3, fn
