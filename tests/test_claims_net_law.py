"""Area NetLaw (tensor_engine/claims/net_law.py): the limit theorems under the iid network law.

Only the Adam MLP (`AdamMlp.run` from `networkState`) and the Muon MLP (`Muon.muRun`) transcriptions are compared
with the shipped `EngineOptimizer` from iid N(0, 1) weights; the other network-law claims are not checked against it.
"""
import math

import torch

from tensor_engine.claims import (ADAM_MLP_T_STEPS_NETWORK_LAW, ADAM_NET_AVG_ALL_DEGREES, ADAM_NET_AVG_ALL_DEGREES_NETWORK_LAW,
                                  ATTENTION_ADAM_NETWORK_LAW,
                                  ADAM_BATCH_NETWORK_LAW, ADAM_BATCH_RELU_LIMIT_NETWORK_LAW, ADAM_BATCH_RELU_NETWORK_LAW,
                                  ADAM_NETWORK_UNUSED_INPUT_COLUMN_RUN, ADAM_RELU_T_STEPS_NETWORK_LAW, AREAS,
                                  BATCH_MLP_T_STEPS_NETWORK_LAW, BATCH_RELU_MLP_T_STEPS_NETWORK_LAW,
                                  BATCH_RELU_NETWORK_LAW_FRESH, BATCH_RELU_NETWORK_LAW_ONE_STEP, MUON_BATCH_NETWORK_LAW,
                                  MUON_EPS0_NETWORK_LAW, MUON_MLP_T_STEPS_NETWORK_LAW, NETSOR_MLP_T_STEPS_NETWORK_LAW,
                                  NETSOR_RELU_MLP_T_STEPS_NETWORK_LAW, NORM_MLP_ADAM_EPS0_NETWORK_LAW,
                                  NORM_MLP_ADAM_RELU_EPS0_NETWORK_LAW, NORM_MLP_ADAM_RELU_NETWORK_LAW,
                                  NORM_MLP_ADAM_T_STEPS_NETWORK_LAW,
                                  NORM_MLP_T_STEPS_NETWORK_LAW, NORM_MLP_TANH_NETWORK_LAW)
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.newton_schulz import orthogonalise
from tensor_engine import ADAM
from tests.tp_helpers import MUON_HIDDEN_SGD_EDGES
import pytest

pytestmark = pytest.mark.on_change("tensor_engine/claims/net_law.py", "tensor_engine/torch_ops.py",
                                   "tensor_engine/torch_optim.py", "tensor_engine/calculus.py", "tensor_engine/tp/")

D = torch.float64
X0 = torch.tensor([1.0, 0.0], dtype=D)
T = 3


def _out(U, W, v):
    n = v.shape[0]
    return (v * torch.tanh(W @ torch.tanh(U @ X0) / math.sqrt(n))).sum() / n


def _grads(U, W, v):
    """The gradients of the logistic loss softplus(-f(x0)) (`netGradU/W/V`, proved to be these derivatives)."""
    params = [p.clone().requires_grad_(True) for p in (U, W, v)]
    torch.nn.functional.softplus(-_out(*params)).backward()
    return [p.grad for p in params]


def _iid(n, seed):
    gen = torch.Generator().manual_seed(seed)
    return [torch.randn(*s, generator=gen, dtype=D) for s in ((n, 2), (n, n), (n,))]


def test_network_law_claims_state_the_iid_network_law():
    """Every claim of the area is stated under the iid network law (`netLawD`, `attnLawD`), not the program-array law,
    except the plumbing claim about the unused input column, which states no limit."""
    two_column = (ADAM_MLP_T_STEPS_NETWORK_LAW, MUON_MLP_T_STEPS_NETWORK_LAW, NETSOR_RELU_MLP_T_STEPS_NETWORK_LAW,
                  NORM_MLP_ADAM_T_STEPS_NETWORK_LAW, ADAM_RELU_T_STEPS_NETWORK_LAW, NORM_MLP_T_STEPS_NETWORK_LAW,
                  NORM_MLP_TANH_NETWORK_LAW, NETSOR_MLP_T_STEPS_NETWORK_LAW, NORM_MLP_ADAM_EPS0_NETWORK_LAW,
                  ADAM_NET_AVG_ALL_DEGREES_NETWORK_LAW, NORM_MLP_ADAM_RELU_NETWORK_LAW, NORM_MLP_ADAM_RELU_EPS0_NETWORK_LAW,
                  MUON_EPS0_NETWORK_LAW)
    d_column = (BATCH_MLP_T_STEPS_NETWORK_LAW, BATCH_RELU_MLP_T_STEPS_NETWORK_LAW, BATCH_RELU_NETWORK_LAW_FRESH,
                BATCH_RELU_NETWORK_LAW_ONE_STEP, ADAM_BATCH_NETWORK_LAW, ADAM_BATCH_RELU_NETWORK_LAW,
                ADAM_BATCH_RELU_LIMIT_NETWORK_LAW, MUON_BATCH_NETWORK_LAW)
    assert {*two_column, *d_column, ATTENTION_ADAM_NETWORK_LAW, ADAM_NETWORK_UNUSED_INPUT_COLUMN_RUN} == set(
        AREAS["NetLaw"].CLAIMS)
    for claim in two_column:
        assert "Programs.GenX.netLawD 2 n" in claim.lean_identity
    for claim in d_column:
        assert "Programs.GenX.netLawD" in claim.lean_identity and "Programs.matsLaw" not in claim.lean_identity
    assert "Programs.GenX.attnLawD" in ATTENTION_ADAM_NETWORK_LAW.lean_identity
    assert "Programs.matsLaw" not in ATTENTION_ADAM_NETWORK_LAW.lean_identity


def test_adam_all_degrees_network_law_keeps_the_hypotheses_of_the_program_statement():
    """Same four cases and hypotheses as `adam_net_avg_all_degrees`; only the conclusion moves to `netLawD 2`."""
    program, network = ADAM_NET_AVG_ALL_DEGREES.lean_identity, ADAM_NET_AVG_ALL_DEGREES_NETWORK_LAW.lean_identity
    assert "Programs.GenX.netLawD 2 n" in network and "Programs.matsLaw" not in network
    assert network.count("PseudoLipschitz f L p") == 4
    hyps = lambda text: [part.split("→ ∀ p : ℕ,")[0] for part in text.split("∧\n(")]
    assert hyps(program) == hyps(network)


def test_batch_relu_network_law_has_the_smooth_conclusions():
    """Output limit and trained averages of h1, h2, v, as in the smooth batch transfer."""
    def conclusion(claim):
        return claim.lean_identity.split("∀ t ≤ c.T, ∀ b : ℕ, b < c.P →", 1)[1].strip()
    assert conclusion(BATCH_RELU_MLP_T_STEPS_NETWORK_LAW) == conclusion(BATCH_MLP_T_STEPS_NETWORK_LAW)
    assert "BatchLimit.netH2" in conclusion(BATCH_RELU_MLP_T_STEPS_NETWORK_LAW)
    fresh = BATCH_RELU_NETWORK_LAW_FRESH.lean_identity
    assert fresh.split("∀ t ≤ c.T, ∀ b : ℕ, b < c.P →", 1)[1].strip() == conclusion(BATCH_RELU_MLP_T_STEPS_NETWORK_LAW)
    assert "c.FwdFresh → c.BwdFresh →" in fresh and "KinksOK" not in fresh and "NonDegenerate" not in fresh
    one = BATCH_RELU_NETWORK_LAW_ONE_STEP.lean_identity
    assert one.split("∀ t ≤ c.T, ∀ b : ℕ, b < c.P →", 1)[1].strip() == conclusion(BATCH_RELU_MLP_T_STEPS_NETWORK_LAW)
    assert "c.T = 1" in one and "Fresh" not in one and "KinksOK" not in one


def test_adam_run_from_iid_weights_is_the_shipped_optimizer():
    """`AdamMlp.run c (networkState θ)`: zero moments, lr η and eps ε/n on U and v, lr η/√n and eps ε/(n√n) on W,
    bias-corrected update (m/(1 − β₁^t))/(√(w/(1 − β₂^t)) + eps) (`Training.adamUpd`)."""
    eta, eps0, (b1, b2), n = 0.5, 0.3, (0.9, 0.99), 24
    lrs = (eta, eta / math.sqrt(n), eta)
    epss = (eps0 / n, eps0 / (n * math.sqrt(n)), eps0 / n)
    theta = _iid(n, 0)
    lean = [p.clone() for p in theta]
    m, w = [torch.zeros_like(p) for p in lean], [torch.zeros_like(p) for p in lean]
    shipped = [p.clone().requires_grad_(True) for p in theta]
    opt = EngineOptimizer([dict(optimizer=ADAM, params=[p], lr=lr, eps=e, direction="adam", betas=(b1, b2))
                           for p, lr, e in zip(shipped, lrs, epss)])
    for t in range(1, T + 1):
        for k, g in enumerate(_grads(*lean)):
            m[k] = b1 * m[k] + (1 - b1) * g
            w[k] = b2 * w[k] + (1 - b2) * g * g
            lean[k] = lean[k] - lrs[k] * (m[k] / (1 - b1 ** t)) / (torch.sqrt(w[k] / (1 - b2 ** t)) + epss[k])
        opt.zero_grad()
        torch.nn.functional.softplus(-_out(*shipped)).backward()
        opt.step()
        for a, b in zip(lean, shipped):
            assert torch.allclose(a, b.detach(), rtol=0, atol=1e-12)
    assert max(float((a - b).abs().max()) for a, b in zip(lean, theta)) > 1e-3


def test_muon_run_from_iid_weights_is_the_shipped_optimizer():
    """`Muon.muRun`: μP SGD (lr η n) on U and v; on W the buffer M ← μ M + G and W ← W − λ√n
    orthogonalise(G + μ M, ε0/√n) (`muonStep`), from iid weights and M = 0."""
    mu, eta, lam, eps0, n = 0.5, 0.5, 0.5, 0.05, 24
    theta = _iid(n, 1)
    U, W, v = (p.clone() for p in theta)
    M = torch.zeros_like(W)
    shipped = [p.clone().requires_grad_(True) for p in theta]
    opt = EngineOptimizer([
        dict(optimizer=MUON_HIDDEN_SGD_EDGES, params=[shipped[1]], lr=lam * math.sqrt(n), direction="muon", eps=eps0 / math.sqrt(n), momentum=mu,
             betas=(0.9, 0.99)),
        dict(optimizer=MUON_HIDDEN_SGD_EDGES, params=[shipped[0], shipped[2]], lr=eta * n, direction="sgd", betas=(0.0, 0.0))])
    for _ in range(T):
        gU, gW, gv = _grads(U, W, v)
        M = mu * M + gW
        W = W - lam * math.sqrt(n) * orthogonalise(gW + mu * M, eps=eps0 / math.sqrt(n))
        U, v = U - eta * n * gU, v - eta * n * gv
        opt.zero_grad()
        torch.nn.functional.softplus(-_out(*shipped)).backward()
        opt.step()
        for a, b in zip((U, W, v), shipped):
            assert torch.allclose(a, b.detach(), rtol=1e-9, atol=1e-11)
    assert float((W - theta[1]).abs().max()) > 1e-3
