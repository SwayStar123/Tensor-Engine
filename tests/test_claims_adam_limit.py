"""Area AdamLimit (tensor_engine/claims/adam_limit.py): T executed muP Adam steps of an MLP with an n x n hidden matrix.

Network x -> <v, tanh(W tanh(U x)/sqrt(n))>_n (readout multiplier 1/n), logistic loss, trained on x0 = (1, 0) by the
shipped `EngineOptimizer` Adam (lr eta, eps eps0/n on U and v; lr eta/sqrt(n), eps eps0/(n sqrt(n)) on W), float64.
  * `adam_mlp_t_steps_executed`: the executed program (`Programs.AdamMlp.Xexec`, transcribed: G-vars by the executed
    op, events = exact outer averages over the n rows) equals the shipped optimizer's run at finite width (outputs,
    first layer, readout weights after each step);
  * the engine's muP Adam rules for mlp(depth=2) are this network in another gauge (same run);
  * `adam_eps0_sign_step`: at eps = 0 one step of the shipped optimizer moves the readout by eta sign(f_0 tanh h2_0)
    (squared loss), with the sign of f_0 varying across seeds.
"""
from __future__ import annotations

import math

import torch

from tensor_engine.claims import (ADAM_EPS0_DEGENERATE_NO_LIMIT, ADAM_EPS0_NETWORK_LAW, ADAM_EPS0_ONE_STEP_LIMIT,
                                  ADAM_EPS0_SIGN_STEP, ADAM_MAP_BOUNDED_LIPSCHITZ, ADAM_MLP_PW_LIMIT, ADAM_MLP_T_STEPS_EXECUTED,
                                  ADAM_MLP_T_STEPS_LIMIT, ADAM_MLP_TANH_LOGISTIC, ADAM_OUTER_CONSISTENT, ADAM_TRANSPOSED_PIVOTS)
from tensor_engine.torch_optim import EngineOptimizer

from .adam_programs import BETAS, D, ETA, SingleInputMlp
from tensor_engine import ADAM


PROGRAM = SingleInputMlp("tanh")


def test_claims_have_no_exponent_reading():
    for claim in (ADAM_MAP_BOUNDED_LIPSCHITZ, ADAM_MLP_T_STEPS_EXECUTED, ADAM_OUTER_CONSISTENT, ADAM_MLP_PW_LIMIT,
                  ADAM_MLP_T_STEPS_LIMIT, ADAM_TRANSPOSED_PIVOTS, ADAM_MLP_TANH_LOGISTIC, ADAM_EPS0_SIGN_STEP, ADAM_EPS0_DEGENERATE_NO_LIMIT,
                  ADAM_EPS0_NETWORK_LAW, ADAM_EPS0_ONE_STEP_LIMIT):
        assert claim.terms == () and claim.lean_scaling is None
    # the ε = 0 claims: the sign update, no limit at ε = 0, the same test under the iid network law
    assert "Real.sign" in ADAM_EPS0_SIGN_STEP.lean_identity and "(ε = 0 →" in ADAM_EPS0_SIGN_STEP.lean_identity
    assert "¬ ∀ ε" in ADAM_EPS0_DEGENERATE_NO_LIMIT.lean_identity and "nhdsWithin 0" in ADAM_EPS0_DEGENERATE_NO_LIMIT.lean_identity
    assert "netLawD 2" in ADAM_EPS0_NETWORK_LAW.lean_identity


def test_executed_program_is_the_shipped_adam_run():
    """`adam_mlp_t_steps_executed`: the program's moments f_t, rows h1_t and v_t are the shipped optimizer's run."""
    PROGRAM.check_executed_program_is_the_shipped_run()


def test_engine_adam_rules_are_this_network():
    """The engine's μP Adam rules for mlp(depth=2) (W_in: lr Θ(1), eps ∝ 1/n; W_h1: init n^-1/2, lr ∝ 1/n,
    eps ∝ 1/n; W_out: init 1/n, lr ∝ 1/n, eps Θ(1)) rendered in their gauge run the same steps."""
    PROGRAM.check_engine_rules_are_this_network()


def test_eps0_first_step_is_sign_update_shipped():
    """`adam_eps0_sign_step`: with the squared loss (target 0), tanh and ε = 0 one step of the shipped optimizer moves
    the readout weights by exactly η sign(f_0 tanh(h2_0,i)) coordinatewise (bias correction removes the moments'
    scale), and the sign of the output at init f_0 varies across seeds, so the update's direction is random."""
    n, signs = 64, set()
    for seed in range(12):
        gen = torch.Generator().manual_seed(seed)
        U, W, v = (torch.randn(n, 2, generator=gen, dtype=D), torch.randn(n, n, generator=gen, dtype=D),
                   torch.randn(n, generator=gen, dtype=D))
        params = [p.clone().requires_grad_(True) for p in (U, W, v)]
        groups = [{"lr": ETA, "eps": 0.0}, {"lr": ETA / math.sqrt(n), "eps": 0.0}, {"lr": ETA, "eps": 0.0}]
        opt = EngineOptimizer([dict(g, optimizer=ADAM, params=[p], direction="adam", betas=BETAS) for g, p in zip(groups, params)])
        h1, f0 = PROGRAM.net(*params)
        h2 = torch.tanh(W @ torch.tanh(h1) / math.sqrt(n))
        opt.zero_grad()
        (0.5 * f0 ** 2).backward()
        opt.step()
        expected = v - ETA * torch.sign(f0.detach() * h2)
        assert torch.allclose(params[2].detach(), expected, rtol=1e-12, atol=1e-12), seed
        signs.add(float(torch.sign(f0.detach())))
    assert signs == {-1.0, 1.0}, signs
