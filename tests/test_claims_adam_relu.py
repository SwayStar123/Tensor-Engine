"""Area AdamRelu (tensor_engine/claims/adam_relu.py): T executed muP Adam steps of the relu MLP with an n x n hidden
matrix (act = relu, act' = 1[x > 0], torch's backward).

Network x -> <v, relu(W relu(U x)/sqrt(n))>_n (readout multiplier 1/n), logistic loss, trained on x0 = (1, 0) by the
shipped `EngineOptimizer` Adam (lr eta, eps eps0/n on U and v; lr eta/sqrt(n), eps eps0/(n sqrt(n)) on W), float64.
  * the executed program (`Programs.AdamMlp.Xexec` with `AdamRelu.rcfg`, transcribed: G-vars by the executed op,
    events = exact outer averages over the n rows) equals the shipped optimizer's run at finite width;
  * the engine's muP Adam rules for mlp(depth=2, relu) are this network in another gauge;
  * the limit claims are Lean-proved (the relu batch limit at B = d = 1); their Monte Carlo checks are not kept.
"""
from __future__ import annotations

import torch

from tensor_engine.claims import (ADAM_RELU_NULL_H2, ADAM_RELU_OUTER_PAIR, ADAM_RELU_T_STEPS_LIMIT,
                                  ADAM_RELU_T_STEPS_LIMIT_BETA0, ADAM_RELU_LOGISTIC_BETA0, ADAM_RELU_NULL_H1,
                                  ADAM_RELU_T_STEPS_LIMIT_MOMENTUM, ADAM_RELU_LOGISTIC, ADAM_RELU_SQUARED)

from .adam_programs import D, SingleInputMlp


PROGRAM = SingleInputMlp("relu")


def test_claims_have_no_exponent_reading():
    for claim in (ADAM_RELU_OUTER_PAIR, ADAM_RELU_NULL_H2, ADAM_RELU_T_STEPS_LIMIT,
                  ADAM_RELU_T_STEPS_LIMIT_BETA0, ADAM_RELU_LOGISTIC_BETA0, ADAM_RELU_NULL_H1,
                  ADAM_RELU_T_STEPS_LIMIT_MOMENTUM, ADAM_RELU_LOGISTIC, ADAM_RELU_SQUARED):
        assert claim.terms == () and claim.lean_scaling is None


def test_squared_claim_is_the_one_step_nonzero_target_case():
    """`adam_relu_squared` is stated at T = 1 with the squared loss ℓ' = f − y and the hypothesis y ≠ 0 (its identity
    binds T, the loss and y; the T ≥ 2 case is not claimed)."""
    identity = " ".join(ADAM_RELU_SQUARED.lean_identity.split())
    assert identity.startswith("∀ (y η β₁ β₂ ε : ℝ), y ≠ 0 → ")
    assert "let T := 1 " in identity and "(fun f => f - y)" in identity


def test_executed_program_is_the_shipped_adam_run():
    """the executed program: the program's moments f_t, rows h1_t and v_t are the shipped optimizer's run."""
    PROGRAM.check_executed_program_is_the_shipped_run()


def test_engine_adam_rules_are_this_network():
    """The engine's μP Adam rules for mlp(depth=2) (W_in: lr Θ(1), eps ∝ 1/n; W_h1: init n^-1/2, lr ∝ 1/n,
    eps ∝ 1/n; W_out: init 1/n, lr ∝ 1/n, eps Θ(1)) rendered in their gauge run the same steps."""
    PROGRAM.check_engine_rules_are_this_network()


def test_torch_relu_autograd_is_zero_at_zero():
    """relu'(0) = 0 (`NonSmooth.heav`) is a definition matching torch's convention: autograd of relu at 0 gives 0."""
    x = torch.tensor([0.0, 1.0, -1.0], dtype=D, requires_grad=True)
    torch.relu(x).sum().backward()
    assert x.grad.tolist() == [0.0, 1.0, 0.0]
