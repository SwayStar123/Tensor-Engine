"""Finite-rank, zero-initialised factor onset and its width-exponent algebra."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "LoraOnset"

LORA_STRUCTURAL_ONSET = Claim(
    name="lora_structural_onset",
    used_by=("tests/test_claims_lora_onset.py ties the exact first-live steps to onset.onset on the "
             "executed lora_block graph"),
    statement=("Exact finite-dimensional statement for an adapter B(Ax), before any probabilistic limit. "
               "For arbitrary x, upstream g and A, with B=0, the chain-rule expression for A's gradient is zero "
               "and B's is g_i (Ax)_k. If both that outer product and the next A-gradient are nonzero, any update "
               "map that maps zero exactly to zero and nonzero to nonzero gives B onset 1 and A onset 2. The "
               "nonzero hypotheses can fail by cancellation or degenerate data; Gaussian initialization alone "
               "does not establish them for a training loss."),
    terms=(),
    lean_identity="""
∀ {n r o : ℕ} (A : Fin r → Fin n → ℝ) (B : Fin o → Fin r → ℝ)
    (x : Fin n → ℝ) (g : Fin o → ℝ),
  B = 0 →
  (let u := fun k => ∑ j, A k j * x j
   let gradA := fun k j => (∑ i, B i k * g i) * x j
   let gradB := fun i k => g i * u k
   gradA = 0 ∧ gradB = fun i k => g i * (∑ j, A k j * x j))
""",
)

LORA_TWO_STEP_ORDERS = Claim(
    name="lora_two_step_orders",
    used_by=("tests/test_claims_lora_onset.py compares the two formulas with onset.orders for both SGD and Adam "
             "on lora_block; these are exponent identities, not a proof of the transient propagation-share model"),
    statement=("Closed-form exponent algebra for fixed rank r. If A entries have order n^-s, A and B learning-rate "
               "multipliers have orders n^-a and n^-b, then the step-1 adapter-output order is "
               "e1 = 1/2-s-b and the newly built step-2 order is e2 = 1-a-b. The theorem also records that squared "
               "nonzero amplitudes c1 and c2 are positive. It does not prove finite-width second moments, a Gaussian "
               "law, or that real SGD/Adam histories meet the noncancellation and Adam sign/epsilon regimes."),
    terms=(),
    lean_identity="""
∀ (s a b c1 c2 : ℝ), c1 ≠ 0 → c2 ≠ 0 →
  (1 / 2 - s - b = -(s + b - 1 / 2)) ∧
  (1 - a - b = -(a + b - 1)) ∧ 0 < c1 ^ 2 ∧ 0 < c2 ^ 2
""",
)

CLAIMS = (LORA_STRUCTURAL_ONSET, LORA_TWO_STEP_ORDERS)
EXTRA_THEOREMS: tuple[str, ...] = ()

claim_exports(globals())
