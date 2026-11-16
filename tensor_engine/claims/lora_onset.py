"""Finite-rank, zero-initialised factor onset."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "LoraOnset"
LEAN_IMPORTS = (
    "Mathlib.MeasureTheory.Integral.Bochner.Basic",
    "TensorEngine.Ops",
    "TensorEngine.Proofs.Gaussian.Defs",
)

LORA_GAUSSIAN_PROJECTION_LAW = Claim(
    name="lora_gaussian_projection_law",
    used_by="the fixed-rank LoRA initialization finding",
    statement=("Exact finite-width pushforward of an iid Gaussian matrix's executed linear map and squared norm. "
               "This does not identify a named chi-square law or prove nondegeneracy."),
    terms=(),
    lean_identity="""
∀ {n r : ℕ} (v : NNReal) (x : Fin n → ℝ),
  let rowLaw := Measure.pi fun _ : Fin r => gaussianReal 0 (v * ∑ j, x j ^ 2).toNNReal
  ((GaussianCond.law r n v).map (fun A => Ops.linear 1 A x) = rowLaw) ∧
  ((GaussianCond.law r n v).map (fun A => ∑ k, (Ops.linear 1 A x k) ^ 2) =
    rowLaw.map (fun u => ∑ k, u k ^ 2))
""",
)
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

LORA_STRUCTURAL_ONSET = Claim(
    name="lora_structural_onset",
    conditional_on=("a fixed-gradient recurrence (gradients not from a loss)",),
    used_by="tests/test_claims_lora_onset.py checks the same first-live steps in onset.onset",
    statement=("Two-step single-example onset for B(Ax) under the closed-form fixed-gradient SGD recurrence (gradients assumed, not derived from a loss). Nonzero x, g, Ax and learning rates make "
               "B move at step 1 and A move at step 2; degenerate data or changing loss gradients are excluded."),
    terms=(),
    lean_identity="""
∀ {n r o : ℕ} (A : Fin r → Fin n → ℝ) (B : Fin o → Fin r → ℝ)
    (x : Fin n → ℝ) (g : Fin o → ℝ) (etaA etaB : ℝ),
  B = 0 → x ≠ 0 → g ≠ 0 → (fun k => ∑ j, A k j * x j) ≠ 0 →
  0 < etaA → 0 < etaB →
  (let u := fun k => ∑ j, A k j * x j
   let gradA0 := fun k j => (∑ i, B i k * g i) * x j
   let gradB0 := fun i k => g i * u k
   let B1 := fun i k => B i k - etaB * gradB0 i k
   let A1 := fun k j => A k j - etaA * gradA0 k j
   let gradA1 := fun k j => (∑ i, B1 i k * g i) * x j
   let A2 := fun k j => A1 k j - etaA * gradA1 k j
   B1 ≠ 0 ∧ A1 = A ∧ gradA1 ≠ 0 ∧ A2 ≠ A1)
""",
)

LORA_FIXED_GRADIENT_HISTORY = Claim(
    name="lora_fixed_gradient_history",
    used_by="the fixed-rank LoRA finding",
    statement=("Exact closed form for a two-step single-example recurrence for B(Ax), starting at B=0 and assuming "
               "the displayed fixed-upstream gradient formulas. No loss derivative or changing-loss history is proved."),
    terms=(),
    lean_identity="""
∀ {n r o : ℕ} (A : Fin r → Fin n → ℝ) (x : Fin n → ℝ) (g : Fin o → ℝ)
    (rho etaA etaB : ℝ),
  let B0 := fun _ : Fin o => fun _ : Fin r => (0 : ℝ)
  let u0 := fun k => ∑ j, A k j * x j
  let gradB0 := fun i k => rho * g i * u0 k
  let gradA0 := fun k j => rho * (∑ i, B0 i k * g i) * x j
  let B1 := fun i k => B0 i k - etaB * gradB0 i k
  let A1 := fun k j => A k j - etaA * gradA0 k j
  let u1 := fun k => ∑ j, A1 k j * x j
  let gradB1 := fun i k => rho * g i * u1 k
  let gradA1 := fun k j => rho * (∑ i, B1 i k * g i) * x j
  let B2 := fun i k => B1 i k - etaB * gradB1 i k
  let A2 := fun k j => A1 k j - etaA * gradA1 k j
  let f1 := fun i => rho * ∑ k, B1 i k * u1 k
  let f2 := fun i => rho * ∑ k, B2 i k * (∑ j, A2 k j * x j)
  (∀ i, f1 i = -etaB * rho ^ 2 * g i * (∑ k, u0 k ^ 2)) ∧
  (∀ i, f2 i - f1 i = -etaB * rho ^ 2 * g i * (∑ k, u0 k ^ 2) *
    (1 + 2 * etaA * etaB * rho ^ 2 * (∑ i, g i ^ 2) * (∑ j, x j ^ 2)))
""",
)

CLAIMS = (LORA_GAUSSIAN_PROJECTION_LAW, LORA_STRUCTURAL_ONSET, LORA_FIXED_GRADIENT_HISTORY)
EXTRA_THEOREMS: tuple[str, ...] = ()

claim_exports(globals())
