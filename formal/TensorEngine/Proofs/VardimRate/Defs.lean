import TensorEngine.Proofs.VardimReal.Profile

open MeasureTheory Finset
open scoped NNReal ENNReal

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [Fintype C]

/-- The smallest class width in a nonempty profile. -/
def minDim [Nonempty C] (n : C → ℕ) : ℕ := univ.inf' univ_nonempty n

/-- A finite constant for all positive profiles at the specified polynomial order. -/
def ProfileBound [Nonempty C] (s : ℕ) (bad : (C → ℕ) → ℝ≥0∞) : Prop :=
  ∃ K : ℝ≥0, ∀ n : C → ℕ, (∀ c, 0 < n c) →
    bad n ≤ (K : ℝ≥0∞) * ((minDim n : ℝ≥0∞)⁻¹) ^ s

/-- Forward orientation is required only for instructions in the executed prefix. -/
def Spec.Forward (S : Spec C) (T : ℕ) : Prop := ∀ k < T, S.tr k = false

end TensorEngine.VardimReal
