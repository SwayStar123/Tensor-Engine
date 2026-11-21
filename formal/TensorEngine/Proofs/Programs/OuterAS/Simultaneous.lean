import Mathlib.Topology.ContinuousMap.SecondCountableSpace
import TensorEngine.Proofs.Programs.Outer.Kernel
import TensorEngine.Proofs.VardimPL.Truncation

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.OuterAS

open Limits (PseudoLipschitz)

/-- P73 (6)–(7) in test form, with one extra power of growth to control the clipped tail. -/
theorem countable_weighted_tests (j : ℕ) :
    ∃ g : ℕ → (Fin j → ℝ) → ℝ, (∀ k, ∃ (A : ℝ) (a : ℕ), PseudoLipschitz (g k) A a) ∧
      ∀ (f : (Fin j → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
        ∀ ε > (0 : ℝ), ∃ k, ∀ x, |f x - g k x| ≤ ε * (1 + ‖x‖) ^ (p + 2) := by
  sorry

/-- P73 Thm 1.1(ii) uses a countable intersection to obtain one event for every PL test. -/
theorem ae_all_pl_tests {S : Type*} [MeasurableSpace S] {μ : Measure S} {j b : ℕ}
    (X : ∀ n : ℕ, S → Fin n → Fin j → ℝ) {Z : (Fin b → ℝ) → Fin j → ℝ} (hZ : Outer.CoordPL Z)
    (h : ∀ (f : (Fin j → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      ∀ᵐ ω ∂μ, Tendsto (fun n => (∑ i, f (X n ω i)) / n) atTop (𝓝 (∫ ξ, f (Z ξ) ∂stdPi b))) :
    ∀ᵐ ω ∂μ, ∀ (f : (Fin j → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      Tendsto (fun n => (∑ i, f (X n ω i)) / n) atTop (𝓝 (∫ ξ, f (Z ξ) ∂stdPi b)) := by
  sorry

end TensorEngine.Programs.OuterAS
