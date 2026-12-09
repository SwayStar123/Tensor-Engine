import TensorEngine.Proofs.ProgramsAS.Coupling

/-! P444 T1(c): for fixed marginals, a.s. convergence to moving centres under every coupling, under the product
    coupling, and complete convergence are the same condition. -/

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsModes

universe u

variable {A : ℕ → Type u} [∀ m, MeasurableSpace (A m)]

/-- A.s. convergence of `X m - ℓ m` to 0 under every coupling of the marginals `μ m` on a space of universe u. -/
def EveryCouplingAS (μ : ∀ m, Measure (A m)) (X : ∀ m, A m → ℝ) (ℓ : ℕ → ℝ) : Prop :=
  ∀ {Ω : Type u} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ m, Ω → A m), (∀ m, Measurable (W m)) →
    (∀ m, P.map (W m) = μ m) → ∀ᵐ ω ∂P, Tendsto (fun m => X m (W m ω) - ℓ m) atTop (𝓝 0)

/-- Every coupling ⇔ the product coupling ⇔ complete convergence (first and second Borel–Cantelli). -/
theorem every_coupling_equivalence (μ : ∀ m, Measure (A m)) [∀ m, IsProbabilityMeasure (μ m)]
    {X : ∀ m, A m → ℝ} (hX : ∀ m, Measurable (X m)) (ℓ : ℕ → ℝ) :
    (EveryCouplingAS μ X ℓ ↔
      ∀ᵐ ω ∂Measure.infinitePi μ, Tendsto (fun m => X m (ω m) - ℓ m) atTop (𝓝 0)) ∧
    (EveryCouplingAS μ X ℓ ↔ ∀ ε > 0, ∑' m, μ m {a | ε ≤ |X m a - ℓ m|} ≠ ∞) := by
  sorry

#print axioms every_coupling_equivalence

end TensorEngine.ProgramsModes
