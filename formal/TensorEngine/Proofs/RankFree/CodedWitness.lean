import TensorEngine.Proofs.RankFree.LocalLip

open MeasureTheory Filter
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

/-- One-sided Lipschitzness in the scalar argument at its center, not on pairs in its neighborhood. -/
def LipschitzAtCenter {k l : ℕ} (f : Kernel k l) (θ₀ : Row l) : Prop :=
  ∃ ρ > 0, ∃ C ≥ 0, ∀ u θ, ‖θ - θ₀‖ ≤ ρ → |f (u, θ) - f (u, θ₀)| ≤ C * ‖θ - θ₀‖

/-- T2-G, nine MatMuls (source indices 0–8): pointwise-at-center scalar control does not suffice. -/
lemma coded_witness :
    ∃ P : Program 7 9 3,
      P.stage 0 = 1 ∧ P.stage 1 = 8 ∧ P.stage 2 = 8 ∧
      (∀ k < 9, Continuous (P.φ k) ∧
        (∀ u v θ, |P.φ k (u, θ) - P.φ k (v, θ)| ≤ 2 * ‖u - v‖) ∧
        LipschitzAtCenter (P.φ k) (fun l => P.star k l) ∧
        Growth 0 (P.φ k) (fun l => P.star k l)) ∧
      P.scalarCont (fun l => if l = 0 then 1 else 0) ∧ P.scalarCv Rate.FastRate 9 ∧
      ∃ c₀ > (0 : ℝ≥0∞), ∃ c₁ > (0 : ℝ), ∀ᶠ n in atTop,
        c₀ ≤ matsLaw 7 n {W | c₁ * (n : ℝ) ^ (1 / 5 : ℝ) ≤
          mom 4 (GenX.colOf (P.rows 9 n W) 8)} := by
  sorry

end TensorEngine.Programs.RankFree
