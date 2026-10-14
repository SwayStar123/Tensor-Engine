/- The part of `Proofs/RuleCheck/LinkNorm.lean` with the results that use proven claims. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Norm

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

theorem ms_rmsnorm_le_one (n : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (x : Fin n → ℝ) :
    Ops.meanSquare n (Ops.rmsnorm eps x) ≤ 1 := by
  have h := (rms_norm_output_identity_holds n eps 1 x heps).2
  have hgn : Ops.rmsnormGain eps (fun _ => (1 : ℝ)) x = Ops.rmsnorm eps x := by funext i; simp [Ops.rmsnormGain]
  rw [hgn] at h; simpa using h

end TensorEngine.Rules
