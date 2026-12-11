-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.StageGram

open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate

variable {M : ℕ} (p : Spec M) {I : (ℕ → ℝ≥0∞) → Prop} {k : ℕ}

/-- Centering the last independent Gaussian coordinate gives the noise cross term. -/
lemma stageSlot_noise (hI : RateIdeal I 2) (hA : p.Global) (hk : k < p.K)
    (h : StageCvI p I k) : RowSlotCvI p I k 1 := by
  sorry

/-- Combine the transpose cross-averages with the convergent Cholesky coefficients. -/
lemma stageSlot_transpose (hI : RateIdeal I 2) (hA : p.Global) (hk : k < p.K)
    (h : StageCvI p I k)
    (hL : ∀ t, CvI I (fun n => Limits.weightLaw n (k+1))
      (fun n E => cholRec (cls p.mat p.tr) (stageGram p k n E) k t)
      (cholRec (cls p.mat p.tr) (gramG p.mat p.tr p.σ p.φ k (p.star k)) k t)) :
    RowSlotCvI p I k 2 := by
  sorry

/-- The regular LLN gives convergence of the new stored moment. -/
lemma stageSlot_moment (hI : RateIdeal I 2) (hA : p.Global) (hk : k < p.K)
    (h : StageCvI p I k) : RowSlotCvI p I k 4 := by
  sorry

end TensorEngine.Programs.GenX.ParamControlled
