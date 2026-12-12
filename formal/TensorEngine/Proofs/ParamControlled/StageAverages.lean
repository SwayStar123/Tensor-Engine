import TensorEngine.Proofs.ParamControlled.StageGram
import TensorEngine.Proofs.ParamControlled.StageKernel

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {M : ℕ} (p : Spec M) {I : (ℕ → ℝ≥0∞) → Prop} {k : ℕ}

/-- The unrestricted noise component of the shared stage kernel. -/
lemma stageSlot_noise (hI : RateIdeal I 2) (hA : p.Global) (hk : k < p.K)
    (h : StageCvI p I k) : RowSlotCvI p I k 1 :=
  fun t => StageKernel.noiseSlot p.mat p.tr p.σ id (fun _ => p.φ) hI (fun _ => p.ψ) (p.star k)
    (fixedPrefix p k) p.K (fixedStageRegular p hA hk) (fixedAverage p hI h) t

/-- The unrestricted transpose component of the shared stage kernel. -/
lemma stageSlot_transpose (hI : RateIdeal I 2) (hA : p.Global) (hk : k < p.K)
    (h : StageCvI p I k)
    (hL : ∀ t, CvI I (fun n => Limits.weightLaw n (k+1))
      (fun n E => cholRec (cls p.mat p.tr) (stageGram p k n E) k t)
      (cholRec (cls p.mat p.tr) (gramG p.mat p.tr p.σ p.φ k (p.star k)) k t)) :
    RowSlotCvI p I k 2 :=
  fun t => StageKernel.transposeSlot p.mat p.tr p.σ id (fun _ => p.φ) hI (fun _ => p.ψ) (p.star k)
    (fixedPrefix p k) p.K (fixedStageRegular p hA hk) (fixedAverage p hI h) t hL

/-- The unrestricted stored-moment component of the shared stage kernel. -/
lemma stageSlot_moment (hI : RateIdeal I 2) (hA : p.Global) (hk : k < p.K)
    (h : StageCvI p I k) : RowSlotCvI p I k 4 :=
  fun t => StageKernel.momentSlot p.mat p.tr p.σ id (fun _ => p.φ) hI (fun _ => p.ψ) (p.star k)
    (fixedPrefix p k) p.K (fixedStageRegular p hA hk) (fixedAverage p hI h) t

end TensorEngine.Programs.GenX.ParamControlled
