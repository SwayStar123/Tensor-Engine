-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.AnswerDefs

open Finset MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M n K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap)

lemma answer_masked_le (hX : GenX.Meas X) {s : ℕ} (hs : s < K) (r : ℕ) :
    matsLaw M n (answerEvent (K := K) mat tr X s r) ≤
      Limits.weightLaw n K (unmaskedEvent mat tr X s r) := by
  sorry

end TensorEngine.Programs.RankFree
