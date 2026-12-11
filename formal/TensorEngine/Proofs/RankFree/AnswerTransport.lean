-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.AnswerDefs
import TensorEngine.Proofs.StableDegree.Moments.GVar

open Finset MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M n K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap)

lemma answer_law_eq (hX : GenX.Meas X) :
    (matsLaw M n).map (GenX.ansR mat tr X K) =
    (Limits.weightLaw n K).map (GenX.ansS mat tr X K) := by
  have h := congrArg (Measure.map Prod.fst) (GenX.resampleGen_joint mat tr X hX (n := n) K)
  rw [Measure.map_map measurable_fst (GenX.measurable_jointR mat tr X hX K),
    Measure.map_map measurable_fst (GenX.measurable_jointS mat tr X hX K)] at h
  have e : Prod.fst ∘ GenX.jointS mat tr X (M := M) (n := n) K =
      GenX.ansS mat tr X K ∘ Prod.fst := rfl
  rwa [e, ← Measure.map_map (GenX.measurable_ansS mat tr X hX K) measurable_fst,
    Measure.map_fst_prod, measure_univ, one_smul] at h

lemma answer_masked_le (hX : GenX.Meas X) {s : ℕ} (hs : s < K) (r : ℕ) :
    matsLaw M n (answerEvent (K := K) mat tr X s r) ≤
      Limits.weightLaw n K (unmaskedEvent mat tr X s r) := by
  let S : Set (Fin n → Row K) := {A | answerBound s r < mom (2 * r) (GenX.colOf A s)}
  have hS : MeasurableSet S := measurableSet_lt measurable_const
    (StableDeg.measurable_mom _ (GenX.measurable_colOf_of measurable_id s))
  change (matsLaw M n) (GenX.ansR mat tr X K ⁻¹' S) ≤ _
  rw [← Measure.map_apply (GenX.measurable_ansR mat tr X hX K) hS, answer_law_eq mat tr X hX,
    Measure.map_apply (GenX.measurable_ansS mat tr X hX K) hS]
  apply measure_mono
  intro E hE
  change answerBound s r < mom (2 * r) (GenX.colOf (GenX.ansS mat tr X K E) s) at hE
  change answerBound s r < mom (2 * r) (unmaskedAnswer mat tr X s E)
  refine hE.trans_le ?_
  let h := Nat.succ_le_of_lt hs
  have ha : initCol (StableDeg.firstCols h E) = fun (i : Fin n) (j : Fin s) => eg (E i) j := by
    funext i j
    simp only [initCol, StableDeg.firstCols, eg, dite_eq_left (j.isLt.trans hs)]
    rfl
  have hb : lastCol (StableDeg.firstCols h E) = GenX.colOf E s := by
    funext i
    simp only [lastCol, StableDeg.firstCols, GenX.colOf, dite_eq_left hs]
    rfl
  rw [StableDeg.colOf_ansS mat tr h E, ha, hb]
  unfold unmaskedAnswer GenX.ansStepS
  split_ifs
  · cases r with
    | zero => simp [mom]
    | succ r =>
      rw [StableDeg.mom_zero_of_ne (by omega)]
      exact StableDeg.mom_nonneg _ _
  · rfl

end TensorEngine.Programs.RankFree
