import TensorEngine.Proofs.Programs.NoRank.ZdotSplit
import TensorEngine.Proofs.RankFree.SinglePivotDefs
import TensorEngine.Proofs.StableDegree.Moments.GVar

open Finset MeasureTheory ProbabilityTheory
open scoped Classical ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

private def insertColumn {n k : ℕ} (t : Fin (k + 1)) (q : (Fin n → Row k) × Row n) :
    Fin n → Row (k + 1) := fun i => t.insertNth (α := fun _ => ℝ) (q.2 i) (q.1 i)

private lemma measurePreserving_insertColumn {n k : ℕ} (t : Fin (k + 1)) :
    MeasurePreserving (insertColumn (n := n) t) ((Limits.weightLaw n k).prod (stdPi n))
      (Limits.weightLaw n (k + 1)) := by
  have h1 := (measurePreserving_arrowProdEquivProdArrow (Fin k → ℝ) ℝ (Fin n)
    (fun _ => stdPi k) (fun _ => gaussianReal 0 1)).symm
  have hrow := (measurePreserving_piFinSuccAbove (α := fun _ => ℝ) (fun _ => gaussianReal 0 1) t).symm.comp
    (Measure.measurePreserving_swap (μ := stdPi k) (ν := gaussianReal 0 1))
  have h2 := measurePreserving_pi (fun _ : Fin n => (stdPi k).prod (gaussianReal 0 1))
    (fun _ : Fin n => stdPi (k + 1)) (fun _ => hrow)
  have he : (fun q : Row k × ℝ => (MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) t).symm (q.2, q.1)) =
      fun q : Row k × ℝ => t.insertNth (α := fun _ => ℝ) q.2 q.1 := by
    funext q
    simp only [MeasurableEquiv.piFinSuccAbove_symm_apply, Fin.insertNthEquiv, Equiv.coe_fn_mk]
  have hf : (fun (q : (Fin n → Row k) × Row n) i =>
      (MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) t).symm (q.2 i, q.1 i)) =
      insertColumn t := by
    funext q i
    exact congrFun he (q.1 i, q.2 i)
  exact hf ▸ h2.comp h1

/-- A bounded direction omitting a column gives a Gaussian tail bound for their scalar product. -/
lemma omitted_column_dot_tail {n k t : ℕ} (ht : t < k)
    (u : (Fin n → Row k) → Row n) (hu : OmitsColumn t u)
    (hnorm : ∀ E, dot (u E) (u E) ≤ 1) {R : ℝ} (hR : 0 ≤ R) :
    Limits.weightLaw n k {E | R ≤ |dot (u E) (GenX.colOf E t)|} ≤
      2 * ENNReal.ofReal (Real.exp (-(R ^ 2) / 2)) := by
  cases k with
  | zero => omega
  | succ k =>
    let j : Fin (k + 1) := ⟨t, ht⟩
    let S : Set (Fin n → Row (k + 1)) := {E | R ≤ |dot (u E) (GenX.colOf E t)|}
    have hS : MeasurableSet S :=
      measurableSet_le measurable_const (GenX.measurable_dot_of hu.1
        (GenX.measurable_colOf_of measurable_id t)).abs
    have hm := measurePreserving_insertColumn (n := n) j
    change Limits.weightLaw n (k + 1) S ≤ _
    rw [← hm.map_eq, Measure.map_apply hm.measurable hS,
      Measure.prod_apply (hm.measurable hS)]
    refine (lintegral_mono (g := fun _ => 2 * ENNReal.ofReal (Real.exp (-(R ^ 2) / 2))) ?_).trans ?_
    · intro G
      let a := u (insertColumn j (G, 0))
      have he : Prod.mk G ⁻¹' (insertColumn j ⁻¹' S) = {z : Row n | R ≤ |dot a z|} := by
        ext z
        have hu' : u (insertColumn j (G, z)) = a := by
          apply hu.2
          intro i l hl
          obtain ⟨m, rfl⟩ := Fin.exists_succAbove_eq (show l ≠ j from fun h => hl (congrArg Fin.val h))
          simp only [insertColumn, Fin.insertNth_apply_succAbove]
        have hz : GenX.colOf (insertColumn j (G, z)) t = z := by
          funext i
          simp only [GenX.colOf, dite_eq_left ht]
          change j.insertNth (α := fun _ => ℝ) (z i) (G i) j = z i
          exact Fin.insertNth_apply_same _ _ _
        change (R ≤ |dot (u (insertColumn j (G, z))) (GenX.colOf (insertColumn j (G, z)) t)|) ↔ _
        rw [hu', hz]
        rfl
      change (stdPi n) (Prod.mk G ⁻¹' (insertColumn j ⁻¹' S)) ≤ _
      rw [he]
      exact StableDeg.stdPi_dot_tail _ (hnorm _) hR
    · simp

variable {M n k : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap)
    (G : Fin n → Row k) (c : Fin (2 * M)) (t : ℕ)

lemma projOut_dot_comm (v w : Row n) :
    dot (GenX.projOut mat tr X G c t v) w = dot v (GenX.projOut mat tr X G c t w) := by
  let q := GenX.qd (cls mat tr) X G
  conv_lhs => rw [GenX.projOut]
  conv_rhs => rw [GenX.projOut]
  rw [GenX.dot_comm _ w, GenX.dot_sub_right, GenX.dot_sub_right, GenX.dot_comm w v]
  congr 1
  rw [GenX.dot_comm w, GenX.dot_comm v, GenX.dot_sum_left, GenX.dot_sum_left]
  refine Finset.sum_congr rfl fun j _ => ?_
  split_ifs
  · rw [GenX.dot_smul_left, GenX.dot_smul_left, mul_comm]
  · simp [dot]

lemma projOut_dot_self_le (v : Row n) :
    dot (GenX.projOut mat tr X G c t v) (GenX.projOut mat tr X G c t v) ≤ dot v v := by
  let q := GenX.qd (cls mat tr) X G
  let p := GenX.projOut mat tr X G c t v
  let w : Row n := ∑ s : Fin t, if cls mat tr s = c then dot (q s) v • q s else 0
  have hp : v = p + w := by
    change v = (v - w) + w
    abel
  have hw : dot w p = 0 := by
    rw [GenX.dot_sum_left]
    apply Finset.sum_eq_zero
    intro s _
    split_ifs with hs
    · rw [GenX.dot_smul_left, GenX.dot_comm (q s) p,
        GenX.dot_projOut_qd mat tr X G c s.isLt hs, mul_zero]
    · simp [dot]
  have hw0 : 0 ≤ dot w w := by
    unfold dot
    exact Finset.sum_nonneg fun i _ => mul_self_nonneg (w i)
  have hpw : dot p w = 0 := (GenX.dot_comm p w).trans hw
  have hsplit : dot (p + w) (p + w) = dot p p + dot w w := by
    rw [GenX.dot_add_left, GenX.dot_comm p (p + w), GenX.dot_comm w (p + w), GenX.dot_add_left,
      GenX.dot_add_left, hw, hpw, zero_add, add_zero]
  change dot p p ≤ dot v v
  rw [hp, hsplit]
  exact le_add_of_nonneg_right hw0

end TensorEngine.Programs.RankFree
