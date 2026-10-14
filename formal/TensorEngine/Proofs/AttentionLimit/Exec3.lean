/- The T-step program is T executed SGD steps (part 2): the evaluated forms, the executed state and its invariant. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.Exec2
import TensorEngine.Proofs.AttentionLimit.Net

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

open GenX

variable {S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) {n : ℕ}
  (Ws : Idx (nMat (numbering S d T) 4) n → ℝ)

/-! ### The evaluated forms -/

section Forms

variable (t : Fin (T + 1)) (i : Fin n)

lemma evA_Q (p : Fin S) :
    evA x η dl Ws ((sdA x η dl Ws t).Q p) i
      = rwA x η dl Ws i ((numbering S d T).idx (Tag.fq p))
        - η * ∑ r : Fin t.val, ∑ p' : Fin S, mtA x η dl Ws (Tag.gh p' p)
            * evA x η dl Ws ((sdA x η dl Ws (stp t r)).gQ p') i := by
  unfold sdA
  rw [sdF_Q]
  unfold qF
  simp only [bs, evG_sub, evG_smul, evG_sum, evG_single]

lemma evA_K (p : Fin S) :
    evA x η dl Ws ((sdA x η dl Ws t).K p) i
      = rwA x η dl Ws i ((numbering S d T).idx (Tag.fk p))
        - η * ∑ r : Fin t.val, ∑ p' : Fin S, mtA x η dl Ws (Tag.gh p' p)
            * evA x η dl Ws ((sdA x η dl Ws (stp t r)).gK p') i := by
  unfold sdA
  rw [sdF_K]
  unfold kF
  simp only [bs, evG_sub, evG_smul, evG_sum, evG_single]

lemma evA_V (p : Fin S) :
    evA x η dl Ws ((sdA x η dl Ws t).V p) i
      = rwA x η dl Ws i ((numbering S d T).idx (Tag.fv p))
        - η * ∑ r : Fin t.val, ∑ p' : Fin S, mtA x η dl Ws (Tag.gh p' p)
            * evA x η dl Ws ((sdA x η dl Ws (stp t r)).gV p') i := by
  unfold sdA
  rw [sdF_V]
  unfold vvF
  simp only [bs, evG_sub, evG_smul, evG_sum, evG_single]

lemma evA_A (p : Fin S) :
    evA x η dl Ws ((sdA x η dl Ws t).A p) i
      = ∑ q, pw (mtA x η dl Ws) t p q * evA x η dl Ws ((sdA x η dl Ws t).V q) i := by
  unfold sdA
  rw [sdF_A]
  unfold aF
  simp only [evG_sum, evG_smul]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [sdF_V]

lemma evA_Y (p : Fin S) :
    evA x η dl Ws ((sdA x η dl Ws t).Y p) i
      = rwA x η dl Ws i ((numbering S d T).idx (Tag.fo t p))
        - η * ∑ r : Fin t.val, ∑ p' : Fin S, mtA x η dl Ws (Tag.aa t (stp t r) p' p)
            * evA x η dl Ws ((sdA x η dl Ws (stp t r)).gy p') i := by
  unfold sdA
  rw [sdF_Y]
  unfold yF
  simp only [bs, evG_sub, evG_smul, evG_sum, evG_single]

lemma evA_v :
    evA x η dl Ws ((sdA x η dl Ws t).v) i
      = rwA x η dl Ws i ((numbering S d T).idx Tag.rd)
        - η * ∑ r : Fin t.val, ∑ p' : Fin S, dl p' (mtA x η dl Ws (Tag.fm (stp t r) p'))
            * evA x η dl Ws ((sdA x η dl Ws (stp t r)).Y p') i := by
  unfold sdA
  rw [sdF_v]
  unfold rdF
  simp only [bs, evG_sub, evG_smul, evG_sum, evG_single]

lemma evA_gy (p : Fin S) :
    evA x η dl Ws ((sdA x η dl Ws t).gy p) i
      = dl p (mtA x η dl Ws (Tag.fm t p)) * evA x η dl Ws ((sdA x η dl Ws t).v) i := by
  unfold sdA
  rw [sdF_gy, sdF_v]
  unfold gyF
  simp only [evG_smul]

lemma evA_gA (p : Fin S) :
    evA x η dl Ws ((sdA x η dl Ws t).gA p) i
      = rwA x η dl Ws i ((numbering S d T).idx (Tag.bo t p))
        - η * ∑ r : Fin t.val, ∑ p' : Fin S, mtA x η dl Ws (Tag.yy t (stp t r) p' p)
            * evA x η dl Ws ((sdA x η dl Ws (stp t r)).A p') i := by
  unfold sdA
  rw [sdF_gA]
  unfold gAF
  simp only [bs, evG_sub, evG_smul, evG_sum, evG_single]

lemma evA_gV (q : Fin S) :
    evA x η dl Ws ((sdA x η dl Ws t).gV q) i
      = ∑ p, pw (mtA x η dl Ws) t p q * evA x η dl Ws ((sdA x η dl Ws t).gA p) i := by
  unfold sdA
  rw [sdF_gV]
  unfold gVF
  simp only [evG_sum, evG_smul]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [sdF_gA]

lemma evA_gQ (p : Fin S) :
    evA x η dl Ws ((sdA x η dl Ws t).gQ p) i
      = ∑ q, dSF (mtA x η dl Ws) t p q * evA x η dl Ws ((sdA x η dl Ws t).K q) i := by
  unfold sdA
  rw [sdF_gQ]
  unfold gQF
  simp only [evG_sum, evG_smul]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [sdF_K]

lemma evA_gK (q : Fin S) :
    evA x η dl Ws ((sdA x η dl Ws t).gK q) i
      = ∑ p, dSF (mtA x η dl Ws) t p q * evA x η dl Ws ((sdA x η dl Ws t).Q p) i := by
  unfold sdA
  rw [sdF_gK]
  unfold gKF
  simp only [evG_sum, evG_smul]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [sdF_Q]

end Forms

/-! ### The executed state and its invariant -/

/-- The executed weights after t SGD steps, starting from the program's arrays. -/
def exSt : ℕ → NW n
  | 0 => ⟨wsMat Ws 0, wsMat Ws 1, wsMat Ws 2, wsMat Ws 3, fun i => rwA x η dl Ws i ((numbering S d T).idx Tag.rd)⟩
  | t + 1 => nStep dl η (exSt t) (Htok x η dl Ws)

/-- Outer-product form of the weights after t steps. -/
def Inv (t : Fin (T + 1)) : Prop :=
  (∀ i, (exSt x η dl Ws t.val).v i = evA x η dl Ws ((sdA x η dl Ws t).v) i) ∧
  (∀ i j, (exSt x η dl Ws t.val).WQ i j = wsMat Ws 0 i j
    - η * ∑ r : Fin t.val, ∑ p' : Fin S, evA x η dl Ws ((sdA x η dl Ws (stp t r)).gQ p') i
        * Htok x η dl Ws p' j * (1 / Real.sqrt n)) ∧
  (∀ i j, (exSt x η dl Ws t.val).WK i j = wsMat Ws 1 i j
    - η * ∑ r : Fin t.val, ∑ p' : Fin S, evA x η dl Ws ((sdA x η dl Ws (stp t r)).gK p') i
        * Htok x η dl Ws p' j * (1 / Real.sqrt n)) ∧
  (∀ i j, (exSt x η dl Ws t.val).WV i j = wsMat Ws 2 i j
    - η * ∑ r : Fin t.val, ∑ p' : Fin S, evA x η dl Ws ((sdA x η dl Ws (stp t r)).gV p') i
        * Htok x η dl Ws p' j * (1 / Real.sqrt n)) ∧
  (∀ i j, (exSt x η dl Ws t.val).WO i j = wsMat Ws 3 i j
    - η * ∑ r : Fin t.val, ∑ p' : Fin S, evA x η dl Ws ((sdA x η dl Ws (stp t r)).gy p') i
        * evA x η dl Ws ((sdA x η dl Ws (stp t r)).A p') j * (1 / Real.sqrt n))

lemma inv_zero (t : Fin (T + 1)) (ht : t.val = 0) : Inv x η dl Ws t := by
  haveI : IsEmpty (Fin t.val) := ⟨fun r => by have := r.isLt; omega⟩
  refine ⟨fun i => ?_, fun i j => ?_, fun i j => ?_, fun i j => ?_, fun i j => ?_⟩
  · rw [evA_v]
    simp [exSt, ht]
  all_goals
    simp [exSt, ht]

end TensorEngine.Programs.AttnNet
