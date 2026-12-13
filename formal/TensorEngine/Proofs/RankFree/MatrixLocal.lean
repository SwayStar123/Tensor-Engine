import TensorEngine.Proofs.Programs.General.Algebra
import TensorEngine.Proofs.Programs.General.X.Defs

open Finset
open scoped Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

/-- Gram–Schmidt at one use reads only the inputs in that use's class. -/
lemma gs_local_congr {n C : ℕ} (c : ℕ → Fin C) (x y : ℕ → (Fin n → ℝ)) (j : ℕ)
    (h : ∀ a ≤ j, c a = c j → x a = y a) :
    gsDir c x j = gsDir c y j ∧ gsNrm c x j = gsNrm c y j := by
  induction j using Nat.strong_induction_on with
  | h j ih =>
    have hx := h j le_rfl rfl
    have hres : gsRes c x j = gsRes c y j := by
      unfold gsRes
      rw [hx]
      congr 1
      refine sum_congr rfl fun a ha => ?_
      have hlt := mem_range.mp ha
      by_cases hc : c a = c j
      · have hd := (ih a hlt (fun b hb he => h b (hb.trans hlt.le) (he.trans hc))).1
        rw [gsCoef_of_lt c x hlt hc, gsCoef_of_lt c y hlt hc, hx, hd]
      · rw [gsCoef_of_ne c x hc, gsCoef_of_ne c y hc, zero_smul, zero_smul]
    have hn : gsNrm c x j = gsNrm c y j := by unfold gsNrm; rw [hres]
    exact ⟨by rw [gsDir_eq, gsDir_eq, hn, hres], hn⟩

variable {M n k : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap)
    (G H : Fin n → (Fin k → ℝ))

private lemma dir_eq_of_matrix_inputs {j s : ℕ} (hs : s ≤ j) (hmat : mat s = mat j)
    (hx : ∀ a ≤ j, mat a = mat j → GenX.xin X G a = GenX.xin X H a) :
    gsDir (cls mat tr) (GenX.xin X G) s = gsDir (cls mat tr) (GenX.xin X H) s :=
  (gs_local_congr (cls mat tr) _ _ s fun a ha hc =>
    hx a (ha.trans hs) (((cls_eq_iff mat tr).1 hc).1.trans hmat)).1

private lemma qd_eq_of_matrix_inputs {j s : ℕ} (hs : s ≤ j) (hmat : mat s = mat j)
    (hx : ∀ a ≤ j, mat a = mat j → GenX.xin X G a = GenX.xin X H a) :
    GenX.qd (cls mat tr) X G s = GenX.qd (cls mat tr) X H s := by
  unfold GenX.qd
  rw [dir_eq_of_matrix_inputs mat tr X G H hs hmat hx]

/-- The conditional answer for one matrix depends only on its input history. -/
lemma ansStepS_matrix_congr (e : (Fin n → ℝ))
    (hx : ∀ a ≤ k, mat a = mat k → GenX.xin X G a = GenX.xin X H a) :
    GenX.ansStepS mat tr X G e = GenX.ansStepS mat tr X H e := by
  have hn := (gs_local_congr (cls mat tr) (GenX.xin X G) (GenX.xin X H) k
    (fun a ha hc => hx a ha ((cls_eq_iff mat tr).1 hc).1)).2
  unfold GenX.ansStepS
  rw [hn]
  split_ifs
  · rfl
  · unfold GenX.projOut
    congr 1
    refine sum_congr rfl fun t _ => ?_
    split_ifs with ht
    · rw [qd_eq_of_matrix_inputs mat tr X G H t.isLt.le ((cls_eq_opp_iff mat tr).1 ht).1 hx]
    · rfl

/-- The output recursion for one matrix only uses that matrix's inputs and answers. -/
lemma newCoord_matrix_congr (a b : ℕ → (Fin n → ℝ))
    (hx : ∀ j ≤ k, mat j = mat k → GenX.xin X G j = GenX.xin X H j)
    (ha : ∀ j ≤ k, mat j = mat k → a j = b j) :
    GenX.newCoord mat tr X G a = GenX.newCoord mat tr X H b := by
  unfold GenX.newCoord
  refine sum_congr rfl fun s _ => ?_
  let c := cls mat tr
  have hsk : (s : ℕ) ≤ k := Nat.le_of_lt_succ s.isLt
  by_cases hclass : c s = c k
  · have hm : mat s = mat k := ((cls_eq_iff mat tr).1 hclass).1
    have hcoeff :
        cholRec c (GenX.empGram X G) k s = cholRec c (GenX.empGram X H) k s := by
      rw [GenX.empGram_eq_ip, GenX.empGram_eq_ip]
      rcases hsk.lt_or_eq with hlt | hEq
      · rw [← (gs_chol c (GenX.xin X G) k).1 s hlt,
          ← (gs_chol c (GenX.xin X H) k).1 s hlt,
          gsCoef_of_lt c _ hlt hclass, gsCoef_of_lt c _ hlt hclass,
          hx k le_rfl rfl, dir_eq_of_matrix_inputs mat tr X G H hsk hm hx]
      · rw [hEq, ← (gs_chol c (GenX.xin X G) k).2, ← (gs_chol c (GenX.xin X H) k).2]
        exact (gs_local_congr c _ _ k (fun j hj hc => hx j hj ((cls_eq_iff mat tr).1 hc).1)).2
    rw [hcoeff]
    congr 1
    unfold GenX.gam
    rw [ha s hsk hm]
    congr 1
    refine sum_congr rfl fun t _ => ?_
    split_ifs with ht
    · have hms : mat t = mat s := ((cls_eq_opp_iff mat tr).1 ht).1
      have hmk := hms.trans hm
      rw [ha t (t.isLt.le.trans hsk) hmk, qd_eq_of_matrix_inputs mat tr X G H hsk hm hx,
        qd_eq_of_matrix_inputs mat tr X G H (t.isLt.le.trans hsk) hmk hx]
    · rfl
  · have hlt : (s : ℕ) < k := lt_of_le_of_ne hsk (fun h => hclass (congrArg c h))
    rw [cholRec_lt_ne _ _ hlt hclass, cholRec_lt_ne _ _ hlt hclass, zero_smul, zero_smul]

end TensorEngine.Programs.RankFree
