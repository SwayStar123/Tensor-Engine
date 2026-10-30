/- Closeness of the executed and the ideal Adam programs, row quantity by row quantity: the setting (an instance of
   `GenX.FrozenClose`).

   On the same matrices, a row functional q is close (`CQ q`) when its values on the executed rows and on the frozen
   ideal rows are close in mean square (`GenX.RowClose`). The ideal rows obey the LLN for piecewise row functionals
   (`rowsLLN`). act' of a close pre-activation is close when act' has no atom along its limit (`CQ_dact`, from
   `NonSmooth.rowClose_expr`). The outer events are close (`close_fwd_event`, `close_bwd_event`) once the row
   coordinates they read are (`GenX.RowsLLN.outer_close`; the ideal event is the limit of the outer average by
   consistency). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Adam.IdealPW
import TensorEngine.Proofs.Programs.Adam.OuterClose

open MeasureTheory ProbabilityTheory Filter Finset Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open Stab GenX GenX.NonSmooth Limits InProb

variable (c : Cfg) (T : ℕ) (Fs Gs : OuterFns)

/-- A row functional evaluated on the executed rows and on the ideal rows. -/
abbrev eq (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : RVec (K T + 1) := fun _ Ws i => q (aA c T Ws i) (aZ c T Ws i)
abbrev iq (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : RVec (K T + 1) := fun _ Ws i => q (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)

/-- The executed and the ideal values of q are close in mean square. -/
abbrev CQ (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : Prop :=
  RowClose (fun _ Ws => aA c T Ws) (fun _ Ws => aZ c T Ws) (fun _ Ws => idA c T Fs Gs Ws) (fun _ Ws => idZ c T Fs Gs Ws) q

/-- The executed and the ideal output moments f_t. -/
def outE (t : ℕ) : RV (K T + 1) := fun n Ws =>
  (∑ l, vv c (aA c T Ws l) (aZ c T Ws l) t * c.act (h2 c (aA c T Ws l) (aZ c T Ws l) t)) / n
def outI (t : ℕ) : RV (K T + 1) := fun n Ws =>
  (∑ l, vv c (idA c T Fs Gs Ws l) (idZ c T Fs Gs Ws l) t * c.act (h2 c (idA c T Fs Gs Ws l) (idZ c T Fs Gs Ws l) t)) / n

variable {c T Fs Gs}

/-! ### Events of the two programs -/

lemma aZ_out' {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (i : Fin n) (t : ℕ) : aZ c T Ws i (3 * t + 1) = outE c T t n Ws :=
  aZ_out c T Ws i t

/-- The ideal output event is the limit output m*_(oI t) (the program is frozen). -/
lemma idZ_out {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (i : Fin n) (t : ℕ) :
    idZ c T Fs Gs Ws i (3 * t + 1) = mStar c T Fs Gs (oI t) := by
  show idealZ c Fs Gs _ _ _ = _
  rw [idealZ_eq]
  unfold evIdeal
  rw [if_neg (by omega), if_pos (by omega), show (3 * t + 1) / 3 = t by omega]

lemma aZ_fwd' {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (i : Fin n) (t : ℕ) :
    aZ c T Ws i (3 * t) = (∑ j, QF c t (rowF c t (aA c T Ws i) (aZ c T Ws i)) (rowF c t (aA c T Ws j) (aZ c T Ws j))) / n := by
  rw [aZ_fwd]
  congr 1
  refine sum_congr rfl fun j _ => ?_
  rw [sum_qW]
  unfold QF
  rw [rowF_iC]

lemma aZ_bwd' {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (j : Fin n) (t : ℕ) :
    aZ c T Ws j (3 * t + 2) = (∑ l, QG c t (rowG c t (aA c T Ws j) (aZ c T Ws j)) (rowG c t (aA c T Ws l) (aZ c T Ws l))) / n := by
  rw [aZ_bwd]
  congr 1
  refine sum_congr rfl fun l _ => ?_
  rw [sum_qW']
  unfold QG
  rw [rowG_iC]

lemma outerLim_congrF {t : ℕ} (Φ : (Fin (K T) → ℝ) → Fin (t + t + 1) → ℝ) {u u' : Fin (t + t + 1) → ℝ}
    (h : ∀ s, u (iA t s) = u' (iA t s)) :
    Outer.outerLim (stdPi (K T)) Φ (QF c t) u = Outer.outerLim (stdPi (K T)) Φ (QF c t) u' := by
  unfold Outer.outerLim; congr 1; funext ξ; exact QF_congr t h _

lemma outerLim_congrG {t : ℕ} (Φ : (Fin (K T) → ℝ) → Fin (t + t + 1) → ℝ) {u u' : Fin (t + t + 1) → ℝ}
    (h : ∀ s, u (iB t s) = u' (iB t s)) :
    Outer.outerLim (stdPi (K T)) Φ (QG c t) u = Outer.outerLim (stdPi (K T)) Φ (QG c t) u' := by
  unfold Outer.outerLim; congr 1; funext ξ; exact QG_congr t h _

lemma idZ_fwd (hcons : Consistent c T Fs Gs) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (i : Fin n) (t : ℕ) :
    idZ c T Fs Gs Ws i (3 * t) = Outer.outerLim (stdPi (K T)) (PhiF c T Fs Gs t) (QF c t)
      (rowF c t (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) := by
  show idealZ c Fs Gs _ _ _ = _
  rw [idealZ_eq]
  unfold evIdeal
  rw [if_pos (by omega), show 3 * t / 3 = t by omega, hcons.1]
  unfold Fform
  exact outerLim_congrF _ fun s => by rw [embA_iA, rowF_iA]

lemma idZ_bwd (hcons : Consistent c T Fs Gs) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (j : Fin n) (t : ℕ) :
    idZ c T Fs Gs Ws j (3 * t + 2) = Outer.outerLim (stdPi (K T)) (PhiG c T Fs Gs t) (QG c t)
      (rowG c t (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j)) := by
  show idealZ c Fs Gs _ _ _ = _
  rw [idealZ_eq]
  unfold evIdeal
  rw [if_neg (by omega), if_neg (by omega), show (3 * t + 2) / 3 = t by omega, hcons.2]
  unfold Gform
  exact outerLim_congrG _ fun s => by rw [embB_iB, rowG_iB]

/-! ### The control of the ideal side -/

section Ideal

variable {e : NonSmooth.PExpr 1} (H : PwHyp c T e Fs Gs)
include H

/-- The ideal output moment converges to its limit E[v*_t act(h2*_t)]. -/
lemma fI_lim {t : ℕ} (ht : t ≤ T) : ToConst (outI c T Fs Gs t)
    (∫ ξ, vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t)
      ∂(stdPi (K T))) :=
  (rowsLLN H).toConst_avg ((genPW_vv H ht).mul ((genPW_h2 H ht).fn H.hc.act))

/-- **act' of a close functional is close** when act' has no atom along its limit. -/
lemma CQ_dact {q : RowFn} (hq : CQ c T Fs Gs q) (hqP : GenPW c T Fs Gs q)
    (hk : e.NoKinkAtom (stdPi (K T)) fun ξ => ![q (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)]) :
    CQ c T Fs Gs fun u z => c.dact (q u z) := by
  have h := rowClose_expr H.prog (idealZ c Fs Gs) hq hqP H.he hk
  simp only [H.hde] at h
  exact h

/-! ### The outer events -/

lemma close_fwd_event (hcons : Consistent c T Fs Gs) {t : ℕ} (ht : t ≤ T)
    (hR : ∀ d : Fin (t + t + 1), CQ c T Fs Gs fun u z => rowF c t u z d) : CQ c T Fs Gs fun _ z => z (3 * t) :=
  (rowsLLN H).outer_close (genPW_rowF H ht) hR (QF_lipT H.hc t) (regular_QF H.hc t)
    (fun _ Ws i => aZ_fwd' Ws i t) fun _ Ws i => idZ_fwd hcons Ws i t

lemma close_bwd_event (hcons : Consistent c T Fs Gs) {t : ℕ} (ht : t ≤ T)
    (hR : ∀ d : Fin (t + t + 1), CQ c T Fs Gs fun u z => rowG c t u z d) :
    CQ c T Fs Gs fun _ z => z (3 * t + 2) :=
  (rowsLLN H).outer_close (genPW_rowG H ht) hR (QG_lipT H.hc t) (regular_QG H.hc t)
    (fun _ Ws i => aZ_bwd' Ws i t) fun _ Ws i => idZ_bwd hcons Ws i t

end Ideal

end TensorEngine.Programs.AdamMlp
