/- Closeness of the executed and the ideal batch Adam programs, row quantity by row quantity: the setting (an
   instance of `GenX.FrozenClose`, as `AdamMlp.CloseBase`).

   `CQ q`: q is close on the executed and the frozen ideal rows (`GenX.RowClose`). The ideal rows obey the LLN for
   piecewise row functionals (`rowsLLN`). act' of a close pre-activation is close when act' has no atom along its
   limit (`CQ_dact`, from `NonSmooth.rowClose_expr`). The outer events are close (`close_fwd_event`,
   `close_bwd_event`) once the row coordinates they read are (`GenX.RowsLLN.outer_close`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AdamBatch.Exec
import TensorEngine.Proofs.AdamBatch.IdealPW

open MeasureTheory ProbabilityTheory Filter Finset Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open Stab GenX GenX.NonSmooth Limits InProb

variable {d : ℕ} (c : Cfg d) (T : ℕ) (Fs Gs : OuterFns c.B)

/-- A row functional evaluated on the executed rows and on the ideal rows. -/
abbrev eq (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : RVec (K c.B d T + 1) := fun _ Ws i => q (aA c T Ws i) (aZ c T Ws i)
abbrev iq (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : RVec (K c.B d T + 1) :=
  fun _ Ws i => q (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)

/-- The executed and the ideal values of q are close in mean square. -/
abbrev CQ (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : Prop :=
  RowClose (fun _ Ws => aA c T Ws) (fun _ Ws => aZ c T Ws) (fun _ Ws => idA c T Fs Gs Ws) (fun _ Ws => idZ c T Fs Gs Ws) q

/-- The executed and the ideal output moments f_(t,b). -/
def outE (t b : ℕ) : RV (K c.B d T + 1) := fun n Ws =>
  (∑ l, vv c (aA c T Ws l) (aZ c T Ws l) t * c.act (h2 c (aA c T Ws l) (aZ c T Ws l) t b)) / n
def outI (t b : ℕ) : RV (K c.B d T + 1) := fun n Ws =>
  (∑ l, vv c (idA c T Fs Gs Ws l) (idZ c T Fs Gs Ws l) t
    * c.act (h2 c (idA c T Fs Gs Ws l) (idZ c T Fs Gs Ws l) t b)) / n

variable {c T Fs Gs}

/-! ### Events of the two programs -/

lemma aZ_out' {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ) (i : Fin n) {t b : ℕ} (hb : b < c.B) :
    aZ c T Ws i (eO c.B t b) = outE c T t b n Ws :=
  aZ_out c T Ws i hb

/-- The ideal output event is the limit output m*_(oI t b) (the program is frozen). -/
lemma idZ_out {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ) (i : Fin n) {t b : ℕ} (hb : b < c.B) :
    idZ c T Fs Gs Ws i (eO c.B t b) = mStar c T Fs Gs (oI c.B d t b) :=
  idealZ_eO _ _ hb

lemma aZ_fwd' {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ) (i : Fin n) {t b : ℕ} (hb : b < c.B) :
    aZ c T Ws i (eF c.B t b) = (∑ j, QF c t (rowF c t b (aA c T Ws i) (aZ c T Ws i))
      (rowF c t b (aA c T Ws j) (aZ c T Ws j))) / n := by
  rw [aZ_fwd c T Ws i hb]
  congr 1
  refine sum_congr rfl fun j _ => ?_
  rw [sum_qW]
  unfold QF
  rw [rowF_iC]

lemma aZ_bwd' {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ) (j : Fin n) {t b : ℕ} (hb : b < c.B) :
    aZ c T Ws j (eB c.B t b) = (∑ l, QG c t (rowG c t b (aA c T Ws j) (aZ c T Ws j))
      (rowG c t b (aA c T Ws l) (aZ c T Ws l))) / n := by
  rw [aZ_bwd c T Ws j hb]
  congr 1
  refine sum_congr rfl fun l _ => ?_
  rw [sum_qW' (b := b)]
  unfold QG
  rw [rowG_iC, pairP_swap]

lemma outerLim_congrF {t : ℕ} (Φ : (Fin (K c.B d T) → ℝ) → Fin (t * c.B + t * c.B + 1) → ℝ)
    {u u' : Fin (t * c.B + t * c.B + 1) → ℝ} (h : ∀ s b', u (iA c.B t s b') = u' (iA c.B t s b')) :
    Outer.outerLim (stdPi (K c.B d T)) Φ (QF c t) u = Outer.outerLim (stdPi (K c.B d T)) Φ (QF c t) u' := by
  unfold Outer.outerLim; congr 1; funext ξ; exact QF_congr t h _

lemma outerLim_congrG {t : ℕ} (Φ : (Fin (K c.B d T) → ℝ) → Fin (t * c.B + t * c.B + 1) → ℝ)
    {u u' : Fin (t * c.B + t * c.B + 1) → ℝ} (h : ∀ s b', u (iB c.B t s b') = u' (iB c.B t s b')) :
    Outer.outerLim (stdPi (K c.B d T)) Φ (QG c t) u = Outer.outerLim (stdPi (K c.B d T)) Φ (QG c t) u' := by
  unfold Outer.outerLim; congr 1; funext ξ; exact QG_congr t h _

lemma histD_iA (u z : ℕ → ℝ) (t : ℕ) (s : Fin t) (b' : Fin c.B) :
    histD c u z t ⟨s * c.B + b', by have := slot_lt (B := c.B) (r := s) (t := t) (b := b') s.isLt b'.isLt; omega⟩
      = dd c u z s b' := by
  unfold histD
  simp only [slot_div b'.isLt, slot_mod b'.isLt]

lemma histX_iB (u z : ℕ → ℝ) (t : ℕ) (s : Fin t) (b' : Fin c.B) :
    histX c u z t ⟨s * c.B + b', by have := slot_lt (B := c.B) (r := s) (t := t) (b := b') s.isLt b'.isLt; omega⟩
      = x1 c u z s b' := by
  unfold histX
  simp only [slot_div b'.isLt, slot_mod b'.isLt]

lemma idZ_fwd (hcons : Consistent c T Fs Gs) {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ) (i : Fin n) {t b : ℕ}
    (hb : b < c.B) :
    idZ c T Fs Gs Ws i (eF c.B t b) = Outer.outerLim (stdPi (K c.B d T)) (PhiF c T Fs Gs t b) (QF c t)
      (rowF c t b (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) := by
  show idealZ c Fs Gs _ _ _ = _
  rw [idealZ_eq]
  unfold evIdeal
  rw [if_pos (by unfold eF; omega), show eF c.B t b / 3 = t * c.B + b by unfold eF; omega, tOf_slot hb, bOf_slot hb,
    hcons.1 t b hb]
  unfold Fform
  exact outerLim_congrF _ fun s b' => by rw [embA_iA, histD_iA, rowF_iA]

lemma idZ_bwd (hcons : Consistent c T Fs Gs) {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ) (j : Fin n) {t b : ℕ}
    (hb : b < c.B) :
    idZ c T Fs Gs Ws j (eB c.B t b) = Outer.outerLim (stdPi (K c.B d T)) (PhiG c T Fs Gs t b) (QG c t)
      (rowG c t b (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j)) := by
  show idealZ c Fs Gs _ _ _ = _
  rw [idealZ_eq]
  unfold evIdeal
  rw [if_neg (by unfold eB; omega), if_neg (by unfold eB; omega),
    show eB c.B t b / 3 = t * c.B + b by unfold eB; omega, tOf_slot hb, bOf_slot hb, hcons.2 t b hb]
  unfold Gform
  exact outerLim_congrG _ fun s b' => by rw [embB_iB, histX_iB, rowG_iB]

/-! ### The control of the ideal side -/

section Ideal

variable {e : NonSmooth.PExpr 1} (H : PwHyp c T e Fs Gs)
include H

/-- The ideal output moment converges to its limit E[v*_t act(h2*_(t,b))]. -/
lemma fI_lim {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) : ToConst (outI c T Fs Gs t b)
    (∫ ξ, vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t
      * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t b) ∂(stdPi (K c.B d T))) :=
  (rowsLLN H).toConst_avg ((genPW_vv H ht).mul ((genPW_h2 H ht hb).fn H.hc.act))

/-- **act' of a close functional is close** when act' has no atom along its limit. -/
lemma CQ_dact {q : RowFn} (hq : CQ c T Fs Gs q) (hqP : GenPW c T Fs Gs q)
    (hk : e.NoKinkAtom (stdPi (K c.B d T)) fun ξ => ![q (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)]) :
    CQ c T Fs Gs fun u z => c.dact (q u z) := by
  have h := rowClose_expr H.prog (idealZ c Fs Gs) hq hqP H.he hk
  simp only [H.hde] at h
  exact h

/-! ### The outer events -/

lemma close_fwd_event (hcons : Consistent c T Fs Gs) {t b : ℕ} (ht : t ≤ T) (hb : b < c.B)
    (hR : ∀ i : Fin (t * c.B + t * c.B + 1), CQ c T Fs Gs fun u z => rowF c t b u z i) :
    CQ c T Fs Gs fun _ z => z (eF c.B t b) :=
  (rowsLLN H).outer_close (genPW_rowF H ht b) hR (QF_lipT H.hc t) (regular_QF H.hc t)
    (fun _ Ws i => aZ_fwd' Ws i hb) fun _ Ws i => idZ_fwd hcons Ws i hb

lemma close_bwd_event (hcons : Consistent c T Fs Gs) {t b : ℕ} (ht : t ≤ T) (hb : b < c.B)
    (hR : ∀ i : Fin (t * c.B + t * c.B + 1), CQ c T Fs Gs fun u z => rowG c t b u z i) :
    CQ c T Fs Gs fun _ z => z (eB c.B t b) :=
  (rowsLLN H).outer_close (genPW_rowG H ht hb) hR (QG_lipT H.hc t) (regular_QG H.hc t)
    (fun _ Ws i => aZ_bwd' Ws i hb) fun _ Ws i => idZ_bwd hcons Ws i hb

end Ideal

end TensorEngine.Programs.AdamBatch
