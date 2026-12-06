/- Closeness of the executed and the ideal NormAdam programs, row quantity by row quantity: the setting (an instance
   of `GenX.FrozenClose`, as `AdamMlp.CloseBase`).

   `CQ q`: q is close on the executed and the frozen ideal rows (`GenX.RowClose`); the ideal rows obey the LLN for
   piecewise row functionals (`rowsLLN`). act' of a close pre-activation is close when act' has no atom along its limit
   (`CQ_dact`, from `NonSmooth.rowClose_expr`). The moment events μ_t, f_t, τ_t (event e, hosted by instruction e + 2)
   are the executed / ideal averages `momE` / `momI` of that instruction's moment summand; the executed event is
   `momE` (`aZ_mom`), the frozen ideal event is the limit moment m* (`idZ_mom`), and `momI` converges (`momI_lim`).
   The outer events are close once the row coordinates they read are (`close_fwd_event`, `close_bwd_event`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.NormAdam.Exec
import TensorEngine.Proofs.NormAdam.IdealPW
import TensorEngine.Proofs.Programs.Adam.OuterClose

open MeasureTheory ProbabilityTheory Filter Finset Topology

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open Stab GenX GenX.NonSmooth Limits InProb

variable (c : Cfg) [AdamMlp.Plan c.adam] (T : ℕ) (Fs Gs : OuterFns)

abbrev eq (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : RVec (K T + 1) := fun _ Ws i => q (aA c T Ws i) (aZ c T Ws i)
abbrev iq (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : RVec (K T + 1) := fun _ Ws i => q (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)

/-- The executed and the ideal values of q are close in mean square. -/
abbrev CQ (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : Prop :=
  RowClose (fun _ Ws => aA c T Ws) (fun _ Ws => aZ c T Ws) (fun _ Ws => idA c T Fs Gs Ws) (fun _ Ws => idZ c T Fs Gs Ws) q

/-- The executed and the ideal averages of the moment summand of instruction k. -/
def momE (k : ℕ) : RV (K T + 1) := fun n Ws => (∑ l, psiRow c k (aA c T Ws l) (aZ c T Ws l)) / n
def momI (k : ℕ) : RV (K T + 1) := fun n Ws =>
  (∑ l, psiRow c k (idA c T Fs Gs Ws l) (idZ c T Fs Gs Ws l)) / n

/-- The moment events: μ_t (e = 5t), f_t (e = 5t + 2), τ_t (e = 5t + 4). -/
def IsMom (e : ℕ) : Prop := e % 5 = 0 ∨ e % 5 = 2 ∨ e % 5 = 4

variable {c T Fs Gs}

/-! ### Events of the two programs -/

lemma aZ_mom {e : ℕ} (he : IsMom e) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (i : Fin n) :
    aZ c T Ws i e = momE c T (e + 2) n Ws := by
  unfold momE
  rcases he with h | h | h
  · obtain ⟨t, rfl⟩ : ∃ t, e = 5 * t := ⟨e / 5, by omega⟩
    rw [aZ_mu, show 5 * t + 2 = muI t by unfold muI; omega]
    simp_rw [psiRow_muI]
  · obtain ⟨t, rfl⟩ : ∃ t, e = 5 * t + 2 := ⟨e / 5, by omega⟩
    rw [aZ_out, show 5 * t + 2 + 2 = oI t by unfold oI; omega]
    simp_rw [psiRow_oI]
  · obtain ⟨t, rfl⟩ : ∃ t, e = 5 * t + 4 := ⟨e / 5, by omega⟩
    rw [aZ_tau, show 5 * t + 4 + 2 = tauI t by unfold tauI; omega]
    simp_rw [psiRow_tauI]

/-- The ideal moment event is the limit moment m*_(e+2) (the program is frozen). -/
lemma idZ_mom {e : ℕ} (he : IsMom e) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (i : Fin n) :
    idZ c T Fs Gs Ws i e = mStar c T Fs Gs (e + 2) := by
  show idealZ c Fs Gs _ _ _ = _
  rw [idealZ_eq]
  unfold evIdeal
  rcases he with h | h | h
  · rw [ite_eq_left h, show muI (e / 5) = e + 2 by unfold muI; omega]
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left h, show oI (e / 5) = e + 2 by unfold oI; omega]
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      show tauI (e / 5) = e + 2 by unfold tauI; omega]

lemma aZ_fwd' {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (i : Fin n) (t : ℕ) :
    aZ c T Ws i (5 * t + 1) = (∑ j, AdamMlp.QF c.adam t (rowF c t (aA c T Ws i) (aZ c T Ws i))
      (rowF c t (aA c T Ws j) (aZ c T Ws j))) / n := by
  rw [aZ_fwd]
  congr 1
  refine sum_congr rfl fun j _ => ?_
  rw [sum_qW]
  unfold AdamMlp.QF
  rw [rowF_iC]

lemma aZ_bwd' {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (j : Fin n) (t : ℕ) :
    aZ c T Ws j (5 * t + 3) = (∑ l, AdamMlp.QG c.adam t (rowG c t (aA c T Ws j) (aZ c T Ws j))
      (rowG c t (aA c T Ws l) (aZ c T Ws l))) / n := by
  rw [aZ_bwd]
  congr 1
  refine sum_congr rfl fun l _ => ?_
  rw [sum_qW']
  unfold AdamMlp.QG
  rw [rowG_iC]

lemma idZ_fwd (hcons : Consistent c T Fs Gs) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (i : Fin n) (t : ℕ) :
    idZ c T Fs Gs Ws i (5 * t + 1) = Outer.outerLim (stdPi (K T)) (PhiF c T Fs Gs t) (AdamMlp.QF c.adam t)
      (rowF c t (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) := by
  show idealZ c Fs Gs _ _ _ = _
  rw [idealZ_eq]
  unfold evIdeal
  rw [ite_eq_right (by omega), ite_eq_left (by omega), show (5 * t + 1) / 5 = t by omega, hcons.1]
  unfold Fform Outer.outerLim
  congr 1
  funext ξ
  exact AdamMlp.QF_congr t (fun s => by rw [AdamMlp.embA_iA, rowF_iA]) _

lemma idZ_bwd (hcons : Consistent c T Fs Gs) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (j : Fin n) (t : ℕ) :
    idZ c T Fs Gs Ws j (5 * t + 3) = Outer.outerLim (stdPi (K T)) (PhiG c T Fs Gs t) (AdamMlp.QG c.adam t)
      (rowG c t (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j)) := by
  show idealZ c Fs Gs _ _ _ = _
  rw [idealZ_eq]
  unfold evIdeal
  rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
    show (5 * t + 3) / 5 = t by omega, hcons.2]
  unfold Gform Outer.outerLim
  congr 1
  funext ξ
  exact AdamMlp.QG_congr t (fun s => by rw [AdamMlp.embB_iB, rowG_iB]) _

/-! ### The control of the ideal side -/

section Ideal

variable {e : NonSmooth.PExpr 1} (H : PwHyp c T e Fs Gs)
include H

/-- The ideal average of the moment summand of instruction k converges to its limit moment. -/
lemma momI_lim {k : ℕ} (hk : k ≤ K T) : ToConst (momI c T Fs Gs k)
    (∫ ξ, psiRow c k (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) ∂(stdPi (K T))) :=
  (rowsLLN H).toConst_avg (genPW_psiRow H hk)

/-- **act' of a close functional is close** when act' has no atom along its limit. -/
lemma CQ_dact {q : RowFn} (hq : CQ c T Fs Gs q) (hqP : GenPW c T Fs Gs q)
    (hk : e.NoKinkAtom (stdPi (K T)) fun ξ => ![q (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)]) :
    CQ c T Fs Gs fun u z => c.dact (q u z) := by
  have h := rowClose_expr H.prog (idealZ c Fs Gs) hq hqP H.he hk
  simp only [H.hde] at h
  exact h

/-! ### The outer events -/

lemma close_fwd_event (hcons : Consistent c T Fs Gs) {t : ℕ} (ht : t ≤ T)
    (hR : ∀ d : Fin (t + t + 1), CQ c T Fs Gs fun u z => rowF c t u z d) :
    CQ c T Fs Gs fun _ z => z (5 * t + 1) :=
  (rowsLLN H).outer_close (genPW_rowF H ht) hR (AdamMlp.QF_lipT H.hc.adam t) (AdamMlp.regular_QF H.hc.adam t)
    (fun _ Ws i => aZ_fwd' Ws i t) fun _ Ws i => idZ_fwd hcons Ws i t

lemma close_bwd_event (hcons : Consistent c T Fs Gs) {t : ℕ} (ht : t ≤ T)
    (hR : ∀ d : Fin (t + t + 1), CQ c T Fs Gs fun u z => rowG c t u z d) :
    CQ c T Fs Gs fun _ z => z (5 * t + 3) :=
  (rowsLLN H).outer_close (genPW_rowG H ht) hR (AdamMlp.QG_lipT H.hc.adam t) (AdamMlp.regular_QG H.hc.adam t)
    (fun _ Ws i => aZ_bwd' Ws i t) fun _ Ws i => idZ_bwd hcons Ws i t

end Ideal

end TensorEngine.Programs.NormAdamExec
