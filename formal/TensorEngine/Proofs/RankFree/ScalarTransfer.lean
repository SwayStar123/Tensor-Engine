import TensorEngine.Proofs.RankFree.OscTransfer

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.RankFree

variable {M K L : ℕ} (P : Program M K L)

/-- Old registers restrict to their defining stage. New ones may read all earlier registers. -/
lemma propagate_scalars (mode : Mode) (S : Set ℕ) {k : ℕ} (hk : k ≤ K) (h : P.Mixed S)
    (hprev : ∀ j < k, P.scalarCv mode.rate j)
    (hg : P.frozenCv mode.rate k) (hm : P.momBdd mode S k) :
    P.scalarCv mode.rate k := by
  intro l hl
  induction l using Nat.strong_induction_on with
  | h l ih =>
    obtain ⟨hlL, hstage⟩ := P.lt_count_iff.1 hl
    rcases hstage.lt_or_eq with hj | he
    · have hcount := P.lt_count_iff.2 ⟨hlL, le_rfl⟩
      have hc := hprev _ hj l hcount
      have hstar := P.star_prefix_mixed h hj.le hk hcount
      exact (hc.congr (fun n W => (emp_rows_prefix P hj.le W hcount).symm)).congr_lim hstar.symm
    · subst k
      have hθ (j : Fin l) := ih j j.isLt (j.isLt.trans hl)
      have hadm := h.scalar l hlL
      rw [star_eq_of_lt P hl]
      cases hf : P.scalar l with
      | inr f =>
        rw [hf] at hadm
        exact Rate.CvI.congr (fun n W => by rw [emp_eq_of_lt P _ hl, hf])
          (Rate.CvI.comp_pi mode.rateClosed hθ f hadm.2)
      | inl f =>
        rw [hf] at hadm
        have hr (u : Row (P.stage l)) : read u (P.stage l) = u := read_eq_restrRow le_rfl u
        simp only [hr]
        refine Rate.CvI.congr ?_
          (transfer_readout P mode S (frozen_stats P hk (frozen_poly P S h)) hg hm hθ f hadm)
        intro n W
        rw [emp_eq_of_lt P _ hl, hf]
        simp only [hr]

end TensorEngine.Programs.RankFree
