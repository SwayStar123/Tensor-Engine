import TensorEngine.Proofs.Programs.BPLikePlus.Yang
import TensorEngine.Proofs.VardimRate.BetaStar.HatLaw
import TensorEngine.Proofs.VardimRate.BetaStar.StagePrefix

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix MatrixOrder

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- Agreement of the analytic hat covariance with the real-ratio stage on a prefix. -/
def CovAgree (ρ : C → ℝ) (θ : P.Params) (k : ℕ) (hk : k ≤ P.T) : Prop :=
  ∀ i j : Fin k, (P.hatMatrix θ*(P.hatMatrix θ).transpose) (Fin.castLE hk i) (Fin.castLE hk j) =
    ((P.frozen ρ).stage ρ k).cov i j

/-- The finite candidate hat prefix as an ordinary Euclidean Gaussian vector. -/
def prefixHats (θ : P.Params) {k : ℕ} (hk : k ≤ P.T) (z : Fin P.T → ℝ) : Vec (Fin k) :=
  WithLp.toLp 2 fun i => P.hats θ z (Fin.castLE hk i)

theorem prefixHats_measurable (θ : P.Params) {k : ℕ} (hk : k ≤ P.T) : Measurable (P.prefixHats θ hk) := by
  have hh (i : Fin P.T) : Measurable fun z => P.hats θ z i := by
    exact measurable_sum _ (fun s _ => (measurable_pi_apply s).const_mul _)
  exact (WithLp.measurable_toLp 2 _).comp (Measurable.of_eval fun i => hh _)

theorem pad_prefixHats (θ : P.Params) {k : ℕ} (hk : k ≤ P.T) (z : Fin P.T → ℝ) {i : ℕ} (hi : i < k) :
    padHats (P.prefixHats θ hk z) i = P.hatAt θ z i := by
  simp only [padHats,dif_pos hi,prefixHats,PiLp.toLp_apply,hatAt,dif_pos (hi.trans_le hk),Fin.val_castLE]
  exact congrArg (P.hats θ z) (Fin.ext rfl)

theorem prefixHats_law (p q : ℕ) (hp : P.Valid p q) (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (θ : P.Params) {k : ℕ} (hk : k ≤ P.T) (h : P.CovAgree ρ θ k hk) :
    (Programs.stdPi P.T).map (P.prefixHats θ hk) =
      multivariateGaussian 0 (((P.frozen ρ).stage ρ k).hatCov k) := by
  obtain ⟨L,hL⟩ := hp.regularity
  exact P.map_hats_prefix θ hk _ ((P.frozen ρ).stage_posSemidef ρ (hL.freeze_pl _) hρ hk) h

/-- A matching prefix makes the next row covariances exactly the stage update. -/
theorem covariance_agreement_step (p q : ℕ) (hp : P.Valid p q) (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (θ : P.Params) {k : ℕ} (hk : k < P.T) (hg : P.ApproxEquations ρ θ 0)
    (hcov : P.CovAgree ρ θ k hk.le)
    (hrow : ∀ᵐ z ∂Programs.stdPi P.T, P.RowsAgree ρ θ k hk.le z)
    (hμ : P.ScalarsAgree ρ θ k) :
    P.CovAgree ρ θ (k+1) hk := by
  let S := P.frozen ρ
  let st := S.stage ρ k
  let μ := Programs.stdPi P.T
  have hmap := P.prefixHats_law p q hp ρ hρ θ hk.le hcov
  obtain ⟨L,hL⟩ := hp.regularity
  have hPL := hL.freeze_pl (P.spec.alpha ρ)
  intro i j
  let r := Fin.castLE hk i
  let s := Fin.castLE hk j
  have hir : r.val ≤ k := Nat.le_of_lt_succ i.isLt
  have hjs : s.val ≤ k := Nat.le_of_lt_succ j.isLt
  by_cases hi : i.val = k ∨ j.val = k
  · have hi' : (i.val=k ∧ j.val≤k) ∨ (j.val=k ∧ i.val≤k) := by omega
    rw [S.stage_succ_cov_new ρ k hi',P.hat_matrix_covariance p q hp ρ θ hg]
    by_cases hs : P.spec.sameClass r s
    · have hs' : S.sameClass i j := hs
      rw [if_pos hs,if_pos hs']
      have hProd : ∀ᵐ z ∂μ, P.rowH θ z r*P.rowH θ z s =
          st.input S k i (P.hatAt θ z)*st.input S k j (P.hatAt θ z) := by
        filter_upwards [hrow] with z hz
        rw [P.input_of_prefix_agreement p q hp ρ θ hk.le z hz hμ r hir,
          P.input_of_prefix_agreement p q hp ρ θ hk.le z hz hμ s hjs]
        simp only [S,st,r,s,Fin.val_castLE]
      have hCont (l : Fin (k+1)) : Continuous fun h : Vec (Fin k) => st.input S k l (padHats h) := by
        obtain ⟨B,e,hB⟩ := S.exists_prefixPL_rowInput hPL st.coef hk.le (Nat.le_of_lt_succ l.isLt) (l.isLt.trans_le hk)
        exact hB.continuous k
      rw [integral_congr_ae hProd]
      congr 1
      have he : (fun z : Fin P.T → ℝ => WithLp.toLp 2 (fun l : Fin k => P.hatAt θ z l)) =
          P.prefixHats θ hk.le := by
        funext z
        apply congrArg (WithLp.toLp 2)
        funext l
        change P.hatAt θ z l = P.hats θ z (Fin.castLE hk.le l)
        rw [hatAt,dif_pos (l.isLt.trans_le hk.le)]
        exact congrArg (P.hats θ z) (Fin.ext rfl)
      exact st.integral_eq_expect
        (by
          rw [he]
          exact (P.prefixHats_measurable θ hk.le).aemeasurable)
        (by
          rw [he]
          exact hmap)
        (F := fun h => st.input S k i h*st.input S k j h)
        (fun _ _ hh => by rw [st.input_congr S i hh,st.input_congr S j hh])
        ((hCont i).mul (hCont j)).aestronglyMeasurable
    · have hs' : ¬S.sameClass i j := hs
      rw [if_neg hs,if_neg hs']
  · have hi' : i.val < k := by omega
    have hj' : j.val < k := by omega
    rw [S.stage_cov_of_le ρ (Nat.le_succ k) hi' hj']
    exact hcov ⟨i.val,hi'⟩ ⟨j.val,hj'⟩

/-- The live scalar at the next slot matches the canonical moment expectation. -/
theorem scalar_agreement_step (p q : ℕ) (hp : P.Valid p q) (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (θ : P.Params) {k : ℕ} (hk : k < P.T) (hg : P.ApproxEquations ρ θ 0)
    (hcov : P.CovAgree ρ θ k hk.le)
    (hrow : ∀ᵐ z ∂Programs.stdPi P.T, P.RowsAgree ρ θ k hk.le z)
    (hμ : P.ScalarsAgree ρ θ k) :
    P.ScalarsAgree ρ θ (k+1) := by
  intro i hi hkeep
  by_cases h : i.val < k
  · exact hμ i h hkeep
  have he : i.val = k := by omega
  let S := P.frozen ρ
  let μ := Programs.stdPi P.T
  have hmap : μ.map (P.prefixHats θ i.isLt.le) =
      multivariateGaussian 0 ((S.stage ρ i.val).hatCov i.val) := by
    subst k
    exact P.prefixHats_law p q hp ρ hρ θ hk.le hcov
  obtain ⟨L,hL⟩ := hp.regularity
  let R (h : Vec (Fin i.val)) := P.spec.ψ i (fun t => P.spec.alpha ρ t)
    (P.spec.feedbackRow ρ i.val (P.spec.momentClass i) h)
  have hPL := hL.freeze_pl (P.spec.alpha ρ)
  have hρEq : P.spec.alpha ρ i = ∫ h, R h ∂multivariateGaussian 0 ((S.stage ρ i.val).hatCov i.val) :=
    alpha_eq_feedback_expect P.spec ρ (hL.mono i.isLt.le) hρ ⟨L,p,hL.moment_pl i i.isLt⟩ i le_rfl
  have hR : Continuous R := by
    let g (w : (Fin i.val → ℝ) × (Fin i.val → ℝ)) := P.spec.ψ i w.1 w.2
    have hgC := hL.continuous_moment i.isLt
    refine hgC.comp (continuous_const.prodMk (continuous_pi fun j => ?_))
    change Continuous fun a : Vec (Fin i.val) =>
      if S.outputClass j = P.spec.momentClass i then S.row (S.stage ρ i.val).coef (padHats a) i j else 0
    refine continuous_if_const _ (fun _ => ?_) (fun _ => continuous_const)
    obtain ⟨A,e,h⟩ := S.exists_prefixPL_row hPL (S.stage ρ i.val).coef i.isLt.le j
    exact h.continuous _
  have hRow : ∀ᵐ z ∂μ, P.rowMoment θ z i = R (P.prefixHats θ i.isLt.le z) := by
    subst k
    filter_upwards [hrow] with z hz
    rw [P.moment_of_prefix_agreement p q hp ρ θ i z hkeep hz hμ]
    unfold R Spec.feedbackRow Spec.realRow
    congr 1
    funext j
    change (if P.spec.outputClass j = P.spec.momentClass i then
        S.row (S.stage ρ i.val).coef (P.hatAt θ z) i j else 0) =
      (if S.outputClass j = P.spec.momentClass i then
        S.row (S.stage ρ i.val).coef (padHats (P.prefixHats θ i.isLt.le z)) i j else 0)
    by_cases h : P.spec.outputClass j = P.spec.momentClass i
    · have h' : S.outputClass j = P.spec.momentClass i := h
      simp only [if_pos h,if_pos h']
      exact congrFun (S.row_congr (fun _ _ _ => rfl)
        (fun _ h => (P.pad_prefixHats θ i.isLt.le z h).symm)) j
    · have h' : S.outputClass j ≠ P.spec.momentClass i := h
      simp only [if_neg h,if_neg h']
  have hmask (z : Fin P.T → ℝ) : P.rowMoment θ (P.mask (P.spec.momentClass i) z) i = P.rowMoment θ z i := by
    unfold rowMoment
    congr 1
    funext j
    by_cases hj : P.spec.outputClass j = P.spec.momentClass i
    · simp only [if_pos hj]
      exact (P.row_class_local θ _ _ (Fin.castLE i.isLt.le j)).1 fun s hs => if_pos (hs.trans hj)
    · simp only [if_neg hj]
  have hM := sub_eq_zero.mp (abs_nonpos_iff.mp (hg.2 i hkeep))
  rw [hM,hρEq,rowMean]
  simp_rw [hmask]
  rw [integral_congr_ae hRow,← hmap,
    integral_map (P.prefixHats_measurable θ i.isLt.le).aemeasurable hR.aestronglyMeasurable]

end TensorEngine.VardimReal.BetaStar.Program
