/- Proofs of the generated claim statements of area UpdateActions (`TensorEngine/Generated/UpdateActions.lean`, generated
   from `tensor_engine/claims/update_actions.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/UpdateActions/`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.UpdateActions
import TensorEngine.OpsReal.Elementwise
import TensorEngine.Proofs.UpdateActions.AdamHorizon
import TensorEngine.Proofs.UpdateActions.Power
import TensorEngine.Proofs.UpdateActions.SignGaussian
import TensorEngine.Proofs.UpdateActions.Witness

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem bounded_matrix_action_identity_holds : bounded_matrix_action_identity := by
  refine ⟨fun m n W u => Rules.Actions.opBound_frobenius W u, fun m n q W h u => ?_, fun m n k s2 W hm hn h u => ?_,
    fun m n T W s2 h u => ?_⟩
  · exact (Rules.Actions.opBound_of_entries h) u
  · exact Rules.Actions.meanSquare_linear_le h hm hn k u
  · have := Rules.Actions.opBound_sum (Finset.univ : Finset (Fin T)) W s2 (fun t _ => h t) u
    simpa [Finset.card_univ, Fintype.card_fin] using this

theorem muon_operator_norm_identity_holds : muon_operator_norm_identity := by
  intro m n steps eps heps g u
  exact Rules.Actions.orthogonalise_opBound steps eps heps g u

/-- The step at β₁ = β₂ = 0 (the one point of the domain `0 < β₂ ∨ β₁ = 0` where β₂ is not positive). -/
private theorem zero_zero {b1 b2 : ℝ} (hK : 0 < b2 ∨ b1 = 0) (h : b2 = 0) : b1 = 0 ∧ b2 = 0 :=
  ⟨hK.resolve_left (by rw [h]; exact lt_irrefl 0), h⟩

theorem adam_direction_bound_identity_holds : adam_direction_bound_identity :=
  ⟨fun b1 b2 ε hb1 _ _ hb2 hK hsq hε g t => by
      rcases hsq with h | h
      · exact Rules.Actions.abs_adamDir_le hb1 h hb2 hε g t
      · obtain ⟨rfl, rfl⟩ := zero_zero hK h
        refine (Rules.Actions.abs_adamDir_zero_le_one hε g t).trans (le_of_eq ?_)
        simp [Rules.Actions.adamBound],
    fun b1 b2 ε hb1 hb1' hb2 hb2' hK hε g t ht => by
      rcases hb2.eq_or_lt with h | h
      · obtain ⟨rfl, rfl⟩ := zero_zero hK h.symm
        rw [Rules.Actions.adamCS_zero_zero ht]
        exact Rules.Actions.abs_adamDir_zero_le_one hε g t
      · exact Rules.Actions.abs_adamDir_le_cs hb1 hb1' h hb2' hε g ht,
    fun b ε hb hb' hε g t ht => by
      rcases hb.eq_or_lt with h | h
      · subst h
        exact Rules.Actions.abs_adamDir_zero_le_one hε g t
      · exact Rules.Actions.abs_adamDir_le_one_of_eq h hb' hε g ht,
    fun b1 b2 g s => Rules.Actions.abs_lionDir_le b1 b2 g s, fun b g s => Rules.Actions.sgdBuf_eq b g s⟩

/-- (b1 < b2 ^ e ∨ b2 = 0) at e ≤ 1/2 and (b1² < b2 ∨ b2 = 0) at e ≥ 1/2, from `b2 ^ min e (1 / 2)`. -/
private theorem power_cases {b1 b2 e : ℝ} (hb1 : 0 ≤ b1) (h : b1 < b2 ^ min e (1 / 2) ∨ b2 = 0) :
    (e ≤ 1 / 2 → b1 < b2 ^ e ∨ b2 = 0) ∧ (1 / 2 ≤ e → b1 ^ 2 < b2 ∨ b2 = 0) := by
  refine ⟨fun he => by rwa [min_eq_left he] at h, fun he => ?_⟩
  rw [min_eq_right he, ← Real.sqrt_eq_rpow] at h
  exact h.imp_left (Real.lt_sqrt hb1).1

theorem power_direction_bound_identity_holds : power_direction_bound_identity :=
  ⟨fun b1 b2 ε e he0 he hb1 _ hb20 hb2 hK hr hε g M hg t => by
      rcases (power_cases hb1 hr).1 he with h | h
      · rcases hb20.eq_or_lt with h0 | h0
        · subst h0
          exact absurd h (not_lt.2 (by rw [Real.zero_rpow he0.ne']; exact hb1))
        · exact Rules.Actions.abs_powerDir_le_peak he0 he hb1 h0 hb2 h hε hg t
      · obtain ⟨rfl, rfl⟩ := zero_zero hK h
        exact Rules.Actions.abs_powerDir_zero_le_peak he0 he hε hg t,
    fun b1 b2 ε e he hb1 hb1' hb20 hb2 hK hr hε g μ hμ hg t => by
      have hA := adam_direction_bound_identity_holds.1 b1 b2 0 hb1 hb1' hb20 hb2 hK ((power_cases hb1 hr).2 he)
        le_rfl g t
      exact Rules.Actions.abs_powerDir_le_floor he hb20 hb2 hε hμ hg ((abs_nonneg _).trans hA) t hA,
    fun _ _ _ he0 hb20 hb2 hr hb1 M => Rules.Actions.powerDir_unbounded he0 hb20 hb2 hr hb1 M,
    fun b1 b2 => by simp only [Rules.Actions.powerBound, Rules.Actions.adamBound, ← Real.sqrt_eq_rpow]⟩

theorem adam_clock_bound_identity_holds : adam_clock_bound_identity :=
  ⟨Rules.Actions.adamDir_eq_adamUpdate, Rules.Actions.adamDirS_const, fun _ _ _ _ hC hε _ ht ha0 ha1 hb0 hb1 hC' g => Rules.Actions.abs_adamDirS_le hC hε ht ha0 ha1 hb0 hb1 hC' g,
    fun _ _ _ _ hb0 hb1 hlam _ ht => Rules.Actions.adamDir_extremal hb0 hb1 hlam ht,
    fun _ _ _ hb0 hb1 hε _ ht _ hδ => Rules.Actions.adamCS_exact hb0 hb1 hε ht hδ,
    fun _ _ ha0 ha1 hb0 hb1 _ ht => Rules.Actions.adamCS_sq_eq ha0 ha1 hb0 hb1 ht,
    fun _ _ _ ha0 hab hb1 hε g _ ht => Rules.Actions.abs_adamDir_le_K ha0 hab hb1 hε g ht,
    fun _ _ ha0 hab hb1 => Rules.Actions.adamCS_sq_tendsto ha0 hab hb1,
    fun _ _ ha0 ha1 hb0 hb1 hba M => Rules.Actions.adamDir_unbounded ha0 ha1 hb0 hb1 hba M,
    fun κ h hh hκ => Rules.Actions.adamK_clock κ h hh hκ,
    fun _ _ _ _ hm0 hmp hh1 hph hst hε _ _ _ ht hhi hκi g =>
      Rules.Actions.abs_adamDirS_box_le hm0 hmp hh1 hph hst hε ht hhi hκi g,
    fun _ _ hκ0 hκ1 hε _ _ ht hh0 hh1 hκh g => Rules.Actions.abs_adamDirS_clock_le hκ0 hκ1 hε ht hh0 hh1 hκh g,
    Rules.Actions.c0_counterexample, Rules.Actions.monotone_warmup_counterexample⟩

theorem adam_horizon_bound_identity_holds : adam_horizon_bound_identity := by
  refine ⟨fun x c hx0 hx1 t ht htx k => ⟨Rules.Actions.adamW_le_horizon hx0 hx1 ht htx k,
    Rules.Actions.adamW_ge_horizon hx0 hx1 ht htx k⟩, fun c1 c2 h ε hc1 hc2 hh h1 h2 hε g t ht hth => ?_,
    fun h ε M hh hh1 hε hM => ?_⟩
  · rw [← Rules.Actions.adamDir_eq_adamUpdate (1 - c1 * h) (1 - c2 * h) ε g t]
    exact Rules.Actions.abs_adamDir_horizon_le hc1 hc2 hh h1 h2 hε g ht hth
  · obtain ⟨t, g, hth, hgt⟩ := Rules.Actions.adamDir_past_horizon hh hh1 hε hM
    exact ⟨t, g, hth, by rw [← Rules.Actions.adamDir_eq_adamUpdate (1 - 1 * h) (1 - 2 * h) ε g t]; exact hgt⟩

theorem ademamix_slow_moment_identity_holds : ademamix_slow_moment_identity :=
  ⟨Rules.Actions.ademamixDir_eq,
    fun _ _ _ hc0 hc1 hb0 hb1 hε _ ht => Rules.Actions.slowDir_exact hc0 hc1 hb0 hb1 hε ht,
    fun _ _ _ hμ hκ hh hhμ hκh => Rules.Actions.slowDir_clock hμ hκ hh hhμ hκh,
    fun _ _ _ _ _ hc0 hc1 hb0 hb1 hε ht hg => Rules.Actions.slowDir_latest_le hc0 hc1 hb0 hb1 hε ht hg,
    fun _ _ _ _ _ ha0 hc0 hab hcb hb1 hα hε g _ ht => Rules.Actions.ademamixDir_bound ha0 hc0 hab hcb hb1 hα hε g ht,
    Rules.Actions.ademamix_defaults_unbounded,
    fun _ _ _ hc0 hc1 _ hb1 hcb hε g _ ht => Rules.Actions.abs_slowDir_le_K hc0 hc1 hcb hb1 hε g ht,
    fun _ _ hc0 hc1 hb0 hb1 hbc M => Rules.Actions.slowDir_unbounded hc0 hc1 hb0 hb1 hbc M⟩

theorem sign_row_action_identity_holds : sign_row_action_identity := by
  intro Ω _ _ n X W b P hP hX hWm hW hind hcoh
  exact Rules.Actions.integral_sq_sum_coherent X W hP hX hWm hW hind hcoh

theorem sign_gaussian_model_identity_holds : sign_gaussian_model_identity := by
  intro Ω _ _ n c hc v hv X R hind hXR hX hR
  exact Rules.Actions.sign_gaussian_row_action hc hv X R hind hXR hX hR

theorem update_gains_cover_identity_holds : update_gains_cover_identity :=
  Rules.Actions.gainsCoverStatement_holds

theorem adam_actions_identity_holds : adam_actions_identity :=
  ⟨Rules.Actions.adamActionsStatement_holds, Rules.Actions.adamCsActionsStatement_holds,
    Rules.Actions.lionActionsStatement_holds⟩

theorem sign_coherent_actions_identity_holds : sign_coherent_actions_identity :=
  Rules.Actions.signCoherentActionsStatement_holds

theorem muon_actions_identity_holds : muon_actions_identity := Rules.Actions.muonActionsStatement_holds

theorem sgd_actions_identity_holds : sgd_actions_identity := Rules.Actions.sgdActionsStatement_holds

end TensorEngine
