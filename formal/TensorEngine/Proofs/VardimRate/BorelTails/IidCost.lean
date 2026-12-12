import TensorEngine.Proofs.VardimRate.BorelTails.TrialAverage

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

/-- One-sided two-scale tail, uniform over the summands dominated by a common envelope. -/
lemma iid_two_scale {Ω : Type} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {β a : ℝ} (hβ : 0 < β) (hβ₁ : β ≤ 1) (ha : 0 < a) {H : Ω → ℝ} (hH : Measurable H)
    (hi : Integrable (fun x => trialWeight a β (H x)) μ) :
    ∃ K > (0:ℝ), ∃ b > (0:ℝ), ∀ m : ℕ, 0 < m →
      ∀ F : Ω → ℝ, Measurable F → (∀ x, |F x| ≤ H x) → ∀ δ : ℝ, 0 < δ →
        Measure.pi (fun _ : Fin m => μ)
          {x | (m:ℝ)*δ ≤ ∑ i, (F (x i) - ∫ y, F y ∂μ)} ≤
            ENNReal.ofReal (K*Real.exp (-(b*twoScale β m δ))) := by
  let c := a/4^β
  have hc : 0 < c := by
    unfold c
    positivity
  let V := 20 * ∫ x, trialWeight a β (H x) ∂μ
  have hv : 0 ≤ V := mul_nonneg (by norm_num) (integral_nonneg fun _ => trialWeight_nonneg _ _ _)
  let b := min (c/2) (1/(4*(V+1)))
  have hb : 0 < b := lt_min (by positivity) (by positivity)
  refine ⟨V+1+Real.exp b,by positivity,b,hb,fun m hm F hF hd δ hδ => ?_⟩
  by_cases hlarge : 1 ≤ m*δ^2
  case neg =>
    refine prob_le_one.trans ?_
    rw [← ENNReal.ofReal_one]
    apply ENNReal.ofReal_le_ofReal
    refine le_trans ?_ (mul_le_mul_of_nonneg_right
      (le_add_of_nonneg_left (show 0 ≤ V+1 by positivity)) (Real.exp_pos _).le)
    rw [← Real.exp_add,Real.one_le_exp_iff]
    have hco : twoScale β m δ ≤ 1 := (min_le_left _ _).trans (not_le.1 hlarge).le
    nlinarith
  obtain ⟨t,ht,ht',hopt⟩ := trial_optimize m hm δ hδ hc V hv hlarge β
  refine (trial_section μ hc hβ hβ₁ (by positivity : 0 < (m:ℝ)*δ) ht.le ht'
    (fun _ : Fin m => V) (fun _ => hv) (fun _ x => F x - ∫ y, F y ∂μ)
    (fun _ => hF.sub_const _) (fun _ => centered_trial_moment ha hβ hH hF hd hi)).trans
      (ENNReal.ofReal_le_ofReal ?_)
  simp only [trialCost,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,prod_const]
  exact hopt.trans (mul_le_mul_of_nonneg_right
    (le_add_of_nonneg_right (Real.exp_pos _).le) (Real.exp_pos _).le)

end TensorEngine.VardimReal.BorelTails
