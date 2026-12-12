import TensorEngine.Proofs.Limits.Defs
import TensorEngine.Proofs.VardimRate.BorelTails.ProjectedCost
import TensorEngine.Proofs.GaussPi

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs

/-- Conditional trial means with i.i.d. row envelopes; constants do not depend on the past-selected tests. -/
lemma conditional_trials_two_scale (k : ℕ) (β a : ℝ) (hβ : 0 < β) (hβ₁ : β ≤ 1) (ha : 0 < a)
    (H : (Fin k → ℝ) × ℝ → ℝ) (hHm : Measurable H) (hH₀ : ∀ x, 0 ≤ H x)
    (hH : Integrable (fun x => Real.exp (a * H x ^ β)) ((stdPi k).prod (gaussianReal 0 1))) :
    ∃ K > (0 : ℝ), ∃ c > (0 : ℝ), ∀ m : ℕ, 0 < m →
      ∀ F : (Fin m → Fin k → ℝ) × ℝ → Fin m → ℝ, Measurable F →
        (∀ past i y, |F (past,y) i| ≤ H (past i,y)) →
        ∀ t : ℝ, 0 < t → t ≤ 1 →
          ((Limits.weightLaw m k).prod (stdPi m))
            {e | t ≤ |((∑ i, F (e.1,e.2 i) i) -
              ∑ i, ∫ y, F (e.1,y) i ∂gaussianReal 0 1) / m|} ≤
                ENNReal.ofReal (K * Real.exp (-(c * twoScale β m t))) := by
  obtain ⟨K,hK,b,hb,h⟩ := projected_trials_two_scale (D := 0) k hβ hβ₁ ha H hHm hH₀ hH
  refine ⟨K,hK,b,hb,fun m hm F hF hd δ hδ _ => ?_⟩
  obtain ⟨U,hu,hU⟩ := h m hm δ hδ
  let ν := gaussianReal 0 1
  let D := fun e : (Fin m → Fin k → ℝ) × (Fin m → ℝ) =>
    (∑ i, F (e.1,e.2 i) i) - ∑ i, ∫ y, F (e.1,y) i ∂ν
  have hmD : Measurable D := by
    refine (measurable_sum _ fun i _ =>
      ((measurable_pi_apply i).comp hF).comp (measurable_fst.prodMk
        ((measurable_pi_apply i).comp measurable_snd))).sub ?_
    exact measurable_sum _ fun i _ => (((measurable_pi_apply i).comp hF).stronglyMeasurable.integral_prod_right'
      (ν := ν)).measurable.comp measurable_fst
  rw [Measure.prod_apply (measurableSet_le measurable_const (hmD.div_const (m:ℝ)).abs)]
  refine le_trans (lintegral_mono_ae ?_) hu
  filter_upwards [hU] with w hw
  have hh := hw 0 (by simp) (by simp) (by norm_num) (by simp)
    (fun i y => F (w,y) i) (fun i => ((measurable_pi_apply i).comp hF).comp measurable_prodMk_left) (hd w)
  simpa only [Set.preimage_ofPred_eq, D, Matrix.zero_mulVec, Pi.zero_apply, sub_zero, sum_sub_distrib] using hh

end TensorEngine.VardimReal.BorelTails
