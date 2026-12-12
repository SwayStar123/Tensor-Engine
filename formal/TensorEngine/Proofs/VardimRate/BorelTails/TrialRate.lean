import TensorEngine.Proofs.Limits.Defs
import TensorEngine.Proofs.VardimRate.BorelTails.TrialAverage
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
  let μ := stdPi k
  let ν := gaussianReal 0 1
  let c := a/2/4^β
  have hc : 0 < c := by
    unfold c
    positivity
  let W := fun z => trialWeight (a/2) β (H z)
  have hi : Integrable W (μ.prod ν) := trialWeight_int ha hβ hHm hH₀ hH
  let V := fun x => 20 * ∫ y, W (x,y) ∂ν
  have hv : Integrable V μ := hi.integral_prod_left.const_mul _
  have hv₀ (x) : 0 ≤ V x := mul_nonneg (by norm_num) (integral_nonneg fun _ => trialWeight_nonneg _ _ _)
  let v := ∫ x, V x ∂μ
  have hv' : 0 ≤ v := integral_nonneg hv₀
  let b := min (c/2) (1/(4*(v+1)))
  have hb : 0 < b := lt_min (by positivity) (by positivity)
  refine ⟨2*(v+1)+Real.exp b, by positivity, b, hb, fun m hm F hF hdom δ hδ _ => ?_⟩
  let P := Measure.pi fun _ : Fin m => μ
  let Q := P.prod (stdPi m)
  let M := (m:ℝ)*δ
  let cost := twoScale β m δ
  have hm₀ : (0:ℝ) < m := Nat.cast_pos.2 hm
  have hM : 0 < M := mul_pos hm₀ hδ
  by_cases hlarge : 1 ≤ m*δ^2
  case neg =>
    have : IsProbabilityMeasure (Limits.weightLaw m k) := by
      unfold Limits.weightLaw
      infer_instance
    refine prob_le_one.trans ?_
    rw [← ENNReal.ofReal_one]
    apply ENNReal.ofReal_le_ofReal
    refine le_trans ?_ (mul_le_mul_of_nonneg_right
      (le_add_of_nonneg_left (show 0 ≤ 2*(v+1) by positivity)) (Real.exp_pos _).le)
    rw [← Real.exp_add, Real.one_le_exp_iff]
    have hco : twoScale β m δ ≤ 1 := (min_le_left _ _).trans (not_le.1 hlarge).le
    nlinarith
  obtain ⟨t,ht,ht',hopt⟩ := trial_optimize m hm δ hδ hc v hv' hlarge β
  let R := (v+1)*Real.exp (-(b*cost))
  let D := fun (G : (Fin m → Fin k → ℝ) × ℝ → Fin m → ℝ)
    (e : (Fin m → Fin k → ℝ) × (Fin m → ℝ)) =>
      (∑ i, G (e.1,e.2 i) i) - ∑ i, ∫ y, G (e.1,y) i ∂ν
  have htail (G : (Fin m → Fin k → ℝ) × ℝ → Fin m → ℝ) (hg : Measurable G)
      (hd : ∀ w i y, |G (w,y) i| ≤ H (w i,y)) : Q {e | M ≤ D G e} ≤ ENNReal.ofReal R := by
    let X := fun z : (Fin m → Fin k → ℝ) × ℝ => fun i =>
      G z i - ∫ y, G (z.1,y) i ∂ν
    have hx : Measurable X := by
      refine measurable_pi_iff.2 fun i => ?_
      have h := (measurable_pi_apply i).comp hg
      exact h.sub ((h.stronglyMeasurable.integral_prod_right' (ν := ν)).measurable.comp measurable_fst)
    have hgood : ∀ᵐ w ∂P, ∀ i, Integrable (fun y => W (w i,y)) ν :=
      ae_all_iff.2 fun i =>
        (measurePreserving_eval (fun _ : Fin m => μ) i).quasiMeasurePreserving.ae hi.prod_right_ae
    have hsum (e) : D G e = ∑ i, X (e.1,e.2 i) i := by
      unfold D X
      rw [sum_sub_distrib]
    simp_rw [hsum]
    refine le_trans (trial_average μ ν hc hβ hβ₁ hM ht.le ht' V hv hv₀ X hx ?_)
      (ENNReal.ofReal_le_ofReal hopt)
    filter_upwards [hgood] with w hw i
    exact centered_trial_moment (half_pos ha) hβ (hHm.comp measurable_prodMk_left)
      (((measurable_pi_apply i).comp hg).comp measurable_prodMk_left) (hd w i) (hw i)
  have hneg : Q {e | M ≤ D (-F) e} ≤ ENNReal.ofReal R := by
    apply htail _ hF.neg
    intro w i y
    simpa only [Pi.neg_apply, abs_neg] using hdom w i y
  have hsub : {e | δ ≤ |D F e / m|} ⊆ {e | M ≤ D F e} ∪ {e | M ≤ D (-F) e} := by
    intro e he
    change δ ≤ |D F e / m| at he
    rw [abs_div, abs_of_pos hm₀, le_div_iff₀' hm₀] at he
    have hne : D (-F) e = -(D F e) := by
      simp only [D, Pi.neg_apply, integral_neg, sum_neg_distrib]
      ring
    change M ≤ D F e ∨ M ≤ D (-F) e
    rw [hne]
    exact le_abs.mp he
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans
    ((add_le_add (htail F hF hdom) hneg).trans ?_))
  have hr : 0 ≤ R := by
    unfold R
    positivity
  rw [← ENNReal.ofReal_add hr hr]
  apply ENNReal.ofReal_le_ofReal
  change R+R ≤ (2*(v+1)+Real.exp b) * Real.exp (-(b*cost))
  unfold R
  rw [add_mul]
  linarith [mul_pos (Real.exp_pos b) (Real.exp_pos (-(b*cost)))]

end TensorEngine.VardimReal.BorelTails
