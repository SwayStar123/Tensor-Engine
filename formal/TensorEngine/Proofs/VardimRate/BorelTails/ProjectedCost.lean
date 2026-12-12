import TensorEngine.Proofs.GaussPi
import TensorEngine.Proofs.Limits.Defs
import TensorEngine.Proofs.VardimRate.BorelTails.ProjectedTrial
import TensorEngine.Proofs.VardimRate.BorelTails.TrialAverage

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Programs.Measurable

open Matrix

/-- An integrable upper bound for every past-selected section; no measurable choice of tests is needed. -/
lemma projected_trials_two_scale (k : ℕ) {β a D : ℝ} (hβ : 0 < β) (hβ₁ : β ≤ 1) (ha : 0 < a)
    (H : (Fin k → ℝ) × ℝ → ℝ) (hHm : Measurable H) (hH₀ : ∀ x, 0 ≤ H x)
    (hH : Integrable (fun x => Real.exp (a * H x ^ β)) ((stdPi k).prod (gaussianReal 0 1))) :
    ∃ K > (0 : ℝ), ∃ b > (0 : ℝ), ∀ m : ℕ, 0 < m → ∀ δ : ℝ, 0 < δ →
      ∃ U : (Fin m → Fin k → ℝ) → ℝ≥0∞,
      (∫⁻ w, U w ∂Limits.weightLaw m k) ≤ ENNReal.ofReal (K*Real.exp (-(b*twoScale β m δ))) ∧
      ∀ᵐ w ∂Limits.weightLaw m k, ∀ P : Matrix (Fin m) (Fin m) ℝ,
        P.transpose = P → P * P = P → (∀ i, P i i ≤ 1/4) → P.trace ≤ D →
        ∀ F : Fin m → ℝ → ℝ, (∀ i, Measurable (F i)) → (∀ i y, |F i y| ≤ H (w i,y)) →
          stdPi m {e | δ ≤ |(∑ i, (F i (e i - (P *ᵥ e) i) -
            ∫ y, F i y ∂gaussianReal 0 1)) / m|} ≤ U w := by
  let μ := stdPi k
  let ν := gaussianReal 0 1
  let c := a/2/4^β/2
  have hc : 0 < c := by
    unfold c
    positivity
  let W := fun z => trialWeight (a/2) β (H z)
  have hi : Integrable W (μ.prod ν) := trialWeight_int ha hβ hHm hH₀ hH
  let V := fun x => 80 * ∫ y, W (x,y) ∂ν
  have hv : Integrable V μ := hi.integral_prod_left.const_mul _
  have hv₀ (x) : 0 ≤ V x := mul_nonneg (by norm_num) (integral_nonneg fun _ => trialWeight_nonneg _ _ _)
  let v := ∫ x, V x ∂μ
  have hv' : 0 ≤ v := integral_nonneg hv₀
  let b := min (c/2) (1/(4*(v+1)))
  have hb : 0 < b := lt_min (by positivity) (by positivity)
  let A := 2 * Real.exp D
  have ha' : 0 < A := by
    unfold A
    positivity
  refine ⟨A*(v+1)+Real.exp b,by positivity,b,hb,fun m hm δ hδ => ?_⟩
  let M := (m:ℝ)*δ
  have hm₀ : (0:ℝ) < m := Nat.cast_pos.2 hm
  have hM : 0 < M := mul_pos hm₀ hδ
  have : IsProbabilityMeasure (Limits.weightLaw m k) := by
    unfold Limits.weightLaw
    infer_instance
  by_cases hlarge : 1 ≤ m*δ^2
  case neg =>
    refine ⟨fun _ => 1,?_,Filter.Eventually.of_forall fun _ _ _ _ _ _ _ _ _ => prob_le_one⟩
    simp only [lintegral_const,measure_univ,mul_one]
    rw [← ENNReal.ofReal_one]
    apply ENNReal.ofReal_le_ofReal
    refine le_trans ?_ (mul_le_mul_of_nonneg_right
      (le_add_of_nonneg_left (show 0 ≤ A*(v+1) by positivity)) (Real.exp_pos _).le)
    rw [← Real.exp_add,Real.one_le_exp_iff]
    have hco : twoScale β m δ ≤ 1 := (min_le_left _ _).trans (not_le.1 hlarge).le
    nlinarith
  obtain ⟨t,ht,ht',hopt⟩ := trial_optimize m hm δ hδ hc v hv' hlarge β
  let C := fun w : Fin m → Fin k → ℝ => trialCost M c β t (fun i => V (w i))
  have hn (w) : 0 ≤ C w := trialCost_nonneg _ _ _ _ _ fun _ => hv₀ _
  obtain ⟨hint,hval⟩ := integrate_cost μ V hv M c β t m
  refine ⟨fun w => ENNReal.ofReal (A*C w),?_,?_⟩
  · change (∫⁻ w, ENNReal.ofReal (A * trialCost M c β t (fun i => V (w i))) ∂Measure.pi (fun _ : Fin m => μ)) ≤ _
    rw [← ofReal_integral_eq_lintegral_ofReal (hint.const_mul A)
      (ae_of_all _ fun w => mul_nonneg ha'.le (hn w)), integral_const_mul,hval]
    apply ENNReal.ofReal_le_ofReal
    refine (mul_le_mul_of_nonneg_left hopt ha'.le).trans ?_
    rw [← mul_assoc]
    exact mul_le_mul_of_nonneg_right (le_add_of_nonneg_right (Real.exp_pos _).le) (Real.exp_pos _).le
  have hgood : ∀ᵐ w ∂Limits.weightLaw m k, ∀ i, Integrable (fun y => W (w i,y)) ν :=
    ae_all_iff.2 fun i =>
      (measurePreserving_eval (fun _ : Fin m => μ) i).quasiMeasurePreserving.ae hi.prod_right_ae
  filter_upwards [hgood] with w hw
  intro P hs hP hd htr F hF hdom
  let S := fun (G : Fin m → ℝ → ℝ) (e : Fin m → ℝ) =>
    ∑ i, (G i (e i - (P *ᵥ e) i) - ∫ y, G i y ∂ν)
  let L := Real.exp D * C w
  have htail (G : Fin m → ℝ → ℝ) (hg : ∀ i, Measurable (G i)) (hd' : ∀ i y, |G i y| ≤ H (w i,y)) :
      stdPi m {e | M ≤ S G e} ≤ ENNReal.ofReal L := by
    refine le_trans (projected_trial P hs hP hd hc hβ hβ₁ hM ht.le ht'
      (fun i => V (w i)) (fun _ => hv₀ _) (fun i y => G i y - ∫ x, G i x ∂ν)
      (fun i => (hg i).sub_const _) ?_) (ENNReal.ofReal_le_ofReal
        (mul_le_mul_of_nonneg_right (Real.exp_le_exp.2 htr) (hn w)))
    intro i
    rw [show 2*c = a/2/4^β by
      unfold c
      ring]
    obtain ⟨h₁,h₂,h₃,h₄⟩ := centered_trial_moment (half_pos ha) hβ
      (hHm.comp measurable_prodMk_left) (hg i) (hd' i) (hw i)
    exact ⟨h₁,h₂,h₃,(mul_le_mul_of_nonneg_left h₄ (by norm_num : (0:ℝ) ≤ 4)).trans_eq
      (by
        simp only [V,W,ν,Function.comp_apply]
        ring)⟩
  have hneg := htail (-F) (fun i => (hF i).neg) (fun i y => by
    simpa only [Pi.neg_apply,abs_neg] using hdom i y)
  have hsub : {e | δ ≤ |S F e/m|} ⊆ {e | M ≤ S F e} ∪ {e | M ≤ S (-F) e} := by
    intro e he
    change δ ≤ |S F e / m| at he
    rw [abs_div,abs_of_pos hm₀,le_div_iff₀' hm₀] at he
    have hh : S (-F) e = -S F e := by
      simp only [S,Pi.neg_apply,integral_neg,← sum_neg_distrib]
      exact sum_congr rfl fun _ _ => by ring
    change M ≤ S F e ∨ M ≤ S (-F) e
    rw [hh]
    exact le_abs.mp he
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans
    ((add_le_add (htail F hF hdom) hneg).trans ?_))
  have hl : 0 ≤ L := mul_nonneg (Real.exp_pos _).le (hn _)
  rw [← ENNReal.ofReal_add hl hl, ← two_mul, show 2*L = A*C w from (mul_assoc _ _ _).symm]

end TensorEngine.VardimReal.BorelTails
