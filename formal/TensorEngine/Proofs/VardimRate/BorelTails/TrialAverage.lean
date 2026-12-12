import TensorEngine.Proofs.VardimRate.BorelTails.TrialSection

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

variable {Ω Γ : Type} [MeasurableSpace Ω] [MeasurableSpace Γ]
  {c β M t : ℝ} {m : ℕ}

private lemma integrate_cost (μ : Measure Ω) [IsProbabilityMeasure μ]
    (V : Ω → ℝ) (hv : Integrable V μ) (M c β t : ℝ) (m : ℕ) :
    let P := Measure.pi fun _ : Fin m => μ
    let C := fun x : Fin m → Ω => trialCost M c β t (fun i => V (x i))
    Integrable C P ∧ (∫ x, C x ∂P) =
      m * (∫ z, V z ∂μ) / (M^2 * Real.exp (c*M^β)) +
        (1 + t^2 * (∫ z, V z ∂μ))^m / Real.exp (t*M) := by
  let P := Measure.pi fun _ : Fin m => μ
  have he (i : Fin m) : Integrable (fun x : Fin m → Ω => V (x i)) P :=
    (measurePreserving_eval (fun _ : Fin m => μ) i).integrable_comp_of_integrable hv
  have heq (i : Fin m) : (∫ x : Fin m → Ω, V (x i) ∂P) = ∫ z, V z ∂μ :=
    integral_comp_eval (μ := fun _ : Fin m => μ) (i := i) hv.aestronglyMeasurable
  let G := fun z => 1+t^2*V z
  have hg : Integrable G μ := (integrable_const 1).fun_add (hv.const_mul _)
  have hsum : Integrable (fun x : Fin m → Ω => ∑ i, V (x i)) P :=
    integrable_finsetSum _ fun i _ => he i
  have hprod : Integrable (fun x : Fin m → Ω => ∏ i, G (x i)) P :=
    Integrable.fintype_prod (μ := fun _ : Fin m => μ) (f := fun _ => G) fun _ => hg
  refine ⟨(hsum.div_const _).add (hprod.div_const _), ?_⟩
  have hp : (∫ x : Fin m → Ω, ∏ i, G (x i) ∂P) = (∫ z, G z ∂μ)^m := by
    simpa only [Fintype.card_fin] using integral_fintype_prod_eq_pow (ι := Fin m) (μ := μ) G
  have hg' : (∫ z, G z ∂μ) = 1+t^2*(∫ z, V z ∂μ) := by
    unfold G
    rw [integral_add (integrable_const _) (hv.const_mul _), integral_const_mul]
    simp
  change (∫ x, (∑ i, V (x i))/(M^2*Real.exp (c*M^β)) + (∏ i, G (x i))/Real.exp (t*M) ∂P) = _
  rw [integral_add (hsum.div_const _) (hprod.div_const _), integral_div, integral_div,
    integral_finsetSum _ (fun i _ => he i), hp, hg']
  simp [heq]

/-- Factor the conditional exponential bound over the iid past rows, not the selected tests. -/
lemma trial_average (μ : Measure Ω) (ν : Measure Γ)
    [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    (hc : 0 < c) (hβ : 0 < β) (hβ₁ : β ≤ 1) (hM : 0 < M)
    (ht : 0 ≤ t) (ht' : t ≤ c*M^(β-1))
    (V : Ω → ℝ) (hv : Integrable V μ) (hvn : ∀ x, 0 ≤ V x)
    (X : (Fin m → Ω) × Γ → Fin m → ℝ) (hX : Measurable X)
    (hi : ∀ᵐ w ∂Measure.pi (fun _ : Fin m => μ), ∀ i,
      Integrable (fun y => X (w,y) i) ν ∧ (∫ y, X (w,y) i ∂ν) = 0 ∧
      Integrable (fun y => trialWeight c β (X (w,y) i)) ν ∧
      (∫ y, trialWeight c β (X (w,y) i) ∂ν) ≤ V (w i)) :
    ((Measure.pi fun _ : Fin m => μ).prod (Measure.pi fun _ : Fin m => ν))
      {e | M ≤ ∑ i, X (e.1,e.2 i) i} ≤
        ENNReal.ofReal (m * (∫ z, V z ∂μ) / (M^2 * Real.exp (c*M^β)) +
          (1 + t^2 * (∫ z, V z ∂μ))^m / Real.exp (t*M)) := by
  obtain ⟨hint, hval⟩ := integrate_cost μ V hv M c β t m
  have hm : MeasurableSet {e : (Fin m → Ω) × (Fin m → Γ) | M ≤ ∑ i, X (e.1,e.2 i) i} :=
    measurableSet_le measurable_const (by fun_prop)
  rw [Measure.prod_apply hm, ← hval, ofReal_integral_eq_lintegral_ofReal hint
    (ae_of_all _ fun w => trialCost_nonneg _ _ _ _ _ fun i => hvn (w i))]
  refine lintegral_mono_ae ?_
  filter_upwards [hi] with w hw
  exact trial_section ν hc hβ hβ₁ hM ht ht' (fun i => V (w i)) (fun _ => hvn _)
    (fun i y => X (w,y) i) (fun i => (measurable_pi_apply i).comp
      (hX.comp measurable_prodMk_left)) hw

/-- The two-scale cost at raw width x and absolute tolerance t. -/
def twoScale (β x t : ℝ) : ℝ := min (x * t^2) ((x * t)^β)

/-- Optimize the tilt between the variance scale and the single-row cutoff. -/
lemma trial_optimize (m : ℕ) (hm : 0 < m) (δ : ℝ) (hδ : 0 < δ)
    (hc : 0 < c) (V : ℝ) (hv : 0 ≤ V) (hlarge : 1 ≤ m*δ^2) (β : ℝ) :
    let M := (m:ℝ)*δ
    let b := min (c/2) (1/(4*(V+1)))
    ∃ t > (0:ℝ), t ≤ c*M^(β-1) ∧
      m * V / (M^2 * Real.exp (c*M^β)) + (1+t^2*V)^m / Real.exp (t*M) ≤
        (V+1) * Real.exp (-(b*twoScale β m δ)) := by
  let M := (m:ℝ)*δ
  let b := min (c/2) (1/(4*(V+1)))
  let t := min (c*M^(β-1)) (δ/(2*(V+1)))
  have hm₀ : (0:ℝ) < m := Nat.cast_pos.2 hm
  have hM : 0 < M := mul_pos hm₀ hδ
  have ht : 0 < t := lt_min (by positivity) (by positivity)
  have hb : 0 < b := lt_min (by positivity) (by positivity)
  let A := twoScale β m δ
  have h₁ : b*A ≤ c/2*M^β := mul_le_mul (min_le_left _ _) (min_le_right _ _)
    (le_min (by positivity) (by positivity)) (by positivity)
  have h₂ : b*A ≤ 1/(4*(V+1))*(m*δ^2) := mul_le_mul (min_le_right _ _) (min_le_left _ _)
    (le_min (by positivity) (by positivity)) (by positivity)
  have h₃ : b*A ≤ t*M/2 := by
    unfold t
    rw [min_mul_of_nonneg _ _ hM.le, le_div_iff₀ (by norm_num)]
    refine le_min ?_ ?_
    · rw [mul_assoc c, ← Real.rpow_add_one hM.ne', sub_add_cancel]
      linarith
    · refine (mul_le_mul_of_nonneg_right h₂ zero_le_two).trans_eq ?_
      unfold M
      field_simp
      ring
  have htv : t * V ≤ δ/2 := by
    have hh := (le_div_iff₀ (by positivity : 0 < 2*(V+1))).1
      (show t ≤ δ/(2*(V+1)) from min_le_right _ _)
    linarith
  refine ⟨t,ht,min_le_left _ _,?_⟩
  rw [add_mul, one_mul]
  refine add_le_add ?_ ?_
  · rw [← div_div, div_eq_mul_inv, ← Real.exp_neg]
    have hmv : (m:ℝ) ≤ M^2 := by
      unfold M
      linarith [mul_le_mul_of_nonneg_left hlarge hm₀.le]
    refine mul_le_mul ((div_le_iff₀ (by positivity : 0 < M^2)).2 ?_)
      (Real.exp_le_exp.2 ?_) (Real.exp_pos _).le hv
    · simpa only [mul_comm] using mul_le_mul_of_nonneg_right hmv hv
    · change -(c*M^β) ≤ -(b*A)
      linarith [mul_pos hc (Real.rpow_pos_of_pos hM β)]
  · rw [div_le_iff₀ (Real.exp_pos _)]
    refine (pow_le_pow_left₀ (by positivity)
      (show 1+t^2*V ≤ Real.exp (t^2*V) by linarith [Real.add_one_le_exp (t^2*V)]) m).trans ?_
    rw [← Real.exp_nat_mul, ← Real.exp_add]
    apply Real.exp_le_exp.2
    change (m:ℝ)*(t^2*V) ≤ -(b*A) + t*M
    unfold M at *
    linarith [mul_le_mul_of_nonneg_left htv (mul_pos hm₀ ht).le]

end TensorEngine.VardimReal.BorelTails
