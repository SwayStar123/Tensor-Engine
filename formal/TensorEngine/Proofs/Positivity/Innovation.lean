/- A fresh Gaussian innovation is never cancelled (`fresh_gaussian_innovation` in `Proofs/Positivity.lean`): for
   S_j = c_j + σ_j z_j with z iid N(0, 1) and V = Σ σ_j², E|S|² ≥ V and P(|S|² < ε V) ≤ √(e ε) (Chernoff: the shift c
   only lowers E exp(-t |S|²)). -/
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
import Mathlib.MeasureTheory.Integral.Pi
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.Moments.Variance

open MeasureTheory ProbabilityTheory Real

namespace TensorEngine.Positivity

theorem gaussian_shift_sq_expand (c σ : ℝ) :
    (fun x : ℝ => (c + σ * x) ^ 2) = fun x => c ^ 2 + (2 * c * σ * x + σ ^ 2 * x ^ 2) := by
  ext x
  ring

theorem integrable_gaussian_linear (c σ : ℝ) :
    Integrable (fun x : ℝ => 2 * c * σ * x + σ ^ 2 * x ^ 2) (gaussianReal 0 1) :=
  (((memLp_id_gaussianReal 1).integrable le_rfl).const_mul _).add
    ((memLp_id_gaussianReal 2).integrable_sq.const_mul _)

/-- (c + σ z)² is integrable for z ~ N(0, 1). -/
theorem integrable_gaussian_shift_sq (c σ : ℝ) : Integrable (fun x : ℝ => (c + σ * x) ^ 2) (gaussianReal 0 1) := by
  rw [gaussian_shift_sq_expand]
  exact (integrable_const _).add (integrable_gaussian_linear c σ)

/-- E (c + σ z)² = c² + σ² for z ~ N(0, 1). -/
theorem gaussian_shift_sq (c σ : ℝ) : ∫ x, (c + σ * x) ^ 2 ∂gaussianReal 0 1 = c ^ 2 + σ ^ 2 := by
  have h1 : Integrable (fun x : ℝ => x) (gaussianReal 0 1) := (memLp_id_gaussianReal 1).integrable le_rfl
  have h2 : Integrable (fun x : ℝ => x ^ 2) (gaussianReal 0 1) := (memLp_id_gaussianReal 2).integrable_sq
  have hsq : ∫ x, x ^ 2 ∂gaussianReal 0 1 = 1 := by
    have := variance_eq_integral (μ := gaussianReal 0 1) (X := id) measurable_id.aemeasurable
    simpa [variance_id_gaussianReal] using this.symm
  rw [gaussian_shift_sq_expand, integral_add (integrable_const _) (integrable_gaussian_linear c σ),
    integral_add (h1.const_mul _) (h2.const_mul _), integral_const_mul, integral_const_mul, hsq,
    integral_id_gaussianReal]
  simp

/-- E exp(-t (c + σ z)²) ≤ (1 + 2 t σ²)^(-1/2) for z ~ N(0, 1), t ≥ 0. -/
theorem gaussian_shift_mgf_le (c σ t : ℝ) (ht : 0 ≤ t) :
    ∫ x, exp (-t * (c + σ * x) ^ 2) ∂gaussianReal 0 1 ≤ (√(1 + 2 * t * σ ^ 2))⁻¹ := by
  set a := t * σ ^ 2 + 1 / 2 with ha_def
  have ha : 0 < a := by positivity
  set m := t * c * σ / a
  rw [integral_gaussianReal_eq_integral_smul one_ne_zero]
  have hbound : ∀ x : ℝ, gaussianPDFReal 0 1 x • exp (-t * (c + σ * x) ^ 2)
      ≤ (√(2 * π))⁻¹ * exp (-a * (x + m) ^ 2) := by
    intro x
    simp only [gaussianPDFReal_def, smul_eq_mul, NNReal.coe_one, mul_one, sub_zero, mul_assoc]
    gcongr
    rw [← exp_add]
    apply exp_le_exp.mpr
    have hq : (t * c * σ) ^ 2 / a ≤ t * c ^ 2 := by
      rw [div_le_iff₀ ha, ha_def]
      nlinarith [mul_nonneg ht (sq_nonneg c)]
    have key : a * (x + m) ^ 2 = a * x ^ 2 + 2 * t * c * σ * x + (t * c * σ) ^ 2 / a := by
      simp only [m]
      field_simp
      ring
    have hl : -x ^ 2 / 2 + -t * (c + σ * x) ^ 2 = -(a * x ^ 2 + 2 * t * c * σ * x + t * c ^ 2) := by
      rw [ha_def]
      ring
    rw [hl, neg_mul, key]
    linarith
  have hint : Integrable (fun x : ℝ => (√(2 * π))⁻¹ * exp (-a * (x + m) ^ 2)) :=
    ((integrable_exp_neg_mul_sq ha).comp_add_right m).const_mul _
  calc ∫ x, gaussianPDFReal 0 1 x • exp (-t * (c + σ * x) ^ 2)
      ≤ ∫ x, (√(2 * π))⁻¹ * exp (-a * (x + m) ^ 2) :=
        integral_mono_of_nonneg (Filter.Eventually.of_forall fun x => by
          simp only [smul_eq_mul]
          exact mul_nonneg (gaussianPDFReal_nonneg _ _ _) (exp_pos _).le) hint
          (Filter.Eventually.of_forall hbound)
    _ = (√(2 * π))⁻¹ * √(π / a) := by
        rw [integral_const_mul, integral_add_right_eq_self (fun x => exp (-a * x ^ 2)) m, integral_gaussian]
    _ = (√(1 + 2 * t * σ ^ 2))⁻¹ := by
        have h2a : 1 + 2 * t * σ ^ 2 = 2 * a := by rw [ha_def]; ring
        rw [h2a, ← sqrt_inv, ← sqrt_inv, ← sqrt_mul (by positivity)]
        congr 1
        field_simp

/-- Π (1 + a_j) ≥ 1 + Σ a_j for a_j ≥ 0. -/
theorem one_add_sum_le_prod {ι : Type*} (s : Finset ι) (a : ι → ℝ) (ha : ∀ i, 0 ≤ a i) :
    1 + ∑ i ∈ s, a i ≤ ∏ i ∈ s, (1 + a i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert j s hj ih =>
    rw [Finset.sum_insert hj, Finset.prod_insert hj]
    have hs : 0 ≤ ∑ i ∈ s, a i := Finset.sum_nonneg fun i _ => ha i
    nlinarith [ha j]

/-- The innovation bound: for S = Σ_j (c_j + σ_j z_j)², z iid N(0, 1), V = Σ σ_j²: V ≤ E S and, for ε > 0,
P(S < ε V) ≤ √(e ε). -/
theorem gaussian_innovation (k : ℕ) (c σ : Fin k → ℝ) :
    let P := Measure.pi fun _ : Fin k => gaussianReal 0 1
    let S := fun z : Fin k → ℝ => ∑ j, (c j + σ j * z j) ^ 2
    let V := ∑ j, σ j ^ 2
    V ≤ ∫ z, S z ∂P ∧ ∀ ε : ℝ, 0 < ε → (P {z | S z < ε * V}).toReal ≤ √(exp 1 * ε) := by
  intro P S V
  have hmarg : ∀ (j : Fin k) (f : ℝ → ℝ), AEStronglyMeasurable f (gaussianReal 0 1) →
      ∫ z, f (z j) ∂P = ∫ x, f x ∂gaussianReal 0 1 := fun j f hf => by
    rw [← (measurePreserving_eval (μ := fun _ : Fin k => gaussianReal 0 1) j).map_eq] at hf ⊢
    exact (integral_map (measurable_pi_apply j).aemeasurable hf).symm
  have hint : ∀ j : Fin k, Integrable (fun z : Fin k → ℝ => (c j + σ j * z j) ^ 2) P := fun j => by
    have h2 := integrable_gaussian_shift_sq (c j) (σ j)
    have := (measurePreserving_eval (μ := fun _ : Fin k => gaussianReal 0 1) j).integrable_comp h2.aestronglyMeasurable
    exact this.mpr h2
  refine ⟨?_, fun ε hε => ?_⟩
  · simp only [S, V]
    rw [integral_finsetSum _ fun j _ => hint j]
    refine Finset.sum_le_sum fun j _ => ?_
    rw [hmarg j (fun x => (c j + σ j * x) ^ 2) (by fun_prop), gaussian_shift_sq]
    nlinarith [sq_nonneg (c j)]
  have hS : ∀ z, 0 ≤ S z := fun z => Finset.sum_nonneg fun j _ => sq_nonneg _
  have hV : 0 ≤ V := Finset.sum_nonneg fun j _ => sq_nonneg _
  rcases hV.eq_or_lt with hV0 | hVpos
  · have : {z | S z < ε * V} = ∅ := by
      ext z
      simp only [Set.mem_ofPred_eq, ← hV0, mul_zero, Set.mem_empty_iff_false, iff_false, not_lt]
      exact hS z
    rw [this, measure_empty, ENNReal.toReal_zero]
    exact sqrt_nonneg _
  set t := 1 / (2 * ε * V) with ht_def
  have ht : 0 ≤ t := by positivity
  have hprod : ∀ z, exp (-t * S z) = ∏ j, exp (-t * (c j + σ j * z j) ^ 2) := fun z => by
    simp only [S, Finset.mul_sum, exp_sum]
  have hEint : Integrable (fun z => exp (-t * S z)) P := by
    refine Integrable.of_bound (C := 1) ?_ (Filter.Eventually.of_forall fun z => ?_)
    · exact (by fun_prop : Measurable fun z => exp (-t * S z)).aestronglyMeasurable
    · rw [norm_of_nonneg (exp_pos _).le, exp_le_one_iff]
      nlinarith [hS z]
  have hmarkov := mul_meas_ge_le_integral_of_nonneg (Filter.Eventually.of_forall fun z => (exp_pos (-t * S z)).le)
    hEint (exp (-(1 / 2)))
  have hsub : {z | S z < ε * V} ⊆ {z | exp (-(1 / 2)) ≤ exp (-t * S z)} := fun z hz => by
    simp only [Set.mem_ofPred_eq] at hz ⊢
    apply exp_le_exp.mpr
    have : t * S z ≤ t * (ε * V) := mul_le_mul_of_nonneg_left hz.le ht
    have htV : t * (ε * V) = 1 / 2 := by rw [ht_def]; field_simp
    linarith
  have hmono : P.real {z | S z < ε * V} ≤ P.real {z | exp (-(1 / 2)) ≤ exp (-t * S z)} :=
    measureReal_mono hsub
  have hE : ∫ z, exp (-t * S z) ∂P ≤ (√(1 + 1 / ε))⁻¹ := by
    simp_rw [hprod]
    rw [integral_fintype_prod_eq_prod (fun _ x => exp (-t * (c _ + σ _ * x) ^ 2))]
    calc ∏ j, ∫ x, exp (-t * (c j + σ j * x) ^ 2) ∂gaussianReal 0 1
        ≤ ∏ j, (√(1 + 2 * t * σ j ^ 2))⁻¹ :=
          Finset.prod_le_prod₀ (fun j _ => integral_nonneg fun x => (exp_pos _).le)
            fun j _ => gaussian_shift_mgf_le _ _ _ ht
      _ = (√(∏ j, (1 + 2 * t * σ j ^ 2)))⁻¹ := by
          rw [Finset.prod_inv_distrib, sqrt_prod _ fun j _ => by positivity]
      _ ≤ (√(1 + 1 / ε))⁻¹ := by
          have h1 : 1 + 1 / ε = 1 + ∑ j, 2 * t * σ j ^ 2 := by
            rw [← Finset.mul_sum]
            simp only [V] at ht_def hVpos
            rw [ht_def]
            field_simp
          rw [h1]
          gcongr
          exact one_add_sum_le_prod _ _ fun j => by positivity
  have hP : P.real {z | S z < ε * V} ≤ exp (1 / 2) * (√(1 + 1 / ε))⁻¹ :=
    calc P.real {z | S z < ε * V} ≤ P.real {z | exp (-(1 / 2)) ≤ exp (-t * S z)} := hmono
      _ = exp (1 / 2) * (exp (-(1 / 2)) * P.real {z | exp (-(1 / 2)) ≤ exp (-t * S z)}) := by
          rw [← mul_assoc, ← exp_add]
          norm_num
      _ ≤ exp (1 / 2) * ∫ z, exp (-t * S z) ∂P := mul_le_mul_of_nonneg_left hmarkov (exp_pos _).le
      _ ≤ exp (1 / 2) * (√(1 + 1 / ε))⁻¹ := mul_le_mul_of_nonneg_left hE (exp_pos _).le
  calc (P {z | S z < ε * V}).toReal = P.real {z | S z < ε * V} := rfl
    _ ≤ exp (1 / 2) * (√(1 + 1 / ε))⁻¹ := hP
    _ ≤ √(exp 1 * ε) := by
        rw [show exp (1 / 2) = √(exp 1) by rw [← exp_half], ← div_eq_mul_inv, ← sqrt_div' _
          (by positivity : (0 : ℝ) ≤ 1 + 1 / ε)]
        apply sqrt_le_sqrt
        rw [div_le_iff₀ (by positivity)]
        have : 0 < exp 1 := exp_pos 1
        field_simp
        nlinarith

end TensorEngine.Positivity
