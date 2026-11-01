import TensorEngine.Proofs.UniformInTime.Event
import TensorEngine.Proofs.UniformInTime.OrderOne

/-! Concentration and union bounds for the order-one initialization event for the existing executed weight law. -/

open MeasureTheory ProbabilityTheory Filter TensorEngine.Programs
open scoped Topology BigOperators Matrix.Norms.L2Operator

namespace TensorEngine.UniformInTime.Tanh

noncomputable section

private lemma gaussian_exp_sq_density (c v : ℝ) :
    gaussianPDFReal 0 1 v * Real.exp (c * v ^ 2) =
      (Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-(1 / 2 - c) * v ^ 2) := by
  simp only [gaussianPDFReal_def, NNReal.coe_one, mul_one, sub_zero, one_div]
  rw [mul_assoc, ← Real.exp_add]
  congr 2
  ring

private lemma gaussian_exp_sq_integrable {c : ℝ} (hc : c < 1 / 2) :
    Integrable (fun v : ℝ => Real.exp (c * v ^ 2)) (gaussianReal 0 1) := by
  rw [gaussianReal_of_var_ne_zero _ one_ne_zero,
    integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF _ _)
      (ae_of_all _ fun _ => gaussianPDF_lt_top)]
  simp only [toReal_gaussianPDF, smul_eq_mul, gaussian_exp_sq_density]
  exact (integrable_exp_neg_mul_sq (by linarith : 0 < 1 / 2 - c)).const_mul _

private lemma gaussian_exp_sq_integral {c : ℝ} (hc : c < 1 / 2) :
    (∫ v : ℝ, Real.exp (c * v ^ 2) ∂gaussianReal 0 1) = Real.sqrt ((1 - 2 * c)⁻¹) := by
  rw [integral_gaussianReal_eq_integral_smul one_ne_zero]
  simp only [smul_eq_mul, gaussian_exp_sq_density, integral_const_mul]
  rw [integral_gaussian, ← Real.sqrt_inv, ← Real.sqrt_mul (by positivity : 0 ≤ (2 * Real.pi)⁻¹)]
  congr 1
  have hp : Real.pi ≠ 0 := ne_of_gt Real.pi_pos
  have hc' : 1 / 2 - c ≠ 0 := by linarith
  have hc'' : 1 - 2 * c ≠ 0 := by linarith
  field_simp

private lemma gaussian_exp_eighth_memLp :
    MemLp (fun v : ℝ => Real.exp (v ^ 2 / 8)) 2 (gaussianReal 0 1) := by
  apply (memLp_two_iff_integrable_sq (by fun_prop)).mpr
  have he : (fun v : ℝ => Real.exp (v ^ 2 / 8) ^ 2) = fun v => Real.exp ((1 / 4) * v ^ 2) := by
    ext v
    rw [← Real.exp_nat_mul]
    congr 1
    ring
  rw [he]
  exact gaussian_exp_sq_integrable (by norm_num)

private lemma gaussian_exp_eighth_mean :
    (∫ v : ℝ, Real.exp (v ^ 2 / 8) ∂gaussianReal 0 1) ≤ 6 / 5 := by
  have he : (fun v : ℝ => Real.exp (v ^ 2 / 8)) = fun v => Real.exp ((1 / 8) * v ^ 2) := by
    ext v
    congr 1
    ring
  rw [he, gaussian_exp_sq_integral (by norm_num)]
  rw [show ((1 - 2 * (1 / 8 : ℝ))⁻¹) = 4 / 3 by norm_num]
  have hh := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 4 / 3)
  nlinarith [Real.sqrt_nonneg (4 / 3)]

private lemma gaussian_exp_eighth_variance :
    Var[fun v : ℝ => Real.exp (v ^ 2 / 8); gaussianReal 0 1] ≤ 1 / 6 := by
  rw [variance_eq_sub gaussian_exp_eighth_memLp]
  have h1 : (∫ v : ℝ, Real.exp (v ^ 2 / 8) ∂gaussianReal 0 1) = Real.sqrt (4 / 3) := by
    convert gaussian_exp_sq_integral (c := 1 / 8) (by norm_num) using 1
    · congr 1
      ext v
      congr 1
      ring
    · norm_num
  have h2 : (∫ v : ℝ, (Real.exp (v ^ 2 / 8)) ^ 2 ∂gaussianReal 0 1) = Real.sqrt 2 := by
    convert gaussian_exp_sq_integral (c := 1 / 4) (by norm_num) using 1
    · congr 1
      ext v
      rw [← Real.exp_nat_mul]
      congr 1
      ring
    · norm_num
  simp only [Pi.pow_apply, h1, h2, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 4 / 3)]
  have hh := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)
  nlinarith [Real.sqrt_nonneg 2]

/-- The source's exponential readout-moment failure term is exactly available under `weightsLaw`. -/
theorem readout_exp_bad_le {n : ℕ} (hn : 0 < n) :
    weightsLaw n {w | ¬ (∑ i, Real.exp (a (coordinates w) i ^ 2 / 8)) / n ≤ 2} ≤
      ENNReal.ofReal (25 / (96 * n)) := by
  have ha (w : Weights n) : a (coordinates w) = w.v := by
    funext i
    exact (forward_coordinates hn w).2.2.1 i
  simp_rw [ha]
  have hm : MeasurableSet {v : Fin n → ℝ | ¬ (∑ i, Real.exp (v i ^ 2 / 8)) / n ≤ 2} :=
    (measurableSet_le (show Measurable (fun v : Fin n → ℝ =>
      (∑ i, Real.exp (v i ^ 2 / 8)) / n) by fun_prop) measurable_const).compl
  change weightsLaw n (Weights.v ⁻¹' {v : Fin n → ℝ | ¬ (∑ i, Real.exp (v i ^ 2 / 8)) / n ≤ 2}) ≤ _
  rw [← Measure.map_apply measurable_v hm, readout_law]
  have hb := lln_pi_gen (gaussianReal 0 1) gaussian_exp_eighth_memLp hn (by norm_num : (0 : ℝ) < 4 / 5)
  apply (measure_mono ?_).trans (hb.trans ?_)
  · intro v hv
    change ¬ (∑ i, Real.exp (v i ^ 2 / 8)) / n ≤ 2 at hv
    have hh := gaussian_exp_eighth_mean
    change 4 / 5 ≤ |(∑ i, Real.exp (v i ^ 2 / 8)) / n - ∫ x : ℝ, Real.exp (x ^ 2 / 8) ∂gaussianReal 0 1|
    exact (le_abs_self _).trans' (by linarith [not_le.mp hv])
  · apply ENNReal.ofReal_le_ofReal
    have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
    calc
      _ ≤ (1 / 6 : ℝ) / (n * (4 / 5) ^ 2) :=
        div_le_div_of_nonneg_right gaussian_exp_eighth_variance (by positivity)
      _ = _ := by ring

/-- The exponential readout component holds with probability tending to one. -/
theorem readout_exp_bad_tendsto :
    Tendsto (fun n => weightsLaw n {w | ¬ (∑ i, Real.exp (a (coordinates w) i ^ 2 / 8)) / n ≤ 2})
      atTop (𝓝 0) := by
  have hp : Tendsto (fun n : ℕ => ENNReal.ofReal (25 / (96 * (n : ℝ)))) atTop (𝓝 0) := by
    simpa only [div_div, ENNReal.ofReal_zero] using ENNReal.tendsto_ofReal
      ((tendsto_const_nhds (x := (25 / 96 : ℝ))).div_atTop (tendsto_natCast_atTop_atTop (R := ℝ)))
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hp
    (Eventually.of_forall fun _ => zero_le)
  exact eventually_atTop.mpr ⟨1, fun n hn => readout_exp_bad_le (by omega)⟩

private lemma gaussian_square_mean : (∫ v : ℝ, v ^ 2 ∂gaussianReal 0 1) = 1 := by
  have hh := variance_eq_sub (memLp_id_gaussianReal (μ := 0) (v := 1) 2)
  simpa only [variance_id_gaussianReal, NNReal.coe_one, Pi.pow_apply, id_eq,
    integral_id_gaussianReal, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, sub_zero] using hh.symm

private lemma gaussian_square_variance : Var[fun v : ℝ => v ^ 2; gaussianReal 0 1] = 2 := by
  rw [variance_eq_sub (gaussian_pow_memLp 1 2)]
  simp only [Pi.pow_apply, ← pow_mul, (gaussian_moments 1).1, gaussian_square_mean]
  norm_num

/-- Chebyshev replaces the source's readout-norm Chernoff term by `512 / (81 n)`. -/
theorem readout_norm_bad_le {n : ℕ} (hn : 0 < n) :
    weightsLaw n {w | ¬ norm₂ (a (coordinates w)) ≤ 5 / 4} ≤
      ENNReal.ofReal (512 / (81 * n)) := by
  have ha (w : Weights n) : a (coordinates w) = w.v := by
    funext i
    exact (forward_coordinates hn w).2.2.1 i
  have he : {w : Weights n | ¬ norm₂ (a (coordinates w)) ≤ 5 / 4} =
      Weights.v ⁻¹' {v : Fin n → ℝ | 25 / 16 < (∑ i, v i ^ 2) / n} := by
    ext w
    simp only [Set.mem_ofPred_eq, Set.mem_preimage, not_le, ha, ← norm₂_sq]
    have hh := norm₂_nonneg w.v
    constructor <;> intro h <;> nlinarith
  have hm : MeasurableSet {v : Fin n → ℝ | 25 / 16 < (∑ i, v i ^ 2) / n} :=
    measurableSet_lt measurable_const (by fun_prop)
  rw [he, ← Measure.map_apply measurable_v hm, readout_law]
  have hb := lln_pi_gen (gaussianReal 0 1) (gaussian_pow_memLp 1 2) hn (by norm_num : (0 : ℝ) < 9 / 16)
  apply (measure_mono ?_).trans (hb.trans ?_)
  · intro v hv
    change 25 / 16 < (∑ i, v i ^ 2) / n at hv
    change 9 / 16 ≤ |(∑ i, v i ^ 2) / n - ∫ x : ℝ, x ^ 2 ∂gaussianReal 0 1|
    rw [gaussian_square_mean]
    exact (le_abs_self _).trans' (by linarith)
  · apply ENNReal.ofReal_le_ofReal
    rw [gaussian_square_variance]
    exact le_of_eq (by ring)

/-- The order-one readout-norm component holds with probability tending to one. -/
theorem readout_norm_bad_tendsto :
    Tendsto (fun n => weightsLaw n {w | ¬ norm₂ (a (coordinates w)) ≤ 5 / 4}) atTop (𝓝 0) := by
  have hp : Tendsto (fun n : ℕ => ENNReal.ofReal (512 / (81 * (n : ℝ)))) atTop (𝓝 0) := by
    simpa only [div_div, ENNReal.ofReal_zero] using ENNReal.tendsto_ofReal
      ((tendsto_const_nhds (x := (512 / 81 : ℝ))).div_atTop (tendsto_natCast_atTop_atTop (R := ℝ)))
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hp
    (Eventually.of_forall fun _ => zero_le)
  exact eventually_atTop.mpr ⟨1, fun n hn => readout_norm_bad_le (by omega)⟩

/-- Union bound for the five order-one initialization failures. -/
theorem order_one_event_bad_union_le (n : ℕ) : weightsLaw n {w | ¬ OrderOneEvent (coordinates w)} ≤
    weightsLaw n {w | ¬ ‖A (coordinates w)‖ ≤ 8} +
    weightsLaw n {w | ¬ norm₂ (a (coordinates w)) ≤ 5 / 4} +
    weightsLaw n {w | ¬ (∑ i, Real.exp (a (coordinates w) i ^ 2 / 8)) / n ≤ 2} +
    weightsLaw n {w | ¬ (2 ^ 14 : ℝ)⁻¹ ≤ norm₂ (z (coordinates w)) ^ 2} +
    weightsLaw n {w | ¬ |out (coordinates w)| ≤ (2 ^ 32 : ℝ)⁻¹} := by
  let E₁ : Set (Weights n) := {w | ¬ ‖A (coordinates w)‖ ≤ 8}
  let E₂ : Set (Weights n) := {w | ¬ norm₂ (a (coordinates w)) ≤ 5 / 4}
  let E₃ : Set (Weights n) := {w | ¬ (∑ i, Real.exp (a (coordinates w) i ^ 2 / 8)) / n ≤ 2}
  let E₄ : Set (Weights n) := {w | ¬ (2 ^ 14 : ℝ)⁻¹ ≤ norm₂ (z (coordinates w)) ^ 2}
  let E₅ : Set (Weights n) := {w | ¬ |out (coordinates w)| ≤ (2 ^ 32 : ℝ)⁻¹}
  have hsub : {w | ¬ OrderOneEvent (coordinates w)} ⊆ (((E₁ ∪ E₂) ∪ E₃) ∪ E₄) ∪ E₅ := by
    intro w hw
    by_contra hh
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_not, E₁, E₂, E₃, E₄, E₅] at hh
    exact hw ⟨hh.1.1.1.1, hh.1.1.1.2, hh.1.2, hh.1.1.2, hh.2⟩
  calc
    _ ≤ weightsLaw n ((((E₁ ∪ E₂) ∪ E₃) ∪ E₄) ∪ E₅) := measure_mono hsub
    _ ≤ weightsLaw n (((E₁ ∪ E₂) ∪ E₃) ∪ E₄) + weightsLaw n E₅ := measure_union_le _ _
    _ ≤ (weightsLaw n ((E₁ ∪ E₂) ∪ E₃) + weightsLaw n E₄) + weightsLaw n E₅ :=
      add_le_add (measure_union_le _ _) le_rfl
    _ ≤ ((weightsLaw n (E₁ ∪ E₂) + weightsLaw n E₃) + weightsLaw n E₄) + weightsLaw n E₅ :=
      add_le_add (add_le_add (measure_union_le _ _) le_rfl) le_rfl
    _ ≤ _ := add_le_add (add_le_add (add_le_add (measure_union_le _ _) le_rfl) le_rfl) le_rfl

/-- Explicit failure bound for the order-one initialization event, using only proved concentration estimates. -/
theorem order_one_event_bad_le {n : ℕ} (hn : 0 < n) :
    weightsLaw n {w | ¬ OrderOneEvent (coordinates w)} ≤
      ENNReal.ofReal ((81 * Real.exp (-8)) ^ n) + ENNReal.ofReal (512 / (81 * n)) +
      ENNReal.ofReal (25 / (96 * n)) + ENNReal.ofReal (268500992 / n) +
      ENNReal.ofReal ((2 ^ 64 : ℝ) / n) := by
  apply (order_one_event_bad_union_le n).trans
  apply add_le_add
  · exact add_le_add (add_le_add (add_le_add (operator_bad_le n) (readout_norm_bad_le hn))
      (readout_exp_bad_le hn)) (second_feature_bad_le hn)
  · have ho := output_bad_le hn (by positivity : 0 < (2 ^ 32 : ℝ)⁻¹)
    norm_num [div_eq_mul_inv] at ho ⊢
    exact ho

/-- The five order-one initialization components hold simultaneously with probability tending to one. -/
theorem order_one_event_bad_tendsto :
    Tendsto (fun n => weightsLaw n {w | ¬ OrderOneEvent (coordinates w)}) atTop (𝓝 0) := by
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
    (by simpa using (((operator_bad_tendsto.add readout_norm_bad_tendsto).add readout_exp_bad_tendsto).add
      feature_bad_tendsto).add (output_bad_tendsto (β := (2 ^ 32 : ℝ)⁻¹) (by positivity)))
    (fun _ => zero_le) order_one_event_bad_union_le

end

end TensorEngine.UniformInTime.Tanh
