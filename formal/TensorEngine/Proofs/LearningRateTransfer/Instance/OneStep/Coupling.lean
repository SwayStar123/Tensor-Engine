import TensorEngine.Proofs.LearningRateTransfer.Instance.OneStep.Moments

/-! One-step tanh instance: Lipschitz and Cholesky increment bounds for the column coupling. -/

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

lemma gaussian_sq : (∫ z : ℝ, z ^ 2 ∂γ) = 1 := by
  have h := variance_of_integral_eq_zero (μ := γ) (X := fun z : ℝ => z)
    measurable_id.aemeasurable (by simp)
  simpa using h.symm

lemma gaussian_abs_le_one : (∫ z : ℝ, |z| ∂γ) ≤ 1 := by
  have hi := (memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable one_le_two
  have hs : Integrable (fun z : ℝ => z ^ 2) γ := (memLp_id_gaussianReal 2).integrable_sq
  calc
    _ ≤ ∫ z : ℝ, (z ^ 2 + 1) / 2 ∂γ :=
      integral_mono hi.abs ((hs.add (integrable_const _)).div_const 2) fun z => by
        change |z| ≤ (z ^ 2 + 1) / 2
        nlinarith [sq_nonneg (|z| - 1), sq_abs z]
    _ = 1 := by
      rw [integral_div, integral_add hs (integrable_const _), gaussian_sq]
      simp

lemma sqrt_beta_bounds : 0 ≤ Real.sqrt beta ∧ Real.sqrt beta ≤ 1 := by
  have hb : beta ≤ 1 := by
    calc
      _ ≤ ∫ _ : ℝ, (1 : ℝ) ∂γ :=
        integral_mono (integrable_d_sq continuous_H.measurable) (integrable_const _) fun z => by
          nlinarith [(d_bounds (H z)).1, (d_bounds (H z)).2]
      _ = 1 := by simp
  exact ⟨Real.sqrt_nonneg _, (Real.sqrt_le_sqrt hb).trans_eq Real.sqrt_one⟩

lemma integrable_abs_B : Integrable (fun w : ℝ × ℝ => |Real.sqrt beta * w.2|) columnLaw :=
  (((memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable one_le_two).const_mul _).abs.comp_snd γ

lemma mean_abs_B_le_one : (∫ w : ℝ × ℝ, |Real.sqrt beta * w.2| ∂columnLaw) ≤ 1 := by
  rw [integral_fun_snd (μ := γ) (ν := γ) (fun z : ℝ => |Real.sqrt beta * z|)]
  simp only [probReal_univ, one_smul]
  simp_rw [abs_mul, abs_of_nonneg sqrt_beta_bounds.1]
  rw [integral_const_mul]
  nlinarith [gaussian_abs_le_one, integral_nonneg (μ := γ) (f := fun z : ℝ => |z|) (fun z => abs_nonneg z),
    sqrt_beta_bounds.1, sqrt_beta_bounds.2]

lemma u_difference (s t : ℝ) (w : ℝ × ℝ) :
    |u s w - u t w| ≤ |s - t| * |Real.sqrt beta * w.2| := by
  have he : u s w - u t w = (s - t) * d w.1 * (Real.sqrt beta * w.2) := by
    dsimp [u]
    ring
  rw [he, abs_mul, abs_mul, abs_of_nonneg (d_bounds _).1]
  exact mul_le_mul_of_nonneg_right
    (mul_le_of_le_one_right (abs_nonneg _) (d_bounds _).2) (abs_nonneg _)

lemma X_difference (s t : ℝ) (w : ℝ × ℝ) :
    |X s w - X t w| ≤ |s - t| * |Real.sqrt beta * w.2| :=
  (abs_tanh_sub_le _ _).trans (u_difference s t w)

/-- The covariance bound (35) of docs/research/lr_transfer_instance.md. -/
theorem C_lipschitz (s t : ℝ) : |C s - C t| ≤ |s - t| := by
  rw [C, C, ← integral_sub (integrable_C s) (integrable_C t)]
  apply abs_integral_le_integral_abs.trans
  calc
    _ ≤ ∫ w : ℝ × ℝ, |s - t| * |Real.sqrt beta * w.2| ∂columnLaw :=
      integral_mono ((integrable_C s).sub (integrable_C t)).abs
        (integrable_abs_B.const_mul _) fun w => by
          dsimp only [Pi.sub_apply]
          rw [← mul_sub, abs_mul]
          exact (mul_le_mul_of_nonneg_right (Real.abs_tanh_lt_one w.1).le (abs_nonneg _)).trans
            (by simpa using X_difference s t w)
    _ ≤ |s - t| := by
      rw [integral_const_mul]
      exact mul_le_of_le_one_right (abs_nonneg _) mean_abs_B_le_one

/-- The derivative correlation bound (35) of docs/research/lr_transfer_instance.md. -/
theorem D_lipschitz (s t : ℝ) : |D s - D t| ≤ 2 * |s - t| := by
  rw [D, D, ← integral_sub (integrable_D s) (integrable_D t)]
  apply abs_integral_le_integral_abs.trans
  calc
    _ ≤ ∫ w : ℝ × ℝ, (2 * |s - t|) * |Real.sqrt beta * w.2| ∂columnLaw :=
      integral_mono ((integrable_D s).sub (integrable_D t)).abs
        (integrable_abs_B.const_mul _) fun w => by
          dsimp only [Pi.sub_apply]
          rw [← mul_sub, abs_mul, abs_of_nonneg (d_bounds _).1]
          calc
            _ ≤ |d (u s w) - d (u t w)| :=
              mul_le_of_le_one_left (abs_nonneg _) (d_bounds _).2
            _ ≤ 2 * |u s w - u t w| := d_lipschitz _ _
            _ ≤ _ := by nlinarith [u_difference s t w]
    _ ≤ 2 * |s - t| := by
      rw [integral_const_mul]
      exact mul_le_of_le_one_right (by positivity) mean_abs_B_le_one

/-- The column coupling has the squared L² increment required by the Gaussian coupling. -/
theorem X_increment_sq (s t : ℝ) :
    (∫ w, (X s w - X t w) ^ 2 ∂columnLaw) ≤ (s - t) ^ 2 := by
  have hi : Integrable (fun w => (X s w - X t w) ^ 2) columnLaw := by
    apply integrable_bounded (B := 4)
      (((continuous_X s).sub (continuous_X t)).pow 2).measurable.aestronglyMeasurable
    intro w
    change |(X s w - X t w) ^ 2| ≤ 4
    rw [abs_of_nonneg (sq_nonneg _)]
    have hb : |X s w - X t w| ≤ 2 := by
      calc
        _ ≤ |X s w| + |X t w| := abs_sub _ _
        _ ≤ 2 := by
          change |Real.tanh (u s w)| + |Real.tanh (u t w)| ≤ 2
          linarith [(Real.abs_tanh_lt_one (u s w)).le, (Real.abs_tanh_lt_one (u t w)).le]
    nlinarith [sq_abs (X s w - X t w), abs_nonneg (X s w - X t w)]
  have hB : Integrable (fun w : ℝ × ℝ => (Real.sqrt beta * w.2) ^ 2) columnLaw := by
    have hi : Integrable (fun z : ℝ => (Real.sqrt beta * z) ^ 2) γ :=
      ((memLp_id_gaussianReal 2).const_mul _).integrable_sq
    exact hi.comp_snd γ
  have hBmean : (∫ w : ℝ × ℝ, (Real.sqrt beta * w.2) ^ 2 ∂columnLaw) ≤ 1 := by
    rw [integral_fun_snd (μ := γ) (ν := γ) (fun z : ℝ => (Real.sqrt beta * z) ^ 2)]
    simp only [probReal_univ, one_smul]
    simp_rw [mul_pow]
    rw [integral_const_mul, gaussian_sq, mul_one]
    nlinarith [sqrt_beta_bounds.1, sqrt_beta_bounds.2]
  calc
    _ ≤ ∫ w : ℝ × ℝ, (s - t) ^ 2 * (Real.sqrt beta * w.2) ^ 2 ∂columnLaw :=
      integral_mono hi (hB.const_mul _) fun w => by
        have h := (sq_le_sq₀ (abs_nonneg _) (by positivity)).mpr (X_difference s t w)
        simpa only [mul_pow, sq_abs] using h
    _ ≤ (s - t) ^ 2 := by
      rw [integral_const_mul]
      exact mul_le_of_le_one_right (sq_nonneg _) hBmean

lemma q_pos : 0 < q := by
  have hq : 0 ≤ q := (moment_bounds (h := id) measurable_id).1
  by_contra hn
  have hz : q = 0 := le_antisymm (le_of_not_gt hn) hq
  have ha := (integral_eq_zero_iff_of_nonneg (μ := γ) (fun z : ℝ => sq_nonneg (Real.tanh z))
    (integrable_tanh_sq (h := id) measurable_id)).mp hz
  have : NullSingletonClass γ := nullSingletonClass_gaussianReal (by norm_num)
  have hne : ∀ᵐ z : ℝ ∂γ, z ≠ 0 := γ.ae_ne 0
  obtain ⟨z, hz, hne⟩ := (ha.and hne).exists
  have ht : Real.tanh z = 0 := sq_eq_zero_iff.mp hz
  exact hne (Real.tanh_injective (ht.trans Real.tanh_zero.symm))

private lemma derivative_moment_pos {h : ℝ → ℝ} (hh : Measurable h) :
    0 < ∫ z, d (h z) ^ 2 ∂γ := by
  have hd (z : ℝ) : 0 < d (h z) := by
    have ht := Real.abs_tanh_lt_one (h z)
    unfold d
    nlinarith [sq_abs (Real.tanh (h z)), abs_nonneg (Real.tanh (h z))]
  have hs : Function.support (fun z : ℝ => d (h z) ^ 2) = Set.univ := by
    ext z
    simp only [Function.mem_support, Set.mem_univ, iff_true]
    exact pow_ne_zero 2 (hd z).ne'
  rw [integral_pos_iff_support_of_nonneg (fun z => sq_nonneg _) (integrable_d_sq hh), hs]
  simp

/-- The second-layer derivative moment in (42) of docs/research/lr_transfer_instance.md is positive. -/
theorem beta_pos : 0 < beta := derivative_moment_pos continuous_H.measurable

lemma l2_inner_integral {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {f g : Ω → ℝ}
    (hf : MemLp f 2 μ) (hg : MemLp g 2 μ) :
    inner ℝ (hf.toLp f) (hg.toLp g) = ∫ w, f w * g w ∂μ := by
  rw [L2.inner_def]
  apply integral_congr_ae
  filter_upwards [hf.coeFn_toLp, hg.coeFn_toLp] with w hw hw'
  rw [hw, hw']
  simp only [Real.inner_apply]

lemma l2_norm_sq {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {f : Ω → ℝ}
    (hf : MemLp f 2 μ) : ‖hf.toLp f‖ ^ 2 = ∫ w, f w ^ 2 ∂μ := by
  rw [← real_inner_self_eq_norm_sq, l2_inner_integral]
  simp only [← sq]

lemma memLp_phi : MemLp (fun w : ℝ × ℝ => Real.tanh w.1) 2 columnLaw :=
  MemLp.of_bound (continuous_tanh'.comp continuous_fst).measurable.aestronglyMeasurable 1
    (Filter.Eventually.of_forall fun w => (Real.abs_tanh_lt_one w.1).le)

lemma memLp_X (s : ℝ) : MemLp (X s) 2 columnLaw :=
  MemLp.of_bound (continuous_X s).measurable.aestronglyMeasurable 1
    (Filter.Eventually.of_forall fun w => (Real.abs_tanh_lt_one (u s w)).le)

/-- The initial column activation as a vector in the coupling's Hilbert space. -/
def phiL2 : Lp ℝ 2 columnLaw := memLp_phi.toLp (fun w => Real.tanh w.1)

/-- The updated column activation in the same Hilbert space. -/
def xL2 (s : ℝ) : Lp ℝ 2 columnLaw := (memLp_X s).toLp (X s)

/-- The column residual after projecting off the initial activation. -/
def residualL2 (s : ℝ) : Lp ℝ 2 columnLaw := xL2 s - (C s / q) • phiL2

lemma phiL2_norm_sq : ‖phiL2‖ ^ 2 = q := by
  rw [phiL2, l2_norm_sq, integral_fun_fst (μ := γ) (ν := γ) (fun z : ℝ => Real.tanh z ^ 2)]
  simp [q]

lemma xL2_norm_sq (s : ℝ) : ‖xL2 s‖ ^ 2 = Q s := l2_norm_sq (memLp_X s)

lemma phiL2_inner_xL2 (s : ℝ) : inner ℝ phiL2 (xL2 s) = C s :=
  l2_inner_integral memLp_phi (memLp_X s)

lemma projection_norm_sq {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (x e : E) (c : ℝ) (he : ‖e‖ ^ 2 = q) (hc : inner ℝ x e = c) :
    ‖x - (c / q) • e‖ ^ 2 = ‖x‖ ^ 2 - c ^ 2 / q := by
  rw [norm_sub_sq_real, inner_smul_right, hc, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs, he]
  field_simp [q_pos.ne']
  ring

lemma residualL2_norm_sq (s : ℝ) : ‖residualL2 s‖ ^ 2 = Q s - C s ^ 2 / q := by
  rw [residualL2, projection_norm_sq _ _ _ phiL2_norm_sq
    (by rw [real_inner_comm, phiL2_inner_xL2]), xL2_norm_sq]

lemma residualL2_sub_norm_sq (s t : ℝ) :
    ‖residualL2 s - residualL2 t‖ ^ 2 = ‖xL2 s - xL2 t‖ ^ 2 - (C s - C t) ^ 2 / q := by
  have he : residualL2 s - residualL2 t = (xL2 s - xL2 t) - ((C s - C t) / q) • phiL2 := by
    rw [residualL2, residualL2, sub_sub_sub_comm, ← sub_smul, ← sub_div]
  rw [he, projection_norm_sq _ _ _ phiL2_norm_sq]
  rw [inner_sub_left]
  rw [show inner ℝ (xL2 s) phiL2 = C s from (real_inner_comm _ _).trans (phiL2_inner_xL2 s)]
  rw [show inner ℝ (xL2 t) phiL2 = C t from (real_inner_comm _ _).trans (phiL2_inner_xL2 t)]

lemma xL2_increment_sq (s t : ℝ) : ‖xL2 s - xL2 t‖ ^ 2 ≤ (s - t) ^ 2 := by
  have he : xL2 s - xL2 t = ((memLp_X s).sub (memLp_X t)).toLp (X s - X t) :=
    ((memLp_X s).toLp_sub (memLp_X t)).symm
  rw [he, l2_norm_sq]
  exact X_increment_sq s t

/-- The canonical two-Gaussian coupling contracts the column L² distance. -/
theorem cholesky_increment_sq (s t : ℝ) :
    (C s - C t) ^ 2 / q +
      (Real.sqrt (Q s - C s ^ 2 / q) - Real.sqrt (Q t - C t ^ 2 / q)) ^ 2 ≤ (s - t) ^ 2 := by
  have hn := abs_norm_sub_norm_le (residualL2 s) (residualL2 t)
  have hsq := (sq_le_sq₀ (abs_nonneg _) (norm_nonneg _)).mpr hn
  rw [sq_abs, residualL2_sub_norm_sq] at hsq
  have hs : Real.sqrt (Q s - C s ^ 2 / q) = ‖residualL2 s‖ := by
    rw [← residualL2_norm_sq, Real.sqrt_sq (norm_nonneg _)]
  have ht : Real.sqrt (Q t - C t ^ 2 / q) = ‖residualL2 t‖ := by
    rw [← residualL2_norm_sq, Real.sqrt_sq (norm_nonneg _)]
  rw [hs, ht]
  linarith [xL2_increment_sq s t]

end TensorEngine.LearningRateTransfer.Instance
