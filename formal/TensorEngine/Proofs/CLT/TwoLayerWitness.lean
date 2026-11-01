/- A nonhomogeneous activation and a non-energy test exercise propagated kernel fluctuations. -/
import TensorEngine.Proofs.CLT.GaussianVariancePositive
import TensorEngine.Proofs.CLT.TwoLayer

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Limits Programs

lemma gaussAvg_cos_mul (t : ℝ) (v : NNReal) :
    gaussAvg (fun x => Real.cos (t * x)) v = Real.exp (-(v : ℝ) * t ^ 2 / 2) := by
  have hi : Integrable (fun x : ℝ => Complex.exp ((t : ℂ) * x * Complex.I)) (gaussianReal 0 v) := by
    apply Integrable.of_bound (by fun_prop) 1
    exact Eventually.of_forall fun x => by simp [Complex.norm_exp]
  have h := congrArg (RCLike.re : ℂ → ℝ) (charFun_gaussianReal (μ := 0) (v := v) t)
  rw [charFun_apply_real, ← integral_re hi] at h
  simpa [gaussAvg, Complex.exp_re, ← Complex.ofReal_pow, neg_div] using h

lemma gaussAvg_cos (v : NNReal) : gaussAvg Real.cos v = Real.exp (-(v : ℝ) / 2) := by
  simpa using gaussAvg_cos_mul 1 v

lemma gaussAvg_cos_hasDerivAt {q : ℝ} (hq : 0 < q) :
    HasDerivAt (fun v : ℝ => gaussAvg Real.cos v.toNNReal) (-Real.exp (-q / 2) / 2) q := by
  have he : (fun v : ℝ => gaussAvg Real.cos v.toNNReal) =ᶠ[𝓝 q]
      (fun v => Real.exp (-v / 2)) := by
    filter_upwards [Ioi_mem_nhds hq] with v hv
    rw [gaussAvg_cos, Real.coe_toNNReal _ hv.le]
  have h := (((hasDerivAt_id q).neg).div_const 2).exp
  apply (h.congr_of_eventuallyEq he).congr_deriv
  change Real.exp (-q / 2) * (-1 / 2) = -Real.exp (-q / 2) / 2
  ring

def shiftedTanhEnergy : ℝ := gaussAvg (fun x => shiftedTanh x ^ 2) 1

lemma gaussAvg_shiftedTanh_sq_ge_one (v : NNReal) :
    1 ≤ gaussAvg (fun x => shiftedTanh x ^ 2) v := by
  have hmem : Integrable (fun x => shiftedTanh x ^ 2) (gaussianReal 0 v) :=
    (shiftedTanh_sq_memLp 0 v).integrable one_le_two
  have h := integral_mono (μ := gaussianReal 0 v) (integrable_const (1 : ℝ)) hmem
    (fun x => by nlinarith [shiftedTanh_lower x])
  simpa [gaussAvg] using h

lemma shiftedTanhEnergy_ge_one : 1 ≤ shiftedTanhEnergy := gaussAvg_shiftedTanh_sq_ge_one 1

lemma shiftedTanhEnergy_pos : 0 < shiftedTanhEnergy := lt_of_lt_of_le zero_lt_one shiftedTanhEnergy_ge_one

lemma shiftedTanh_growth (x : ℝ) : |shiftedTanh x| ≤ 3 * (1 + |x| ^ 0) := by
  have hlo := shiftedTanh_lower x
  have hhi : shiftedTanh x ≤ 3 := by
    have h := (abs_lt.mp (Real.abs_tanh_lt_one x)).2
    unfold shiftedTanh
    linarith
  rw [abs_of_nonneg (by linarith), pow_zero]
  linarith

lemma cos_growth (x : ℝ) : |Real.cos x| ≤ 1 * (1 + |x| ^ 0) := by
  have h := Real.abs_cos_le_one x
  norm_num only [pow_zero, one_mul]
  linarith

lemma shiftedTanh_cos_propagation_pos :
    0 < (-Real.exp (-shiftedTanhEnergy / 2) / 2) ^ 2 *
      Var[fun x => shiftedTanh x ^ 2; gaussianReal 0 1] := by
  apply mul_pos _ (shiftedTanh_sq_variance_pos 1 zero_lt_one)
  exact sq_pos_of_ne_zero (div_ne_zero (neg_ne_zero.mpr (Real.exp_ne_zero _)) (by norm_num))

lemma scaledGaussianSlope_cos {q : ℝ} (hq : 0 < q) :
    scaledGaussianSlope Real.cos 1 q = -Real.exp (-q / 2) / 2 := by
  have h := scaledGaussian_hasDerivAt Real.continuous_cos.measurable cos_growth 1 hq
  have he : (fun v : ℝ => ∫ z, Real.cos (1 * Real.sqrt v * z) ∂gaussianReal 0 1) =
      fun v => gaussAvg Real.cos v.toNNReal := by
    funext v
    simpa using scaledGaussianMean_eq Real.continuous_cos.measurable 1 v
  rw [he] at h
  exact h.unique (gaussAvg_cos_hasDerivAt hq)

lemma cos_scaled_variance_pos {q : ℝ} (hq : 0 < q) :
    0 < Var[fun z => Real.cos (Real.sqrt q * z); gaussianReal 0 1] := by
  have hs : Real.sqrt q ≠ 0 := (Real.sqrt_pos.mpr hq).ne'
  apply gaussian_variance_pos (by fun_prop) zero_lt_one
    (MemLp.of_bound (by fun_prop) 1 (Eventually.of_forall fun z => by
      simpa only [Real.norm_eq_abs] using Real.abs_cos_le_one (Real.sqrt q * z)))
  refine ⟨0, Real.pi / Real.sqrt q, ?_⟩
  have he : Real.sqrt q * (Real.pi / Real.sqrt q) = Real.pi := by
    field_simp
  rw [mul_zero, he, Real.cos_zero, Real.cos_pi]
  norm_num

lemma shiftedTanh_cos_fresh_variance_pos :
    0 < Var[fun z => Real.cos (Real.sqrt shiftedTanhEnergy * z); gaussianReal 0 1] :=
  cos_scaled_variance_pos shiftedTanhEnergy_pos

def shiftedTanhCosCovariance : Matrix (Fin 2) (Fin 2) ℝ :=
  twoStageCovariance
    Var[fun x => shiftedTanh x ^ 2; gaussianReal 0 1]
    Var[fun z => Real.cos (Real.sqrt shiftedTanhEnergy * z); gaussianReal 0 1]
    (-Real.exp (-shiftedTanhEnergy / 2) / 2)

lemma shiftedTanhCosCovariance_det_pos : 0 < shiftedTanhCosCovariance.det := by
  have he : shiftedTanhCosCovariance.det =
      Var[fun x => shiftedTanh x ^ 2; gaussianReal 0 1] *
        Var[fun z => Real.cos (Real.sqrt shiftedTanhEnergy * z); gaussianReal 0 1] := by
    rw [Matrix.det_fin_two]
    simp only [shiftedTanhCosCovariance, twoStageCovariance,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one]
    ring
  rw [he]
  exact mul_pos (shiftedTanh_sq_variance_pos 1 zero_lt_one) shiftedTanh_cos_fresh_variance_pos

lemma shiftedTanh_not_homogeneous :
    ¬ ∀ c y : ℝ, 0 ≤ c → shiftedTanh (c * y) = c * shiftedTanh y := by
  intro h
  have hz := h 0 0 le_rfl
  norm_num [shiftedTanh] at hz

/-- A nonhomogeneous nonlinear activation and cosine test have genuine propagated kernel noise.
    The jointly centered executed first-layer energy and second-layer statistic have nonsingular covariance. -/
theorem shiftedTanh_cos_joint_clt :
    0 < shiftedTanhCosCovariance.det ∧
      TendstoInDistribution
        (twoLayerJointStatistic 1 shiftedTanh Real.cos (fun _ : Fin 1 => 1)
          shiftedTanhEnergy (Real.exp (-shiftedTanhEnergy / 2))) atTop id
        (fun n => law 1 n 2) (multivariateGaussian 0 shiftedTanhCosCovariance) := by
  refine ⟨shiftedTanhCosCovariance_det_pos, ?_⟩
  have hq : twoLayerEnergy shiftedTanh 1 (fun _ : Fin 1 => 1) = shiftedTanhEnergy := by
    simp [twoLayerEnergy, Ops.meanSquare_eq, shiftedTanhEnergy, gaussAvg]
  have hm : (∫ z, Real.cos (1 * Real.sqrt shiftedTanhEnergy * z) ∂gaussianReal 0 1) =
      Real.exp (-shiftedTanhEnergy / 2) := by
    rw [scaledGaussianMean_eq Real.continuous_cos.measurable]
    simp only [one_mul]
    rw [gaussAvg_cos, Real.coe_toNNReal _ shiftedTanhEnergy_pos.le]
  have h := two_layer_joint_statistic_clt shiftedTanh_lip.continuous shiftedTanh_growth
    Real.continuous_cos cos_growth 1 1 (fun _ => 1) shiftedTanhEnergy hq shiftedTanhEnergy_pos
  simp only [one_mul] at hm
  simpa only [hm, Ops.meanSquare_eq, Fin.sum_univ_one, Finset.univ_unique, Finset.sum_singleton,
    Nat.cast_one, one_pow, div_one, Real.sqrt_one, one_mul,
    scaledGaussianSlope_cos shiftedTanhEnergy_pos, shiftedTanhCosCovariance] using h

#print axioms shiftedTanh_cos_propagation_pos
#print axioms shiftedTanh_cos_joint_clt

end TensorEngine.CLT
