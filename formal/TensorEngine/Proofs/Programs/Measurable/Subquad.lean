/- Subquadratic-exponential Gaussian moments (P76 (6.2)–(6.5), gap G5a, Theorem B).

   Y_β(a) = (1 − β/2) a (2aβ)^{β/(2−β)} satisfies a t^β ≤ t²/4 + Y_β(a) (`mul_rpow_le_youngY`, weighted AM–GM with
   weights β/2, 1 − β/2), hence M_j(a, β) = E|N|^j e^{a|N|^β} ≤ e^{Y_β(a)} 2^{(j+1)/2} 2^{j/2}Γ((j+1)/2)/√π
   (`subquad_moment_le`), and for G ~ N(0, Σ) on ℝ^m with τ = ‖Σ‖, E e^{a‖G‖^β} ≤ √2^m e^{Y_β(aτ^{β/2})}
   (`subquad_young_gaussian_mgf`). -/
import TensorEngine.Proofs.Programs.Measurable.GaussStein
import Mathlib.MeasureTheory.Integral.Gamma
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral

open MeasureTheory ProbabilityTheory Real Filter Set Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.Programs.Measurable

/-- Y_β(a) = (1 − β/2) a (2aβ)^{β/(2−β)} (6.2). -/
def youngY (β a : ℝ) : ℝ := (1 - β / 2) * a * (2 * a * β) ^ (β / (2 - β))

lemma youngY_nonneg {β a : ℝ} (hβ0 : 0 ≤ β) (hβ2 : β < 2) (ha : 0 ≤ a) : 0 ≤ youngY β a :=
  mul_nonneg (mul_nonneg (by linarith) ha) (rpow_nonneg (by positivity) _)

/-- P76 (6.3): a t^β ≤ t²/4 + Y_β(a) for a, t ≥ 0 and 0 < β < 2. -/
theorem mul_rpow_le_youngY {β a t : ℝ} (hβ0 : 0 < β) (hβ2 : β < 2) (ha : 0 ≤ a) (ht : 0 ≤ t) :
    a * t ^ β ≤ t ^ 2 / 4 + youngY β a := by
  have hY := youngY_nonneg hβ0.le hβ2 ha
  rcases ha.eq_or_lt with rfl | ha
  · simp only [zero_mul]
    positivity
  rcases ht.eq_or_lt with rfl | ht
  · rw [zero_rpow hβ0.ne', mul_zero]
    positivity
  have h2β : 0 < 2 - β := by linarith
  set u := 2 * a * β
  have hu : 0 < u := by positivity
  set p₁ := t ^ 2 / (2 * β)
  set p₂ := a * u ^ (β / (2 - β))
  have hp₁ : 0 < p₁ := by positivity
  have hp₂ : 0 < p₂ := by positivity
  have hAM := geom_mean_le_arith_mean2_weighted (w₁ := β / 2) (w₂ := 1 - β / 2) (by positivity)
    (by linarith) hp₁.le hp₂.le (by ring)
  have hlhs : p₁ ^ (β / 2) * p₂ ^ (1 - β / 2) = a * t ^ β := by
    rw [rpow_def_of_pos hp₁, rpow_def_of_pos hp₂, ← exp_add, rpow_def_of_pos ht, ← exp_log ha, ← exp_add]
    congr 1
    have hlu : log u = log 2 + log a + log β := by
      simp only [u]
      rw [log_mul (by positivity) hβ0.ne', log_mul (by norm_num) ha.ne']
    simp only [p₁, p₂]
    rw [log_div (by positivity) (by positivity), log_mul ha.ne' (by positivity), log_rpow hu, log_pow,
      log_mul (by norm_num) hβ0.ne', hlu]
    field_simp
    ring
  have hrhs : β / 2 * p₁ + (1 - β / 2) * p₂ = t ^ 2 / 4 + youngY β a := by
    simp only [p₁, p₂, u, youngY]
    field_simp
    ring
  linarith

lemma hexp_split (x : ℝ) : exp (-(1 / 4) * x ^ 2) = exp (-(x ^ 2 / 2)) * exp (x ^ 2 / 4) := by
  rw [← exp_add]
  ring_nf

lemma gaussianPDFReal_zero_one (x : ℝ) : gaussianPDFReal 0 1 x = (√(2 * π))⁻¹ * exp (-(x ^ 2 / 2)) := by
  simp [gaussianPDFReal, neg_div]

/-- The Gaussian part of (6.4): E|N|^j e^{N²/4} = 2^{(j+1)/2} 2^{j/2}Γ((j+1)/2)/√π, and it is finite. -/
lemma integrable_abs_pow_mul_exp_sq (j : ℕ) :
    Integrable (fun x : ℝ => |x| ^ j * exp (x ^ 2 / 4)) (gaussianReal 0 1) := by
  have hL : Integrable fun x : ℝ => gaussianPDFReal 0 1 x * (|x| ^ j * exp (x ^ 2 / 4)) := by
    have h := ((integrable_rpow_mul_exp_neg_mul_sq (b := 1 / 4) (by norm_num) (s := j)
      (by linarith [(Nat.cast_nonneg j : (0 : ℝ) ≤ j)])).norm).const_mul (√(2 * π))⁻¹
    refine h.congr (Eventually.of_forall fun x => ?_)
    simp only [Real.norm_eq_abs, rpow_natCast, abs_mul, abs_pow, abs_of_pos (exp_pos _), gaussianPDFReal_zero_one]
    rw [hexp_split]
    ring
  rw [gaussianReal_of_var_ne_zero 0 one_ne_zero,
    integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF 0 1)
      (Eventually.of_forall fun _ => gaussianPDF_lt_top)]
  simpa [toReal_gaussianPDF, smul_eq_mul] using hL

lemma integral_abs_pow_mul_exp_sq (j : ℕ) :
    ∫ x, |x| ^ j * exp (x ^ 2 / 4) ∂gaussianReal 0 1 =
      2 ^ (((j : ℝ) + 1) / 2) * (2 ^ ((j : ℝ) / 2) * Gamma (((j : ℝ) + 1) / 2) / √π) := by
  rw [integral_gaussianReal_eq_integral_smul one_ne_zero]
  have hpt : ∀ x : ℝ, gaussianPDFReal 0 1 x • (|x| ^ j * exp (x ^ 2 / 4)) =
      (√(2 * π))⁻¹ * (fun y : ℝ => y ^ (j : ℝ) * exp (-(1 / 4) * y ^ (2 : ℝ))) |x| := fun x => by
    simp only [smul_eq_mul, gaussianPDFReal_zero_one, rpow_natCast, rpow_two, sq_abs]
    rw [hexp_split]
    ring
  simp_rw [hpt]
  rw [integral_const_mul, integral_comp_abs (f := fun y : ℝ => y ^ (j : ℝ) * exp (-(1 / 4) * y ^ (2 : ℝ))),
    integral_rpow_mul_exp_neg_mul_rpow two_pos (by linarith [(Nat.cast_nonneg j : (0 : ℝ) ≤ j)]) (by norm_num)]
  have h4 : (1 / 4 : ℝ) ^ (-((j : ℝ) + 1) / 2) = 2 ^ (((j : ℝ) + 1) / 2) * 2 ^ (((j : ℝ) + 1) / 2) := by
    have : (1 / 4 : ℝ) = 2 ^ (-2 : ℝ) := by
      rw [rpow_neg (by norm_num), rpow_two]
      norm_num
    rw [this, ← rpow_mul (by norm_num), ← rpow_add two_pos]
    ring_nf
  have hs : (2 : ℝ) ^ (((j : ℝ) + 1) / 2) = 2 ^ ((j : ℝ) / 2) * √2 := by
    rw [sqrt_eq_rpow, ← rpow_add two_pos]
    ring_nf
  have hπ : 0 < √π := sqrt_pos.mpr pi_pos
  have h2 : 0 < √2 := sqrt_pos.mpr two_pos
  rw [h4, sqrt_mul (by norm_num) π, hs]
  field_simp

/-- M_j(a, β) = E|N|^j e^{a|N|^β}. -/
def subquadM (j : ℕ) (a β : ℝ) : ℝ := ∫ x, |x| ^ j * exp (a * |x| ^ β) ∂gaussianReal 0 1

/-- |x|^j e^{a|x|^β} ≤ e^{Y_β(a)} |x|^j e^{x²/4}, by (6.3). -/
lemma abs_pow_mul_exp_rpow_le (j : ℕ) {a β : ℝ} (ha : 0 ≤ a) (hβ0 : 0 < β) (hβ2 : β < 2) (x : ℝ) :
    |x| ^ j * exp (a * |x| ^ β) ≤ exp (youngY β a) * (|x| ^ j * exp (x ^ 2 / 4)) := by
  have h := mul_rpow_le_youngY hβ0 hβ2 ha (abs_nonneg x)
  rw [sq_abs] at h
  calc |x| ^ j * exp (a * |x| ^ β) ≤ |x| ^ j * exp (x ^ 2 / 4 + youngY β a) := by gcongr
    _ = exp (youngY β a) * (|x| ^ j * exp (x ^ 2 / 4)) := by
        rw [exp_add]
        ring

lemma integrable_subquad (j : ℕ) {a β : ℝ} (ha : 0 ≤ a) (hβ0 : 0 < β) (hβ2 : β < 2) :
    Integrable (fun x : ℝ => |x| ^ j * exp (a * |x| ^ β)) (gaussianReal 0 1) :=
  Integrable.mono' ((integrable_abs_pow_mul_exp_sq j).const_mul _) (by fun_prop)
    (Eventually.of_forall fun x => by
      rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      exact abs_pow_mul_exp_rpow_le j ha hβ0 hβ2 x)

/-- P76 (6.4): M_j(a, β) ≤ e^{Y_β(a)} 2^{(j+1)/2} 2^{j/2}Γ((j+1)/2)/√π for a ≥ 0, 0 < β < 2. -/
theorem subquadM_le (j : ℕ) {a β : ℝ} (ha : 0 ≤ a) (hβ0 : 0 < β) (hβ2 : β < 2) :
    subquadM j a β ≤ exp (youngY β a) *
      (2 ^ (((j : ℝ) + 1) / 2) * (2 ^ ((j : ℝ) / 2) * Gamma (((j : ℝ) + 1) / 2) / √π)) := by
  rw [← integral_abs_pow_mul_exp_sq, ← integral_const_mul]
  exact integral_mono_of_nonneg (Eventually.of_forall fun x => by positivity)
    ((integrable_abs_pow_mul_exp_sq j).const_mul _)
    (Eventually.of_forall (abs_pow_mul_exp_rpow_le j ha hβ0 hβ2))

lemma integral_exp_sq_div_four : ∫ x, exp (x ^ 2 / 4) ∂gaussianReal 0 1 = √2 := by
  have h := integral_abs_pow_mul_exp_sq 0
  simp only [pow_zero, one_mul, Nat.cast_zero, zero_add, zero_div, rpow_zero, Gamma_one_half_eq] at h
  rw [h, div_self (sqrt_pos.mpr pi_pos).ne', mul_one, sqrt_eq_rpow]

lemma integrable_exp_sq_div_four : Integrable (fun x : ℝ => exp (x ^ 2 / 4)) (gaussianReal 0 1) := by
  simpa using integrable_abs_pow_mul_exp_sq 0

/-- ‖R^{1/2}x‖² ≤ ‖R‖ ‖x‖² for R ⪰ 0. -/
lemma norm_sqrt_apply_sq_le {m : ℕ} {R : Matrix (Fin m) (Fin m) ℝ} (hR : R.PosSemidef)
    (x : EuclideanSpace ℝ (Fin m)) :
    ‖Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt R) x‖ ^ 2 ≤ ‖Matrix.toEuclideanCLM (𝕜 := ℝ) R‖ * ‖x‖ ^ 2 := by
  set S := CFC.sqrt R
  have hS : Sᵀ = S := by
    have := (CFC.sqrt_nonneg R).isHermitian
    rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] at this
    simpa using this
  have hadj : (Matrix.toEuclideanCLM (𝕜 := ℝ) S).adjoint = Matrix.toEuclideanCLM (𝕜 := ℝ) S := by
    rw [← ContinuousLinearMap.star_eq_adjoint, ← map_star, Matrix.star_eq_conjTranspose,
      Matrix.conjTranspose_eq_transpose_of_trivial, hS]
  rw [← real_inner_self_eq_norm_sq, ← ContinuousLinearMap.adjoint_inner_left, hadj,
    ← ContinuousLinearMap.comp_apply, ← ContinuousLinearMap.mul_def, ← map_mul,
    CFC.sqrt_mul_sqrt_self R hR.nonneg]
  calc _ ≤ ‖Matrix.toEuclideanCLM (𝕜 := ℝ) R x‖ * ‖x‖ := real_inner_le_norm _ _
    _ ≤ ‖Matrix.toEuclideanCLM (𝕜 := ℝ) R‖ * ‖x‖ * ‖x‖ :=
        mul_le_mul_of_nonneg_right (ContinuousLinearMap.le_opNorm _ _) (norm_nonneg _)
    _ = _ := by ring

/-- P76 (6.5): for G ~ N(0, R) on ℝ^m with τ = ‖R‖, a ≥ 0 and 0 < β < 2,
E e^{a‖G‖^β} ≤ √2^m e^{Y_β(aτ^{β/2})}. -/
theorem subquad_young_gaussian_mgf {m : ℕ} {R : Matrix (Fin m) (Fin m) ℝ} (hR : R.PosSemidef) {a β : ℝ}
    (ha : 0 ≤ a) (hβ0 : 0 < β) (hβ2 : β < 2) :
    ∫ G, exp (a * ‖G‖ ^ β) ∂multivariateGaussian 0 R ≤
      √2 ^ m * exp (youngY β (a * ‖Matrix.toEuclideanCLM (𝕜 := ℝ) R‖ ^ (β / 2))) := by
  set τ := ‖Matrix.toEuclideanCLM (𝕜 := ℝ) R‖
  set Y := youngY β (a * τ ^ (β / 2))
  set L : (Fin m → ℝ) → EuclideanSpace ℝ (Fin m) := fun ξ => WithLp.toLp 2 (CFC.sqrt R *ᵥ ξ)
  have hLc : Continuous L := by fun_prop
  have hn : Continuous fun G : EuclideanSpace ℝ (Fin m) => ‖G‖ ^ β :=
    continuous_norm.rpow_const fun _ => Or.inr hβ0.le
  have hFc : Continuous fun G : EuclideanSpace ℝ (Fin m) => exp (a * ‖G‖ ^ β) :=
    continuous_exp.comp (continuous_const.mul hn)
  have hmapL : multivariateGaussian 0 R = (stdPi m).map L := multivariateGaussian_eq_map_stdPi R
  rw [hmapL, integral_map hLc.aemeasurable hFc.aestronglyMeasurable]
  -- the bound e^{a‖G‖^β} ≤ e^Y Π e^{ξ_i²/4}
  have hpt : ∀ ξ : Fin m → ℝ, exp (a * ‖L ξ‖ ^ β) ≤ exp Y * ∏ i, exp (ξ i ^ 2 / 4) := fun ξ => by
    set x : EuclideanSpace ℝ (Fin m) := WithLp.toLp 2 ξ
    have hLx : L ξ = Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt R) x := rfl
    have hx2 : ‖x‖ ^ 2 = ∑ i, ξ i ^ 2 := by simp [x, EuclideanSpace.norm_sq_eq]
    have hτ : 0 ≤ τ := norm_nonneg _
    have hG : ‖L ξ‖ ≤ √τ * ‖x‖ := by
      rw [hLx, ← sqrt_sq (norm_nonneg _), ← sqrt_sq (norm_nonneg x), ← sqrt_mul hτ]
      exact sqrt_le_sqrt (norm_sqrt_apply_sq_le hR x)
    have hGβ : a * ‖L ξ‖ ^ β ≤ a * τ ^ (β / 2) * ‖x‖ ^ β := by
      rw [mul_assoc]
      refine mul_le_mul_of_nonneg_left ?_ ha
      calc ‖L ξ‖ ^ β ≤ (√τ * ‖x‖) ^ β := rpow_le_rpow (norm_nonneg _) hG hβ0.le
        _ = τ ^ (β / 2) * ‖x‖ ^ β := by
          rw [mul_rpow (sqrt_nonneg _) (norm_nonneg _), sqrt_eq_rpow, ← rpow_mul hτ]
          ring_nf
    have hY := mul_rpow_le_youngY hβ0 hβ2 (by positivity : 0 ≤ a * τ ^ (β / 2)) (norm_nonneg x)
    rw [← exp_sum, ← exp_add, exp_le_exp, ← Finset.sum_div, ← hx2]
    linarith
  have hint : Integrable (fun ξ : Fin m → ℝ => exp Y * ∏ i, exp (ξ i ^ 2 / 4)) (stdPi m) :=
    (Integrable.fintype_prod (f := fun _ x => exp (x ^ 2 / 4)) (μ := fun _ => gaussianReal 0 1)
      fun _ => integrable_exp_sq_div_four).const_mul _
  calc ∫ ξ, exp (a * ‖L ξ‖ ^ β) ∂stdPi m ≤ ∫ ξ, exp Y * ∏ i, exp (ξ i ^ 2 / 4) ∂stdPi m :=
        integral_mono_of_nonneg (Eventually.of_forall fun _ => (exp_pos _).le) hint (Eventually.of_forall hpt)
    _ = √2 ^ m * exp Y := by
        rw [integral_const_mul, stdPi, integral_fintype_prod_eq_prod (f := fun _ x => exp (x ^ 2 / 4)),
          integral_exp_sq_div_four, Finset.prod_const, Finset.card_univ, Fintype.card_fin, mul_comm]

end TensorEngine.Programs.Measurable
