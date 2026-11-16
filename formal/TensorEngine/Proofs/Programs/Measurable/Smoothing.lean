/- Polynomial Gaussian smoothing: moment envelopes (P76 Lemma 4.3, (4.11), (4.13), (4.15); gap G5a).

   For |f(u, y)| ≤ A(1 + ‖u‖ + |y|)^p, ‖v(u)‖ ≤ V(1 + ‖u‖)^d (d ≥ 1), ‖a‖ ≤ B and 0 ≤ s ≤ S, with R₀ = 1 + BV + S
   and m_j = E(1 + |N|)^j: 1 + ‖u‖ + |⟪a, v(u)⟫ + sN| ≤ R₀(1 + ‖u‖)^d(1 + |N|) (`smoothing_arg_le`), so
   E|f(u, ⟪a, v(u)⟫ + sN)|¹² ≤ H_f(u) = A¹²R₀^{12p} m_{12p}(1 + ‖u‖)^{12dp} (`smoothing_moment_le`) and
   |K_f(a, s; u)| ≤ A R₀^p m_p (1 + ‖u‖)^{dp} (`abs_smoothing_le`). -/
import TensorEngine.Proofs.Programs.Stein

open MeasureTheory ProbabilityTheory Real Filter
open scoped RealInnerProductSpace

noncomputable section

namespace TensorEngine.Programs.Measurable

/-- m_j = E(1 + |N|)^j. -/
def gaussAbsMoment (j : ℕ) : ℝ := ∫ x, (1 + |x|) ^ j ∂gaussianReal 0 1

variable {U H : Type*} [NormedAddCommGroup U] [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- The smoothed test K_f(a, s; u) = E f(u, ⟪a, v(u)⟫ + sN) (4.10). -/
def smoothK (f : U → ℝ → ℝ) (v : U → H) (a : H) (s : ℝ) (u : U) : ℝ :=
  ∫ x, f u (⟪a, v u⟫ + s * x) ∂gaussianReal 0 1

/-- 1 + ‖u‖ + |⟪a, v(u)⟫ + sx| ≤ R₀(1 + ‖u‖)^d(1 + |x|). -/
lemma smoothing_arg_le {v : U → H} {V B S : ℝ} {d : ℕ} (hd : 1 ≤ d) (hV : 0 ≤ V)
    (hv : ∀ u, ‖v u‖ ≤ V * (1 + ‖u‖) ^ d) {a : H} (ha : ‖a‖ ≤ B) {s : ℝ} (hs0 : 0 ≤ s) (hsS : s ≤ S)
    (u : U) (x : ℝ) :
    1 + ‖u‖ + |⟪a, v u⟫ + s * x| ≤ (1 + B * V + S) * (1 + ‖u‖) ^ d * (1 + |x|) := by
  set T := 1 + ‖u‖
  have hT : 1 ≤ T := by simp [T, norm_nonneg]
  have hTd : T ≤ T ^ d := le_self_pow₀ hT (by omega)
  have hTd1 : 1 ≤ T ^ d := one_le_pow₀ hT
  have hB : 0 ≤ B := (norm_nonneg _).trans ha
  have hin : |⟪a, v u⟫| ≤ B * (V * T ^ d) :=
    (abs_real_inner_le_norm _ _).trans (mul_le_mul ha (hv u) (norm_nonneg _) hB)
  have hsx : |s * x| ≤ S * |x| := by
    rw [abs_mul, abs_of_nonneg hs0]
    exact mul_le_mul_of_nonneg_right hsS (abs_nonneg x)
  have hS : 0 ≤ S := hs0.trans hsS
  have hx := abs_nonneg x
  calc 1 + ‖u‖ + |⟪a, v u⟫ + s * x| ≤ T ^ d + B * (V * T ^ d) + S * |x| := by
        linarith [abs_add_le ⟪a, v u⟫ (s * x)]
    _ ≤ (1 + B * V + S) * T ^ d * (1 + |x|) := by
        nlinarith [mul_nonneg (mul_nonneg hB hV) (mul_nonneg (sub_nonneg.mpr hTd1) hx),
          mul_nonneg hS (mul_nonneg (sub_nonneg.mpr hTd1) hx), mul_nonneg (mul_nonneg hB hV) hx,
          mul_nonneg hS hx, mul_nonneg hx (sub_nonneg.mpr hTd1)]

variable {f : U → ℝ → ℝ} {v : U → H} {A V B S : ℝ} {p d : ℕ}

/-- |f(u, ⟪a, v(u)⟫ + sx)| ≤ A R₀^p (1 + ‖u‖)^{dp} (1 + |x|)^p. -/
lemma abs_smoothing_integrand_le (hf : ∀ u y, |f u y| ≤ A * (1 + ‖u‖ + |y|) ^ p) (hd : 1 ≤ d) (hV : 0 ≤ V)
    (hv : ∀ u, ‖v u‖ ≤ V * (1 + ‖u‖) ^ d) {a : H} (ha : ‖a‖ ≤ B) {s : ℝ} (hs0 : 0 ≤ s) (hsS : s ≤ S)
    (u : U) (x : ℝ) :
    |f u (⟪a, v u⟫ + s * x)| ≤ A * (1 + B * V + S) ^ p * (1 + ‖u‖) ^ (d * p) * (1 + |x|) ^ p := by
  have hA : 0 ≤ A := by
    have h := (abs_nonneg _).trans (hf u 0)
    exact nonneg_of_mul_nonneg_left h (by positivity)
  refine (hf u _).trans ?_
  calc A * (1 + ‖u‖ + |⟪a, v u⟫ + s * x|) ^ p ≤ A * ((1 + B * V + S) * (1 + ‖u‖) ^ d * (1 + |x|)) ^ p :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
          (smoothing_arg_le hd hV hv ha hs0 hsS u x) p) hA
    _ = _ := by rw [mul_pow, mul_pow, ← pow_mul, mul_assoc, mul_assoc, mul_assoc]

/-- P76 (4.13): E|f(u, ⟪a, v(u)⟫ + sN)|¹² ≤ H_f(u) = A¹²R₀^{12p} m_{12p}(1 + ‖u‖)^{12dp}. -/
theorem smoothing_moment_le (hf : ∀ u y, |f u y| ≤ A * (1 + ‖u‖ + |y|) ^ p)
    (hd : 1 ≤ d) (hV : 0 ≤ V) (hv : ∀ u, ‖v u‖ ≤ V * (1 + ‖u‖) ^ d) {a : H} (ha : ‖a‖ ≤ B) {s : ℝ}
    (hs0 : 0 ≤ s) (hsS : s ≤ S) (u : U) :
    ∫ x, |f u (⟪a, v u⟫ + s * x)| ^ 12 ∂gaussianReal 0 1 ≤
      A ^ 12 * (1 + B * V + S) ^ (12 * p) * gaussAbsMoment (12 * p) * (1 + ‖u‖) ^ (12 * d * p) := by
  have hpt : ∀ x, |f u (⟪a, v u⟫ + s * x)| ^ 12 ≤
      A ^ 12 * (1 + B * V + S) ^ (12 * p) * (1 + ‖u‖) ^ (12 * d * p) * (1 + |x|) ^ (12 * p) := fun x => by
    refine (pow_le_pow_left₀ (abs_nonneg _) (abs_smoothing_integrand_le hf hd hV hv ha hs0 hsS u x) 12).trans_eq ?_
    rw [mul_pow, mul_pow, mul_pow, ← pow_mul, ← pow_mul, ← pow_mul, mul_comm p 12, mul_comm (d * p) 12,
      ← mul_assoc]
  refine (integral_mono_of_nonneg (Eventually.of_forall fun _ => by positivity)
    ((Limits.integrable_one_add_abs_pow (12 * p) 1).const_mul _) (Eventually.of_forall hpt)).trans_eq ?_
  rw [integral_const_mul, gaussAbsMoment]
  ring

/-- P76 (4.15): |K_f(a, s; u)| ≤ A R₀^p m_p (1 + ‖u‖)^{dp}. -/
theorem abs_smoothK_le (hf : ∀ u y, |f u y| ≤ A * (1 + ‖u‖ + |y|) ^ p)
    (hd : 1 ≤ d) (hV : 0 ≤ V) (hv : ∀ u, ‖v u‖ ≤ V * (1 + ‖u‖) ^ d) {a : H} (ha : ‖a‖ ≤ B) {s : ℝ}
    (hs0 : 0 ≤ s) (hsS : s ≤ S) (u : U) :
    |smoothK f v a s u| ≤ A * (1 + B * V + S) ^ p * gaussAbsMoment p * (1 + ‖u‖) ^ (d * p) := by
  refine (abs_integral_le_integral_abs).trans ((integral_mono_of_nonneg
    (Eventually.of_forall fun _ => abs_nonneg _) ((Limits.integrable_one_add_abs_pow p 1).const_mul
      (A * (1 + B * V + S) ^ p * (1 + ‖u‖) ^ (d * p)))
    (Eventually.of_forall fun x => abs_smoothing_integrand_le hf hd hV hv ha hs0 hsS u x)).trans_eq ?_)
  rw [integral_const_mul, gaussAbsMoment]
  ring

end TensorEngine.Programs.Measurable
