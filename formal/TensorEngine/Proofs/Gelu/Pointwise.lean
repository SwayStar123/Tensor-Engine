/- Pointwise facts about the executed GELU at ℝ (`Ops.gelu x = x Φ(x)`, `Ops.geluVjp dy x = dy · gelu'(x)`):
   * gelu' = `geluD` = Φ + x φ (`hasDerivAt_gelu`), with −1/4 ≤ gelu' ≤ 5/4 (|x| φ(x) ≤ 1/4; the true range is
     about [−0.129, 1.129]) and the symmetry gelu'(−x) = 1 − gelu'(x);
   * |gelu z| ≤ |z| and |z| Φ(−|z|) ≤ |gelu z|;
   * symmetrised squares: z²/2 ≤ gelu(z)² + gelu(−z)² ≤ z², 1/2 ≤ gelu'(z)² + gelu'(−z)² ≤ 13/8;
   * Lipschitz: |gelu a − gelu b| ≤ (5/4) |a − b|. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Gelu.Cdf

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Gelu

open Ops

/-- gelu'(x) = Φ(x) + x φ(x). -/
noncomputable def geluD (x : ℝ) : ℝ := normCdf x + x * normPdf x

lemma gelu_eq (x : ℝ) : gelu x = x * normCdf x := gelu_real x

lemma geluVjp_eq (dy x : ℝ) : geluVjp dy x = dy * geluD x := geluVjp_real dy x

lemma geluVjp_one (x : ℝ) : geluVjp 1 x = geluD x := by rw [geluVjp_eq, one_mul]

lemma geluVjp_eq_mul (dy x : ℝ) : geluVjp dy x = dy * geluVjp 1 x := by rw [geluVjp_one, geluVjp_eq]

theorem hasDerivAt_gelu (x : ℝ) : HasDerivAt (fun y : ℝ => gelu y) (geluD x) x := by
  have h := (hasDerivAt_id x).mul (hasDerivAt_normCdf x)
  have e : (fun y : ℝ => gelu y) = fun y => id y * normCdf y := funext fun y => gelu_eq y
  rw [e]
  convert h using 1
  simp [geluD]

lemma continuous_gelu : Continuous fun x : ℝ => gelu x := by
  simp_rw [gelu_eq]; exact continuous_id.mul continuous_normCdf

lemma continuous_geluD : Continuous geluD := by
  unfold geluD; exact continuous_normCdf.add (continuous_id.mul continuous_normPdf)

lemma measurable_gelu : Measurable fun x : ℝ => gelu x := continuous_gelu.measurable

lemma measurable_geluD : Measurable geluD := continuous_geluD.measurable

lemma geluD_neg (x : ℝ) : geluD (-x) = 1 - geluD x := by
  simp only [geluD, normCdf_neg, normPdf_neg]; ring

lemma neg_quarter_le_geluD (x : ℝ) : -(1 / 4) ≤ geluD x := by
  have h1 := normCdf_nonneg x
  have h2 := abs_mul_normPdf_le x
  have h3 : -(|x| * normPdf x) ≤ x * normPdf x := by
    rw [← neg_mul]; exact mul_le_mul_of_nonneg_right (neg_abs_le x) (normPdf_nonneg x)
  unfold geluD; linarith

lemma geluD_le (x : ℝ) : geluD x ≤ 5 / 4 := by
  have h1 := normCdf_le_one x
  have h2 := abs_mul_normPdf_le x
  have h3 : x * normPdf x ≤ |x| * normPdf x := mul_le_mul_of_nonneg_right (le_abs_self x) (normPdf_nonneg x)
  unfold geluD; linarith

lemma abs_geluD_le (x : ℝ) : |geluD x| ≤ 5 / 4 := by
  rw [abs_le]; constructor <;> linarith [neg_quarter_le_geluD x, geluD_le x]

lemma geluD_sq_le (x : ℝ) : geluD x ^ 2 ≤ (5 / 4) ^ 2 := by
  have := pow_le_pow_left₀ (abs_nonneg _) (abs_geluD_le x) 2
  rwa [sq_abs] at this

/-! ### Forward bounds -/

lemma abs_gelu_le (z : ℝ) : |gelu z| ≤ |z| := by
  rw [gelu_eq, abs_mul, abs_of_pos (normCdf_pos z)]
  exact mul_le_of_le_one_right (abs_nonneg z) (normCdf_le_one z)

lemma abs_gelu_ge (z : ℝ) : |z| * normCdf (-|z|) ≤ |gelu z| := by
  rw [gelu_eq, abs_mul, abs_of_pos (normCdf_pos z)]
  exact mul_le_mul_of_nonneg_left (strictMono_normCdf.monotone (neg_abs_le z)) (abs_nonneg z)

lemma gelu_sq_le (z : ℝ) : (gelu z) ^ 2 ≤ z ^ 2 := by
  have := pow_le_pow_left₀ (abs_nonneg _) (abs_gelu_le z) 2
  rwa [sq_abs, sq_abs] at this

lemma gelu_sq_add (z : ℝ) :
    (gelu z) ^ 2 + (gelu (-z)) ^ 2 = z ^ 2 * (normCdf z ^ 2 + (1 - normCdf z) ^ 2) := by
  rw [gelu_eq, gelu_eq, normCdf_neg]; ring

lemma gelu_sq_add_ge (z : ℝ) : z ^ 2 / 2 ≤ (gelu z) ^ 2 + (gelu (-z)) ^ 2 := by
  rw [gelu_sq_add]
  have : 1 / 2 ≤ normCdf z ^ 2 + (1 - normCdf z) ^ 2 := by nlinarith [sq_nonneg (normCdf z - 1 / 2)]
  nlinarith [sq_nonneg z]

lemma gelu_sq_add_le (z : ℝ) : (gelu z) ^ 2 + (gelu (-z)) ^ 2 ≤ z ^ 2 := by
  rw [gelu_sq_add]
  have h0 := normCdf_nonneg z
  have h1 := normCdf_le_one z
  have : normCdf z ^ 2 + (1 - normCdf z) ^ 2 ≤ 1 := by nlinarith
  nlinarith [sq_nonneg z]

lemma geluD_sq_add_ge (z : ℝ) : 1 / 2 ≤ geluD z ^ 2 + geluD (-z) ^ 2 := by
  rw [geluD_neg]; nlinarith [sq_nonneg (geluD z - 1 / 2)]

lemma geluD_sq_add_le (z : ℝ) : geluD z ^ 2 + geluD (-z) ^ 2 ≤ 13 / 8 := by
  rw [geluD_neg]
  have h1 := neg_quarter_le_geluD z
  have h2 := geluD_le z
  nlinarith

/-! ### Lipschitz -/

lemma abs_sub_le_of_deriv' {f f' : ℝ → ℝ} {C : ℝ} (hf : ∀ y, HasDerivAt f (f' y) y) (hb : ∀ y, |f' y| ≤ C)
    (a b : ℝ) : |f a - f b| ≤ C * |a - b| := by
  have := Convex.norm_image_sub_le_of_norm_deriv_le (f := f) (C := C) (s := Set.univ) (x := b) (y := a)
    (fun y _ => (hf y).differentiableAt) (fun y _ => by rw [(hf y).deriv]; simpa using hb y) convex_univ
    (Set.mem_univ _) (Set.mem_univ _)
  simpa [Real.norm_eq_abs] using this

theorem gelu_lipschitz (a b : ℝ) : |gelu a - gelu b| ≤ 5 / 4 * |a - b| :=
  abs_sub_le_of_deriv' (f := fun y : ℝ => gelu y) hasDerivAt_gelu abs_geluD_le a b

end TensorEngine.Gelu
