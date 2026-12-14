/- Moment estimates for tests integrated against derivatives of the Gaussian density. -/
import TensorEngine.Proofs.DyckTracking.Hermite
import TensorEngine.Proofs.Programs.Measurable.Smoothing

open MeasureTheory ProbabilityTheory Real Polynomial Set Filter
open scoped Polynomial

noncomputable section

namespace TensorEngine.DyckTracking

open Programs.Measurable

local notation "γ" => gaussianReal 0 1

lemma natDegree_he_le (n : ℕ) : (he n).natDegree ≤ n := by
  induction n with
  | zero => simp [he]
  | succ n ih =>
    refine (natDegree_sub_le _ _).trans (max_le ?_ ?_)
    · exact (natDegree_mul_le.trans (add_le_add natDegree_X_le ih)).trans (by omega)
    · exact (natDegree_derivative_le _).trans (by omega)

/-- Absolute coefficient sum, the size of `he n` against `(1 + |x|)^n`. -/
def hc (n : ℕ) : ℝ := ∑ i ∈ Finset.range (n+1), |(he n).coeff i|

lemma abs_he_le (n : ℕ) (x : ℝ) : |(he n).eval x| ≤ hc n * (1 + |x|)^n := by
  rw [eval_eq_sum_range' (Nat.lt_succ_of_le (natDegree_he_le n))]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  unfold hc
  rw [Finset.sum_mul]
  refine Finset.sum_le_sum fun i hi => ?_
  rw [abs_mul, abs_pow]
  refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
  have hi' : i ≤ n := Nat.lt_succ_iff.mp (Finset.mem_range.mp hi)
  calc |x|^i ≤ (1 + |x|)^i := pow_le_pow_left₀ (abs_nonneg _) (by linarith) _
    _ ≤ (1 + |x|)^n := pow_le_pow_right₀ (by linarith [abs_nonneg x]) hi'

lemma hc_nonneg (n : ℕ) : 0 ≤ hc n := Finset.sum_nonneg fun _ _ => abs_nonneg _

/-- Cost of testing against the `n`-th mean derivative with a degree `e` polynomial majorant. -/
def hCost (n e : ℕ) : ℝ := hc n * gaussAbsMoment (e + n)

lemma hCost_nonneg (n e : ℕ) : 0 ≤ hCost n e := mul_nonneg (hc_nonneg n) (gauss_moment_nonneg' _)
where
  gauss_moment_nonneg' (p : ℕ) : 0 ≤ gaussAbsMoment p := integral_nonneg fun _ => by positivity

/-- The test against `hn` as an expectation over a standard Gaussian. -/
lemma integral_mul_hn {G : ℝ → ℝ} (hG : Measurable G) {s : ℝ} (hs : 0 < s) (n : ℕ) (m : ℝ) :
    ∫ y, G y * hn n m s y = ∫ x, G (m + s * x) * ((he n).eval x / s^n) ∂γ := by
  have := integral_affine_gaussianReal hs m
    (g := fun y => G y * ((he n).eval ((y - m) / s) / s^n)) (by
      have : Measurable fun y : ℝ => (he n).eval ((y - m) / s) := by
        have := (he n).continuous
        fun_prop
      fun_prop)
  have hx (x : ℝ) : (m + s * x - m) / s = x := by
    field_simp
    ring
  simp only [hx] at this
  rw [this]
  refine integral_congr_ae (Eventually.of_forall fun y => ?_)
  simp only [hn]
  ring

lemma measurable_eval_he (n : ℕ) : Measurable fun x : ℝ => (he n).eval x := (he n).continuous.measurable

lemma poly_arg_le {R m s x : ℝ} (hR : 0 ≤ R) (hs : 0 ≤ s) :
    1 + R + |m + s * x| ≤ (1 + R + |m| + s) * (1 + |x|) := by
  have h1 : |m + s * x| ≤ |m| + s * |x| := (abs_add_le _ _).trans (by rw [abs_mul, abs_of_nonneg hs])
  nlinarith [abs_nonneg m, abs_nonneg x, mul_nonneg hs (abs_nonneg x), mul_nonneg hR (abs_nonneg x),
    mul_nonneg (abs_nonneg m) (abs_nonneg x)]

lemma abs_integrand_le {G : ℝ → ℝ} {C R : ℝ} {e : ℕ} (hgr : ∀ y, |G y| ≤ C * (1 + R + |y|)^e) (hC : 0 ≤ C)
    (hR : 0 ≤ R) {s : ℝ} (hs : 0 < s) (n : ℕ) (m x : ℝ) :
    |G (m + s * x) * ((he n).eval x / s^n)| ≤
      C * (1 + R + |m| + s)^e * hc n / s^n * (1 + |x|)^(e + n) := by
  rw [abs_mul, abs_div, abs_of_pos (pow_pos hs n)]
  have h1 := (hgr (m + s * x)).trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (by positivity) (poly_arg_le hR hs.le) e) hC)
  have h2 := abs_he_le n x
  calc |G (m + s * x)| * (|(he n).eval x| / s^n)
      ≤ (C * ((1 + R + |m| + s) * (1 + |x|))^e) * (hc n * (1 + |x|)^n / s^n) := by
        gcongr
    _ = _ := by
        rw [mul_pow, pow_add]
        ring

lemma integrable_integrand {G : ℝ → ℝ} (hG : Measurable G) {C R : ℝ} {e : ℕ}
    (hgr : ∀ y, |G y| ≤ C * (1 + R + |y|)^e) (hC : 0 ≤ C) (hR : 0 ≤ R) {s : ℝ} (hs : 0 < s) (n : ℕ) (m : ℝ) :
    Integrable (fun x => G (m + s * x) * ((he n).eval x / s^n)) γ := by
  refine ((Limits.integrable_one_add_abs_pow (e + n) 1).const_mul
    (C * (1 + R + |m| + s)^e * hc n / s^n)).mono' ?_ (Eventually.of_forall fun x => ?_)
  · exact (hG.comp (by fun_prop)).mul ((measurable_eval_he n).div_const _) |>.aestronglyMeasurable
  · rw [norm_eq_abs]
    exact abs_integrand_le hgr hC hR hs n m x

lemma abs_hn (n : ℕ) {m s y : ℝ} (hs : 0 < s) :
    |hn n m s y| = |(he n).eval ((y - m) / s)| / s^n * gaussDens m s y := by
  rw [hn, abs_div, abs_mul, abs_of_nonneg (gaussDens_nonneg hs.le _ _), abs_of_pos (pow_pos hs n)]
  ring

lemma integrable_mul_hn {G : ℝ → ℝ} (hG : Measurable G) {C R : ℝ} {e : ℕ}
    (hgr : ∀ y, |G y| ≤ C * (1 + R + |y|)^e) (hC : 0 ≤ C) (hR : 0 ≤ R) {s : ℝ} (hs : 0 < s) (n : ℕ) (m : ℝ) :
    Integrable (fun y => G y * hn n m s y) := by
  have hm : Measurable fun y : ℝ => G y * ((he n).eval ((y - m) / s) / s^n) :=
    hG.mul (((measurable_eval_he n).comp (by fun_prop)).div_const _)
  have hx : ∀ x, (m + s * x - m) / s = x := fun x => by field_simp; ring
  have := integrable_gaussDens_mul hs m hm (by
    simp only [hx]
    exact integrable_integrand hG hgr hC hR hs n m)
  refine this.congr (Eventually.of_forall fun y => ?_)
  simp only [hn]
  ring

/-- Absolute amplitude of a test integrated against the `n`-th mean derivative of the Gaussian. -/
lemma integral_abs_mul_hn_le {G : ℝ → ℝ} (hG : Measurable G) {C R : ℝ} {e : ℕ}
    (hgr : ∀ y, |G y| ≤ C * (1 + R + |y|)^e) (hC : 0 ≤ C) (hR : 0 ≤ R) {s : ℝ} (hs : 0 < s) (n : ℕ) (m : ℝ) :
    ∫ y, |G y * hn n m s y| ≤ C * (1 + R + |m| + s)^e * hCost n e / s^n := by
  have hm : Measurable fun y : ℝ => |G y| * (|(he n).eval ((y - m) / s)| / s^n) :=
    (continuous_abs.measurable.comp hG).mul ((continuous_abs.measurable.comp ((measurable_eval_he n).comp (by fun_prop))).div_const _)
  have hq (y : ℝ) : |G y * hn n m s y| = gaussDens m s y * (|G y| * (|(he n).eval ((y - m) / s)| / s^n)) := by
    rw [abs_mul, abs_hn n hs]
    ring
  simp_rw [hq]
  rw [← integral_affine_gaussianReal hs m hm]
  simp only [show ∀ x, (m + s * x - m) / s = x from fun x => by field_simp; ring]
  refine (integral_mono_of_nonneg (Eventually.of_forall fun _ => by positivity)
    ((Limits.integrable_one_add_abs_pow (e + n) 1).const_mul (C * (1 + R + |m| + s)^e * hc n / s^n))
    (Eventually.of_forall fun x => ?_)).trans_eq ?_
  · have := abs_integrand_le hgr hC hR hs n m x
    simpa only [abs_mul, abs_div, abs_of_pos (pow_pos hs n)] using this
  · rw [integral_const_mul, hCost, gaussAbsMoment]
    ring

lemma abs_integral_mul_hn_le {G : ℝ → ℝ} (hG : Measurable G) {C R : ℝ} {e : ℕ}
    (hgr : ∀ y, |G y| ≤ C * (1 + R + |y|)^e) (hC : 0 ≤ C) (hR : 0 ≤ R) {s : ℝ} (hs : 0 < s) (n : ℕ) (m : ℝ) :
    |∫ y, G y * hn n m s y| ≤ C * (1 + R + |m| + s)^e * hCost n e / s^n :=
  abs_integral_le_integral_abs.trans (integral_abs_mul_hn_le hG hgr hC hR hs n m)

end TensorEngine.DyckTracking
