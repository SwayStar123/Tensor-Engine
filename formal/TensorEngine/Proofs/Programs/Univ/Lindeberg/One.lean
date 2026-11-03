/- Lindeberg replacement (task 41), step 2: the one-coordinate swap. Two probability laws on ℝ with the same first
   and second moments and finite moments of order p + 3 give expectations of a C³ function f (|f'''(t)| ≤ M (1 + |t|)^p)
   that differ by at most (M / 6) (E_μ |x|³ (1 + |x|)^p + E_ν |x|³ (1 + |x|)^p). -/
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Taylor
import Mathlib.MeasureTheory.Integral.Bochner.Basic

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.Univ

/-- The weight of the third-order remainder bound. -/
def tailWeight (p : ℕ) (x : ℝ) : ℝ := |x| ^ 3 * (1 + |x|) ^ p

lemma tailWeight_nonneg (p : ℕ) (x : ℝ) : 0 ≤ tailWeight p x := by
  unfold tailWeight
  positivity

/-- The degree-2 Taylor polynomial of f at 0. -/
def taylor2 (f : ℝ → ℝ) (x : ℝ) : ℝ := f 0 + iteratedDeriv 1 f 0 * x + iteratedDeriv 2 f 0 / 2 * x ^ 2

section

variable {f : ℝ → ℝ} {M : ℝ} {p : ℕ} {μ : Measure ℝ}

lemma abs_remainder_le (hf : ContDiff ℝ 3 f) (hM : ∀ t, |iteratedDeriv 3 f t| ≤ M * (1 + |t|) ^ p) (x : ℝ) :
    |f x - taylor2 f x| ≤ M / 6 * tailWeight p x := by
  have := taylor_two_bound hf hM x
  unfold taylor2 tailWeight
  linarith [show M * (1 + |x|) ^ p * |x| ^ 3 / 6 = M / 6 * (|x| ^ 3 * (1 + |x|) ^ p) by ring]

lemma integrable_remainder (hf : ContDiff ℝ 3 f) (hM : ∀ t, |iteratedDeriv 3 f t| ≤ M * (1 + |t|) ^ p)
    (h3 : Integrable (tailWeight p) μ) : Integrable (fun x => f x - taylor2 f x) μ := by
  refine (h3.const_mul (M / 6)).mono' ?_ (ae_of_all _ fun x => ?_)
  · unfold taylor2
    exact (hf.continuous.sub (by fun_prop)).aestronglyMeasurable
  · simpa only [Real.norm_eq_abs] using abs_remainder_le hf hM x

lemma abs_integral_remainder_le (hf : ContDiff ℝ 3 f) (hM : ∀ t, |iteratedDeriv 3 f t| ≤ M * (1 + |t|) ^ p)
    (h3 : Integrable (tailWeight p) μ) : |∫ x, (f x - taylor2 f x) ∂μ| ≤ M / 6 * ∫ x, tailWeight p x ∂μ := by
  rw [← integral_const_mul]
  refine (abs_integral_le_integral_abs).trans (integral_mono (integrable_remainder hf hM h3).abs
    (h3.const_mul _) fun x => abs_remainder_le hf hM x)

variable [IsProbabilityMeasure μ]

lemma integral_taylor2 (h1 : Integrable (fun x : ℝ => x) μ) (h2 : Integrable (fun x : ℝ => x ^ 2) μ) :
    ∫ x, taylor2 f x ∂μ = f 0 + iteratedDeriv 1 f 0 * ∫ x, x ∂μ + iteratedDeriv 2 f 0 / 2 * ∫ x, x ^ 2 ∂μ := by
  have hc : Integrable (fun _ : ℝ => f 0) μ := integrable_const _
  have h1' := h1.const_mul (iteratedDeriv 1 f 0)
  have h2' := h2.const_mul (iteratedDeriv 2 f 0 / 2)
  have h := integral_add (hc.add h1') h2'
  have h' := integral_add hc h1'
  simp only [Pi.add_apply] at h h'
  simp only [taylor2]
  rw [h, h', integral_const_mul, integral_const_mul]
  simp

lemma integral_taylor_split (hf : ContDiff ℝ 3 f) (hM : ∀ t, |iteratedDeriv 3 f t| ≤ M * (1 + |t|) ^ p)
    (h1 : Integrable (fun x : ℝ => x) μ) (h2 : Integrable (fun x : ℝ => x ^ 2) μ)
    (h3 : Integrable (tailWeight p) μ) :
    ∫ x, f x ∂μ = f 0 + iteratedDeriv 1 f 0 * ∫ x, x ∂μ + iteratedDeriv 2 f 0 / 2 * ∫ x, x ^ 2 ∂μ
      + ∫ x, (f x - taylor2 f x) ∂μ := by
  have hP : Integrable (taylor2 f) μ := by
    unfold taylor2
    exact ((integrable_const _).add (h1.const_mul _)).add (h2.const_mul _)
  rw [← integral_taylor2 h1 h2, ← integral_add hP (integrable_remainder hf hM h3)]
  simp

end

/-- **Swap lemma.** Laws with equal first and second moments change E f by at most (M / 6) times their
    (p + 3)-moment weights. -/
theorem swap_one {f : ℝ → ℝ} (hf : ContDiff ℝ 3 f) {M : ℝ} {p : ℕ}
    (hM : ∀ t, |iteratedDeriv 3 f t| ≤ M * (1 + |t|) ^ p) {μ ν : Measure ℝ}
    [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    (hμ1 : Integrable (fun x : ℝ => x) μ) (hμ2 : Integrable (fun x : ℝ => x ^ 2) μ)
    (hμ3 : Integrable (tailWeight p) μ)
    (hν1 : Integrable (fun x : ℝ => x) ν) (hν2 : Integrable (fun x : ℝ => x ^ 2) ν)
    (hν3 : Integrable (tailWeight p) ν)
    (h1 : ∫ x, x ∂μ = ∫ x, x ∂ν) (h2 : ∫ x, x ^ 2 ∂μ = ∫ x, x ^ 2 ∂ν) :
    |∫ x, f x ∂μ - ∫ x, f x ∂ν|
      ≤ M / 6 * (∫ x, tailWeight p x ∂μ + ∫ x, tailWeight p x ∂ν) := by
  rw [integral_taylor_split hf hM hμ1 hμ2 hμ3, integral_taylor_split hf hM hν1 hν2 hν3, h1, h2]
  have := (abs_sub _ _).trans (add_le_add (abs_integral_remainder_le hf hM hμ3) (abs_integral_remainder_le hf hM hν3))
  convert this using 2
  · ring_nf
  · ring

end TensorEngine.Programs.Univ
