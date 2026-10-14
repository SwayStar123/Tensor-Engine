/- The GELU parts of area Elementwise's claims (`act_gelu_exact`, and the gelu conjuncts of `act_bounded_forward`,
   `act_backward_adjoint`, `act_backward`, `act_lipschitz`, `act_gaussian_moments`), as standalone theorems that
   `Proofs/Elementwise.lean` assembles. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Gelu.Gaussian

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Gelu

open Ops

/-- What the executed GELU is over ℝ, in Mathlib's terms: erf x = 2 Φ(√2 x) − 1, gelu x = x Φ(x), Φ' = φ (the
    standard normal density), the executed backward is dy (Φ + x φ) = dy gelu', gelu' ∈ [−1/4, 5/4],
    gelu'(−x) = 1 − gelu'(x) and Φ(−x) = 1 − Φ(x). -/
theorem exact :
    (∀ x : ℝ, (ScalarErf.erf x : ℝ) = 2 * cdf (gaussianReal 0 1) (Real.sqrt 2 * x) - 1) ∧
    (∀ x : ℝ, gelu x = x * cdf (gaussianReal 0 1) x) ∧
    (∀ x : ℝ, HasDerivAt (cdf (gaussianReal 0 1)) (gaussianPDFReal 0 1 x) x) ∧
    (∀ dy x : ℝ, geluVjp dy x = dy * (cdf (gaussianReal 0 1) x + x * gaussianPDFReal 0 1 x)) ∧
    (∀ x : ℝ, HasDerivAt (fun y : ℝ => gelu y) (geluVjp 1 x) x) ∧
    (∀ x : ℝ, cdf (gaussianReal 0 1) (-x) = 1 - cdf (gaussianReal 0 1) x) ∧
    (∀ x : ℝ, -(1 / 4) ≤ geluVjp 1 x ∧ geluVjp 1 x ≤ 5 / 4) ∧
    (∀ x : ℝ, geluVjp 1 (-x) = 1 - geluVjp 1 x) := by
  have hpdf : ∀ x, gaussianPDFReal 0 1 x = normPdf x := fun x => (normPdf_eq_gaussianPDFReal x).symm
  refine ⟨fun x => rfl, gelu_real, fun x => ?_, fun dy x => ?_, fun x => ?_, normCdf_neg, fun x => ?_, fun x => ?_⟩
  · rw [hpdf]; exact hasDerivAt_normCdf x
  · rw [hpdf]; exact geluVjp_real dy x
  · rw [geluVjp_one]; exact hasDerivAt_gelu x
  · rw [geluVjp_one]; exact ⟨neg_quarter_le_geluD x, geluD_le x⟩
  · rw [geluVjp_one, geluVjp_one]; exact geluD_neg x

/-! ### Mean squares of entrywise-bounded vectors (as in `Proofs/Elementwise.lean`) -/

private lemma ms_le_mul {n : ℕ} (f g : Fin n → ℝ) (a : ℝ) (h : ∀ i, f i ^ 2 ≤ a * g i ^ 2) :
    meanSquare n f ≤ a * meanSquare n g := by
  rw [meanSquare_eq, meanSquare_eq, ← mul_div_assoc]
  exact div_le_div_of_nonneg_right
    (by rw [Finset.mul_sum]; exact Finset.sum_le_sum fun i _ => h i) (Nat.cast_nonneg n)

private lemma mul_ms_le {n : ℕ} (f g : Fin n → ℝ) (a : ℝ) (h : ∀ i, a * g i ^ 2 ≤ f i ^ 2) :
    a * meanSquare n g ≤ meanSquare n f := by
  rw [meanSquare_eq, meanSquare_eq, ← mul_div_assoc]
  exact div_le_div_of_nonneg_right
    (by rw [Finset.mul_sum]; exact Finset.sum_le_sum fun i _ => h i) (Nat.cast_nonneg n)

/-- `act_bounded_forward`, gelu: |gelu z| ≤ |z|, |z| Φ(−|z|) ≤ |gelu z|; for every entry bounded by R:
    Φ(−R)² ms(x) ≤ ms(gelu x) ≤ ms(x). -/
theorem bounded_forward :
    (∀ z : ℝ, |gelu z| ≤ |z| ∧ |z| * cdf (gaussianReal 0 1) (-|z|) ≤ |gelu z|) ∧
    ∀ (n : ℕ) (R : ℝ) (x : Fin n → ℝ), (∀ i, |x i| ≤ R) →
      meanSquare n (fun i => gelu (x i)) ≤ meanSquare n x ∧
      cdf (gaussianReal 0 1) (-R) ^ 2 * meanSquare n x ≤ meanSquare n (fun i => gelu (x i)) := by
  refine ⟨fun z => ⟨abs_gelu_le z, abs_gelu_ge z⟩, fun n R x hx => ⟨?_, ?_⟩⟩
  · simpa using ms_le_mul (fun i => gelu (x i)) x 1 fun i => by simpa using gelu_sq_le (x i)
  · refine mul_ms_le (fun i => gelu (x i)) x _ fun i => ?_
    have hΦ : normCdf (-R) ≤ normCdf (-|x i|) := strictMono_normCdf.monotone (by linarith [hx i])
    have h0 : 0 ≤ normCdf (-R) := normCdf_nonneg _
    have h1 : |x i| * normCdf (-R) ≤ |gelu (x i)| :=
      le_trans (mul_le_mul_of_nonneg_left hΦ (abs_nonneg _)) (abs_gelu_ge (x i))
    have := pow_le_pow_left₀ (by positivity) h1 2
    rw [mul_pow, sq_abs, sq_abs] at this
    change normCdf (-R) ^ 2 * x i ^ 2 ≤ gelu (x i) ^ 2
    linarith

/-- `act_backward_adjoint`, gelu: the executed backward is the vector-Jacobian product. -/
theorem backward_adjoint (n : ℕ) (dy x v : Fin n → ℝ) :
    HasDerivAt (fun t : ℝ => ∑ i, dy i * gelu (x i + t * v i)) (∑ i, geluVjp (dy i) (x i) * v i) 0 := by
  have hterm : ∀ i, HasDerivAt (fun t : ℝ => dy i * gelu (x i + t * v i)) (geluVjp (dy i) (x i) * v i) 0 := by
    intro i
    have hin : HasDerivAt (fun t : ℝ => x i + t * v i) (v i) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (v i)).const_add (x i)
    have hcomp := ((hasDerivAt_gelu (x i + 0 * v i)).comp (0 : ℝ) hin).const_mul (dy i)
    rw [geluVjp_eq]
    simpa [mul_assoc] using hcomp
  exact HasDerivAt.fun_sum (u := Finset.univ) fun i _ => hterm i

/-- `act_backward`, gelu: ms(geluVjp(dy, x)) ≤ (5/4)² ms(dy). -/
theorem backward (n : ℕ) (dy x : Fin n → ℝ) :
    meanSquare n (fun i => geluVjp (dy i) (x i)) ≤ (5 / 4) ^ 2 * meanSquare n dy := by
  refine ms_le_mul (fun i => geluVjp (dy i) (x i)) dy ((5 / 4) ^ 2) fun i => ?_
  rw [geluVjp_eq, mul_pow, mul_comm]
  exact mul_le_mul_of_nonneg_right (geluD_sq_le (x i)) (sq_nonneg _)

/-- `act_lipschitz`, gelu: ms(gelu(x + d) − gelu(x)) ≤ (5/4)² ms(d). -/
theorem lipschitz (n : ℕ) (x d : Fin n → ℝ) :
    meanSquare n (fun i => gelu (x i + d i) - gelu (x i)) ≤ (5 / 4) ^ 2 * meanSquare n d := by
  refine ms_le_mul _ d ((5 / 4) ^ 2) fun i => ?_
  have h := gelu_lipschitz (x i + d i) (x i)
  rw [add_sub_cancel_left] at h
  have := pow_le_pow_left₀ (abs_nonneg _) h 2
  rwa [mul_pow, sq_abs, sq_abs] at this

/-- `act_gaussian_moments`, gelu: E gelu(z)² ≤ v for z ~ N(0, v). -/
theorem gaussian_moment (v : NNReal) : ∫ z, (gelu z) ^ 2 ∂(gaussianReal 0 v) ≤ (v : ℝ) := gauss_gelu_sq_le v

end TensorEngine.Gelu
