/- The exact GELU (`TensorEngine/Ops/Gelu.lean`) over ℝ. The error function over ℝ is the true one, written through
   Mathlib's standard Gaussian CDF: `normCdf` = Φ = `ProbabilityTheory.cdf (gaussianReal 0 1)` and
   erf x = 2 Φ(√2 x) − 1 (Mathlib has no `Real.erf`). Bridge lemmas: `gelu x = x Φ(x)` and
   `geluVjp dy x = dy (Φ(x) + x φ(x))` with φ = `normPdf` = Mathlib's `gaussianPDFReal 0 1`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Probability.CDF
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import TensorEngine.Ops.Gelu
import TensorEngine.OpsReal

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Ops

/-- The standard normal CDF Φ (Mathlib's `cdf` of `gaussianReal 0 1`). -/
noncomputable def normCdf (x : ℝ) : ℝ := cdf (gaussianReal 0 1) x

/-- The standard normal density φ(x) = e^{−x²/2} / √(2π). -/
noncomputable def normPdf (x : ℝ) : ℝ := (Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-x ^ 2 / 2)

/-- The real error function and π: erf x = 2 Φ(√2 x) − 1. -/
noncomputable instance : ScalarErf ℝ where
  pi := Real.pi
  erf x := 2 * normCdf (Real.sqrt 2 * x) - 1

@[simp] lemma pi_real : (ScalarErf.pi : ℝ) = Real.pi := rfl

lemma erf_real (x : ℝ) : (ScalarErf.erf x : ℝ) = 2 * normCdf (Real.sqrt 2 * x) - 1 := rfl

lemma normPdf_eq_gaussianPDFReal (x : ℝ) : normPdf x = gaussianPDFReal 0 1 x := by
  simp [normPdf, gaussianPDFReal_def]

private lemma sqrt_two_mul_sqrt_half : Real.sqrt 2 * Real.sqrt (1 / 2) = 1 := by
  rw [← Real.sqrt_mul (by norm_num)]; norm_num

/-- The erf argument of ATen's formula recovers x: √2 · (x · √(1/2)) = x. -/
private lemma erf_arg (x : ℝ) : Real.sqrt 2 * (x * Real.sqrt (1 / 2)) = x := by
  rw [mul_left_comm, sqrt_two_mul_sqrt_half, mul_one]

/-- The executed GELU at ℝ is x Φ(x). -/
theorem gelu_real (x : ℝ) : gelu x = x * normCdf x := by
  simp only [gelu, ofNat_real, sqrt_real, erf_real, Nat.cast_ofNat, erf_arg]
  ring

/-- ATen's backward constant: (2/√π) · √(1/2) · (1/2) = 1/√(2π). -/
private lemma kbeta : 2 / Real.sqrt Real.pi * Real.sqrt (1 / 2) * (1 / 2) = (Real.sqrt (2 * Real.pi))⁻¹ := by
  have hp : 0 < Real.sqrt Real.pi := Real.sqrt_pos.mpr Real.pi_pos
  have h2 : 0 < Real.sqrt 2 := by positivity
  have hh : Real.sqrt (1 / 2) = (Real.sqrt 2)⁻¹ := by
    rw [one_div, Real.sqrt_inv]
  rw [Real.sqrt_mul (by norm_num), hh]
  field_simp

/-- The executed GELU backward at ℝ is dy (Φ(x) + x φ(x)). -/
theorem geluVjp_real (dy x : ℝ) : geluVjp dy x = dy * (normCdf x + x * normPdf x) := by
  simp only [geluVjp, ofNat_real, sqrt_real, erf_real, pi_real, exp_real, Nat.cast_ofNat, erf_arg]
  rw [kbeta, normPdf]
  congr 1
  have : x * x * -(1 / 2 : ℝ) = -x ^ 2 / 2 := by ring
  rw [this]
  ring

end TensorEngine.Ops
