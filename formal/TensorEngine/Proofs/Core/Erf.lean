import TensorEngine.Proofs.Gelu.Cdf

/-! The derivative of erf over ℝ, erf′ = (2/√π) e^{−t²}, and of erf′ itself; erf is continuous and bounded by 1. -/

open TensorEngine.Ops

noncomputable section

namespace TensorEngine.Core.Interval

/-- erf′ = (2/√π) e^{−t²}. -/
def RJ.erf1 (t : ℝ) : ℝ := 2 / Real.sqrt Real.pi * Real.exp (-t ^ 2)

/-- erf′ = (2/√π) e^{−t²}. -/
lemma hasDerivAt_erf (t : ℝ) : HasDerivAt (ScalarErf.erf : ℝ → ℝ) (RJ.erf1 t) t := by
  have h := ((Gelu.hasDerivAt_normCdf (Real.sqrt 2 * t)).comp t
    ((hasDerivAt_id t).const_mul (Real.sqrt 2))).const_mul 2 |>.sub_const 1
  have hf : (ScalarErf.erf : ℝ → ℝ) = fun u => 2 * (normCdf ∘ (Real.sqrt 2 * ·)) u - 1 :=
    funext fun _ => rfl
  rw [hf]
  convert h using 1
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hpi : Real.sqrt (2 * Real.pi) = Real.sqrt 2 * Real.sqrt Real.pi := Real.sqrt_mul (by norm_num) _
  have hs : 0 < Real.sqrt 2 := by positivity
  have hp : 0 < Real.sqrt Real.pi := Real.sqrt_pos.mpr Real.pi_pos
  simp only [RJ.erf1, normPdf, mul_pow, h2, hpi]
  field_simp

lemma hasDerivAt_erf1 (t : ℝ) : HasDerivAt RJ.erf1 (2 * -(t * RJ.erf1 t)) t := by
  refine ((((hasDerivAt_id t).pow 2).neg.exp).const_mul (2 / Real.sqrt Real.pi)).congr_deriv ?_
  simp only [RJ.erf1, Pi.neg_apply, Pi.pow_apply, id]
  ring

lemma continuous_erf : Continuous fun x : ℝ => (ScalarErf.erf x : ℝ) :=
  continuous_iff_continuousAt.2 fun x => (hasDerivAt_erf x).continuousAt

lemma abs_erf_le_one (x : ℝ) : |(ScalarErf.erf x : ℝ)| ≤ 1 := by
  rw [show (ScalarErf.erf x : ℝ) = 2 * normCdf (Real.sqrt 2 * x) - 1 from rfl, abs_le]
  constructor <;> linarith [Gelu.normCdf_nonneg (Real.sqrt 2 * x), Gelu.normCdf_le_one (Real.sqrt 2 * x)]

end TensorEngine.Core.Interval
