/- Pointwise ingredients for the all-step smooth readout bracket.  Both SiLU' and GELU' are
   complementary under reflection, are at least 1/2 on the nonnegative half-line, and are at
   most 5/4.  The final lemma isolates the algebra after pairing the outer Gaussian at s and
   -s: if the two inner shifted-Gaussian averages lie in [1/2, 5/4], the paired contribution
   is at least 1/8. -/
import TensorEngine.Proofs.Coefficients.ActSups

namespace TensorEngine.Coefficients

open Ops
open MeasureTheory ProbabilityTheory

lemma siluD_neg (x : ℝ) : siluVjp 1 (-x) = 1 - siluVjp 1 x := by
  rw [siluVjp_real, siluVjp_real, Real.sigmoid_neg]
  ring

lemma siluD_ge_half {x : ℝ} (hx : 0 ≤ x) : 1 / 2 ≤ siluVjp 1 x := by
  rw [siluVjp_real]
  have hs0 : 1 / 2 ≤ Real.sigmoid x := by
    simpa [Real.sigmoid_zero] using Real.sigmoid_monotone hx
  have hs1 := Real.sigmoid_lt_one x
  have hterm : 0 ≤ x * (1 - Real.sigmoid x) := mul_nonneg hx (by linarith)
  nlinarith [Real.sigmoid_pos x]

lemma siluD_le_five_quarters (x : ℝ) : siluVjp 1 x ≤ 5 / 4 :=
  le_trans (le_abs_self _) (silu_sups.2.1 x)

lemma geluD_neg (x : ℝ) : geluVjp 1 (-x) = 1 - geluVjp 1 x := by
  simp only [Gelu.geluVjp_one, Gelu.geluD_neg]

lemma geluD_ge_half {x : ℝ} (hx : 0 ≤ x) : 1 / 2 ≤ geluVjp 1 x := by
  rw [Gelu.geluVjp_one]
  unfold Gelu.geluD
  have hc : 1 / 2 ≤ normCdf x := by
    rw [← Gelu.normCdf_zero]
    exact Gelu.strictMono_normCdf.monotone hx
  nlinarith [Gelu.normPdf_nonneg x]

lemma geluD_le_five_quarters (x : ℝ) : geluVjp 1 x ≤ 5 / 4 := by
  rw [Gelu.geluVjp_one]
  exact Gelu.geluD_le x

/-- A Gaussian density centred on the nonnegative half-line puts at least as much
mass at `x` as at `-x`, for `x ≥ 0`. -/
lemma gaussianPDFReal_reflect_le {a x : ℝ} {v : NNReal} (ha : 0 ≤ a) (hx : 0 ≤ x) :
    gaussianPDFReal a v (-x) ≤ gaussianPDFReal a v x := by
  by_cases hv : v = 0
  · simp [gaussianPDFReal, hv]
  · have hvp : 0 < (v : ℝ) := NNReal.coe_pos.2 (pos_iff_ne_zero.2 hv)
    simp only [gaussianPDFReal]
    refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) (by positivity)
    apply div_le_div_of_nonneg_right _ (by positivity)
    nlinarith [mul_nonneg ha hx]

/-- Algebraic core of the reflection argument.  Here `d` is the derivative at `s ≥ 0`,
`A` is the conditional average at the shift using `d`, and `C` is the one using `1 - d`.
The expression is exactly the sum of the contributions at `s` and `-s`. -/
theorem reflected_shift_pair_lower {d A C : ℝ}
    (hd0 : 1 / 2 ≤ d) (hA0 : 1 / 2 ≤ A)
    (hC0 : 1 / 2 ≤ C) (hC1 : C ≤ 5 / 4) :
    1 / 8 ≤ d * A + (1 - d) * (1 - C) := by
  rcases le_total d 1 with hd | hd
  · have hfirst : d / 2 ≤ d * A := by
      nlinarith
    have hsecond : -(1 - d) / 4 ≤ (1 - d) * (1 - C) := by
      nlinarith
    nlinarith
  · have hfirst : d / 2 ≤ d * A := by
      nlinarith
    have hsecond : (1 - d) / 2 ≤ (1 - d) * (1 - C) := by
      nlinarith
    nlinarith

end TensorEngine.Coefficients
