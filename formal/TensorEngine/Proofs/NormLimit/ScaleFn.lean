/- The RMS norm's scale as a function of the mean square: s(m) = 1/sqrt(max m 0 + ε), Lipschitz for ε > 0 and equal to
   1/sqrt(m + ε) at every m ≥ 0. -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.Programs.General.X.MlpDefs

noncomputable section

namespace TensorEngine.Programs.NormNet

open GenX

/-- The scale of the RMS norm as a function of the mean square m = ms(a): 1/sqrt(max m 0 + ε). -/
def sN (ε : ℝ) (m : ℝ) : ℝ := 1 / Real.sqrt (max m 0 + ε)

lemma sN_lip {ε : ℝ} (hε : 0 < ε) : Lip (sN ε) := by
  set e := Real.sqrt ε with he
  have hepos : 0 < e := Real.sqrt_pos.2 hε
  refine ⟨1 / (2 * e ^ 3), by positivity, fun x y => ?_⟩
  set A := max x 0 + ε with hA
  set B := max y 0 + ε with hB
  have hAe : ε ≤ A := by have := le_max_right x 0; rw [hA]; linarith
  have hBe : ε ≤ B := by have := le_max_right y 0; rw [hB]; linarith
  have hAp : 0 < A := lt_of_lt_of_le hε hAe
  have hBp : 0 < B := lt_of_lt_of_le hε hBe
  set a := Real.sqrt A with ha
  set b := Real.sqrt B with hb
  have hae : e ≤ a := Real.sqrt_le_sqrt hAe
  have hbe : e ≤ b := Real.sqrt_le_sqrt hBe
  have hapos : 0 < a := lt_of_lt_of_le hepos hae
  have hbpos : 0 < b := lt_of_lt_of_le hepos hbe
  have ha2 : a ^ 2 = A := Real.sq_sqrt hAp.le
  have hb2 : b ^ 2 = B := Real.sq_sqrt hBp.le
  have hdiff : |max x 0 - max y 0| ≤ |x - y| := by
    have := abs_max_sub_max_le_abs x y 0
    simpa using this
  have hBA : |B - A| ≤ |x - y| := by
    have : B - A = max y 0 - max x 0 := by rw [hA, hB]; ring
    rw [this, abs_sub_comm]
    exact hdiff
  show |1 / a - 1 / b| ≤ 1 / (2 * e ^ 3) * |x - y|
  have key : 1 / a - 1 / b = (B - A) / (a * b * (a + b)) := by
    field_simp
    nlinarith [ha2, hb2]
  rw [key, abs_div, abs_of_pos (by positivity : 0 < a * b * (a + b))]
  have hden : 2 * e ^ 3 ≤ a * b * (a + b) := by
    have h1 : e * e ≤ a * b := mul_le_mul hae hbe hepos.le hapos.le
    have h2 : 2 * e ≤ a + b := by linarith
    calc 2 * e ^ 3 = (e * e) * (2 * e) := by ring
      _ ≤ (a * b) * (a + b) := mul_le_mul h1 h2 (by positivity) (by positivity)
  calc |B - A| / (a * b * (a + b)) ≤ |x - y| / (2 * e ^ 3) :=
        div_le_div₀ (abs_nonneg _) hBA (by positivity) hden
    _ = 1 / (2 * e ^ 3) * |x - y| := by ring

lemma sN_of_nonneg (ε : ℝ) {m : ℝ} (hm : 0 ≤ m) : sN ε m = 1 / Real.sqrt (m + ε) := by
  simp [sN, max_eq_left hm]

end TensorEngine.Programs.NormNet
