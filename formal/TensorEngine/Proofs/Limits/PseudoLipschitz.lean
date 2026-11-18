/- Elementary facts about pseudo-Lipschitz functions (sup norm on ℝ^k; the case E = ℝ^k of `Limits.PLn`) and the sup
   norm against the ℓ¹ norm. -/
import TensorEngine.Proofs.Limits.Defs
import TensorEngine.Proofs.Limits.PLn

open Finset

noncomputable section

namespace TensorEngine.Limits

theorem pi_norm_le_sum_abs {k : ℕ} (x : Fin k → ℝ) : ‖x‖ ≤ ∑ i, |x i| :=
  (pi_norm_le_iff_of_nonneg (sum_nonneg fun _ _ => abs_nonneg _)).2 fun i => by
    rw [Real.norm_eq_abs]
    exact single_le_sum (f := fun i => |x i|) (fun _ _ => abs_nonneg _) (mem_univ i)

/-- k sampled coordinates have ℓ¹ distance at most k times the sup distance. -/
theorem sum_abs_comp_le {ι : Type*} [Fintype ι] {k : ℕ} (e : Fin k → ι) (u v : ι → ℝ) :
    ∑ j, |u (e j) - v (e j)| ≤ k * ‖u - v‖ := by
  calc ∑ j, |u (e j) - v (e j)| ≤ ∑ _j : Fin k, ‖u - v‖ :=
        sum_le_sum fun j _ => by simpa [Real.norm_eq_abs] using norm_le_pi_norm (u - v) (e j)
    _ = k * ‖u - v‖ := by simp

lemma PseudoLipschitz.abs_const {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hf : PseudoLipschitz f L p) : PseudoLipschitz f |L| p :=
  PLn.abs hf

/-- Growth: |f u| ≤ (|f 0| + |L|) (1 + ‖u‖)^(p+1). -/
lemma PseudoLipschitz.growth {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hf : PseudoLipschitz f L p) (u : Fin k → ℝ) :
    |f u| ≤ (|f 0| + |L|) * (1 + ‖u‖) ^ (p + 1) :=
  PLn.growth hf u

lemma PseudoLipschitz.continuous {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hf : PseudoLipschitz f L p) : Continuous f :=
  PLn.continuous hf

/-- u ↦ (1 + ‖u‖)^(q+1) is pseudo-Lipschitz (constant q + 1, degree q). -/
lemma pseudoLipschitz_one_add_norm_pow {k : ℕ} (q : ℕ) :
    PseudoLipschitz (fun u : Fin k → ℝ => (1 + ‖u‖) ^ (q + 1)) (q + 1) q := by
  intro u u'
  have h := abs_pow_sub_pow_le (1 + ‖u‖) (1 + ‖u'‖) (q + 1)
  simp only [Nat.add_sub_cancel] at h
  have hd : |1 + ‖u‖ - (1 + ‖u'‖)| ≤ ‖u - u'‖ := by
    rw [show 1 + ‖u‖ - (1 + ‖u'‖) = ‖u‖ - ‖u'‖ by ring]
    exact abs_norm_sub_norm_le u u'
  have hm : max |1 + ‖u‖| |1 + ‖u'‖| ≤ 1 + ‖u‖ + ‖u'‖ := by
    rw [abs_of_nonneg (by positivity), abs_of_nonneg (by positivity)]
    exact max_le (by linarith [norm_nonneg u']) (by linarith [norm_nonneg u])
  calc |(1 + ‖u‖) ^ (q + 1) - (1 + ‖u'‖) ^ (q + 1)|
      ≤ |1 + ‖u‖ - (1 + ‖u'‖)| * ↑(q + 1) * max |1 + ‖u‖| |1 + ‖u'‖| ^ q := h
    _ ≤ ‖u - u'‖ * ↑(q + 1) * (1 + ‖u‖ + ‖u'‖) ^ q := by
        gcongr
    _ = (↑q + 1) * (1 + ‖u‖ + ‖u'‖) ^ q * ‖u - u'‖ := by push_cast; ring

/-- The square of a pseudo-Lipschitz function is pseudo-Lipschitz (degree 2p + 1). -/
lemma PseudoLipschitz.sq {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) :
    PseudoLipschitz (fun u => f u ^ 2) (2 * (|f 0| + |L|) * |L|) (2 * p + 1) := by
  intro u u'
  set G := |f 0| + |L|
  set s := 1 + ‖u‖ + ‖u'‖
  have hs1 : 1 ≤ s := by have := norm_nonneg u; have := norm_nonneg u'; linarith
  have hgu : |f u| ≤ G * s ^ (p + 1) :=
    (hf.growth u).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (by linarith [norm_nonneg u']) _) (by positivity))
  have hgu' : |f u'| ≤ G * s ^ (p + 1) :=
    (hf.growth u').trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (by linarith [norm_nonneg u]) _) (by positivity))
  have hdiff := hf.abs_const u u'
  calc |f u ^ 2 - f u' ^ 2| = |f u - f u'| * |f u + f u'| := by
        rw [← abs_mul]; congr 1; ring
    _ ≤ (|L| * s ^ p * ‖u - u'‖) * (2 * G * s ^ (p + 1)) := by
        gcongr
        exact (abs_add_le _ _).trans (by linarith)
    _ = 2 * G * |L| * s ^ (2 * p + 1) * ‖u - u'‖ := by ring

end TensorEngine.Limits
