import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.Normed.Operator.Basic
import TensorEngine.Proofs.HyperFeedback.Expansion

/-!
# Certified truncation of the feedback expansion (p18 Theorem 11, Corollaries 3.1, 11.1)

With transport bounds `‖A_l‖ ≤ a_l` (`a_l ≥ 1`) and feedback bounds `‖B_l‖ ≤ b_l`, the coefficient of
`k` feedback passes is at most `S P λ^k / k!` (`S` the input and source sizes, `P = Π a_l`,
`λ = Σ b_l / a_l` the cumulative feedback gain), so keeping `r` passes errs by at most
`S P e^{zλ} (zλ)^{r+1}/(r+1)!`. A depth-free cutoff needs `λ` and `Σ (a_l − 1)` bounded uniformly in
depth; a fixed gate size does not give that. The RMS curve's coefficients `h_s` are determined by the
curve on any open interval of `z`.
-/

namespace TensorEngine.HyperFeedback

open Finset

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- (32): the `k`-pass coefficient is at most `S P λ^k / k!`. -/
theorem feedbackCoeff_norm_le (A B : ℕ → E →L[ℝ] E) (f : ℕ → E) (x : E) (a b : ℕ → ℝ)
    (ha1 : ∀ l, 1 ≤ a l) (hA : ∀ l, ‖A l‖ ≤ a l) (hB : ∀ l, ‖B l‖ ≤ b l) (L k : ℕ) :
    ‖feedbackCoeff (fun l => (A l : E →ₗ[ℝ] E)) (fun l => (B l : E →ₗ[ℝ] E)) f x L k‖ ≤
      (‖x‖ + ∑ l ∈ range L, ‖f l‖) * (∏ l ∈ range L, a l) *
        (∑ l ∈ range L, b l / a l) ^ k / k.factorial := by
  sorry

/-- (33): truncating after `r` feedback passes errs by at most `S P e^{zλ} (zλ)^{r+1}/(r+1)!`. -/
theorem feedback_truncation_le (A B : ℕ → E →L[ℝ] E) (f : ℕ → E) (x : E) (a b : ℕ → ℝ)
    (ha1 : ∀ l, 1 ≤ a l) (hA : ∀ l, ‖A l‖ ≤ a l) (hB : ∀ l, ‖B l‖ ≤ b l) (L r : ℕ) (z : ℝ)
    (hz : 0 ≤ z) :
    ‖feedbackState (fun l => (A l : E →ₗ[ℝ] E)) (fun l => (B l : E →ₗ[ℝ] E)) f x L z -
        ∑ k ∈ range (r + 1),
          z ^ k • feedbackCoeff (fun l => (A l : E →ₗ[ℝ] E)) (fun l => (B l : E →ₗ[ℝ] E)) f x L k‖ ≤
      (‖x‖ + ∑ l ∈ range L, ‖f l‖) * (∏ l ∈ range L, a l) *
        Real.exp (z * ∑ l ∈ range L, b l / a l) *
        (z * ∑ l ∈ range L, b l / a l) ^ (r + 1) / (r + 1).factorial := by
  sorry

/-- Corollary 11.1: with `Σ (a_l − 1) ≤ A0`, `Σ b_l ≤ B0` and `S ≤ S0` the truncation error is at most
`S0 e^{A0 + z B0} (z B0)^{r+1}/(r+1)!`, uniformly in depth. -/
theorem feedback_truncation_uniform (A B : ℕ → E →L[ℝ] E) (f : ℕ → E) (x : E) (a b : ℕ → ℝ)
    (ha1 : ∀ l, 1 ≤ a l) (hA : ∀ l, ‖A l‖ ≤ a l) (hB : ∀ l, ‖B l‖ ≤ b l) (L r : ℕ) (z A0 B0 S0 : ℝ)
    (hz : 0 ≤ z) (hb0 : ∀ l, 0 ≤ b l) (hAs : ∑ l ∈ range L, (a l - 1) ≤ A0)
    (hBs : ∑ l ∈ range L, b l ≤ B0) (hS : ‖x‖ + ∑ l ∈ range L, ‖f l‖ ≤ S0) :
    ‖feedbackState (fun l => (A l : E →ₗ[ℝ] E)) (fun l => (B l : E →ₗ[ℝ] E)) f x L z -
        ∑ k ∈ range (r + 1),
          z ^ k • feedbackCoeff (fun l => (A l : E →ₗ[ℝ] E)) (fun l => (B l : E →ₗ[ℝ] E)) f x L k‖ ≤
      S0 * Real.exp (A0 + z * B0) * (z * B0) ^ (r + 1) / (r + 1).factorial := by
  sorry

/-- Corollary 3.1: the coefficients `h_s` of the squared RMS curve `Σ_s h_s z^s` are determined by the
curve on any nonempty open interval. -/
theorem curve_coeffs_unique (N : ℕ) (h h' : ℕ → ℝ) (lo hi : ℝ) (hlohi : lo < hi)
    (heq : ∀ z ∈ Set.Ioo lo hi, ∑ s ∈ range (N + 1), h s * z ^ s = ∑ s ∈ range (N + 1), h' s * z ^ s) :
    ∀ s ≤ N, h s = h' s := by
  let p : Polynomial ℝ := ∑ s ∈ range (N + 1), Polynomial.monomial s (h s - h' s)
  have hp_eval : ∀ z ∈ Set.Ioo lo hi, p.eval z = 0 := by
    intro z hz
    simp only [p, Polynomial.eval_finset_sum, Polynomial.eval_monomial]
    rw [sum_congr rfl]
    · rw [sum_sub_distrib]
      exact sub_eq_zero.mpr (heq z hz)
    · intro s hs
      ring
  have hp : p = 0 := by
    apply Polynomial.eq_zero_of_infinite_isRoot
    apply (Set.Ioo_infinite hlohi).mono
    intro z hz
    exact hp_eval z hz
  intro s hs
  have hc := congrArg (fun q : Polynomial ℝ => q.coeff s) hp
  have hc' : p.coeff s =
      ∑ t ∈ range (N + 1), (Polynomial.monomial t (h t - h' t)).coeff s := by
    simp [p]
  rw [hc', Polynomial.coeff_zero] at hc
  rw [sum_eq_single s] at hc
  · exact sub_eq_zero.mp (by simpa [Polynomial.coeff_monomial] using hc)
  · intro t ht hts
    simp [Polynomial.coeff_monomial, hts]
  · simp [hs]

end TensorEngine.HyperFeedback
