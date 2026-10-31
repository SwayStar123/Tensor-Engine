/- One-variable Taylor tools for the Adam step along the diagonal line (`AdamSde/Line.lean`): a quadratic
   remainder bound at 0 gives the derivative, and a Lipschitz derivative gives the second-order bound. -/
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Asymptotics.Lemmas

open Filter Topology Asymptotics

namespace TensorEngine.AdamSde

/-- A quadratic remainder bound at 0 gives the derivative at 0. -/
lemma hasDerivAt_of_sq_bound {f : ℝ → ℝ} {d L : ℝ} (h : ∀ r, |f r - f 0 - r * d| ≤ L * r ^ 2) :
    HasDerivAt f d 0 := by
  rw [hasDerivAt_iff_isLittleO_nhds_zero]
  refine (IsBigO.of_bound L (Eventually.of_forall fun r => ?_)).trans_isLittleO (isLittleO_pow_id one_lt_two)
  rw [Real.norm_eq_abs, Real.norm_eq_abs, zero_add, smul_eq_mul, abs_of_nonneg (sq_nonneg r)]
  exact h r

/-- Second-order Taylor bound from a Lipschitz derivative at 0: |g r − g 0 − r D 0| ≤ (M / 2) r². -/
lemma taylor_sq {g D : ℝ → ℝ} {M : ℝ} (hg : ∀ τ, HasDerivAt g (D τ) τ) (hD : ∀ τ, |D τ - D 0| ≤ M * |τ|) :
    ∀ r, |g r - g 0 - r * D 0| ≤ M / 2 * r ^ 2 := by
  -- the case r ≥ 0, for any such g, D
  have pos : ∀ (g D : ℝ → ℝ), (∀ τ, HasDerivAt g (D τ) τ) → (∀ τ, |D τ - D 0| ≤ M * |τ|) →
      ∀ r, 0 ≤ r → |g r - g 0 - r * D 0| ≤ M / 2 * r ^ 2 := by
    intro g D hg hD r hr
    have mono : ∀ s : ℝ, s = 1 ∨ s = -1 → s * (g r - g 0 - r * D 0) - M / 2 * r ^ 2 ≤ 0 := by
      intro s hs
      have hs2 : |s| = 1 := by rcases hs with rfl | rfl <;> simp
      set h : ℝ → ℝ := fun τ => s * (g τ - g 0 - τ * D 0) - M / 2 * τ ^ 2
      have hh : ∀ τ, HasDerivAt h (s * (D τ - D 0) - M * τ) τ := fun τ => by
        have h1 : HasDerivAt (fun τ => s * (g τ - g 0 - τ * D 0)) (s * (D τ - D 0)) τ := by
          have := (((hg τ).sub_const (g 0)).sub ((hasDerivAt_id' τ).mul_const (D 0))).const_mul s
          simpa using this
        have h2 : HasDerivAt (fun τ : ℝ => M / 2 * τ ^ 2) (M * τ) τ := by
          have := (hasDerivAt_pow 2 τ).const_mul (M / 2)
          convert this using 1
          push_cast
          ring
        exact h1.sub h2
      have hanti : AntitoneOn h (Set.Ici 0) := by
        refine antitoneOn_of_deriv_nonpos (convex_Ici 0) (fun τ _ => (hh τ).continuousAt.continuousWithinAt)
          (fun τ _ => (hh τ).differentiableAt.differentiableWithinAt) fun τ hτ => ?_
        rw [interior_Ici, Set.mem_Ioi] at hτ
        rw [(hh τ).deriv]
        have h1 : s * (D τ - D 0) ≤ |D τ - D 0| := by
          calc s * (D τ - D 0) ≤ |s * (D τ - D 0)| := le_abs_self _
            _ = |D τ - D 0| := by rw [abs_mul, hs2, one_mul]
        have h2 := hD τ
        rw [abs_of_pos hτ] at h2
        linarith
      have := hanti (Set.mem_Ici.2 le_rfl) (Set.mem_Ici.2 hr) hr
      simpa [h] using this
    have h1 := mono 1 (Or.inl rfl)
    have h2 := mono (-1) (Or.inr rfl)
    rw [abs_le]
    constructor <;> linarith
  intro r
  rcases le_total 0 r with hr | hr
  · exact pos g D hg hD r hr
  · have hg' : ∀ τ, HasDerivAt (fun τ => g (-τ)) (-D (-τ)) τ := fun τ => by
      have := (hg (-τ)).comp τ ((hasDerivAt_id' τ).neg)
      rw [mul_neg_one] at this
      exact this
    have hD' : ∀ τ, |-D (-τ) - -D (-0)| ≤ M * |τ| := fun τ => by
      rw [neg_zero, show -D (-τ) - -D 0 = -(D (-τ) - D 0) by ring, abs_neg, ← abs_neg τ]
      exact hD (-τ)
    have h := pos (fun τ => g (-τ)) (fun τ => -D (-τ)) hg' (by simpa using hD') (-r) (by linarith)
    simp only [neg_neg, neg_zero] at h
    rw [show g r - g 0 - r * D 0 = g r - g 0 - -r * -D 0 by ring]
    simpa [neg_sq] using h

end TensorEngine.AdamSde
