import Mathlib.Analysis.Calculus.Taylor
/-! Scalar estimates for Sinkhorn sensitivity. -/

namespace TensorEngine.SinkhornSensitivity

open Set

/-- The square root of `1 - δ` lies below its elementary affine majorant. -/
theorem sqrt_one_sub_le (δ : ℝ) (h1 : δ ≤ 1) :
    Real.sqrt (1 - δ) ≤ 1 - δ / 2 := by
  have hr : 0 ≤ 1 - δ / 2 := by linarith
  rw [← sq_le_sq₀ (Real.sqrt_nonneg _) hr, Real.sq_sqrt (by linarith)]
  nlinarith [sq_nonneg δ]

/-- Endpoint control and a second-derivative bound control the initial derivative. -/
theorem deriv_le_of_taylor (g g' g'' : ℝ → ℝ) (h S M : ℝ) (hh : 0 < h)
    (hd : ∀ t ∈ Set.Icc 0 h, HasDerivAt g (g' t) t)
    (hd2 : ∀ t ∈ Set.Icc 0 h, HasDerivAt g' (g'' t) t)
    (hM : ∀ t ∈ Set.Icc 0 h, |g'' t| ≤ M)
    (hS0 : |g 0| ≤ S) (hSh : |g h| ≤ S) : |g' 0| ≤ 2 * S / h + M * h / 2 := by
  have hgcont : ContinuousOn g (Icc 0 h) := fun t ht => (hd t ht).continuousAt.continuousWithinAt
  have hgpcont : ContinuousOn g' (Icc 0 h) := fun t ht => (hd2 t ht).continuousAt.continuousWithinAt
  have hgdiff : DifferentiableOn ℝ g (Icc 0 h) := fun t ht => (hd t ht).differentiableAt.differentiableWithinAt
  have huniq := uniqueDiffOn_Icc hh
  have hderiv : Set.EqOn (derivWithin g (Icc 0 h)) g' (Icc 0 h) := by
    intro t ht
    exact (hd t ht).hasDerivWithinAt.derivWithin (huniq t ht)
  have hcd : ContDiffOn ℝ 1 g (Icc 0 h) :=
    (contDiffOn_one_iff_derivWithin huniq).2 ⟨hgdiff,
      hgpcont.congr (fun _t ht => hderiv ht)⟩
  obtain ⟨x, hx, hrem⟩ := taylor_mean_remainder_lagrange (n := 1) (ne_of_lt hh)
    (by simpa [uIcc_of_le hh.le] using hcd)
    (by
      rw [uIcc_of_le hh.le]
      intro t ht
      have ht' : t ∈ Icc 0 h := by
        rw [uIoo_of_le hh.le] at ht
        exact ⟨ht.1.le, ht.2.le⟩
      have hd' := ((hd2 t ht').hasDerivWithinAt.congr
        (fun _y hy => hderiv hy) (hderiv ht')).differentiableWithinAt.mono
          (Ioo_subset_Icc_self : Ioo 0 h ⊆ Icc 0 h)
      simpa only [iteratedDerivWithin_succ, iteratedDerivWithin_zero, uIoo_of_le hh.le] using hd')
  have hx' : x ∈ Icc 0 h := by
    rw [uIoo_of_le hh.le] at hx
    exact ⟨hx.1.le, hx.2.le⟩
  have hit1 : iteratedDerivWithin 1 g (uIcc 0 h) 0 = g' 0 := by
    rw [uIcc_of_le hh.le, iteratedDerivWithin_succ, iteratedDerivWithin_zero]
    exact (hd 0 ⟨le_rfl, hh.le⟩).hasDerivWithinAt.derivWithin
      (uniqueDiffOn_Icc hh 0 ⟨le_rfl, hh.le⟩)
  have hit2 : iteratedDerivWithin 2 g (uIcc 0 h) x = g'' x := by
    rw [show (2 : ℕ) = 1 + 1 by omega, iteratedDerivWithin_succ, uIcc_of_le hh.le,
      iteratedDerivWithin_succ, iteratedDerivWithin_zero]
    apply HasDerivWithinAt.derivWithin
    · exact (hd2 x hx').hasDerivWithinAt.congr
        (fun _t ht => hderiv ht) (hderiv hx')
    · exact uniqueDiffOn_Icc hh x hx'
  rw [taylorWithinEval_succ, taylor_within_zero_eval, hit1] at hrem
  norm_num at hrem
  rw [hit2] at hrem
  have hR : |g h - g 0 - h * g' 0| ≤ M * h ^ 2 / 2 := by
    rw [show g h - g 0 - h * g' 0 = g h - (g 0 + h * g' 0) by ring,
      hrem, abs_div, abs_mul, abs_pow, abs_of_pos hh]
    norm_num
    gcongr
    exact hM x hx'
  have hgh : |g h - g 0| ≤ 2 * S := by
    calc
      |g h - g 0| ≤ |g h| + |g 0| := abs_sub _ _
      _ ≤ 2 * S := by linarith
  have hslope : h * |g' 0| ≤ 2 * S + M * h ^ 2 / 2 := by
    rw [← abs_of_pos hh, ← abs_mul]
    simp only [abs_of_pos hh]
    calc
      |h * g' 0| = |(g h - g 0) - (g h - g 0 - h * g' 0)| := by congr 1; ring
      _ ≤ |g h - g 0| + |g h - g 0 - h * g' 0| := abs_sub _ _
      _ ≤ 2 * S + M * h ^ 2 / 2 := add_le_add hgh hR
  calc
    |g' 0| ≤ (2 * S + M * h ^ 2 / 2) / h := (le_div_iff₀ hh).2 (by simpa [mul_comm] using hslope)
    _ = 2 * S / h + M * h / 2 := by field_simp

end TensorEngine.SinkhornSensitivity
