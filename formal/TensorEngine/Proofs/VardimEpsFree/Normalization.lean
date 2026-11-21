import TensorEngine.Proofs.VardimEpsFree.Projection
import TensorEngine.Proofs.VardimReal.Plus

noncomputable section

namespace TensorEngine.VardimReal

variable {k : ℕ} {α : ℕ → ℝ} {r b : ℝ}

/-- The two terms of the local PL constant come from varying the numerator and the inverse scale. -/
private theorem divSqrt_on_momentBox (f : (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (s : Fin k)
    {A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) (hb : 0 < b) (hs : b ≤ α s - r)
    (hf : Measurable (Function.uncurry f))
    (hgap : ∀ μ μ' u u', |f μ u - f μ' u'| ≤ A * ‖Fin.append μ u - Fin.append μ' u'‖)
    (hsize : ∀ μ u, (∀ i : Fin k, |μ i - α i| ≤ r) → |f μ u| ≤ B * (1 + ‖Fin.append μ u‖)) :
    JointPLOnMomentBox (fun μ u => f μ u / Real.sqrt (μ s)) α r
      (A / Real.sqrt b + B / (2 * b * Real.sqrt b)) 1 := by
  refine ⟨hf.div (((measurable_pi_apply s).comp measurable_fst).sqrt), ?_⟩
  intro μ μ' u u' hμ hμ'
  let v := Fin.append μ u
  let v' := Fin.append μ' u'
  let W := 1 + ‖v‖ + ‖v'‖
  let g := 1 / Real.sqrt (μ s)
  let g' := 1 / Real.sqrt (μ' s)
  -- Shifting each moment down by b makes the clipped inverse-square-root bounds exact on the box.
  have hshift (m : ℝ) (hm : |m - α s| ≤ r) : max (m - b) 0 + b = m := by
    have hmb : 0 ≤ m - b := by linarith only [hs, (abs_le.mp hm).1]
    rw [max_eq_left hmb, sub_add_cancel]
  have hg : |g| ≤ 1 / Real.sqrt b := by
    simpa only [g, hshift _ (hμ s)] using invSqrt_abs_le hb (μ s - b)
  have hden : |μ s - μ' s| ≤ ‖v - v'‖ := by
    simpa only [v, v', Pi.sub_apply, Fin.append_left, Real.norm_eq_abs] using
      norm_le_pi_norm (v - v') (Fin.castAdd k s)
  have hgg : |g - g'| ≤ 1 / (2 * b * Real.sqrt b) * ‖v - v'‖ := by
    have h := invSqrt_lipschitz hb (μ s - b) (μ' s - b)
    rw [hshift _ (hμ s), hshift _ (hμ' s), sub_sub_sub_cancel_right] at h
    exact h.trans (mul_le_mul_of_nonneg_left hden (by positivity))
  -- The joint PL weight dominates both 1 and the growth weight at the second row.
  have hw' : 1 + ‖v'‖ ≤ W := by
    dsimp only [W]
    linarith only [norm_nonneg v]
  have hw : 1 ≤ W := by linarith only [hw', norm_nonneg v']
  have hd : |f μ u - f μ' u'| ≤ A * W * ‖v - v'‖ :=
    (hgap μ μ' u u').trans (mul_le_mul_of_nonneg_right (le_mul_of_one_le_right hA hw) (norm_nonneg _))
  have hy : |f μ' u'| ≤ B * W :=
    (hsize μ' u' hμ').trans (mul_le_mul_of_nonneg_left hw' hB)
  -- Split the quotient difference at the second numerator and the first denominator.
  have hsplit : f μ u / Real.sqrt (μ s) - f μ' u' / Real.sqrt (μ' s) =
      (f μ u - f μ' u') * g + f μ' u' * (g - g') := by
    simp only [g, g', div_eq_mul_inv, one_mul]
    ring
  rw [hsplit, pow_one]
  calc
    _ ≤ |f μ u - f μ' u'| * |g| + |f μ' u'| * |g - g'| := by
      simpa only [abs_mul] using abs_add_le ((f μ u - f μ' u') * g) (f μ' u' * (g - g'))
    _ ≤ (A * W * ‖v - v'‖) * (1 / Real.sqrt b) +
        (B * W) * (1 / (2 * b * Real.sqrt b) * ‖v - v'‖) :=
      add_le_add (mul_le_mul hd hg (abs_nonneg _) ((abs_nonneg _).trans hd))
        (mul_le_mul hy hgg (abs_nonneg _) ((abs_nonneg _).trans hy))
    _ = (A / Real.sqrt b + B / (2 * b * Real.sqrt b)) * W * ‖v - v'‖ := by
      simp only [div_eq_mul_inv, one_mul]
      ring

/-- P71 Cor 14 (6.5), TP III [A:366-379], admits an ε-free RMS read at any positive lower bound. -/
theorem rmsNorm_on_momentBox (j s : Fin k) (hr : 0 < r) (hb : 0 < b) (hs : b ≤ α s - r) :
    JointPLOnMomentBox (fun μ u => u j / Real.sqrt (μ s)) α r
      (1 / Real.sqrt b + 1 / (2 * b * Real.sqrt b)) 1 := by
  refine divSqrt_on_momentBox (fun _ u => u j) s (A := 1) (B := 1) zero_le_one zero_le_one hb hs
    ((measurable_pi_apply j).comp measurable_snd) ?_ ?_
  · intro μ μ' u u'
    simpa only [one_mul, Pi.sub_apply, Fin.append_right, Real.norm_eq_abs] using
      norm_le_pi_norm (Fin.append μ u - Fin.append μ' u') (Fin.natAdd k j)
  · intro μ u _
    have hu : |u j| ≤ ‖Fin.append μ u‖ := by
      simpa only [Fin.append_right, Real.norm_eq_abs] using norm_le_pi_norm (Fin.append μ u) (Fin.natAdd k j)
    linarith only [hu]

/-- P71 Cor 14 (6.6), TP III [A:366-379], admits a causal mean and positive centered variance. -/
theorem layerNorm_on_momentBox (j a s : Fin k) (hr : 0 < r) (hb : 0 < b) (hs : b ≤ α s - r) :
    JointPLOnMomentBox (fun μ u => (u j - μ a) / Real.sqrt (μ s)) α r
      (2 / Real.sqrt b + (1 + (|α a| + r)) / (2 * b * Real.sqrt b)) 1 := by
  refine divSqrt_on_momentBox (fun μ u => u j - μ a) s (A := 2) (B := 1 + (|α a| + r))
    (by norm_num) (by positivity) hb hs
    (((measurable_pi_apply j).comp measurable_snd).sub ((measurable_pi_apply a).comp measurable_fst)) ?_ ?_
  · intro μ μ' u u'
    let d := ‖Fin.append μ u - Fin.append μ' u'‖
    -- Each of the two coordinate differences costs at most one joint sup-norm gap.
    have hu : |u j - u' j| ≤ d := by
      simpa only [d, Pi.sub_apply, Fin.append_right, Real.norm_eq_abs] using
        norm_le_pi_norm (Fin.append μ u - Fin.append μ' u') (Fin.natAdd k j)
    have hm : |μ a - μ' a| ≤ d := by
      simpa only [d, Pi.sub_apply, Fin.append_left, Real.norm_eq_abs] using
        norm_le_pi_norm (Fin.append μ u - Fin.append μ' u') (Fin.castAdd k a)
    change |(u j - μ a) - (u' j - μ' a)| ≤ 2 * d
    rw [sub_sub_sub_comm]
    exact (abs_sub _ _).trans (by linarith only [hu, hm])
  · intro μ u hμ
    have hu : |u j| ≤ ‖Fin.append μ u‖ := by
      simpa only [Fin.append_right, Real.norm_eq_abs] using norm_le_pi_norm (Fin.append μ u) (Fin.natAdd k j)
    -- The mean stays within r of its centre throughout the box.
    have hm : |μ a| ≤ |α a| + r := by
      have htri := abs_add_le (μ a - α a) (α a)
      rw [sub_add_cancel] at htri
      linarith only [htri, hμ a]
    calc
      |u j - μ a| ≤ ‖Fin.append μ u‖ + (|α a| + r) := (abs_sub _ _).trans (add_le_add hu hm)
      _ ≤ (1 + (|α a| + r)) * (1 + ‖Fin.append μ u‖) := by
        nlinarith only [mul_nonneg (add_nonneg (abs_nonneg (α a)) hr.le) (norm_nonneg (Fin.append μ u))]

end TensorEngine.VardimReal
