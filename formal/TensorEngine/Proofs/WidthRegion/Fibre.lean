import TensorEngine.Proofs.WidthRegion.PsiClose
import TensorEngine.Proofs.WidthRegion.Comparison
import TensorEngine.Proofs.Programs.Rate.IID

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal
open TensorEngine.Programs (stdPi)

noncomputable section

namespace TensorEngine.WidthRegion

section
variable {v : ℝ → ℝ} {C : ℝ} {p : ℕ}

/-- Averages of v along iid standard coordinates, shifted and scaled, concentrate polynomially around
    the Gaussian average, with a constant polynomial in 1 + |M| + √V. -/
lemma iid_fibre_tail (hvm : Measurable v) (hv : ∀ t, |v t| ≤ C * (1 + |t| ^ p)) (hC : 0 ≤ C)
    {s : ℕ} (hs : 0 < s) {ε : ℝ} (hε : 0 < ε) {n : ℕ} (hn : 0 < n) (M V R : ℝ) (hV : 0 ≤ V)
    (hR : 1 + |M| + √V ≤ R) :
    stdPi n {x | ε ≤ |(∑ j, v (M + √V * x j)) / n - Psi v M V.toNNReal|} ≤
      ENNReal.ofReal (((4 * (s : ℝ)) ^ (2 * s) *
        ((2 * C) ^ (2 * s) * R ^ (p * (2 * s)) * kap (p * (2 * s)))) / (ε ^ (2 * s) * (n : ℝ) ^ s)) := by
  let f : ℝ → ℝ := fun t => v (M + √V * t)
  have hsq : ((NNReal.sqrt V.toNNReal : ℝ≥0) : ℝ) = √V := by
    rw [Real.coe_sqrt, Real.coe_toNNReal _ hV]
  have hmean : ∫ t, f t ∂gaussianReal 0 1 = Psi v M V.toNNReal := by
    rw [psi_eq v M V.toNNReal hvm, hsq]
  obtain ⟨hI, hB⟩ := poly_moment_bound hvm hv hC (2 * s) M (√V) (Real.sqrt_nonneg _)
  have hfm : Measurable f := hvm.comp (measurable_const.add (measurable_const.mul measurable_id))
  have hL : MemLp f (2 * (s : ℝ≥0∞)) (gaussianReal 0 1) := by
    have h2s : (2 * (s : ℝ≥0∞)) = ((2 * s : ℕ) : ℝ≥0∞) := by push_cast; ring
    rw [h2s]
    refine (integrable_norm_rpow_iff hfm.aestronglyMeasurable (by exact_mod_cast (by omega : 2 * s ≠ 0))
      (ENNReal.natCast_ne_top _)).1 ?_
    simp only [ENNReal.toReal_natCast, Real.rpow_natCast, Real.norm_eq_abs]
    exact hI
  have h := TensorEngine.Rate.iid_average_tail_even (gaussianReal 0 1) f hs hL hε hn
  rw [hmean] at h
  refine h.trans (ENNReal.ofReal_le_ofReal ?_)
  have hbound : ∫ y, |f y| ^ (2 * s) ∂gaussianReal 0 1 ≤
      (2 * C) ^ (2 * s) * R ^ (p * (2 * s)) * kap (p * (2 * s)) := by
    refine hB.trans ?_
    have := kap_nonneg (p * (2 * s))
    have h1 : (1 + |M| + √V) ^ (p * (2 * s)) ≤ R ^ (p * (2 * s)) :=
      pow_le_pow_left₀ (by positivity) hR _
    have h2 : 0 ≤ (2 * C) ^ (2 * s) := by positivity
    gcongr
  refine div_le_div_of_nonneg_right ?_ (by positivity)
  exact mul_le_mul_of_nonneg_left hbound (by positivity)

end

end TensorEngine.WidthRegion
