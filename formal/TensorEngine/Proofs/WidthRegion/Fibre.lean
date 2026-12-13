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

/-- The last coordinate of the centred vector z - mean z. -/
def lastCentred (n : ℕ) (z : Fin (n + 1) → ℝ) : ℝ := z (Fin.last n) - (∑ k, z k) / ((n + 1 : ℕ) : ℝ)

lemma measurable_lastCentred (n : ℕ) : Measurable (lastCentred n) := by
  unfold lastCentred
  fun_prop

lemma lastCentred_law (n : ℕ) :
    (stdPi (n + 1)).map (lastCentred n) = gaussianReal 0 ((n : ℝ) / (n + 1)).toNNReal := by
  have h := TensorEngine.Programs.Stab.map_sum_gaussian (ι := Fin (n + 1))
    (fun p => if p = Fin.last n then 1 - 1 / ((n : ℝ) + 1) else -(1 / ((n : ℝ) + 1)))
  have hf : (fun z : Fin (n + 1) → ℝ => ∑ k, z k *
      (if k = Fin.last n then 1 - 1 / ((n : ℝ) + 1) else -(1 / ((n : ℝ) + 1)))) = lastCentred n := by
    funext z
    unfold lastCentred
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.castSucc_ne_last, if_false, if_true]
    have : ∑ i : Fin n, z i.castSucc * (-(1 / ((n : ℝ) + 1))) =
        -((∑ i : Fin n, z i.castSucc) / ((n : ℝ) + 1)) := by
      rw [Finset.sum_div, ← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [this, Fin.sum_univ_castSucc]
    push_cast
    ring
  have hs : ∑ k : Fin (n + 1),
      (if k = Fin.last n then 1 - 1 / ((n : ℝ) + 1) else -(1 / ((n : ℝ) + 1))) ^ 2 =
        (n : ℝ) / (n + 1) := by
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.castSucc_ne_last, if_false, if_true, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul]
    field_simp
    ring
  rw [hf, hs] at h
  exact h

end TensorEngine.WidthRegion
