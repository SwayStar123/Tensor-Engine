/- P99 Thm 1: F₀(z) = e^(-z) + (z / R)(1 - e^(-z)) has F₀'(z) = e^(-z) (e^z + z - 1 - R) / R, so it decreases before the unique
   root z₀ > 0 of e^z + z - 1 = R and increases after; F₀''(z₀) = (1 + e^(-z₀)) / R. -/
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Topology.Algebra.Order.Group
import Mathlib.Topology.Order.IntermediateValue

namespace TensorEngine.PostFilter

open Real

/-- F₀. -/
noncomputable def ouF (R z : ℝ) : ℝ := exp (-z) + z / R * (1 - exp (-z))

/-- F₀'. -/
noncomputable def ouF' (R z : ℝ) : ℝ := (1 - (R + 1 - z) * exp (-z)) / R

lemma hasDerivAt_ouF {R : ℝ} (hR : 0 < R) (z : ℝ) : HasDerivAt (ouF R) (ouF' R z) z := by
  have he : HasDerivAt (fun z => exp (-z)) (-exp (-z)) z := by
    simpa using (hasDerivAt_neg z).exp
  have h := he.add (((hasDerivAt_id z).div_const R).mul ((hasDerivAt_const z (1 : ℝ)).sub he))
  refine h.congr_deriv ?_
  simp only [Pi.sub_apply, id]
  unfold ouF'
  field_simp
  ring

lemma hasDerivAt_ouF' {R : ℝ} (z : ℝ) :
    HasDerivAt (ouF' R) ((R + 2 - z) * exp (-z) / R) z := by
  have he : HasDerivAt (fun z => exp (-z)) (-exp (-z)) z := by
    simpa using (hasDerivAt_neg z).exp
  have hl : HasDerivAt (fun z : ℝ => R + 1 - z) (-1) z := (hasDerivAt_id z).const_sub (R + 1)
  have h := (((hasDerivAt_const z (1 : ℝ)).sub (hl.mul he))).div_const R
  refine h.congr_deriv ?_
  ring

/-- R F₀'(z) e^z = e^z + z - 1 - R. -/
lemma ouF'_eq {R : ℝ} (hR : 0 < R) (z : ℝ) : ouF' R z = exp (-z) * (exp z + z - 1 - R) / R := by
  unfold ouF'
  have : exp (-z) * exp z = 1 := by rw [← exp_add]; simp
  field_simp
  nlinarith [this]

lemma ou_root_strictMono (R : ℝ) : StrictMono fun z : ℝ => exp z + z - 1 - R := by
  intro x y hxy
  have := exp_lt_exp.2 hxy
  simp only
  linarith

lemma ou_root_exists {R : ℝ} (hR : 0 < R) : ∃ z : ℝ, 0 < z ∧ exp z + z - 1 = R := by
  have hc : ContinuousOn (fun z : ℝ => exp z + z - 1 - R) (Set.Icc 0 R) := by fun_prop
  have h0 : (fun z : ℝ => exp z + z - 1 - R) 0 ≤ 0 := by simp; linarith
  have h1 : 0 ≤ (fun z : ℝ => exp z + z - 1 - R) R := by
    simp only
    linarith [add_one_le_exp R]
  obtain ⟨z, hz, hz0⟩ := intermediate_value_Icc hR.le hc ⟨h0, h1⟩
  refine ⟨z, ?_, by beta_reduce at hz0; linarith⟩
  rcases hz.1.eq_or_lt with h | h
  · subst h
    simp at hz0
    linarith
  · exact h

lemma ou_root_unique {R : ℝ} {z₁ z₂ : ℝ} (h₁ : exp z₁ + z₁ - 1 = R) (h₂ : exp z₂ + z₂ - 1 = R) : z₁ = z₂ :=
  (ou_root_strictMono R).injective (by beta_reduce; linarith)

lemma ou_min {R z₀ : ℝ} (hR : 0 < R) (h₀ : exp z₀ + z₀ - 1 = R) {z : ℝ} (hz : z ≠ z₀) :
    ouF R z₀ < ouF R z := by
  have hcont : Continuous (ouF R) := continuous_iff_continuousAt.2 fun z => (hasDerivAt_ouF hR z).continuousAt
  have hmono := ou_root_strictMono R
  rcases lt_or_gt_of_ne hz with h | h
  · have : StrictAntiOn (ouF R) (Set.Iic z₀) := by
      refine strictAntiOn_of_deriv_neg (convex_Iic z₀) hcont.continuousOn fun x hx => ?_
      rw [interior_Iic] at hx
      rw [(hasDerivAt_ouF hR x).deriv, ouF'_eq hR]
      have : exp x + x - 1 - R < 0 := by
        have := hmono (show x < z₀ from hx)
        simp only at this
        linarith
      have : exp (-x) * (exp x + x - 1 - R) < 0 := mul_neg_of_pos_of_neg (exp_pos _) this
      exact div_neg_of_neg_of_pos this hR
    exact this (Set.mem_Iic.2 h.le) (Set.mem_Iic.2 le_rfl) h
  · have : StrictMonoOn (ouF R) (Set.Ici z₀) := by
      refine strictMonoOn_of_deriv_pos (convex_Ici z₀) hcont.continuousOn fun x hx => ?_
      rw [interior_Ici] at hx
      rw [(hasDerivAt_ouF hR x).deriv, ouF'_eq hR]
      have : 0 < exp x + x - 1 - R := by
        have := hmono (show z₀ < x from hx)
        simp only at this
        linarith
      exact div_pos (mul_pos (exp_pos _) this) hR
    exact this (Set.mem_Ici.2 le_rfl) (Set.mem_Ici.2 h.le) h

lemma ou_second {R z₀ : ℝ} (h₀ : exp z₀ + z₀ - 1 = R) :
    (R + 2 - z₀) * exp (-z₀) / R = (1 + exp (-z₀)) / R := by
  have : exp z₀ * exp (-z₀) = 1 := by rw [← exp_add]; simp
  have e : R + 2 - z₀ = exp z₀ + 1 := by linarith
  rw [e]
  congr 1
  nlinarith [this]

end TensorEngine.PostFilter
