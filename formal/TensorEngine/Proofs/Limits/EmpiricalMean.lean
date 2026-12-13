/- Mean, variance and Chebyshev bounds for averages under a finite product law. -/
import Mathlib.Probability.Moments.Variance

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Limits

variable {X : Type*} [MeasurableSpace X]

/-- The row tests may depend on the coordinate. -/
lemma pi_avg_coords (ν : Measure X) [IsProbabilityMeasure ν] {m : ℕ} (h : Fin m → X → ℝ)
    (hh : ∀ i, MemLp (h i) 2 ν) :
    MemLp (fun y : Fin m → X => (∑ i, h i (y i)) / m) 2 (Measure.pi fun _ : Fin m => ν) ∧
    (Measure.pi fun _ : Fin m => ν)[fun y : Fin m → X => (∑ i, h i (y i)) / m] = (∑ i, ∫ x, h i x ∂ν) / m ∧
    Var[fun y : Fin m → X => (∑ i, h i (y i)) / m; Measure.pi fun _ : Fin m => ν] =
      (∑ i, Var[h i; ν]) / m ^ 2 := by
  set P := Measure.pi fun _ : Fin m => ν
  set g : Fin m → X → ℝ := fun i x => (m : ℝ)⁻¹ * h i x
  set Y : (Fin m → X) → ℝ := ∑ i, fun y => g i (y i) with hYdef
  have hY : (fun y : Fin m → X => (∑ i, h i (y i)) / m) = Y := by
    funext y
    simp [Y, g, Finset.sum_apply, Finset.mul_sum, div_eq_inv_mul]
  rw [hY]
  have hmem : ∀ i, MemLp (g i) 2 ν := fun i => (hh i).const_mul _
  have hcomp : ∀ i, MemLp (fun y : Fin m → X => g i (y i)) 2 P :=
    fun i => (hmem i).comp_measurePreserving (measurePreserving_eval _ i)
  refine ⟨?_, ?_, ?_⟩
  · rw [hYdef]
    exact memLp_finsetSum' _ fun i _ => hcomp i
  · have hint : ∀ i, ∫ y, g i (y i) ∂P = (m : ℝ)⁻¹ * ∫ x, h i x ∂ν := by
      intro i
      have h := integral_map (μ := P) (φ := fun y : Fin m → X => y i) (f := g i)
        (measurable_pi_apply i).aemeasurable
        (by rw [(measurePreserving_eval _ i).map_eq]; exact (hmem i).aestronglyMeasurable)
      rw [(measurePreserving_eval _ i).map_eq] at h
      rw [← h, integral_const_mul]
    have hYa : ∀ y, Y y = ∑ i, g i (y i) := fun y => by simp [Y]
    show ∫ y, Y y ∂P = _
    simp_rw [hYa]
    rw [integral_finsetSum _ fun i _ => (hcomp i).integrable one_le_two]
    simp only [hint, ← Finset.mul_sum, div_eq_inv_mul]
  · rw [hYdef, variance_sum_pi hmem]
    simp only [g, variance_const_mul, ← Finset.mul_sum, div_eq_inv_mul, inv_pow]

/-- (1/m) Σ_i ψ(y_i) under the product of m copies of ν: square integrable, mean E_ν ψ, variance Var_ν ψ / m. -/
lemma pi_avg (ν : Measure X) [IsProbabilityMeasure ν] {ψ : X → ℝ}
    (hψ : MemLp ψ 2 ν) {m : ℕ} (hm : 0 < m) :
    MemLp (fun y : Fin m → X => (∑ i, ψ (y i)) / m) 2 (Measure.pi fun _ : Fin m => ν) ∧
    (Measure.pi fun _ : Fin m => ν)[fun y : Fin m → X => (∑ i, ψ (y i)) / m] = ∫ x, ψ x ∂ν ∧
    Var[fun y : Fin m → X => (∑ i, ψ (y i)) / m; Measure.pi fun _ : Fin m => ν] = Var[ψ; ν] / m := by
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  obtain ⟨hl, he, hv⟩ := pi_avg_coords ν (m := m) (fun _ => ψ) (fun _ => hψ)
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at he hv
  refine ⟨hl, he.trans ?_, hv.trans ?_⟩ <;> field_simp

/-- Weak law of large numbers with Chebyshev's rate, for iid samples in any measurable space. -/
lemma lln_pi (ν : Measure X) [IsProbabilityMeasure ν] {ψ : X → ℝ}
    (hψ : MemLp ψ 2 ν) {m : ℕ} (hm : 0 < m) {ε : ℝ} (hε : 0 < ε) :
    (Measure.pi fun _ : Fin m => ν) {y | ε ≤ |(∑ i, ψ (y i)) / m - ∫ x, ψ x ∂ν|}
      ≤ ENNReal.ofReal (Var[ψ; ν] / (m * ε ^ 2)) := by
  obtain ⟨hL2, hmean, hvar⟩ := pi_avg ν hψ hm
  have hcheb := meas_ge_le_variance_div_sq hL2 hε
  rw [hmean, hvar] at hcheb
  refine hcheb.trans_eq ?_
  rw [div_div]

/-- Chebyshev for independent, not identically distributed coordinates: under the product of m copies of ν,
    P(|(1/m) Σ_i h_i(y_i) − (1/m) Σ_i E h_i| ≥ ε) ≤ Σ_i E h_i² / (m² ε²). -/
lemma cheb_pi (ν : Measure X) [IsProbabilityMeasure ν] {m : ℕ} (h : Fin m → X → ℝ)
    (hh : ∀ i, MemLp (h i) 2 ν) {ε : ℝ} (hε : 0 < ε) :
    (Measure.pi fun _ : Fin m => ν) {y | ε ≤ |(∑ i, h i (y i)) / m - (∑ i, ∫ x, h i x ∂ν) / m|}
      ≤ ENNReal.ofReal ((∑ i, ∫ x, h i x ^ 2 ∂ν) / (m ^ 2 * ε ^ 2)) := by
  obtain ⟨hl, he, hv⟩ := pi_avg_coords ν h hh
  have hc := meas_ge_le_variance_div_sq hl hε
  rw [he, hv, div_div] at hc
  refine hc.trans (ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right ?_ (by positivity)))
  exact Finset.sum_le_sum fun i _ => variance_le_expectation_sq (hh i).aestronglyMeasurable

end TensorEngine.Limits
