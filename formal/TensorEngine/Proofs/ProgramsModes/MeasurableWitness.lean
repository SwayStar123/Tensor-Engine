/- A program in `netsor_measurable_modes` that is neither pseudo-Lipschitz nor linearly bounded: φ_0 = 1 and
   φ_k(u) = 𝟏{u_0 > 0}(1 + u_0²) (k ≥ 1) are Borel and polynomially bounded, while φ_1 jumps at 0 and grows
   quadratically (`modesWitness_hyps`). -/
import TensorEngine.Proofs.ProgramsModes.MeasurablePoly

open MeasureTheory

noncomputable section

namespace TensorEngine.ProgramsModes

/-- φ_0 = 1, φ_k(u) = 𝟏{u_0 > 0}(1 + u_0²) for k ≥ 1. -/
def phiJ (k : ℕ) (u : Fin k → ℝ) : ℝ :=
  if h : 0 < k then (if 0 < u ⟨0, h⟩ then 1 + u ⟨0, h⟩ ^ 2 else 0) else 1

lemma measurable_phiJ (k : ℕ) : Measurable (phiJ k) := by
  unfold phiJ
  by_cases h : 0 < k
  · simp only [h, ↓reduceDIte]
    exact Measurable.ite (measurableSet_lt measurable_const (measurable_pi_apply _))
      (measurable_const.add ((measurable_pi_apply _).pow_const 2)) measurable_const
  · simp only [h, ↓reduceDIte]
    exact measurable_const

lemma phiJ_one_const (t : ℝ) : phiJ 1 (fun _ => t) = if 0 < t then 1 + t ^ 2 else 0 := by
  simp [phiJ]

/-- **The witness meets the hypotheses of `netsor_measurable_modes`**, and φ_1 jumps at 0 and grows quadratically. -/
theorem modesWitness_hyps : (∀ k, Measurable (phiJ k)) ∧ (∀ k, Programs.Measurable.PolyBounded (phiJ k)) ∧
    ¬ Continuous (phiJ 1) ∧ ¬ ∃ C, ∀ u, |phiJ 1 u| ≤ C * (1 + ‖u‖) := by
  refine ⟨measurable_phiJ, fun k => ⟨1, 2, fun u => ?_⟩, fun h => ?_, fun ⟨C, hC⟩ => ?_⟩
  · unfold phiJ
    split_ifs with hk hu
    · have h0 := pow_le_pow_left₀ (abs_nonneg _)
        ((Real.norm_eq_abs _).symm.trans_le (norm_le_pi_norm u ⟨0, hk⟩)) 2
      rw [abs_of_pos (by positivity), one_mul]
      nlinarith [sq_abs (u ⟨0, hk⟩), norm_nonneg u]
    · rw [abs_zero]
      positivity
    · rw [abs_one, one_mul]
      exact one_le_pow₀ (le_add_of_nonneg_right (norm_nonneg u))
  · have hc : Continuous fun t : ℝ => if 0 < t then 1 + t ^ 2 else (0 : ℝ) := by
      simpa only [Function.comp_def, phiJ_one_const, id_eq] using h.comp (continuous_pi fun _ => continuous_id)
    obtain ⟨δ, hδ, hb⟩ := Metric.continuous_iff.1 hc 0 (1 / 2) (by norm_num)
    have h2 : dist (δ / 2) 0 < δ := by
      rw [Real.dist_eq, sub_zero, abs_of_pos (by positivity)]
      linarith
    have := hb (δ / 2) h2
    simp only [show (0 : ℝ) < δ / 2 from by positivity, lt_irrefl, ↓reduceIte, Real.dist_eq, sub_zero] at this
    rw [abs_of_pos (by positivity)] at this
    nlinarith [sq_nonneg (δ / 2)]
  · have ht : (0 : ℝ) < 2 * |C| + 2 := by positivity
    have h := hC fun _ => 2 * |C| + 2
    simp only [phiJ_one_const, ht, ↓reduceIte, pi_norm_const, Real.norm_eq_abs, abs_of_pos ht] at h
    rw [abs_of_pos (by positivity)] at h
    nlinarith [mul_le_mul_of_nonneg_right (le_abs_self C) (by positivity : (0 : ℝ) ≤ 1 + (2 * |C| + 2))]

/-- **The modes on the witness**: one matrix, forward (g⁰ = W1/√n) then transposed (g¹ = Wᵀφ_1(g⁰)/√n). -/
theorem modesWitness_modes.{u} :
    RowModel.Modes.{u} (measurableRowModel (fun _ : ℕ => (0 : Fin 1)) (fun k => decide (k = 1)) (fun _ => 1)
      measurable_phiJ 2) {f | Measurable f ∧ Programs.Measurable.PolyBounded f} :=
  netsor_measurable_modes _ _ _ measurable_phiJ modesWitness_hyps.2.1 2

end TensorEngine.ProgramsModes
