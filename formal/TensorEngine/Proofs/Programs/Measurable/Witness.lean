/- A program covered by P76 Theorem A and not pseudo-Lipschitz (gap G5a).

   φ_0 = 1 and φ_k(u) = 𝟏{u_0 > 0} (k ≥ 1), test ψ(u) = 𝟏{u_1 > 0}: Borel and polynomially bounded, φ_1 is not
   pseudo-Lipschitz and ψ is not continuous (`witness_hyps`). With one matrix used forward then transposed
   (g⁰ = W1/√n, g¹ = Wᵀ𝟏{g⁰ > 0}/√n), Theorem A gives the n⁻² rate (`witness_rate`). -/
import TensorEngine.Proofs.Programs.Measurable.Master
import TensorEngine.Proofs.Limits.PseudoLipschitz

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.Measurable

/-- φ_0 = 1, φ_k(u) = 𝟏{u_0 > 0} for k ≥ 1. -/
def phiW (k : ℕ) (u : Fin k → ℝ) : ℝ := if h : 0 < k then (if 0 < u ⟨0, h⟩ then 1 else 0) else 1

/-- ψ(u) = 𝟏{u_1 > 0}. -/
def psiW (u : Fin 2 → ℝ) : ℝ := if 0 < u 1 then 1 else 0

lemma not_continuous_step : ¬ Continuous fun t : ℝ => if 0 < t then (1 : ℝ) else 0 := fun h => by
  obtain ⟨δ, hδ, hb⟩ := Metric.continuous_iff.1 h 0 (1 / 2) (by norm_num)
  have h2 : dist (δ / 2) 0 < δ := by
    rw [Real.dist_eq, sub_zero, abs_of_pos (by positivity)]
    linarith
  have := hb (δ / 2) h2
  simp only [show (0 : ℝ) < δ / 2 from by positivity, lt_irrefl, ↓reduceIte, Real.dist_eq] at this
  norm_num at this

lemma measurable_phiW (k : ℕ) : Measurable (phiW k) := by
  unfold phiW
  by_cases h : 0 < k
  · simp only [h, ↓reduceDIte]
    exact Measurable.ite (measurableSet_lt measurable_const (measurable_pi_apply _)) measurable_const
      measurable_const
  · simp only [h, ↓reduceDIte]
    exact measurable_const

lemma abs_ite_le (P : Prop) [Decidable P] : |(if P then (1 : ℝ) else 0)| ≤ 1 * (1 + 0) ^ 0 := by
  split_ifs <;> simp

/-- **The witness meets Theorem A's hypotheses and lies outside the pseudo-Lipschitz class.** -/
theorem witness_hyps : (∀ k, Measurable (phiW k)) ∧ (∀ k, PolyBounded (phiW k)) ∧ Measurable psiW ∧
    PolyBounded psiW ∧ (¬ ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (phiW 1) L p) ∧ ¬ Continuous psiW := by
  refine ⟨measurable_phiW, fun k => ⟨1, 0, fun u => ?_⟩,
    Measurable.ite (measurableSet_lt measurable_const (measurable_pi_apply _)) measurable_const measurable_const,
    ⟨1, 0, fun u => by simp only [psiW, pow_zero, mul_one]; split_ifs <;> simp⟩, fun ⟨L, p, h⟩ => ?_, fun h => ?_⟩
  · simp only [phiW, pow_zero, mul_one]
    split_ifs <;> simp
  · exact not_continuous_step (h.continuous.comp (continuous_pi fun _ => continuous_id))
  · exact not_continuous_step (h.comp (continuous_pi fun _ => continuous_id))

/-- **Theorem A on the witness**: one matrix, used forward (g⁰) then transposed (g¹). -/
theorem witness_rate {ε : ℝ} (hε : 0 < ε) :
    Rate.InvSqRate fun n => matsLaw 1 n {Ws | ε ≤ |(∑ i, psiW (gvarsT (fun _ : ℕ => (0 : Fin 1)) (fun k => decide (k = 1))
      (fun _ => 1) phiW n 2 Ws i)) / n - ∫ u, psiW u ∂(limLaw (fun _ : ℕ => (0 : Fin 1)) (fun k => decide (k = 1)) (fun _ => 1)
        phiW 2)|} :=
  netsor_measurable_master_rate witness_hyps.1 witness_hyps.2.1 witness_hyps.2.2.1 witness_hyps.2.2.2.1 hε

end TensorEngine.Programs.Measurable
