import TensorEngine.Proofs.Programs.Rate.IID

open MeasureTheory

noncomputable section

namespace TensorEngine.Rate

lemma integrable_pow_of_memLp_four {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
    {f : Ω → ℝ} (hf : MemLp f 4 P) {j : ℕ} (hj : j ≤ 4) : Integrable (fun ω => f ω ^ j) P := by
  rcases Nat.eq_zero_or_pos j with rfl | hj0
  · simp
  have h : MemLp f (j : ENNReal) P := hf.mono_exponent (by exact_mod_cast hj)
  have hn := h.integrable_norm_pow'
  exact (integrable_norm_iff (hf.aestronglyMeasurable.pow j)).1 (by simpa [norm_pow] using hn)

/-- The fourth-moment bound with the m-independent constant pulled out: an O(m⁻²) tail. -/
theorem lln_pi_fourth_le {X : Type*} [MeasurableSpace X] (ν : Measure X) [IsProbabilityMeasure ν]
    {ψ : X → ℝ} (hψ : MemLp ψ 4 ν) {ε : ℝ} (hε : 0 < ε) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ m : ℕ, 0 < m →
      (Measure.pi fun _ : Fin m => ν) {y | ε ≤ |(∑ i, ψ (y i)) / m - ∫ x, ψ x ∂ν|}
        ≤ ENNReal.ofReal (C / (m : ℝ) ^ 2) := by
  refine ⟨(4 * ((2 : ℕ) : ℝ)) ^ (2 * 2) * (∫ y, |ψ y| ^ (2 * 2) ∂ν) / ε ^ (2 * 2), ?_, fun m hm => ?_⟩
  · have : 0 ≤ ∫ y, |ψ y| ^ (2 * 2) ∂ν := integral_nonneg fun y => by positivity
    positivity
  · rw [div_div]
    exact iid_average_tail_even ν ψ (s := 2) (by decide) (by convert hψ using 1 <;> norm_num) hε hm

end TensorEngine.Rate
