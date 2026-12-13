import TensorEngine.Proofs.WidthRegion.ClassBRate
import TensorEngine.Proofs.WidthRegion.Necessity

open MeasureTheory ProbabilityTheory Finset Filter Topology
open scoped ENNReal NNReal
open TensorEngine.Programs (stdPi stdG)

noncomputable section

namespace TensorEngine.WidthRegion

/-- Fast tracking: the miss probability is O(ν^(-s)) for every s. -/
def FastRate (ν : ℕ → ℕ) (m : ℕ → ℝ≥0∞) : Prop :=
  ∀ s : ℕ, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ j, m j ≤ C / (ν j : ℝ≥0∞) ^ s

lemma fastRate_of_eventually {ν : ℕ → ℕ} {m : ℕ → ℝ≥0∞} (hν : ∀ j, 0 < ν j) (hm : ∀ j, m j ≤ 1)
    (h : ∀ s : ℕ, ∃ (K : ℝ) (J : ℕ), 0 ≤ K ∧ ∀ j, J ≤ j → m j ≤ ENNReal.ofReal (K / (ν j : ℝ) ^ s)) :
    FastRate ν m := by
  intro s
  obtain ⟨K, J, hK, hJ⟩ := h s
  refine ⟨ENNReal.ofReal (K + ∑ j ∈ Finset.range J, (ν j : ℝ) ^ s), ENNReal.ofReal_ne_top, fun j => ?_⟩
  have hνj : (0 : ℝ) < (ν j : ℝ) ^ s := pow_pos (Nat.cast_pos.2 (hν j)) s
  have hνE : ((ν j : ℝ≥0∞)) ^ s = ENNReal.ofReal ((ν j : ℝ) ^ s) := by
    rw [ENNReal.ofReal_pow (Nat.cast_nonneg _), ENNReal.ofReal_natCast]
  have hS : 0 ≤ ∑ j ∈ Finset.range J, (ν j : ℝ) ^ s := Finset.sum_nonneg fun i _ => by positivity
  rw [hνE, ← ENNReal.ofReal_div_of_pos hνj]
  by_cases hj : J ≤ j
  · refine (hJ j hj).trans (ENNReal.ofReal_le_ofReal ?_)
    exact div_le_div_of_nonneg_right (by linarith) hνj.le
  · push_neg at hj
    refine (hm j).trans ?_
    rw [← ENNReal.ofReal_one]
    refine ENNReal.ofReal_le_ofReal ?_
    rw [le_div_iff₀ hνj, one_mul]
    have : (ν j : ℝ) ^ s ≤ ∑ i ∈ Finset.range J, (ν i : ℝ) ^ s :=
      Finset.single_le_sum (f := fun i => (ν i : ℝ) ^ s) (fun i _ => by positivity)
        (Finset.mem_range.2 hj)
    linarith

lemma tendsto_of_fastRate {ν : ℕ → ℕ} {m : ℕ → ℝ≥0∞} (hν : Tendsto ν atTop atTop) (h : FastRate ν m) :
    Tendsto m atTop (𝓝 0) := by
  obtain ⟨C, hC, hb⟩ := h 1
  have hlim : Tendsto (fun j => C / (ν j : ℝ≥0∞) ^ 1) atTop (𝓝 0) := by
    simp only [pow_one]
    have h1 : Tendsto (fun j => (ν j : ℝ≥0∞)) atTop (𝓝 ⊤) :=
      (ENNReal.tendsto_nat_nhds_top).comp hν
    have h2 : Tendsto (fun j => ((ν j : ℝ≥0∞))⁻¹) atTop (𝓝 0) := by
      simpa using (ENNReal.continuous_inv.tendsto ⊤).comp h1
    have h3 := ENNReal.Tendsto.const_mul h2 (Or.inr hC)
    simpa [div_eq_mul_inv] using h3
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hlim (fun _ => bot_le) hb

end TensorEngine.WidthRegion
