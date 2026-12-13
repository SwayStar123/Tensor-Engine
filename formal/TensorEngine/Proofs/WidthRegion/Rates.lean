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
      simpa using tendsto_inv_iff.2 h1
    have h3 := ENNReal.Tendsto.const_mul h2 (Or.inr hC)
    simpa [div_eq_mul_inv] using h3
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hlim (fun _ => bot_le) hb


/-- Under the width-region condition, every fixed power of 1 + γ is eventually at most ν. -/
lemma region_subpoly {a b : ℕ → ℕ} (hν : Tendsto (fun j => min (a j) (b j)) atTop atTop)
    (hr : Tendsto (fun j => regionRatio (a j) (b j)) atTop (𝓝 0)) (m : ℕ) :
    ∀ᶠ j in atTop, (1 + √((a j : ℝ) / b j)) ^ m ≤ ((min (a j) (b j) : ℕ) : ℝ) := by
  have h1 := hν.eventually_ge_atTop 2
  have h2 := (tendsto_order.1 hr).2 (1 / ((m : ℝ) + 1)) (by positivity)
  filter_upwards [h1, h2] with j hj1 hj2
  have hν2 : (2 : ℝ) ≤ ((min (a j) (b j) : ℕ) : ℝ) := by exact_mod_cast hj1
  have hlogν : 0 < Real.log ((min (a j) (b j) : ℕ) : ℝ) := Real.log_pos (by linarith)
  set γ := √((a j : ℝ) / b j) with hγ
  have hγ0 : 0 ≤ γ := Real.sqrt_nonneg _
  have hpos : 0 < 1 + γ := by linarith
  unfold regionRatio at hj2
  rw [div_lt_iff₀ hlogν] at hj2
  have hlog : (m : ℝ) * Real.log (1 + γ) ≤ Real.log ((min (a j) (b j) : ℕ) : ℝ) := by
    have hl0 : 0 ≤ Real.log (1 + γ) := Real.log_nonneg (by linarith)
    have : ((m : ℝ) + 1) * Real.log (1 + γ) < Real.log ((min (a j) (b j) : ℕ) : ℝ) := by
      have h3 : Real.log (1 + γ) < 1 / ((m : ℝ) + 1) * Real.log ((min (a j) (b j) : ℕ) : ℝ) := hj2
      calc ((m : ℝ) + 1) * Real.log (1 + γ) < ((m : ℝ) + 1) * (1 / ((m : ℝ) + 1) *
            Real.log ((min (a j) (b j) : ℕ) : ℝ)) := mul_lt_mul_of_pos_left h3 (by positivity)
        _ = _ := by field_simp
    nlinarith
  calc (1 + γ) ^ m = Real.exp ((m : ℝ) * Real.log (1 + γ)) := by
        rw [Real.exp_nat_mul, Real.exp_log hpos]
    _ ≤ Real.exp (Real.log ((min (a j) (b j) : ℕ) : ℝ)) := Real.exp_le_exp.2 hlog
    _ = _ := Real.exp_log (by linarith)

end TensorEngine.WidthRegion
