/- A two-point stochastic witness for the correlated balanced initialization, not the iid Gaussian law. -/
import TensorEngine.Proofs.LongTraining.ContractUniform

open MeasureTheory Filter
open scoped Topology

noncomputable section

namespace TensorEngine.LongTraining

open Programs.GenX

/-- A concrete bounded random input: equal probability on `-1` and `1`. -/
def balancedNoise : Measure ℝ :=
  (1 / 2 : ENNReal) • Measure.dirac (-1) + (1 / 2 : ENNReal) • Measure.dirac 1

instance balancedNoise_probability : IsProbabilityMeasure balancedNoise where
  measure_univ := by
    simp only [balancedNoise, Measure.add_apply, Measure.smul_apply, measure_univ, smul_eq_mul, mul_one]
    exact ENNReal.add_halves 1

theorem balancedNoise_atoms : balancedNoise {-1} = 1 / 2 ∧ balancedNoise {1} = 1 / 2 := by
  norm_num [balancedNoise, Measure.dirac_apply]

/-- The two initialization atoms produce distinct actual network outputs at every positive width. -/
theorem balancedNoise_distinct_outputs {n : ℕ} (hn : 0 < n) (η : ℝ) (T : ℕ) :
    balancedSquaredOutput n T η (perturbedInit n (-1)) 0 <
      balancedSquaredOutput n T η (perturbedInit n 1) 0 := by
  rw [balancedSquaredOutput_eq hn, balancedSquaredOutput_eq hn]
  simp only [balancedOrbit]
  have hs : 0 < Real.sqrt (n : ℝ) := Real.sqrt_pos.mpr (by exact_mod_cast hn)
  apply (show Odd 3 by decide).strictMono_pow
  unfold perturbedInit
  rw [neg_div]
  have : (0 : ℝ) < 1 / (100 * Real.sqrt n) := by positivity
  linarith

private lemma balancedNoise_event_zero {E : Set ℝ} (hneg : (-1 : ℝ) ∉ E) (hpos : (1 : ℝ) ∉ E) :
    balancedNoise E = 0 := by
  simp [balancedNoise, Measure.dirac_apply, hneg, hpos]

/-- The all-time bad event is empty on both nonzero-probability atoms at an explicit finite width. -/
theorem balanced_uniform_probability_zero {n : ℕ} (hn : 0 < n) {η ε : ℝ}
    (hη : 0 ≤ η) (hη5 : η ≤ 1 / 5) (hε : 3 / (100 * Real.sqrt n) < ε) (T : ℕ) :
    balancedNoise {ξ | ∃ t : ℕ,
      ε ≤ |balancedSquaredOutput n T η (perturbedInit n ξ) t -
        balancedOrbit (fun f => f - 1) η (19 / 20) t ^ 3|} = 0 := by
  apply balancedNoise_event_zero
  · rintro ⟨t, ht⟩
    exact (not_le_of_gt ((balanced_uniform_rate hn hη hη5 (by norm_num : |(-1 : ℝ)| ≤ 1) T t).trans_lt hε)) ht
  · rintro ⟨t, ht⟩
    exact (not_le_of_gt ((balanced_uniform_rate hn hη hη5 (by norm_num : |(1 : ℝ)| ≤ 1) T t).trans_lt hε)) ht

/-- On any growing width ray, the structured stochastic training converges uniformly over all time. -/
theorem balanced_uniform_probability_limit (N T : ℕ → ℕ) (hN : Tendsto N atTop atTop)
    (η : ℕ → ℝ) (hη : ∀ k, 0 ≤ η k) (hη5 : ∀ k, η k ≤ 1 / 5)
    {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun k => balancedNoise {ξ | ∃ t : ℕ,
      ε ≤ |balancedSquaredOutput (N k) (T k) (η k) (perturbedInit (N k) ξ) t -
        balancedOrbit (fun f => f - 1) (η k) (19 / 20) t ^ 3|}) atTop (𝓝 0) := by
  obtain ⟨M, hM⟩ := balanced_uniform_width_limit ε hε
  apply tendsto_const_nhds.congr'
  filter_upwards [hN.eventually (eventually_ge_atTop M)] with k hk
  symm
  apply balancedNoise_event_zero
  · rintro ⟨t, ht⟩
    exact (not_le_of_gt (hM (N k) hk (η k) (hη k) (hη5 k) (-1) (by norm_num) (T k) t)) ht
  · rintro ⟨t, ht⟩
    exact (not_le_of_gt (hM (N k) hk (η k) (hη k) (hη5 k) 1 (by norm_num) (T k) t)) ht

#print axioms balancedNoise_atoms
#print axioms balancedNoise_distinct_outputs
#print axioms balanced_uniform_probability_zero
#print axioms balanced_uniform_probability_limit

end TensorEngine.LongTraining
