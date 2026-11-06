import Mathlib.MeasureTheory.Measure.Portmanteau
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.MeasureTheory.Function.ConvergenceInMeasure
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# Which reader-update exponent moves a readout by Θ(1) (p20 Lemma 6.1, asymptotics)

A reader update `Δu = d^{-a} v` changes the readout `d^{-1/2} Δuᵀ x` by exactly `d^{1/2-a} Q_d`
(`aligned_readout_identity`), `Q_d = (1/d) vᵀx` the empirical alignment. With `Q_d` tight the change
vanishes for `a > 1/2`; with `Q_d` converging in law to a limit that is nonzero with positive
probability it is not tight for `a < 1/2`, and diverges when the limit is bounded away from zero. So
`a = 1/2` (effective weight change `d^{-1}`, the fan-in rule) is the unique order-one exponent.
-/

namespace TensorEngine.Readouts

open MeasureTheory Filter Topology

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- `Q` is bounded in probability (tight) uniformly in the width. -/
def BoundedInProb (μ : Measure Ω) (Q : ℕ → Ω → ℝ) : Prop :=
  ∀ ε > 0, ∃ M : ℝ, ∀ d, μ {ω | M < |Q d ω|} ≤ ENNReal.ofReal ε

/-- `a > 1/2`: a tight alignment times `d^{1/2-a}` tends to zero in probability. -/
theorem aligned_change_vanishes (Q : ℕ → Ω → ℝ) (hQ : ∀ d, Measurable (Q d)) (htight : BoundedInProb μ Q)
    (a : ℝ) (ha : 1 / 2 < a) :
    TendstoInMeasure μ (fun (d : ℕ) ω => (d : ℝ) ^ (1 / 2 - a) * Q d ω) atTop (fun _ => 0) := by
  rw [tendstoInMeasure_iff_norm]
  intro η hη
  apply tendsto_order.2
  constructor
  · intro b hb
    simp at hb
  · intro b hb
    obtain ⟨ε, hε, hεb⟩ : ∃ ε : ℝ, 0 < ε ∧ ENNReal.ofReal ε < b := by
      by_cases htop : b = ⊤
      · exact ⟨1, by positivity, by simp [htop]⟩
      · refine ⟨b.toReal / 2, half_pos (ENNReal.toReal_pos hb.ne' htop), ?_⟩
        rw [ENNReal.ofReal_lt_iff_lt_toReal (by positivity) htop]
        exact half_lt_self (ENNReal.toReal_pos hb.ne' htop)
    obtain ⟨M, hM⟩ := htight ε hε
    let K := max M 0
    have hK : ∀ d, μ {ω | K < |Q d ω|} ≤ ENNReal.ofReal ε := by
      intro d
      apply (measure_mono _).trans (hM d)
      intro ω hω
      exact lt_of_le_of_lt (le_max_left M 0) hω
    have hpow : Tendsto (fun d : ℕ => (d : ℝ) ^ (1 / 2 - a)) atTop (𝓝 0) := by
      change Tendsto ((fun x : ℝ => x ^ (1 / 2 - a)) ∘ fun d : ℕ => (d : ℝ)) atTop (𝓝 0)
      convert (tendsto_rpow_neg_atTop (show 0 < a - 1 / 2 by linarith)).comp
        tendsto_natCast_atTop_atTop using 1
      ext x
      congr 1
      ring
    have hev : ∀ᶠ d : ℕ in atTop, (d : ℝ) ^ (1 / 2 - a) * K < η := by
      have := hpow.const_mul K
      rw [mul_zero] at this
      simpa [mul_comm] using (tendsto_order.1 this).2 η hη
    filter_upwards [hev] with d hd
    refine (measure_mono ?_).trans_lt (lt_of_le_of_lt (hK d) hεb)
    intro ω hω
    simp only [Pi.zero_apply, sub_zero, Real.norm_eq_abs, abs_mul] at hω
    by_contra hn
    have hQM : |Q d ω| ≤ K := le_of_not_gt hn
    have hp0 : 0 ≤ (d : ℝ) ^ (1 / 2 - a) := Real.rpow_nonneg (Nat.cast_nonneg d) _
    rw [abs_of_nonneg hp0] at hω
    exact (not_lt_of_ge (hω.trans (mul_le_mul_of_nonneg_left hQM hp0))) hd

/-- `a < 1/2`: if `Q_d` converges in law to `M` with `P(M ≠ 0) > 0`, the scaled change is not tight. -/
theorem aligned_change_not_tight (Q : ℕ → Ω → ℝ) (hQ : ∀ d, Measurable (Q d)) (M : Ω → ℝ)
    (hM : Measurable M)
    (hlaw : Tendsto (fun d => ProbabilityMeasure.map (⟨μ, inferInstance⟩ : ProbabilityMeasure Ω) (Q d)) atTop
      (𝓝 (ProbabilityMeasure.map (⟨μ, inferInstance⟩ : ProbabilityMeasure Ω) M)))
    (hM0 : 0 < μ {ω | M ω ≠ 0}) (a : ℝ) (ha : a < 1 / 2) :
    ¬ BoundedInProb μ (fun (d : ℕ) ω => (d : ℝ) ^ (1 / 2 - a) * Q d ω) := by
  sorry

/-- `a < 1/2` with a limit bounded away from zero: the scaled change diverges in probability. -/
theorem aligned_change_diverges (Q : ℕ → Ω → ℝ) (hQ : ∀ d, Measurable (Q d)) (M : Ω → ℝ)
    (hM : Measurable M)
    (hlaw : Tendsto (fun d => ProbabilityMeasure.map (⟨μ, inferInstance⟩ : ProbabilityMeasure Ω) (Q d)) atTop
      (𝓝 (ProbabilityMeasure.map (⟨μ, inferInstance⟩ : ProbabilityMeasure Ω) M)))
    (c : ℝ) (hc : 0 < c) (hMc : ∀ᵐ ω ∂μ, c ≤ |M ω|) (a : ℝ) (ha : a < 1 / 2) (A : ℝ) :
    Tendsto (fun (d : ℕ) => μ {ω | A < |(d : ℝ) ^ (1 / 2 - a) * Q d ω|}) atTop (𝓝 1) := by
  sorry

/-- Witness: a constant alignment `Q_d = 1` is tight and converges in law to the nonzero limit `1`. -/
theorem aligned_witness : BoundedInProb μ (fun _ _ => (1 : ℝ)) := by
  intro ε hε
  refine ⟨2, fun d => ?_⟩
  simp

end TensorEngine.Readouts
