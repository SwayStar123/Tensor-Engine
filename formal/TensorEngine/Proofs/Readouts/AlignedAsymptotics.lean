import Mathlib.MeasureTheory.Measure.ProbabilityMeasure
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
    TendstoInMeasure μ (fun d ω => (d : ℝ) ^ (1 / 2 - a) * Q d ω) atTop (fun _ => 0) := by
  sorry

/-- `a < 1/2`: if `Q_d` converges in law to `M` with `P(M ≠ 0) > 0`, the scaled change is not tight. -/
theorem aligned_change_not_tight (Q : ℕ → Ω → ℝ) (hQ : ∀ d, Measurable (Q d)) (M : Ω → ℝ)
    (hM : Measurable M)
    (hlaw : Tendsto (fun d => (⟨μ.map (Q d), isProbabilityMeasure_map (hQ d).aemeasurable⟩ :
        ProbabilityMeasure ℝ)) atTop
      (𝓝 ⟨μ.map M, isProbabilityMeasure_map hM.aemeasurable⟩))
    (hM0 : 0 < μ {ω | M ω ≠ 0}) (a : ℝ) (ha : a < 1 / 2) :
    ¬ BoundedInProb μ (fun d ω => (d : ℝ) ^ (1 / 2 - a) * Q d ω) := by
  sorry

/-- `a < 1/2` with a limit bounded away from zero: the scaled change diverges in probability. -/
theorem aligned_change_diverges (Q : ℕ → Ω → ℝ) (hQ : ∀ d, Measurable (Q d)) (M : Ω → ℝ)
    (hM : Measurable M)
    (hlaw : Tendsto (fun d => (⟨μ.map (Q d), isProbabilityMeasure_map (hQ d).aemeasurable⟩ :
        ProbabilityMeasure ℝ)) atTop
      (𝓝 ⟨μ.map M, isProbabilityMeasure_map hM.aemeasurable⟩))
    (c : ℝ) (hc : 0 < c) (hMc : ∀ᵐ ω ∂μ, c ≤ |M ω|) (a : ℝ) (ha : a < 1 / 2) (A : ℝ) :
    Tendsto (fun d => μ {ω | A < |(d : ℝ) ^ (1 / 2 - a) * Q d ω|}) atTop (𝓝 1) := by
  sorry

/-- Witness: a constant alignment `Q_d = 1` is tight and converges in law to the nonzero limit `1`. -/
theorem aligned_witness : BoundedInProb μ (fun _ _ => (1 : ℝ)) := by
  sorry

end TensorEngine.Readouts
