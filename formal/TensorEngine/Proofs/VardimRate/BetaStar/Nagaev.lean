import TensorEngine.Proofs.VardimRate.SubWeibull

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- Quadratic truncated MGF coefficient in Lemma 1. -/
def truncB (K c α : ℝ) : ℝ :=
  K / 2 * ∫ u in Set.Ioi (0 : ℝ),
    (2*u + c*α/2 * u ^ (α+1)) * Real.exp (-(c/2 * u ^ α))

/-- Truncation bias coefficient in Lemma 1. -/
def truncBias (K c α : ℝ) : ℝ :=
  K * ∫ u in Set.Ioi (0 : ℝ),
    (1 + c*α/2 * u ^ α) * Real.exp (-(c/2 * u ^ α))

/-- Truncated Chernoff for independent, not necessarily identically distributed, centered summands. -/
theorem nagaev {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    {N : ℕ} (hN : 0 < N) (X : Fin N → Ω → ℝ) (hX : ∀ i, Measurable (X i))
    (hind : iIndepFun X μ) (hcX : ∀ i, Integrable (X i) μ ∧ ∫ ω, X i ω ∂μ = 0)
    {K c α t : ℝ} (hK : 1 ≤ K) (hc : 0 < c) (hα : 0 < α) (hα₁ : α ≤ 1) (ht : 0 < t)
    (htail : ∀ i u, 0 ≤ u → μ {ω | u ≤ |X i ω|} ≤ ENNReal.ofReal (K * Real.exp (-(c * u ^ α))))
    (hb : truncBias K c α * N * Real.exp (-(c/2 * (t/4) ^ α)) ≤ t/4) :
    μ {ω | t ≤ |∑ i, X i ω|} ≤ ENNReal.ofReal
      (2 * N * K * Real.exp (-(c * (t/4) ^ α)) +
        2 * Real.exp (-(min (c * (t/4) ^ α) (t^2 / (8 * truncB K c α * N))))) := by
  sorry

/-- Fixed-threshold Gaussian row concentration, uniform over an envelope. -/
def AverageLaw (d r : ℕ) (A δ : ℝ) : Prop :=
    ∃ K > (0 : ℝ), ∃ c > (0 : ℝ), ∃ N₀ : ℕ, ∀ (N : ℕ), N₀ ≤ N →
    ∀ (f : (Fin d → ℝ) → ℝ), Measurable f → (∀ z, |f z| ≤ A * (1 + ‖z‖ ^ r)) →
      (Measure.pi fun _ : Fin N => Programs.stdPi d)
        {z | δ ≤ |(∑ i, (f (z i) - ∫ x, f x ∂Programs.stdPi d)) / N|} ≤
        ENNReal.ofReal (K * Real.exp (-(c * (N : ℝ) ^ (min 1 (2 / (r : ℝ))))))

/-- Corollary 1a on standard Gaussian rows; scales are part of the integrand. -/
theorem gaussian_average (d r : ℕ) (hr : 0 < r) (A δ : ℝ) (hδ : 0 < δ) (hδ₁ : δ ≤ 1) :
    AverageLaw d r A δ := by
  sorry

/-- Root-N Gaussian fluctuation bound on the admissible Y window. -/
def RootLaw (d r : ℕ) (A : ℝ) : Prop :=
    ∃ K > (0 : ℝ), ∃ C₂ > (0 : ℝ), ∀ (N : ℕ), 16 ≤ N → ∀ (Y : ℝ),
    4 * Real.log N + C₂ ≤ Y → Y ≤ (N : ℝ) ^ (1 / ((r : ℝ) - 1)) →
    ∀ (f : (Fin d → ℝ) → ℝ), Measurable f → (∀ z, |f z| ≤ A * (1 + ‖z‖ ^ r)) →
      (Measure.pi fun _ : Fin N => Programs.stdPi d)
        {z | K * Real.sqrt Y ≤ |(∑ i, (f (z i) - ∫ x, f x ∂Programs.stdPi d)) / Real.sqrt N|} ≤
        ENNReal.ofReal (C₂ * Real.exp (-(Y/2)))

/-- Corollary 1b on standard Gaussian rows. -/
theorem gaussian_root_fluctuation (d r : ℕ) (hr : 2 ≤ r) (A : ℝ) :
    RootLaw d r A := by
  sorry

end TensorEngine.VardimReal.BetaStar
