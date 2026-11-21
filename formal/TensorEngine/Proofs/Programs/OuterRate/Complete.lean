import TensorEngine.Proofs.Programs.Rate.Ideal
import TensorEngine.Proofs.ProgramsAS.ExecL2

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]

/-- P74 (CR), summing the one-width tail probabilities over positive widths. -/
def CompleteOrder (μ : ∀ n, Measure (Ω n)) (a : ℝ) (X : ∀ n, Ω n → ℝ) : Prop :=
  ∀ ε : ℝ, 0 < ε → ∀ δ : ℝ, 0 < δ → Rate.SummableRate fun m =>
    μ (m + 1) {ω | δ * ((m + 1 : ℕ) : ℝ) ^ (a + ε) ≤ |X (m + 1) ω|}

abbrev RootRate (μ : ∀ n, Measure (Ω n)) := CompleteOrder μ (-(1 / 2 : ℝ))

theorem rootRate_zero (μ : ∀ n, Measure (Ω n)) : RootRate μ (fun _ _ => 0) := by
  intro ε hε δ hδ
  have empty_tail (m : ℕ) :
      {ω : Ω (m + 1) | δ * ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + ε) ≤ |(0 : ℝ)|} = ∅ := by
    have hp : 0 < δ * ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + ε) := by positivity
    -- A zero observation lies below the strictly positive threshold at every sample point.
    apply Set.eq_empty_iff_forall_notMem.mpr
    intro ω
    simpa only [Set.mem_setOf_eq, abs_zero] using (not_le.mpr hp)
  simp only [empty_tail, measure_empty]
  exact Rate.rateIdeal_summableRate.zero

/-- The Frobenius distance of two traces divided by the square root of the width. -/
def traceDistance {n k : ℕ} (A B : Fin n → Fin k → ℝ) : ℝ :=
  Real.sqrt (∑ c, Stab.ms fun i => A i c - B i c)

abbrev TraceRate {k : ℕ} (μ : ∀ n, Measure (Ω n)) (A B : ∀ n, Ω n → Fin n → Fin k → ℝ) :=
  RootRate μ fun n ω => traceDistance (A n ω) (B n ω)

/-- P74 §6, Markov at a freely chosen even order gives summable moving-threshold tails. -/
theorem rootRate_of_even_moments {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
    {X : ∀ n, Ω n → ℝ}
    (h : ∀ p : ℕ, 0 < p → ∃ C : ℝ, ∀ n : ℕ, 0 < n →
      Integrable (fun ω => |X n ω| ^ (2 * p)) (μ n) ∧
      (∫ ω, |X n ω| ^ (2 * p) ∂(μ n)) ≤ C / (n : ℝ) ^ p) :
    RootRate μ X := by
  sorry

/-- A polynomial in subpolynomial envelopes can multiply any finite sum of root-rate errors. -/
theorem rootRate_of_polynomial_bound {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
    {k : ℕ} {X B : ∀ n, Ω n → ℝ} {e : Fin k → ∀ n, Ω n → ℝ} {C : ℝ} {q : ℕ}
    {bad : ∀ n, Set (Ω n)} (hbad : Rate.SummableRate fun n => μ n (bad n))
    (hB : CompleteOrder μ 0 B) (he : ∀ j, RootRate μ (e j))
    (h : ∀ n, 0 < n → ∀ ω ∉ bad n,
      |X n ω| ≤ C * (1 + |B n ω|) ^ q * ∑ j, |e j n ω|) :
    RootRate μ X := by
  sorry

end TensorEngine.Programs.OuterRate
