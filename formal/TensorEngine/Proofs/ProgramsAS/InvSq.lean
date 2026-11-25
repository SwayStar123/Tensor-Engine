/- Bad events of probability O(n⁻²) are summable, hence give a.s. convergence under any coupling of the widths. -/
import TensorEngine.Proofs.Programs.Rate.Ideal
import TensorEngine.Proofs.ProgramsAS.Coupling

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsAS

open Rate

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
  {X : ∀ n, Ω n → ℝ} {c : ℝ}

/-- Bad events of probability O(n⁻²) at every ε have a finite sum. -/
theorem summable_of_invSq (h : ∀ ε > 0, InvSqRate fun n => μ n {x | ε ≤ |X n x - c|}) :
    ∀ ε > 0, ∑' n, μ n {x | ε ≤ |X n x - c|} ≠ ⊤ :=
  fun ε hε => invSq_summable (fun _ => prob_le_one) (h ε hε)

/-- A.s. convergence under any coupling from bad events of probability O(n⁻²). -/
theorem ae_tendsto_of_invSq (h : ∀ ε > 0, InvSqRate fun n => μ n {x | ε ≤ |X n x - c|})
    {Ω' : Type*} [MeasurableSpace Ω'] (P : Measure Ω') (W : ∀ n, Ω' → Ω n) (hW : ∀ n, Measurable (W n))
    (hlaw : ∀ n, P.map (W n) = μ n) : ∀ᵐ ω ∂P, Tendsto (fun n => X n (W n ω)) atTop (𝓝 c) :=
  ae_tendsto_of_summable (summable_of_invSq h) P W hW hlaw

/-- The same simultaneously for the finitely many indices b ≤ K. -/
theorem ae_all_tendsto_of_invSq {K : ℕ} {X : ℕ → ∀ n, Ω n → ℝ} {c : ℕ → ℝ}
    (h : ∀ b ≤ K, ∀ ε > 0, InvSqRate fun n => μ n {x | ε ≤ |X b n x - c b|})
    {Ω' : Type*} [MeasurableSpace Ω'] (P : Measure Ω') (W : ∀ n, Ω' → Ω n) (hW : ∀ n, Measurable (W n))
    (hlaw : ∀ n, P.map (W n) = μ n) : ∀ᵐ ω ∂P, ∀ b ≤ K, Tendsto (fun n => X b n (W n ω)) atTop (𝓝 (c b)) := by
  refine ae_all_iff.2 fun b => ?_
  by_cases hb : b ≤ K
  · exact (ae_tendsto_of_invSq (h b hb) P W hW hlaw).mono fun ω h _ => h
  · exact Eventually.of_forall fun ω h => absurd h hb

end TensorEngine.ProgramsAS
