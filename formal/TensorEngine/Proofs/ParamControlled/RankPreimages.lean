-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.RankChart
import TensorEngine.Proofs.ParamControlled.Global

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate

variable {M : ℕ} (p : Spec M) {I : (ℕ → ℝ≥0∞) → Prop}

/-- Earlier uses with a zero limit pivot satisfy the displayed limit output relations. -/
def EarlierLimitRelations (u : ℕ) (β : ℕ → ℕ → ℝ) : Prop :=
  ∀ a < u, p.pivotStar a = 0 → ∀ᵐ ξ ∂(stdPi (a+1)), eg (p.row (a+1) ξ) a =
    ∑ s ∈ ProgramsAS.earlier p.mat p.tr a, β a s * eg (p.row (a+1) ξ) s

/-- Rate-ideal control of the chart exclusions by the finite-column union. -/
lemma chartBad_in_rate (hI : RateIdeal I 2) (hA : p.Global) {u : ℕ} (hu : u < p.K)
    (hOK : p.pivots I u) (β : ℕ → ℕ → ℝ)
    (hb : ∀ a < u, p.pivotStar a = 0 → ExactInI p I a (β a))
    (hL : EarlierLimitRelations p u β) :
    I (fun n => Limits.weightLaw n u (chartBad (n := n) p β u)) := by
  sorry

/-- Off a rate-ideal event, each resampled row has a Gaussian preimage avoiding the given null set. -/
lemma gaussian_preimages_off_rate (hI : RateIdeal I 2) (hA : p.Global) {u : ℕ} (hu : u < p.K)
    (hOK : p.pivots I u) (β : ℕ → ℕ → ℝ)
    (hb : ∀ a < u, p.pivotStar a = 0 → ExactInI p I a (β a))
    (hL : EarlierLimitRelations p u β) (N : Set (Fin u → ℝ))
    (hN : MeasurableSet N) (hnull : stdPi u N = 0) :
    I (fun n => Limits.weightLaw n u {E | ∃ i, ¬ ∃ ξ ∉ N,
      p.row u ξ = resGen p.mat p.tr (xM p.σ p.φ p.ψ) u E i}) := by
  refine hI.mono (fun n => ?_) (chartBad_in_rate p hI hA hu hOK β hb hL)
  let μ := Limits.weightLaw n u
  let B := chartBad (n := n) p β u
  let Q : Fin n → Set (Fin n → Fin u → ℝ) := fun i =>
    {E | E ∉ B ∧ NonSmooth.colRow (chartCoordinate p i) u E ∈ N}
  have hQ : μ (⋃ i, Q i) = 0 :=
    measure_iUnion_null fun i => chartRow_null p hA β u i N hN hnull
  have hsub : {E | ∃ i, ¬ ∃ ξ ∉ N,
      p.row u ξ = resGen p.mat p.tr (xM p.σ p.φ p.ψ) u E i} ⊆ B ∪ ⋃ i, Q i := by
    rintro E ⟨i, hi⟩
    by_cases hB : E ∈ B
    · exact Or.inl hB
    · refine Or.inr (Set.mem_iUnion.2 ⟨i, hB, ?_⟩)
      by_contra hnot
      exact hi ⟨_, hnot, chartRow_exact p β hu.le E hB i⟩
  exact (measure_mono (μ := μ) hsub).trans ((measure_union_le _ _).trans_eq (by rw [hQ, add_zero]))

/-- On a row admitting a nonexceptional Gaussian preimage, moment independence transfers the limit input relation. -/
lemma exact_from_preimages (hI : RateIdeal I 2) (hA : p.Global) {u : ℕ} (hu : u < p.K)
    (hMF : DegMomentFree p.mat p.tr p.σ p.φ p.ψ p.K) (hz : p.pivotStar u = 0)
    (β : ℕ → ℝ)
    (hpre : ∀ (N : Set (Fin u → ℝ)), MeasurableSet N → stdPi u N = 0 →
      I (fun n => Limits.weightLaw n u {E | ∃ i, ¬ ∃ ξ ∉ N,
        p.row u ξ = resGen p.mat p.tr (xM p.σ p.φ p.ψ) u E i}))
    (hspan : ∀ᵐ ξ ∂(stdPi u), p.starInput u u ξ =
       ∑ s ∈ ProgramsAS.earlier p.mat p.tr u, β s * p.starInput u s ξ) :
    ExactInI p I u β := by
  sorry

end TensorEngine.Programs.GenX.ParamControlled
