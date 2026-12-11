import TensorEngine.Proofs.ParamControlled.Bridge
import TensorEngine.Proofs.ParamControlled.ExternalDefs
import TensorEngine.Proofs.Programs.NoRank.Zdot
import TensorEngine.Proofs.Programs.Measurable.Master

open Filter MeasureTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth NoRank

/-- Sup norm on the selected coordinates (zero for the empty set). -/
def maskedNorm {k : ℕ} (S : Set ℕ) (u : Fin k → ℝ) : ℝ := by
  classical
  exact ‖fun j : Fin k => if (j : ℕ) ∈ S then u j else 0‖

/-- Pure polynomial growth on the selected coordinates within a neighbourhood of the parameter. -/
def PureGrowth {P : Type*} [NormedAddCommGroup P] {k : ℕ}
    (f : P → (Fin k → ℝ) → ℝ) (p₀ : P) (S : Set ℕ) : Prop :=
  ∃ δ > 0, ∃ (C : ℝ) (r : ℕ), 0 ≤ C ∧ ∀ m u, ‖m - p₀‖ ≤ δ →
    |f m u| ≤ C * (1 + maskedNorm S u)^r

/-- Admissibility of the mixed term requires α strictly below the critical 2/q exponent. -/
def Admissible {P : Type*} [NormedAddCommGroup P] [MeasurableSpace P] {k : ℕ}
    (S : Set ℕ) (q : ℕ) (f : P → (Fin k → ℝ) → ℝ) (p₀ : P)
    (z : (Fin k → ℝ) → Fin k → ℝ) : Prop :=
  LocalRegAt f p₀ z ∧ ∃ δ > 0, ∃ (C α : ℝ) (r s : ℕ), 0 ≤ C ∧ 0 ≤ α ∧ α < 2 / (q : ℝ) ∧
    ∀ m u, ‖m - p₀‖ ≤ δ →
      |f m u| ≤ C * ((1 + maskedNorm S u)^r +
        (1 + maskedNorm S u)^s * Real.rpow (1 + maskedNorm Sᶜ u) α +
        Real.rpow (1 + maskedNorm Sᶜ u) (2 / (q : ℝ)))

section Split

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
  (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]
  {P : Type*} [NormedAddCommGroup P] [MeasurableSpace P] {k : ℕ}

/-- Tight moments of the selected row coordinates. -/
def MaskedMomBdd (S : Set ℕ) (G : ∀ n, Ω n → Fin n → Fin k → ℝ) : Prop :=
  ∀ j : Fin k, (j : ℕ) ∈ S → ∀ q : ℕ,
    Tight μ (fun n ω => (∑ i, |G n ω i j|^q) / n)

/-- Frozen averages converge for all Borel tests of polynomial growth. -/
def FrozenReadout (G : ∀ n, Ω n → Fin n → Fin k → ℝ)
    (z : (Fin k → ℝ) → Fin k → ℝ) : Prop :=
  ∀ f, PB f → CvI ProbRate μ (fun n ω => (∑ i, f (G n ω i)) / n)
    (∫ ξ, f (z ξ) ∂(stdPi k))

/-- The mean-square row discrepancy tends to zero. -/
abbrev RowsClose (G F : ∀ n, Ω n → Fin n → Fin k → ℝ) :=
  CvI ProbRate μ (fun n ω => (∑ i, ‖G n ω i - F n ω i‖^2) / n) 0

/-- Parameter convergence on a width-indexed family of spaces. -/
def ParamClose (m : ∀ n, Ω n → P) (m₀ : P) : Prop :=
  ∀ ε > 0, ProbRate fun n => μ n {ω | ε ≤ ‖m n ω - m₀‖}

/-- Rowwise powered error of a map and its frozen evaluation. -/
def readError (q : ℕ) (f : P → (Fin k → ℝ) → ℝ) (m : ∀ n, Ω n → P)
    (m₀ : P) (G F : ∀ n, Ω n → Fin n → Fin k → ℝ) (n : ℕ) (ω : Ω n) (i : Fin n) : ℝ :=
  |f (m n ω) (G n ω i) - f m₀ (F n ω i)|^q

variable {μ} {S : Set ℕ} {q : ℕ} {f : P → (Fin k → ℝ) → ℝ} {m₀ : P}
  {m : ∀ n, Ω n → P} {G F : ∀ n, Ω n → Fin n → Fin k → ℝ} {z : (Fin k → ℝ) → Fin k → ℝ}

/-- Bound the good rows using the oscillation of a parameter-clamped map. -/
lemma good_rows_mixed (hf : Admissible S q f m₀ z)
    (hF : FrozenReadout μ F z) (hMom : ∀ s : ℕ, Integrable (fun ξ => (1 + ‖z ξ‖)^s) (stdPi k))
    (hm : ParamClose μ m m₀) :
    ∀ ε > 0, ∃ r > 0, ProbRate (fun n => μ n {ω | ε ≤
      (∑ i with ‖G n ω i - F n ω i‖ < r, readError q f m m₀ G F n ω i) / n}) := by
  sorry

/-- Bound the bad rows, using three-factor Hölder on the strictly subcritical product term. -/
lemma bad_rows_mixed (hq : q = 1 ∨ q = 2) (hf : Admissible S q f m₀ z)
    (hF : FrozenReadout μ F z) (hm : ParamClose μ m m₀)
    (hGF : RowsClose μ G F) (hS : MaskedMomBdd μ S G) (r : ℝ) (hr : 0 < r) :
    CvI ProbRate μ (fun n ω =>
      (∑ i with r ≤ ‖G n ω i - F n ω i‖, readError q f m m₀ G F n ω i) / n) 0 := by
  sorry

lemma combine_row_split
    (hg : ∀ ε > 0, ∃ r > 0, ProbRate (fun n => μ n {ω | ε ≤
      (∑ i with ‖G n ω i - F n ω i‖ < r, readError q f m m₀ G F n ω i) / n}))
    (hb : ∀ r > 0, CvI ProbRate μ (fun n ω =>
      (∑ i with r ≤ ‖G n ω i - F n ω i‖, readError q f m m₀ G F n ω i) / n) 0) :
    CvI ProbRate μ (fun n ω => (∑ i, readError q f m m₀ G F n ω i) / n) 0 := by
  sorry

/-- Mixed-growth split, abstracted over the parameter (moments, or moments × external parameter). -/
theorem goodBad_split_mixed (hq : q = 1 ∨ q = 2) (hf : Admissible S q f m₀ z)
    (hF : FrozenReadout μ F z) (hMom : ∀ s : ℕ, Integrable (fun ξ => (1 + ‖z ξ‖)^s) (stdPi k))
    (hm : ParamClose μ m m₀) (hGF : RowsClose μ G F) (hS : MaskedMomBdd μ S G) :
    CvI ProbRate μ (fun n ω => (∑ i, readError q f m m₀ G F n ω i) / n) 0 :=
  combine_row_split (good_rows_mixed hf hF hMom hm) (bad_rows_mixed hq hf hF hm hGF hS)

end Split

#print axioms goodBad_split_mixed

end TensorEngine.Programs.GenX.ParamControlled
