/- Domination and transport for convergence in probability. -/
import TensorEngine.Proofs.Programs.Plumbing

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Programs

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

/-- A random variable dominated by one that vanishes in probability, outside an event of vanishing
    probability, vanishes in probability. -/
lemma cvp_zero_of_dom {X U Z : ∀ n, Ω n → ℝ} {c δ : ℝ} (hδ : 0 < δ) (hZ : CvP μ Z c)
    (hU : CvP μ U 0) (hdom : ∀ n ω, |Z n ω - c| < δ → |X n ω| ≤ |U n ω|) : CvP μ X 0 :=
  Rate.CvI.of_dom Rate.rateClosed_probRate (hZ δ hδ) (Rate.CvI.abs_sub hU) fun n ω hω => by
    simpa using hdom n ω (not_le.1 hω)

/-- A statistic of the first factor vanishes in probability under the product law as well. -/
lemma cvp_prod_fst {B : ℕ → Type*} [∀ n, MeasurableSpace (B n)] [∀ n, IsProbabilityMeasure (μ n)]
    (ν : ∀ n, Measure (B n)) [∀ n, IsProbabilityMeasure (ν n)] {X : ∀ n, Ω n → ℝ} {c : ℝ}
    (h : CvP μ X c) : CvP (fun n => (μ n).prod (ν n)) (fun n p => X n p.1) c :=
  CvP.transport (Ω' := fun n => Ω n × B n) (μ' := fun n => (μ n).prod (ν n)) (f := fun n p => p.1)
    (fun n => measurable_fst) (fun n => by rw [Measure.map_fst_prod, measure_univ, one_smul]) h

end TensorEngine.CLT
