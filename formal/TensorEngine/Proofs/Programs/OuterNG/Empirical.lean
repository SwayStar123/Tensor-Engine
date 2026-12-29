import TensorEngine.Proofs.Programs.OuterNG.Master
import TensorEngine.Proofs.Programs.OuterNG.Transport

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open Rate OuterAS

variable {M V d : ℕ} (P : PrimitiveProgram M V d) (E : EntryLaws M) (K : ℕ)
    {c₀ : Fin d → ℝ}

section WidthLaws

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (μ n)] {X : ∀ n, Ω n → PrimitiveDraw M V n}
    {θ : ∀ n, Ω n → Fin d → ℝ}

/-- Smooth non-Gaussian readouts control fixed-tolerance deviations of the empirical row law. -/
theorem nongaussian_empirical_cvI (hs : SmoothPrefix P.encoded K)
    {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    (hX : ∀ n, MeasurePreserving (X n) (μ n) (drawLaw E V n))
    (hθ : ∀ a, CvI I μ (fun n ω => θ n ω a) (c₀ a)) {q : ℝ} (hq : 1 ≤ q) :
    TransportConvergence I μ (fun n ω => empiricalKetDistance P K q c₀ (θ n ω) (X n ω)) :=
  transport_of_tests (fun n ω => P.rows K (θ n ω) (X n ω)) (ketRow_coordPL P K c₀)
    hI (fun _ hf => readout_cvI P E hs hf hI hX hθ) hq

/-- Setup 2.6.4 empirical convergence in probability, by the transport tests of `Transport.lean` and
[TP4b:1073-1090,1219-1239]. -/
theorem nongaussian_empirical_probability (hs : SmoothPrefix P.encoded K)
    (hX : ∀ n, MeasurePreserving (X n) (μ n) (drawLaw E V n))
    (hθ : ∀ a, CvP μ (fun n ω => θ n ω a) (c₀ a)) {q : ℝ} (hq : 1 ≤ q) :
    TransportConvergence ProbRate μ (fun n ω => empiricalKetDistance P K q c₀ (θ n ω) (X n ω)) :=
  nongaussian_empirical_cvI P E K hs rateIdeal_probRate hX hθ hq

/-- Setup 2.6.4 empirical convergence completely, by the transport tests of `Transport.lean` and
[TP4b:1073-1090,1219-1239]. -/
theorem nongaussian_empirical_complete (hs : SmoothPrefix P.encoded K)
    (hX : ∀ n, MeasurePreserving (X n) (μ n) (drawLaw E V n))
    (hθ : ∀ a, CvI SummableRate μ (fun n ω => θ n ω a) (c₀ a)) {q : ℝ} (hq : 1 ≤ q) :
    TransportConvergence SummableRate μ (fun n ω => empiricalKetDistance P K q c₀ (θ n ω) (X n ω)) :=
  nongaussian_empirical_cvI P E K hs rateIdeal_summableRate hX hθ hq

end WidthLaws

/-- Empirical convergence on the original Setup 2.6.4 space, extending [TP4b:1219-1239]. -/
theorem nongaussian_empirical_ae_readout (hs : SmoothPrefix P.encoded K)
    {S : Type*} [MeasurableSpace S] {μ : Measure S} [IsProbabilityMeasure μ]
    {X : ∀ n, S → PrimitiveDraw M V n} (hX : ∀ n, MeasurePreserving (X n) μ (drawLaw E V n))
    {θ : ℕ → S → Fin d → ℝ} (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) :
    ∀ᵐ ω ∂μ, ∀ q : ℝ, 1 ≤ q →
      Tendsto (fun n => empiricalKetDistance P K q c₀ (θ n ω) (X n ω)) atTop (𝓝 0) :=
  transport_ae_of_tests (fun n ω => P.rows K (θ n ω) (X n ω)) (ketRow_coordPL P K c₀)
    (fun _ hf => nongaussian_scalar_ae P E hs hf hX hθ)

end TensorEngine.Programs.OuterNG
