/- Vector-valued statistics on width-dependent spaces: convergence in probability, the delta method for a
   differentiable map, and replacing a random parameter of centred fresh noise by its limit. -/
import TensorEngine.Proofs.CLT.LimitLLN
import TensorEngine.Proofs.CLT.Iid

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Programs

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]

/-- X n → c in probability under μ n, in a metric space. -/
def CvPDist (μ : ∀ n, Measure (Ω n)) {P : Type*} [PseudoMetricSpace P] (X : ∀ n, Ω n → P) (c : P) :
    Prop :=
  ∀ ε > 0, Tendsto (fun n => μ n {ω | ε ≤ dist (X n ω) c}) atTop (𝓝 0)

variable {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
variable {Ξ : Type*} [MeasurableSpace Ξ] {ν : Measure Ξ} [IsProbabilityMeasure ν]
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E]

/-- A √n-scaled distributional limit forces convergence in probability of the unscaled vector. -/
theorem cvpDist_of_sqrt_tendstoInDistribution {u : ∀ n, Ω n → E} {q : E} {Z : Ξ → E}
    (hum : ∀ n, Measurable (u n))
    (hu : TendstoInDistribution (fun (n : ℕ) ω => Real.sqrt n • (u n ω - q)) atTop Z μ ν) :
    CvPDist μ u q := by
  sorry

/-- The delta method for a differentiable vector map on width-dependent spaces, jointly with any
    other statistic that converges together with the input. -/
theorem varying_fderiv_delta_method
    {F N : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F] [FiniteDimensional ℝ F]
    [MeasurableSpace F] [BorelSpace F]
    [NormedAddCommGroup N] [NormedSpace ℝ N] [FiniteDimensional ℝ N] [MeasurableSpace N] [BorelSpace N]
    {u : ∀ n, Ω n → E} (hum : ∀ n, Measurable (u n)) {q : E}
    {G : E → F} (hGm : Measurable G) {D : E →L[ℝ] F} (hG : HasFDerivAt G D q)
    {noise : ∀ n, Ω n → N} {Z : Ξ → N × E}
    (hX : TendstoInDistribution (fun (n : ℕ) ω => (noise n ω, Real.sqrt n • (u n ω - q))) atTop Z μ ν) :
    TendstoInDistribution
      (fun (n : ℕ) ω => (Real.sqrt n • (u n ω - q), noise n ω, Real.sqrt n • (G (u n ω) - G q)))
      atTop (fun ξ => ((Z ξ).2, (Z ξ).1, D (Z ξ).2)) μ ν := by
  sorry

/-- Fresh-sample noise centred at a random parameter can be evaluated at the parameter's limit, when
    the test is L²-continuous there along a set holding every parameter value. -/
theorem centered_noise_replacement_within {A P : Type*} [MeasurableSpace A]
    (ν : Measure A) [IsProbabilityMeasure ν]
    [PseudoMetricSpace P] [MeasurableSpace P] [BorelSpace P]
    (X : ∀ n, Ω n → P) (hX : ∀ n, Measurable (X n)) (q : P) (hXq : CvPDist μ X q)
    (s : Set P) (hXs : ∀ n ω, X n ω ∈ s)
    (F : P → A → ℝ) (hF : Measurable (fun p : P × A => F p.1 p.2))
    (h2 : ∀ v, MemLp (F v) 2 ν)
    (hL2 : ContinuousWithinAt (fun v => ∫ z, (F v z - F q z) ^ 2 ∂ν) s q) :
    CvP (fun n => (μ n).prod (Measure.pi (fun _ : Fin n => ν)))
      (fun n p => fluctuation ν (fun z => F (X n p.1) z - F q z) n p.2) 0 := by
  sorry

end TensorEngine.CLT
