/- Conditionally independent, non-identically distributed fresh noise: a row-wise centred sum is
   asymptotically Gaussian with the limiting average conditional variance, independent of the past. -/
import TensorEngine.Proofs.CLT.VectorDelta

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Programs

/-- **Conditional Lyapunov CLT.** Given the past ω, the summands f(G_i(ω), z_i) with iid z_i ~ ν are
    independent, centred and non-identically distributed. If their average conditional variance tends
    to s and their fourth moments are o(n²) in probability, the normalised sum converges jointly with any
    convergent statistic of the past, to an independent N(0, s). -/
theorem conditional_lyapunov_clt {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
    [MeasurableSpace E] [BorelSpace E]
    {Ξ : Type*} [MeasurableSpace Ξ] (ρ : Measure Ξ) [IsProbabilityMeasure ρ]
    {Y : ∀ n, Ω n → E} (hYm : ∀ n, Measurable (Y n)) {Z : Ξ → E}
    (hY : TendstoInDistribution Y atTop Z μ ρ)
    {A P : Type*} [MeasurableSpace A] [MeasurableSpace P] (ν : Measure A) [IsProbabilityMeasure ν]
    (f : P → A → ℝ) (hf : Measurable (Function.uncurry f))
    (G : ∀ n, Ω n → Fin n → P) (hG : ∀ n, Measurable (G n))
    (h0 : ∀ x, ∫ z, f x z ∂ν = 0) (h4 : ∀ x, MemLp (f x) 4 ν)
    {s : ℝ} (hs : 0 ≤ s)
    (hvar : CvP μ (fun n ω => (∑ i, ∫ z, f (G n ω i) z ^ 2 ∂ν) / n) s)
    (hfour : CvP μ (fun n ω => (∑ i, ∫ z, f (G n ω i) z ^ 4 ∂ν) / n ^ 2) 0) :
    TendstoInDistribution
      (fun n (p : Ω n × (Fin n → A)) => (Y n p.1, (Real.sqrt n)⁻¹ * ∑ i, f (G n p.1 i) (p.2 i)))
      atTop (fun q : Ξ × ℝ => (Z q.1, q.2)) (fun n => (μ n).prod (Measure.pi fun _ => ν))
      (ρ.prod (gaussianReal 0 s.toNNReal)) := by
  sorry

end TensorEngine.CLT
