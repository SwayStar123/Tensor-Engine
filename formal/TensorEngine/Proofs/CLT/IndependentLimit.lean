/- Independent marginal limits combine on width-varying product probability spaces. -/
import Mathlib.MeasureTheory.Function.ConvergenceInDistribution
import Mathlib.MeasureTheory.Measure.FiniteMeasureProd

open MeasureTheory ProbabilityTheory Filter
open scoped Topology

noncomputable section

namespace TensorEngine.CLT

lemma independent_product_map
    {A B E F : Type*} [MeasurableSpace A] [MeasurableSpace B]
    [MeasurableSpace E] [MeasurableSpace F]
    {μ : Measure A} {ν : Measure B} [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    {X : A → E} {Y : B → F} (hX : AEMeasurable X μ) (hY : AEMeasurable Y ν) :
    (μ.prod ν).map (fun p => (X p.1, Y p.2)) = (μ.map X).prod (ν.map Y) := by
  rw [(indepFun_prod₀ hX hY).map_prod_eq_prod_map_map hX.comp_fst hY.comp_snd]
  congr 1
  · have hm := AEMeasurable.map_map_of_aemeasurable
      (f := Prod.fst) (μ := μ.prod ν) (g := X) (by simpa using hX) measurable_fst.aemeasurable
    simpa [Function.comp_def] using hm.symm
  · have hm := AEMeasurable.map_map_of_aemeasurable
      (f := Prod.snd) (μ := μ.prod ν) (g := Y) (by simpa using hY) measurable_snd.aemeasurable
    simpa [Function.comp_def] using hm.symm

set_option backward.isDefEq.respectTransparency false in
/-- Independent sources need only marginal distributional convergence; their joint limit has product law. -/
theorem independent_product_limit
    {ι : Type*} {l : Filter ι} {Ω Ξ : ι → Type*}
    [∀ i, MeasurableSpace (Ω i)] [∀ i, MeasurableSpace (Ξ i)]
    {μ : ∀ i, Measure (Ω i)} {ν : ∀ i, Measure (Ξ i)}
    [∀ i, IsProbabilityMeasure (μ i)] [∀ i, IsProbabilityMeasure (ν i)]
    {A B E F : Type*} [MeasurableSpace A] [MeasurableSpace B]
    [PseudoMetricSpace E] [MeasurableSpace E] [OpensMeasurableSpace E] [SecondCountableTopology E]
    [PseudoMetricSpace F] [MeasurableSpace F] [OpensMeasurableSpace F] [SecondCountableTopology F]
    {ρ : Measure A} {σ : Measure B} [IsProbabilityMeasure ρ] [IsProbabilityMeasure σ]
    {X : ∀ i, Ω i → E} {Y : ∀ i, Ξ i → F} {Z : A → E} {W : B → F}
    (hX : TendstoInDistribution X l Z μ ρ) (hY : TendstoInDistribution Y l W ν σ) :
    TendstoInDistribution (fun i (p : Ω i × Ξ i) => (X i p.1, Y i p.2)) l
      (fun p : A × B => (Z p.1, W p.2)) (fun i => (μ i).prod (ν i)) (ρ.prod σ) := by
  refine ⟨fun i => (hX.forall_aemeasurable i).comp_fst.prodMk
    (hY.forall_aemeasurable i).comp_snd,
    hX.aemeasurable_limit.comp_fst.prodMk hY.aemeasurable_limit.comp_snd, ?_⟩
  have ht := ProbabilityMeasure.continuous_prod.tendsto _ |>.comp
    (hX.tendsto.prodMk_nhds hY.tendsto)
  have hm (i) := independent_product_map (hX.forall_aemeasurable i) (hY.forall_aemeasurable i)
  simpa only [Function.comp_def, ProbabilityMeasure.prod, ProbabilityMeasure.toMeasure, ← hm,
    ← independent_product_map hX.aemeasurable_limit hY.aemeasurable_limit] using ht

#print axioms independent_product_limit

end TensorEngine.CLT
