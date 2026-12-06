/- Weak convergence on the width-indexed probability spaces. -/
import Mathlib.MeasureTheory.Measure.Portmanteau
import TensorEngine.Proofs.TopKLimit.Defs

open MeasureTheory Filter Topology Set

noncomputable section

namespace TensorEngine.TopKLimit

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
  {P : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (P n)]
  {E F : Type*} [TopologicalSpace E] [MeasurableSpace E] [OpensMeasurableSpace E]
  [TopologicalSpace F] [MeasurableSpace F] [OpensMeasurableSpace F]
  {X : ∀ n, Ω n → E} {ν : Measure E} [IsProbabilityMeasure ν]

/-- A measurable map continuous at almost every point under the limiting law preserves weak convergence. -/
lemma InLawTo.comp_ae_continuous [HasOuterApproxClosed E] (h : InLawTo P X ν)
    {f : E → F} (hf : Measurable f) (hc : ∀ᵐ x ∂ν, ContinuousAt f x) :
    InLawTo P (fun n => f ∘ X n) (ν.map f) := by
  have hm n := hf.comp_aemeasurable (h.1 n)
  apply inLawTo_iff_tendstoInDistribution.2
  refine ⟨hm, aemeasurable_id, ?_⟩
  rw [show (⟨(ν.map f).map id, inferInstance⟩ : ProbabilityMeasure F) =
    ⟨ν.map f, inferInstance⟩ from Subtype.ext Measure.map_id]
  apply tendsto_of_forall_isClosed_limsup_le'
  intro A hA
  have ht := (inLawTo_iff_tendstoInDistribution.1 h).tendsto
  have hcl := ProbabilityMeasure.limsup_measure_closed_le_of_tendsto ht
    (isClosed_closure (s := f ⁻¹' A))
  have hlim : ν (closure (f ⁻¹' A)) = ν (f ⁻¹' A) := by
    apply measure_congr
    filter_upwards [hc] with x hx
    apply propext
    refine ⟨fun hcl => ?_, fun hmem => subset_closure hmem⟩
    change f x ∈ A
    have : (𝓝[f ⁻¹' A] x).NeBot := mem_closure_iff_nhdsWithin_neBot.mp hcl
    exact hA.mem_of_tendsto (f := f) (b := 𝓝[f ⁻¹' A] x) hx.continuousWithinAt
      (show ∀ᶠ y in 𝓝[f ⁻¹' A] x, f y ∈ A from self_mem_nhdsWithin)
  change limsup (fun n => (P n).map (f ∘ X n) A) atTop ≤ (ν.map f) A
  change limsup (fun n => (P n).map (X n) (closure (f ⁻¹' A))) atTop ≤ ν.map id (closure (f ⁻¹' A)) at hcl
  rw [Measure.map_id] at hcl
  rw [Measure.map_apply hf hA.measurableSet]
  refine (limsup_le_limsup (Eventually.of_forall fun n => ?_)).trans (hcl.trans_eq hlim)
  rw [← AEMeasurable.map_map_of_aemeasurable hf.aemeasurable (h.1 n),
    Measure.map_apply hf hA.measurableSet]
  exact measure_mono subset_closure

end TensorEngine.TopKLimit
