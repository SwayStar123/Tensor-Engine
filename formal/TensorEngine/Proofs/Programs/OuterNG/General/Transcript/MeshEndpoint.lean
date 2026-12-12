import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Marked
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.MeshChain

/-! The marked endpoint plan induced by a resampling chain and its cost. -/

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

variable {Ω A H : Type*} [MeasurableSpace Ω] [MeasurableSpace A] [MeasurableSpace H]
  [StandardBorelSpace A] [StandardBorelSpace H] [Nonempty A] [Nonempty H] [MeasurableEq A]

private def endpoint (i : ℕ) (z : ℕ → A × H) : MarkedSpace A H :=
  ((z 0).1, (z 0).2, (z i).2)

private lemma measurable_endpoint (i : ℕ) : Measurable (endpoint i : (ℕ → A × H) → MarkedSpace A H) :=
  (measurable_fst.comp (measurable_pi_apply 0)).prodMk
    ((measurable_snd.comp (measurable_pi_apply 0)).prodMk (measurable_snd.comp (measurable_pi_apply i)))

/-- Extract a coupling of the marked endpoints of the original path from the resampled chain. -/
def resamplingPlan (μ : Measure Ω) [IsProbabilityMeasure μ] {mark : Ω → A} {X : ℕ → Ω → H}
    (hm : Measurable mark) (hX : ∀ i, Measurable (X i)) (i : ℕ) :
    MarkedPlan (markedLaw μ mark (X 0)) (markedLaw μ mark (X i)) := by
  let Y := fun k ω => (mark ω, X k ω)
  have hY : ∀ k, Measurable (Y k) := fun k => hm.prodMk (hX k)
  let ν := resamplingLaw μ Y
  have : IsProbabilityMeasure ν := resamplingLaw_prob μ Y (hY 0)
  have hpoint (k : ℕ) : ν.map (fun z => z k) = markedLaw μ mark (X k) := by
    have h := congrArg Measure.fst (resamplingLaw_adjacent μ Y hY k)
    rw [Measure.fst_map_prodMk (measurable_pi_apply k) (measurable_pi_apply (k + 1)),
      Measure.fst_map_prodMk (hY k) (hY (k + 1))] at h
    exact h
  refine ⟨ν.map (endpoint i), (Measure.isProbabilityMeasure_map_iff
    (measurable_endpoint i).aemeasurable).2 inferInstance, ?_, ?_⟩
  · rw [Measure.map_map measurable_leftPoint (measurable_endpoint i)]
    exact hpoint 0
  · rw [Measure.map_map measurable_rightPoint (measurable_endpoint i)]
    refine (Measure.map_congr ?_).trans (hpoint i)
    filter_upwards [resamplingLaw_same_mark μ mark X hm hX i] with z hz
    exact Prod.ext hz.symm rfl


/-- The endpoint displacement of the plan has exactly the norm computed on the resampled chain. -/
lemma resamplingPlan_cost [PseudoMetricSpace H] [SecondCountableTopology H] [BorelSpace H]
    (μ : Measure Ω) [IsProbabilityMeasure μ] {mark : Ω → A} {X : ℕ → Ω → H}
    (hm : Measurable mark) (hX : ∀ i, Measurable (X i)) (i : ℕ) (p : ℝ≥0∞) :
    eLpNorm (fun z => dist z.2.1 z.2.2) p (resamplingPlan μ hm hX i).law =
      eLpNorm (fun z => dist (z 0).2 (z i).2) p (resamplingLaw μ fun k ω => (mark ω, X k ω)) := by
  change eLpNorm (fun z => dist z.2.1 z.2.2) p
    ((resamplingLaw μ fun k ω => (mark ω, X k ω)).map (endpoint i)) = _
  rw [eLpNorm_map_measure (measurable_snd.fst.dist measurable_snd.snd).aestronglyMeasurable
    (measurable_endpoint i).aemeasurable]
  rfl

end TensorEngine.Programs.OuterNG.Transcript
