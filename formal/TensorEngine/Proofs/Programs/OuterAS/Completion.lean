import TensorEngine.Proofs.Programs.OuterAS.Primitive
import TensorEngine.Proofs.ProgramsAS.Coupling

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterAS

abbrev Residual (V n : ℕ) := Idx (V + 1) n → ℝ

/-- Complete the supplied Gaussian draw with an independent residual at this width. -/
lemma lift_gaussian_vector_inputs {M V n : ℕ} {Ω : Type*} [MeasurableSpace Ω]
    {μ : Measure Ω} {X : Ω → PrimitiveDraw M V n}
    (hX : MeasurePreserving X μ (primitiveLaw M V n)) :
    ∃ W : Ω × Residual V n → Idx ((M + 1) + V) n → ℝ,
      MeasurePreserving W (μ.prod (matsLaw (V + 1) n)) (matsLaw ((M + 1) + V) n) ∧
      ∀ z, Completes (W z) (X z.1) := by
  haveI : IsProbabilityMeasure μ := by
    apply (Measure.isProbabilityMeasure_map_iff hX.measurable.aemeasurable).1
    rw [hX.map_eq]
    infer_instance
  obtain ⟨lift, hlaw, hmatch⟩ := gaussian_completion M V n
  exact ⟨fun z => lift (X z.1, z.2), hlaw.comp (hX.prod (MeasurePreserving.id _)),
    fun z => hmatch _ _⟩

/-- All widths retain the same original sample on one product extension. -/
lemma lift_gaussian_vector_process {M V : ℕ} {Ω : Type*} [MeasurableSpace Ω]
    {ρ : Measure Ω} {X : ∀ n, Ω → PrimitiveDraw M V n}
    (hX : ∀ n, MeasurePreserving (X n) ρ (primitiveLaw M V n)) :
    ∃ W : ∀ n, Ω × (∀ m, Residual V m) → Idx ((M + 1) + V) n → ℝ,
      (∀ n, MeasurePreserving (W n) (ρ.prod (Measure.infinitePi fun m => matsLaw (V + 1) m))
        (matsLaw ((M + 1) + V) n)) ∧ ∀ n z, Completes (W n z) (X n z.1) := by
  haveI : IsProbabilityMeasure ρ := by
    apply (Measure.isProbabilityMeasure_map_iff (hX 0).measurable.aemeasurable).1
    rw [(hX 0).map_eq]
    infer_instance
  choose lift hlaw hmatch using fun n => lift_gaussian_vector_inputs (hX n)
  exact ⟨fun n z => lift n (z.1, z.2 n), fun n => (hlaw n).comp
    ((MeasurePreserving.id ρ).prod (measurePreserving_eval_infinitePi (fun m => matsLaw (V + 1) m) n)),
    fun n z => hmatch n (z.1, z.2 n)⟩

end TensorEngine.Programs.OuterAS
