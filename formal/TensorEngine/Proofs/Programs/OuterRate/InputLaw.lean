import Mathlib.Probability.Kernel.Disintegration.StandardBorel
import TensorEngine.Proofs.Programs.Initial.Law
import TensorEngine.Proofs.Programs.OuterRate.Program

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

/-- P74 Lem 4.4, attach a second realization conditionally on the common observed array. -/
theorem couple_over_image {A B T : Type*} [MeasurableSpace A] [MeasurableSpace B]
    [MeasurableSpace T] [StandardBorelSpace B] [Nonempty B] [StandardBorelSpace T]
    (μ : Measure A) (ν : Measure B) [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    {f : A → T} {g : B → T} (hf : Measurable f) (hg : Measurable g) (hlaw : μ.map f = ν.map g) :
    ∃ π : Measure (A × B), π.map Prod.fst = μ ∧ π.map Prod.snd = ν ∧
      ∀ᵐ v ∂π, f v.1 = g v.2 := by
  sorry

/-- Fresh matrices can encode the initial vectors while preserving their entire joint law with the scalars. -/
theorem lift_gaussian_vector_inputs {M v d n : ℕ}
    (ν : Measure ((Rows n v × (Idx M n → ℝ)) × (Fin d → ℝ))) [IsProbabilityMeasure ν]
    (hν : ν.map Prod.fst = (Limits.weightLaw n v).prod (matsLaw M n)) :
    ∃ μ : Measure (Input (M + v) d n), μ.map Prod.fst = matsLaw (M + v) n ∧
      μ.map (fun x => ((IV.xiOf (M := M) (d := v) x.1, IV.restr (M := M) (d := v) x.1), x.2)) = ν := by
  sorry

end TensorEngine.Programs.OuterRate
