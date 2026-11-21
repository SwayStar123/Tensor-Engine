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

abbrev VectorInput (M v d n : ℕ) := (Rows n v × (Idx M n → ℝ)) × (Fin d → ℝ)

/-- Read the real matrices, fresh Gaussian columns and realized scalars, dropping any padding matrices. -/
def decodeVectorInput {M v d n : ℕ} (pad : ℕ) (x : Input (M + v + pad) d n) : VectorInput M v d n :=
  let W := IV.restr (M := M + v) (d := pad) x.1
  ((IV.xiOf (M := M) (d := v) W, IV.restr (M := M) (d := v) W), x.2)

/-- Fresh matrices encode the vectors while preserving their entire joint law with the scalars. -/
theorem lift_gaussian_vector_inputs {M v d n : ℕ}
    (ν : Measure (VectorInput M v d n)) [IsProbabilityMeasure ν]
    (hν : ν.map Prod.fst = (Limits.weightLaw n v).prod (matsLaw M n)) (pad : ℕ := 0) :
    ∃ μ : Measure (Input (M + v + pad) d n), μ.map Prod.fst = matsLaw (M + v + pad) n ∧
      μ.map (decodeVectorInput (M := M) (v := v) pad) = ν := by
  sorry

end TensorEngine.Programs.OuterRate
