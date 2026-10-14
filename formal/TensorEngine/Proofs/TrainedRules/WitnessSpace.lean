/- Non-vacuity witness, part 1: a probability space of independent standard Gaussians indexed by a finite type, with
   the facts the trained theorems read about it: the coordinates are measurable, standard Gaussian, independent, in
   L², and any two functions that depend on disjoint sets of coordinates are independent. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FunProp
import TensorEngine.Proofs.ElementwiseBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained.Witness

variable {ι : Type} [Fintype ι] [DecidableEq ι]

/-- The Gaussian product measure on ι → ℝ. -/
noncomputable def gaussPi (ι : Type) [Fintype ι] : Measure (ι → ℝ) := Measure.pi fun _ : ι => gaussianReal 0 1

instance : IsProbabilityMeasure (gaussPi ι) := by unfold gaussPi; infer_instance

theorem hasLaw_coord (k : ι) : HasLaw (fun a : ι → ℝ => a k) (gaussianReal 0 1) (gaussPi ι) :=
  (measurePreserving_eval (fun _ : ι => gaussianReal 0 1) k).hasLaw

theorem iIndep_coord : iIndepFun (fun (k : ι) (a : ι → ℝ) => a k) (gaussPi ι) :=
  iIndepFun_pi (μ := fun _ : ι => gaussianReal 0 1) (X := fun _ => id) (fun _ => aemeasurable_id)

theorem memLp_coord (k : ι) : MemLp (fun a : ι → ℝ => a k) 2 (gaussPi ι) := by
  have h := memLp_id_gaussianReal (μ := 0) (v := 1) 2
  have := (memLp_map_measure_iff (aestronglyMeasurable_id) (hasLaw_coord (ι := ι) k).aemeasurable).1
    (by rw [(hasLaw_coord (ι := ι) k).map_eq]; simpa using h)
  simpa [Function.comp_def] using this

theorem integral_coord (k : ι) : ∫ a, a k ∂(gaussPi ι) = 0 := by
  rw [(hasLaw_coord (ι := ι) k).integral_eq, integral_id_gaussianReal]

theorem integral_coord_sq (k : ι) : ∫ a, (a k) ^ 2 ∂(gaussPi ι) = 1 := by
  have h : ∫ a : ι → ℝ, (a k) ^ 2 ∂(gaussPi ι) = ∫ x : ℝ, x ^ 2 ∂(gaussianReal 0 1) :=
    (hasLaw_coord (ι := ι) k).integral_comp (f := fun x : ℝ => x ^ 2) (by fun_prop)
  rw [h]
  have := integral_sq_gaussianReal_zero 1
  simpa using this

theorem integral_coord_mul {k k' : ι} (h : k ≠ k') : ∫ a, a k * a k' ∂(gaussPi ι) = 0 := by
  have hind : IndepFun (fun a : ι → ℝ => a k) (fun a : ι → ℝ => a k') (gaussPi ι) :=
    iIndep_coord.indepFun h
  have h2 := hind.integral_mul_eq_mul_integral (memLp_coord k).aestronglyMeasurable
    (memLp_coord k').aestronglyMeasurable
  rw [integral_coord, zero_mul] at h2
  exact h2

/-- Functions of the coordinates in S and of the coordinates in a disjoint T are independent. -/
theorem indep_of_depends_on (S T : Finset ι) (hST : Disjoint S T) {α β : Type} [MeasurableSpace α]
    [MeasurableSpace β] (φ : (ι → ℝ) → α) (ψ : (ι → ℝ) → β) (hφm : Measurable φ) (hψm : Measurable ψ)
    (hφ : ∀ a a' : ι → ℝ, (∀ s ∈ S, a s = a' s) → φ a = φ a')
    (hψ : ∀ a a' : ι → ℝ, (∀ s ∈ T, a s = a' s) → ψ a = ψ a') : IndepFun φ ψ (gaussPi ι) := by
  have hI := iIndepFun.indepFun_finset S T hST (iIndep_coord (ι := ι)) (fun k => measurable_pi_apply k)
  let extS : (S → ℝ) → (ι → ℝ) := fun y t => if h : t ∈ S then y ⟨t, h⟩ else 0
  let extT : (T → ℝ) → (ι → ℝ) := fun y t => if h : t ∈ T then y ⟨t, h⟩ else 0
  have mS : Measurable extS := by
    refine measurable_pi_iff.2 fun t => ?_
    by_cases h : t ∈ S
    · simpa [extS, h] using measurable_pi_apply (⟨t, h⟩ : S)
    · simp [extS, h]
  have mT : Measurable extT := by
    refine measurable_pi_iff.2 fun t => ?_
    by_cases h : t ∈ T
    · simpa [extT, h] using measurable_pi_apply (⟨t, h⟩ : T)
    · simp [extT, h]
  have := hI.comp (hφm.comp mS) (hψm.comp mT)
  have e1 : ((φ ∘ extS) ∘ fun a (i : S) => (fun (k : ι) (a : ι → ℝ) => a k) i a) = φ :=
    funext fun a => hφ _ _ (fun s hs => by simp [extS, hs])
  have e2 : ((ψ ∘ extT) ∘ fun a (i : T) => (fun (k : ι) (a : ι → ℝ) => a k) i a) = ψ :=
    funext fun a => hψ _ _ (fun s hs => by simp [extT, hs])
  rw [e1, e2] at this
  exact this

end TensorEngine.Rules.Trained.Witness
