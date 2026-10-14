/- The nondegeneracy hypothesis of `noAtom_sgd` cannot be dropped (area TrainingNoAtom).

   d = 1, B = 1, ξ_0 = 1, relu (α = 1, β = 0), η ≠ 0, loss gradients θ_0 = 1/η, θ_1 = −1/η: at step 0 the pattern
   {0} has η² |w|² = η² θ_0² = 1 (the nondegeneracy condition fails), and after two steps the pre-activation
   vanishes identically on the open set {u_0 > 0, v_0 < u_0}: u_1 = u_0 − v_0, v_1 = v_0 − u_0, u_2 = u_1 + v_1 = 0. -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainingNoAtom.Measure
import TensorEngine.Proofs.TrainingNoAtom.State

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.TrainNoAtom

open Training

/-- The degenerate loss gradients θ_0 = 1/η, θ_1 = −1/η, 0 afterwards. -/
def thetaBad (η : ℝ) (p : ℕ) : ℝ := if p = 0 then 1 / η else if p = 1 then -1 / η else 0

/-- On {u_0 > 0, v_0 < u_0} the pre-activation after two steps is exactly 0. -/
lemma preact_two_zero {η : ℝ} (hη : η ≠ 0) (r : Fin 2 → ℝ) (h0 : 0 < r 0) (h1 : r 1 < r 0) :
    hu (rsB (twoSlope 1 0) (slope 1 0) η 1 (fun _ => fun _ : Fin 1 => (1 : ℝ)) 2 (thetaBad η) r).1
      (fun _ => 1) = 0 := by
  have hu0 : (Fin.init r : Fin 1 → ℝ) 0 = r 0 := rfl
  have hv0 : vrow r = r 1 := rfl
  simp [rsB, thetaBad, hu, slope, twoSlope, hu0, hv0, h0, h1, hη]
  field_simp
  ring

/-- **The atom exists**: under the degenerate gradients the zero set has positive Gaussian measure. -/
theorem atom_of_degenerate {η : ℝ} (hη : η ≠ 0) :
    stdPi (1 + 1) {r | hu (rsB (twoSlope 1 0) (slope 1 0) η 1 (fun _ => fun _ : Fin 1 => (1 : ℝ)) 2 (thetaBad η) r).1
      (fun _ => 1) = 0} ≠ 0 := by
  intro h0
  set S : Set (Fin 2 → ℝ) := {r | 0 < r 0 ∧ r 1 < r 0} with hS
  have hopen : IsOpen S :=
    (isOpen_lt continuous_const (continuous_apply 0)).inter (isOpen_lt (continuous_apply 1) (continuous_apply 0))
  have hne : S.Nonempty := ⟨![1, 0], by simp [hS]⟩
  have hpos : 0 < (volume : Measure (Fin 2 → ℝ)) S := hopen.measure_pos volume hne
  have hsub : S ⊆ {r | hu (rsB (twoSlope 1 0) (slope 1 0) η 1 (fun _ => fun _ : Fin 1 => (1 : ℝ)) 2 (thetaBad η) r).1
      (fun _ => 1) = 0} := fun r hr => preact_two_zero hη r hr.1 hr.2
  have hv : (volume : Measure (Fin 2 → ℝ)) S = 0 := (stdPi_ac 2).2 (measure_mono_null hsub h0)
  exact hpos.ne' hv

/-- The nondegeneracy inequality fails at step 0 for the all-active pattern (η² θ_0² ξ² = 1 = B² d). -/
theorem nonDeg_fails {η : ℝ} (hη : η ≠ 0) :
    ∃ c : ℕ → ℝ, (∀ b < 1, c b = 1 ∨ c b = 0) ∧
      η ^ 2 * ∑ j : Fin 1, (∑ b ∈ Finset.range 1, thetaBad η (0 * 1 + b) * c b * (fun _ : Fin 1 => (1 : ℝ)) j) ^ 2
        = ((1 : ℕ) : ℝ) ^ 2 * ((1 : ℕ) : ℝ) := by
  refine ⟨fun _ => 1, fun b _ => Or.inl rfl, ?_⟩
  simp [thetaBad]
  field_simp

end TensorEngine.Programs.TrainNoAtom
