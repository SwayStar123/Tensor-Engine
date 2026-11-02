/- The normalized squared norm of a Gaussian readout column converges to one. -/
import TensorEngine.Proofs.NetLaw.Lemmas
import TensorEngine.Proofs.Programs.Stability.Defs

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Stab

/-- The normalized squared norm of a fresh Gaussian readout converges to one. -/
theorem gaussianColumn_ms_limit {M : ℕ} (w : Fin M) :
    CvP (matsLaw M) (fun _ Ws => ms (gaussianColumn Ws w)) 1 := by
  have hp : MemLp (fun x : ℝ => x ^ 2) 2 (gaussianReal 0 1) := by
    apply (memLp_two_iff_integrable_sq (by fun_prop)).2
    exact (Limits.integrable_abs_pow_gaussian 4 1).congr (ae_of_all _ fun x => by
      dsimp only
      rw [show 4 = 2 * 2 from rfl, pow_mul, sq_abs])
  have hi : (∫ x : ℝ, x ^ 2 ∂gaussianReal 0 1) = 1 := Limits.gaussAvg_sq 1
  have h := CvP.pi_mean (gaussianReal 0 1) hp
  rw [hi] at h
  intro ε hε
  refine (h ε hε).congr fun n => ?_
  have hm : MeasurableSet {x : Fin n → ℝ | ε ≤ |(∑ i, x i ^ 2) / n - 1|} := by
    measurability
  change stdPi n {x : Fin n → ℝ | ε ≤ |(∑ i, x i ^ 2) / n - 1|} = _
  rw [← matsLaw_map_gaussianColumn w, Measure.map_apply (measurable_gaussianColumn w) hm]
  rfl

end TensorEngine.Programs.GenX

#print axioms TensorEngine.Programs.GenX.gaussianColumn_ms_limit
