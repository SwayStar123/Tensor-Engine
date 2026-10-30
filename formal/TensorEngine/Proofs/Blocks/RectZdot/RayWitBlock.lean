/- The limit object of `class_ray_transfer'` for the witness (`class_ray_witness_block'`): the class-1 limit of the
   block program of `rayP` at exact sizes d is d_0 / d_1. At the exact sizes n_c(N) = d_c N the class average of the
   executed program converges to the block limit (`class_ray_transfer'`) and to d_0 / d_1 (`class_ray_witness'`), and
   limits in probability are unique. -/
import TensorEngine.Proofs.Blocks.RectZdot.RayTransfer
import TensorEngine.Proofs.Blocks.RectZdot.RayWit2

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

lemma rayP_lip : ∀ k, ∃ L : NNReal, LipschitzWith L (rayP.φ k) := by
  intro k
  by_cases hk : k = 0
  · exact ⟨0, by simp [rayP, hk]⟩
  · have hk' : 0 < k := Nat.pos_of_ne_zero hk
    exact ⟨1, by simpa [rayP, hk, hk'] using LipschitzWith.eval (α := fun _ : Fin k => ℝ) (⟨0, hk'⟩ : Fin k)⟩

instance (P : CSpec) (n : Fin P.C → ℕ) : IsProbabilityMeasure (cLaw P n) := by
  unfold cLaw
  infer_instance

/-- The limit object of `class_ray_transfer` for the witness: the block program of `rayP` at exact block sizes d has
    the class-1 limit d_0 / d_1. -/
theorem class_ray_witness_block' (d : Fin rayP.C → ℕ) (hd : ∀ c, 0 < d c) {D : ℕ} (hD : 0 < D)
    (hdD : ∀ c, d c ≤ D) :
    blockLimit (toBlock rayP d hD hdD) 2 (classTest rayP d hdD 1 (fun r : Fin 2 → ℝ => r 1)) = (d 0 : ℝ) / d 1 := by
  have hf : PseudoLipschitz (fun r : Fin 2 → ℝ => r 1) 1 1 := by
    simpa using PLx.mono (pl_coord (1 : Fin 2)) (Nat.zero_le 1)
  have h1 := class_ray_transfer' rayP d hD hdD hd rayP_lip (fun N c => N * d c) id tendsto_id
    (fun c => by
      refine tendsto_const_nhds.congr' ?_
      filter_upwards [eventually_gt_atTop 0] with N hN
      simp [mul_comm])
    2 1 (fun r => r 1) 1 hf
  have h2 := (class_ray_witness' (fun N c => N * d c) (fun c => (d c : ℝ)) (fun c => by exact_mod_cast hd c)
    (fun c => by
      refine tendsto_const_nhds.congr' ?_
      filter_upwards [eventually_gt_atTop 0] with N hN
      have : (N : ℝ) ≠ 0 := by exact_mod_cast hN.ne'
      push_cast
      field_simp)).2
  exact prob_limit_unique (fun N => cLaw rayP (fun c => N * d c))
    (fun N W => cAvg rayP (fun c => N * d c) W 2 1 (fun r => r 1)) h1 h2

end TensorEngine.Blocks
