/- Mean-square facts of the RMS-normalised output in the `Stab.ms` form, shared by the DepthRay modules. -/
import TensorEngine.Proofs.Programs.Stability.Defs
import TensorEngine.Proofs.TrainedDeep.Basic

noncomputable section

namespace TensorEngine.DepthRay

open Programs

variable {n : ℕ}

lemma ms_eq (x : Fin n → ℝ) : Stab.ms x = Rules.TrainedDeep.ms n x := by
  simp [Stab.ms, Rules.TrainedDeep.ms, Ops.meanSquare_eq]

lemma ms_rmsnorm {ε : ℝ} (hε : 0 ≤ ε) (x : Fin n → ℝ) :
    Stab.ms (Ops.rmsnorm ε x) = Stab.ms x / (Stab.ms x + ε) := by
  simp only [ms_eq, Rules.TrainedDeep.ms_rmsnorm n ε hε]

lemma ms_rmsnorm_le_one {ε : ℝ} (hε : 0 ≤ ε) (x : Fin n → ℝ) : Stab.ms (Ops.rmsnorm ε x) ≤ 1 :=
  (ms_eq _).trans_le (Rules.TrainedDeep.ms_rmsnorm_le n ε hε x)

end TensorEngine.DepthRay
