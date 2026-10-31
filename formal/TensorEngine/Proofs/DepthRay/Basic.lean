/- Mean-square facts of the RMS-normalised output, shared by the DepthRay modules. -/
import TensorEngine.OpsReal.Elementwise
import TensorEngine.Proofs.Programs.Stability.Basic

noncomputable section

namespace TensorEngine.DepthRay

open Programs

variable {n : ℕ}

lemma ms_rmsnorm {ε : ℝ} (hε : 0 ≤ ε) (x : Fin n → ℝ) :
    Stab.ms (Ops.rmsnorm ε x) = Stab.ms x / (Stab.ms x + ε) := by
  have h0 : 0 ≤ Stab.ms x + ε := add_nonneg (Stab.ms_nonneg x) hε
  have e : ∀ i, Ops.rmsnorm ε x i = x i / Real.sqrt (Stab.ms x + ε) := fun i => by
    rw [Ops.rmsnorm_apply, Ops.meanSquare_eq]
    rfl
  have h1 : Stab.ms (Ops.rmsnorm ε x) = (∑ i, x i ^ 2 / (Stab.ms x + ε)) / n := by
    show (∑ i, Ops.rmsnorm ε x i ^ 2) / n = _
    simp only [e, div_pow, Real.sq_sqrt h0]
  rw [h1, ← Finset.sum_div, div_div, mul_comm, ← div_div]
  rfl

lemma ms_rmsnorm_le_one {ε : ℝ} (hε : 0 ≤ ε) (x : Fin n → ℝ) : Stab.ms (Ops.rmsnorm ε x) ≤ 1 := by
  rw [ms_rmsnorm hε]
  exact div_le_one_of_le₀ (by linarith) (add_nonneg (Stab.ms_nonneg x) hε)

end TensorEngine.DepthRay
