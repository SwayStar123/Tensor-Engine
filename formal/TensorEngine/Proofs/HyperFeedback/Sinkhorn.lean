/- The executed Sinkhorn mixer is smooth in its logits. -/
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import TensorEngine.OpsReal.Sinkhorn

open Finset

namespace TensorEngine.HyperFeedback

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {n : ℕ} {k : WithTop ℕ∞}

/-- The executed row softmax is the textbook one: the max shift cancels. -/
theorem softmaxRow_eq_exp_div (x : Fin n → ℝ) (j : Fin n) :
    Ops.softmaxRow x j = Real.exp (x j) / ∑ i, Real.exp (x i) := by
  simp only [Ops.softmaxRow, Ops.sumFin_eq_sum, Ops.exp_real, Real.exp_sub, ← Finset.sum_div]
  rw [div_div_div_cancel_right₀ (Real.exp_pos _).ne']

/-- A smooth family with positive entries. -/
private def SmoothPos (k : WithTop ℕ∞) (G : E → Fin n → Fin n → ℝ) : Prop :=
  ContDiff ℝ k G ∧ ∀ x i j, 0 < G x i j

private theorem SmoothPos.entry {G : E → Fin n → Fin n → ℝ} (hG : SmoothPos k G) (i j : Fin n) :
    ContDiff ℝ k fun x => G x i j :=
  contDiff_pi.mp (contDiff_pi.mp hG.1 i) j

private theorem SmoothPos.rows {eps : ℝ} (heps : 0 ≤ eps) {G : E → Fin n → Fin n → ℝ} (hG : SmoothPos k G) :
    SmoothPos k fun x => Ops.sinkhornRows eps (G x) := by
  have hden : ∀ x i, 0 < (∑ m, G x i m) + eps := fun x i =>
    add_pos_of_pos_of_nonneg (Finset.sum_pos (fun m _ => hG.2 x i m) ⟨i, Finset.mem_univ _⟩) heps
  refine ⟨contDiff_pi.mpr fun i => contDiff_pi.mpr fun j => ?_, fun x i j => ?_⟩ <;>
    simp only [Ops.sinkhornRows_apply]
  · exact (hG.entry i j).div ((ContDiff.sum fun m _ => hG.entry i m).add contDiff_const)
      fun x => (hden x i).ne'
  · exact div_pos (hG.2 x i j) (hden x i)

private theorem SmoothPos.cols {eps : ℝ} (heps : 0 ≤ eps) {G : E → Fin n → Fin n → ℝ} (hG : SmoothPos k G) :
    SmoothPos k fun x => Ops.sinkhornCols eps (G x) := by
  have hden : ∀ x j, 0 < (∑ m, G x m j) + eps := fun x j =>
    add_pos_of_pos_of_nonneg (Finset.sum_pos (fun m _ => hG.2 x m j) ⟨j, Finset.mem_univ _⟩) heps
  refine ⟨contDiff_pi.mpr fun i => contDiff_pi.mpr fun j => ?_, fun x i j => ?_⟩ <;>
    simp only [Ops.sinkhornCols_apply]
  · exact (hG.entry i j).div ((ContDiff.sum fun m _ => hG.entry m j).add contDiff_const)
      fun x => (hden x j).ne'
  · exact div_pos (hG.2 x i j) (hden x j)

private theorem SmoothPos.rounds {eps : ℝ} (heps : 0 ≤ eps) (r : ℕ) {G : E → Fin n → Fin n → ℝ}
    (hG : SmoothPos k G) : ContDiff ℝ k fun x => Ops.sinkhornRounds eps r (G x) := by
  induction r generalizing G with
  | zero => exact hG.1
  | succ r ih => exact ih ((hG.rows heps).cols heps)

/-- With `eps ≥ 0`, the executed Sinkhorn `Ops.sinkhorn iters eps` is `C^k` in its logits for every `k`. -/
theorem sinkhorn_contDiff (iters : ℕ) {eps : ℝ} (heps : 0 ≤ eps) :
    ContDiff ℝ k (Ops.sinkhorn (n := n) iters eps) := by
  have hden : ∀ (x : Fin n → Fin n → ℝ) i (j : Fin n), 0 < ∑ m, Real.exp (x i m) := fun x i j =>
    Finset.sum_pos (fun m _ => Real.exp_pos _) ⟨j, Finset.mem_univ _⟩
  have hexp : ∀ i m, ContDiff ℝ k fun x : Fin n → Fin n → ℝ => Real.exp (x i m) := fun i m =>
    Real.contDiff_exp.comp ((contDiff_apply ℝ ℝ m).comp (contDiff_apply ℝ (Fin n → ℝ) i))
  have hsoft : SmoothPos k (Ops.sinkhornSoftmax (n := n) eps) := by
    refine ⟨contDiff_pi.mpr fun i => contDiff_pi.mpr fun j => ?_, fun x i j => ?_⟩ <;>
      simp only [Ops.sinkhornSoftmax, softmaxRow_eq_exp_div]
    · exact ((hexp i j).div (ContDiff.sum fun m _ => hexp i m) fun x => (hden x i j).ne').add
        contDiff_const
    · exact add_pos_of_pos_of_nonneg (div_pos (Real.exp_pos _) (hden x i j)) heps
  exact (hsoft.cols heps).rounds heps (iters - 1)

end TensorEngine.HyperFeedback
