/- The exact finite-horizon execution underlying the all-trained block program.  This does not
   assert a width limit: from the second step onward that limit still needs rank stability for
   matrix inputs which depend nonlinearly on empirical moments. -/
import TensorEngine.Proofs.Blocks.TrainGrad

noncomputable section

namespace TensorEngine.Blocks

/-- Repeated execution of the existing all-parameter SGD step. -/
def aRunAll {S dh m : ℕ} (τ η : ℝ) (ys : Fin S → ℝ) : ℕ → TWA S (m * dh) → TWA S (m * dh)
  | 0, W => W
  | t + 1, W => aStep S dh m τ η ys (aRunAll τ η ys t W)

@[simp]
lemma aRunAll_zero {S dh m : ℕ} (τ η : ℝ) (ys : Fin S → ℝ) (W : TWA S (m * dh)) :
    aRunAll τ η ys 0 W = W := rfl

@[simp]
lemma aRunAll_succ {S dh m : ℕ} (τ η : ℝ) (ys : Fin S → ℝ) (t : ℕ) (W : TWA S (m * dh)) :
    aRunAll τ η ys (t + 1) W = aStep S dh m τ η ys (aRunAll τ η ys t W) := rfl

/-- Every transition of `aRunAll`, including transitions after the first, uses the exact
    directional derivative of the executed loss at the current trained state. -/
theorem aRunAll_step_grad {S dh m : ℕ} (τ η : ℝ) (ys : Fin S → ℝ) (t : ℕ)
    (W D : TWA S (m * dh)) :
    HasDerivAt
      (fun s => lossA τ ys ((aRunAll τ η ys t W).line D s))
      (gradDotA τ ys (aRunAll τ η ys t W) D) 0 := by
  exact aStep_grad (τ := τ) (ys := ys) (aRunAll τ η ys t W) D

end TensorEngine.Blocks
