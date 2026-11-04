/- The backward contraction sum of the alpha = 1/2 second-step lower bound. -/
import TensorEngine.Proofs.BlockDepthTwo.Causal

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Finset Programs

variable {n L : ℕ}

/-- Backward contractions of the later blocks against one block's Gram direction. -/
def backCorrSum (c : ℝ) (u : Vec n) (W : Idx (2 * L) n → ℝ) (l : ℕ) : ℝ :=
  ∑ k ∈ Finset.Ico (l + 1) L, |corr (gaussA W k) (gaussB W k)
    (mv (gaussB W l) (mv (trans (gaussB W l)) u)) (downstream c L (gaussA W) (gaussB W) u k)|

/-- Backward contractions of every block against the fixed input direction. -/
def uBackCorrSum (c : ℝ) (u : Vec n) (W : Idx (2 * L) n → ℝ) : ℝ :=
  ∑ k ∈ Finset.range L, |corr (gaussA W k) (gaussB W k) u (downstream c L (gaussA W) (gaussB W) u k)|

end TensorEngine.BlockDepthTwo
