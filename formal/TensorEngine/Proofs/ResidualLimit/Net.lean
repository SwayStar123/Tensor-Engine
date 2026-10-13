/- The executed residual network and its SGD step.

   Weights: embedding vector u : n (the embedding U x of the fixed unit input), blocks W_0, ..., W_(L-1) : n × n
   (`W : ℕ → matrix`, only l < L used), readout v : n. Forward (executed ops): x_0 = u, x_(l+1) = `Ops.residualAdd` x_l
   (`Ops.linear` (1/√n) W_l (act x_l)) c, output f = `Ops.linear` (1/n) [v] x_L = ⟨v, x_L⟩/n, loss ℓ(f).
   Backward (the derivatives of ℓ ∘ f, proved in `Grad.lean`): δ_L = ℓ'(f) v, δ_l = δ_(l+1) + c act'(x_l) ⊙
   `Ops.linearT` (1/√n) W_l δ_(l+1) (so ∂L/∂x_l = δ_l/n); gradients ∂L/∂u = δ_0/n, ∂L/∂W_l,ij = c δ_(l+1),i act(x_l,j)/(n √n),
   ∂L/∂v = ℓ'(f) x_L/n. One SGD step: learning rate η n on every weight (η_u, η_W, η_v per group). -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.OpsReal.Elementwise

noncomputable section

namespace TensorEngine.Programs.ResNet

section Net

variable (act dact dl : ℝ → ℝ) (c : ℝ) (L : ℕ) {n : ℕ}

/-- One residual block as executed: x ↦ `Ops.residualAdd` x (`Ops.linear` (1/√n) W (act x)) c. -/
def blockMap (W : Fin n → Fin n → ℝ) (x : Fin n → ℝ) : Fin n → ℝ :=
  fun i => Ops.residualAdd (x i) (Ops.linear (1 / Real.sqrt n) W (fun j => act (x j)) i) c

/-- The stream x_l. -/
def netX (W : ℕ → Fin n → Fin n → ℝ) (u : Fin n → ℝ) : ℕ → Fin n → ℝ
  | 0 => u
  | l + 1 => blockMap act c (W l) (netX W u l)

/-- The output f = `Ops.linear` (1/n) [v] x_L. -/
def netOut (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ) : ℝ :=
  Ops.linear (1 / (n : ℝ)) (fun _ : Fin 1 => v) (netX act c W u L) 0

/-- The backprop signals scaled by n: netDk k = δ_(L-k): δ_L = ℓ'(f) v, δ_l = δ_(l+1) + c act'(x_l) ⊙ (W_lᵀ δ_(l+1)/√n). -/
def netDk (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ) : ℕ → Fin n → ℝ
  | 0 => fun i => dl (netOut act c L W u v) * v i
  | k + 1 => fun i => netDk W u v k i + c * dact (netX act c W u (L - (k + 1)) i)
      * Ops.linearT (1 / Real.sqrt n) (W (L - (k + 1))) (netDk W u v k) i

/-- ∂L/∂u_i = δ_0,i / n. -/
def gradU (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ) (i : Fin n) : ℝ :=
  1 / (n : ℝ) * netDk act dact dl c L W u v L i

/-- ∂L/∂W_l,ij = c δ_(l+1),i act(x_l,j) / (n √n). -/
def gradW (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ) (l : ℕ) (i j : Fin n) : ℝ :=
  1 / (n : ℝ) * c * netDk act dact dl c L W u v (L - (l + 1)) i * act (netX act c W u l j) * (1 / Real.sqrt n)

/-- ∂L/∂v_i = ℓ'(f) x_L,i / n. -/
def gradV (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ) (i : Fin n) : ℝ :=
  dl (netOut act c L W u v) * (1 / (n : ℝ)) * netX act c W u L i

variable (ηu ηW ηv : ℝ)

/-- The weights after one SGD step (learning rates η n per group). -/
def netStep (st : (Fin n → ℝ) × (ℕ → Fin n → Fin n → ℝ) × (Fin n → ℝ)) :
    (Fin n → ℝ) × (ℕ → Fin n → Fin n → ℝ) × (Fin n → ℝ) :=
  (fun i => st.1 i - ηu * n * gradU act dact dl c L st.2.1 st.1 st.2.2 i,
   fun l i j => st.2.1 l i j - ηW * n * gradW act dact dl c L st.2.1 st.1 st.2.2 l i j,
   fun i => st.2.2 i - ηv * n * gradV act dl c L st.2.1 st.1 st.2.2 i)

end Net

end TensorEngine.Programs.ResNet
