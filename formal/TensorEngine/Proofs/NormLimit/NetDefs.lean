/- The executed normalised network and its SGD step (definitions; the gradient identities are in `NetGrad.lean`).

   Weights U : n × 2, W : n × n, v : n; input x ∈ ℝ² (the program trains on x0 = (1, 0)). Forward, all through the executed ops:
     h1 = `Ops.linear 1 U x` (`GenX.netH1`), a = act(h1), x1 = `Ops.rmsnormGain ε (γ, ..., γ) a`,
     h2 = `Ops.linear (1/√n) W x1`, f = `Ops.linear (1/n) [v] act(h2)`.
   Backward (the derivatives of ℓ ∘ f, `NetGrad.lean`): δh2 = ℓ'(f) v act'(h2), δx1 = `Ops.linearT (1/√n) W δh2`,
   dA = `Ops.rmsnormGainVjp ε γ δx1 a` (the executed norm backward), ∂L/∂v_i = ℓ'(f) act(h2_i)/n, ∂L/∂W_ij = δh2_i x1_j/(n √n),
   ∂L/∂U_ij = act'(h1_i) dA_i x_j/n. One SGD step: learning rate η n on every weight (μP). -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Ops.Norm
import TensorEngine.Proofs.NormLimit.Defs
import TensorEngine.Proofs.Programs.General.X.MlpDefs

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX

section Net

variable (act dact dl : ℝ → ℝ) (ε γ : ℝ) {n : ℕ}

/-- a = act(h1). -/
def netAN (U : Fin n → Fin 2 → ℝ) (x : Fin 2 → ℝ) : Fin n → ℝ := fun j => act (netH1 U x j)

/-- x1 = the executed RMSNorm with gain γ of a. -/
def netX1 (U : Fin n → Fin 2 → ℝ) (x : Fin 2 → ℝ) : Fin n → ℝ :=
  Ops.rmsnormGain ε (fun _ => γ) (netAN act U x)

/-- h2 = `Ops.linear (1/√n) W x1`. -/
def netH2N (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (x : Fin 2 → ℝ) : Fin n → ℝ :=
  Ops.linear (1 / Real.sqrt n) W (netX1 act ε γ U x)

/-- Output f = `Ops.linear (1/n) [v] act(h2)`. -/
def netOutN (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) : ℝ :=
  Ops.linear (1 / (n : ℝ)) (fun _ : Fin 1 => v) (fun i => act (netH2N act ε γ W U x i)) 0

/-- δh2 = ℓ'(f) v act'(h2) (so ∂L/∂h2 = δh2 / n). -/
def netDelta2N (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) : Fin n → ℝ :=
  fun i => dl (netOutN act ε γ W U v x) * v i * dact (netH2N act ε γ W U x i)

/-- δx1 = `Ops.linearT (1/√n) W δh2` (so ∂L/∂x1 = δx1 / n). -/
def netDx1N (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) : Fin n → ℝ :=
  Ops.linearT (1 / Real.sqrt n) W (netDelta2N act dact dl ε γ W U v x)

/-- dA = the executed norm backward of δx1 (scaled by n): `Ops.rmsnormGainVjp ε γ δx1 a`. -/
def netDAN (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) : Fin n → ℝ :=
  Ops.rmsnormGainVjp ε (fun _ => γ) (netDx1N act dact dl ε γ W U v x) (netAN act U x)

/-- ∂L/∂v_i = ℓ'(f) act(h2_i) / n. -/
def netGradVN (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) : Fin n → ℝ :=
  fun i => dl (netOutN act ε γ W U v x) * (1 / (n : ℝ)) * act (netH2N act ε γ W U x i)

/-- ∂L/∂W_ij = δh2_i x1_j / (n √n). -/
def netGradWN (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) :
    Fin n → Fin n → ℝ :=
  fun i j => 1 / (n : ℝ) * netDelta2N act dact dl ε γ W U v x i * netX1 act ε γ U x j * (1 / Real.sqrt n)

/-- ∂L/∂U_ij = act'(h1_i) dA_i x_j / n. -/
def netGradUN (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) :
    Fin n → Fin 2 → ℝ :=
  fun i j => 1 / (n : ℝ) * (dact (netH1 U x i) * netDAN act dact dl ε γ W U v x i) * x j

variable (η : ℝ)

/-- U after one SGD step (learning rate η n). -/
def netStepUN (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) :
    Fin n → Fin 2 → ℝ :=
  fun i j => U i j - η * n * netGradUN act dact dl ε γ W U v x i j

/-- W after one SGD step (learning rate η n). -/
def netStepWN (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) :
    Fin n → Fin n → ℝ :=
  fun i j => W i j - η * n * netGradWN act dact dl ε γ W U v x i j

/-- v after one SGD step (learning rate η n). -/
def netStepVN (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) : Fin n → ℝ :=
  fun i => v i - η * n * netGradVN act dl ε γ W U v x i

end Net

section State

variable (act dact dl s : ℝ → ℝ) (ε η γ : ℝ) (T : ℕ) {n : ℕ} (Ws : Idx (kN T + 1) n → ℝ)

/-- The executed network's weights after t SGD steps on x0 = (1, 0), starting from the program's arrays:
    U = [g0, 0], W = W_0 (matrix 0), v = g1. -/
def stateN : ℕ → (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)
  | 0 => (fun i => ![RwN act dact dl s η γ T Ws i 0, 0], blk Ws 0, fun i => RwN act dact dl s η γ T Ws i 1)
  | t + 1 => (netStepUN act dact dl ε γ η (stateN t).2.1 (stateN t).1 (stateN t).2.2 ![1, 0],
      netStepWN act dact dl ε γ η (stateN t).2.1 (stateN t).1 (stateN t).2.2 ![1, 0],
      netStepVN act dl ε γ η (stateN t).2.1 (stateN t).1 (stateN t).2.2 ![1, 0])

end State

end TensorEngine.Programs.NormNet
