/- The executed output and the initialization event behind the finite-width first-order expansion in the learning rate. -/
import TensorEngine.Proofs.NetLaw.Transport
import TensorEngine.Proofs.Programs.Stability.Defs

noncomputable section

namespace TensorEngine.LearningRateTransfer.Expansion

open Programs Programs.GenX Programs.Stab

/-- The executed parameters (U, W, v). -/
abbrev Params (n : ℕ) := (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)

/-- The executed output f_t after t squared-loss SGD steps on x = (1, 0) with learning rate η. -/
def sgdOut (y η : ℝ) (t : ℕ) {n : ℕ} (θ : Params n) : ℝ :=
  netOut Real.tanh (sgdRun Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) η θ t).2.1
    (sgdRun Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) η θ t).1
    (sgdRun Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) η θ t).2.2 ![1, 0]

/-- Normalized fourth power sum. -/
def m4 {n : ℕ} (x : Fin n → ℝ) : ℝ := (∑ i, x i ^ 4) / n

/-- The initial backprop signal at the first layer, without the loss derivative. -/
def initBackprop {n : ℕ} (θ : Params n) : Fin n → ℝ :=
  netDx1 Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun _ => 1) θ.2.1 θ.1 θ.2.2 ![1, 0]

/-- Operator norm of W/√n at most 8, readout fourth moment at most 16, backprop fourth moment at most M. -/
def GoodInit (M : ℝ) {n : ℕ} (θ : Params n) : Prop :=
  OpNormLe (fun i j => θ.2.1 i j / Real.sqrt n) 8 ∧ m4 θ.2.2 ≤ 16 ∧ m4 (initBackprop θ) ≤ M

end TensorEngine.LearningRateTransfer.Expansion
