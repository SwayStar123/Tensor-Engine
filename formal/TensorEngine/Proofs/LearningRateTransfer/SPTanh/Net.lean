/- The canonical SP tanh MLP with all three groups trained at one shared learning rate:
   input weights u, hidden matrix A, readout v; a = tanh u, h = A a, F = v · tanh h. -/
import TensorEngine.Proofs.LearningRateTransferSP
import TensorEngine.Proofs.NetLaw.Defs
import TensorEngine.Proofs.Programs.Stability.Defs

open Finset

noncomputable section

namespace TensorEngine.LearningRateTransfer.SPTanh

open Programs Programs.GenX

/-- tanh' = 1 − tanh². -/
abbrev d (x : ℝ) : ℝ := 1 - Real.tanh x ^ 2

/-- Canonical SP parameters. -/
structure Par (n : ℕ) where
  u : Fin n → ℝ
  A : Fin n → Fin n → ℝ
  v : Fin n → ℝ

variable {n : ℕ}

/-- a = tanh u. -/
def feat (θ : Par n) (j : Fin n) : ℝ := Real.tanh (θ.u j)

/-- h = A a. -/
def pre (θ : Par n) (i : Fin n) : ℝ := ∑ j, θ.A i j * feat θ j

/-- F = v · tanh h. -/
def out (θ : Par n) : ℝ := ∑ i, θ.v i * Real.tanh (pre θ i)

/-- p = v ⊙ tanh'(h) = ∂F/∂h. -/
def bpre (θ : Par n) (i : Fin n) : ℝ := θ.v i * d (pre θ i)

/-- b = tanh'(u) ⊙ Aᵀ p = ∂F/∂u. -/
def bin (θ : Par n) (j : Fin n) : ℝ := d (θ.u j) * ∑ i, θ.A i j * bpre θ i

/-- Θ = ‖∇F‖² = ‖tanh h‖² + ‖p‖² ‖a‖² + ‖b‖². -/
def kernel (θ : Par n) : ℝ :=
  ∑ i, Real.tanh (pre θ i) ^ 2 + (∑ i, bpre θ i ^ 2) * (∑ j, feat θ j ^ 2) + ∑ j, bin θ j ^ 2

/-- θ − t ∇F(θ). -/
def disp (t : ℝ) (θ : Par n) : Par n where
  u j := θ.u j - t * bin θ j
  A i j := θ.A i j - t * bpre θ i * feat θ j
  v i := θ.v i - t * Real.tanh (pre θ i)

/-- One squared-loss SGD step, target y, learning rate η on every group. -/
def step (y η : ℝ) (θ : Par n) : Par n := disp (η * (out θ - y)) θ

/-- The residual after T steps. -/
def resid (y η : ℝ) (T : ℕ) (θ : Par n) : ℝ := out ((step y η)^[T] θ) - y

/-- Gaussian SP initialisation from the program's driving law: u = column of block 1, A = block 0 / √n,
    v = column of block 2 / √n (entries N(0, 1), N(0, 1/n), N(0, 1/n)). -/
def init (Ws : Idx 3 n → ℝ) : Par n where
  u := gaussianColumn Ws 1
  A i j := blk Ws 0 i j / Real.sqrt n
  v i := gaussianColumn Ws 2 i / Real.sqrt n

end TensorEngine.LearningRateTransfer.SPTanh
