/- The canonical SP MLP with all three groups trained at one shared learning rate:
   input weights u, hidden matrix A, readout v; a = φ u, h = A a, F = v · φ h. -/
import TensorEngine.Proofs.NetLaw.Defs

open Finset

noncomputable section

namespace TensorEngine.LearningRateTransfer.SPNet

variable {φ d : ℝ → ℝ}

open Programs Programs.GenX

/-- Canonical SP parameters. -/
structure Par (n : ℕ) where
  u : Fin n → ℝ
  A : Fin n → Fin n → ℝ
  v : Fin n → ℝ

variable {n : ℕ}

/-- a = φ u. -/
def feat (φ : ℝ → ℝ) (θ : Par n) (j : Fin n) : ℝ := φ (θ.u j)

/-- h = A a. -/
def pre (φ : ℝ → ℝ) (θ : Par n) (i : Fin n) : ℝ := ∑ j, θ.A i j * feat φ θ j

/-- F = v · φ h. -/
def out (φ : ℝ → ℝ) (θ : Par n) : ℝ := ∑ i, θ.v i * φ (pre φ θ i)

/-- p = v ⊙ φ'(h) = ∂F/∂h. -/
def bpre (φ d : ℝ → ℝ) (θ : Par n) (i : Fin n) : ℝ := θ.v i * d (pre φ θ i)

/-- b = φ'(u) ⊙ Aᵀ p = ∂F/∂u. -/
def bin (φ d : ℝ → ℝ) (θ : Par n) (j : Fin n) : ℝ := d (θ.u j) * ∑ i, θ.A i j * bpre φ d θ i

/-- Θ = ‖∇F‖² = ‖φ h‖² + ‖p‖² ‖a‖² + ‖b‖². -/
def kernel (φ d : ℝ → ℝ) (θ : Par n) : ℝ :=
  ∑ i, φ (pre φ θ i) ^ 2 + (∑ i, bpre φ d θ i ^ 2) * (∑ j, feat φ θ j ^ 2) + ∑ j, bin φ d θ j ^ 2

/-- θ − t ∇F(θ). -/
def disp (φ d : ℝ → ℝ) (t : ℝ) (θ : Par n) : Par n where
  u j := θ.u j - t * bin φ d θ j
  A i j := θ.A i j - t * bpre φ d θ i * feat φ θ j
  v i := θ.v i - t * φ (pre φ θ i)

/-- One squared-loss SGD step, target y, learning rate η on every group. -/
def step (φ d : ℝ → ℝ) (y η : ℝ) (θ : Par n) : Par n := disp φ d (η * (out φ θ - y)) θ

/-- The residual after T steps. -/
def resid (φ d : ℝ → ℝ) (y η : ℝ) (T : ℕ) (θ : Par n) : ℝ := out φ ((step φ d y η)^[T] θ) - y

/-- Gaussian SP initialisation from the program's driving law: u = column of block 1, A = block 0 / √n,
    v = column of block 2 / √n (entries N(0, 1), N(0, 1/n), N(0, 1/n)). -/
def init (Ws : Idx 3 n → ℝ) : Par n where
  u := gaussianColumn Ws 1
  A i j := blk Ws 0 i j / Real.sqrt n
  v i := gaussianColumn Ws 2 i / Real.sqrt n

end TensorEngine.LearningRateTransfer.SPNet
