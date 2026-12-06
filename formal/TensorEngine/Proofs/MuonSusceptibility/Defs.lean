import Mathlib.Algebra.Polynomial.AlgebraMap
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.Matrix.MeasurableSpace
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import TensorEngine.OpsReal.Updates

open Matrix MeasureTheory Polynomial

namespace TensorEngine.MuonSusceptibility

noncomputable section

/-- The shipped quintic divided by its linear factor. -/
def quotient (t : ℝ) : ℝ := Ops.nsA + Ops.nsB * t ^ 2 + Ops.nsC * t ^ 4

def quintic (t : ℝ) : ℝ := t * quotient t

/-- The single-step multiplier on the Gram variable. -/
def gramQ : ℝ[X] := C Ops.nsA + C Ops.nsB * X + C Ops.nsC * X ^ 2

/-- Right Gram multiplier after iterating on the normalized input. -/
def gramFactor : ℕ → ℝ[X]
  | 0 => 1
  | k + 1 => gramFactor k * gramQ.comp (X * gramFactor k ^ 2)

def frobPair {m n : ℕ} (X Y : Matrix (Fin m) (Fin n) ℝ) : ℝ := (Xᵀ * Y).trace

def denominator {m n : ℕ} (ε : ℝ) (X : Matrix (Fin m) (Fin n) ℝ) : ℝ :=
  Real.sqrt (frobPair X X) + ε

abbrev readout {m n : ℕ} (k : ℕ) (ε : ℝ) (X : Matrix (Fin m) (Fin n) ℝ) :
    Matrix (Fin m) (Fin n) ℝ := Matrix.of (Ops.orthogonalise k ε X)

def secondMoment {s a b : ℕ} (w : Fin s → ℝ) (x : Fin s → Fin a → ℝ) (y : Fin s → Fin b → ℝ) :
    Matrix (Fin a) (Fin b) ℝ :=
  Matrix.of fun i j => ∑ ω, w ω * x ω i * y ω j

def signs {m n : ℕ} (s : Fin m → ℝ) (t : Fin n → ℝ) (X : Matrix (Fin m) (Fin n) ℝ) :
    Matrix (Fin m) (Fin n) ℝ := Matrix.of fun i j => s i * X i j * t j

def permute {m n : ℕ} (π : Equiv.Perm (Fin m)) (τ : Equiv.Perm (Fin n))
    (X : Matrix (Fin m) (Fin n) ℝ) : Matrix (Fin m) (Fin n) ℝ :=
  Matrix.of fun i j => X (π i) (τ j)

def IsSign {n : ℕ} (s : Fin n → ℝ) : Prop := ∀ i, s i = 1 ∨ s i = -1

/-- Separate sign changes and relabelings generate the left/right signed-permutation actions. -/
def SignedInvariant {m n : ℕ} (μ : Measure (Matrix (Fin m) (Fin n) ℝ)) : Prop :=
  (∀ s t, IsSign s → IsSign t → Measure.map (signs s t) μ = μ) ∧
  (∀ π τ, Measure.map (permute π τ) μ = μ)

/-- The Gaussian score formula, isolated from the differentiation under the integral. -/
def SteinIdentity {m n : ℕ} (μ : Measure (Matrix (Fin m) (Fin n) ℝ))
    (T : Matrix (Fin m) (Fin n) ℝ → Matrix (Fin m) (Fin n) ℝ)
    (σ : ℝ) (J : Matrix (Fin m) (Fin n) ℝ →ₗ[ℝ] Matrix (Fin m) (Fin n) ℝ) : Prop :=
  ∀ H i j, J H i j = (∫ X, T X i j * frobPair X H ∂μ) / σ ^ 2

end

end TensorEngine.MuonSusceptibility
