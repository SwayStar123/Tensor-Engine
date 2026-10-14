/- Area Updates's executable ops (`TensorEngine/Ops/Updates.lean`) over ℝ: bridge lemmas from their fold forms to
   Mathlib's, used by `TensorEngine/Proofs/Updates.lean`. The Newton-Schulz pieces become Mathlib matrix
   algebra; the ops take and return functions `Fin p → Fin q → ℝ`, converted to and from
   `Matrix (Fin p) (Fin q) ℝ` with `Matrix.of` / `Matrix.of.symm` (identities, so that every term is
   type-correct without unfolding `Matrix`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.LinearAlgebra.Matrix.BilinearForm
import Mathlib.Basic.Real.Basic
import TensorEngine.Ops.Updates
import TensorEngine.OpsReal

open Finset

namespace TensorEngine.Ops

/-- The Newton-Schulz step as a matrix expression: a X + (b X Xᵀ + (c X Xᵀ)(X Xᵀ)) X. -/
def nsStepMatrix {p q : ℕ} (a b c : ℝ) (X : Matrix (Fin p) (Fin q) ℝ) : Matrix (Fin p) (Fin q) ℝ :=
  a • X + (b • (X * X.transpose) + (c • (X * X.transpose)) * (X * X.transpose)) * X

theorem nsFrob_eq {p q : ℕ} (g : Fin p → Fin q → ℝ) :
    nsFrob g = Real.sqrt (∑ i, ∑ j, g i j ^ 2) := by
  simp [nsFrob, sumFin_eq_sum, sq]

theorem of_nsTranspose {p q : ℕ} (x : Fin p → Fin q → ℝ) :
    Matrix.of (nsTranspose x) = (Matrix.of x).transpose := rfl

theorem nsStep_get {p q : ℕ} (a b c : ℝ) (x : Fin p → Fin q → ℝ) :
    Matrix.of (nsStep a b c x).get = nsStepMatrix a b c (Matrix.of x) := by
  ext i j
  simp only [nsStep, Stored.get_ofFn, nsMatmul, nsTranspose, nsStepMatrix, Matrix.of_apply, Matrix.add_apply,
    Matrix.smul_apply, smul_eq_mul, Matrix.mul_apply, Matrix.transpose_apply, sumFin_eq_sum]

theorem nsIter_get {p q : ℕ} (a b c : ℝ) (k : ℕ) (x : Stored ℝ p q) :
    Matrix.of (nsIter a b c k x).get = (nsStepMatrix a b c)^[k] (Matrix.of x.get) := by
  induction k generalizing x with
  | zero => rfl
  | succ k ih => rw [nsIter, ih, nsStep_get, Function.iterate_succ_apply]

/-- `orthogonalise` over ℝ: normalise by the Frobenius norm plus eps, then iterate the matrix step (on the
    transpose if rows > cols). -/
theorem orthogonalise_eq {m n : ℕ} (steps : ℕ) (eps : ℝ) (g : Fin m → Fin n → ℝ) :
    Matrix.of (orthogonalise steps eps g) =
      if n < m then ((nsStepMatrix nsA nsB nsC)^[steps]
          ((Real.sqrt (∑ i, ∑ j, g i j ^ 2) + eps)⁻¹ • Matrix.of g).transpose).transpose
      else (nsStepMatrix nsA nsB nsC)^[steps] ((Real.sqrt (∑ i, ∑ j, g i j ^ 2) + eps)⁻¹ • Matrix.of g) := by
  have hx : Matrix.of (fun i j => g i j / (nsFrob g + eps))
      = (Real.sqrt (∑ i, ∑ j, g i j ^ 2) + eps)⁻¹ • Matrix.of g := by
    rw [nsFrob_eq]
    ext i j
    simp [div_eq_inv_mul]
  unfold orthogonalise orthogonaliseStored
  dsimp only
  split_ifs with h
  · simp only [Stored.get_ofFn]
    rw [of_nsTranspose, nsIter_get, Stored.get_ofFn, of_nsTranspose, hx]
  · simp only [Stored.get_ofFn]
    rw [nsIter_get, Stored.get_ofFn, hx]

end TensorEngine.Ops
