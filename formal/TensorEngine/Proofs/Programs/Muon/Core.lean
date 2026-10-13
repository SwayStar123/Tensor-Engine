/- Muon's executed Newton–Schulz iteration on a matrix of the form A R Bᵀ (stage 1 of the Muon limit).

   With batch size 1 the gradient of an n x n hidden matrix is rank one, δ xᵀ, and Muon's (Nesterov) momentum input
   after t steps is Σ_s c_s δ_s x_sᵀ = A C Bᵀ with A = [δ_0 .. δ_t], B = [x_0 .. x_t] (n x K), C = diag(c). The
   Frobenius normalisation and every Newton–Schulz step X ← a X + (b X Xᵀ + (c X Xᵀ)(X Xᵀ)) X keep the form A R Bᵀ,
   with the K x K core R updated by `nsCore` (a polynomial in R and the Gram matrices AᵀA, BᵀB), and the Frobenius
   norm is √tr(Cᵀ AᵀA C BᵀB). With the width factors made explicit (`orthogonalise_core`): the executed
   `Ops.orthogonalise steps (ε0/√n)` of A C Bᵀ/(n√n) is A R Bᵀ/n with R a function of the NORMALISED Gram matrices
   AᵀA/n, BᵀB/n only — scalar moments. Exact, every n ≥ 1. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.LinearAlgebra.Matrix.BilinearForm
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import TensorEngine.OpsReal.Updates

open Matrix Finset

noncomputable section

namespace TensorEngine.Programs.GenX.Muon

variable {n K : ℕ}

/-- One Newton–Schulz step on the core R of X = A R Bᵀ (P = AᵀA, Q = BᵀB): a R + (b S + (c S) S) R with
    S = R Q Rᵀ P. -/
def nsCore (a b c : ℝ) (P Q R : Matrix (Fin K) (Fin K) ℝ) : Matrix (Fin K) (Fin K) ℝ :=
  a • R + (b • (R * Q * Rᵀ * P) + (c • (R * Q * Rᵀ * P)) * (R * Q * Rᵀ * P)) * R

/-- The (normalised) squared Frobenius norm of A C Bᵀ in terms of the Gram matrices: tr(Cᵀ P C Q). -/
def gramTr (P Q C : Matrix (Fin K) (Fin K) ℝ) : ℝ := (Cᵀ * P * C * Q).trace

/-- The core after `steps` executed Newton–Schulz steps, started from nz(τ) C (τ = `gramTr`): the executed
    normalisation is nz τ = (√τ + ε0)⁻¹ (`nzExec`). -/
def coreIter (steps : ℕ) (nz : ℝ → ℝ) (P Q C : Matrix (Fin K) (Fin K) ℝ) : Matrix (Fin K) (Fin K) ℝ :=
  (nsCore Ops.nsA Ops.nsB Ops.nsC P Q)^[steps] (nz (gramTr P Q C) • C)

/-- The executed normalisation 1/(‖G‖_F + eps) in core units: τ ↦ (√τ + ε0)⁻¹. -/
def nzExec (ε0 : ℝ) (τ : ℝ) : ℝ := (Real.sqrt τ + ε0)⁻¹

/-- The normalised Gram matrix (1/n) AᵀA of the columns of A. -/
def gramN (A : Matrix (Fin n) (Fin K) ℝ) (B : Matrix (Fin n) (Fin K) ℝ) : Matrix (Fin K) (Fin K) ℝ :=
  (1 / (n : ℝ)) • (Aᵀ * B)

theorem nsStep_core (a b c : ℝ) (A B : Matrix (Fin n) (Fin K) ℝ) (R : Matrix (Fin K) (Fin K) ℝ) :
    Ops.nsStepMatrix a b c (A * R * Bᵀ) = A * nsCore a b c (Aᵀ * A) (Bᵀ * B) R * Bᵀ := by
  simp only [Ops.nsStepMatrix, nsCore, Matrix.transpose_mul, Matrix.transpose_transpose]
  simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_assoc]

theorem nsCore_smul (a b c s : ℝ) (P Q R : Matrix (Fin K) (Fin K) ℝ) :
    nsCore a b c P Q (s • R) = s • nsCore a b c (s • P) (s • Q) R := by
  simp only [nsCore, Matrix.transpose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_add, smul_smul]
  congr 2; ring_nf

theorem nsStep_core_scaled (a b c : ℝ) (A B : Matrix (Fin n) (Fin K) ℝ) (R : Matrix (Fin K) (Fin K) ℝ) :
    Ops.nsStepMatrix a b c (A * ((1 / (n : ℝ)) • R) * Bᵀ)
      = A * ((1 / (n : ℝ)) • nsCore a b c (gramN A A) (gramN B B) R) * Bᵀ := by
  rw [nsStep_core, nsCore_smul]
  rfl

theorem nsIter_core_scaled (a b c : ℝ) (A B : Matrix (Fin n) (Fin K) ℝ) (k : ℕ) (R : Matrix (Fin K) (Fin K) ℝ) :
    (Ops.nsStepMatrix a b c)^[k] (A * ((1 / (n : ℝ)) • R) * Bᵀ)
      = A * ((1 / (n : ℝ)) • (nsCore a b c (gramN A A) (gramN B B))^[k] R) * Bᵀ := by
  induction k generalizing R with
  | zero => rfl
  | succ k ih =>
      rw [Function.iterate_succ_apply, nsStep_core_scaled, ih, ← Function.iterate_succ_apply]

/-- Σ_ij X_ij² = tr(Xᵀ X). -/
lemma sum_sq_eq_trace (X : Matrix (Fin n) (Fin n) ℝ) : ∑ i, ∑ j, X i j ^ 2 = (Xᵀ * X).trace := by
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply, sq]
  rw [Finset.sum_comm]

/-- The squared Frobenius norm of A C Bᵀ is n² tr(Cᵀ P̂ C Q̂) with the normalised Gram matrices. -/
lemma frob_core (A B : Matrix (Fin n) (Fin K) ℝ) (C : Matrix (Fin K) (Fin K) ℝ) :
    ((A * C * Bᵀ)ᵀ * (A * C * Bᵀ)).trace = (n : ℝ) ^ 2 * gramTr (gramN A A) (gramN B B) C := by
  have h : ((A * C * Bᵀ)ᵀ * (A * C * Bᵀ)).trace = (Cᵀ * (Aᵀ * A) * C * (Bᵀ * B)).trace := by
    simp only [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
    rw [Matrix.trace_mul_comm]
    simp only [Matrix.mul_assoc]
  rw [h, gramTr, gramN, gramN]
  simp only [Matrix.smul_mul, Matrix.mul_smul, Matrix.trace_smul, smul_smul, smul_eq_mul]
  rcases Nat.eq_zero_or_pos n with hn | hn
  · subst hn
    simp
  · have : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
    field_simp

/-- **Muon's executed orthogonalisation of a momentum A C Bᵀ/(n√n) stays in the form A R Bᵀ/n.** With eps = ε0/√n
    (the engine's Muon eps in this gauge), `Ops.orthogonalise steps eps` of the n x n matrix A C Bᵀ/(n√n) is
    A R Bᵀ/n with R = `coreIter steps (nzExec ε0)` of the normalised Gram matrices AᵀA/n, BᵀB/n and C. -/
theorem orthogonalise_core (hn : 0 < n) (steps : ℕ) (ε0 : ℝ) (A B : Matrix (Fin n) (Fin K) ℝ)
    (C : Matrix (Fin K) (Fin K) ℝ) :
    Matrix.of (Ops.orthogonalise steps (ε0 / Real.sqrt n) (Matrix.of.symm ((1 / (n * Real.sqrt n)) • (A * C * Bᵀ))))
      = A * ((1 / (n : ℝ)) • coreIter steps (nzExec ε0) (gramN A A) (gramN B B) C) * Bᵀ := by
  rw [Ops.orthogonalise_eq, ite_eq_right_iff.mpr (fun h => absurd h (lt_irrefl n))]
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hsn : 0 < Real.sqrt n := Real.sqrt_pos.mpr (by exact_mod_cast hn)
  set X := A * C * Bᵀ
  have hsum : ∑ i, ∑ j, (Matrix.of.symm ((1 / (n * Real.sqrt n)) • X) : Fin n → Fin n → ℝ) i j ^ 2
      = gramTr (gramN A A) (gramN B B) C / n := by
    have h1 : ∀ i j, (Matrix.of.symm ((1 / (n * Real.sqrt n)) • X) : Fin n → Fin n → ℝ) i j
        = (1 / (n * Real.sqrt n)) * X i j := fun i j => rfl
    simp_rw [h1, mul_pow, ← Finset.mul_sum]
    rw [sum_sq_eq_trace, frob_core, div_pow, mul_pow, Real.sq_sqrt (Nat.cast_nonneg n)]
    field_simp
  rw [hsum, Real.sqrt_div' _ (Nat.cast_nonneg n)]
  have hx : Matrix.of (Matrix.of.symm ((1 / (n * Real.sqrt n)) • X)) = (1 / (n * Real.sqrt n)) • X := rfl
  rw [hx, smul_smul]
  have hc : (Real.sqrt (gramTr (gramN A A) (gramN B B) C) / Real.sqrt n + ε0 / Real.sqrt n)⁻¹
      * (1 / (n * Real.sqrt n)) = (1 / (n : ℝ)) * nzExec ε0 (gramTr (gramN A A) (gramN B B) C) := by
    unfold nzExec
    rw [← add_div, inv_div]
    field_simp
  have hX : ((1 / (n : ℝ)) * nzExec ε0 (gramTr (gramN A A) (gramN B B) C)) • X
      = A * ((1 / (n : ℝ)) • (nzExec ε0 (gramTr (gramN A A) (gramN B B) C) • C)) * Bᵀ := by
    simp only [X, Matrix.mul_smul, Matrix.smul_mul, smul_smul]
  rw [hc, hX, nsIter_core_scaled, coreIter]

end TensorEngine.Programs.GenX.Muon
