/- The executed Newton-Schulz output has operator norm at most 1.21 for EVERY input matrix (any entries, shape,
   step count and eps ≥ 0), so Muon's step has `OpBound` (1.21 lr)². `Proofs/Updates.lean` proves the singular-value
   band for an input given as U diag(s) Vᵀ; here no SVD is assumed: the Gram matrix XᵀX of the normalised input is
   diagonalised by the spectral theorem (Mathlib, symmetric matrices), one Newton-Schulz step maps a Gram matrix
   V diag(d) Vᵀ to V diag(φ(d)) Vᵀ with φ(t) = t (a + b t + c t²)² = p(√t)², and the orbit bound p^k(s) ≤ 1.21 on
   [0, 1] (`Updates.nsPoly_iterate_growth`) bounds every eigenvalue. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.UpdateActions.Core
import TensorEngine.Proofs.UpdatesBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Matrix Finset

namespace TensorEngine.Rules.Actions

/-- Diagonalisation of a symmetric real matrix by an orthogonal one (Mathlib's spectral theorem). -/
theorem exists_orth_diag {q : ℕ} (B : Matrix (Fin q) (Fin q) ℝ) (hB : Bᵀ = B) :
    ∃ (V : Matrix (Fin q) (Fin q) ℝ) (d : Fin q → ℝ), Vᵀ * V = 1 ∧ B = V * diagonal d * Vᵀ := by
  have hH : B.IsHermitian := by
    unfold Matrix.IsHermitian
    rw [Matrix.conjTranspose_eq_transpose_of_trivial]; exact hB
  refine ⟨(hH.eigenvectorUnitary : Matrix (Fin q) (Fin q) ℝ), hH.eigenvalues, ?_, ?_⟩
  · have := (Matrix.mem_unitaryGroup_iff'.1 hH.eigenvectorUnitary.2)
    simpa [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] using this
  · have h := hH.spectral_theorem
    conv_lhs => rw [h]
    simp [Unitary.conjStarAlgAut_apply, Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial]

section Gram

variable {p q : ℕ}

/-- Σ_i (Σ_j W_ij u_j)² = uᵀ (Wᵀ W) u. -/
theorem sq_sum_eq_gram (W : Matrix (Fin p) (Fin q) ℝ) (u : Fin q → ℝ) :
    ∑ i, (∑ j, W i j * u j) ^ 2 = u ⬝ᵥ ((Wᵀ * W) *ᵥ u) := by
  rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]
  simp [dotProduct, Matrix.mulVec, sq]

theorem opBound_of_gram {W : Matrix (Fin p) (Fin q) ℝ} {s2 : ℝ}
    (h : ∀ u, u ⬝ᵥ ((Wᵀ * W) *ᵥ u) ≤ s2 * (u ⬝ᵥ u)) : OpBound (fun i j => W i j) s2 := by
  intro u
  rw [sq_sum_eq_gram]
  simpa [dotProduct, sq] using h u

theorem quad_orth_diag {V : Matrix (Fin q) (Fin q) ℝ} (_hV : Vᵀ * V = 1) (e : Fin q → ℝ) (u : Fin q → ℝ) :
    u ⬝ᵥ ((V * diagonal e * Vᵀ) *ᵥ u) = ∑ l, e l * (Vᵀ *ᵥ u) l ^ 2 := by
  rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
  simp [dotProduct, Matrix.mulVec_diagonal, sq, mul_comm, mul_left_comm]

theorem dot_orth {V : Matrix (Fin q) (Fin q) ℝ} (hV : Vᵀ * V = 1) (u : Fin q → ℝ) :
    (Vᵀ *ᵥ u) ⬝ᵥ (Vᵀ *ᵥ u) = u ⬝ᵥ u := by
  have hV' : V * Vᵀ = 1 := mul_eq_one_comm.1 hV
  have key : ∀ z : Fin q → ℝ, (Vᵀ *ᵥ u) ⬝ᵥ z = u ⬝ᵥ (V *ᵥ z) := fun z => by
    rw [Matrix.dotProduct_mulVec, Matrix.mulVec_transpose]
  calc (Vᵀ *ᵥ u) ⬝ᵥ (Vᵀ *ᵥ u) = u ⬝ᵥ (V *ᵥ (Vᵀ *ᵥ u)) := key _
    _ = u ⬝ᵥ u := by rw [Matrix.mulVec_mulVec, hV', Matrix.one_mulVec]

end Gram

/-! ### One Newton-Schulz step on the Gram matrix -/

section Step

variable {p q : ℕ}

/-- The step as a right multiplication: nsStep Y = Y (a I + b YᵀY + c (YᵀY)²). -/
theorem nsStepMatrix_eq_mul (a b c : ℝ) (Y : Matrix (Fin p) (Fin q) ℝ) :
    Ops.nsStepMatrix a b c Y = Y * (a • (1 : Matrix (Fin q) (Fin q) ℝ) + b • (Yᵀ * Y) + c • ((Yᵀ * Y) * (Yᵀ * Y))) := by
  unfold Ops.nsStepMatrix
  simp only [Matrix.mul_add, Matrix.mul_smul, Matrix.mul_one, Matrix.add_mul, Matrix.smul_mul, Matrix.mul_assoc]
  abel_nf

/-- The step commutes with transposition. -/
theorem nsStepMatrix_transpose (a b c : ℝ) (Y : Matrix (Fin p) (Fin q) ℝ) :
    Ops.nsStepMatrix a b c Yᵀ = (Ops.nsStepMatrix a b c Y)ᵀ := by
  unfold Ops.nsStepMatrix
  simp only [Matrix.transpose_add, Matrix.transpose_mul, Matrix.transpose_smul, Matrix.transpose_transpose,
    Matrix.mul_assoc]
  simp only [← Matrix.mul_assoc, Matrix.mul_add, Matrix.mul_smul, Matrix.add_mul, Matrix.smul_mul]

theorem nsStepMatrix_iterate_transpose (a b c : ℝ) (k : ℕ) (Y : Matrix (Fin p) (Fin q) ℝ) :
    (Ops.nsStepMatrix a b c)^[k] Yᵀ = ((Ops.nsStepMatrix a b c)^[k] Y)ᵀ := by
  induction k with
  | zero => rfl
  | succ k ih => rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ih, nsStepMatrix_transpose]

/-- The Gram matrix after one step: V diag(d) Vᵀ ↦ V diag(d (a + b d + c d²)²) Vᵀ. -/
theorem nsStep_gram (a b c : ℝ) (Y : Matrix (Fin p) (Fin q) ℝ) {V : Matrix (Fin q) (Fin q) ℝ} (d : Fin q → ℝ)
    (hV : Vᵀ * V = 1) (hY : Yᵀ * Y = V * diagonal d * Vᵀ) :
    (Ops.nsStepMatrix a b c Y)ᵀ * (Ops.nsStepMatrix a b c Y)
      = V * diagonal (fun j => d j * (a + b * d j + c * d j ^ 2) ^ 2) * Vᵀ := by
  have hV' : V * Vᵀ = 1 := mul_eq_one_comm.1 hV
  have hsq : (Yᵀ * Y) * (Yᵀ * Y) = V * diagonal (fun j => d j * d j) * Vᵀ := by
    rw [hY, Updates.svd_mul hV]
  have hQ : (a • (1 : Matrix (Fin q) (Fin q) ℝ) + b • (Yᵀ * Y) + c • ((Yᵀ * Y) * (Yᵀ * Y)))
      = V * diagonal (fun j => a + b * d j + c * (d j * d j)) * Vᵀ := by
    have h1 : (1 : Matrix (Fin q) (Fin q) ℝ) = V * diagonal (fun _ => (1 : ℝ)) * Vᵀ := by
      rw [show (diagonal fun _ : Fin q => (1 : ℝ)) = 1 from diagonal_one, Matrix.mul_one, hV']
    rw [hsq, hY, h1, Updates.svd_smul, Updates.svd_smul, Updates.svd_smul, Updates.svd_add, Updates.svd_add]
    refine congrArg (fun s => V * diagonal s * Vᵀ) (funext fun j => ?_)
    simp
  have hQT : (V * diagonal (fun j => a + b * d j + c * (d j * d j)) * Vᵀ)ᵀ
      = V * diagonal (fun j => a + b * d j + c * (d j * d j)) * Vᵀ := Updates.svd_transpose _ _ _
  have cancel : ∀ M : Matrix (Fin q) (Fin q) ℝ, Vᵀ * (V * M) = M := fun M => by
    rw [← Matrix.mul_assoc, hV, Matrix.one_mul]
  have dd : ∀ (s t : Fin q → ℝ) (M : Matrix (Fin q) (Fin q) ℝ),
      diagonal s * (diagonal t * M) = diagonal (fun j => s j * t j) * M := fun s t M => by
    rw [← Matrix.mul_assoc, diagonal_mul_diagonal]
  rw [nsStepMatrix_eq_mul, Matrix.transpose_mul, hQ, hQT, Matrix.mul_assoc, ← Matrix.mul_assoc Yᵀ Y, hY]
  simp only [Matrix.mul_assoc, cancel, dd]
  refine congrArg (fun s => V * (diagonal s * Vᵀ)) (funext fun j => ?_)
  ring

end Step

/-! ### The scalar orbit -/

/-- The map of the Gram eigenvalues, φ(t) = t (a + b t + c t²)² with Muon's coefficients. -/
noncomputable def phi (t : ℝ) : ℝ := t * (3.4445 + -4.7750 * t + 2.0315 * t ^ 2) ^ 2

theorem phi_eq_sq (s : ℝ) : phi (s ^ 2) = (Updates.nsPoly s) ^ 2 := by
  unfold phi Updates.nsPoly; ring

/-- φ^k on an eigenvalue is the square of the k-fold quintic on its root. -/
lemma phi_iterate_eq_sq {d : ℝ} (h0 : 0 ≤ d) (k : ℕ) : phi^[k] d = (Updates.nsPoly^[k] (Real.sqrt d)) ^ 2 := by
  induction k with
  | zero => simp [Real.sq_sqrt h0]
  | succ k ih => rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ih, ← phi_eq_sq]

theorem phi_iterate_le {d : ℝ} (h0 : 0 ≤ d) (h1 : d ≤ 1) (k : ℕ) : phi^[k] d ≤ (121 / 100) ^ 2 := by
  have hs0 : 0 ≤ Real.sqrt d := Real.sqrt_nonneg _
  have hs1 : Real.sqrt d ≤ 121 / 100 := by
    have : Real.sqrt d ≤ 1 := by rw [Real.sqrt_le_one]; exact h1
    linarith
  rw [phi_iterate_eq_sq h0]
  obtain ⟨hlo, hhi⟩ := Updates.nsPoly_iterate_growth hs0 hs1 k
  have hnn : 0 ≤ Updates.nsPoly^[k] (Real.sqrt d) :=
    le_trans (le_min (by positivity) (by norm_num)) hlo
  exact pow_le_pow_left₀ hnn hhi 2

/-- The Gram matrix of the k-th iterate is V diag(φ^k(d)) Vᵀ. -/
theorem nsIter_gram {p q : ℕ} (Y : Matrix (Fin p) (Fin q) ℝ) {V : Matrix (Fin q) (Fin q) ℝ} (d : Fin q → ℝ)
    (hV : Vᵀ * V = 1) (hY : Yᵀ * Y = V * diagonal d * Vᵀ) (k : ℕ) :
    ((Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[k] Y)ᵀ * ((Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[k] Y)
      = V * diagonal (fun j => phi^[k] (d j)) * Vᵀ := by
  induction k with
  | zero => simpa using hY
  | succ k ih =>
    rw [Function.iterate_succ_apply', nsStep_gram _ _ _ _ _ hV ih]
    refine congrArg (fun s => V * diagonal s * Vᵀ) (funext fun j => ?_)
    simp only [Function.iterate_succ_apply', phi]
    rfl

/-- Frobenius norm squared as a trace. -/
theorem frob_eq_trace {p q : ℕ} (Z : Matrix (Fin p) (Fin q) ℝ) : ∑ i, ∑ j, Z i j ^ 2 = (Zᵀ * Z).trace := by
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply, sq]
  exact Finset.sum_comm

theorem trace_orth_diag {q : ℕ} {V : Matrix (Fin q) (Fin q) ℝ} (hV : Vᵀ * V = 1) (e : Fin q → ℝ) :
    (V * diagonal e * Vᵀ).trace = ∑ l, e l := by
  rw [Matrix.mul_assoc, Matrix.trace_mul_comm, Matrix.mul_assoc, hV, Matrix.mul_one,
    Matrix.trace_diagonal]

/-- The Gram matrix XᵀX of an input with Frobenius norm at most 1 is V diag(d) Vᵀ with the eigenvalues d_j in
    [0, 1] and summing to at most 1. -/
theorem gram_spectrum {p q : ℕ} (X : Matrix (Fin p) (Fin q) ℝ) (hF : ∑ i, ∑ j, X i j ^ 2 ≤ 1) :
    ∃ (V : Matrix (Fin q) (Fin q) ℝ) (d : Fin q → ℝ), Vᵀ * V = 1 ∧ Xᵀ * X = V * diagonal d * Vᵀ ∧
      (∀ j, 0 ≤ d j ∧ d j ≤ 1) ∧ ∑ j, d j ≤ 1 := by
  have hsym : (Xᵀ * X)ᵀ = Xᵀ * X := by simp
  obtain ⟨V, d, hV, hB⟩ := exists_orth_diag (Xᵀ * X) hsym
  have hV' : V * Vᵀ = 1 := mul_eq_one_comm.1 hV
  refine ⟨V, d, hV, hB, ?_, ?_⟩
  · intro j
    set u : Fin q → ℝ := V *ᵥ Pi.single j 1 with hu
    have hw : Vᵀ *ᵥ u = Pi.single j 1 := by
      rw [hu, Matrix.mulVec_mulVec, hV, Matrix.one_mulVec]
    have hq : u ⬝ᵥ ((Xᵀ * X) *ᵥ u) = d j := by
      rw [hB, quad_orth_diag hV, hw]
      simp [Pi.single_apply]
    have huu : u ⬝ᵥ u = 1 := by
      rw [← dot_orth hV u, hw]; simp
    have h1 := opBound_frobenius (fun i j => X i j) u
    rw [sq_sum_eq_gram] at h1
    have h0 : 0 ≤ ∑ i, (∑ l, X i l * u l) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    rw [sq_sum_eq_gram] at h0
    rw [hq] at h0 h1
    rw [show ∑ l, u l ^ 2 = u ⬝ᵥ u by simp [dotProduct, sq], huu] at h1
    exact ⟨h0, by linarith⟩
  · rw [← trace_orth_diag hV, ← hB, ← frob_eq_trace]
    exact hF

/-- **The iterate of the executed Newton-Schulz step on an input with Frobenius norm at most 1 has operator norm
    at most 1.21** (every shape, every step count). -/
theorem nsIter_opBound {p q : ℕ} (X : Matrix (Fin p) (Fin q) ℝ) (hF : ∑ i, ∑ j, X i j ^ 2 ≤ 1) (k : ℕ) :
    OpBound (fun i j => ((Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[k] X) i j) ((121 / 100) ^ 2) := by
  obtain ⟨V, d, hV, hB, hd, -⟩ := gram_spectrum X hF
  apply opBound_of_gram
  intro u
  rw [nsIter_gram X d hV hB k, quad_orth_diag hV]
  have e : u ⬝ᵥ u = ∑ l, (Vᵀ *ᵥ u) l ^ 2 := by
    rw [← dot_orth hV u]; simp [dotProduct, sq]
  rw [e, Finset.mul_sum]
  exact Finset.sum_le_sum fun l _ =>
    mul_le_mul_of_nonneg_right (phi_iterate_le (hd l).1 (hd l).2 k) (sq_nonneg _)

/-- **The executed Muon direction `Ops.orthogonalise` has operator norm at most 1.21, for every input matrix**
    (any shape, any entries including the zero matrix, any number of Newton-Schulz steps, eps ≥ 0). -/
theorem orthogonalise_opBound {m n : ℕ} (steps : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (g : Fin m → Fin n → ℝ) :
    OpBound (Ops.orthogonalise steps eps g) ((121 / 100) ^ 2) := by
  set F : ℝ := Real.sqrt (∑ i, ∑ j, g i j ^ 2) with hFdef
  set X : Matrix (Fin m) (Fin n) ℝ := (F + eps)⁻¹ • Matrix.of g with hX
  have hF0 : 0 ≤ F := Real.sqrt_nonneg _
  have hFsq : F ^ 2 = ∑ i, ∑ j, g i j ^ 2 := Real.sq_sqrt (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hXF : ∑ i, ∑ j, X i j ^ 2 ≤ 1 := by
    have e : ∑ i, ∑ j, X i j ^ 2 = (F + eps)⁻¹ ^ 2 * F ^ 2 := by
      rw [hFsq, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      simp [hX, mul_pow]
    rw [e, ← mul_pow]
    rcases eq_or_lt_of_le (add_nonneg hF0 heps) with h | h
    · rw [← h]; simp
    · have : (F + eps)⁻¹ * F ≤ 1 := by
        rw [inv_mul_le_iff₀ h]; linarith
      exact pow_le_one₀ (mul_nonneg (inv_nonneg.2 h.le) hF0) this
  have hout : Matrix.of (Ops.orthogonalise steps eps g)
      = (Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[steps] X := by
    rw [Ops.orthogonalise_eq]
    split_ifs with h
    · rw [← nsStepMatrix_iterate_transpose, Matrix.transpose_transpose]
    · rfl
  have := nsIter_opBound X hXF steps
  rw [← hout] at this
  exact this

end TensorEngine.Rules.Actions
