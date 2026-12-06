import Mathlib.Algebra.Order.Star.Real
import TensorEngine.Proofs.MuonSusceptibility.Scalar
import TensorEngine.Proofs.UpdateActions.NewtonSchulz

open Matrix Polynomial Finset
open TensorEngine.Rules.Actions

namespace TensorEngine.MuonSusceptibility

variable {m n : ℕ}

theorem frobPair_eq_sum (X Y : Matrix (Fin m) (Fin n) ℝ) :
    frobPair X Y = ∑ i, ∑ j, X i j * Y i j := by
  simp only [frobPair, trace, Matrix.diag, mul_apply, transpose_apply]
  exact sum_comm

theorem frobPair_self_nonneg (X : Matrix (Fin m) (Fin n) ℝ) : 0 ≤ frobPair X X := by
  rw [frobPair_eq_sum]
  exact sum_nonneg fun i _ => sum_nonneg fun j _ => mul_self_nonneg _

theorem frobPair_self_pos (X : Matrix (Fin m) (Fin n) ℝ) (hx : X ≠ 0) : 0 < frobPair X X := by
  refine lt_of_le_of_ne (frobPair_self_nonneg X) (Ne.symm ?_)
  simpa only [frobPair, conjTranspose_eq_transpose_of_trivial] using
    (trace_conjTranspose_mul_self_eq_zero_iff (A := X)).not.mpr hx

theorem readout_eq_iterate (k : ℕ) (ε : ℝ) (X : Matrix (Fin m) (Fin n) ℝ) :
    readout k ε X = (Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[k] ((denominator ε X)⁻¹ • X) := by
  have h : frobPair X X = ∑ i, ∑ j, X i j ^ 2 := by simp [frobPair_eq_sum, sq]
  change Matrix.of (Ops.orthogonalise k ε (Matrix.of.symm X)) = _
  rw [Ops.orthogonalise_eq, Equiv.apply_symm_apply, denominator, h]
  split_ifs
  · rw [nsStepMatrix_iterate_transpose, transpose_transpose]
    rfl
  · rfl

private theorem aeval_symm (G : Matrix (Fin n) (Fin n) ℝ) (hG : Gᵀ = G) (f : ℝ[X]) :
    (aeval G f)ᵀ = aeval G f := by
  have h := aeval_algHom_apply (conjTransposeAlgEquiv (R := ℝ) (Fin n) ℝ).toAlgEquiv.toAlgHom G f
  change aeval (MulOpposite.op Gᴴ) f = MulOpposite.op (aeval G f)ᴴ at h
  simp only [conjTranspose_eq_transpose_of_trivial, hG, aeval_op_apply] at h
  exact (MulOpposite.op_injective h).symm

private theorem commute_aeval (G : Matrix (Fin n) (Fin n) ℝ) (f : ℝ[X]) :
    G * aeval G f = aeval G f * G := by
  simpa only [map_mul, aeval_X] using congrArg (aeval G) (mul_comm (Polynomial.X : ℝ[X]) f)

theorem nsIter_eq_gramFactor (k : ℕ) (Y : Matrix (Fin m) (Fin n) ℝ) :
    (Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[k] Y = Y * aeval (Yᵀ * Y) (gramFactor k) := by
  set G := Yᵀ * Y with hG
  have hsym : Gᵀ = G := by rw [hG, transpose_mul, transpose_transpose]
  induction k with
  | zero => simp [gramFactor]
  | succ k ih =>
    rw [Function.iterate_succ_apply', ih, nsStepMatrix_eq_mul, gramFactor, map_mul, aeval_comp, map_mul,
      aeval_X, map_pow, gramQ_eval, ← Matrix.mul_assoc Y]
    let F := aeval G (gramFactor k)
    have h : (Y * F)ᵀ * (Y * F) = G * F ^ 2 := by
      have hF : Fᵀ = F := aeval_symm G hsym (gramFactor k)
      rw [transpose_mul, hF]
      calc
        F * Yᵀ * (Y * F) = (F * G) * F := by simp [hG, Matrix.mul_assoc]
        _ = G * F ^ 2 := by rw [← commute_aeval G (gramFactor k), Matrix.mul_assoc, pow_two]
    rw [h]
    simp only [F, pow_two]

theorem readout_eq_gramFactor (k : ℕ) (ε : ℝ) (X : Matrix (Fin m) (Fin n) ℝ) :
    let Y := (denominator ε X)⁻¹ • X
    readout k ε X = Y * aeval (Yᵀ * Y) (gramFactor k) := by
  rw [readout_eq_iterate, nsIter_eq_gramFactor]

private theorem ortho_crossGram (X H : Matrix (Fin m) (Fin n) ℝ) (P : Matrix (Fin m) (Fin m) ℝ)
    (Q : Matrix (Fin n) (Fin n) ℝ) (hp : Pᵀ * P = 1) :
    (P * X * Q)ᵀ * (P * H * Q) = Qᵀ * (Xᵀ * H) * Q := by
  simp only [transpose_mul, Matrix.mul_assoc]
  rw [← Matrix.mul_assoc Pᵀ P, hp, Matrix.one_mul]

theorem frobPair_ortho (X H : Matrix (Fin m) (Fin n) ℝ) (P : Matrix (Fin m) (Fin m) ℝ)
    (Q : Matrix (Fin n) (Fin n) ℝ) (hp : Pᵀ * P = 1) (hq : Q * Qᵀ = 1) :
    frobPair (P * X * Q) (P * H * Q) = frobPair X H := by
  rw [frobPair, ortho_crossGram X H P Q hp, trace_mul_cycle, hq, Matrix.one_mul]
  rfl

theorem readout_equivariant (k : ℕ) (ε : ℝ) (X : Matrix (Fin m) (Fin n) ℝ)
    (P : Matrix (Fin m) (Fin m) ℝ) (Q : Matrix (Fin n) (Fin n) ℝ) (hp : Pᵀ * P = 1) (hq : Q * Qᵀ = 1) :
    readout k ε (P * X * Q) = P * readout k ε X * Q := by
  have hd : denominator ε (P * X * Q) = denominator ε X := by
    simp only [denominator, frobPair_ortho X X P Q hp hq]
  rw [readout_eq_iterate, readout_eq_iterate, hd, ← Matrix.smul_mul, ← Matrix.mul_smul P]
  generalize (denominator ε X)⁻¹ • X = Y
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [Function.iterate_succ_apply', ih, nsStepMatrix_eq_mul]
    rw [ortho_crossGram _ _ _ _ hp]
    have cancel (W : Matrix (Fin n) (Fin n) ℝ) : Q * (Qᵀ * W) = W := by
      rw [← Matrix.mul_assoc, hq, Matrix.one_mul]
    simp only [Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul, Matrix.mul_smul,
      Matrix.mul_one, Matrix.mul_assoc, cancel]

theorem readout_alignment (k : ℕ) (ε : ℝ) (X : Matrix (Fin m) (Fin n) ℝ)
    (hε : 0 ≤ ε) (hx : X ≠ 0) : 0 < frobPair (readout k ε X) X := by
  set d := denominator ε X with hd
  have hdpos : 0 < d := add_pos_of_pos_of_nonneg (Real.sqrt_pos.2 (frobPair_self_pos X hx)) hε
  set Y := d⁻¹ • X with hY
  have hXY : X = d • Y := by rw [hY, smul_smul, mul_inv_cancel₀ hdpos.ne', one_smul]
  have hy : Y ≠ 0 := fun h => hx (by rw [hXY, h, smul_zero])
  set G := Yᵀ * Y with hG
  have hpsd : G.PosSemidef := by
    simpa only [hG, conjTranspose_eq_transpose_of_trivial] using posSemidef_conjTranspose_mul_self Y
  let V := hpsd.1.eigenvectorUnitary
  let D := hpsd.1.eigenvalues
  let U := (V : Matrix (Fin n) (Fin n) ℝ)
  let e := (Unitary.conjStarAlgAut ℝ _ V).toAlgEquiv.toAlgHom
  have he (A : Matrix (Fin n) (Fin n) ℝ) : e A = U * A * Uᵀ := by
    simp [e, U, Unitary.conjStarAlgAut_apply, star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial]
  have hu : Uᵀ * U = 1 := by
    simpa [U, star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial] using Unitary.coe_star_mul_self V
  have hg : G = e (diagonal D) := by
    change G = Unitary.conjStarAlgAut ℝ _ V (diagonal D)
    simpa only [V, D, RCLike.ofReal_real_eq_id, Function.id_comp] using hpsd.1.spectral_theorem
  have hF : aeval G (gramFactor k) = U * diagonal (fun i => aeval (D i) (gramFactor k)) * Uᵀ := by
    rw [hg, aeval_algHom_apply e, he]
    change U * aeval (diagonalAlgHom (R := ℝ) D) (gramFactor k) * Uᵀ = _
    rw [aeval_algHom_apply (diagonalAlgHom (R := ℝ))]
    exact congrArg (fun f => U * diagonal f * Uᵀ) (funext fun i => aeval_fn_apply _ _ i)
  have hpos : ∃ i, 0 < D i := by
    by_contra! h
    have hz : D = 0 := funext fun i => le_antisymm (h i) (hpsd.eigenvalues_nonneg i)
    have hzero : (Yᴴ * Y).trace = 0 := by
      rw [conjTranspose_eq_transpose_of_trivial, ← hG, hg, hz]
      change (e (diagonal fun _ => 0)).trace = 0
      rw [diagonal_zero, map_zero, trace_zero]
    exact hy (trace_conjTranspose_mul_self_eq_zero_iff.mp hzero)
  rw [readout_eq_gramFactor]
  change 0 < frobPair (Y * aeval G (gramFactor k)) X
  rw [hXY, frobPair, transpose_mul, Matrix.mul_smul, trace_smul, smul_eq_mul]
  apply mul_pos hdpos
  rw [Matrix.mul_assoc, ← hG, aeval_symm G (by simp [hG]), hF, hg, he, Updates.svd_mul hu, trace_mul_cycle, hu,
    Matrix.one_mul, trace_diagonal]
  obtain ⟨i, hi⟩ := hpos
  exact sum_pos' (fun j _ => mul_nonneg (gramFactor_pos k _).le (hpsd.eigenvalues_nonneg j))
    ⟨i, mem_univ i, mul_pos (gramFactor_pos k _) hi⟩

end TensorEngine.MuonSusceptibility

namespace TensorEngine
open MuonSusceptibility

theorem ns_gram_alignment_identity_holds : ns_gram_alignment_identity :=
  ⟨fun _ _ => readout_eq_gramFactor, fun _ _ => readout_equivariant, fun _ _ => readout_alignment⟩

end TensorEngine
