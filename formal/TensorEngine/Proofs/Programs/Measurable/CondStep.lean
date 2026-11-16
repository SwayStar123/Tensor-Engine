/- The new coordinate of a row on the basis event as a + σζ (P76 (2.9), §5.6; gap G5a).

   The Gram–Schmidt projection of `projOut_eq` is the matrix projection P_U = U(UᵀU)⁻¹Uᵀ of the retained
   opposite-class inputs (`sum_solveOn_eq_projU`, no invertibility needed), symmetric (`projU_transpose`) and
   idempotent when D_n is invertible (`projU_mul_self`). So on the basis event the new G-var of row i is
   a_i + s_n √(1 − ℓ_i) ζ_i with a = Y c_n + U d_n, ℓ_i = (P_U)_ii < 1 and ζ_i = (D^{-1/2}(I − P_U)e)_i
   (`resGen_row_basis_event`), the form taken by `restricted_ac_step`. -/
import TensorEngine.Proofs.Programs.Measurable.BasisEvent
import TensorEngine.Proofs.Programs.Measurable.CondLaw
import TensorEngine.Proofs.Programs.Measurable.Leverage

open Finset Matrix

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

variable {n : ℕ} (x : ℕ → Fin n → ℝ) (S : Finset ℕ)

/-- The n × |S| matrix U of the vectors indexed by S. -/
def colMat : Matrix (Fin n) S ℝ := Matrix.of fun i j => x j i

/-- P_U = U(UᵀU)⁻¹Uᵀ. -/
def projU : Matrix (Fin n) (Fin n) ℝ := colMat x S * ((colMat x S)ᵀ * colMat x S)⁻¹ * (colMat x S)ᵀ

lemma gramOn_eq_smul : gramOn x S = (n : ℝ)⁻¹ • ((colMat x S)ᵀ * colMat x S) := by
  ext i j
  simp [gramMat, ip, colMat, mul_apply, div_eq_inv_mul]

/-- The empirical projection Σ_{j∈S} ((gram)⁻¹⟨x, e⟩_n)_j x_j is P_U e. -/
theorem sum_solveOn_eq_projU (e : Fin n → ℝ) :
    ∑ j ∈ S, solveOn x S (fun i => ip (x i) e) j • x j = projU x S *ᵥ e := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · exact Subsingleton.elim _ _
  have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn.ne'
  set U := colMat x S
  have hb : (fun i : S => ip (x i) e) = (n : ℝ)⁻¹ • (Uᵀ *ᵥ e) := by
    funext i
    simp [U, colMat, ip, mulVec, dotProduct, div_eq_inv_mul]
  have hsol : (fun j : S => solveOn x S (fun i => ip (x i) e) j) = (Uᵀ * U)⁻¹ *ᵥ (Uᵀ *ᵥ e) := by
    funext j
    rw [solveOn, solveMat, dite_eq_left j.2, Subtype.coe_eta, hb,
      show gramMat (fun i j => ip (x i) (x j)) S = gramOn x S from rfl, gramOn_eq_smul,
      inv_smul_of_ne_zero _ (inv_ne_zero hn0),
      inv_inv, smul_mulVec, mulVec_smul, smul_smul, mul_inv_cancel₀ hn0, one_smul]
  funext l
  rw [projU, ← mulVec_mulVec, ← mulVec_mulVec, ← hsol, Finset.sum_apply, ← sum_coe_sort S]
  simp [mulVec, dotProduct, colMat, mul_comm]

lemma projU_transpose : (projU x S)ᵀ = projU x S := by
  rw [projU, transpose_mul, transpose_mul, transpose_transpose, transpose_nonsing_inv, transpose_mul,
    transpose_transpose, Matrix.mul_assoc]

lemma projU_mul_self (hD : IsUnit (gramOn x S).det) : projU x S * projU x S = projU x S := by
  have hA : IsUnit ((colMat x S)ᵀ * colMat x S).det := by
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · have h : gramOn x S = (colMat x S)ᵀ * colMat x S := by
        ext i j
        simp [gramMat, ip, colMat, Matrix.mul_apply]
      rwa [h] at hD
    rw [gramOn_eq_smul, det_smul] at hD
    exact isUnit_of_mul_isUnit_right hD
  simp only [projU, Matrix.mul_assoc]
  rw [← Matrix.mul_assoc (colMat x S)ᵀ (colMat x S), ← Matrix.mul_assoc ((colMat x S)ᵀ * colMat x S)⁻¹,
    nonsing_inv_mul _ hA, Matrix.one_mul]

variable {M k : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap)

/-- **The new row on the basis event** (P76 (2.9)): under the hypotheses of `resGen_basis_event` and ℓ_i < 1, the
    new G-var of row i is a_i + s_n √(1 − ℓ_i) ζ_i with a = Y c_n + U d_n, ℓ = diag P_U and
    ζ = D^{-1/2}(I − P_U)e for the fresh column e. -/
theorem resGen_row_basis_event (E : Fin n → Fin (k + 1) → ℝ) {G : Fin n → Fin k → ℝ}
    (hGE : GenX.resGen mat tr X k (fun i => Fin.init (E i)) = G) {SX SU : Finset ℕ}
    (hSX : ∀ j ∈ SX, j < k ∧ cls mat tr j = cls mat tr k)
    (hSU : ∀ t ∈ SU, t < k ∧ cls mat tr t = oppClass mat tr k)
    (hspanX : ∀ s < k, cls mat tr s = cls mat tr k →
      ∃ α : ℕ → ℝ, GenX.xin X G s = ∑ j ∈ SX, α j • GenX.xin X G j)
    (hspanU : ∀ t < k, cls mat tr t = oppClass mat tr k → t ∉ SU →
      ∃ α : ℕ → ℝ, GenX.xin X G t = ∑ j ∈ SU with j < t, α j • GenX.xin X G j)
    (hC : IsUnit (gramOn (GenX.xin X G) SX).det) (hD : IsUnit (gramOn (GenX.xin X G) SU).det) {i : Fin n}
    (hlev : projU (GenX.xin X G) SU i i < 1) :
    GenX.colOf (GenX.resGen mat tr X (k + 1) E) k i
      = (∑ j ∈ SX, cReg (GenX.xin X G) SX k j • GenX.colOf G j
          + ∑ t ∈ SU, dReg (GenX.xin X G) (GenX.colOf G) SX SU k t • GenX.xin X G t) i
        + gsNrm (cls mat tr) (GenX.xin X G) k * √(1 - projU (GenX.xin X G) SU i i)
          * (projStd (projU (GenX.xin X G) SU) *ᵥ fun l => E l (Fin.last k)) i := by
  rw [resGen_basis_event mat tr X E hGE hSX hSU hspanX hspanU hC hD, sum_solveOn_eq_projU, Pi.add_apply,
    Pi.smul_apply, smul_eq_mul, mul_assoc, ← projStd_row_scale hlev, sub_mulVec, one_mulVec]

end TensorEngine.Programs.Measurable
