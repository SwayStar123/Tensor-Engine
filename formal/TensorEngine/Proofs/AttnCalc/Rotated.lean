/- SOAP (Adam in a rotated basis) at step 1: what the rule's `spread` measures.

   * any orthogonal bases QL, QR and any G, eps ≥ 0: the back-rotated step S = QL Φ(R) QRᵀ, R = QLᵀ G QR,
     Φ(x) = x / (√x² + eps), has ‖S‖_F² = Σ_kl R_kl² / (|R_kl| + eps)² ≤ #{R_kl ≠ 0}, with equality at eps = 0
     (the number of nonzero rotated entries); ‖R‖_F = ‖G‖_F; and G = QL D QRᵀ gives R = D (singular bases of a
     rank-r G: R = the r singular values, so ‖S‖_F² = r at eps = 0);
   * rank-one G = a bᵀ in ANY bases: R = x yᵀ (x = QLᵀ a, y = QRᵀ b), the sign step is the rank-one
     (QL sign x)(QR sign y)ᵀ with ‖S‖_F² = #{x ≠ 0} · #{y ≠ 0} (the two sides' counts multiply), and it acts on
     the example's input b as S b = (QL sign x) Σ_l |y_l|;
   * one-sided (left rotation only) on a rank-one G with the eigenbasis: S = (a/|a|) sign(b)ᵀ, ‖S‖_F² = #{b ≠ 0}. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Basic.Sign.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Data.Finset.Basic
import Mathlib.LinearAlgebra.Matrix.BilinearForm
import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.Basic.Real.Sign
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

open Finset Matrix

namespace TensorEngine.AttnCalc

/-- ‖X‖_F² = trace (X Xᵀ). -/
lemma frob_trace {p q : ℕ} (X : Matrix (Fin p) (Fin q) ℝ) : ∑ i, ∑ j, X i j ^ 2 = trace (X * Xᵀ) := by
  simp [trace, Matrix.mul_apply, sq]

/-- Rotations keep the Frobenius norm: ‖QL X QRᵀ‖_F = ‖X‖_F when QLᵀ QL = 1 and QRᵀ QR = 1. -/
lemma frob_rot {m n p q : ℕ} (QL : Matrix (Fin m) (Fin p) ℝ) (QR : Matrix (Fin n) (Fin q) ℝ)
    (X : Matrix (Fin p) (Fin q) ℝ) (hL : QLᵀ * QL = 1) (hR : QRᵀ * QR = 1) :
    ∑ i, ∑ j, (QL * X * QRᵀ) i j ^ 2 = ∑ i, ∑ j, X i j ^ 2 := by
  rw [frob_trace, frob_trace, transpose_mul, transpose_mul, transpose_transpose]
  have e : QL * X * QRᵀ * (QR * (Xᵀ * QLᵀ)) = QL * (X * Xᵀ * QLᵀ) := by
    simp only [Matrix.mul_assoc]
    rw [← Matrix.mul_assoc QRᵀ QR, hR, Matrix.one_mul]
  rw [e, trace_mul_comm, Matrix.mul_assoc, hL, Matrix.mul_one]

lemma norm_mulVec {m p : ℕ} (Q : Matrix (Fin m) (Fin p) ℝ) (hQ : Qᵀ * Q = 1) (u : Fin p → ℝ) :
    ∑ i, (Q *ᵥ u) i ^ 2 = ∑ k, u k ^ 2 := by
  have h : (Q *ᵥ u) ⬝ᵥ (Q *ᵥ u) = u ⬝ᵥ u := by
    rw [dotProduct_mulVec, ← mulVec_transpose, mulVec_mulVec, hQ, one_mulVec, dotProduct_comm]
  simpa [dotProduct, sq] using h

lemma sgn_sq (x : ℝ) : (((SignType.sign x : SignType) : ℝ)) ^ 2 = if x ≠ 0 then 1 else 0 := by
  rcases lt_trichotomy x 0 with h | h | h
  · simp [sign_neg h, h.ne]
  · simp [h]
  · simp [sign_pos h, h.ne']

lemma sgn_mul_self (x : ℝ) : x * (((SignType.sign x : SignType) : ℝ)) = |x| := by
  rcases lt_trichotomy x 0 with h | h | h
  · simp [sign_neg h, abs_of_neg h]
  · simp [h]
  · simp [sign_pos h, abs_of_pos h]

lemma sgn_mul (x y : ℝ) : (((SignType.sign (x * y) : SignType) : ℝ))
    = ((SignType.sign x : SignType) : ℝ) * ((SignType.sign y : SignType) : ℝ) := by
  rw [sign_mul, SignType.coe_mul]

lemma sum_vecMulVec_sq {m n : ℕ} (u : Fin m → ℝ) (w : Fin n → ℝ) :
    ∑ i, ∑ j, (vecMulVec u w i j) ^ 2 = (∑ i, u i ^ 2) * ∑ j, w j ^ 2 := by
  simp only [vecMulVec_apply, mul_pow, ← Finset.mul_sum, ← Finset.sum_mul]

/-! ### Any bases, any G: the step's Frobenius norm counts the rotated gradient's (large) entries -/

/-- Step 1 of SOAP with bases QL, QR, eps ≥ 0 (zero-initialised EMAs: the Adam ratio of the rotated gradient R):
    ‖S‖_F² = Σ Φ(R)² ≤ #{R ≠ 0}, = at eps = 0; ‖R‖_F = ‖G‖_F; G = QL D QRᵀ ⇒ R = D. -/
theorem rotated_count {m n : ℕ} (G : Matrix (Fin m) (Fin n) ℝ) (QL : Matrix (Fin m) (Fin m) ℝ)
    (QR : Matrix (Fin n) (Fin n) ℝ) (hL : QLᵀ * QL = 1) (hR : QRᵀ * QR = 1) (eps : ℝ) (heps : 0 ≤ eps) :
    (∑ i, ∑ j, (QL * Matrix.of (fun k l => (QLᵀ * G * QR) k l / (Real.sqrt ((QLᵀ * G * QR) k l ^ 2) + eps))
        * QRᵀ) i j ^ 2
      = ∑ k, ∑ l, ((QLᵀ * G * QR) k l / (Real.sqrt ((QLᵀ * G * QR) k l ^ 2) + eps)) ^ 2) ∧
    (∑ k, ∑ l, ((QLᵀ * G * QR) k l / (Real.sqrt ((QLᵀ * G * QR) k l ^ 2) + eps)) ^ 2
      ≤ ∑ k, ∑ l, (if (QLᵀ * G * QR) k l ≠ 0 then (1 : ℝ) else 0)) ∧
    (eps = 0 → ∑ k, ∑ l, ((QLᵀ * G * QR) k l / (Real.sqrt ((QLᵀ * G * QR) k l ^ 2) + eps)) ^ 2
      = ∑ k, ∑ l, (if (QLᵀ * G * QR) k l ≠ 0 then (1 : ℝ) else 0)) ∧
    (∑ k, ∑ l, (QLᵀ * G * QR) k l ^ 2 = ∑ i, ∑ j, G i j ^ 2) ∧
    (∀ D : Matrix (Fin m) (Fin n) ℝ, G = QL * D * QRᵀ → QLᵀ * G * QR = D) := by
  have hL' : QL * QLᵀ = 1 := mul_eq_one_comm.mp hL
  have hR' : QR * QRᵀ = 1 := mul_eq_one_comm.mp hR
  have hphi : ∀ x : ℝ, (x / (Real.sqrt (x ^ 2) + eps)) ^ 2 ≤ if x ≠ 0 then 1 else 0 := by
    intro x
    split_ifs with hx
    · rw [Real.sqrt_sq_eq_abs, div_pow]
      have ha : 0 < |x| := abs_pos.mpr hx
      rw [div_le_one (by positivity), ← sq_abs x]
      exact pow_le_pow_left₀ ha.le (by linarith) 2
    · rw [not_not] at hx; simp [hx]
  have hphi0 : ∀ x : ℝ, (x / (Real.sqrt (x ^ 2) + 0)) ^ 2 = if x ≠ 0 then 1 else 0 := by
    intro x
    split_ifs with hx
    · rw [add_zero, Real.sqrt_sq_eq_abs, div_pow, sq_abs, div_self (pow_ne_zero 2 hx)]
    · rw [not_not] at hx; simp [hx]
  refine ⟨frob_rot QL QR _ hL hR, ?_, ?_, ?_, ?_⟩
  · exact Finset.sum_le_sum fun k _ => Finset.sum_le_sum fun l _ => hphi _
  · intro h0; subst h0
    exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun l _ => hphi0 _
  · have := frob_rot QLᵀ QRᵀ G (by rw [transpose_transpose]; exact hL') (by rw [transpose_transpose]; exact hR')
    rwa [transpose_transpose] at this
  · intro D hD
    rw [hD, ← Matrix.mul_assoc, ← Matrix.mul_assoc, hL, Matrix.one_mul, Matrix.mul_assoc, hR, Matrix.mul_one]

/-! ### Rank-one G in any bases -/

lemma rotated_outer {m n : ℕ} (a : Fin m → ℝ) (b : Fin n → ℝ) (QL : Matrix (Fin m) (Fin m) ℝ)
    (QR : Matrix (Fin n) (Fin n) ℝ) :
    QLᵀ * vecMulVec a b * QR = vecMulVec (QLᵀ *ᵥ a) (QRᵀ *ᵥ b) := by
  simp only [Matrix.mul_vecMulVec, Matrix.vecMulVec_mul, mulVec_transpose]

/-- SOAP's sign step (Adam's step 1 at eps = 0) on a rank-one G = a bᵀ in ANY orthogonal bases: the rotated gradient
    is x yᵀ (x = QLᵀ a, y = QRᵀ b), the step is (QL sign x)(QR sign y)ᵀ, its squared Frobenius norm is
    #{x ≠ 0} · #{y ≠ 0}, and it acts on b as (QL sign x) Σ_l |y_l|. -/
theorem rotated_rank_one_any_bases {m n : ℕ} (a : Fin m → ℝ) (b : Fin n → ℝ) (QL : Matrix (Fin m) (Fin m) ℝ)
    (QR : Matrix (Fin n) (Fin n) ℝ) (hL : QLᵀ * QL = 1) (hR : QRᵀ * QR = 1) :
    (∀ k l, (QLᵀ * vecMulVec a b * QR) k l = (QLᵀ *ᵥ a) k * (QRᵀ *ᵥ b) l) ∧
    (∀ i j, (QL * Matrix.of (fun k l => ((SignType.sign ((QLᵀ * vecMulVec a b * QR) k l) : SignType) : ℝ))
        * QRᵀ) i j
      = (QL *ᵥ fun k => ((SignType.sign ((QLᵀ *ᵥ a) k) : SignType) : ℝ)) i
        * (QR *ᵥ fun l => ((SignType.sign ((QRᵀ *ᵥ b) l) : SignType) : ℝ)) j) ∧
    (∑ i, ∑ j, (QL * Matrix.of (fun k l => ((SignType.sign ((QLᵀ * vecMulVec a b * QR) k l) : SignType) : ℝ))
        * QRᵀ) i j ^ 2
      = (∑ k, if (QLᵀ *ᵥ a) k ≠ 0 then (1 : ℝ) else 0) * ∑ l, if (QRᵀ *ᵥ b) l ≠ 0 then (1 : ℝ) else 0) ∧
    (∀ i, ∑ j, (QL * Matrix.of (fun k l => ((SignType.sign ((QLᵀ * vecMulVec a b * QR) k l) : SignType) : ℝ))
        * QRᵀ) i j * b j
      = (QL *ᵥ fun k => ((SignType.sign ((QLᵀ *ᵥ a) k) : SignType) : ℝ)) i * ∑ l, |(QRᵀ *ᵥ b) l|) := by
  set x := QLᵀ *ᵥ a
  set y := QRᵀ *ᵥ b
  set sx : Fin m → ℝ := fun k => ((SignType.sign (x k) : SignType) : ℝ)
  set sy : Fin n → ℝ := fun l => ((SignType.sign (y l) : SignType) : ℝ)
  have hrot := rotated_outer a b QL QR
  have hsign : Matrix.of (fun k l => ((SignType.sign ((QLᵀ * vecMulVec a b * QR) k l) : SignType) : ℝ))
      = vecMulVec sx sy := by
    ext k l
    rw [Matrix.of_apply, hrot, vecMulVec_apply, vecMulVec_apply, sgn_mul]
  have hS : QL * Matrix.of (fun k l => ((SignType.sign ((QLᵀ * vecMulVec a b * QR) k l) : SignType) : ℝ)) * QRᵀ
      = vecMulVec (QL *ᵥ sx) (QR *ᵥ sy) := by
    rw [hsign, Matrix.mul_vecMulVec, Matrix.vecMulVec_mul, vecMul_transpose]
  refine ⟨fun k l => by rw [hrot, vecMulVec_apply], fun i j => by rw [hS, vecMulVec_apply], ?_, fun i => ?_⟩
  · rw [hS, sum_vecMulVec_sq, norm_mulVec QL hL, norm_mulVec QR hR]
    simp only [sx, sy, sgn_sq]
  · rw [hS]
    simp only [vecMulVec_apply, mul_assoc, ← Finset.mul_sum]
    congr 1
    have h1 : ∑ j, (QR *ᵥ sy) j * b j = (QR *ᵥ sy) ⬝ᵥ b := rfl
    rw [h1, dotProduct_comm, dotProduct_mulVec, ← mulVec_transpose]
    simp only [dotProduct, sy]
    exact Finset.sum_congr rfl fun l _ => sgn_mul_self _

/-! ### One-sided SOAP on a rank-one G with the eigenbasis -/

lemma rot_vec' {p : ℕ} (Q : Matrix (Fin (p + 1)) (Fin (p + 1)) ℝ) (hQ : Qᵀ * Q = 1) (a : Fin (p + 1) → ℝ)
    (s : ℝ) (h : ∀ k, a k = s * Q k 0) (i : Fin (p + 1)) :
    (Qᵀ *ᵥ a) i = if i = 0 then s else 0 := by
  have : (Qᵀ *ᵥ a) i = s * (Qᵀ * Q) i 0 := by
    simp only [mulVec, dotProduct, Matrix.mul_apply, Matrix.transpose_apply, Finset.mul_sum, h]
    exact Finset.sum_congr rfl fun k _ => by ring
  rw [this, hQ, Matrix.one_apply]
  split_ifs <;> simp

/-- One-sided (left rotation only) sign step on G = a bᵀ, QL's first column a/|a|: S = (a/|a|) sign(b)ᵀ and
    ‖S‖_F² = #{b ≠ 0} (the unrotated side keeps Adam's dense ±1 entries). -/
theorem rotated_one_sided {m n : ℕ} (a : Fin (m + 1) → ℝ) (b : Fin n → ℝ) (ha : a ≠ 0)
    (QL : Matrix (Fin (m + 1)) (Fin (m + 1)) ℝ) (hL : QLᵀ * QL = 1)
    (hcol : ∀ i, QL i 0 = a i / Real.sqrt (a ⬝ᵥ a)) :
    (∀ i j, (QL * Matrix.of (fun k l => ((SignType.sign ((QLᵀ * vecMulVec a b) k l) : SignType) : ℝ))) i j
      = a i / Real.sqrt (a ⬝ᵥ a) * ((SignType.sign (b j) : SignType) : ℝ)) ∧
    ∑ i, ∑ j, (QL * Matrix.of (fun k l => ((SignType.sign ((QLᵀ * vecMulVec a b) k l) : SignType) : ℝ))) i j ^ 2
      = ∑ j, if b j ≠ 0 then (1 : ℝ) else 0 := by
  have sa : 0 < Real.sqrt (a ⬝ᵥ a) := by
    refine Real.sqrt_pos.mpr (lt_of_le_of_ne (Finset.sum_nonneg fun i _ => mul_self_nonneg _) ?_)
    exact Ne.symm fun h => ha (dotProduct_self_eq_zero.mp h)
  have haq : ∀ k, a k = Real.sqrt (a ⬝ᵥ a) * QL k 0 := by
    intro k; rw [hcol k]; field_simp
  have hM : Matrix.of (fun k l => ((SignType.sign ((QLᵀ * vecMulVec a b) k l) : SignType) : ℝ))
      = vecMulVec (fun k => if k = 0 then (1 : ℝ) else 0) (fun l => ((SignType.sign (b l) : SignType) : ℝ)) := by
    ext k l
    rw [Matrix.of_apply, Matrix.mul_vecMulVec, vecMulVec_apply, vecMulVec_apply, rot_vec' QL hL a _ haq k,
      sgn_mul]
    split_ifs
    · simp [sign_pos sa]
    · simp
  have hS : QL * Matrix.of (fun k l => ((SignType.sign ((QLᵀ * vecMulVec a b) k l) : SignType) : ℝ))
      = vecMulVec (fun i => a i / Real.sqrt (a ⬝ᵥ a)) (fun l => ((SignType.sign (b l) : SignType) : ℝ)) := by
    rw [hM, Matrix.mul_vecMulVec]
    congr 1
    funext i
    simp [mulVec, dotProduct, hcol]
  refine ⟨fun i j => by rw [hS, vecMulVec_apply], ?_⟩
  rw [hS, sum_vecMulVec_sq]
  have hu : ∑ i, (a i / Real.sqrt (a ⬝ᵥ a)) ^ 2 = 1 := by
    simp only [div_pow, ← Finset.sum_div]
    have hd : 0 ≤ a ⬝ᵥ a := Finset.sum_nonneg fun i _ => mul_self_nonneg _
    rw [Real.sq_sqrt hd]
    have : ∑ i, a i ^ 2 = a ⬝ᵥ a := by simp [dotProduct, sq]
    rw [this, div_self (ne_of_gt (Real.sqrt_pos.mp sa))]
  rw [hu, one_mul]
  simp only [sgn_sq]

end TensorEngine.AttnCalc
