/- The derivative of the singular-value polynomial Ψ(X) = Σ_j c_j X (XᵀX)^j at a diagonal X = diag(t) in a direction H
   (P93 (2), square case): entry (i, k) is q[t_i, t_k] (H_ik + H_ki) / 2 + q[t_i, -t_k] (H_ik - H_ki) / 2 with q[x, y] the
   divided difference Σ_j c_j Σ_(l ≤ 2j) x^l y^(2j-l). By induction on the power: d(F_(j+1)) = dF_j (XᵀX) +
   F_j d(XᵀX) with F_j(0) diagonal. -/
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Matrix.Mul
import Mathlib.Algebra.Ring.GeomSum

namespace TensorEngine.PostFilter

open Matrix Finset

variable {n : ℕ}

/-- The line τ ↦ diag(t) + τ H. -/
noncomputable def line (t : Fin n → ℝ) (H : Matrix (Fin n) (Fin n) ℝ) (τ : ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.diagonal t + τ • H

/-- The first-order coefficient of X (XᵀX)^j along the line: Σ_(l ≤ 2j) t_i^l t_k^(2j-l) H_(ik or ki). -/
def firstOrder (t : Fin n → ℝ) (H : Matrix (Fin n) (Fin n) ℝ) (j : ℕ) (i k : Fin n) : ℝ :=
  ∑ l ∈ range (2 * j + 1), t i ^ l * t k ^ (2 * j - l) * (if l % 2 = 0 then H i k else H k i)

variable (t : Fin n → ℝ) (H : Matrix (Fin n) (Fin n) ℝ)

lemma line_apply (τ : ℝ) (i k : Fin n) : line t H τ i k = Matrix.diagonal t i k + τ * H i k := by
  simp [line]

lemma hasDerivAt_line (i k : Fin n) : HasDerivAt (fun τ => line t H τ i k) (H i k) 0 := by
  simp only [line_apply]
  simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (H i k)).const_add (Matrix.diagonal t i k)

lemma line_zero : line t H 0 = Matrix.diagonal t := by
  simp [line]

lemma hasDerivAt_gram (l k : Fin n) :
    HasDerivAt (fun τ => ((line t H τ)ᵀ * line t H τ) l k) (H k l * t k + t l * H l k) 0 := by
  simp only [Matrix.mul_apply, Matrix.transpose_apply]
  have := HasDerivAt.fun_sum (u := (univ : Finset (Fin n)))
    (A := fun m τ => line t H τ m l * line t H τ m k)
    (A' := fun m => H m l * line t H 0 m k + line t H 0 m l * H m k)
    (fun m _ => (hasDerivAt_line t H m l).mul (hasDerivAt_line t H m k))
  refine this.congr_deriv ?_
  simp only [line_zero, Matrix.diagonal_apply, mul_ite, ite_mul, mul_zero, zero_mul, Finset.sum_add_distrib,
    Finset.sum_ite_eq', Finset.mem_univ, ite_true]

lemma power_zero (j : ℕ) :
    line t H 0 * ((line t H 0)ᵀ * line t H 0) ^ j = Matrix.diagonal (fun i => t i ^ (2 * j + 1)) := by
  induction j with
  | zero => simp [line_zero]
  | succ j ih =>
    rw [pow_succ, ← Matrix.mul_assoc, ih, line_zero, Matrix.diagonal_transpose, Matrix.diagonal_mul_diagonal,
      Matrix.diagonal_mul_diagonal]
    congr 1
    funext i
    ring

lemma hasDerivAt_power (j : ℕ) (i k : Fin n) :
    HasDerivAt (fun τ => (line t H τ * ((line t H τ)ᵀ * line t H τ) ^ j) i k) (firstOrder t H j i k) 0 := by
  induction j generalizing i k with
  | zero =>
    simpa [firstOrder] using hasDerivAt_line t H i k
  | succ j ih =>
    have hfun : (fun τ => (line t H τ * ((line t H τ)ᵀ * line t H τ) ^ (j + 1)) i k)
        = fun τ => ∑ l, (line t H τ * ((line t H τ)ᵀ * line t H τ) ^ j) i l * ((line t H τ)ᵀ * line t H τ) l k := by
      funext τ
      rw [pow_succ, ← Matrix.mul_assoc, Matrix.mul_apply]
    rw [hfun]
    have := HasDerivAt.fun_sum (u := (univ : Finset (Fin n)))
      (A := fun l τ => (line t H τ * ((line t H τ)ᵀ * line t H τ) ^ j) i l * ((line t H τ)ᵀ * line t H τ) l k)
      (A' := fun l => firstOrder t H j i l * ((line t H 0)ᵀ * line t H 0) l k
        + (line t H 0 * ((line t H 0)ᵀ * line t H 0) ^ j) i l * (H k l * t k + t l * H l k))
      (fun l _ => (ih i l).mul (hasDerivAt_gram t H l k))
    refine this.congr_deriv ?_
    rw [power_zero, line_zero, Matrix.diagonal_transpose, Matrix.diagonal_mul_diagonal]
    simp only [Matrix.diagonal_apply, ite_mul, zero_mul, mul_ite, mul_zero, Finset.sum_add_distrib,
      Finset.sum_ite_eq, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    have hf : firstOrder t H (j + 1) i k
        = firstOrder t H j i k * (t k * t k) + t i ^ (2 * j + 1) * (H k i * t k + t i * H i k) := by
      unfold firstOrder
      rw [show 2 * (j + 1) + 1 = (2 * j + 1) + 1 + 1 by ring, Finset.sum_range_succ, Finset.sum_range_succ,
        Finset.sum_mul]
      have h1 : ∀ l ∈ range (2 * j + 1), t i ^ l * t k ^ (2 * (j + 1) - l) * (if l % 2 = 0 then H i k else H k i)
          = t i ^ l * t k ^ (2 * j - l) * (if l % 2 = 0 then H i k else H k i) * (t k * t k) := by
        intro l hl
        have hl' : l < 2 * j + 1 := mem_range.1 hl
        have : 2 * (j + 1) - l = (2 * j - l) + 2 := by omega
        rw [this]
        ring
      rw [Finset.sum_congr rfl h1]
      have e1 : (2 * j + 1) % 2 = 1 := by omega
      have e2 : (2 * j + 1 + 1) % 2 = 0 := by omega
      have e3 : 2 * (j + 1) - (2 * j + 1) = 1 := by omega
      have e4 : 2 * (j + 1) - (2 * j + 1 + 1) = 0 := by omega
      simp only [e1, e2, e3, e4]
      norm_num
      ring
    rw [hf]

/-- The divided difference q[x, y] = Σ_j c_j Σ_(l ≤ 2j) x^l y^(2j-l) of q(x) = Σ_j c_j x^(2j+1). -/
noncomputable def dd (c : ℕ → ℝ) (N : ℕ) (x y : ℝ) : ℝ :=
  ∑ j ∈ range N, c j * ∑ l ∈ range (2 * j + 1), x ^ l * y ^ (2 * j - l)

/-- The odd polynomial. -/
noncomputable def oddPoly (c : ℕ → ℝ) (N : ℕ) (x : ℝ) : ℝ := ∑ j ∈ range N, c j * x ^ (2 * j + 1)

lemma geom_form (x y : ℝ) (j : ℕ) :
    (∑ l ∈ range (2 * j + 1), x ^ l * y ^ (2 * j - l)) * (x - y) = x ^ (2 * j + 1) - y ^ (2 * j + 1) := by
  rw [← geom_sum₂_mul]
  congr 1

lemma dd_quotient (c : ℕ → ℝ) (N : ℕ) {x y : ℝ} (h : x ≠ y) :
    dd c N x y = (oddPoly c N x - oddPoly c N y) / (x - y) := by
  have h' : x - y ≠ 0 := sub_ne_zero.2 h
  rw [eq_div_iff h', dd, oddPoly, oddPoly, Finset.sum_mul, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [mul_assoc, geom_form]
  ring

lemma hasDerivAt_oddPoly (c : ℕ → ℝ) (N : ℕ) (x : ℝ) : HasDerivAt (oddPoly c N) (dd c N x x) x := by
  have := HasDerivAt.fun_sum (u := range N) (A := fun j y => c j * y ^ (2 * j + 1))
    (A' := fun j => c j * (((2 * j + 1 : ℕ) : ℝ) * x ^ (2 * j + 1 - 1)))
    fun j _ => (hasDerivAt_pow (2 * j + 1) x).const_mul (c j)
  refine this.congr_deriv ?_
  unfold dd
  refine Finset.sum_congr rfl fun j _ => ?_
  congr 1
  have : ∀ l ∈ range (2 * j + 1), x ^ l * x ^ (2 * j - l) = x ^ (2 * j) := by
    intro l hl
    rw [← pow_add]
    congr 1
    have := mem_range.1 hl
    omega
  rw [Finset.sum_congr rfl this, Finset.sum_const, card_range]
  simp [mul_comm]

lemma firstOrder_eq (j : ℕ) (i k : Fin n) :
    firstOrder t H j i k = (∑ l ∈ range (2 * j + 1), t i ^ l * t k ^ (2 * j - l)) * ((H i k + H k i) / 2)
      + (∑ l ∈ range (2 * j + 1), t i ^ l * (-t k) ^ (2 * j - l)) * ((H i k - H k i) / 2) := by
  unfold firstOrder
  rw [Finset.sum_mul, Finset.sum_mul, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun l hl => ?_
  have hl' := mem_range.1 hl
  rcases Nat.mod_two_eq_zero_or_one l with h | h
  · have he : Even (2 * j - l) := by
      rw [Nat.even_iff]
      omega
    simp only [h, ↓reduceIte]
    rw [he.neg_pow]
    ring
  · have ho : Odd (2 * j - l) := by
      rw [Nat.odd_iff]
      omega
    simp only [show ¬ (l % 2 = 0) by omega, ↓reduceIte]
    rw [ho.neg_pow]
    ring

/-- P93 (2) on a diagonal X: the derivative of Ψ along the line X + τ H. -/
theorem psi_diag_deriv (c : ℕ → ℝ) (N : ℕ) (i k : Fin n) :
    HasDerivAt (fun τ => (∑ j ∈ range N, c j • (line t H τ * ((line t H τ)ᵀ * line t H τ) ^ j)) i k)
      (dd c N (t i) (t k) * ((H i k + H k i) / 2) + dd c N (t i) (-t k) * ((H i k - H k i) / 2)) 0 := by
  have := HasDerivAt.fun_sum (u := range N)
    (A := fun j τ => c j * (line t H τ * ((line t H τ)ᵀ * line t H τ) ^ j) i k)
    (A' := fun j => c j * firstOrder t H j i k)
    fun j _ => (hasDerivAt_power t H j i k).const_mul (c j)
  have hfun : (fun τ => (∑ j ∈ range N, c j • (line t H τ * ((line t H τ)ᵀ * line t H τ) ^ j)) i k)
      = fun τ => ∑ j ∈ range N, c j * (line t H τ * ((line t H τ)ᵀ * line t H τ) ^ j) i k := by
    funext τ
    have h : ∀ (u : Finset ℕ) (g : ℕ → Matrix (Fin n) (Fin n) ℝ), (∑ j ∈ u, g j) i k = ∑ j ∈ u, g j i k := by
      intro u g
      induction u using Finset.induction_on with
      | empty => simp
      | insert a u ha ih => simp [Finset.sum_insert ha, ih]
    rw [h]
    simp
  rw [hfun]
  refine this.congr_deriv ?_
  unfold dd
  rw [Finset.sum_mul, Finset.sum_mul, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [firstOrder_eq]
  ring

end TensorEngine.PostFilter
