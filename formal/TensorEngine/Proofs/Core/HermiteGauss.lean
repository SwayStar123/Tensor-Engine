import TensorEngine.Proofs.Programs.Stein
import Mathlib.Analysis.Calculus.Deriv.Polynomial
import Mathlib.RingTheory.Polynomial.Hermite.Basic

/-! The Hermite polynomials against the standard Gaussian γ: orthogonality `∫ He_k He_l dγ = k! δ_kl` and the
Ornstein–Uhlenbeck diagonal action `∫ He_l(ρx + s w) dγ(w) = ρ^l He_l(x)` for ρ² + s² = 1, the two facts Mehler's
formula and Parseval's identity (`HermiteDensity`, `MehlerFormula`) rest on. -/

open MeasureTheory ProbabilityTheory Finset Polynomial

noncomputable section

namespace TensorEngine.Core.HermiteGauss

/-- The standard Gaussian. -/
abbrev γ : Measure ℝ := gaussianReal 0 1

def size (p : ℝ[X]) := ∑ i ∈ range (p.natDegree + 1), |p.coeff i|

lemma growth {p : ℝ[X]} {A : ℝ} {d : ℕ} (h : size p ≤ A) (hd : p.natDegree ≤ d) (x : ℝ) :
    |p.eval x| ≤ A * (1 + |x|) ^ d := by
  rw [eval_eq_sum_range]
  apply (abs_sum_le_sum_abs ..).trans
  apply le_trans _ (mul_le_mul_of_nonneg_right h (by positivity))
  rw [size, sum_mul]
  refine sum_le_sum fun i hi => ?_
  rw [abs_mul, abs_pow]
  apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
  have := mem_range.mp hi
  exact (pow_le_pow_left₀ (abs_nonneg x) (le_add_of_nonneg_left zero_le_one) i).trans
    (pow_le_pow_right₀ (by simp) (by omega))

lemma polyInt (p : ℝ[X]) : Integrable (fun x => p.eval x) (γ) :=
  ((Limits.integrable_one_add_abs_pow p.natDegree 1).const_mul (size p)).mono'
    p.continuous.aestronglyMeasurable (ae_of_all _ fun x => growth le_rfl le_rfl x)

/-- Mathlib's probabilists' Hermite polynomial over the real coefficient ring. -/
abbrev hermiteR (m : ℕ) : ℝ[X] := (hermite m).map (Int.castRingHom ℝ)

lemma hermiteR_succ (m : ℕ) : hermiteR (m + 1) = X * hermiteR m - derivative (hermiteR m) := by
  simp [hermiteR, hermite_succ, derivative_map]

lemma hermiteR_top (m : ℕ) : (hermiteR m).natDegree = m ∧ (hermiteR m).coeff m = 1 := by
  refine ⟨(natDegree_map_eq_of_injective Int.cast_injective _).trans natDegree_hermite, ?_⟩
  simp [hermiteR, coeff_map, coeff_hermite_self]

lemma raisePair (p g : ℝ[X]) :
    (∫ x, p.eval x * (X * g - derivative g).eval x ∂γ) =
      ∫ x, (derivative p).eval x * g.eval x ∂γ := by
  have he := Programs.stein_gaussianReal 1 ((p*g).hasDerivAt)
    (growth (le_max_left _ (size (derivative (p*g)))) (le_max_left _ (derivative (p*g)).natDegree))
    (growth (le_max_right ..) (le_max_right ..))
  have hi := polyInt (X * (p*g))
  have hj := polyInt (p * derivative g)
  have hk := polyInt (derivative p * g)
  simp only [eval_mul, eval_X, derivative_mul, eval_add, NNReal.coe_one, one_mul] at he hi hj hk
  simp_rw [eval_sub, eval_mul, eval_X, mul_sub]
  have heq (x : ℝ) : p.eval x * (x * g.eval x) = x * (p.eval x * g.eval x) := mul_left_comm ..
  simp_rw [heq]
  rw [integral_add hk hj] at he
  rw [integral_sub hi hj, he, add_sub_cancel_right]

/-- Pairing with the m-th Hermite extracts m! times the top coefficient, even if it happens to vanish. -/
lemma pairing (m : ℕ) (p : ℝ[X]) (hp : p.natDegree ≤ m) :
    (∫ x, p.eval x * (hermiteR m).eval x ∂γ) = m.factorial * p.coeff m := by
  induction m generalizing p with
  | zero =>
    have he := eq_C_of_natDegree_eq_zero (Nat.eq_zero_of_le_zero hp)
    have e (x : ℝ) : p.eval x = p.coeff 0 := by rw [he, eval_C, coeff_C_zero]
    simp [e, hermiteR, hermite_zero]
  | succ m ih =>
    rw [hermiteR_succ, raisePair, ih _ (by
      rw [natDegree_derivative]
      omega), coeff_derivative, Nat.factorial_succ]
    push_cast
    ring

lemma derivative_hermiteR (n : ℕ) : derivative (hermiteR (n + 1)) = (n + 1 : ℝ[X]) * hermiteR n := by
  induction n with
  | zero => simp [hermiteR, hermite_succ, hermite_zero]
  | succ n ih =>
    have h2 : hermiteR (n + 1) = X * hermiteR n - derivative (hermiteR n) := hermiteR_succ n
    calc derivative (hermiteR (n + 1 + 1))
        = hermiteR (n + 1) + X * derivative (hermiteR (n + 1)) - derivative (derivative (hermiteR (n + 1))) := by
          rw [hermiteR_succ (n + 1), derivative_sub, derivative_mul, derivative_X, one_mul]
      _ = hermiteR (n + 1) + (n + 1 : ℝ[X]) * hermiteR (n + 1) := by
          rw [ih, derivative_mul]
          simp only [derivative_add, derivative_natCast, derivative_one, zero_mul, zero_add]
          nth_rw 3 [h2]
          ring
      _ = ((n + 1 : ℕ) + 1 : ℝ[X]) * hermiteR (n + 1) := by
          push_cast
          ring

lemma coeff_hermiteR (k l : ℕ) (h : l ≤ k) : (hermiteR l).coeff k = if l = k then 1 else 0 := by
  split_ifs with hl
  · subst hl
    exact (hermiteR_top l).2
  · exact coeff_eq_zero_of_natDegree_lt ((hermiteR_top l).1.trans_lt (lt_of_le_of_ne h hl))

/-- Orthogonality of the Hermite polynomials in L²(γ): `∫ He_k He_l dγ = k! δ_kl`. -/
theorem hermite_orthogonal (k l : ℕ) :
    ∫ x, (hermiteR k).eval x * (hermiteR l).eval x ∂γ = if k = l then (k.factorial : ℝ) else 0 := by
  wlog h : k ≤ l generalizing k l
  · have e : (fun x => (hermiteR k).eval x * (hermiteR l).eval x) =
        fun x => (hermiteR l).eval x * (hermiteR k).eval x := funext fun x => mul_comm _ _
    rw [e]
    refine (this l k (by omega)).trans ?_
    simp [show k ≠ l by omega, show l ≠ k by omega]
  rw [pairing l (hermiteR k) ((hermiteR_top k).1.trans_le h), coeff_hermiteR l k h]
  by_cases hkl : k = l
  · subst hkl
    simp
  · simp [hkl]

/-- Stein's identity for polynomials: `E[Z g(Z)] = E[g'(Z)]`. -/
lemma stein_poly (g : ℝ[X]) : ∫ x, x * g.eval x ∂γ = ∫ x, (derivative g).eval x ∂γ := by
  have h := raisePair 1 g
  have h1 := polyInt (X * g)
  have h2 := polyInt (derivative g)
  simp only [eval_one, one_mul, derivative_one, eval_zero, zero_mul, integral_zero, eval_sub, eval_mul,
    eval_X] at h h1 h2
  rw [integral_sub h1 h2] at h
  linarith

lemma integrable_comp (q : ℝ[X]) (a b : ℝ) : Integrable (fun w => q.eval (a + b * w)) γ :=
  (polyInt (q.comp (C a + C b * X))).congr (Filter.Eventually.of_forall fun w => by simp)

/-- Stein for an affine shift: `E[W q(a + bW)] = b E[q'(a + bW)]`. -/
lemma stein_affine (q : ℝ[X]) (a b : ℝ) :
    ∫ w, w * q.eval (a + b * w) ∂γ = b * ∫ w, (derivative q).eval (a + b * w) ∂γ := by
  have h := stein_poly (q.comp (C a + C b * X))
  simp only [derivative_comp, derivative_add, derivative_C, zero_add, derivative_mul, derivative_X, mul_one,
    zero_mul, eval_mul, eval_comp, eval_add, eval_C, eval_X] at h
  rw [h, ← integral_const_mul]

/-- One Mehler step for polynomials: `T He_{l+1} = ρ x T He_l - ρ² T He_l'` for `ρ² + s² = 1`. -/
lemma ou_step {ρ s : ℝ} (h : ρ ^ 2 + s ^ 2 = 1) (l : ℕ) (x : ℝ) :
    ∫ w, (hermiteR (l + 1)).eval (ρ * x + s * w) ∂γ =
      ρ * x * ∫ w, (hermiteR l).eval (ρ * x + s * w) ∂γ -
        ρ ^ 2 * ∫ w, (derivative (hermiteR l)).eval (ρ * x + s * w) ∂γ := by
  have hs : s ^ 2 = 1 - ρ ^ 2 := by linarith
  have i1 := integrable_comp (hermiteR l) (ρ * x) s
  have i2 := integrable_comp (derivative (hermiteR l)) (ρ * x) s
  have i3 : Integrable (fun w => w * (hermiteR l).eval (ρ * x + s * w)) γ :=
    (polyInt (X * (hermiteR l).comp (C (ρ * x) + C s * X))).congr
      (Filter.Eventually.of_forall fun w => by simp)
  have e : ∀ w, (hermiteR (l + 1)).eval (ρ * x + s * w) = ρ * x * (hermiteR l).eval (ρ * x + s * w) +
      s * (w * (hermiteR l).eval (ρ * x + s * w)) - (derivative (hermiteR l)).eval (ρ * x + s * w) := by
    intro w
    rw [hermiteR_succ]
    simp only [eval_sub, eval_mul, eval_X]
    ring
  have j1 : Integrable (fun w => ρ * x * (hermiteR l).eval (ρ * x + s * w)) γ := i1.const_mul _
  have j2 : Integrable (fun w => s * (w * (hermiteR l).eval (ρ * x + s * w))) γ := i3.const_mul _
  have j3 : Integrable (fun w => ρ * x * (hermiteR l).eval (ρ * x + s * w) +
      s * (w * (hermiteR l).eval (ρ * x + s * w))) γ := j1.add j2
  simp_rw [e]
  rw [integral_sub j3 i2, integral_add j1 j2, integral_const_mul, integral_const_mul, stein_affine]
  linear_combination (∫ w, (derivative (hermiteR l)).eval (ρ * x + s * w) ∂γ) * h

/-- The Ornstein–Uhlenbeck (Mehler) operator acts diagonally on the Hermite basis:
`∫ He_l(ρx + s w) dγ(w) = ρ^l He_l(x)` for `ρ² + s² = 1`. -/
theorem ou_diag {ρ s : ℝ} (h : ρ ^ 2 + s ^ 2 = 1) (l : ℕ) (x : ℝ) :
    ∫ w, (hermiteR l).eval (ρ * x + s * w) ∂γ = ρ ^ l * (hermiteR l).eval x := by
  have key : ∀ l : ℕ, (∫ w, (hermiteR l).eval (ρ * x + s * w) ∂γ = ρ ^ l * (hermiteR l).eval x) ∧
      ∫ w, (hermiteR (l + 1)).eval (ρ * x + s * w) ∂γ = ρ ^ (l + 1) * (hermiteR (l + 1)).eval x := by
    intro l
    induction l with
    | zero =>
      have h0 : hermiteR 0 = 1 := by simp [hermiteR, hermite_zero]
      have h1 : ∫ w, (hermiteR 1).eval (ρ * x + s * w) ∂γ = ρ * x := by
        rw [ou_step h 0 x, h0]
        simp
      refine ⟨by simp [h0], ?_⟩
      rw [h1]
      simp [hermiteR]
    | succ l ih =>
      refine ⟨ih.2, ?_⟩
      have hd := derivative_hermiteR l
      have hw : ∀ w, (derivative (hermiteR (l + 1))).eval (ρ * x + s * w) =
          (l + 1) * (hermiteR l).eval (ρ * x + s * w) := by
        intro w
        rw [hd]
        simp
      rw [ou_step h (l + 1) x, ih.2]
      simp_rw [hw]
      rw [integral_const_mul, ih.1, hermiteR_succ (l + 1), hd]
      simp only [eval_sub, eval_mul, eval_X, eval_add, eval_natCast, eval_one]
      ring
  exact (key l).1

end TensorEngine.Core.HermiteGauss
