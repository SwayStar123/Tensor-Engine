/- The diagonal block D - (α/2)(D u uᵀ + u uᵀ D) of the Frobenius-normalised spectral map's Jacobian (D = diag f'(t_i),
   u = t / ‖t‖ unit): positive semidefinite iff α (1 + √(μ ν)) ≤ 2, μ = Σ u_i² d_i, ν = Σ u_i² / d_i. The quadratic
   form in y = √D x is |y|² - α (v·y)(z·y), v = √D u, z = u / √D, whose maximum ratio is (1 + √(μ ν)) / 2. -/
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset

namespace TensorEngine.PostFilter

open Matrix Finset

variable {n : ℕ}

/-- The block, written as a matrix. -/
noncomputable def diagBlock (d u : Fin n → ℝ) (α : ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.diagonal d - (α / 2) • (vecMulVec (fun i => d i * u i) u + vecMulVec u (fun i => d i * u i))

/-- Its quadratic form. -/
def diagForm (d u : Fin n → ℝ) (α : ℝ) (x : Fin n → ℝ) : ℝ :=
  ∑ i, d i * x i ^ 2 - α * ((∑ i, d i * u i * x i) * ∑ i, u i * x i)

lemma diagBlock_quad (d u : Fin n → ℝ) (α : ℝ) (x : Fin n → ℝ) :
    x ⬝ᵥ diagBlock d u α *ᵥ x = diagForm d u α x := by
  simp only [diagBlock, diagForm, dotProduct, Matrix.mulVec, Matrix.sub_apply, Matrix.smul_apply, Matrix.add_apply,
    vecMulVec_apply, Matrix.diagonal_apply, smul_eq_mul, sub_mul, add_mul, mul_sub, mul_add, Finset.sum_sub_distrib,
    Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true, Finset.sum_mul_sum]
  have swap : ∑ i, x i * ∑ j, α / 2 * (u i * (d j * u j)) * x j
      = ∑ i, x i * ∑ j, α / 2 * (d i * u i * u j) * x j := by
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  rw [swap, ← two_mul]
  simp only [Finset.mul_sum]
  congr 1
  · exact Finset.sum_congr rfl fun i _ => by ring
  · exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

lemma diagBlock_isHermitian (d u : Fin n → ℝ) (α : ℝ) : (diagBlock d u α).IsHermitian := by
  ext i j
  simp only [diagBlock, conjTranspose_apply, star_trivial, Matrix.sub_apply, Matrix.smul_apply, Matrix.add_apply,
    vecMulVec_apply, Matrix.diagonal_apply]
  by_cases h : i = j
  · subst h
    simp
  · simp only [h, Ne.symm h, ite_false]
    ring

lemma diagBlock_psd_iff (d u : Fin n → ℝ) (α : ℝ) :
    (diagBlock d u α).PosSemidef ↔ ∀ x, 0 ≤ diagForm d u α x := by
  rw [Matrix.posSemidef_iff_dotProduct_mulVec]
  simp only [star_trivial, diagBlock_quad, diagBlock_isHermitian, true_and]

section Core

variable {d u : Fin n → ℝ}

/-- μ = Σ u² d. -/
noncomputable def mu (d u : Fin n → ℝ) : ℝ := ∑ i, u i ^ 2 * d i

/-- ν = Σ u² / d. -/
noncomputable def nu (d u : Fin n → ℝ) : ℝ := ∑ i, u i ^ 2 / d i

lemma exists_ne_zero (hu : ∑ i, u i ^ 2 = 1) : ∃ i, u i ≠ 0 := by
  by_contra h
  push Not at h
  simp [h] at hu

lemma mu_pos (hd : ∀ i, 0 < d i) (hu : ∑ i, u i ^ 2 = 1) : 0 < mu d u := by
  obtain ⟨i, hi⟩ := exists_ne_zero hu
  exact Finset.sum_pos' (fun j _ => mul_nonneg (sq_nonneg _) (hd j).le)
    ⟨i, Finset.mem_univ _, mul_pos (by positivity) (hd i)⟩

lemma nu_pos (hd : ∀ i, 0 < d i) (hu : ∑ i, u i ^ 2 = 1) : 0 < nu d u := by
  obtain ⟨i, hi⟩ := exists_ne_zero hu
  exact Finset.sum_pos' (fun j _ => div_nonneg (sq_nonneg _) (hd j).le)
    ⟨i, Finset.mem_univ _, div_pos (by positivity) (hd i)⟩

/-- Σ ((p d + q) u)² / d = p² μ + 2 p q + q² ν. -/
lemma sum_sq_div (hd : ∀ i, 0 < d i) (hu : ∑ i, u i ^ 2 = 1) (p q : ℝ) :
    ∑ i, ((p * d i + q) * u i) ^ 2 / d i = p ^ 2 * mu d u + 2 * p * q + q ^ 2 * nu d u := by
  have : ∀ i, ((p * d i + q) * u i) ^ 2 / d i
      = p ^ 2 * (u i ^ 2 * d i) + 2 * p * q * u i ^ 2 + q ^ 2 * (u i ^ 2 / d i) := by
    intro i
    have := (hd i).ne'
    field_simp
    ring
  simp only [this, Finset.sum_add_distrib, ← Finset.mul_sum, hu, mul_one, mu, nu]

/-- Cauchy-Schwarz: (Σ c x)² ≤ (Σ c² / d)(Σ d x²). -/
lemma cs (hd : ∀ i, 0 < d i) (c x : Fin n → ℝ) :
    (∑ i, c i * x i) ^ 2 ≤ (∑ i, c i ^ 2 / d i) * ∑ i, d i * x i ^ 2 := by
  have := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun i => c i / Real.sqrt (d i)) (fun i => Real.sqrt (d i) * x i)
  have h1 : ∀ i, c i / Real.sqrt (d i) * (Real.sqrt (d i) * x i) = c i * x i := by
    intro i
    have : Real.sqrt (d i) ≠ 0 := (Real.sqrt_pos.2 (hd i)).ne'
    field_simp
  have h2 : ∀ i, (c i / Real.sqrt (d i)) ^ 2 = c i ^ 2 / d i := by
    intro i
    rw [div_pow, Real.sq_sqrt (hd i).le]
  have h3 : ∀ i, (Real.sqrt (d i) * x i) ^ 2 = d i * x i ^ 2 := by
    intro i
    rw [mul_pow, Real.sq_sqrt (hd i).le]
  simpa only [h1, h2, h3] using this

/-- The sums the form is made of, at x_i = u_i (p + q / d_i) -/
lemma sums_at_witness (hd : ∀ i, 0 < d i) (hu : ∑ i, u i ^ 2 = 1) (p q : ℝ) :
    ∑ i, d i * (u i * (p + q / d i)) ^ 2 = p ^ 2 * mu d u + 2 * p * q + q ^ 2 * nu d u ∧
    ∑ i, d i * u i * (u i * (p + q / d i)) = p * mu d u + q ∧
    ∑ i, u i * (u i * (p + q / d i)) = p + q * nu d u := by
  refine ⟨?_, ?_, ?_⟩
  · rw [← sum_sq_div hd hu p q]
    refine Finset.sum_congr rfl fun i _ => ?_
    have := (hd i).ne'
    field_simp
  · have : ∀ i, d i * u i * (u i * (p + q / d i)) = p * (u i ^ 2 * d i) + q * u i ^ 2 := by
      intro i
      have := (hd i).ne'
      field_simp
    simp only [this, Finset.sum_add_distrib, ← Finset.mul_sum, hu, mul_one, mu]
  · have : ∀ i, u i * (u i * (p + q / d i)) = p * u i ^ 2 + q * (u i ^ 2 / d i) := by
      intro i
      ring
    simp only [this, Finset.sum_add_distrib, ← Finset.mul_sum, hu, mul_one, nu]

lemma form_nonneg_iff (hd : ∀ i, 0 < d i) (hu : ∑ i, u i ^ 2 = 1) {α : ℝ} (hα : 0 ≤ α) :
    (∀ x, 0 ≤ diagForm d u α x) ↔ α * (1 + Real.sqrt (mu d u * nu d u)) ≤ 2 := by
  have hμ := mu_pos hd hu
  have hν := nu_pos hd hu
  set r := Real.sqrt (mu d u * nu d u) with hr
  have hr0 : 0 < r := Real.sqrt_pos.2 (mul_pos hμ hν)
  have hr2 : r ^ 2 = mu d u * nu d u := Real.sq_sqrt (mul_pos hμ hν).le
  set p := Real.sqrt (r / mu d u) with hp
  have hp0 : 0 < p := Real.sqrt_pos.2 (div_pos hr0 hμ)
  have hp2 : p ^ 2 = r / mu d u := Real.sq_sqrt (div_pos hr0 hμ).le
  set q := p⁻¹ with hq
  have hpq : p * q = 1 := mul_inv_cancel₀ hp0.ne'
  have hpμ : p ^ 2 * mu d u = r := by
    rw [hp2]
    field_simp
  have hqν : q ^ 2 * nu d u = r := by
    have : q ^ 2 = mu d u / r := by
      rw [hq, inv_pow, hp2]
      field_simp
    rw [this]
    field_simp
    nlinarith
  constructor
  · intro h
    have key := h (fun i => u i * (p + q / d i))
    obtain ⟨hS, ha, hb⟩ := sums_at_witness hd hu p q
    simp only [diagForm, hS, ha, hb] at key
    have hab : (p * mu d u + q) * (p + q * nu d u) = (1 + r) ^ 2 := by
      have : (p * mu d u + q) * (p + q * nu d u)
          = p ^ 2 * mu d u + p * q * (mu d u * nu d u) + p * q + q ^ 2 * nu d u := by ring
      rw [this, hpq, hpμ, hqν, ← hr2]
      ring
    have hSv : p ^ 2 * mu d u + 2 * p * q + q ^ 2 * nu d u = 2 * (1 + r) := by
      rw [hpμ, hqν]
      nlinarith
    rw [hab, hSv] at key
    have h1 : 0 < 1 + r := by linarith
    nlinarith
  · intro h x
    have hcs := cs hd (fun i => (p * d i + q) * u i) x
    rw [sum_sq_div hd hu p q] at hcs
    have hL : ∑ i, (p * d i + q) * u i * x i = p * ∑ i, d i * u i * x i + q * ∑ i, u i * x i := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    set a := ∑ i, d i * u i * x i
    set b := ∑ i, u i * x i
    set S := ∑ i, d i * x i ^ 2
    have hS0 : 0 ≤ S := Finset.sum_nonneg fun i _ => mul_nonneg (hd i).le (sq_nonneg _)
    have hN : p ^ 2 * mu d u + 2 * p * q + q ^ 2 * nu d u = 2 * (1 + r) := by
      rw [hpμ, hqν]
      nlinarith
    rw [hL, hN] at hcs
    have h4 : 4 * (a * b) ≤ (p * a + q * b) ^ 2 := by nlinarith [sq_nonneg (p * a - q * b)]
    have hab : a * b ≤ (1 + r) / 2 * S := by nlinarith
    unfold diagForm
    nlinarith [mul_le_mul_of_nonneg_left hab hα]

end Core

/-- Row i of M u at α = 1 is ½ (d_i u_i - μ u_i). -/
lemma diagBlock_mulVec_self (d u : Fin n → ℝ) (hu : ∑ i, u i ^ 2 = 1) (i : Fin n) :
    (diagBlock d u 1 *ᵥ u) i = (d i * u i - mu d u * u i) / 2 := by
  simp only [diagBlock, Matrix.mulVec, dotProduct, Matrix.sub_apply, Matrix.smul_apply, Matrix.add_apply,
    vecMulVec_apply, Matrix.diagonal_apply, smul_eq_mul, sub_mul, mul_add, add_mul,
    Finset.sum_sub_distrib, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  have h1 : ∑ j, 1 / 2 * (d i * u i * u j) * u j = 1 / 2 * (d i * u i) := by
    have : ∀ j, 1 / 2 * (d i * u i * u j) * u j = 1 / 2 * (d i * u i) * u j ^ 2 := fun j => by ring
    simp only [this, ← Finset.mul_sum, hu, mul_one]
  have h2 : ∑ j, 1 / 2 * (u i * (d j * u j)) * u j = 1 / 2 * u i * mu d u := by
    have : ∀ j, 1 / 2 * (u i * (d j * u j)) * u j = 1 / 2 * u i * (u j ^ 2 * d j) := fun j => by ring
    simp only [this, ← Finset.mul_sum, mu]
  rw [h1, h2]
  ring

lemma form_self (d u : Fin n → ℝ) (hu : ∑ i, u i ^ 2 = 1) : diagForm d u 1 u = 0 := by
  have : ∑ i, d i * u i * u i = mu d u := Finset.sum_congr rfl fun i _ => by ring
  have h2 : ∑ i, d i * u i ^ 2 = mu d u := Finset.sum_congr rfl fun i _ => by ring
  have h3 : ∑ i, u i * u i = 1 := by simpa [sq] using hu
  simp only [diagForm, this, h2, h3]
  ring

/-- Du = c u makes the Cauchy-Schwarz product μ ν equal to 1. -/
lemma mu_nu_of_parallel {d u : Fin n → ℝ} (hd : ∀ i, 0 < d i) (hu : ∑ i, u i ^ 2 = 1) {c : ℝ}
    (hc : ∀ i, d i * u i = c * u i) : mu d u * nu d u = 1 := by
  have hμ : mu d u = c := by
    have : ∀ i, u i ^ 2 * d i = c * u i ^ 2 := fun i => by
      have := hc i
      calc u i ^ 2 * d i = u i * (d i * u i) := by ring
        _ = c * u i ^ 2 := by rw [this]; ring
    simp only [mu, this, ← Finset.mul_sum, hu, mul_one]
  have hc0 : 0 < c := hμ ▸ mu_pos hd hu
  have hν : nu d u = 1 / c := by
    have : ∀ i, u i ^ 2 / d i = u i ^ 2 / c := fun i => by
      by_cases h : u i = 0
      · simp [h]
      · have := hc i
        have : d i = c := mul_right_cancel₀ h (by rw [this])
        rw [this]
    simp only [nu, this, div_eq_mul_inv, ← Finset.sum_mul, hu, one_mul]
  rw [hμ, hν]
  field_simp

end TensorEngine.PostFilter
