/- The first-order gains and step sizes of SGD, sign and Muon for a rank-one gradient (`step_first_order_gain`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Basic.Real.Sign
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Pairing.Lemmas
import TensorEngine.Proofs.Updates

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace StepConstants

lemma sign_sq_eq (r : ℝ) : Real.sign r ^ 2 = if r = 0 then 0 else 1 := by
  by_cases h : r = 0
  · simp [h]
  · simp [h, Updates.real_sign_sq_of_ne_zero h]

lemma sgd_gain (m n : ℕ) (k : ℝ) (δ : Fin m → ℝ) (x : Fin n → ℝ) :
    ∑ i, ∑ j, (k * (δ i * x j)) * (k * (δ i * x j)) = k ^ 2 * (∑ i, δ i ^ 2) * ∑ j, x j ^ 2 := by
  rw [mul_assoc, Finset.sum_mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

lemma sign_gain (m n : ℕ) (k : ℝ) (δ : Fin m → ℝ) (x : Fin n → ℝ) :
    ∑ i, ∑ j, (k * (δ i * x j)) * Real.sign (k * (δ i * x j)) = |k| * (∑ i, |δ i|) * ∑ j, |x j| := by
  simp_rw [Updates.mul_real_sign, abs_mul]
  rw [mul_assoc, Finset.sum_mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.mul_sum]

lemma sign_norm (m n : ℕ) (k : ℝ) (δ : Fin m → ℝ) (x : Fin n → ℝ) :
    ∑ i, ∑ j, Real.sign (k * (δ i * x j)) ^ 2
      = (if k = 0 then (0 : ℝ) else 1)
        * ((∑ i, if δ i = 0 then (0 : ℝ) else 1) * ∑ j, if x j = 0 then (0 : ℝ) else 1) := by
  by_cases hk : k = 0
  · simp [hk]
  rw [if_neg hk, one_mul, Finset.sum_mul_sum]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  rw [sign_sq_eq]
  by_cases hi : δ i = 0 <;> by_cases hj : x j = 0 <;> simp [hi, hj, hk]

lemma double_sum {m n : ℕ} (c : ℝ) (f : Fin m → ℝ) (g : Fin n → ℝ) :
    ∑ i, ∑ j, c * (f i * g j) = c * ((∑ i, f i) * ∑ j, g j) := by
  rw [Finset.sum_mul_sum, Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by rw [Finset.mul_sum]

section Muon

open Matrix

/-- The executed Newton-Schulz quintic. -/
noncomputable def P (t : ℝ) : ℝ := 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5

private lemma sign_sq_of_ne {k : ℝ} (hk : k ≠ 0) : Real.sign k ^ 2 = 1 := Updates.real_sign_sq_of_ne_zero hk

private theorem muon_rank_one_pos (m n steps : ℕ) (eps k : ℝ) (δ : Fin m → ℝ) (x : Fin n → ℝ) (hk : k ≠ 0)
    (hδ : ∃ i, δ i ≠ 0) (hx : ∃ j, x j ≠ 0) :
    (∑ i, ∑ j, (k * (δ i * x j)) * Ops.orthogonalise steps eps (fun i j => k * (δ i * x j)) i j
        = (|k| * Real.sqrt (∑ i, δ i ^ 2) * Real.sqrt (∑ j, x j ^ 2))
          * (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)^[steps]
              ((|k| * Real.sqrt (∑ i, δ i ^ 2) * Real.sqrt (∑ j, x j ^ 2))
                / ((|k| * Real.sqrt (∑ i, δ i ^ 2) * Real.sqrt (∑ j, x j ^ 2)) + eps))) ∧
    (∑ i, ∑ j, (Ops.orthogonalise steps eps (fun i j => k * (δ i * x j)) i j) ^ 2
        = ((fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)^[steps]
              ((|k| * Real.sqrt (∑ i, δ i ^ 2) * Real.sqrt (∑ j, x j ^ 2))
                / ((|k| * Real.sqrt (∑ i, δ i ^ 2) * Real.sqrt (∑ j, x j ^ 2)) + eps))) ^ 2) := by
  set A := ∑ i, δ i ^ 2 with hA
  set B := ∑ j, x j ^ 2 with hB
  have hApos : 0 < A := by
    obtain ⟨i, hi⟩ := hδ
    exact lt_of_lt_of_le (by positivity) (Finset.single_le_sum (f := fun i => δ i ^ 2) (fun i _ => sq_nonneg _)
      (Finset.mem_univ i))
  have hBpos : 0 < B := by
    obtain ⟨j, hj⟩ := hx
    exact lt_of_lt_of_le (by positivity) (Finset.single_le_sum (f := fun j => x j ^ 2) (fun j _ => sq_nonneg _)
      (Finset.mem_univ j))
  set a := Real.sqrt A with ha
  set b := Real.sqrt B with hb
  have ha2 : a ^ 2 = A := Real.sq_sqrt hApos.le
  have hb2 : b ^ 2 = B := Real.sq_sqrt hBpos.le
  have hapos : 0 < a := Real.sqrt_pos.2 hApos
  have hbpos : 0 < b := Real.sqrt_pos.2 hBpos
  set s := |k| * a * b with hs
  have hspos : 0 < s := by positivity
  let U : Matrix (Fin m) (Fin 1) ℝ := Matrix.of fun i _ => Real.sign k * δ i / a
  let V : Matrix (Fin n) (Fin 1) ℝ := Matrix.of fun j _ => x j / b
  let S : Fin 1 → ℝ := fun _ => s
  have hU : Uᵀ * U = 1 := by
    ext p q
    fin_cases p; fin_cases q
    simp only [Matrix.mul_apply, Matrix.transpose_apply, U, Matrix.of_apply, Matrix.one_apply_eq]
    have : ∑ i, Real.sign k * δ i / a * (Real.sign k * δ i / a) = (Real.sign k ^ 2 * A) / a ^ 2 := by
      rw [hA, Finset.mul_sum, Finset.sum_div]
      refine Finset.sum_congr rfl fun i _ => ?_
      field_simp
    rw [this, sign_sq_of_ne hk, ha2]
    field_simp
  have hV : Vᵀ * V = 1 := by
    ext p q
    fin_cases p; fin_cases q
    simp only [Matrix.mul_apply, Matrix.transpose_apply, V, Matrix.of_apply, Matrix.one_apply_eq]
    have : ∑ j, x j / b * (x j / b) = B / b ^ 2 := by
      rw [hB, Finset.sum_div]
      refine Finset.sum_congr rfl fun j _ => ?_
      field_simp
    rw [this, hb2]
    field_simp
  have hG : U * Matrix.diagonal S * Vᵀ = Matrix.of (fun i j => k * (δ i * x j)) := by
    ext i j
    simp only [Matrix.mul_apply, Matrix.diagonal_apply, Matrix.transpose_apply, U, V, S, Fin.sum_univ_one,
      Matrix.of_apply, ite_true, mul_ite, mul_zero]
    have hk' : Real.sign k * |k| = k := by
      rcases lt_or_gt_of_ne hk with h | h
      · rw [Real.sign_of_neg h, abs_of_neg h]; ring
      · rw [Real.sign_of_pos h, abs_of_pos h]; ring
    rw [hs]
    field_simp
    linear_combination (δ i * x j) * hk'
  have hspec := newton_schulz_spectral_identity_holds m n 1 steps eps U S V hU hV
  rw [hG] at hspec
  have hsq : Real.sqrt (∑ k' : Fin 1, S k' ^ 2) = s := by
    simp [S, Real.sqrt_sq hspos.le]
  simp only [hsq] at hspec
  set d := (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)^[steps] (s / (s + eps)) with hd
  have hout : ∀ i j, Ops.orthogonalise steps eps (fun i j => k * (δ i * x j)) i j
      = Real.sign k * δ i / a * d * (x j / b) := by
    intro i j
    have h := congrFun (congrFun hspec i) j
    simp only [Matrix.of_apply, Equiv.symm_apply_apply] at h
    rw [h]
    simp [Matrix.mul_apply, Matrix.diagonal_apply, Matrix.transpose_apply, U, V, d, S]
  refine ⟨?_, ?_⟩
  · simp_rw [hout]
    have : ∀ i j, k * (δ i * x j) * (Real.sign k * δ i / a * d * (x j / b))
        = (k * Real.sign k) * d / (a * b) * (δ i ^ 2 * x j ^ 2) := by
      intro i j; field_simp
    simp_rw [this]
    rw [double_sum, ← hA, ← hB, ← ha2, ← hb2]
    have hk' : k * Real.sign k = |k| := Updates.mul_real_sign k
    rw [hk', hs]
    field_simp
  · simp_rw [hout]
    have : ∀ i j, (Real.sign k * δ i / a * d * (x j / b)) ^ 2
        = (d ^ 2 / (a ^ 2 * b ^ 2) * Real.sign k ^ 2) * (δ i ^ 2 * x j ^ 2) := by
      intro i j; field_simp
    simp_rw [this]
    rw [double_sum, ← hA, ← hB, ← ha2, ← hb2, sign_sq_of_ne hk]
    field_simp

/-- A rank-one gradient k δ xᵀ through Muon: gain and step size (exact; G = 0 gives 0 = 0). -/
theorem muon_rank_one (m n steps : ℕ) (eps k : ℝ) (δ : Fin m → ℝ) (x : Fin n → ℝ) :
    (∑ i, ∑ j, (k * (δ i * x j)) * Ops.orthogonalise steps eps (fun i j => k * (δ i * x j)) i j
        = (|k| * Real.sqrt (∑ i, δ i ^ 2) * Real.sqrt (∑ j, x j ^ 2))
          * (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)^[steps]
              ((|k| * Real.sqrt (∑ i, δ i ^ 2) * Real.sqrt (∑ j, x j ^ 2))
                / ((|k| * Real.sqrt (∑ i, δ i ^ 2) * Real.sqrt (∑ j, x j ^ 2)) + eps))) ∧
    (∑ i, ∑ j, (Ops.orthogonalise steps eps (fun i j => k * (δ i * x j)) i j) ^ 2
        = ((fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)^[steps]
              ((|k| * Real.sqrt (∑ i, δ i ^ 2) * Real.sqrt (∑ j, x j ^ 2))
                / ((|k| * Real.sqrt (∑ i, δ i ^ 2) * Real.sqrt (∑ j, x j ^ 2)) + eps))) ^ 2) := by
  by_cases hG : k ≠ 0 ∧ (∃ i, δ i ≠ 0) ∧ ∃ j, x j ≠ 0
  · exact muon_rank_one_pos m n steps eps k δ x hG.1 hG.2.1 hG.2.2
  have hz : (fun i j => k * (δ i * x j)) = fun (_ : Fin m) (_ : Fin n) => (0 : ℝ) := by
    funext i j
    show k * (δ i * x j) = 0
    by_contra h
    exact hG ⟨left_ne_zero_of_mul h, ⟨i, left_ne_zero_of_mul (right_ne_zero_of_mul h)⟩,
      ⟨j, right_ne_zero_of_mul (right_ne_zero_of_mul h)⟩⟩
  have hs : |k| * Real.sqrt (∑ i, δ i ^ 2) * Real.sqrt (∑ j, x j ^ 2) = 0 := by
    push_neg at hG
    by_cases hk : k = 0
    · simp [hk]
    by_cases hδ : ∃ i, δ i ≠ 0
    · simp [hG hk hδ]
    · push_neg at hδ
      simp [hδ]
  have hp : ∀ s : ℕ, (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)^[s] 0 = 0 :=
    fun s => Function.iterate_fixed (by norm_num) s
  rw [hz, Pairing.orthogonalise_zero, hs, zero_div, hp]
  simp

theorem orthogonalise_rank_one (m n steps : ℕ) (eps sigma : ℝ) (u : Fin m → ℝ) (v : Fin n → ℝ)
    (heps : 0 ≤ eps) (hsigma : 0 < sigma)
    (hu : ∑ i, u i ^ 2 = 1) (hv : ∑ j, v j ^ 2 = 1) :
    Ops.orthogonalise steps eps (fun i j => sigma * u i * v j) =
      fun i j => Updates.nsPoly^[steps] (sigma / (sigma + eps)) * u i * v j := by
  let U : Matrix (Fin m) (Fin 1) ℝ := Matrix.of fun i _ => u i
  let V : Matrix (Fin n) (Fin 1) ℝ := Matrix.of fun j _ => v j
  let S : Fin 1 → ℝ := fun _ => sigma
  have hU : Uᵀ * U = 1 := by
    ext p q
    fin_cases p
    fin_cases q
    change ∑ j, u j * u j = 1
    simpa only [pow_two] using hu
  have hV : Vᵀ * V = 1 := by
    ext p q
    fin_cases p
    fin_cases q
    change ∑ j, v j * v j = 1
    simpa only [pow_two] using hv
  have hG : U * Matrix.diagonal S * Vᵀ = Matrix.of (fun i j => sigma * u i * v j) := by
    ext i j
    simp [Matrix.mul_apply, U, V, S]
    left
    ring
  have h := newton_schulz_spectral_identity_holds m n 1 steps eps U S V hU hV
  rw [hG] at h
  have hsqrt : Real.sqrt (∑ k : Fin 1, S k ^ 2) = sigma := by
    simp [S, Real.sqrt_sq hsigma.le]
  rw [hsqrt] at h
  funext i j
  have hij := congrFun (congrFun h i) j
  simp only [Matrix.of_apply, Equiv.symm_apply_apply] at hij
  rw [hij]
  have hP : (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5) = Updates.nsPoly := rfl
  rw [hP]
  simp [Matrix.mul_apply, U, V, S]
  left
  ring

theorem orthogonalise_rank_one_ne_zero (m n steps : ℕ) (eps sigma : ℝ) (u : Fin m → ℝ) (v : Fin n → ℝ)
    (heps : 0 ≤ eps) (hsigma : 0 < sigma)
    (hu : ∑ i, u i ^ 2 = 1) (hv : ∑ j, v j ^ 2 = 1) :
    Ops.orthogonalise steps eps (fun i j => sigma * u i * v j) ≠ 0 := by
  rw [orthogonalise_rank_one m n steps eps sigma u v heps hsigma hu hv]
  have ht0 : 0 < sigma / (sigma + eps) := div_pos hsigma (by linarith)
  have ht1 : sigma / (sigma + eps) ≤ 121 / 100 := by
    have : sigma ≤ sigma + eps := by linarith
    have := div_le_one (by linarith : 0 < sigma + eps) |>.2 this
    linarith
  obtain ⟨hlo, _⟩ := Updates.nsPoly_iterate_growth ht0.le ht1 steps
  have hp : 0 < Updates.nsPoly^[steps] (sigma / (sigma + eps)) :=
    lt_of_lt_of_le (lt_min (mul_pos (pow_pos (by norm_num) _) ht0) (by norm_num)) hlo
  obtain ⟨i, hi⟩ : ∃ i, u i ≠ 0 := by
    by_contra hzero
    push_neg at hzero
    simp [hzero] at hu
  obtain ⟨j, hj⟩ : ∃ j, v j ≠ 0 := by
    by_contra hzero
    push_neg at hzero
    simp [hzero] at hv
  intro hzero
  have := congrFun (congrFun hzero i) j
  simp [hp.ne', hi, hj] at this

end Muon

end StepConstants
end TensorEngine
