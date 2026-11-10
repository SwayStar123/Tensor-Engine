/- The Gaussian P_eff (claim `gaussian_effective_positions`): regression formula, diagonal and equicorrelation bounds,
   and that vanishing covariance alone does not make P_eff diverge. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Data.Fin.VecNotation
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Analysis.Real.Pi.Bounds

namespace TensorEngine.SignStein

/-- Eq. (6): c = γ/√S_ii, v = Q - c², P_eff = (c² + v)/c² = Q S_ii/γ²; v ≥ 0 given the Cauchy–Schwarz step
    γ² ≤ S_ii Q, assumed here (proved for Gram covariances in `positions_effective` (a)). -/
theorem regression {P : ℕ} (S : Fin P → Fin P → ℝ) (g : Fin P → ℝ) (i : Fin P)
    (hS : 0 < S i i) (hQ : 0 < ∑ p, ∑ q, g p * g q * S p q) (hγ : ∑ p, S i p * g p ≠ 0) :
    let γ := ∑ p, S i p * g p
    let Q := ∑ p, ∑ q, g p * g q * S p q
    let c := γ / Real.sqrt (S i i)
    (c ^ 2 + (Q - c ^ 2)) / c ^ 2 = Q * S i i / γ ^ 2 ∧ (γ ^ 2 ≤ S i i * Q → 0 ≤ Q - c ^ 2) := by
  intro γ Q c
  have hγ' : γ ≠ 0 := hγ
  have hsq : Real.sqrt (S i i) ^ 2 = S i i := Real.sq_sqrt hS.le
  have hc2 : c ^ 2 = γ ^ 2 / S i i := by simp only [c, div_pow, hsq]
  have hγ2 : 0 < γ ^ 2 := lt_of_le_of_ne (sq_nonneg _) (Ne.symm (pow_ne_zero 2 hγ'))
  refine ⟨?_, fun h => ?_⟩
  · rw [hc2]
    field_simp
    ring
  · rw [hc2, sub_nonneg, div_le_iff₀ hS]
    linarith

/-- Independent positions: P_eff = Σ_p (g_p σ_p)²/(g_i σ_i)², Θ(P) when the products are comparable. -/
theorem diagonal {P : ℕ} (σ g : Fin P → ℝ) (i : Fin P) (hi : g i * σ i ≠ 0) :
    (∑ p, ∑ q, g p * g q * (if p = q then σ p ^ 2 else 0)) * σ i ^ 2
        / (∑ p, (if i = p then σ i ^ 2 else 0) * g p) ^ 2 = ∑ p, (g p * σ p) ^ 2 / (g i * σ i) ^ 2 ∧
    ∀ m M : ℝ, 0 < m → (∀ p, m ≤ |g p * σ p| ∧ |g p * σ p| ≤ M) →
      P * m ^ 2 / M ^ 2 ≤ ∑ p, (g p * σ p) ^ 2 / (g i * σ i) ^ 2 ∧
      ∑ p, (g p * σ p) ^ 2 / (g i * σ i) ^ 2 ≤ P * M ^ 2 / m ^ 2 := by
  have hg : g i ≠ 0 := left_ne_zero_of_mul hi
  have hσ : σ i ≠ 0 := right_ne_zero_of_mul hi
  have hQ : ∑ p, ∑ q, g p * g q * (if p = q then σ p ^ 2 else 0) = ∑ p, (g p * σ p) ^ 2 := by
    refine Finset.sum_congr rfl fun p _ => ?_
    simp only [mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, if_true]
    ring
  have hγ : ∑ p, (if i = p then σ i ^ 2 else 0) * g p = σ i ^ 2 * g i := by
    simp only [ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, if_true]
  have hpos : 0 < (g i * σ i) ^ 2 := lt_of_le_of_ne (sq_nonneg _) (Ne.symm (pow_ne_zero 2 hi))
  refine ⟨?_, fun m M hm hb => ?_⟩
  · rw [hQ, hγ, ← Finset.sum_div]
    field_simp
  · have hM : 0 < M := lt_of_lt_of_le hm ((hb i).1.trans (hb i).2)
    have hsq : ∀ p, m ^ 2 ≤ (g p * σ p) ^ 2 ∧ (g p * σ p) ^ 2 ≤ M ^ 2 := fun p => by
      rw [← sq_abs (g p * σ p)]
      exact ⟨pow_le_pow_left₀ hm.le (hb p).1 2, pow_le_pow_left₀ (abs_nonneg _) (hb p).2 2⟩
    have hterm : ∀ p, m ^ 2 / M ^ 2 ≤ (g p * σ p) ^ 2 / (g i * σ i) ^ 2 ∧
        (g p * σ p) ^ 2 / (g i * σ i) ^ 2 ≤ M ^ 2 / m ^ 2 := fun p => by
      have hm2 : 0 < m ^ 2 := by positivity
      have hM2 : 0 < M ^ 2 := by positivity
      constructor
      · rw [div_le_div_iff₀ hM2 hpos]
        nlinarith [(hsq p).1, (hsq i).2]
      · rw [div_le_div_iff₀ hpos hm2]
        nlinarith [(hsq p).2, (hsq i).1]
    have hcard : ∀ x : ℝ, ∑ _p : Fin P, x = P * x := fun x => by simp
    constructor
    · calc (P : ℝ) * m ^ 2 / M ^ 2 = ∑ _p : Fin P, m ^ 2 / M ^ 2 := by rw [hcard]; ring
        _ ≤ _ := Finset.sum_le_sum fun p _ => (hterm p).1
    · calc ∑ p, (g p * σ p) ^ 2 / (g i * σ i) ^ 2 ≤ ∑ _p : Fin P, M ^ 2 / m ^ 2 :=
            Finset.sum_le_sum fun p _ => (hterm p).2
        _ = P * M ^ 2 / m ^ 2 := by rw [hcard]; ring

/-- Correlations with the tested position at least ρ₀ > 0, coefficients of one sign: P_eff ≤ ρ₀⁻². -/
theorem equicorrelated {P : ℕ} (S : Fin P → Fin P → ℝ) (g : Fin P → ℝ) (i : Fin P) (ρ₀ : ℝ)
    (hρ : 0 < ρ₀) (hS : 0 < S i i) (hd : ∀ p, 0 ≤ S p p) (hcs : ∀ p q, S p q ≤ Real.sqrt (S p p * S q q))
    (hcor : ∀ p, ρ₀ * Real.sqrt (S i i * S p p) ≤ S i p) (hg : ∀ p, 0 ≤ g p) (hγ : ∑ p, S i p * g p ≠ 0) :
    (∑ p, ∑ q, g p * g q * S p q) * S i i / (∑ p, S i p * g p) ^ 2 ≤ 1 / ρ₀ ^ 2 := by
  set T := ∑ p, g p * Real.sqrt (S p p) with hT
  have hT0 : 0 ≤ T := Finset.sum_nonneg fun p _ => mul_nonneg (hg p) (Real.sqrt_nonneg _)
  have hQ : ∑ p, ∑ q, g p * g q * S p q ≤ T ^ 2 := by
    rw [sq, hT, Finset.sum_mul_sum]
    refine Finset.sum_le_sum fun p _ => Finset.sum_le_sum fun q _ => ?_
    have h := hcs p q
    rw [Real.sqrt_mul (hd p)] at h
    have := mul_nonneg (hg p) (hg q)
    nlinarith
  have hγ' : ρ₀ * Real.sqrt (S i i) * T ≤ ∑ p, S i p * g p := by
    rw [hT, Finset.mul_sum]
    refine Finset.sum_le_sum fun p _ => ?_
    have h := hcor p
    rw [Real.sqrt_mul hS.le] at h
    have := hg p
    nlinarith
  have hl0 : 0 ≤ ρ₀ * Real.sqrt (S i i) * T := by positivity
  have hγpos : 0 < ∑ p, S i p * g p := lt_of_le_of_ne (hl0.trans hγ') (Ne.symm hγ)
  have hsq : Real.sqrt (S i i) ^ 2 = S i i := Real.sq_sqrt hS.le
  rw [div_le_div_iff₀ (pow_pos hγpos 2) (pow_pos hρ 2)]
  have h1 : (ρ₀ * Real.sqrt (S i i) * T) ^ 2 ≤ (∑ p, S i p * g p) ^ 2 := pow_le_pow_left₀ hl0 hγ' 2
  have h2 : (ρ₀ * Real.sqrt (S i i) * T) ^ 2 = ρ₀ ^ 2 * S i i * T ^ 2 := by rw [mul_pow, mul_pow, hsq]
  have h3 : (∑ p, ∑ q, g p * g q * S p q) * S i i * ρ₀ ^ 2 ≤ T ^ 2 * S i i * ρ₀ ^ 2 := by
    have : 0 ≤ S i i * ρ₀ ^ 2 := by positivity
    nlinarith
  nlinarith

/-- S = I₂: g = (ε, 0) has tested covariance ε and P_eff = 1; g = (ε, 1) has P_eff = 1 + ε⁻². -/
theorem vanishing_covariance (ε : ℝ) (hε : ε ≠ 0) :
    let S : Fin 2 → Fin 2 → ℝ := fun p q => if p = q then 1 else 0
    (∑ p, S 0 p * ![ε, 0] p = ε ∧
      (∑ p, ∑ q, ![ε, 0] p * ![ε, 0] q * S p q) * S 0 0 / (∑ p, S 0 p * ![ε, 0] p) ^ 2 = 1) ∧
    (∑ p, ∑ q, ![ε, 1] p * ![ε, 1] q * S p q) * S 0 0 / (∑ p, S 0 p * ![ε, 1] p) ^ 2 = 1 + 1 / ε ^ 2 := by
  intro S
  simp only [S, Fin.sum_univ_two, Fin.isValue, Matrix.cons_val_zero, Matrix.cons_val_one]
  norm_num
  refine ⟨?_, ?_⟩
  · field_simp
  · field_simp

/-- The Gaussian sum n + (2/π) n(n-1)ρ² lies in [D/2, D]. -/
theorem gaussian_sum_diluted (n : ℕ) (ρ : ℝ) (hρ : ρ ^ 2 ≤ 1) :
    (n + n ^ 2 * ρ ^ 2) / 2 ≤ n + 2 / Real.pi * (n * (n - 1)) * ρ ^ 2 ∧
    n + 2 / Real.pi * (n * (n - 1)) * ρ ^ 2 ≤ n + n ^ 2 * ρ ^ 2 := by
  have hpi : 1 / 2 ≤ 2 / Real.pi ∧ 2 / Real.pi ≤ 1 := by
    have h3 := Real.pi_gt_three
    have h4 := Real.pi_le_four
    constructor
    · rw [div_le_div_iff₀ (by norm_num) Real.pi_pos]; linarith
    · rw [div_le_one Real.pi_pos]; linarith
  have hn : (0 : ℝ) ≤ n * (n - 1) := by
    rcases Nat.eq_zero_or_pos n with h | h
    · simp [h]
    · have : (1 : ℝ) ≤ n := by exact_mod_cast h
      nlinarith
  have hr : 0 ≤ ρ ^ 2 := sq_nonneg ρ
  have hk : 0 ≤ (n : ℝ) * (n - 1) * ρ ^ 2 := mul_nonneg hn hr
  have hn0 : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  constructor
  · nlinarith [mul_le_mul_of_nonneg_right hpi.1 hk, mul_le_mul_of_nonneg_left hρ hn0]
  · nlinarith [mul_le_mul_of_nonneg_right hpi.2 hk, mul_nonneg hn0 hr]

end TensorEngine.SignStein
