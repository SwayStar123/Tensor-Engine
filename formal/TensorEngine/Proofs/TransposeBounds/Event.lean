/- The deterministic core of P51 Theorem 1A (`pro_answers/p51.txt` §2.3, constants as refereed): on the event of
   Lemma 3 for the forward table (‖T s‖ ≤ (√ρ + 2√x) ‖s‖ on the forward span S) and for the fresh transpose table Ξ
   (its complement part ‖P_S^⊥ Ξ c‖² within (4√x + 4x) ‖c‖² of (1 - q) ‖c‖², q = dim S / d ≤ x), a transposed output
   y = Tᵀδ that Lemma 2 writes as p + P_S^⊥ Ξ c (p ∈ S, ‖c‖ = ‖δ‖) has
   (1 - 5x - 4√x) ‖δ‖² ≤ ‖y‖² ≤ (1 + ρ + 4 (1 + √ρ) √x + 8x) ‖δ‖². Dividing by d: R = ‖y‖² / d, ρ Q = ‖δ‖² / d. -/
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Sqrt

open scoped RealInnerProductSpace

namespace TensorEngine.TransposeBounds

variable {F G K : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F] [NormedAddCommGroup G]
  [InnerProductSpace ℝ G] [NormedAddCommGroup K] [InnerProductSpace ℝ K]

/-- **Theorem 1A's deterministic core.** T the matrix, S the span of its forward inputs, y its transposed output on δ
(⟪s, y⟫ = ⟪T s, δ⟫ on S), Ξ the fresh transpose table, Pc its projection off S (P_S^⊥), x = t / d. -/
theorem transpose_event_bound (S : Submodule ℝ F) (T : F →ₗ[ℝ] G) (Ξ : K →ₗ[ℝ] F) (Pc : F →ₗ[ℝ] F)
    (δ : G) (y p : F) (c : K) (ρ x q : ℝ) (hρ : 0 ≤ ρ) (hx : 0 ≤ x) (hq0 : 0 ≤ q) (hqx : q ≤ x)
    (hadj : ∀ s ∈ S, ⟪s, y⟫ = ⟪T s, δ⟫)
    (hop : ∀ s ∈ S, ‖T s‖ ≤ (√ρ + 2 * √x) * ‖s‖)
    (hPc : ∀ s ∈ S, ∀ u, ⟪s, Pc u⟫ = 0)
    (hgram : ∀ c', |‖Pc (Ξ c')‖ ^ 2 - (1 - q) * ‖c'‖ ^ 2| ≤ (4 * √x + 4 * x) * ‖c'‖ ^ 2)
    (hp : p ∈ S) (hy : y = p + Pc (Ξ c)) (hc : ‖c‖ = ‖δ‖) :
    (1 - (5 * x + 4 * √x)) * ‖δ‖ ^ 2 ≤ ‖y‖ ^ 2 ∧
      ‖y‖ ^ 2 ≤ (1 + ρ + (4 * (1 + √ρ) * √x + 8 * x)) * ‖δ‖ ^ 2 := by
  set v := Pc (Ξ c)
  have hpv : ⟪p, v⟫ = 0 := hPc p hp _
  have hsplit : ‖y‖ ^ 2 = ‖p‖ ^ 2 + ‖v‖ ^ 2 := by
    rw [hy, norm_add_sq_real, hpv]
    ring
  -- ‖p‖² = ⟪p, y⟫ = ⟪T p, δ⟫ ≤ (√ρ + 2√x) ‖p‖ ‖δ‖
  have hpp : ‖p‖ ^ 2 ≤ (√ρ + 2 * √x) * ‖p‖ * ‖δ‖ := by
    have h1 : ‖p‖ ^ 2 = ⟪T p, δ⟫ := by
      rw [← hadj p hp, hy, inner_add_right, hpv, add_zero, real_inner_self_eq_norm_sq]
    rw [h1]
    exact (real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right (hop p hp) (norm_nonneg _))
  have ha : 0 ≤ √ρ + 2 * √x := by positivity
  have hp1 : ‖p‖ ≤ (√ρ + 2 * √x) * ‖δ‖ := by
    rcases (norm_nonneg p).eq_or_lt with h0 | h0
    · rw [← h0]
      positivity
    · nlinarith
  have hp2 : ‖p‖ ^ 2 ≤ (ρ + 4 * √ρ * √x + 4 * x) * ‖δ‖ ^ 2 := by
    have := pow_le_pow_left₀ (norm_nonneg p) hp1 2
    have hr : √ρ ^ 2 = ρ := Real.sq_sqrt hρ
    have hs : √x ^ 2 = x := Real.sq_sqrt hx
    nlinarith
  have hg := abs_le.1 (hgram c)
  rw [hc] at hg
  have hd : 0 ≤ ‖δ‖ ^ 2 := by positivity
  have hsx : 0 ≤ √x := Real.sqrt_nonneg x
  have hsr : 0 ≤ √ρ := Real.sqrt_nonneg ρ
  constructor
  · nlinarith [sq_nonneg ‖p‖, mul_le_mul_of_nonneg_right hqx hd]
  · nlinarith [mul_le_mul_of_nonneg_right hq0 hd]

/-- Condition (1.3) of P51 (n ≥ 1024 (1 + ρ) t ε⁻², d ≥ n) makes both errors at most ε. -/
theorem event_errors_le (ρ x ε : ℝ) (hρ : 0 ≤ ρ) (hx : 0 ≤ x) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hn : x ≤ ε ^ 2 / (1024 * (1 + ρ))) :
    5 * x + 4 * √x ≤ ε ∧ 4 * (1 + √ρ) * √x + 8 * x ≤ ε := by
  have h1 : 0 < 1 + ρ := by linarith
  have hx1 : x * (1024 * (1 + ρ)) ≤ ε ^ 2 := (le_div_iff₀ (by positivity)).1 hn
  have hsx : 0 ≤ √x := Real.sqrt_nonneg x
  have hsr : 0 ≤ √ρ := Real.sqrt_nonneg ρ
  have hs : √x ^ 2 = x := Real.sq_sqrt hx
  have hr : √ρ ^ 2 = ρ := Real.sq_sqrt hρ
  -- 32 √x √(1 + ρ) ≤ ε, and (1 + √ρ)² ≤ 2 (1 + ρ)
  have hsq : (32 * √x * (1 + √ρ)) ^ 2 ≤ 2 * ε ^ 2 := by
    have : (1 + √ρ) ^ 2 ≤ 2 * (1 + ρ) := by nlinarith [sq_nonneg (1 - √ρ)]
    nlinarith [mul_le_mul_of_nonneg_left this (by positivity : (0 : ℝ) ≤ 1024 * x)]
  have hlin : 32 * √x * (1 + √ρ) ≤ 3 / 2 * ε := by
    have h0 : 0 ≤ 32 * √x * (1 + √ρ) := by positivity
    nlinarith [sq_nonneg (32 * √x * (1 + √ρ) - 3 / 2 * ε)]
  have hxe : x ≤ ε ^ 2 / 1024 := by
    rw [le_div_iff₀ (by norm_num)]
    nlinarith
  have hx2 : 32 * √x ≤ 3 / 2 * ε := by nlinarith
  constructor <;> nlinarith [sq_nonneg ε]

end TensorEngine.TransposeBounds
