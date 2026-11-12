/- Arithmetic and finite-sum steps of P51 §4.5 (a sum of transposed vectors): a symmetric idempotent matrix contracts
   (`proj_sq_le`), vectors with ‖b_k‖² ≤ c_k² Δ_k sum to ‖Σ b_k‖² ≤ (Σ c_k²)(Σ Δ_k) (`sum_family_sq_le`), and the site
   arithmetic under u/d ≤ ε²/(1024 J² (1 + R)) (`site_arith`). -/
import TensorEngine.Proofs.TransposeBounds.Event

open Finset

namespace TensorEngine.TransposeBounds

/-- ‖P z‖² = ⟨z, P z⟩ for a symmetric idempotent P.
    PLAN. Expand the square as (Σ_j P i j z j)(Σ_k P i k z k), swap the i-sum inside, use symmetry on the first factor
    and `hi` to collapse Σ_i P j i P i k = P j k. -/
theorem proj_inner {N : ℕ} (P : Fin N → Fin N → ℝ) (hs : ∀ i j, P i j = P j i)
    (hi : ∀ i j, ∑ k, P i k * P k j = P i j) (z : Fin N → ℝ) :
    ∑ i, (∑ j, P i j * z j) ^ 2 = ∑ i, z i * ∑ j, P i j * z j := by
  sorry

/-- A symmetric idempotent matrix contracts.
    PLAN. With a = Σ (P z)_i² and b = Σ z_i²: a = Σ z_i (P z)_i (`proj_inner`), so a² ≤ b a by
    `Finset.sum_mul_sq_le_sq_mul_sq`; a ≥ 0, hence a ≤ b (trivial when a = 0). -/
theorem proj_sq_le {N : ℕ} (P : Fin N → Fin N → ℝ) (hs : ∀ i j, P i j = P j i)
    (hi : ∀ i j, ∑ k, P i k * P k j = P i j) (z : Fin N → ℝ) :
    ∑ i, (∑ j, P i j * z j) ^ 2 ≤ ∑ i, z i ^ 2 := by
  sorry

/-- Triangle inequality and Cauchy–Schwarz for a finite family of vectors.
    PLAN. In `EuclideanSpace ℝ (Fin N)` (`WithLp.toLp 2`, `EuclideanSpace.real_norm_sq_eq`): ‖Σ b_k‖ ≤ Σ ‖b_k‖
    (`norm_sum_le`) ≤ Σ c_k √Δ_k, whose square is ≤ (Σ c_k²)(Σ Δ_k) (`Finset.sum_mul_sq_le_sq_mul_sq`,
    `Real.sq_sqrt`). -/
theorem sum_family_sq_le {ι : Type*} {N : ℕ} (S : Finset ι) (b : ι → Fin N → ℝ) (c Δ : ι → ℝ)
    (hc : ∀ k ∈ S, 0 ≤ c k) (hΔ : ∀ k ∈ S, 0 ≤ Δ k) (hb : ∀ k ∈ S, ∑ j, b k j ^ 2 ≤ c k ^ 2 * Δ k) :
    ∑ j, (∑ k ∈ S, b k j) ^ 2 ≤ (∑ k ∈ S, c k ^ 2) * ∑ k ∈ S, Δ k := by
  sorry

/-- **The site arithmetic** (P51 §4.5 with condition (1.4)). a = ‖A‖² is the part of the summed vector outside the
    consumers' forward span, within (4√(du) + 4u) D of (d − r) D, r ≤ u the span's rank; b = ‖B‖² is the part inside,
    at most Σ_k (√m_k + 5√u)² D. Then (1 − ε) D ≤ (a + b)/d ≤ (1 + R + ε) D and (1 + R) b ≤ (R + ε)(a + b),
    R = Σ m_k / d.
    PLAN. x := u/d, so √x ≤ ε/32, x ≤ ε²/1024, J x ≤ ε²/1024 and R J x ≤ ε²/1024 (from `hsite`, J ≥ 1, R/(1+R) ≤ 1).
    (i) a/d ≥ (1 − x − 4√x − 4x) D ≥ (1 − ε/4) D and a/d ≤ (1 + 4√x + 4x) D ≤ (1 + ε/4) D (√(du) = d√x).
    (ii) Σ_k (√m_k + 5√u)² = Σ m_k + 10 √u Σ √m_k + 25 |S| u with (Σ_k √m_k)² ≤ |S| Σ m_k
    (`Finset.sum_mul_sq_le_sq_mul_sq` or `inner_mul_le_norm_mul_norm`), so b/d ≤ (R + 10 √(R J x) + 25 J x) D
    ≤ (R + ε/2) D.
    (iii) upper: (a + b)/d ≤ (1 + R + 3ε/4) D; lower: b ≥ 0; third: (1 − ε) b ≤ (R + ε) a from
    (1 − ε)(R + ε/2) ≤ (R + ε)(1 − ε/4), valid for 0 < ε ≤ 1, R ≥ 0. -/
theorem site_arith {ι : Type*} (S : Finset ι) (mm : ι → ℝ) {d u ε D r a b : ℝ} {J : ℕ}
    (hd : 0 < d) (hm : ∀ k ∈ S, 0 ≤ mm k) (hJ : S.card ≤ J) (hJ1 : 1 ≤ J) (hr0 : 0 ≤ r) (hru : r ≤ u)
    (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hsite : u / d ≤ ε ^ 2 / (1024 * J ^ 2 * (1 + ∑ k ∈ S, mm k / d)))
    (hD : 0 ≤ D) (hb0 : 0 ≤ b)
    (ha : |a - (d - r) * D| ≤ (4 * √(d * u) + 4 * u) * D)
    (hb : b ≤ (∑ k ∈ S, (√(mm k) + 5 * √u) ^ 2) * D) :
    (1 - ε) * D ≤ (a + b) / d ∧ (a + b) / d ≤ (1 + ∑ k ∈ S, mm k / d + ε) * D ∧
      (1 + ∑ k ∈ S, mm k / d) * b ≤ (∑ k ∈ S, mm k / d + ε) * (a + b) := by
  sorry

end TensorEngine.TransposeBounds
