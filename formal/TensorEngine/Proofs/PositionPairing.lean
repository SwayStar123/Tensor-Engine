/- Deterministic tested-use pairing for a gradient summed over positions. -/
import TensorEngine.Generated.PositionPairing
import TensorEngine.Proofs.AdamPositions.General

open scoped BigOperators
open MeasureTheory ProbabilityTheory

namespace TensorEngine

private lemma adam_pairing_nonneg_eps (g ε : ℝ) (hε : 0 ≤ ε) :
    |g| - ε ≤ g * (g / (|g| + ε)) := by
  rcases hε.eq_or_lt with rfl | hε
  · by_cases hg : g = 0
    · simp [hg]
    · rcases lt_or_gt_of_ne hg with hgneg | hgpos
      · rw [abs_of_neg hgneg]
        simp only [add_zero, sub_zero]
        have hdiv : g / -g = -1 := by
          field_simp
        rw [hdiv]
        simp
      · rw [abs_of_pos hgpos]
        simp only [add_zero, sub_zero]
        rw [div_self hg]
        simp
  · exact AdamPositions.abs_sub_eps_le_mul_adamFirst hε g

private lemma adam_pairing_nnz (g ε : ℝ) (hε : 0 ≤ ε) :
    |g| - (if g = 0 then (0 : ℝ) else 1) * ε ≤ g * (g / (|g| + ε)) := by
  by_cases hg : g = 0
  · simp [hg]
  · simpa [hg] using adam_pairing_nonneg_eps g ε hε

private lemma aggregate_eq {m n K : ℕ} (δ : Fin K → Fin m → ℝ) (x : Fin K → Fin n → ℝ)
    (G U : Fin m → Fin n → ℝ) (hG : ∀ i r, G i r = ∑ k, δ k i * x k r) :
    ∑ k, ∑ i, δ k i * (∑ r, U i r * x k r) = ∑ i, ∑ r, G i r * U i r := by
  simp_rw [hG, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro r _
  apply Finset.sum_congr rfl
  intro k _
  ring

private lemma block_bound {m n K : ℕ} (δ : Fin K → Fin m → ℝ) (x : Fin K → Fin n → ℝ)
    (G U : Fin m → Fin n → ℝ) (lower : ℝ)
    (hG : ∀ i r, G i r = ∑ k, δ k i * x k r)
    (hlower : lower ≤ ∑ i, ∑ r, G i r * U i r) (h0 : 0 ≤ lower) :
    lower ^ 2 ≤ (∑ k, ∑ i, δ k i ^ 2) * ∑ k, ∑ i, (∑ r, U i r * x k r) ^ 2 := by
  let y : Fin K × Fin m → ℝ := fun q => ∑ r, U q.2 r * x q.1 r
  have hpair : lower ≤ ∑ q : Fin K × Fin m, δ q.1 q.2 * y q := by
    rw [Fintype.sum_prod_type]
    simpa [y, aggregate_eq δ x G U hG] using hlower
  have hsum : 0 ≤ ∑ q : Fin K × Fin m, δ q.1 q.2 * y q := h0.trans hpair
  calc
    lower ^ 2 ≤ (∑ q : Fin K × Fin m, δ q.1 q.2 * y q) ^ 2 :=
      (sq_le_sq₀ h0 hsum).2 hpair
    _ ≤ (∑ q : Fin K × Fin m, δ q.1 q.2 ^ 2) * ∑ q : Fin K × Fin m, y q ^ 2 :=
      Finset.sum_mul_sq_le_sq_mul_sq Finset.univ _ _
    _ = _ := by simp [y, Fintype.sum_prod_type]

theorem position_block_pairing_identity_holds : position_block_pairing_identity := by
  intro m n K δ x ε hε G U hG hU h0
  apply block_bound δ x G U _ hG _ h0
  calc
    (∑ i, ∑ r, |G i r|) - m * n * ε = ∑ i, ∑ r, (|G i r| - ε) := by simp; ring
    _ ≤ ∑ i, ∑ r, G i r * U i r := by
      apply Finset.sum_le_sum
      intro i _
      apply Finset.sum_le_sum
      intro r _
      rw [hU]
      exact adam_pairing_nonneg_eps _ _ hε

theorem position_block_pairing_nnz_identity_holds : position_block_pairing_nnz_identity := by
  intro m n K δ x ε hε G U hG hU h0
  apply block_bound δ x G U _ hG _ h0
  calc
    (∑ i, ∑ r, |G i r|) - (∑ i, ∑ r, if G i r = 0 then (0 : ℝ) else 1) * ε =
        ∑ i, ∑ r, (|G i r| - (if G i r = 0 then (0 : ℝ) else 1) * ε) := by
          simp_rw [Finset.sum_sub_distrib, ← Finset.sum_mul]
    _ ≤ ∑ i, ∑ r, G i r * U i r := by
      apply Finset.sum_le_sum
      intro i _
      apply Finset.sum_le_sum
      intro r _
      rw [hU]
      exact adam_pairing_nnz _ _ hε

theorem adam_gain_on_large_sum_identity_holds : adam_gain_on_large_sum_identity := by
  intro S eps theta V heps htheta hV heps2 hlarge
  have hS2 : eps ^ 2 ≤ S ^ 2 := heps2.trans hlarge
  have habs : eps ≤ |S| := by
    nlinarith [sq_nonneg (eps - |S|), sq_abs S, abs_nonneg S]
  have hden : |S| + eps ≤ 2 * |S| := by linarith
  have hS : S ≠ 0 := by
    intro h
    subst S
    have : 0 < theta * V := mul_pos htheta hV
    nlinarith
  have hdenpos : 0 < |S| + eps := add_pos_of_pos_of_nonneg (abs_pos.mpr hS) heps
  rw [div_pow]
  have hsquare : (|S| + eps) ^ 2 ≤ 4 * S ^ 2 := by
    nlinarith [sq_abs S, sq_nonneg (2 * |S| - (|S| + eps))]
  rw [le_div_iff₀ (by positivity : 0 < (|S| + eps) ^ 2)]
  nlinarith

theorem gaussian_row_abs_sum_identity_holds : gaussian_row_abs_sum_identity := by
  intro Omega _ _ n K c Z s hZ hs hc
  have hpoint : ∀ r omega, (∑ k, c k * (s * Z r k omega)) = s * AdamPositions.lin c (Z r) omega := by
    intro r omega
    simp [AdamPositions.lin, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro k _
    ring
  simp_rw [hpoint, abs_mul, abs_of_pos hs]
  rw [integral_finsetSum _ fun r _ =>
    (((hZ r).memLp_lin c).integrable one_le_two).abs.const_mul s]
  simp_rw [integral_const_mul, (hZ _).integral_abs_lin c hc]
  simp
  ring

theorem positive_part_square_jensen_identity_holds : positive_part_square_jensen_identity := by
  intro Omega _ _ Y C hY hphi
  let m := ∫ omega, Y omega
  by_cases hm : m ≤ C
  · rw [max_eq_left (sub_nonpos.mpr hm)]
    norm_num
    exact integral_nonneg_of_ae (Filter.Eventually.of_forall fun omega ↦ sq_nonneg _)
  · have hmC : 0 < m - C := sub_pos.mpr (lt_of_not_ge hm)
    rw [max_eq_right hmC.le]
    have hpoint : ∀ omega, (m - C) ^ 2 + 2 * (m - C) * (Y omega - m) ≤
        (max 0 (Y omega - C)) ^ 2 := by
      intro omega
      by_cases hy : Y omega ≤ C
      · rw [max_eq_left (sub_nonpos.mpr hy)]
        norm_num
        nlinarith
      · rw [max_eq_right (sub_nonneg.mpr (le_of_not_ge hy))]
        nlinarith [sq_nonneg (Y omega - m)]
    have hlinear : Integrable (fun omega ↦
        (m - C) ^ 2 + 2 * (m - C) * (Y omega - m)) := by
      fun_prop
    have hdev : (∫ omega, Y omega - m) = 0 := by
      rw [integral_sub hY (integrable_const _)]
      simp [m]
    have hconst : Integrable (fun _ : Omega ↦ (m - C) ^ 2) := integrable_const _
    have hscaled : Integrable (fun omega ↦ 2 * (m - C) * (Y omega - m)) := by
      fun_prop
    calc
      (m - C) ^ 2 = ∫ omega, ((m - C) ^ 2 + 2 * (m - C) * (Y omega - m)) := by
        rw [integral_add hconst hscaled, integral_const, integral_const_mul, hdev]
        simp
      _ ≤ ∫ omega, (max 0 (Y omega - C)) ^ 2 :=
        integral_mono hlinear hphi hpoint

end TensorEngine
