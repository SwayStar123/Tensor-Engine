/- The attention ops of one realisation, locally (see Local.lean): the score contraction per head, the softmax row of the
   query row per head, and the attention output, bounded from their inputs' bounds and per-head squared norms. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedAttention.Local

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset

namespace TensorEngine.Rules.TrainedAttn

open Ops

section Heads

variable {H D T : ℕ}

theorem headOf_hc (hd : Fin H) (o : Fin D) : headOf (hc hd o) = hd := by
  simp [headOf, hc]

/-- A sum over the coordinates of a vector of size H·D is the sum over heads and coordinates within the head. -/
theorem sum_heads (f : Fin (H * D) → ℝ) : ∑ i, f i = ∑ hd, ∑ o, f (hc hd o) := by
  unfold hc
  rw [← Fintype.sum_prod_type']
  exact (Fintype.sum_equiv finProdFinEquiv _ _ (fun _ => rfl)).symm

/-- **The score contraction's change, locally**: with the per-head squared norms |k_{s,h}|² ≤ Kk, |dk_{s,h}|² ≤ Kdk,
    |q_h|² ≤ Kq and the mean squares ms(dq) ≤ Bq, ms(dk_s) ≤ Bk, the change of κ⟨q_h, k_{s,h}⟩ over heads and keys has
    mean square at most 3 κ² D ((Kk + Kdk) Bq + Kq Bk). -/
theorem contract_local (hH : 0 < H) (hT : 0 < T) (κ : ℝ) (q dq : Fin (H * D) → ℝ) (k dk : Fin T → Fin (H * D) → ℝ)
    (Kq Kk Kdk Bq Bk : ℝ) (hq : ∀ hd, headSq q hd ≤ Kq) (hk : ∀ s hd, headSq (k s) hd ≤ Kk)
    (hdk : ∀ s hd, headSq (dk s) hd ≤ Kdk) (hBq : meanSquare (H * D) dq ≤ Bq)
    (hBk : ∀ s, meanSquare (H * D) (dk s) ≤ Bk) :
    msHT (fun hd s => κ * headDot (fun i => q i + dq i) (fun i => k s i + dk s i) hd - κ * headDot q (k s) hd)
      ≤ 3 * κ ^ 2 * D * ((Kk + Kdk) * Bq + Kq * Bk) := by
  have hHR : (0 : ℝ) < H := by exact_mod_cast hH
  have hTR : (0 : ℝ) < T := by exact_mod_cast hT
  have hk0 : 0 ≤ Kk := le_trans (headSq_nonneg _ _) (hk ⟨0, hT⟩ ⟨0, hH⟩)
  have hdk0 : 0 ≤ Kdk := le_trans (headSq_nonneg _ _) (hdk ⟨0, hT⟩ ⟨0, hH⟩)
  have hq0 : 0 ≤ Kq := le_trans (headSq_nonneg _ _) (hq ⟨0, hH⟩)
  have hpt : ∀ hd s, (κ * headDot (fun i => q i + dq i) (fun i => k s i + dk s i) hd - κ * headDot q (k s) hd) ^ 2
      ≤ 3 * κ ^ 2 * ((Kk + Kdk) * headSq dq hd + Kq * headSq (dk s) hd) := by
    intro hd s
    refine (contract_change_sq κ q dq (k s) (dk s) hd).trans ?_
    apply mul_le_mul_of_nonneg_left _ (by positivity)
    have a1 := mul_le_mul_of_nonneg_left (hk s hd) (headSq_nonneg dq hd)
    have a2 := mul_le_mul_of_nonneg_right (hq hd) (headSq_nonneg (dk s) hd)
    have a3 := mul_le_mul_of_nonneg_left (hdk s hd) (headSq_nonneg dq hd)
    nlinarith
  have hsumq : ∑ hd, headSq dq hd = ((H * D : ℕ) : ℝ) * meanSquare (H * D) dq := sum_headSq_ms dq
  have hsumk : ∀ s, ∑ hd, headSq (dk s) hd = ((H * D : ℕ) : ℝ) * meanSquare (H * D) (dk s) :=
    fun s => sum_headSq_ms (dk s)
  have hnn : (0 : ℝ) ≤ ((H * D : ℕ) : ℝ) := Nat.cast_nonneg _
  have hX : 0 ≤ (Kk + Kdk) * Bq + Kq * Bk := by
    have hBq0 : 0 ≤ Bq := le_trans (meanSquare_nonneg _ _) hBq
    have hBk0 : 0 ≤ Bk := le_trans (meanSquare_nonneg _ _) (hBk ⟨0, hT⟩)
    positivity
  have e : ∀ hd s, 3 * κ ^ 2 * ((Kk + Kdk) * headSq dq hd + Kq * headSq (dk s) hd)
      = 3 * κ ^ 2 * (Kk + Kdk) * headSq dq hd + 3 * κ ^ 2 * Kq * headSq (dk s) hd := fun hd s => by ring
  have hA : ∑ hd, ∑ _s : Fin T, headSq dq hd = T * (((H * D : ℕ) : ℝ) * meanSquare (H * D) dq) := by
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [← Finset.mul_sum, hsumq]
  have hB2 : ∑ hd, ∑ s, headSq (dk s) hd = ∑ s, ((H * D : ℕ) : ℝ) * meanSquare (H * D) (dk s) := by
    rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun s _ => hsumk s
  have hB3 : ∑ s, ((H * D : ℕ) : ℝ) * meanSquare (H * D) (dk s) ≤ T * (((H * D : ℕ) : ℝ) * Bk) := by
    calc ∑ s, ((H * D : ℕ) : ℝ) * meanSquare (H * D) (dk s) ≤ ∑ _s : Fin T, ((H * D : ℕ) : ℝ) * Bk :=
          Finset.sum_le_sum fun s _ => mul_le_mul_of_nonneg_left (hBk s) hnn
      _ = T * (((H * D : ℕ) : ℝ) * Bk) := by simp
  have hS : ∑ hd, ∑ s, (κ * headDot (fun i => q i + dq i) (fun i => k s i + dk s i) hd - κ * headDot q (k s) hd) ^ 2
      ≤ 3 * κ ^ 2 * (((H * D : ℕ) : ℝ) * T * ((Kk + Kdk) * Bq + Kq * Bk)) := by
    calc _ ≤ ∑ hd, ∑ s, 3 * κ ^ 2 * ((Kk + Kdk) * headSq dq hd + Kq * headSq (dk s) hd) :=
          Finset.sum_le_sum fun hd _ => Finset.sum_le_sum fun s _ => hpt hd s
      _ = 3 * κ ^ 2 * (Kk + Kdk) * ∑ hd, ∑ _s : Fin T, headSq dq hd
            + 3 * κ ^ 2 * Kq * ∑ hd, ∑ s, headSq (dk s) hd := by
          rw [Finset.sum_congr rfl fun hd _ => Finset.sum_congr rfl fun s _ => e hd s]
          simp only [Finset.sum_add_distrib, ← Finset.mul_sum]
      _ ≤ 3 * κ ^ 2 * (Kk + Kdk) * (T * (((H * D : ℕ) : ℝ) * Bq))
            + 3 * κ ^ 2 * Kq * (T * (((H * D : ℕ) : ℝ) * Bk)) := by
          rw [hA, hB2]
          apply add_le_add
          · apply mul_le_mul_of_nonneg_left _ (by positivity)
            exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hBq hnn) hTR.le
          · exact mul_le_mul_of_nonneg_left hB3 (by positivity)
      _ = _ := by ring
  unfold msHT
  rw [div_le_iff₀ (by positivity)]
  refine hS.trans (le_of_eq ?_)
  push_cast
  ring

/-- |κ⟨q, k⟩| per head is bounded by |κ|√(Kq Kk) (the base scores are bounded: spread attention). -/
theorem scores_abs_local (κ : ℝ) (q : Fin (H * D) → ℝ) (k : Fin T → Fin (H * D) → ℝ) (Kq Kk : ℝ)
    (hq : ∀ hd, headSq q hd ≤ Kq) (hk : ∀ s hd, headSq (k s) hd ≤ Kk) (hd : Fin H) (s : Fin T) :
    |κ * headDot q (k s) hd| ≤ |κ| * Real.sqrt (Kq * Kk) :=
  contract_abs_le κ q (k s) hd Kq Kk (hq hd) (hk s hd)

/-- |⟨x, y⟩| on a head is at most √(Kx Ky). -/
theorem headDot_abs_le (x y : Fin (H * D) → ℝ) (hd : Fin H) (Kx Ky : ℝ) (hx : headSq x hd ≤ Kx)
    (hy : headSq y hd ≤ Ky) : |headDot x y hd| ≤ Real.sqrt (Kx * Ky) := by
  rw [← Real.sqrt_sq_eq_abs]
  apply Real.sqrt_le_sqrt
  calc headDot x y hd ^ 2 ≤ headSq x hd * headSq y hd := headDot_sq_le x y hd
    _ ≤ Kx * Ky := mul_le_mul hx hy (headSq_nonneg y hd) (le_trans (headSq_nonneg x hd) hx)

/-- The score change per head and key is bounded: |dS| ≤ |κ|(√(Kdq Kk) + √(Kq Kdk) + √(Kdq Kdk)). -/
theorem dscores_abs_local (κ : ℝ) (q dq : Fin (H * D) → ℝ) (k dk : Fin T → Fin (H * D) → ℝ)
    (Kq Kk Kdq Kdk : ℝ) (hq : ∀ hd, headSq q hd ≤ Kq) (hk : ∀ s hd, headSq (k s) hd ≤ Kk)
    (hdq : ∀ hd, headSq dq hd ≤ Kdq) (hdk : ∀ s hd, headSq (dk s) hd ≤ Kdk) (hd : Fin H) (s : Fin T) :
    |κ * headDot (fun i => q i + dq i) (fun i => k s i + dk s i) hd - κ * headDot q (k s) hd|
      ≤ |κ| * (Real.sqrt (Kdq * Kk) + Real.sqrt (Kq * Kdk) + Real.sqrt (Kdq * Kdk)) := by
  have e : κ * headDot (fun i => q i + dq i) (fun i => k s i + dk s i) hd - κ * headDot q (k s) hd
      = κ * (headDot dq (k s) hd + headDot q (dk s) hd + headDot dq (dk s) hd) := by
    unfold headDot
    rw [← mul_sub, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    congr 1
    exact Finset.sum_congr rfl fun o _ => by ring
  rw [e, abs_mul]
  apply mul_le_mul_of_nonneg_left _ (abs_nonneg κ)
  calc |headDot dq (k s) hd + headDot q (dk s) hd + headDot dq (dk s) hd|
      ≤ |headDot dq (k s) hd| + |headDot q (dk s) hd| + |headDot dq (dk s) hd| := abs_add_three _ _ _
    _ ≤ _ := add_le_add (add_le_add (headDot_abs_le _ _ hd _ _ (hdq hd) (hk s hd))
        (headDot_abs_le _ _ hd _ _ (hq hd) (hdk s hd))) (headDot_abs_le _ _ hd _ _ (hdq hd) (hdk s hd))

end Heads

end TensorEngine.Rules.TrainedAttn
