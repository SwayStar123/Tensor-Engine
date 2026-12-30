import TensorEngine.Proofs.StreamMix
/-! The `iters ≥ 2` assumption exposes a final column normalization whose input has
row mass below one.  At `iters = 1`, the input to the only column step is
`softmax + eps`, whose row mass is `1 + n * eps`, so this argument is unavailable. -/


open Finset

namespace TensorEngine.HyperDepth

open Ops

/-- One row step of a positive matrix: column `j`'s mass `c` becomes `s` with `s (c + n eps) ≤ n c`
(per row, `x / (x + eps) (c + n eps)² ≤ c² + n² eps x` is `eps (c - n x)² ≥ 0`). -/
theorem rows_column_tangent {n : ℕ} {eps : ℝ} (heps : 0 ≤ eps) (X : Fin n → Fin n → ℝ)
    (hX : ∀ i j, 0 < X i j) (j : Fin n) :
    (∑ i, sinkhornRows eps X i j) * ((∑ i, X i j) + n * eps) ≤ n * ∑ i, X i j := by
  set c := ∑ i, X i j
  have hc : 0 < c := sum_pos (fun i _ => hX i j) ⟨j, mem_univ _⟩
  have hd : 0 < c + n * eps := by positivity
  have hterm (i : Fin n) : sinkhornRows eps X i j * (c + n * eps) ^ 2 ≤ c ^ 2 + n ^ 2 * eps * X i j := by
    have hx := hX i j
    have hr : X i j ≤ ∑ k, X i k := single_le_sum (fun k _ => (hX i k).le) (mem_univ j)
    have hxe : 0 < X i j + eps := by linarith
    rw [sinkhornRows_apply]
    calc X i j / ((∑ k, X i k) + eps) * (c + n * eps) ^ 2
        ≤ X i j / (X i j + eps) * (c + n * eps) ^ 2 := by gcongr
      _ ≤ _ := by
        rw [div_mul_eq_mul_div, div_le_iff₀ hxe]
        nlinarith [mul_nonneg heps (sq_nonneg (c - n * X i j))]
  have hs := sum_le_sum fun i (_ : i ∈ univ) => hterm i
  rw [← sum_mul, sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, ← mul_sum] at hs
  refine le_of_mul_le_mul_right ?_ hd
  nlinarith [hs]

/-- **The leakage mass bound.** After at least two iterations every column of the executed Sinkhorn mixer, for any
logits and any `eps ≥ 0`, sums to at most `1 / (1 + eps/n + eps²)`: the last round's row step leaves column mass
`s ≤ n c / (c + n eps)` from an input column `c ≤ 1`, and its column step maps `s` to `s / (s + eps)`. -/
theorem sinkhorn_column_mass_le {n iters : ℕ} {eps : ℝ} (heps : 0 ≤ eps) (hiters : 2 ≤ iters)
    (Z : Fin n → Fin n → ℝ) (j : Fin n) :
    ∑ i, sinkhorn iters eps Z i j ≤ 1 / (1 + eps / n + eps ^ 2) := by
  obtain ⟨r, rfl⟩ := Nat.exists_eq_add_of_le hiters
  set X := sinkhorn (r + 1) eps Z
  have hX : ∀ i j, 0 < X i j := (sinkhorn_exec_defect eps heps (r + 1) Z).1
  have hn : (0 : ℝ) < n := by exact_mod_cast Fin.pos j
  have hc : 0 < ∑ i, X i j := sum_pos (fun i _ => hX i j) ⟨j, mem_univ _⟩
  have hc1 : ∑ i, X i j ≤ 1 := by
    have h := (sinkhorn_exec_defect eps heps (r + 1) Z).2.1 j
    have h0 : 0 ≤ eps / (n * (1 + n * eps) + eps) := by positivity
    linarith
  have ht := rows_column_tangent heps X hX j
  set s := ∑ i, sinkhornRows eps X i j
  have hs : 0 < s := sum_pos (fun i _ => (rows_step eps heps X hX).1 i j) ⟨j, mem_univ _⟩
  have hkey : s * (1 + n * eps) ≤ n := by
    refine le_of_mul_le_mul_right ?_ hc
    nlinarith [mul_le_mul_of_nonneg_left hc1 (by positivity : 0 ≤ s * n * eps)]
  unfold sinkhorn
  rw [show 2 + r - 1 = r + 1 by omega, TensorEngine.sinkhornRounds_succ_last]
  change ∑ i, sinkhornCols eps (sinkhornRows eps X) i j ≤ _
  simp only [sinkhornCols_apply]
  rw [← sum_div, div_le_div_iff₀ (by positivity) (by positivity), one_mul]
  have he : s * (eps / n) + s * eps ^ 2 = eps * (s * (1 + n * eps)) / n := by
    field_simp
  have hle : eps * (s * (1 + n * eps)) / n ≤ eps := by
    rw [div_le_iff₀ hn]
    exact mul_le_mul_of_nonneg_left hkey heps
  linarith

/-- Every column of the executed Sinkhorn mixer is uniformly substochastic (`sinkhorn_column_mass_le`). -/
theorem sinkhorn_column_sum_le {n iters : ℕ} {eps : ℝ} (hn : 1 ≤ n)
    (heps : 0 < eps) (hiters : 2 ≤ iters) (Z : Fin n → Fin n → ℝ) (j : Fin n) :
    ∑ i, sinkhorn iters eps Z i j ≤ (n : ℝ) / (n + eps) := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  refine (sinkhorn_column_mass_le heps.le hiters Z j).trans ?_
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  have h : (n : ℝ) * (eps / n) = eps := by field_simp
  nlinarith [sq_nonneg eps]

/-- Under bounded logits every column sum of the executed mixer is within `4 exp(8 H) eps` of one:
the final column step maps a pre-final column sum `s ≥ 1/(4 exp(8 H))` to `s/(s+eps)`. -/
theorem sinkhorn_column_defect_le {n iters : ℕ} {eps H : ℝ} (hn : 1 ≤ n) (hiters : 2 ≤ iters)
    (heps : 0 ≤ eps) (hsmall : 4 * Real.exp (8 * H) * eps ≤ 1) (Z : Fin n → Fin n → ℝ)
    (hZ : ∀ i j, |Z i j| ≤ H) (j : Fin n) :
    |∑ i, sinkhorn iters eps Z i j - 1| ≤ 4 * Real.exp (8 * H) * eps := by
  obtain ⟨r, rfl⟩ := Nat.exists_eq_add_of_le hiters
  have hm := sinkhorn_prefinal_floor r eps H Z hn hZ heps hsmall j
  set s := ∑ i, sinkhornRows eps (sinkhornRounds eps r (sinkhornCols eps (sinkhornSoftmax eps Z))) i j
  have hmpos : 0 < 1 / (4 * Real.exp (8 * H)) := by positivity
  have hspos : 0 < s := hmpos.trans_le hm
  have hcol : ∑ i, sinkhorn (2 + r) eps Z i j = s / (s + eps) := by
    unfold sinkhorn
    rw [show 2 + r - 1 = r + 1 by omega, TensorEngine.sinkhornRounds_succ_last]
    simp only [sinkhornCols_apply]
    rw [← Finset.sum_div]
  rw [hcol, show s / (s + eps) - 1 = -(eps / (s + eps)) by field_simp; ring, abs_neg,
    abs_of_nonneg (by positivity)]
  calc eps / (s + eps) ≤ eps / (1 / (4 * Real.exp (8 * H))) :=
        div_le_div_of_nonneg_left heps hmpos (by linarith)
    _ = 4 * Real.exp (8 * H) * eps := by field_simp

end TensorEngine.HyperDepth
