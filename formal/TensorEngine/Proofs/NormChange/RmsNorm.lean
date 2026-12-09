/- The executed RMSNorm's change bounded through either input's scale (P448 T3 R5): ms(N(x) − N(x')) ≤ 4 ms(x − x') /
   max(ms x + ε, ms x' + ε), and ≤ 4 (ms N ≤ 1). -/
import TensorEngine.Proofs.RuleCheck.NormLip

namespace TensorEngine.NormChange

/-- `Rules.rmsnorm_change_le` bounds the change by the second input's scale; swapping the inputs (ms(x − x') is
    symmetric) gives the first's, and max is one of the two. A zero max means x = x' = 0. The saturated 4: ms N ≤ 1
    (`rms_norm_output_identity_holds`, unit gain) and ms(p − q) ≤ 2 ms p + 2 ms q. -/
theorem meanSquare_rmsnorm_sub_le (n : ℕ) {eps : ℝ} (heps : 0 ≤ eps) (x x' : Fin n → ℝ) :
    Ops.meanSquare n (fun i => Ops.rmsnorm eps x i - Ops.rmsnorm eps x' i) ≤
      min 4 (4 * Ops.meanSquare n (fun i => x i - x' i) /
        max (Ops.meanSquare n x + eps) (Ops.meanSquare n x' + eps)) := by
  refine le_min ?_ ?_
  · have hnorm : ∀ u : Fin n → ℝ, Ops.meanSquare n (Ops.rmsnorm eps u) ≤ 1 := by
      intro u
      have hN := (rms_norm_output_identity_holds n eps 1 u heps).2
      have hgn : Ops.rmsnormGain eps (fun _ => (1 : ℝ)) u = Ops.rmsnorm eps u := by
        funext i
        change Ops.rmsnorm eps u i * 1 = Ops.rmsnorm eps u i
        exact mul_one _
      rw [hgn, one_pow] at hN
      exact hN
    have hsub : Ops.meanSquare n (fun i => Ops.rmsnorm eps x i - Ops.rmsnorm eps x' i) ≤
        2 * Ops.meanSquare n (Ops.rmsnorm eps x) + 2 * Ops.meanSquare n (Ops.rmsnorm eps x') := by
      rw [Ops.meanSquare_eq, Ops.meanSquare_eq, Ops.meanSquare_eq]
      calc (∑ i, (Ops.rmsnorm eps x i - Ops.rmsnorm eps x' i) ^ 2) / (n : ℝ)
          ≤ (∑ i, (2 * Ops.rmsnorm eps x i ^ 2 + 2 * Ops.rmsnorm eps x' i ^ 2)) / (n : ℝ) := by
            refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
            nlinarith [sq_nonneg (Ops.rmsnorm eps x i + Ops.rmsnorm eps x' i)]
        _ = 2 * ((∑ i, Ops.rmsnorm eps x i ^ 2) / (n : ℝ))
              + 2 * ((∑ i, Ops.rmsnorm eps x' i ^ 2) / (n : ℝ)) := by
            rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, add_div, mul_div_assoc,
              mul_div_assoc]
    have hx := hnorm x
    have hx' := hnorm x'
    linarith
  · have hbound : ∀ u v : Fin n → ℝ, Ops.meanSquare n u + eps ≤ Ops.meanSquare n v + eps →
        Ops.meanSquare n (fun i => Ops.rmsnorm eps u i - Ops.rmsnorm eps v i) ≤
          4 * Ops.meanSquare n (fun i => u i - v i) / (Ops.meanSquare n v + eps) := by
      intro u v huv
      have hu0 : 0 ≤ Ops.meanSquare n u + eps := add_nonneg (Ops.meanSquare_nonneg n u) heps
      have hv0 : 0 ≤ Ops.meanSquare n v + eps := add_nonneg (Ops.meanSquare_nonneg n v) heps
      rcases hv0.eq_or_lt with hv | hv
      · have hvz : Ops.meanSquare n v + eps = 0 := hv.symm
        have huz : Ops.meanSquare n u + eps = 0 := le_antisymm (huv.trans hvz.le) hu0
        have hzero : (fun i => Ops.rmsnorm eps u i - Ops.rmsnorm eps v i) = fun _ => (0 : ℝ) := by
          funext i
          rw [Ops.rmsnorm_apply, Ops.rmsnorm_apply, huz, hvz, Real.sqrt_zero, div_zero, div_zero,
            sub_self]
        have hms0 : Ops.meanSquare n (fun _ => (0 : ℝ)) = 0 := by
          rw [Ops.meanSquare_eq]
          have h0 : (0 : ℝ) ^ 2 = 0 := by rw [sq, mul_zero]
          simp only [h0, Finset.sum_const_zero, zero_div]
        rw [hzero, hvz, div_zero, hms0]
        exact le_rfl
      · exact Rules.rmsnorm_change_le n eps heps u v hv
    rcases le_total (Ops.meanSquare n x + eps) (Ops.meanSquare n x' + eps) with hle | hle
    · rw [max_eq_right hle]
      exact hbound x x' hle
    · rw [max_eq_left hle, Rules.ms_sub_comm n (Ops.rmsnorm eps x) (Ops.rmsnorm eps x'),
        Rules.ms_sub_comm n x x']
      exact hbound x' x hle

end TensorEngine.NormChange
