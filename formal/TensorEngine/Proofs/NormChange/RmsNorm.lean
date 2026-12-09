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
  sorry

end TensorEngine.NormChange
