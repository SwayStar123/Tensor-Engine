/- Proofs of the HyperDepth claims (`tensor_engine/claims/hyper_depth.py`): the executed Sinkhorn's column leakage,
   the sup-norm contraction of the executed `Ops.hyperUpdate` stack it drives, and its column defect under bounded
   logits with the disagreement and conditional feedback bounds it gives. -/
import TensorEngine.Generated.HyperDepth
import TensorEngine.Proofs.HyperDepth.Witness

namespace TensorEngine

theorem sinkhorn_leakage_identity_holds : sinkhorn_leakage_identity :=
  fun hn heps hiters Z j => HyperDepth.sinkhorn_column_sum_le hn heps hiters Z j

theorem sinkhorn_stack_sup_identity_holds : sinkhorn_stack_sup_identity :=
  ⟨fun heps hiters Z X c b hX => HyperDepth.sinkhorn_stack_sup_le heps hiters Z X c b hX,
    fun heps hiters Z X c b W hX hW => HyperDepth.sinkhorn_stack_sup_geom heps hiters Z X c b W hX hW⟩

theorem sinkhorn_stack_consensus_identity_holds : sinkhorn_stack_consensus_identity :=
  ⟨fun hn hiters heps hsmall Z hZ j => HyperDepth.sinkhorn_column_defect_le hn hiters heps hsmall Z hZ j,
    fun L => HyperDepth.sinkhorn_stack_disagreement L, fun L => HyperDepth.sinkhorn_stack_feedback L⟩

theorem sinkhorn_row_defect_identity_holds : sinkhorn_row_defect_identity := by
  refine ⟨?_, ?_⟩
  · intro q g D1 D hq0 hq1 h0 hstep t
    have hq : (1 - q) ≠ 0 := ne_of_gt (by linarith)
    induction t with
    | zero => simpa using h0
    | succ t ih =>
      have h1 : q * (q * D t + g) ≤ q * (q * (q ^ (2 * t) * D1 + g * (1 - q ^ (2 * t)) / (1 - q)) + g) :=
        mul_le_mul_of_nonneg_left (by linarith [mul_le_mul_of_nonneg_left ih hq0]) hq0
      have h2 : q * (q * (q ^ (2 * t) * D1 + g * (1 - q ^ (2 * t)) / (1 - q)) + g) + g
          = q ^ (2 * (t + 1)) * D1 + g * (1 - q ^ (2 * (t + 1))) / (1 - q) := by
        field_simp
        ring
      linarith [hstep t]
  · intro n r d e hn hr hlo hhi j
    have hexp : 0 < Real.exp d := Real.exp_pos d
    have hn' : (0 : ℝ) < n := by exact_mod_cast hn
    constructor
    · have hsum : ∑ i, r i ≤ ∑ _i : Fin n, Real.exp d * r j := Finset.sum_le_sum fun i _ => hr i j
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum
      nlinarith
    · have hsum : ∑ _i : Fin n, r j ≤ ∑ i, Real.exp d * r i := Finset.sum_le_sum fun i _ => hr j i
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← Finset.mul_sum] at hsum
      have hcap : Real.exp d * ∑ i, r i ≤ Real.exp d * n := mul_le_mul_of_nonneg_left hhi hexp.le
      nlinarith

theorem stream_mean_retention_identity_holds : stream_mean_retention_identity := by
  refine ⟨?_, ?_⟩
  · intro a b φ y ha hb hφ0 hφ1 hy hy0
    rcases le_or_lt b a with h | h
    · have hy2 : (a - b) ^ 2 ≤ y ^ 2 := by nlinarith
      nlinarith [sq_nonneg (φ * a - b), mul_le_mul_of_nonneg_left hy2 hφ0.le]
    · have hab : a ^ 2 ≤ b ^ 2 := by nlinarith
      have hφa : φ * a ^ 2 ≤ a ^ 2 := by nlinarith [sq_nonneg a]
      nlinarith [mul_nonneg (sub_nonneg.2 hφ1) (sub_nonneg.2 (hφa.trans hab)), mul_nonneg hφ0.le (sq_nonneg y)]
  · intro n K τ e δ φ θ ρ a s a' s' W hn hφ0 hφ1 hθ ha hs hW hK hsK hρ ha' hs' hcond
    have hK0 : 0 ≤ K := le_trans (by nlinarith) hK
    have hinv : 1 ≤ 1 / φ := by rw [le_div_iff₀ hφ0]; linarith
    have hc : 0 ≤ (1 / φ - 1) * (4 * δ ^ 2 / n) :=
      mul_nonneg (by linarith) (div_nonneg (by positivity) (by linarith))
    have hρa : ρ * a ≤ a' := by
      have h1 : (1 / φ - 1) * (4 * δ ^ 2 / n) * s ≤ (1 / φ - 1) * (4 * δ ^ 2 / n) * (K * a) :=
        mul_le_mul_of_nonneg_left hsK hc
      have h2 : ρ * a = (1 - φ) * (1 - δ) ^ 2 * a - (1 / φ - 1) * (4 * δ ^ 2 / n) * (K * a) := by
        rw [hρ]
        ring
      linarith
    have h3 : (1 + θ) * τ ^ 2 * s ≤ (1 + θ) * τ ^ 2 * (K * a) :=
      mul_le_mul_of_nonneg_left hsK (mul_nonneg (by linarith) (sq_nonneg τ))
    have h4 : ((1 + θ) * τ ^ 2 * K + (1 + 1 / θ) * n * e ^ 2) * a ≤ K * ρ * a := mul_le_mul_of_nonneg_right hcond ha
    have h5 : K * (ρ * a) ≤ K * a' := mul_le_mul_of_nonneg_left hρa hK0
    have h6 : n * (n - 1) * W ≤ K * W := mul_le_mul_of_nonneg_right hK hW
    constructor
    · linarith
    · nlinarith

end TensorEngine
