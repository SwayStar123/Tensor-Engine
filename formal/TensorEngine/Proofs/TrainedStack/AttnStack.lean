/- The trained pre-norm stack [attention, MLP] × L on T tokens with the attention sublayers' hypothesis DISCHARGED: every
   attention sublayer within the envelopes (`AttnEnv`, uniform over the blocks) satisfies its four bounds globally
   (`attnSub_ok`), so `mixed_ok` holds with no ball and the stream's change obeys the depth recursion with the combined
   constants; at k² (2L)² = O(1) (alpha = 1) it is uniform in the depth with no smallness condition. -/
import TensorEngine.Proofs.TrainedStack.MixedStack
import TensorEngine.Proofs.TrainedStack.AttnSub

namespace TensorEngine.Rules.TrainedDeep

variable {Ω : ℝ → Type} {d0 n m d3 : ℝ → ℕ}

/-- **The stream through L [attention, MLP] pairs.** For a draw at which every MLP block l < L has the gains
    (gA sA tA gB sB tB), and every attention sublayer l goes from θ_l to θ'_l within the envelopes K: if
    k² (2L)² (Λ + blkG) <= c1 and k² (2L)² (U0 + blkU0 + U1 + blkU1) <= c2, then
    mxs s_i <= (4 mxs s_0 + 4 c2) exp(4 c1) for every i <= 2L, and the base stream obeys
    mxs x_j <= 2 mxs x_0 + 2 k² (2L)² (F + gB gA). -/
theorem attn_mixed_stream (M : PNNet Ω d0 n m d3) (heps : 0 < M.eps) {N : ℝ} (ω : Ω N) {T H D : ℕ} (c : AttnCfg)
    (e : Fin (n N) ≃ Fin H × Fin D) (θ θ' : ℕ → AttnPar (n N)) (K : AttnConst) (L : ℕ) (hL : 0 < L)
    (hE : ∀ l < L, AttnEnv c (θ l) (θ' l) K)
    (k : ℝ) (x0 s0 : Fin T → Fin (n N) → ℝ) {gA sA tA gB sB tB c1 c2 : ℝ}
    (hg : ∀ l < L, M.BlockGains N ω l gA sA tA gB sB tB)
    (hc1 : k ^ 2 * ((2 * L : ℕ) : ℝ) ^ 2 * (K.Λ c (n N) H + blkG M.eps gA sA tA gB sB tB) ≤ c1)
    (hc2 : k ^ 2 * ((2 * L : ℕ) : ℝ) ^ 2 * ((K.U0 H + blkU0 gA sA tA gB sB tB)
      + (K.U1 c (n N) H + blkU1 gA sA tA gB sB tB)) ≤ c2) :
    (∀ i ≤ 2 * L, mxs T (n N) (subs (M.mixSub N ω fun l => attnSub c e (θ l) (θ' l)) k x0 s0 i) ≤
      (4 * mxs T (n N) s0 + 4 * c2) * Real.exp (4 * c1)) ∧
    ∀ j ≤ 2 * L, mxs T (n N) (subx (M.mixSub N ω fun l => attnSub c e (θ l) (θ' l)) k x0 s0 j) ≤
      2 * mxs T (n N) x0 + 2 * (k ^ 2 * (((2 * L : ℕ) : ℝ) ^ 2 * (K.F H + gB * gA))) := by
  obtain ⟨hA, hB⟩ := hg 0 hL
  have hU0 : 0 ≤ blkU0 gA sA tA gB sB tB := by
    unfold blkU0
    have := mul_nonneg hB.ns hA.n0
    have := mul_nonneg (add_nonneg hB.ns hB.nt) hA.ns
    linarith
  have hU1 : 0 ≤ blkU1 gA sA tA gB sB tB := by unfold blkU1; nlinarith [mul_nonneg hB.n0 hA.ns]
  have hG : 0 ≤ blkG M.eps gA sA tA gB sB tB := by
    unfold blkG
    have := add_nonneg hB.n0 hB.nt
    have := add_nonneg hA.n0 hA.nt
    have : (0 : ℝ) ≤ 4 / M.eps := by positivity
    positivity
  have hgg : 0 ≤ gB * gA := mul_nonneg hB.n0 hA.n0
  set X : ℕ → Sub T (n N) := fun l => attnSub c e (θ l) (θ' l)
  set S0 := (4 * mxs T (n N) s0 + 4 * c2) * Real.exp (4 * c1)
  have hok := mixed_ok M heps ω X k x0 s0 L (S0 := S0) hg (K.F_nonneg H) (K.U0_nonneg H) (K.U1_nonneg c (n N) H)
    (K.Λ_nonneg c (n N) H (hE 0 hL).eps) hU0 hU1 hG
    fun j hj _ => attnSub_ok (e := e) (M.mixSub_even N ω X j) (hE j hj) k x0 s0
  have hss := substack_ss_uniform (M.mixSub N ω X) k x0 s0 (2 * L) (by omega) (add_nonneg (K.U0_nonneg H) hU0)
    (add_nonneg (K.U1_nonneg c (n N) H) hU1) (add_nonneg (K.Λ_nonneg c (n N) H (hE 0 hL).eps) hG) hc1 hc2 le_rfl hok
  exact ⟨hss, fun j hj => substack_xs_bound (M.mixSub N ω X) k x0 s0 (2 * L) (add_nonneg (K.F_nonneg H) hgg)
    (fun l hl => hok l hl fun l' hl' => hss l' (by omega)) hj⟩

end TensorEngine.Rules.TrainedDeep
