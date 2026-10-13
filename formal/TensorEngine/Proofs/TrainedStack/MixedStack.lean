/- The trained pre-norm stack with an EXTRA SUBLAYER before every block's MLP, on a sequence stream (T tokens). The
   sublayer sequence is [X_0, MLP_0, X_1, MLP_1, ...]: X_l an arbitrary sublayer (`Sub`), MLP_l block l of a `PNNet` (norm,
   W_a, relu, W_b with the layers' gains `Gs` of the stack theorems) applied to every token. The MLP sublayers' four
   pointwise bounds are PROVED (`block_bounds` at any stream and change, per token); the extra sublayers' are the
   hypothesis `hX` (on the ball mxs s <= S0 of the stream's change), which the attention sublayer discharges globally
   (`AttnStack.lean`). -/
import TensorEngine.Proofs.TrainedStack.SubStack

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules

variable {Ω : ℝ → Type} {d0 n m d3 : ℝ → ℕ}

namespace PNNet

variable (M : PNNet Ω d0 n m d3)

/-- Block l's MLP bounds at ANY stream x and change v (`block_bounds`). -/
theorem blk_gen (heps : 0 < M.eps) {N : ℝ} {ω : Ω N} {l : ℕ} {gA sA tA gB sB tB : ℝ}
    (hg : M.BlockGains N ω l gA sA tA gB sB tB) (x v : Fin (n N) → ℝ) :
    ms (n N) (M.bb l N ω x) ≤ gB * gA ∧ ms (n N) (M.bdb l N ω x v 0) ≤ blkU0 gA sA tA gB sB tB ∧
      ms (n N) (M.bdb l N ω x v 1) ≤ blkU1 gA sA tA gB sB tB ∧
      ms (n N) (M.bdb l N ω x v 2) ≤ blkG M.eps gA sA tA gB sB tB * ms (n N) v := by
  have h := block_bounds M.eps heps _ _ _ _ _ _ _ _ gA sA tA gB sB tB hg.1 hg.2 x v
  obtain ⟨-, -, -, hb, -, -, -, -, -, -, -, -, -, h0, h1, h2⟩ := h
  exact ⟨hb, h0, h1, h2⟩

/-- Block l's MLP as a sublayer on T tokens: the block applied to every token. -/
noncomputable def mlpSub (T : ℕ) (l : ℕ) (N : ℝ) (ω : Ω N) : Sub T (n N) :=
  ⟨fun x i => M.bb l N ω (x i), fun x v c i => M.bdb l N ω (x i) (v i) c⟩

/-- The sublayer sequence [X_0, MLP_0, X_1, MLP_1, ...] of the net at a draw. -/
noncomputable def mixSub {T : ℕ} (N : ℝ) (ω : Ω N) (X : ℕ → Sub T (n N)) : ℕ → Sub T (n N) := fun l =>
  if l % 2 = 0 then X (l / 2) else M.mlpSub T (l / 2) N ω

theorem mixSub_even {T : ℕ} (N : ℝ) (ω : Ω N) (X : ℕ → Sub T (n N)) (j : ℕ) : M.mixSub N ω X (2 * j) = X j := by
  have h1 : (2 * j) % 2 = 0 := by omega
  have h2 : (2 * j) / 2 = j := by omega
  simp [mixSub, h1, h2]

theorem mixSub_odd {T : ℕ} (N : ℝ) (ω : Ω N) (X : ℕ → Sub T (n N)) (j : ℕ) :
    M.mixSub N ω X (2 * j + 1) = M.mlpSub T j N ω := by
  have h1 : (2 * j + 1) % 2 ≠ 0 := by omega
  have h2 : (2 * j + 1) / 2 = j := by omega
  simp [mixSub, h1, h2]

end PNNet

/-- The combined four bounds of every sublayer l < 2L of the mixed stack, on the ball: the extra sublayers' hypothesis `hX` and
    the MLP blocks' proved bounds, with the constants Fa + gB gA, U0a + blkU0, U1a + blkU1, Λa + blkG. -/
theorem mixed_ok {T : ℕ} (M : PNNet Ω d0 n m d3) (heps : 0 < M.eps) {N : ℝ} (ω : Ω N) (X : ℕ → Sub T (n N)) (k : ℝ)
    (x0 s0 : Fin T → Fin (n N) → ℝ) (L : ℕ) {gA sA tA gB sB tB Fa U0a U1a Λa S0 : ℝ}
    (hg : ∀ l < L, M.BlockGains N ω l gA sA tA gB sB tB) (hFa : 0 ≤ Fa) (hU0a : 0 ≤ U0a) (hU1a : 0 ≤ U1a)
    (hΛa : 0 ≤ Λa) (hU0 : 0 ≤ blkU0 gA sA tA gB sB tB) (hU1 : 0 ≤ blkU1 gA sA tA gB sB tB)
    (hG : 0 ≤ blkG M.eps gA sA tA gB sB tB)
    (hX : ∀ j < L, (∀ l' ≤ 2 * j, mxs T (n N) (subs (M.mixSub N ω X) k x0 s0 l') ≤ S0) →
      SubOK (M.mixSub N ω X) k x0 s0 Fa U0a U1a Λa (2 * j)) :
    ∀ l < 2 * L, (∀ l' ≤ l, mxs T (n N) (subs (M.mixSub N ω X) k x0 s0 l') ≤ S0) →
      SubOK (M.mixSub N ω X) k x0 s0 (Fa + gB * gA) (U0a + blkU0 gA sA tA gB sB tB) (U1a + blkU1 gA sA tA gB sB tB)
        (Λa + blkG M.eps gA sA tA gB sB tB) l := by
  intro l hl hball
  have hgg : 0 ≤ gB * gA := by
    have := (hg 0 (by omega) : M.BlockGains N ω 0 gA sA tA gB sB tB)
    exact mul_nonneg this.2.n0 this.1.n0
  rcases Nat.even_or_odd' l with ⟨j, rfl | rfl⟩
  · have hjL : j < L := by omega
    have h := hX j hjL (fun l' hl' => hball l' (by omega))
    -- the sublayer 2j is X j: its bounds are `h`, weakened to the combined constants
    exact h.mono (by linarith) (by linarith) (by linarith) (by linarith)
  · have hjL : j < L := by omega
    have hgj := hg j hjL
    have hb := fun i => M.blk_gen heps hgj (subx (M.mixSub N ω X) k x0 s0 (2 * j + 1) i)
      (subs (M.mixSub N ω X) k x0 s0 (2 * j + 1) i)
    have hG' : 0 ≤ Λa + blkG M.eps gA sA tA gB sB tB := by linarith
    unfold SubOK
    rw [M.mixSub_odd N ω X j]
    refine ⟨mxs_le (fun i => (hb i).1.trans (by linarith)) (by linarith),
      mxs_le (fun i => (hb i).2.1.trans (by linarith)) (by linarith),
      mxs_le (fun i => (hb i).2.2.1.trans (by linarith)) (by linarith),
      mxs_le (fun i => (hb i).2.2.2.trans ?_) (mul_nonneg hG' (mxs_nonneg _))⟩
    exact mul_le_mul (by linarith) (ms_le_mxs _ i) (ms_nonneg _ _) hG'

end TensorEngine.Rules.TrainedDeep
