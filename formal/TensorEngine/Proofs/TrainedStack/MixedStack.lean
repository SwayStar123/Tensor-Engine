/- The trained pre-norm stack with an EXTRA SUBLAYER (attention) before every block's MLP, under a stated Lipschitz
   hypothesis on the extra sublayer. The sublayer sequence is [X_0, MLP_0, X_1, MLP_1, ...]: X_l an arbitrary sublayer
   (`Sub`: its output and three channel changes as functions of the stream and its change), MLP_l block l of a `PNNet`
   (norm, W_a, relu, W_b with the layers' gains `Gs` of the stack theorems). The MLP sublayers' four pointwise bounds are
   PROVED (`block_bounds` at any stream and change); the extra sublayers' are the hypothesis `hX` (on the ball
   ms s <= S0 of the stream's change). Then the stream's change through the 2L sublayers is controlled by the discrete
   Gronwall inequality with the coherent depth sum (`substack_ss_bound`), uniformly in the depth when the multiplier
   satisfies k² L² = O(1) (alpha = 1) and the constants are O(1). That the attention sublayer satisfies `hX` with O(1)
   constants is NOT proved here. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedDeep.Bounds
import TensorEngine.Proofs.TrainedDeep.StreamBasic
import TensorEngine.Proofs.TrainedStack.SubStack

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules

variable {Ω : ℝ → Type} {d0 n m d3 : ℝ → ℕ}

theorem SubOK.mono {n : ℕ} {S : ℕ → Sub n} {k : ℝ} {x0 s0 : Fin n → ℝ} {F U0 U1 Λ F' U0' U1' Λ' : ℝ} {l : ℕ}
    (h : SubOK S k x0 s0 F U0 U1 Λ l) (hF : F ≤ F') (h0 : U0 ≤ U0') (h1 : U1 ≤ U1') (hΛ : Λ ≤ Λ') :
    SubOK S k x0 s0 F' U0' U1' Λ' l :=
  ⟨h.1.trans hF, h.2.1.trans h0, h.2.2.1.trans h1,
    h.2.2.2.trans (mul_le_mul_of_nonneg_right hΛ (ms_nonneg _ _))⟩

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

/-- The sublayer sequence [X_0, MLP_0, X_1, MLP_1, ...] of the net at a draw. -/
noncomputable def mixSub (N : ℝ) (ω : Ω N) (X : ℕ → Sub (n N)) : ℕ → Sub (n N) := fun l =>
  if l % 2 = 0 then X (l / 2) else ⟨M.bb (l / 2) N ω, M.bdb (l / 2) N ω⟩

theorem mixSub_even (N : ℝ) (ω : Ω N) (X : ℕ → Sub (n N)) (j : ℕ) : M.mixSub N ω X (2 * j) = X j := by
  have h1 : (2 * j) % 2 = 0 := by omega
  have h2 : (2 * j) / 2 = j := by omega
  simp [mixSub, h1, h2]

theorem mixSub_odd (N : ℝ) (ω : Ω N) (X : ℕ → Sub (n N)) (j : ℕ) :
    M.mixSub N ω X (2 * j + 1) = ⟨M.bb j N ω, M.bdb j N ω⟩ := by
  have h1 : (2 * j + 1) % 2 ≠ 0 := by omega
  have h2 : (2 * j + 1) / 2 = j := by omega
  simp [mixSub, h1, h2]

end PNNet

/-- The combined four bounds of every sublayer l < 2L of the mixed stack, on the ball: the extra sublayers' hypothesis `hX` and
    the MLP blocks' proved bounds, with the constants Fa + gB gA, U0a + blkU0, U1a + blkU1, Λa + blkG. -/
theorem mixed_ok (M : PNNet Ω d0 n m d3) (heps : 0 < M.eps) {N : ℝ} (ω : Ω N) (X : ℕ → Sub (n N)) (k : ℝ)
    (x0 s0 : Fin (n N) → ℝ) (L : ℕ) {gA sA tA gB sB tB Fa U0a U1a Λa S0 : ℝ}
    (hg : ∀ l < L, M.BlockGains N ω l gA sA tA gB sB tB) (hFa : 0 ≤ Fa) (hU0a : 0 ≤ U0a) (hU1a : 0 ≤ U1a)
    (hΛa : 0 ≤ Λa) (hU0 : 0 ≤ blkU0 gA sA tA gB sB tB) (hU1 : 0 ≤ blkU1 gA sA tA gB sB tB)
    (hG : 0 ≤ blkG M.eps gA sA tA gB sB tB)
    (hX : ∀ j < L, (∀ l' ≤ 2 * j, ms (n N) (subs (M.mixSub N ω X) k x0 s0 l') ≤ S0) →
      SubOK (M.mixSub N ω X) k x0 s0 Fa U0a U1a Λa (2 * j)) :
    ∀ l < 2 * L, (∀ l' ≤ l, ms (n N) (subs (M.mixSub N ω X) k x0 s0 l') ≤ S0) →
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
    have hb := M.blk_gen heps hgj (subx (M.mixSub N ω X) k x0 s0 (2 * j + 1)) (subs (M.mixSub N ω X) k x0 s0 (2 * j + 1))
    have e := M.mixSub_odd N ω X j
    unfold SubOK
    rw [e]
    dsimp only
    refine ⟨hb.1.trans (by linarith), hb.2.1.trans (by linarith), hb.2.2.1.trans (by linarith), ?_⟩
    calc _ ≤ blkG M.eps gA sA tA gB sB tB * ms (n N) (subs (M.mixSub N ω X) k x0 s0 (2 * j + 1)) := hb.2.2.2
      _ ≤ (Λa + blkG M.eps gA sA tA gB sB tB) * ms (n N) (subs (M.mixSub N ω X) k x0 s0 (2 * j + 1)) :=
        mul_le_mul_of_nonneg_right (by linarith) (ms_nonneg _ _)

/-- **The stream's change through L [X, MLP] pairs.** For a draw at which every MLP block l < L has the gains
    (gA sA tA gB sB tB) (the operator-norm event and the steps' bounds give them), and the extra sublayers X_l satisfy
    their four bounds (Fa, U0a, U1a, Λa) along the realised trajectory whenever the stream's changes before them are at most S0,
    and the Gronwall bound with the combined constants is at most S0: the stream's change obeys, for every j <= 2L,
    ms s_j <= (4 ms s_0 + 4 k² (2L)² (U0 + U1)) (1 + 4 k² (2L) Λ)^j, U0 = U0a + blkU0 etc. -/
theorem mixed_ss_bound (M : PNNet Ω d0 n m d3) (heps : 0 < M.eps) {N : ℝ} (ω : Ω N) (X : ℕ → Sub (n N)) (k : ℝ)
    (x0 s0 : Fin (n N) → ℝ) (L : ℕ) {gA sA tA gB sB tB Fa U0a U1a Λa S0 : ℝ}
    (hg : ∀ l < L, M.BlockGains N ω l gA sA tA gB sB tB) (hFa : 0 ≤ Fa) (hU0a : 0 ≤ U0a) (hU1a : 0 ≤ U1a)
    (hΛa : 0 ≤ Λa) (hU0 : 0 ≤ blkU0 gA sA tA gB sB tB) (hU1 : 0 ≤ blkU1 gA sA tA gB sB tB)
    (hG : 0 ≤ blkG M.eps gA sA tA gB sB tB)
    (hS : (4 * ms (n N) s0 + 4 * (k ^ 2 * (((2 * L : ℕ) : ℝ) ^ 2 * ((U0a + blkU0 gA sA tA gB sB tB)
        + (U1a + blkU1 gA sA tA gB sB tB))))) *
        (1 + 4 * k ^ 2 * ((2 * L : ℕ) : ℝ) * (Λa + blkG M.eps gA sA tA gB sB tB)) ^ (2 * L) ≤ S0)
    (hX : ∀ j < L, (∀ l' ≤ 2 * j, ms (n N) (subs (M.mixSub N ω X) k x0 s0 l') ≤ S0) →
      SubOK (M.mixSub N ω X) k x0 s0 Fa U0a U1a Λa (2 * j)) :
    ∀ i ≤ 2 * L, ms (n N) (subs (M.mixSub N ω X) k x0 s0 i) ≤
      (4 * ms (n N) s0 + 4 * (k ^ 2 * (((2 * L : ℕ) : ℝ) ^ 2 * ((U0a + blkU0 gA sA tA gB sB tB)
        + (U1a + blkU1 gA sA tA gB sB tB))))) *
        (1 + 4 * k ^ 2 * ((2 * L : ℕ) : ℝ) * (Λa + blkG M.eps gA sA tA gB sB tB)) ^ i :=
  substack_ss_bound (M.mixSub N ω X) k x0 s0 (F := Fa + gB * gA) (2 * L) (add_nonneg hU0a hU0)
    (add_nonneg hU1a hU1) (add_nonneg hΛa hG) hS
    (mixed_ok M heps ω X k x0 s0 L hg hFa hU0a hU1a hΛa hU0 hU1 hG hX)

/-- **The base-point stream through the mixed stack**: ms x_j <= 2 ms x_0 + 2 k² (2L)² (Fa + gB gA) for j <= 2L. -/
theorem mixed_xs_bound (M : PNNet Ω d0 n m d3) (heps : 0 < M.eps) {N : ℝ} (ω : Ω N) (X : ℕ → Sub (n N)) (k : ℝ)
    (x0 s0 : Fin (n N) → ℝ) (L : ℕ) {gA sA tA gB sB tB Fa U0a U1a Λa S0 : ℝ}
    (hg : ∀ l < L, M.BlockGains N ω l gA sA tA gB sB tB) (hFa : 0 ≤ Fa) (hU0a : 0 ≤ U0a) (hU1a : 0 ≤ U1a)
    (hΛa : 0 ≤ Λa) (hU0 : 0 ≤ blkU0 gA sA tA gB sB tB) (hU1 : 0 ≤ blkU1 gA sA tA gB sB tB)
    (hG : 0 ≤ blkG M.eps gA sA tA gB sB tB)
    (hS : (4 * ms (n N) s0 + 4 * (k ^ 2 * (((2 * L : ℕ) : ℝ) ^ 2 * ((U0a + blkU0 gA sA tA gB sB tB)
        + (U1a + blkU1 gA sA tA gB sB tB))))) *
        (1 + 4 * k ^ 2 * ((2 * L : ℕ) : ℝ) * (Λa + blkG M.eps gA sA tA gB sB tB)) ^ (2 * L) ≤ S0)
    (hX : ∀ j < L, (∀ l' ≤ 2 * j, ms (n N) (subs (M.mixSub N ω X) k x0 s0 l') ≤ S0) →
      SubOK (M.mixSub N ω X) k x0 s0 Fa U0a U1a Λa (2 * j))
    (hgg : 0 ≤ gB * gA) {j : ℕ} (hj : j ≤ 2 * L) :
    ms (n N) (subx (M.mixSub N ω X) k x0 s0 j) ≤
      2 * ms (n N) x0 + 2 * (k ^ 2 * (((2 * L : ℕ) : ℝ) ^ 2 * (Fa + gB * gA))) := by
  have hss := mixed_ss_bound M heps ω X k x0 s0 L hg hFa hU0a hU1a hΛa hU0 hU1 hG hS hX
  have hβ : 0 ≤ 4 * k ^ 2 * ((2 * L : ℕ) : ℝ) * (Λa + blkG M.eps gA sA tA gB sB tB) := by
    have := sq_nonneg k; have : (0 : ℝ) ≤ ((2 * L : ℕ) : ℝ) := Nat.cast_nonneg _; positivity
  have hball : ∀ l' ≤ 2 * L, ms (n N) (subs (M.mixSub N ω X) k x0 s0 l') ≤ S0 := fun l' hl' =>
    (hss l' hl').trans ((mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (by linarith) hl')
      (by have := ms_nonneg (n N) s0; have := sq_nonneg k
          have : (0 : ℝ) ≤ ((2 * L : ℕ) : ℝ) := Nat.cast_nonneg _
          have := add_nonneg hU0a hU0; have := add_nonneg hU1a hU1; positivity)).trans hS)
  exact substack_xs_bound (M.mixSub N ω X) k x0 s0 (F := Fa + gB * gA) (U0 := U0a + blkU0 gA sA tA gB sB tB)
    (U1 := U1a + blkU1 gA sA tA gB sB tB) (Λ := Λa + blkG M.eps gA sA tA gB sB tB) (2 * L)
    (add_nonneg hFa hgg)
    (fun l hl => mixed_ok M heps ω X k x0 s0 L hg hFa hU0a hU1a hΛa hU0 hU1 hG hX l hl (fun l' hl' => hball l' (by omega))) hj

end TensorEngine.Rules.TrainedDeep
