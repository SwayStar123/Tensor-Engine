/- The part of `Proofs/TrainedAttention/Quant2.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.RuleCheck.ChannelBridgeBasic
import TensorEngine.Proofs.TrainedAttention.Local2

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset

namespace TensorEngine.Rules.TrainedAttn

open Exp TensorEngine.Rules Ops

/-- The per-head conditions on a realisation (heads of D coordinates), relative to the quantities qq, qk, qv of
    W_q, W_k, W_v. -/
structure HeadSup (β : ℝ) (qq qk qv : ChangeQ) (N : ℝ) {V H D T : ℕ} (I : Inst V H D T) : Prop where
  hq : ∀ hd, headSq I.q hd ≤ β * D * qq.1 N
  hk : ∀ s hd, headSq (I.k s) hd ≤ β * D * qk.1 N
  hv : ∀ s hd, headSq (I.v s) hd ≤ β * D * qv.1 N
  hdq : ∀ c hd, headSq (I.dq c) hd ≤ β * D * chq qq c N
  hdk : ∀ c s hd, headSq (I.dk c s) hd ≤ β * D * chq qk c N
  hdv : ∀ c s hd, headSq (I.dv c s) hd ≤ β * D * chq qv c N

/-- A head's squared norm is at most H·D times a bound on the mean square. -/
theorem headSq_le_of_ms {H D : ℕ} (x : Fin (H * D) → ℝ) (hd : Fin H) (B β : ℝ) (hHβ : (H : ℝ) ≤ β)
    (hB : meanSquare (H * D) x ≤ B) : headSq x hd ≤ β * D * B := by
  have h1 := headSq_le_total x hd
  have h2 : ∑ i, x i ^ 2 = ((H * D : ℕ) : ℝ) * meanSquare (H * D) x := by
    rw [← sum_headSq, sum_headSq_ms]
  rw [h2] at h1
  have hB0 : 0 ≤ B := le_trans (meanSquare_nonneg _ _) hB
  have hD0 : (0 : ℝ) ≤ D := Nat.cast_nonneg _
  push_cast at h1
  calc headSq x hd ≤ H * D * meanSquare (H * D) x := h1
    _ ≤ H * D * B := mul_le_mul_of_nonneg_left hB (by positivity)
    _ ≤ β * D * B := by
        apply mul_le_mul_of_nonneg_right _ hB0
        exact mul_le_mul_of_nonneg_right hHβ hD0

/-! ### the attention quantities -/

section Defs

variable (β KS M0 M1 : ℝ) (κ : ℝ → ℝ) (D T : ℝ → ℕ) (qq qk qv : ChangeQ)

/-- scores: forward K_S κ² D q_q q_k (the base point's claim, a hypothesis), change 3 β κ² D² (dq k + q dk + dq dk)
    (the shape of `ContractClaims` with aligned gain D²). -/
noncomputable def q6 : ChangeQ :=
  (fun N => KS * κ N ^ 2 * D N * (qq.1 N * qk.1 N),
   fun N => 3 * β * (κ N ^ 2 * (D N : ℝ) ^ 2) * (qq.2.1 N * qk.1 N + qq.1 N * qk.2.1 N + qq.2.1 N * qk.2.1 N),
   fun N => 3 * β * (κ N ^ 2 * (D N : ℝ) ^ 2) * (qq.2.2.1 N * qk.1 N + qq.1 N * qk.2.2.1 N
     + qq.2.2.1 N * qk.2.2.1 N),
   fun N => 3 * β * (κ N ^ 2 * (D N : ℝ) ^ 2) * (qq.2.2.2.1 N * qk.1 N + qq.1 N * qk.2.2.2.1 N
     + qq.2.2.2.1 N * qk.2.2.2.1 N),
   fun N => 3 * β * (κ N ^ 2 * (D N : ℝ) ^ 2) * (qq.2.2.2.2 N * qk.1 N + qq.1 N * qk.2.2.2.2 N
     + qq.2.2.2.2 N * qk.2.2.2.2 N))

/-- probs: forward e^{2M0}/T², change 4 e^{4M1} e^{4M0} dS / T² (the shape of `SoftmaxClaims`). -/
noncomputable def q7 (qs : ChangeQ) : ChangeQ :=
  (fun N => Real.exp (2 * M0) / (T N : ℝ) ^ 2,
   fun N => 4 * Real.exp (4 * M1) * Real.exp (4 * M0) / (T N : ℝ) ^ 2 * qs.2.1 N,
   fun N => 4 * Real.exp (4 * M1) * Real.exp (4 * M0) / (T N : ℝ) ^ 2 * qs.2.2.1 N,
   fun N => 4 * Real.exp (4 * M1) * Real.exp (4 * M0) / (T N : ℝ) ^ 2 * qs.2.2.2.1 N,
   fun N => 4 * Real.exp (4 * M1) * Real.exp (4 * M0) / (T N : ℝ) ^ 2 * qs.2.2.2.2 N)

/-- attn: forward any function zf (the truncated expectation of the realisation's ms), change
    3 max(β, 1) T² (dP v + P dv + dP dv) (the shape of `AttendClaims` with aligned gain T²). -/
noncomputable def q8 (qp : ChangeQ) (zf : ℝ → ℝ) : ChangeQ :=
  (zf,
   fun N => 3 * max β 1 * (T N : ℝ) ^ 2 * (qp.2.1 N * qv.1 N + qp.1 N * qv.2.1 N + qp.2.1 N * qv.2.1 N),
   fun N => 3 * max β 1 * (T N : ℝ) ^ 2 * (qp.2.2.1 N * qv.1 N + qp.1 N * qv.2.2.1 N + qp.2.2.1 N * qv.2.2.1 N),
   fun N => 3 * max β 1 * (T N : ℝ) ^ 2 * (qp.2.2.2.1 N * qv.1 N + qp.1 N * qv.2.2.2.1 N
     + qp.2.2.2.1 N * qv.2.2.2.1 N),
   fun N => 3 * max β 1 * (T N : ℝ) ^ 2 * (qp.2.2.2.2 N * qv.1 N + qp.1 N * qv.2.2.2.2 N
     + qp.2.2.2.2 N * qv.2.2.2.2 N))

end Defs

/-! ### the realisation's attention part, bounded -/

/-- The base scores and the score changes are bounded by the per-head conditions. -/
theorem scores_bounds {V H D T : ℕ} (I : Inst V H D T) (β : ℝ) (qq qk qv : ChangeQ) (N : ℝ)
    (hS : HeadSup β qq qk qv N I) (hd : Fin H) (s : Fin T) :
    |I.S hd s| ≤ |I.κ| * Real.sqrt ((β * D * qq.1 N) * (β * D * qk.1 N)) ∧
    ∀ c, |I.dS c hd s| ≤ |I.κ| * (Real.sqrt ((β * D * chq qq c N) * (β * D * qk.1 N))
      + Real.sqrt ((β * D * qq.1 N) * (β * D * chq qk c N))
      + Real.sqrt ((β * D * chq qq c N) * (β * D * chq qk c N))) :=
  ⟨scores_abs_local I.κ I.q I.k _ _ hS.hq hS.hk hd s, fun c =>
    dscores_abs_local I.κ I.q (I.dq c) I.k (I.dk c) _ _ _ _ hS.hq hS.hk (hS.hdq c) (hS.hdk c) hd s⟩

end TensorEngine.Rules.TrainedAttn
