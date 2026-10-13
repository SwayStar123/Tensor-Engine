/- The attention part of the trained block's quantities (scores, probs, attn) and the realisation bounded by them.

   The per-head conditions (`HeadSup`): every head of the base-point q, k, v and of their channel changes has squared
   norm at most β·D times the corresponding per-entry quantity (D the head dimension): no head carries more than β times
   the average share. For a BOUNDED number of heads (H ≤ β) this follows from the mean-square bounds
   (`headSup_of_heads_le`); for a growing number of heads it is a hypothesis, and for the trained changes it is NOT
   implied by the operator-norm event (a change can concentrate in one head; engine finding of round 5, see the claim
   `trained_attention_heads_finding`). The softmax needs bounded base scores |S| ≤ M0 and score changes |dS| ≤ M1,
   which the per-head conditions give (`scores_bounds`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedAttention.Quant

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset MeasureTheory

namespace TensorEngine.Rules.TrainedAttn

open Exp Claims TensorEngine.Rules Ops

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

/-- **A bounded number of heads (H ≤ β) gives the per-head conditions** from the prefix's mean-square bounds. -/
theorem headSup_of_heads_le (A : Finset String) (r : String → ℝ) (p : Par) (V H D T : ℝ → ℕ) (N : ℝ) (β : ℝ)
    (hNW : 0 < NW A r N) (I : Inst (V N) (H N) (D N) (T N)) (hC : Cond p N I) (hHβ : (H N : ℝ) ≤ β) :
    HeadSup β (q3 A r p V H D) (q4 A r p V H D) (q5 A r p V H D) N I := by
  obtain ⟨-, -, hq, hk, hv⟩ := prefix_chain A r p V H D T N hNW I hC
  exact ⟨fun hd => headSq_le_of_ms _ hd _ β hHβ hq.1, fun s hd => headSq_le_of_ms _ hd _ β hHβ (hk s).1,
    fun s hd => headSq_le_of_ms _ hd _ β hHβ (hv s).1, fun c hd => headSq_le_of_ms _ hd _ β hHβ (hq.2 c),
    fun c s hd => headSq_le_of_ms _ hd _ β hHβ ((hk s).2 c), fun c s hd => headSq_le_of_ms _ hd _ β hHβ ((hv s).2 c)⟩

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
   fun N => 3 * β * (κ N ^ 2 * (D N : ℝ) ^ 2) * (qq.2.2.2 N * qk.1 N + qq.1 N * qk.2.2.2 N
     + qq.2.2.2 N * qk.2.2.2 N))

/-- probs: forward e^{2M0}/T², change 4 e^{4M1} e^{4M0} dS / T² (the shape of `SoftmaxClaims`). -/
noncomputable def q7 (qs : ChangeQ) : ChangeQ :=
  (fun N => Real.exp (2 * M0) / (T N : ℝ) ^ 2,
   fun N => 4 * Real.exp (4 * M1) * Real.exp (4 * M0) / (T N : ℝ) ^ 2 * qs.2.1 N,
   fun N => 4 * Real.exp (4 * M1) * Real.exp (4 * M0) / (T N : ℝ) ^ 2 * qs.2.2.1 N,
   fun N => 4 * Real.exp (4 * M1) * Real.exp (4 * M0) / (T N : ℝ) ^ 2 * qs.2.2.2 N)

/-- attn: forward any function zf (the truncated expectation of the realisation's ms), change
    3 max(β, 1) T² (dP v + P dv + dP dv) (the shape of `AttendClaims` with aligned gain T²). -/
noncomputable def q8 (qp : ChangeQ) (zf : ℝ → ℝ) : ChangeQ :=
  (zf,
   fun N => 3 * max β 1 * (T N : ℝ) ^ 2 * (qp.2.1 N * qv.1 N + qp.1 N * qv.2.1 N + qp.2.1 N * qv.2.1 N),
   fun N => 3 * max β 1 * (T N : ℝ) ^ 2 * (qp.2.2.1 N * qv.1 N + qp.1 N * qv.2.2.1 N + qp.2.2.1 N * qv.2.2.1 N),
   fun N => 3 * max β 1 * (T N : ℝ) ^ 2 * (qp.2.2.2 N * qv.1 N + qp.1 N * qv.2.2.2 N + qp.2.2.2 N * qv.2.2.2 N))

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

/-- **The attention part of a realisation, bounded** (scores' change, probs and their change, attn's change, attn's
    forward pointwise), given `Cond`, the per-head conditions and bounds M0, M1 on the base scores and score changes. -/
theorem attn_chain (A : Finset String) (r : String → ℝ) (p : Par) (V H D T : ℝ → ℕ) (N : ℝ) (β KS M0 M1 : ℝ)
    (zf : ℝ → ℝ) (hNW : 0 < NW A r N) (I : Inst (V N) (H N) (D N) (T N)) (hC : Cond p N I)
    (hS : HeadSup β (q3 A r p V H D) (q4 A r p V H D) (q5 A r p V H D) N I) (hβ : 0 ≤ β)
    (hM0 : ∀ hd s, |I.S hd s| ≤ M0) (hM1 : ∀ c hd s, |I.dS c hd s| ≤ M1) :
    (∀ c, msHT (I.dS c) ≤ chq (q6 β KS p.κ D (q3 A r p V H D) (q4 A r p V H D)) c N) ∧
    (∀ hd s, I.P hd s ≤ Real.exp (2 * M0) / (T N : ℝ)) ∧
    msHT I.P ≤ (q7 M0 M1 T (q6 β KS p.κ D (q3 A r p V H D) (q4 A r p V H D))).1 N ∧
    (∀ c, msHT (I.dP c) ≤ chq (q7 M0 M1 T (q6 β KS p.κ D (q3 A r p V H D) (q4 A r p V H D))) c N) ∧
    meanSquare (H N * D N) I.Z ≤ Real.exp (2 * M0) * (q5 A r p V H D).1 N ∧
    (∀ c, meanSquare (H N * D N) (I.dZ c) ≤ chq (q8 β T (q5 A r p V H D)
      (q7 M0 M1 T (q6 β KS p.κ D (q3 A r p V H D) (q4 A r p V H D))) zf) c N) := by
  obtain ⟨-, -, hq3, hk4, hv5⟩ := prefix_chain A r p V H D T N hNW I hC
  obtain ⟨hV, hH, hD⟩ := hC.pos
  have hT : 0 < T N := Fin.pos I.qr
  have hTR : (0 : ℝ) < T N := by exact_mod_cast hT
  have hDR : (0 : ℝ) < D N := by exact_mod_cast hD
  have hκ : I.κ = p.κ N := hC.mult.2.2.2.2.2.2
  set Q3 := q3 A r p V H D with hQ3
  set Q4 := q4 A r p V H D with hQ4
  set Q5 := q5 A r p V H D with hQ5
  -- nonnegativity of the quantities (they bound mean squares)
  have n3 : 0 ≤ Q3.1 N := le_trans (meanSquare_nonneg _ _) hq3.1
  have n4 : 0 ≤ Q4.1 N := le_trans (meanSquare_nonneg _ _) (hk4 I.qr).1
  have n5 : 0 ≤ Q5.1 N := le_trans (meanSquare_nonneg _ _) (hv5 I.qr).1
  have c3 : ∀ c, 0 ≤ chq Q3 c N := fun c => le_trans (meanSquare_nonneg _ _) (hq3.2 c)
  have c4 : ∀ c, 0 ≤ chq Q4 c N := fun c => le_trans (meanSquare_nonneg _ _) ((hk4 I.qr).2 c)
  have c5 : ∀ c, 0 ≤ chq Q5 c N := fun c => le_trans (meanSquare_nonneg _ _) ((hv5 I.qr).2 c)
  -- (1) the score change
  have hdS : ∀ c, msHT (I.dS c) ≤ 3 * β * (p.κ N ^ 2 * (D N : ℝ) ^ 2) *
      (chq Q3 c N * Q4.1 N + Q3.1 N * chq Q4 c N + chq Q3 c N * chq Q4 c N) := by
    intro c
    have h := contract_local hH hT I.κ I.q (I.dq c) I.k (I.dk c) (β * D N * Q3.1 N) (β * D N * Q4.1 N)
      (β * D N * chq Q4 c N) (chq Q3 c N) (chq Q4 c N) hS.hq hS.hk (hS.hdk c) (hq3.2 c) (fun s => (hk4 s).2 c)
    have e : I.dS c = fun hd s => I.κ * headDot (fun i => I.q i + I.dq c i) (fun i => I.k s i + I.dk c s i) hd
        - I.κ * headDot I.q (I.k s) hd := rfl
    rw [e]
    refine h.trans (le_of_eq ?_)
    rw [hκ]; ring
  have hdS' : ∀ c, msHT (I.dS c) ≤ chq (q6 β KS p.κ D Q3 Q4) c N := by
    intro c
    refine (hdS c).trans (le_of_eq ?_)
    fin_cases c <;> rfl
  -- (2) the softmax
  have hsm : ∀ c, (∀ hd s, I.P hd s ≤ Real.exp (2 * M0) / (T N : ℝ)) ∧
      msHT I.P ≤ Real.exp (2 * M0) / (T N : ℝ) ^ 2 ∧
      msHT (I.dP c) ≤ 4 * Real.exp (4 * M1) * Real.exp (4 * M0) / (T N : ℝ) ^ 2 * msHT (I.dS c) := fun c =>
    softmax_local I.qr hC.last hH (fun hd s => I.S hd s) (I.dS c) M0 M1 hM0 (hM1 c)
  have hP0 : ∀ hd s, 0 ≤ I.P hd s := fun hd s => csr_nonneg _ _ _
  have hP1 : ∀ hd, ∑ s, I.P hd s = 1 := fun hd => causalSoftmaxRow_sum _ _
  have hdP : ∀ c, msHT (I.dP c) ≤ chq (q7 M0 M1 T (q6 β KS p.κ D Q3 Q4)) c N := by
    intro c
    have h := (hsm c).2.2
    have hK : 0 ≤ 4 * Real.exp (4 * M1) * Real.exp (4 * M0) / (T N : ℝ) ^ 2 := by positivity
    have h2 := mul_le_mul_of_nonneg_left (hdS' c) hK
    refine h.trans (h2.trans (le_of_eq ?_))
    fin_cases c <;> rfl
  -- (3) attention
  set Q7 := q7 M0 M1 T (q6 β KS p.κ D Q3 Q4) with hQ7
  have c7 : ∀ c, 0 ≤ chq Q7 c N := fun c => le_trans (by unfold msHT; positivity) (hdP c)
  have hatt : ∀ c, meanSquare (H N * D N) I.Z ≤ Real.exp (2 * M0) / (T N : ℝ) * T N * Q5.1 N ∧
      meanSquare (H N * D N) (I.dZ c) ≤ 3 * ((T N : ℝ) ^ 2 * (β * D N * Q5.1 N + β * D N * chq Q5 c N)
        * msHT (I.dP c) / D N + Real.exp (2 * M0) / (T N : ℝ) * T N * chq Q5 c N) := fun c =>
    attend_local hH hD hT I.P (I.dP c) I.v (I.dv c) (Real.exp (2 * M0) / (T N : ℝ)) (β * D N * Q5.1 N)
      (β * D N * chq Q5 c N) (chq Q5 c N) (Q5.1 N) hP0 hP1 (hsm c).1 hS.hv (hS.hdv c) (fun s => (hv5 s).2 c)
      (fun s => (hv5 s).1)
  have hpmT : Real.exp (2 * M0) / (T N : ℝ) * T N = Real.exp (2 * M0) := by field_simp
  refine ⟨hdS', (hsm 0).1, (hsm 0).2.1, hdP, ?_, fun c => ?_⟩
  · have := (hatt 0).1; rwa [hpmT] at this
  · have h := (hatt c).2
    rw [hpmT] at h
    have hdPc := hdP c
    have e1 : (T N : ℝ) ^ 2 * (β * D N * Q5.1 N + β * D N * chq Q5 c N) * msHT (I.dP c) / D N
        = β * (T N : ℝ) ^ 2 * (Q5.1 N + chq Q5 c N) * msHT (I.dP c) := by field_simp
    rw [e1] at h
    have hmb : β ≤ max β 1 := le_max_left _ _
    have hm1 : (1 : ℝ) ≤ max β 1 := le_max_right _ _
    have hq7 : Q7.1 N = Real.exp (2 * M0) / (T N : ℝ) ^ 2 := rfl
    have hT2 : (T N : ℝ) ^ 2 * Q7.1 N = Real.exp (2 * M0) := by rw [hq7]; field_simp
    have key : 3 * (β * (T N : ℝ) ^ 2 * (Q5.1 N + chq Q5 c N) * msHT (I.dP c) + Real.exp (2 * M0) * chq Q5 c N)
        ≤ 3 * max β 1 * (T N : ℝ) ^ 2 * (chq Q7 c N * Q5.1 N + Q7.1 N * chq Q5 c N + chq Q7 c N * chq Q5 c N) := by
      have hT0 : (0 : ℝ) ≤ (T N : ℝ) ^ 2 := sq_nonneg _
      have a1 : β * (T N : ℝ) ^ 2 * (Q5.1 N + chq Q5 c N) * msHT (I.dP c)
          ≤ max β 1 * (T N : ℝ) ^ 2 * (Q5.1 N + chq Q5 c N) * chq Q7 c N := by
        have hx : 0 ≤ (T N : ℝ) ^ 2 * (Q5.1 N + chq Q5 c N) := by have := c5 c; positivity
        have hms : 0 ≤ msHT (I.dP c) := by unfold msHT; positivity
        calc β * (T N : ℝ) ^ 2 * (Q5.1 N + chq Q5 c N) * msHT (I.dP c)
            = β * ((T N : ℝ) ^ 2 * (Q5.1 N + chq Q5 c N)) * msHT (I.dP c) := by ring
          _ ≤ max β 1 * ((T N : ℝ) ^ 2 * (Q5.1 N + chq Q5 c N)) * chq Q7 c N := by
              apply mul_le_mul (mul_le_mul_of_nonneg_right hmb hx) hdPc hms
              exact mul_nonneg (by linarith) hx
          _ = max β 1 * (T N : ℝ) ^ 2 * (Q5.1 N + chq Q5 c N) * chq Q7 c N := by ring
      have a2 : Real.exp (2 * M0) * chq Q5 c N ≤ max β 1 * ((T N : ℝ) ^ 2 * Q7.1 N) * chq Q5 c N := by
        rw [hT2]
        calc Real.exp (2 * M0) * chq Q5 c N = 1 * (Real.exp (2 * M0) * chq Q5 c N) := by ring
          _ ≤ max β 1 * (Real.exp (2 * M0) * chq Q5 c N) :=
              mul_le_mul_of_nonneg_right hm1 (mul_nonneg (Real.exp_pos _).le (c5 c))
          _ = max β 1 * Real.exp (2 * M0) * chq Q5 c N := by ring
      have e : max β 1 * (T N : ℝ) ^ 2 * (Q5.1 N + chq Q5 c N) * chq Q7 c N
          + max β 1 * ((T N : ℝ) ^ 2 * Q7.1 N) * chq Q5 c N
          = max β 1 * (T N : ℝ) ^ 2 * (chq Q7 c N * Q5.1 N + Q7.1 N * chq Q5 c N + chq Q7 c N * chq Q5 c N) := by
        ring
      linarith [a1, a2, e]
    have hfin : chq (q8 β T Q5 Q7 zf) c N
        = 3 * max β 1 * (T N : ℝ) ^ 2 * (chq Q7 c N * Q5.1 N + Q7.1 N * chq Q5 c N + chq Q7 c N * chq Q5 c N) := by
      fin_cases c <;> rfl
    rw [hfin]
    linarith

end TensorEngine.Rules.TrainedAttn
