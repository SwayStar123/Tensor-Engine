/- The rule model's soundness for the head_dim-growing attention block (`AttnHd.ops`, Rules/AttnHeadDim.lean), stated
   like `attn_plain_adam_bounds` (Proofs/RuleCheck/ConcreteAttn.lean): the evaluator's output is computed by the kernel,
   every model side condition by computation, and the per-op claims on the real quantities are the hypotheses. Also
   the PREFIX of both attention graphs (embed, ln, W_q, W_k, W_v: the first five ops of `Attn.ops` and `AttnHd.ops`,
   which coincide) as its own evaluation (`attn_prefix_bounds`): the trained theorems use it to obtain uniform bounds on
   the q, k, v quantities before defining the attention ops' quantities. -/
import TensorEngine.Proofs.RuleCheck.ConcreteAttn
import TensorEngine.Proofs.TrainedAttention.ModelHdBasic
import TensorEngine.Proofs.TrainedAttention.ModelHdRule
import TensorEngine.Rules.AttnHeadDim

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 8000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

theorem AttnHd.evaluate_eq :
    evaluateStreams true AttnHd.ops (inputVals 1) MAX_STREAM_ITERATIONS [] 0 = some (AttnHd.vals, [], true, 1) := by
  decide +kernel

theorem AttnHd.evaluates : EvaluatesTo 1 AttnHd.ops AttnHd.vals :=
  evaluatesTo_of_run (S := []) (k := 1) (by decide +kernel)

/-- **The engine's derived scales are upper bounds for the head_dim-growing attention block** (Adam), given the
    per-op claims on the real quantities: as `attn_plain_adam_bounds`, with the score contraction over head_dim
    (width^1) with multiplier width^-1 and aligned gain width^1. -/
theorem attnHd_adam_bounds (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ)
    (hx : ChangeR A r (q 0) (one, none, none, none, none)) (hxl : Lower A r (q 0).1 one)
    (hembed : LinearInitClaims A r (q 0) (q 1) one one one one one one [one])
    (hembed_low : LinearInitLower A r (q 0) (q 1) one one one)
    (hln : NormClaims A r (q 1) (q 2) one one)
    (hW_q : LinearInitClaims A r (q 2) (q 3) (Attn.width (-1/2)) (Attn.width (-1)) (Attn.width (-1)) one
      (Attn.width 1) (Attn.width (1/2)) [Attn.width 1])
    (hW_k : LinearInitClaims A r (q 2) (q 4) (Attn.width (-1/2)) (Attn.width (-1)) (Attn.width (-1)) one
      (Attn.width 1) (Attn.width (1/2)) [Attn.width 1])
    (hW_v : LinearInitClaims A r (q 2) (q 5) (Attn.width (-1/2)) (Attn.width (-1)) (Attn.width (-1)) one
      (Attn.width 1) (Attn.width (1/2)) [Attn.width 1])
    (hscores : ContractClaims A r (q 3) (q 4) (q 6) (Attn.width 1) (Attn.width (-1)) (Attn.width 1))
    (hprobs : SoftmaxClaims A r (q 6) (q 7) (Attn.seq 1))
    (hattn : AttendOverlapClaims A r (q 7) (q 5) (q 6) (q 8) (Attn.seq 1) one one (Attn.seq 1))
    (hmerge : ReshapeClaims A r (q 8) (q 9))
    (hW_o : LinearInitClaims A r (q 9) (q 10) (Attn.width (-1/2)) (Attn.width (-1)) (Attn.width (-1)) one
      (Attn.width 1) (Attn.width (1/2)) [Attn.width 1])
    (hres : AddClaims A r (q 1) (q 10) (q 11))
    (hres_low : ∃ c : ℝ, 0 < c ∧ ∀ N : ℝ, 1 ≤ N → c * (q 1).1 N ≤ (q 11).1 N)
    (hln_f : NormClaims A r (q 11) (q 12) one one)
    (hunembed : LinearInitClaims A r (q 12) (q 13) (Attn.width (-1)) (Attn.width (-1)) (Attn.width (-1)) one
      (Attn.width 1) (Attn.width 1) [Attn.width 1]) :
    ∀ i (hi : i < AttnHd.vals.length), ChangeR A r (q i) AttnHd.vals[i] := by
  have hlen : AttnHd.ops.length = 13 := rfl
  refine (evaluate_sound_lower hr Attn.lowerSet q AttnHd.ops 1 AttnHd.vals [] 1 AttnHd.evaluate_eq
    (fun i hi => by
      have hi0 : i = 0 := by omega
      subst hi0
      exact ⟨hx, fun _ => hxl⟩)
    (fun j hj hP => ?_) (fun j hj vs hP hvs => ?_) (fun j hj hL => ?_)).1
  · rw [hlen] at hj
    match j, hj with
    | 0, _ =>
      obtain ⟨s2, kk, n, hs2, hkk, hn, hid⟩ := hembed_low
      exact ⟨LowHyp.linearInit (op := (AttnHd.ops[0]'(by decide)).op)
        (ctx := (AttnHd.ops[0]'(by decide)).ctx)
        rfl rfl rfl hs2 hkk hn hid, fun i hi => by
          rw [show (AttnHd.ops[0]'(by decide)).inputs = [0] from rfl] at hi; cases hi; rfl⟩
    | 10, _ =>
      obtain ⟨c, hc, hid⟩ := hres_low
      exact ⟨LowHyp.add (op := (AttnHd.ops[10]'(by decide)).op)
        (ctx := (AttnHd.ops[10]'(by decide)).ctx)
        (p := none) rfl c hc hid, fun i hi => by
          rw [show (AttnHd.ops[10]'(by decide)).inputs = [1, 10] from rfl] at hi; cases hi; rfl⟩
    | 1, _ => simp [Attn.lowerSet] at hP
    | 2, _ => simp [Attn.lowerSet] at hP
    | 3, _ => simp [Attn.lowerSet] at hP
    | 4, _ => simp [Attn.lowerSet] at hP
    | 5, _ => simp [Attn.lowerSet] at hP
    | 6, _ => simp [Attn.lowerSet] at hP
    | 7, _ => simp [Attn.lowerSet] at hP
    | 8, _ => simp [Attn.lowerSet] at hP
    | 9, _ => simp [Attn.lowerSet] at hP
    | 11, _ => simp [Attn.lowerSet] at hP
    | 12, _ => simp [Attn.lowerSet] at hP
    | n + 13, h => exact absurd h (by omega)
  · rw [hlen] at hj
    match j, hj with
    | 0, _ =>
      have e : (AttnHd.ops[0]'(by decide)).inputs.mapM (AttnHd.vals[·]?)
          = some [AttnHd.vals[0]'(by decide)] := by
        decide +kernel
      rw [e] at hvs; cases hvs
      exact (by decide +kernel : lowerOK (AttnHd.ops[0]'(by decide)).op (AttnHd.ops[0]'(by decide)).p
        ([AttnHd.vals[0]'(by decide)].map (·.1)) = true)
    | 10, _ =>
      have e : (AttnHd.ops[10]'(by decide)).inputs.mapM (AttnHd.vals[·]?) =
          some [AttnHd.vals[1]'(by decide), AttnHd.vals[10]'(by decide)] := by decide +kernel
      rw [e] at hvs; cases hvs
      exact (by decide +kernel : lowerOK (AttnHd.ops[10]'(by decide)).op (AttnHd.ops[10]'(by decide)).p
        ([AttnHd.vals[1]'(by decide), AttnHd.vals[10]'(by decide)].map (·.1)) = true)
    | 1, _ => simp [Attn.lowerSet] at hP
    | 2, _ => simp [Attn.lowerSet] at hP
    | 3, _ => simp [Attn.lowerSet] at hP
    | 4, _ => simp [Attn.lowerSet] at hP
    | 5, _ => simp [Attn.lowerSet] at hP
    | 6, _ => simp [Attn.lowerSet] at hP
    | 7, _ => simp [Attn.lowerSet] at hP
    | 8, _ => simp [Attn.lowerSet] at hP
    | 9, _ => simp [Attn.lowerSet] at hP
    | 11, _ => simp [Attn.lowerSet] at hP
    | 12, _ => simp [Attn.lowerSet] at hP
    | n + 13, h => exact absurd h (by omega)
  · rw [hlen] at hj
    match j, hj with
    | 0, _ =>
      exact nodeHyp_linearInit (op := (AttnHd.ops[0]'(by decide)).op)
        (ctx := (AttnHd.ops[0]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (propagationGain_all (by decide +kernel) (by decide +kernel)
          (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))) hembed rfl
    | 1, _ =>
      exact nodeHyp_norm (op := (AttnHd.ops[1]'(by decide)).op) (ctx := (AttnHd.ops[1]'(by decide)).ctx)
        (gr := one) rfl rfl (by decide) rfl (hL 1 (by decide) rfl) hln
    | 2, _ =>
      exact nodeHyp_linearInit (op := (AttnHd.ops[2]'(by decide)).op)
        (ctx := (AttnHd.ops[2]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (propagationGain_all (by decide +kernel) (by decide +kernel)
          (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))) hW_q rfl
    | 3, _ =>
      exact nodeHyp_linearInit (op := (AttnHd.ops[3]'(by decide)).op)
        (ctx := (AttnHd.ops[3]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (propagationGain_all (by decide +kernel) (by decide +kernel)
          (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))) hW_k rfl
    | 4, _ =>
      exact nodeHyp_linearInit (op := (AttnHd.ops[4]'(by decide)).op)
        (ctx := (AttnHd.ops[4]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (propagationGain_all (by decide +kernel) (by decide +kernel)
          (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))) hW_v rfl
    | 5, _ =>
      exact nodeHyp_contract (op := (AttnHd.ops[5]'(by decide)).op)
        (ctx := (AttnHd.ops[5]'(by decide)).ctx)
        (p := none) rfl rfl rfl rfl rfl (eq_pure_of_run (pureLike_alignedGain _ _) (by decide +kernel)) hscores
    | 6, _ =>
      exact nodeHyp_softmax (op := (AttnHd.ops[6]'(by decide)).op)
        (ctx := (AttnHd.ops[6]'(by decide)).ctx)
        (p := none) rfl rfl hprobs
    | 7, _ =>
      exact nodeHyp_attendOverlap hr (gs := [Attn.seq 1]) (op := (AttnHd.ops[7]'(by decide)).op)
        (ctx := (AttnHd.ops[7]'(by decide)).ctx)
        (p := none) rfl rfl (by decide) (eq_pure_of_run (pureLike_acrossEffectiveCount _ _ _) (by decide +kernel)) rfl
        (eq_pure_of_run (pureLike_alignedGain _ _) (by decide +kernel))
        (eq_pure_of_run (pureLike_valueChangeGains _ _) (by decide +kernel)) hattn
    | 8, _ =>
      exact nodeHyp_reshape (op := (AttnHd.ops[8]'(by decide)).op)
        (ctx := (AttnHd.ops[8]'(by decide)).ctx)
        (p := none) rfl hmerge
    | 9, _ =>
      exact nodeHyp_linearInit (op := (AttnHd.ops[9]'(by decide)).op)
        (ctx := (AttnHd.ops[9]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (propagationGain_all (by decide +kernel) (by decide +kernel)
          (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))) hW_o rfl
    | 10, _ =>
      exact nodeHyp_add (op := (AttnHd.ops[10]'(by decide)).op)
        (ctx := (AttnHd.ops[10]'(by decide)).ctx)
        (p := none) rfl hres
    | 11, _ =>
      exact nodeHyp_norm (op := (AttnHd.ops[11]'(by decide)).op) (ctx := (AttnHd.ops[11]'(by decide)).ctx)
        (gr := one) rfl rfl (by decide) rfl (hL 11 (by decide) rfl) hln_f
    | 12, _ =>
      exact nodeHyp_linearInit (op := (AttnHd.ops[12]'(by decide)).op)
        (ctx := (AttnHd.ops[12]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (propagationGain_all (by decide +kernel) (by decide +kernel)
          (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))) hunembed rfl
    | n + 13, h => exact absurd h (by omega)

/-! ### the shared prefix: embed, ln, W_q, W_k, W_v -/

theorem AttnPre.evaluate_eq :
    evaluateStreams true AttnPre.ops (inputVals 1) MAX_STREAM_ITERATIONS [] 0 = some (AttnPre.vals, [], true, 1) := by
  decide +kernel

/-- **The prefix's derived scales are upper bounds** (tokens, embed, ln, W_q, W_k, W_v: the first six tensors of both
    attention graphs), given the per-op claims of these five ops only. -/
theorem attn_prefix_bounds (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ)
    (hx : ChangeR A r (q 0) (one, none, none, none, none)) (hxl : Lower A r (q 0).1 one)
    (hembed : LinearInitClaims A r (q 0) (q 1) one one one one one one [one])
    (hembed_low : LinearInitLower A r (q 0) (q 1) one one one)
    (hln : NormClaims A r (q 1) (q 2) one one)
    (hW_q : LinearInitClaims A r (q 2) (q 3) (Attn.width (-1/2)) (Attn.width (-1)) (Attn.width (-1)) one
      (Attn.width 1) (Attn.width (1/2)) [Attn.width 1])
    (hW_k : LinearInitClaims A r (q 2) (q 4) (Attn.width (-1/2)) (Attn.width (-1)) (Attn.width (-1)) one
      (Attn.width 1) (Attn.width (1/2)) [Attn.width 1])
    (hW_v : LinearInitClaims A r (q 2) (q 5) (Attn.width (-1/2)) (Attn.width (-1)) (Attn.width (-1)) one
      (Attn.width 1) (Attn.width (1/2)) [Attn.width 1]) :
    ∀ i (hi : i < AttnPre.vals.length), ChangeR A r (q i) AttnPre.vals[i] := by
  have hlen : AttnPre.ops.length = 5 := rfl
  refine (evaluate_sound_lower hr Attn.lowerSet q AttnPre.ops 1 AttnPre.vals [] 1 AttnPre.evaluate_eq
    (fun i hi => by
      have hi0 : i = 0 := by omega
      subst hi0
      exact ⟨hx, fun _ => hxl⟩)
    (fun j hj hP => ?_) (fun j hj vs hP hvs => ?_) (fun j hj hL => ?_)).1
  · rw [hlen] at hj
    match j, hj with
    | 0, _ =>
      obtain ⟨s2, kk, n, hs2, hkk, hn, hid⟩ := hembed_low
      exact ⟨LowHyp.linearInit (op := (AttnPre.ops[0]'(by decide)).op) (ctx := (AttnPre.ops[0]'(by decide)).ctx)
        rfl rfl rfl hs2 hkk hn hid, fun i hi => by
          rw [show (AttnPre.ops[0]'(by decide)).inputs = [0] from rfl] at hi; cases hi; rfl⟩
    | 1, _ => simp [Attn.lowerSet] at hP
    | 2, _ => simp [Attn.lowerSet] at hP
    | 3, _ => simp [Attn.lowerSet] at hP
    | 4, _ => simp [Attn.lowerSet] at hP
    | n + 5, h => exact absurd h (by omega)
  · rw [hlen] at hj
    match j, hj with
    | 0, _ =>
      have e : (AttnPre.ops[0]'(by decide)).inputs.mapM (AttnPre.vals[·]?) = some [AttnPre.vals[0]'(by decide)] := by
        decide +kernel
      rw [e] at hvs; cases hvs
      exact (by decide +kernel : lowerOK (AttnPre.ops[0]'(by decide)).op (AttnPre.ops[0]'(by decide)).p
        ([AttnPre.vals[0]'(by decide)].map (·.1)) = true)
    | 1, _ => simp [Attn.lowerSet] at hP
    | 2, _ => simp [Attn.lowerSet] at hP
    | 3, _ => simp [Attn.lowerSet] at hP
    | 4, _ => simp [Attn.lowerSet] at hP
    | n + 5, h => exact absurd h (by omega)
  · rw [hlen] at hj
    match j, hj with
    | 0, _ =>
      exact nodeHyp_linearInit (op := (AttnPre.ops[0]'(by decide)).op) (ctx := (AttnPre.ops[0]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (propagationGain_all (by decide +kernel) (by decide +kernel)
          (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))) hembed rfl
    | 1, _ =>
      exact nodeHyp_norm (op := (AttnPre.ops[1]'(by decide)).op) (ctx := (AttnPre.ops[1]'(by decide)).ctx)
        (gr := one) rfl rfl (by decide) rfl (hL 1 (by decide) rfl) hln
    | 2, _ =>
      exact nodeHyp_linearInit (op := (AttnPre.ops[2]'(by decide)).op) (ctx := (AttnPre.ops[2]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (propagationGain_all (by decide +kernel) (by decide +kernel)
          (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))) hW_q rfl
    | 3, _ =>
      exact nodeHyp_linearInit (op := (AttnPre.ops[3]'(by decide)).op) (ctx := (AttnPre.ops[3]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (propagationGain_all (by decide +kernel) (by decide +kernel)
          (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))) hW_k rfl
    | 4, _ =>
      exact nodeHyp_linearInit (op := (AttnPre.ops[4]'(by decide)).op) (ctx := (AttnPre.ops[4]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (propagationGain_all (by decide +kernel) (by decide +kernel)
          (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))) hW_v rfl
    | n + 5, h => exact absurd h (by omega)

end TensorEngine.Rules
