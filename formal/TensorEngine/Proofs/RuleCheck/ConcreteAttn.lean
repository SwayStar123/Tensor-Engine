/- The engine's derived exponents are upper bounds for a pre-norm attention block (`Attn.ops`: the behaviour dump's
   `attn_plain` with its Adam parameterization; the differential test checks it is solve's network): embedding, RMS
   norm with a gain, q/k/v projections, the score contraction, softmax over the positions, attention, the output
   projection, the residual add, the final norm and the unembedding. As for the MLP (Concrete.lean) the evaluator's
   output is computed by the kernel and every model side condition by computation; the norms' deltas use the lower
   bounds of their inputs' forward scales (`evaluate_sound_lower`), here the embedding's output and the residual sum,
   attained from the linear init identity and the sum's non-cancellation. -/
import Mathlib.Probability.Independence.Basic
import TensorEngine.Proofs.RuleCheck.ConcreteAttnBasic
import TensorEngine.Proofs.RuleCheck.ConcreteModel
import TensorEngine.Proofs.RuleCheck.Lower

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 8000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-! ### node hypotheses from the claims, given the model's side conditions -/

theorem nodeHyp_norm {op : OpInfo} {i : Nat} {σ μ gr : Exp} {ctx : Ctx} {xe : Exp} {q : Nat → ChangeQ}
    {qy : ChangeQ} (hk : op.kind = "norm") (hzg : op.zeroGain = false) (hl : op.normKind ≠ "l2") (hxe : ctx.exact = some xe)
    (hx : Lower A r (q i).1 xe) (hc : NormClaims A r (q i) qy σ μ) :
    NodeHyp A r ⟨op, [i], some ⟨some σ, some μ, some gr⟩, ctx, none⟩ [q i] qy := by
  obtain ⟨qg, qmu, qrel, K, K1, K2, hg, hmu, h0, ⟨nyS, nyL, nyP, nyG⟩, hF, hrel1, hrel2, hid⟩ := hc
  exact ⟨FwdHyp.prim (FwdHypPrim.normRms hk hl hg h0.1 K hF) rfl,
    DeltaHyp.normRms hk hzg hl hxe hx hg hmu h0 K1 K2 hrel1 hrel2 hid, nyS, nyL, nyP, nyG⟩

theorem nodeHyp_contract {op : OpInfo} {i j : Nat} {p : Option ParamScales} {ctx : Ctx} {o k ag : Exp}
    {q : Nat → ChangeQ} {qz : ChangeQ} (hk : op.kind = "contract") (hsame : op.sameInputs = false)
    (ho : op.over = some o) (hf : ctx.factor = some k) (hcoh : initCoherent op ctx.assumptions = false)
    (hag : alignedGain o ctx.assumptions.activationAlignment = pure ag) (hc : ContractClaims A r (q i) (q j) qz o k ag) (hng : pretrainedShape p = false := by rfl) :
    NodeHyp A r ⟨op, [i, j], p, ctx, none⟩ [q i, q j] qz := by
  obtain ⟨kk, n, G, K, hkk, hn, hG, ⟨nG, nkk, na, nb, nch⟩, ⟨nzS, nzL, nzP⟩, hF, hid⟩ := hc
  exact ⟨FwdHyp.prim (FwdHypPrim.contractInit hk hsame ho hf hcoh hkk hn ⟨na, nb, nkk⟩ hF) hng,
    DeltaHyp.contract hk ho hf hag hG hkk ⟨nG, nkk, na, nb, nch⟩ K hid, nzS, nzL, nzP⟩

theorem nodeHyp_softmax {op : OpInfo} {i : Nat} {p : Option ParamScales} {ctx : Ctx} {keys : Exp}
    {q : Nat → ChangeQ} {qz : ChangeQ} (hk : op.kind = "softmax") (hkeys : op.keys = some keys)
    (hc : SoftmaxClaims A r (q i) qz keys) (hng : pretrainedShape p = false := by rfl) : NodeHyp A r ⟨op, [i], p, ctx, none⟩ [q i] qz := by
  obtain ⟨n, K, hn, nch, ⟨nzS, nzL, nzP⟩, hF, hid⟩ := hc
  exact ⟨FwdHyp.prim (FwdHypPrim.softmax hk hkeys hn K hF) hng, DeltaHyp.softmax hk hkeys hn nch K hid, nzS, nzL, nzP⟩

/-- The value term is read at the alignment's gain (`upper_valueChangeGain`: a value-change gain dominates it); input
    `k`, the weights' logits, is read only by the score-value covariance branch `hao` excludes. -/
theorem nodeHyp_attend (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {i j k : Nat} {p : Option ParamScales} {ctx : Ctx}
    {keys eff ag : Exp} {gs : List Exp} {q : Nat → ChangeQ} {qz : ChangeQ} (hk : op.kind = "attend")
    (hkeys : op.keys = some keys)
    (heff : effectiveCount keys (averageCoherence op ctx.assumptions ctx.assumptions.valueIndependence) = pure eff)
    (hag : alignedGain keys ctx.assumptions.activationAlignment = pure ag)
    (hvg : valueChangeGains keys ctx.assumptions = pure gs)
    (hc : AttendClaims A r (q i) (q j) qz keys eff ag) (hng : pretrainedShape p = false := by rfl)
    (hao : acrossOverlapOf op ctx.assumptions = none := by rfl) :
    NodeHyp A r ⟨op, [i, j, k], p, ctx, none⟩ [q i, q j, q k] qz := by
  obtain ⟨n, qm, G, Km, K, hn, hG, ⟨nw, nm, nv, nG, nch⟩, ⟨nzS, nzL, nzP⟩, hcommon, hF, hid⟩ := hc
  obtain ⟨u, hu, hGu⟩ := upper_valueChangeGain hr hag hvg hG
  exact ⟨FwdHyp.prim (FwdHypPrim.attend hk hkeys heff hao hn ⟨nw, nm, nv⟩ Km hcommon K hF) hng,
    DeltaHyp.attend hk hkeys hag hvg hu hG hGu ⟨nG, nG, nw, nv, nch⟩ K
      (fun c N hN => (hid c N hN).trans_eq (by ring)), nzS, nzL, nzP⟩

/-- The overlap branch (`Assumptions.across_overlaps` entry e of an average read coherent): input `k`, the weights'
    logits, enters the forward bound (`forward_attend_overlap_sound`); `hc` is a hypothesis on the real quantities
    (its forward part derived on the executed ops by `fwdHyp_attend_overlap_of_claim`); the change as
    `nodeHyp_attend`. -/
theorem nodeHyp_attendOverlap (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {i j k : Nat} {p : Option ParamScales} {ctx : Ctx}
    {keys eff e ag : Exp} {gs : List Exp} {q : Nat → ChangeQ} {qz : ChangeQ} (hk : op.kind = "attend")
    (hkeys : op.keys = some keys) (hcoh : averagedCoherent op ctx.assumptions = true)
    (heff : acrossEffectiveCount op ctx.assumptions keys = pure eff)
    (hao : acrossOverlapOf op ctx.assumptions = some e)
    (hag : alignedGain keys ctx.assumptions.activationAlignment = pure ag)
    (hvg : valueChangeGains keys ctx.assumptions = pure gs)
    (hc : AttendOverlapClaims A r (q i) (q j) (q k) qz keys eff e ag) (hng : pretrainedShape p = false := by rfl) :
    NodeHyp A r ⟨op, [i, j, k], p, ctx, none⟩ [q i, q j, q k] qz := by
  obtain ⟨n, qm, G, Km, K, hn, hG, ⟨nw, nm, nv, nl, nG, nch⟩, ⟨nzS, nzL, nzP⟩, hcommon, hF, hid⟩ := hc
  obtain ⟨u, hu, hGu⟩ := upper_valueChangeGain hr hag hvg hG
  exact ⟨FwdHyp.prim (FwdHypPrim.attendOverlap hk hkeys hcoh heff hao hn ⟨nw, nm, nv, nl⟩ Km hcommon K hF) hng,
    DeltaHyp.attend hk hkeys hag hvg hu hG hGu ⟨nG, nG, nw, nv, nch⟩ K
      (fun c N hN => (hid c N hN).trans_eq (by ring)), nzS, nzL, nzP⟩

theorem nodeHyp_reshape {op : OpInfo} {i : Nat} {p : Option ParamScales} {ctx : Ctx} {q : Nat → ChangeQ}
    {qy : ChangeQ} (hk : op.kind = "reshape") (hc : ReshapeClaims A r (q i) qy) (hng : pretrainedShape p = false := by rfl) :
    NodeHyp A r ⟨op, [i], p, ctx, none⟩ [q i] qy := by
  obtain ⟨K, nx, nch, ⟨nyS, nyL, nyP, nyG⟩, hF, hid⟩ := hc
  exact ⟨FwdHyp.prim (FwdHypPrim.reshape hk nx K hF) hng, DeltaHyp.passthrough (Or.inl hk) nch K hid, nyS, nyL, nyP, nyG⟩

theorem nodeHyp_add {op : OpInfo} {i j : Nat} {p : Option ParamScales} {ctx : Ctx} {q : Nat → ChangeQ}
    {qz : ChangeQ} (hk : op.kind = "add") (hc : AddClaims A r (q i) (q j) qz) (hng : pretrainedShape p = false := by rfl) :
    NodeHyp A r ⟨op, [i, j], p, ctx, none⟩ [q i, q j] qz := by
  obtain ⟨K, h0, nch, ⟨nzS, nzL, nzP⟩, hF, hid⟩ := hc
  exact ⟨FwdHyp.prim (FwdHypPrim.add hk h0 K hF) hng, DeltaHyp.add hk nch K hid, nzS, nzL, nzP⟩

/-! ### the attention block -/

theorem Attn.evaluate_eq :
    evaluateStreams true Attn.ops (inputVals 1) MAX_STREAM_ITERATIONS [] 0 = some (Attn.vals, [], true, 1) := by
  decide +kernel

theorem Attn.evaluates : EvaluatesTo 1 Attn.ops Attn.vals := evaluatesTo_of_run (S := []) (k := 1) (by decide +kernel)

/-- **The engine's derived scales are upper bounds for the derived pre-norm attention block** (Adam,
    `Rules/Examples.lean`, solve's network by the differential test), at every tensor: the second moment at init
    and the mean-square change per step in each channel are at most a constant times N^(2 e) along any ray of the
    axes (width, seq) for the exponents e the model evaluates (the attention weights seq^-1; the attention output
    and the residual branch O(1) at init, the engine's read sd(scores) P^1/2 = 1 over the fixed vocabulary: q, k
    and v of one input, read through the score-value covariance (`nodeHyp_attendOverlap`); the logits width^-1/2;
    every change O(1), the weights' seq^-1).
    Given only the claims on the real quantities at each op (attention's, `AttendOverlapClaims`, keeps the score-value
    covariance term), the input's scale, and (for the norms' inputs: the
    embedding's output and the residual sum) the lower claims: the embedding's init identity with its variance from
    below, the sum not cancelling its stream part. -/
theorem attn_plain_adam_bounds (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ)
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
    (hscores : ContractClaims A r (q 3) (q 4) (q 6) one one one)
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
    ∀ i (hi : i < Attn.vals.length), ChangeR A r (q i) Attn.vals[i] := by
  have hlen : Attn.ops.length = 13 := rfl
  refine (evaluate_sound_lower hr Attn.lowerSet q Attn.ops 1 Attn.vals [] 1 Attn.evaluate_eq
    (fun i hi => by
      have hi0 : i = 0 := by omega
      subst hi0
      exact ⟨hx, fun _ => hxl⟩)
    (fun j hj hP => ?_) (fun j hj vs hP hvs => ?_) (fun j hj hL => ?_)).1
  · -- the lower claims: embed (output 1) and the residual sum (output 11)
    rw [hlen] at hj
    match j, hj with
    | 0, _ =>
      obtain ⟨s2, kk, n, hs2, hkk, hn, hid⟩ := hembed_low
      exact ⟨LowHyp.linearInit (op := (Attn.ops[0]'(by decide)).op)
        (ctx := (Attn.ops[0]'(by decide)).ctx)
        rfl rfl rfl hs2 hkk hn hid, fun i hi => by
          rw [show (Attn.ops[0]'(by decide)).inputs = [0] from rfl] at hi; cases hi; rfl⟩
    | 10, _ =>
      obtain ⟨c, hc, hid⟩ := hres_low
      exact ⟨LowHyp.add (op := (Attn.ops[10]'(by decide)).op) (ctx := (Attn.ops[10]'(by decide)).ctx)
        (p := none) rfl c hc hid, fun i hi => by
          rw [show (Attn.ops[10]'(by decide)).inputs = [1, 10] from rfl] at hi; cases hi; rfl⟩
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
  · -- the dominance checks, on the computed inputs
    rw [hlen] at hj
    match j, hj with
    | 0, _ =>
      have e : (Attn.ops[0]'(by decide)).inputs.mapM (Attn.vals[·]?) = some [Attn.vals[0]'(by decide)] := by
        decide +kernel
      rw [e] at hvs; cases hvs
      exact (by decide +kernel : lowerOK (Attn.ops[0]'(by decide)).op (Attn.ops[0]'(by decide)).p
        ([Attn.vals[0]'(by decide)].map (·.1)) = true)
    | 10, _ =>
      have e : (Attn.ops[10]'(by decide)).inputs.mapM (Attn.vals[·]?) =
          some [Attn.vals[1]'(by decide), Attn.vals[10]'(by decide)] := by decide +kernel
      rw [e] at hvs; cases hvs
      exact (by decide +kernel : lowerOK (Attn.ops[10]'(by decide)).op (Attn.ops[10]'(by decide)).p
        ([Attn.vals[1]'(by decide), Attn.vals[10]'(by decide)].map (·.1)) = true)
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
  · -- the upper claims, op by op, with the model's side conditions computed
    rw [hlen] at hj
    match j, hj with
    | 0, _ =>
      exact nodeHyp_linearInit (op := (Attn.ops[0]'(by decide)).op)
        (ctx := (Attn.ops[0]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (propagationGain_all (by decide +kernel) (by decide +kernel)
          (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))) hembed rfl
    | 1, _ =>
      exact nodeHyp_norm (op := (Attn.ops[1]'(by decide)).op) (ctx := (Attn.ops[1]'(by decide)).ctx)
        (gr := one) rfl rfl (by decide) rfl (hL 1 (by decide) rfl) hln
    | 2, _ =>
      exact nodeHyp_linearInit (op := (Attn.ops[2]'(by decide)).op)
        (ctx := (Attn.ops[2]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (propagationGain_all (by decide +kernel) (by decide +kernel)
          (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))) hW_q rfl
    | 3, _ =>
      exact nodeHyp_linearInit (op := (Attn.ops[3]'(by decide)).op)
        (ctx := (Attn.ops[3]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (propagationGain_all (by decide +kernel) (by decide +kernel)
          (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))) hW_k rfl
    | 4, _ =>
      exact nodeHyp_linearInit (op := (Attn.ops[4]'(by decide)).op)
        (ctx := (Attn.ops[4]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (propagationGain_all (by decide +kernel) (by decide +kernel)
          (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))) hW_v rfl
    | 5, _ =>
      exact nodeHyp_contract (op := (Attn.ops[5]'(by decide)).op) (ctx := (Attn.ops[5]'(by decide)).ctx)
        (p := none) rfl rfl rfl rfl rfl (eq_pure_of_run (pureLike_alignedGain _ _) (by decide +kernel)) hscores
    | 6, _ =>
      exact nodeHyp_softmax (op := (Attn.ops[6]'(by decide)).op) (ctx := (Attn.ops[6]'(by decide)).ctx)
        (p := none) rfl rfl hprobs
    | 7, _ =>
      exact nodeHyp_attendOverlap hr (gs := [Attn.seq 1]) (op := (Attn.ops[7]'(by decide)).op)
        (ctx := (Attn.ops[7]'(by decide)).ctx)
        (p := none) rfl rfl (by decide) (eq_pure_of_run (pureLike_acrossEffectiveCount _ _ _) (by decide +kernel)) rfl
        (eq_pure_of_run (pureLike_alignedGain _ _) (by decide +kernel))
        (eq_pure_of_run (pureLike_valueChangeGains _ _) (by decide +kernel)) hattn
    | 8, _ =>
      exact nodeHyp_reshape (op := (Attn.ops[8]'(by decide)).op) (ctx := (Attn.ops[8]'(by decide)).ctx)
        (p := none) rfl hmerge
    | 9, _ =>
      exact nodeHyp_linearInit (op := (Attn.ops[9]'(by decide)).op)
        (ctx := (Attn.ops[9]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (propagationGain_all (by decide +kernel) (by decide +kernel)
          (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))) hW_o rfl
    | 10, _ =>
      exact nodeHyp_add (op := (Attn.ops[10]'(by decide)).op) (ctx := (Attn.ops[10]'(by decide)).ctx)
        (p := none) rfl hres
    | 11, _ =>
      exact nodeHyp_norm (op := (Attn.ops[11]'(by decide)).op) (ctx := (Attn.ops[11]'(by decide)).ctx)
        (gr := one) rfl rfl (by decide) rfl (hL 11 (by decide) rfl) hln_f
    | 12, _ =>
      exact nodeHyp_linearInit (op := (Attn.ops[12]'(by decide)).op)
        (ctx := (Attn.ops[12]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (propagationGain_all (by decide +kernel) (by decide +kernel)
          (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))) hunembed rfl
    | n + 13, h => exact absurd h (by omega)

end TensorEngine.Rules
