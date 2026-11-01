/- The part of `Proofs/RuleCheck/Concrete.lean` with the results that evaluate the rule model (`forwardPrim`,
   `delta`, `backward`). -/
import TensorEngine.Proofs.RuleCheck.ConcreteRule
import TensorEngine.Proofs.RuleCheck.SweepConv

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-! ### from the claims to the node hypotheses, given the model's side conditions -/

theorem nodeHyp_linearInit {op : OpInfo} {i : Nat} {σ μ gr k pg : Exp} {ctx : Ctx} {st : String}
    {rk : Option Exp} {gs : List Exp} {q : Nat → ChangeQ} {qy : ChangeQ}
    (hk : op.kind = "linear") (hf : ctx.factor = some k) (hcoh : initCoherent op ctx.assumptions = false)
    (hst : structureOf op ctx.assumptions = pure st) (hrank : rankOf op ctx.assumptions = pure rk)
    (hug : updateGains (fans op).1 (fans op).2 st (positionsOf op) rk = pure gs)
    (hpg : propagationGain (fans op).1 (fans op).2 (shareOf op ctx.assumptions) = pure pg)
    (hc : LinearInitClaims A r (q i) qy σ μ gr k (fans op).1 pg gs) :
    NodeHyp A r ⟨op, [i], some ⟨some σ, some μ, some gr⟩, ctx, none⟩ [q i] qy := by
  obtain ⟨s2, kk, n, qmu, qG, P, Gq, K, hs2, hkk, hn, hmu, hG, hP, hGq, ⟨ns2, nkk, nmu, nG, nP, nGq⟩,
    ⟨nx, nxS, nxL, nxP⟩, ⟨nyS, nyL, nyP⟩, hF, hS, hL, hPr⟩ := hc
  refine ⟨FwdHyp.prim (FwdHypPrim.linearInit hk hf hcoh hs2 hkk hn ⟨ns2, nx, nkk⟩ hF) rfl, ?_, nyS, nyL, nyP⟩
  exact DeltaHyp.linear hk hst hrank hug hf hpg hmu hG hs2 hkk hP hGq
    ⟨nx, nxS, nxL, nxP, nmu, nG, ns2, nkk, nGq, nP⟩ K hS hL hPr

theorem nodeHyp_biasZero {op : OpInfo} {i : Nat} {μ gr : Exp} {ctx : Ctx} {q : Nat → ChangeQ} {qy : ChangeQ}
    (hk : op.kind = "bias") (hc : BiasZeroClaims A r (q i) qy μ gr) :
    NodeHyp A r ⟨op, [i], some ⟨none, some μ, some gr⟩, ctx, none⟩ [q i] qy := by
  obtain ⟨qb, qmu, K, hb, hmu, nb, nmu, ⟨nx, nxS, nxL, nxP⟩, ⟨nyS, nyL, nyP⟩, hF, hS, hL, hP⟩ := hc
  refine ⟨FwdHyp.prim (FwdHypPrim.biasZero hk hb ⟨nx, nb⟩ K hF) rfl, ?_, nyS, nyL, nyP⟩
  refine DeltaHyp.bias hk hmu (fun c => ?_) nmu K (fun c N hN => ?_)
  · match c with
    | 0 => exact nxS
    | 1 => exact nxL
    | 2 => exact nxP
  · match c with
    | 0 => exact hS N hN
    | 1 => simpa [chq, muQ] using hL N hN
    | 2 => simpa [chq, muQ] using hP N hN

theorem nodeHyp_relu {op : OpInfo} {i : Nat} {p : Option ParamScales} {ctx : Ctx} {q : Nat → ChangeQ}
    {qy : ChangeQ} (hk : op.kind = "act") (hf : op.fn = "relu") (hc : ReluClaims A r (q i) qy) (hng : pretrainedShape p = false := by rfl) :
    NodeHyp A r ⟨op, [i], p, ctx, none⟩ [q i] qy := by
  obtain ⟨K, ⟨nx, nxS, nxL, nxP⟩, ⟨nyS, nyL, nyP⟩, hF, hS, hL, hP⟩ := hc
  refine ⟨FwdHyp.prim (FwdHypPrim.actRelu hk hf nx K hF) hng, ?_, nyS, nyL, nyP⟩
  refine DeltaHyp.act hk (fun c => ?_) K (fun c N hN => ?_)
  · match c with
    | 0 => exact nxS
    | 1 => exact nxL
    | 2 => exact nxP
  · match c with
    | 0 => exact hS N hN
    | 1 => exact hL N hN
    | 2 => exact hP N hN

/-! ### the 2-hidden-layer ReLU MLP -/

/-- The evaluator's run on the network, computed by the kernel: one sweep (no streams), converged. -/
theorem Mlp2.evaluate_eq :
    evaluateStreams true Mlp2.ops (inputVals 1) MAX_STREAM_ITERATIONS [] 0 = some (Mlp2.vals, [], true, 1) := by
  decide +kernel

theorem Mlp2.evaluates : EvaluatesTo 1 Mlp2.ops Mlp2.vals := evaluatesTo_of_run (S := []) (k := 1) (by decide +kernel)

/-- **The engine's derived scales are upper bounds for the derived 2-hidden-layer ReLU MLP** (Adam,
    `Rules/Examples.lean`; the same network the engine derives, by the differential test). Given only the claims
    on the real network's quantities at each op (a Gaussian init and steps with the parameterization's scales,
    the linear maps' forward identity and change bounds, the biases' and ReLUs' bounds) and the input's scale,
    every tensor's second moment at init and mean-square change per step in each channel is at most a
    width-independent constant times width^(2 e) for the exponent e the engine derives: the inputs and hidden
    activations Θ(1)-bounded with Θ(1) changes, the output width^(-1/2) at init with an O(1) change. -/
theorem mlp2_relu_adam_bounds (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ)
    (hx : ChangeR A r (q 0) (one, none, none, none))
    (hW_in : LinearInitClaims A r (q 0) (q 1) one one one one one one [one])
    (hb_in : BiasZeroClaims A r (q 1) (q 2) one one)
    (hh0 : ReluClaims A r (q 2) (q 3))
    (hW_h1 : LinearInitClaims A r (q 3) (q 4) (Mlp2.width (-1/2)) (Mlp2.width (-1)) (Mlp2.width (-1)) one
      (Mlp2.width 1) (Mlp2.width (1/2)) [Mlp2.width 1])
    (hb_h1 : BiasZeroClaims A r (q 4) (q 5) one one)
    (hh1 : ReluClaims A r (q 5) (q 6))
    (hW_out : LinearInitClaims A r (q 6) (q 7) (Mlp2.width (-1)) (Mlp2.width (-1)) (Mlp2.width (-1)) one
      (Mlp2.width 1) (Mlp2.width 1) [Mlp2.width 1])
    (hb_out : BiasZeroClaims A r (q 7) (q 8) one one) :
    ∀ i (hi : i < Mlp2.vals.length), ChangeR A r (q i) Mlp2.vals[i] := by
  refine mlp2_relu_adam_sound hr q Mlp2.vals [] 1 Mlp2.evaluate_eq hx fun j hj => ?_
  have hlen : Mlp2.ops.length = 8 := rfl
  rw [hlen] at hj
  match j, hj with
  | 0, _ =>
    exact nodeHyp_linearInit (op := (Mlp2.ops[0]'(by decide)).op) (ctx := (Mlp2.ops[0]'(by decide)).ctx) rfl rfl rfl rfl rfl
      (eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel))
      (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)) hW_in
  | 1, _ => exact nodeHyp_biasZero (op := (Mlp2.ops[1]'(by decide)).op) (ctx := (Mlp2.ops[1]'(by decide)).ctx) rfl hb_in
  | 2, _ => exact nodeHyp_relu (op := (Mlp2.ops[2]'(by decide)).op) (p := none) (ctx := (Mlp2.ops[2]'(by decide)).ctx) rfl rfl hh0
  | 3, _ =>
    exact nodeHyp_linearInit (op := (Mlp2.ops[3]'(by decide)).op) (ctx := (Mlp2.ops[3]'(by decide)).ctx) rfl rfl rfl rfl rfl
      (eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel))
      (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)) hW_h1
  | 4, _ => exact nodeHyp_biasZero (op := (Mlp2.ops[4]'(by decide)).op) (ctx := (Mlp2.ops[4]'(by decide)).ctx) rfl hb_h1
  | 5, _ => exact nodeHyp_relu (op := (Mlp2.ops[5]'(by decide)).op) (p := none) (ctx := (Mlp2.ops[5]'(by decide)).ctx) rfl rfl hh1
  | 6, _ =>
    exact nodeHyp_linearInit (op := (Mlp2.ops[6]'(by decide)).op) (ctx := (Mlp2.ops[6]'(by decide)).ctx) rfl rfl rfl rfl rfl
      (eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel))
      (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)) hW_out
  | 7, _ => exact nodeHyp_biasZero (op := (Mlp2.ops[7]'(by decide)).op) (ctx := (Mlp2.ops[7]'(by decide)).ctx) rfl hb_out
  | n + 8, h => exact absurd h (by omega)

end TensorEngine.Rules
