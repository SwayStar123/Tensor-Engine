/- The engine's derived exponents are upper bounds, for concrete networks: the evaluator's output is computed by the
   kernel (`decide +kernel`: the exponent arithmetic is structurally recursive, `Rules/Exp.lean`), every per-op model
   side condition (update structure, update gains, propagation gain, fan-in, coherence) is discharged by computation,
   and what remains as hypotheses are the claims about the real network's quantities, op by op, packaged per op kind
   (`LinearInitClaims`, `BiasZeroClaims`, `ReluClaims`: there exist real quantities for the op's parameters with the
   parameterization's scales, satisfying the op's claims). -/
import TensorEngine.Proofs.RuleCheck.Sweep

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}


/-! ### deciding the evaluator's output by kernel computation -/

instance decEqOptExp : DecidableEq (Option Exp) := inferInstance
instance decEqChangeVal : DecidableEq ChangeVal :=
  @instDecidableEqProd _ _ inferInstance
    (@instDecidableEqProd _ _ decEqOptExp (@instDecidableEqProd _ _ decEqOptExp decEqOptExp))
instance decEqStreams : DecidableEq Streams := @instDecidableEqList _ (@instDecidableEqProd _ _ inferInstance decEqOptExp)
instance decEqEvaluation : DecidableEq (Option (List ChangeVal × Streams × Bool × Nat)) :=
  @Option.instDecidableEq _ (@instDecidableEqProd _ _ (@instDecidableEqList _ decEqChangeVal)
    (@instDecidableEqProd _ _ decEqStreams inferInstance))

/-- The computation reads no state and records no effect: a lifted `Except` value. Such a rule's side condition
    `m = pure a` follows from one run (`eq_pure_of_run`), which the kernel evaluates. -/
def PureLike {α : Type} (m : RuleM α) : Prop := ∃ e : Except String α, m = StateT.lift e

theorem pureLike_pure {α : Type} (a : α) : PureLike (pure a : RuleM α) := ⟨.ok a, rfl⟩
theorem pureLike_throw {α : Type} (e : String) : PureLike (throw e : RuleM α) := ⟨.error e, rfl⟩
theorem pureLike_lift {α : Type} (e : Except String α) : PureLike (StateT.lift e : RuleM α) := ⟨e, rfl⟩
theorem pureLike_bind {α β : Type} {m : RuleM α} {f : α → RuleM β} (hm : PureLike m) (hf : ∀ a, PureLike (f a)) :
    PureLike (m >>= f) := by
  obtain ⟨e, rfl⟩ := hm
  choose g hg using hf
  refine ⟨e >>= g, ?_⟩
  funext s
  cases e with
  | error x => rfl
  | ok v => show (f v).run s = _; rw [hg v]; rfl
theorem pureLike_ite {α : Type} (c : Prop) [Decidable c] {m1 m2 : RuleM α} (h1 : PureLike m1) (h2 : PureLike m2) :
    PureLike (if c then m1 else m2) := by
  by_cases hc : c
  · rw [if_pos hc]; exact h1
  · rw [if_neg hc]; exact h2
theorem pureLike_need {α : Type} (o : Option α) (w : String) : PureLike (need o w) := by
  cases o
  · exact pureLike_throw _
  · exact pureLike_pure _

macro "pl_tac" : tactic => `(tactic| repeat' (first
  | exact pureLike_pure _ | exact pureLike_throw _ | exact pureLike_need _ _ | exact pureLike_lift _
  | refine pureLike_bind ?_ (fun _ => ?_) | refine pureLike_ite _ ?_ ?_ | split | dsimp only))

theorem pureLike_propagationGain (fi fo : Exp) (s : Option Exp) : PureLike (propagationGain fi fo s) := by
  unfold propagationGain maxOf Claim.exponent
  cases s <;> pl_tac

theorem pureLike_value (c : Claim) (n : String) : PureLike (c.value n) := by
  unfold Claim.value
  pl_tac

theorem pureLike_effectiveCount (size : Exp) (how : String) (d : Exp) : PureLike (effectiveCount size how d) := by
  unfold effectiveCount
  have := pureLike_value
  pl_tac
  all_goals exact this _ _

theorem pureLike_sumGains (size : Exp) (how : String) (d : Exp) : PureLike (sumGains size how d) := by
  unfold sumGains Claim.exponent
  have := pureLike_effectiveCount
  pl_tac
  all_goals exact this _ _ _

theorem pureLike_updateGains (fi fo : Exp) (how : String) (pos : Exp) (rk : Option Exp) :
    PureLike (updateGains fi fo how pos rk) := by
  unfold updateGains Claim.present Claim.exponent
  have := pureLike_sumGains
  pl_tac
  all_goals exact this _ _ _

theorem eq_pure_of_run {α : Type} {m : RuleM α} (hp : PureLike m) {a : α} (h : m.run {} = .ok (a, {})) :
    m = pure a := by
  obtain ⟨e, rfl⟩ := hp
  cases e with
  | error x => cases h
  | ok v =>
    have : v = a := by
      have := congrArg (fun r : Except String (α × Effects) => match r with | .ok p => some p.1 | _ => none) h
      simpa using this
    subst this; rfl

deriving instance DecidableEq for Effects


/-! ### per op kind: the claims on the real quantities -/

/-- A linear op y = k W x with a Gaussian init (variance s2 ~ σ), step μ (sign-like or other: its gains `gs`, the
    real update gain Gq), grown part gr, propagation gain pg (P) of the init part on a change, fan-in fi (n):
    claims.LINEAR_INIT_FORWARD for the forward second moment; the step's and grown part's action (shared channel),
    the init part on a change (local, prop channels; a shared change rotates into local) for the change. -/
def LinearInitClaims (A : Finset String) (r : String → ℝ) (qx qy : ChangeQ) (σ μ gr k fi pg : Exp)
    (gs : List Exp) : Prop :=
  ∃ (s2 kk n qmu qG P Gq : ℝ → ℝ) (K : ℝ),
    Upper A r s2 σ ∧ Upper A r kk k ∧ (∀ N : ℝ, 1 ≤ N → n N = N ^ val A r fi) ∧ Upper A r qmu μ ∧
    Upper A r qG gr ∧ Upper A r P pg ∧ UpperSum A r Gq gs ∧
    (Nonneg s2 ∧ Nonneg kk ∧ Nonneg qmu ∧ Nonneg qG ∧ Nonneg P ∧ Nonneg Gq) ∧
    (Nonneg qx.1 ∧ Nonneg qx.2.1 ∧ Nonneg qx.2.2.1 ∧ Nonneg qx.2.2.2) ∧
    (Nonneg qy.2.1 ∧ Nonneg qy.2.2.1 ∧ Nonneg qy.2.2.2) ∧
    (∀ N : ℝ, 1 ≤ N → qy.1 N = kk N * s2 N * (n N * qx.1 N)) ∧
    (∀ N : ℝ, 1 ≤ N → qy.2.1 N ≤ K * (Gq N * (kk N * qmu N * qx.1 N) + Gq N * (kk N * qG N * qx.2.1 N))) ∧
    (∀ N : ℝ, 1 ≤ N → qy.2.2.1 N ≤ K * (kk N * s2 N * P N * qx.2.2.1 N + Gq N * (kk N * qG N * qx.2.2.1 N)
      + kk N * s2 N * P N * qx.2.1 N)) ∧
    (∀ N : ℝ, 1 ≤ N → qy.2.2.2 N ≤ K * (kk N * s2 N * P N * qx.2.2.2 N + Gq N * (kk N * qG N * qx.2.2.2 N)))

/-- A zero-initialised bias b (grown part gr, step μ): y = x + b, claims.ADD_BOUND for the second moment and the
    change (the step only in the shared channel). -/
def BiasZeroClaims (A : Finset String) (r : String → ℝ) (qx qy : ChangeQ) (μ gr : Exp) : Prop :=
  ∃ (qb qmu : ℝ → ℝ) (K : ℝ), Upper A r qb gr ∧ Upper A r qmu μ ∧ Nonneg qb ∧ Nonneg qmu ∧
    (Nonneg qx.1 ∧ Nonneg qx.2.1 ∧ Nonneg qx.2.2.1 ∧ Nonneg qx.2.2.2) ∧
    (Nonneg qy.2.1 ∧ Nonneg qy.2.2.1 ∧ Nonneg qy.2.2.2) ∧
    (∀ N : ℝ, 1 ≤ N → qy.1 N ≤ K * (qx.1 N + qb N)) ∧
    (∀ N : ℝ, 1 ≤ N → qy.2.1 N ≤ K * (qx.2.1 N + qmu N)) ∧
    (∀ N : ℝ, 1 ≤ N → qy.2.2.1 N ≤ K * qx.2.2.1 N) ∧ (∀ N : ℝ, 1 ≤ N → qy.2.2.2 N ≤ K * qx.2.2.2 N)

/-- ReLU: claims.ACT_RELU_FORWARD (second moment) and claims.ACT_LIPSCHITZ (the change, every channel). -/
def ReluClaims (A : Finset String) (r : String → ℝ) (qx qy : ChangeQ) : Prop :=
  ∃ K : ℝ, (Nonneg qx.1 ∧ Nonneg qx.2.1 ∧ Nonneg qx.2.2.1 ∧ Nonneg qx.2.2.2) ∧
    (Nonneg qy.2.1 ∧ Nonneg qy.2.2.1 ∧ Nonneg qy.2.2.2) ∧
    (∀ N : ℝ, 1 ≤ N → qy.1 N ≤ K * qx.1 N) ∧ (∀ N : ℝ, 1 ≤ N → qy.2.1 N ≤ K * qx.2.1 N) ∧
    (∀ N : ℝ, 1 ≤ N → qy.2.2.1 N ≤ K * qx.2.2.1 N) ∧ (∀ N : ℝ, 1 ≤ N → qy.2.2.2 N ≤ K * qx.2.2.2 N)

/-! ### from the claims to the node hypotheses, given the model's side conditions -/

theorem nodeHyp_linearInit {op : OpInfo} {i : Nat} {σ μ gr k pg : Exp} {ctx : Ctx} {st : String}
    {rk : Option Exp} {gs : List Exp} {q : Nat → ChangeQ} {qy : ChangeQ}
    (hk : op.kind = "linear") (hf : ctx.factor = some k) (hcoh : initCoherent op ctx.assumptions = false)
    (hst : structureOf op ctx.assumptions = pure st) (hrank : rankOf op ctx.assumptions = pure rk)
    (hug : updateGains (fans op).1 (fans op).2 st op.actionPositions rk = pure gs)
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

/-- What the evaluator computes for `Mlp2.ops` (tensors x, W_in, b_in, h0, W_h1, b_h1, h1, W_out, b_out): forward
    exponent and change exponent per channel (shared, local, prop). -/
def Mlp2.vals : List ChangeVal :=
  [(one, none, none, none),
   (one, some one, none, none), (one, some one, none, none), (one, some one, none, none),
   (one, some one, some one, none), (one, some one, some one, none), (one, some one, some one, none),
   (Mlp2.width (-1/2), some one, some one, none), (one, some one, some one, none)]

/-- The evaluator's run on the network, computed by the kernel: one sweep (no streams), converged. -/
theorem Mlp2.evaluate_eq :
    evaluateStreams true Mlp2.ops (inputVals 1) MAX_STREAM_ITERATIONS [] 0 = some (Mlp2.vals, [], true, 1) := by
  decide +kernel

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
