/- The engine's derived exponents are upper bounds for a network with a residual stream (`Deep.ops`: the behaviour
   dump's `deep` transformer with its Adam parameterization, one representative layer standing for L = N^depth
   layers; the differential test checks it is solve's network): embedding, the stream, attention with QK-norm, a GELU
   MLP, the two residual adds with the derived branch multiplier depth^-1, the final norm and the unembedding. The
   evaluator's output, including the stream's accumulated change at its fixed point (two sweeps), is computed by the
   kernel and every model side condition by computation; the stream ops are covered by `StreamHyp` (the stream's
   real change carried in the prop channel, at most the sum of its own channels), the norms' deltas by the lower
   bounds of their inputs, propagated from the embedding through the stream and the residual sums. -/
import TensorEngine.Proofs.RuleCheck.ConcreteAttn
import TensorEngine.Proofs.RuleCheck.Lower2

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 8000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-! ### per op kind: the claims on the real quantities -/

/-- The stream's start: the input as is (forward), its change is the stream's accumulated change, all of it in the
    prop channel, at most a constant times the start's own channels (`qv`, each at most the input's). -/
def StreamClaims (A : Finset String) (r : String → ℝ) (qx qy : ChangeQ) : Prop :=
  ∃ (qv : ChangeQ) (K : ℝ), (∀ N : ℝ, 1 ≤ N → qy.1 N = qx.1 N) ∧ (∀ c (N : ℝ), 1 ≤ N → chq qv c N ≤ chq qx c N) ∧
    (Nonneg qv.2.1 ∧ Nonneg qv.2.2.1 ∧ Nonneg qv.2.2.2 ∧ Nonneg qy.2.2.2) ∧
    (∀ N : ℝ, 1 ≤ N → qy.2.1 N = 0 ∧ qy.2.2.1 N = 0) ∧
    ∀ N : ℝ, 1 ≤ N → qy.2.2.2 N ≤ K * (qv.2.1 N + qv.2.2.1 N + qv.2.2.2 N)

/-- A pre-norm residual over L = N^d blocks with branch multiplier k: claims.RESIDUAL_FORWARD (forward: the stream's
    second moment plus the L uncorrelated branches'), the change of the L blocks per channel summed with the
    channel's depth coherence (`D c`, the scale of the depth sums `ods c`, claims.EQUICORRELATED_SUM), and the
    stream's real change in the prop channel, at most a constant times the sum of those channels. -/
def ResidualClaims (A : Finset String) (r : String → ℝ) (qx qb qz : ChangeQ) (k d : Exp) (ods : Fin 3 → List Exp) :
    Prop :=
  ∃ (qv : ChangeQ) (kk L : ℝ → ℝ) (D : Fin 3 → ℝ → ℝ) (Kv K : ℝ), Upper A r kk k ∧
    (∀ N : ℝ, 1 ≤ N → L N = N ^ val A r d) ∧ (∀ c, UpperSum A r (D c) (ods c)) ∧
    (Nonneg kk ∧ Nonneg qx.1 ∧ Nonneg qb.1 ∧ ∀ c, Nonneg (D c) ∧ Nonneg (chq qx c) ∧ Nonneg (chq qb c)) ∧
    (∀ N : ℝ, 1 ≤ N → qz.1 N = qx.1 N + L N * kk N * qb.1 N) ∧
    (∀ c (N : ℝ), 1 ≤ N → chq qv c N ≤ Kv * (chq qx c N + kk N * D c N * chq qb c N)) ∧
    (Nonneg qv.2.1 ∧ Nonneg qv.2.2.1 ∧ Nonneg qv.2.2.2 ∧ Nonneg qz.2.2.2) ∧
    (∀ N : ℝ, 1 ≤ N → qz.2.1 N = 0 ∧ qz.2.2.1 N = 0) ∧
    ∀ N : ℝ, 1 ≤ N → qz.2.2.2 N ≤ K * (qv.2.1 N + qv.2.2.1 N + qv.2.2.2 N)

/-- A norm's output scale σ from below: claims.rms_norm_output_lower with the gain bounded below. -/
def NormLower (A : Finset String) (r : String → ℝ) (qy : ChangeQ) (σ : Exp) : Prop :=
  ∃ (qg : ℝ → ℝ) (c : ℝ), Lower A r qg σ ∧ 0 < c ∧ ∀ N : ℝ, 1 ≤ N → c * qg N ≤ qy.1 N

/-! ### node hypotheses -/

theorem nodeHyp_stream {op : OpInfo} {i : Nat} {p : Option ParamScales} {ctx : Ctx} {s : String}
    {q : Nat → ChangeQ} {qy : ChangeQ} (hk : op.kind = "stream") (hc : StreamClaims A r (q i) qy) (hng : pretrainedShape p = false := by rfl) :
    NodeHyp A r ⟨op, [i], p, ctx, some s⟩ [q i] qy := by
  obtain ⟨qv, K, hF, hv, ⟨nS, nL, nP, nyP⟩, hzero, hprop⟩ := hc
  exact ⟨FwdHyp.prim (FwdHypPrim.stream hk hF) hng, qv, K, DeltaHyp.stream hk hv, nS, nL, nP, nyP, hzero, hprop⟩

theorem nodeHyp_residual {op : OpInfo} {i j : Nat} {ctx : Ctx} {s : String} {k d : Exp} {ods : Fin 3 → List Exp}
    {q : Nat → ChangeQ} {qz : ChangeQ} (hk : op.kind = "residual") (hn : op.normalized = false)
    (hu : op.outputName ∉ ctx.assumptions.depthTied) (hf : ctx.factor = some k) (hd : op.depth = some d)
    (hsg : ∀ c, sumGains d (chHow op ctx.assumptions c) (op.dilution.getD one) = pure (ods c))
    (hc : ResidualClaims A r (q i) (q j) qz k d ods) :
    NodeHyp A r ⟨op, [i, j], none, ctx, some s⟩ [q i, q j] qz := by
  obtain ⟨qv, kk, L, D, Kv, K, hkk, hL, hD, ⟨nkk, nx, nb, nch⟩, hF, hv, ⟨nS, nL, nP, nzP⟩, hzero, hprop⟩ := hc
  exact ⟨FwdHyp.prim (FwdHypPrim.residual hk hn hu hf hd hkk hL ⟨nx, nb, nkk⟩ hF) rfl, qv, K,
    DeltaHyp.residual hk hn hf hd hsg hkk hD ⟨nkk, nch⟩ Kv hv, nS, nL, nP, nzP, hzero, hprop⟩

/-- A bounded activation (tanh, SiLU, GELU): claims.ACT_BOUNDED_FORWARD and claims.ACT_LIPSCHITZ, in the shape of
    `ReluClaims`. -/
theorem nodeHyp_actBounded {op : OpInfo} {i : Nat} {p : Option ParamScales} {ctx : Ctx} {q : Nat → ChangeQ}
    {qy : ChangeQ} (hk : op.kind = "act") (hf : op.fn = "tanh" ∨ op.fn = "silu" ∨ op.fn = "gelu")
    (hc : ReluClaims A r (q i) qy) (hng : pretrainedShape p = false := by rfl) : NodeHyp A r ⟨op, [i], p, ctx, none⟩ [q i] qy := by
  obtain ⟨K, ⟨nx, nxS, nxL, nxP⟩, ⟨nyS, nyL, nyP⟩, hF, hS, hL, hP⟩ := hc
  refine ⟨FwdHyp.prim (FwdHypPrim.actBounded hk hf nx K hF) hng, ?_, nyS, nyL, nyP⟩
  refine DeltaHyp.act hk (fun c => ?_) K (fun c N hN => ?_)
  · match c with
    | 0 => exact nxS
    | 1 => exact nxL
    | 2 => exact nxP
  · match c with
    | 0 => exact hS N hN
    | 1 => exact hL N hN
    | 2 => exact hP N hN

theorem lowerOK_of_kind {op : OpInfo} {p : Option ParamScales} {xs : List Exp} (h1 : (op.kind == "add") = false)
    (h2 : (op.kind == "bias") = false) (h3 : pretrainedShape p = false) : lowerOK op p xs = true := by
  simp [lowerOK, lowerOKPrim, h1, h2, h3]

/-! ### the deep transformer -/

/-- What the evaluator computes for `Deep.ops` (tensors tokens, embed, stream, ln_attn, W_q, W_k, W_v, q_norm,
    k_norm, scores, probs, attn, merge, W_o, res_attn, ln_mlp, W_up, act, W_down, res_mlp, ln_f, unembed): every
    activation Θ(1) with Θ(1) changes, the stream's accumulated change Θ(1), the logits width^-1/2 at init. -/
def Deep.vals : List ChangeVal :=
  [(one, none, none, none), (one, some one, none, none), (one, none, none, some one),
   (one, some one, none, some one), (one, some one, some one, some one), (one, some one, some one, some one),
   (one, some one, some one, some one), (one, some one, some one, some one), (one, some one, some one, some one),
   (one, some one, some one, some one), (one, some one, some one, some one), (one, some one, some one, some one),
   (one, some one, some one, some one), (one, some one, some one, some one), (one, none, none, some one),
   (one, some one, none, some one), (one, some one, some one, some one), (one, some one, some one, some one),
   (one, some one, some one, some one), (one, none, none, some one), (one, some one, none, some one),
   (Deep.width (-1/2), some one, some one, some one)]

/-- The evaluator's run, computed by the kernel: the stream's change found in the first sweep and confirmed in the
    second (the fixed point). -/
theorem Deep.evaluate_eq :
    evaluateStreams true Deep.ops (inputVals 1) MAX_STREAM_ITERATIONS [] 0
      = some (Deep.vals, [("stream", some one)], true, 2) := by
  decide +kernel

/-- The depth sums per channel: shared and local diluted (one coherent block per position, depth), prop
    independent (depth/2). -/
def Deep.ods : Fin 3 → List Exp
  | 0 => [Deep.depth 1]
  | 1 => [Deep.depth 1]
  | 2 => [Deep.depth (1/2)]

/-- The norms' inputs (stream 2, W_q 4, W_k 5, res_attn 14, res_mlp 19) closed under first inputs. -/
def Deep.lowerSet (i : Nat) : Bool := [0, 1, 2, 3, 4, 5, 14, 19].contains i

theorem Deep.hsg13 : ∀ c, sumGains (Deep.depth 1) (chHow (Deep.ops[13]'(by decide)).op (Deep.ops[13]'(by decide)).ctx.assumptions c)
    ((Deep.ops[13]'(by decide)).op.dilution.getD one) = pure (Deep.ods c) := by
  intro c
  match c with
  | 0 => exact eq_pure_of_run (pureLike_sumGains _ _ _) (by decide +kernel)
  | 1 => exact eq_pure_of_run (pureLike_sumGains _ _ _) (by decide +kernel)
  | 2 => exact eq_pure_of_run (pureLike_sumGains _ _ _) (by decide +kernel)

theorem Deep.hsg18 : ∀ c, sumGains (Deep.depth 1) (chHow (Deep.ops[18]'(by decide)).op (Deep.ops[18]'(by decide)).ctx.assumptions c)
    ((Deep.ops[18]'(by decide)).op.dilution.getD one) = pure (Deep.ods c) := by
  intro c
  match c with
  | 0 => exact eq_pure_of_run (pureLike_sumGains _ _ _) (by decide +kernel)
  | 1 => exact eq_pure_of_run (pureLike_sumGains _ _ _) (by decide +kernel)
  | 2 => exact eq_pure_of_run (pureLike_sumGains _ _ _) (by decide +kernel)

theorem Deep.kinds : ∀ k (hk : k < Deep.ops.length),
    ((Deep.ops[k]).op.kind == "add") = false ∧ ((Deep.ops[k]).op.kind == "bias") = false ∧
      pretrainedShape (Deep.ops[k]).p = false := by
  decide +kernel

/-- **The engine's derived scales are upper bounds for the derived deep pre-norm transformer** (Adam,
    `Rules/Examples.lean`, solve's network by the differential test), residual stream included: at every tensor, the
    second moment at init and the mean-square change per step in each channel are at most a constant times N^(2 e)
    along any ray of (width, depth) for the exponents e the engine derives (`Deep.vals`: everything Θ(1), the logits
    width^-1/2 at init; the stream's accumulated change over the L blocks Θ(1) at the fixed point). Given only the
    claims on the real quantities at each op (the residuals' branch multiplier depth^-1 and their depth sums, the
    stream's change carried in its prop channel), the input's scale, and the lower claims along the norms' inputs
    (the embedding's and the q/k projections' init identity, the attention norm's output, and the stream and the
    residual sums, whose lower bounds follow from their forward identities). -/
theorem deep_adam_bounds (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ)
    (hx : ChangeR A r (q 0) (one, none, none, none)) (hxl : Lower A r (q 0).1 one)
    (hembed : LinearInitClaims A r (q 0) (q 1) one one one one one one [one])
    (hembed_low : LinearInitLower A r (q 0) (q 1) one one one)
    (hstream : StreamClaims A r (q 1) (q 2))
    (hln_attn : NormClaims A r (q 2) (q 3) one one) (hln_attn_low : NormLower A r (q 3) one)
    (hW_q : LinearInitClaims A r (q 3) (q 4) (Deep.width (-1/2)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width (1/2)) [Deep.width 1])
    (hW_q_low : LinearInitLower A r (q 3) (q 4) (Deep.width (-1/2)) one (Deep.width 1))
    (hW_k : LinearInitClaims A r (q 3) (q 5) (Deep.width (-1/2)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width (1/2)) [Deep.width 1])
    (hW_k_low : LinearInitLower A r (q 3) (q 5) (Deep.width (-1/2)) one (Deep.width 1))
    (hW_v : LinearInitClaims A r (q 3) (q 6) (Deep.width (-1/2)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width (1/2)) [Deep.width 1])
    (hq_norm : NormClaims A r (q 4) (q 7) one one) (hk_norm : NormClaims A r (q 5) (q 8) one one)
    (hscores : ContractClaims A r (q 7) (q 8) (q 9) one one one)
    (hprobs : SoftmaxClaims A r (q 9) (q 10) one)
    (hattn : AttendClaims A r (q 10) (q 6) (q 11) one one one)
    (hmerge : ReshapeClaims A r (q 11) (q 12))
    (hW_o : LinearInitClaims A r (q 12) (q 13) (Deep.width (-1/2)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width (1/2)) [Deep.width 1])
    (hres_attn : ResidualClaims A r (q 2) (q 13) (q 14) (Deep.depth (-1)) (Deep.depth 1) Deep.ods)
    (hln_mlp : NormClaims A r (q 14) (q 15) one one)
    (hW_up : LinearInitClaims A r (q 15) (q 16) (Deep.width (-1/2)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width (1/2)) [Deep.width 1])
    (hact : ReluClaims A r (q 16) (q 17))
    (hW_down : LinearInitClaims A r (q 17) (q 18) (Deep.width (-1/2)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width (1/2)) [Deep.width 1])
    (hres_mlp : ResidualClaims A r (q 14) (q 18) (q 19) (Deep.depth (-1)) (Deep.depth 1) Deep.ods)
    (hln_f : NormClaims A r (q 19) (q 20) one one)
    (hunembed : LinearInitClaims A r (q 20) (q 21) (Deep.width (-1)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width 1) [Deep.width 1]) :
    ∀ i (hi : i < Deep.vals.length), ChangeR A r (q i) Deep.vals[i] := by
  have hlen : Deep.ops.length = 21 := rfl
  -- the residuals' forward identities give their lower bounds (the stream part survives)
  have resLow : ∀ {qx qb qz : ChangeQ} {k d : Exp} {ods : Fin 3 → List Exp}, ResidualClaims A r qx qb qz k d ods →
      ∀ N : ℝ, 1 ≤ N → 1 * qx.1 N ≤ qz.1 N := by
    intro qx qb qz k d ods hc N hN
    obtain ⟨qv, kk, L, D, Kv, K, hkk, hL, hD, ⟨nkk, nx, nb, nch⟩, hF, -⟩ := hc
    rw [hF N hN, one_mul, hL N hN]
    have := mul_nonneg (mul_nonneg (Real.rpow_nonneg (by linarith : (0 : ℝ) ≤ N) (val A r d)) (nkk N hN)) (nb N hN)
    linarith
  refine (evaluate_sound_lower hr Deep.lowerSet q Deep.ops 1 Deep.vals [("stream", some one)] 2 Deep.evaluate_eq
    (fun i hi => by
      have hi0 : i = 0 := by omega
      subst hi0
      exact ⟨hx, fun _ => hxl⟩)
    (fun j hj hP => ?_) (fun j hj vs hP hvs => ?_) (fun j hj hL => ?_)).1
  · -- the lower claims on the ops producing the norms' inputs
    rw [hlen] at hj
    match j, hj with
    | 0, _ =>
      obtain ⟨s2, kk, n, hs2, hkk, hn, hid⟩ := hembed_low
      exact ⟨LowHyp.linearInit (op := (Deep.ops[0]'(by decide)).op) (ctx := (Deep.ops[0]'(by decide)).ctx)
        rfl rfl rfl hs2 hkk hn hid, fun i hi => by
          rw [show (Deep.ops[0]'(by decide)).inputs = [0] from rfl] at hi; cases hi; rfl⟩
    | 1, _ =>
      obtain ⟨qv, K, hF, -⟩ := hstream
      exact ⟨LowHyp.stream (op := (Deep.ops[1]'(by decide)).op) (ctx := (Deep.ops[1]'(by decide)).ctx)
        (p := none) rfl hF, fun i hi => by
          rw [show (Deep.ops[1]'(by decide)).inputs = [1] from rfl] at hi; cases hi; rfl⟩
    | 2, _ =>
      obtain ⟨qg, c, hg, hc, hid⟩ := hln_attn_low
      exact ⟨LowHyp.normRms (op := (Deep.ops[2]'(by decide)).op) (ctx := (Deep.ops[2]'(by decide)).ctx)
        (μ := some one) (g := some one) rfl (by decide) hg c hc hid, fun i hi => by
          rw [show (Deep.ops[2]'(by decide)).inputs = [2] from rfl] at hi; cases hi; rfl⟩
    | 3, _ =>
      obtain ⟨s2, kk, n, hs2, hkk, hn, hid⟩ := hW_q_low
      exact ⟨LowHyp.linearInit (op := (Deep.ops[3]'(by decide)).op) (ctx := (Deep.ops[3]'(by decide)).ctx)
        rfl rfl rfl hs2 hkk hn hid, fun i hi => by
          rw [show (Deep.ops[3]'(by decide)).inputs = [3] from rfl] at hi; cases hi; rfl⟩
    | 4, _ =>
      obtain ⟨s2, kk, n, hs2, hkk, hn, hid⟩ := hW_k_low
      exact ⟨LowHyp.linearInit (op := (Deep.ops[4]'(by decide)).op) (ctx := (Deep.ops[4]'(by decide)).ctx)
        rfl rfl rfl hs2 hkk hn hid, fun i hi => by
          rw [show (Deep.ops[4]'(by decide)).inputs = [3] from rfl] at hi; cases hi; rfl⟩
    | 13, _ =>
      exact ⟨LowHyp.residual (op := (Deep.ops[13]'(by decide)).op) (ctx := (Deep.ops[13]'(by decide)).ctx)
        (p := none) rfl rfl (by decide) rfl rfl 1 one_pos (resLow hres_attn), fun i hi => by
          rw [show (Deep.ops[13]'(by decide)).inputs = [2, 13] from rfl] at hi; cases hi; rfl⟩
    | 18, _ =>
      exact ⟨LowHyp.residual (op := (Deep.ops[18]'(by decide)).op) (ctx := (Deep.ops[18]'(by decide)).ctx)
        (p := none) rfl rfl (by decide) rfl rfl 1 one_pos (resLow hres_mlp), fun i hi => by
          rw [show (Deep.ops[18]'(by decide)).inputs = [14, 18] from rfl] at hi; cases hi; rfl⟩
    | 5, _ => simp [Deep.lowerSet] at hP
    | 6, _ => simp [Deep.lowerSet] at hP
    | 7, _ => simp [Deep.lowerSet] at hP
    | 8, _ => simp [Deep.lowerSet] at hP
    | 9, _ => simp [Deep.lowerSet] at hP
    | 10, _ => simp [Deep.lowerSet] at hP
    | 11, _ => simp [Deep.lowerSet] at hP
    | 12, _ => simp [Deep.lowerSet] at hP
    | 14, _ => simp [Deep.lowerSet] at hP
    | 15, _ => simp [Deep.lowerSet] at hP
    | 16, _ => simp [Deep.lowerSet] at hP
    | 17, _ => simp [Deep.lowerSet] at hP
    | 19, _ => simp [Deep.lowerSet] at hP
    | 20, _ => simp [Deep.lowerSet] at hP
    | n + 21, h => exact absurd h (by omega)
  · -- no op of the deep transformer is an add or a bias: the dominance checks are vacuous
    exact lowerOK_of_kind (Deep.kinds j hj).1 (Deep.kinds j hj).2.1 (Deep.kinds j hj).2.2
  · -- the upper claims, op by op, with the model's side conditions computed
    rw [hlen] at hj
    match j, hj with
    | 0, _ =>
      exact nodeHyp_linearInit (op := (Deep.ops[0]'(by decide)).op) (ctx := (Deep.ops[0]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel))
        (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)) hembed
    | 1, _ =>
      exact nodeHyp_stream (op := (Deep.ops[1]'(by decide)).op) (ctx := (Deep.ops[1]'(by decide)).ctx)
        (p := none) rfl hstream
    | 2, _ =>
      exact nodeHyp_norm (op := (Deep.ops[2]'(by decide)).op) (ctx := (Deep.ops[2]'(by decide)).ctx)
        (gr := one) rfl (by decide) rfl (hL 2 (by decide) rfl) hln_attn
    | 3, _ =>
      exact nodeHyp_linearInit (op := (Deep.ops[3]'(by decide)).op) (ctx := (Deep.ops[3]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel))
        (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)) hW_q
    | 4, _ =>
      exact nodeHyp_linearInit (op := (Deep.ops[4]'(by decide)).op) (ctx := (Deep.ops[4]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel))
        (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)) hW_k
    | 5, _ =>
      exact nodeHyp_linearInit (op := (Deep.ops[5]'(by decide)).op) (ctx := (Deep.ops[5]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel))
        (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)) hW_v
    | 6, _ =>
      exact nodeHyp_norm (op := (Deep.ops[6]'(by decide)).op) (ctx := (Deep.ops[6]'(by decide)).ctx)
        (gr := one) rfl (by decide) rfl (hL 4 (by decide) rfl) hq_norm
    | 7, _ =>
      exact nodeHyp_norm (op := (Deep.ops[7]'(by decide)).op) (ctx := (Deep.ops[7]'(by decide)).ctx)
        (gr := one) rfl (by decide) rfl (hL 5 (by decide) rfl) hk_norm
    | 8, _ =>
      exact nodeHyp_contract (op := (Deep.ops[8]'(by decide)).op) (ctx := (Deep.ops[8]'(by decide)).ctx)
        (p := none) rfl rfl rfl rfl rfl (eq_pure_of_run (pureLike_alignedGain _ _) (by decide +kernel)) hscores
    | 9, _ =>
      exact nodeHyp_softmax (op := (Deep.ops[9]'(by decide)).op) (ctx := (Deep.ops[9]'(by decide)).ctx)
        (p := none) rfl rfl hprobs
    | 10, _ =>
      exact nodeHyp_attend (op := (Deep.ops[10]'(by decide)).op) (ctx := (Deep.ops[10]'(by decide)).ctx)
        (p := none) rfl rfl (eq_pure_of_run (pureLike_effectiveCount _ _ _) (by decide +kernel))
        (eq_pure_of_run (pureLike_alignedGain _ _) (by decide +kernel)) hattn
    | 11, _ =>
      exact nodeHyp_reshape (op := (Deep.ops[11]'(by decide)).op) (ctx := (Deep.ops[11]'(by decide)).ctx)
        (p := none) rfl hmerge
    | 12, _ =>
      exact nodeHyp_linearInit (op := (Deep.ops[12]'(by decide)).op) (ctx := (Deep.ops[12]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel))
        (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)) hW_o
    | 13, _ =>
      exact nodeHyp_residual (op := (Deep.ops[13]'(by decide)).op) (ctx := (Deep.ops[13]'(by decide)).ctx)
        rfl rfl (by decide) rfl rfl Deep.hsg13 hres_attn
    | 14, _ =>
      exact nodeHyp_norm (op := (Deep.ops[14]'(by decide)).op) (ctx := (Deep.ops[14]'(by decide)).ctx)
        (gr := one) rfl (by decide) rfl (hL 14 (by decide) rfl) hln_mlp
    | 15, _ =>
      exact nodeHyp_linearInit (op := (Deep.ops[15]'(by decide)).op) (ctx := (Deep.ops[15]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel))
        (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)) hW_up
    | 16, _ =>
      exact nodeHyp_actBounded (op := (Deep.ops[16]'(by decide)).op) (ctx := (Deep.ops[16]'(by decide)).ctx)
        (p := none) rfl (Or.inr (Or.inr rfl)) hact
    | 17, _ =>
      exact nodeHyp_linearInit (op := (Deep.ops[17]'(by decide)).op) (ctx := (Deep.ops[17]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel))
        (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)) hW_down
    | 18, _ =>
      exact nodeHyp_residual (op := (Deep.ops[18]'(by decide)).op) (ctx := (Deep.ops[18]'(by decide)).ctx)
        rfl rfl (by decide) rfl rfl Deep.hsg18 hres_mlp
    | 19, _ =>
      exact nodeHyp_norm (op := (Deep.ops[19]'(by decide)).op) (ctx := (Deep.ops[19]'(by decide)).ctx)
        (gr := one) rfl (by decide) rfl (hL 19 (by decide) rfl) hln_f
    | 20, _ =>
      exact nodeHyp_linearInit (op := (Deep.ops[20]'(by decide)).op) (ctx := (Deep.ops[20]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel))
        (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)) hunembed
    | n + 21, h => exact absurd h (by omega)

end TensorEngine.Rules
