/- The engine's derived exponents are upper bounds for a network with nGPT's normalised residual stream (`Ngpt.ops`,
   `Rules/ExamplesMore.lean`: the behaviour dump's `deep_normalized_logit` with the parameterization solve derives for
   nGPT's optimizer, `Sphere(ADAM, per="row", step="raw")`; the differential test checks it is solve's network): the
   embedding normalised onto the stream, attention with QK-norm and a GELU MLP reading the stream directly, each
   branch normalised and mixed into the stream by a learned step (`residual(normalized=...)`, init and step depth^-1),
   the unembedding and a learned logit scale. The evaluator's output, including the stream's accumulated change at
   the fixed point its loop reaches on this graph (two sweeps), is computed by the kernel, and every model side
   condition by computation.

   Limitation (the stream): as in ConcreteDeep.lean, a stream op's hypothesis (`StreamClaims` at the head, the
   stream part of `ResidualNormalizedClaims`, i.e. `StreamHyp`) bounds the stream's real accumulated change by a
   constant times that op's own channels. At the head this says the whole stream's change is at most the embedding
   path's: the head's stream bound is assumed, not derived from the residuals' per-op claims. Deriving it would need an
   induction over the L blocks: the per-op relations are circular (each block's change contains the stream's own,
   and the stream's change sums the blocks'), and upper bounds of the form q ≤ K (a + b q) do not bound q. -/
import TensorEngine.Proofs.RuleCheck.ConcreteDeep
import TensorEngine.Proofs.RuleCheck.PerOp4
import TensorEngine.Rules.ExamplesMore

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 8000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

theorem pureLike_normOutput (op : OpInfo) (p : Option ParamScales) : PureLike (normOutput op p) := by
  unfold normOutput l2Shift Claim.exponent
  pl_tac

/-! ### per op kind: the claims on the real quantities -/

/-- An RMS norm without a gain (nGPT normalises the embedding and each branch): claims.RMS_NORM_OUTPUT (forward:
    unit RMS); its change per channel at most the input's relative change (`qrel c`: the claim's two readings,
    relative `hrel1` and saturated `hrel2`). -/
def NormNoGainClaims (qx qy : ChangeQ) : Prop :=
  ∃ (qrel : Fin 4 → ℝ → ℝ) (K K1 K2 : ℝ), (∀ c, Nonneg (qrel c) ∧ Nonneg (chq qx c)) ∧
    (Nonneg qy.2.1 ∧ Nonneg qy.2.2.1 ∧ Nonneg qy.2.2.2.1 ∧ Nonneg qy.2.2.2.2) ∧
    (∀ N : ℝ, 1 ≤ N → qy.1 N ≤ K) ∧
    (∀ c (N : ℝ), 1 ≤ N → qrel c N * qx.1 N ≤ K1 * chq qx c N) ∧
    (∀ c (N : ℝ), 1 ≤ N → qrel c N ≤ K2) ∧
    ∀ c (N : ℝ), 1 ≤ N → chq qy c N ≤ qrel c N

/-- nGPT's normalised residual over L = N^d blocks, stream x, normalised branch b, learned step α (scale σs, step μ),
    multiplier k: forward at unit RMS (claims.NORMALIZED_RESIDUAL_FORWARD); the op's own change per channel (`qv`)
    the stream's change, the L blocks' branch changes through the step and the steps' own changes, summed with the
    channel's depth coherence (`D c`, the scale of the depth sums `ods c`, claims.EQUICORRELATED_SUM); and the
    stream's real change in the propagated channels (as `StreamClaims`). -/
def ResidualNormalizedClaims (A : Finset String) (r : String → ℝ) (qx qb qz : ChangeQ) (k σs μ : Exp)
    (ods : Fin 4 → List Exp) : Prop :=
  ∃ (qv : ChangeQ) (kk qa qmu : ℝ → ℝ) (D : Fin 4 → ℝ → ℝ) (Kf Kv K : ℝ), Upper A r kk k ∧ Upper A r qa σs ∧
    Upper A r qmu μ ∧ (∀ c, UpperSum A r (D c) (ods c)) ∧
    (Nonneg kk ∧ Nonneg qa ∧ Nonneg qmu ∧ Nonneg qx.1 ∧ Nonneg qb.1 ∧
      ∀ c, Nonneg (D c) ∧ Nonneg (chq qx c) ∧ Nonneg (chq qb c)) ∧
    (∀ N : ℝ, 1 ≤ N → qz.1 N ≤ Kf) ∧
    (∀ c (N : ℝ), 1 ≤ N → chq qv c N ≤ Kv * (chq qx c N + kk N * qa N * D c N * chq qb c N +
      kk N * muQ qmu c N * D c N * (qx.1 N + qb.1 N))) ∧
    ((∀ c, Nonneg (chq qv c)) ∧ Nonneg qz.2.2.2.1 ∧ Nonneg qz.2.2.2.2) ∧
    (∀ N : ℝ, 1 ≤ N → qz.2.1 N = 0 ∧ qz.2.2.1 N = 0) ∧
    (∀ N : ℝ, 1 ≤ N → qz.2.2.2.1 N ≤ K * qv.2.2.2.1 N) ∧
    ∀ N : ℝ, 1 ≤ N → qz.2.2.2.2 N ≤ K * (qv.2.2.2.2 N + qv.2.1 N + qv.2.2.1 N)

/-- A learned gain w (scale σ, step μ, grown part gr): claims.GAIN_FORWARD and claims.GAIN_DELTA, the init and grown
    parts' actions routed as `actingRoutes` (`actedQ`). -/
def GainClaims (A : Finset String) (r : String → ℝ) (qx qy : ChangeQ) (σ μ gr : Exp) : Prop :=
  ∃ (qw qmu qG : ℝ → ℝ) (K : ℝ), Upper A r qw σ ∧ Upper A r qmu μ ∧ Upper A r qG gr ∧
    (Nonneg qw ∧ Nonneg qmu ∧ Nonneg qG ∧ Nonneg qx.1 ∧ ∀ c, Nonneg (chq qx c)) ∧
    (Nonneg qy.2.1 ∧ Nonneg qy.2.2.1 ∧ Nonneg qy.2.2.2.1 ∧ Nonneg qy.2.2.2.2) ∧
    (∀ N : ℝ, 1 ≤ N → qy.1 N ≤ K * (qw N * qx.1 N)) ∧
    ∀ c (N : ℝ), 1 ≤ N → chq qy c N ≤ K * (qw N * actedQ qx false true c N + muQ qmu c N * qx.1 N +
      qG N * actedQ qx false false c N)

/-- A Lipschitz activation (tanh, SiLU, GELU): the same shape as `ReluClaims` (claims.ACT_BOUNDED_FORWARD for the
    second moment, claims.ACT_LIPSCHITZ for the change); a separate name for the GELU here. -/
abbrev LipschitzActClaims (A : Finset String) (r : String → ℝ) (qx qy : ChangeQ) : Prop := ReluClaims A r qx qy

/-- A linear op's output scale from below: the init identity with the variance and multiplier from below
    (`LinearInitLower`) and the input's scale from below; the exponent `e` is the computed k + σ + fan_in/2 + x. -/
theorem lower_of_linearInitLower {qx qy : ChangeQ} {σ k fi x e : Exp} (h : LinearInitLower A r qx qy σ k fi)
    (hx : Lower A r qx.1 x) (he : e = ((k.add σ).add (fi.smul (1/2))).add x) : Lower A r qy.1 e := by
  obtain ⟨s2, kk, n, hs2, hkk, hn, hid⟩ := h
  have hl := lower_mul (lower_mul hkk hs2) (lower_mul (lower_size hn) hx)
  refine lower_of_le (lower_of_val_eq hl ?_) one_pos (fun N hN => by rw [one_mul, hid N hN])
  subst he
  simp only [val_add, val_smul]
  ring

/-! ### node hypotheses -/

theorem muQ_zero (c : Fin 4) (N : ℝ) : muQ (fun _ => (0 : ℝ)) c N = 0 := by
  match c with
  | 0 => rfl
  | 1 => rfl
  | 2 => rfl
  | 3 => rfl

theorem nodeHyp_normNoGain {op : OpInfo} {i : Nat} {ctx : Ctx} {xe : Exp} {q : Nat → ChangeQ} {qy : ChangeQ}
    (hk : op.kind = "norm") (hfb : op.floorBound = false) (hzg : op.zeroGain = false) (hl : op.normKind ≠ "l2")
    (hno : normOutput op none = pure one)
    (hxe : ctx.exact = some xe) (hx : Lower A r (q i).1 xe) (hc : NormNoGainClaims (q i) qy) :
    NodeHyp A r ⟨op, [i], none, ctx, none⟩ [q i] qy := by
  obtain ⟨qrel, K, K1, K2, h0, ⟨nyS, nyL, nyP, nyG⟩, hF, hrel1, hrel2, hid⟩ := hc
  refine ⟨FwdHyp.prim (FwdHypPrim.normRmsNoGain hk hfb hl K hF) rfl, ?_, nyS, nyL, nyP, nyG⟩
  refine DeltaHyp.norm (qg := fun _ => 1) (qmu := fun _ => 0) hk hfb hzg hno hxe hx (upper_one 1)
    (fun N _ => rfl) ⟨fun N _ => zero_le_one, fun N _ => le_refl 0, h0⟩ K1 K2
    (fun c N hN => by simpa using hrel1 c N hN) (fun c N hN => by simpa using hrel2 c N hN)
    (fun c N hN => by rw [muQ_zero, add_zero]; exact hid c N hN)

theorem nodeHyp_residualNormalized {op : OpInfo} {i j : Nat} {ctx : Ctx} {s : String} {k d σs μ gr : Exp}
    {ods : Fin 4 → List Exp} {q : Nat → ChangeQ} {qz : ChangeQ} (hk : op.kind = "residual")
    (hn : op.normalized = true) (hf : ctx.factor = some k) (hd : op.depth = some d)
    (hsg : ∀ c, sumGains d (chHow op ctx.assumptions c) one = pure (ods c))
    (hc : ResidualNormalizedClaims A r (q i) (q j) qz k σs μ ods) :
    NodeHyp A r ⟨op, [i, j], some ⟨some σs, some μ, some gr⟩, ctx, some s⟩ [q i, q j] qz := by
  obtain ⟨qv, kk, qa, qmu, D, Kf, Kv, K, hkk, hqa, hmu, hD, h0, hF, hv, ⟨nv, nzP, nzG⟩, hzero, hP, hG⟩ := hc
  exact ⟨FwdHyp.prim (FwdHypPrim.residualNormalized hk hn Kf hF) rfl, qv, K,
    DeltaHyp.residualNormalized hk hn hf hd hsg hmu hkk hqa hD h0 Kv hv, nv 0, nv 1, nv 2, nv 3, nzP, nzG, hzero, hP,
    hG⟩

theorem nodeHyp_gain {op : OpInfo} {i : Nat} {ctx : Ctx} {σ μ gr : Exp} {q : Nat → ChangeQ} {qy : ChangeQ}
    (hk : op.kind = "gain") (hc : GainClaims A r (q i) qy σ μ gr) :
    NodeHyp A r ⟨op, [i], some ⟨some σ, some μ, some gr⟩, ctx, none⟩ [q i] qy := by
  obtain ⟨qw, qmu, qG, K, hw, hmu, hG, ⟨nw, nmu, nG, nx, nch⟩, ⟨nyS, nyL, nyP, nyG⟩, hF, hid⟩ := hc
  exact ⟨FwdHyp.prim (FwdHypPrim.gain hk hw ⟨nx, nw⟩ K hF) rfl, DeltaHyp.gain hk hw hmu hG ⟨nw, nmu, nG, nx, nch⟩ K hid, nyS, nyL, nyP, nyG⟩

/-! ### the network -/

/-- What the evaluator computes for `Ngpt.ops` (tensors tokens, embed, embed_norm, stream, W_q, W_k, W_v, q_norm,
    k_norm, scores, probs, attn, merge, W_o, res_attn_norm, res_attn, W_up, act, W_down, res_mlp_norm, res_mlp, unembed,
    logit_scale): every activation Θ(1) with Θ(1) changes, the stream's accumulated change Θ(1) through the
    grown maps and depth^-1/2 through the init maps, the logits
    width^-1/2 at init. -/
def Ngpt.vals : List ChangeVal :=
  [(one, none, none, none, none), (one, some one, none, none, none), (one, some one, none, none, none),
   (one, none, none, some (Ex.depth (-1/2)), some one), (one, some one, none, some one, some one),
   (one, some one, none, some one, some one), (one, some one, none, some one, some one),
   (one, some one, none, some one, some one), (one, some one, none, some one, some one),
   (one, some one, none, some one, some one), (one, some one, none, some one, some one),
   (one, some one, none, some one, some one), (one, some one, none, some one, some one),
   (one, some one, some one, some one, some one), (one, some one, some one, some one, some one),
   (one, none, none, some (Ex.depth (-1/2)), some one), (one, some one, none, some one, some one),
   (one, some one, none, some one, some one), (one, some one, some one, some one, some one),
   (one, some one, some one, some one, some one), (one, none, none, some (Ex.depth (-1/2)), some one),
   (Ex.width (-1/2), some one, none, some one, some one), (Ex.width (-1/2), some one, none, some one, some one)]

/-- The evaluator's run, computed by the kernel: the stream's change found in the first sweep and confirmed in the
    second (the fixed point). -/
theorem Ngpt.evaluate_eq :
    evaluateStreams true Ngpt.ops (inputVals 1) MAX_STREAM_ITERATIONS [] 0
      = some (Ngpt.vals, [("stream", (some (Ex.depth (-1/2)), some one))], true, 2) := by
  decide +kernel

/-- The run solve's differential test checks (`sweepWithForwardDirection`, the logit scale's `forwardDirectionUpdate`
    splitting its step into `init_direction`): the four channels are `Ngpt.vals`, so `ngpt_sphere_bounds` bounds them;
    the logits' `init_direction`, width^-1/2, has no soundness theorem. -/
theorem Ngpt.evaluate_forwardDirection_eq :
    iterateStreams (sweepWithForwardDirection true Ngpt.ops ((inputVals 1).map (·, none)))
        ((inputVals 1).map (·, none)) MAX_STREAM_ITERATIONS [] 0
      = some (Ngpt.vals.zip (List.replicate 22 none ++ [some (Ex.width (-1/2))]),
          [("stream", (some (Ex.depth (-1/2)), some one))], true, 2) := by
  decide +kernel

/-- The norms' inputs whose lower bounds the forward pass gives (embed 1, W_q 4, W_k 5), closed under first inputs
    (stream 3, embed_norm 2, tokens 0). -/
def Ngpt.lowerSet (i : Nat) : Bool := [0, 1, 2, 3, 4, 5].contains i

theorem Ngpt.hsg14 : ∀ c, sumGains (Ex.depth 1) (chHow (Ngpt.ops[14]'(by decide)).op (Ngpt.ops[14]'(by decide)).ctx.assumptions c)
    one = pure (Deep.ods c) := by
  intro c
  match c with
  | 0 => exact eq_pure_of_run (pureLike_sumGains _ _ _) (by decide +kernel)
  | 1 => exact eq_pure_of_run (pureLike_sumGains _ _ _) (by decide +kernel)
  | 2 => exact eq_pure_of_run (pureLike_sumGains _ _ _) (by decide +kernel)
  | 3 => exact eq_pure_of_run (pureLike_sumGains _ _ _) (by decide +kernel)

theorem Ngpt.hsg19 : ∀ c, sumGains (Ex.depth 1) (chHow (Ngpt.ops[19]'(by decide)).op (Ngpt.ops[19]'(by decide)).ctx.assumptions c)
    one = pure (Deep.ods c) := by
  intro c
  match c with
  | 0 => exact eq_pure_of_run (pureLike_sumGains _ _ _) (by decide +kernel)
  | 1 => exact eq_pure_of_run (pureLike_sumGains _ _ _) (by decide +kernel)
  | 2 => exact eq_pure_of_run (pureLike_sumGains _ _ _) (by decide +kernel)
  | 3 => exact eq_pure_of_run (pureLike_sumGains _ _ _) (by decide +kernel)

theorem Ngpt.kinds : ∀ k (hk : k < Ngpt.ops.length),
    ((Ngpt.ops[k]).op.kind == "add") = false ∧ ((Ngpt.ops[k]).op.kind == "bias") = false ∧
      pretrainedShape (Ngpt.ops[k]).p = false := by
  decide +kernel

/-- **The engine's derived scales are upper bounds for the derived nGPT-style network** (normalised residual stream,
    `Rules/ExamplesMore.lean`, solve's network by the differential test): at every tensor, the second moment at init and
    the mean-square change per step in each channel are at most a constant times N^(2 e) along any ray of (width,
    depth) for the exponents e the engine derives (`Ngpt.vals`: everything Θ(1), the logits width^-1/2 at init; the
    stream's accumulated change over the L blocks Θ(1) at the fixed point, depth^-1/2 in prop). Given only the claims on the real
    quantities at each op (the normalised residuals' learned steps with init and step depth^-1 and their depth sums,
    the stream's change carried in its propagated channels; the unit-RMS norms without a gain), the input's scale, the lower
    claims along the q/k norms' and the embedding norm's inputs (the embedding's and the q/k projections' init
    identity, the embedding norm's output), and, for the two branch norms, the output projections' init identity from
    below (`hW_o_low`, `hW_down_low`) with their inputs' second moments bounded below by a constant (`hmerge_low`:
    the merged attention output, `hact_low`: the GELU output; stated, not derived, because the lower propagation does
    not cover attention, softmax or GELU). The stream's change at the head is assumed (see the module docstring). -/
theorem ngpt_sphere_bounds (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ)
    (hx : ChangeR A r (q 0) (one, none, none, none, none)) (hxl : Lower A r (q 0).1 one)
    (hembed : LinearInitClaims A r (q 0) (q 1) one one one one one one [one])
    (hembed_low : LinearInitLower A r (q 0) (q 1) one one one)
    (hembed_norm : NormNoGainClaims (q 1) (q 2)) (hembed_norm_low : NormLower A r (q 2) one)
    (hstream : StreamClaims A r (q 2) (q 3))
    (hW_q : LinearInitClaims A r (q 3) (q 4) (Ex.width (-1/2)) (Ex.width (-1)) (Ex.width (-1)) one
      (Ex.width 1) (Ex.width (1/2)) [Ex.width 1])
    (hW_q_low : LinearInitLower A r (q 3) (q 4) (Ex.width (-1/2)) one (Ex.width 1))
    (hW_k : LinearInitClaims A r (q 3) (q 5) (Ex.width (-1/2)) (Ex.width (-1)) (Ex.width (-1)) one
      (Ex.width 1) (Ex.width (1/2)) [Ex.width 1])
    (hW_k_low : LinearInitLower A r (q 3) (q 5) (Ex.width (-1/2)) one (Ex.width 1))
    (hW_v : LinearInitClaims A r (q 3) (q 6) (Ex.width (-1/2)) (Ex.width (-1)) (Ex.width (-1)) one
      (Ex.width 1) (Ex.width (1/2)) [Ex.width 1])
    (hq_norm : NormClaims A r (q 4) (q 7) one one) (hk_norm : NormClaims A r (q 5) (q 8) one one)
    (hscores : ContractClaims A r (q 7) (q 8) (q 9) one one one)
    (hprobs : SoftmaxClaims A r (q 9) (q 10) one)
    (hattn : AttendClaims A r (q 10) (q 6) (q 11) one one one)
    (hmerge : ReshapeClaims A r (q 11) (q 12))
    (hW_o : LinearInitClaims A r (q 12) (q 13) (Ex.width (-1/2)) (Ex.width (-1)) (Ex.width (-1)) one
      (Ex.width 1) (Ex.width (1/2)) [Ex.width 1])
    (hmerge_low : Lower A r (q 12).1 one)
    (hW_o_low : LinearInitLower A r (q 12) (q 13) (Ex.width (-1/2)) one (Ex.width 1))
    (hres_attn_norm : NormNoGainClaims (q 13) (q 14))
    (hres_attn : ResidualNormalizedClaims A r (q 3) (q 14) (q 15) one (Ex.depth (-1)) (Ex.depth (-1)) Deep.ods)
    (hW_up : LinearInitClaims A r (q 15) (q 16) (Ex.width (-1/2)) (Ex.width (-1)) (Ex.width (-1)) one
      (Ex.width 1) (Ex.width (1/2)) [Ex.width 1])
    (hact : LipschitzActClaims A r (q 16) (q 17)) (hact_low : Lower A r (q 17).1 one)
    (hW_down : LinearInitClaims A r (q 17) (q 18) (Ex.width (-1/2)) (Ex.width (-1)) (Ex.width (-1)) one
      (Ex.width 1) (Ex.width (1/2)) [Ex.width 1])
    (hW_down_low : LinearInitLower A r (q 17) (q 18) (Ex.width (-1/2)) one (Ex.width 1))
    (hres_mlp_norm : NormNoGainClaims (q 18) (q 19))
    (hres_mlp : ResidualNormalizedClaims A r (q 15) (q 19) (q 20) one (Ex.depth (-1)) (Ex.depth (-1)) Deep.ods)
    (hunembed : LinearInitClaims A r (q 20) (q 21) (Ex.width (-1)) (Ex.width (-1)) (Ex.width (-1)) one
      (Ex.width 1) (Ex.width 1) [Ex.width 1])
    (hlogit : GainClaims A r (q 21) (q 22) one one one) :
    ∀ i (hi : i < Ngpt.vals.length), ChangeR A r (q i) Ngpt.vals[i] := by
  have hlen : Ngpt.ops.length = 22 := rfl
  refine (evaluate_sound_lower hr Ngpt.lowerSet q Ngpt.ops 1 Ngpt.vals [("stream", (some (Ex.depth (-1/2)), some one))] 2
    Ngpt.evaluate_eq
    (fun i hi => by
      have hi0 : i = 0 := by omega
      subst hi0
      exact ⟨hx, fun _ => hxl⟩)
    (fun j hj hP => ?_) (fun j hj vs hP hvs => ?_) (fun j hj hL => ?_)).1
  · -- the lower claims on the ops producing the q/k norms' and the embedding norm's inputs
    rw [hlen] at hj
    match j, hj with
    | 0, _ =>
      obtain ⟨s2, kk, n, hs2, hkk, hn, hid⟩ := hembed_low
      exact ⟨LowHyp.linearInit (op := (Ngpt.ops[0]'(by decide)).op) (ctx := (Ngpt.ops[0]'(by decide)).ctx)
        rfl rfl rfl hs2 hkk hn hid, fun i hi => by
          rw [show (Ngpt.ops[0]'(by decide)).inputs = [0] from rfl] at hi; cases hi; rfl⟩
    | 1, _ =>
      obtain ⟨qg, c, hg, hc, hid⟩ := hembed_norm_low
      exact ⟨LowHyp.norm (op := (Ngpt.ops[1]'(by decide)).op) (ctx := (Ngpt.ops[1]'(by decide)).ctx) (p := none)
        rfl rfl (eq_pure_of_run (pureLike_normOutput _ _) (by decide +kernel)) hg c hc hid, fun i hi => by
          rw [show (Ngpt.ops[1]'(by decide)).inputs = [1] from rfl] at hi; cases hi; rfl⟩
    | 2, _ =>
      obtain ⟨qv, K, hF, -⟩ := hstream
      exact ⟨LowHyp.stream (op := (Ngpt.ops[2]'(by decide)).op) (ctx := (Ngpt.ops[2]'(by decide)).ctx)
        (p := none) rfl hF, fun i hi => by
          rw [show (Ngpt.ops[2]'(by decide)).inputs = [2] from rfl] at hi; cases hi; rfl⟩
    | 3, _ =>
      obtain ⟨s2, kk, n, hs2, hkk, hn, hid⟩ := hW_q_low
      exact ⟨LowHyp.linearInit (op := (Ngpt.ops[3]'(by decide)).op) (ctx := (Ngpt.ops[3]'(by decide)).ctx)
        rfl rfl rfl hs2 hkk hn hid, fun i hi => by
          rw [show (Ngpt.ops[3]'(by decide)).inputs = [3] from rfl] at hi; cases hi; rfl⟩
    | 4, _ =>
      obtain ⟨s2, kk, n, hs2, hkk, hn, hid⟩ := hW_k_low
      exact ⟨LowHyp.linearInit (op := (Ngpt.ops[4]'(by decide)).op) (ctx := (Ngpt.ops[4]'(by decide)).ctx)
        rfl rfl rfl hs2 hkk hn hid, fun i hi => by
          rw [show (Ngpt.ops[4]'(by decide)).inputs = [3] from rfl] at hi; cases hi; rfl⟩
    | n + 5, _ => exact absurd hP (by simp [Ngpt.lowerSet]; omega)
  · -- no op of the network is an add or a bias: the dominance checks are vacuous
    exact lowerOK_of_kind (Ngpt.kinds j hj).1 (Ngpt.kinds j hj).2.1 (Ngpt.kinds j hj).2.2
  · -- the upper claims, op by op, with the model's side conditions computed
    rw [hlen] at hj
    match j, hj with
    | 0, _ =>
      exact nodeHyp_linearInit (op := (Ngpt.ops[0]'(by decide)).op) (ctx := (Ngpt.ops[0]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)) hembed rfl
    | 1, _ =>
      exact nodeHyp_normNoGain (op := (Ngpt.ops[1]'(by decide)).op) (ctx := (Ngpt.ops[1]'(by decide)).ctx)
        rfl rfl rfl (by decide) (eq_pure_of_run (pureLike_normOutput _ _) (by decide +kernel)) rfl (hL 1
        (by decide) rfl) hembed_norm
    | 2, _ =>
      exact nodeHyp_stream (op := (Ngpt.ops[2]'(by decide)).op) (ctx := (Ngpt.ops[2]'(by decide)).ctx)
        (p := none) rfl hstream
    | 3, _ =>
      exact nodeHyp_linearInit (op := (Ngpt.ops[3]'(by decide)).op) (ctx := (Ngpt.ops[3]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)) hW_q rfl
    | 4, _ =>
      exact nodeHyp_linearInit (op := (Ngpt.ops[4]'(by decide)).op) (ctx := (Ngpt.ops[4]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)) hW_k rfl
    | 5, _ =>
      exact nodeHyp_linearInit (op := (Ngpt.ops[5]'(by decide)).op) (ctx := (Ngpt.ops[5]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)) hW_v rfl
    | 6, _ =>
      exact nodeHyp_norm (op := (Ngpt.ops[6]'(by decide)).op) (ctx := (Ngpt.ops[6]'(by decide)).ctx)
        (gr := one) rfl rfl rfl (by decide) rfl (hL 4 (by decide) rfl) hq_norm
    | 7, _ =>
      exact nodeHyp_norm (op := (Ngpt.ops[7]'(by decide)).op) (ctx := (Ngpt.ops[7]'(by decide)).ctx)
        (gr := one) rfl rfl rfl (by decide) rfl (hL 5 (by decide) rfl) hk_norm
    | 8, _ =>
      exact nodeHyp_contract (op := (Ngpt.ops[8]'(by decide)).op) (ctx := (Ngpt.ops[8]'(by decide)).ctx)
        (p := none) rfl rfl rfl rfl rfl (eq_pure_of_run (pureLike_alignedGain _ _) (by decide +kernel)) hscores
    | 9, _ =>
      exact nodeHyp_softmax (op := (Ngpt.ops[9]'(by decide)).op) (ctx := (Ngpt.ops[9]'(by decide)).ctx)
        (p := none) rfl rfl hprobs
    | 10, _ =>
      exact nodeHyp_attend hr (gs := [one]) (op := (Ngpt.ops[10]'(by decide)).op)
        (ctx := (Ngpt.ops[10]'(by decide)).ctx)
        (p := none) rfl rfl (eq_pure_of_run (pureLike_effectiveCount _ _ _) (by decide +kernel))
        (eq_pure_of_run (pureLike_alignedGain _ _) (by decide +kernel))
        (eq_pure_of_run (pureLike_valueChangeGains _ _) (by decide +kernel)) hattn
    | 11, _ =>
      exact nodeHyp_reshape (op := (Ngpt.ops[11]'(by decide)).op) (ctx := (Ngpt.ops[11]'(by decide)).ctx)
        (p := none) rfl hmerge
    | 12, _ =>
      exact nodeHyp_linearInit (op := (Ngpt.ops[12]'(by decide)).op) (ctx := (Ngpt.ops[12]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)) hW_o rfl
    | 13, _ =>
      exact nodeHyp_normNoGain (op := (Ngpt.ops[13]'(by decide)).op) (ctx := (Ngpt.ops[13]'(by decide)).ctx)
        rfl rfl rfl (by decide) (eq_pure_of_run (pureLike_normOutput _ _) (by decide +kernel)) rfl
        (lower_of_linearInitLower hW_o_low hmerge_low (by decide +kernel)) hres_attn_norm
    | 14, _ =>
      exact nodeHyp_residualNormalized (op := (Ngpt.ops[14]'(by decide)).op)
        (ctx := (Ngpt.ops[14]'(by decide)).ctx) rfl rfl rfl rfl Ngpt.hsg14 hres_attn
    | 15, _ =>
      exact nodeHyp_linearInit (op := (Ngpt.ops[15]'(by decide)).op) (ctx := (Ngpt.ops[15]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)) hW_up rfl
    | 16, _ =>
      exact nodeHyp_actBounded (op := (Ngpt.ops[16]'(by decide)).op) (ctx := (Ngpt.ops[16]'(by decide)).ctx)
        (p := none) rfl (Or.inr (Or.inr (Or.inl rfl))) hact
    | 17, _ =>
      exact nodeHyp_linearInit (op := (Ngpt.ops[17]'(by decide)).op) (ctx := (Ngpt.ops[17]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)) hW_down rfl
    | 18, _ =>
      exact nodeHyp_normNoGain (op := (Ngpt.ops[18]'(by decide)).op) (ctx := (Ngpt.ops[18]'(by decide)).ctx)
        rfl rfl rfl (by decide) (eq_pure_of_run (pureLike_normOutput _ _) (by decide +kernel)) rfl
        (lower_of_linearInitLower hW_down_low hact_low (by decide +kernel)) hres_mlp_norm
    | 19, _ =>
      exact nodeHyp_residualNormalized (op := (Ngpt.ops[19]'(by decide)).op)
        (ctx := (Ngpt.ops[19]'(by decide)).ctx) rfl rfl rfl rfl Ngpt.hsg19 hres_mlp
    | 20, _ =>
      exact nodeHyp_linearInit (op := (Ngpt.ops[20]'(by decide)).op) (ctx := (Ngpt.ops[20]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)) hunembed rfl
    | 21, _ =>
      exact nodeHyp_gain (op := (Ngpt.ops[21]'(by decide)).op) (ctx := (Ngpt.ops[21]'(by decide)).ctx)
        rfl hlogit
    | n + 22, h => exact absurd h (by omega)

end TensorEngine.Rules
