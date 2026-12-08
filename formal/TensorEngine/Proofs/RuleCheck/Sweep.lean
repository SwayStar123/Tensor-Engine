/- Soundness of `solve.evaluate`'s whole propagation (`Rules/Sweep.lean`), residual streams included.

   * The stream iteration is monotone: a sweep only grows the streams (`sweep_grows`: every stream present keeps a
     value at least as large on every axis), so the sequence the loop builds from `[]` is increasing
     (`evaluateStreams_grows`); when the loop reports convergence its streams are a fixed point of the sweep, reached
     in at most `fuel` sweeps (`evaluateStreams_fixed`). Convergence itself is not proved (solve reports the
     non-converged case as an issue: a stream change growing without bound over depth).
   * At a fixed point the computed values are sound (`sweep_fixed_point_sound`), with no hypothesis on the streams:
     a stream op's value is its stream's fixed-point change S, which dominates every term of every op of the stream
     (it is their max, and the sweep only grows it); the real change of a stream op's output is bounded by the sum of
     its own channels' changes (`StreamHyp`: the stream's change is carried in the prop and prop_grown channels), and
     those by the
     per-op delta theorems (`DeltaHyp`); the induction runs over the ops in order, so the stream's real change at an op
     is bounded from its inputs' real changes, which come before it.
   * `evaluate_sound`: the same for `evaluate`'s own loop from the graph's inputs (20 sweeps).
   * `mlp2_relu_adam_sound`: the corollary for one concrete network (`Rules/Examples.lean`); with the exponents
     computed, `mlp2_relu_adam_bounds` (Concrete.lean), `attn_plain_adam_bounds` (ConcreteAttn.lean) and, with a
     residual stream at its fixed point, `deep_adam_bounds` (ConcreteDeep.lean). -/
import TensorEngine.Proofs.RuleCheck.ChannelBridge
import TensorEngine.Proofs.RuleCheck.SweepHyp
import TensorEngine.Rules.Examples

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-! ### the streams only grow -/

/-- One op of a sweep: its inputs, its rule run, and the state it leaves. -/
theorem sweepOp_ok {strict : Bool} {S : Streams} {env : List ChangeVal} {U : Streams} {o : GOp}
    {st : List ChangeVal × Streams} (h : sweepOp strict S (env, U) o = some st) :
    ∃ vs f tS tL tP tG, o.inputs.mapM (env[·]?) = some vs ∧
      nodeRun strict o.op o.p o.ctx vs = some (f, tS, tL, tP, tG) ∧
      match o.stream with
      | none => st = (env ++ [(f, Exp.maxList tS, Exp.maxList tL, Exp.maxList tP, Exp.maxList tG)], U)
      | some s =>
        st = (env ++ [(f, none, none, ((S.find s).getD (streamUpdate tS tL tP tG (S.find s) (U.find s))).1,
            ((S.find s).getD (streamUpdate tS tL tP tG (S.find s) (U.find s))).2)],
          U.set s (streamUpdate tS tL tP tG (S.find s) (U.find s))) := by
  unfold sweepOp at h
  cases hm : o.inputs.mapM (env[·]?) with
  | none => simp [hm] at h
  | some vs =>
    cases hn : nodeRun strict o.op o.p o.ctx vs with
    | none => simp [hm, hn] at h
    | some t =>
      obtain ⟨f, tS, tL, tP, tG⟩ := t
      refine ⟨vs, f, tS, tL, tP, tG, rfl, hn, ?_⟩
      cases hs : o.stream with
      | none => simp [hm, hn, hs] at h; exact h.symm
      | some s => simp [hm, hn, hs] at h; exact h.symm

theorem sweepOp_grows {strict : Bool} {S : Streams} {env : List ChangeVal} {U : Streams} {o : GOp}
    {st : List ChangeVal × Streams} (h : sweepOp strict S (env, U) o = some st) : Grows U st.2 := by
  obtain ⟨vs, f, tS, tL, tP, tG, -, -, hst⟩ := sweepOp_ok h
  cases hs : o.stream with
  | none => rw [hs] at hst; subst hst; exact grows_refl U
  | some s =>
    rw [hs] at hst
    subst hst
    intro k a ha
    simp only [find_set]
    by_cases hk : k = s
    · subst hk
      simp only [if_true]
      refine ⟨_, rfl, ?_⟩
      rw [ha]
      exact streamUpdate_ge_cur tS tL tP tG _ a
    · simp only [hk, if_false]
      exact ⟨a, ha, sLe_refl a⟩

theorem fold_grows (strict : Bool) (S : Streams) : ∀ (ops : List GOp) (env : List ChangeVal) (U : Streams)
    (vals : List ChangeVal) (V : Streams), ops.foldlM (sweepOp strict S) (env, U) = some (vals, V) → Grows U V := by
  intro ops
  induction ops with
  | nil => intro env U vals V h; simp at h; obtain ⟨-, rfl⟩ := h; exact grows_refl U
  | cons o ops ih =>
    intro env U vals V h
    rw [List.foldlM_cons] at h
    cases hst : sweepOp strict S (env, U) o with
    | none => simp [hst] at h
    | some st =>
      obtain ⟨env', U'⟩ := st
      simp only [hst, Option.bind_eq_bind, Option.bind_some] at h
      exact grows_trans (sweepOp_grows hst) (ih env' U' vals V h)

/-- **The sweep is monotone**: it only grows the streams. -/
theorem sweep_grows {strict : Bool} {ops : List GOp} {env vals : List ChangeVal} {S U : Streams}
    (h : sweep strict ops env S = some (vals, U)) : Grows S U :=
  fold_grows strict S ops env S vals U h

/-- **The loop is monotone**: from the streams it starts with to those it ends with, every stream only grows. -/
theorem evaluateStreams_grows (strict : Bool) (ops : List GOp) (env : List ChangeVal) :
    ∀ (fuel : Nat) (S : Streams) (k : Nat) (vals : List ChangeVal) (S' : Streams) (c : Bool) (k' : Nat),
      evaluateStreams strict ops env fuel S k = some (vals, S', c, k') → Grows S S' := by
  intro fuel
  induction fuel with
  | zero => intro S k vals S' c k' h; simp [evaluateStreams, iterateStreams] at h; obtain ⟨-, rfl, -⟩ := h; exact grows_refl S
  | succ fuel ih =>
    intro S k vals S' c k' h
    simp only [evaluateStreams, iterateStreams] at h
    cases hsw : sweep strict ops env S with
    | none => simp [hsw] at h
    | some res =>
      obtain ⟨vals0, U⟩ := res
      simp only [hsw, Option.bind_eq_bind, Option.bind_some] at h
      by_cases hU : U = S
      · simp [hU] at h; obtain ⟨-, rfl, -⟩ := h; exact grows_refl S
      · by_cases hf : fuel = 0
        · simp [hU, hf] at h; obtain ⟨-, rfl, -⟩ := h; exact sweep_grows hsw
        · simp [hU, hf] at h
          exact grows_trans (sweep_grows hsw) (ih U (k + 1) vals S' c k' h)

/-- **Convergence means a fixed point**: when the loop reports convergence, its streams are a fixed point of the
    sweep and its values that sweep's, after at most `fuel` sweeps. -/
theorem evaluateStreams_fixed (strict : Bool) (ops : List GOp) (env : List ChangeVal) :
    ∀ (fuel : Nat) (S : Streams) (k : Nat) (vals : List ChangeVal) (S' : Streams) (k' : Nat),
      evaluateStreams strict ops env fuel S k = some (vals, S', true, k') →
      sweep strict ops env S' = some (vals, S') ∧ k' ≤ k + fuel := by
  intro fuel
  induction fuel with
  | zero => intro S k vals S' k' h; simp [evaluateStreams, iterateStreams] at h
  | succ fuel ih =>
    intro S k vals S' k' h
    simp only [evaluateStreams, iterateStreams] at h
    cases hsw : sweep strict ops env S with
    | none => simp [hsw] at h
    | some res =>
      obtain ⟨vals0, U⟩ := res
      simp only [hsw, Option.bind_eq_bind, Option.bind_some] at h
      by_cases hU : U = S
      · simp [hU] at h
        obtain ⟨rfl, rfl, rfl⟩ := h
        subst hU
        exact ⟨hsw, by omega⟩
      · by_cases hf : fuel = 0
        · simp [hU, hf] at h
        · simp [hU, hf] at h
          obtain ⟨h1, h2⟩ := ih U (k + 1) vals S' k' h
          exact ⟨h1, by omega⟩

/-! ### soundness at the fixed point -/

/-- An op's rule run on sound inputs: its forward scale bounds `qF` (`FwdHyp`), its channels' terms bound `qv`'s
    channels (`DeltaChannelsSound`). -/
theorem nodeRun_sound (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qIn : List ChangeQ}
    {qF : ℝ → ℝ} {qv : ChangeQ} (hfwd : FwdHyp A r op p ctx (qIn.map (·.1)) qF)
    (hdel : DeltaChannelsSound A r op p ctx qIn qv) {vs : List ChangeVal} {f : Exp} {tS tL tP tG : List Exp}
    (h : nodeRun true op p ctx vs = some (f, tS, tL, tP, tG)) (hvs : List.Forall₂ (ChangeR A r) qIn vs) :
    Upper A r qF f ∧ UpperSum A r qv.2.1 tS ∧ UpperSum A r qv.2.2.1 tL ∧ UpperSum A r qv.2.2.2.1 tP ∧
      UpperSum A r qv.2.2.2.2 tG := by
  simp only [nodeRun] at h
  cases hf : (forward op (vs.map (·.1)) p ctx).run {} with
  | error e => rw [hf] at h; cases h
  | ok fr =>
    obtain ⟨fts, fe⟩ := fr
    cases hd : (deltaChannels op (vs.map (·.1)) (vs.map (·.2.1)) (vs.map (·.2.2.1)) (vs.map (·.2.2.2.1))
        (vs.map (·.2.2.2.2)) p ctx).run {} with
    | error e => rw [hf, hd] at h; cases h
    | ok dr =>
      obtain ⟨⟨tS', tL', tP', tG'⟩, de⟩ := dr
      rw [hf, hd] at h
      simp only [Bool.not_true, Bool.false_or] at h
      split_ifs at h with hreq
      cases hm : maxList fts with
      | none => rw [hm] at h; cases h
      | some f' =>
        rw [hm] at h
        simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := h
        simp only [Bool.and_eq_true] at hreq
        have hnode : (forwardNode op [] p ctx).rule (vs.map (·.1)) = some f' := by
          simp only [forwardNode, hf, hreq.1, if_true, hm]
        exact ⟨forwardNode_localSound hr hfwd [] (vs.map (·.1)) f' hnode (forall₂_map_fst hvs),
          hdel vs hvs _ _ _ _ de hd⟩

/-- A stream op's value: once the sweep from `S` ends at `S` (`hgrow`), its stream's value there is above every term
    of its own channels' changes, in the channel `streamUpdate` maxes it into; so it bounds the stream's real change
    given the op's channels' soundness and its stream hypothesis (`StreamHyp`'s bounds). -/
theorem stream_value_sound (hr : ∀ a, 0 ≤ r a) {S U U' : Streams} {s : String} {tS tL tP tG : List Exp}
    {qo qv : ChangeQ} {K : ℝ} {f : Exp} (hU' : U' = U.set s (streamUpdate tS tL tP tG (S.find s) (U.find s)))
    (hgrow : Grows U' S) (hF : Upper A r qo.1 f) (hS : UpperSum A r qv.2.1 tS) (hL : UpperSum A r qv.2.2.1 tL)
    (hP : UpperSum A r qv.2.2.2.1 tP) (hG : UpperSum A r qv.2.2.2.2 tG)
    (hqv : Nonneg qv.2.1 ∧ Nonneg qv.2.2.1 ∧ Nonneg qv.2.2.2.1 ∧ Nonneg qv.2.2.2.2 ∧ Nonneg qo.2.2.2.1 ∧
      Nonneg qo.2.2.2.2 ∧ (∀ N : ℝ, 1 ≤ N → qo.2.1 N = 0 ∧ qo.2.2.1 N = 0) ∧
      (∀ N : ℝ, 1 ≤ N → qo.2.2.2.1 N ≤ K * qv.2.2.2.1 N) ∧
      ∀ N : ℝ, 1 ≤ N → qo.2.2.2.2 N ≤ K * (qv.2.2.2.2 N + qv.2.1 N + qv.2.2.1 N)) :
    ChangeR A r qo (f, none, none, ((S.find s).getD (streamUpdate tS tL tP tG (S.find s) (U.find s))).1,
      ((S.find s).getD (streamUpdate tS tL tP tG (S.find s) (U.find s))).2) := by
  obtain ⟨n1, n2, n3, n4, nP, nG, hzero, hprop, hgrown⟩ := hqv
  refine ⟨hF, fun N hN => (hzero N hN).1, fun N hN => (hzero N hN).2, ?_⟩
  obtain ⟨b, hb, hub⟩ := hgrow s (streamUpdate tS tL tP tG (S.find s) (U.find s)) (by rw [hU', find_set]; simp)
  simp only [hb, Option.getD_some]
  have hsumP : UpperSum A r qo.2.2.2.1 tP := upperSum_of_le hP K hprop n3
  have hsumG : UpperSum A r qo.2.2.2.2 (tG ++ tS ++ tL) :=
    upperSum_of_le (upperSum_append (upperSum_append hG hS (fun N _ => le_refl _)) hL (fun N _ => le_refl _)) K
      hgrown (fun N hN => by have := n1 N hN; have := n2 N hN; have := n4 N hN; positivity)
  refine ⟨optScale_of_dominated hr hsumP nP b.1 fun t ht => ?_, optScale_of_dominated hr hsumG nG b.2 fun t ht => ?_⟩
  · obtain ⟨m, hm, hle⟩ := streamUpdate_prop_ge (tS := tS) (tL := tL) (tG := tG) (prev := S.find s)
      (cur := U.find s) ht
    have hb1 := hub.1
    rw [hm] at hb1
    exact oLe_trans (b := some m) hle hb1
  · obtain ⟨m, hm, hle⟩ := streamUpdate_grown_ge (tP := tP) (prev := S.find s) (cur := U.find s) ht
    have hb2 := hub.2
    rw [hm] at hb2
    exact oLe_trans (b := some m) hle hb2

/-- The induction of `sweep_fixed_point_sound`, over the ops still to run, the final streams being `S`. -/
theorem fold_sound (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ) (S : Streams) :
    ∀ (rest : List GOp) (env : List ChangeVal) (U : Streams) (vals : List ChangeVal),
      rest.foldlM (sweepOp true S) (env, U) = some (vals, S) →
      (∀ i (hi : i < env.length), ChangeR A r (q i) env[i]) →
      (∀ k (hk : k < rest.length), NodeHyp A r rest[k] (rest[k].inputs.map q) (q (env.length + k))) →
      ∀ i (hi : i < vals.length), ChangeR A r (q i) vals[i] := by
  intro rest
  induction rest with
  | nil =>
    intro env U vals h henv _
    simp at h
    obtain ⟨rfl, -⟩ := h
    exact henv
  | cons o rest ih =>
    intro env U vals h henv hnode
    rw [List.foldlM_cons] at h
    cases hst : sweepOp true S (env, U) o with
    | none => simp [hst] at h
    | some st =>
      obtain ⟨env', U'⟩ := st
      simp only [hst, Option.bind_eq_bind, Option.bind_some] at h
      have hgrow := fold_grows true S rest env' U' vals S h
      obtain ⟨vs, f, tS, tL, tP, tG, hm, hn, hcase⟩ := sweepOp_ok hst
      have hvs := mapM_getElem_forall₂V (ChangeR A r) env q henv o.inputs vs hm
      have hN := hnode 0 (by simp)
      simp only [List.getElem_cons_zero, add_zero] at hN
      obtain ⟨hF, hrest⟩ := hN
      have hnew : ∃ v, env' = env ++ [v] ∧ ChangeR A r (q env.length) v := by
        cases hs : o.stream with
        | none =>
          rw [hs] at hcase hrest
          dsimp only at hcase hrest
          obtain ⟨hD, n1, n2, n3, n4⟩ := hrest
          obtain ⟨hF', hS, hL, hP, hG⟩ := nodeRun_sound hr hF (deltaHyp_sound hr hD) hn hvs
          exact ⟨_, (Prod.mk.inj hcase).1, hF', optScale_of_upperSum hr hS n1, optScale_of_upperSum hr hL n2,
            optScale_of_upperSum hr hP n3, optScale_of_upperSum hr hG n4⟩
        | some s =>
          rw [hs] at hcase hrest
          dsimp only at hcase hrest
          obtain ⟨qv, K, hD, hqv⟩ := hrest
          obtain ⟨hF', hS, hL, hP, hG⟩ := nodeRun_sound hr hF (deltaHyp_sound hr hD) hn hvs
          obtain ⟨henv', hU'⟩ := Prod.mk.inj hcase
          exact ⟨_, henv', stream_value_sound hr hU' hgrow hF' hS hL hP hG hqv⟩
      obtain ⟨v, rfl, hv⟩ := hnew
      refine ih (env ++ [v]) U' vals h ?_ ?_
      · intro i hi
        simp only [List.length_append, List.length_singleton] at hi
        by_cases hlt : i < env.length
        · rw [List.getElem_append_left hlt]; exact henv i hlt
        · have hi' : i = env.length := by omega
          subst hi'
          simpa using hv
      · intro k hk
        have := hnode (k + 1) (by simp; omega)
        simp only [List.getElem_cons_succ] at this
        simpa [List.length_append, Nat.add_assoc, Nat.add_comm 1 k] using this

/-- **Soundness at the streams' fixed point.** If the sweep from the streams `S` gives back `S` (no stream changes:
    the fixed point `evaluate` stops at) and every rule's checks hold, then every tensor's computed forward scale and
    change per channel (stream ops: the stream's fixed-point change) bound the real quantities, given each op's
    per-op claims (`NodeHyp`) and the inputs'. The streams' values are computed, not assumed. -/
theorem sweep_fixed_point_sound (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ) (ops : List GOp)
    (env vals : List ChangeVal) (S : Streams) (h : sweep true ops env S = some (vals, S))
    (henv : ∀ i (hi : i < env.length), ChangeR A r (q i) env[i])
    (hnode : ∀ k (hk : k < ops.length), NodeHyp A r ops[k] (ops[k].inputs.map q) (q (env.length + k))) :
    ∀ i (hi : i < vals.length), ChangeR A r (q i) vals[i] :=
  fold_sound hr q S ops env S vals h henv hnode

/-- **`evaluate`'s propagation is sound.** Run from the graph's `nIn` inputs (scale 1, no change), when the stream
    iteration converges (within `MAX_STREAM_ITERATIONS` = 20 sweeps) and every rule's checks hold, the values of
    every tensor bound the real quantities given each op's claims; the streams are the sweep's fixed point. -/
theorem evaluate_sound (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ) (ops : List GOp) (nIn : Nat)
    (vals : List ChangeVal) (S : Streams) (k : Nat)
    (h : evaluateStreams true ops (inputVals nIn) MAX_STREAM_ITERATIONS [] 0 = some (vals, S, true, k))
    (hin : ∀ i, i < nIn → ChangeR A r (q i) (Exp.one, none, none, none, none))
    (hnode : ∀ j (hj : j < ops.length), NodeHyp A r ops[j] (ops[j].inputs.map q) (q (nIn + j))) :
    (∀ i (hi : i < vals.length), ChangeR A r (q i) vals[i]) ∧ sweep true ops (inputVals nIn) S = some (vals, S) ∧
      k ≤ MAX_STREAM_ITERATIONS := by
  obtain ⟨hfix, hk⟩ := evaluateStreams_fixed true ops (inputVals nIn) _ [] 0 vals S k h
  refine ⟨sweep_fixed_point_sound hr q ops (inputVals nIn) vals S hfix (fun i hi => ?_) (fun j hj => ?_), hfix,
    by omega⟩
  · simp only [inputVals, List.length_replicate] at hi
    simpa [inputVals] using hin i hi
  · simpa [inputVals] using hnode j hj

/-! ### one concrete network -/

/-- **The engine's derived scales are upper bounds, for the derived 2-hidden-layer ReLU MLP** (`Mlp2.ops`: the
    behaviour dump's `mlp2_relu` with its Adam parameterization, checked equal to solve's network by the
    differential test): whatever the evaluator computes for it (every tensor's forward exponent and change exponent
    per channel), each bounds the real network's quantity (second moment at init; mean-square change per step in
    each channel) up to a width-independent constant, given the per-op claims at each of its 8 ops and the input's
    scale. The general form (any evaluator output `h`, any per-op hypotheses); `mlp2_relu_adam_bounds`
    (Concrete.lean) computes the output by the kernel and discharges the model's side conditions, leaving only the
    claims on the real quantities. -/
theorem mlp2_relu_adam_sound (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ) (vals : List ChangeVal) (S : Streams)
    (k : Nat) (h : evaluateStreams true Mlp2.ops (inputVals 1) MAX_STREAM_ITERATIONS [] 0 = some (vals, S, true, k))
    (hx : ChangeR A r (q 0) (Exp.one, none, none, none, none))
    (hnode : ∀ j (hj : j < Mlp2.ops.length), NodeHyp A r Mlp2.ops[j] (Mlp2.ops[j].inputs.map q) (q (1 + j))) :
    ∀ i (hi : i < vals.length), ChangeR A r (q i) vals[i] :=
  (evaluate_sound hr q Mlp2.ops 1 vals S k h (fun i hi => by
    have hi0 : i = 0 := by omega
    subst hi0
    exact hx) hnode).1

end TensorEngine.Rules
