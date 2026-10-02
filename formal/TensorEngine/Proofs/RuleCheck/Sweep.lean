/- Soundness of `solve.evaluate`'s whole propagation (`Rules/Sweep.lean`), residual streams included.

   * The stream iteration is monotone: a sweep only grows the streams (`sweep_grows`: every stream present keeps a
     value at least as large on every axis), so the sequence the loop builds from `[]` is increasing
     (`evaluateStreams_grows`); when the loop reports convergence its streams are a fixed point of the sweep, reached
     in at most `fuel` sweeps (`evaluateStreams_fixed`). Convergence itself is not proved (solve reports the
     non-converged case as an issue: a stream change growing without bound over depth).
   * At a fixed point the computed values are sound (`sweep_fixed_point_sound`), with no hypothesis on the streams:
     a stream op's value is its stream's fixed-point change S, which dominates every term of every op of the stream
     (it is their max, and the sweep only grows it); the real change of a stream op's output is bounded by the sum of
     its own channels' changes (`StreamHyp`: the stream's change is carried in the "prop" channel), and those by the
     per-op delta theorems (`DeltaHyp`); the induction runs over the ops in order, so the stream's real change at an op
     is bounded from its inputs' real changes, which come before it.
   * `evaluate_sound`: the same for `evaluate`'s own loop from the graph's inputs (20 sweeps).
   * `mlp2_relu_adam_sound`: the corollary for one concrete network (`Rules/Examples.lean`); with the exponents
     computed, `mlp2_relu_adam_bounds` (Concrete.lean), `attn_plain_adam_bounds` (ConcreteAttn.lean) and, with a
     residual stream at its fixed point, `deep_adam_bounds` (ConcreteDeep.lean). -/
import TensorEngine.Proofs.RuleCheck.ChannelBridge
import TensorEngine.Rules.Examples

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-! ### the streams only grow -/

/-- A stream value at most another on every axis (`none`: no change yet, below everything). -/
def OLe : Option Exp → Option Exp → Prop
  | none, _ => True
  | some _, none => False
  | some x, some y => ∀ a, get x a ≤ get y a

theorem oLe_refl : ∀ a : Option Exp, OLe a a
  | none => trivial
  | some _ => fun _ => le_refl _

theorem oLe_trans : ∀ {a b c : Option Exp}, OLe a b → OLe b c → OLe a c
  | none, _, _, _, _ => trivial
  | some _, none, _, h, _ => h.elim
  | some _, some _, none, _, h => h.elim
  | some _, some _, some _, h1, h2 => fun x => le_trans (h1 x) (h2 x)

/-- Every stream of U is in V with a value at least as large. -/
def Grows (U V : Streams) : Prop := ∀ k a, U.find k = some a → ∃ b, V.find k = some b ∧ OLe a b

theorem grows_refl (U : Streams) : Grows U U := fun _ a h => ⟨a, h, oLe_refl a⟩

theorem grows_trans {U V W : Streams} (h1 : Grows U V) (h2 : Grows V W) : Grows U W := by
  intro k a ha
  obtain ⟨b, hb, hab⟩ := h1 k a ha
  obtain ⟨c, hc, hbc⟩ := h2 k b hb
  exact ⟨c, hc, oLe_trans hab hbc⟩

theorem find_map_set (k k' : String) (v : Option Exp) : ∀ U : Streams,
    Streams.find (U.map fun kv => if kv.1 == k then (k, v) else kv) k' =
      if k' = k then (if U.any (·.1 == k) then some v else none) else U.find k' := by
  intro U
  induction U with
  | nil => simp [Streams.find]
  | cons kv U ih =>
    obtain ⟨a, b⟩ := kv
    simp only [Streams.find] at ih ⊢
    by_cases h1 : a = k <;> by_cases h2 : k' = k
    · subst h1; subst h2; simp
    · subst h1
      have h3 : (a == k') = false := by simpa using fun h => h2 h.symm
      simp [h3, h2] at ih ⊢
      exact ih
    · subst h2
      simp [h1] at ih ⊢
      have e : (a == k' || U.any fun x => x.fst == k') = (U.any fun x => x.fst == k') := by
        cases h : (a == k') <;> simp_all
      simp only [e]; exact ih
    · cases h3 : (a == k') with
      | true => simp [h3, h1]; intro h; exact absurd h h2
      | false => simp [h3, h1, h2] at ih ⊢; exact ih


theorem find_set (U : Streams) (k k' : String) (v : Option Exp) :
    (U.set k v).find k' = if k' = k then some v else U.find k' := by
  unfold Streams.set
  split
  · rename_i hany
    rw [find_map_set]
    by_cases h : k' = k <;> simp [h, hany]
  · rename_i hany
    simp only [Bool.not_eq_true, List.any_eq_false, beq_iff_eq] at hany
    by_cases h : k' = k
    · subst h
      have : U.find? (·.1 == k') = none := List.find?_eq_none.mpr fun kv hkv => by simpa using hany kv hkv
      simp [Streams.find, List.find?_append, this]
    · simp [Streams.find, List.find?_append, h]
      cases U.find? (·.1 == k') <;> simp [Ne.symm h]

theorem le_maxList_some {ts : List Exp} {t : Exp} (ht : t ∈ ts) :
    ∃ m, maxList ts = some m ∧ ∀ x, get t x ≤ get m x := by
  obtain ⟨m, hm⟩ := maxList_some (ts := ts) (List.ne_nil_of_mem ht)
  exact ⟨m, hm, le_maxList hm t ht⟩

/-- One op of a sweep: its inputs, its rule run, and the state it leaves. -/
theorem sweepOp_ok {strict : Bool} {S : Streams} {env : List ChangeVal} {U : Streams} {o : GOp}
    {st : List ChangeVal × Streams} (h : sweepOp strict S (env, U) o = some st) :
    ∃ vs f tS tL tP, o.inputs.mapM (env[·]?) = some vs ∧ nodeRun strict o.op o.p o.ctx vs = some (f, tS, tL, tP) ∧
      match o.stream with
      | none => st = (env ++ [(f, Exp.maxList tS, Exp.maxList tL, Exp.maxList tP)], U)
      | some s =>
        st = (env ++ [(f, none, none, match S.find s with
            | some v => v
            | none => Exp.maxList (tS ++ (tL ++ (tP ++ (((S.find s).getD none).toList ++ ((U.find s).getD none).toList)))))],
          U.set s (Exp.maxList (tS ++ (tL ++ (tP ++ (((S.find s).getD none).toList ++ ((U.find s).getD none).toList)))))) := by
  unfold sweepOp at h
  cases hm : o.inputs.mapM (env[·]?) with
  | none => simp [hm] at h
  | some vs =>
    cases hn : nodeRun strict o.op o.p o.ctx vs with
    | none => simp [hm, hn] at h
    | some t =>
      obtain ⟨f, tS, tL, tP⟩ := t
      refine ⟨vs, f, tS, tL, tP, rfl, hn, ?_⟩
      cases hs : o.stream with
      | none => simp [hm, hn, hs] at h; exact h.symm
      | some s => simp [hm, hn, hs] at h; exact h.symm

theorem sweepOp_grows {strict : Bool} {S : Streams} {env : List ChangeVal} {U : Streams} {o : GOp}
    {st : List ChangeVal × Streams} (h : sweepOp strict S (env, U) o = some st) : Grows U st.2 := by
  obtain ⟨vs, f, tS, tL, tP, -, -, hst⟩ := sweepOp_ok h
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
      cases a with
      | none => trivial
      | some c =>
        obtain ⟨m, hm, hle⟩ := le_maxList_some (t := c)
          (ts := tS ++ (tL ++ (tP ++ (((S.find k).getD none).toList ++ [c])))) (by simp)
        simp only [Option.getD_some, Option.toList_some]
        rw [hm]
        exact hle
    · simp only [hk, if_false]
      exact ⟨a, ha, oLe_refl a⟩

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
  | zero => intro S k vals S' c k' h; simp [evaluateStreams] at h; obtain ⟨-, rfl, -⟩ := h; exact grows_refl S
  | succ fuel ih =>
    intro S k vals S' c k' h
    simp only [evaluateStreams] at h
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
  | zero => intro S k vals S' k' h; simp [evaluateStreams] at h
  | succ fuel ih =>
    intro S k vals S' k' h
    simp only [evaluateStreams] at h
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
    (hdel : DeltaChannelsSound A r op p ctx qIn qv) {vs : List ChangeVal} {f : Exp} {tS tL tP : List Exp}
    (h : nodeRun true op p ctx vs = some (f, tS, tL, tP)) (hvs : List.Forall₂ (ChangeR A r) qIn vs) :
    Upper A r qF f ∧ UpperSum A r qv.2.1 tS ∧ UpperSum A r qv.2.2.1 tL ∧ UpperSum A r qv.2.2.2 tP := by
  simp only [nodeRun] at h
  cases hf : (forward op (vs.map (·.1)) p ctx).run {} with
  | error e => rw [hf] at h; cases h
  | ok fr =>
    obtain ⟨fts, fe⟩ := fr
    cases hd : (deltaChannels op (vs.map (·.1)) (vs.map (·.2.1)) (vs.map (·.2.2.1)) (vs.map (·.2.2.2)) p ctx).run {} with
    | error e => rw [hf, hd] at h; cases h
    | ok dr =>
      obtain ⟨⟨tS', tL', tP'⟩, de⟩ := dr
      rw [hf, hd] at h
      simp only [Bool.not_true, Bool.false_or] at h
      split_ifs at h with hreq
      cases hm : maxList fts with
      | none => rw [hm] at h; cases h
      | some f' =>
        rw [hm] at h
        simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl, rfl, rfl⟩ := h
        simp only [Bool.and_eq_true] at hreq
        have hnode : (forwardNode op [] p ctx).rule (vs.map (·.1)) = some f' := by
          simp only [forwardNode, hf, hreq.1, if_true, hm]
        exact ⟨forwardNode_localSound hr hfwd [] (vs.map (·.1)) f' hnode (forall₂_map_fst hvs),
          hdel vs hvs _ _ _ de hd⟩

/-- From a sum of terms to any exponent above all of them. -/
theorem upper_of_upperSum_le (hr : ∀ a, 0 ≤ r a) {q : ℝ → ℝ} {ts : List Exp} {m : Exp}
    (h : UpperSum A r q ts) (hle : ∀ t ∈ ts, ∀ x, get t x ≤ get m x) : Upper A r q m := by
  obtain ⟨C, hC⟩ := h
  refine ⟨max C 0 * ts.length, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have hle' : (ts.map fun t => N ^ (2 * val A r t)).sum ≤ ts.length * N ^ (2 * val A r m) := by
    have : ∀ x ∈ ts.map (fun t => N ^ (2 * val A r t)), x ≤ N ^ (2 * val A r m) := by
      intro x hx
      obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hx
      exact Real.rpow_le_rpow_of_exponent_le hN (by linarith [val_mono A r hr (hle t ht)])
    simpa using List.sum_le_length_nsmul _ _ this
  have hsum0 : 0 ≤ (ts.map fun t => N ^ (2 * val A r t)).sum := List.sum_nonneg fun x hx => by
    obtain ⟨u, _, rfl⟩ := List.mem_map.mp hx
    exact Real.rpow_nonneg hN0.le _
  calc q N ≤ C * (ts.map fun t => N ^ (2 * val A r t)).sum := hC N hN
    _ ≤ max C 0 * (ts.map fun t => N ^ (2 * val A r t)).sum := mul_le_mul_of_nonneg_right (le_max_left _ _) hsum0
    _ ≤ max C 0 * (ts.length * N ^ (2 * val A r m)) := mul_le_mul_of_nonneg_left hle' (le_max_right _ _)
    _ = max C 0 * ts.length * N ^ (2 * val A r m) := by ring

/-- What a stream op's output needs: its own change per channel (`qv`, from its per-op delta theorem, `DeltaHyp`),
    and the stream's real change, all of it carried in the "prop" channel (none in shared / local), at most a constant
    times the sum of those channels (the stream's input change plus the blocks' branch changes over depth). -/
def StreamHyp (A : Finset String) (r : String → ℝ) (o : GOp) (qIn : List ChangeQ) (qOut : ChangeQ) : Prop :=
  ∃ (qv : ChangeQ) (K : ℝ), DeltaHyp A r o.op o.p o.ctx qIn qv ∧
    Nonneg qv.2.1 ∧ Nonneg qv.2.2.1 ∧ Nonneg qv.2.2.2 ∧ Nonneg qOut.2.2.2 ∧
    (∀ N : ℝ, 1 ≤ N → qOut.2.1 N = 0 ∧ qOut.2.2.1 N = 0) ∧
    ∀ N : ℝ, 1 ≤ N → qOut.2.2.2 N ≤ K * (qv.2.1 N + qv.2.2.1 N + qv.2.2.2 N)

/-- The per-op hypotheses of one op of a graph: its forward claim (`FwdHyp`) and its change claims (`DeltaHyp` for
    an ordinary op, `StreamHyp` for a stream op). -/
def NodeHyp (A : Finset String) (r : String → ℝ) (o : GOp) (qIn : List ChangeQ) (qOut : ChangeQ) : Prop :=
  FwdHyp A r o.op o.p o.ctx (qIn.map (·.1)) qOut.1 ∧
  match o.stream with
  | none => DeltaHyp A r o.op o.p o.ctx qIn qOut ∧ Nonneg qOut.2.1 ∧ Nonneg qOut.2.2.1 ∧ Nonneg qOut.2.2.2
  | some _ => StreamHyp A r o qIn qOut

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
      obtain ⟨vs, f, tS, tL, tP, hm, hn, hcase⟩ := sweepOp_ok hst
      have hvs := mapM_getElem_forall₂V (ChangeR A r) env q henv o.inputs vs hm
      have hN := hnode 0 (by simp)
      simp only [List.getElem_cons_zero, add_zero] at hN
      obtain ⟨hF, hrest⟩ := hN
      have hnew : ∃ v, env' = env ++ [v] ∧ ChangeR A r (q env.length) v := by
        cases hs : o.stream with
        | none =>
          rw [hs] at hcase hrest
          dsimp only at hcase hrest
          obtain ⟨hD, n1, n2, n3⟩ := hrest
          obtain ⟨hF', hS, hL, hP⟩ := nodeRun_sound hr hF (deltaHyp_sound hr hD) hn hvs
          exact ⟨_, (Prod.mk.inj hcase).1, hF', optScale_of_upperSum hr hS n1, optScale_of_upperSum hr hL n2,
            optScale_of_upperSum hr hP n3⟩
        | some s =>
          rw [hs] at hcase hrest
          dsimp only at hcase hrest
          obtain ⟨qv, K, hD, n1, n2, n3, nP, hzero, hprop⟩ := hrest
          obtain ⟨hF', hS, hL, hP⟩ := nodeRun_sound hr hF (deltaHyp_sound hr hD) hn hvs
          obtain ⟨henv', hU'⟩ := Prod.mk.inj hcase
          refine ⟨_, henv', hF', fun N hN => (hzero N hN).1, fun N hN => (hzero N hN).2, ?_⟩
          -- the stream's value at the fixed point is above every term of this op
          obtain ⟨b, hb, hub⟩ := hgrow s (maxList (tS ++ (tL ++ (tP ++ (((S.find s).getD none).toList ++
            ((U.find s).getD none).toList))))) (by rw [hU', find_set]; simp)
          have hsum : UpperSum A r (q env.length).2.2.2 (tS ++ tL ++ tP) :=
            upperSum_of_le (upperSum_append (upperSum_append hS hL (fun N _ => le_refl _)) hP
              (fun N _ => le_refl _)) K hprop (fun N hN => by
                have := n1 N hN; have := n2 N hN; have := n3 N hN; positivity)
          have hterms : ∀ t ∈ tS ++ tL ++ tP, ∃ m, b = some m ∧ ∀ x, get t x ≤ get m x := by
            intro t ht
            obtain ⟨mu, hmu, hle⟩ := le_maxList_some (t := t)
              (ts := tS ++ (tL ++ (tP ++ (((S.find s).getD none).toList ++ ((U.find s).getD none).toList))))
              (by simp only [List.mem_append] at ht ⊢; tauto)
            rw [hmu] at hub
            cases b with
            | none => exact hub.elim
            | some m => exact ⟨m, rfl, fun x => le_trans (hle x) (hub x)⟩
          simp only [hb]
          cases b with
          | none =>
            have hnil : tS ++ tL ++ tP = [] := by
              cases hl : tS ++ tL ++ tP with
              | nil => rfl
              | cons t ts =>
                obtain ⟨m, hm, -⟩ := hterms t (by rw [hl]; exact List.mem_cons_self)
                cases hm
            rw [hnil] at hsum
            obtain ⟨C, hC⟩ := hsum
            intro N hN
            have := hC N hN
            simp only [List.map_nil, List.sum_nil, mul_zero] at this
            exact le_antisymm this (nP N hN)
          | some m =>
            refine upper_of_upperSum_le hr hsum fun t ht => ?_
            obtain ⟨m', hm', hle⟩ := hterms t ht
            cases hm'
            exact hle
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
    (hin : ∀ i, i < nIn → ChangeR A r (q i) (Exp.one, none, none, none))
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
    (hx : ChangeR A r (q 0) (Exp.one, none, none, none))
    (hnode : ∀ j (hj : j < Mlp2.ops.length), NodeHyp A r Mlp2.ops[j] (Mlp2.ops[j].inputs.map q) (q (1 + j))) :
    ∀ i (hi : i < vals.length), ChangeR A r (q i) vals[i] :=
  (evaluate_sound hr q Mlp2.ops 1 vals S k h (fun i hi => by
    have hi0 : i = 0 := by omega
    subst hi0
    exact hx) hnode).1

end TensorEngine.Rules
