/- Runs past a violated requirement. A rule records the conditions its claim needs (`ctx.require_le`: a bounded
   activation's or a softmax's input O(1), a residual stack within its depth bound); solve's evaluation records a
   violated one as an issue and goes on (the lax run, `strict = false`), while the soundness theorems of Sweep.lean
   are about strict runs. What holds for a lax run:

   * `nodeRun_strict_of_lax`: an op whose checks hold on its computed inputs gives the same value in both runs.
   * `sweep_lax_sound_upto` / `evaluate_lax_sound_upto`: the bounds still hold on every tensor of a set G closed
     under inputs and under stream membership (an op of G on a stream: all the stream's ops in G) whose ops' checks
     hold: given the per-op claims there, the computed values bound the real quantities, at the lax loop's fixed
     point. The proof needs only input closure (a stream op's value is the stream's fixed-point change, which
     dominates its own terms however the stream's other ops are evaluated); stream closure is required because a
     stream op's hypothesis (`StreamHyp`) is a claim about the whole stream's real change, false in general when
     another op of the same stream violates its requirement.
   * Downstream of a violation nothing can be said in general: `residual_violated_not_bound` is a residual
     stack whose depth bound is violated (branch multiplier depth^-1/4 over L = depth blocks): the rule's forward value
     is the stream's (Θ(1)) and the run records the violated check, but the real second moment, the stream's plus the
     L branches' (claims.RESIDUAL_FORWARD), grows like depth^1/2, so the computed value is not an upper bound. -/
import TensorEngine.Proofs.RuleCheck.Lower
import TensorEngine.Proofs.RuleCheck.Sizes

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- The op's requirement checks on its inputs' values, as the strict run makes them (true if a rule fails: then
    neither run gives a value). -/
def reqsHold (op : OpInfo) (p : Option ParamScales) (ctx : Ctx) (vs : List ChangeVal) : Bool :=
  match (forward op (vs.map (·.1)) p ctx).run {}, (deltaChannels op (vs.map (·.1)) (vs.map (·.2.1))
      (vs.map (·.2.2.1)) (vs.map (·.2.2.2)) p ctx).run {} with
  | .ok (_, fe), .ok (_, de) => fe.requires.all (fun b => b.1.le b.2) && de.requires.all (fun b => b.1.le b.2)
  | _, _ => true

/-- An op whose checks hold computes the same in the lax and the strict run. -/
theorem nodeRun_strict_of_lax {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {vs : List ChangeVal}
    {t : Exp × List Exp × List Exp × List Exp} (h : nodeRun false op p ctx vs = some t)
    (hreq : reqsHold op p ctx vs = true) : nodeRun true op p ctx vs = some t := by
  simp only [nodeRun] at h ⊢
  unfold reqsHold at hreq
  cases hf : (forward op (vs.map (·.1)) p ctx).run {} with
  | error e => rw [hf] at h; cases h
  | ok fr =>
    obtain ⟨fts, fe⟩ := fr
    cases hd : (deltaChannels op (vs.map (·.1)) (vs.map (·.2.1)) (vs.map (·.2.2.1)) (vs.map (·.2.2.2)) p
      ctx).run {} with
    | error e => rw [hf, hd] at h; cases h
    | ok dr =>
      obtain ⟨⟨tS, tL, tP⟩, de⟩ := dr
      simp only [hf, hd, Bool.not_false, Bool.true_or, if_true] at h hreq ⊢
      simp only [Bool.not_true, Bool.false_or, hreq, if_true]
      exact h

/-- The inputs read from the values so far are those read from the final values (the sweep only appends). -/
theorem mapM_getElem_prefix {V : Type} {env vals : List V} (hpre : env <+: vals) :
    ∀ (ins : List Nat) (ws : List V), ins.mapM (env[·]?) = some ws → ins.mapM (vals[·]?) = some ws := by
  intro ins
  induction ins with
  | nil => intro ws hw; simpa using hw
  | cons i ins ihi =>
    intro ws hw
    simp only [List.mapM_cons, Option.bind_eq_bind] at hw ⊢
    cases hi : env[i]? with
    | none => simp [hi] at hw
    | some v =>
      cases hrest : ins.mapM (env[·]?) with
      | none => simp [hi, hrest] at hw
      | some ws' =>
        simp [hi, hrest] at hw
        subst hw
        obtain ⟨t, ht⟩ := hpre
        have hlt := (List.getElem?_eq_some_iff.mp hi).1
        have e1 : vals[i]? = some v := by rw [← ht, List.getElem?_append_left hlt, hi]
        rw [e1]
        simp [ihi ws' hrest]

/-- Reading the inputs of an op whose inputs are all good, from values that are sound on the good tensors. -/
theorem mapM_getElem_forall₂_good {V Q : Type} (R : Q → V → Prop) (G : Nat → Bool) (env : List V) (q : Nat → Q)
    (henv : ∀ i (hi : i < env.length), G i = true → R (q i) env[i]) :
    ∀ (ins : List Nat) (vs : List V), (∀ i ∈ ins, G i = true) → ins.mapM (env[·]?) = some vs →
      List.Forall₂ R (ins.map q) vs := by
  intro ins
  induction ins with
  | nil => intro vs _ h; simp at h; subst h; exact List.Forall₂.nil
  | cons i ins ih =>
    intro vs hG h
    simp only [List.mapM_cons, Option.bind_eq_bind] at h
    cases hi : env[i]? with
    | none => simp [hi] at h
    | some v =>
      cases hrest : ins.mapM (env[·]?) with
      | none => simp [hi, hrest] at h
      | some vs' =>
        simp [hi, hrest] at h
        subst h
        obtain ⟨hlt, rfl⟩ := List.getElem?_eq_some_iff.mp hi
        exact List.Forall₂.cons (henv i hlt (hG i List.mem_cons_self))
          (ih vs' (fun j hj => hG j (List.mem_cons_of_mem _ hj)) hrest)

/-- The induction of `sweep_lax_sound_upto`: `fold_sound` for the lax sweep, on a set G of tensors closed under
    inputs whose ops' checks hold. -/
theorem fold_lax_sound (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ) (S : Streams) (G : Nat → Bool) :
    ∀ (rest : List GOp) (env : List ChangeVal) (U : Streams) (vals : List ChangeVal),
      rest.foldlM (sweepOp false S) (env, U) = some (vals, S) →
      (∀ i (hi : i < env.length), G i = true → ChangeR A r (q i) env[i]) →
      (∀ k (hk : k < rest.length), G (env.length + k) = true →
        (∀ i ∈ rest[k].inputs, G i = true) ∧
        NodeHyp A r rest[k] (rest[k].inputs.map q) (q (env.length + k)) ∧
        ∀ vs, rest[k].inputs.mapM (vals[·]?) = some vs → reqsHold rest[k].op rest[k].p rest[k].ctx vs = true) →
      ∀ i (hi : i < vals.length), G i = true → ChangeR A r (q i) vals[i] := by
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
    cases hst : sweepOp false S (env, U) o with
    | none => simp [hst] at h
    | some st =>
      obtain ⟨env', U'⟩ := st
      simp only [hst, Option.bind_eq_bind, Option.bind_some] at h
      have hgrow := fold_grows false S rest env' U' vals S h
      obtain ⟨vs, f, tS, tL, tP, hm, hn, hcase⟩ := sweepOp_ok hst
      have hnew : ∃ v, env' = env ++ [v] ∧ (G env.length = true → ChangeR A r (q env.length) v) := by
        cases hs : o.stream with
        | none =>
          rw [hs] at hcase
          dsimp only at hcase
          refine ⟨_, (Prod.mk.inj hcase).1, fun hG => ?_⟩
          obtain ⟨hins, hN, hreq⟩ := hnode 0 (by simp) (by simpa using hG)
          simp only [List.getElem_cons_zero, add_zero] at hins hN hreq
          have hpre : env <+: vals := (List.prefix_append env _).trans
            (fold_prefix false S rest _ U' vals S (by rw [(Prod.mk.inj hcase).1] at h; exact h))
          have hn' := nodeRun_strict_of_lax hn (hreq vs (mapM_getElem_prefix hpre _ _ hm))
          have hvs := mapM_getElem_forall₂_good (ChangeR A r) G env q henv o.inputs vs hins hm
          obtain ⟨hF, hrest⟩ := hN
          rw [hs] at hrest
          dsimp only at hrest
          obtain ⟨hD, n1, n2, n3⟩ := hrest
          obtain ⟨hF', hS, hL, hP⟩ := nodeRun_sound hr hF (deltaHyp_sound hr hD) hn' hvs
          exact ⟨hF', optScale_of_upperSum hr hS n1, optScale_of_upperSum hr hL n2, optScale_of_upperSum hr hP n3⟩
        | some s =>
          rw [hs] at hcase
          dsimp only at hcase
          obtain ⟨henv', hU'⟩ := Prod.mk.inj hcase
          refine ⟨_, henv', fun hG => ?_⟩
          obtain ⟨hins, hN, hreq⟩ := hnode 0 (by simp) (by simpa using hG)
          simp only [List.getElem_cons_zero, add_zero] at hins hN hreq
          have hpre : env <+: vals := (List.prefix_append env _).trans
            (fold_prefix false S rest _ U' vals S (by rw [henv'] at h; exact h))
          have hn' := nodeRun_strict_of_lax hn (hreq vs (mapM_getElem_prefix hpre _ _ hm))
          have hvs := mapM_getElem_forall₂_good (ChangeR A r) G env q henv o.inputs vs hins hm
          obtain ⟨hF, hrest⟩ := hN
          rw [hs] at hrest
          dsimp only at hrest
          obtain ⟨qv, K, hD, n1, n2, n3, nP, hzero, hprop⟩ := hrest
          obtain ⟨hF', hS, hL, hP⟩ := nodeRun_sound hr hF (deltaHyp_sound hr hD) hn' hvs
          refine ⟨hF', fun N hN => (hzero N hN).1, fun N hN => (hzero N hN).2, ?_⟩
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
      · intro i hi hG
        simp only [List.length_append, List.length_singleton] at hi
        by_cases hlt : i < env.length
        · rw [List.getElem_append_left hlt]; exact henv i hlt hG
        · have hi' : i = env.length := by omega
          subst hi'
          simpa using hv hG
      · intro k hk hG
        have := hnode (k + 1) (by simp; omega)
          (by simpa [List.length_append, Nat.add_assoc, Nat.add_comm 1 k] using hG)
        simp only [List.getElem_cons_succ] at this
        simpa [List.length_append, Nat.add_assoc, Nat.add_comm 1 k] using this

/-- **Soundness past violated requirements, at the lax loop's fixed point.** If the lax sweep (solve's: violated
    checks recorded, not stopping) from the streams `S` gives back `S`, then on every tensor of a set G closed under
    inputs (the inputs of an op whose output is in G are in G) and under stream membership (`_hstream`: not used by the
    proof; it keeps the stream ops' hypotheses meaningful, see the module docstring) whose ops' requirement checks hold
    on their computed inputs, the computed values bound the real quantities, given the inputs' scales there and those
    ops' per-op claims; ops outside G (a violated check, or one upstream) may do anything. -/
theorem sweep_lax_sound_upto (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ) (ops : List GOp) (env vals : List ChangeVal)
    (S : Streams) (G : Nat → Bool) (h : sweep false ops env S = some (vals, S))
    (henv : ∀ i (hi : i < env.length), G i = true → ChangeR A r (q i) env[i])
    (hnode : ∀ k (hk : k < ops.length), G (env.length + k) = true →
      (∀ i ∈ ops[k].inputs, G i = true) ∧ NodeHyp A r ops[k] (ops[k].inputs.map q) (q (env.length + k)) ∧
      ∀ vs, ops[k].inputs.mapM (vals[·]?) = some vs → reqsHold ops[k].op ops[k].p ops[k].ctx vs = true)
    (_hstream : ∀ j (hj : j < ops.length) k (hk : k < ops.length) (s : String), G (env.length + j) = true →
      ops[j].stream = some s → ops[k].stream = some s → G (env.length + k) = true) :
    ∀ i (hi : i < vals.length), G i = true → ChangeR A r (q i) vals[i] :=
  fold_lax_sound hr q S G ops env S vals h henv hnode

/-- **`evaluate`'s lax propagation past violated requirements.** solve's own loop (`evaluateStreams false`, 20
    sweeps), in a run where it reports convergence: every tensor of a set G closed under inputs and stream membership
    whose ops' checks hold is soundly bounded, given the per-op claims there and the graph inputs' scales. -/
theorem evaluate_lax_sound_upto (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ) (ops : List GOp) (nIn : Nat)
    (vals : List ChangeVal) (S : Streams) (k : Nat) (G : Nat → Bool)
    (h : evaluateStreams false ops (inputVals nIn) MAX_STREAM_ITERATIONS [] 0 = some (vals, S, true, k))
    (hin : ∀ i, i < nIn → G i = true → ChangeR A r (q i) (Exp.one, none, none, none))
    (hnode : ∀ j (hj : j < ops.length), G (nIn + j) = true →
      (∀ i ∈ ops[j].inputs, G i = true) ∧ NodeHyp A r ops[j] (ops[j].inputs.map q) (q (nIn + j)) ∧
      ∀ vs, ops[j].inputs.mapM (vals[·]?) = some vs → reqsHold ops[j].op ops[j].p ops[j].ctx vs = true)
    (hstream : ∀ j (hj : j < ops.length) k (hk : k < ops.length) (s : String), G (nIn + j) = true →
      ops[j].stream = some s → ops[k].stream = some s → G (nIn + k) = true) :
    ∀ i (hi : i < vals.length), G i = true → ChangeR A r (q i) vals[i] := by
  obtain ⟨hfix, -⟩ := evaluateStreams_fixed false ops (inputVals nIn) _ [] 0 vals S k h
  refine sweep_lax_sound_upto hr q ops (inputVals nIn) vals S G hfix (fun i hi hG => ?_) (fun j hj hG => ?_)
    (fun j hj k hk s hG => by simpa [inputVals] using hstream j hj k hk s (by simpa [inputVals] using hG))
  · simp only [inputVals, List.length_replicate] at hi
    simpa [inputVals] using hin i hi hG
  · simpa [inputVals] using hnode j hj (by simpa [inputVals] using hG)

/-! ### downstream of a violation: no bound in general -/

/-- A residual stack over L = depth blocks with branch multiplier depth^-1/4 (α = 1/4 < 1/2): its depth bound
    (claims.RESIDUAL_DEPTH_BOUND: factor + depth/2 + branch ≤ stream) is violated for Θ(1) stream and branch. -/
def violatedResidual : OpInfo :=
  { kind := "residual", fn := "-", normKind := "-", depth := some [("depth", 1)], dilution := some Exp.one,
    inputSizes := [[("width", 1)], [("width", 1)]], outputSize := [("width", 1)], outputName := "res" }

def violatedCtx : Ctx := { factor := some [("depth", -1/4)], exact := some Exp.one }

instance decEqExpPairV : DecidableEq (Exp × Exp) := @instDecidableEqProd _ _ inferInstance inferInstance
instance decEqViolated : DecidableEq (Option (List Exp × List (Exp × Exp))) :=
  @Option.instDecidableEq _ (@instDecidableEqProd _ _ (@instDecidableEqList _ inferInstance)
    (@instDecidableEqList _ decEqExpPairV))

/-- The rule's forward run on Θ(1) stream and branch: the value Θ(1) (the stream's term), with the depth bound's check
    recorded (gap depth^1/4 ≤ 1) ... -/
theorem violatedResidual_forward :
    ((forward violatedResidual [one, one] none violatedCtx).run {}).toOption.map (fun r => (r.1, r.2.requires)) =
      some ([one], [([("depth", 1/4)], one)]) := by
  decide +kernel

/-- ... and violated. -/
theorem violatedResidual_check : Exp.le [("depth", (1/4 : Rat))] Exp.one = false := by
  decide +kernel

/-- **Downstream of a violated requirement the value is not a bound.** For the residual above, the real second moment
    (claims.RESIDUAL_FORWARD's identity: the stream's plus the L blocks', L of order at least N^(r depth) (`SizeLower`, an
    integer count), through the multiplier
    k² = N^(-r depth / 2), stream and branch at unit scale) is not O(1) along any ray on which depth grows
    (r depth > 0, depth ∈ A), while the rule's value is Θ(1) (`violatedResidual_forward`, `violatedResidual_check`). -/
theorem residual_violated_forward_not_upper (hdA : "depth" ∈ A) (hd : 0 < r "depth")
    (qz kk : ℝ → ℝ) (L : ℝ → ℕ) (hkk : ∀ N : ℝ, 1 ≤ N → kk N = N ^ (2 * val A r [("depth", -1/4)]))
    (hL : SizeLower A r L [("depth", 1)])
    (hid : ∀ N : ℝ, 1 ≤ N → qz N = 1 + (L N : ℝ) * kk N * 1) : ¬ Upper A r qz one := by
  have vd : ∀ q : Rat, val A r [("depth", q)] = (q : ℝ) * r "depth" := by
    intro q
    unfold val
    rw [Finset.sum_eq_single "depth"]
    · have hg : Exp.get [("depth", q)] "depth" = q := rfl
      rw [hg]
    · intro b _ hb
      have hb' : ("depth" == b) = false := by rw [beq_eq_false_iff_ne]; exact fun h => hb h.symm
      have hg : Exp.get [("depth", q)] b = 0 := by
        unfold Exp.get
        simp only [List.find?_cons, hb', List.find?_nil]
      rw [hg]
      simp
    · intro h; exact absurd hdA h
  rintro ⟨C, hC⟩
  obtain ⟨c, hc, hLc⟩ := hL
  -- along the ray, qz N ≥ 1 + c N^(r/2) exceeds every constant
  set e : ℝ := r "depth" / 2 with he
  have he0 : 0 < e := by rw [he]; linarith
  obtain ⟨N, hN1, hNC⟩ : ∃ N : ℝ, 1 ≤ N ∧ C < c * N ^ e := by
    refine ⟨max 1 (((|C| + 1) / c) ^ (1 / e)), le_max_left _ _, ?_⟩
    have hb : 0 < (|C| + 1) / c := by positivity
    calc C < |C| + 1 := by linarith [le_abs_self C]
      _ = c * (((|C| + 1) / c) ^ (1 / e)) ^ e := by
          rw [← Real.rpow_mul hb.le, one_div, inv_mul_cancel₀ he0.ne', Real.rpow_one]
          field_simp
      _ ≤ c * (max 1 (((|C| + 1) / c) ^ (1 / e))) ^ e :=
          mul_le_mul_of_nonneg_left (Real.rpow_le_rpow (Real.rpow_nonneg hb.le _) (le_max_right _ _) he0.le) hc.le
  have h1 := hC N hN1
  have hLN := hLc N hN1
  rw [hid N hN1, hkk N hN1, vd] at h1
  rw [vd] at hLN
  simp only [val_one, mul_zero, Real.rpow_zero, mul_one] at h1
  have hN0 : 0 < N := by linarith
  have hk0 : 0 ≤ N ^ (2 * (((-1/4 : Rat) : ℝ) * r "depth")) := Real.rpow_nonneg hN0.le _
  have : N ^ ((1 : Rat) * r "depth" : ℝ) * N ^ (2 * (((-1/4 : Rat) : ℝ) * r "depth")) = N ^ e := by
    rw [← Real.rpow_add hN0, he]
    congr 1
    push_cast
    ring
  have h2 := mul_le_mul_of_nonneg_right hLN hk0
  have h3 : c * N ^ ((1 : Rat) * r "depth" : ℝ) * N ^ (2 * (((-1/4 : Rat) : ℝ) * r "depth")) = c * N ^ e := by
    rw [mul_assoc, this]
  linarith

/-- **Downstream of a violated requirement the model's value is not a bound** (the model's run and the real
    quantity together): the rule's forward run on the violating residual (Θ(1) stream and branch, multiplier
    depth^-1/4 over L = depth blocks) records the depth bound's check, which fails, and its value m (the stream's,
    Θ(1)) does not bound the real second moment of claims.RESIDUAL_FORWARD's identity along any ray on which depth
    grows. -/
theorem residual_violated_not_bound (hdA : "depth" ∈ A) (hd : 0 < r "depth")
    (qz kk : ℝ → ℝ) (L : ℝ → ℕ) (hkk : ∀ N : ℝ, 1 ≤ N → kk N = N ^ (2 * val A r [("depth", -1/4)]))
    (hL : SizeLower A r L [("depth", 1)])
    (hid : ∀ N : ℝ, 1 ≤ N → qz N = 1 + (L N : ℝ) * kk N * 1) :
    ∃ ts eff, (forward violatedResidual [one, one] none violatedCtx).run {} = .ok (ts, eff) ∧
      eff.requires = [([("depth", 1/4)], one)] ∧ Exp.le [("depth", (1/4 : Rat))] Exp.one = false ∧
      ∀ m, maxList ts = some m → ¬ Upper A r qz m := by
  have hrun := violatedResidual_forward
  cases hf : (forward violatedResidual [one, one] none violatedCtx).run {} with
  | error e => rw [hf] at hrun; cases hrun
  | ok res =>
    obtain ⟨ts, eff⟩ := res
    rw [hf] at hrun
    simp only [Except.toOption, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hrun
    obtain ⟨rfl, hreq⟩ := hrun
    refine ⟨[one], eff, rfl, hreq, violatedResidual_check, fun m hm => ?_⟩
    simp only [maxList, List.foldl_nil, Option.some.injEq] at hm
    subst hm
    exact residual_violated_forward_not_upper hdA hd qz kk L hkk hL hid

end TensorEngine.Rules
