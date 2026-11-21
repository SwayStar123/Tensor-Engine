/- The generated rules' named parts (`Rules/Gen.lean`), evaluated: the per-op theorems state their results through these
   specifications (the fans a linear use reads, a norm's output scale, a residual branch's multiplier), and each
   lemma here shows the generated expression computes exactly that. The definitions are specifications for the proofs,
   not part of the model: the model runs `Gen.*` (`Rules/Model.lean`). -/
import TensorEngine.Proofs.RuleCheck.Exp
import TensorEngine.Proofs.RuleCheck.ModelSpec
import TensorEngine.Rules.Gen

namespace TensorEngine.Rules

open Claims

/-- claims.LINEAR_LOOKUP's `fan_in` constant: the exponent of the number of nonzero terms of a lookup's sum. -/
def lookupFanIn : Rat := ((LINEAR_LOOKUP.constants.find? (·.1 == "fan_in")).map (·.2)).getD 0

/-- `primitives.linear.read_fans`: (fan_in, fan_out) as used (`Graph.fans`), with a lookup's (a one-hot graph input's)
    fan-in replaced by the one nonzero term of its sum. -/
def fans (op : OpInfo) : Exp × Exp :=
  let (fi, fo) := if op.transpose then (op.paramFanOut, op.paramFanIn) else (op.paramFanIn, op.paramFanOut)
  if op.selects then (fi.smul lookupFanIn, fo) else (fi, fo)

/-- A matrix use not under a route (`support_over` absent). A routed use's change splits by coherence into the shared
    and local channels (`primitives.linear.SPLIT_DELTA`); only those two channels' routed soundness is open. -/
def Plain (op : OpInfo) : Prop := op.supportOver = none

/-- A routed use carries its active support (`Graph.route` sets both fields). -/
def ValidRouteSupport (op : OpInfo) : Prop := op.supportOver = none ∨ op.support.isSome = true

@[simp] theorem validRouteSupport_of_plain (op : OpInfo) (h : op.supportOver = none) : ValidRouteSupport op := .inl h

@[simp] theorem readSupportOver_of_valid (op : OpInfo) (h : ValidRouteSupport op) :
    op.readSupportOver = pure op.supportOver.toList := by
  cases ho : op.supportOver <;> cases hs : op.support <;> simp_all [ValidRouteSupport, OpInfo.readSupportOver]

/-- `Gen.linearDelta` reads a plain use or a valid routed use in prop / prop_grown unsplit. -/
def Unsplit (op : OpInfo) (ctx : Ctx) : Prop :=
  Plain op ∨ (ctx.channel ≠ "shared" ∧ ctx.channel ≠ "local" ∧ ValidRouteSupport op)

/-- `primitives.norm.L2_SHIFT`: a unit-L2 norm over D entries makes each entry D^-1/2 (unit-RMS: 1). -/
def l2Shift (op : OpInfo) : RuleM Exp := do
  if op.normKind == "l2" then
    match ← L2_NORM_OUTPUT.exponent [("gain", Exp.one), ("size", ← need op.over "attrs[over]")] with
    | [s] => return s
    | _ => throw "l2 shift: not one term"
  return Exp.one

/-- `primitives.norm.OUTPUT`: its gain's scale (claims.RMS_NORM_OUTPUT), then the unit-L2 conversion. -/
def normOutput (op : OpInfo) (p : Option ParamScales) : RuleM Exp := do
  let gain ← match p with
    | some p => need p.sigma "the norm gain's sigma"
    | none => pure Exp.one
  match ← RMS_NORM_OUTPUT.exponent [("gain", gain)] with
  | [out] => return out.add (← l2Shift op)
  | _ => throw "norm output: not one term"

/-- `primitives.residual.BRANCH_FACTOR`: the fixed / free factor, times a normalised residual's learned step. -/
def residualFactor (op : OpInfo) (p : Option ParamScales) (factor : Exp) : RuleM Exp := do
  if op.normalized then
    let p ← need p "op.param"
    return factor.add (← need p.sigma "the step's sigma")
  return factor

/-- A proof-side restatement of the generated rule `primitives.concat.FORWARD` on parts each present or absent (its
    change rule reads the changes): each present part contributes claims.CONCAT_FORWARD's term at the dominant input
    size, which is computed only if a part is present (`concat_forward_eq`, `concat_delta_eq` in `Concat.lean`). -/
def concat (op : OpInfo) (parts : List (Option Exp)) : RuleM (List Exp) := do
  let present := (parts.zip op.inputSizes).filterMap fun (part, size) => part.map fun x => (x, size)
  if present.isEmpty then return []
  let total ← dominantInputSize op
  let terms ← present.mapM fun (x, size) =>
    CONCAT_FORWARD.present [("a", some x), ("size_a", some size), ("total", some total)]
  return terms.flatten

/-! Evaluating a generated rule is unfolding: `simp` runs the rule sets through `eval`, stopping at the named parts,
    which the lemmas below evaluate. -/
attribute [simp] RuleSet.runForward RuleSet.runDelta RuleSet.runBackward RuleSet.runParamActivation eval evalArgs
  holds evalCase evalParts Env.var Env.attr Env.str Env.flag Expr.readsRank claimTerms claimComponents presentEach combinations requireAll emitAll
  actOn actingRoutes route Gen.linearForward
  Gen.linearDelta Gen.linearBackward Gen.linearParamActivation Gen.lerpToEnd
  Gen.groupedMembers Gen.groupedActive Gen.groupedBroadcastBackward Gen.softmaxVisible List.lookup

/-- A kind's entry in a dispatch table (`Gen.forwardTable`, ...). -/
theorem lookup_mem {β : Type} : ∀ {l : List (String × β)} {k : String} {v : β}, l.lookup k = some v → (k, v) ∈ l
  | [], _, _, h => by simp [List.lookup] at h
  | (k', v') :: l, k, v, h => by
    simp only [List.lookup] at h
    split at h
    · rename_i hk
      cases h
      simp at hk
      simp [hk]
    · exact List.mem_cons_of_mem _ (lookup_mem h)

@[simp] theorem oneTerm_singleton (e : Exp) : oneTerm [e] = pure e := rfl

@[simp] theorem map_throw {α β : Type} (f : α → β) (e : String) : (f <$> (throw e : RuleM α)) = throw e := rfl

@[simp] theorem throw_bind {α β : Type} (f : α → RuleM β) (e : String) : ((throw e : RuleM α) >>= f) = throw e := rfl

@[simp] theorem lift_pure {α : Type} (x : α) : (StateT.lift (pure x : Except String α) : RuleM α) = pure x := rfl

@[simp] theorem optTerm_toList (o : Option Exp) : optTerm o.toList = pure o := by cases o <;> rfl

theorem filterMap_some_pairs (e : List (String × Exp)) :
    (e.map fun (n, v) => (n, some v)).filterMap (fun (n, v) => v.map fun x => (n, x)) = e := by
  induction e with
  | nil => rfl
  | cons a e ih => simp

/-- The combinations of arguments each absent or one term: the one environment of the present ones. -/
theorem combinations_opts : ∀ args : List (String × Option Exp),
    combinations (args.map fun a => (a.1, a.2.toList)) = [args.filterMap fun a => a.2.map fun x => (a.1, x)]
  | [] => rfl
  | (n, none) :: rest => by simp [combinations, combinations_opts rest]
  | (n, some x) :: rest => by simp [combinations, combinations_opts rest]

/-- A `present` claim on arguments each absent or one term is the claim's `present` on them: the per-op theorems
    state a generated rule's claim this way (`rw [← claimTerms_opts]`, then unfold both sides). -/
theorem claimTerms_opts (c : Claim) (args : List (String × Option Exp)) :
    claimTerms c (args.map fun a => (a.1, a.2.toList)) true = c.present args := by
  rw [claimTerms, combinations_opts]
  simp only [List.foldlM_cons, List.foldlM_nil, ite_true, List.nil_append, bind_pure]
  have h := filterMap_some_pairs (args.filterMap fun a => a.2.map fun x => (a.1, x))
  unfold Claim.present
  simp only [h]

theorem eval_linearUsedFanIn (env : Env) :
    eval env Gen.linearUsedFanIn = pure [if env.op.transpose then env.op.paramFanOut else env.op.paramFanIn] := by
  cases h : env.op.transpose <;> simp [Gen.linearUsedFanIn, eval, holds, Env.flag, Env.var, h]

@[simp] theorem eval_linearFanIn (env : Env) : eval env Gen.linearFanIn = pure [(fans env.op).1] := by
  cases hs : env.op.selects <;> cases ht : env.op.transpose <;>
    simp [Gen.linearFanIn, eval, holds, Env.flag, eval_linearUsedFanIn, hs, ht, fans, Claim.value,
      lookupFanIn, LINEAR_LOOKUP]

@[simp] theorem eval_linearFanOut (env : Env) : eval env Gen.linearFanOut = pure [(fans env.op).2] := by
  cases hs : env.op.selects <;> cases ht : env.op.transpose <;>
    simp [Gen.linearFanOut, eval, holds, Env.flag, Env.var, hs, ht, fans]

private theorem neg_one_ne_one : ¬ ((-1 : Rat) = 1) := by decide

@[simp] theorem eval_linearPositions (env : Env) (hv : ValidRouteSupport env.op) :
    eval env Gen.linearPositions = pure [positionsOf env.op] := by
  cases ha : env.op.actionPositions with
  | some p => simp [Gen.linearPositions, eval, Env.attr, ha, positionsOf]
  | none =>
    cases hs : env.op.support <;> cases ho : env.op.supportOver <;> cases hp : env.op.positions <;>
      simp_all [Gen.linearPositions, Gen.linearRoutedPositions, Gen.linearDensePositions, eval, Env.attr, Env.var,
        positionsOf, combinations, ValidRouteSupport, OpInfo.readSupportOver,
        ROUTED_EFFECTIVE_POSITIONS, Claim.exponent, Claim.termValue, Exp.maxList, neg_one_ne_one]

@[simp] theorem eval_linearBackwardPositions (env : Env) (hv : ValidRouteSupport env.op) :
    eval env Gen.linearBackwardPositions = pure [backwardPositionsOf env.op] := by
  cases ha : env.op.backwardActionPositions <;>
    simp [Gen.linearBackwardPositions, eval, Env.attr, ha, backwardPositionsOf, eval_linearPositions env hv]

@[simp] theorem updateGainsPart_whole (fi fo : Exp) (how : String) (positions : Exp) (rank : Option RankSetting) :
    updateGainsPart fi fo how positions rank "whole" = updateGains fi fo how positions rank := by
  simp [updateGainsPart]

@[simp] theorem propagationGainPart_whole (fi fo : Exp) (s : Option Exp) :
    propagationGainPart fi fo s "whole" = (do return [← propagationGain fi fo s]) := by
  simp [propagationGainPart]

/-- A sign update's coherent and own gains are the terms `t0` and `t1` of its whole gains `prune [t0, t1]`; any other
    structure's whole gains are its coherent part, with no own part. -/
theorem updateGainsPart_split {fi fo : Exp} {how : String} {positions : Exp} {rank : Option RankSetting} {gs : List Exp}
    (h : updateGains fi fo how positions rank = pure gs) :
    ∃ cgs ogs, updateGainsPart fi fo how positions rank "coherent" = pure cgs ∧
      updateGainsPart fi fo how positions rank "own" = pure ogs ∧
      ((cgs = gs ∧ ogs = []) ∨ ∃ t0 t1, cgs = [t0] ∧ ogs = [t1] ∧ gs = prune [t0, t1]) := by
  by_cases hs : how = "sign"
  · subst hs
    obtain ⟨t0, t1, hE⟩ : ∃ t0 t1, SIGN_UPDATE_COHERENCE.exponent [("fan_in", fi), ("positions", positions)] =
        pure [t0, t1] := ⟨_, _, by simp [Claim.exponent, SIGN_UPDATE_COHERENCE, Claim.termValue]; rfl⟩
    simp [updateGains, hE] at h
    refine ⟨[t0], [t1], ?_, ?_, Or.inr ⟨t0, t1, rfl, rfl, ?_⟩⟩
    · simp [updateGainsPart, hE]
    · simp [updateGainsPart, hE]
    · exact (Prod.mk.inj (Except.ok.inj (congrFun h {}))).1.symm
  · refine ⟨gs, [], ?_, ?_, Or.inl ⟨rfl, rfl⟩⟩
    · simp [updateGainsPart, hs, h]
    · simp [updateGainsPart, hs]

/-- Whenever a propagation gain is defined, its parts are tied to it: with no share it is the CLT part; with a share the
    built and CLT parts are single terms and the whole is their max (claims.PROPAGATION_SPLIT's two terms). Its
    consumer (`delta_linear_split_shared_run`) uses only that the parts are defined. -/
theorem propagationGainPart_split {fi fo : Exp} {share : Option Exp} {pg : Exp}
    (h : propagationGain fi fo share = pure pg) :
    (share = none ∧ propagationGainPart fi fo share "clt" = pure [pg]) ∨
    ∃ t b c, share = some t ∧ propagationGainPart fi fo share "built" = pure [b] ∧
      propagationGainPart fi fo share "clt" = pure [c] ∧ pg = Exp.max b c := by
  cases share with
  | none =>
    refine Or.inl ⟨rfl, ?_⟩
    have h' := (Prod.mk.inj (Except.ok.inj (congrFun h {}))).1
    simp [propagationGainPart, h']
  | some t =>
    refine Or.inr ⟨t, ?_⟩
    obtain ⟨b, c, hE⟩ : ∃ b c, PROPAGATION_SPLIT.exponent [("sigma", Exp.one), ("fan_in", fi), ("fan_out", fo),
        ("dx", Exp.one), ("factor", Exp.one), ("share", t)] = pure [b, c] := ⟨_, _, by
      simp [Claim.exponent, PROPAGATION_SPLIT, Claim.termValue]; rfl⟩
    refine ⟨b, c, rfl, ?_, ?_, ?_⟩
    · simp [propagationGainPart, hE]
    · simp [propagationGainPart, hE]
    · simp [propagationGain, hE, maxOf, Exp.maxList, need] at h
      exact (Prod.mk.inj (Except.ok.inj (congrFun h {}))).1.symm

def routedLinearRows (op : OpInfo) : Option Exp :=
  op.routedOutputSize.orElse fun _ => if op.routedGroup = 1 then op.supportOver else none

private def alignedRoutedShift (op : OpInfo) : RuleM (List Exp) := do
  let active ← oneTerm op.support.toList
  let rms := (routedLinearRows op).toList.map fun n => (n.sub active).smul (SPARSE_RMS.coef 0 "active")
  let positions ← need op.uses "hard position count (uses)"
  let counts ← claimTerms ROUTED_EFFECTIVE_POSITIONS
    [("positions", [positions]), ("top", op.support.toList), ("members", op.supportOver.toList)] false
  let mean ← claimTerms ROUTED_POSITION_MEAN [("hits", (Exp.maxList counts).toList), ("positions", [positions])] false
  return rms.flatMap fun x => mean.map x.add

private theorem eval_linearRoutedRows (env : Env) :
    eval env Gen.linearRoutedRows = pure (routedLinearRows env.op).toList := by
  cases hr : env.op.routedOutputSize <;> by_cases hg : env.op.routedGroup = 1 <;>
    simp [Gen.linearRoutedRows, eval, Env.var, routedLinearRows, Option.orElse, hr, hg]

private theorem eval_linearAlignedRoutedShift (env : Env) (hv : ValidRouteSupport env.op) :
    eval env Gen.linearAlignedRoutedShift = alignedRoutedShift env.op := by
  cases hr : routedLinearRows env.op <;> cases hp : env.op.uses <;>
    simp [Gen.linearAlignedRoutedShift, Gen.linearHardHits, Gen.linearHardPositions, eval, evalArgs,
      Env.attr, Env.var, eval_linearRoutedRows, alignedRoutedShift, need, hr, hp, readSupportOver_of_valid _ hv,
      bind_assoc]

/-- Flat routed maps read the selected rows. Aligned routed maps also read the fraction of positions hitting a row. -/
def selectedLinearGains (op : OpInfo) (how : String) (gains : RuleM (List Exp)) : RuleM (List Exp) :=
  if how = "flat" then
    match op.routedOutputSize with
    | some total => do
      let gs ← gains
      claimTerms SELECTED_RMS [("x", gs), ("total", [total]), ("active", op.support.toList)] false
    | none => gains
  else if how = "aligned" ∧ op.gradientLinear ∧ op.supportOver.isSome ∧ op.support.isSome ∧
      (routedLinearRows op).isSome then do
    let gs ← gains
    let shift ← alignedRoutedShift op
    return gs.flatMap fun g => shift.map g.add
  else gains

def linearUpdateGains (op : OpInfo) (how : String) (rank : Option RankSetting) : RuleM (List Exp) :=
  selectedLinearGains op how (updateGains (fans op).1 (fans op).2 how (positionsOf op) rank)

theorem linearUpdateGains_of_sign {op : OpInfo} {rank : Option RankSetting} :
    linearUpdateGains op "sign" rank = updateGains (fans op).1 (fans op).2 "sign" (positionsOf op) rank := by
  simp [linearUpdateGains, selectedLinearGains]

theorem linearUpdateGains_of_unrouted {op : OpInfo} {how : String} {rank : Option RankSetting}
    (h : routedLinearRows op = none) :
    linearUpdateGains op how rank = updateGains (fans op).1 (fans op).2 how (positionsOf op) rank := by
  have hr : op.routedOutputSize = none := by
    cases ho : op.routedOutputSize <;> simp_all [routedLinearRows, Option.orElse]
  by_cases hflat : how = "flat" <;> simp [linearUpdateGains, selectedLinearGains, hflat, h, hr]

private theorem selectedLinearGains_bind {α : Type} (op : OpInfo) (how : String) (m : RuleM α)
    (gains : α → RuleM (List Exp)) :
    selectedLinearGains op how (m >>= gains) = (m >>= fun a => selectedLinearGains op how (gains a)) := by
  by_cases hflat : how = "flat"
  · cases hr : op.routedOutputSize <;> simp [selectedLinearGains, hflat, hr, bind_assoc]
  · by_cases ha : how = "aligned" ∧ op.gradientLinear ∧ op.supportOver.isSome ∧ op.support.isSome ∧
        (routedLinearRows op).isSome <;>
      simp [selectedLinearGains, hflat, ha, bind_assoc]

private theorem eval_selectedLinearGains (env : Env) (gain : Expr) (hv : ValidRouteSupport env.op) :
    eval env (.ite (.and (.strIn (.var .structure) ["flat"]) (.not (.absent (.var .routedOutput))))
      (.claim SELECTED_RMS
        (.cons "x" gain (.cons "total" (.var .routedOutput) (.cons "active" (.attr .support) .nil))) false)
      (.ite (.and (.strIn (.var .structure) ["aligned"])
        (.and (.flag .gradientLinear)
          (.and (.and (.not (.absent (.var .supportOverSize))) (.not (.absent (.attr .support))))
            (.not (.absent Gen.linearRoutedRows)))))
        (.sum gain Gen.linearAlignedRoutedShift) gain)) = (do
        let how ← structureOf env.op env.ctx.assumptions
        selectedLinearGains env.op how (eval env gain)) := by
  simp only [eval, holds, Env.str, Env.var, Env.attr, Env.flag, evalArgs, eval_linearRoutedRows,
    eval_linearAlignedRoutedShift env hv, readSupportOver_of_valid _ hv, pure_bind, bind_assoc]
  cases hp : env.op.paramName with
  | none => simp [structureOf, hp, need]
  | some _ =>
    -- Both generated tests and the specification read the same structure.
    obtain ⟨how, hhow⟩ : ∃ how, structureOf env.op env.ctx.assumptions = pure how := by
      simp only [structureOf, hp, need, pure_bind]
      exact ⟨_, rfl⟩
    simp only [hhow, pure_bind]
    by_cases hflat : how = "flat"
    · subst how
      cases hr : env.op.routedOutputSize <;> simp [selectedLinearGains, hr]
    · by_cases ha : how = "aligned"
      · subst how
        cases hl : env.op.gradientLinear <;> simp [selectedLinearGains, *] <;>
          cases ho : env.op.supportOver <;> simp [*] <;>
          cases hs : env.op.support <;> simp [*] <;>
          cases hr : routedLinearRows env.op <;> simp [*]
      · simp [selectedLinearGains, hflat, ha]

/-- Whole update gains, with the routed adjustments of `selectedLinearGains`. -/
@[simp] theorem eval_linearGains (env : Env) (hv : ValidRouteSupport env.op) :
    eval env Gen.linearGains = (do
      let how ← structureOf env.op env.ctx.assumptions
      let rank ← rankOf env.op env.ctx.assumptions
      linearUpdateGains env.op how rank) := by
  rw [Gen.linearGains, eval_selectedLinearGains _ _ hv]
  cases hp : env.op.paramName <;>
    simp [linearUpdateGains, selectedLinearGains_bind, structureOf, hp, need, eval_linearPositions env hv]

@[simp] theorem eval_linearCoherentGains (env : Env) (hv : ValidRouteSupport env.op) :
    eval env Gen.linearCoherentGains = (do
      let how ← structureOf env.op env.ctx.assumptions
      let rank ← rankOf env.op env.ctx.assumptions
      selectedLinearGains env.op how
        (updateGainsPart (fans env.op).1 (fans env.op).2 how (positionsOf env.op) rank "coherent")) := by
  rw [Gen.linearCoherentGains, eval_selectedLinearGains _ _ hv]
  cases hp : env.op.paramName <;>
    simp [selectedLinearGains_bind, structureOf, hp, need, eval_linearPositions env hv]

/-- A sign gain still splits into its two unpruned terms. Other structures put the whole gain in the coherent part. -/
theorem linearUpdateGains_split {op : OpInfo} {how : String} {rank : Option RankSetting} {gs : List Exp}
    (h : linearUpdateGains op how rank = pure gs) :
    ∃ cgs ogs,
      selectedLinearGains op how (updateGainsPart (fans op).1 (fans op).2 how (positionsOf op) rank "coherent") =
        pure cgs ∧
      updateGainsPart (fans op).1 (fans op).2 how (positionsOf op) rank "own" = pure ogs ∧
      ((cgs = gs ∧ ogs = []) ∨ ∃ t0 t1, cgs = [t0] ∧ ogs = [t1] ∧ gs = prune [t0, t1]) := by
  by_cases hs : how = "sign"
  · subst how
    have h' : updateGains (fans op).1 (fans op).2 "sign" (positionsOf op) rank = pure gs := by
      simpa [linearUpdateGains, selectedLinearGains] using h
    obtain ⟨cgs, ogs, hc, ho, ht⟩ := updateGainsPart_split h'
    exact ⟨cgs, ogs, by simpa [selectedLinearGains] using hc, ho, ht⟩
  · exact ⟨gs, [], by simpa [linearUpdateGains, updateGainsPart, hs] using h,
      by simp [updateGainsPart, hs], Or.inl ⟨rfl, rfl⟩⟩

@[simp] theorem eval_normGain (env : Env) :
    eval env Gen.normGain = (do return [← match env.p with
      | some p => need p.sigma "the norm gain's sigma"
      | none => pure Exp.one]) := by
  cases hp : env.p with
  | none => simp [Gen.normGain, eval, holds, Env.flag, hp]
  | some p => cases hs : p.sigma <;> simp [Gen.normGain, eval, holds, Env.flag, Env.var, hp, hs, need]

@[simp] theorem eval_normL2Shift (env : Env) : eval env Gen.normL2Shift = (do return [← l2Shift env.op]) := by
  by_cases hl : env.op.normKind = "l2"
  · cases ho : env.op.over <;>
      simp [Gen.normL2Shift, eval, holds, Env.str, hl, ho, Env.var, evalArgs, claimTerms, combinations, l2Shift, need,
        L2_NORM_OUTPUT, Claim.exponent, Claim.termValue, nth]
  · simp [Gen.normL2Shift, eval, holds, Env.str, hl, l2Shift]

@[simp] theorem eval_normL2Length (env : Env) :
    eval env Gen.normL2Length = (do return [Exp.one.sub (← l2Shift env.op)]) := by
  simp [Gen.normL2Length, eval, oneTerm_singleton]

@[simp] theorem eval_normOutput (env : Env) : eval env Gen.normOutput = (do return [← normOutput env.op env.p]) := by
  cases hp : env.p with
  | none =>
    simp [Gen.normOutput, eval, eval_normGain, eval_normL2Shift, hp, evalArgs, claimTerms, combinations,
      normOutput, RMS_NORM_OUTPUT, Claim.exponent, Claim.termValue, nth, need]
  | some p =>
    cases hs : p.sigma <;>
      simp [Gen.normOutput, eval, eval_normGain, eval_normL2Shift, hp, hs, need, evalArgs, claimTerms, combinations,
        normOutput, RMS_NORM_OUTPUT, Claim.exponent, Claim.termValue, nth]

@[simp] theorem eval_residualBranchFactor (env : Env) (k : Exp) (hf : env.ctx.factor = some k) :
    eval env Gen.residualBranchFactor = (do return [← residualFactor env.op env.p k]) := by
  cases hn : env.op.normalized
  · simp [Gen.residualBranchFactor, eval, holds, Env.flag, Env.var, hn, hf, need, residualFactor]
  · cases hp : env.p with
    | none => simp [Gen.residualBranchFactor, eval, holds, Env.flag, Env.var, hn, hf, hp, need, residualFactor]
    | some p =>
      cases hs : p.sigma <;>
        simp [Gen.residualBranchFactor, eval, holds, Env.flag, Env.var, hn, hf, hp, hs, need, residualFactor]

/-- A list of `require_le(·, b)`: one recorded requirement per term. -/
theorem requireAll_run (b : Exp) (ts : List Exp) (s : Effects) :
    (requireAll b ts).run s = .ok (PUnit.unit, { requires := s.requires ++ ts.map (fun a => (a, b)), emits := s.emits }) := by
  induction ts generalizing s with
  | nil => cases s; simp [requireAll, StateT.run, pure, StateT.pure, Except.pure]
  | cons t ts ih =>
    simp only [requireAll, List.map_cons, StateT.run_bind]
    have : StateT.run (requireLe t b) s
      = Except.ok (PUnit.unit, { requires := s.requires ++ [(t, b)], emits := s.emits }) := rfl
    rw [this]
    simp only [bind, Except.bind]
    rw [ih]
    simp [List.append_assoc]

/-- The output scale of an RMS norm with a gain. -/
theorem normOutput_rms (op : OpInfo) (hl : op.normKind ≠ "l2") (σ : Exp) (mu gr : Option Exp) :
    normOutput op (some ⟨some σ, mu, gr⟩) = pure ((Exp.one.add σ).add Exp.one) := by
  simp [normOutput, l2Shift, hl, need, Claim.exponent, Claim.termValue, RMS_NORM_OUTPUT]

/-- A list of `emit`s: one recorded emission per term. -/
theorem emitAll_run (ch : String) (ts : List Exp) (s : Effects) :
    (emitAll ch ts).run s = .ok (PUnit.unit, { requires := s.requires, emits := s.emits ++ ts.map (fun e => (ch, e)) }) := by
  induction ts generalizing s with
  | nil => cases s; simp [emitAll, StateT.run, pure, StateT.pure, Except.pure]
  | cons t ts ih =>
    simp only [emitAll, List.map_cons, StateT.run_bind]
    have : StateT.run (emit ch t) s
      = Except.ok (PUnit.unit, { requires := s.requires, emits := s.emits ++ [(ch, t)] }) := rfl
    rw [this]
    simp only [bind, Except.bind]
    rw [ih]
    simp [List.append_assoc]

theorem emit_run (ch : String) (e : Exp) (s : Effects) :
    (emit ch e).run s = .ok (PUnit.unit, { requires := s.requires, emits := s.emits ++ [(ch, e)] }) := rfl

/-- `emitAll_run` as an equation of computations. -/
theorem emitAll_eq (ch : String) (ts : List Exp) :
    emitAll ch ts = modify fun s => { s with emits := s.emits ++ ts.map fun e => (ch, e) } := by
  funext s
  exact (emitAll_run ch ts s).trans rfl

theorem flatMap_singleton_map {α β : Type} (l : List α) (f : α → β) : (l.flatMap fun x => [f x]) = l.map f := by
  induction l <;> simp_all

@[simp] theorem flatMap_const_nil {α β : Type} (l : List α) : l.flatMap (fun _ => ([] : List β)) = [] := by
  induction l <;> simp_all

/-- A claim run once per environment of a list (`claimTerms` over one multi-term argument), with a fixed result per
    environment: the terms are those results in order. -/
theorem foldlM_exponent_run {α : Type} (c : Claim) (l : List α) (env : α → List (String × Exp)) (out : α → List Exp)
    (hc : ∀ a s, (c.exponent (env a)).run s = .ok (out a, s)) (acc : List Exp) (s : Effects) :
    ((l.map env).foldlM (fun acc e => HAppend.hAppend acc <$> c.exponent e) acc).run s = .ok (acc ++ l.flatMap out, s) := by
  induction l generalizing acc with
  | nil => simp [List.foldlM, StateT.run, pure, StateT.pure, Except.pure]
  | cons a l ih =>
    simp only [List.map_cons, List.foldlM_cons, StateT.run_bind, List.flatMap_cons]
    rw [StateT.run_map, hc]
    show StateT.run (List.foldlM (fun acc e => HAppend.hAppend acc <$> c.exponent e) (acc ++ out a) (l.map env)) s = _
    rw [ih, List.append_assoc]

end TensorEngine.Rules
