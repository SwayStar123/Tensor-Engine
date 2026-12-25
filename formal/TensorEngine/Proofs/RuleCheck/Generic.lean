/- The generic rule evaluator at `Exp` in `RuleM` is `Rules/Lang.lean`'s `eval` of the erased expression
   (`evalG_exp`, and the four rules: `runForward_exp`, ...): what is proved of `eval` and of the generated rule sets
   (`Rules/Gen.lean`) holds of `evalG` on `Rules/GenReads.lean`'s at that instance. Each helper of
   `Rules/Generic/Gains.lean` is the `Rules/Gains.lean` original there. -/
import TensorEngine.Rules.Generic.Eval

namespace TensorEngine.Rules.Generic

open TensorEngine.Rules ScaleAlg RuleMonad

variable {α : Type}

/-! `RuleM` logs nothing. -/

@[simp] theorem requireLe_ruleM (a b : Exp) : (RuleMonad.requireLe a b : RuleM Unit) = Rules.requireLe a b := rfl
@[simp] theorem emit_ruleM (c : String) (a : Exp) : (RuleMonad.emit c a : RuleM Unit) = Rules.emit c a := rfl
@[simp] theorem reader_ruleM (x : RuleM α) : (reader x : RuleM α) = x := rfl
@[simp] theorem claimRead_ruleM (c : Claim) (r : ClaimRead Exp) : (claimRead c r : RuleM Unit) = pure () := rfl
@[simp] theorem shifted_ruleM (c : Claim) (i : List Nat) (e : List (String × Exp)) (out : List Exp) :
    (shifted c i e out : RuleM (List Exp)) = pure out := rfl
@[simp] theorem readUnder_ruleM (x : RuleM (List String × Option Exp)) : (readUnder x : RuleM Unit) = pure () := rfl
@[simp] theorem used_ruleM (keep : α → Bool) (x : RuleM α) : (used keep x : RuleM α) = x := rfl
@[simp] theorem effect_ruleM (x : RuleM α) : (effect x : RuleM α) = x := rfl
@[simp] theorem requiring_ruleM (x : RuleM α) : (requiring x : RuleM α) = x := rfl
@[simp] theorem letValue_ruleM (n : String) (x : RuleM α) : (letValue n x : RuleM α) = x := rfl
@[simp] theorem letScope_ruleM (x : RuleM α) : (letScope x : RuleM α) = x := rfl
@[simp] theorem refHeld_ruleM (n : String) : (refHeld n : RuleM Unit) = pure () := rfl
@[simp] theorem gradientOf_ruleM (i : Nat) (x : RuleM α) : (gradientOf i x : RuleM α) = x := rfl

/-! The `Exp` instance's operations are `eval`'s. -/

@[simp] theorem ofExp_exp (e : Exp) : (ofExp e : Exp) = e := rfl
@[simp] theorem one_exp : (one : Exp) = Exp.one := rfl
@[simp] theorem add_exp (a b : Exp) : add a b = a.add b := rfl
@[simp] theorem sub_exp (a b : Exp) : sub a b = a.sub b := rfl
@[simp] theorem smul_exp (k : Rat) (a : Exp) : smul k a = a.smul k := rfl
@[simp] theorem max_exp (a b : Exp) : ScaleAlg.max a b = pure (a.max b) := rfl
@[simp] theorem min_exp (a b : Exp) : ScaleAlg.min a b = pure (a.min b) := rfl
@[simp] theorem le_exp (a b : Exp) : le a b = pure (a.le b) := rfl
@[simp] theorem pruneBelow_exp (a b : Exp) : ScaleAlg.pruneBelow a b = pure (Rules.pruneBelow a b) := rfl
@[simp] theorem saturate_exp (a b : Exp) : saturate a b = pure (if a.le b then a else b) := rfl
@[simp] theorem unknown_exp (a : Exp) : unknown a = false := rfl
@[simp] theorem isMono_exp (a : Exp) : isMono a = true := rfl

@[simp] theorem add_exp' (a : Exp) : (add a : Exp → Exp) = a.add := rfl
@[simp] theorem smul_exp' (k : Rat) : (smul k : Exp → Exp) = fun x => x.smul k := rfl
@[simp] theorem map_ofExp_exp (l : List Exp) : l.map ofExp = l := by simp [show (ofExp : Exp → Exp) = id from rfl]

@[simp] theorem emb_exp (x : Option Exp) : (emb x : List Exp) = x.toList := by cases x <;> rfl

theorem lift_ruleM (x : Except String α) : (lift x : RuleM α) = StateT.lift x := by cases x <;> rfl
@[simp] theorem lift_pure_ruleM (a : α) : (lift (pure a) : RuleM α) = pure a := rfl
@[simp] theorem need_ruleM (x : Option α) (w : String) : (need x w : RuleM α) = Rules.need x w := by cases x <;> rfl
@[simp] theorem nth_ruleM (xs : List α) (i : Nat) (w : String) : (nth xs i w : RuleM α) = Rules.nth xs i w := by
  simp [nth, Rules.nth]
@[simp] theorem oneTerm_ruleM (ts : List Exp) : (oneTerm ts : RuleM Exp) = Rules.oneTerm ts := by
  rcases ts with _ | ⟨t, _ | ⟨u, rest⟩⟩ <;> rfl
@[simp] theorem optTerm_ruleM (ts : List Exp) : (optTerm ts : RuleM (Option Exp)) = Rules.optTerm ts := by
  rcases ts with _ | ⟨t, _ | ⟨u, rest⟩⟩ <;> rfl

/-! The claim readings and gains. -/

theorem termValue_exp (c : Claim) (env : List (String × Exp)) : termValue c env = c.termValue env := by
  funext t
  unfold termValue Claim.termValue
  congr 1
  funext acc ⟨name, coef⟩
  dsimp only
  split
  · rfl
  · cases List.find? (fun p => p.1 == name) env <;> rfl

@[simp] theorem exponentAt_ruleM (c : Claim) (idx : List Nat) (env : List (String × Exp)) :
    (exponentAt c idx env : RuleM (List Exp)) = c.exponent env := by
  simp [exponentAt, Claim.exponent, lift_ruleM, termValue_exp]

@[simp] theorem exponent_ruleM (c : Claim) (env : List (String × Exp)) :
    (exponent c env : RuleM (List Exp)) = c.exponent env := by
  simp [exponent]

theorem presentTerms_ruleM (c : Claim) (ts : List (Nat × List (String × Rat))) (inputs : List (String × Option Exp)) :
    (presentTerms c ts inputs : RuleM (List Exp)) = ({ c with terms := ts.map (·.2) } : Claim).present inputs := by
  simp [presentTerms, Claim.present, List.filter_map, Function.comp_def]

@[simp] theorem present_ruleM (c : Claim) (inputs : List (String × Option Exp)) :
    (present c inputs : RuleM (List Exp)) = c.present inputs := by
  simp [present, presentTerms_ruleM, List.map_snd_zip]

@[simp] theorem coef_ruleM (c : Claim) (i : Nat) (name : String) : (coef c i name : RuleM Rat) = pure (c.coef i name) := by
  simp [coef]

@[simp] theorem value_ruleM (c : Claim) (name : String) : (value c name : RuleM Rat) = c.value name := by
  simp [value]

theorem foldlM_max_exp (h : Exp) (ts : List Exp) : ts.foldlM ScaleAlg.max h = pure (ts.foldl Exp.max h) := by
  induction ts generalizing h with
  | nil => rfl
  | cons a ts ih => simp [List.foldlM_cons, ih]

@[simp] theorem maxList_exp (ts : List Exp) : maxList ts = pure (Exp.maxList ts) := by
  cases ts <;> simp [maxList, Exp.maxList, foldlM_max_exp]

@[simp] theorem maxOf_ruleM (ts : List Exp) : (maxOf ts : RuleM Exp) = Rules.maxOf ts := by
  simp [maxOf, Rules.maxOf]

theorem dominated_exp (i : Nat) (t : Exp) (l : List (Nat × Exp)) :
    dominated i t l = pure (l.any fun (j, u) =>
      j != i && Rules.pruneBelow t u && (decide (j < i) || !Rules.pruneBelow u t)) := by
  induction l with
  | nil => rfl
  | cons p l ih =>
    obtain ⟨j, u⟩ := p
    by_cases hj : j = i
    · simp [dominated, ih, hj]
    · have hne : (j != i) = true := bne_iff_ne.mpr hj
      by_cases h1 : Rules.pruneBelow t u = true <;> by_cases h2 : j < i <;>
        by_cases h3 : Rules.pruneBelow u t = true <;> simp [dominated, ih, hj, hne, h1, h2, h3]

theorem pruneKeep_exp (idx l : List (Nat × Exp)) :
    pruneKeep idx l = pure (l.filterMap fun (i, t) =>
      if idx.any (fun (j, u) => j != i && Rules.pruneBelow t u && (decide (j < i) || !Rules.pruneBelow u t))
      then none else some t) := by
  induction l with
  | nil => rfl
  | cons p l ih =>
    obtain ⟨i, t⟩ := p
    simp only [pruneKeep, dominated_exp, ih, pure_bind, List.filterMap_cons]
    split <;> simp_all

@[simp] theorem prune_ruleM (ts : List Exp) : (prune ts : RuleM (List Exp)) = pure (Rules.prune ts) := by
  simp [prune, Rules.prune, pruneKeep_exp]

@[simp] theorem emitAll_ruleM (c : String) (ts : List Exp) : (emitAll c ts : RuleM Unit) = Rules.emitAll c ts := by
  induction ts with
  | nil => rfl
  | cons t ts ih => simp [emitAll, Rules.emitAll, ih]

@[simp] theorem requireAll_ruleM (b : Exp) (ts : List Exp) : (requireAll b ts : RuleM Unit) = Rules.requireAll b ts := by
  induction ts with
  | nil => rfl
  | cons t ts ih => simp [requireAll, Rules.requireAll, ih]

@[simp] theorem effectiveCount_ruleM (size : Exp) (how : String) (d : Exp) :
    (effectiveCount size how d : RuleM Exp) = Rules.effectiveCount size how d := by
  simp [effectiveCount, Rules.effectiveCount]

@[simp] theorem sumGains_ruleM (size : Exp) (how : String) (d : Exp) :
    (sumGains size how d : RuleM (List Exp)) = Rules.sumGains size how d := by
  simp [sumGains, Rules.sumGains]

@[simp] theorem flatCapped_ruleM (fi fo : Exp) (cap : Option Exp) :
    (flatCapped fi fo cap : RuleM (List Exp)) = Rules.flatCapped fi fo cap := by
  simp [flatCapped, Rules.flatCapped]

/-- A rank setting read on `Exp` is itself. -/
def rankExp : Rank Exp → RankSetting
  | .cap R => .cap R
  | .exact r => .exact r

@[simp] theorem rankExp_of (r : RankSetting) : rankExp (Rank.of r) = r := by cases r <;> rfl
@[simp] theorem rankExp_cap (R : Exp) : rankExp (.cap R) = .cap R := rfl

@[simp] theorem updateGains_ruleM (fi fo : Exp) (how : String) (positions : Exp) (rank : Option (Rank Exp)) :
    (updateGains fi fo how positions rank : RuleM (List Exp)) =
      Rules.updateGains fi fo how positions (rank.map rankExp) := by
  unfold updateGains Rules.updateGains
  rcases rank with _ | ⟨R | r⟩ <;> simp [rankExp]

@[simp] theorem propagationGain_ruleM (fi fo : Exp) (share : Option Exp) :
    (propagationGain fi fo share : RuleM Exp) = Rules.propagationGain fi fo share := by
  cases share <;> simp [propagationGain, Rules.propagationGain, propagationSplit]

@[simp] theorem updateGainsPart_ruleM (fi fo : Exp) (how : String) (positions : Exp) (rank : Option (Rank Exp))
    (part : String) : (updateGainsPart fi fo how positions rank part : RuleM (List Exp)) =
      Rules.updateGainsPart fi fo how positions (rank.map rankExp) part := by
  simp [updateGainsPart, Rules.updateGainsPart]

@[simp] theorem propagationGainPart_ruleM (fi fo : Exp) (share : Option Exp) (part : String) :
    (propagationGainPart fi fo share part : RuleM (List Exp)) = Rules.propagationGainPart fi fo share part := by
  cases share <;> simp [propagationGainPart, Rules.propagationGainPart, propagationSplit]

/-! The environment's readers. -/

@[simp] theorem base_str (env : Env) (s : Str) : (base env.toG).str s = env.str s := by
  cases s with
  | lit s => rfl
  | var v => cases v <;> rfl

@[simp] theorem base_attr (env : Env) (a : Attr) : (base env.toG).attr a = env.attr a := by cases a <;> rfl

@[simp] theorem base_fixedSums (env : Env) (i : Nat) (axis : String) :
    (base env.toG).fixedSums i axis = env.fixedSums i axis := rfl

@[simp] theorem base_deviatingAlong (env : Env) (axis : String) :
    (base env.toG).deviatingAlong axis = env.deviatingAlong axis := rfl

@[simp] theorem flag_exp (env : Env) (f : Flag) : flag env.toG f = env.flag f := by
  cases f <;> first | rfl | (simp [flag, Env.flag, base, Env.toG, Ctx.toG]; done) | (cases h : env.ctx.factor <;> simp [flag, Env.flag, Env.toG, Ctx.toG, h])

@[simp] theorem acrossEffectiveCount_ruleM (op : OpInfo) (a : Assumptions) (keys : Exp) :
    (acrossEffectiveCount op a keys : RuleM Exp) = Rules.acrossEffectiveCount op a keys := by
  unfold acrossEffectiveCount Rules.acrossEffectiveCount
  cases op.meanCollision <;> simp

@[simp] theorem var_exp (env : Env) (v : Var) : (var env.toG v : RuleM (List Exp)) = env.var v := by
  cases v <;> simp [var, Env.var, Env.toG, Ctx.toG]
  case sigma | mu | grown => cases env.p <;> rfl
  case activeMembers => rcases env.op.routedGroup with _ | _ | n <;> rfl
  case rank => congr 1

@[simp] theorem copyDeviation_ruleM (env : Env) (input : Nat) (axis : String) :
    (copyDeviation env.toG input axis : RuleM (Option (List Exp))) = env.copyDeviation input axis := by
  simp [copyDeviation, Env.copyDeviation, Env.toG, Ctx.toG]

@[simp] theorem currentItem_ruleM (env : Env) : (currentItem env.toG : RuleM Nat) = env.currentItem := by
  simp [currentItem, Env.currentItem, Env.toG]

@[simp] theorem itemRead_ruleM (env : Env) (i : Nat) (r : ItemRead) :
    (itemRead env.toG i r : RuleM (List Exp)) = env.itemRead i r := by
  cases r <;> simp [itemRead, Env.itemRead, Env.toG]

@[simp] theorem toG_op (env : Env) : env.toG.op = env.op := rfl
@[simp] theorem toG_xs (env : Env) : env.toG.xs = env.xs := rfl
@[simp] theorem toG_dxs (env : Env) : env.toG.dxs = env.dxs := rfl
@[simp] theorem toG_bound_eq (env : Env) : env.toG.bound = env.bound := rfl
@[simp] theorem toG_channel (env : Env) : env.toG.ctx.channel = env.ctx.channel := rfl
@[simp] theorem toG_assumptions (env : Env) : env.toG.ctx.assumptions = env.ctx.assumptions := rfl

theorem toG_item (env : Env) (i : Option Nat) : ({ env.toG with item := i } : EnvG Exp) = Env.toG { env with item := i } :=
  rfl

theorem toG_bound (env : Env) (b : List (String × List Exp)) :
    ({ env.toG with bound := b } : EnvG Exp) = Env.toG { env with bound := b } := rfl

@[simp] theorem atExact_exp (env : Env) : atExact env.toG = env.atExact.toG := by
  unfold atExact Env.atExact
  cases h : env.ctx.exact <;> cases h' : env.xs <;> simp [Env.toG, Ctx.toG, h, h']

theorem combinations_exp (args : List (String × List Exp)) : combinations args = Rules.combinations args := by
  induction args with
  | nil => rfl
  | cons a args ih =>
    obtain ⟨name, ts⟩ := a
    cases ts <;> simp [combinations, Rules.combinations, ih]

@[simp] theorem claimTerms_ruleM (c : Claim) (args : List (String × List Exp)) (p : Bool) :
    (claimTerms c args p : RuleM (List Exp)) = Rules.claimTerms c args p := by
  simp [claimTerms, Rules.claimTerms, combinations_exp]

theorem presentEach_ruleM (c : Claim) (inputs : List (String × Option Exp)) (i : Nat)
    (ts : List (List (String × Rat))) :
    (presentEach c inputs i ts : RuleM (List (Nat × List Exp))) = Rules.presentEach c inputs i ts := by
  induction ts generalizing i with
  | nil => rfl
  | cons t ts ih => simp [presentEach, Rules.presentEach, presentTerms_ruleM, ih]

@[simp] theorem claimComponents_ruleM (c : Claim) (args : List (String × List Exp)) :
    (claimComponents c args : RuleM (List (Nat × List Exp))) = Rules.claimComponents c args := by
  simp [claimComponents, Rules.claimComponents, combinations_exp, presentEach_ruleM]

@[simp] theorem route_ruleM (to : Option String) (ts : List Exp) :
    (route to ts : RuleM (List Exp)) = Rules.route to ts := by
  cases to <;> simp [route, Rules.route]

@[simp] theorem actOn_ruleM (channel : String) (init grown : List Nat) (d : Bool) (cs : List (Nat × List Exp)) :
    (actOn channel init grown d cs : RuleM (List Exp)) = Rules.actOn channel init grown d cs := by
  simp [actOn, Rules.actOn]

/-! The evaluator. -/

mutual
/-- At `Exp` in `RuleM`, the generic evaluator is `eval` of the erased expression. -/
theorem evalG_exp : ∀ (e : RExpr) (env : Env), (evalG env.toG e : RuleM (List Exp)) = eval env e.erase
  | .input i, env => by simp [evalG, eval, RExpr.erase]
  | .change i, env => by simp [evalG, eval, RExpr.erase]
  | .var v, env => by simp [evalG, eval, RExpr.erase]
  | .item r none, env => by simp [evalG, eval, RExpr.erase]
  | .item r (some name), env => by
    simp only [evalG, eval, RExpr.erase, toG_op, itemRead_ruleM]
    cases List.findIdx? (fun x => x == name) env.op.slots <;> rfl
  | .each first body, env => by
    simp only [evalG, eval, RExpr.erase, toG_item, evalG_exp body]
    rfl
  | .attr a, env => by simp [evalG, eval, RExpr.erase]
  | .unit, env => by simp [evalG, eval, RExpr.erase]
  | .none, env => by simp [evalG, eval, RExpr.erase]
  | .sum a b, env => by simp [evalG, eval, RExpr.erase, evalG_exp a, evalG_exp b]
  | .sub a b, env => by simp [evalG, eval, RExpr.erase, evalG_exp a, evalG_exp b]
  | .scale c name term e, env => by
    cases term <;> simp [evalG, eval, RExpr.erase, evalG_exp e]
  | .times e r, env => by simp [evalG, eval, RExpr.erase, evalG_exp e]
  | .cat a b, env => by simp [evalG, eval, RExpr.erase, evalG_exp a, evalG_exp b]
  | .maxOf e, env => by simp [evalG, eval, RExpr.erase, evalG_exp e]
  | .prune e, env => by simp [evalG, eval, RExpr.erase, evalG_exp e]
  | .effectiveCount size how, env => by simp [evalG, eval, RExpr.erase, evalG_exp size]
  | .saturate a b, env => by simp [evalG, eval, RExpr.erase, evalG_exp a, evalG_exp b]
  | .orElse a b, env => by simp [evalG, eval, RExpr.erase, evalG_exp a, evalG_exp b]
  | .claim c args p, env => by simp [evalG, eval, RExpr.erase, evalArgsG_exp args]
  | .term e i count, env => by
    simp only [evalG, eval, RExpr.erase, evalG_exp e, nth_ruleM]
    rfl
  | .ite c a b, env => by simp [evalG, eval, RExpr.erase, holdsG_exp c, evalG_exp a, evalG_exp b]
  | .case s cases, env => by simp [evalG, eval, RExpr.erase, evalCaseG_exp cases]
  | .need e what, env => by simp [evalG, eval, RExpr.erase, evalG_exp e]
  | .letE name value body, env => by
    simp only [evalG, eval, RExpr.erase, letScope_ruleM, letValue_ruleM, evalG_exp value, toG_bound, evalG_exp body]
    rfl
  | .ref name, env => by simp [evalG, eval, RExpr.erase]
  | .require e bound, env => by simp [evalG, eval, RExpr.erase, evalG_exp e, evalG_exp bound]
  | .fail what, env => by simp [evalG, eval, RExpr.erase]
  | .regime operand gain saturates what, env => by
    simp [evalG, eval, RExpr.erase, evalG_exp operand, evalG_exp gain]
  | .emit channel e, env => by simp [evalG, eval, RExpr.erase, evalG_exp e]
  | .deviation input axis otherwise, env => by
    simp only [evalG, eval, RExpr.erase, evalG_exp otherwise, copyDeviation_ruleM]
    congr 1
    funext seen
    cases seen <;> rfl
  | .acting parts init grown d, env => by simp [evalG, eval, RExpr.erase, evalPartsG_exp parts]
  | .actingClaim c args init grown d, env => by
    simp [evalG, eval, RExpr.erase, evalArgsG_exp args]
  | .seq eff next, env => by simp [evalG, eval, RExpr.erase, evalG_exp eff, evalG_exp next]
  | .updateGains fi fo how positions rank part, env => by
    by_cases h : rank.erase.readsRank <;>
      simp [evalG, eval, RExpr.erase, RExpr.readsRank, h, evalG_exp fi, evalG_exp fo, evalG_exp positions,
        evalG_exp rank, Function.comp_def]
  | .sumGains size how, env => by simp [evalG, eval, RExpr.erase, evalG_exp size]
  | .propagationGain fi fo share part, env => by
    simp [evalG, eval, RExpr.erase, evalG_exp fi, evalG_exp fo, evalG_exp share]
  | .under stated initOnly over e, env => by simp [evalG, RExpr.erase, evalG_exp e]
  | .onTested e routed fanIn positions, env => by simp [evalG, RExpr.erase, evalG_exp e]
  | .onTestedGains fi fo how positions rank part routed, env => by
    by_cases h : rank.erase.readsRank <;>
      simp [evalG, eval, RExpr.erase, RExpr.readsRank, h, evalG_exp fi, evalG_exp fo, evalG_exp positions,
        evalG_exp rank, Function.comp_def]

theorem evalArgsG_exp : ∀ (args : RArgs) (env : Env),
    (evalArgsG env.toG args : RuleM (List (String × List Exp))) = evalArgs env args.erase
  | .nil, env => by simp [evalArgsG, evalArgs, RArgs.erase]
  | .cons name e rest, env => by simp [evalArgsG, evalArgs, RArgs.erase, evalG_exp e, evalArgsG_exp rest]

theorem evalPartsG_exp : ∀ (parts : RParts) (env : Env) (i : Nat),
    (evalPartsG env.toG i parts : RuleM (List (Nat × List Exp))) = evalParts env i parts.erase
  | .nil, env, i => by simp [evalPartsG, evalParts, RParts.erase]
  | .cons e rest, env, i => by simp [evalPartsG, evalParts, RParts.erase, evalG_exp e, evalPartsG_exp rest]

theorem evalCaseG_exp : ∀ (cases : RCases) (env : Env) (v : String),
    (evalCaseG env.toG v cases : RuleM (List Exp)) = evalCase env v cases.erase
  | .nil, env, v => by simp [evalCaseG, evalCase, RCases.erase]
  | .cons values e rest, env, v => by simp [evalCaseG, evalCase, RCases.erase, evalG_exp e, evalCaseG_exp rest]

theorem holdsG_exp : ∀ (c : RCond) (env : Env), (holdsG env.toG c : RuleM Bool) = holds env c.erase
  | .absent e, env => by simp [holdsG, holds, RCond.erase, evalG_exp e]
  | .flag f, env => by simp [holdsG, holds, RCond.erase]
  | .strIn s values, env => by simp [holdsG, holds, RCond.erase]
  | .deviatingAlong axis, env => by simp [holdsG, holds, RCond.erase]
  | .onCopies input axis, env => by simp [holdsG, holds, RCond.erase]
  | .fixedSums input axis, env => by simp [holdsG, holds, RCond.erase]
  | .le a b, env => by simp [holdsG, holds, RCond.erase, evalG_exp a, evalG_exp b]
  | .not c, env => by simp [holdsG, holds, RCond.erase, holdsG_exp c]
  | .and a b, env => by simp [holdsG, holds, RCond.erase, holdsG_exp a, holdsG_exp b]
  | .or a b, env => by simp [holdsG, holds, RCond.erase, holdsG_exp a, holdsG_exp b]
end

end TensorEngine.Rules.Generic

namespace TensorEngine.Rules.RRuleSet

open Generic

/-! The four rules: at `Exp` in `RuleM`, the erased rule set's. -/

theorem runForward_exp (rs : RRuleSet) (op : OpInfo) (xs : List Exp) (p : Option ParamScales) (ctx : Ctx) :
    (rs.runForward op xs (p.map ParamScales.toG) ctx.toG : RuleM (List Exp)) = rs.erase.runForward op xs p ctx :=
  evalG_exp rs.forward { op, xs, p, ctx }

theorem runDelta_exp (rs : RRuleSet) (op : OpInfo) (xs : List Exp) (dxs : List (Option Exp))
    (p : Option ParamScales) (ctx : Ctx) :
    (rs.runDelta op xs dxs (p.map ParamScales.toG) ctx.toG : RuleM (List Exp)) = rs.erase.runDelta op xs dxs p ctx :=
  evalG_exp rs.delta { op, xs, dxs, p, ctx }

theorem gradient_exp (op : OpInfo) (xs : List Exp) (g : Exp) (p : Option ParamScales) (factor : Option Exp)
    (a : Assumptions) (item : Option Nat) (index : Nat) (e : RExpr) :
    (gradient op xs g (p.map ParamScales.toG) factor a item index e : RuleM (Option Exp)) = do
      return Exp.maxList (← eval { op, xs, g := some g, p, ctx := { assumptions := a, factor }, item } e.erase) := by
  have h := evalG_exp e { op, xs, g := some g, p, ctx := { assumptions := a, factor }, item }
  simp only [gradient, gradientOf_ruleM, maxList_exp, lift_pure_ruleM]
  rw [← h]
  rfl

theorem gradients_exp (op : OpInfo) (xs : List Exp) (g : Exp) (p : Option ParamScales) (factor : Option Exp)
    (a : Assumptions) (index : Nat) (es : List RExpr) :
    (gradients op xs g (p.map ParamScales.toG) factor a index es : RuleM (List (Option Exp))) =
      (es.map RExpr.erase).mapM fun e => do
        return Exp.maxList (← eval { op, xs, g := some g, p, ctx := { assumptions := a, factor } } e) := by
  induction es generalizing index with
  | nil => rfl
  | cons e es ih => simp [gradients, gradient_exp, ih]

theorem runBackward_exp (rs : RRuleSet) (op : OpInfo) (xs : List Exp) (g : Exp) (p : Option ParamScales)
    (factor : Option Exp) (a : Assumptions) :
    (rs.runBackward op xs g (p.map ParamScales.toG) factor a : RuleM (List (Option Exp))) =
      rs.erase.runBackward op xs g p factor a := by
  unfold runBackward RuleSet.runBackward
  cases h : rs.backward <;> simp [RRuleSet.erase, RBackward.erase, h, gradient_exp, gradients_exp]

theorem runParamActivation_exp (rs : RRuleSet) (op : OpInfo) (xs : List Exp) (a : Assumptions) (factor : Exp) :
    (rs.runParamActivation op xs a factor : RuleM Exp) = rs.erase.runParamActivation op xs a factor := by
  unfold runParamActivation RuleSet.runParamActivation
  cases h : rs.paramActivation with
  | none =>
    simp only [RRuleSet.erase, h, Option.map_none, need_ruleM]
    rfl
  | some e =>
    have h' := evalG_exp e { op, xs, p := none, ctx := { assumptions := a, factor := some factor } }
    simp only [RRuleSet.erase, h, Option.map_some, need_ruleM, Rules.need, pure_bind, oneTerm_ruleM]
    rw [← h']
    rfl

end TensorEngine.Rules.RRuleSet

/-- info: 'TensorEngine.Rules.Generic.evalG_exp' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms TensorEngine.Rules.Generic.evalG_exp
