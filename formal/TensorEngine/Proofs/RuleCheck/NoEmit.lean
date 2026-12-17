/- Which rules emit: `KE m` says the computation leaves the emitted terms unchanged. Every helper and the delta rule of
   every op kind outside `emittingKinds` (the kinds that call `emit`, or route a map's parts between the propagated
   channels) keep them; so `deltaChannels` of any other op is just its four channels' delta terms. -/
import TensorEngine.Proofs.RuleCheck.BackwardBasic
import TensorEngine.Proofs.RuleCheck.Forward3Basic
import TensorEngine.Proofs.RuleCheck.GenRules
import TensorEngine.Rules.Delta

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

/-- The computation keeps the emitted terms (it emits nothing). -/
def KE {α : Type} (m : RuleM α) : Prop := ∀ s a s', m.run s = .ok (a, s') → s'.emits = s.emits

theorem ke_pure {α : Type} (a : α) : KE (pure a : RuleM α) := by
  intro s b s' h; cases h; rfl

theorem ke_throw {α : Type} (e : String) : KE (throw e : RuleM α) := by
  intro s b s' h; cases h

theorem ke_bind {α β : Type} {m : RuleM α} {f : α → RuleM β} (hm : KE m) (hf : ∀ a, KE (f a)) : KE (m >>= f) := by
  intro s b s' h
  obtain ⟨a, s1, h1, h2⟩ := run_bind_ok' _ _ _ _ _ h
  rw [hf a s1 b s' h2, hm s a s1 h1]

theorem ke_map {α β : Type} {m : RuleM α} (f : α → β) (hm : KE m) : KE (f <$> m) := by
  intro s b s' h
  obtain ⟨a, h1, rfl⟩ := run_map_ok _ _ _ _ _ h
  exact hm s a s' h1

theorem ke_lift {α : Type} (e : Except String α) : KE (StateT.lift e : RuleM α) := by
  intro s a s' h
  simp only [StateT.run, StateT.lift] at h
  cases e with
  | error x => cases h
  | ok v => cases h; rfl

theorem ke_requireLe (e b : Exp) : KE (requireLe e b) := by
  intro s a s' h; cases h; rfl

theorem ke_need {α : Type} (o : Option α) (w : String) : KE (need o w) := by
  cases o
  · exact ke_throw _
  · exact ke_pure _

theorem ke_exponent (c : Claim) (env : List (String × Exp)) : KE (c.exponent env) := ke_lift _

theorem ke_present (c : Claim) (inputs : List (String × Option Exp)) : KE (c.present inputs) := ke_exponent _ _

theorem ke_ite {α : Type} (c : Prop) [Decidable c] {m1 m2 : RuleM α} (h1 : KE m1) (h2 : KE m2) :
    KE (if c then m1 else m2) := by
  by_cases hc : c
  · rw [if_pos hc]; exact h1
  · rw [if_neg hc]; exact h2

theorem ke_mapM {α β : Type} (f : α → RuleM β) (hf : ∀ a, KE (f a)) : ∀ l : List α, KE (l.mapM f) := by
  intro l
  induction l with
  | nil => exact ke_pure _
  | cons a l ih =>
    rw [List.mapM_cons]
    exact ke_bind (hf a) fun b => ke_bind ih fun bs => ke_pure _

theorem ke_forIn {α β : Type} (xs : List α) (init : β) (f : α → β → RuleM (ForInStep β))
    (hf : ∀ x acc, KE (f x acc)) : KE (forIn xs init f) := by
  induction xs generalizing init with
  | nil => exact ke_pure _
  | cons x xs ih =>
    rw [List.forIn_cons]
    refine ke_bind (hf x init) ?_
    intro step
    cases step with
    | done acc => exact ke_pure acc
    | yield acc => exact ih acc

theorem ke_foldlM {α β : Type} (f : β → α → RuleM β) (hf : ∀ b a, KE (f b a)) :
    ∀ (l : List α) (b : β), KE (l.foldlM f b) := by
  intro l
  induction l with
  | nil => intro b; exact ke_pure _
  | cons a l ih => intro b; rw [List.foldlM_cons]; exact ke_bind (hf b a) ih

theorem ke_requireAll (b : Exp) : ∀ ts, KE (requireAll b ts) := by
  intro ts
  induction ts with
  | nil => exact ke_pure _
  | cons t ts ih => exact ke_bind (ke_requireLe _ _) fun _ => ih

theorem ke_oneTerm (ts : List Exp) : KE (oneTerm ts) := by
  unfold oneTerm
  split <;> first | exact ke_pure _ | exact ke_throw _

/-- Discharge a `KE` goal by structure. -/
macro "ke_tac" : tactic => `(tactic| repeat' (first
  | exact ke_pure _ | exact ke_throw _ | exact ke_need _ _ | exact ke_requireLe _ _ | exact ke_present _ _
  | exact ke_exponent _ _ | exact ke_lift _ | exact ke_requireAll _ _ | exact ke_oneTerm _
  | refine ke_bind ?_ (fun _ => ?_) | refine ke_ite _ ?_ ?_ | refine ke_map _ ?_ | refine ke_mapM _ (fun _ => ?_) _
  | refine ke_forIn _ _ _ (fun _ _ => ?_) | refine ke_foldlM _ (fun _ _ => ?_) _ _ | split
  | assumption | dsimp only))

theorem ke_nth {α : Type} (xs : List α) (i : Nat) (w : String) : KE (nth xs i w) := ke_need _ _
theorem ke_maxOf (ts : List Exp) : KE (maxOf ts) := ke_need _ _

theorem ke_effectiveCount (size : Exp) (how : String) (d : Exp) : KE (effectiveCount size how d) := by
  unfold effectiveCount; ke_tac

theorem ke_sumGains (size : Exp) (how : String) (d : Exp) : KE (sumGains size how d) := by
  unfold sumGains
  have := ke_effectiveCount size how d
  ke_tac

theorem ke_l2Shift (op : OpInfo) : KE (l2Shift op) := by unfold l2Shift; ke_tac

theorem ke_normOutput (op : OpInfo) (p : Option ParamScales) : KE (normOutput op p) := by
  unfold normOutput
  have := ke_l2Shift op
  ke_tac

theorem ke_dominantInputSize (op : OpInfo) : KE (dominantInputSize op) := by
  unfold dominantInputSize
  have := ke_maxOf op.inputSizes
  ke_tac

theorem ke_structureOf (op : OpInfo) (a : Assumptions) : KE (structureOf op a) := by unfold structureOf; ke_tac

theorem ke_rankOf (op : OpInfo) (a : Assumptions) : KE (rankOf op a) := by unfold rankOf; ke_tac

theorem ke_broadcastMeanOf (op : OpInfo) (a : Assumptions) : KE (broadcastMeanOf op a) := by
  unfold broadcastMeanOf; ke_tac

theorem ke_updateGains (fi fo : Exp) (how : String) (positions : Exp) (rank : Option RankSetting) :
    KE (updateGains fi fo how positions rank) := by
  have := ke_sumGains
  unfold updateGains flatCapped
  ke_tac

theorem ke_propagationGain (fi fo : Exp) (s : Option Exp) : KE (propagationGain fi fo s) := by
  unfold propagationGain; ke_tac

theorem ke_updateGainsPart (fi fo : Exp) (how : String) (positions : Exp) (rank : Option RankSetting) (part : String) :
    KE (updateGainsPart fi fo how positions rank part) := by
  have := ke_updateGains fi fo how positions rank
  unfold updateGainsPart
  ke_tac

theorem ke_propagationGainPart (fi fo : Exp) (s : Option Exp) (part : String) :
    KE (propagationGainPart fi fo s part) := by
  have := ke_propagationGain fi fo s
  unfold propagationGainPart
  ke_tac

theorem ke_residualFactor (op : OpInfo) (p : Option ParamScales) (k : Exp) : KE (residualFactor op p k) := by
  unfold residualFactor; ke_tac

mutual
/-- The expression has no `emit` and no `acting` (its evaluation emits nothing, `ke_eval`). -/
def Expr.emitFree : Expr → Bool
  | .emit _ _ | .acting _ _ _ _ | .actingClaim _ _ _ _ _ => false
  | .sum a b | .sub a b | .cat a b | .saturate a b | .orElse a b | .seq a b | .letE _ a b | .regime a b _ _ =>
    a.emitFree && b.emitFree
  | .require e bound => e.emitFree && bound.emitFree
  | .scale _ _ _ e | .times e _ | .deviation _ _ e | .maxOf e | .prune e | .effectiveCount e _ | .each _ e | .term e _ _
  | .need e _ | .sumGains e _ =>
    e.emitFree
  | .claim _ args _ => args.emitFree
  | .ite c a b => c.emitFree && a.emitFree && b.emitFree
  | .case _ cases => cases.emitFree
  | .updateGains fi fo _ positions rank _ => fi.emitFree && fo.emitFree && positions.emitFree && rank.emitFree
  | .propagationGain fi fo share _ => fi.emitFree && fo.emitFree && share.emitFree
  | .input _ | .change _ | .var _ | .item _ _ | .attr _ | .unit | .none | .ref _ | .fail _ => true

def Args.emitFree : Args → Bool
  | .nil => true
  | .cons _ e rest => e.emitFree && rest.emitFree

def Cases.emitFree : Cases → Bool
  | .nil => true
  | .cons _ e rest => e.emitFree && rest.emitFree

def Cond.emitFree : Cond → Bool
  | .absent e => e.emitFree
  | .le a b => a.emitFree && b.emitFree
  | .not c => c.emitFree
  | .and a b | .or a b => a.emitFree && b.emitFree
  | .flag _ | .strIn _ _ | .deviatingAlong _ | .onCopies _ _ | .fixedSums _ _ => true
end

theorem ke_envVar (env : Env) (v : Var) : KE (env.var v) := by
  have := ke_rankOf
  cases v <;> simp only [Env.var] <;> ke_tac
  all_goals first | exact ke_broadcastMeanOf _ _ | exact ke_dominantInputSize _

theorem ke_itemRead (env : Env) (i : Nat) (r : ItemRead) : KE (env.itemRead i r) := by
  cases r <;> simp only [Env.itemRead] <;> ke_tac

theorem ke_envStr (env : Env) (s : Str) : KE (env.str s) := by
  cases s with
  | lit s => exact ke_pure _
  | var v =>
    cases v <;> first
      | exact ke_structureOf _ _
      | exact ke_pure _
      | exact ke_bind (ke_need _ _) fun _ => ke_need _ _

theorem ke_copyDeviation (env : Env) (input : Nat) (axis : String) : KE (env.copyDeviation input axis) := by
  unfold Env.copyDeviation
  have := ke_nth (α := Option (Option Exp))
  ke_tac

theorem ke_deviatingAlong (env : Env) (axis : String) : KE (env.deviatingAlong axis) := by
  unfold Env.deviatingAlong
  ke_tac

theorem ke_fixedSums (env : Env) (input : Nat) (axis : String) : KE (env.fixedSums input axis) := by
  unfold Env.fixedSums
  have := ke_nth (α := Bool)
  ke_tac

theorem ke_claimTerms (c : Claim) (args : List (String × List Exp)) (present : Bool) :
    KE (claimTerms c args present) := by
  unfold claimTerms
  refine ke_foldlM _ (fun b a => ?_) _ _
  have := ke_exponent c
  have := ke_present c
  ke_tac

theorem ke_optTerm (ts : List Exp) : KE (optTerm ts) := by
  unfold optTerm
  split <;> first | exact ke_pure _ | exact ke_map _ (ke_oneTerm _)

theorem ke_claimValue (c : Claim) (name : String) : KE (c.value name) := by
  unfold Claim.value
  split <;> first | exact ke_pure _ | exact ke_throw _

set_option maxHeartbeats 1000000 in
mutual
/-- Evaluating an expression without `emit` emits nothing. -/
theorem ke_eval (env : Env) : ∀ e : Expr, e.emitFree = true → KE (eval env e)
  | .input i, _ => by simp only [eval]; ke_tac
  | .change i, _ => by simp only [eval]; ke_tac
  | .var v, _ => by simp only [eval]; exact ke_envVar env v
  | .item r none, _ => by
    simp only [eval]
    exact ke_bind (ke_need _ _) fun i => ke_itemRead env i r
  | .item r (some name), _ => by
    simp only [eval]
    split
    · exact ke_itemRead env _ r
    · exact ke_pure _
  | .each first body, h => by
    simp only [Expr.emitFree] at h
    simp only [eval]
    exact ke_foldlM _ (fun _ i => ke_bind (ke_eval { env with item := some i } body h) fun _ => ke_pure _) _ _
  | .attr a, _ => by simp only [eval]; exact ke_pure _
  | .unit, _ => by simp only [eval]; exact ke_pure _
  | .none, _ => by simp only [eval]; exact ke_pure _
  | .sum a b, h => by
    simp only [Expr.emitFree, Bool.and_eq_true] at h
    have := ke_eval env a h.1
    have := ke_eval env b h.2
    simp only [eval]; ke_tac
  | .sub a b, h => by
    simp only [Expr.emitFree, Bool.and_eq_true] at h
    have := ke_eval env a h.1
    have := ke_eval env b h.2
    simp only [eval]; ke_tac
  | .scale c name term e, h => by
    simp only [Expr.emitFree] at h
    have := ke_eval env e h
    have := ke_claimValue c name
    simp only [eval]; ke_tac
  | .times e r, h => by
    simp only [Expr.emitFree] at h
    have := ke_eval env e h
    have := ke_envStr env r
    simp only [eval]; ke_tac
  | .cat a b, h => by
    simp only [Expr.emitFree, Bool.and_eq_true] at h
    have := ke_eval env a h.1
    have := ke_eval env b h.2
    simp only [eval]; ke_tac
  | .maxOf e, h => by
    simp only [Expr.emitFree] at h
    have := ke_eval env e h
    simp only [eval]; ke_tac
  | .prune e, h => by
    simp only [Expr.emitFree] at h
    have := ke_eval env e h
    simp only [eval]; ke_tac
  | .effectiveCount size how, h => by
    simp only [Expr.emitFree] at h
    have := ke_eval env size h
    have := ke_envStr env how
    have := ke_effectiveCount
    simp only [eval]; ke_tac
  | .saturate a b, h => by
    simp only [Expr.emitFree, Bool.and_eq_true] at h
    have := ke_eval env.atExact a h.1
    have := ke_eval env b h.2
    simp only [eval]; ke_tac
  | .orElse a b, h => by
    simp only [Expr.emitFree, Bool.and_eq_true] at h
    have := ke_eval env a h.1
    have := ke_eval env b h.2
    simp only [eval]; ke_tac
  | .claim c args present, h => by
    simp only [Expr.emitFree] at h
    have := ke_evalArgs env args h
    have := ke_claimTerms c
    simp only [eval]; ke_tac
  | .term e i count, h => by
    simp only [Expr.emitFree] at h
    have := ke_eval env e h
    simp only [eval]
    cases count <;> simp only [] <;> ke_tac
  | .ite c a b, h => by
    simp only [Expr.emitFree, Bool.and_eq_true] at h
    have := ke_holds env c h.1.1
    have := ke_eval env a h.1.2
    have := ke_eval env b h.2
    simp only [eval]; ke_tac
  | .case s cases, h => by
    simp only [Expr.emitFree] at h
    have := ke_envStr env s
    simp only [eval]; ke_tac
    exact ke_evalCase env _ cases h
  | .need e what, h => by
    simp only [Expr.emitFree] at h
    have := ke_eval env e h
    simp only [eval]; ke_tac
  | .letE name value body, h => by
    simp only [Expr.emitFree, Bool.and_eq_true] at h
    have := ke_eval env value h.1
    simp only [eval]; ke_tac
    exact ke_eval _ body h.2
  | .ref name, _ => by simp only [eval]; exact ke_need _ _
  | .require e bound, h => by
    simp only [Expr.emitFree, Bool.and_eq_true] at h
    have := ke_eval env e h.1
    have := ke_eval env bound h.2
    simp only [eval]; ke_tac
  | .fail what, _ => by simp only [eval]; ke_tac
  | .regime operand gain saturates _, h => by
    simp only [Expr.emitFree, Bool.and_eq_true] at h
    have := ke_eval env operand h.1
    have := ke_eval env gain h.2
    simp only [eval]; ke_tac
  | .emit channel e, h => by simp [Expr.emitFree] at h
  | .deviation input axis otherwise, h => by
    simp only [Expr.emitFree] at h
    have := ke_eval env otherwise h
    simp only [eval]
    refine ke_bind (ke_copyDeviation env input axis) fun d => ?_
    cases d <;> simp only [] <;> first | exact ke_pure _ | assumption
  | .acting _ _ _ _, h => by simp [Expr.emitFree] at h
  | .actingClaim _ _ _ _ _, h => by simp [Expr.emitFree] at h
  | .seq effect next, h => by
    simp only [Expr.emitFree, Bool.and_eq_true] at h
    have := ke_eval env effect h.1
    have := ke_eval env next h.2
    simp only [eval]; ke_tac
  | .updateGains fi fo how positions rank part, h => by
    simp only [Expr.emitFree, Bool.and_eq_true] at h
    have := ke_eval env fi h.1.1.1
    have := ke_eval env fo h.1.1.2
    have := ke_eval env positions h.1.2
    have := ke_eval env rank h.2
    have := ke_envStr env how
    simp only [eval]; ke_tac
    all_goals first | exact ke_optTerm _ | exact ke_updateGainsPart _ _ _ _ _ _
  | .sumGains size how, h => by
    simp only [Expr.emitFree] at h
    have := ke_eval env size h
    have := ke_envStr env how
    have := ke_sumGains
    simp only [eval]; ke_tac
  | .propagationGain fi fo share part, h => by
    simp only [Expr.emitFree, Bool.and_eq_true] at h
    have := ke_eval env fi h.1.1
    have := ke_eval env fo h.1.2
    have := ke_eval env share h.2
    simp only [eval]; ke_tac
    all_goals first | exact ke_optTerm _ | exact ke_propagationGainPart _ _ _ _ | exact ke_propagationGain _ _ _

theorem ke_evalArgs (env : Env) : ∀ a : Args, a.emitFree = true → KE (evalArgs env a)
  | .nil, _ => by simp only [evalArgs]; exact ke_pure _
  | .cons name e rest, h => by
    simp only [Args.emitFree, Bool.and_eq_true] at h
    have := ke_eval env e h.1
    have := ke_evalArgs env rest h.2
    simp only [evalArgs]; ke_tac

theorem ke_evalCase (env : Env) (v : String) : ∀ cs : Cases, cs.emitFree = true → KE (evalCase env v cs)
  | .nil, _ => by simp only [evalCase]; exact ke_throw _
  | .cons values e rest, h => by
    simp only [Cases.emitFree, Bool.and_eq_true] at h
    have := ke_eval env e h.1
    have := ke_evalCase env v rest h.2
    simp only [evalCase]; ke_tac

theorem ke_holds (env : Env) : ∀ c : Cond, c.emitFree = true → KE (holds env c)
  | .absent e, h => by
    simp only [Cond.emitFree] at h
    have := ke_eval env e h
    simp only [holds]; ke_tac
  | .flag f, _ => by simp only [holds]; exact ke_pure _
  | .deviatingAlong axis, _ => by
    simp only [holds]
    exact ke_deviatingAlong env axis
  | .onCopies input axis, _ => by
    simp only [holds]
    exact ke_bind (ke_copyDeviation env input axis) fun _ => ke_pure _
  | .fixedSums input axis, _ => by
    simp only [holds]
    exact ke_fixedSums env input axis
  | .strIn s values, _ => by
    have := ke_envStr env s
    simp only [holds]; ke_tac
  | .le a b, h => by
    simp only [Cond.emitFree, Bool.and_eq_true] at h
    have := ke_eval env a h.1
    have := ke_eval env b h.2
    simp only [holds]; ke_tac
  | .not c, h => by
    simp only [Cond.emitFree] at h
    have := ke_holds env c h
    simp only [holds]; ke_tac
  | .and a b, h => by
    simp only [Cond.emitFree, Bool.and_eq_true] at h
    have := ke_holds env a h.1
    have := ke_holds env b h.2
    simp only [holds]; ke_tac
  | .or a b, h => by
    simp only [Cond.emitFree, Bool.and_eq_true] at h
    have := ke_holds env a h.1
    have := ke_holds env b h.2
    simp only [holds]; ke_tac
end

/-- The kinds whose delta rule may emit: `linear` (and `grouped`, which runs its rules) calls `emit`; these and `gain`,
    `lerp`, `shortconv`, `depth_read` and `hyper_residual` route a map's init and grown parts between the propagated
    channels (`actingRoutes`). -/
def emittingKinds : List String := ["linear", "grouped", "gain", "lerp", "shortconv", "depth_read", "hyper_residual"]

/-- Every generated delta rule of a kind outside `emittingKinds` is free of `emit` and `acting` (computed by the kernel
    over the dispatch table). -/
theorem delta_emitFree (kind : String) (hk : kind ∉ emittingKinds) (rs : RuleSet)
    (hrs : Gen.deltaRules kind = some rs) : rs.delta.emitFree = true := by
  unfold Gen.deltaRules at hrs
  cases h : Gen.deltaTable.lookup kind with
  | some r =>
    rw [h] at hrs
    cases hrs
    exact (by decide +kernel : ∀ p ∈ Gen.deltaTable, p.1 ∉ emittingKinds → p.2.delta.emitFree = true) _
      (lookup_mem h) hk
  | none =>
    rw [h] at hrs
    cases hs : Gen.deltaSummaries.lookup kind with
    | none => rw [hs] at hrs; cases hrs
    | some s =>
      rw [hs] at hrs
      have hid : kind = s := (by decide +kernel : ∀ p ∈ Gen.deltaSummaries, p.1 = p.2) _ (lookup_mem hs)
      simp only [Option.bind_some] at hrs
      subst hid
      exact (by decide +kernel : ∀ p ∈ Gen.summaryTable, p.1 ∉ emittingKinds → p.2.delta.emitFree = true) _
        (lookup_mem hrs) hk

/-- The generated delta rules of the kinds outside `emittingKinds` emit nothing. -/
theorem ke_runDelta (op : OpInfo) (hk : op.kind ∉ emittingKinds) (rs : RuleSet)
    (hrs : Gen.deltaRules op.kind = some rs) (xs : List Exp) (ds : List (Option Exp)) (p : Option ParamScales)
    (ctx : Ctx) : KE (rs.runDelta op xs ds p ctx) :=
  ke_eval _ _ (delta_emitFree op.kind hk rs hrs)

/-- The delta rule of every op kind outside `emittingKinds` emits nothing. -/
theorem ke_delta (op : OpInfo) (hk : op.kind ∉ emittingKinds) (xs : List Exp) (ds : List (Option Exp))
    (p : Option ParamScales) (ctx : Ctx) : KE (delta op xs ds p ctx) := by
  unfold delta
  ke_tac
  all_goals exact ke_runDelta op hk _ ‹_› _ _ _ _

end TensorEngine.Rules
