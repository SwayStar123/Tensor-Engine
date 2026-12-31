/- A rule only ever appends `require_le` checks: `KR m` says a successful run of `m` extends the recorded checks.
   Every helper and the delta rule of every op kind keep them, so in `forward` (the primitive's forward terms, then
   the grown part's change terms) the checks of the first part are a prefix of the final ones: a per-op theorem
   about the first part that needs its own checks to hold (`forward_residual_sound`) gets them from the whole run's. -/
import TensorEngine.Proofs.RuleCheck.BackwardBasic
import TensorEngine.Proofs.RuleCheck.Forward3Basic
import TensorEngine.Proofs.RuleCheck.GenRules
import TensorEngine.Rules.Delta

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

/-- The computation only appends to the recorded `require_le` checks. -/
def KR {α : Type} (m : RuleM α) : Prop := ∀ s a s', m.run s = .ok (a, s') → s.requires <+: s'.requires

theorem kr_pure {α : Type} (a : α) : KR (pure a : RuleM α) := by
  intro s b s' h; cases h; exact List.prefix_refl _

theorem kr_throw {α : Type} (e : String) : KR (throw e : RuleM α) := by
  intro s b s' h; cases h

theorem kr_bind {α β : Type} {m : RuleM α} {f : α → RuleM β} (hm : KR m) (hf : ∀ a, KR (f a)) : KR (m >>= f) := by
  intro s b s' h
  obtain ⟨a, s1, h1, h2⟩ := run_bind_ok' _ _ _ _ _ h
  exact (hm s a s1 h1).trans (hf a s1 b s' h2)

theorem kr_map {α β : Type} {m : RuleM α} (f : α → β) (hm : KR m) : KR (f <$> m) := by
  intro s b s' h
  obtain ⟨a, h1, rfl⟩ := run_map_ok _ _ _ _ _ h
  exact hm s a s' h1

theorem kr_lift {α : Type} (e : Except String α) : KR (StateT.lift e : RuleM α) := by
  intro s a s' h
  simp only [StateT.run, StateT.lift] at h
  cases e with
  | error x => cases h
  | ok v => cases h; exact List.prefix_refl _

theorem kr_requireLe (e b : Exp) : KR (requireLe e b) := by
  intro s a s' h
  cases h
  exact List.prefix_append _ _

theorem kr_emit (c : String) (e : Exp) : KR (emit c e) := by
  intro s a s' h; cases h; exact List.prefix_refl _

theorem kr_need {α : Type} (o : Option α) (w : String) : KR (need o w) := by
  cases o
  · exact kr_throw _
  · exact kr_pure _

theorem kr_exponent (c : Claim) (env : List (String × Exp)) : KR (c.exponent env) := kr_lift _

theorem kr_present (c : Claim) (inputs : List (String × Option Exp)) : KR (c.present inputs) := kr_exponent _ _

theorem kr_ite {α : Type} (c : Prop) [Decidable c] {m1 m2 : RuleM α} (h1 : KR m1) (h2 : KR m2) :
    KR (if c then m1 else m2) := by
  by_cases hc : c
  · rw [if_pos hc]; exact h1
  · rw [if_neg hc]; exact h2

theorem kr_mapM {α β : Type} (f : α → RuleM β) (hf : ∀ a, KR (f a)) : ∀ l : List α, KR (l.mapM f) := by
  intro l
  induction l with
  | nil => exact kr_pure _
  | cons a l ih =>
    rw [List.mapM_cons]
    exact kr_bind (hf a) fun b => kr_bind ih fun bs => kr_pure _

theorem kr_forIn {α β : Type} (xs : List α) (init : β) (f : α → β → RuleM (ForInStep β))
    (hf : ∀ x acc, KR (f x acc)) : KR (forIn xs init f) := by
  induction xs generalizing init with
  | nil => exact kr_pure _
  | cons x xs ih =>
    rw [List.forIn_cons]
    refine kr_bind (hf x init) ?_
    intro step
    cases step with
    | done acc => exact kr_pure acc
    | yield acc => exact ih acc

theorem kr_foldlM {α β : Type} (f : β → α → RuleM β) (hf : ∀ b a, KR (f b a)) :
    ∀ (l : List α) (b : β), KR (l.foldlM f b) := by
  intro l
  induction l with
  | nil => intro b; exact kr_pure _
  | cons a l ih => intro b; rw [List.foldlM_cons]; exact kr_bind (hf b a) ih

theorem kr_requireAll (b : Exp) : ∀ ts, KR (requireAll b ts) := by
  intro ts
  induction ts with
  | nil => exact kr_pure _
  | cons t ts ih => exact kr_bind (kr_requireLe _ _) fun _ => ih

theorem kr_emitAll (channel : String) : ∀ ts, KR (emitAll channel ts) := by
  intro ts
  induction ts with
  | nil => exact kr_pure _
  | cons t ts ih => exact kr_bind (kr_emit _ _) fun _ => ih

theorem kr_oneTerm (ts : List Exp) : KR (oneTerm ts) := by
  unfold oneTerm
  split <;> first | exact kr_pure _ | exact kr_throw _

theorem kr_route (dest : Option String) (ts : List Exp) : KR (route dest ts) := by
  cases dest with
  | none => exact kr_pure _
  | some c => exact kr_bind (kr_emitAll c ts) fun _ => kr_pure _

theorem kr_actOn (channel : String) (init grown : List Nat) (d : Bool) (cs : List (Nat × List Exp)) :
    KR (actOn channel init grown d cs) := by
  unfold actOn
  generalize actingRoutes channel d = rt
  obtain ⟨a, b⟩ := rt
  exact kr_foldlM _ (fun _ x => kr_bind (kr_route _ _) fun _ => kr_pure _) _ _

theorem kr_refuseNegated (c : Claim) : ∀ args : List (String × List Exp), KR (refuseNegated c args)
  | [] => kr_pure _
  | (_, []) :: rest | (_, [_]) :: rest => by simpa [refuseNegated] using kr_refuseNegated c rest
  | (_, _ :: _ :: _) :: rest => by
    have := kr_refuseNegated c rest
    simp only [refuseNegated]
    exact kr_ite _ (kr_throw _) this

/-- Discharge a `KR` goal by structure. -/
macro "kr_tac" : tactic => `(tactic| repeat' (first
  | exact kr_pure _ | exact kr_throw _ | exact kr_need _ _ | exact kr_requireLe _ _ | exact kr_present _ _
  | exact kr_exponent _ _ | exact kr_lift _ | exact kr_emit _ _ | exact kr_requireAll _ _ | exact kr_emitAll _ _
  | exact kr_oneTerm _ | exact kr_refuseNegated _ _
  | refine kr_bind ?_ (fun _ => ?_) | refine kr_ite _ ?_ ?_ | refine kr_map _ ?_ | refine kr_mapM _ (fun _ => ?_) _
  | refine kr_forIn _ _ _ (fun _ _ => ?_) | refine kr_foldlM _ (fun _ _ => ?_) _ _ | split
  | assumption | dsimp only))

theorem kr_nth {α : Type} (xs : List α) (i : Nat) (w : String) : KR (nth xs i w) := kr_need _ _
theorem kr_maxOf (ts : List Exp) : KR (maxOf ts) := kr_need _ _

theorem kr_effectiveCount (size : Exp) (how : String) : KR (effectiveCount size how) := by
  unfold effectiveCount; kr_tac

theorem kr_sumGains (size : Exp) (how : String) : KR (sumGains size how) := by
  unfold sumGains
  have := kr_effectiveCount size how
  kr_tac

theorem kr_l2Shift (op : OpInfo) : KR (l2Shift op) := by unfold l2Shift; kr_tac

theorem kr_normOutput (op : OpInfo) (p : Option ParamScales) : KR (normOutput op p) := by
  unfold normOutput
  have := kr_l2Shift op
  kr_tac

theorem kr_dominantInputSize (op : OpInfo) : KR (dominantInputSize op) := by
  unfold dominantInputSize
  have := kr_maxOf op.inputSizes
  kr_tac

theorem kr_residualFactor (op : OpInfo) (p : Option ParamScales) (k : Exp) : KR (residualFactor op p k) := by
  unfold residualFactor; kr_tac

theorem kr_structureOf (op : OpInfo) (a : Assumptions) : KR (structureOf op a) := by unfold structureOf; kr_tac

theorem kr_rankOf (op : OpInfo) (a : Assumptions) : KR (rankOf op a) := by unfold rankOf; kr_tac

theorem kr_broadcastMeanOf (op : OpInfo) (a : Assumptions) : KR (broadcastMeanOf op a) := by
  unfold broadcastMeanOf; kr_tac

theorem kr_updateGains (fi fo : Exp) (how : String) (positions : Exp) (rank : Option RankSetting) :
    KR (updateGains fi fo how positions rank) := by
  have := kr_sumGains
  unfold updateGains flatCapped; kr_tac

theorem kr_propagationGain (fi fo : Exp) (s : Option Exp) : KR (propagationGain fi fo s) := by
  unfold propagationGain; kr_tac

theorem kr_updateGainsPart (fi fo : Exp) (how : String) (positions : Exp) (rank : Option RankSetting) (part : String) :
    KR (updateGainsPart fi fo how positions rank part) := by
  have := kr_updateGains fi fo how positions rank
  unfold updateGainsPart; kr_tac

theorem kr_propagationGainPart (fi fo : Exp) (s : Option Exp) (part : String) :
    KR (propagationGainPart fi fo s part) := by
  have := kr_propagationGain fi fo s
  unfold propagationGainPart; kr_tac

theorem kr_envStr (env : Env) (s : Str) : KR (env.str s) := by
  have := kr_structureOf
  cases s with
  | lit s => exact kr_pure _
  | var v =>
    cases v <;> first
      | exact kr_structureOf _ _
      | exact kr_pure _
      | exact kr_bind (kr_need _ _) fun _ => kr_need _ _

theorem kr_envVar (env : Env) (v : Var) : KR (env.var v) := by
  have := kr_rankOf
  cases v <;> simp only [Env.var] <;> kr_tac
  all_goals first | exact kr_broadcastMeanOf _ _ | exact kr_dominantInputSize _

theorem kr_itemRead (env : Env) (i : Nat) (r : ItemRead) : KR (env.itemRead i r) := by
  cases r <;> simp only [Env.itemRead] <;> kr_tac

theorem kr_claimValue (c : Claim) (name : String) : KR (c.value name) := by
  unfold Claim.value
  split <;> first | exact kr_pure _ | exact kr_throw _

theorem kr_optTerm (ts : List Exp) : KR (optTerm ts) := by
  unfold optTerm
  split <;> first | exact kr_pure _ | exact kr_map _ (kr_oneTerm _)

theorem kr_copyDeviation (env : Env) (input : Nat) (axis : String) : KR (env.copyDeviation input axis) := by
  unfold Env.copyDeviation
  have := kr_nth (α := Option (Option Exp))
  kr_tac

theorem kr_deviatingAlong (env : Env) (axis : String) : KR (env.deviatingAlong axis) := by
  unfold Env.deviatingAlong
  kr_tac

theorem kr_fixedSums (env : Env) (input : Nat) (axis : String) : KR (env.fixedSums input axis) := by
  unfold Env.fixedSums
  have := kr_nth (α := Bool)
  kr_tac

theorem kr_claimTerms (c : Claim) (args : List (String × List Exp)) (present : Bool) :
    KR (claimTerms c args present) := by
  unfold claimTerms
  refine kr_bind (kr_refuseNegated _ _) fun _ => kr_foldlM _ (fun b a => ?_) _ _
  have := kr_exponent c
  have := kr_present c
  kr_tac

theorem kr_presentEach (c : Claim) (inputs : List (String × Option Exp)) :
    ∀ (i : Nat) (ts : List (List (String × Rat))), KR (presentEach c inputs i ts)
  | _, [] => kr_pure _
  | i, t :: ts => kr_bind (kr_present _ _) fun _ => kr_bind (kr_presentEach c inputs (i + 1) ts) fun _ => kr_pure _

theorem kr_claimComponents (c : Claim) (args : List (String × List Exp)) : KR (claimComponents c args) := by
  unfold claimComponents
  exact kr_bind (kr_refuseNegated _ _) fun _ =>
    kr_foldlM _ (fun _ _ => kr_bind (kr_presentEach _ _ _ _) fun _ => kr_pure _) _ _

set_option maxHeartbeats 1000000 in
mutual
/-- Evaluating a rule expression only appends `require_le` checks. -/
theorem kr_eval (env : Env) : ∀ e : Expr, KR (eval env e)
  | .input i => by simp only [eval]; kr_tac
  | .change i => by simp only [eval]; kr_tac
  | .var v => by simp only [eval]; exact kr_envVar env v
  | .item r none => by
    simp only [eval]
    exact kr_bind (kr_need _ _) fun i => kr_itemRead env i r
  | .item r (some name) => by
    simp only [eval]
    split
    · exact kr_itemRead env _ r
    · exact kr_pure _
  | .each first body => by
    simp only [eval]
    exact kr_foldlM _ (fun _ i => kr_bind (kr_eval { env with item := some i } body) fun _ => kr_pure _) _ _
  | .attr a => by simp only [eval]; exact kr_pure _
  | .unit => by simp only [eval]; exact kr_pure _
  | .none => by simp only [eval]; exact kr_pure _
  | .sum a b => by
    have := kr_eval env a
    have := kr_eval env b
    simp only [eval]; kr_tac
  | .sub a b => by
    have := kr_eval env a
    have := kr_eval env b
    simp only [eval]; kr_tac
  | .scale c name term e => by
    have := kr_eval env e
    have := kr_claimValue c name
    simp only [eval]; kr_tac
  | .times e r => by
    have := kr_eval env e
    have := kr_envStr env r
    simp only [eval]; kr_tac
  | .cat a b => by
    have := kr_eval env a
    have := kr_eval env b
    simp only [eval]; kr_tac
  | .maxOf e => by
    have := kr_eval env e
    simp only [eval]; kr_tac
  | .prune e => by
    have := kr_eval env e
    simp only [eval]; kr_tac
  | .effectiveCount size how => by
    have := kr_eval env size
    have := kr_envStr env how
    have := kr_effectiveCount
    simp only [eval]; kr_tac
  | .saturate a b => by
    simp only [eval]
    refine kr_bind (kr_eval env.atExact a) fun as => ?_
    refine kr_bind (kr_oneTerm as) fun _ => ?_
    refine kr_bind (kr_eval env b) fun bs => ?_
    refine kr_bind (kr_oneTerm bs) fun _ => kr_pure _
  | .orElse a b => by
    have := kr_eval env a
    have := kr_eval env b
    simp only [eval]; kr_tac
  | .claim c args present => by
    have := kr_evalArgs env args
    have := kr_claimTerms c
    simp only [eval]; kr_tac
  | .term e i count => by
    have := kr_eval env e
    simp only [eval]
    cases count <;> simp only [] <;> kr_tac
  | .ite c a b => by
    have := kr_holds env c
    have := kr_eval env a
    have := kr_eval env b
    simp only [eval]; kr_tac
  | .case s cases => by
    have := kr_envStr env s
    simp only [eval]; kr_tac
    exact kr_evalCase env _ cases
  | .need e what => by
    have := kr_eval env e
    simp only [eval]; kr_tac
  | .under _ _ _ e | .testedUse _ _ _ _ e => by simp only [eval]; exact kr_eval env e
  | .letE name value body => by
    have := kr_eval env value
    have := kr_eval { env with bound := (name, []) :: env.bound } body
    simp only [eval]; kr_tac
    exact kr_eval _ body
  | .ref name => by simp only [eval]; exact kr_need _ _
  | .require e bound => by
    have := kr_eval env e
    have := kr_eval env bound
    simp only [eval]; kr_tac
  | .fail what => by simp only [eval]; kr_tac
  | .regime operand gain saturates _ => by
    have := kr_eval env operand
    have := kr_eval env gain
    simp only [eval]; kr_tac
  | .emit channel e => by
    have := kr_eval env e
    simp only [eval]; kr_tac
  | .deviation input axis otherwise => by
    have := kr_eval env otherwise
    simp only [eval]
    refine kr_bind (kr_copyDeviation env input axis) fun d => ?_
    cases d <;> simp only [] <;> first | exact kr_pure _ | assumption
  | .acting parts init grown d => by
    simp only [eval]
    exact kr_bind (kr_evalParts env 0 parts) fun _ => kr_actOn _ _ _ _ _
  | .actingClaim c args init grown d => by
    simp only [eval]
    exact kr_bind (kr_evalArgs env args) fun _ => kr_bind (kr_claimComponents c _) fun _ => kr_actOn _ _ _ _ _
  | .seq effect next => by
    have := kr_eval env effect
    have := kr_eval env next
    simp only [eval]; kr_tac
  | .updateGains fi fo how positions rank part => by
    have := kr_eval env fi
    have := kr_eval env fo
    have := kr_eval env positions
    have := kr_eval env rank
    have := kr_envStr env how
    simp only [eval]; kr_tac
    all_goals first | exact kr_optTerm _ | exact kr_updateGainsPart _ _ _ _ _ _
  | .sumGains size how => by
    have := kr_eval env size
    have := kr_envStr env how
    have := kr_sumGains
    simp only [eval]; kr_tac
  | .propagationGain fi fo share part => by
    have := kr_eval env fi
    have := kr_eval env fo
    have := kr_eval env share
    simp only [eval]; kr_tac
    all_goals first | exact kr_optTerm _ | exact kr_propagationGainPart _ _ _ _ | exact kr_propagationGain _ _ _

theorem kr_evalArgs (env : Env) : ∀ a : Args, KR (evalArgs env a)
  | .nil => by simp only [evalArgs]; exact kr_pure _
  | .cons name e rest => by
    have := kr_eval env e
    have := kr_evalArgs env rest
    simp only [evalArgs]; kr_tac

theorem kr_evalParts (env : Env) (i : Nat) : ∀ ps : Parts, KR (evalParts env i ps)
  | .nil => by simp only [evalParts]; exact kr_pure _
  | .cons e rest => by
    have := kr_eval env e
    have := kr_evalParts env (i + 1) rest
    simp only [evalParts]; kr_tac

theorem kr_evalCase (env : Env) (v : String) : ∀ cs : Cases, KR (evalCase env v cs)
  | .nil => by simp only [evalCase]; exact kr_throw _
  | .cons values e rest => by
    have := kr_eval env e
    have := kr_evalCase env v rest
    simp only [evalCase]; kr_tac

theorem kr_holds (env : Env) : ∀ c : Cond, KR (holds env c)
  | .absent e => by
    have := kr_eval env e
    simp only [holds]; kr_tac
  | .flag f => by simp only [holds]; exact kr_pure _
  | .deviatingAlong axis => by
    simp only [holds]
    exact kr_deviatingAlong env axis
  | .onCopies input axis => by
    simp only [holds]
    exact kr_bind (kr_copyDeviation env input axis) fun _ => kr_pure _
  | .fixedSums input axis => by
    simp only [holds]
    exact kr_fixedSums env input axis
  | .strIn s values => by
    have := kr_envStr env s
    simp only [holds]; kr_tac
  | .le a b => by
    have := kr_eval env a
    have := kr_eval env b
    simp only [holds]; kr_tac
  | .not c => by
    have := kr_holds env c
    simp only [holds]; kr_tac
  | .and a b => by
    have := kr_holds env a
    have := kr_holds env b
    simp only [holds]; kr_tac
  | .or a b => by
    have := kr_holds env a
    have := kr_holds env b
    simp only [holds]; kr_tac
end

/-- The generated delta rules only append `require_le` checks. -/
theorem kr_runDelta (op : OpInfo) (rs : RuleSet) (xs : List Exp) (ds : List (Option Exp)) (p : Option ParamScales)
    (ctx : Ctx) : KR (rs.runDelta op xs ds p ctx) := kr_eval _ _

/-- The delta rule of every op kind only appends `require_le` checks. -/
theorem kr_delta (op : OpInfo) (xs : List Exp) (ds : List (Option Exp)) (p : Option ParamScales) (ctx : Ctx) :
    KR (delta op xs ds p ctx) := by
  unfold delta
  kr_tac
  all_goals exact kr_runDelta op _ _ _ _ _

/-- Every term at most `t` on every axis: so is their max. -/
theorem get_maxList_le_of {ts : List Exp} {m t : Exp} (h : maxList ts = some m)
    (hle : ∀ t' ∈ ts, ∀ x, get t' x ≤ get t x) : ∀ x, get m x ≤ get t x := by
  cases ts with
  | nil => simp [maxList] at h
  | cons e es =>
    simp only [maxList, Option.some.injEq] at h
    subst h
    have key : ∀ (es : List Exp) (acc : Exp), (∀ x, get acc x ≤ get t x) → (∀ t' ∈ es, ∀ x, get t' x ≤ get t x) →
        ∀ x, get (es.foldl Exp.max acc) x ≤ get t x := by
      intro es
      induction es with
      | nil => intro acc hacc _; simpa using hacc
      | cons f fs ih =>
        intro acc hacc hfs
        simp only [List.foldl_cons]
        refine ih _ (fun x => ?_) (fun t' ht' => hfs t' (List.mem_cons_of_mem _ ht'))
        rw [get_max]
        exact max_le (hacc x) (hfs f List.mem_cons_self x)
    exact key es e (hle e List.mem_cons_self) (fun t' ht' => hle t' (List.mem_cons_of_mem _ ht'))

end TensorEngine.Rules
