/- A rule only ever appends `require_le` checks: `KR m` says a successful run of `m` extends the recorded checks.
   Every helper and the delta rule of every op kind keep them, so in `forward` (the primitive's forward terms, then
   the grown part's change terms) the checks of the first part are a prefix of the final ones: a per-op theorem
   about the first part that needs its own checks to hold (`forward_residual_sound`) gets them from the whole run's. -/
import TensorEngine.Proofs.RuleCheck.BackwardBasic
import TensorEngine.Proofs.RuleCheck.Forward3Basic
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

/-- Discharge a `KR` goal by structure. -/
macro "kr_tac" : tactic => `(tactic| repeat' (first
  | exact kr_pure _ | exact kr_throw _ | exact kr_need _ _ | exact kr_requireLe _ _ | exact kr_present _ _
  | exact kr_exponent _ _ | exact kr_lift _ | exact kr_emit _ _
  | refine kr_bind ?_ (fun _ => ?_) | refine kr_ite _ ?_ ?_ | refine kr_map _ ?_ | refine kr_mapM _ (fun _ => ?_) _
  | refine kr_forIn _ _ _ (fun _ _ => ?_) | split
  | assumption | dsimp only))

theorem kr_nth {α : Type} (xs : List α) (i : Nat) (w : String) : KR (nth xs i w) := kr_need _ _
theorem kr_bounded (x : Exp) : KR (bounded x) := kr_requireLe _ _
theorem kr_ctxFactor (ctx : Ctx) : KR (ctxFactor ctx) := kr_need _ _
theorem kr_maxOf (ts : List Exp) : KR (maxOf ts) := kr_need _ _

theorem kr_effectiveCount (size : Exp) (how : String) (d : Exp) : KR (effectiveCount size how d) := by
  unfold effectiveCount; kr_tac

theorem kr_sumGains (size : Exp) (how : String) (d : Exp) : KR (sumGains size how d) := by
  unfold sumGains
  have := kr_effectiveCount size how d
  kr_tac

theorem kr_alignedGain (size : Exp) (how : String) : KR (alignedGain size how) := by
  unfold alignedGain
  have := kr_sumGains size how one
  have := kr_effectiveCount size how one
  kr_tac

theorem kr_l2Shift (op : OpInfo) : KR (l2Shift op) := by unfold l2Shift; kr_tac

theorem kr_normOutput (op : OpInfo) (p : Option ParamScales) : KR (normOutput op p) := by
  unfold normOutput
  have := kr_l2Shift op
  kr_tac

theorem kr_concatTotal (op : OpInfo) : KR (concatTotal op) := by
  unfold concatTotal
  have := kr_maxOf op.inputSizes
  kr_tac

theorem kr_concat (op : OpInfo) (parts : List (Option Exp)) : KR (concat op parts) := by
  unfold concat
  have := kr_concatTotal op
  kr_tac

theorem kr_productDelta (a da b db : Option Exp) (g : Exp) : KR (productDelta a da b db g) := by
  unfold productDelta; kr_tac

theorem kr_hyperMixed (op : OpInfo) (d : Option Exp) (devs means : List Exp) (g : Exp) :
    KR (hyperMixed op d devs means g) := by
  unfold hyperMixed; kr_tac

theorem kr_residualFactor (op : OpInfo) (p : Option ParamScales) (k : Exp) : KR (residualFactor op p k) := by
  unfold residualFactor; kr_tac

theorem kr_structureOf (op : OpInfo) (a : Assumptions) : KR (structureOf op a) := by unfold structureOf; kr_tac

theorem kr_rankOf (op : OpInfo) (a : Assumptions) : KR (rankOf op a) := by unfold rankOf; kr_tac

theorem kr_updateGains (fi fo : Exp) (how : String) (positions : Exp) (rank : Option Exp) :
    KR (updateGains fi fo how positions rank) := by
  have := kr_sumGains
  unfold updateGains; kr_tac

theorem kr_propagationGain (fi fo : Exp) (s : Option Exp) : KR (propagationGain fi fo s) := by
  unfold propagationGain; kr_tac

theorem kr_depthReadLogitChanges (op : OpInfo) (ds : List (Option Exp)) (p : Option ParamScales) (a : Assumptions) :
    KR (depthReadLogitChanges op ds p a) := by
  unfold depthReadLogitChanges
  have := kr_structureOf
  have := kr_rankOf
  have := kr_updateGains
  have := kr_propagationGain op.outputSize Exp.one (shareOf op a)
  kr_tac

/-- The delta rule of every op kind only appends `require_le` checks. -/
theorem kr_delta (op : OpInfo) (xs : List Exp) (ds : List (Option Exp)) (p : Option ParamScales) (ctx : Ctx) :
    KR (delta op xs ds p ctx) := by
  unfold delta
  have h1 := kr_effectiveCount
  have h2 := kr_sumGains
  have h3 := kr_alignedGain
  have h4 := kr_normOutput
  have h5 := kr_concat
  have h6 := kr_productDelta
  have h7 := kr_residualFactor
  have h8 := kr_nth (α := Exp)
  have h9 := kr_nth (α := Option Exp)
  have h10 := kr_ctxFactor
  have h11 := kr_bounded
  have h12 := kr_structureOf
  have h13 := kr_rankOf
  have h14 := kr_updateGains
  have h15 := kr_propagationGain
  have h16 := kr_depthReadLogitChanges
  have h17 := kr_hyperMixed
  kr_tac
  all_goals first
    | exact h4 _ _ | exact h8 _ _ _ | exact h9 _ _ _ | exact h15 _ _ _ | exact h16 _ _ _ _
    | exact h17 _ _ _ _ _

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
