/- Which rules emit: `KE m` says the computation leaves the emitted terms unchanged. Every helper and the delta rule of
   every op kind except `linear` and `grouped` (the kinds that call `emit`) keep them; so `deltaChannels` of any other op is
   just its three channels' delta terms. -/
import TensorEngine.Proofs.RuleCheck.BackwardBasic
import TensorEngine.Proofs.RuleCheck.Forward3Basic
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

/-- Discharge a `KE` goal by structure. -/
macro "ke_tac" : tactic => `(tactic| repeat' (first
  | exact ke_pure _ | exact ke_throw _ | exact ke_need _ _ | exact ke_requireLe _ _ | exact ke_present _ _
  | exact ke_exponent _ _ | exact ke_lift _
  | refine ke_bind ?_ (fun _ => ?_) | refine ke_ite _ ?_ ?_ | refine ke_map _ ?_ | refine ke_mapM _ (fun _ => ?_) _
  | refine ke_forIn _ _ _ (fun _ _ => ?_) | split
  | assumption | dsimp only))

theorem ke_nth {α : Type} (xs : List α) (i : Nat) (w : String) : KE (nth xs i w) := ke_need _ _
theorem ke_bounded (x : Exp) : KE (bounded x) := ke_requireLe _ _
theorem ke_ctxFactor (ctx : Ctx) : KE (ctxFactor ctx) := ke_need _ _
theorem ke_maxOf (ts : List Exp) : KE (maxOf ts) := ke_need _ _

theorem ke_effectiveCount (size : Exp) (how : String) (d : Exp) : KE (effectiveCount size how d) := by
  unfold effectiveCount; ke_tac

theorem ke_sumGains (size : Exp) (how : String) (d : Exp) : KE (sumGains size how d) := by
  unfold sumGains
  have := ke_effectiveCount size how d
  ke_tac

theorem ke_alignedGain (size : Exp) (how : String) : KE (alignedGain size how) := by
  unfold alignedGain
  have := ke_sumGains size how one
  have := ke_effectiveCount size how one
  ke_tac

theorem ke_l2Shift (op : OpInfo) : KE (l2Shift op) := by unfold l2Shift; ke_tac

theorem ke_normOutput (op : OpInfo) (p : Option ParamScales) : KE (normOutput op p) := by
  unfold normOutput
  have := ke_l2Shift op
  ke_tac

theorem ke_concatTotal (op : OpInfo) : KE (concatTotal op) := by
  unfold concatTotal
  have := ke_maxOf op.inputSizes
  ke_tac

theorem ke_concat (op : OpInfo) (parts : List (Option Exp)) : KE (concat op parts) := by
  unfold concat
  have := ke_concatTotal op
  ke_tac

theorem ke_productDelta (a da b db : Option Exp) (g : Exp) : KE (productDelta a da b db g) := by
  unfold productDelta; ke_tac

theorem ke_valueChangeGains (size : Exp) (a : Assumptions) : KE (valueChangeGains size a) := by
  unfold valueChangeGains
  have := ke_sumGains size
  ke_tac
  all_goals exact this _ one

theorem ke_averagedProductDelta (w : Exp) (dws : List (Option Exp)) (v : Exp) (dv : Option Exp) (size : Exp)
    (a : Assumptions) : KE (averagedProductDelta w dws v dv size a) := by
  unfold averagedProductDelta
  have := ke_alignedGain size a.activationAlignment
  have := ke_valueChangeGains size a
  have := ke_productDelta
  ke_tac
  all_goals exact this _ _ _ _ _

theorem ke_structureOf (op : OpInfo) (a : Assumptions) : KE (structureOf op a) := by unfold structureOf; ke_tac

theorem ke_rankOf (op : OpInfo) (a : Assumptions) : KE (rankOf op a) := by unfold rankOf; ke_tac

theorem ke_updateGains (fi fo : Exp) (how : String) (positions : Exp) (rank : Option Exp) :
    KE (updateGains fi fo how positions rank) := by
  have := ke_sumGains
  unfold updateGains
  ke_tac

theorem ke_depthReadLogitChanges (op : OpInfo) (ds : List (Option Exp)) (p : Option ParamScales) (a : Assumptions) :
    KE (depthReadLogitChanges op ds p a) := by
  unfold depthReadLogitChanges
  have := ke_structureOf
  have := ke_rankOf
  have := ke_updateGains
  ke_tac

theorem ke_residualFactor (op : OpInfo) (p : Option ParamScales) (k : Exp) : KE (residualFactor op p k) := by
  unfold residualFactor; ke_tac

theorem ke_hyperMixed (op : OpInfo) (d : Option Exp) (devs means : List Exp) (g : Exp) :
    KE (hyperMixed op d devs means g) := by
  unfold hyperMixed; ke_tac

/-- The delta rule of every op kind but `linear` and `grouped` emits nothing. -/
theorem ke_delta (op : OpInfo) (hl : op.kind ≠ "linear") (hg : op.kind ≠ "grouped")
    (xs : List Exp) (ds : List (Option Exp))
    (p : Option ParamScales) (ctx : Ctx) : KE (delta op xs ds p ctx) := by
  have hbl : (op.kind == "linear") = false := by simpa using hl
  have hbg : (op.kind == "grouped") = false := by simpa using hg
  unfold delta
  simp only [hbl, hbg, Bool.or_false, Bool.false_eq_true, ↓reduceIte]
  have h1 := ke_effectiveCount
  have h2 := ke_sumGains
  have h3 := ke_alignedGain
  have h4 := ke_normOutput
  have h5 := ke_concat
  have h6 := ke_productDelta
  have h7 := ke_residualFactor
  have h8 := ke_nth (α := Exp)
  have h9 := ke_nth (α := Option Exp)
  have h10 := ke_ctxFactor
  have h11 := ke_bounded
  have h12 := ke_depthReadLogitChanges
  have h13 := ke_hyperMixed
  have h14 := ke_averagedProductDelta
  ke_tac
  all_goals first
    | exact h1 _ _ _ | exact h2 _ _ _ | exact h3 _ _ | exact h4 _ _ | exact h5 _ _ | exact h6 _ _ _ _ _
    | exact h7 _ _ _ | exact h8 _ _ _ | exact h9 _ _ _ | exact h10 _ | exact h11 _ | exact h12 _ _ _ _
    | exact h13 _ _ _ _ _ | exact h14 _ _ _ _ _ _

end TensorEngine.Rules
