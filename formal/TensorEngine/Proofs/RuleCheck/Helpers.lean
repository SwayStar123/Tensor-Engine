/- `sumGains`, `updateGains(Part)`, `propagationGain(Part)`, `depthCoherencePolicy` and `actingRoutes` equal what
   `Rules/GenHelpers.lean` generates from the Python source (`rulelang/helpers.py`, which `rules.py` evaluates;
   `rules.depth_coherence`, `rules.acting_routes`), so a change to either alone fails the build. The language's own
   operations (`effectiveCount`, `prune`) and the context readers stay one implementation per interpreter. -/
import TensorEngine.Rules.GenHelpers

namespace TensorEngine.Rules

/-- The environment `rulelang.semantics.helper` evaluates a shared helper in: its arguments alone. -/
def helperEnv (bound : List (String × List Exp)) : Env :=
  { op := { kind := "" }, xs := [], p := none, ctx := {}, bound }

/-- Arguments of one combination have at most one term each, so nothing is refused as negated. -/
theorem refuseNegated_of_single (c : Claim) :
    ∀ {args : List (String × List Exp)} {env : List (String × Exp)}, combinations args = [env] →
      refuseNegated c args = pure ()
  | [], _, _ => rfl
  | (_, []) :: rest, _, h => by
    simp only [combinations] at h
    simpa using refuseNegated_of_single c h
  | (_, [_]) :: rest, _, h => by
    simp only [combinations, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.map_eq_singleton_iff] at h
    obtain ⟨_, hr, _⟩ := h
    simpa using refuseNegated_of_single c hr
  | (_, _ :: _ :: _) :: rest, _, h => by
    simp only [combinations] at h
    have empty : ∀ l : List Exp, l.flatMap (fun _ => ([] : List (List (String × Exp)))) = [] := by
      intro l; induction l <;> simp_all
    cases hc : combinations rest <;> simp [hc, List.flatMap_cons, empty] at h

/-- A claim read at one term per present argument is its single reading. -/
theorem claimTerms_one {c : Claim} {args : List (String × List Exp)} {env : List (String × Exp)} {present : Bool}
    (h : combinations args = [env]) :
    claimTerms c args present = if present then c.present (env.map fun (n, v) => (n, some v)) else c.exponent env := by
  have nil : HAppend.hAppend ([] : List Exp) = id := funext List.nil_append
  cases present <;> simp [claimTerms, h, nil, refuseNegated_of_single c h]

theorem present_no_cap (c : Claim) (a b e x : Option Exp) :
    c.present [("update", a), ("fan_in", b), ("rank", e), ("cap", none), ("x", x)] =
      c.present [("update", a), ("fan_in", b), ("rank", e), ("x", x)] := by
  simp [Claim.present, List.filterMap_cons]

theorem mapM_length {α β ε : Type} (f : α → Except ε β) :
    ∀ (l : List α) (r : List β), l.mapM f = .ok r → r.length = l.length
  | [], r, h => by cases h; rfl
  | x :: l, r, h => by
    rw [List.mapM_cons] at h
    cases hx : f x with
    | error e => rw [hx] at h; cases h
    | ok y =>
      cases hl : l.mapM f with
      | error e => rw [hx, hl] at h; cases h
      | ok ys =>
        rw [hx, hl] at h
        cases h
        simp [mapM_length f l ys hl]

/-- Readers of a two-term claim's terms agree once they agree on pairs. -/
theorem two_terms {α : Type} (c : Claim) (env : List (String × Exp)) (hc : c.terms.length = 2)
    (f g : List Exp → RuleM α) (h : ∀ a b, f [a, b] = g [a, b]) : c.exponent env >>= f = c.exponent env >>= g := by
  unfold Claim.exponent
  cases hm : c.terms.mapM (c.termValue env) with
  | error e => rfl
  | ok ts =>
    have hl : ts.length = 2 := (mapM_length _ _ _ hm).trans hc
    match ts, hl with
    | [a, b], _ => exact h a b

theorem sumGains_generated (size : Exp) (how : String) :
    eval (helperEnv [("size", [size])]) (GenHelpers.sumGains how) = sumGains size how := by
  simp [GenHelpers.sumGains, helperEnv, eval, evalArgs, sumGains, oneTerm, Env.str, need]
  exact bind_congr fun eff => by rw [claimTerms_one rfl]; rfl

/-- `rules.update_gains`' rank arguments: a cap, or an `ExactRank`'s r. -/
def capOf : Option RankSetting → List Exp
  | some (.cap R) => [R]
  | _ => []

def exactOf : Option RankSetting → List Exp
  | some (.exact r) => [r]
  | _ => []

theorem updateGains_generated (fi fo positions : Exp) (how part : String) (rank : Option RankSetting)
    (hp : part = "whole" ∨ part = "coherent" ∨ part = "own") :
    eval (helperEnv [("fan_in", [fi]), ("span", [fi.min fo]), ("positions", [positions]), ("cap", capOf rank),
        ("exact", exactOf rank)]) (GenHelpers.updateGains how part) =
      updateGainsPart fi fo how positions rank part := by
  rcases hp with rfl | rfl | rfl <;> rcases rank with _ | (R | r) <;>
    simp [GenHelpers.updateGains, helperEnv, capOf, exactOf, eval, evalArgs, holds, updateGainsPart, updateGains,
      flatCapped, oneTerm, Env.str, need, claimTerms_one, combinations, present_no_cap]
  all_goals
    split
    · rw [map_eq_pure_bind]
      exact two_terms _ _ rfl _ _ fun a b => by simp [nth, need]
    · rfl

theorem propagationGain_generated (fi fo : Exp) (share : Option Exp) (part : String)
    (hp : part = "whole" ∨ part = "built" ∨ part = "clt") (hs : share.isSome ∨ part ≠ "built") :
    eval (helperEnv [("fan_in", [fi]), ("fan_out", [fo]), ("share", share.toList)]) (GenHelpers.propagationGain part) =
      propagationGainPart fi fo share part := by
  rcases hp with rfl | rfl | rfl <;> rcases share with _ | s <;>
    simp [GenHelpers.propagationGain, helperEnv, eval, evalArgs, holds, propagationGainPart, propagationGain, maxOf,
      Env.str, need, claimTerms_one, combinations] at hs ⊢
  all_goals
    rw [map_eq_pure_bind]
    exact two_terms _ _ rfl _ _ fun a b => by simp [nth, need, Exp.maxList]

theorem depthCoherence_generated (own : String) :
    ∀ r ∈ GenHelpers.depthCoherence, depthCoherencePolicy r.1 r.2.1 own = r.2.2.getD own := by
  simp [GenHelpers.depthCoherence, depthCoherencePolicy]

theorem actingRoutes_generated : ∀ r ∈ GenHelpers.actingRoutes, actingRoutes r.1 r.2.1 = (r.2.2.1, r.2.2.2) := by
  decide

end TensorEngine.Rules
