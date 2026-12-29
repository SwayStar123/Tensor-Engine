/- Two init-coherence reads the replay does not name decided (`Linear.lean`). A decided condition whose branches
   agree (`branchesAgree`) is no read: either branch gives the same terms and neither has effects
   (`branchesAgree_eval`, `branchesAgree_pure`). Not proved: that `Expr.specialize`'s shortcut for it (it drops exactly
   the condition's decided read and keeps the other branch's reads and claims) applies only there. `specialize` is a
   `partial def` with no equations, so this is read from the code, where `branchesAgree` itself guards it.
   `eval ... |>.run' {}` runs from an empty effect state: `eval` only appends effects and never reads the state (no
   `get` in `Rules/Lang.lean`), so its terms do not depend on it; also by inspection, not proved.
   A broadcast sum's mean is no read where its copies do not grow: `specialize` drops the coherent term there, and
   the larger term evaluates the same without it (`meanFree_eval`; at the bound mean, `meanFree_terms` for every other).
   An averaged count the engine reads coherent on its stated premise (`Cert.averagePremised`) is named nowhere
   (`averaged_read`): its entry is that count alone (`averagedPremised_entry`), its premise stated and not decided
   (`averagePremised_stated`). -/
import TensorEngine.Core.Cert

namespace TensorEngine.Rules

/-- Whichever branch a condition takes, the terms are the same. -/
theorem branchesAgree_eval {env : Env} {a b : Expr} (h : branchesAgree env a b = true) (x : Bool) :
    (eval env (if x then a else b)).run' {} = (eval env a).run' {} := by
  unfold branchesAgree at h
  simp only [Bool.and_eq_true] at h
  obtain ⟨-, hm⟩ := h
  cases x
  · show (eval env b).run' {} = (eval env a).run' {}
    rcases ha : (eval env a).run' {} with _ | xs <;> rcases hb : (eval env b).run' {} with _ | ys <;>
      simp only [ha, hb, Bool.false_eq_true, beq_iff_eq] at hm
    rw [hm]
  · rfl

/-- Neither branch has an effect. -/
theorem branchesAgree_pure {env : Env} {a b : Expr} (h : branchesAgree env a b = true) :
    a.has Expr.effect = false ∧ b.has Expr.effect = false := by
  unfold branchesAgree at h
  simp only [Bool.and_eq_true, Bool.not_eq_true'] at h
  exact h.1

/-- A mean-free broadcast sum's larger term evaluates to its independent term alone: the rewrite `Expr.specialize`
    makes (dropping the coherent term and its read of the mean) changes no evaluated term. -/
theorem meanFree_eval {env : Env} {t b : Expr} (h : meanFree env t b = true) :
    (eval env (.maxOf (.cat (.sum t (.var .broadcastMean)) b))).run' {} = (eval env (.maxOf b)).run' {} := by
  unfold meanFree at h
  simp only [Bool.and_eq_true] at h
  obtain ⟨⟨-, hm⟩, -⟩ := h
  split at hm
  · next xs ys hx hy => rw [hx, hy, beq_iff_eq.mp hm]
  · exact absurd hm (by simp)

/-- The guard's other facts: the coherent and independent terms are one same term `x`, read without effects, and the
    mean is none or at most 1 (why the rewrite holds at every such mean, an argument and not a proof). -/
theorem meanFree_terms {env : Env} {t b : Expr} (h : meanFree env t b = true) :
    t.has Expr.effect = false ∧ ∃ x m, (eval env t).run' {} = .ok [x] ∧ (eval env b).run' {} = .ok [x] ∧
      (broadcastMeanOf env.op env.ctx.assumptions).run' {} = .ok m ∧ ∀ e ∈ m, e.le Exp.one = true := by
  unfold meanFree at h
  simp only [Bool.and_eq_true, Bool.not_eq_true'] at h
  obtain ⟨⟨hp, -⟩, hm⟩ := h
  refine ⟨hp, ?_⟩
  split at hm
  · next x y m ht hb hmean =>
    simp only [Bool.and_eq_true, beq_iff_eq, Option.all_eq_true_iff_get] at hm
    refine ⟨x, m, ht, hm.1 ▸ hb, hmean, fun e he => ?_⟩
    cases m with
    | none => cases he
    | some e' =>
      cases he
      exact hm.2 rfl
  · exact absurd hm (by simp)

/-- On its premise an averaged count's coherent read is named nowhere. -/
theorem averaged_read (env : Env) (own : Own) (hp : own.averaged = true) :
    Flag.decided env own .coherentAverage = none := by
  simp [Flag.decided, hp]

/-- The premise reads the engine's entry: the averaged count alone, at an op summing no coordinate. -/
theorem averagedPremised_entry {a : Assumptions} {out : String} {sums : Bool}
    (h : averagedPremised a out sums = true) :
    sums = false ∧ ∃ dims, (a.initCoherent.bind (·.lookup out)) = some dims ∧ dims.map (·.1) = [averagedCount] := by
  unfold averagedPremised at h
  simp only [Bool.and_eq_true, Bool.not_eq_true', Option.any_eq_true, beq_iff_eq] at h
  exact ⟨h.1, h.2⟩

end TensorEngine.Rules

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

theorem averagePremised_stated {c : Cert} {g : GOp} {a : Assumptions} (h : c.averagePremised g a = true) :
    averagedPremised a g.out (!g.sums.isEmpty) = true ∧ ∃ premise, (averagedReading, premise) ∈ Generated.rests ∧
      premise ∈ c.stated ∧ (c.decided.lookup premise).isNone = true := by
  unfold Cert.averagePremised at h
  rw [Bool.and_eq_true, List.any_eq_true] at h
  obtain ⟨hp, ⟨key, premise⟩, hm, hq⟩ := h
  rw [Bool.and_eq_true, Bool.and_eq_true, beq_iff_eq, List.contains_iff_mem] at hq
  rw [hq.1.1] at hm
  exact ⟨hp, premise, hm, hq.1.2, hq.2⟩

/-- The inputs' true scales are one of the choices, so imposing every choice's rows imposes the true one's. -/
theorem choices_complete : ∀ (xss : List (List Exp)) (ys : List Exp), ys.length = xss.length →
    (∀ (i : Nat) (y : Exp) (xs : List Exp), ys[i]? = some y → xss[i]? = some xs → y ∈ xs) → ys ∈ choices xss
  | [], [], _, _ => by simp [choices]
  | [], _ :: _, h, _ => by simp at h
  | _ :: _, [], h, _ => by simp at h
  | xs :: rest, y :: ys, h, hm => by
    simp only [choices, List.mem_flatMap, List.mem_map]
    exact ⟨y, hm 0 y xs rfl rfl, ys,
      choices_complete rest ys (by simpa using h) fun i y' xs' h1 h2 => hm (i + 1) y' xs' h1 h2, rfl⟩

end TensorEngine.Core.Cert
