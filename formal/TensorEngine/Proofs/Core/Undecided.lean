/- Two init-coherence reads the replay does not name decided (`Linear.lean`). A decided condition whose branches
   agree (`branchesAgree`) is no read: either branch gives the same terms and neither has effects
   (`branchesAgree_eval`, `branchesAgree_pure`). Not proved: that `Expr.specialize`'s shortcut for it (it drops exactly
   the condition's decided read and keeps the other branch's reads and claims) applies only there. `specialize` is a
   `partial def` with no equations, so this is read from the code, where `branchesAgree` itself guards it.
   `eval ... |>.run' {}` runs from an empty effect state: `eval` only appends effects and never reads the state (no
   `get` in `Rules/Lang.lean`), so its terms do not depend on it; also by inspection, not proved.
   An averaged count the engine reads coherent on its stated premise (`Cert.averagePremised`) is named nowhere
   (`averaged_read`): its entry is that count alone (`averagedPremised_entry`), its premise stated and not decided
   (`averagePremised_stated`). An average the core decides no overlap for, read with none on its stated premise
   (`Cert.overlapPremised`), has no engine overlap entry or collision floor (`overlapPremised_stated`). -/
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

/-- Bookkeeping: what the core checked of a premised read, not that the no-overlap arm is valid (a stated premise). -/
theorem overlapPremised_stated {c : Cert} {j : Nat} {g : GOp} {op : OpInfo} {a : Assumptions}
    (h : c.overlapPremised j g op a = true) :
    (c.coreOverlap j).isNone = true ∧ (acrossOverlapOf op a).isNone = true ∧ op.meanCollision.isNone = true ∧
      ∃ family, (acrossOverlapReading, family) ∈ Generated.readingsAt ∧
        c.statedFor g.out s!"{family} at {g.out}" = true ∧ (c.decided.lookup s!"{family} at {g.out}").isNone = true := by
  unfold Cert.overlapPremised at h
  simp only [Bool.and_eq_true, List.any_eq_true, beq_iff_eq] at h
  obtain ⟨⟨⟨h1, h2⟩, h3⟩, ⟨key, family⟩, hm, hr⟩ := h
  have hk : key = acrossOverlapReading := hr.1.1
  subst hk
  exact ⟨h1, h2, h3, family, hm, hr.1.2, hr.2⟩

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
