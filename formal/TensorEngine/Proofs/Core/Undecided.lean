/- Two init-coherence reads the replay does not name decided (`Linear.lean`). A decided condition whose branches
   agree (`branchesAgree`) is no read: either branch gives the same terms and neither has effects
   (`branchesAgree_eval`); the other branch's own reads and claims stay. An averaged count the engine reads coherent
   on its stated premise (`Cert.averagePremised`) is named nowhere (`averaged_read`): its entry is that count alone
   (`averagedPremised_entry`), its premise stated and not decided (`averagePremised_stated`). -/
import TensorEngine.Core.CertData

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

/-- An effect: what a branch would add beyond its terms. -/
def isEffect : Expr → Bool
  | .emit .. | .require .. | .regime .. | .acting .. | .actingClaim .. => true
  | _ => false

/-- Neither branch has an effect. -/
theorem branchesAgree_pure {env : Env} {a b : Expr} (h : branchesAgree env a b = true) :
    a.has isEffect = false ∧ b.has isEffect = false := by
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
    averagedPremised a g.out !g.sums.isEmpty = true ∧ ∃ premise, (averagedReading, premise) ∈ Generated.rests ∧
      premise ∈ c.stated ∧ (c.decided.lookup premise).isNone = true := by
  unfold Cert.averagePremised at h
  rw [Bool.and_eq_true, List.any_eq_true] at h
  obtain ⟨hp, ⟨key, premise⟩, hm, hq⟩ := h
  rw [Bool.and_eq_true, Bool.and_eq_true, beq_iff_eq, List.contains_iff_mem] at hq
  rw [← hq.1.1] at hm
  exact ⟨hp, premise, hm, hq.1.2, hq.2⟩

end TensorEngine.Core.Cert
