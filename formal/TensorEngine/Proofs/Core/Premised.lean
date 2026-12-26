/- Where a premise may be read (`Cert.premised`): a decision of the engine's Python withdraws a premise's statement only
   at the ops its `decided` line names, at every op if it names none (`decidedHere_iff`, `premised_unscoped`; `line`
   lets no failed line, and no line of a premise on the whole model, name ops), and a premise no line decides is read
   exactly where it is stated (`premised_undecided`). -/
import TensorEngine.Core.CertData

namespace TensorEngine.Core.Cert

/-- `p` is decided at `out` iff one of its decided lines names no op or names `out`. -/
theorem decidedHere_iff (c : Cert) (out p : String) :
    c.decidedHere out p = true ↔ ∃ ops, (p, ops) ∈ c.decidedOps ∧ ∀ os ∈ ops, out ∈ os := by
  unfold Cert.decidedHere
  simp only [List.any_eq_true, Bool.and_eq_true, beq_iff_eq, Prod.exists, Option.all_eq_true, List.contains_iff_mem]
  constructor
  · rintro ⟨q, ops, hm, rfl, ho⟩
    exact ⟨ops, hm, ho⟩
  · rintro ⟨ops, hm, ho⟩
    exact ⟨p, ops, hm, rfl, ho⟩

/-- `p` is read at `out` iff it is stated for `out` and not decided there. -/
theorem premised_iff (c : Cert) (out p : String) :
    c.premised out p = true ↔ c.statedFor out p = true ∧ c.decidedHere out p = false := by
  simp [Cert.premised]

/-- A premise with a decided line naming no op is read nowhere. -/
theorem premised_unscoped (c : Cert) (out p : String) (hm : (p, none) ∈ c.decidedOps) : c.premised out p = false := by
  have hd : c.decidedHere out p = true := (decidedHere_iff c out p).2 ⟨none, hm, by simp⟩
  simp [Cert.premised, hd]

/-- A premise no decided line names is read exactly where it is stated. -/
theorem premised_undecided (c : Cert) (out p : String) (ho : ∀ ops, (p, ops) ∉ c.decidedOps) :
    c.premised out p = c.statedFor out p := by
  have h : c.decidedHere out p = false := by
    cases hh : c.decidedHere out p
    · rfl
    · obtain ⟨ops, hm, -⟩ := (decidedHere_iff c out p).1 hh
      exact absurd hm (ho ops)
  simp [Cert.premised, h]

end TensorEngine.Core.Cert
