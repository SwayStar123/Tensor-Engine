/- Where a premise may be read (`Cert.premised`): a decision of the engine's Python withdraws a premise's statement only
   at the ops its `decided` line names, at every op if it names none (`decidedHere_iff`); a failed decision withdraws it
   everywhere (`premised_failed`), and a premise no line decides is read exactly where it is stated
   (`premised_undecided`). -/
import TensorEngine.Core.CertData

namespace TensorEngine.Core.Cert

/-- `p` is decided at `out` iff some decided line of it failed, or some names no op or names `out`. -/
theorem decidedHere_iff (c : Cert) (out p : String) :
    c.decidedHere out p = true ↔ (∃ how, (p, how) ∈ c.decided ∧ how.startsWith "failed" = true) ∨
      ∃ ops, (p, ops) ∈ c.decidedOps ∧ ∀ os ∈ ops, out ∈ os := by
  unfold Cert.decidedHere
  simp only [Bool.or_eq_true, List.any_eq_true, Bool.and_eq_true, beq_iff_eq, Prod.exists, Option.all_eq_true,
    List.contains_iff_mem]
  constructor
  · rintro (⟨q, how, hm, rfl, hf⟩ | ⟨q, ops, hm, rfl, ho⟩)
    · exact Or.inl ⟨how, hm, hf⟩
    · exact Or.inr ⟨ops, hm, ho⟩
  · rintro (⟨how, hm, hf⟩ | ⟨ops, hm, ho⟩)
    · exact Or.inl ⟨p, how, hm, rfl, hf⟩
    · exact Or.inr ⟨p, ops, hm, rfl, ho⟩

/-- `p` is read at `out` iff it is stated for `out` and not decided there. -/
theorem premised_iff (c : Cert) (out p : String) :
    c.premised out p = true ↔ c.statedFor out p = true ∧ c.decidedHere out p = false := by
  simp [Cert.premised]

/-- A premise the engine decided failed is read nowhere. -/
theorem premised_failed (c : Cert) (out p how : String) (hm : (p, how) ∈ c.decided)
    (hf : how.startsWith "failed" = true) : c.premised out p = false := by
  have hd : c.decidedHere out p = true := (decidedHere_iff c out p).2 (Or.inl ⟨how, hm, hf⟩)
  simp [Cert.premised, hd]

/-- A premise no decided line names is read exactly where it is stated. -/
theorem premised_undecided (c : Cert) (out p : String) (hd : ∀ how, (p, how) ∉ c.decided)
    (ho : ∀ ops, (p, ops) ∉ c.decidedOps) : c.premised out p = c.statedFor out p := by
  have h : c.decidedHere out p = false := by
    cases hh : c.decidedHere out p
    · rfl
    · rcases (decidedHere_iff c out p).1 hh with ⟨how, hm, -⟩ | ⟨ops, hm, -⟩
      · exact absurd hm (hd how)
      · exact absurd hm (ho ops)
  simp [Cert.premised, h]

end TensorEngine.Core.Cert
