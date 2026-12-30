/- Soundness of the reads the core derives past an op's inputs (`CertData.withReads`): a logits read is the weights
   themselves, which no op produces, or the input the exponential row of their producer's program reads its scores
   from (`Scalar.directInput` at its `rowSite`; what that row computes: `Scalar.rowReply_sound`). -/
import TensorEngine.Core.CertData

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

theorem logitsOf_sound {ops : List GOp} {t r : String} (h : logitsOf ops t = some r) :
    (ops.find? (·.out == t) = none ∧ r = t) ∨
    ∃ g p m e site i, ops.find? (·.out == t) = some g ∧ g.program = some (p, m, e) ∧
      Scalar.rowSite p = some site ∧ Scalar.directInput p site = some i ∧ g.ins[i]? = some r := by
  unfold logitsOf at h
  split at h
  · rename_i hf
    exact .inl ⟨hf, (Option.some.inj h).symm⟩
  · rename_i g hf
    right
    cases hp : g.program with
    | none => simp [hp] at h
    | some x =>
      obtain ⟨p, m, e⟩ := x
      cases hs : Scalar.rowSite p with
      | none => simp [hp, rowInput, hs] at h
      | some site =>
        cases hi : Scalar.directInput p site with
        | none => simp [hp, rowInput, hs, hi] at h
        | some i => exact ⟨g, p, m, e, site, i, hf, hp, hs, hi, by simpa [hp, rowInput, hs, hi] using h⟩

/-- An op of a kind with no `Gen.readsTable` row reads nothing past its inputs. -/
theorem readsPast_unlisted {ops : List GOp} {g : GOp}
    (h : Gen.readsTable.lookup (Protocol.str g.fields "kind" "") = none) : readsPast ops g = some [] := by
  unfold readsPast
  rw [h]

end TensorEngine.Core.Cert
