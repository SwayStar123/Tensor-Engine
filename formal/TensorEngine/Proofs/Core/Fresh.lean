/- The `fresh` reply (`Cert.fresh`): the op's parameter is a nonzero draw at every use and the op's inputs are invariant
   to its value (`Dependence.fresh_independent`). The bound graph's fidelity to the model and the draws' law are the
   model boundary, as for Dependence. -/
import TensorEngine.Core.Chain
import TensorEngine.Proofs.Core.Dependence

namespace TensorEngine.Core.Cert

theorem fresh_sound {c : Cert} {j : Nat} {p : String} (h : c.fresh j = some p) :
    ∃ g, c.ops[j]? = some g ∧ g.param = some p ∧
      (∀ m ∈ c.ops.map (·.node c), m.param = some p → m.draw = true ∧ m.zero = false) ∧
      Dependence.Independent (c.ops.map (·.node c)) c.streams (g.node c) p := by
  unfold Cert.fresh at h
  cases hg : c.ops[j]? with
  | none => simp [hg] at h
  | some g =>
    cases hp : g.param with
    | none => simp [hg, hp] at h
    | some q =>
      simp only [hg, hp, Option.bind_eq_bind, Option.bind_some] at h
      split at h
      · rename_i hf
        cases h
        exact ⟨g, rfl, hp, (Dependence.fresh_facts hf).2.1, Dependence.fresh_independent hf⟩
      · cases h

end TensorEngine.Core.Cert
