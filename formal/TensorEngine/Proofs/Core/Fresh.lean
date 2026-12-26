/- The `fresh` reply (`Cert.fresh`): the op's parameter is a draw at every use, no use's output decided zero, and the
   op's inputs are invariant to its value (`Dependence.fresh_independent`); only that invariance is proved. Trusted, as
   for Dependence: the bound graph's fidelity to the model, and that a `draw` is i.i.d. Gaussian entries (the engine's
   init law), independent across parameters and copies, hence across a matrix's rows. A nonzero input is not shown. -/
import TensorEngine.Core.Chain
import TensorEngine.Proofs.Core.Dependence

namespace TensorEngine.Core.Cert

theorem fresh_sound {c : Cert} {g : GOp} {p : String}
    (h : c.fresh (Dependence.analyse (c.ops.map (·.node c)) c.streams) g = some p) :
    g.param = some p ∧
      (∀ m ∈ c.ops.map (·.node c), m.param = some p → m.draw = true ∧ m.zero = false) ∧
      Dependence.Independent (c.ops.map (·.node c)) c.streams (g.node c) p := by
  unfold Cert.fresh at h
  cases hp : g.param with
  | none => simp [hp] at h
  | some q =>
    rw [hp] at h
    by_cases hf : (Dependence.analyse (c.ops.map (·.node c)) c.streams).fresh (g.node c) q = true
    · have e : q = p := by simpa [Option.filter, hf] using h
      subst e
      exact ⟨rfl, (Dependence.fresh_facts hf).2.1, Dependence.fresh_independent hf⟩
    · simp [Option.filter, hf] at h

end TensorEngine.Core.Cert
