/- Soundness of the witness deciders (`Core/Witness.lean`): each `true` is its conjunct of `EndToEnd.Accepted` or
   `EndToEnd.Scope`, which `EndToEnd.witness_sound` assembles. -/
import TensorEngine.Core.Cert
import TensorEngine.Core.CertData
import TensorEngine.Core.Netsor
import TensorEngine.Core.NetsorTrain
import TensorEngine.Core.Pins
import TensorEngine.Core.Structure
import TensorEngine.Core.Verdict
import TensorEngine.Core.Witness

namespace TensorEngine.Core.Witness

open TensorEngine.Rules Cert Netsor

theorem accepted_sound {c : Cert} (h : accepted c = true) :
    c.whatIf = [] ∧ ∀ k < c.lp.steps.length,
      verdict c (splitsOf c (replays c)) (errors c) (unmet c) (pinWhy [] c) k = none := by
  simp only [accepted, Bool.and_eq_true, List.isEmpty_iff, List.all_eq_true, List.mem_range, Option.isNone_iff_eq_none] at h
  exact h

theorem ray_sound {c : Cert} (h : ray c = true) : c.weights = [(c.axis, 1)] := of_decide_eq_true h

theorem depth_sound {c : Cert} (h : depth c = true) : c.streams = [] := List.isEmpty_iff.mp h

theorem given_sound {c : Cert} (h : given c = true) : c.given = [] := List.isEmpty_iff.mp h

theorem targets_sound {c : Cert} (h : targets c = true) :
    ∀ st ∈ c.lp.steps, ∃ q, c.vars[st.target]? = some ("sigma", q) ∨ c.vars[st.target]? = some ("mu", q) := by
  intro st hst
  have := List.all_eq_true.mp h st hst
  split at this
  · rename_i q hq
    exact ⟨q, Or.inl hq⟩
  · rename_i q hq
    exact ⟨q, Or.inr hq⟩
  · exact absurd this (by simp)

theorem live_sound {c : Cert} (h : live c = true) : ∀ g ∈ c.ops, g.param.isSome → g.live = true := by
  intro g hg hs
  have := List.all_eq_true.mp h g hg
  cases hp : g.param with
  | none => simp [hp] at hs
  | some q => simpa [hp] using this

private theorem isPlain_sound : ∀ {o : Option Structure.Desc}, isPlain o = true → o = some .plain
  | some .plain, _ => rfl

theorem plain_sound {c : Cert} (h : plain c = true) : ∀ g ∈ c.ops, ∀ q, g.param = some q → c.xfOf q = some .plain := by
  intro g hg q hq
  have := List.all_eq_true.mp h g hg
  rw [hq] at this
  exact isPlain_sound this

theorem compiles_sound {c : Cert} (h : (compiles c).toBool = true) :
    ∃ y p, compile (atPoint c y) = .ok p ∧ trainCheck (atPoint c y) p = .ok () := by
  refine ⟨c.lp.point, ?_⟩
  unfold compiles at h
  cases hc : compile (atPoint c c.lp.point) with
  | error e => simp [hc, bind, Except.bind, Except.toBool] at h
  | ok p =>
    refine ⟨p, rfl, ?_⟩
    cases ht : trainCheck (atPoint c c.lp.point) p with
    | error e => simp [hc, ht, bind, Except.bind, Except.toBool] at h
    | ok u => cases u; rfl

/-- The conjunction the core evaluates holds each conjunct. -/
theorem all_sound {c : Cert} (h : all c = true) :
    accepted c = true ∧ ray c = true ∧ depth c = true ∧ given c = true ∧ targets c = true ∧ live c = true ∧
      plain c = true ∧ (compiles c).toBool = true := by
  unfold all conjuncts at h
  cases hc : compiles c with
  | error e => simp [hc] at h
  | ok u =>
    cases u
    simp only [hc, List.all_cons, List.all_nil, Bool.and_true, Bool.and_eq_true] at h
    exact ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2.1, h.2.2.2.2.2.2, rfl⟩

end TensorEngine.Core.Witness
