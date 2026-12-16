/- Soundness of the witness deciders (`Core/Witness.lean`): each `true` is its conjunct of `EndToEnd.Accepted` or
   `EndToEnd.Scope`, which `EndToEnd.witness_sound` assembles. -/
import TensorEngine.Core.Cert
import TensorEngine.Core.CertData
import TensorEngine.Core.Netsor
import TensorEngine.Core.NetsorLimit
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

private theorem onProg_sound {c : Cert} {f : Prog → Bool} (h : onProg c f = true) :
    ∀ p, compile c = .ok p → f p = true := by
  intro p hp
  simpa [onProg, hp] using h

theorem gaussFwd_sound {c : Cert} (h : onProg c Prog.gaussFwd = true) : ∀ p, compile c = .ok p → p.gaussFwd = true :=
  onProg_sound h

theorem bwdOk_sound {c : Cert} (h : onProg c bwdAll = true) :
    ∀ p, compile c = .ok p → ∀ j < p.instrs.length, p.forward ≤ j → p.bwdOk j = true := by
  intro p hp j hj hf
  have := List.all_eq_true.mp (onProg_sound h p hp) j (List.mem_range.mpr hj)
  simpa [Nat.not_lt.mpr hf] using this

theorem fwdFresh_sound {c : Cert} (h : onProg c fwdAll = true) :
    ∀ p, compile c = .ok p → ∀ k < p.forward, p.fwdFresh k = true :=
  fun p hp k hk => List.all_eq_true.mp (onProg_sound h p hp) k (List.mem_range.mpr hk)

/-- The conjunction the core evaluates holds each conjunct. -/
theorem all_sound {c : Cert} (h : all c = true) :
    accepted c = true ∧ ray c = true ∧ depth c = true ∧ given c = true ∧ targets c = true ∧ live c = true ∧
      plain c = true ∧ (compiles c).toBool = true ∧ onProg c Prog.gaussFwd = true ∧ onProg c bwdAll = true ∧
      onProg c fwdAll = true := by
  unfold all conjuncts at h
  cases hc : compiles c with
  | error e => simp [hc] at h
  | ok u =>
    cases u
    simp only [hc, List.all_cons, List.all_nil, Bool.and_true, Bool.and_eq_true] at h
    obtain ⟨ha, hr, hd, hg, ht, hl, hp, -, hgf, hb, hf⟩ := h
    exact ⟨ha, hr, hd, hg, ht, hl, hp, rfl, hgf, hb, hf⟩

end TensorEngine.Core.Witness
