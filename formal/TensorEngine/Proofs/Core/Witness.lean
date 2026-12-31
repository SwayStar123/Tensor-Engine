/- Soundness of the witness deciders (`Core/Witness.lean`): each `true` is its conjunct of `EndToEnd.Accepted` or
   `EndToEnd.Scope`, which `EndToEnd.witness_sound` assembles. -/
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

theorem live_sound {c : Cert} (h : live c = true) : ∀ g ∈ c.ops, g.param.isSome → g.attLive = true := by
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
  exact isPlain_sound (Bool.and_eq_true_iff.mp this).1

theorem bwdAll_sound {p : Netsor.Prog} (h : p.bwdAll = true) :
    ∀ j < p.instrs.length, p.forward ≤ j → p.bwdOk j = true :=
  fun j hj hf => List.all_eq_true.mp h j (List.mem_range'_1.mpr ⟨hf, by omega⟩)

theorem fwdAll_sound {p : Netsor.Prog} (h : p.fwdAll = true) : ∀ k < p.forward, p.fwdFresh k = true :=
  fun k hk => List.all_eq_true.mp h k (List.mem_range.mpr hk)

/-- The conjunction the core evaluates holds each conjunct, the program ones on the one compiled program. -/
theorem all_sound {c : Cert} (h : all c = true) :
    accepted c = true ∧ ray c = true ∧ depth c = true ∧ given c = true ∧ targets c = true ∧ live c = true ∧
      plain c = true ∧ ∃ p, compile c = .ok p ∧ trainCheck c p = .ok () ∧ p.atInit.gaussFwd = true ∧
        p.atInit.bwdAll = true ∧ p.fwdAll = true ∧ p.gateFresh = true ∧ p.unshared = true ∧ p.atInit.kinkFree = true ∧
        p.trainKinkFresh = true := by
  unfold all conjuncts progConjuncts at h
  cases hc : compile c with
  | error e => simp [hc] at h
  | ok p =>
    cases ht : trainCheck c p with
    | error e => simp [hc, ht] at h
    | ok u =>
      cases u
      simp only [hc, ht, List.cons_append, List.nil_append, List.all_cons, List.all_nil, Bool.and_true,
        Bool.and_eq_true] at h
      obtain ⟨ha, hr, hd, hg, htg, hl, hp, -, hgf, hb, hf, hgt, hu, hk, hkf⟩ := h
      exact ⟨ha, hr, hd, hg, htg, hl, hp, p, rfl, ht, hgf, hb, hf, hgt, hu, hk, hkf⟩

end TensorEngine.Core.Witness
