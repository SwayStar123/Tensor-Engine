/- The core's `depth` check (`Core/DepthRead.lean`): a replayed call whose `depth` read the core takes as its own reads,
   as `depth`, the monomial its op line declares, which the op starting its stream declares too, and that stream is not
   read at its earliest layer (`fieldsOf_depth`). -/
import TensorEngine.Core.CertData

namespace TensorEngine.Core.DepthRead

open TensorEngine.Rules

theorem decide_spec {assume : Protocol.Fields} {ops : List Entry} {e : Entry} (h : decide assume ops e = true) :
    ∃ el s st, earliest assume = some el ∧ e.stream = some s ∧ s ∉ el ∧ st ∈ ops ∧ st.out = s ∧
      st.stream = some s ∧ st.depth = e.depth ∧ (Protocol.parseMono e.depth).toOption.isSome := by
  unfold decide at h
  split at h
  · next el s hel hs =>
    simp only [Bool.and_eq_true, Bool.not_eq_true', Option.any_eq_true, beq_iff_eq] at h
    obtain ⟨⟨hnot, hm⟩, st, hst, hss, hd⟩ := h
    have hout := List.find?_some hst
    exact ⟨el, s, st, hel, hs, by simpa using hnot, List.mem_of_find?_eq_some hst, by simpa using hout, hss, hd, hm⟩
  · simp at h

end TensorEngine.Core.DepthRead

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

theorem callFields_depth {c : Cert} {g : GOp} {call : Call} {factor aa v : String}
    (h : Protocol.lookupField g.fields "depth" = some v) :
    Protocol.lookupField (callFields c g call factor aa) "depth" = some v := by
  simp only [Protocol.lookupField, Option.map_eq_some_iff] at h
  obtain ⟨p, hp, rfl⟩ := h
  cases hs : c.readShare g <;> simp [callFields, hs, Protocol.lookupField, List.find?_append, hp]

theorem callFields_depth_decided {c : Cert} {g : GOp} {call : Call} {factor aa : String}
    (hd : DepthRead.decide c.assume (c.ops.map GOp.depthEntry) g.depthEntry = true) :
    ∃ el s o, DepthRead.earliest c.assume = some el ∧ g.stream = some s ∧ s ∉ el ∧ o ∈ c.ops ∧ o.out = s ∧
      o.stream = some s ∧
      Protocol.lookupField (callFields c g call factor aa) "depth" = some (Protocol.str o.fields "depth" "_") ∧
      ∃ m, Protocol.parseMono (Protocol.str o.fields "depth" "_") = .ok m := by
  obtain ⟨el, s, st, hel, hs, hnot, hst, hout, hss, hdep, hm⟩ := DepthRead.decide_spec hd
  obtain ⟨o, ho, rfl⟩ := List.mem_map.mp hst
  simp only [GOp.depthEntry] at hs hout hss hdep hm
  have hg : Protocol.lookupField g.fields "depth" = some (Protocol.str g.fields "depth" "_") := by
    rcases hl : Protocol.lookupField g.fields "depth" with _ | v
    · simp [Protocol.str, hl, Protocol.parseMono_bar] at hm
    · simp [Protocol.str, hl]
  refine ⟨el, s, o, hel, hs, hnot, ho, hout, hss, ?_, ?_⟩
  · rw [hdep]
    exact callFields_depth hg
  · rcases hp : Protocol.parseMono (Protocol.str o.fields "depth" "_") with _ | m
    · rw [hdep] at hp
      rw [hp] at hm
      exact absurd hm (by simp [Except.toOption])
    · exact ⟨m, rfl⟩

/-- A replayed call whose `depth` read the core takes as its own (`own.depth`, so `Attr.decided` names it nowhere)
    reads, as `depth`, its op line's monomial, declared also by the op starting its stream `s`, with `s` not in `el`. -/
theorem fieldsOf_depth {c : Cert} {k : Nat} {call : Call} {g : GOp} {f : Protocol.Fields} {own : Own}
    (h : fieldsOf c k call = .ok (g, f, own)) (hd : own.depth = true) :
    ∃ el s o, DepthRead.earliest c.assume = some el ∧ g.stream = some s ∧ s ∉ el ∧ o ∈ c.ops ∧ o.out = s ∧
      o.stream = some s ∧ Protocol.lookupField f "depth" = some (Protocol.str o.fields "depth" "_") ∧
      ∃ m, Protocol.parseMono (Protocol.str o.fields "depth" "_") = .ok m := by
  unfold fieldsOf at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' split at h
  all_goals first
    | (simp only [reduceCtorEq] at h)
    | (cases h; exact callFields_depth_decided hd)

end TensorEngine.Core.Cert
