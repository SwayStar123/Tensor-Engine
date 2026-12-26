/- The core's `depth` read (`Core/DepthRead.lean`). A decided op starts or updates a stream that is listed at no earliest
   layer, and its `depth` field is a monomial equal to the stream start's (`decide_spec`). `Cert.coreDepth` decides
   exactly that over the certificate's op lines and the assume line's `el` (`coreDepth_spec`), and only there does the
   replay stop naming the read decided (`depth_read`). Not proved: that `callFields` hands the op line's `depth` to the
   rules unchanged. It does by construction: the op's fields come first and a call may set none of them (`fieldsOf`). -/
import TensorEngine.Core.CertData

namespace TensorEngine.Core.DepthRead

open TensorEngine.Rules

theorem decide_spec {el : List String} {ops : List Entry} {out : String} (h : decide el ops out = true) :
    ∃ e s st, ops.find? (·.out == out) = some e ∧ e.stream = some s ∧ s ∉ el ∧
      ops.find? (·.out == s) = some st ∧ st.stream = some s ∧ st.depth = e.depth ∧
      ∃ m, Protocol.parseMono e.depth = .ok m := by
  unfold decide at h
  split at h
  · next e he =>
    split at h
    · next s hs =>
      simp only [Bool.and_eq_true, Bool.not_eq_true', Option.any_eq_true, beq_iff_eq] at h
      obtain ⟨⟨hel, hm⟩, st, hst, hss, hd⟩ := h
      refine ⟨e, s, st, he, hs, by simpa using hel, hst, hss, hd, ?_⟩
      rcases hp : Protocol.parseMono e.depth with _ | m
      · simp [hp, Except.toOption] at hm
      · exact ⟨m, rfl⟩
    · simp at h
  · simp at h

end TensorEngine.Core.DepthRead

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

theorem coreDepth_spec {c : Cert} {g : GOp} (h : c.coreDepth g = true) :
    ∃ el, DepthRead.earliest c.assume = some el ∧
      DepthRead.decide el (c.ops.map fun o => ⟨o.out, o.stream, Protocol.str o.fields "depth" "_"⟩) g.out = true := by
  unfold Cert.coreDepth at h
  rcases he : DepthRead.earliest c.assume with _ | el
  · simp [he] at h
  · exact ⟨el, rfl, by simpa [he] using h⟩

/-- The replay names a `depth` read decided exactly where the core does not decide it. -/
theorem depth_read (own : Own) : Attr.decided own .depth = none ↔ own.depth = true := by
  cases h : own.depth <;> simp [Attr.decided, h]

end TensorEngine.Core.Cert
