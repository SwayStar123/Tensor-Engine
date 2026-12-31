import TensorEngine.Core.ContextReads

/-! `ContextReads.run` replies only a table closed under every read and stream edge, so it holds every read some
path of a tensor's cotangent reaches (`Reaches`): no mixing read is missed. -/
namespace TensorEngine.Core.ContextReads

theorem closed_spec {g : Graph} {R : Table} (h : closed g R = true) :
    (∀ op i s, (op, i) ∈ g.ops.zipIdx → s ∈ op.slots → ∀ r ∈ pulled R i op s, r ∈ reads R s.src) ∧
    (∀ u st, (u, st) ∈ g.streams → ∀ r ∈ reads R st, r ∈ reads R u) := by
  simp only [closed, Bool.and_eq_true, List.all_eq_true, List.elem_iff] at h
  exact ⟨fun op i s hi hs r hr => h.1 (op, i) hi s hs r hr, fun u st hm r hr => h.2 (u, st) hm r hr⟩

theorem run_sound {g : Graph} {R : Table} (h : run g = some R) {t : Nat} {r : Read} (hr : Reaches g t r) :
    r ∈ reads R t := by
  have hc : closed g R = true := by
    simp only [run] at h
    split at h
    · cases h
      assumption
    · cases h
  obtain ⟨hops, hstreams⟩ := closed_spec hc
  induction hr with
  | mix hi hs hd hk => exact hops _ _ _ hi hs _ (by simp [pulled, hd, hk])
  | couple hi hs hd hk hcp => exact hops _ _ _ hi hs _ (by simp [pulled, hd, hk, hcp])
  | pass hi hs hd hk _ hsum ih =>
      refine hops _ _ _ hi hs _ ?_
      simp only [pulled, hd, hk, Bool.not_true, Bool.false_eq_true, ite_false]
      exact List.mem_append_right _ (List.mem_filter.mpr ⟨ih, by simp [hsum]⟩)
  | stream hm _ ih => exact hstreams _ _ hm _ ih

end TensorEngine.Core.ContextReads
