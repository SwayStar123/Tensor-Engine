/- Soundness of the update-attainment decision (`Core/Gradient.lean`): a parameter it shows attained has a use that
   attains it whose output gradient is reached from a loss input along attained gradient edges. The edges, uses and
   loss inputs are the node's (`Core/Attained.lean`'s `gradNode`). -/
import TensorEngine.Core.Gradient

namespace TensorEngine.Core.Gradient

/-- Tensor `t`'s gradient is reached from a loss input along attained edges. -/
inductive Reaches (ns : List Node) : String → Prop
  | loss {n : Node} : n ∈ ns → n.loss = true → Reaches ns n.out
  | edge {n : Node} {t : String} : n ∈ ns → Reaches ns n.out → t ∈ n.passed → Reaches ns t

theorem attained_sound {ns : List Node} {t : String} (h : t ∈ attained ns) : Reaches ns t := by
  have key : ∀ (rest : List Node) (acc : List String), (∀ n ∈ rest, n ∈ ns) → (∀ s ∈ acc, Reaches ns s) →
      ∀ s ∈ rest.foldl (fun ts n => if ts.contains n.out then ts ++ n.passed else ts) acc, Reaches ns s := by
    intro rest
    induction rest with
    | nil => intro acc _ hacc s hs; exact hacc s hs
    | cons n rest ih =>
      intro acc hmem hacc s hs
      simp only [List.foldl_cons] at hs
      refine ih _ (fun m hm => hmem m (List.mem_cons_of_mem _ hm)) ?_ s hs
      intro s' hs'
      split at hs'
      · rename_i hc
        rcases List.mem_append.1 hs' with h1 | h1
        · exact hacc s' h1
        · exact Reaches.edge (hmem n (List.mem_cons_self ..)) (hacc _ (by simpa using hc)) h1
      · exact hacc s' hs'
  refine key _ _ (fun n hn => List.mem_reverse.1 hn) (fun s hs => ?_) t h
  obtain ⟨n, hn, he⟩ := List.mem_filterMap.1 hs
  by_cases hl : n.loss = true
  · simp only [hl, ite_true, Option.some.injEq] at he
    exact he ▸ Reaches.loss hn hl
  · simp [hl] at he

/-- A parameter whose update the decision shows attained has a use attaining it from a reached output gradient. -/
theorem updateAttained_sound {ns : List Node} {p : String} (h : updateAttained ns p = true) :
    ∃ n ∈ ns, n.param = some p ∧ n.attains = true ∧ Reaches ns n.out := by
  unfold updateAttained at h
  obtain ⟨n, hn, hp⟩ := List.any_eq_true.1 h
  simp only [Bool.and_eq_true, beq_iff_eq, List.contains_iff_mem] at hp
  exact ⟨n, hn, hp.1.1, hp.1.2, attained_sound (by simpa using hp.2)⟩

end TensorEngine.Core.Gradient
