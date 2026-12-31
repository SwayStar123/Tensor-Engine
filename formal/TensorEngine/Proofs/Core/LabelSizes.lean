/- The term labels' sizes the core derives (`CertData.withSizes`, the `vd` the compilers read): each label of an op's
   parsed valued term reads its extent's dim size from the `dim` lines, one size per dim (`CertData.line` refuses a
   second size), so two labels on one dim read one size; a literal label is fixed (`1`); any other label, or one on
   a dim no line sizes, reads `_` (no role: nothing compiled from it). What the size is rests
   on the trace (the `dim` lines are graph data); which dim a label is on, on its term (bound by its witness). -/
import TensorEngine.Core.CertData

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

theorem extentSize_dim (dims : List (String × String)) (d : String) :
    extentSize dims (.dim d) = (dims.lookup d).getD "_" := rfl

theorem extentSize_lit (dims : List (String × String)) (n : Int) : extentSize dims (.lit n) = "1" := rfl

theorem extentSize_off (dims : List (String × String)) (e : Term.Size) (hd : ∀ d, e ≠ .dim d) (hl : ∀ n, e ≠ .lit n) :
    extentSize dims e = "_" := by
  cases e <;> first | rfl | exact absurd rfl (hd _) | exact absurd rfl (hl _)

theorem labelSizes_sound {dims : List (String × String)} {g : GOp} {v : String} (h : labelSizes dims g = some v) :
    ∃ t : Term.Valued, v = ";".intercalate ((List.range t.term.labels.size).map fun l =>
      extentSize dims (Term.labelOf t.term l).extent) := by
  unfold labelSizes at h
  split at h <;> try contradiction
  split at h <;> try contradiction
  split at h <;> try contradiction
  rename_i t _ _
  exact ⟨t, (Option.some.inj h).symm⟩

theorem withSizes_mem {dims : List (String × String)} {ops : List GOp} {g' : GOp} (h : g' ∈ withSizes dims ops) :
    ∃ g ∈ ops, (labelSizes dims g = none ∧ g' = g) ∨
      ∃ v, labelSizes dims g = some v ∧ g' = { g with fields := g.fields ++ [("vd", v)] } := by
  unfold withSizes at h
  obtain ⟨g, hg, rfl⟩ := List.mem_map.mp h
  refine ⟨g, hg, ?_⟩
  cases hs : labelSizes dims g with
  | none => exact .inl ⟨rfl, by simp⟩
  | some v => exact .inr ⟨v, rfl, by simp⟩

end TensorEngine.Core.Cert
