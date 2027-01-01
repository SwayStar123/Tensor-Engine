/- The term labels' sizes the core derives (`CertData.withSizes`, the `vd` the compilers read). For an op whose valued
   term the compilers read (`Netsor.termOf g = some t`), entry `l` of its `vd` list is label `l`'s extent size: the
   size of its dim's `dim` line, `1` for a literal extent, `_` otherwise (a dim no line sizes too), so two labels of
   one extent read one entry. `Cert.withDim` admits a `dim` line only for a monomial free of `;` and a dim not already
   sized otherwise (another spelling of one monomial is refused too), so each dim has one size and every entry is one.
   What rests where: a dim's size on the trace (`dim` lines are graph data); which dim a label is on, and a literal
   extent's value, on the term, bound by its witness (`TermBind.extentFault`: dims at their extents, literals at
   theirs), except a literal witnessed off its value where the term is natural in it, whose value rests on the trace
   (`Label.base`). -/
import TensorEngine.Core.NetsorTermCompile

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

theorem extentSize_dim (dims : List (String × String)) (d : String) :
    extentSize dims (.dim d) = (dims.lookup d).getD "_" := rfl

theorem extentSize_lit (dims : List (String × String)) (n : Int) : extentSize dims (.lit n) = "1" := rfl

theorem extentSize_off (dims : List (String × String)) (e : Term.Size) (hd : ∀ d, e ≠ .dim d) (hl : ∀ n, e ≠ .lit n) :
    extentSize dims e = "_" := by
  cases e <;> first | rfl | exact absurd rfl (hd _) | exact absurd rfl (hl _)

/-- `vd` is the `;`-join of `sizeList` of the term the compilers read. -/
theorem labelSizes_termOf (dims : List (String × String)) (g : GOp) :
    labelSizes dims g = (Netsor.termOf g).map fun t => ";".intercalate (sizeList dims t) := by
  unfold labelSizes Netsor.termOf
  repeat' split
  all_goals simp_all

/-- Entry `l` of the `vd` list is label `l`'s extent size. -/
theorem labelSizes_entry {dims : List (String × String)} {g : GOp} {t : Term.Valued} {l : Nat}
    (h : Netsor.termOf g = some t) (hl : l < t.term.labels.size) :
    labelSizes dims g = some (";".intercalate (sizeList dims t)) ∧
      (sizeList dims t)[l]? = some (extentSize dims (Term.labelOf t.term l).extent) := by
  refine ⟨by rw [labelSizes_termOf, h]; rfl, ?_⟩
  simp [sizeList, hl]

/-- Two labels of one extent read one entry. -/
theorem sizeList_same {dims : List (String × String)} {t : Term.Valued} {l l' : Nat} (hl : l < t.term.labels.size)
    (hl' : l' < t.term.labels.size) (he : (Term.labelOf t.term l).extent = (Term.labelOf t.term l').extent) :
    (sizeList dims t)[l]? = (sizeList dims t)[l']? := by
  simp [sizeList, hl, hl', he]

theorem withSizes_mem {dims : List (String × String)} {ops : List GOp} {g' : GOp} (h : g' ∈ withSizes dims ops) :
    ∃ g ∈ ops, (labelSizes dims g = none ∧ g' = g) ∨
      ∃ v, labelSizes dims g = some v ∧ g' = { g with fields := g.fields ++ [("vd", v)] } := by
  unfold withSizes at h
  obtain ⟨g, hg, rfl⟩ := List.mem_map.mp h
  refine ⟨g, hg, ?_⟩
  cases hs : labelSizes dims g with
  | none => exact .inl ⟨rfl, by simp⟩
  | some v => exact .inr ⟨v, rfl, by simp⟩

/-- A `dim` line for a dim already sized otherwise is refused. -/
theorem withDim_refuses {c : Cert} {l d m m' : String} (h : c.dims.lookup d = some m') (hne : m' ≠ m) :
    ∃ e, c.withDim l d m = .error e := by
  unfold Cert.withDim
  split
  · exact ⟨_, rfl⟩
  · simp only [show (c.dims.lookup d).any (· != m) = true by simp [h, hne], ↓reduceIte]
    exact ⟨_, rfl⟩

/-- An admitted `dim` line adds its size, a monomial free of `;`, to a dim sized nowhere else or at the same spelling. -/
theorem withDim_ok {c c' : Cert} {l d m : String} (h : c.withDim l d m = .ok c') :
    c'.dims = c.dims ++ [(d, m)] ∧ (∀ m', c.dims.lookup d = some m' → m' = m) ∧ m.contains ';' = false ∧
      (Protocol.parseMono m).toOption.isSome := by
  unfold Cert.withDim at h
  split at h
  · contradiction
  · rename_i h1
    split at h
    · contradiction
    · rename_i h2
      cases h
      refine ⟨rfl, fun m' hm' => ?_, ?_, ?_⟩
      · simpa [hm'] using h2
      · cases hc : m.contains ';' <;> simp_all
      · cases hp : (Protocol.parseMono m).toOption <;> simp_all

end TensorEngine.Core.Cert
