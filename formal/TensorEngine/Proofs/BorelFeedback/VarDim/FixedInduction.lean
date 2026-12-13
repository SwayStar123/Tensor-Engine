import TensorEngine.Proofs.BorelFeedback.VarDim.PrefixInduction

open Set Finset MeasureTheory Filter
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
variable {q : StagePolicy L}

/-- Restrict a family certificate with no injected slots to its reference parameter. -/
lemma invariantOfEmptySeedFamily {B : Set (Row L)} {x₀ : Row L} (hx₀ : x₀ ∈ B)
    {T : (j : ℕ) → (Row j → ℝ) → Prop}
    (h : FamilyInvariant (D := WindowFamily.seeded F (∅ : Finset (Fin L)) B x₀)
      (P := P) (v := v) (p := p) T q k) :
    InvariantFor P v p F T q k := by
  let D : WindowFamily C L :=
    ⟨PosProfile C × Row L, Prod.fst, fun _ _ => none, UniformSeedRate F B x₀⟩
  have he : WindowFamily.seeded F (∅ : Finset (Fin L)) B x₀ = D := by
    simp [WindowFamily.seeded, D]
  rw [he] at h
  have eval {a : D.Index → ℝ≥0∞} (ha : D.rate a) : Rate F (fun n => a (n,x₀)) :=
    uniformSeedRate_schedule (b := a) ha (Eventually.of_forall fun _ => hx₀) tendsto_const_nhds
  obtain ⟨⟨S,hS⟩,hr,hs⟩ := h
  let S' : WindowSupport P v p F q k :=
    ⟨fun n => S.good (n,x₀), fun n => S.measurable (n,x₀),
      fun n => S.subset (n,x₀), eval S.rare, fun n => S.ac (n,x₀)⟩
  refine ⟨⟨S',?_⟩,fun c g hm hg ε hε => eval (hr c g hm hg ε hε),
    fun ε hε => eval (hs ε hε)⟩
  cases q with
  | restricted =>
    obtain ⟨A,hm,hdiag,hrec,ht⟩ := hS
    exact ⟨fun n => A (n,x₀),fun n => hm (n,x₀),fun n => hdiag (n,x₀),
      fun n => hrec (n,x₀),fun ε hε => eval (ht ε hε)⟩
  | hybrid ds b =>
    obtain ⟨hrec,ht⟩ := hS
    exact ⟨fun n => hrec (n,x₀),fun c m hm ε hε => eval (ht c m hm ε hε)⟩

/-- The fixed-program prefix theorem is the singleton, empty-seed specialization. -/
lemma active_prefix_induction (h : Valid P p q K) (hl : ActiveLimits P v p F K) :
    ∀ k ≤ K, Invariant P v p F q k := by
  intro k hk
  have h0 : (0 : Row L) ∈ ({0} : Set (Row L)) := Set.mem_singleton _
  have hs : InitialSeedSlots P ∅ 0 := by simp [InitialSeedSlots]
  exact invariantOfEmptySeedFamily h0 (active_prefix_induction_uniform isCompact_singleton h0 hs h hl k hk)

end TensorEngine.BorelFeedback.VarDim
