import TensorEngine.Proofs.BorelFeedback.VarDim.ActiveWindow

open Set Filter Finset MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

variable {C : Type} [Fintype C] [Nonempty C] {L : ℕ}
variable {D : WindowFamily C L}
variable {Ω : D.Index → Type} [∀ z, MeasurableSpace (Ω z)]

/-- Finite unions under either the fixed or uniform-seed rate calculus. -/
lemma family_rate_biUnion (hD : WindowRateAlgebra D) (μ : ∀ z, Measure (Ω z))
    {ι : Type*} (J : Finset ι) (A : ι → ∀ z, Set (Ω z))
    (h : ∀ i ∈ J, D.rate (fun z => μ z (A i z))) :
    D.rate (fun z => μ z (⋃ i ∈ J, A i z)) := by
  classical
  induction J using Finset.induction_on with
  | empty =>
    apply hD.mono _ hD.zero
    intro z
    simp
  | @insert i J hi ih =>
    simp only [Finset.set_biUnion_insert]
    exact hD.mono (fun z => measure_union_le _ _)
      (hD.add (h i (Finset.mem_insert_self i J))
        (ih fun j hj => h j (Finset.mem_insert_of_mem hj)))

/-- Sequential scalar instructions reduce to one conditional coordinate bound per instruction. -/
lemma triangular_rate_of_step (hD : WindowRateAlgebra D) (μ : ∀ z, Measure (Ω z))
    (R : ∀ z, Set (Ω z)) (t : ∀ z, Ω z → Row L) (θ : Row L)
    (h : ∀ j : Fin L, ∀ ε > (0 : ℝ), ∃ δ > (0 : ℝ),
      D.rate (fun z => μ z (R z ∩ {E | ε ≤ |t z E j - θ j| ∧
        ∀ i < j, |t z E i - θ i| < δ}))) :
    ∀ ε > (0 : ℝ), D.rate (fun z => μ z (R z ∩ {E | ε ≤ ‖t z E - θ‖})) := by
  let A (j : Fin L) (ε : ℝ) (z : D.Index) := R z ∩ {E | ε ≤ |t z E j - θ j|}
  have hA (j : Fin L) : ∀ ε > (0 : ℝ), D.rate (fun z => μ z (A j ε z)) := by
    induction j using WellFoundedLT.induction with
    | ind j ih =>
      intro ε hε
      obtain ⟨δ,hδ,ht⟩ := h j ε hε
      let J := (Finset.univ : Finset (Fin L)).filter (fun i => i < j)
      have hprev := family_rate_biUnion hD μ J (fun i => A i δ)
        (fun i hi => ih i (Finset.mem_filter.1 hi).2 δ hδ)
      apply hD.mono _ (hD.add ht hprev)
      intro z
      refine (measure_mono ?_).trans (measure_union_le _ _)
      rintro E ⟨hER,hbad⟩
      by_cases hsmall : ∀ i < j, |t z E i - θ i| < δ
      · exact Or.inl ⟨hER,hbad,hsmall⟩
      · push Not at hsmall
        obtain ⟨i,hij,hi⟩ := hsmall
        exact Or.inr (Set.mem_iUnion₂.2 ⟨i,Finset.mem_filter.2 ⟨Finset.mem_univ _,hij⟩,hER,hi⟩)
  intro ε hε
  apply hD.mono _ (family_rate_biUnion hD μ Finset.univ (fun j => A j ε)
    (fun j _ => hA j ε hε))
  intro z
  apply measure_mono
  rintro E ⟨hER,he⟩
  by_contra hno
  have hi (i : Fin L) : |t z E i - θ i| < ε :=
    lt_of_not_ge fun hbad =>
      hno (Set.mem_iUnion₂.2 ⟨i,Finset.mem_univ _,hER,hbad⟩)
  change ε ≤ ‖t z E - θ‖ at he
  apply (not_lt_of_ge he)
  exact (pi_norm_lt_iff hε).2 fun i => by simpa only [Pi.sub_apply,Real.norm_eq_abs] using hi i

end TensorEngine.BorelFeedback.VarDim
