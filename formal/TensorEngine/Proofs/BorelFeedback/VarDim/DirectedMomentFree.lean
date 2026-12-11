import TensorEngine.Proofs.BorelFeedback.VarDim.Directed

open Set Filter MeasureTheory
open scoped Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ}
variable (P : Program C M 0) (c : C)

/-- The moment-free regularity required for Borel null-set and Gram stability. -/
def MomentFreeRegular : Prop :=
  (∀ k, Measurable (fun u => P.gate k u 0)) ∧ (∀ k, PolyBounded (fun u => P.gate k u 0))

/-- Active-window restricted absolute continuity gives local zero bounds uniform over null sets. -/
lemma moment_free_directed_support {E : Set (Edge C)} (hE : P.steinEdges K ⊆ E)
    (h : MomentFreeRegular P) (g : Edge C → ℝ) (k : ℕ) :
    ZeroStable P .input c k (comap (edgeRatios E) (𝓝 g)) (P.classLaw (P.edgeScales g) k c) := by
  sorry

/-- Globalize the local support event using compactness and ratio-invariant null sets. -/
lemma moment_free_cover {E : Set (Edge C)} {R : ℝ} (hR : 1 ≤ R)
    (he : Rigid P Set.univ P.edgeScales K)
    (hl : ∀ g ∈ gammaBox E R, ZeroStable P .input c K
      (comap (edgeRatios E) (𝓝 g)) (P.classLaw (P.edgeScales g) K c)) :
    ZeroStable P .input c K (Filter.principal (directedBox E R)) (P.classLaw (P.edgeScales 1) K c) := by
  sorry

/-- Bounded parameter-free observables are admitted at every directed ratio. -/
lemma moment_free_bounded_exact (h : MomentFreeRegular P) (g : Edge C → ℝ)
    (y : Row K → ℝ) (hm : Measurable y) (hb : ∃ B : ℝ, ∀ u, |y u| ≤ B) :
    ExactHyp P (P.edgeScales g) K c (y ∘ Prod.fst) := by
  sorry

/-- Compact Gram truncation, identifying the all-one reference by null equivalence even off E. -/
lemma moment_free_gram_of_support {E : Set (Edge C)} {R : ℝ} (hR : 1 ≤ R)
    (hE : P.steinEdges K ⊆ E) (h : MomentFreeRegular P) (he : Rigid P Set.univ P.edgeScales K)
    (hz : ZeroStable P .input c K (Filter.principal (directedBox E R)) (P.classLaw (P.edgeScales 1) K c)) :
    GramStable P .input c K (Filter.principal (directedBox E R)) (P.classLaw (P.edgeScales 1) K c) := by
  sorry

/-- P449 7.1-MF: ratio-invariant null sets, local zero bounds, and directed-box Gram rank stability. -/
theorem vardim_directed_moment_free {E : Set (Edge C)} {R : ℝ} (hR : 1 ≤ R) (hE : P.steinEdges K ⊆ E)
    (h : MomentFreeRegular P) :
    Rigid P Set.univ P.edgeScales K ∧
    (∀ g : Edge C → ℝ, ∀ k ≤ K, ZeroStable P .input c k (comap (edgeRatios E) (𝓝 g))
      (P.classLaw (P.edgeScales g) k c)) ∧
    ZeroStable P .input c K (Filter.principal (directedBox E R)) (P.classLaw (P.edgeScales 1) K c) ∧
    RelationsStable P .input c K (Filter.principal (directedBox E R)) (P.classLaw (P.edgeScales 1) K c) ∧
    GramStable P .input c K (Filter.principal (directedBox E R)) (P.classLaw (P.edgeScales 1) K c) := by
  have he := moment_free_rigid (K := K) P Set.univ P.edgeScales h.1 h.2
    (fun _ _ => ⟨1, fun _ => one_ne_zero, rfl⟩)
  have hl := moment_free_directed_support (K := K) P c hE h
  have hz := moment_free_cover P c hR he (fun g _ => hl g K)
  have hs := relations_from_zero P .input c hz
  -- For Gram comparison the reference may be chosen as the realized unit profile.
  refine ⟨he, fun g k _ => hl g k, hz, hs, ?_⟩
  exact moment_free_gram_of_support P c hR hE h he hz

end TensorEngine.BorelFeedback.VarDim
