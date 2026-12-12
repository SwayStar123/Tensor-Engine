import TensorEngine.Proofs.BorelFeedback.VarDim.ConstantBoxRigidity
import TensorEngine.Proofs.BorelFeedback.VarDim.DirectedRates
import TensorEngine.Proofs.BorelFeedback.VarDim.RankGeometry

open Set Filter Finset MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ}
variable (P : Program C M 0) (c : C)

/-- The moment-free regularity required for Borel null-set and Gram stability. -/
def MomentFreeRegular (K : ℕ) : Prop :=
  (∀ k < K, Measurable (fun u => P.gate k u 0)) ∧ (∀ k < K, PolyBounded (fun u => P.gate k u 0))

/-- Active-window restricted absolute continuity gives local zero bounds uniform over null sets. -/
lemma moment_free_directed_support {E : Set (Edge C)} (hE : P.steinEdges K ⊆ E)
    (h : MomentFreeRegular P K) (g : Edge C → ℝ) (k : ℕ) (hk : k ≤ K) :
    ZeroStable P .input c k (comap (edgeRatios E) (𝓝 g)) (P.classLaw (P.edgeScales g) k c) := by
  have hσ : ClassScales P (P.edgeScales g) := ⟨1,fun _ => one_ne_zero,rfl⟩
  exact constant_local_zero
    (moment_free_constant P _ h.1 h.2 hσ)
    (directed_active_limits P hE g) hk c

/-- Globalize the local support event using compactness and ratio-invariant null sets. -/
lemma moment_free_cover {E : Set (Edge C)} {R : ℝ} (_hR : 1 ≤ R)
    (he : Rigid P Set.univ P.edgeScales K)
    (hl : ∀ g ∈ gammaBox E R, ZeroStable P .input c K
      (comap (edgeRatios E) (𝓝 g)) (P.classLaw (P.edgeScales g) K c)) :
    ZeroStable P .input c K (Filter.principal (directedBox E R)) (P.classLaw (P.edgeScales 1) K c) := by
  refine zero_stable_cover (μ := fun g => P.classLaw (P.edgeScales g) K c)
    (directed_geometry E R).1 (directed_geometry E R).2.2.1 ?_ hl
  intro a _
  exact ((he a (Set.mem_univ _) 1 (Set.mem_univ _)).1 K le_rfl |>.2 c).1

/-- Bounded parameter-free observables are admitted at every directed ratio. -/
lemma moment_free_bounded_exact (h : MomentFreeRegular P K) (g : Edge C → ℝ)
    (y : Row K → ℝ) (hm : Measurable y) (hb : ∃ B : ℝ, ∀ u, |y u| ≤ B) :
    ExactHyp P (P.edgeScales g) K c (y ∘ Prod.fst) := by
  have hσ : ClassScales P (P.edgeScales g) := ⟨1,fun _ => one_ne_zero,rfl⟩
  exact constant_bounded_exact
    (moment_free_constant P _ h.1 h.2 hσ) c y hm hb

/-- Compact Gram truncation, identifying the all-one reference by null equivalence even off E. -/
lemma moment_free_gram_of_support {E : Set (Edge C)} {R : ℝ} (hR : 1 ≤ R)
    (hE : P.steinEdges K ⊆ E) (h : MomentFreeRegular P K) (he : Rigid P Set.univ P.edgeScales K)
    (hz : ZeroStable P .input c K (Filter.principal (directedBox E R)) (P.classLaw (P.edgeScales 1) K c)) :
    GramStable P .input c K (Filter.principal (directedBox E R)) (P.classLaw (P.edgeScales 1) K c) := by
  let n₀ : PosProfile C := ⟨1,fun _ => Nat.zero_lt_one⟩
  let a := edgeRatios E n₀
  have geom := directed_geometry E R
  have ha : a ∈ gammaBox E R := geom.2.2.1 n₀ (unit_profile_directed E hR)
  have hRigid : Rigid P (gammaBox E R) P.edgeScales K :=
    fun x _ y _ => he x (Set.mem_univ _) y (Set.mem_univ _)
  have hnull : SameNull (P.classLaw (P.edgeScales a) K c) (P.classLaw (P.edgeScales 1) K c) :=
    (he a (Set.mem_univ _) 1 (Set.mem_univ _)).1 K le_rfl |>.2 c
  have hz' : ZeroStable P .input c K (Filter.principal (directedBox E R))
      (P.classLaw (P.edgeScales a) K c) := by
    intro s
    obtain ⟨A,hA,hT⟩ := hz s
    exact ⟨A,hA,hT.mono fun n hn N hN hnN => hn N hN (hnull.2 hnN)⟩
  have hG := gram_from_box P .input c P.edgeScales (edgeRatios E)
    ha geom.1 geom.2.2.1 hRigid hz' (fun y hm hb =>
      directed_box P c (y ∘ Prod.fst) (R := R) hE (fun g _ => Or.inl (moment_free_bounded_exact P c h g y hm hb)))
  intro d Y hm
  obtain ⟨N,hN,hT⟩ := hG d Y hm
  refine ⟨N, hN.trans ?_,hT⟩
  ext v
  exact ⟨fun hv => hnull.2.ae_le hv, fun hv => hnull.1.ae_le hv⟩

/-- Ratio-invariant null sets, local zero bounds, and directed-box Gram rank stability. -/
theorem vardim_directed_moment_free {E : Set (Edge C)} {R : ℝ} (hR : 1 ≤ R) (hE : P.steinEdges K ⊆ E)
    (h : MomentFreeRegular P K) :
    Rigid P Set.univ P.edgeScales K ∧
    (∀ g : Edge C → ℝ, ∀ k ≤ K, ZeroStable P .input c k (comap (edgeRatios E) (𝓝 g))
      (P.classLaw (P.edgeScales g) k c)) ∧
    ZeroStable P .input c K (Filter.principal (directedBox E R)) (P.classLaw (P.edgeScales 1) K c) ∧
    RelationsStable P .input c K (Filter.principal (directedBox E R)) (P.classLaw (P.edgeScales 1) K c) ∧
    GramStable P .input c K (Filter.principal (directedBox E R)) (P.classLaw (P.edgeScales 1) K c) := by
  have he : Rigid P Set.univ P.edgeScales K := by
    apply rigid_constant_on_connected P P.edgeScales isPreconnected_univ
    · exact fun g _ => moment_free_constant P _ h.1 h.2 ⟨1,fun _ => one_ne_zero,rfl⟩
    · have hθ : (fun g => (P.pop (P.edgeScales g) K).θ) = fun _ => 0 :=
        funext fun _ => Subsingleton.elim _ _
      rw [hθ]
      exact continuousOn_const
  have hl := moment_free_directed_support (K := K) P c hE h
  have hz := moment_free_cover P c hR he (fun g _ => hl g K le_rfl)
  have hs := relations_from_zero P .input c hz
  -- For Gram comparison the reference may be chosen as the realized unit profile.
  refine ⟨he, hl, hz, hs, ?_⟩
  exact moment_free_gram_of_support P c hR hE h he hz

end TensorEngine.BorelFeedback.VarDim
