import TensorEngine.Proofs.BorelFeedback.ExactReduction

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {p : Scales}

lemma constant_jointBorel (h : ConstantHyp P p K) : P.jointBorel K := by
  obtain ⟨_,hs,hi,_⟩ := h
  refine ⟨⟨fun i hik => (hi.1 i hik).1.1,?_⟩,?_⟩
  · intro j
    have hI := hi.2 j
    generalize P.scalar j = s at hI ⊢
    cases s with
    | map Φ => trivial
    | moment ψ => exact hI.1.1
  · intro j
    have hM := hs.2 j
    generalize P.scalar j = s at hM ⊢
    cases s with
    | map Φ => exact hM.1
    | moment ψ => trivial

lemma constant_frozen_growth (h : ConstantHyp P p K) (hk : k < K) :
    PolyBounded (P.freeze p k) := by
  obtain ⟨_,r,hr,A,d,hA⟩ := (h.2.2.1.1 k hk).1
  exact ⟨A,d,fun u => hA u _ (by simpa using hr.le)⟩

/-- Pull full-row identities back to the exact reconstruction at any rank. -/
lemma constant_core (hσ : PrefixScales P p K) (hs : P.scalarRegular p K) (hB : P.jointBorel K)
    (hL : ∀ j < K, ∀ a, MemLp (inp p.σ (P.freeze p) j a) 2 (P.pop p j).law)
    (hx : P.constantRelations p K) :
    ExactCore P p K ∅ (fun j _ => P.coef p j) := by
  refine ⟨hs,fun _ _ _ _ _ => rfl,fun _ _ _ => measurable_const,fun _ h => h.elim,
    fun _ h => h.elim,?_⟩
  intro j hj hz _
  obtain ⟨r,hr,N,hmN,hN,hExact⟩ := hx j hj hz
  let G := P.frozenEmbed p j
  have hm : Measurable G := measurable_frozenEmbed
  refine ⟨r,hr,G ⁻¹' N,hmN.preimage hm,?_,hσ.mono hj,?_⟩
  · rw [← Measure.map_apply hm hmN, scaled_reduced_frozen_pushforward_of_memLp hB hL hj.le, hN]
  · intro u hu v t ht
    rw [empty_dead_eq P p j v]
    exact hExact (G u) hu t ht

/-- The constant branch's common full-row null set pulls back to the retained reference law. -/
lemma constant_exact_at_frozen {c : C} {f : Row K × Row L → ℝ} (h : ConstantHyp P p K)
    (hf : H1 (P.pop p K).law (P.pop p K).θ (P.classTest c f)) :
    let b : Coefficients L := fun j _ => P.coef p j
    ExactCore P p K ∅ b ∧ P.integrands (fun _ => P.compHyp p b) K ∧ P.compHyp p b (P.classTest c f) := by
  intro b
  have hB := constant_jointBorel h
  have hg (j : ℕ) (hj : j < K) := constant_frozen_growth h hj
  have hcomp (j : ℕ) (hj : j ≤ K) (f : Row j × Row L → ℝ)
      (hF : H1 (P.pop p j).law (P.pop p j).θ f) : P.compHyp p b f := by
    obtain ⟨A,hA,hbound⟩ := scaled_frozen_embed_bound (P := P) (p := p) (k := j)
    have hφ : (fun x : Row (Fintype.card ↑(P.pos p j)) × Row L =>
        f (P.embed p ∅ b j x.2 x.1 0, x.2)) = fun x => f (P.frozenEmbed p j x.1,x.2) := by
      funext x
      rfl
    exact ⟨hF.1.1,hφ.symm ▸ h1_measurable_pullback measurable_frozenEmbed hA hbound
      (scaled_reduced_frozen_pushforward hB hg hj) hF⟩
  obtain ⟨hσ,hs,hi,hx⟩ := h
  refine ⟨constant_core hσ hs hB (fun _ hj => population_inp_memLp hB hg hj) hx,
    ⟨fun j hj => hcomp j hj.le _ (hi.1 j hj),?_⟩,hcomp K le_rfl _ hf⟩
  · intro j
    have hh := hi.2 j
    generalize P.scalar j = s at hh ⊢
    cases s with
    | map Φ => trivial
    | moment ψ => exact hcomp _ (hs.1 j) _ hh

lemma constant_to_exact {c : C} {f : Row K × Row L → ℝ} (h : ConstantHyp P p K)
    (hf : H1 (P.pop p K).law (P.pop p K).θ (P.classTest c f)) :
    ExactHyp P p K c f := ⟨fun j _ => P.coef p j,constant_exact_at_frozen h hf⟩

end TensorEngine.BorelFeedback.VarDim
