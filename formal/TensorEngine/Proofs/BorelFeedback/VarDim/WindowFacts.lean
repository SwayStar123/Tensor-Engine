import TensorEngine.Proofs.BorelFeedback.VarDim.PopulationWindowEvidence

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open MeasureTheory Programs Programs.Measurable

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
    {P : Program C M L} {p : Scales} {q : StagePolicy L}

/-- The geometric update does not require polynomial growth of the gates. -/
structure WindowFacts (P : Program C M L) (p : Scales) (q : StagePolicy L) (K : ℕ) : Prop where
  borel : P.jointBorel K
  lp : ∀ j < K, ∀ i, MemLp (inp p.σ (P.freeze p) j i) 2 (P.pop p j).law
  moments : ∀ j ≤ K, PolyMoments (P.pop p j).law
  core : match q with
    | .hybrid dead b => ExactCore P p K dead b
    | .restricted => True

lemma Valid.facts (h : Valid P p q K) : WindowFacts P p q K :=
  ⟨valid_jointBorel h,fun _ hj => valid_population_inp_memLp h hj,
    fun _ hj => valid_polynomial_population h hj,by cases q with
    | restricted => trivial
    | hybrid _ _ => exact h.1⟩

end TensorEngine.BorelFeedback.VarDim
