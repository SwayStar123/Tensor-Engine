import TensorEngine.Proofs.BorelFeedback.VarDim.ActiveWindow

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {p : Scales} {q : StagePolicy L}

/-- Split the positive coordinates into the active output-class blocks. -/
def splitPositive (P : Program C M L) (p : Scales) (k : ℕ)
    (u : Row k) (c : C) := pick (classPos P p k c) u

/-- Independent scalar innovations and class-local conditional means factor the positive prefix. -/
lemma class_factor_population (h : Valid P p q K) (hk : k ≤ K) :
    (P.pop p k).law.map (splitPositive P p k) =
      Measure.pi (fun c => classPosLaw P p k c) := by
  sorry

/-- Embedding and singular surrogate affect one class using only its own positive and dead coordinates. -/
lemma class_block_reconstruction (dead : Set ℕ) (b : Coefficients L) (t : Row L)
    (x y : Row k) (c : C) (h : P.mask c x = P.mask c y) :
    P.mask c (P.embed p dead b k t (pick (P.pos p k) x) (pick (P.deadAt p dead k) x)) =
    P.mask c (P.embed p dead b k t (pick (P.pos p k) y) (pick (P.deadAt p dead k) y)) := by
  sorry

/-- Fubini localization of a common null set and Borel envelopes to a class marginal. -/
lemma class_localize_envelope {ι : Type*} [Fintype ι]
    {ν : Measure (Row (Fintype.card ι))} {d : ℕ} {μ : Measure (Row d)}
    [IsProbabilityMeasure ν] [IsProbabilityMeasure μ] (r₀ : ℝ)
    (D : ℝ → Row d × Row (Fintype.card ι) → ℝ)
    (N : Set (Row d × Row (Fintype.card ι))) (hN : MeasurableSet N) (hz : (μ.prod ν) N = 0)
    (hm : ∀ r, Measurable (D r)) (hg : ∀ r, 0 < r → r ≤ r₀ → Integrable (D r) (μ.prod ν)) :
    ∃ N' : Set (Row d), MeasurableSet N' ∧ μ N' = 0 ∧
      (∀ u ∉ N', ∀ᵐ v ∂ν, (u,v) ∉ N) ∧
      ∃ D' : ℝ → Row d → ℝ, (∀ r, Measurable (D' r)) ∧
        (∀ r u, D' r u = ∫ v, D r (u,v) ∂ν) ∧
        ∀ r, 0 < r → r ≤ r₀ → (∫ u, D' r u ∂μ) = ∫ uv, D r uv ∂(μ.prod ν) := by
  sorry

/-- P449 6.0: class factorization, class-diagonal reconstruction, and localization by sections. -/
theorem vardim_class_factor (h : Valid P p q K) (hk : k ≤ K) :
    ((P.pop p k).law.map (splitPositive P p k) = Measure.pi (fun c => classPosLaw P p k c)) ∧
    (∀ dead b t (x y : Row k) c, P.mask c x = P.mask c y →
      P.mask c (P.embed p dead b k t (pick (P.pos p k) x) (pick (P.deadAt p dead k) x)) =
      P.mask c (P.embed p dead b k t (pick (P.pos p k) y) (pick (P.deadAt p dead k) y))) :=
  ⟨class_factor_population h hk, class_block_reconstruction⟩

end TensorEngine.BorelFeedback.VarDim
