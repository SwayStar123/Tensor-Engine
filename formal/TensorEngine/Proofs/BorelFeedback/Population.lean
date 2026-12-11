-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Pivots

open MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs.Measurable (PolyMoments limLaw)

variable {M L K : ℕ} {P : Program M L}

/-- The population successor uses the same frozen inputs as the frozen regression law. -/
lemma pop_eq_frozen_succ (h : Standing P K) (k : ℕ) (hk : k < K)
    (hprev : (P.pop k).law = limLaw P.mat P.tr 1 P.freeze 1 k) :
    (P.pop (k+1)).law = limLaw P.mat P.tr 1 P.freeze 1 (k+1) := by
  sorry

lemma pop_eq_frozen (h : Standing P K) (k : ℕ) (hk : k ≤ K) :
    (P.pop k).law = limLaw P.mat P.tr 1 P.freeze 1 k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    exact pop_eq_frozen_succ h k hk (ih (Nat.le_of_lt hk))

/-- The frozen law's probability and moment bounds pass to a coordinate marginal. -/
lemma reduced_probability_moments (h : Standing P K) (k : ℕ) (hk : k ≤ K) :
    IsProbabilityMeasure (P.reducedLaw k) ∧ PolyMoments (P.reducedLaw k) := by
  sorry

/-- Each positive pivot contributes a nondegenerate conditional Gaussian. -/
lemma reduced_law_equiv_volume (h : Standing P K) (k : ℕ) (hk : k ≤ K) :
    P.reducedLaw k ≪ volume ∧ volume ≪ P.reducedLaw k := by
  sorry

/-- The zero-pivot recursion reconstructs the full law from its positive coordinates. -/
lemma reduced_frozen_pushforward (h : Standing P K) (k : ℕ) (hk : k ≤ K) :
    (P.reducedLaw k).map (P.frozenEmbed k) = (P.pop k).law := by
  sorry

lemma population_reduction (h : Standing P K) (k : ℕ) (hk : k ≤ K) :
    IsProbabilityMeasure (P.reducedLaw k) ∧ PolyMoments (P.reducedLaw k) ∧
    P.reducedLaw k ≪ volume ∧ volume ≪ P.reducedLaw k ∧
    (P.reducedLaw k).map (P.frozenEmbed k) = (P.pop k).law :=
  ⟨(reduced_probability_moments h k hk).1, (reduced_probability_moments h k hk).2,
    (reduced_law_equiv_volume h k hk).1, (reduced_law_equiv_volume h k hk).2,
    reduced_frozen_pushforward h k hk⟩

end TensorEngine.BorelFeedback
