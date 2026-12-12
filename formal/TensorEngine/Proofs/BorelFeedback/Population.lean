import TensorEngine.Proofs.BorelFeedback.PopulationScalars
import TensorEngine.Proofs.BorelFeedback.ReducedRowGeometry
import TensorEngine.Proofs.BorelFeedback.VarDim.SquareSemantics

open Finset Filter MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded PolyMoments limLaw stepRow popGram retained
  cStar resStar qStar dStar meanStar)

open VarDim (squareInstance unitScales square_population square_freeze)

variable {M L K : ℕ} {P : Program M L}

/-- The Gaussian regression kernel reads only the frozen input functions through its own step. -/
lemma stepRow_congr_prefix {k : ℕ} (ν : Measure (Row k)) (mat : ℕ → Fin M) (tr : ℕ → Bool)
    {f g : (a : ℕ) → Row a → ℝ} (hf : ∀ a ≤ k, f a = g a) :
    stepRow mat tr 1 f 1 ν = stepRow mat tr 1 g 1 ν := by
  exact VarDim.scaled_stepRow_congr_prefix ν mat tr 1 1 hf

lemma population_frozen_before (P : Program M L) {a k : ℕ} (ha : a < k) :
    (P.pop k).frozen a = P.freeze a := by
  simpa only [square_population, square_freeze] using
    VarDim.frozen_at_prefix (squareInstance P) unitScales ha

/-- Population agreement with the frozen-gate process on any executed prefix. -/
lemma square_frozen_law (P : Program M L) (k : ℕ) (f : (j : ℕ) → Row j → ℝ)
    (hf : ∀ j < k, f j = P.freeze j) :
    (P.pop k).law = limLaw P.mat P.tr 1 f 1 k := by
  rw [← square_population]
  exact VarDim.pop_law_of_frozen (squareInstance P) unitScales f
    (fun j hj => (hf j hj).trans (square_freeze P j).symm)

lemma pop_eq_frozen (P : Program M L) (k : ℕ) :
    (P.pop k).law = limLaw P.mat P.tr 1 P.freeze 1 k :=
  square_frozen_law P k _ (fun _ _ => rfl)

def clipFrozen (P : Program M L) (K : ℕ) (a : ℕ) : Row a → ℝ :=
  if a < K then P.freeze a else fun _ => 0

lemma measurable_clipFrozen (h : ∀ k < K, Measurable (P.freeze k)) (a : ℕ) : Measurable (clipFrozen P K a) := by
  unfold clipFrozen
  split_ifs with ha
  · exact h a ha
  · exact measurable_const

lemma Standing.measurable_clip (h : Standing P K) : ∀ a, Measurable (clipFrozen P K a) :=
  measurable_clipFrozen fun a ha => (h.input a ha).comp (measurable_id.prodMk measurable_const)

lemma polyBounded_clipFrozen (h : Standing P K) (a : ℕ) : PolyBounded (clipFrozen P K a) := by
  unfold clipFrozen
  split_ifs with ha
  · exact h.inputGrowth a ha
  · exact PolyBounded.const 0

lemma limLaw_clipFrozen (P : Program M L) (K k : ℕ) (hk : k ≤ K) :
    limLaw P.mat P.tr 1 (clipFrozen P K) 1 k = limLaw P.mat P.tr 1 P.freeze 1 k :=
  (square_frozen_law P k (clipFrozen P K) (fun a ha => if_pos (ha.trans_le hk))).symm.trans (pop_eq_frozen P k)

lemma probability_moments_pop (h : Standing P K) (k : ℕ) (hk : k ≤ K) :
    IsProbabilityMeasure (P.pop k).law ∧ PolyMoments (P.pop k).law := by
  rw [pop_eq_frozen _ k, ← limLaw_clipFrozen P K k hk]
  exact ⟨Programs.Measurable.isProbabilityMeasure_limLaw h.measurable_clip k,
    Programs.Measurable.polyMoments_limLaw h.measurable_clip (polyBounded_clipFrozen h) k⟩

lemma measurable_pick {k : ℕ} (S : Finset (Fin k)) : Measurable (pick S) :=
  measurable_pi_iff.2 fun i => measurable_pi_apply _

/-- The frozen law's probability and moment bounds pass to a coordinate marginal. -/
lemma reduced_probability_moments (h : Standing P K) (k : ℕ) (hk : k ≤ K) :
    IsProbabilityMeasure (P.reducedLaw k) ∧ PolyMoments (P.reducedLaw k) := by
  obtain ⟨hprob, hm⟩ := probability_moments_pop h k hk
  letI : IsProbabilityMeasure (P.pop k).law := hprob
  refine ⟨(Measure.isProbabilityMeasure_map_iff (measurable_pick _).aemeasurable).2 hprob, fun p => ?_⟩
  unfold Program.reducedLaw
  refine (integrable_map_measure (by fun_prop) (measurable_pick _).aemeasurable).2 ?_
  refine (hm p).mono' ((by fun_prop : Continuous fun u : Row (Fintype.card ↑(P.pos k)) =>
    (1 + ‖u‖) ^ p).measurable.comp (measurable_pick _)).aestronglyMeasurable
    (Eventually.of_forall fun u => ?_)
  rw [Function.comp_apply, Real.norm_eq_abs, abs_of_nonneg (by positivity)]
  exact pow_le_pow_left₀ (by positivity) (add_le_add_right (norm_pick_le_reduced _ u) 1) p

end TensorEngine.BorelFeedback
