-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Pivots
import TensorEngine.Proofs.BorelFeedback.PopulationScalars

open Finset Filter MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded PolyMoments limLaw stepRow popGram retained
  cStar resStar qStar dStar meanStar)

variable {M L K : ℕ} {P : Program M L}

/-- The Gaussian regression kernel reads only the frozen input functions through its own step. -/
private lemma stepRow_congr_prefix {k : ℕ} (ν : Measure (Row k)) (mat : ℕ → Fin M) (tr : ℕ → Bool)
    {f g : (a : ℕ) → Row a → ℝ} (hf : ∀ a ≤ k, f a = g a) :
    stepRow mat tr 1 f 1 ν = stepRow mat tr 1 g 1 ν := by
  have hi (a : ℕ) : inp 1 f k a = inp 1 g k a := by
    unfold inp
    split_ifs with h
    · rw [hf a h]
    · rfl
  have hG : popGram 1 f ν = popGram 1 g ν := by
    funext a b
    unfold popGram
    rw [hi a, hi b]
  have hB (w : Fin (2*M)) : retained mat tr 1 f ν w = retained mat tr 1 g ν w := by
    unfold retained
    rw [hG]
  have hc : cStar mat tr 1 f ν = cStar mat tr 1 g ν := by
    simp only [cStar, hB, hG]
  have hR : resStar mat tr 1 f ν = resStar mat tr 1 g ν := by
    funext x
    simp only [resStar, hB, hc, hi]
  have hq : qStar mat tr 1 f ν = qStar mat tr 1 g ν := by
    simp only [qStar, hR]
  have hd : dStar mat tr 1 f 1 ν = dStar mat tr 1 g 1 ν := by
    simp only [dStar, hB, hG, hR]
  funext w
  simp only [stepRow, meanStar, hB, hc, hd, hq, hi]

/-- The population successor uses the same frozen inputs as the frozen regression law. -/
lemma pop_eq_frozen_succ (h : Standing P K) (k : ℕ) (hk : k < K)
    (hprev : (P.pop k).law = limLaw P.mat P.tr 1 P.freeze 1 k) :
    (P.pop (k+1)).law = limLaw P.mat P.tr 1 P.freeze 1 (k+1) := by
  change (((P.pop k).law.prod (gaussianReal 0 1)).map
    (stepRow P.mat P.tr 1 (P.pop (k+1)).frozen 1 (P.pop k).law)) = _
  rw [stepRow_congr_prefix (P.pop k).law P.mat P.tr (fun a ha =>
    population_frozen_before P (Nat.lt_succ_of_le ha)), hprev] <;> rfl

lemma pop_eq_frozen (h : Standing P K) (k : ℕ) (hk : k ≤ K) :
    (P.pop k).law = limLaw P.mat P.tr 1 P.freeze 1 k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    exact pop_eq_frozen_succ h k hk (ih (Nat.le_of_lt hk))

private def clipFrozen (P : Program M L) (K : ℕ) (a : ℕ) : Row a → ℝ :=
  if a < K then P.freeze a else fun _ => 0

private lemma measurable_clipFrozen (h : Standing P K) (a : ℕ) : Measurable (clipFrozen P K a) := by
  unfold clipFrozen
  split_ifs with ha
  · exact (h.input a ha).comp (measurable_id.prodMk measurable_const)
  · exact measurable_const

private lemma polyBounded_clipFrozen (h : Standing P K) (a : ℕ) : PolyBounded (clipFrozen P K a) := by
  unfold clipFrozen
  split_ifs with ha
  · exact h.inputGrowth a ha
  · exact PolyBounded.const 0

private lemma limLaw_clipFrozen (P : Program M L) (K k : ℕ) (hk : k ≤ K) :
    limLaw P.mat P.tr 1 (clipFrozen P K) 1 k = limLaw P.mat P.tr 1 P.freeze 1 k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [limLaw, ih (Nat.le_of_succ_le hk)]
    rw [stepRow_congr_prefix _ P.mat P.tr (f := clipFrozen P K) (g := P.freeze)
      (fun a ha => if_pos (ha.trans_lt hk))]

/-- Marginalizing the newest population output recovers the previous population law. -/
lemma population_law_init (h : Standing P K) (hk : k < K) :
    ((P.pop (k+1)).law).map (Fin.init (α := fun _ : Fin (k+1) => ℝ)) = (P.pop k).law := by
  rw [pop_eq_frozen h (k+1) hk, ← limLaw_clipFrozen P K (k+1) hk,
    pop_eq_frozen h k hk.le, ← limLaw_clipFrozen P K k hk.le]
  set μ := limLaw P.mat P.tr 1 (clipFrozen P K) 1 k
  let F := stepRow P.mat P.tr 1 (clipFrozen P K) 1 μ
  have hF : Measurable F := Programs.Measurable.measurable_stepRow (measurable_clipFrozen h) μ
  have hI : Measurable (Fin.init (α := fun _ : Fin (k+1) => ℝ)) :=
    measurable_pi_iff.2 fun _ => measurable_pi_apply _
  change ((μ.prod (gaussianReal 0 1)).map F).map Fin.init = μ
  rw [Measure.map_map hI hF]
  have he : Fin.init ∘ F = Prod.fst := by funext x; simp [F, stepRow]
  rw [he, Measure.map_fst_prod, measure_univ, one_smul]

lemma probability_moments_pop (h : Standing P K) (k : ℕ) (hk : k ≤ K) :
    IsProbabilityMeasure (P.pop k).law ∧ PolyMoments (P.pop k).law := by
  rw [pop_eq_frozen h k hk, ← limLaw_clipFrozen P K k hk]
  exact ⟨Programs.Measurable.isProbabilityMeasure_limLaw (measurable_clipFrozen h) k,
    Programs.Measurable.polyMoments_limLaw (measurable_clipFrozen h) (polyBounded_clipFrozen h) k⟩

lemma measurable_pick {k : ℕ} (S : Finset (Fin k)) : Measurable (pick S) :=
  measurable_pi_iff.2 fun i => measurable_pi_apply _

private lemma norm_pick_le {k : ℕ} (S : Finset (Fin k)) (u : Row k) : ‖pick S u‖ ≤ ‖u‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun _ => norm_le_pi_norm u _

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
  exact pow_le_pow_left₀ (by positivity) (add_le_add_right (norm_pick_le _ u) 1) p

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
