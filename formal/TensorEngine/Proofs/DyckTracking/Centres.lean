/- Compactness data of P484 §0.1 and §6: the closed centres of the population scalars and the positive minimum of the
support integral of a gate family. -/
import TensorEngine.Proofs.DyckTracking.Regression

open MeasureTheory Set Metric Filter Topology

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

section Centres

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L : ℕ}

abbrev Region (U : Usage C M L) (K : ℕ) (R : WithTop ℝ) := ↥(DyckRegion U K R)

/-- The closure of the population scalars after `k` steps over the region. -/
def centres (U : Usage C M L) (K : ℕ) (R : WithTop ℝ) (k : ℕ) : Set (Row L) :=
  closure ((fun n => thetaStar U n k) '' DyckRegion U K R)

variable {U : Usage C M L} {K : ℕ} {R : WithTop ℝ}

omit [Fintype C] [Nonempty C] in
lemma subset_centres {n : PosProfile C} {k : ℕ} (hn : n ∈ DyckRegion U K R) : thetaStar U n k ∈ centres U K R k :=
  subset_closure (mem_image_of_mem _ hn)

omit [Fintype C] [Nonempty C] in
/-- The centres are compact when the population scalars are bounded over the region. -/
lemma centres_compact {k : ℕ} (hb : ∃ B, ∀ i : Region U K R, ‖thetaStar U i.val k‖ ≤ B) :
    IsCompact (centres U K R k) := by
  obtain ⟨B, hB⟩ := hb
  refine (isCompact_closedBall (0 : Row L) B).of_isClosed_subset isClosed_closure
    (closure_minimal ?_ isClosed_closedBall)
  rintro _ ⟨n, hn, rfl⟩
  simpa using hB ⟨n, hn⟩

end Centres

section Floor

variable {k L : ℕ} {g : Row k → Row L → ℝ}

lemma min_one_sq_nonneg (x : ℝ) : 0 ≤ min 1 (x ^ 2) := le_min zero_le_one (sq_nonneg _)

lemma measurable_min_one_sq (hm : Measurable fun z : Row k × Row L => g z.1 z.2) (η : Row L) :
    Measurable fun u => min 1 (g u η ^ 2) :=
  measurable_const.min ((hm.comp (measurable_id.prodMk measurable_const)).pow_const 2)

lemma integrable_min_one_sq (hm : Measurable fun z : Row k × Row L => g z.1 z.2) (μ : Measure (Row k))
    [IsFiniteMeasure μ] (η : Row L) : Integrable (fun u => min 1 (g u η ^ 2)) μ :=
  (integrable_const (1 : ℝ)).mono' (measurable_min_one_sq hm η).aestronglyMeasurable
    (ae_of_all _ fun u => by
      rw [Real.norm_of_nonneg (min_one_sq_nonneg _)]
      exact min_le_left _ _)

lemma support_min_one_sq (f : Row k → ℝ) : Function.support (fun u => min 1 (f u ^ 2)) = {u | f u ≠ 0} := by
  ext u
  refine not_congr ⟨fun h0 => ?_, fun h0 => by simp [h0]⟩
  by_contra hx
  have : 0 < f u ^ 2 := by positivity
  exact (lt_min one_pos this).ne' h0

/-- The support integral `θ ↦ ∫ min 1 (g u θ)² dμ` of a jointly measurable, continuous-in-`θ` family against a finite
measure has a positive minimum on a compact set where it is positive. -/
lemma family_floor (hm : Measurable fun z : Row k × Row L => g z.1 z.2) (hc : ∀ u, Continuous (g u))
    (μ : Measure (Row k)) [IsFiniteMeasure μ] {Cc : Set (Row L)} (hC : IsCompact Cc)
    (hpos : ∀ η ∈ Cc, 0 < ∫ u, min 1 (g u η ^ 2) ∂μ) :
    ∃ δ > 0, ∀ η ∈ Cc, δ ≤ ∫ u, min 1 (g u η ^ 2) ∂μ := by
  have hcont : ContinuousOn (fun η => ∫ u, min 1 (g u η ^ 2) ∂μ) Cc :=
    continuousOn_of_dominated (bound := fun _ => 1) (fun η _ => (measurable_min_one_sq hm η).aestronglyMeasurable)
      (fun η _ => ae_of_all _ fun u => by
        rw [Real.norm_of_nonneg (min_one_sq_nonneg _)]
        exact min_le_left _ _)
      (integrable_const 1)
      (ae_of_all _ fun u => (continuous_const.min ((hc u).pow 2)).continuousOn)
  rcases Cc.eq_empty_or_nonempty with rfl | hne
  · exact ⟨1, one_pos, by simp⟩
  obtain ⟨η₀, hη₀, hmin⟩ := hC.exists_isMinOn hne hcont
  exact ⟨_, hpos η₀ hη₀, fun η hη => hmin hη⟩

end Floor

end TensorEngine.DyckTracking
