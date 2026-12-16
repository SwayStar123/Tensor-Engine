/- Compactness data of P484 §0.1 and §6: the closed centres of the population scalars, safe radii around them, and the
positive minimum of the support integral of a gate family. -/
import TensorEngine.Proofs.DyckTracking.Regression

open MeasureTheory Set Metric Filter Topology

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

section Centres

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} (U : Usage C M L) (R : WithTop ℝ)

abbrev Region (U : Usage C M L) (K : ℕ) (R : WithTop ℝ) := ↥(DyckRegion U K R)

/-- The closure of the population scalars after `k` steps over the region. -/
def centres (K : ℕ) (k : ℕ) : Set (Row L) := closure ((fun n => thetaStar U n k) '' DyckRegion U K R)

variable {U R}

omit [Fintype C] [Nonempty C] in
lemma subset_centres {n : PosProfile C} {k : ℕ} (hn : n ∈ DyckRegion U K R) : thetaStar U n k ∈ centres U R K k :=
  subset_closure (mem_image_of_mem _ hn)

omit [Fintype C] [Nonempty C] in
/-- The centres are compact when the population scalars are bounded over the region. -/
lemma centres_compact {k : ℕ} (hb : ∃ B, ∀ i : Region U K R, ‖thetaStar U i.val k‖ ≤ B) :
    IsCompact (centres U R K k) := by
  obtain ⟨B, hB⟩ := hb
  refine (isCompact_closedBall (0 : Row L) B).of_isClosed_subset isClosed_closure (closure_minimal ?_ isClosed_closedBall)
  rintro _ ⟨n, hn, rfl⟩
  simpa using hB ⟨n, hn⟩

end Centres

/-- A closed ball of one radius around every point of a compact set stays inside an open superset. -/
lemma safe_radius {E : Type*} [NormedAddCommGroup E] {Cc O : Set E} (hC : IsCompact Cc) (hO : IsOpen O)
    (h : Cc ⊆ O) : ∃ r > 0, ∀ x ∈ Cc, closedBall x r ⊆ O := by
  obtain ⟨r, hr, hs⟩ := hC.exists_cthickening_subset_open hO h
  exact ⟨r, hr, fun x hx => (closedBall_subset_cthickening hx r).trans hs⟩

section Floor

variable {k L : ℕ} {g : Row k → Row L → ℝ}

/-- The support integral `θ ↦ ∫ min 1 (g u θ)² dμ` of a jointly measurable, continuous-in-`θ` family against a finite
measure has a positive minimum on a compact set where it is positive. -/
lemma family_floor (hm : Measurable fun z : Row k × Row L => g z.1 z.2) (hc : ∀ u, Continuous (g u))
    (μ : Measure (Row k)) [IsFiniteMeasure μ] {Cc : Set (Row L)} (hC : IsCompact Cc)
    (hpos : ∀ η ∈ Cc, 0 < ∫ u, min 1 (g u η ^ 2) ∂μ) : ∃ δ > 0, ∀ η ∈ Cc, δ ≤ ∫ u, min 1 (g u η ^ 2) ∂μ := by
  have hm' (η : Row L) : Measurable fun u => min 1 (g u η ^ 2) :=
    measurable_const.min ((hm.comp (measurable_id.prodMk measurable_const)).pow_const 2)
  have hcont : ContinuousOn (fun η => ∫ u, min 1 (g u η ^ 2) ∂μ) Cc :=
    continuousOn_of_dominated (bound := fun _ => 1) (fun η _ => (hm' η).aestronglyMeasurable)
      (fun η _ => ae_of_all _ fun u => by
        rw [Real.norm_eq_abs, abs_of_nonneg (le_min zero_le_one (sq_nonneg _))]
        exact min_le_left _ _)
      (integrable_const 1)
      (ae_of_all _ fun u => (continuous_const.min ((hc u).pow 2)).continuousOn)
  rcases Cc.eq_empty_or_nonempty with rfl | hne
  · exact ⟨1, one_pos, by simp⟩
  obtain ⟨η₀, hη₀, hmin⟩ := hC.exists_isMinOn hne hcont
  exact ⟨_, hpos η₀ hη₀, fun η hη => hmin hη⟩

end Floor

end TensorEngine.DyckTracking
