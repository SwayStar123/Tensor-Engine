import TensorEngine.Proofs.BorelFeedback.ModeGeometry
import TensorEngine.Proofs.BorelFeedback.ScalarInstructions
import Mathlib.Data.Rat.Denumerable
import TensorEngine.Proofs.BorelFeedback.FirstColumn
import TensorEngine.Proofs.BorelFeedback.C3Decoder
import TensorEngine.Proofs.BorelFeedback.C3Finite
import TensorEngine.Proofs.BorelFeedback.C3Population

open Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

/-- Two coded moments steer matrix reuse onto a null set despite oscillation control. -/
def c3 (Φ : Row 3 → ℝ) : Program 1 4 where
  mat := fun _ => 0
  tr := fun _ => false
  time := fun j => if j = 0 then 1 else 2
  ordered := by
    intro i j h
    by_cases hi : i = 0
    · by_cases hj : j = 0 <;> simp [hi,hj]
    · have hj : j ≠ 0 := fun hj => hi (Fin.le_zero_iff.1 (hj ▸ h))
      simp [hi,hj]
  scalar := fun j =>
    if j = 0 then .moment (fun x => eg x.1 0)
    else if j = 1 then .moment (fun x => independentMoment (eg x.1 0))
    else if j = 2 then .moment (fun x => independentMoment (eg x.1 1))
    else .map (fun t => Φ (fun i => eg t i.val))
  φ := fun k x =>
    if h : 2 ≤ k then (1 + x.2 ⟨3, by simpa using h⟩) * eg x.1 0
    else if h' : 1 ≤ k then 1 + x.2 ⟨0, by simpa using h'⟩ * eg x.1 0
    else 1

lemma c3_theta_mean_one (Φ : Row 3 → ℝ) : ((c3 Φ).pop 1).θ 0 = 0 := by
  rw [population_instruction (P := c3 Φ) (k := 1) (0 : Fin 4) rfl]
  change (∫ u, u 0 ∂((c3 Φ).pop 1).law) = 0
  exact first_pop_mean (c3 Φ) rfl

private lemma c3_theta_mean_two (Φ : Row 3 → ℝ) : ((c3 Φ).pop 2).θ 0 = 0 := by
  rw [population_scalar_preserved (c3 Φ) (0 : Fin 4) (j := 1) (k := 2) le_rfl (by decide),
    c3_theta_mean_one]

lemma c3_map_arg (Φ : Row 3 → ℝ) : (fun t : Row 3 => Φ fun i => eg t i.val) = Φ := by
  funext t
  congr 1
  funext i
  simp [eg, i.isLt]

private lemma c3_bound_zero {Φ : Row 3 → ℝ} (hb : ∀ t, |Φ t| ≤ min (|t 0|) (1/2))
    {t : Row 3} (ht : t 0 = 0) : Φ t = 0 := by
  have h := (hb t).trans (min_le_left _ _)
  rw [ht, abs_zero] at h
  exact abs_eq_zero.mp (le_antisymm h (abs_nonneg _))

private lemma c3_map_continuous {Φ : Row 3 → ℝ} (hb : ∀ t, |Φ t| ≤ min (|t 0|) (1/2))
    {t : Row 3} (ht : t 0 = 0) : ContinuousAt Φ t := by
  rw [Metric.continuousAt_iff]
  intro ε hε
  refine ⟨ε,hε,fun u hu => ?_⟩
  rw [Real.dist_eq, c3_bound_zero hb ht, sub_zero]
  refine ((hb u).trans (min_le_left _ _)).trans_lt ?_
  have h := (norm_le_pi_norm (u-t) (0 : Fin 3)).trans_lt (by simpa only [dist_eq_norm] using hu)
  simpa only [Real.norm_eq_abs, Pi.sub_apply, ht, sub_zero] using h

private lemma c3_theta_map_zero {Φ : Row 3 → ℝ} (hb : ∀ t, |Φ t| ≤ min (|t 0|) (1/2)) :
    ((c3 Φ).pop 2).θ 3 = 0 := by
  rw [population_instruction (P := c3 Φ) (k := 2) (3 : Fin 4) rfl]
  change Φ (fun i => eg (prior (3 : Fin 4) ((c3 Φ).pop 2).θ) i.val) = 0
  rw [show Φ (fun i => eg (prior (3 : Fin 4) ((c3 Φ).pop 2).θ) i.val) =
    Φ (prior (3 : Fin 4) ((c3 Φ).pop 2).θ) from congrFun (c3_map_arg Φ) _]
  exact c3_bound_zero hb (c3_theta_mean_two Φ)

private lemma c3_freeze_one (Φ : Row 3 → ℝ) (u : Row 1) : (c3 Φ).freeze 1 u = 1 := by
  change 1 + ((c3 Φ).pop 1).θ 0 * eg u 0 = 1
  simp [c3_theta_mean_one]

private lemma c3_freeze_two {Φ : Row 3 → ℝ} (hb : ∀ t, |Φ t| ≤ min (|t 0|) (1/2))
    (u : Row 2) : (c3 Φ).freeze 2 u = u 0 := by
  change (1 + ((c3 Φ).pop 2).θ 3) * eg u 0 = _
  simp [c3_theta_map_zero hb, eg]

lemma c3_standing {Φ : Row 3 → ℝ} (hΦ : Measurable Φ)
    (hb : ∀ t, |Φ t| ≤ min (|t 0|) (1/2)) : Standing (c3 Φ) 3 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro k hk
    interval_cases k
    · exact measurable_const
    · simp only [c3, show ¬ (2 : ℕ) ≤ 1 by decide, dite_false, le_rfl, dite_true]
      exact (((measurable_pi_apply _).comp measurable_snd).mul
        ((Programs.Measurable.measurable_eg 1 0).comp measurable_fst)).const_add 1
    · simp only [c3, le_rfl, dite_true]
      exact (((measurable_pi_apply _).comp measurable_snd).const_add 1).mul
        ((Programs.Measurable.measurable_eg 2 0).comp measurable_fst)
  · intro k hk
    interval_cases k
    · exact Programs.Measurable.PolyBounded.const 1
    · rw [show (c3 Φ).freeze 1 = (fun _ => 1) from funext (c3_freeze_one Φ)]
      exact Programs.Measurable.PolyBounded.const 1
    · rw [show (c3 Φ).freeze 2 = (fun u => u 0) from funext (c3_freeze_two hb)]
      exact Programs.Measurable.polyBounded_eg (k := 2) 0
  · intro j
    by_cases hj : j = 0 <;> simp [c3, hj]
  · intro j
    fin_cases j
    · change Measurable (fun x : Row 1 × Row 0 => eg x.1 0) ∧
        Programs.Measurable.PolyBounded (fun u : Row 1 => eg u 0)
      exact ⟨(Programs.Measurable.measurable_eg _ _).comp measurable_fst,
        Programs.Measurable.polyBounded_eg _⟩
    · change Measurable (fun x : Row 2 × Row 1 => independentMoment (eg x.1 0)) ∧
        Programs.Measurable.PolyBounded (fun u : Row 2 => independentMoment (eg u 0))
      exact ⟨code_borel.comp ((Programs.Measurable.measurable_eg _ _).comp measurable_fst),
        ⟨1, 0, fun u => by
          have h := code_bounded (eg u 0)
          simpa only [pow_zero, mul_one, abs_of_nonneg h.1] using h.2⟩⟩
    · change Measurable (fun x : Row 2 × Row 2 => independentMoment (eg x.1 1)) ∧
        Programs.Measurable.PolyBounded (fun u : Row 2 => independentMoment (eg u 1))
      exact ⟨code_borel.comp ((Programs.Measurable.measurable_eg _ _).comp measurable_fst),
        ⟨1, 0, fun u => by
          have h := code_bounded (eg u 1)
          simpa only [pow_zero, mul_one, abs_of_nonneg h.1] using h.2⟩⟩
    · change Measurable (fun t : Row 3 => Φ fun i => eg t i.val) ∧
        ContinuousAt (fun t : Row 3 => Φ fun i => eg t i.val) (prior (3 : Fin 4) ((c3 Φ).pop 2).θ)
      rw [c3_map_arg]
      exact ⟨hΦ, c3_map_continuous hb (c3_theta_mean_two Φ)⟩

lemma c3_pivot_zero (Φ : Row 3 → ℝ) : 0 < (c3 Φ).pivot 0 := by
  rw [pivot_zero_of_const_one _ (fun _ => rfl)]
  exact one_pos

lemma c3_repeat {Φ : Row 3 → ℝ} (hs : Standing (c3 Φ) 3) :
    (c3 Φ).same 1 = {0} ∧ (c3 Φ).coef 1 0 = 1 ∧ (c3 Φ).pivot 1 = 0 ∧
      ∀ᵐ u ∂((c3 Φ).pop 2).law, u 1 = u 0 :=
  first_repeat_geometry hs (by decide) rfl (c3_pivot_zero Φ) (fun _ => rfl) (c3_freeze_one Φ)

private lemma c3_pivot_two {Φ : Row 3 → ℝ} (hs : Standing (c3 Φ) 3)
    (hb : ∀ t, |Φ t| ≤ min (|t 0|) (1/2)) : 0 < (c3 Φ).pivot 2 := by
  refine pivot_pos_of_nonconstant hs (by decide) ?_ (fun _ => rfl) ?_
  · intro a ha
    have h := (mem_retained_population hs (by decide : 2 < 3)).1 ha
    have ha₂ := h.1
    interval_cases a
    · simp
    · rw [(c3_repeat hs).2.2.1] at h
      exact ((lt_irrefl 0) h.2.2).elim
  · refine prefix_two_nonconstant hs (by decide) (first_pop_not_const _ rfl)
      (F := (c3 Φ).freeze 2) (q := 1) one_ne_zero ?_
    exact ae_of_all _ fun u => by simp [c3_freeze_two hb]

private lemma c3_first_reduced_gaussian {Φ : Row 3 → ℝ} (hs : Standing (c3 Φ) 3) :
    (((c3 Φ).reducedLaw 2).map fun u => picked ((c3 Φ).pos 2) u 0) = gaussianReal 0 1 := by
  have hp : (0 : Fin 2) ∈ (c3 Φ).pos 2 := by simp [Program.pos, c3_pivot_zero]
  rw [Program.reducedLaw, Measure.map_map (measurable_selected _ _) (measurable_pick _)]
  have he : (fun u => picked ((c3 Φ).pos 2) u 0) ∘ pick ((c3 Φ).pos 2) =
      (fun u : Row 1 => u 0) ∘ GenX.restrRow (show 1 ≤ 2 by decide) := by
    funext u
    exact picked_pick_of_mem _ _ _ hp
  rw [he, ← Measure.map_map (measurable_pi_apply _) (GenX.measurable_restrRow _),
    population_law_restrRow hs (by decide : 1 ≤ 2) (by decide),
    first_pop_gaussian_map _ rfl,
    Measure.map_map (measurable_pi_apply (0 : Fin 1)) measurable_singletonRow]
  exact Measure.map_id

lemma c3_integrands {Φ : Row 3 → ℝ}
    (hb : ∀ t, |Φ t| ≤ min (|t 0|) (1/2)) (hs : Standing (c3 Φ) 3) :
    (c3 Φ).integrands 3 (fun _ F => (c3 Φ).osc F) := by
  refine ⟨fun k hk => ?_, fun j => ?_⟩
  · interval_cases k
    · exact (oscillation_algebra (reduced_probability_moments hs 0 (by decide)).2
        ((c3 Φ).surrogate Set.univ 0)).1 1
    · change (c3 Φ).osc (fun x : Row 1 × Row 4 => 1 + x.2 0 * x.1 0)
      have hF : (c3 Φ).osc (fun x : Row 1 × Row 4 => x.2 0) := by
        simpa only [Fin.append_right] using packed_pseudoLipschitz_osc_before hs (by decide : 1 ≤ 3)
          (Blocks.pl_coord (Fin.natAdd 1 (0 : Fin 4)))
      have hG : (c3 Φ).osc (fun x : Row 1 × Row 4 => x.1 0) := by
        simpa only [Fin.append_left] using packed_pseudoLipschitz_osc_before hs (by decide : 1 ≤ 3)
          (Blocks.pl_coord (Fin.castAdd 4 (0 : Fin 1)))
      have hA := oscillation_algebra (θ := ((c3 Φ).pop 1).θ) (reduced_probability_moments hs 1 (by decide)).2 ((c3 Φ).surrogate Set.univ 1)
      unfold Program.osc
      simpa only [one_mul] using (hA.2 _ _ (hA.1 1) (hA.2 _ _ hF hG).2).1 1 1
    · let P := c3 Φ
      change P.osc (fun x : Row 2 × Row 4 => (1 + x.2 3) * x.1 0)
      have hF : P.osc (fun x : Row 2 × Row 4 => x.2 3) := by
        apply osc_small_parameter hs (by decide) (measurable_pi_apply _)
        intro t
        have he : (P.pop 2).θ 3 = 0 := c3_theta_map_zero hb
        simpa only [Real.norm_eq_abs, Pi.sub_apply, he, sub_zero] using
          norm_le_pi_norm (t - (P.pop 2).θ) (3 : Fin 4)
      have hG : P.osc (fun x : Row 2 × Row 4 => x.1 0) := by
        simpa only [Fin.append_left] using packed_pseudoLipschitz_osc_before hs (by decide : 2 ≤ 3)
          (Blocks.pl_coord (Fin.castAdd 4 (0 : Fin 2)))
      have hA := oscillation_algebra (θ := (P.pop 2).θ) (reduced_probability_moments hs 2 (by decide)).2 (P.surrogate Set.univ 2)
      have hf : P.osc (fun x : Row 2 × Row 4 => 1 + x.2 3) := by
        unfold Program.osc
        simpa only [one_mul] using hA.2 _ _ (hA.1 1) hF |>.1 1 1
      exact (hA.2 _ _ hf hG).2
  · fin_cases j
    · change (c3 Φ).osc (fun x : Row 1 × Row 4 => x.1 0)
      simpa only [Fin.append_left] using packed_pseudoLipschitz_osc_before hs (by decide : 1 ≤ 3)
        (Blocks.pl_coord (Fin.castAdd 4 (0 : Fin 1)))
    · change (c3 Φ).osc (fun x : Row 2 × Row 4 => independentMoment (x.1 0))
      exact osc_borel_positive (by simp [Program.pos, c3_pivot_zero]) code_borel fun x => by
        have h := code_bounded x
        simpa only [abs_of_nonneg h.1] using h.2
    · change (c3 Φ).osc (fun x : Row 2 × Row 4 => independentMoment (x.1 1))
      exact osc_code_singular (by simp [Program.pos,c3_pivot_zero]) (c3_repeat hs).2.2.1
        (c3_repeat hs).1 (c3_repeat hs).2.1 (c3_first_reduced_gaussian hs)
    · trivial

def c3_test (q : ℕ ≃ ℚ) (x : Row 3 × Row 4) : ℝ :=
  if x.1 2 ∈ selectorTarget q then 1 else 0

lemma c3_test_osc {Φ : Row 3 → ℝ} {q : ℕ ≃ ℚ} (hs : Standing (c3 Φ) 3)
    (hb : ∀ t, |Φ t| ≤ min (|t 0|) (1/2)) : (c3 Φ).osc (c3_test q) := by
  change (c3 Φ).osc (fun x : Row 3 × Row 4 => if x.1 2 ∈ selectorTarget q then 1 else 0)
  apply osc_borel_positive (j := (2 : Fin 3)) (f := fun x => if x ∈ selectorTarget q then 1 else 0)
    (Finset.mem_filter.2 ⟨Finset.mem_univ _, (show 0 < (c3 Φ).pivot (2 : Fin 3).val from c3_pivot_two hs hb)⟩)
  · exact Measurable.ite (baire_target_regular q).1 measurable_const measurable_const
  · intro x
    split_ifs <;> norm_num

lemma c3_center_zero {Φ : Row 3 → ℝ} {q : ℕ ≃ ℚ} (hs : Standing (c3 Φ) 3)
    (hb : ∀ t, |Φ t| ≤ min (|t 0|) (1/2)) : (c3 Φ).center (c3_test q) = 0 := by
  let hq := baire_target_regular q
  have h := population_last_avoids_null hs (by decide) (c3_pivot_two hs hb) hq.1 hq.2.2.2
  unfold Program.center
  calc
    _ = ∫ _ : Row 3, (0 : ℝ) ∂((c3 Φ).pop 3).law := integral_congr_ae (by
      filter_upwards [h] with u hu
      show c3_test q (u, ((c3 Φ).pop 3).θ) = 0
      have hu' : u 2 ∉ selectorTarget q := hu
      simp only [c3_test, if_neg hu'])
    _ = 0 := integral_zero _ _

end TensorEngine.BorelFeedback
