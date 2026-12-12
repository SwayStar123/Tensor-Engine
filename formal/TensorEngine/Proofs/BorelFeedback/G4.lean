import TensorEngine.Proofs.BorelFeedback.ExactReduction
import TensorEngine.Proofs.BorelFeedback.ScalarInstructions
import TensorEngine.Proofs.BorelFeedback.FirstColumn

open Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

/-- Scaling a repeated input by one plus the sample mean needs a varying exact coefficient. -/
def g4 : Program 1 1 where
  mat := fun _ => 0
  tr := fun _ => false
  time := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  scalar := fun _ => .moment (fun x => x.1 0)
  φ := fun k x => if h : 1 ≤ k then 1 + x.2 ⟨0,h⟩ else 1

/-- The reconstruction coefficient varies with the first empirical mean. -/
def g4Coef : Coefficients 1 := fun k t _ => if k = 1 then 1 + t 0 else 0

lemma h1_parameter_coord {d l : ℕ} (ν : Measure (Row d)) [IsProbabilityMeasure ν]
    (t₀ : Row l) (i : Fin l) : H1 ν t₀ (fun x => x.2 i) := by
  have hnorm (t : Row l) : |t i - t₀ i| ≤ ‖t-t₀‖ := by
    simpa only [Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (t-t₀) i
  refine ⟨⟨(measurable_pi_apply i).comp measurable_snd, 1, zero_lt_one, |t₀ i|+1, 0, ?_⟩,
    1, (fun r _ => r), ⟨zero_lt_one, ⟨1, 0, ?_⟩, ?_, ?_⟩, ∅, MeasurableSet.empty, measure_empty, ?_⟩
  · intro u t ht
    have he : |t i| ≤ |t i - t₀ i| + |t₀ i| := by
      simpa only [sub_add_cancel] using abs_add_le (t i - t₀ i) (t₀ i)
    simp only [pow_zero, mul_one]
    linarith [hnorm t]
  · intro r hr hrs
    exact ⟨measurable_const, fun u => ⟨hr.le, by simpa using hrs⟩⟩
  · intro r _ _
    exact integrable_const r
  · simp only [integral_const, probReal_univ, one_smul]
    exact tendsto_id.mono_left nhdsWithin_le_nhds
  · intro r _ _ u _ t ht
    exact (hnorm t).trans ht

lemma g4_standing : Standing g4 2 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro k _
    simp only [g4]
    split_ifs
    · exact ((measurable_pi_apply _).comp measurable_snd).const_add 1
    · exact measurable_const
  · intro k _
    unfold Program.freeze Program.input
    simp only [g4]
    split_ifs
    · exact Programs.Measurable.PolyBounded.const _
    · exact Programs.Measurable.PolyBounded.const 1
  · intro j
    change 1 ≤ 2
    decide
  · intro j
    change Measurable (fun x : Row 1 × Row j.val => x.1 0) ∧
      Programs.Measurable.PolyBounded (fun u : Row 1 => u 0)
    refine ⟨(measurable_pi_apply _).comp measurable_fst, 1, 1, fun u => ?_⟩
    rw [← Real.norm_eq_abs, pow_one, one_mul]
    exact (norm_le_pi_norm u (0 : Fin 1)).trans (le_add_of_nonneg_left zero_le_one)

lemma g4_theta_one : (g4.pop 1).θ = 0 := by
  funext j
  rw [population_instruction (P := g4) j (k := 1) rfl]
  have hz := first_pop_mean g4 rfl
  change (∫ u, (GenX.restrRow (le_rfl : 1 ≤ 1) u) 0 ∂(g4.pop 1).law) = _
  simpa [GenX.restrRow] using hz

lemma g4_pivot_zero : g4.pivot 0 = 1 := pivot_zero_of_const_one g4 fun _ => rfl

private lemma g4_frozen_one (u : Row 1) : g4.freeze 1 u = 1 := by
  unfold Program.freeze
  rw [g4_theta_one]
  change 1 + (0:ℝ) = 1
  simp

lemma g4_repeat : g4.same 1 = {0} ∧ g4.coef 1 0 = 1 ∧ g4.pivot 1 = 0 ∧
    ∀ᵐ u ∂(g4.pop 2).law, u 1 = u 0 :=
  first_repeat_geometry g4_standing le_rfl rfl (by simp [g4_pivot_zero])
    (fun _ => rfl) g4_frozen_one

lemma g4_strict : HybridHyp g4 2 ∅ g4Coef ∧ ¬ ConstantHyp g4 2 := by
  refine ⟨⟨g4_standing, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩
  · intro k _ t t' ht
    funext j
    by_cases hk : k = 1
    · subst k
      simp [g4Coef, ht 0 le_rfl]
    · simp [g4Coef, hk]
  · intro k _ j
    by_cases hk : k = 1
    · simpa only [g4Coef, ite_eq_left hk] using
        ((measurable_pi_apply (0 : Fin 1)).const_add 1)
    · simpa only [g4Coef, ite_eq_right hk] using measurable_const
  · simp
  · simp
  · intro k hk hq _
    have hk1 : k = 1 := by
      by_contra hne
      have hk0 : k = 0 := by omega
      subst k
      rw [g4_pivot_zero] at hq
      exact one_ne_zero hq
    subst k
    refine ⟨1, zero_lt_one, ∅, MeasurableSet.empty, measure_empty, ?_⟩
    intro u hu v t ht
    dsimp only
    rw [g4_repeat.1, Finset.sum_singleton]
    change 1 + t 0 = (1+t 0)*1
    ring
  · refine ⟨?_, ?_⟩
    · intro k hk
      apply (deadOsc_empty_iff g4 g4Coef _).2
      interval_cases k
      · exact h1_const _ _ 1
      · letI := (reduced_probability_moments g4_standing 1 (by decide)).1
        change H1 (g4.reducedLaw 1) (g4.pop 1).θ (fun x => 1 + x.2 0)
        simpa only [one_mul] using h1_linear
          (h1_const (g4.reducedLaw 1) (g4.pop 1).θ 1)
          (h1_parameter_coord (g4.reducedLaw 1) (g4.pop 1).θ 0) 1 1
    · intro j
      change g4.deadOsc ∅ g4Coef (fun x : Row 1 × Row 1 => x.1 0)
      apply (deadOsc_empty_iff g4 g4Coef _).2
      have hp : (0 : Fin 1) ∈ g4.pos 1 := by
        simp [Program.pos, positiveSlots, g4_pivot_zero]
      have he : g4.comp g4Coef (fun x : Row 1 × Row 1 => x.1 0) =
          fun x => picked (g4.pos 1) x.1 0 := by
        funext x
        simp only [Program.comp, Program.embed, rebuildRow, hp, ite_true, Fin.val_zero]
      rw [he]
      refine h1_parameterFree (F := fun u => picked (g4.pos 1) u 0) ?_ ?_ _ _
      · unfold picked
        split_ifs <;> fun_prop
      · refine ⟨1, 1, fun u => ?_⟩
        rw [pow_one, one_mul, ← Real.norm_eq_abs]
        exact (norm_picked_le_reduced _ _ _).trans (le_add_of_nonneg_left zero_le_one)
  · intro h
    obtain ⟨r, hr, N, _, hN, he⟩ := h.exact 1 (by decide) g4_repeat.2.2.1
    letI := (probability_moments_pop g4_standing 1 (by decide)).1
    have hn : N ≠ Set.univ := by
      intro e
      rw [e, measure_univ] at hN
      exact one_ne_zero hN
    obtain ⟨u, hu⟩ := Set.nonempty_compl.2 hn
    let t : Row 1 := fun _ => r
    have ht : ‖t-(g4.pop 1).θ‖ ≤ r := by
      rw [g4_theta_one, sub_zero]
      exact (pi_norm_le_iff_of_nonneg hr.le).2 fun _ => by simp [t, Real.norm_eq_abs, abs_of_pos hr]
    have hcontra := he u hu t ht
    rw [g4_repeat.1, Finset.sum_singleton, g4_repeat.2.1] at hcontra
    change 1+r = 1*1 at hcontra
    linarith

end TensorEngine.BorelFeedback
