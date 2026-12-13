import TensorEngine.Proofs.ZeroPivot.NoGoColumns
import TensorEngine.Proofs.ZeroPivot.NoGoProgram
import TensorEngine.Proofs.ZeroPivot.SupportPatch

open Finset Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Rate (FastRate rateClosed_fastRate)

/-- The gate passing the first scalar when it is rational. -/
def ratGate (_u t₀ _t₁ : ℝ) : ℝ := if t₀ ∈ Set.range ((↑) : ℚ → ℝ) then t₀ else 0

/-- The scalar vectors that are irrational or zero in their first coordinate, at the third instruction. -/
def ratSupport (k : ℕ) : Set (Row 2) :=
  if k = 2 then {t | t 0 ∉ Set.range ((↑) : ℚ → ℝ) ∨ t 0 = 0} else Set.univ

private lemma measurable_ratGate : Measurable fun p : ℝ × ℝ × ℝ => ratGate p.1 p.2.1 p.2.2 :=
  Measurable.ite ((Set.countable_range _).measurableSet.preimage (measurable_fst.comp measurable_snd))
    (measurable_fst.comp measurable_snd) measurable_const

private lemma ratGate_zero (u t₁ : ℝ) : ratGate u 0 t₁ = 0 := by
  unfold ratGate
  split_ifs <;> rfl

private lemma abs_ratGate_le (u t₀ t₁ : ℝ) : |ratGate u t₀ t₁| ≤ |t₀| := by
  unfold ratGate
  split_ifs
  · exact le_rfl
  · simp

private lemma ratProgram_mean (n : ℕ) (hn : 0 < n) : ∀ᵐ W ∂matsLaw 3 n,
    (nogo 0 ratGate).evalScalars ((nogo 0 ratGate).run n 2 W) ∈ ratSupport 2 := by
  filter_upwards [ae_all_iff.2 fun q : ℚ => ae_mean_column_ne hn 0 (q : ℝ)] with W hW
  have h0 := (nogo_scalars (c := 0) (g := ratGate) (w := 0) rfl (by omega) le_rfl W
    ((nogo 0 ratGate).run n 2 W) fun _ => rfl).1
  simp only [ratSupport, if_true]
  left
  rintro ⟨q, hq⟩
  rw [h0] at hq
  exact hW q hq.symm

private lemma nogo_pivot_cases {k : ℕ} (hk : k < 3) (hz : (nogo 0 ratGate).pivot k = 0) : k = 2 := by
  obtain ⟨h0, h1, -⟩ := nogo_pivot (c := 0) (g := ratGate) (by omega) ratGate_zero
  interval_cases k
  · exact absurd (h0.symm.trans hz) one_ne_zero
  · exact absurd (h1.symm.trans hz) one_ne_zero
  · rfl

private lemma ratProgram_support : SupportHyp (nogo 0 ratGate) 3 ratSupport where
  standing := nogo_standing (by omega) measurable_ratGate ratGate_zero
  integrands := nogo_integrands_of_bound (by omega) measurable_ratGate ratGate_zero abs_ratGate_le
  exact k hk hz := by
    obtain rfl := nogo_pivot_cases hk hz
    refine ⟨1, one_pos, ∅, MeasurableSet.empty, measure_empty, fun u _ t _ ht => ?_⟩
    rw [nogo_same_two, Finset.sum_empty, nogo_input le_rfl]
    simp only [ratSupport, if_true, Set.mem_setOf_eq] at ht
    unfold ratGate
    rcases ht with ht | ht
    · rw [if_neg ht]
    · split_ifs <;> first | exact ht | rfl
  measurable k _ := by
    unfold ratSupport
    split_ifs
    · exact (((Set.countable_range _).measurableSet.compl.preimage (measurable_pi_apply 0)).union
        ((measurableSet_singleton (0 : ℝ)).preimage (measurable_pi_apply 0)))
    · exact MeasurableSet.univ
  causal k _ t t' h := by
    unfold ratSupport
    split_ifs with hk
    · have : t 0 = t' 0 := h 0 (by subst hk; exact (nogo_time 0).le)
      simp only [Set.mem_setOf_eq, this]
    · exact Iff.rfl
  mem k _ := by
    unfold ratSupport
    split_ifs with hk
    · subst hk
      exact Or.inr (nogo_theta_zero (by omega))
    · exact Set.mem_univ _
  rate k hk hz := by
    obtain rfl := nogo_pivot_cases hk hz
    refine FastRate.mono (b := fun _ => 0) (fun n hn => ?_) rateClosed_fastRate.zero
    exact (ae_iff.1 (ratProgram_mean n hn)).le

private lemma ratProgram_not_constant : ¬ ConstantHyp (nogo 0 ratGate) 3 := by
  intro h
  have hν := (probability_moments_pop h.standing 2 (by omega)).1
  obtain ⟨r, hr, N, -, hN0, hex⟩ := h.exact 2 (by omega) (nogo_pivot (c := 0) (g := ratGate) (by omega)
    ratGate_zero).2.2
  obtain ⟨u, hu⟩ : ∃ u, u ∉ N := by
    by_contra hall
    push_neg at hall
    have : N = Set.univ := Set.eq_univ_of_forall hall
    rw [this, measure_univ] at hN0
    exact one_ne_zero hN0
  obtain ⟨q, hq0, hqr⟩ := exists_rat_btwn hr
  have hθ := nogo_theta_zero (c := 0) (g := ratGate) (by omega)
  have ht : ‖((nogo 0 ratGate).pop 2).θ + Pi.single (0 : Fin 2) (q : ℝ) - ((nogo 0 ratGate).pop 2).θ‖ ≤ r := by
    rw [add_sub_cancel_left]
    refine (pi_norm_le_iff_of_nonneg hr.le).2 fun a => ?_
    by_cases ha : a = 0
    · subst ha
      rw [Pi.single_eq_same, Real.norm_eq_abs, abs_of_pos hq0]
      exact hqr.le
    · rw [Pi.single_eq_of_ne ha, norm_zero]
      exact hr.le
  have := hex u hu _ ht
  rw [nogo_input le_rfl, nogo_same_two, Finset.sum_empty] at this
  simp only [Pi.add_apply, hθ, Pi.single_eq_same, zero_add, ratGate] at this
  rw [if_pos ⟨q, rfl⟩] at this
  exact hq0.ne' this

/-- Exactness on a support strictly extends constant exactness. -/
theorem support_strictly_extends_constant :
    ∃ (P : Program 3 2) (E : ℕ → Set (Row 2)), SupportHyp P 3 E ∧ ¬ ConstantHyp P 3 :=
  ⟨nogo 0 ratGate, ratSupport, ratProgram_support, ratProgram_not_constant⟩

end TensorEngine.BorelFeedback
