/- The structural event and its failure constant (P76 §5.5, (5.16) and (5.22); gap G5a).

   Ω_{m+1,n} = Ω_{m,n} ∩ 𝒩ᶜ ∩ S_{m,n}(δ₀) ∩ {P_{m,n}P₄ ≤ M_U} ∩ {n ≥ N_str}: the null relations cost 0 on Ω_{m,n}
   ((5.7)), each seed test h and the fourth-moment test cost their prefix rate constants, and the small-width
   exception costs N_str²/n², so P(Ω_{m+1,n}ᶜ) ≤ (𝖠_m + Σ_h 𝖢_m(h) + 𝖢_m(P₄, 1) + N_str²)/n². -/
import Mathlib.Probability.Moments.Basic

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

/-- 1{n < N} ≤ N²/n² for n ≥ 1. -/
lemma small_width_le {n N : ℕ} (hn : 1 ≤ n) (h : n < N) : (1 : ℝ≥0∞) ≤ (N : ℝ≥0∞) ^ 2 / (n : ℝ≥0∞) ^ 2 := by
  have hn0 : (n : ℝ≥0∞) ^ 2 ≠ 0 := pow_ne_zero 2 (Nat.cast_ne_zero.2 (by omega))
  rw [ENNReal.le_div_iff_mul_le (Or.inl hn0) (Or.inl (by simp)), one_mul]
  exact_mod_cast Nat.pow_le_pow_left h.le 2

/-- **(5.22)**: the failure probability of the structural event (5.16) is at most
    (𝖠_m + Σ_h 𝖢_h + 𝖢₄ + N_str²)/n². -/
theorem structural_event_bound {Ω ι : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
    {n Nstr : ℕ} (hn : 1 ≤ n) {A Nrel G4 : Set Ω} (Q : Finset ι) (Gs : ι → Set Ω) {Am C4 : ℝ≥0∞} {C : ι → ℝ≥0∞}
    (hA : P Aᶜ ≤ Am / (n : ℝ≥0∞) ^ 2) (hN : P (A ∩ Nrel) = 0)
    (hG : ∀ h ∈ Q, P (Gs h)ᶜ ≤ C h / (n : ℝ≥0∞) ^ 2) (h4 : P G4ᶜ ≤ C4 / (n : ℝ≥0∞) ^ 2) :
    P (A ∩ Nrelᶜ ∩ (⋂ h ∈ Q, Gs h) ∩ G4 ∩ {_ω | Nstr ≤ n})ᶜ
      ≤ (Am + ∑ h ∈ Q, C h + C4 + (Nstr : ℝ≥0∞) ^ 2) / (n : ℝ≥0∞) ^ 2 := by
  have hsub : (A ∩ Nrelᶜ ∩ (⋂ h ∈ Q, Gs h) ∩ G4 ∩ {_ω | Nstr ≤ n})ᶜ
      ⊆ Aᶜ ∪ (A ∩ Nrel) ∪ (⋃ h ∈ Q, (Gs h)ᶜ) ∪ G4ᶜ ∪ {_ω | n < Nstr} := by
    intro ω hω
    simp only [Set.mem_compl_iff, Set.mem_inter_iff, Set.mem_iInter, Set.mem_ofPred_eq, not_and, not_le] at hω
    simp only [Set.mem_union, Set.mem_compl_iff, Set.mem_inter_iff, Set.mem_iUnion, Set.mem_ofPred_eq,
      exists_prop]
    by_cases hA' : ω ∈ A
    · by_cases hN' : ω ∈ Nrel
      · exact Or.inl (Or.inl (Or.inl (Or.inr ⟨hA', hN'⟩)))
      by_cases hG' : ∀ h ∈ Q, ω ∈ Gs h
      · by_cases h4' : ω ∈ G4
        · exact Or.inr (hω ⟨⟨⟨hA', hN'⟩, hG'⟩, h4'⟩)
        · exact Or.inl (Or.inr h4')
      push Not at hG'
      exact Or.inl (Or.inl (Or.inr hG'))
    · exact Or.inl (Or.inl (Or.inl (Or.inl hA')))
  have hsmall : P {_ω | n < Nstr} ≤ (Nstr : ℝ≥0∞) ^ 2 / (n : ℝ≥0∞) ^ 2 := by
    by_cases h : n < Nstr
    · exact prob_le_one.trans (small_width_le hn h)
    · simp [h]
  have hUn : P (⋃ h ∈ Q, (Gs h)ᶜ) ≤ (∑ h ∈ Q, C h) / (n : ℝ≥0∞) ^ 2 := by
    rw [ENNReal.sum_div]
    exact (measure_biUnion_finset_le Q _).trans (Finset.sum_le_sum hG)
  refine (measure_mono hsub).trans ?_
  refine (measure_union_le _ _).trans ?_
  rw [ENNReal.add_div, ENNReal.add_div, ENNReal.add_div]
  gcongr
  refine (measure_union_le _ _).trans (add_le_add ?_ h4)
  refine (measure_union_le _ _).trans (add_le_add ?_ hUn)
  refine (measure_union_le _ _).trans ?_
  rw [hN, add_zero]
  exact hA

end TensorEngine.Programs.Measurable
