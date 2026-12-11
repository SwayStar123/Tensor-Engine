-- owner: S-G5sq
import Mathlib.MeasureTheory.Constructions.Polish.Basic
import TensorEngine.Proofs.BorelFeedback.DyadicCode

open Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

/-- Sorted distinct samples in (0,1). -/
def SortedSample (n : ℕ) : Set (Row n) := {u | (∀ i, u i ∈ Set.Ioo 0 1) ∧ StrictMono u}

/-- The decoder's forward sample-average map. -/
def codeAverage {n : ℕ} (u : SortedSample n) : ℝ :=
  (∑ i, dyadicCode (u.val i)) / (n : ℝ)

/-- A Borel decoder on each disjoint code image (positive sample sizes). -/
def CodeDecoding : Prop :=
  (∀ n > 0, Function.Injective (@codeAverage n) ∧ MeasurableSet (Set.range (@codeAverage n)) ∧
    ∃ g : Set.range (@codeAverage n) → SortedSample n, Measurable g ∧
      ∀ x, codeAverage (g x) = x.val) ∧
  ∀ n m : ℕ, 0 < n → 0 < m → n ≠ m → Disjoint (Set.range (@codeAverage n)) (Set.range (@codeAverage m))

private def samplePoint {n : ℕ} (u : SortedSample n) (i : Fin n) : Set.Ioo (0 : ℝ) 1 :=
  ⟨u.val i, u.property.1 i⟩

private def sampleWeights {n : ℕ} (u : SortedSample n) : Set.Ioo (0 : ℝ) 1 →₀ ℚ :=
  ∑ i, Finsupp.single (samplePoint u i) (n : ℚ)⁻¹

private lemma sampleWeights_apply {n : ℕ} (u : SortedSample n) (x : Set.Ioo (0 : ℝ) 1) :
    sampleWeights u x = if x.val ∈ Set.range u.val then (n : ℚ)⁻¹ else 0 := by
  change (Finsupp.lapply x : (Set.Ioo (0 : ℝ) 1 →₀ ℚ) →ₗ[ℚ] ℚ) (∑ i,
    Finsupp.single (samplePoint u i) (n : ℚ)⁻¹) = _
  simp only [map_sum, Finsupp.lapply_apply]
  by_cases hx : x.val ∈ Set.range u.val
  · obtain ⟨i, hi⟩ := hx
    have he : samplePoint u i = x := Subtype.ext hi
    rw [if_pos ⟨i, hi⟩, Finset.sum_eq_single i, he]
    · simp
    · intro j _ hji
      have hn : samplePoint u j ≠ x := fun h =>
        hji (u.property.2.injective (congrArg Subtype.val (h.trans he.symm)))
      simp [Finsupp.single_apply, hn]
    · exact fun h => (h (Finset.mem_univ _)).elim
  · rw [if_neg hx]
    apply Finset.sum_eq_zero
    intro i _
    have hn : samplePoint u i ≠ x := fun h => hx ⟨i, congrArg Subtype.val h⟩
    simp [Finsupp.single_apply, hn]

private lemma code_average_eq_weights {n : ℕ} (u : SortedSample n) :
    codeAverage u = Finsupp.linearCombination ℚ (fun x : Set.Ioo (0 : ℝ) 1 => dyadicCode x.val) (sampleWeights u) := by
  simp only [codeAverage, sampleWeights, map_sum, Finsupp.linearCombination_single, samplePoint,
    Rat.smul_def, Rat.cast_inv, Rat.cast_natCast, div_eq_mul_inv, mul_comm]
  rw [Finset.mul_sum]

private lemma sampleWeights_eq_of_average_eq (h : CodeIndependent) {n m : ℕ}
    {u : SortedSample n} {v : SortedSample m} (he : codeAverage u = codeAverage v) :
    sampleWeights u = sampleWeights v := by
  rw [code_average_eq_weights, code_average_eq_weights] at he
  exact h.finsuppLinearCombination_injective he

private lemma sample_range_subset {n m : ℕ} (hn : 0 < n)
    {u : SortedSample n} {v : SortedSample m} (he : sampleWeights u = sampleWeights v) :
    Set.range u.val ⊆ Set.range v.val := by
  rintro _ ⟨i, rfl⟩
  have h := DFunLike.congr_fun he (samplePoint u i)
  rw [sampleWeights_apply, sampleWeights_apply] at h
  by_contra hv
  have hv' : (samplePoint u i).val ∉ Set.range v.val := hv
  rw [ite_eq_left ⟨i, rfl⟩, ite_eq_right hv'] at h
  exact inv_ne_zero (Nat.cast_ne_zero.mpr hn.ne') h

lemma code_average_injective (h : CodeIndependent) (n : ℕ) (hn : 0 < n) :
    Function.Injective (@codeAverage n) := by
  intro u v he
  have hw := sampleWeights_eq_of_average_eq h he
  exact Subtype.ext (u.property.2.eq_of_range_eq v.property.2
    (Set.Subset.antisymm (sample_range_subset hn hw) (sample_range_subset hn hw.symm)))

private lemma sortedSample_measurable (n : ℕ) : MeasurableSet (SortedSample n) := by
  have hsort : {u : Row n | StrictMono u} =
      ⋂ i : Fin n, ⋂ j : Fin n, if i < j then {u : Row n | u i < u j} else Set.univ := by
    ext u
    simp only [Set.mem_setOf_eq, Set.mem_iInter]
    constructor
    · intro hu i j
      by_cases hij : i < j
      · simpa [hij] using hu hij
      · simp [hij]
    · intro hu i j hij
      simpa [hij] using hu i j
  have hsplit : SortedSample n =
      (⋂ i : Fin n, (fun u : Row n => u i) ⁻¹' Set.Ioo 0 1) ∩ {u | StrictMono u} := by
    ext u
    simp [SortedSample]
  rw [hsplit]
  refine (MeasurableSet.iInter fun i => measurable_pi_apply i measurableSet_Ioo).inter ?_
  rw [hsort]
  refine MeasurableSet.iInter fun i => MeasurableSet.iInter fun j => ?_
  split_ifs
  · exact measurableSet_lt (measurable_pi_apply i) (measurable_pi_apply j)
  · exact MeasurableSet.univ

private lemma codeAverage_measurable (n : ℕ) : Measurable (@codeAverage n) := by
  exact (Finset.measurable_sum _ fun i _ =>
    measurable_dyadicCode.comp ((measurable_pi_apply i).comp measurable_subtype_coe)).div_const _

lemma code_inverse_borel (n : ℕ) (hn : 0 < n) (h : Function.Injective (@codeAverage n)) :
    MeasurableSet (Set.range (@codeAverage n)) ∧
    ∃ g : Set.range (@codeAverage n) → SortedSample n, Measurable g ∧
      ∀ x, codeAverage (g x) = x.val := by
  letI : StandardBorelSpace (SortedSample n) := (sortedSample_measurable n).standardBorel
  have he := (codeAverage_measurable n).measurableEmbedding h
  exact ⟨he.measurableSet_range, Set.rangeSplitting _, he.measurable_rangeSplitting, Set.apply_rangeSplitting _⟩

lemma code_sizes_disjoint (h : CodeIndependent) (n m : ℕ) (hn : 0 < n) (hm : 0 < m) (hne : n ≠ m) :
    Disjoint (Set.range (@codeAverage n)) (Set.range (@codeAverage m)) := by
  rw [Set.disjoint_left]
  rintro z ⟨u, rfl⟩ ⟨v, hv⟩
  have hw := sampleWeights_eq_of_average_eq h hv.symm
  let i : Fin n := ⟨0, hn⟩
  obtain ⟨j, hj⟩ := sample_range_subset hn hw (Set.mem_range_self i)
  have he := DFunLike.congr_fun hw (samplePoint u i)
  rw [sampleWeights_apply, sampleWeights_apply, if_pos ⟨i, rfl⟩, if_pos ⟨j, hj⟩] at he
  exact hne (by exact_mod_cast inv_injective he)

lemma code_decoding (h : CodeIndependent) : CodeDecoding :=
  ⟨fun n hn => ⟨code_average_injective h n hn, code_inverse_borel n hn (code_average_injective h n hn)⟩,
    code_sizes_disjoint h⟩

end TensorEngine.BorelFeedback
