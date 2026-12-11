-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Empirical

open MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program
variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

omit [DecidableEq C] in
/-- A union of two exceptional events has the same stretched exponent. -/
theorem eventRate_union {R β : ℝ} {E F : (n : C → ℕ) → Set (P.Sample n)}
    (hE : P.EventRate R β E) (hF : P.EventRate R β F) :
    P.EventRate R β (fun n => E n ∪ F n) := by
  obtain ⟨B, hB, a, ha, N, h⟩ := hE
  obtain ⟨B', hB', a', ha', N', h'⟩ := hF
  refine ⟨B+B', by positivity, min a a', lt_min ha ha', max N N', ?_⟩
  intro n hn hN
  refine (measure_union_le _ _).trans ((add_le_add
    (h n hn ((le_max_left _ _).trans hN)) (h' n hn ((le_max_right _ _).trans hN))).trans ?_)
  rw [← ENNReal.ofReal_add (by positivity) (by positivity)]
  apply ENNReal.ofReal_le_ofReal
  have hp : 0 ≤ (minDim n : ℝ) ^ β := Real.rpow_nonneg (by positivity) _
  calc
    _ ≤ B * Real.exp (-(min a a' * (minDim n : ℝ) ^ β)) +
          B' * Real.exp (-(min a a' * (minDim n : ℝ) ^ β)) :=
      add_le_add
        (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (neg_le_neg
          (mul_le_mul_of_nonneg_right (min_le_left _ _) hp))) hB.le)
        (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (neg_le_neg
          (mul_le_mul_of_nonneg_right (min_le_right _ _) hp))) hB'.le)
    _ = _ := by ring

/-- An exceptional event stays controlled after reducing the event. -/
theorem eventRate_mono {R β : ℝ} {E F : (n : C → ℕ) → Set (P.Sample n)}
    (hF : P.EventRate R β F) (hEF : ∀ n, E n ⊆ F n) : P.EventRate R β E := by
  obtain ⟨B,hB,c,hc,N,h⟩ := hF
  exact ⟨B,hB,c,hc,N,fun n hn hN => (measure_mono (hEF n)).trans (h n hn hN)⟩

/-- Finite families of exceptional events retain the same stretched exponent. -/
theorem eventRate_finite_union {R β : ℝ} {I : Type*} (S : Finset I)
    (E : I → (n : C → ℕ) → Set (P.Sample n))
    (h : ∀ i ∈ S, P.EventRate R β (E i)) :
    P.EventRate R β (fun n => ⋃ i ∈ S, E i n) := by
  classical
  induction S using Finset.induction_on with
  | empty =>
    refine ⟨1,zero_lt_one,1,zero_lt_one,0,fun n _ _ => ?_⟩
    simp
  | insert a s ha ih =>
    have h₁ := h a (mem_insert_self _ _)
    have h₂ := ih (fun i hi => h i (mem_insert_of_mem hi))
    have he (n : C → ℕ) : (⋃ i ∈ insert a s, E i n) = E a n ∪ ⋃ i ∈ s, E i n := by
      ext x
      simp only [Set.mem_iUnion,Set.mem_union,mem_insert]
      aesop
    simpa only [he] using P.eventRate_union h₁ h₂

end TensorEngine.VardimReal.BetaStar.Program
