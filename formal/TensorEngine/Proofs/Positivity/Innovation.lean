/- Non-cancellation for sums with a fresh Gaussian innovation (`Proofs/Positivity.lean`): a coordinate xi_t of a
   standard Gaussian vector is uncorrelated with every square-integrable F that does not read it, and disjoint
   supports add in energy. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Kernel
import TensorEngine.Proofs.Programs.Stein

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Positivity

open Programs

/-- xi_t is uncorrelated with an F that does not read coordinate t. -/
lemma coord_mul_eq_zero {k : ℕ} (t : Fin k) {F : (Fin k → ℝ) → ℝ} (hF : MemLp F 2 (stdPi k))
    (hind : ∀ x y, (∀ j, j ≠ t → x j = y j) → F x = F y) : ∫ ξ, ξ t * F ξ ∂(stdPi k) = 0 := by
  cases k with
  | zero => exact t.elim0
  | succ m =>
    have hint : Integrable (fun ξ : Fin (m + 1) → ℝ => ξ t * F ξ) (stdPi (m + 1)) :=
      (memLp_coord (A := Fin (m + 1)) t).integrable_mul hF
    rw [integral_stdPi_insertNth t hint]
    refine integral_eq_zero_of_ae (Filter.Eventually.of_forall fun y => ?_)
    have hconst : ∀ s : ℝ, F (Fin.insertNth (α := fun _ => ℝ) t s y) = F (Fin.insertNth (α := fun _ => ℝ) t 0 y) :=
      fun s => hind _ _ fun j hj => by
        obtain ⟨i, rfl⟩ := Fin.exists_succAbove_eq hj
        simp
    simp only [Fin.insertNth_apply_same, hconst, integral_mul_const, integral_id_gaussianReal, zero_mul]
    rfl

/-- The energy of an innovation plus an independent-of-it term. -/
lemma innovation_sq {k : ℕ} (t : Fin k) (a : ℝ) {F : (Fin k → ℝ) → ℝ} (hF : MemLp F 2 (stdPi k))
    (hind : ∀ x y, (∀ j, j ≠ t → x j = y j) → F x = F y) :
    ∫ ξ, (a * ξ t + F ξ) ^ 2 ∂(stdPi k) = a ^ 2 + ∫ ξ, (F ξ) ^ 2 ∂(stdPi k) := by
  have hξ : MemLp (fun ξ : Fin k → ℝ => ξ t) 2 (stdPi k) := memLp_coord (A := Fin k) t
  have h1 : Integrable (fun ξ : Fin k → ℝ => ξ t * ξ t) (stdPi k) := hξ.integrable_mul hξ
  have h2 : Integrable (fun ξ : Fin k → ℝ => ξ t * F ξ) (stdPi k) := hξ.integrable_mul hF
  have h3 : Integrable (fun ξ => F ξ * F ξ) (stdPi k) := hF.integrable_mul hF
  have hexp : ∀ ξ : Fin k → ℝ, (a * ξ t + F ξ) ^ 2 = a ^ 2 * (ξ t * ξ t) + 2 * a * (ξ t * F ξ) + F ξ * F ξ := by
    intro ξ
    ring
  simp only [hexp]
  have hA : Integrable (fun ξ : Fin k → ℝ => a ^ 2 * (ξ t * ξ t) + 2 * a * (ξ t * F ξ)) (stdPi k) :=
    (h1.const_mul _).add (h2.const_mul _)
  rw [integral_add hA h3, integral_add (h1.const_mul _) (h2.const_mul _),
    integral_const_mul, integral_const_mul, coord_mul_eq_zero t hF hind, integral_coord_mul]
  simp [sq]

/-- Coordinatewise, one nonzero summand at most: the square of the sum is the sum of the squares. -/
lemma sq_sum_of_disjoint {K : ℕ} (x : Fin K → ℝ) (h : ∀ i j, i ≠ j → x i = 0 ∨ x j = 0) :
    (∑ j, x j) ^ 2 = ∑ j, x j ^ 2 := by
  have key : ∀ s : Finset (Fin K), (∑ j ∈ s, x j) ^ 2 = ∑ j ∈ s, x j ^ 2 := by
    intro s
    induction s using Finset.induction_on with
    | empty => simp
    | insert i s hi ih =>
      have hz : x i * ∑ j ∈ s, x j = 0 := by
        by_cases hxi : x i = 0
        · simp [hxi]
        · rw [Finset.sum_eq_zero fun j hj => (h i j (by rintro rfl; exact hi hj)).resolve_left hxi, mul_zero]
      rw [Finset.sum_insert hi, Finset.sum_insert hi, ← ih]
      nlinarith [hz]
  exact key Finset.univ

end TensorEngine.Positivity
