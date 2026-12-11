/- The part of `Proofs/Sums.lean` with the lemmas that use neither the proven claims nor the rule model. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Gram

open MeasureTheory ProbabilityTheory

namespace TensorEngine

/-! ### General lemmas: sums of pairwise uncorrelated terms -/

section General

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

omit [IsProbabilityMeasure (volume : Measure Ω)] in
/-- Independent, mean-zero terms in L² are pairwise uncorrelated: E[ξ_i ξ_j] = E ξ_i E ξ_j = 0. -/
theorem uncorrelated_of_iIndepFun {n : ℕ} (ξ : Fin n → Ω → ℝ) (hL2 : ∀ j, MemLp (ξ j) 2)
    (hind : iIndepFun ξ) (hmean : ∀ j, ∫ ω, ξ j ω = 0) :
    ∀ i j, i ≠ j → ∫ ω, ξ i ω * ξ j ω = 0 := by
  intro i j h
  rw [(hind.indepFun h).integral_fun_mul_eq_mul_integral (hL2 i).aestronglyMeasurable
    (hL2 j).aestronglyMeasurable, hmean i, zero_mul]

omit [IsProbabilityMeasure (volume : Measure Ω)] in
/-- E[(Σ_j W_j x_j)²] = s² Σ_j x_j² for fixed x and weights W_j in L² with E[W_i W_j] = 0 (i ≠ j) and
    E[W_j²] = s² (pairwise uncorrelated with mean zero, or more generally orthogonal in L²). -/
theorem second_moment_weighted_uncorr {n : ℕ} (s : ℝ) (W : Fin n → Ω → ℝ) (x : Fin n → ℝ)
    (hL2 : ∀ j, MemLp (W j) 2) (horth : ∀ i j, i ≠ j → ∫ ω, W i ω * W j ω = 0)
    (hvar : ∀ j, ∫ ω, (W j ω) ^ 2 = s ^ 2) :
    ∫ ω, (∑ j, W j ω * x j) ^ 2 = s ^ 2 * ∑ j, x j ^ 2 := by
  have e : ∀ ω, ∑ j, W j ω * x j = ∑ j, x j * W j ω := fun ω => Finset.sum_congr rfl fun j _ => mul_comm _ _
  simp_rw [e]
  rw [Gram.expand_orth W x (Gram.pairInt_of_memLp hL2) horth, Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by rw [hvar j]; ring

end General

/-! ### Claims -/

/-- Σ_i Σ_j (if i = j then 0 else f i j) = Σ_i Σ_j f i j - Σ_i f i i (the off-diagonal part of a double sum). -/
theorem sum_offdiag {n : ℕ} (f : Fin n → Fin n → ℝ) :
    ∑ i, ∑ j, (if i = j then 0 else f i j) = ∑ i, ∑ j, f i j - ∑ i, f i i := by
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hpt : ∀ j, (if i = j then 0 else f i j) = f i j - (if i = j then f i j else 0) := fun j => by
    split_ifs with h
    · subst h; ring
    · ring
  simp only [hpt, Finset.sum_sub_distrib, Finset.sum_ite_eq, Finset.mem_univ, ite_true]

end TensorEngine
