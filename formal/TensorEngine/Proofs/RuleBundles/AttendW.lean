/- Attention with random weights, the exact second moment and its P-weighted form (round 4).

   For P a random probability row independent of the values V (as families), V_k ∈ L²:
     E z² = Σ_k Σ_k' E[P_k P_k'] E[V_k V_k']                    (`attend_second_moment_eq`, exact)
   so with the keys' second moment σ² (E V_k² = σ²) the sum splits into the diagonal σ² E Σ_k P_k² and the P-WEIGHTED
   cross mass Σ_{k≠k'} E[P_k P_k'] E[V_k V_k'] ≤ ρ (`attend_second_moment_weighted`). The pairwise bound
   E[V_k V_k'] ≤ ρ of `attend_second_moment` is a special case (the weighted cross mass is then at most ρ⁺ Σ_{k≠k'} E[P_k P_k']
   ≤ ρ⁺). The weighted form is what the value-independence assumption is about: for values V_k = W z_k of fixed
   tokens it is s² E[Σ_{k≠k'} P_k P_k' ⟨z_k, z_k'⟩], the attention-weighted off-diagonal Gram mass (see Linear values). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleBundles.Attend

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Bundles

open Exp Claims

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- **Exact second moment of attention with independent random weights**: E z² = Σ_k Σ_k' E[P_k P_k'] E[V_k V_k']. -/
theorem attend_second_moment_eq {T : ℕ} (P v : Fin T → Ω → ℝ)
    (hP0 : ∀ k ω, 0 ≤ P k ω) (hP1 : ∀ ω, ∑ k, P k ω = 1) (hPm : ∀ k, AEStronglyMeasurable (P k) volume)
    (hv : ∀ k, MemLp (v k) 2) (hind : IndepFun (fun ω k => P k ω) (fun ω k => v k ω)) :
    ∫ ω, (∑ k, P k ω * v k ω) ^ 2 = ∑ k, ∑ k', (∫ ω, P k ω * P k' ω) * ∫ ω, v k ω * v k' ω := by
  have hvv : ∀ k k', Integrable (fun ω => v k ω * v k' ω) := fun k k' => (hv k).integrable_mul (hv k')
  have hterm : ∀ k k', Integrable (fun ω => (P k ω * P k' ω) * (v k ω * v k' ω)) := fun k k' =>
    (hvv k k').bdd_mul ((hPm k).mul (hPm k')) (c := 1) (ae_of_all _ fun ω => by
      rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (hP0 k ω) (hP0 k' ω))]
      have h1 := prob_le_one (fun j => P j ω) (fun j => hP0 j ω) (hP1 ω) k
      have h2 := prob_le_one (fun j => P j ω) (fun j => hP0 j ω) (hP1 ω) k'
      nlinarith [hP0 k ω, hP0 k' ω])
  have hfac : ∀ k k', ∫ ω, (P k ω * P k' ω) * (v k ω * v k' ω) = (∫ ω, P k ω * P k' ω) * ∫ ω, v k ω * v k' ω := by
    intro k k'
    have hi := hind.comp (φ := fun y : Fin T → ℝ => y k * y k') (ψ := fun y : Fin T → ℝ => y k * y k')
      (by fun_prop) (by fun_prop)
    exact hi.integral_fun_mul_eq_mul_integral ((hPm k).mul (hPm k')) (hvv k k').aestronglyMeasurable
  have hsq : ∀ ω, (∑ k, P k ω * v k ω) ^ 2 = ∑ k, ∑ k', (P k ω * P k' ω) * (v k ω * v k' ω) := fun ω => by
    rw [sq, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun k' _ => by ring
  simp_rw [hsq]
  rw [integral_finset_sum _ fun k _ => integrable_finset_sum _ fun k' _ => hterm k k']
  simp_rw [integral_finset_sum _ fun k' _ => hterm _ k']
  simp_rw [hfac]

/-- **The P-weighted form**: with E V_k² = σ² for every key and the weighted cross mass
    Σ_{k≠k'} E[P_k P_k'] E[V_k V_k'] ≤ ρ: E z² ≤ ρ + σ² E Σ_k P_k². -/
theorem attend_second_moment_weighted {T : ℕ} (P v : Fin T → Ω → ℝ) (σ2 ρ : ℝ)
    (hP0 : ∀ k ω, 0 ≤ P k ω) (hP1 : ∀ ω, ∑ k, P k ω = 1) (hPm : ∀ k, AEStronglyMeasurable (P k) volume)
    (hv : ∀ k, MemLp (v k) 2) (hind : IndepFun (fun ω k => P k ω) (fun ω k => v k ω))
    (hdiag : ∀ k, ∫ ω, (v k ω) ^ 2 = σ2)
    (hoff : ∑ k, ∑ k', (if k = k' then 0 else (∫ ω, P k ω * P k' ω) * ∫ ω, v k ω * v k' ω) ≤ ρ) :
    ∫ ω, (∑ k, P k ω * v k ω) ^ 2 ≤ ρ + σ2 * ∫ ω, ∑ k, P k ω ^ 2 := by
  have hPP := integrable_pair P hP0 hP1 hPm
  rw [attend_second_moment_eq P v hP0 hP1 hPm hv hind]
  have hsplit : ∀ k k', (∫ ω, P k ω * P k' ω) * ∫ ω, v k ω * v k' ω
      = (if k = k' then (∫ ω, P k ω * P k ω) * σ2 else 0)
        + (if k = k' then 0 else (∫ ω, P k ω * P k' ω) * ∫ ω, v k ω * v k' ω) := by
    intro k k'
    by_cases h : k = k'
    · subst h
      have : ∫ ω, v k ω * v k ω = σ2 := by simpa [sq] using hdiag k
      rw [if_pos rfl, if_pos rfl, this]; ring
    · rw [if_neg h, if_neg h]; ring
  have hsum : ∑ k, ∑ k', (∫ ω, P k ω * P k' ω) * ∫ ω, v k ω * v k' ω
      = ∑ k, ∑ k', (if k = k' then (∫ ω, P k ω * P k ω) * σ2 else 0)
        + ∑ k, ∑ k', (if k = k' then 0 else (∫ ω, P k ω * P k' ω) * ∫ ω, v k ω * v k' ω) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun k' _ => hsplit k k'
  rw [hsum]
  have h2 : ∑ k, ∑ k', (if k = k' then (∫ ω, P k ω * P k ω) * σ2 else 0) = σ2 * ∫ ω, ∑ k, P k ω ^ 2 := by
    simp only [Finset.sum_ite_eq, Finset.mem_univ, if_true]
    have : ∑ k, ∫ ω, P k ω * P k ω = ∫ ω, ∑ k, P k ω ^ 2 := by
      simp_rw [sq]
      exact (integral_finset_sum _ fun k _ => hPP k k).symm
    rw [mul_comm, ← this, Finset.sum_mul]
  rw [h2]
  linarith

end TensorEngine.Rules.Bundles
