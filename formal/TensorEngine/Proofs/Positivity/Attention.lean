/- Attention lower bounds for the Positivity area (`Proofs/Positivity.lean`): the causal softmax has Σ p² ≥ 1/K for
   any scores (Cauchy-Schwarz), so attention keeps the values' noise term; at init (constant scores) the softmax
   backward loses only the mean of its input; a self-contraction's diagonal attains its mean in RMS (Jensen). Built on
   the exact identities of `Proofs/Attention.lean`. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import TensorEngine.Proofs.Attention
import TensorEngine.Proofs.Poincare.EfronStein

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Positivity

open Ops

set_option linter.unusedSectionVars false

/-- Σ_k p_k² ≥ 1/K for the causal softmax weights of any scores (K = q + 1 unmasked keys). -/
theorem softmax_sum_sq_lower {T : ℕ} (q : Fin T) (s : Fin T → ℝ) :
    1 / (((q : ℕ) : ℝ) + 1) ≤ ∑ k, (causalSoftmaxRow q s k) ^ 2 := by
  have hK : (0 : ℝ) < ((q : ℕ) : ℝ) + 1 := by positivity
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun k : Fin T => if k ≤ q then (1 : ℝ) else 0)
    (causalSoftmaxRow q s)
  have h1 : ∑ k, (if k ≤ q then (1 : ℝ) else 0) * causalSoftmaxRow q s k = 1 := by
    refine (Finset.sum_congr rfl fun k _ => ?_).trans (causalSoftmaxRow_sum q s)
    split_ifs with hk
    · ring
    · rw [causalSoftmaxRow_masked q s k hk]; ring
  have h2 : ∑ k, (if k ≤ q then (1 : ℝ) else 0) ^ 2 = ((q : ℕ) : ℝ) + 1 := by
    rw [← sum_ite_le_one q]
    refine Finset.sum_congr rfl fun k _ => ?_
    split_ifs <;> norm_num
  rw [h1, h2, one_pow] at hcs
  rw [div_le_iff₀ hK]
  linarith

/-- Scores bounded by B on the unmasked keys: every unmasked weight is ≥ e^{-2B} / K. -/
theorem softmax_entry_lower {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (B : ℝ) (hB : ∀ k, k ≤ q → |s k| ≤ B)
    (k : Fin T) (hk : k ≤ q) :
    Real.exp (-(2 * B)) / (((q : ℕ) : ℝ) + 1) ≤ causalSoftmaxRow q s k := by
  refine (causalSoftmaxRow_spread q s B (fun j k' hj hk' => ?_) k hk).1
  have h1 := abs_le.mp (hB j hj)
  have h2 := abs_le.mp (hB k' hk')
  linarith

/-- The noise term of attention's weighted sum is attained for any fixed weights: (Σ p²) s² ≤ E[out²]. -/
theorem attend_noise {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (T : ℕ) (p : Fin T → ℝ) (m s : ℝ) (ξ : Fin T → Ω → ℝ) (hL2 : ∀ k, MemLp (ξ k) 2)
    (horth : ∀ k k', k ≠ k' → ∫ ω, ξ k ω * ξ k' ω = 0) (hmean : ∀ k, ∫ ω, ξ k ω = 0)
    (hvar : ∀ k, ∫ ω, (ξ k ω) ^ 2 = s ^ 2) :
    (∑ k, p k ^ 2) * s ^ 2 ≤ ∫ ω, (attend p fun k => m + ξ k ω) ^ 2 := by
  have h : attend_mean_plus_noise_identity := attend_mean_plus_noise_identity_holds
  unfold attend_mean_plus_noise_identity at h
  rw [@h Ω _ _ T p m s ξ hL2 horth hmean hvar]
  nlinarith [sq_nonneg ((∑ k, p k) * m)]

/-- At constant scores, for v with pairwise uncorrelated L² entries of second moment s²:
    E[Σ_k dS_k²] = q s² / (q + 1)². -/
theorem softmax_backward_init {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (T : ℕ) (q : Fin T) (c s : ℝ) (v : Fin T → Ω → ℝ) (hL2 : ∀ k, MemLp (v k) 2)
    (horth : ∀ j k, j ≠ k → ∫ ω, v j ω * v k ω = 0) (hvar : ∀ k, ∫ ω, (v k ω) ^ 2 = s ^ 2) :
    ∫ ω, ∑ k, (causalSoftmaxBackRow q (fun _ => c) (fun j => v j ω) k) ^ 2
      = ((q : ℕ) : ℝ) * s ^ 2 / (((q : ℕ) : ℝ) + 1) ^ 2 := by
  have h := softmax_derivative_identity_holds
  unfold softmax_derivative_identity at h
  set K : ℝ := ((q : ℕ) : ℝ) + 1 with hKdef
  have hK : (0 : ℝ) < K := by positivity
  set w : Fin T → ℝ := fun k => if k ≤ q then (1 : ℝ) else 0 with hwdef
  have hw : ∑ k, w k = K := sum_ite_le_one q
  have hw2 : ∑ k, w k ^ 2 = K := by
    rw [← hw]
    refine Finset.sum_congr rfl fun k _ => ?_
    simp only [hwdef]
    split_ifs <;> norm_num
  have hpt : ∀ ω, ∑ k, (causalSoftmaxBackRow q (fun _ => c) (fun j => v j ω) k) ^ 2
      = ((∑ k, v k ω ^ 2 * w k) - (∑ k, v k ω * w k) ^ 2 / K) / K ^ 2 := by
    intro ω
    have e := (h.2.1 T q c (fun j => v j ω)).2.1
    have e1 : (∑ k, if k ≤ q then v k ω ^ 2 else 0) = ∑ k, v k ω ^ 2 * w k :=
      Finset.sum_congr rfl fun k _ => by simp only [hwdef]; split_ifs <;> ring
    have e2 : (∑ k, if k ≤ q then v k ω else 0) = ∑ k, v k ω * w k :=
      Finset.sum_congr rfl fun k _ => by simp only [hwdef]; split_ifs <;> ring
    rw [e, e1, e2]
  simp_rw [hpt]
  have hA : Integrable (fun ω => ∑ k, v k ω ^ 2 * w k) :=
    integrable_finsetSum _ fun k _ => (hL2 k).integrable_sq.mul_const _
  have hB : MemLp (fun ω => ∑ k, v k ω * w k) 2 := memLp_finsetSum _ fun k _ => (hL2 k).mul_const (w k)
  rw [integral_div, integral_sub hA (hB.integrable_sq.div_const K), integral_div,
    integral_finsetSum _ fun k _ => (hL2 k).integrable_sq.mul_const _,
    second_moment_weighted_uncorr s v w hL2 horth hvar]
  simp only [integral_mul_const, hvar]
  rw [← Finset.mul_sum, hw, hw2, hKdef]
  field_simp
  ring

/-- The diagonal of a self-contraction attains its mean in RMS: (factor d s²)² ≤ E[S_qq²]. -/
theorem contract_self_rms {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (T d : ℕ) (factor s : ℝ) (x : Fin T → Fin d → Ω → ℝ) (q : Fin T)
    (hL2 : ∀ c, MemLp (fun ω => x q c ω ^ 2) 2) (hvar : ∀ c, ∫ ω, x q c ω ^ 2 = s ^ 2) :
    (factor * ((d : ℝ) * s ^ 2)) ^ 2
      ≤ ∫ ω, (contract factor (fun q' c => x q' c ω) (fun q' c => x q' c ω) q q) ^ 2 := by
  have h : contract_self_diagonal_identity := contract_self_diagonal_identity_holds
  unfold contract_self_diagonal_identity at h
  have hmean := (@h Ω _ _ T d factor s x q (fun c => (hL2 c).integrable one_le_two) hvar).1
  have hL2' : ∀ c, MemLp (fun ω => x q c ω * x q c ω) 2 := fun c => by simpa [sq] using hL2 c
  have hS : MemLp (fun ω => contract factor (fun q' c => x q' c ω) (fun q' c => x q' c ω) q q) 2 := by
    simp only [contract_apply]
    exact (memLp_finsetSum _ fun c _ => hL2' c).mul_const factor
  have hj := Poincare.sq_integral_le hS
  rw [hmean] at hj
  exact hj

end TensorEngine.Positivity
