/- The attention's values as a linear map of the tokens (round 4): V_k = `Ops.linear` kv W z_k with the init weights W
   (rows of L² entries, orthogonal, second moment sd²: the hypotheses of claims.LINEAR_INIT_FORWARD) and FIXED token
   vectors z_k (the pre-norm tokens, entries of the normalised stream). Then every forward hypothesis of
   `AttendReal` about the values is DERIVED:

   * L² entries; the values independent of the weights P whenever W is (`IndepFun P W`: at init (W_q, W_k) are
     independent of W_v given the tokens);
   * E V_kj V_k'j = kv² sd² ⟨z_k, z_k'⟩ (the values' covariance IS the tokens' Gram matrix);
   * E V_kj² = kv² sd² |z_k|² = σ² when the tokens have a common norm (the RMS norm: |z_k|² = n γ²).

   So the value-independence assumption (the values' common part is a T^-eff fraction of their second moment) is
   exactly a statement about the tokens: the P-weighted off-diagonal Gram mass E Σ_{k≠k'} P_k P_k' ⟨z_k, z_k'⟩ is at most
   (relative) T^-eff |z|²; for tokens whose mean has squared norm |z|²/T (independent random tokens) and uniform
   weights it holds with eff = keys; tokens sharing a common component of relative size Θ(1) violate it. -/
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

/-- The covariance of two values of the same feature: E V_kj V_k'j = kv² sd² ⟨z_k, z_k'⟩. -/
theorem linear_cov {n : ℕ} (W : Fin n → Ω → ℝ) (a b : Fin n → ℝ) (kv sd2 : ℝ) (hW2 : ∀ c, MemLp (W c) 2)
    (horth : ∀ c c', c ≠ c' → ∫ ω, W c ω * W c' ω = 0) (hsd : ∀ c, ∫ ω, (W c ω) ^ 2 = sd2) :
    ∫ ω, ((∑ c, W c ω * a c) * kv) * ((∑ c, W c ω * b c) * kv) = kv ^ 2 * (sd2 * ∑ c, a c * b c) := by
  have hint : ∀ c c', Integrable (fun ω => W c ω * W c' ω) := fun c c' => (hW2 c).integrable_mul (hW2 c')
  have e : ∀ ω, ((∑ c, W c ω * a c) * kv) * ((∑ c, W c ω * b c) * kv)
      = kv ^ 2 * ∑ c, ∑ c', (a c * b c') * (W c ω * W c' ω) := fun ω => by
    rw [show ((∑ c, W c ω * a c) * kv) * ((∑ c, W c ω * b c) * kv)
        = kv ^ 2 * ((∑ c, W c ω * a c) * (∑ c, W c ω * b c)) by ring, Finset.sum_mul_sum]
    congr 1
    refine Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun c' _ => by ring
  simp_rw [e]
  rw [integral_const_mul, integral_finset_sum _ fun c _ => integrable_finset_sum _ fun c' _ => (hint c c').const_mul _]
  simp_rw [integral_finset_sum _ fun c' _ => (hint _ c').const_mul _, integral_const_mul]
  congr 1
  have : ∀ c c', ∫ ω, W c ω * W c' ω = if c = c' then sd2 else 0 := fun c c' => by
    by_cases h : c = c'
    · subst h; simpa [sq] using hsd c
    · simp [h, horth c c' h]
  simp_rw [this]
  simp only [mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, if_true]
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun c _ => by ring

/-- **The attention's value hypotheses from a linear value map.** With V_kj = `Ops.linear` kv W z_k (z_k fixed tokens
    with a common norm², zz), W's rows of L² orthogonal entries of second moment sd² and the weights P independent of
    W: every forward hypothesis about the values holds, with σ² = kv² sd² zz and the cross second moments the tokens'
    Gram matrix, E V_kj V_k'j = kv² sd² ⟨z_k, z_k'⟩. -/
theorem linearValues_forward {n d T : ℕ} (kv sd2 zz : ℝ) (z : Fin T → Fin n → ℝ) (W : Fin d → Fin n → Ω → ℝ)
    (P : Fin T → Ω → ℝ) (hW2 : ∀ j c, MemLp (W j c) 2)
    (horth : ∀ j c c', c ≠ c' → ∫ ω, W j c ω * W j c' ω = 0) (hsd : ∀ j c, ∫ ω, (W j c ω) ^ 2 = sd2)
    (hz : ∀ k, ∑ c, z k c ^ 2 = zz) (hind : IndepFun (fun ω k => P k ω) (fun ω j c => W j c ω)) :
    (∀ k j, MemLp (fun ω => Ops.linear kv (fun j c => W j c ω) (z k) j) 2) ∧
    (∀ j, IndepFun (fun ω k => P k ω) (fun ω k => Ops.linear kv (fun j c => W j c ω) (z k) j)) ∧
    (∀ k j, ∫ ω, (Ops.linear kv (fun j c => W j c ω) (z k) j) ^ 2 = kv ^ 2 * (sd2 * zz)) ∧
    (∀ k k' j, ∫ ω, Ops.linear kv (fun j c => W j c ω) (z k) j * Ops.linear kv (fun j c => W j c ω) (z k') j
      = kv ^ 2 * (sd2 * ∑ c, z k c * z k' c)) := by
  have hv : ∀ k j ω, Ops.linear kv (fun j c => W j c ω) (z k) j = (∑ c, W j c ω * z k c) * kv := fun k j ω => by
    simp [Ops.linear_apply]
  refine ⟨fun k j => ?_, fun j => ?_, fun k j => ?_, fun k k' j => ?_⟩
  · simp_rw [hv]
    exact (memLp_finsetSum _ fun c _ => (hW2 j c).mul_const _).mul_const _
  · simp_rw [hv]
    exact hind.comp (φ := id) (ψ := fun w : Fin d → Fin n → ℝ => fun k => (∑ c, w j c * z k c) * kv)
      measurable_id (by fun_prop)
  · simp_rw [hv]
    have h := linear_cov (fun c => W j c) (z k) (z k) kv sd2 (hW2 j) (horth j) (hsd j)
    have e : (fun ω => ((∑ c, W j c ω * z k c) * kv) ^ 2)
        = fun ω => ((∑ c, W j c ω * z k c) * kv) * ((∑ c, W j c ω * z k c) * kv) := funext fun ω => sq _
    rw [e, h, ← hz k]
    simp [sq]
  · simp_rw [hv]
    exact linear_cov (fun c => W j c) (z k) (z k') kv sd2 (hW2 j) (horth j) (hsd j)

end TensorEngine.Rules.Bundles
