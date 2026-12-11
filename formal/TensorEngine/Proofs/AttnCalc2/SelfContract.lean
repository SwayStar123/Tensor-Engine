/- The diagonal of a self-contraction S_qq = factor Σ_c x_qc² (executed `Ops.contract factor x x q q`):

   * second moment: if E[x_c²] = s², E[x_c⁴] = κ s⁴ and E[x_c² x_c'²] = s⁴ for c ≠ c' (e.g. independent coordinates
     with kurtosis κ; Gaussian κ = 3), E[S_qq²] = factor² (d² s⁴ + d (κ - 1) s⁴): Var S_qq / (E S_qq)² = (κ - 1)/d;
   * deterministic Cauchy–Schwarz: for factor ≥ 0, S_kk ≥ 0 and |S_qk| ≤ √(S_qq S_kk), so every entry of the score
     matrix is at most the geometric mean of the two diagonal entries it couples. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.OpsReal
import TensorEngine.Proofs.SumsBasic
import TensorEngine.Proofs.Gram

open Finset MeasureTheory ProbabilityTheory

namespace TensorEngine.AttnCalc2

open Ops

theorem self_contract_second_moment {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (T d : ℕ) (factor s κ : ℝ) (x : Fin T → Fin d → Ω → ℝ) (q : Fin T)
    (hint : ∀ c c', Integrable (fun ω => x q c ω ^ 2 * x q c' ω ^ 2))
    (h4 : ∀ c, ∫ ω, x q c ω ^ 4 = κ * s ^ 4)
    (hcross : ∀ c c', c ≠ c' → ∫ ω, x q c ω ^ 2 * x q c' ω ^ 2 = s ^ 4) :
    ∫ ω, (Ops.contract factor (fun q' c => x q' c ω) (fun q' c => x q' c ω) q q) ^ 2
      = factor ^ 2 * ((d : ℝ) ^ 2 * s ^ 4 + d * (κ - 1) * s ^ 4) := by
  have hS : ∀ ω, (Ops.contract factor (fun q' c => x q' c ω) (fun q' c => x q' c ω) q q) ^ 2
      = factor ^ 2 * (∑ c, x q c ω ^ 2) ^ 2 := by
    intro ω
    simp only [contract_apply]
    rw [mul_pow, mul_comm]
    congr 2
    exact Finset.sum_congr rfl fun c _ => by ring
  simp only [hS]
  rw [integral_const_mul, Gram.expand_sum (fun c ω => x q c ω ^ 2) hint]
  congr 1
  have hinner : ∀ c, ∑ c', ∫ ω, x q c ω ^ 2 * x q c' ω ^ 2
      = (d : ℝ) * s ^ 4 + (κ - 1) * s ^ 4 := by
    intro c
    have hpt : ∀ c', ∫ ω, x q c ω ^ 2 * x q c' ω ^ 2 = s ^ 4 + (if c' = c then (κ - 1) * s ^ 4 else 0) := by
      intro c'
      split_ifs with h
      · subst h
        have : (fun ω => x q c' ω ^ 2 * x q c' ω ^ 2) = fun ω => x q c' ω ^ 4 := by
          funext ω; ring
        rw [this, h4]; ring
      · rw [hcross c c' (Ne.symm h)]; ring
    simp only [hpt, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  simp only [hinner, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

theorem self_contract_cauchy_schwarz {T d : ℕ} (factor : ℝ) (hf : 0 ≤ factor) (x : Fin T → Fin d → ℝ)
    (q k : Fin T) :
    0 ≤ Ops.contract factor x x k k ∧
      |Ops.contract factor x x q k| ≤ Real.sqrt (Ops.contract factor x x q q * Ops.contract factor x x k k) := by
  simp only [contract_apply]
  have hk : 0 ≤ ∑ c, x k c * x k c := Finset.sum_nonneg fun c _ => mul_self_nonneg _
  have hq : 0 ≤ ∑ c, x q c * x q c := Finset.sum_nonneg fun c _ => mul_self_nonneg _
  refine ⟨mul_nonneg hk hf, ?_⟩
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (x q) (x k)
  have hsq : (∑ c, x q c * x k c) ^ 2 ≤ (∑ c, x q c * x q c) * ∑ c, x k c * x k c := by
    simpa [sq] using hcs
  have habs := Real.abs_le_sqrt hsq
  rw [abs_mul, abs_of_nonneg hf]
  have e : (∑ c, x q c * x q c) * factor * ((∑ c, x k c * x k c) * factor)
      = factor ^ 2 * ((∑ c, x q c * x q c) * ∑ c, x k c * x k c) := by ring
  rw [e, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hf, mul_comm factor]
  exact mul_le_mul_of_nonneg_right habs hf

end TensorEngine.AttnCalc2
