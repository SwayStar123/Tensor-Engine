/- class_perm_cancellation (P87 Theorem 2): permutation-fixed vectors are class-constant and orthogonal to every residual. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Analysis.Matrix.MeasurableSpace
import Mathlib.Probability.IdentDistrib
import Mathlib.Algebra.BigOperators.Pi

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace KappaEstimator

private lemma perm_fixed_constant {K : ℕ} (v : Fin K → ℝ)
    (hv : ∀ σ : Equiv.Perm (Fin K), v ∘ σ = v) : ∀ i j, v i = v j := by
  classical
  intro i j
  have h := congrFun (hv (Equiv.swap i j)) i
  simpa only [Function.comp_apply, Equiv.swap_apply_left] using h.symm

private lemma constant_dot_zero {K : ℕ} (v r : Fin K → ℝ)
    (hv : ∀ i j, v i = v j) (hr : ∑ i, r i = 0) : r ⬝ᵥ v = 0 := by
  cases K with
  | zero => simp only [dotProduct, Fintype.sum_empty]
  | succ n =>
    calc
      r ⬝ᵥ v = ∑ i : Fin (n + 1), r i * v 0 := by
        unfold dotProduct
        apply Finset.sum_congr rfl
        intro i _
        rw [hv i 0]
      _ = (∑ i, r i) * v 0 := (Finset.sum_mul _ _ _).symm
      _ = 0 := by rw [hr, zero_mul]

private lemma constant_softmax_uniform {K : ℕ} (f : Fin K → ℝ)
    (hf : ∀ i j, f i = f j) :
    (fun i => Real.exp (f i) / ∑ j, Real.exp (f j)) = fun _ => (K : ℝ)⁻¹ := by
  funext i
  have hden : (∑ j, Real.exp (f j)) = (K : ℝ) * Real.exp (f i) := by
    calc
      (∑ j, Real.exp (f j)) = ∑ _j : Fin K, Real.exp (f i) := by
        apply Finset.sum_congr rfl
        intro j _
        rw [hf j i]
      _ = (K : ℝ) * Real.exp (f i) := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [hden, div_eq_mul_inv, mul_inv_rev, ← mul_assoc,
    mul_inv_cancel₀ (Real.exp_ne_zero (f i)), one_mul]

private lemma uniform_residual_sum_zero {K : ℕ} (hK : 0 < K) :
    ∑ y : Fin K, (K : ℝ)⁻¹ • ((fun _ => (K : ℝ)⁻¹) - Pi.single y (1 : ℝ)) = 0 := by
  have hK0 : (K : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hK)
  rw [← Finset.smul_sum, Finset.sum_sub_distrib, Finset.univ_sum_single]
  funext i
  rw [Pi.smul_apply, Pi.sub_apply, Finset.sum_apply]
  change (K : ℝ)⁻¹ * ((∑ _y : Fin K, (K : ℝ)⁻¹) - 1) = 0
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    mul_inv_cancel₀ hK0, sub_self, mul_zero]

theorem class_perm_cancellation :
  (∀ {K : ℕ} (v : Fin K → ℝ), (∀ σ : Equiv.Perm (Fin K), v ∘ σ = v) → ∀ i j, v i = v j) ∧
  (∀ {K : ℕ} (v r : Fin K → ℝ), (∀ i j, v i = v j) → ∑ i, r i = 0 → r ⬝ᵥ v = 0) ∧
  (∀ {K : ℕ} (f : Fin K → ℝ), (∀ i j, f i = f j) →
    (fun i => Real.exp (f i) / ∑ j, Real.exp (f j)) = fun _ => (K : ℝ)⁻¹) ∧
  (∀ {K : ℕ}, 0 < K → ∑ y : Fin K, (K : ℝ)⁻¹ • ((fun _ => (K : ℝ)⁻¹) - Pi.single y (1 : ℝ)) = 0) ∧
  (∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {K : ℕ} (T : Ω → Fin K → ℝ), (∀ i, Integrable fun ω => T ω i) →
    (∀ σ : Equiv.Perm (Fin K), IdentDistrib (fun ω => T ω ∘ σ) T) →
    ∀ r : Fin K → ℝ, ∑ i, r i = 0 → r ⬝ᵥ (fun i => ∫ ω, T ω i) = 0) := by
  refine ⟨@perm_fixed_constant, @constant_dot_zero, @constant_softmax_uniform,
    @uniform_residual_sum_zero, ?_⟩
  intro Ω _ _ K T _hInt hT r hr
  apply constant_dot_zero (fun i => ∫ ω, T ω i) r ?_ hr
  apply perm_fixed_constant
  intro σ
  funext i
  exact ((hT σ).comp (measurable_pi_apply i)).integral_eq

end KappaEstimator
end TensorEngine
