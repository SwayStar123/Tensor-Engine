/- ustat_unbiased (P115 (25)-(26)): the distinct-particle U-statistic's streaming form and unbiasedness. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Analysis.Matrix.MeasurableSpace
import Mathlib.Probability.IdentDistrib
import Mathlib.Probability.Independence.Integration
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace KappaEstimator

private lemma ustat_offDiagonal_sum {V : ℕ} (g : Fin V → Fin V → ℝ) :
    ∑ p, ∑ q, (if p = q then 0 else g p q)
      = (∑ p, ∑ q, g p q) - ∑ p, g p p := by
  classical
  calc
    _ = ∑ p, ∑ q, (g p q - if p = q then g p q else 0) := by
      apply Finset.sum_congr rfl
      intro p hp
      apply Finset.sum_congr rfl
      intro q hq
      by_cases hpq : p = q
      · simp only [if_pos hpq, sub_self]
      · simp only [if_neg hpq, sub_zero]
    _ = _ := by
      simp only [Finset.sum_sub_distrib, Finset.sum_ite_eq, Finset.mem_univ, ite_true]

private lemma ustat_offDiagonal_constant (V : ℕ) (c : ℝ) :
    ∑ p : Fin V, ∑ q : Fin V, (if p = q then 0 else c)
      = ((V : ℝ) * (V - 1)) * c := by
  rw [ustat_offDiagonal_sum]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

private lemma ustat_integrable_dot {Ω : Type*} [MeasureSpace Ω] {V D : ℕ}
    (F : Fin V → Ω → Fin D → ℝ) (hL2 : ∀ p i, MemLp (fun ω => F p ω i) 2)
    (p q : Fin V) : Integrable (fun ω => F p ω ⬝ᵥ F q ω) := by
  change Integrable (fun ω => ∑ i, F p ω i * F q ω i)
  exact integrable_finsetSum _ fun i _ => (hL2 p i).integrable_mul (hL2 q i)

private lemma ustat_integral_dot {Ω : Type*} [MeasureSpace Ω] {V D : ℕ}
    (F : Fin V → Ω → Fin D → ℝ) (hL2 : ∀ p i, MemLp (fun ω => F p ω i) 2)
    (hind : iIndepFun F) (hid : ∀ p q, IdentDistrib (F p) (F q))
    (p0 p q : Fin V) (hpq : p ≠ q) :
    (∫ ω, F p ω ⬝ᵥ F q ω) = ∑ i, (∫ ω, F p0 ω i) ^ 2 := by
  have hmean (r : Fin V) (i : Fin D) :
      (∫ ω, F r ω i) = ∫ ω, F p0 ω i :=
    ((hid r p0).comp (measurable_pi_apply i)).integral_eq
  change (∫ ω, ∑ i, F p ω i * F q ω i) = _
  rw [integral_finsetSum Finset.univ (f := fun i ω => F p ω i * F q ω i)
    (fun i _ => (hL2 p i).integrable_mul (hL2 q i))]
  apply Finset.sum_congr rfl
  intro i hi
  have hcoord : IndepFun (fun ω => F p ω i) (fun ω => F q ω i) :=
    (hind.indepFun hpq).comp (measurable_pi_apply i) (measurable_pi_apply i)
  rw [hcoord.integral_fun_mul_eq_mul_integral
    (hL2 p i).aestronglyMeasurable (hL2 q i).aestronglyMeasurable,
    hmean p i, hmean q i, pow_two]

theorem ustat_unbiased :
  (∀ {V D : ℕ} (x : Fin V → Fin D → ℝ) (C : Matrix (Fin D) (Fin D) ℝ),
    ∑ p, ∑ q, (if p = q then 0 else x p ⬝ᵥ Matrix.mulVec C (x q))
      = (∑ p, x p) ⬝ᵥ Matrix.mulVec C (∑ p, x p) - ∑ p, x p ⬝ᵥ Matrix.mulVec C (x p)) ∧
  (∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {V D : ℕ} (F : Fin V → Ω → Fin D → ℝ), 2 ≤ V →
    (∀ p i, MemLp (fun ω => F p ω i) 2) → iIndepFun F → (∀ p q, IdentDistrib (F p) (F q)) → ∀ p0 : Fin V,
    ∫ ω, ((V : ℝ) * (V - 1))⁻¹ * ∑ p, ∑ q, (if p = q then 0 else F p ω ⬝ᵥ F q ω)
      = ∑ i, (∫ ω, F p0 ω i) ^ 2) := by
  constructor
  · intro V D x C
    rw [ustat_offDiagonal_sum]
    simp only [Matrix.mulVec_sum, sum_dotProduct, dotProduct_sum]
    rw [Finset.sum_comm]
  · intro Ω _ _ V D F hV hL2 hind hid p0
    have hVreal : (2 : ℝ) ≤ (V : ℝ) := Nat.ofNat_le_cast.mpr hV
    have hden : (V : ℝ) * (V - 1) ≠ 0 :=
      mul_ne_zero (by linarith) (by linarith)
    have hint (p q : Fin V) :
        Integrable (fun ω => if p = q then (0 : ℝ) else F p ω ⬝ᵥ F q ω) := by
      by_cases hpq : p = q
      · simp only [if_pos hpq]
        exact integrable_const (0 : ℝ)
      · simpa only [if_neg hpq] using ustat_integrable_dot F hL2 p q
    have hpair (p q : Fin V) :
        (∫ ω, if p = q then (0 : ℝ) else F p ω ⬝ᵥ F q ω)
          = if p = q then 0 else ∑ i, (∫ ω, F p0 ω i) ^ 2 := by
      by_cases hpq : p = q
      · simp only [if_pos hpq, integral_zero]
      · simpa only [if_neg hpq] using ustat_integral_dot F hL2 hind hid p0 p q hpq
    calc
      _ = ((V : ℝ) * (V - 1))⁻¹ * ∑ p, ∑ q,
          (∫ ω, if p = q then (0 : ℝ) else F p ω ⬝ᵥ F q ω) := by
        rw [integral_const_mul,
          integral_finsetSum _ fun p _ => integrable_finsetSum _ fun q _ => hint p q]
        congr 1
        exact Finset.sum_congr rfl fun p _ => integral_finsetSum _ fun q _ => hint p q
      _ = ((V : ℝ) * (V - 1))⁻¹ * ∑ p : Fin V, ∑ q : Fin V,
          (if p = q then 0 else ∑ i, (∫ ω, F p0 ω i) ^ 2) := by
        simp only [hpair]
      _ = ∑ i, (∫ ω, F p0 ω i) ^ 2 := by
        rw [ustat_offDiagonal_constant, ← mul_assoc, inv_mul_cancel₀ hden, one_mul]

end KappaEstimator
end TensorEngine
