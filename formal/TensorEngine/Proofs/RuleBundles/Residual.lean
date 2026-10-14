/- The residual stack over L blocks, second-moment lemmas (round 4): the sum of random vectors u_m,
   E ms(Σ_m u_m) = Σ_m Σ_m' E[⟨u_m, u_m'⟩ / n] exactly (claims.EQUICORRELATED_SUM / claims.RESIDUAL_FORWARD at the
   level of a vector's mean square), and the three readings of a depth sum the engine's `sum_gains` chooses between:

   * coherent (any correlation; the worst case, survives training): ms(Σ_l y_l) ≤ L Σ_l ms(y_l), so
     E ms(Σ_l y_l) ≤ L² · (average of the blocks' E ms y_l) (`ms_sum_le`, `depthSum_coherent`),
   * orthogonal blocks (E⟨y_l, y_l'⟩ = 0, l ≠ l'): E ms(Σ_l y_l) = Σ_l E ms y_l = L · average (`depthSum_orth`),
   * equicorrelated: cross terms at most c: ≤ Σ_l E ms y_l + L(L-1) c (`depthSum_corr`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleCheck.LinkBundles
import TensorEngine.Proofs.RuleCheck.LinkContract

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Bundles

open Exp Claims

/-- Pointwise (any vectors): ms(Σ_l y_l) ≤ L Σ_l ms(y_l) (Cauchy–Schwarz over the blocks). -/
theorem ms_sum_le {n L : ℕ} (y : Fin L → Fin n → ℝ) :
    Ops.meanSquare n (fun i => ∑ l, y l i) ≤ (L : ℝ) * ∑ l, Ops.meanSquare n (y l) := by
  simp only [Ops.meanSquare_eq]
  have h : ∑ i, (∑ l, y l i) ^ 2 ≤ L * ∑ l, ∑ i, y l i ^ 2 := by
    calc ∑ i, (∑ l, y l i) ^ 2 ≤ ∑ i, (L : ℝ) * ∑ l, y l i ^ 2 :=
          Finset.sum_le_sum fun i _ => sq_sum_le_card_mul L (fun l => y l i)
      _ = L * ∑ l, ∑ i, y l i ^ 2 := by rw [← Finset.mul_sum, Finset.sum_comm]
  rw [← Finset.sum_div, ← mul_div_assoc]
  exact div_le_div_of_nonneg_right h (Nat.cast_nonneg _)

section Sums

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- The normalised cross product of two random vectors. -/
noncomputable def cross {n : ℕ} (u w : Fin n → ℝ) : ℝ := (∑ i, u i * w i) / n

/-- **Exact expansion**: E ms(Σ_m u_m) = Σ_m Σ_m' E cross(u_m, u_m') for vectors with L² entries. -/
theorem ms_sum_integral {n M : ℕ} (u : Fin M → Fin n → Ω → ℝ) (hu : ∀ m i, MemLp (u m i) 2) :
    ∫ ω, Ops.meanSquare n (fun i => ∑ m, u m i ω) = ∑ m, ∑ m', ∫ ω, cross (fun i => u m i ω) (fun i => u m' i ω) := by
  have hint : ∀ m m' i, Integrable (fun ω => u m i ω * u m' i ω) := fun m m' i => (hu m i).integrable_mul (hu m' i)
  have hcross : ∀ m m', Integrable (fun ω => cross (fun i => u m i ω) (fun i => u m' i ω)) := fun m m' =>
    (integrable_finset_sum _ fun i _ => hint m m' i).div_const _
  have e : ∀ ω, Ops.meanSquare n (fun i => ∑ m, u m i ω)
      = ∑ m, ∑ m', cross (fun i => u m i ω) (fun i => u m' i ω) := fun ω => by
    simp only [Ops.meanSquare_eq, cross, ← Finset.sum_div]
    congr 1
    calc ∑ j, (∑ m, u m j ω) ^ 2 = ∑ j, ∑ m, ∑ m', u m j ω * u m' j ω := by
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [sq, Finset.sum_mul_sum]
      _ = ∑ m, ∑ m', ∑ j, u m j ω * u m' j ω := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun m _ => ?_
          rw [Finset.sum_comm]
  simp_rw [e]
  rw [integral_finset_sum _ fun m _ => integrable_finset_sum _ fun m' _ => hcross m m']
  exact Finset.sum_congr rfl fun m _ => integral_finset_sum _ fun m' _ => hcross m m'

theorem cross_diag {n : ℕ} (u : Fin n → ℝ) : cross u u = Ops.meanSquare n u := by
  simp [cross, Ops.meanSquare_eq, sq]

/-- Orthogonal blocks: E ms(Σ_m u_m) = Σ_m E ms(u_m). -/
theorem ms_sum_orth {n M : ℕ} (u : Fin M → Fin n → Ω → ℝ) (hu : ∀ m i, MemLp (u m i) 2)
    (horth : ∀ m m', m ≠ m' → ∫ ω, cross (fun i => u m i ω) (fun i => u m' i ω) = 0) :
    ∫ ω, Ops.meanSquare n (fun i => ∑ m, u m i ω) = ∑ m, ∫ ω, Ops.meanSquare n (fun i => u m i ω) := by
  rw [ms_sum_integral u hu]
  refine Finset.sum_congr rfl fun m _ => ?_
  rw [Finset.sum_eq_single m]
  · simp_rw [cross_diag]
  · intro m' _ h; exact horth m m' (Ne.symm h)
  · simp

/-- Cross terms at most c: E ms(Σ_m u_m) ≤ Σ_m E ms(u_m) + M (M - 1) c (c ≥ 0 or not: each of the M(M-1) off-diagonal
    terms is at most c). -/
theorem ms_sum_corr {n M : ℕ} (u : Fin M → Fin n → Ω → ℝ) (hu : ∀ m i, MemLp (u m i) 2) (c : ℝ)
    (hc : ∀ m m', m ≠ m' → ∫ ω, cross (fun i => u m i ω) (fun i => u m' i ω) ≤ c) :
    ∫ ω, Ops.meanSquare n (fun i => ∑ m, u m i ω)
      ≤ (∑ m, ∫ ω, Ops.meanSquare n (fun i => u m i ω)) + (M : ℝ) * ((M : ℝ) - 1) * c := by
  rw [ms_sum_integral u hu]
  have hrow : ∀ m, ∑ m', ∫ ω, cross (fun i => u m i ω) (fun i => u m' i ω)
      ≤ (∫ ω, Ops.meanSquare n (fun i => u m i ω)) + ((M : ℝ) - 1) * c := by
    intro m
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ m)]
    have hd : ∫ ω, cross (fun i => u m i ω) (fun i => u m i ω) = ∫ ω, Ops.meanSquare n (fun i => u m i ω) := by
      simp_rw [cross_diag]
    rw [hd]
    have hrest : ∑ m' ∈ Finset.univ.erase m, ∫ ω, cross (fun i => u m i ω) (fun i => u m' i ω) ≤ ((M : ℝ) - 1) * c := by
     calc ∑ m' ∈ Finset.univ.erase m, ∫ ω, cross (fun i => u m i ω) (fun i => u m' i ω)
        ≤ ∑ m' ∈ Finset.univ.erase m, c := Finset.sum_le_sum fun m' hm' => hc m m' (Ne.symm (Finset.ne_of_mem_erase hm'))
       _ = ((M : ℝ) - 1) * c := by
          rw [Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ m), Finset.card_univ, Fintype.card_fin,
            nsmul_eq_mul]
          have : 1 ≤ M := Fin.pos m
          rw [Nat.cast_sub this]; simp
    linarith
  calc ∑ m, ∑ m', ∫ ω, cross (fun i => u m i ω) (fun i => u m' i ω)
      ≤ ∑ m, ((∫ ω, Ops.meanSquare n (fun i => u m i ω)) + ((M : ℝ) - 1) * c) := Finset.sum_le_sum fun m _ => hrow m
    _ = _ := by
        rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring

/-- Coherent depth sum, any blocks (no hypothesis on their correlation): E ms(Σ_l y_l) ≤ L Σ_l E ms(y_l) =
    L² · (the blocks' average E ms). Needs only that each block's mean square is integrable. -/
theorem depthSum_coherent {n L : ℕ} (y : Fin L → Fin n → Ω → ℝ)
    (hy : ∀ l, Integrable (fun ω => Ops.meanSquare n (fun i => y l i ω))) :
    ∫ ω, Ops.meanSquare n (fun i => ∑ l, y l i ω) ≤ (L : ℝ) * ∑ l, ∫ ω, Ops.meanSquare n (fun i => y l i ω) := by
  rw [← integral_finset_sum _ fun l _ => hy l, ← integral_const_mul]
  exact integral_mono_of_nonneg (ae_of_all _ fun ω => Ops.meanSquare_nonneg _ _)
    ((integrable_finset_sum _ fun l _ => hy l).const_mul _) (ae_of_all _ fun ω => ms_sum_le (fun l i => y l i ω))

end Sums

end TensorEngine.Rules.Bundles
