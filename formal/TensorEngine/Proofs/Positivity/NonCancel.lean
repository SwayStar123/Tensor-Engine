/- Generic non-cancellation lemmas for the Positivity area (`Proofs/Positivity.lean`): the lower-bound dual of the
   max reading of sums. Sums of nonnegatively correlated terms are at least each term; a strictly dominant term
   survives any other (reverse triangle inequality). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import TensorEngine.OpsReal
import TensorEngine.Proofs.Poincare.EfronStein
import TensorEngine.Proofs.SumsBasic

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Positivity

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

set_option linter.unusedSectionVars false

/-- √(ab) ≤ (a + b) / 2 for a, b ≥ 0. -/
lemma sqrt_mul_le_half_add {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) : Real.sqrt (a * b) ≤ (a + b) / 2 := by
  have h : a * b ≤ ((a + b) / 2) ^ 2 := by nlinarith [sq_nonneg (a - b)]
  calc Real.sqrt (a * b) ≤ Real.sqrt (((a + b) / 2) ^ 2) := Real.sqrt_le_sqrt h
    _ = (a + b) / 2 := Real.sqrt_sq (by linarith)

/-- Correlation bounded below by -ρ (0 ≤ ρ): (1 - ρ)(E X² + E Y²) ≤ E[(X + Y)²]. -/
lemma correlated_lower (X Y : Ω → ℝ) (ρ : ℝ) (hX : MemLp X 2) (hY : MemLp Y 2) (hρ : 0 ≤ ρ)
    (hcorr : -(ρ * Real.sqrt ((∫ ω, (X ω) ^ 2) * ∫ ω, (Y ω) ^ 2)) ≤ ∫ ω, X ω * Y ω) :
    (1 - ρ) * ((∫ ω, (X ω) ^ 2) + ∫ ω, (Y ω) ^ 2) ≤ ∫ ω, (X ω + Y ω) ^ 2 := by
  rw [Poincare.integral_add_sq hX hY]
  have ha : 0 ≤ ∫ ω, (X ω) ^ 2 := integral_nonneg fun ω => sq_nonneg _
  have hb : 0 ≤ ∫ ω, (Y ω) ^ 2 := integral_nonneg fun ω => sq_nonneg _
  have hs := sqrt_mul_le_half_add ha hb
  nlinarith [mul_le_mul_of_nonneg_left hs hρ]

/-- A sum of terms with pairwise nonnegative correlations: Σ_j E X_j² ≤ E[(Σ_j X_j)²]. -/
lemma sum_lower {K : ℕ} (X : Fin K → Ω → ℝ) (hX : ∀ j, MemLp (X j) 2)
    (hcorr : ∀ i j, i ≠ j → 0 ≤ ∫ ω, X i ω * X j ω) :
    ∑ j, ∫ ω, (X j ω) ^ 2 ≤ ∫ ω, (∑ j, X j ω) ^ 2 := by
  rw [integral_sq_sum X fun i j => (hX i).integrable_mul (hX j)]
  refine Finset.sum_le_sum fun i _ => ?_
  have hdiag : ∫ ω, (X i ω) ^ 2 = ∫ ω, X i ω * X i ω := by
    congr 1; funext ω; ring
  rw [hdiag]
  refine Finset.single_le_sum (f := fun j => ∫ ω, X i ω * X j ω) (fun j _ => ?_) (Finset.mem_univ i)
  by_cases h : i = j
  · subst h
    exact integral_nonneg fun ω => mul_self_nonneg _
  · exact hcorr i j h

/-- Pointwise: (x + y)² ≥ x² / 2 - y². -/
lemma add_sq_ge (x y : ℝ) : x ^ 2 / 2 - y ^ 2 ≤ (x + y) ^ 2 := by
  nlinarith [sq_nonneg (x + 2 * y)]

/-- Strict dominance in L²: 4 E Y² ≤ E X² gives E X² / 4 ≤ E[(X + Y)²]. -/
lemma dominance_lower (X Y : Ω → ℝ) (hX : MemLp X 2) (hY : MemLp Y 2)
    (hdom : 4 * ∫ ω, (Y ω) ^ 2 ≤ ∫ ω, (X ω) ^ 2) :
    (∫ ω, (X ω) ^ 2) / 4 ≤ ∫ ω, (X ω + Y ω) ^ 2 := by
  have h1 := hX.integrable_sq
  have h2 := hY.integrable_sq
  have hsum : Integrable (fun ω => (X ω + Y ω) ^ 2) := (hX.add hY).integrable_sq
  have hmono : ∫ ω, ((X ω) ^ 2 / 2 - (Y ω) ^ 2) ≤ ∫ ω, (X ω + Y ω) ^ 2 :=
    integral_mono ((h1.div_const 2).sub h2) hsum fun ω => add_sq_ge (X ω) (Y ω)
  rw [integral_sub (h1.div_const 2) h2, integral_div] at hmono
  linarith

/-- Strict dominance for vectors (deterministic): 4 ms(y) ≤ ms(x) gives ms(x) / 4 ≤ ms(x + y). -/
lemma dominance_lower_vec {n : ℕ} (x y : Fin n → ℝ) (hdom : 4 * Ops.meanSquare n y ≤ Ops.meanSquare n x) :
    Ops.meanSquare n x / 4 ≤ Ops.meanSquare n (fun i => x i + y i) := by
  rw [Ops.meanSquare_eq, Ops.meanSquare_eq] at hdom ⊢
  have hS : (∑ i, x i ^ 2) / 2 - ∑ i, y i ^ 2 ≤ ∑ i, (x i + y i) ^ 2 := by
    rw [Finset.sum_div, ← Finset.sum_sub_distrib]
    exact Finset.sum_le_sum fun i _ => add_sq_ge (x i) (y i)
  have h := div_le_div_of_nonneg_right hS (Nat.cast_nonneg n)
  have e : ((∑ i, x i ^ 2) / 2 - ∑ i, y i ^ 2) / n = (∑ i, x i ^ 2) / n / 2 - (∑ i, y i ^ 2) / n := by ring
  linarith

end TensorEngine.Positivity
