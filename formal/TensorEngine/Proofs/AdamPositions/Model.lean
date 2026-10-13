/- The positions model: n input coordinates, K positions, a sign (Adam first-step) update. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Basic.Real.Sign
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.NormNum
import TensorEngine.Proofs.AdamPositions.Pair

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace AdamPositions

set_option linter.unusedSectionVars false

section Sums

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- The exact second moment of a sum of independent L² terms with a common mean μ:
    E (Σ_j y_j)² = n (n − 1) μ² + Σ_j E y_j². -/
theorem sum_sq_indep {n : ℕ} (y : Fin n → Ω → ℝ) (μ : ℝ) (hy : ∀ j, MemLp (y j) 2) (hind : iIndepFun y)
    (hmean : ∀ j, ∫ ω, y j ω = μ) :
    ∫ ω, (∑ j, y j ω) ^ 2 = n * (n - 1) * μ ^ 2 + ∑ j, ∫ ω, y j ω ^ 2 := by
  have hint : ∀ j k, Integrable fun ω => y j ω * y k ω := fun j k => (hy j).integrable_mul (hy k)
  have hprod : ∀ j k, ∫ ω, y j ω * y k ω = if j = k then ∫ ω, y j ω ^ 2 else μ ^ 2 := by
    intro j k
    split_ifs with h
    · subst h; simp only [sq]
    · rw [show (fun ω => y j ω * y k ω) = y j * y k from rfl,
        (hind.indepFun h).integral_mul_eq_mul_integral (hy j).aestronglyMeasurable (hy k).aestronglyMeasurable]
      show (∫ ω, y j ω) * (∫ ω, y k ω) = μ ^ 2
      rw [hmean j, hmean k]; ring
  calc ∫ ω, (∑ j, y j ω) ^ 2 = ∫ ω, ∑ j, ∑ k, y j ω * y k ω := by
        congr 1; ext ω; rw [sq, Finset.sum_mul_sum]
    _ = ∑ j, ∑ k, ∫ ω, y j ω * y k ω := by
        rw [integral_finsetSum _ fun j _ => integrable_finsetSum _ fun k _ => hint j k]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [integral_finsetSum _ fun k _ => hint j k]
    _ = ∑ j, ∑ k, (μ ^ 2 + if j = k then (∫ ω, y j ω ^ 2) - μ ^ 2 else 0) := by
        refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => ?_
        rw [hprod]; split_ifs <;> ring
    _ = n * (n - 1) * μ ^ 2 + ∑ j, ∫ ω, y j ω ^ 2 := by
        simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
          Finset.sum_ite_eq, Finset.mem_univ, ite_true, nsmul_eq_mul, Finset.sum_sub_distrib]
        ring


/-- The mean square error of the average of n independent terms with common mean μ:
    E ((Σ_j y_j) / n − μ)² = (Σ_j E y_j² − n μ²) / n². -/
theorem avg_sq_indep {n : ℕ} (hn : 0 < n) (y : Fin n → Ω → ℝ) (μ : ℝ) (hy : ∀ j, MemLp (y j) 2)
    (hind : iIndepFun y) (hmean : ∀ j, ∫ ω, y j ω = μ) :
    ∫ ω, ((∑ j, y j ω) / n - μ) ^ 2 = ((∑ j, ∫ ω, y j ω ^ 2) - n * μ ^ 2) / (n : ℝ) ^ 2 := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hS2 : MemLp (fun ω => ∑ j, y j ω) 2 := memLp_finsetSum _ fun j _ => hy j
  have hSint : Integrable fun ω => ∑ j, y j ω := hS2.integrable one_le_two
  have hSsq : Integrable fun ω => (∑ j, y j ω) ^ 2 := hS2.integrable_sq
  have hES : ∫ ω, ∑ j, y j ω = n * μ := by
    rw [integral_finsetSum _ fun j _ => (hy j).integrable one_le_two]
    simp [hmean]
  have hES2 := sum_sq_indep y μ hy hind hmean
  have hexp : ∀ ω, ((∑ j, y j ω) / n - μ) ^ 2
      = (1 / (n : ℝ) ^ 2) * (∑ j, y j ω) ^ 2 + (-(2 * μ / n)) * (∑ j, y j ω) + μ ^ 2 := fun ω => by
    field_simp
    ring
  simp_rw [hexp]
  have i1 : Integrable fun ω => 1 / (n : ℝ) ^ 2 * (∑ j, y j ω) ^ 2 := hSsq.const_mul _
  have i2 : Integrable fun ω => -(2 * μ / n) * ∑ j, y j ω := hSint.const_mul _
  have i12 : Integrable fun ω => 1 / (n : ℝ) ^ 2 * (∑ j, y j ω) ^ 2 + -(2 * μ / n) * ∑ j, y j ω := i1.add i2
  rw [integral_add i12 (integrable_const _), integral_add i1 i2, integral_const_mul, integral_const_mul, hES, hES2]
  simp only [integral_const, probReal_univ, smul_eq_mul, one_mul]
  field_simp
  ring

end Sums

section Model

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
variable {n R K : ℕ}

lemma sum_lin_comb (A : Fin K → Fin R → ℝ) (g : Fin K → ℝ) (Z : Fin R → Ω → ℝ) (ω : Ω) :
    ∑ k, g k * lin (A k) Z ω = lin (gradVec A g) Z ω := by
  simp only [lin, gradVec, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun k _ => by ring

lemma dot_gradVec_row (A : Fin K → Fin R → ℝ) (g : Fin K → ℝ) (q : Fin K) :
    ∑ l, gradVec A g l * A q l = posGamma A g q := by
  simp only [gradVec, posGamma, gram, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun l _ => by ring

lemma dot_gradVec_self (A : Fin K → Fin R → ℝ) (g : Fin K → ℝ) :
    ∑ l, gradVec A g l * gradVec A g l = posVar A g := by
  calc ∑ l, gradVec A g l * gradVec A g l
      = ∑ l, ∑ k, g k * (gradVec A g l * A k l) := by
        refine Finset.sum_congr rfl fun l _ => ?_
        have h : gradVec A g l * gradVec A g l = gradVec A g l * ∑ k, g k * A k l := rfl
        rw [h, Finset.mul_sum]
        exact Finset.sum_congr rfl fun k _ => by ring
    _ = ∑ k, g k * ∑ l, gradVec A g l * A k l := by
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun k _ => by rw [Finset.mul_sum]
    _ = posVar A g := by
        simp only [dot_gradVec_row, posGamma, posVar, Finset.mul_sum]
        exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun k' _ => by ring


section OneCoordinate

variable {R : ℕ} {Z : Fin R → Ω → ℝ}

/-- ⟨a, Z⟩ ≠ 0 almost surely when |a| ≠ 0 (a Gaussian has no atom). -/
lemma StdNoise.lin_ne_zero_ae (hZ : StdNoise Z) (a : Fin R → ℝ) (hw : ∑ l, a l * a l ≠ 0) :
    ∀ᵐ ω, lin a Z ω ≠ 0 := by
  have hw0 : 0 ≤ ∑ l, a l * a l := Finset.sum_nonneg fun l _ => mul_self_nonneg _
  have hlaw := hZ.hasLaw_lin a hw0
  have hne : (⟨∑ l, a l * a l, hw0⟩ : NNReal) ≠ 0 := fun h => hw (congrArg (fun x : NNReal => (x : ℝ)) h)
  have h0 : volume {ω | lin a Z ω = 0} = 0 := by
    rw [hlaw.measure_eq (p := fun x => x = 0) (measurableSet_singleton 0)]
    have := nullSingletonClass_gaussianReal (μ := 0) hne
    exact measure_singleton 0
  exact ae_iff.2 (by simpa using h0)

/-- E ⟨b, Z⟩² = |b|². -/
lemma StdNoise.integral_sq_lin (hZ : StdNoise Z) (b : Fin R → ℝ) :
    ∫ ω, lin b Z ω ^ 2 = ∑ l, b l * b l := by
  have h := hZ.var_lin b
  rw [variance_eq_sub (hZ.memLp_lin b), hZ.integral_lin b] at h
  simpa using h

/-- The terms of the action: y = ⟨b, Z⟩ sign ⟨a, Z⟩ has mean sqrt(2/π) ⟨a, b⟩ / |a| and second moment |b|². -/
lemma StdNoise.sign_term (hZ : StdNoise Z) (a b : Fin R → ℝ) (hw : ∑ l, a l * a l ≠ 0) :
    MemLp (fun ω => lin b Z ω * Real.sign (lin a Z ω)) 2 ∧
    ∫ ω, lin b Z ω * Real.sign (lin a Z ω)
      = Real.sqrt (2 / Real.pi) * (∑ l, a l * b l) / Real.sqrt (∑ l, a l * a l) ∧
    ∫ ω, (lin b Z ω * Real.sign (lin a Z ω)) ^ 2 = ∑ l, b l * b l := by
  refine ⟨?_, stein_sign hZ a b hw, ?_⟩
  · refine (hZ.memLp_lin b).of_le ((hZ.memLp_lin b).aestronglyMeasurable.mul
      ((Updates.measurable_real_sign.comp_aemeasurable (hZ.memLp_lin a).aemeasurable).aestronglyMeasurable))
      (ae_of_all _ fun ω => ?_)
    simp only [Real.norm_eq_abs, abs_mul]
    exact mul_le_of_le_one_right (abs_nonneg _) (Updates.abs_real_sign_le_one _)
  · rw [← hZ.integral_sq_lin b]
    refine integral_congr_ae ((hZ.lin_ne_zero_ae a hw).mono fun ω h => ?_)
    show (lin b Z ω * Real.sign (lin a Z ω)) ^ 2 = lin b Z ω ^ 2
    rw [mul_pow, Updates.real_sign_sq_of_ne_zero h, mul_one]

end OneCoordinate


section Main

variable {n : ℕ}

/-- The terms across the n input coordinates are independent. -/
lemma indep_terms (A : Fin K → Fin R → ℝ) (g : Fin K → ℝ) (q : Fin K) (Z : Fin n → Fin R → Ω → ℝ)
    (hind : iIndepFun (fun j ω l => Z j l ω)) :
    iIndepFun (fun j ω => lin (A q) (Z j) ω * Real.sign (lin (gradVec A g) (Z j) ω)) := by
  have h := hind.comp (fun _ (v : Fin R → ℝ) => (∑ l, A q l * v l) * Real.sign (∑ l, gradVec A g l * v l))
    (fun _ => by
      refine Measurable.mul (by fun_prop) (Updates.measurable_real_sign.comp (by fun_prop)))
  exact h

/-- The sign update's action on the test position's input, summed over the n input coordinates of one weight row:
    E (Σ_j x_qj sign G_j)² = n (n − 1) (2/π) γ² / w + n S_qq, with G_j = Σ_k g_k x_kj the summed gradient entry,
    γ = Cov(x_q, G) = Σ_k g_k S_qk, w = Var G = Σ_kk' g_k g_k' S_kk'. -/
theorem sign_positions_second_moment (A : Fin K → Fin R → ℝ) (g : Fin K → ℝ) (q : Fin K)
    (Z : Fin n → Fin R → Ω → ℝ) (hZ : ∀ j, StdNoise (Z j)) (hind : iIndepFun (fun j ω l => Z j l ω))
    (hw : posVar A g ≠ 0) :
    ∫ ω, (∑ j, lin (A q) (Z j) ω * Real.sign (∑ k, g k * lin (A k) (Z j) ω)) ^ 2
      = n * (n - 1) * ((2 / Real.pi) * posGamma A g q ^ 2 / posVar A g) + n * gram A q q := by
  have hw' : ∑ l, gradVec A g l * gradVec A g l ≠ 0 := by rw [dot_gradVec_self]; exact hw
  have hw0 : 0 < posVar A g := by
    rw [← dot_gradVec_self]
    exact lt_of_le_of_ne (Finset.sum_nonneg fun l _ => mul_self_nonneg _) (Ne.symm hw')
  simp_rw [sum_lin_comb]
  have hfacts := fun j => (hZ j).sign_term (gradVec A g) (A q) hw'
  have hmain := sum_sq_indep (fun j ω => lin (A q) (Z j) ω * Real.sign (lin (gradVec A g) (Z j) ω))
    (Real.sqrt (2 / Real.pi) * (∑ l, gradVec A g l * A q l) / Real.sqrt (∑ l, gradVec A g l * gradVec A g l))
    (fun j => (hfacts j).1) (indep_terms A g q Z hind) (fun j => (hfacts j).2.1)
  rw [hmain]
  simp_rw [fun j => (hfacts j).2.2]
  rw [dot_gradVec_row, dot_gradVec_self]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hpi : 0 ≤ 2 / Real.pi := by positivity
  have : (Real.sqrt (2 / Real.pi) * posGamma A g q / Real.sqrt (posVar A g)) ^ 2
      = (2 / Real.pi) * posGamma A g q ^ 2 / posVar A g := by
    rw [div_pow, mul_pow, Real.sq_sqrt hpi, Real.sq_sqrt hw0.le]
  rw [this]
  rfl

end Main

end Model

end AdamPositions
end TensorEngine
