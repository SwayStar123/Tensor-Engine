/- Expected first-order gains for Gaussian backward signals (`step_gain_gaussian`), the norm mean (`step_norm_mean`) and the
   function-space sign step (`step_function_space_sign`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.Convex.SpecificFunctions.Pow
import Mathlib.Analysis.Convex.Integral
import Mathlib.Basic.Real.Sign
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.StepConstants
import TensorEngine.Proofs.AdamPositions.General
import TensorEngine.Proofs.AdamPositions.Structure
import TensorEngine.Proofs.Updates

open MeasureTheory ProbabilityTheory

namespace TensorEngine
open AdamPositions
namespace StepConstants

section Gain

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

set_option linter.unusedSectionVars false in
lemma entry_eq {K : ℕ} (k σ : ℝ) (Z : Fin K → Ω → ℝ) (a : Fin K → ℝ) (ω : Ω) :
    k * ∑ u, (σ * Z u ω) * a u = (k * σ) * lin a Z ω := by
  simp only [lin, Finset.mul_sum]
  exact Finset.sum_congr rfl fun u _ => by ring

lemma entry_abs {K : ℕ} {Z : Fin K → Ω → ℝ} (hZ : StdNoise Z) (k σ : ℝ) (a : Fin K → ℝ) :
    ∫ ω, |k * ∑ u, (σ * Z u ω) * a u|
      = |k| * |σ| * Real.sqrt (2 / Real.pi) * Real.sqrt (∑ u, a u ^ 2) := by
  simp_rw [entry_eq, abs_mul]
  rw [integral_const_mul]
  by_cases hw : ∑ u, a u * a u = 0
  · have ha : ∀ u, a u = 0 := fun u => by
      have h := (Finset.sum_eq_zero_iff_of_nonneg (fun u _ => mul_self_nonneg (a u))).1 hw u (Finset.mem_univ u)
      exact mul_self_eq_zero.1 h
    simp [lin, ha]
  · rw [hZ.integral_abs_lin a hw]
    simp_rw [sq]
    ring

lemma entry_sq {K : ℕ} {Z : Fin K → Ω → ℝ} (hZ : StdNoise Z) (k σ : ℝ) (a : Fin K → ℝ) :
    ∫ ω, (k * ∑ u, (σ * Z u ω) * a u) ^ 2 = k ^ 2 * σ ^ 2 * ∑ u, a u ^ 2 := by
  simp_rw [entry_eq, mul_pow]
  rw [integral_const_mul, hZ.integral_sq_lin a]
  simp_rw [sq]

lemma entry_memLp {K : ℕ} {Z : Fin K → Ω → ℝ} (hZ : StdNoise Z) (k σ : ℝ) (a : Fin K → ℝ) :
    MemLp (fun ω => k * ∑ u, (σ * Z u ω) * a u) 2 := by
  simp_rw [entry_eq]
  exact (hZ.memLp_lin a).const_mul (k * σ)

theorem gain_gaussian (m K n : ℕ) (k σ : ℝ) (Z : Fin m → Fin K → Ω → ℝ) (x : Fin K → Fin n → ℝ)
    (hZ : ∀ i, StdNoise (Z i)) :
    (∀ (i : Fin m) (j : Fin n), ∫ ω, |k * ∑ u, (σ * Z i u ω) * x u j|
      = |k| * |σ| * Real.sqrt (2 / Real.pi) * Real.sqrt (∑ u, x u j ^ 2)) ∧
    (∀ (i : Fin m) (j : Fin n), ∫ ω, (k * ∑ u, (σ * Z i u ω) * x u j) ^ 2 = k ^ 2 * σ ^ 2 * ∑ u, x u j ^ 2) ∧
    (∫ ω, ∑ i, ∑ j, |k * ∑ u, (σ * Z i u ω) * x u j|
      = m * (|k| * |σ| * Real.sqrt (2 / Real.pi)) * ∑ j, Real.sqrt (∑ u, x u j ^ 2)) ∧
    (∫ ω, ∑ i, ∑ j, (k * ∑ u, (σ * Z i u ω) * x u j) ^ 2 = m * (k ^ 2 * σ ^ 2) * ∑ j, ∑ u, x u j ^ 2) := by
  refine ⟨fun i j => entry_abs (hZ i) k σ (fun u => x u j), fun i j => entry_sq (hZ i) k σ (fun u => x u j), ?_, ?_⟩
  · rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ =>
      ((entry_memLp (hZ i) k σ (fun u => x u j)).integrable one_le_two).abs]
    simp_rw [integral_finsetSum _ fun j _ => ((entry_memLp (hZ _) k σ (fun u => x u j)).integrable one_le_two).abs,
      entry_abs (hZ _) k σ]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [← Finset.mul_sum]
    ring
  · rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ =>
      (entry_memLp (hZ i) k σ (fun u => x u j)).integrable_sq]
    simp_rw [integral_finsetSum _ fun j _ => (entry_memLp (hZ _) k σ (fun u => x u j)).integrable_sq,
      entry_sq (hZ _) k σ]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [← Finset.mul_sum]
    ring

end Gain

section FunctionSpace

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- The Jacobian-scaled identity: logit w's weight on output i is σ Z_iw. -/
noncomputable def jacMat (V : ℕ) (σ : ℝ) : Fin V → Fin V → ℝ := fun k w => σ * idMat V k w

lemma gram_jacMat (V : ℕ) (σ : ℝ) (q : Fin V) : gram (jacMat V σ) q q = σ ^ 2 := by
  simp [gram, jacMat, idMat, sq]

lemma posGamma_jacMat (V : ℕ) (σ : ℝ) (l : Fin V → ℝ) (q : Fin V) : posGamma (jacMat V σ) l q = σ ^ 2 * l q := by
  simp only [posGamma, gram, jacMat, idMat]
  simp [mul_ite, ite_mul, Finset.sum_ite_eq]
  ring

lemma posVar_jacMat (V : ℕ) (σ : ℝ) (l : Fin V → ℝ) : posVar (jacMat V σ) l = σ ^ 2 * ∑ w, l w ^ 2 := by
  simp only [posVar, gram, jacMat, idMat]
  simp [mul_ite, ite_mul, Finset.sum_ite_eq, Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  ring

set_option linter.unusedSectionVars false in
lemma lin_jacMat (V : ℕ) (σ : ℝ) (q : Fin V) (Zi : Fin V → Ω → ℝ) (ω : Ω) :
    lin (jacMat V σ q) Zi ω = σ * Zi q ω := by
  simp [lin, jacMat, idMat, mul_ite]

lemma signal_jacMat (V : ℕ) (σ : ℝ) (l : Fin V → ℝ) (Zi : Fin V → Ω → ℝ) (ω : Ω) :
    ∑ k, l k * lin (jacMat V σ k) Zi ω = ∑ w, l w * (σ * Zi w ω) := by
  simp [lin_jacMat]

theorem function_space_sign (m V : ℕ) (σ : ℝ) (l : Fin V → ℝ) (Z : Fin m → Fin V → Ω → ℝ) (v : Fin V)
    (hσ : 0 < σ) (hl : ∑ w, l w ^ 2 ≠ 0) (hZ : ∀ i, StdNoise (Z i)) (hind : iIndepFun (fun i ω w => Z i w ω)) :
    (∫ ω, ∑ i, (σ * Z i v ω) * Real.sign (∑ w, l w * (σ * Z i w ω))
        = m * (Real.sqrt (2 / Real.pi) * σ * l v / Real.sqrt (∑ w, l w ^ 2))) ∧
    (∫ ω, (∑ i, (σ * Z i v ω) * Real.sign (∑ w, l w * (σ * Z i w ω))) ^ 2
        = m * (m - 1) * ((2 / Real.pi) * σ ^ 2 * l v ^ 2 / ∑ w, l w ^ 2) + m * σ ^ 2) ∧
    (∑ w, l w * (m * (Real.sqrt (2 / Real.pi) * σ * l w / Real.sqrt (∑ w', l w' ^ 2)))
        = m * (Real.sqrt (2 / Real.pi) * σ * Real.sqrt (∑ w, l w ^ 2))) := by
  have hL : 0 < ∑ w, l w ^ 2 :=
    lt_of_le_of_ne (Finset.sum_nonneg fun w _ => sq_nonneg _) (Ne.symm hl)
  have hσ2 : σ ^ 2 ≠ 0 := by positivity
  have hw : posVar (jacMat V σ) l ≠ 0 := by
    rw [posVar_jacMat]; exact mul_ne_zero hσ2 hl
  have hw' : ∑ k, gradVec (jacMat V σ) l k * gradVec (jacMat V σ) l k ≠ 0 := by
    rw [dot_gradVec_self]; exact hw
  have hconv : ∀ (i : Fin m) (ω : Ω),
      (σ * Z i v ω) * Real.sign (∑ w, l w * (σ * Z i w ω))
        = lin (jacMat V σ v) (Z i) ω * Real.sign (lin (gradVec (jacMat V σ) l) (Z i) ω) := by
    intro i ω
    rw [lin_jacMat, ← sum_lin_comb, signal_jacMat]
  refine ⟨?_, ?_, ?_⟩
  · simp_rw [hconv]
    rw [integral_finsetSum _ fun i _ => ((hZ i).sign_term (gradVec (jacMat V σ) l) (jacMat V σ v) hw').1.integrable
      one_le_two]
    simp_rw [fun i => stein_sign (hZ i) (gradVec (jacMat V σ) l) (jacMat V σ v) hw']
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [dot_gradVec_row, dot_gradVec_self, posGamma_jacMat, posVar_jacMat]
    congr 1
    have h1 : Real.sqrt (σ ^ 2 * ∑ w, l w ^ 2) = σ * Real.sqrt (∑ w, l w ^ 2) := by
      rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hσ.le]
    rw [h1]
    have : Real.sqrt (∑ w, l w ^ 2) ≠ 0 := (Real.sqrt_pos.2 hL).ne'
    field_simp
  · have h := sign_positions_second_moment (jacMat V σ) l v Z hZ hind hw
    simp_rw [signal_jacMat] at h
    simp_rw [lin_jacMat] at h
    rw [h, posGamma_jacMat, posVar_jacMat, gram_jacMat]
    field_simp
  · have hs : Real.sqrt (∑ w, l w ^ 2) ≠ 0 := (Real.sqrt_pos.2 hL).ne'
    have hsq : Real.sqrt (∑ w, l w ^ 2) ^ 2 = ∑ w, l w ^ 2 := Real.sq_sqrt hL.le
    have e : ∀ w, l w * (m * (Real.sqrt (2 / Real.pi) * σ * l w / Real.sqrt (∑ w', l w' ^ 2)))
        = (m * (Real.sqrt (2 / Real.pi) * σ) / Real.sqrt (∑ w', l w' ^ 2)) * l w ^ 2 := fun w => by ring
    simp_rw [e]
    rw [← Finset.mul_sum, div_mul_eq_mul_div, div_eq_iff hs]
    linear_combination (-(↑m * (Real.sqrt (2 / Real.pi) * σ))) * hsq

end FunctionSpace

section NormMean

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

set_option linter.unusedSectionVars false in
lemma std_sq_integral {K : ℕ} {Z : Fin K → Ω → ℝ} (hZ : StdNoise Z) (u : Fin K) : ∫ ω, Z u ω ^ 2 = 1 :=
  Updates.integral_sq_of_std_gaussian (hZ.law u)

theorem norm_mean {K : ℕ} (σ : ℝ) (Z : Fin K → Ω → ℝ) (hZ : StdNoise Z) :
    (∫ ω, Real.sqrt (∑ u, (σ * Z u ω) ^ 2) ≤ |σ| * Real.sqrt K) ∧
    (K = 1 → σ ≠ 0 → ∫ ω, Real.sqrt (∑ u, (σ * Z u ω) ^ 2) = |σ| * Real.sqrt (2 / Real.pi)) := by
  have hint : ∀ u, Integrable (fun ω => (σ * Z u ω) ^ 2) := fun u =>
    ((hZ.memLp u).const_mul σ).integrable_sq
  have hsum : Integrable (fun ω => ∑ u, (σ * Z u ω) ^ 2) := integrable_finsetSum _ fun u _ => hint u
  have hmean : ∫ ω, ∑ u, (σ * Z u ω) ^ 2 = K * σ ^ 2 := by
    rw [integral_finsetSum _ fun u _ => hint u]
    simp_rw [mul_pow, integral_const_mul, std_sq_integral hZ]
    simp
  refine ⟨?_, ?_⟩
  · have hmeas : AEStronglyMeasurable (fun ω => Real.sqrt (∑ u, (σ * Z u ω) ^ 2)) volume := by
      refine (Real.continuous_sqrt.comp_aestronglyMeasurable hsum.aestronglyMeasurable)
    have hjensen := (Real.strictConcaveOn_sqrt.concaveOn).le_map_integral Real.continuous_sqrt.continuousOn
      isClosed_Ici (ae_of_all _ fun ω => Set.mem_Ici.2 (Finset.sum_nonneg fun u _ => sq_nonneg _)) hsum
      (by
        refine Integrable.mono' (hsum.add (integrable_const (1 : ℝ))) hmeas (ae_of_all _ fun ω => ?_)
        simp only [Function.comp, Real.norm_eq_abs, abs_of_nonneg (Real.sqrt_nonneg _), Pi.add_apply]
        have hy : 0 ≤ ∑ u, (σ * Z u ω) ^ 2 := Finset.sum_nonneg fun u _ => sq_nonneg _
        nlinarith [Real.sq_sqrt hy, sq_nonneg (Real.sqrt (∑ u, (σ * Z u ω) ^ 2) - 1)])
    refine hjensen.trans ?_
    rw [hmean, Real.sqrt_mul (Nat.cast_nonneg _), Real.sqrt_sq_eq_abs, mul_comm]
  · intro hK hσ
    subst hK
    have hlaw : ∫ ω, |Z 0 ω| = Real.sqrt (2 / Real.pi) := by
      have h := (hZ.law 0).integral_comp (f := fun x : ℝ => |x|) continuous_abs.aestronglyMeasurable
      have h1 := Updates.integral_abs_gaussianReal (w := 1) one_ne_zero
      simp only [NNReal.coe_one, Real.sqrt_one, mul_one] at h1
      exact h.trans h1
    simp only [Finset.univ_unique, Fin.default_eq_zero, Finset.sum_singleton]
    simp_rw [Real.sqrt_sq_eq_abs, abs_mul]
    rw [integral_const_mul, hlaw]

end NormMean

end StepConstants
end TensorEngine
