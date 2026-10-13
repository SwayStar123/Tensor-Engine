/- The second moments of a Gaussian map composed after a fixed Jacobian (`readout_coherence`).

   W is p x n with independent standard Gaussian columns W_a (each a vector of independent standard Gaussians) and A is a
   fixed symmetric p x p matrix. Then B = W^T A W has E tr(B) = n tr(A) and E tr(B^2) = n (n + 1) tr(A^2) + n tr(A)^2:
   the diagonal terms are the second moment of a Gaussian quadratic form, (tr A)^2 + 2 tr(A^2), by the fourth-moment
   (Isserlis) identity E Z_i Z_j Z_k Z_l = [i = j][k = l] + [i = k][j = l] + [i = l][j = k]; the off-diagonal ones are
   E (W_a^T A W_b)^2 = tr(A^2) for two independent columns. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AdamPositions.Defs
import TensorEngine.Proofs.AdamPositions.Pair
import TensorEngine.Proofs.StepConstants.Chi

open MeasureTheory ProbabilityTheory

namespace TensorEngine
open AdamPositions
namespace StepConstants

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

section Isserlis

variable {K : ℕ} {Z : Fin K → Ω → ℝ}

set_option linter.unusedSectionVars false

lemma std_mean (hZ : StdNoise Z) (i : Fin K) : ∫ ω, Z i ω = 0 :=
  Updates.integral_of_gaussian (hZ.law i)

lemma std_aemeas (hZ : StdNoise Z) (i : Fin K) : AEMeasurable (Z i) :=
  (hZ.law i).aemeasurable

/-- |a b c d| <= (a^4 + b^4 + c^4 + d^4) / 4. -/
lemma abs_four_le (a b c d : ℝ) : |a * b * c * d| ≤ (a ^ 4 + b ^ 4 + c ^ 4 + d ^ 4) / 4 := by
  have h1 : |a * b| ≤ (a ^ 2 + b ^ 2) / 2 := by
    rw [abs_mul]; nlinarith [sq_nonneg (|a| - |b|), sq_abs a, sq_abs b, abs_nonneg a, abs_nonneg b]
  have h2 : |c * d| ≤ (c ^ 2 + d ^ 2) / 2 := by
    rw [abs_mul]; nlinarith [sq_nonneg (|c| - |d|), sq_abs c, sq_abs d, abs_nonneg c, abs_nonneg d]
  have h3 : |a * b * c * d| = |a * b| * |c * d| := by rw [mul_assoc (a * b), abs_mul]
  rw [h3]
  have hab := abs_nonneg (a * b)
  have hcd := abs_nonneg (c * d)
  calc |a * b| * |c * d| ≤ (a ^ 2 + b ^ 2) / 2 * ((c ^ 2 + d ^ 2) / 2) :=
        mul_le_mul h1 h2 hcd (by positivity)
    _ ≤ (a ^ 4 + b ^ 4 + c ^ 4 + d ^ 4) / 4 := by
        nlinarith [sq_nonneg (a ^ 2 + b ^ 2 - c ^ 2 - d ^ 2), sq_nonneg (a ^ 2 - b ^ 2), sq_nonneg (c ^ 2 - d ^ 2)]

lemma integrable_four (hZ : StdNoise Z) (i j k l : Fin K) :
    Integrable (fun ω => Z i ω * Z j ω * Z k ω * Z l ω) := by
  refine Integrable.mono' ((((integrable_fourth hZ i).add (integrable_fourth hZ j)).add
    ((integrable_fourth hZ k).add (integrable_fourth hZ l))).div_const 4)
    ((((std_aemeas hZ i).mul (std_aemeas hZ j)).mul (std_aemeas hZ k)).mul (std_aemeas hZ l)).aestronglyMeasurable
    (ae_of_all _ fun ω => ?_)
  simp only [Real.norm_eq_abs, Pi.add_apply]
  have := abs_four_le (Z i ω) (Z j ω) (Z k ω) (Z l ω)
  linarith

/-- A coordinate that appears once makes the fourth moment vanish (independence and mean zero). -/
lemma four_single (hZ : StdNoise Z) {a b c d : Fin K} (hab : a ≠ b) (hac : a ≠ c) (had : a ≠ d) :
    ∫ ω, Z a ω * Z b ω * Z c ω * Z d ω = 0 := by
  have hS : Disjoint ({a} : Finset (Fin K)) {b, c, d} := by simp [hab, hac, had]
  have h := hZ.indep.indepFun_finset₀ {a} {b, c, d} hS (std_aemeas hZ)
  have hφ : Measurable (fun v : ({a} : Finset (Fin K)) → ℝ => v ⟨a, by simp⟩) := measurable_pi_apply _
  have hψ : Measurable (fun v : ({b, c, d} : Finset (Fin K)) → ℝ =>
      v ⟨b, by simp⟩ * v ⟨c, by simp⟩ * v ⟨d, by simp⟩) := by fun_prop
  have hi := h.comp hφ hψ
  have hmul := hi.integral_mul_eq_mul_integral (std_aemeas hZ a).aestronglyMeasurable
    (((std_aemeas hZ b).mul (std_aemeas hZ c)).mul (std_aemeas hZ d)).aestronglyMeasurable
  have e : (fun ω => Z a ω * Z b ω * Z c ω * Z d ω)
      = (fun ω => Z a ω * (Z b ω * Z c ω * Z d ω)) := by funext ω; ring
  rw [e]
  have h2 : ∫ ω, Z a ω * (Z b ω * Z c ω * Z d ω) = (∫ ω, Z a ω) * ∫ ω, Z b ω * Z c ω * Z d ω := by
    simpa [Function.comp_def, Pi.mul_apply] using hmul
  rw [h2, std_mean hZ a, zero_mul]

lemma four_eq (hZ : StdNoise Z) (i : Fin K) : ∫ ω, Z i ω * Z i ω * Z i ω * Z i ω = 3 := by
  have e : (fun ω => Z i ω * Z i ω * Z i ω * Z i ω) = fun ω => Z i ω ^ 4 := by funext ω; ring
  rw [e, gaussian_fourth hZ i]

lemma four_pair (hZ : StdNoise Z) {i k : Fin K} (h : i ≠ k) : ∫ ω, Z i ω * Z i ω * Z k ω * Z k ω = 1 := by
  have e : (fun ω => Z i ω * Z i ω * Z k ω * Z k ω) = fun ω => Z i ω ^ 2 * Z k ω ^ 2 := by funext ω; ring
  rw [e, sq_mul_sq hZ i k]; simp [h]

/-- Isserlis: E Z_i Z_j Z_k Z_l = [i = j][k = l] + [i = k][j = l] + [i = l][j = k]. -/
theorem isserlis_four (hZ : StdNoise Z) (i j k l : Fin K) :
    ∫ ω, Z i ω * Z j ω * Z k ω * Z l ω
      = (if i = j ∧ k = l then 1 else 0) + (if i = k ∧ j = l then 1 else 0) + (if i = l ∧ j = k then 1 else 0) := by
  -- the coordinate i: alone, or paired with j, k or l
  by_cases hij : i = j
  · subst hij
    by_cases hik : i = k
    · subst hik
      by_cases hil : i = l
      · subst hil; rw [four_eq hZ]; simp; norm_num
      · -- l appears once
        have e : (fun ω => Z i ω * Z i ω * Z i ω * Z l ω) = fun ω => Z l ω * Z i ω * Z i ω * Z i ω := by
          funext ω; ring
        rw [e, four_single hZ (Ne.symm hil) (Ne.symm hil) (Ne.symm hil)]
        simp [hil]
    · by_cases hkl : k = l
      · subst hkl; rw [four_pair hZ hik]; simp [hik]
      · by_cases hil : i = l
        · subst hil
          have e : (fun ω => Z i ω * Z i ω * Z k ω * Z i ω) = fun ω => Z k ω * Z i ω * Z i ω * Z i ω := by
            funext ω; ring
          rw [e, four_single hZ (Ne.symm hik) (Ne.symm hik) (Ne.symm hik)]
          simp [hik, Ne.symm hik]
        · have e : (fun ω => Z i ω * Z i ω * Z k ω * Z l ω) = fun ω => Z k ω * Z i ω * Z i ω * Z l ω := by
            funext ω; ring
          rw [e, four_single hZ (Ne.symm hik) (Ne.symm hik) hkl]
          simp [hik, hil, hkl]
  · by_cases hik : i = k
    · subst hik
      by_cases hjl : j = l
      · subst hjl
        have e : (fun ω => Z i ω * Z j ω * Z i ω * Z j ω) = fun ω => Z i ω * Z i ω * Z j ω * Z j ω := by
          funext ω; ring
        rw [e, four_pair hZ hij]; simp [hij]
      · by_cases hil : i = l
        · subst hil
          have e : (fun ω => Z i ω * Z j ω * Z i ω * Z i ω) = fun ω => Z j ω * Z i ω * Z i ω * Z i ω := by
            funext ω; ring
          rw [e, four_single hZ (Ne.symm hij) (Ne.symm hij) (Ne.symm hij)]
          simp [hij, hjl]
        · have e : (fun ω => Z i ω * Z j ω * Z i ω * Z l ω) = fun ω => Z j ω * Z i ω * Z i ω * Z l ω := by
            funext ω; ring
          rw [e, four_single hZ (Ne.symm hij) (Ne.symm hij) hjl]
          simp [hij, hil, hjl]
    · by_cases hil : i = l
      · subst hil
        by_cases hjk : j = k
        · subst hjk
          have e : (fun ω => Z i ω * Z j ω * Z j ω * Z i ω) = fun ω => Z i ω * Z i ω * Z j ω * Z j ω := by
            funext ω; ring
          rw [e, four_pair hZ hij]; simp [hij]
        · have e : (fun ω => Z i ω * Z j ω * Z k ω * Z i ω) = fun ω => Z j ω * Z i ω * Z k ω * Z i ω := by
            funext ω; ring
          rw [e, four_single hZ (Ne.symm hij) hjk (Ne.symm hij)]
          simp [hij, hik, hjk]
      · rw [four_single hZ hij hik hil]; simp [hij, hik, hil]

end Isserlis

section Quadratic

variable {p : ℕ} {Z : Fin p → Ω → ℝ}

set_option linter.unusedSectionVars false

lemma integrable_two (hZ : StdNoise Z) (i j : Fin p) : Integrable (fun ω => Z i ω * Z j ω) :=
  (hZ.memLp i).integrable_mul (hZ.memLp j)

lemma std_cross (hZ : StdNoise Z) (i j : Fin p) : ∫ ω, Z i ω * Z j ω = if i = j then 1 else 0 := by
  have h := hZ.cov_coord i j
  rw [covariance_eq_sub (hZ.memLp i) (hZ.memLp j), std_mean hZ i, std_mean hZ j] at h
  simpa using h

/-- E z^T A z = tr A. -/
theorem quad_mean (hZ : StdNoise Z) (A : Fin p → Fin p → ℝ) :
    ∫ ω, ∑ i, ∑ j, Z i ω * A i j * Z j ω = ∑ i, A i i := by
  have e : ∀ ω, ∑ i, ∑ j, Z i ω * A i j * Z j ω = ∑ i, ∑ j, A i j * (Z i ω * Z j ω) := fun ω => by
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  simp_rw [e]
  rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => (integrable_two hZ i j).const_mul _]
  simp_rw [integral_finsetSum _ fun j _ => (integrable_two hZ _ j).const_mul _, integral_const_mul, std_cross hZ]
  simp

/-- E (z^T A z)^2 = (tr A)^2 + 2 tr(A^2) for symmetric A. -/
theorem quad_second (hZ : StdNoise Z) (A : Fin p → Fin p → ℝ) (hA : ∀ i j, A i j = A j i) :
    ∫ ω, (∑ i, ∑ j, Z i ω * A i j * Z j ω) ^ 2 = (∑ i, A i i) ^ 2 + 2 * ∑ i, ∑ j, A i j ^ 2 := by
  have e : ∀ ω, (∑ i, ∑ j, Z i ω * A i j * Z j ω) ^ 2
      = ∑ i, ∑ j, ∑ k, ∑ l, (A i j * A k l) * (Z i ω * Z j ω * Z k ω * Z l ω) := fun ω => by
    rw [sq, Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun l _ => by ring
  simp_rw [e]
  have hint : ∀ i j k l, Integrable (fun ω => (A i j * A k l) * (Z i ω * Z j ω * Z k ω * Z l ω)) :=
    fun i j k l => (integrable_four hZ i j k l).const_mul _
  rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => integrable_finsetSum _ fun k _ =>
    integrable_finsetSum _ fun l _ => hint i j k l]
  simp_rw [integral_finsetSum _ fun _ _ => integrable_finsetSum _ fun _ _ => integrable_finsetSum _ fun _ _ => hint _ _ _ _]
  simp_rw [integral_finsetSum _ fun _ _ => integrable_finsetSum _ fun _ _ => hint _ _ _ _]
  simp_rw [integral_finsetSum _ fun _ _ => hint _ _ _ _]
  simp_rw [integral_const_mul, isserlis_four hZ]
  -- collapse the three delta terms
  have hsplit : ∀ i j k l : Fin p, A i j * A k l * ((if i = j ∧ k = l then (1 : ℝ) else 0) +
      (if i = k ∧ j = l then 1 else 0) + (if i = l ∧ j = k then 1 else 0))
      = (if i = j ∧ k = l then A i j * A k l else 0) + (if i = k ∧ j = l then A i j * A k l else 0)
        + (if i = l ∧ j = k then A i j * A k l else 0) := by
    intro i j k l; split_ifs <;> ring
  simp_rw [hsplit, Finset.sum_add_distrib]
  have t1 : ∑ i : Fin p, ∑ j : Fin p, ∑ k : Fin p, ∑ l : Fin p, (if i = j ∧ k = l then A i j * A k l else 0)
      = (∑ i, A i i) ^ 2 := by
    rw [sq, Finset.sum_mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_eq_single i (fun j _ hj => by simp [Ne.symm hj]) (by simp)]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Finset.sum_eq_single k (fun l _ hl => by simp [Ne.symm hl]) (by simp)]
    simp
  have t2 : ∑ i : Fin p, ∑ j : Fin p, ∑ k : Fin p, ∑ l : Fin p, (if i = k ∧ j = l then A i j * A k l else 0)
      = ∑ i, ∑ j, A i j ^ 2 := by
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.sum_eq_single i (fun k _ hk => by simp [Ne.symm hk]) (by simp)]
    rw [Finset.sum_eq_single j (fun l _ hl => by simp [Ne.symm hl]) (by simp)]
    simp [sq]
  have t3 : ∑ i : Fin p, ∑ j : Fin p, ∑ k : Fin p, ∑ l : Fin p, (if i = l ∧ j = k then A i j * A k l else 0)
      = ∑ i, ∑ j, A i j ^ 2 := by
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.sum_eq_single j (fun k _ hk => by simp [Ne.symm hk]) (by simp)]
    rw [Finset.sum_eq_single i (fun l _ hl => by simp [Ne.symm hl]) (by simp)]
    simp [sq, hA j i]
  rw [t1, t2, t3]; ring

end Quadratic

section Wishart

variable {p n : ℕ}

set_option linter.unusedSectionVars false

/-- E (u^T A v)^2 = tr(A^2) for independent standard Gaussian vectors u, v and symmetric A. -/
theorem bilinear_second {U V : Fin p → Ω → ℝ} (hU : StdNoise U) (hV : StdNoise V)
    (hind : IndepFun (fun ω i => U i ω) (fun ω i => V i ω)) (A : Fin p → Fin p → ℝ) :
    ∫ ω, (∑ i, ∑ j, U i ω * A i j * V j ω) ^ 2 = ∑ i, ∑ j, A i j ^ 2 := by
  have e : ∀ ω, (∑ i, ∑ j, U i ω * A i j * V j ω) ^ 2
      = ∑ i, ∑ j, ∑ k, ∑ l, (A i j * A k l) * ((U i ω * U k ω) * (V j ω * V l ω)) := fun ω => by
    rw [sq, Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun l _ => by ring
  have hfac : ∀ i j k l, ∫ ω, (U i ω * U k ω) * (V j ω * V l ω)
      = (if i = k then 1 else 0) * (if j = l then 1 else 0) := by
    intro i j k l
    have hφ : Measurable (fun v : Fin p → ℝ => v i * v k) := by fun_prop
    have hψ : Measurable (fun v : Fin p → ℝ => v j * v l) := by fun_prop
    have h := (hind.comp hφ hψ).integral_mul_eq_mul_integral
      ((integrable_two hU i k).aestronglyMeasurable) ((integrable_two hV j l).aestronglyMeasurable)
    have h2 : ∫ ω, (U i ω * U k ω) * (V j ω * V l ω) = (∫ ω, U i ω * U k ω) * ∫ ω, V j ω * V l ω := by
      simpa [Function.comp_def, Pi.mul_apply] using h
    rw [h2, std_cross hU, std_cross hV]
  have hint : ∀ i j k l, Integrable (fun ω => (A i j * A k l) * ((U i ω * U k ω) * (V j ω * V l ω))) := by
    intro i j k l
    have hφ : Measurable (fun v : Fin p → ℝ => v i * v k) := by fun_prop
    have hψ : Measurable (fun v : Fin p → ℝ => v j * v l) := by fun_prop
    exact ((hind.comp hφ hψ).integrable_mul (integrable_two hU i k) (integrable_two hV j l)).const_mul _
  simp_rw [e]
  rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => integrable_finsetSum _ fun k _ =>
    integrable_finsetSum _ fun l _ => hint i j k l]
  simp_rw [integral_finsetSum _ fun _ _ => integrable_finsetSum _ fun _ _ => integrable_finsetSum _ fun _ _ => hint _ _ _ _]
  simp_rw [integral_finsetSum _ fun _ _ => integrable_finsetSum _ fun _ _ => hint _ _ _ _]
  simp_rw [integral_finsetSum _ fun _ _ => hint _ _ _ _]
  simp_rw [integral_const_mul, hfac]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.sum_eq_single i (fun k _ hk => by simp [Ne.symm hk]) (by simp)]
  rw [Finset.sum_eq_single j (fun l _ hl => by simp [Ne.symm hl]) (by simp)]
  simp [sq]

/-- The claim: E tr(W^T A W) = n tr A and E tr((W^T A W)^2) = n (n + 1) tr(A^2) + n tr(A)^2. -/
theorem wishart_moments (W : Fin n → Fin p → Ω → ℝ) (hW : ∀ a, StdNoise (W a))
    (hind : iIndepFun (fun a ω i => W a i ω)) (A : Fin p → Fin p → ℝ) (hA : ∀ i j, A i j = A j i) :
    (∫ ω, ∑ a, ∑ i, ∑ j, W a i ω * A i j * W a j ω = n * ∑ i, A i i) ∧
    (∫ ω, ∑ a, ∑ b, (∑ i, ∑ j, W a i ω * A i j * W b j ω) ^ 2
      = n * (n + 1) * ∑ i, ∑ j, A i j ^ 2 + n * (∑ i, A i i) ^ 2) := by
  have hq : ∀ a b, Integrable (fun ω => (∑ i, ∑ j, W a i ω * A i j * W b j ω) ^ 2) := by
    intro a b
    have e : (fun ω => (∑ i, ∑ j, W a i ω * A i j * W b j ω) ^ 2)
        = fun ω => ∑ i, ∑ j, ∑ k, ∑ l, (A i j * A k l) * ((W a i ω * W a k ω) * (W b j ω * W b l ω)) := by
      funext ω
      rw [sq, Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun l _ => by ring
    rw [e]
    refine integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => integrable_finsetSum _ fun k _ =>
      integrable_finsetSum _ fun l _ => Integrable.const_mul ?_ _
    -- a product of four Gaussian coordinates: bounded by fourth powers
    refine Integrable.mono' ((((integrable_fourth (hW a) i).add (integrable_fourth (hW a) k)).add
      ((integrable_fourth (hW b) j).add (integrable_fourth (hW b) l))).div_const 4)
      ((((std_aemeas (hW a) i).mul (std_aemeas (hW a) k)).mul
        ((std_aemeas (hW b) j).mul (std_aemeas (hW b) l)))).aestronglyMeasurable (ae_of_all _ fun ω => ?_)
    simp only [Real.norm_eq_abs, Pi.add_apply]
    have := abs_four_le (W a i ω) (W a k ω) (W b j ω) (W b l ω)
    have e2 : W a i ω * W a k ω * (W b j ω * W b l ω) = W a i ω * W a k ω * W b j ω * W b l ω := by ring
    rw [e2]; linarith
  refine ⟨?_, ?_⟩
  · rw [integral_finsetSum _ fun a _ => ?_]
    · simp_rw [quad_mean (hW _) A]
      simp
    · refine integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => ?_
      have e : (fun ω => W a i ω * A i j * W a j ω) = fun ω => A i j * (W a i ω * W a j ω) := by funext ω; ring
      rw [e]; exact (integrable_two (hW a) i j).const_mul _
  · rw [integral_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ => hq a b]
    have hab : ∀ a b, ∫ ω, (∑ i, ∑ j, W a i ω * A i j * W b j ω) ^ 2
        = if a = b then (∑ i, A i i) ^ 2 + 2 * ∑ i, ∑ j, A i j ^ 2 else ∑ i, ∑ j, A i j ^ 2 := by
      intro a b
      split_ifs with h
      · subst h; exact quad_second (hW a) A hA
      · exact bilinear_second (hW a) (hW b) (hind.indepFun h) A
    simp_rw [integral_finsetSum _ fun b _ => hq _ b, hab]
    have : ∀ a : Fin n, ∑ b : Fin n, (if a = b then (∑ i, A i i) ^ 2 + 2 * ∑ i, ∑ j, A i j ^ 2
        else ∑ i, ∑ j, A i j ^ 2) = (∑ i, A i i) ^ 2 + (n + 1) * ∑ i, ∑ j, A i j ^ 2 := by
      intro a
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ a)]
      rw [ite_eq_left_iff.mpr (fun h => absurd rfl h)]
      rw [Finset.sum_congr rfl (fun b hb => ite_eq_right_iff.mpr (fun h => absurd h (Ne.symm (Finset.ne_of_mem_erase hb))))]
      rw [Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ a)]
      simp only [Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      rcases Nat.eq_zero_or_pos n with hn | hn
      · exact absurd a.isLt (by omega)
      · rw [Nat.cast_sub (by omega)]; push_cast; ring
    simp_rw [this]
    simp; ring

end Wishart

end StepConstants
end TensorEngine
