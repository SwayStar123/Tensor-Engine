/- The lower side of the norm mean (`step_norm_mean`): for K independent N(0, sigma^2) inputs,
   E ||x|| >= |sigma| K / sqrt(K + 2). Proof: pointwise Y >= (3c/2) Y^2 - (c^3/2) Y^4 for Y, c >= 0 (the difference is
   Y (c Y - 1)^2 (c Y + 2) / 2), integrated with E ||x||^2 = K sigma^2 and E ||x||^4 = K (K + 2) sigma^4 (the Gaussian
   fourth moment 3 by Stein's identity, and independence), at c = 1 / (|sigma| sqrt(K + 2)). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AdamPositions.Defs
import TensorEngine.Proofs.AdamPositions.Pair
import TensorEngine.Proofs.Programs.Stein
import TensorEngine.Proofs.Updates
import TensorEngine.Proofs.StepConstants.Expect

open MeasureTheory ProbabilityTheory

namespace TensorEngine
open AdamPositions
namespace StepConstants

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

lemma memLp_four {K : ℕ} {Z : Fin K → Ω → ℝ} (hZ : StdNoise Z) (u : Fin K) : MemLp (Z u) 4 :=
  (hZ.law u).memLp (memLp_id_gaussianReal 4)

/-- The fourth moment of a standard Gaussian, by Stein's identity with f x = x^3. -/
lemma gaussian_fourth {K : ℕ} {Z : Fin K → Ω → ℝ} (hZ : StdNoise Z) (u : Fin K) : ∫ ω, Z u ω ^ 4 = 3 := by
  have hstein := Programs.stein_gaussianReal 1 (f := fun x : ℝ => x ^ 3) (f' := fun x => 3 * x ^ 2)
    (fun x => by simpa using hasDerivAt_pow 3 x) (C := 3) (q := 3)
    (fun x => by
      have h : |x| ≤ 1 + |x| := by linarith [abs_nonneg x]
      rw [abs_pow]
      calc |x| ^ 3 ≤ (1 + |x|) ^ 3 := by gcongr
        _ ≤ 3 * (1 + |x|) ^ 3 := by nlinarith [pow_nonneg (by linarith [abs_nonneg x] : (0 : ℝ) ≤ 1 + |x|) 3])
    (fun x => by
      have h : |x| ≤ 1 + |x| := by linarith [abs_nonneg x]
      rw [abs_mul, abs_pow]
      have h3 : (0 : ℝ) < (1 + |x|) ^ 3 := by positivity
      have : |x| ^ 2 ≤ (1 + |x|) ^ 3 := by
        calc |x| ^ 2 ≤ (1 + |x|) ^ 2 := by gcongr
          _ ≤ (1 + |x|) ^ 3 := pow_le_pow_right₀ (by linarith [abs_nonneg x]) (by norm_num)
      simp only [abs_of_pos (by norm_num : (0 : ℝ) < 3)]
      nlinarith)
  have h1 : ∫ ω, Z u ω ^ 4 = ∫ x, x * x ^ 3 ∂(gaussianReal 0 1) := by
    have := (hZ.law u).integral_comp (f := fun x : ℝ => x * x ^ 3) (by fun_prop)
    simpa [pow_succ, mul_comm, mul_left_comm, mul_assoc] using this
  have h2 : ∫ x, 3 * x ^ 2 ∂(gaussianReal 0 1) = 3 := by
    rw [integral_const_mul]
    have := (hZ.law u).integral_comp (f := fun x : ℝ => x ^ 2) (by fun_prop)
    rw [← this]
    simp only [Function.comp_apply]
    rw [StepConstants.std_sq_integral hZ u]; norm_num
  rw [h1, hstein, h2]; simp

/-- E (Z_u^2 Z_v^2) = 1 for distinct u, v (independence), 3 for u = v. -/
lemma sq_mul_sq {K : ℕ} {Z : Fin K → Ω → ℝ} (hZ : StdNoise Z) (u v : Fin K) :
    ∫ ω, Z u ω ^ 2 * Z v ω ^ 2 = if u = v then 3 else 1 := by
  split_ifs with h
  · subst h
    simp_rw [← pow_add]
    simpa using gaussian_fourth hZ u
  · have hind : IndepFun (fun ω => Z u ω ^ 2) (fun ω => Z v ω ^ 2) :=
      (hZ.indep.indepFun h).comp (measurable_id.pow_const 2) (measurable_id.pow_const 2)
    have := hind.integral_mul_eq_mul_integral
      ((hZ.memLp u).aestronglyMeasurable.pow 2) ((hZ.memLp v).aestronglyMeasurable.pow 2)
    simpa [StepConstants.std_sq_integral hZ u, StepConstants.std_sq_integral hZ v] using this

lemma integrable_fourth {K : ℕ} {Z : Fin K → Ω → ℝ} (hZ : StdNoise Z) (u : Fin K) :
    Integrable (fun ω => Z u ω ^ 4) := by
  have := (memLp_four hZ u).integrable_norm_pow (by norm_num : (4 : ℕ) ≠ 0)
  simpa [Real.norm_eq_abs, Even.pow_abs (by decide : Even 4)] using this

lemma integrable_sq_mul_sq {K : ℕ} {Z : Fin K → Ω → ℝ} (hZ : StdNoise Z) (u v : Fin K) :
    Integrable (fun ω => Z u ω ^ 2 * Z v ω ^ 2) := by
  refine Integrable.mono' ((integrable_fourth hZ u).add (integrable_fourth hZ v)) 
    (((hZ.memLp u).aestronglyMeasurable.pow 2).mul ((hZ.memLp v).aestronglyMeasurable.pow 2))
    (ae_of_all _ fun ω => ?_)
  simp only [Real.norm_eq_abs, Pi.add_apply]
  rw [abs_of_nonneg (by positivity)]
  nlinarith [sq_nonneg (Z u ω ^ 2 - Z v ω ^ 2)]

/-- E (sum of squares)^2 = K (K + 2). -/
lemma sum_sq_sq {K : ℕ} {Z : Fin K → Ω → ℝ} (hZ : StdNoise Z) :
    ∫ ω, (∑ u, Z u ω ^ 2) ^ 2 = K * (K + 2) := by
  have : ∀ ω, (∑ u, Z u ω ^ 2) ^ 2 = ∑ u, ∑ v, Z u ω ^ 2 * Z v ω ^ 2 := fun ω => by
    rw [sq, Finset.sum_mul_sum]
  simp_rw [this]
  rw [integral_finsetSum _ fun u _ => integrable_finsetSum _ fun v _ => integrable_sq_mul_sq hZ u v]
  have hinner : ∀ u : Fin K, ∫ ω, ∑ v, Z u ω ^ 2 * Z v ω ^ 2 = K + 2 := by
    intro u
    rw [integral_finsetSum _ fun v _ => integrable_sq_mul_sq hZ u v]
    simp_rw [sq_mul_sq hZ u]
    have : ∀ v : Fin K, (if u = v then (3 : ℝ) else 1) = 1 + 2 * (if u = v then 1 else 0) := by
      intro v; split_ifs <;> norm_num
    simp_rw [this]
    rw [Finset.sum_add_distrib, ← Finset.mul_sum]
    simp
  simp_rw [hinner]
  simp
  ring

lemma integrable_sum_sq {K : ℕ} {Z : Fin K → Ω → ℝ} (hZ : StdNoise Z) :
    Integrable (fun ω => ∑ u, Z u ω ^ 2) :=
  integrable_finsetSum _ fun u _ => ((hZ.memLp u).integrable_sq)

lemma integrable_sum_sq_sq {K : ℕ} {Z : Fin K → Ω → ℝ} (hZ : StdNoise Z) :
    Integrable (fun ω => (∑ u, Z u ω ^ 2) ^ 2) := by
  have : (fun ω => (∑ u, Z u ω ^ 2) ^ 2) = fun ω => ∑ u, ∑ v, Z u ω ^ 2 * Z v ω ^ 2 := by
    funext ω; rw [sq, Finset.sum_mul_sum]
  rw [this]
  exact integrable_finsetSum _ fun u _ => integrable_finsetSum _ fun v _ => integrable_sq_mul_sq hZ u v

/-- E ||Z|| >= K / sqrt (K + 2) for K independent standard Gaussians. -/
lemma norm_mean_lower_std {K : ℕ} {Z : Fin K → Ω → ℝ} (hZ : StdNoise Z) :
    (K : ℝ) / Real.sqrt (K + 2) ≤ ∫ ω, Real.sqrt (∑ u, Z u ω ^ 2) := by
  set c : ℝ := 1 / Real.sqrt (K + 2) with hc
  have hK2 : (0 : ℝ) < K + 2 := by positivity
  have hcpos : 0 < c := by positivity
  have hc2 : c ^ 2 * (K + 2) = 1 := by
    rw [hc, div_pow, one_pow, Real.sq_sqrt hK2.le]; field_simp
  have hmeas : AEStronglyMeasurable (fun ω => Real.sqrt (∑ u, Z u ω ^ 2)) volume :=
    Real.continuous_sqrt.comp_aestronglyMeasurable (integrable_sum_sq hZ).aestronglyMeasurable
  have hsqrt : Integrable (fun ω => Real.sqrt (∑ u, Z u ω ^ 2)) := by
    refine Integrable.mono' ((integrable_sum_sq hZ).add (integrable_const (1 : ℝ))) hmeas (ae_of_all _ fun ω => ?_)
    simp only [Real.norm_eq_abs, abs_of_nonneg (Real.sqrt_nonneg _), Pi.add_apply]
    have hy : 0 ≤ ∑ u, Z u ω ^ 2 := Finset.sum_nonneg fun u _ => sq_nonneg _
    nlinarith [Real.sq_sqrt hy, sq_nonneg (Real.sqrt (∑ u, Z u ω ^ 2) - 1)]
  have hmono : ∫ ω, ((3 * c / 2) * (∑ u, Z u ω ^ 2) - (c ^ 3 / 2) * (∑ u, Z u ω ^ 2) ^ 2)
      ≤ ∫ ω, Real.sqrt (∑ u, Z u ω ^ 2) := by
    refine integral_mono (((integrable_sum_sq hZ).const_mul _).sub ((integrable_sum_sq_sq hZ).const_mul _)) hsqrt
      fun ω => ?_
    have hy : 0 ≤ ∑ u, Z u ω ^ 2 := Finset.sum_nonneg fun u _ => sq_nonneg _
    set y := Real.sqrt (∑ u, Z u ω ^ 2) with hy'
    have h2 : y ^ 2 = ∑ u, Z u ω ^ 2 := Real.sq_sqrt hy
    have hy0 : 0 ≤ y := Real.sqrt_nonneg _
    rw [← h2]
    have : y - ((3 * c / 2) * y ^ 2 - (c ^ 3 / 2) * (y ^ 2) ^ 2) = y * (c * y - 1) ^ 2 * (c * y + 2) / 2 := by ring
    have hnn : 0 ≤ y * (c * y - 1) ^ 2 * (c * y + 2) / 2 := by positivity
    linarith
  have hE : ∫ ω, ((3 * c / 2) * (∑ u, Z u ω ^ 2) - (c ^ 3 / 2) * (∑ u, Z u ω ^ 2) ^ 2) = c * K := by
    rw [integral_sub ((integrable_sum_sq hZ).const_mul _) ((integrable_sum_sq_sq hZ).const_mul _),
      integral_const_mul, integral_const_mul, sum_sq_sq hZ,
      integral_finsetSum _ fun u _ => (hZ.memLp u).integrable_sq]
    simp_rw [StepConstants.std_sq_integral hZ]
    simp
    have : c ^ 3 = c * c ^ 2 := by ring
    rw [this]
    nlinarith [hc2]
  have : (K : ℝ) / Real.sqrt (K + 2) = c * K := by rw [hc]; ring
  rw [this]
  exact hE ▸ hmono

/-- **The norm mean is at least |sigma| K / sqrt (K + 2)**, for K independent N(0, sigma^2) inputs. -/
theorem norm_mean_lower {K : ℕ} (σ : ℝ) (Z : Fin K → Ω → ℝ) (hZ : StdNoise Z) :
    |σ| * K / Real.sqrt (K + 2) ≤ ∫ ω, Real.sqrt (∑ u, (σ * Z u ω) ^ 2) := by
  have : ∀ ω, Real.sqrt (∑ u, (σ * Z u ω) ^ 2) = |σ| * Real.sqrt (∑ u, Z u ω ^ 2) := fun ω => by
    simp_rw [mul_pow]
    rw [← Finset.mul_sum, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq_eq_abs]
  simp_rw [this]
  rw [integral_const_mul, mul_div_assoc]
  exact mul_le_mul_of_nonneg_left (norm_mean_lower_std hZ) (abs_nonneg σ)

end StepConstants
end TensorEngine
