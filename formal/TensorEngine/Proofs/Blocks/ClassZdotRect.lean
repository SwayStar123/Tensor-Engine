/- Class-normalised Z-dot coefficients for genuinely rectangular dimension classes.

   This file deliberately separates the Hilbert-space statement from a master theorem.  The
   latter supplies the residual `f`; the results below say how the adjoint aspect ratio changes
   its Gaussian projection, and transfer that ratio along any (not necessarily exact) size ray. -/
import Mathlib.Analysis.SpecificLimits.Basic
import TensorEngine.Proofs.TrainedRules.ZdotBound
import TensorEngine.Proofs.Programs.General.X.MlpStep
import TensorEngine.Proofs.Elementwise

open MeasureTheory ProbabilityTheory Filter Finset Topology

noncomputable section

namespace TensorEngine.Blocks.ClassZdotRect

open Limits (PseudoLipschitz)
open Programs (stdPi)
open Programs.GenX (bessel_coords integral_coord_mul_eq_zero)

/-- The covariance of `f` with a standard Gaussian coordinate. -/
def covariance {k : ℕ} (f : (Fin k → ℝ) → ℝ) (t : Fin k) : ℝ :=
  ∫ ξ, ξ t * f ξ ∂(stdPi k)

/-- The residual after projecting on the coordinates in `T`.  This is the class-filtered
Gram--Schmidt projection step; callers choose `T` to be the preceding uses of one class. -/
def projectionResidual {k : ℕ} (T : Finset (Fin k)) (f : (Fin k → ℝ) → ℝ)
    (ξ : Fin k → ℝ) : ℝ :=
  f ξ - ∑ t ∈ T, covariance f t * ξ t

/-- The class-filtered projection step reconstructs the input from its Gaussian projection
and its innovation.  Iterating this identity over the preceding uses is the
class-normalised Gram--Schmidt recursion. -/
theorem projection_add_residual {k : ℕ} (T : Finset (Fin k))
    (f : (Fin k → ℝ) → ℝ) (ξ : Fin k → ℝ) :
    (∑ t ∈ T, covariance f t * ξ t) + projectionResidual T f ξ = f ξ := by
  simp only [projectionResidual]
  ring

/-- Adjoint Z-dot coefficient from a class of size ratio `rhoOut` into one of ratio
`rhoIn`.  Positivity is imposed by the theorems, not hidden in the definition. -/
def zdotCoeff (rhoIn rhoOut : ℝ) {k : ℕ} (f : (Fin k → ℝ) → ℝ)
    (t : Fin k) : ℝ :=
  (rhoOut / rhoIn) * covariance f t

/-- Rho-weighted Bessel: after undoing the adjoint aspect ratio, the rectangular Z-dot
coefficients have at most the residual energy. -/
theorem zdot_bessel {k : ℕ} (T : Finset (Fin k)) {f : (Fin k → ℝ) → ℝ}
    {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) {rhoIn rhoOut : ℝ}
    (hIn : 0 < rhoIn) (hOut : 0 < rhoOut) :
    ∑ t ∈ T, ((rhoIn / rhoOut) * zdotCoeff rhoIn rhoOut f t) ^ 2
      ≤ ∫ ξ, f ξ * f ξ ∂(stdPi k) := by
  have hrIn : rhoIn ≠ 0 := ne_of_gt hIn
  have hrOut : rhoOut ≠ 0 := ne_of_gt hOut
  have hcancel : rhoIn / rhoOut * (rhoOut / rhoIn) = 1 := by
    field_simp
  have h := bessel_coords T hf
  refine le_of_eq_of_le (Finset.sum_congr rfl fun t _ => ?_) h
  simp only [zdotCoeff, ← mul_assoc, hcancel, one_mul, covariance]

/-- Rectangular GIA: a residual independent of a coordinate has zero Z-dot coefficient. -/
theorem zdot_eq_zero_of_independent {k : ℕ} (t : Fin k)
    {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p)
    (hind : ∀ ξ x, f (Function.update ξ t x) = f ξ) (rhoIn rhoOut : ℝ) :
    zdotCoeff rhoIn rhoOut f t = 0 := by
  rw [zdotCoeff, covariance, integral_coord_mul_eq_zero t hf hind, mul_zero]

/-- Aspect ratios transfer along arbitrary positive integer size rays.  The sizes need not be
integer multiples of a common width and the limiting ratios may be irrational. -/
theorem size_ratio_tendsto {ι C : Type*} [Preorder ι] (l : Filter ι) (n : ι → C → ℕ)
    (base : ι → ℝ) (rho : C → ℝ) (a b : C)
    (ha : Tendsto (fun i ↦ (n i a : ℝ) / base i) l (nhds (rho a)))
    (hb : Tendsto (fun i ↦ (n i b : ℝ) / base i) l (nhds (rho b)))
    (hbase : ∀ᶠ i in l, base i ≠ 0)
    (hna : ∀ᶠ i in l, n i a ≠ 0)
    (hpa : 0 < rho a) :
    Tendsto (fun i ↦ (n i b : ℝ) / n i a) l (nhds (rho b / rho a)) := by
  have hne : rho a ≠ 0 := ne_of_gt hpa
  apply (hb.div ha hne).congr'
  filter_upwards [hbase, hna] with i hi hni
  have hni' : (n i a : ℝ) ≠ 0 := by exact_mod_cast hni
  change ((n i b : ℝ) / base i) / ((n i a : ℝ) / base i) =
    (n i b : ℝ) / n i a
  field_simp

/-- The finite-width rectangular coefficient transfers once its covariance does. -/
theorem coefficient_tendsto {ι : Type*} [Preorder ι] (l : Filter ι)
    (nIn nOut : ι → ℕ) (base q : ι → ℝ) (rhoIn rhoOut qStar : ℝ)
    (hIn : Tendsto (fun i ↦ (nIn i : ℝ) / base i) l (nhds rhoIn))
    (hOut : Tendsto (fun i ↦ (nOut i : ℝ) / base i) l (nhds rhoOut))
    (hq : Tendsto q l (nhds qStar)) (hbase : ∀ᶠ i in l, base i ≠ 0)
    (hnIn : ∀ᶠ i in l, nIn i ≠ 0) (hp : 0 < rhoIn) :
    Tendsto (fun i ↦ ((nOut i : ℝ) / nIn i) * q i) l
      (nhds ((rhoOut / rhoIn) * qStar)) := by
  exact (size_ratio_tendsto l (fun i => fun c : Bool ↦ if c then nOut i else nIn i) base
    (fun c : Bool ↦ if c then rhoOut else rhoIn) false true (by simpa using hIn)
    (by simpa using hOut) hbase (by simpa using hnIn) (by simpa using hp)).mul hq

/-! A nonzero, nondegenerate two-class witness.  The covariance is the second moment of an
actual standard Gaussian, while the second class follows the inexact irrational ceil ray. -/

def irrationalSize (x : ℝ) : ℕ := ⌈Real.sqrt 2 * x⌉₊

theorem irrationalSize_ratio :
    Tendsto (fun x : ℝ ↦ (irrationalSize x : ℝ) / x) atTop (nhds (Real.sqrt 2)) := by
  exact tendsto_nat_ceil_mul_div_atTop (Real.sqrt_nonneg 2)

theorem two_class_gaussian_witness :
    (0 : ℝ) < Real.sqrt 2 ∧
    Tendsto (fun x : ℝ ↦ (irrationalSize x : ℝ) / x) atTop (nhds (Real.sqrt 2)) ∧
    (∫ z, z * z ∂(gaussianReal 0 1)) = 1 ∧
    (Real.sqrt 2 / 1) * (∫ z, z * z ∂(gaussianReal 0 1)) ≠ 0 := by
  have hs : (0 : ℝ) < Real.sqrt 2 := Real.sqrt_pos.2 (by norm_num)
  refine ⟨hs, irrationalSize_ratio, ?_, ?_⟩
  · simpa [pow_two] using TensorEngine.integral_sq_gaussianReal_zero 1
  · rw [show (∫ z, z * z ∂(gaussianReal 0 1)) = 1 by
      simpa [pow_two] using TensorEngine.integral_sq_gaussianReal_zero 1]
    simpa using ne_of_gt hs

end TensorEngine.Blocks.ClassZdotRect
