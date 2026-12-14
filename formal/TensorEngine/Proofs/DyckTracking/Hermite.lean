/- Derivatives of the Gaussian density in its mean: Hermite polynomials; in its scale: two more mean derivatives. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Analysis.Calculus.Deriv.Polynomial
import Mathlib.Analysis.Calculus.ContDiff.Polynomial
import Mathlib.RingTheory.Polynomial.Hermite.Basic
import TensorEngine.Proofs.Programs.Measurable.GaussShift

open MeasureTheory ProbabilityTheory Real Polynomial Set
open scoped Polynomial

noncomputable section

namespace TensorEngine.DyckTracking

open Programs.Measurable

/-- Probabilists' Hermite polynomials over the reals. -/
def he (n : ℕ) : ℝ[X] := (hermite n).map (Int.castRingHom ℝ)

lemma he_succ (n : ℕ) : he (n+1) = X * he n - derivative (he n) := by
  simp [he, hermite_succ, derivative_map]

lemma natDegree_he (n : ℕ) : (he n).natDegree ≤ n :=
  natDegree_map_le.trans natDegree_hermite.le

lemma derivative_he (n : ℕ) : derivative (he (n+1)) = C ((n : ℝ) + 1) * he n := by
  induction n with
  | zero => simp [he_succ, he]
  | succ n ih =>
    rw [he_succ (n+1), derivative_sub, derivative_mul, derivative_X, ih, derivative_mul, derivative_C,
      zero_mul, zero_add]
    simp only [he_succ n, Nat.cast_succ, C_add, C_1]
    ring

/-- The `n`-th mean derivative of the N(m, s²) density. -/
def hn (n : ℕ) (m s y : ℝ) : ℝ := (he n).eval ((y - m) / s) * gaussDens m s y / s^n

lemma hasDerivAt_gaussDens_m {s : ℝ} (hs : 0 < s) (m y : ℝ) :
    HasDerivAt (fun m => gaussDens m s y) (gaussDens m s y * ((y - m) / s^2)) m := by
  have h := hasDerivAt_gaussDens (m := 0) (dm := 1) (s := s) (ds := 0) (y := y) (t := m) (by simpa using hs)
  simp only [zero_add, mul_one, mul_zero, add_zero] at h
  refine h.congr_deriv ?_
  field_simp

lemma hasDerivAt_gaussDens_s {s : ℝ} (hs : 0 < s) (m y : ℝ) :
    HasDerivAt (fun s => gaussDens m s y) (gaussDens m s y * ((y - m)^2 / s^3 - 1 / s)) s := by
  have h := hasDerivAt_gaussDens (m := m) (dm := 0) (s := 0) (ds := 1) (y := y) (t := s) (by simpa using hs)
  simp only [zero_add, mul_one, mul_zero, add_zero] at h
  refine h.congr_deriv ?_
  field_simp

lemma eval_he_succ (n : ℕ) (x : ℝ) :
    (he (n+1)).eval x = x * (he n).eval x - (derivative (he n)).eval x := by
  simp [he_succ]

lemma eval_he_succ_succ (n : ℕ) (x : ℝ) :
    (he (n+2)).eval x = (x^2 - 1 - n) * (he n).eval x - x * (derivative (he n)).eval x := by
  rw [eval_he_succ, derivative_he, eval_he_succ]
  simp only [eval_mul, eval_C]
  ring

lemma hasDerivAt_hn_m {s : ℝ} (hs : 0 < s) (n : ℕ) (m y : ℝ) :
    HasDerivAt (fun m => hn n m s y) (hn (n+1) m s y) m := by
  have hξ : HasDerivAt (fun m => (y - m) / s) (-1 / s) m := by
    simpa [sub_eq_add_neg, div_eq_mul_inv] using ((hasDerivAt_id m).const_sub y).div_const s
  have h := ((((he n).hasDerivAt ((y - m) / s)).comp m hξ).mul (hasDerivAt_gaussDens_m hs m y)).div_const (s^n)
  unfold hn
  refine h.congr_deriv ?_
  simp only [Function.comp_apply, eval_he_succ]
  have := hs.ne'
  field_simp
  ring

lemma hasDerivAt_hn_s {s : ℝ} (hs : 0 < s) (n : ℕ) (m y : ℝ) :
    HasDerivAt (fun s => hn n m s y) (s * hn (n+2) m s y) s := by
  have hξ : HasDerivAt (fun s => (y - m) / s) (-(y - m) / s^2) s := by
    simpa [div_eq_mul_inv] using (hasDerivAt_const s (y - m)).fun_div (hasDerivAt_id s) hs.ne'
  have h := ((((he n).hasDerivAt ((y - m) / s)).comp s hξ).mul (hasDerivAt_gaussDens_s hs m y)).div
    (hasDerivAt_pow n s) (pow_ne_zero n hs.ne')
  unfold hn
  refine h.congr_deriv ?_
  simp only [Function.comp_apply, Pi.mul_apply, eval_he_succ_succ]
  have := hs.ne'
  cases n with
  | zero => field_simp; ring
  | succ n =>
    simp only [Nat.add_sub_cancel]
    field_simp
    ring

lemma contDiffOn_hn (n : ℕ) (y : ℝ) :
    ContDiffOn ℝ 1 (fun z : ℝ × ℝ => hn n z.1 z.2 y) {z | 0 < z.2} := by
  have hp : ContDiff ℝ 1 fun x : ℝ => (he n).eval x := by
    simpa [Polynomial.aeval_def] using Polynomial.contDiff_aeval (𝕜 := ℝ) (he n) 1
  intro z hz
  have hz' : z.2 ≠ 0 := (show 0 < z.2 from hz).ne'
  unfold hn gaussDens
  refine ContDiffAt.contDiffWithinAt ?_
  fun_prop (disch := first | exact hz' | exact mul_ne_zero (by positivity) hz' | positivity)

end TensorEngine.DyckTracking
