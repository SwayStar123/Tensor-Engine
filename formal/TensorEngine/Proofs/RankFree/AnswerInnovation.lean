import Mathlib.Analysis.Convex.Integral
import Mathlib.Analysis.Convex.Mul
import Mathlib.Probability.Moments.MGFAnalytic
import TensorEngine.Proofs.Programs.Rate.IID
import TensorEngine.Proofs.Programs.Rate.Fast
import TensorEngine.Proofs.RankFree.Program
import TensorEngine.Proofs.Programs.Stein
import TensorEngine.Proofs.StableDegree.Moments.Alg

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M n K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap)

/-- The standard Gaussian moment recursion, via the existing Stein identity. -/
lemma standard_gaussian_pow_succ_succ (m : ℕ) :
    (∫ x, x ^ (m + 2) ∂gaussianReal 0 1) = ((m : ℝ) + 1) * ∫ x, x ^ m ∂gaussianReal 0 1 := by
  have h := stein_gaussianReal 1 (f := fun x : ℝ => x ^ (m + 1))
    (f' := fun x => ((m : ℝ) + 1) * x ^ m)
    (fun x => by simpa using hasDerivAt_pow (m + 1) x) (C := (m : ℝ) + 1) (q := m + 1)
    (fun x => by
      rw [abs_pow]
      calc
        |x| ^ (m + 1) ≤ (1 + |x|) ^ (m + 1) := by gcongr; linarith
        _ ≤ ((m : ℝ) + 1) * (1 + |x|) ^ (m + 1) := by
          nth_rw 1 [← one_mul ((1 + |x|) ^ (m + 1))]
          gcongr
          linarith [Nat.cast_nonneg (α := ℝ) m])
    (fun x => by
      rw [abs_mul, abs_of_nonneg (by positivity : 0 ≤ (m : ℝ) + 1), abs_pow]
      gcongr
      calc
        |x| ^ m ≤ (1 + |x|) ^ m := by gcongr; linarith
        _ ≤ (1 + |x|) ^ (m + 1) := pow_le_pow_right₀ (by linarith [abs_nonneg x]) (Nat.le_succ m))
  simpa only [← pow_succ', NNReal.coe_one, one_mul, integral_const_mul] using h

/-- The centering constant is the exact even Gaussian moment. -/
lemma standard_gaussian_even_moment (r : ℕ) :
    (∫ x, x ^ (2 * r) ∂gaussianReal 0 1) = (Nat.doubleFactorial (2 * r - 1) : ℝ) := by
  induction r with
  | zero => simp [Nat.doubleFactorial]
  | succ r ih =>
    rw [show 2 * (r + 1) = 2 * r + 2 by omega, standard_gaussian_pow_succ_succ, ih,
      show 2 * r + 2 - 1 = 2 * r + 1 by omega, Nat.doubleFactorial_add_one, Nat.cast_mul]
    norm_cast

/-- An even Gaussian power centered at its mean. -/
def centeredGaussianPower (r : ℕ) (z : ℝ) : ℝ :=
  z ^ (2 * r) - (Nat.doubleFactorial (2 * r - 1) : ℝ)

lemma integral_centeredGaussianPower (r : ℕ) :
    (∫ x, centeredGaussianPower r x ∂gaussianReal 0 1) = 0 := by
  have hi : Integrable (fun x : ℝ => x ^ (2 * r)) (gaussianReal 0 1) :=
    integrable_pow_of_mem_interior_integrableExpSet
      (by simp [integrableExpSet_fun_id_gaussianReal]) _
  rw [show (fun x => centeredGaussianPower r x) =
      (fun x : ℝ => x ^ (2 * r) - (Nat.doubleFactorial (2 * r - 1) : ℝ)) from rfl,
    integral_sub hi (integrable_const _), standard_gaussian_even_moment]
  simp

/-- Nonnegativity before centering improves the absolute moment bound to a factor of two. -/
lemma centeredGaussianPower_abs_moment (r p : ℕ) :
    Integrable (fun x => |centeredGaussianPower r x| ^ (2 * p)) (gaussianReal 0 1) ∧
    (∫ x, |centeredGaussianPower r x| ^ (2 * p) ∂gaussianReal 0 1) ≤
      2 * (Nat.doubleFactorial (4 * p * r - 1) : ℝ) := by
  let ν := gaussianReal 0 1
  let c : ℝ := Nat.doubleFactorial (2 * r - 1)
  let Y (x : ℝ) := x ^ (2 * r)
  have hpow (j : ℕ) : Integrable (fun x : ℝ => x ^ j) ν :=
    integrable_pow_of_mem_interior_integrableExpSet (by simp [ν, integrableExpSet_fun_id_gaussianReal]) j
  have hY : ∀ x, 0 ≤ Y x := fun x => (even_two_mul r).pow_nonneg x
  have hYp : Integrable (fun x => Y x ^ (2 * p)) ν := by
    simpa only [Y, ← pow_mul] using hpow ((2 * r) * (2 * p))
  have hYpval : (∫ x, Y x ^ (2 * p) ∂ν) = (Nat.doubleFactorial (4 * p * r - 1) : ℝ) := by
    have hmul : (2 * r) * (2 * p) = 2 * (2 * p * r) := by ring
    have hmul' : 2 * (2 * p * r) = 4 * p * r := by ring
    simpa only [Y, ν, ← pow_mul, hmul, hmul'] using standard_gaussian_even_moment (2 * p * r)
  have hc := (convexOn_pow (𝕜 := ℝ) (2 * p)).map_integral_le
    (continuous_pow _).continuousOn isClosed_Ici (ae_of_all ν hY) (hpow (2 * r)) hYp
  change (∫ x, Y x ∂ν) ^ (2 * p) ≤ ∫ x, Y x ^ (2 * p) ∂ν at hc
  have hc' : c ^ (2 * p) ≤ (Nat.doubleFactorial (4 * p * r - 1) : ℝ) := by
    rw [show (∫ x, Y x ∂ν) = c from standard_gaussian_even_moment r, hYpval] at hc
    exact hc
  have hbound (x : ℝ) : |centeredGaussianPower r x| ^ (2 * p) ≤ Y x ^ (2 * p) + c ^ (2 * p) := by
    have hmax : |Y x - c| ≤ max (Y x) c := by
      apply abs_le.mpr
      have h₁ := le_max_left (Y x) c
      have h₂ := le_max_right (Y x) c
      have hc₀ : 0 ≤ c := by positivity
      exact ⟨by linarith [hY x], by linarith⟩
    change |Y x - c| ^ (2 * p) ≤ _
    refine (pow_le_pow_left₀ (abs_nonneg _) hmax _).trans ?_
    rcases le_total (Y x) c with h | h
    · rw [max_eq_right h]
      exact le_add_of_nonneg_left (pow_nonneg (hY x) _)
    · rw [max_eq_left h]
      exact le_add_of_nonneg_right (by positivity)
  have hb := hYp.add (integrable_const (c ^ (2 * p)))
  have hInt : Integrable (fun x => |centeredGaussianPower r x| ^ (2 * p)) ν :=
    hb.mono' (by unfold centeredGaussianPower; fun_prop)
      (ae_of_all _ fun x => by
        change ‖|centeredGaussianPower r x| ^ (2 * p)‖ ≤ _
        rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (abs_nonneg _) _)]
        exact hbound x)
  refine ⟨hInt, ?_⟩
  calc
    _ ≤ ∫ x, Y x ^ (2 * p) + c ^ (2 * p) ∂ν := integral_mono hInt hb hbound
    _ = (Nat.doubleFactorial (4 * p * r - 1) : ℝ) + c ^ (2 * p) := by
      rw [integral_add hYp (integrable_const _), hYpval, integral_const]
      simp [ν]
    _ ≤ _ := by linarith

private lemma centeredGaussianPower_abs_moment_le_order (r p : ℕ) (hp : 0 < p) :
    (∫ x, |centeredGaussianPower r x| ^ (2 * p) ∂gaussianReal 0 1) ≤
      (p : ℝ) * (Nat.doubleFactorial (4 * p * r - 1) : ℝ) := by
  by_cases he : p = 1
  · subst p
    let Y (x : ℝ) := x ^ (2 * r)
    have hY : Measurable Y := measurable_id.pow_const _
    have h := variance_le_expectation_sq (μ := gaussianReal 0 1) hY.aestronglyMeasurable
    rw [variance_eq_integral hY.aemeasurable] at h
    change (∫ x, (Y x - ∫ y, Y y ∂gaussianReal 0 1)^2 ∂gaussianReal 0 1) ≤
      ∫ x, (Y x)^2 ∂gaussianReal 0 1 at h
    rw [show (∫ y, Y y ∂gaussianReal 0 1) = (Nat.doubleFactorial (2*r-1) : ℝ)
      from standard_gaussian_even_moment r] at h
    have hq : (∫ x, (Y x)^2 ∂gaussianReal 0 1) = (Nat.doubleFactorial (4*r-1) : ℝ) := by
      simpa only [Y, ← pow_mul, show (2*r)*2 = 2*(2*r) by ring,
        show 2*(2*r) = 4*r by ring] using standard_gaussian_even_moment (2*r)
    rw [hq] at h
    simpa only [centeredGaussianPower, Y, mul_one, Nat.cast_one, one_mul, sq_abs] using h
  · exact (centeredGaussianPower_abs_moment r p).2.trans
      (mul_le_mul_of_nonneg_right (by exact_mod_cast (show 2 ≤ p by omega)) (Nat.cast_nonneg _))

/-- Apply the shared centered iid mean estimate to one innovation column. -/
lemma centered_column_mean_moment {s : Fin K} (r p : ℕ) (hp : 0 < p) (hn : 0 < n) :
    let J (E : Fin n → Row K) := |avg (fun i => centeredGaussianPower r (E i s))| ^ (2*p)
    Integrable J (Limits.weightLaw n K) ∧
      (∫ E, J E ∂Limits.weightLaw n K) ≤
        (p : ℝ) ^ (2*p+1) * 2^(2*p) * (Nat.doubleFactorial (4*p*r-1) : ℝ) / (n : ℝ)^p := by
  let N := gaussianReal 0 1
  let f (u : Row K) := centeredGaussianPower r (u s)
  have hg : Measurable (centeredGaussianPower r) := by unfold centeredGaussianPower; fun_prop
  have hmp : MeasurePreserving (fun u : Row K => u s) (stdPi K) N :=
    measurePreserving_eval (fun _ : Fin K => N) s
  have hL : MemLp (centeredGaussianPower r) (↑(2*p : ℕ) : ℝ≥0∞) N := by
    apply (integrable_norm_rpow_iff hg.aestronglyMeasurable (by positivity) (by finiteness)).mp
    simpa only [Real.norm_eq_abs, ENNReal.toReal_natCast, Real.rpow_natCast] using
      (centeredGaussianPower_abs_moment r p).1
  have hm : (∫ u, f u ∂stdPi K) = 0 := by
    calc
      _ = ∫ z, centeredGaussianPower r z ∂N := by
        rw [← hmp.map_eq]
        exact (integral_map hmp.measurable.aemeasurable hg.aestronglyMeasurable).symm
      _ = _ := integral_centeredGaussianPower r
  have hfL : MemLp f (↑(2*p : ℕ) : ℝ≥0∞) (stdPi K) := hL.comp_measurePreserving hmp
  obtain ⟨hi,hb⟩ := Rate.iid_mean_even_moment (stdPi K) hp hn hfL
  have hmoment : (∫ u, |f u| ^ (2*p) ∂stdPi K) ≤
      (p : ℝ) * (Nat.doubleFactorial (4*p*r-1) : ℝ) := by
    calc
      _ = ∫ z, |centeredGaussianPower r z| ^ (2*p) ∂N := by
        rw [← hmp.map_eq]
        exact (integral_map hmp.measurable.aemeasurable (hg.abs.pow_const _).aestronglyMeasurable).symm
      _ ≤ _ := centeredGaussianPower_abs_moment_le_order r p hp
  rw [hm] at hi hb
  simp only [sub_zero] at hi hb
  refine ⟨hi, hb.trans ?_⟩
  refine (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hmoment (by positivity))
    (by positivity)).trans_eq ?_
  congr 1
  rw [mul_pow, pow_succ]
  ring

lemma innovation_moment_tail {s r : ℕ} (hs : s < K) (_hr : 0 < r) (hn : 0 < n) (p : ℕ) :
    Limits.weightLaw n K {E | (Nat.doubleFactorial (2 * r - 1) : ℝ) + 1 <
      mom (2 * r) (GenX.colOf E s)} ≤
    (if p = 0 then 1 else (p : ℝ≥0∞) ^ (2 * p + 1) * 2 ^ (2 * p) *
      (Nat.doubleFactorial (4 * p * r - 1) : ℝ≥0∞)) / (n : ℝ≥0∞) ^ p := by
  rcases Nat.eq_zero_or_pos p with rfl | hp
  · simpa using (prob_le_one (μ := Limits.weightLaw n K) (s := {E |
      (Nat.doubleFactorial (2 * r - 1) : ℝ) + 1 < mom (2 * r) (GenX.colOf E s)}))
  rw [if_neg hp.ne']
  let a : Fin K := ⟨s, hs⟩
  let ν := Limits.weightLaw n K
  let c : ℝ := Nat.doubleFactorial (2 * r - 1)
  let J (E : Fin n → Row K) : ℝ := |avg (fun j => centeredGaussianPower r (E j a))| ^ (2 * p)
  let D : ℝ := (p : ℝ) ^ (2 * p + 1) * 2 ^ (2 * p) *
    (Nat.doubleFactorial (4 * p * r - 1) : ℝ)
  have hnR : 0 < (n : ℝ) := by exact_mod_cast hn
  have hJ : Measurable J := by unfold J avg centeredGaussianPower; fun_prop
  have hJ0 (E) : 0 ≤ J E := (even_two_mul p).pow_nonneg _
  obtain ⟨hi, hbound⟩ := centered_column_mean_moment (s := a) r p hp hn
  have hsub : {E : Fin n → Row K | c + 1 < mom (2 * r) (GenX.colOf E s)} ⊆
      {E | (1 : ℝ≥0∞) ≤ ENNReal.ofReal (J E)} := by
    intro E hE
    change c + 1 < mom (2 * r) (GenX.colOf E s) at hE
    have hcol (j : Fin n) : GenX.colOf E s j = E j a := by simp [GenX.colOf, hs, a]
    have hS : (c + 1) * (n : ℝ) < ∑ j, (E j a) ^ (2 * r) :=
      (lt_div_iff₀ hnR).mp (by simpa only [mom, hcol, (even_two_mul r).pow_abs] using hE)
    have hcent : (n : ℝ) ≤ ∑ j, centeredGaussianPower r (E j a) := by
      simp only [centeredGaussianPower, Finset.sum_sub_distrib, Finset.sum_const,
        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      change (n : ℝ) ≤ _ - (n : ℝ) * c
      linarith
    change (1 : ℝ≥0∞) ≤ ENNReal.ofReal (J E)
    rw [← ENNReal.ofReal_one]
    refine ENNReal.ofReal_le_ofReal (one_le_pow₀ ?_)
    exact ((le_div_iff₀ hnR).2 (by simpa only [one_mul] using hcent)).trans (le_abs_self _)
  have hM := meas_ge_le_lintegral_div (μ := ν) (ENNReal.measurable_ofReal.comp hJ).aemeasurable
    (ε := 1) one_ne_zero ENNReal.one_ne_top
  have hD : ENNReal.ofReal D = (p : ℝ≥0∞) ^ (2 * p + 1) * 2 ^ (2 * p) *
      (Nat.doubleFactorial (4 * p * r - 1) : ℝ≥0∞) := by
    unfold D
    rw [ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_mul (by positivity)]
    simp [ENNReal.ofReal_pow, Nat.cast_nonneg]
  calc
    _ ≤ ∫⁻ E, ENNReal.ofReal (J E) ∂ν := by
      refine (measure_mono hsub).trans ?_
      simpa only [div_one, Function.comp_def] using hM
    _ ≤ ENNReal.ofReal (D / (n : ℝ)^p) := by
      rw [← ofReal_integral_eq_lintegral_ofReal hi (ae_of_all _ hJ0)]
      exact ENNReal.ofReal_le_ofReal hbound
    _ = _ := by rw [Rate.ofReal_div_pow _ hn.ne', hD]

end TensorEngine.Programs.RankFree
