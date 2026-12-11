-- owner: S-G5rf
import Mathlib.Analysis.Convex.Integral
import Mathlib.Analysis.Convex.Mul
import TensorEngine.Proofs.RankFree.AnswerDefs
import TensorEngine.Proofs.Programs.Rate.Fast
import TensorEngine.Proofs.RankFree.InnovationProd
import Mathlib.Probability.Moments.MGFAnalytic
import TensorEngine.Proofs.Programs.Stein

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

/-- The centering constant in T2.1 is the exact even Gaussian moment. -/
lemma standard_gaussian_even_moment (r : ℕ) :
    (∫ x, x ^ (2 * r) ∂gaussianReal 0 1) = (Nat.doubleFactorial (2 * r - 1) : ℝ) := by
  induction r with
  | zero => simp [Nat.doubleFactorial]
  | succ r ih =>
    rw [show 2 * (r + 1) = 2 * r + 2 by omega, standard_gaussian_pow_succ_succ, ih,
      show 2 * r + 2 - 1 = 2 * r + 1 by omega, Nat.doubleFactorial_add_one, Nat.cast_mul]
    norm_cast

/-- The polynomial summand in the T2.1 sample average, centered at its mean. -/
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

/-- Each fixed innovation column is an independent standard Gaussian sample. -/
lemma centered_column_moment {s : Fin K} (r p : ℕ) (hp : 0 < p) :
    let S := fun E : Fin n → Row K => ∑ j, centeredGaussianPower r (E j s)
    Integrable (fun E => S E ^ (2 * p)) (Limits.weightLaw n K) ∧
      (∫ E, S E ^ (2 * p) ∂Limits.weightLaw n K) ≤
        (n : ℝ) ^ p * (p : ℝ) ^ (2 * p + 1) * 2 ^ (2 * p) *
          (Nat.doubleFactorial (4 * p * r - 1) : ℝ) := by
  let Y (j : Fin n) (E : Fin n → Row K) := centeredGaussianPower r (E j s)
  let ν := Limits.weightLaw n K
  let N := gaussianReal 0 1
  let C : ℝ := Nat.doubleFactorial (4 * p * r - 1)
  have hmp (j : Fin n) : MeasurePreserving (fun E : Fin n → Row K => E j s) ν N :=
    (measurePreserving_eval (fun _ : Fin K => N) s).comp
      (measurePreserving_eval (fun _ : Fin n => stdPi K) j)
  have hg : Measurable (centeredGaussianPower r) := by unfold centeredGaussianPower; fun_prop
  have hm (j : Fin n) : Measurable (Y j) := hg.comp (hmp j).measurable
  have hI : iIndepFun Y ν :=
    iIndepFun_pi (X := fun _ (u : Row K) => centeredGaussianPower r (u s)) fun _ =>
      (hg.comp (measurable_pi_apply s)).aemeasurable
  have hMean (j : Fin n) : (∫ E, Y j E ∂ν) = 0 := by
    change (∫ E, centeredGaussianPower r (E j s) ∂ν) = _
    calc
      _ = ∫ z, centeredGaussianPower r z ∂N := by
        rw [← (hmp j).map_eq]
        exact (integral_map (hmp j).measurable.aemeasurable hg.aestronglyMeasurable).symm
      _ = _ := integral_centeredGaussianPower r
  obtain ⟨hi, hb⟩ := centeredGaussianPower_abs_moment r p
  have hi' (j : Fin n) : Integrable (fun E => |Y j E| ^ (2 * p)) ν :=
    (hmp j).integrable_comp_of_integrable hi
  have hb' (j : Fin n) : (∫ E, |Y j E| ^ (2 * p) ∂ν) ≤ 2 * C := by
    change (∫ E, |centeredGaussianPower r (E j s)| ^ (2 * p) ∂ν) ≤ _
    calc
      _ = ∫ z, |centeredGaussianPower r z| ^ (2 * p) ∂N := by
        rw [← (hmp j).map_eq]
        exact (integral_map (hmp j).measurable.aemeasurable (hg.abs.pow_const _).aestronglyMeasurable).symm
      _ ≤ _ := hb
  have hd : 0 < 2 * p := by omega
  change Integrable (fun E => (∑ j, Y j E) ^ (2 * p)) ν ∧ _
  refine ⟨?_, ?_⟩
  · simp only [Fintype.sum_pow]
    exact integrable_finsetSum _ fun f _ => tuple_integrable hm hi' hd f
  · exact (integral_centered_sum_le hI hm hMean hp (by positivity) hi' hb').trans (by
      push_cast
      have hfour : (4 : ℝ) ≤ 2 ^ (2 * p) := by
        calc
          (4 : ℝ) = 2 ^ 2 := by norm_num
          _ ≤ _ := pow_le_pow_right₀ (by norm_num) (by omega : 2 ≤ 2 * p)
      change (n : ℝ) ^ p * (p : ℝ) ^ (2 * p) * (2 * p * (2 * C)) ≤ _
      calc
        _ = (n : ℝ) ^ p * (p : ℝ) ^ (2 * p + 1) * 4 * C := by rw [pow_succ]; ring
        _ ≤ _ := by gcongr)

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
  let J (E : Fin n → Row K) : ℝ := (∑ j, centeredGaussianPower r (E j a)) ^ (2 * p)
  let D : ℝ := (p : ℝ) ^ (2 * p + 1) * 2 ^ (2 * p) *
    (Nat.doubleFactorial (4 * p * r - 1) : ℝ)
  have hnR : 0 < (n : ℝ) := by exact_mod_cast hn
  have hJ : Measurable J := by unfold J centeredGaussianPower; fun_prop
  have hJ0 (E) : 0 ≤ J E := (even_two_mul p).pow_nonneg _
  obtain ⟨hi, hbound⟩ := centered_column_moment (n := n) (s := a) r p hp
  have hsub : {E : Fin n → Row K | c + 1 < mom (2 * r) (GenX.colOf E s)} ⊆
      {E | (n : ℝ≥0∞) ^ (2 * p) ≤ ENNReal.ofReal (J E)} := by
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
    change (n : ℝ≥0∞) ^ (2 * p) ≤ ENNReal.ofReal (J E)
    rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_pow hnR.le]
    exact ENNReal.ofReal_le_ofReal (pow_le_pow_left₀ hnR.le hcent _)
  have hM := meas_ge_le_lintegral_div (μ := ν) (ENNReal.measurable_ofReal.comp hJ).aemeasurable
    (ε := (n : ℝ≥0∞) ^ (2 * p)) (by positivity) (by finiteness)
  have hD : ENNReal.ofReal D = (p : ℝ≥0∞) ^ (2 * p + 1) * 2 ^ (2 * p) *
      (Nat.doubleFactorial (4 * p * r - 1) : ℝ≥0∞) := by
    unfold D
    rw [ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_mul (by positivity)]
    simp [ENNReal.ofReal_pow, Nat.cast_nonneg]
  calc
    _ ≤ (∫⁻ E, ENNReal.ofReal (J E) ∂ν) / (n : ℝ≥0∞) ^ (2 * p) := (measure_mono hsub).trans hM
    _ ≤ ENNReal.ofReal ((n : ℝ) ^ p * D) / (n : ℝ≥0∞) ^ (2 * p) := by
      rw [← ofReal_integral_eq_lintegral_ofReal hi (ae_of_all _ hJ0)]
      exact ENNReal.div_le_div_right (ENNReal.ofReal_le_ofReal (by dsimp [D]; simpa [mul_assoc] using hbound)) _
    _ = ENNReal.ofReal D / (n : ℝ≥0∞) ^ p := by
      rw [← Rate.ofReal_div_pow _ (by omega : n ≠ 0), ← Rate.ofReal_div_pow _ (by omega : n ≠ 0)]
      congr 1
      rw [two_mul, pow_add]
      field_simp
    _ = _ := by rw [hD]

end TensorEngine.Programs.RankFree
