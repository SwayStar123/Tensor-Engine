/- Norm lower bounds for the Positivity area (`Proofs/Positivity.lean`): the executed RMS / unit-L2 norms attain their
   gain's scale when the input is above eps, and at init (a gradient with uncorrelated coordinates) their backward maps
   lose only the radial share 1/n. Built on the exact identities of `Proofs/Norm.lean`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import TensorEngine.Proofs.Norm
import TensorEngine.Proofs.SumsBasic

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Positivity

open Ops

set_option linter.unusedSectionVars false

/-- a / (a + eps) ≥ 1/2 for 0 < a and 0 ≤ eps ≤ a. -/
lemma half_le_ratio {a eps : ℝ} (ha : 0 < a) (heps : 0 ≤ eps) (hle : eps ≤ a) : 1 / 2 ≤ a / (a + eps) := by
  rw [le_div_iff₀ (by linarith)]
  linarith

/-- RMSNorm with a gain bounded below (lo ≤ g_i²) and an input above eps: ms(out) ≥ lo / 2. -/
theorem rms_lower (n : ℕ) (eps lo : ℝ) (g x : Fin n → ℝ) (heps : 0 ≤ eps) (hms : 0 < meanSquare n x)
    (hle : eps ≤ meanSquare n x) (hlo : 0 ≤ lo) (hg : ∀ i, lo ≤ g i ^ 2) :
    lo / 2 ≤ meanSquare n (rmsnormGain eps g x) := by
  have h := rms_norm_output_nonuniform_identity_holds
  unfold rms_norm_output_nonuniform_identity at h
  have h3 := (h n eps lo lo g x heps hms).2.2.1 hg
  have hr := half_le_ratio hms heps hle
  nlinarith [mul_le_mul_of_nonneg_left hr hlo]

/-- a / (a + eps) ≥ min(1, a / eps) / 2 for 0 < a and 0 ≤ eps. -/
lemma half_min_le_ratio {a eps : ℝ} (ha : 0 < a) (heps : 0 ≤ eps) : min 1 (a / eps) / 2 ≤ a / (a + eps) := by
  rcases le_total eps a with hle | hle
  · exact le_trans (by linarith [min_le_left 1 (a / eps)]) (half_le_ratio ha heps hle)
  · have he : 0 < eps := lt_of_lt_of_le ha hle
    have h1 : min 1 (a / eps) ≤ a / eps := min_le_right _ _
    rw [div_le_div_iff₀ (by norm_num) (by linarith)]
    have h2 : a / eps * eps = a := div_mul_cancel₀ a he.ne'
    nlinarith [mul_le_mul_of_nonneg_right h1 he.le, mul_le_mul_of_nonneg_right h1 ha.le,
      div_nonneg ha.le he.le, min_le_left 1 (a / eps)]

/-- RMSNorm with a gain bounded below (lo ≤ g_i²), any eps ≥ 0: ms(out) ≥ (lo / 2) min(1, ms / eps). -/
theorem rms_lower_min (n : ℕ) (eps lo : ℝ) (g x : Fin n → ℝ) (heps : 0 ≤ eps) (hms : 0 < meanSquare n x)
    (hlo : 0 ≤ lo) (hg : ∀ i, lo ≤ g i ^ 2) :
    lo / 2 * min 1 (meanSquare n x / eps) ≤ meanSquare n (rmsnormGain eps g x) := by
  have h := rms_norm_output_nonuniform_identity_holds
  unfold rms_norm_output_nonuniform_identity at h
  have h3 := (h n eps lo lo g x heps hms).2.2.1 hg
  have hr := half_min_le_ratio hms heps
  nlinarith [mul_le_mul_of_nonneg_left hr hlo]

/-- t / (t + eps) ≥ 2 l t - l² t (t + eps) for t ≥ 0, eps ≥ 0 and every l (equality at l = 1 / (t + eps)). -/
lemma ratio_ge_tangent {t eps : ℝ} (ht : 0 ≤ t) (heps : 0 ≤ eps) (l : ℝ) :
    2 * l * t - l ^ 2 * (t ^ 2 + eps * t) ≤ t / (t + eps) := by
  rcases ht.eq_or_lt with h0 | hpos
  · subst h0
    simp
  · rw [le_div_iff₀ (by linarith)]
    nlinarith [mul_nonneg hpos.le (sq_nonneg (1 - l * (t + eps)))]

/-- The moment form: for a random input, lo m² ≤ (M + eps m) E ms(out) with m = E ms(x), M = E ms(x)². -/
theorem rms_lower_moment {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (n : ℕ) (eps lo : ℝ) (g : Fin n → ℝ) (X : Ω → Fin n → ℝ) (heps : 0 ≤ eps) (hlo : 0 ≤ lo)
    (hg : ∀ i, lo ≤ g i ^ 2) (hm : Integrable (fun ω => meanSquare n (X ω)))
    (hM : Integrable (fun ω => meanSquare n (X ω) ^ 2))
    (hout : Integrable (fun ω => meanSquare n (rmsnormGain eps g (X ω)))) :
    lo * (∫ ω, meanSquare n (X ω)) ^ 2
      ≤ ((∫ ω, meanSquare n (X ω) ^ 2) + eps * ∫ ω, meanSquare n (X ω))
        * ∫ ω, meanSquare n (rmsnormGain eps g (X ω)) := by
  have h := rms_norm_output_nonuniform_identity_holds
  unfold rms_norm_output_nonuniform_identity at h
  set m := ∫ ω, meanSquare n (X ω)
  set M := ∫ ω, meanSquare n (X ω) ^ 2
  set E := ∫ ω, meanSquare n (rmsnormGain eps g (X ω))
  -- pointwise: ms(out) ≥ lo (2 l t - l² (t² + eps t)), t = ms(x)
  have hpt : ∀ l ω, lo * (2 * l * meanSquare n (X ω) - l ^ 2 * (meanSquare n (X ω) ^ 2
      + eps * meanSquare n (X ω))) ≤ meanSquare n (rmsnormGain eps g (X ω)) := by
    intro l ω
    have ht := meanSquare_nonneg n (X ω)
    have htan := mul_le_mul_of_nonneg_left (ratio_ge_tangent ht heps l) hlo
    rcases ht.eq_or_lt with h0 | hpos
    · rw [← h0]
      have hz : lo * (2 * l * 0 - l ^ 2 * (0 ^ 2 + eps * 0)) = 0 := by ring
      linarith [meanSquare_nonneg n (rmsnormGain eps g (X ω))]
    · linarith [(h n eps lo lo g (X ω) heps hpos).2.2.1 hg]
  have hint : ∀ l, lo * (2 * l * m - l ^ 2 * (M + eps * m)) ≤ E := by
    intro l
    have h1 : Integrable (fun ω => lo * (2 * l) * meanSquare n (X ω)) := hm.const_mul _
    have h2 : Integrable (fun ω => lo * l ^ 2 * meanSquare n (X ω) ^ 2) := hM.const_mul _
    have h3 : Integrable (fun ω => lo * l ^ 2 * eps * meanSquare n (X ω)) := hm.const_mul _
    have h12 : Integrable (fun ω => lo * (2 * l) * meanSquare n (X ω) - lo * l ^ 2 * meanSquare n (X ω) ^ 2) :=
      h1.sub h2
    have hI : Integrable (fun ω => lo * (2 * l) * meanSquare n (X ω)
        - lo * l ^ 2 * meanSquare n (X ω) ^ 2 - lo * l ^ 2 * eps * meanSquare n (X ω)) := h12.sub h3
    have hle := integral_mono hI hout fun ω => by
      have := hpt l ω
      linarith
    rw [integral_sub h12 h3, integral_sub h1 h2, integral_const_mul, integral_const_mul,
      integral_const_mul] at hle
    have hcalc : lo * (2 * l) * m - lo * l ^ 2 * M - lo * l ^ 2 * eps * m
        = lo * (2 * l * m - l ^ 2 * (M + eps * m)) := by ring
    linarith
  have hm0 : 0 ≤ m := integral_nonneg fun ω => meanSquare_nonneg n (X ω)
  have hM0 : 0 ≤ M := integral_nonneg fun ω => sq_nonneg _
  have hK : 0 ≤ M + eps * m := by positivity
  rcases hK.eq_or_lt with hK0 | hKpos
  · -- M + eps m = 0: 2 l lo m ≤ E for every l forces lo m = 0
    have hlm : lo * m = 0 := by
      by_contra hne
      have hp : 0 < lo * m := lt_of_le_of_ne (mul_nonneg hlo hm0) (Ne.symm hne)
      have := hint ((|E| + 1) / (2 * (lo * m)))
      rw [← hK0] at this
      have hx : lo * (2 * ((|E| + 1) / (2 * (lo * m))) * m) = |E| + 1 := by
        have hlo' : lo ≠ 0 := left_ne_zero_of_mul hp.ne'
        have hm' : m ≠ 0 := right_ne_zero_of_mul hp.ne'
        field_simp
      nlinarith [le_abs_self E, hx]
    rw [← hK0]
    nlinarith [hlm]
  · have := hint (m / (M + eps * m))
    have hx : lo * (2 * (m / (M + eps * m)) * m - (m / (M + eps * m)) ^ 2 * (M + eps * m))
        = lo * m ^ 2 / (M + eps * m) := by field_simp; ring
    rw [hx, div_le_iff₀ hKpos] at this
    linarith

/-- Jensen for 1 / (t + eps): 1 ≤ (E ms(x) + eps) E[1 / (ms(x) + eps)] (eps > 0). -/
theorem inv_moment_jensen {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (n : ℕ) (eps : ℝ) (X : Ω → Fin n → ℝ) (heps : 0 < eps) (hm : Integrable (fun ω => meanSquare n (X ω)))
    (hinv : Integrable (fun ω => 1 / (meanSquare n (X ω) + eps))) :
    1 ≤ ((∫ ω, meanSquare n (X ω)) + eps) * ∫ ω, 1 / (meanSquare n (X ω) + eps) := by
  set a := (∫ ω, meanSquare n (X ω)) + eps
  have ha : 0 < a := by
    have hm0 : 0 ≤ ∫ ω, meanSquare n (X ω) := integral_nonneg fun ω => meanSquare_nonneg n (X ω)
    linarith
  -- the tangent at a: 1 / y ≥ 2 / a - y / a²
  have hpt : ∀ ω, 2 / a - (meanSquare n (X ω) + eps) / a ^ 2 ≤ 1 / (meanSquare n (X ω) + eps) := by
    intro ω
    have hy : 0 < meanSquare n (X ω) + eps := by linarith [meanSquare_nonneg n (X ω)]
    have hd : 1 / (meanSquare n (X ω) + eps) - (2 / a - (meanSquare n (X ω) + eps) / a ^ 2)
        = (meanSquare n (X ω) + eps - a) ^ 2 / (a ^ 2 * (meanSquare n (X ω) + eps)) := by
      field_simp
      ring
    have : 0 ≤ (meanSquare n (X ω) + eps - a) ^ 2 / (a ^ 2 * (meanSquare n (X ω) + eps)) := by positivity
    linarith
  have hadd : Integrable (fun ω => meanSquare n (X ω) + eps) := hm.add (integrable_const eps)
  have hy : Integrable (fun ω => (meanSquare n (X ω) + eps) / a ^ 2) := hadd.div_const _
  have hI : Integrable (fun ω => 2 / a - (meanSquare n (X ω) + eps) / a ^ 2) := (integrable_const _).sub hy
  have hle := integral_mono hI hinv hpt
  rw [integral_sub (integrable_const _) hy, integral_const, integral_div, integral_add hm (integrable_const eps),
    integral_const] at hle
  simp only [probReal_univ, one_smul] at hle
  have hval : 2 / a - a / a ^ 2 = 1 / a := by field_simp; ring
  rw [hval, div_le_iff₀ ha] at hle
  linarith

lemma pos_of_sumSq_pos {n : ℕ} {x : Fin n → ℝ} (hS : 0 < sumSq n x) : 0 < n := by
  rcases Nat.eq_zero_or_pos n with h | h
  · subst h
    simp [sumSq_eq] at hS
  · exact h

/-- Unit-L2 norm with a gain bounded below and S = Σ x² ≥ eps: Σ out² ≥ lo / 2 and ms(out) ≥ lo / (2 n). -/
theorem l2_lower (n : ℕ) (eps lo : ℝ) (g x : Fin n → ℝ) (heps : 0 ≤ eps) (hS : 0 < sumSq n x)
    (hle : eps ≤ sumSq n x) (hlo : 0 ≤ lo) (hg : ∀ i, lo ≤ g i ^ 2) :
    lo / 2 ≤ ∑ i, (l2normGain eps g x i) ^ 2 ∧ lo / (2 * n) ≤ meanSquare n (l2normGain eps g x) := by
  have hD : 0 < sumSq n x + eps := by linarith
  have hR : Real.sqrt (∑ j, x j ^ 2 + eps) ^ 2 = ∑ j, x j ^ 2 + eps :=
    Real.sq_sqrt (by rw [← sumSq_eq]; linarith)
  have key : ∀ i, (l2normGain eps g x i) ^ 2 = g i ^ 2 * x i ^ 2 / (sumSq n x + eps) := by
    intro i
    rw [l2normGain_apply, mul_pow, div_pow, hR, sumSq_eq]
    ring
  have hsum : lo * sumSq n x ≤ ∑ i, g i ^ 2 * x i ^ 2 := by
    rw [sumSq_eq, Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (hg i) (sq_nonneg _)
  have htot : lo / 2 ≤ ∑ i, (l2normGain eps g x i) ^ 2 := by
    simp_rw [key]
    rw [← Finset.sum_div, le_div_iff₀ hD]
    nlinarith [mul_le_mul_of_nonneg_left hle hlo]
  refine ⟨htot, ?_⟩
  have hn : (0 : ℝ) < n := by exact_mod_cast pos_of_sumSq_pos hS
  rw [meanSquare_eq, show lo / (2 * n) = (lo / 2) / n by ring]
  exact div_le_div_of_nonneg_right htot hn.le

/-- The integral of the backward identities' common form: for u with pairwise uncorrelated L² coordinates of second
    moment s² and fixed x, y, E[ms(u) / D - (Σ_j u_j x_j)² c - (Σ_j u_j y_j)² d] = s² / D - s² (Σ x²) c - s² (Σ y²) d. -/
lemma integral_vjp_form {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (n : ℕ) (D c d s : ℝ) (x y : Fin n → ℝ) (u : Fin n → Ω → ℝ) (hn : 0 < n) (hL2 : ∀ j, MemLp (u j) 2)
    (horth : ∀ i j, i ≠ j → ∫ ω, u i ω * u j ω = 0) (hvar : ∀ j, ∫ ω, (u j ω) ^ 2 = s ^ 2)
    (F : Ω → ℝ) (hF : ∀ ω, F ω = meanSquare n (fun j => u j ω) / D - (∑ j, u j ω * x j) ^ 2 * c
      - (∑ j, u j ω * y j) ^ 2 * d) :
    ∫ ω, F ω = s ^ 2 / D - s ^ 2 * (∑ j, x j ^ 2) * c - s ^ 2 * (∑ j, y j ^ 2) * d := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hms : ∀ ω, meanSquare n (fun j => u j ω) = (∑ j, (u j ω) ^ 2) / n := fun ω => meanSquare_eq n _
  have hI1 : Integrable (fun ω => meanSquare n (fun j => u j ω) / D) := by
    simp only [hms]
    exact ((integrable_finsetSum _ fun j _ => (hL2 j).integrable_sq).div_const _).div_const _
  have hI : ∀ (w : Fin n → ℝ) (e : ℝ), Integrable (fun ω => (∑ j, u j ω * w j) ^ 2 * e) := fun w e =>
    (memLp_finsetSum _ fun j _ => (hL2 j).mul_const (w j)).integrable_sq.mul_const e
  have h1 : ∫ ω, meanSquare n (fun j => u j ω) / D = s ^ 2 / D := by
    simp only [hms]
    rw [integral_div, integral_div, integral_finsetSum _ (fun j _ => (hL2 j).integrable_sq)]
    simp only [hvar, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  have h2 : ∀ (w : Fin n → ℝ) (e : ℝ), ∫ ω, (∑ j, u j ω * w j) ^ 2 * e = s ^ 2 * (∑ j, w j ^ 2) * e := fun w e => by
    rw [integral_mul_const, second_moment_weighted_uncorr s u w hL2 horth hvar]
  have hI2 : Integrable (fun ω => meanSquare n (fun j => u j ω) / D - (∑ j, u j ω * x j) ^ 2 * c) :=
    hI1.sub (hI x c)
  simp only [hF]
  rw [integral_sub hI2 (hI y d), integral_sub hI1 (hI x c), h1, h2, h2]

/-- r (2 - r) ≤ 1. -/
lemma mul_two_sub_le_one (r : ℝ) : r * (2 - r) ≤ 1 := by nlinarith [sq_nonneg (1 - r)]

/-- RMSNorm backward at init: E[ms(dx)] = (1 - r (2 - r) / n) s² / (ms + eps), r = ms / (ms + eps). -/
theorem rms_backward_lower_init {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (n : ℕ) (eps s : ℝ) (x : Fin n → ℝ) (u : Fin n → Ω → ℝ) (hn : 0 < n) (heps : 0 ≤ eps)
    (hD : 0 < meanSquare n x + eps) (hL2 : ∀ j, MemLp (u j) 2)
    (horth : ∀ i j, i ≠ j → ∫ ω, u i ω * u j ω = 0) (hvar : ∀ j, ∫ ω, (u j ω) ^ 2 = s ^ 2) :
    ∫ ω, meanSquare n (rmsnormVjp eps (fun j => u j ω) x)
        = (1 - meanSquare n x / (meanSquare n x + eps) * (2 - meanSquare n x / (meanSquare n x + eps)) / n)
          * (s ^ 2 / (meanSquare n x + eps)) ∧
      (1 - 1 / (n : ℝ)) * (s ^ 2 / (meanSquare n x + eps))
        ≤ ∫ ω, meanSquare n (rmsnormVjp eps (fun j => u j ω) x) := by
  have h := rms_norm_backward_identity_holds
  unfold rms_norm_backward_identity at h
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hF : ∀ ω, meanSquare n (rmsnormVjp eps (fun j => u j ω) x)
      = meanSquare n (fun j => u j ω) / (meanSquare n x + eps) - (∑ j, u j ω * x j) ^ 2
        * ((2 - meanSquare n x / (meanSquare n x + eps)) / ((n : ℝ) ^ 2 * (meanSquare n x + eps) ^ 2)) := by
    intro ω
    rw [(h n eps (fun j => u j ω) x hn heps hD).1]
    ring
  have hint := integral_vjp_form n (meanSquare n x + eps)
    ((2 - meanSquare n x / (meanSquare n x + eps)) / ((n : ℝ) ^ 2 * (meanSquare n x + eps) ^ 2)) 0 s x 0 u hn hL2
    horth hvar (fun ω => meanSquare n (rmsnormVjp eps (fun j => u j ω) x)) fun ω => by rw [hF ω]; ring
  have hsx : ∑ j, x j ^ 2 = n * meanSquare n x := by
    rw [meanSquare_eq]
    field_simp
  have heq : ∫ ω, meanSquare n (rmsnormVjp eps (fun j => u j ω) x)
      = (1 - meanSquare n x / (meanSquare n x + eps) * (2 - meanSquare n x / (meanSquare n x + eps)) / n)
        * (s ^ 2 / (meanSquare n x + eps)) := by
    rw [hint, hsx]
    simp only [mul_zero, sub_zero]
    field_simp
  refine ⟨heq, ?_⟩
  rw [heq]
  have hq : 0 ≤ s ^ 2 / (meanSquare n x + eps) := div_nonneg (sq_nonneg _) hD.le
  refine mul_le_mul_of_nonneg_right ?_ hq
  have hr := mul_two_sub_le_one (meanSquare n x / (meanSquare n x + eps))
  have : meanSquare n x / (meanSquare n x + eps) * (2 - meanSquare n x / (meanSquare n x + eps)) / n
      ≤ 1 / n := div_le_div_of_nonneg_right hr hn'.le
  linarith

/-- Unit-L2 norm backward at init: E[ms(dx)] = (1 - r (2 - r) / n) s² / (S + eps), r = S / (S + eps). -/
theorem l2_backward_lower_init {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (n : ℕ) (eps s : ℝ) (x : Fin n → ℝ) (u : Fin n → Ω → ℝ) (hn : 0 < n) (heps : 0 ≤ eps)
    (hD : 0 < sumSq n x + eps) (hL2 : ∀ j, MemLp (u j) 2)
    (horth : ∀ i j, i ≠ j → ∫ ω, u i ω * u j ω = 0) (hvar : ∀ j, ∫ ω, (u j ω) ^ 2 = s ^ 2) :
    ∫ ω, meanSquare n (l2normVjp eps (fun j => u j ω) x)
        = (1 - sumSq n x / (sumSq n x + eps) * (2 - sumSq n x / (sumSq n x + eps)) / n)
          * (s ^ 2 / (sumSq n x + eps)) ∧
      (1 - 1 / (n : ℝ)) * (s ^ 2 / (sumSq n x + eps))
        ≤ ∫ ω, meanSquare n (l2normVjp eps (fun j => u j ω) x) := by
  have h := l2_norm_backward_identity_holds
  unfold l2_norm_backward_identity at h
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hF : ∀ ω, meanSquare n (l2normVjp eps (fun j => u j ω) x)
      = meanSquare n (fun j => u j ω) / (sumSq n x + eps) - (∑ j, u j ω * x j) ^ 2
        * ((2 - sumSq n x / (sumSq n x + eps)) / ((n : ℝ) * (sumSq n x + eps) ^ 2)) := by
    intro ω
    rw [(h n eps (fun j => u j ω) x hn heps hD).1]
    ring
  have hint := integral_vjp_form n (sumSq n x + eps)
    ((2 - sumSq n x / (sumSq n x + eps)) / ((n : ℝ) * (sumSq n x + eps) ^ 2)) 0 s x 0 u hn hL2 horth hvar
    (fun ω => meanSquare n (l2normVjp eps (fun j => u j ω) x)) fun ω => by rw [hF ω]; ring
  have heq : ∫ ω, meanSquare n (l2normVjp eps (fun j => u j ω) x)
      = (1 - sumSq n x / (sumSq n x + eps) * (2 - sumSq n x / (sumSq n x + eps)) / n)
        * (s ^ 2 / (sumSq n x + eps)) := by
    rw [hint, ← sumSq_eq]
    simp only [mul_zero, sub_zero]
    field_simp
  refine ⟨heq, ?_⟩
  rw [heq]
  have hq : 0 ≤ s ^ 2 / (sumSq n x + eps) := div_nonneg (sq_nonneg _) hD.le
  refine mul_le_mul_of_nonneg_right ?_ hq
  have hr := mul_two_sub_le_one (sumSq n x / (sumSq n x + eps))
  have : sumSq n x / (sumSq n x + eps) * (2 - sumSq n x / (sumSq n x + eps)) / n
      ≤ 1 / n := div_le_div_of_nonneg_right hr hn'.le
  linarith

/-- LayerNorm backward at init: E[ms(dx)] = (1 - (1 + r (2 - r)) / n) s² / (ms(z) + eps), z = centre x,
    r = ms(z) / (ms(z) + eps): centring loses the mean direction, the radial term the direction of z. -/
theorem layer_backward_lower_init {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (n : ℕ) (eps s : ℝ) (x : Fin n → ℝ) (u : Fin n → Ω → ℝ) (hn : 0 < n) (heps : 0 ≤ eps)
    (hD : 0 < meanSquare n (centre n x) + eps) (hL2 : ∀ j, MemLp (u j) 2)
    (horth : ∀ i j, i ≠ j → ∫ ω, u i ω * u j ω = 0) (hvar : ∀ j, ∫ ω, (u j ω) ^ 2 = s ^ 2) :
    ∫ ω, meanSquare n (layernormVjp eps (fun j => u j ω) x)
        = (1 - (1 + meanSquare n (centre n x) / (meanSquare n (centre n x) + eps)
                * (2 - meanSquare n (centre n x) / (meanSquare n (centre n x) + eps))) / n)
          * (s ^ 2 / (meanSquare n (centre n x) + eps)) ∧
      (1 - 2 / (n : ℝ)) * (s ^ 2 / (meanSquare n (centre n x) + eps))
        ≤ ∫ ω, meanSquare n (layernormVjp eps (fun j => u j ω) x) := by
  have h : ∀ ω, _ := fun ω => (layer_norm_backward_identity_holds n eps (fun j => u j ω) x hn heps hD).1
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  set m := meanSquare n (centre n x) with hm
  set R := m + eps with hR
  have hF : ∀ ω, meanSquare n (layernormVjp eps (fun j => u j ω) x)
      = meanSquare n (fun j => u j ω) / R - (∑ j, u j ω * centre n x j) ^ 2 * ((2 - m / R) / ((n : ℝ) ^ 2 * R ^ 2))
        - (∑ j, u j ω * 1) ^ 2 * (1 / ((n : ℝ) ^ 2 * R)) := by
    intro ω
    rw [h ω, meanSquare_eq n (centre n fun j => u j ω), sum_sq_centre,
      meanSquare_eq n (fun j => u j ω)]
    simp only [mul_one]
    field_simp
    ring
  have hint := integral_vjp_form n R ((2 - m / R) / ((n : ℝ) ^ 2 * R ^ 2)) (1 / ((n : ℝ) ^ 2 * R)) s (centre n x)
    (fun _ => 1) u hn hL2 horth hvar _ hF
  have hsz : ∑ j, centre n x j ^ 2 = n * m := by
    rw [hm, meanSquare_eq]
    field_simp
  have heq : ∫ ω, meanSquare n (layernormVjp eps (fun j => u j ω) x)
      = (1 - (1 + m / R * (2 - m / R)) / n) * (s ^ 2 / R) := by
    rw [hint, hsz]
    simp only [one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    field_simp
    ring
  refine ⟨heq, ?_⟩
  rw [heq]
  refine mul_le_mul_of_nonneg_right ?_ (div_nonneg (sq_nonneg _) hD.le)
  have := div_le_div_of_nonneg_right (show 1 + m / R * (2 - m / R) ≤ 2 by linarith [mul_two_sub_le_one (m / R)])
    hn'.le
  linarith

end TensorEngine.Positivity
