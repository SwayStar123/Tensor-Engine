/- Measurable Gaussian row concentration from the product inequality (P76 Lemma 4.1, proof of (4.4), gap G5a).

   Let T be a random vector in ℝⁿ with standard Gaussian marginals whose law satisfies the product inequality (4.5)
   on Borel functions with values in [c, C], c > 0 (`ProdIneq`). At every order s, for Borel f_i with average moment
   (1/n)Σ E|f_i(N)|^(4s+4) ≤ M, P(|(1/n)Σ (f_i(T_i) − E f_i(N))| ≥ η) ≤ 𝒢(s, M, η)/nˢ with
   𝒢(s, M, η) = N_Gˢ + M + 2(32s/η²)^{2s}, N_G = max {1, ⌈(2M/η)^{4/(4s+3)}⌉} (`concentration_of_prodIneq`; P76
   takes s = 2). Proof as in P76: clip at B = n^{1/4} (cost M/nˢ by Markov, mean shift ≤ M n^{-(4s+3)/4} ≤ η/2 for
   n ≥ N_G), then Hoeffding's lemma and (4.5) make the clipped average sub-Gaussian with variance proxy 2B²/n, so each
   tail is ≤ e^{-η²√n/16}, and y^{2s}e^{-ay} ≤ (2s/a)^{2s} turns this into (32s/η²)^{2s}/nˢ. -/
import Mathlib.Probability.Moments.SubGaussian
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Analysis.InnerProductSpace.PiL2
import TensorEngine.Proofs.Limits.Clip

open MeasureTheory ProbabilityTheory Real
open scoped NNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Limits (clip abs_clip_le clip_of_abs_le abs_sub_clip_le)

variable {n : ℕ}

/-- The Gaussian product inequality (4.5) for the law μ of T, on Borel functions with values in [c, C], c > 0:
E Π h_i(T_i) ≤ Π (E h_i(N)²)^{1/2}. -/
def ProdIneq (μ : Measure (EuclideanSpace ℝ (Fin n))) : Prop :=
  ∀ h : Fin n → ℝ → ℝ, (∀ i, Measurable (h i)) → ∀ c C : ℝ, 0 < c → (∀ i x, c ≤ h i x ∧ h i x ≤ C) →
    ∫ T, ∏ i, h i (T i) ∂μ ≤ ∏ i, √(∫ x, h i x ^ 2 ∂gaussianReal 0 1)

/-- The width threshold (4.2) at order s: N_G(s, M, η) = max {1, ⌈(2M/η)^{4/(4s+3)}⌉}. -/
def concN (s : ℕ) (M η : ℝ) : ℕ := max 1 ⌈(2 * M / η) ^ ((4 : ℝ) / (4 * s + 3))⌉₊

/-- The concentration constant (4.3) at order s: 𝒢(s, M, η) = N_G^s + M + 2(32s/η²)^{2s}. -/
def concG (s : ℕ) (M η : ℝ) : ℝ := (concN s M η : ℝ) ^ s + M + 2 * (32 * s / η ^ 2) ^ (2 * s)

/-- The clipping error is at most |y|^(r+1)/B^r. -/
lemma abs_clip_sub_le {B : ℝ} (hB : 0 < B) (r : ℕ) (y : ℝ) : |clip B y - y| ≤ |y| ^ (r + 1) / B ^ r := by
  rcases le_or_gt |y| B with hy | hy
  · rw [clip_of_abs_le hy, sub_self, abs_zero]
    positivity
  · have h1 : |clip B y - y| ≤ |y| := by
      rw [abs_sub_comm]
      exact abs_sub_clip_le B y hB.le
    have h2 : |y| ≤ |y| ^ (r + 1) / B ^ r := by
      rw [le_div_iff₀ (by positivity), pow_succ, mul_comm (|y| ^ r)]
      exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hB.le hy.le r) (abs_nonneg y)
    exact h1.trans h2

/-- y^j e^{-ay} ≤ (j/a)^j for a > 0, y ≥ 0. -/
lemma pow_mul_exp_neg_le {a y : ℝ} (ha : 0 < a) (hy : 0 ≤ y) (j : ℕ) :
    y ^ j * exp (-(a * y)) ≤ (j / a) ^ j := by
  rcases Nat.eq_zero_or_pos j with rfl | hj
  · rw [pow_zero, pow_zero, one_mul]
    exact exp_le_one_iff.2 (by nlinarith)
  have hj0 : (j : ℝ) ≠ 0 := (Nat.cast_pos.2 hj).ne'
  have h1 : a * y / j ≤ exp (a * y / j) := by linarith [add_one_le_exp (a * y / j)]
  have h2 : (a * y / j) ^ j ≤ exp (a * y) := by
    calc (a * y / j) ^ j ≤ exp (a * y / j) ^ j := pow_le_pow_left₀ (by positivity) h1 j
      _ = exp (a * y) := by
        rw [← exp_nat_mul]
        congr 1
        field_simp
  rw [exp_neg, ← div_eq_mul_inv, div_le_iff₀ (exp_pos _)]
  calc y ^ j = (j / a) ^ j * (a * y / j) ^ j := by
        rw [← mul_pow]
        congr 1
        field_simp
    _ ≤ (j / a) ^ j * exp (a * y) := by gcongr

lemma concG_nonneg (s : ℕ) {M : ℝ} (hM : 0 ≤ M) (η : ℝ) : 0 ≤ concG s M η := by
  unfold concG
  positivity

variable {μ : Measure (EuclideanSpace ℝ (Fin n))} [IsProbabilityMeasure μ]

lemma measurable_coord (i : Fin n) : Measurable fun T : EuclideanSpace ℝ (Fin n) => T i :=
  (EuclideanSpace.proj (𝕜 := ℝ) i).continuous.measurable

/-- With (4.5), an average of centred tests bounded by B is sub-Gaussian with variance proxy 2B²/n. -/
lemma hasSubgaussianMGF_avg (hμ : ProdIneq μ) (hn : 0 < n) {B : ℝ} (hB : 0 ≤ B) {g : Fin n → ℝ → ℝ}
    (hg : ∀ i, Measurable (g i)) (hgB : ∀ i x, |g i x| ≤ B) :
    HasSubgaussianMGF (fun T => (n : ℝ)⁻¹ * ∑ i, (g i (T i) - ∫ x, g i x ∂gaussianReal 0 1))
      ⟨2 * B ^ 2 / n, by positivity⟩ μ := by
  set v := fun i => ∫ x, g i x ∂gaussianReal 0 1
  have hv : ∀ i, |v i| ≤ B := fun i => by
    simpa using norm_integral_le_of_norm_le_const (μ := gaussianReal 0 1) (C := B)
      (Filter.Eventually.of_forall fun x => (Real.norm_eq_abs _).trans_le (hgB i x))
  have hnr : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hmeas : Measurable fun T : EuclideanSpace ℝ (Fin n) => (n : ℝ)⁻¹ * ∑ i, (g i (T i) - v i) :=
    measurable_const.mul (Finset.measurable_sum _ fun i _ => ((hg i).comp (measurable_coord i)).sub_const _)
  have hbd : ∀ T : EuclideanSpace ℝ (Fin n), |(n : ℝ)⁻¹ * ∑ i, (g i (T i) - v i)| ≤ 2 * B := fun T => by
    rw [abs_mul, abs_inv, Nat.abs_cast, inv_mul_le_iff₀ hnr]
    calc |∑ i, (g i (T i) - v i)| ≤ ∑ i : Fin n, 2 * B :=
          (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ =>
            (abs_sub _ _).trans (by linarith [hgB i (T i), hv i]))
      _ = n * (2 * B) := by simp
  -- Hoeffding's lemma for each clipped test under N(0, 1)
  have hH : ∀ i (u : ℝ), mgf (fun x => g i x - v i) (gaussianReal 0 1) u ≤ exp (B ^ 2 * u ^ 2 / 2) := by
    intro i u
    have h := (hasSubgaussianMGF_of_mem_Icc (μ := gaussianReal 0 1) (hg i).aemeasurable (a := -B) (b := B)
      (Filter.Eventually.of_forall fun x => abs_le.mp (hgB i x))).mgf_le u
    have hc : (((‖B - -B‖₊ / 2) ^ 2 : ℝ≥0) : ℝ) = B ^ 2 := by
      simp only [NNReal.coe_pow, NNReal.coe_div, coe_nnnorm, Real.norm_eq_abs, sub_neg_eq_add, NNReal.coe_ofNat]
      rw [abs_of_nonneg (by linarith)]
      ring
    rwa [hc] at h
  refine ⟨fun t => ?_, fun t => ?_⟩
  · refine Integrable.of_bound (C := exp (|t| * (2 * B))) (hmeas.const_mul t).exp.aestronglyMeasurable
      (Filter.Eventually.of_forall fun T => ?_)
    rw [Real.norm_eq_abs, abs_of_pos (exp_pos _), exp_le_exp]
    refine (le_abs_self _).trans ?_
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left (hbd T) (abs_nonneg t)
  -- E Π e^{(t/n)(g_i − v_i)} ≤ Π (E e^{(2t/n)(g_i − v_i)})^{1/2} ≤ Π e^{B²t²/n²}
  have hexp : ∀ i x, |t / n * (g i x - v i)| ≤ |t / n| * (2 * B) := fun i x => by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left ((abs_sub _ _).trans (by linarith [hgB i x, hv i])) (abs_nonneg _)
  have hprod := hμ (fun i x => exp (t / n * (g i x - v i)))
    (fun i => (measurable_const.mul ((hg i).sub_const _)).exp) (exp (-(|t / n| * (2 * B))))
    (exp (|t / n| * (2 * B))) (exp_pos _) fun i x =>
      ⟨exp_le_exp.mpr (neg_le_of_abs_le (hexp i x)), exp_le_exp.mpr ((le_abs_self _).trans (hexp i x))⟩
  have hfac : ∀ i, √(∫ x, exp (t / n * (g i x - v i)) ^ 2 ∂gaussianReal 0 1) ≤ exp (B ^ 2 * t ^ 2 / n ^ 2) := by
    intro i
    have h2 : ∀ x, exp (t / n * (g i x - v i)) ^ 2 = exp (2 * t / n * (g i x - v i)) := fun x => by
      rw [← exp_nat_mul]
      ring_nf
    simp_rw [h2]
    calc _ ≤ √(exp (B ^ 2 * (2 * t / n) ^ 2 / 2)) := Real.sqrt_le_sqrt (hH i (2 * t / n))
      _ = exp (B ^ 2 * t ^ 2 / n ^ 2) := by
        rw [← exp_half]
        ring_nf
  show mgf _ μ t ≤ exp (2 * B ^ 2 / n * t ^ 2 / 2)
  calc mgf _ μ t = ∫ T, ∏ i, exp (t / n * (g i (T i) - v i)) ∂μ := by
        simp only [mgf, ← exp_sum, Finset.mul_sum]
        congr 1
        ext T
        congr 1
        refine Finset.sum_congr rfl fun i _ => by ring
    _ ≤ ∏ i : Fin n, exp (B ^ 2 * t ^ 2 / n ^ 2) :=
        hprod.trans (Finset.prod_le_prod₀ (fun _ _ => Real.sqrt_nonneg _) fun i _ => hfac i)
    _ = exp (2 * B ^ 2 / n * t ^ 2 / 2) := by
        rw [Finset.prod_const, Finset.card_univ, Fintype.card_fin, ← exp_nat_mul]
        congr 1
        field_simp

/-- P76 (4.4) from (4.5) at order s: for T with standard Gaussian marginals whose law satisfies the product inequality,
and Borel f_i with (1/n)Σ E|f_i(N)|^(4s+4) ≤ M, P(|(1/n)Σ (f_i(T_i) − E f_i(N))| ≥ η) ≤ 𝒢(s, M, η)/nˢ. -/
theorem concentration_of_prodIneq (hμ : ProdIneq μ) (hmarg : ∀ i, μ.map (fun T => T i) = gaussianReal 0 1)
    (s : ℕ) {f : Fin n → ℝ → ℝ} (hf : ∀ i, Measurable (f i))
    (hm : ∀ i, MemLp (f i) (4 * s + 4 : ℕ) (gaussianReal 0 1)) {M η : ℝ} (hη : 0 < η)
    (hM : (n : ℝ)⁻¹ * ∑ i, ∫ x, |f i x| ^ (4 * s + 4) ∂gaussianReal 0 1 ≤ M) :
    μ.real {T | η ≤ |(n : ℝ)⁻¹ * ∑ i, (f i (T i) - ∫ x, f i x ∂gaussianReal 0 1)|} ≤ concG s M η / n ^ s := by
  set γ := gaussianReal 0 1
  set m := fun i => ∫ x, f i x ∂γ
  have hI0 : 0 ≤ ∑ i, ∫ x, |f i x| ^ (4 * s + 4) ∂γ :=
    Finset.sum_nonneg fun i _ => integral_nonneg fun x => by positivity
  have hM0 : 0 ≤ M := (mul_nonneg (inv_nonneg.mpr (Nat.cast_nonneg n)) hI0).trans hM
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · have : {T : EuclideanSpace ℝ (Fin 0) | η ≤ |((0 : ℕ) : ℝ)⁻¹ * ∑ i, (f i (T i) - m i)|} = ∅ := by
      ext T
      simp [not_le.mpr hη]
    rw [this, measureReal_empty]
    exact div_nonneg (concG_nonneg s hM0 η) (by positivity)
  have hnr : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hI : ∀ i, Integrable (fun x => |f i x| ^ (4 * s + 4)) γ := fun i => by
    simpa using (hm i).integrable_norm_pow (by omega)
  have hInM : ∑ i, ∫ x, |f i x| ^ (4 * s + 4) ∂γ ≤ n * M := by rwa [inv_mul_le_iff₀ hnr] at hM
  have hG : (concN s M η : ℝ) ^ s + M + 2 * (32 * s / η ^ 2) ^ (2 * s) = concG s M η := rfl
  have hT0 : 0 ≤ 2 * (32 * s / η ^ 2) ^ (2 * s) := by positivity
  by_cases hsmall : n < concN s M η
  · -- small widths: N_Gˢ/nˢ ≥ 1
    refine measureReal_le_one.trans ?_
    rw [le_div_iff₀ (by positivity), one_mul, ← hG]
    have : (n : ℝ) ^ s ≤ (concN s M η : ℝ) ^ s := by gcongr
    linarith
  push Not at hsmall
  set B : ℝ := (n : ℝ) ^ ((1 : ℝ) / 4)
  have hB : 0 < B := rpow_pos_of_pos hnr _
  have hBpow : ∀ k : ℕ, B ^ k = (n : ℝ) ^ ((k : ℝ) / 4) := fun k => by
    rw [← rpow_mul_natCast hnr.le]
    ring_nf
  have hBm : B ^ (4 * s + 4) = (n : ℝ) ^ (s + 1) := by
    rw [hBpow, ← rpow_natCast]
    congr 1
    push_cast
    ring
  have hB2 : B ^ 2 = √n := by
    rw [hBpow, sqrt_eq_rpow]
    norm_num
  set g := fun i x => clip B (f i x)
  set v := fun i => ∫ x, g i x ∂γ
  have hg : ∀ i, Measurable (g i) := fun i => (measurable_const.max (measurable_const.min (hf i)))
  have hgB : ∀ i x, |g i x| ≤ B := fun i x => abs_clip_le hB.le _
  -- (4.6): P(some row is clipped) ≤ M/nˢ
  have hA1 : μ.real {T | ∃ i, B < |f i (T i)|} ≤ M / n ^ s := by
    have hrow : ∀ i, μ.real {T | B < |f i (T i)|} ≤ (∫ x, |f i x| ^ (4 * s + 4) ∂γ) / n ^ (s + 1) := fun i => by
      have hset : {T : EuclideanSpace ℝ (Fin n) | B < |f i (T i)|} =
          (fun T => T i) ⁻¹' {x | B < |f i x|} := rfl
      have hms : MeasurableSet {x | B < |f i x|} :=
        measurableSet_lt measurable_const (continuous_abs.measurable.comp (hf i))
      rw [hset, ← map_measureReal_apply (measurable_coord i) hms, hmarg i,
        le_div_iff₀ (by positivity), mul_comm, ← hBm]
      refine le_trans ?_ (mul_meas_ge_le_integral_of_nonneg (Filter.Eventually.of_forall fun x => by positivity)
        (hI i) (B ^ (4 * s + 4)))
      exact mul_le_mul_of_nonneg_left (measureReal_mono (fun x (hx : B < |f i x|) =>
        pow_le_pow_left₀ hB.le hx.le (4 * s + 4)) (measure_ne_top _ _)) (by positivity)
    calc μ.real {T | ∃ i, B < |f i (T i)|} = μ.real (⋃ i, {T | B < |f i (T i)|}) := by
          congr 1
          ext T
          simp
      _ ≤ ∑ i, μ.real {T | B < |f i (T i)|} := measureReal_iUnion_fintype_le _
      _ ≤ ∑ i, (∫ x, |f i x| ^ (4 * s + 4) ∂γ) / n ^ (s + 1) := Finset.sum_le_sum fun i _ => hrow i
      _ ≤ M / n ^ s := by
          rw [← Finset.sum_div, div_le_div_iff₀ (by positivity) (by positivity)]
          calc _ ≤ n * M * (n : ℝ) ^ s := by gcongr
            _ = M * n ^ (s + 1) := by ring
  -- (4.7): the clipping moves the average mean by ≤ M n^{-(4s+3)/4} ≤ η/2
  have hmean : |(n : ℝ)⁻¹ * ∑ i, (v i - m i)| ≤ η / 2 := by
    have hvi : ∀ i, |v i - m i| ≤ (∫ x, |f i x| ^ (4 * s + 4) ∂γ) / B ^ (4 * s + 3) := fun i => by
      have hfi : Integrable (f i) γ := (hm i).integrable (Nat.one_le_cast.2 (by omega))
      have hgi : Integrable (g i) γ := Integrable.of_bound (hg i).aestronglyMeasurable B
        (Filter.Eventually.of_forall fun x => (Real.norm_eq_abs _).trans_le (hgB i x))
      rw [← integral_sub hgi hfi, ← integral_div]
      refine (abs_integral_le_integral_abs).trans (integral_mono (hgi.sub hfi).abs ((hI i).div_const _)
        fun x => abs_clip_sub_le hB (4 * s + 3) _)
    have h43 : (0 : ℝ) < 4 * s + 3 := by positivity
    have hpow : 2 * M / η ≤ B ^ (4 * s + 3) := by
      have hc : (2 * M / η) ^ ((4 : ℝ) / (4 * s + 3)) ≤ n :=
        (Nat.le_ceil _).trans (by exact_mod_cast (le_max_right _ _).trans hsmall)
      calc 2 * M / η = ((2 * M / η) ^ ((4 : ℝ) / (4 * s + 3))) ^ ((4 * s + 3 : ℝ) / 4) := by
            rw [← rpow_mul (by positivity), show (4 : ℝ) / (4 * s + 3) * ((4 * s + 3) / 4) = 1 by field_simp,
              rpow_one]
        _ ≤ (n : ℝ) ^ ((4 * s + 3 : ℝ) / 4) := rpow_le_rpow (by positivity) hc (by positivity)
        _ = B ^ (4 * s + 3) := by
          rw [hBpow]
          push_cast
          rfl
    rw [abs_mul, abs_inv, Nat.abs_cast]
    calc (n : ℝ)⁻¹ * |∑ i, (v i - m i)| ≤ (n : ℝ)⁻¹ * ∑ i, (∫ x, |f i x| ^ (4 * s + 4) ∂γ) / B ^ (4 * s + 3) := by
          gcongr
          exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => hvi i)
      _ ≤ M / B ^ (4 * s + 3) := by
          rw [← Finset.sum_div, ← mul_div_assoc]
          gcongr
      _ ≤ η / 2 := by
          rw [div_le_div_iff₀ (by positivity) (by norm_num)]
          rw [div_le_iff₀ hη] at hpow
          linarith
  -- (4.8): each tail of the clipped average is ≤ e^{-η²√n/16} ≤ (32s/η²)^{2s}/nˢ
  have hsub := hasSubgaussianMGF_avg hμ hn hB.le hg hgB
  have htail : Real.exp (-(η / 2) ^ 2 / (2 * (2 * B ^ 2 / n))) ≤ (32 * s / η ^ 2) ^ (2 * s) / n ^ s := by
    have h := pow_mul_exp_neg_le (a := η ^ 2 / 16) (y := √n) (by positivity) (sqrt_nonneg _) (2 * s)
    have hsq : √(n : ℝ) ^ (2 * s) = n ^ s := by rw [pow_mul, sq_sqrt hnr.le]
    have h32 : ((2 * s : ℕ) : ℝ) / (η ^ 2 / 16) = 32 * s / η ^ 2 := by
      push_cast
      rw [div_div_eq_mul_div]
      ring
    rw [hsq, h32] at h
    rw [le_div_iff₀ (by positivity), mul_comm, hB2]
    convert h using 3
    have hs : 0 < √(n : ℝ) := sqrt_pos.mpr hnr
    field_simp
    rw [sq_sqrt hnr.le]
    ring
  have hup := hsub.measure_ge_le (ε := η / 2) (by positivity)
  have hlo := hsub.neg.measure_ge_le (ε := η / 2) (by positivity)
  -- the event lies in the union of the clipping event and the two tails
  set S := fun T : EuclideanSpace ℝ (Fin n) => (n : ℝ)⁻¹ * ∑ i, (g i (T i) - v i)
  have hsub_set : {T | η ≤ |(n : ℝ)⁻¹ * ∑ i, (f i (T i) - m i)|} ⊆
      ({T | ∃ i, B < |f i (T i)|} ∪ {T | η / 2 ≤ S T}) ∪ {T | η / 2 ≤ (-S) T} := by
    intro T hT
    by_cases hc : ∃ i, B < |f i (T i)|
    · exact Or.inl (Or.inl hc)
    push Not at hc
    have hsplit : (n : ℝ)⁻¹ * ∑ i, (f i (T i) - m i) = S T + (n : ℝ)⁻¹ * ∑ i, (v i - m i) := by
      simp only [S, ← mul_add, ← Finset.sum_add_distrib, g, clip_of_abs_le (hc _)]
      congr 1
      exact Finset.sum_congr rfl fun i _ => by ring
    simp only [Set.mem_ofPred_eq, hsplit] at hT
    have := abs_add_le (S T) ((n : ℝ)⁻¹ * ∑ i, (v i - m i))
    rcases le_abs'.mp (show η / 2 ≤ |S T| by linarith) with h | h
    · exact Or.inr (show η / 2 ≤ -S T by linarith)
    · exact Or.inl (Or.inr h)
  calc _ ≤ μ.real (({T | ∃ i, B < |f i (T i)|} ∪ {T | η / 2 ≤ S T}) ∪ {T | η / 2 ≤ (-S) T}) :=
        measureReal_mono hsub_set
    _ ≤ M / n ^ s + (32 * s / η ^ 2) ^ (2 * s) / n ^ s + (32 * s / η ^ 2) ^ (2 * s) / n ^ s :=
        (measureReal_union_le _ _).trans (add_le_add ((measureReal_union_le _ _).trans
          (add_le_add hA1 (hup.trans htail))) (hlo.trans htail))
    _ ≤ concG s M η / n ^ s := by
        rw [← hG, ← add_div, ← add_div, div_le_div_iff_of_pos_right (by positivity)]
        nlinarith [pow_nonneg (Nat.cast_nonneg (concN s M η) : (0 : ℝ) ≤ concN s M η) s]

end TensorEngine.Programs.Measurable
