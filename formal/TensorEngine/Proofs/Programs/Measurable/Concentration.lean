/- Measurable Gaussian row concentration from the product inequality (P76 Lemma 4.1, proof of (4.4), gap G5a).

   Let T be a random vector in ℝⁿ with standard Gaussian marginals whose law satisfies the product inequality (4.5)
   on Borel functions with values in [c, C], c > 0 (`ProdIneq`). For Borel f_i with average twelfth moment
   (1/n)Σ E|f_i(N)|¹² ≤ M, P(|(1/n)Σ (f_i(T_i) − E f_i(N))| ≥ η) ≤ 𝒢(M, η)/n² with
   𝒢(M, η) = N_G² + M + 2(64/η²)⁴, N_G = max {1, ⌈(2M/η)^{4/11}⌉} (`concentration_of_prodIneq`). Proof as in P76:
   clip at B = n^{1/4} (cost M/n² by Markov, mean shift ≤ M n^{-11/4} ≤ η/2 for n ≥ N_G), then Hoeffding's lemma and
   (4.5) make the clipped average sub-Gaussian with variance proxy 2B²/n, so each tail is ≤ e^{-η²√n/16}, and
   y⁴e^{-ay} ≤ (4/a)⁴ turns this into (64/η²)⁴/n². -/
import Mathlib.Probability.Moments.SubGaussian
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Analysis.InnerProductSpace.PiL2

open MeasureTheory ProbabilityTheory Real
open scoped NNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

variable {n : ℕ}

/-- The Gaussian product inequality (4.5) for the law μ of T, on Borel functions with values in [c, C], c > 0:
E Π h_i(T_i) ≤ Π (E h_i(N)²)^{1/2}. -/
def ProdIneq (μ : Measure (EuclideanSpace ℝ (Fin n))) : Prop :=
  ∀ h : Fin n → ℝ → ℝ, (∀ i, Measurable (h i)) → ∀ c C : ℝ, 0 < c → (∀ i x, c ≤ h i x ∧ h i x ≤ C) →
    ∫ T, ∏ i, h i (T i) ∂μ ≤ ∏ i, √(∫ x, h i x ^ 2 ∂gaussianReal 0 1)

/-- The width threshold (4.2): N_G(M, η) = max {1, ⌈(2M/η)^{4/11}⌉}. -/
def concN (M η : ℝ) : ℕ := max 1 ⌈(2 * M / η) ^ ((4 : ℝ) / 11)⌉₊

/-- The concentration constant (4.3): 𝒢(M, η) = N_G² + M + 2(64/η²)⁴. -/
def concG (M η : ℝ) : ℝ := (concN M η : ℝ) ^ 2 + M + 2 * (64 / η ^ 2) ^ 4

/-- Clipping to [−B, B]. -/
def clip (B y : ℝ) : ℝ := max (-B) (min B y)

lemma abs_clip_le {B : ℝ} (hB : 0 ≤ B) (y : ℝ) : |clip B y| ≤ B :=
  abs_le.mpr ⟨le_max_left _ _, max_le (by linarith) (min_le_left _ _)⟩

lemma clip_eq {B y : ℝ} (hy : |y| ≤ B) : clip B y = y := by
  obtain ⟨h1, h2⟩ := abs_le.mp hy
  simp [clip, min_eq_right h2, max_eq_right h1]

/-- The clipping error is at most |y|¹²/B¹¹. -/
lemma abs_clip_sub_le {B : ℝ} (hB : 0 < B) (y : ℝ) : |clip B y - y| ≤ |y| ^ 12 / B ^ 11 := by
  rcases le_or_gt |y| B with hy | hy
  · rw [clip_eq hy, sub_self, abs_zero]
    positivity
  · have h1 : |clip B y - y| ≤ |y| := by
      rcases lt_abs.mp hy with h | h
      · rw [clip, min_eq_left h.le, max_eq_right (by linarith), abs_of_neg (by linarith),
          abs_of_pos (by linarith)]
        linarith
      · rw [clip, min_eq_right (by linarith), max_eq_left (by linarith), abs_of_pos (by linarith),
          abs_of_neg (by linarith)]
        linarith
    have h2 : |y| ≤ |y| ^ 12 / B ^ 11 := by
      rw [le_div_iff₀ (by positivity), show |y| ^ 12 = |y| * |y| ^ 11 by ring]
      exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hB.le hy.le 11) (abs_nonneg y)
    exact h1.trans h2

/-- y⁴e^{-ay} ≤ (4/a)⁴ for a > 0, y ≥ 0. -/
lemma pow_four_mul_exp_neg_le {a y : ℝ} (ha : 0 < a) (hy : 0 ≤ y) : y ^ 4 * exp (-(a * y)) ≤ (4 / a) ^ 4 := by
  have h1 : a * y / 4 ≤ exp (a * y / 4) := by linarith [add_one_le_exp (a * y / 4)]
  have h2 : (a * y / 4) ^ 4 ≤ exp (a * y) := by
    calc (a * y / 4) ^ 4 ≤ exp (a * y / 4) ^ 4 := pow_le_pow_left₀ (by positivity) h1 4
      _ = exp (a * y) := by
        rw [← exp_nat_mul]
        ring_nf
  rw [exp_neg, ← div_eq_mul_inv, div_le_iff₀ (exp_pos _)]
  calc y ^ 4 = (4 / a) ^ 4 * (a * y / 4) ^ 4 := by field_simp
    _ ≤ (4 / a) ^ 4 * exp (a * y) := by gcongr


variable {μ : Measure (EuclideanSpace ℝ (Fin n))} [IsProbabilityMeasure μ]

lemma measurable_coord (i : Fin n) : Measurable fun T : EuclideanSpace ℝ (Fin n) => T i :=
  (EuclideanSpace.proj (𝕜 := ℝ) i).continuous.measurable

omit [IsProbabilityMeasure μ] in
/-- A test of one coordinate integrates against its standard Gaussian marginal. -/
lemma integral_coord (hmarg : ∀ i, μ.map (fun T => T i) = gaussianReal 0 1) (i : Fin n) {g : ℝ → ℝ}
    (hg : Measurable g) : ∫ T, g (T i) ∂μ = ∫ x, g x ∂gaussianReal 0 1 := by
  rw [← hmarg i, integral_map (measurable_coord i).aemeasurable hg.aestronglyMeasurable]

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

/-- P76 (4.4) from (4.5): for T with standard Gaussian marginals whose law satisfies the product inequality, and Borel
f_i with (1/n)Σ E|f_i(N)|¹² ≤ M, P(|(1/n)Σ (f_i(T_i) − E f_i(N))| ≥ η) ≤ 𝒢(M, η)/n². -/
theorem concentration_of_prodIneq (hμ : ProdIneq μ) (hmarg : ∀ i, μ.map (fun T => T i) = gaussianReal 0 1)
    {f : Fin n → ℝ → ℝ} (hf : ∀ i, Measurable (f i)) (h12 : ∀ i, MemLp (f i) 12 (gaussianReal 0 1)) {M η : ℝ}
    (hη : 0 < η) (hM : (n : ℝ)⁻¹ * ∑ i, ∫ x, |f i x| ^ 12 ∂gaussianReal 0 1 ≤ M) :
    μ.real {T | η ≤ |(n : ℝ)⁻¹ * ∑ i, (f i (T i) - ∫ x, f i x ∂gaussianReal 0 1)|} ≤ concG M η / n ^ 2 := by
  set γ := gaussianReal 0 1
  set m := fun i => ∫ x, f i x ∂γ
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · have : {T : EuclideanSpace ℝ (Fin 0) | η ≤ |((0 : ℕ) : ℝ)⁻¹ * ∑ i, (f i (T i) - m i)|} = ∅ := by
      ext T
      simp [not_le.mpr hη]
    rw [this, measureReal_empty]
    simp
  have hnr : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hI : ∀ i, Integrable (fun x => |f i x| ^ 12) γ := fun i => by
    simpa using (h12 i).integrable_norm_pow (by norm_num)
  have hI0 : 0 ≤ ∑ i, ∫ x, |f i x| ^ 12 ∂γ := Finset.sum_nonneg fun i _ => integral_nonneg fun x => by positivity
  have hM0 : 0 ≤ M := (mul_nonneg (inv_nonneg.mpr hnr.le) hI0).trans hM
  have hInM : ∑ i, ∫ x, |f i x| ^ 12 ∂γ ≤ n * M := by rwa [inv_mul_le_iff₀ hnr] at hM
  have hG : (concN M η : ℝ) ^ 2 + M + 2 * (64 / η ^ 2) ^ 4 = concG M η := rfl
  have hG0 : 0 ≤ 2 * (64 / η ^ 2) ^ 4 := by positivity
  by_cases hsmall : n < concN M η
  · -- small widths: N_G²/n² ≥ 1
    refine measureReal_le_one.trans ?_
    rw [le_div_iff₀ (by positivity), one_mul, ← hG]
    have : (n : ℝ) ^ 2 ≤ (concN M η : ℝ) ^ 2 := by gcongr
    linarith
  push Not at hsmall
  set B : ℝ := (n : ℝ) ^ ((1 : ℝ) / 4)
  have hB : 0 < B := rpow_pos_of_pos hnr _
  have hBpow : ∀ k : ℕ, B ^ k = (n : ℝ) ^ ((k : ℝ) / 4) := fun k => by
    rw [← rpow_mul_natCast hnr.le]
    ring_nf
  have hB12 : B ^ 12 = (n : ℝ) ^ 3 := by
    rw [hBpow]
    norm_num
  have hB2 : B ^ 2 = √n := by
    rw [hBpow, sqrt_eq_rpow]
    norm_num
  set g := fun i x => clip B (f i x)
  set v := fun i => ∫ x, g i x ∂γ
  have hg : ∀ i, Measurable (g i) := fun i => (measurable_const.max (measurable_const.min (hf i)))
  have hgB : ∀ i x, |g i x| ≤ B := fun i x => abs_clip_le hB.le _
  -- (4.6): P(some row is clipped) ≤ M/n²
  have hA1 : μ.real {T | ∃ i, B < |f i (T i)|} ≤ M / n ^ 2 := by
    have hrow : ∀ i, μ.real {T | B < |f i (T i)|} ≤ (∫ x, |f i x| ^ 12 ∂γ) / n ^ 3 := fun i => by
      have hset : {T : EuclideanSpace ℝ (Fin n) | B < |f i (T i)|} =
          (fun T => T i) ⁻¹' {x | B < |f i x|} := rfl
      have hms : MeasurableSet {x | B < |f i x|} :=
        measurableSet_lt measurable_const (continuous_abs.measurable.comp (hf i))
      rw [hset, ← map_measureReal_apply (measurable_coord i) hms, hmarg i,
        le_div_iff₀ (by positivity), mul_comm, ← hB12]
      refine le_trans ?_ (mul_meas_ge_le_integral_of_nonneg (Filter.Eventually.of_forall fun x => by positivity)
        (hI i) (B ^ 12))
      exact mul_le_mul_of_nonneg_left (measureReal_mono (fun x (hx : B < |f i x|) =>
        pow_le_pow_left₀ hB.le hx.le 12) (measure_ne_top _ _)) (by positivity)
    calc μ.real {T | ∃ i, B < |f i (T i)|} = μ.real (⋃ i, {T | B < |f i (T i)|}) := by
          congr 1
          ext T
          simp
      _ ≤ ∑ i, μ.real {T | B < |f i (T i)|} := measureReal_iUnion_fintype_le _
      _ ≤ ∑ i, (∫ x, |f i x| ^ 12 ∂γ) / n ^ 3 := Finset.sum_le_sum fun i _ => hrow i
      _ ≤ M / n ^ 2 := by
          rw [← Finset.sum_div, div_le_div_iff₀ (by positivity) (by positivity)]
          calc _ ≤ n * M * (n : ℝ) ^ 2 := by gcongr
            _ = M * n ^ 3 := by ring
  -- (4.7): the clipping moves the average mean by ≤ M n^{-11/4} ≤ η/2
  have hmean : |(n : ℝ)⁻¹ * ∑ i, (v i - m i)| ≤ η / 2 := by
    have hvi : ∀ i, |v i - m i| ≤ (∫ x, |f i x| ^ 12 ∂γ) / B ^ 11 := fun i => by
      have hfi : Integrable (f i) γ := (h12 i).integrable (by norm_num)
      have hgi : Integrable (g i) γ := Integrable.of_bound (hg i).aestronglyMeasurable B
        (Filter.Eventually.of_forall fun x => (Real.norm_eq_abs _).trans_le (hgB i x))
      rw [← integral_sub hgi hfi, ← integral_div]
      refine (abs_integral_le_integral_abs).trans (integral_mono (hgi.sub hfi).abs ((hI i).div_const _)
        fun x => abs_clip_sub_le hB _)
    have h11 : 2 * M / η ≤ B ^ 11 := by
      have hc : (2 * M / η) ^ ((4 : ℝ) / 11) ≤ n :=
        (Nat.le_ceil _).trans (by exact_mod_cast (le_max_right _ _).trans hsmall)
      calc 2 * M / η = ((2 * M / η) ^ ((4 : ℝ) / 11)) ^ ((11 : ℝ) / 4) := by
            rw [← rpow_mul (by positivity)]
            norm_num
        _ ≤ (n : ℝ) ^ ((11 : ℝ) / 4) := rpow_le_rpow (by positivity) hc (by norm_num)
        _ = B ^ 11 := by
          rw [hBpow]
          norm_num
    rw [abs_mul, abs_inv, Nat.abs_cast]
    calc (n : ℝ)⁻¹ * |∑ i, (v i - m i)| ≤ (n : ℝ)⁻¹ * ∑ i, (∫ x, |f i x| ^ 12 ∂γ) / B ^ 11 := by
          gcongr
          exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => hvi i)
      _ ≤ M / B ^ 11 := by
          rw [← Finset.sum_div, ← mul_div_assoc]
          gcongr
      _ ≤ η / 2 := by
          rw [div_le_div_iff₀ (by positivity) (by norm_num)]
          rw [div_le_iff₀ hη] at h11
          linarith
  -- (4.8): each tail of the clipped average is ≤ e^{-η²√n/16} ≤ (64/η²)⁴/n²
  have hsub := hasSubgaussianMGF_avg hμ hn hB.le hg hgB
  have htail : Real.exp (-(η / 2) ^ 2 / (2 * (2 * B ^ 2 / n))) ≤ (64 / η ^ 2) ^ 4 / n ^ 2 := by
    have h := pow_four_mul_exp_neg_le (a := η ^ 2 / 16) (y := √n) (by positivity) (sqrt_nonneg _)
    have hsq : √(n : ℝ) ^ 4 = n ^ 2 := by
      rw [show (4 : ℕ) = 2 * 2 from rfl, pow_mul, sq_sqrt hnr.le]
    have h64 : 4 / (η ^ 2 / 16) = 64 / η ^ 2 := by
      field_simp
      norm_num
    rw [hsq, h64] at h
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
      simp only [S, ← mul_add, ← Finset.sum_add_distrib, g, clip_eq (hc _)]
      congr 1
      exact Finset.sum_congr rfl fun i _ => by ring
    simp only [Set.mem_ofPred_eq, hsplit] at hT
    have := abs_add_le (S T) ((n : ℝ)⁻¹ * ∑ i, (v i - m i))
    rcases le_abs'.mp (show η / 2 ≤ |S T| by linarith) with h | h
    · exact Or.inr (show η / 2 ≤ -S T by linarith)
    · exact Or.inl (Or.inr h)
  calc _ ≤ μ.real (({T | ∃ i, B < |f i (T i)|} ∪ {T | η / 2 ≤ S T}) ∪ {T | η / 2 ≤ (-S) T}) :=
        measureReal_mono hsub_set
    _ ≤ M / n ^ 2 + (64 / η ^ 2) ^ 4 / n ^ 2 + (64 / η ^ 2) ^ 4 / n ^ 2 :=
        (measureReal_union_le _ _).trans (add_le_add ((measureReal_union_le _ _).trans
          (add_le_add hA1 (hup.trans htail))) (hlo.trans htail))
    _ ≤ concG M η / n ^ 2 := by
        rw [← hG, ← add_div, ← add_div, div_le_div_iff_of_pos_right (by positivity)]
        nlinarith [sq_nonneg (concN M η : ℝ)]

end TensorEngine.Programs.Measurable
