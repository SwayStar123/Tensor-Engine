/- The Gaussian product inequality (4.5) for Borel functions (P76 §4, `gaussian_product_ineq_R_le_2I`).

   For T ~ N(0, R) with R_ii = 1, 0 ⪯ R ⪯ 2I and Borel h_i with 0 < c ≤ h_i ≤ C:
   E Π_i h_i(T_i) ≤ Π_i (E h_i(N)²)^{1/2} (`gaussian_product_ineq_R_le_2I`). Each h_i² is approximated in L¹(N(0, 1))
   by smooth g_i = c² + ψ_i, ψ_i a mollified clipped compactly supported continuous function
   (`exists_smooth_approx`), the smooth case `prodIneq_smooth` is applied to g, and both sides pass to the limit
   through the standard Gaussian marginals of T (telescoping products, `abs_prod_sub_prod_le`). -/
import TensorEngine.Proofs.Programs.Measurable.FlowSign
import Mathlib.Analysis.Calculus.BumpFunction.Convolution
import Mathlib.Analysis.Calculus.BumpFunction.FiniteDimension
import Mathlib.MeasureTheory.Function.ContinuousMapDense

open MeasureTheory ProbabilityTheory Real Filter Matrix
open scoped ContDiff Convolution

noncomputable section

namespace TensorEngine.Programs.Measurable

/-- Telescoping: |Π a_i − Π b_i| ≤ C^{n−1} Σ |a_i − b_i| for a_i, b_i ∈ [0, C]. -/
lemma abs_prod_sub_prod_le : ∀ {n : ℕ} {a b : Fin n → ℝ} {C : ℝ}, (∀ i, 0 ≤ a i ∧ a i ≤ C) →
    (∀ i, 0 ≤ b i ∧ b i ≤ C) → |∏ i, a i - ∏ i, b i| ≤ C ^ (n - 1) * ∑ i, |a i - b i|
  | 0, _, _, _, _, _ => by simp
  | n + 1, a, b, C, ha, hb => by
    have hC : 0 ≤ C := (ha 0).1.trans (ha 0).2
    have ih := abs_prod_sub_prod_le (a := fun i => a i.succ) (b := fun i => b i.succ) (C := C)
      (fun i => ha i.succ) (fun i => hb i.succ)
    have hpa : 0 ≤ ∏ i : Fin n, a i.succ := Finset.prod_nonneg fun i _ => (ha i.succ).1
    have hpb : ∏ i : Fin n, b i.succ ≤ C ^ n := by
      rw [← Fin.prod_const]
      exact Finset.prod_le_prod₀ (fun i _ => (hb i.succ).1) fun i _ => (hb i.succ).2
    have hpa' : ∏ i : Fin n, a i.succ ≤ C ^ n := by
      rw [← Fin.prod_const]
      exact Finset.prod_le_prod₀ (fun i _ => (ha i.succ).1) fun i _ => (ha i.succ).2
    rw [Fin.prod_univ_succ, Fin.prod_univ_succ, Fin.sum_univ_succ, Nat.add_sub_cancel]
    have hsplit : a 0 * ∏ i : Fin n, a i.succ - b 0 * ∏ i : Fin n, b i.succ =
        (a 0 - b 0) * ∏ i : Fin n, a i.succ + b 0 * (∏ i : Fin n, a i.succ - ∏ i : Fin n, b i.succ) := by ring
    rw [hsplit]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul, abs_of_nonneg hpa, abs_of_nonneg (hb 0).1]
    have h1 : |a 0 - b 0| * ∏ i : Fin n, a i.succ ≤ C ^ n * |a 0 - b 0| := by
      rw [mul_comm]
      exact mul_le_mul_of_nonneg_right hpa' (abs_nonneg _)
    have h2 : b 0 * |∏ i : Fin n, a i.succ - ∏ i : Fin n, b i.succ| ≤
        C ^ n * ∑ i : Fin n, |a i.succ - b i.succ| := by
      rcases n with _ | n
      · simp
      · calc b 0 * |_| ≤ C * (C ^ n * ∑ i : Fin (n + 1), |a i.succ - b i.succ|) :=
              mul_le_mul (hb 0).2 ih (abs_nonneg _) hC
          _ = C ^ (n + 1) * ∑ i : Fin (n + 1), |a i.succ - b i.succ| := by ring
    linarith

/-- Clipping to [0, D] does not move a point of [0, D] away from b. -/
lemma abs_sub_clamp_le {a b D : ℝ} (ha0 : 0 ≤ a) (haD : a ≤ D) : |a - max 0 (min D b)| ≤ |a - b| := by
  rcases le_total b 0 with hb | hb
  · rw [min_eq_right (hb.trans (ha0.trans haD)), max_eq_left hb, sub_zero, abs_of_nonneg ha0,
      abs_of_nonneg (by linarith)]
    linarith
  rcases le_total b D with hbD | hbD
  · rw [min_eq_right hbD, max_eq_right hb]
  · rw [min_eq_left hbD, max_eq_right (ha0.trans haD), abs_of_nonpos (by linarith),
      abs_of_nonpos (by linarith)]
    linarith

/-- A Borel f with values in [0, D] is L¹(N(0, 1))-close to a smooth compactly supported ψ with values in [0, D]. -/
lemma exists_smooth_approx {f : ℝ → ℝ} (hf : Measurable f) {D : ℝ} (hf0 : ∀ x, 0 ≤ f x) (hfD : ∀ x, f x ≤ D)
    {δ : ℝ} (hδ : 0 < δ) :
    ∃ ψ : ℝ → ℝ, ContDiff ℝ ∞ ψ ∧ HasCompactSupport ψ ∧ (∀ x, 0 ≤ ψ x ∧ ψ x ≤ D) ∧
      ∫ x, |f x - ψ x| ∂gaussianReal 0 1 ≤ δ := by
  have hD : 0 ≤ D := (hf0 0).trans (hfD 0)
  have hfi : Integrable f (gaussianReal 0 1) := Integrable.of_bound hf.aestronglyMeasurable D
    (Eventually.of_forall fun x => (Real.norm_eq_abs _).trans_le ((abs_of_nonneg (hf0 x)).trans_le (hfD x)))
  obtain ⟨φ₀, hcs₀, hφ₀, hc₀, hi₀⟩ := hfi.exists_hasCompactSupport_integral_sub_le (half_pos hδ)
  set φ₁ := fun x => max 0 (min D (φ₀ x))
  have hc₁ : Continuous φ₁ := continuous_const.max (continuous_const.min hc₀)
  have hcs₁ : HasCompactSupport φ₁ := hcs₀.mono fun x hx => by
    rw [Function.mem_support] at hx ⊢
    intro h0
    apply hx
    simp only [φ₁, h0, min_eq_right hD, max_self]
  have hr₁ : ∀ x, 0 ≤ φ₁ x ∧ φ₁ x ≤ D := fun x => ⟨le_max_left _ _, max_le hD (min_le_left _ _)⟩
  obtain ⟨r, hr, hunif⟩ := Metric.uniformContinuous_iff.mp (hcs₁.uniformContinuous_of_continuous hc₁)
    (δ / 2) (half_pos hδ)
  set φ : ContDiffBump (0 : ℝ) := ⟨r / 2, r, half_pos hr, half_lt_self hr⟩
  set ψ := φ.normed volume ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] φ₁
  have hex : ∀ (g : ℝ → ℝ), Continuous g → ∀ x, ConvolutionExistsAt (φ.normed volume) g x
      (ContinuousLinearMap.lsmul ℝ ℝ) volume := fun g hg x =>
    φ.hasCompactSupport_normed.convolutionExists_left _ φ.continuous_normed hg.locallyIntegrable x
  have hψr : ∀ x, 0 ≤ ψ x ∧ ψ x ≤ D := fun x => by
    constructor
    · show 0 ≤ (φ.normed volume ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] φ₁) x
      rw [convolution_def]
      exact integral_nonneg fun t => by
        simpa using mul_nonneg (φ.nonneg_normed t) (hr₁ (x - t)).1
    · refine (convolution_mono_right_of_nonneg (g' := fun _ => D) (hex _ continuous_const x) φ.nonneg_normed
        (fun y => (hr₁ y).2) fun _ => hD).trans_eq ?_
      simp [convolution_def, integral_mul_const, φ.integral_normed]
  refine ⟨ψ, φ.hasCompactSupport_normed.contDiff_convolution_left _ φ.contDiff_normed hc₁.locallyIntegrable,
    φ.hasCompactSupport_normed.convolution _ hcs₁, hψr, ?_⟩
  · have hclose : ∀ x, |ψ x - φ₁ x| ≤ δ / 2 := fun x => by
      rw [← Real.dist_eq]
      exact φ.dist_normed_convolution_le hc₁.aestronglyMeasurable fun y hy => (hunif hy).le
    have hψc : Continuous ψ := (φ.hasCompactSupport_normed.contDiff_convolution_left _ φ.contDiff_normed
      hc₁.locallyIntegrable (n := 0)).continuous
    have hb : ∀ x, |f x - ψ x| ≤ ‖f x - φ₀ x‖ + δ / 2 := fun x => by
      rw [Real.norm_eq_abs]
      calc |f x - ψ x| ≤ |f x - φ₁ x| + |φ₁ x - ψ x| := abs_sub_le _ _ _
        _ ≤ |f x - φ₀ x| + δ / 2 := add_le_add (abs_sub_clamp_le (hf0 x) (hfD x))
            ((abs_sub_comm _ _).trans_le (hclose x))
    have hψi : Integrable ψ (gaussianReal 0 1) := Integrable.of_bound hψc.aestronglyMeasurable D
      (Eventually.of_forall fun x => by
        rw [Real.norm_eq_abs, abs_of_nonneg (hψr x).1]
        exact (hψr x).2)
    calc ∫ x, |f x - ψ x| ∂gaussianReal 0 1 ≤ ∫ x, (‖f x - φ₀ x‖ + δ / 2) ∂gaussianReal 0 1 :=
          integral_mono (hfi.sub hψi).abs ((hfi.sub hi₀).norm.add (integrable_const _)) hb
      _ ≤ δ := by
          have hI : Integrable (fun x => ‖f x - φ₀ x‖) (gaussianReal 0 1) := (hfi.sub hi₀).norm
          rw [integral_add hI (integrable_const _), integral_const]
          simp only [probReal_univ, smul_eq_mul, one_mul]
          linarith

/-- |√a − √b| ≤ |a − b|/(2c) for a, b ≥ c² > 0. -/
lemma abs_sqrt_sub_sqrt_le {a b c : ℝ} (hc : 0 < c) (ha : c ^ 2 ≤ a) (hb : c ^ 2 ≤ b) :
    |√a - √b| ≤ |a - b| / (2 * c) := by
  have hca : c ≤ √a := le_sqrt_of_sq_le ha
  have hcb : c ≤ √b := le_sqrt_of_sq_le hb
  have hprod : |√a - √b| * (√a + √b) = |a - b| := by
    rw [← abs_of_nonneg (by linarith : 0 ≤ √a + √b), ← abs_mul]
    congr 1
    have h1 := mul_self_sqrt ((sq_nonneg c).trans ha)
    have h2 := mul_self_sqrt ((sq_nonneg c).trans hb)
    linear_combination h1 - h2
  rw [le_div_iff₀ (by positivity), ← hprod]
  exact mul_le_mul_of_nonneg_left (by linarith) (abs_nonneg _)

variable {n : ℕ} {R : Matrix (Fin n) (Fin n) ℝ}

/-- The coordinates of T ~ N(0, R) with R_ii = 1 are standard Gaussian. -/
lemma map_eval_multivariateGaussian (hR : R.PosSemidef) (hdiag : ∀ i, R i i = 1) (i : Fin n) :
    (multivariateGaussian 0 R).map (fun T => T i) = gaussianReal 0 1 := by
  simpa [hdiag] using (measurePreserving_eval_multivariateGaussian (μ := 0) hR (i := i)).map_eq

lemma integral_eval_multivariateGaussian (hR : R.PosSemidef) (hdiag : ∀ i, R i i = 1) (i : Fin n)
    {F : ℝ → ℝ} (hF : Measurable F) :
    ∫ T, F (T i) ∂multivariateGaussian 0 R = ∫ x, F x ∂gaussianReal 0 1 := by
  have hcoord : Measurable fun T : EuclideanSpace ℝ (Fin n) => T i := (EuclideanSpace.proj i).continuous.measurable
  rw [← map_eval_multivariateGaussian hR hdiag i, integral_map hcoord.aemeasurable hF.aestronglyMeasurable]

/-- P76 (4.5): for T ~ N(0, R) with R_ii = 1 and 0 ⪯ R ⪯ 2I, and Borel h_i with values in [c, C], c > 0,
E Π_i h_i(T_i) ≤ Π_i (E h_i(N)²)^{1/2}. -/
theorem gaussian_product_ineq_R_le_2I (hR : R.PosSemidef) (hdiag : ∀ i, R i i = 1)
    (h2 : ((2 : ℝ) • 1 - R).PosSemidef) {h : Fin n → ℝ → ℝ} (hmeas : ∀ i, Measurable (h i)) {c C : ℝ}
    (hc : 0 < c) (hb : ∀ i x, c ≤ h i x ∧ h i x ≤ C) :
    ∫ T, ∏ i, h i (T i) ∂multivariateGaussian 0 R ≤ ∏ i, √(∫ x, h i x ^ 2 ∂gaussianReal 0 1) := by
  set μ := multivariateGaussian (0 : EuclideanSpace ℝ (Fin n)) R
  set γ := gaussianReal 0 1
  have hcoord : ∀ i, Measurable fun T : EuclideanSpace ℝ (Fin n) => T i :=
    fun i => (EuclideanSpace.proj i).continuous.measurable
  have hC : ∀ i x, 0 ≤ h i x := fun i x => hc.le.trans (hb i x).1
  set f := fun i x => h i x ^ 2 - c ^ 2
  have hf0 : ∀ i x, 0 ≤ f i x := fun i x => by
    have := (hb i x).1
    simp only [f]
    nlinarith
  have hfD : ∀ i x, f i x ≤ C ^ 2 - c ^ 2 := fun i x => by
    simp only [f]
    nlinarith [(hb i x).2, hC i x]
  have hfm : ∀ i, Measurable (f i) := fun i => ((hmeas i).pow_const 2).sub_const _
  refine le_of_forall_sub_le fun ε hε => ?_
  set B := C ^ (n - 1) * n / c
  have hB : 0 ≤ B := by
    rcases Nat.eq_zero_or_pos n with hn | hn
    · simp [B, hn]
    · have : 0 ≤ C := hc.le.trans ((hb ⟨0, hn⟩ 0).1.trans (hb ⟨0, hn⟩ 0).2)
      positivity
  set δ := ε / (B + 1)
  have hδ : 0 < δ := by positivity
  choose ψ hψs hψc hψr hψi using fun i => exists_smooth_approx (hfm i) (hf0 i) (hfD i) hδ
  have hd := fun i => contDiff_infty_iff_deriv.mp (hψs i)
  have hdd := fun i => contDiff_infty_iff_deriv.mp (hd i).2
  choose B1 hB1 using fun i => (hψc i).deriv.exists_bound_of_continuous (hd i).2.continuous
  choose B2 hB2 using fun i => (hψc i).deriv.deriv.exists_bound_of_continuous (hdd i).2.continuous
  set K := C ^ 2 + ∑ i, (|B1 i| + |B2 i|)
  have hKs : ∀ i, |B1 i| + |B2 i| ≤ ∑ i, (|B1 i| + |B2 i|) := fun i =>
    Finset.single_le_sum (f := fun i => |B1 i| + |B2 i|) (fun _ _ => by positivity) (Finset.mem_univ i)
  set g := fun i x => c ^ 2 + ψ i x
  have hgr : ∀ i x, c ^ 2 ≤ g i x ∧ g i x ≤ C ^ 2 := fun i x =>
    ⟨by linarith [(hψr i x).1], by linarith [(hψr i x).2]⟩
  have hg : ∀ i, C2Bounded (g i) (deriv (ψ i)) (deriv (deriv (ψ i))) K := fun i =>
    { d1 := fun x => ((hd i).1 x).hasDerivAt.const_add _
      d2 := fun x => ((hdd i).1 x).hasDerivAt
      b0 := fun x => by
        rw [abs_of_nonneg (by nlinarith [(hgr i x).1])]
        linarith [(hgr i x).2, hKs i, abs_nonneg (B1 i), abs_nonneg (B2 i)]
      b1 := fun x => by
        have := (Real.norm_eq_abs _).symm.trans_le (hB1 i x)
        nlinarith [hKs i, le_abs_self (B1 i), abs_nonneg (B2 i), sq_nonneg C]
      b2 := fun x => by
        have := (Real.norm_eq_abs _).symm.trans_le (hB2 i x)
        nlinarith [hKs i, le_abs_self (B2 i), abs_nonneg (B1 i), sq_nonneg C]
      c2 := (hdd i).2.continuous }
  have hsmooth := prodIneq_smooth hg (pow_pos hc 2) (fun i x => (hgr i x).1) hR hdiag h2
  -- marginal L¹ errors
  have hC0 : ∀ i, 0 ≤ C := fun i => (hC i 0).trans (hb i 0).2
  have hgm : ∀ i, Measurable (g i) := fun i => (hg i).continuous.measurable
  have hsg : ∀ i x, c ≤ √(g i x) ∧ √(g i x) ≤ C := fun i x =>
    ⟨le_sqrt_of_sq_le (hgr i x).1, (sqrt_le_sqrt (hgr i x).2).trans_eq (sqrt_sq (hC0 i))⟩
  have hfψ : ∀ i, Integrable (fun x => |f i x - ψ i x|) γ := fun i =>
    Integrable.of_bound ((hfm i).sub (hψs i).continuous.measurable).abs.aestronglyMeasurable (C ^ 2)
      (Eventually.of_forall fun x => by
        rw [Real.norm_eq_abs, abs_abs, abs_le]
        constructor <;> nlinarith [hf0 i x, hfD i x, (hψr i x).1, (hψr i x).2])
  have hhs : ∀ i x, |h i x - √(g i x)| ≤ |f i x - ψ i x| / (2 * c) := fun i x => by
    have h1 : c ^ 2 ≤ h i x ^ 2 := by nlinarith [(hb i x).1]
    have := abs_sqrt_sub_sqrt_le hc h1 (hgr i x).1
    have hfg : h i x ^ 2 - g i x = f i x - ψ i x := by
      simp only [f, g]
      ring
    rwa [sqrt_sq (hC i x), hfg] at this
  have hhg : ∀ i, Integrable (fun x => |h i x - √(g i x)|) γ := fun i =>
    Integrable.of_bound ((hmeas i).sub (hgm i).sqrt).abs.aestronglyMeasurable (2 * C)
      (Eventually.of_forall fun x => by
        rw [Real.norm_eq_abs, abs_abs]
        refine (abs_sub _ _).trans ?_
        rw [abs_of_nonneg (hC i x), abs_of_nonneg (sqrt_nonneg _)]
        linarith [(hb i x).2, (hsg i x).2])
  have hL1 : ∀ i, ∫ x, |h i x - √(g i x)| ∂γ ≤ δ / (2 * c) := fun i => by
    refine (integral_mono (hhg i) ((hfψ i).div_const _) (hhs i)).trans ?_
    rw [integral_div]
    exact div_le_div_of_nonneg_right (hψi i) (by positivity)
  set E := C ^ (n - 1) * (n * (δ / (2 * c)))
  have hmargI : ∀ i {F : ℝ → ℝ}, Integrable F γ → Integrable (fun T : EuclideanSpace ℝ (Fin n) => F (T i)) μ :=
    fun i F hF => by
      have hm : μ.map (fun T => T i) = γ := map_eval_multivariateGaussian hR hdiag i
      rw [← hm] at hF
      exact hF.comp_measurable (hcoord i)
  -- E Π h_i(T_i) ≤ E Π √g_i(T_i) + E
  have hE1 : ∫ T, ∏ i, h i (T i) ∂μ ≤ ∫ T, ∏ i, √(g i (T i)) ∂μ + E := by
    have hF : Integrable (fun T : EuclideanSpace ℝ (Fin n) => ∏ i, h i (T i)) μ :=
      Integrable.of_bound (Finset.measurable_prod _ fun i _ => (hmeas i).comp (hcoord i)).aestronglyMeasurable
        (C ^ n) (Eventually.of_forall fun T => by
          rw [Real.norm_eq_abs, abs_of_nonneg (Finset.prod_nonneg fun i _ => hC i _), ← Fin.prod_const]
          exact Finset.prod_le_prod₀ (fun i _ => hC i _) fun i _ => (hb i _).2)
    have hG : Integrable (fun T : EuclideanSpace ℝ (Fin n) => ∏ i, √(g i (T i))) μ :=
      Integrable.of_bound (Finset.measurable_prod _ fun i _ => ((hgm i).comp (hcoord i)).sqrt).aestronglyMeasurable
        (C ^ n) (Eventually.of_forall fun T => by
          rw [Real.norm_eq_abs, abs_of_nonneg (Finset.prod_nonneg fun i _ => sqrt_nonneg _), ← Fin.prod_const]
          exact Finset.prod_le_prod₀ (fun i _ => sqrt_nonneg _) fun i _ => (hsg i _).2)
    have hS : Integrable (fun T : EuclideanSpace ℝ (Fin n) =>
        C ^ (n - 1) * ∑ i, |h i (T i) - √(g i (T i))|) μ :=
      (integrable_finsetSum _ fun i _ => hmargI i (hhg i)).const_mul _
    have hle : ∫ T, ∏ i, h i (T i) ∂μ - ∫ T, ∏ i, √(g i (T i)) ∂μ ≤
        ∫ T, C ^ (n - 1) * ∑ i, |h i (T i) - √(g i (T i))| ∂μ := by
      rw [← integral_sub hF hG]
      exact integral_mono (hF.sub hG) hS fun T => (le_abs_self _).trans
        (abs_prod_sub_prod_le (fun i => ⟨hC i _, (hb i _).2⟩) fun i => ⟨sqrt_nonneg _, (hsg i _).2⟩)
    rw [integral_const_mul, integral_finsetSum _ fun i _ => hmargI i (hhg i)] at hle
    have hint : ∀ i, ∫ T, |h i (T i) - √(g i (T i))| ∂μ = ∫ x, |h i x - √(g i x)| ∂γ := fun i =>
      integral_eval_multivariateGaussian hR hdiag i (((hmeas i).sub (hgm i).sqrt).abs)
    simp_rw [hint] at hle
    have hsum : ∑ i, ∫ x, |h i x - √(g i x)| ∂γ ≤ n * (δ / (2 * c)) := by
      simpa using Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => hL1 i
    have hCn : 0 ≤ C ^ (n - 1) := by
      rcases Nat.eq_zero_or_pos n with hn | hn
      · simp [hn]
      · exact pow_nonneg (hC0 ⟨0, hn⟩) _
    nlinarith [mul_le_mul_of_nonneg_left hsum hCn]
  -- Π (E g_i)^{1/2} ≤ Π (E h_i²)^{1/2} + E
  have hE2 : ∏ i, √(∫ x, g i x ∂γ) ≤ ∏ i, √(∫ x, h i x ^ 2 ∂γ) + E := by
    have hgi : ∀ i, Integrable (g i) γ := fun i => Integrable.of_bound (hgm i).aestronglyMeasurable (C ^ 2)
      (Eventually.of_forall fun x => by
        rw [Real.norm_eq_abs, abs_of_nonneg ((sq_nonneg c).trans (hgr i x).1)]
        exact (hgr i x).2)
    have hhi : ∀ i, Integrable (fun x => h i x ^ 2) γ := fun i =>
      Integrable.of_bound ((hmeas i).pow_const 2).aestronglyMeasurable (C ^ 2)
        (Eventually.of_forall fun x => by
          rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
          exact pow_le_pow_left₀ (hC i x) (hb i x).2 2)
    have hbd : ∀ {F : ℝ → ℝ}, Integrable F γ → (∀ x, c ^ 2 ≤ F x ∧ F x ≤ C ^ 2) →
        c ^ 2 ≤ ∫ x, F x ∂γ ∧ ∫ x, F x ∂γ ≤ C ^ 2 := fun hF hr => by
      constructor
      · simpa using integral_mono (integrable_const (c ^ 2)) hF fun x => (hr x).1
      · simpa using integral_mono hF (integrable_const (C ^ 2)) fun x => (hr x).2
    have hIg := fun i => hbd (hgi i) (hgr i)
    have hIh := fun i => hbd (hhi i) fun x => ⟨by nlinarith [(hb i x).1], pow_le_pow_left₀ (hC i x) (hb i x).2 2⟩
    have hd : ∀ i, |√(∫ x, g i x ∂γ) - √(∫ x, h i x ^ 2 ∂γ)| ≤ δ / (2 * c) := fun i => by
      refine (abs_sqrt_sub_sqrt_le hc (hIg i).1 (hIh i).1).trans (div_le_div_of_nonneg_right ?_ (by positivity))
      rw [← integral_sub (hgi i) (hhi i)]
      refine (abs_integral_le_integral_abs).trans ((integral_mono ((hgi i).sub (hhi i)).abs (hfψ i)
        fun x => ?_).trans (hψi i))
      have hx : (g i - fun x => h i x ^ 2) x = -(f i x - ψ i x) := by
        simp only [Pi.sub_apply, f, g]
        ring
      rw [hx, abs_neg]
    have hsq : ∀ i, √(∫ x, g i x ∂γ) ≤ C ∧ √(∫ x, h i x ^ 2 ∂γ) ≤ C := fun i =>
      ⟨(sqrt_le_sqrt (hIg i).2).trans_eq (sqrt_sq (hC0 i)), (sqrt_le_sqrt (hIh i).2).trans_eq (sqrt_sq (hC0 i))⟩
    have hp := abs_prod_sub_prod_le (fun i => ⟨sqrt_nonneg _, (hsq i).1⟩) fun i => ⟨sqrt_nonneg _, (hsq i).2⟩
    have hsum : ∑ i, |√(∫ x, g i x ∂γ) - √(∫ x, h i x ^ 2 ∂γ)| ≤ n * (δ / (2 * c)) := by
      simpa using Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => hd i
    have hCn : 0 ≤ C ^ (n - 1) := by
      rcases Nat.eq_zero_or_pos n with hn | hn
      · simp [hn]
      · exact pow_nonneg (hC0 ⟨0, hn⟩) _
    have := (le_abs_self _).trans hp
    nlinarith [mul_le_mul_of_nonneg_left hsum hCn]
  have h2E : 2 * E ≤ ε := by
    have : 2 * E = B * δ := by
      simp only [E, B]
      field_simp
    rw [this]
    simp only [δ]
    rw [mul_div_assoc', div_le_iff₀ (by positivity)]
    nlinarith
  linarith

/-- P76 (4.5) for bounded nonnegative Borel h_i: apply the [c, C] case to h_i + η and let η → 0. -/
theorem gaussian_product_ineq_R_le_2I_nonneg (hR : R.PosSemidef) (hdiag : ∀ i, R i i = 1)
    (h2 : ((2 : ℝ) • 1 - R).PosSemidef) {h : Fin n → ℝ → ℝ} (hmeas : ∀ i, Measurable (h i)) {C : ℝ}
    (hb : ∀ i x, 0 ≤ h i x ∧ h i x ≤ C) :
    ∫ T, ∏ i, h i (T i) ∂multivariateGaussian 0 R ≤ ∏ i, √(∫ x, h i x ^ 2 ∂gaussianReal 0 1) := by
  set γ := gaussianReal 0 1
  set a := fun i => ∫ x, h i x ^ 2 ∂γ
  set φ := fun s : ℝ => ∏ i, √(a i + s)
  have hhi : ∀ i, Integrable (h i) γ := fun i => Integrable.of_bound (hmeas i).aestronglyMeasurable C
    (Eventually.of_forall fun x => (Real.norm_eq_abs _).trans_le ((abs_of_nonneg (hb i x).1).trans_le (hb i x).2))
  have hh2 : ∀ i, Integrable (fun x => h i x ^ 2) γ := fun i =>
    Integrable.of_bound ((hmeas i).pow_const 2).aestronglyMeasurable (C ^ 2) (Eventually.of_forall fun x => by
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      exact pow_le_pow_left₀ (hb i x).1 (hb i x).2 2)
  have hC : ∀ i, 0 ≤ C := fun i => (hb i 0).1.trans (hb i 0).2
  -- the shifted inequality, for 0 < η ≤ 1
  have hshift : ∀ η : ℝ, 0 < η → η ≤ 1 → ∫ T, ∏ i, h i (T i) ∂multivariateGaussian 0 R ≤ φ (η * (2 * C + 1)) := by
    intro η hη hη1
    have hI := gaussian_product_ineq_R_le_2I hR hdiag h2 (h := fun i x => h i x + η)
      (fun i => (hmeas i).add_const η) hη (C := C + η) fun i x => ⟨by linarith [(hb i x).1], by linarith [(hb i x).2]⟩
    refine le_trans ?_ (hI.trans (Finset.prod_le_prod₀ (fun _ _ => sqrt_nonneg _) fun i _ => sqrt_le_sqrt ?_))
    · refine integral_mono_of_nonneg (Eventually.of_forall fun T => Finset.prod_nonneg fun i _ => (hb i _).1) ?_
        (Eventually.of_forall fun T => Finset.prod_le_prod₀ (fun i _ => (hb i _).1) fun i _ => by linarith)
      exact Integrable.of_bound (Finset.measurable_prod _ fun i _ => ((hmeas i).add_const η).comp
        (EuclideanSpace.proj i).continuous.measurable).aestronglyMeasurable ((C + η) ^ n)
        (Eventually.of_forall fun T => by
          rw [Real.norm_eq_abs, abs_of_nonneg (Finset.prod_nonneg fun i _ => by linarith [(hb i (T i)).1]),
            ← Fin.prod_const]
          exact Finset.prod_le_prod₀ (fun i _ => by linarith [(hb i (T i)).1]) fun i _ => by
            linarith [(hb i (T i)).2])
    · have hexp : ∀ x, (h i x + η) ^ 2 = h i x ^ 2 + (2 * η * h i x + η ^ 2) := fun x => by ring
      simp_rw [hexp]
      have hlin : Integrable (fun x => 2 * η * h i x + η ^ 2) γ := ((hhi i).const_mul _).add (integrable_const _)
      rw [integral_add (hh2 i) hlin, integral_add ((hhi i).const_mul (2 * η)) (integrable_const (η ^ 2)),
        integral_const_mul]
      simp only [integral_const, probReal_univ, smul_eq_mul, one_mul]
      have : ∫ x, h i x ∂γ ≤ C := by
        simpa using integral_mono (hhi i) (integrable_const C) fun x => (hb i x).2
      nlinarith
  have hφc : ContinuousAt (fun η : ℝ => φ (η * (2 * C + 1))) 0 := by
    refine (continuous_finsetProd _ fun i _ => ?_).continuousAt
    exact (continuous_const.add (continuous_id.mul continuous_const)).sqrt
  have hlim : Filter.Tendsto (fun η : ℝ => φ (η * (2 * C + 1))) (nhdsWithin 0 (Set.Ioo 0 1)) (nhds (φ 0)) := by
    simpa using hφc.tendsto.mono_left nhdsWithin_le_nhds
  have hφ0 : φ 0 = ∏ i, √(∫ x, h i x ^ 2 ∂γ) := by simp [φ, a]
  rw [← hφ0]
  have : (nhdsWithin (0 : ℝ) (Set.Ioo 0 1)).NeBot := left_nhdsWithin_Ioo_neBot zero_lt_one
  exact ge_of_tendsto hlim (eventually_nhdsWithin_of_forall fun η hη => hshift η hη.1 hη.2.le)

end TensorEngine.Programs.Measurable
