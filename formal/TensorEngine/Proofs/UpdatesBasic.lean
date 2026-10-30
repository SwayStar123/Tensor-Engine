/- The part of `Proofs/Updates.lean` with the lemmas that use neither the proven claims nor the rule model. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Basic.Real.Sign
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Integral.Gamma
import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.OpsReal.Updates

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

-- helper lemmas of this area (own namespace, so they cannot clash with other areas' helpers)
namespace Updates

lemma measurable_real_sign : Measurable Real.sign := by
  unfold Real.sign
  exact Measurable.ite measurableSet_Iio measurable_const
    (Measurable.ite measurableSet_Ioi measurable_const measurable_const)

lemma mul_real_sign (r : ℝ) : r * Real.sign r = |r| := by
  rcases lt_trichotomy r 0 with h | h | h
  · rw [Real.sign_of_neg h, abs_of_neg h]; ring
  · simp [h]
  · rw [Real.sign_of_pos h, abs_of_pos h]; ring

lemma real_sign_sq_of_ne_zero {r : ℝ} (h : r ≠ 0) : Real.sign r ^ 2 = 1 := by
  rcases Real.sign_apply_eq_of_ne_zero r h with h' | h' <;> simp [h']

lemma abs_real_sign_le_one (r : ℝ) : |Real.sign r| ≤ 1 := by
  rcases Real.sign_apply_eq r with h | h | h <;> simp [h]

/-- ∫_0^∞ t exp(-t²/(2w)) dt = w. -/
lemma integral_Ioi_mul_exp_neg_sq_div {w : ℝ} (hw : 0 < w) :
    ∫ t in Set.Ioi (0 : ℝ), t * Real.exp (-t ^ 2 / (2 * w)) = w := by
  have h := integral_rpow_mul_exp_neg_mul_rpow (p := 2) (q := 1) (b := 1 / (2 * w)) two_pos
    (by norm_num) (by positivity)
  rw [show ((1 : ℝ) + 1) / 2 = 1 by norm_num, Real.Gamma_one,
    show (-((1 : ℝ) + 1)) / 2 = -1 by norm_num, Real.rpow_neg_one] at h
  convert h using 1
  · refine setIntegral_congr_fun measurableSet_Ioi fun t _ => ?_
    simp only [Real.rpow_one, Real.rpow_two]
    congr 2
    ring
  · field_simp

/-- E|S| = sqrt(2/pi) sqrt(w) for S ~ N(0, w), w > 0. -/
lemma integral_abs_gaussianReal {w : NNReal} (hw : w ≠ 0) :
    ∫ x, |x| ∂(gaussianReal 0 w) = Real.sqrt (2 / Real.pi) * Real.sqrt w := by
  have hw' : (0 : ℝ) < w := lt_of_le_of_ne w.2 (by exact_mod_cast hw.symm)
  rw [integral_gaussianReal_eq_integral_smul hw]
  simp only [gaussianPDFReal, sub_zero, smul_eq_mul]
  set C := (Real.sqrt (2 * Real.pi * w))⁻¹ with hC
  have hf : (fun x : ℝ => C * Real.exp (-x ^ 2 / (2 * w)) * |x|)
      = fun x => (fun t : ℝ => C * (t * Real.exp (-t ^ 2 / (2 * w)))) |x| := by
    ext x
    simp only [sq_abs]
    ring
  rw [hf, integral_comp_abs (f := fun t : ℝ => C * (t * Real.exp (-t ^ 2 / (2 * w)))),
    integral_const_mul, integral_Ioi_mul_exp_neg_sq_div hw']
  have hpos : 0 ≤ 2 * (C * w) := by positivity
  have hsq : (2 * (C * w)) ^ 2 = 2 / Real.pi * w := by
    rw [mul_pow, mul_pow, hC, inv_pow, Real.sq_sqrt (by positivity)]
    field_simp
  rw [← Real.sqrt_mul (by positivity), ← hsq, Real.sqrt_sq hpos]

section Gaussian

variable {Ω : Type*} [MeasureSpace Ω]

/-- The pre-activation of the sign, S = c X + R, is N(0, c² + v). -/
lemma hasLaw_sign_argument (c : ℝ) (v : NNReal) (X R : Ω → ℝ) (hXR : IndepFun X R)
    (hX : HasLaw X (gaussianReal 0 1)) (hR : HasLaw R (gaussianReal 0 v)) :
    HasLaw (fun ω => c * X ω + R ω) (gaussianReal 0 (⟨c ^ 2, sq_nonneg c⟩ + v)) := by
  have hcX := gaussianReal_const_mul hX c
  have hind : IndepFun (fun ω => c * X ω) R := by
    have := hXR.comp (φ := fun x => c * x) (ψ := id) (by fun_prop) measurable_id
    exact this
  have hmap := gaussianReal_add_gaussianReal_of_indepFun hind hcX hR
  refine ⟨hcX.aemeasurable.add hR.aemeasurable, ?_⟩
  rw [show (fun ω => c * X ω + R ω) = (fun ω => c * X ω) + R from rfl, hmap]
  congr 1
  · simp
  · ext; simp only [NNReal.coe_add, mul_one]; rfl

lemma memLp_two_of_gaussian {X : Ω → ℝ} {m : ℝ} {v : NNReal} (hX : HasLaw X (gaussianReal m v)) :
    MemLp X 2 :=
  hX.memLp (memLp_id_gaussianReal' 2 (by norm_num))

lemma integral_of_gaussian {X : Ω → ℝ} {m : ℝ} {v : NNReal} (hX : HasLaw X (gaussianReal m v)) :
    ∫ ω, X ω = m := by
  rw [show (∫ ω, X ω) = volume[X] from rfl, hX.integral_eq, integral_id_gaussianReal]

lemma variance_of_gaussian {X : Ω → ℝ} {m : ℝ} {v : NNReal} (hX : HasLaw X (gaussianReal m v)) :
    Var[X] = v := by
  rw [hX.variance_eq, variance_id_gaussianReal]

/-- E[X²] = 1 for X ~ N(0, 1). -/
lemma integral_sq_of_std_gaussian {X : Ω → ℝ} (hX : HasLaw X (gaussianReal 0 1)) : ∫ ω, X ω ^ 2 = 1 := by
  have h := variance_id_gaussianReal (μ := 0) (v := 1)
  rw [variance_eq_integral aemeasurable_id] at h
  simp only [id, integral_id_gaussianReal, sub_zero, NNReal.coe_one] at h
  rw [show (∫ ω, X ω ^ 2) = volume[(fun x : ℝ => x ^ 2) ∘ X] from rfl,
    hX.integral_comp (by fun_prop), h]

end Gaussian

end Updates

open Updates

/-- Stein-type identity: for X ~ N(0,1) and R ~ N(0,v) independent, v > 0,
    E[X sign(c X + R)] = sqrt(2/pi) c / sqrt(c^2 + v). Proof: S = c X + R and W = v X - c R are jointly
    Gaussian and uncorrelated, hence independent; X = (c S + W) / (c² + v), so
    E[X sign S] = (c E|S| + E[W] E[sign S]) / (c² + v) = c sqrt(2/pi) / sqrt(c² + v). -/
theorem sign_stein_identity {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (c : ℝ) (v : NNReal) (X R : Ω → ℝ) (hv : v ≠ 0) (hXR : IndepFun X R)
    (hX : HasLaw X (gaussianReal 0 1)) (hR : HasLaw R (gaussianReal 0 v)) :
    ∫ ω, X ω * Real.sign (c * X ω + R ω) = Real.sqrt (2 / Real.pi) * c / Real.sqrt (c ^ 2 + v) := by
  have hv' : (0 : ℝ) < v := lt_of_le_of_ne v.2 (by exact_mod_cast hv.symm)
  have hw : (0 : ℝ) < c ^ 2 + v := by positivity
  set S : Ω → ℝ := fun ω => c * X ω + R ω with hS
  set W : Ω → ℝ := fun ω => (v : ℝ) * X ω - c * R ω with hW
  have hX2 := memLp_two_of_gaussian hX
  have hR2 := memLp_two_of_gaussian hR
  have hS2 : MemLp S 2 := (hX2.const_mul c).add hR2
  have hW2 : MemLp W 2 := (hX2.const_mul _).sub (hR2.const_mul c)
  -- (S, W) is Gaussian (a linear image of the Gaussian pair (X, R))
  have hG : HasGaussianLaw (fun ω => (X ω, R ω)) volume :=
    IndepFun.hasGaussianLaw hX.hasGaussianLaw hR.hasGaussianLaw hXR
  let L : ℝ × ℝ →L[ℝ] ℝ × ℝ :=
    (c • ContinuousLinearMap.fst ℝ ℝ ℝ + ContinuousLinearMap.snd ℝ ℝ ℝ).prod
      ((v : ℝ) • ContinuousLinearMap.fst ℝ ℝ ℝ - c • ContinuousLinearMap.snd ℝ ℝ ℝ)
  have hSW : HasGaussianLaw (fun ω => (S ω, W ω)) volume := by
    have h := hG.map_fun L
    convert h using 2 with ω
    ext <;> simp [L, S, W]
  -- Cov(S, W) = c v Var X - c Var R = 0
  have hcov : cov[S, W] = 0 := by
    have e1 : S = (fun ω => c * X ω) + R := rfl
    have e2 : W = (fun ω => (v : ℝ) * X ω) - fun ω => c * R ω := rfl
    have hXR0 : cov[X, R] = 0 := hXR.covariance_eq_zero hX2 hR2
    have hRX0 : cov[R, X] = 0 := hXR.symm.covariance_eq_zero hR2 hX2
    rw [e1, covariance_add_left (hX2.const_mul c) hR2 hW2, e2,
      covariance_sub_right (hX2.const_mul c) (hX2.const_mul _) (hR2.const_mul c),
      covariance_sub_right hR2 (hX2.const_mul _) (hR2.const_mul c)]
    simp only [covariance_const_mul_left, covariance_const_mul_right]
    rw [covariance_self hX.aemeasurable, covariance_self hR.aemeasurable,
      variance_of_gaussian hX, variance_of_gaussian hR, hXR0, hRX0]
    push_cast
    ring
  have hind : IndepFun W S := (hSW.indepFun_of_covariance_eq_zero hcov).symm
  -- E[W sign S] = E[W] E[sign S] = 0
  have hWsign : ∫ ω, W ω * Real.sign (S ω) = 0 := by
    show ∫ ω, id (W ω) * Real.sign (S ω) = 0
    rw [hind.integral_fun_comp_mul_comp (f := id) (g := Real.sign) hW2.aemeasurable hS2.aemeasurable
      aestronglyMeasurable_id measurable_real_sign.aestronglyMeasurable]
    have : ∫ ω, W ω = 0 := by
      rw [hW, integral_sub ((hX2.integrable one_le_two).const_mul _)
        ((hR2.integrable one_le_two).const_mul _), integral_const_mul, integral_const_mul,
        integral_of_gaussian hX, integral_of_gaussian hR]
      ring
    simp [this]
  -- E|S| = sqrt(2/π) sqrt(c² + v)
  have hlawS := hasLaw_sign_argument c v X R hXR hX hR
  have habs : ∫ ω, |S ω| = Real.sqrt (2 / Real.pi) * Real.sqrt (c ^ 2 + v) := by
    have hcoe : ((⟨c ^ 2, sq_nonneg c⟩ + v : NNReal) : ℝ) = c ^ 2 + v := rfl
    have hne : (⟨c ^ 2, sq_nonneg c⟩ + v : NNReal) ≠ 0 := by
      intro h
      have := congrArg (fun x : NNReal => (x : ℝ)) h
      simp only [hcoe, NNReal.coe_zero] at this
      linarith
    rw [show (∫ ω, |S ω|) = volume[(fun x : ℝ => |x|) ∘ S] from rfl,
      hlawS.integral_comp continuous_abs.aestronglyMeasurable, integral_abs_gaussianReal hne, hcoe]
  have hdecomp : ∀ ω, X ω * Real.sign (S ω)
      = (c / (c ^ 2 + v)) * |S ω| + (1 / (c ^ 2 + v)) * (W ω * Real.sign (S ω)) := by
    intro ω
    rw [← mul_real_sign (S ω)]
    simp only [hS, hW]
    field_simp
    ring
  have hint1 : Integrable fun ω => |S ω| := (hS2.integrable one_le_two).abs
  have hint2 : Integrable fun ω => W ω * Real.sign (S ω) := by
    refine (hW2.integrable one_le_two).mono
      (hW2.aestronglyMeasurable.mul (measurable_real_sign.comp_aemeasurable
        hS2.aemeasurable).aestronglyMeasurable) (ae_of_all _ fun ω => ?_)
    rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_mul]
    exact mul_le_of_le_one_right (abs_nonneg _) (abs_real_sign_le_one _)
  simp_rw [show ∀ ω, c * X ω + R ω = S ω from fun ω => rfl, hdecomp]
  rw [integral_add (hint1.const_mul _) (hint2.const_mul _), integral_const_mul, integral_const_mul,
    habs, hWsign]
  have hpos : 0 < Real.sqrt (c ^ 2 + v) := Real.sqrt_pos.2 hw
  have hsq : Real.sqrt (c ^ 2 + v) * Real.sqrt (c ^ 2 + v) = c ^ 2 + v := Real.mul_self_sqrt hw.le
  set s := Real.sqrt (c ^ 2 + v)
  rw [← hsq]
  field_simp
  ring

/-! ### Flat (orthogonalised, Muon) update -/

/-- Σ_a (Σ_b A_ab z_b)² = Σ_b z_b² when the columns of A are orthonormal (Σ_a A_ab A_ab' = δ). -/
lemma Updates.sum_sq_of_orthonormal {p q : ℕ} (A : Fin p → Fin q → ℝ) (z : Fin q → ℝ)
    (hA : ∀ b b', ∑ a, A a b * A a b' = if b = b' then 1 else 0) :
    ∑ a, (∑ b, A a b * z b) ^ 2 = ∑ b, z b ^ 2 := by
  calc ∑ a, (∑ b, A a b * z b) ^ 2
      = ∑ a, ∑ b, ∑ b', (A a b * z b) * (A a b' * z b') := by simp only [sq, Finset.sum_mul_sum]
    _ = ∑ b, ∑ b', ∑ a, (z b * z b') * (A a b * A a b') := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun b _ => ?_
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun b' _ => Finset.sum_congr rfl fun a _ => by ring
    _ = ∑ b, z b ^ 2 := by
        simp only [← Finset.mul_sum, hA, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq,
          Finset.mem_univ, ite_true, sq]

/-! ### Newton-Schulz (Muon's `orthogonalise`) -/

namespace Updates

open Matrix

variable {p q r : ℕ}

/-- (A D_s Bᵀ)(B D_t Cᵀ) = A D_{st} Cᵀ when Bᵀ B = 1. -/
lemma svd_mul {l : ℕ} {A : Matrix (Fin p) (Fin r) ℝ} {B : Matrix (Fin q) (Fin r) ℝ}
    {C : Matrix (Fin l) (Fin r) ℝ} (hB : Bᵀ * B = 1) (s t : Fin r → ℝ) :
    (A * diagonal s * Bᵀ) * (B * diagonal t * Cᵀ) = A * diagonal (fun k => s k * t k) * Cᵀ := by
  simp only [Matrix.mul_assoc]
  rw [← Matrix.mul_assoc Bᵀ B, hB, Matrix.one_mul, ← Matrix.mul_assoc (diagonal s), diagonal_mul_diagonal]

lemma svd_transpose (A : Matrix (Fin p) (Fin r) ℝ) (B : Matrix (Fin q) (Fin r) ℝ) (s : Fin r → ℝ) :
    (A * diagonal s * Bᵀ)ᵀ = B * diagonal s * Aᵀ := by
  rw [transpose_mul, transpose_mul, transpose_transpose, diagonal_transpose, Matrix.mul_assoc]

lemma svd_smul (A : Matrix (Fin p) (Fin r) ℝ) (B : Matrix (Fin q) (Fin r) ℝ) (s : Fin r → ℝ) (c : ℝ) :
    c • (A * diagonal s * Bᵀ) = A * diagonal (fun k => c * s k) * Bᵀ := by
  rw [show (fun k => c * s k) = c • s from rfl, diagonal_smul, Matrix.mul_smul, Matrix.smul_mul]

lemma svd_add (A : Matrix (Fin p) (Fin r) ℝ) (B : Matrix (Fin q) (Fin r) ℝ) (s t : Fin r → ℝ) :
    A * diagonal s * Bᵀ + A * diagonal t * Bᵀ = A * diagonal (fun k => s k + t k) * Bᵀ := by
  rw [← Matrix.add_mul, ← Matrix.mul_add, diagonal_add]

/-- One step maps U diag(s) Vᵀ to U diag(a s + b s³ + c s⁵) Vᵀ. -/
lemma nsStepMatrix_svd {A : Matrix (Fin p) (Fin r) ℝ} {B : Matrix (Fin q) (Fin r) ℝ} (hA : Aᵀ * A = 1)
    (hB : Bᵀ * B = 1) (a b c : ℝ) (s : Fin r → ℝ) :
    Ops.nsStepMatrix a b c (A * diagonal s * Bᵀ)
      = A * diagonal (fun k => a * s k + b * s k ^ 3 + c * s k ^ 5) * Bᵀ := by
  unfold Ops.nsStepMatrix
  simp only [svd_transpose, svd_mul hB, svd_mul hA, svd_smul, svd_add]
  exact congrArg (fun d => A * diagonal d * Bᵀ) (funext fun k => by ring)

/-- The iterated step acts on the singular values only. -/
lemma nsStepMatrix_iterate_svd {A : Matrix (Fin p) (Fin r) ℝ} {B : Matrix (Fin q) (Fin r) ℝ}
    (hA : Aᵀ * A = 1) (hB : Bᵀ * B = 1) (a b c : ℝ) (k : ℕ) (s : Fin r → ℝ) :
    (Ops.nsStepMatrix a b c)^[k] (A * diagonal s * Bᵀ)
      = A * diagonal (fun i => (fun t => a * t + b * t ^ 3 + c * t ^ 5)^[k] (s i)) * Bᵀ := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [Function.iterate_succ_apply', ih, nsStepMatrix_svd hA hB]
    exact congrArg (fun d => A * diagonal d * Bᵀ)
      (funext fun i => (Function.iterate_succ_apply' (fun t => a * t + b * t ^ 3 + c * t ^ 5) k (s i)).symm)

/-- ||X||_F² = trace (X Xᵀ). -/
lemma sum_sq_eq_trace (X : Matrix (Fin p) (Fin q) ℝ) : ∑ i, ∑ j, X i j ^ 2 = trace (X * Xᵀ) := by
  simp [trace, Matrix.mul_apply, sq]

/-- ||A D_s Bᵀ||_F² = Σ s² when Aᵀ A = 1 and Bᵀ B = 1. -/
lemma svd_frobenius {A : Matrix (Fin p) (Fin r) ℝ} {B : Matrix (Fin q) (Fin r) ℝ} (hA : Aᵀ * A = 1)
    (hB : Bᵀ * B = 1) (s : Fin r → ℝ) :
    ∑ i, ∑ j, (A * diagonal s * Bᵀ) i j ^ 2 = ∑ k, s k ^ 2 := by
  rw [sum_sq_eq_trace, svd_transpose, svd_mul hB, trace_mul_comm, ← Matrix.mul_assoc, hA, Matrix.one_mul,
    trace_diagonal]
  simp [sq]

end Updates

namespace Updates

/-- Muon's quintic. -/
noncomputable def nsPoly (t : ℝ) : ℝ := 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5

lemma nsPoly_eq (t : ℝ) : nsPoly t = 34445 / 10000 * t + (-47750 / 10000) * t ^ 3 + 20315 / 10000 * t ^ 5 := by
  unfold nsPoly; norm_num

lemma nsPoly_le {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 121 / 100) : nsPoly t ≤ 121 / 100 := by
  rw [nsPoly_eq]
  nlinarith [sq_nonneg (t - 5545 / 10000), mul_nonneg h0 (sub_nonneg.2 h1), sq_nonneg t,
    mul_nonneg (mul_nonneg h0 h0) (sq_nonneg (t - 5545 / 10000)),
    mul_nonneg h0 (sq_nonneg (t - 5545 / 10000))]

lemma nsPoly_ge_growth {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 43 / 200) : 321 / 100 * t ≤ nsPoly t := by
  rw [nsPoly_eq]
  nlinarith [mul_nonneg (mul_nonneg h0 (sub_nonneg.2 h1)) (by linarith : (0 : ℝ) ≤ t + 43 / 200),
    pow_nonneg h0 5]

lemma nsPoly_ge_band {t : ℝ} (h0 : 43 / 200 ≤ t) (h1 : t ≤ 121 / 100) : 17 / 25 ≤ nsPoly t := by
  rw [nsPoly_eq]
  rcases le_total t (3 / 10) with h | h
  · nlinarith [mul_nonneg (sub_nonneg.2 h0) (sub_nonneg.2 h), mul_nonneg (sub_nonneg.2 h0) (sq_nonneg t),
      mul_nonneg (mul_nonneg (sub_nonneg.2 h0) (sub_nonneg.2 h)) (sq_nonneg t), sq_nonneg t,
      mul_nonneg (sub_nonneg.2 h0) (by linarith : (0 : ℝ) ≤ t)]
  · nlinarith [sq_nonneg (t - 105 / 100), mul_nonneg (sub_nonneg.2 h) (sub_nonneg.2 h1),
      mul_nonneg (sub_nonneg.2 h) (sq_nonneg (t - 105 / 100)),
      mul_nonneg (mul_nonneg (sub_nonneg.2 h) (sub_nonneg.2 h)) (sq_nonneg (t - 105 / 100))]

/-- One step: p(t) ≥ min(g t, lo) (g = 321/100) and p(t) ≤ hi on [0, hi]. -/
lemma nsPoly_step {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 121 / 100) :
    min (321 / 100 * t) (17 / 25) ≤ nsPoly t ∧ nsPoly t ≤ 121 / 100 := by
  refine ⟨?_, nsPoly_le h0 h1⟩
  rcases le_total t (43 / 200) with h | h
  · exact (min_le_left _ _).trans (nsPoly_ge_growth h0 h)
  · exact (min_le_right _ _).trans (nsPoly_ge_band h h1)

/-- k steps: p^k(t) ≥ min(g^k t, lo) (g = 321/100) and p^k(t) ≤ hi on [0, hi]: small singular values grow at
    least g-fold per step until they enter the band. -/
lemma nsPoly_iterate_growth {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 121 / 100) (k : ℕ) :
    min ((321 / 100) ^ k * t) (17 / 25) ≤ nsPoly^[k] t ∧ nsPoly^[k] t ≤ 121 / 100 := by
  induction k generalizing t with
  | zero => simp [h1]
  | succ k ih =>
    obtain ⟨hs1, hs2⟩ := nsPoly_step h0 h1
    have hp0 : 0 ≤ nsPoly t := le_trans (le_min (by positivity) (by norm_num)) hs1
    obtain ⟨ih1, ih2⟩ := ih hp0 hs2
    rw [Function.iterate_succ_apply]
    refine ⟨le_trans (le_min ?_ (min_le_right _ _)) ih1, ih2⟩
    have h3 : (0 : ℝ) < (321 / 100) ^ k := by positivity
    have hk : (1 : ℝ) ≤ (321 / 100) ^ k := one_le_pow₀ (by norm_num)
    rcases le_total (321 / 100 * t) (17 / 25) with h | h
    · rw [min_eq_left h] at hs1
      calc min ((321 / 100) ^ (k + 1) * t) (17 / 25) ≤ (321 / 100) ^ (k + 1) * t := min_le_left _ _
        _ = (321 / 100) ^ k * (321 / 100 * t) := by ring
        _ ≤ (321 / 100) ^ k * nsPoly t := mul_le_mul_of_nonneg_left hs1 h3.le
    · rw [min_eq_right h] at hs1
      calc min ((321 / 100) ^ (k + 1) * t) (17 / 25) ≤ 17 / 25 := min_le_right _ _
        _ ≤ (321 / 100) ^ k * (17 / 25) := by nlinarith
        _ ≤ (321 / 100) ^ k * nsPoly t := mul_le_mul_of_nonneg_left hs1 h3.le

/-- The band: after k ≥ 5 steps every t ∈ [1/500, hi] lands in [lo, hi] (g^5 / 500 ≥ lo). -/
lemma nsPoly_band {t : ℝ} {k : ℕ} (hk : 5 ≤ k) (hδ : 1 / 500 ≤ t) (h1 : t ≤ 121 / 100) :
    17 / 25 ≤ nsPoly^[k] t ∧ nsPoly^[k] t ≤ 121 / 100 := by
  obtain ⟨hlo, hhi⟩ := nsPoly_iterate_growth (t := t) (by linarith) h1 k
  refine ⟨le_trans (le_min ?_ le_rfl) hlo, hhi⟩
  have hg : ((321 : ℝ) / 100) ^ 5 ≤ (321 / 100) ^ k := pow_le_pow_right₀ (by norm_num) hk
  calc (17 / 25 : ℝ) ≤ (321 / 100) ^ 5 * (1 / 500) := by norm_num
    _ ≤ (321 / 100) ^ k * t := mul_le_mul hg hδ (by norm_num) (by positivity)

/-- The growth bound with factor 3 ≤ g, for statements written with 3^k. -/
lemma nsPoly_iterate {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 121 / 100) (k : ℕ) :
    min (3 ^ k * t) (17 / 25) ≤ nsPoly^[k] t ∧ nsPoly^[k] t ≤ 121 / 100 := by
  obtain ⟨hlo, hhi⟩ := nsPoly_iterate_growth h0 h1 k
  refine ⟨le_trans (min_le_min_right _ ?_) hlo, hhi⟩
  exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (by norm_num) (by norm_num) k) h0

end Updates

end TensorEngine
