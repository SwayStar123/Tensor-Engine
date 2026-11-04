/- One-variance Gaussian lemmas for the rates of the MLP at init: Lipschitz functions (growth, continuity),
   the exact mean-square error of an iid average, the fourth moment of φ(Z), and the Lipschitz dependence of
   Gaussian averages on the standard deviation √v (the only place the rate can degrade: |√v − √q| ≤ |v − q|/√q
   needs q > 0). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Limits.MLP
import TensorEngine.Proofs.Rates.Defs

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Rates

open Limits

/-! ### Real Lipschitz functions, |f y − f y'| ≤ L |y − y'| -/

lemma lip_nonneg {f : ℝ → ℝ} {L : ℝ} (hf : ∀ y y', |f y - f y'| ≤ L * |y - y'|) : 0 ≤ L := by
  have h := (abs_nonneg _).trans (hf 1 0)
  simpa using h

lemma lip_growth {f : ℝ → ℝ} {L : ℝ} (hf : ∀ y y', |f y - f y'| ≤ L * |y - y'|) (y : ℝ) :
    |f y| ≤ |f 0| + L * |y| := by
  have h := hf y 0
  rw [sub_zero] at h
  have := abs_sub_abs_le_abs_sub (f y) (f 0)
  linarith

lemma lip_growth' {f : ℝ → ℝ} {L : ℝ} (hf : ∀ y y', |f y - f y'| ≤ L * |y - y'|) :
    ∀ y, |f y| ≤ (|f 0| + L) * (1 + |y| ^ 1) := by
  intro y
  have hL := lip_nonneg hf
  have := lip_growth hf y
  rw [pow_one]
  nlinarith [abs_nonneg (f 0), abs_nonneg y]

lemma lip_continuous {f : ℝ → ℝ} {L : ℝ} (hf : ∀ y y', |f y - f y'| ≤ L * |y - y'|) : Continuous f := by
  refine (LipschitzWith.of_dist_le_mul (K := L.toNNReal) fun x y => ?_).continuous
  rw [Real.dist_eq, Real.dist_eq, Real.coe_toNNReal _ (lip_nonneg hf)]
  exact hf x y

lemma lip_comp_mul {f : ℝ → ℝ} {L : ℝ} (hf : ∀ y y', |f y - f y'| ≤ L * |y - y'|) (s : ℝ) :
    ∀ y y', |f (s * y) - f (s * y')| ≤ (L * |s|) * |y - y'| := by
  intro y y'
  refine (hf _ _).trans_eq ?_
  rw [← mul_sub, abs_mul]
  ring

lemma memLp_lip {f : ℝ → ℝ} {L : ℝ} (hf : ∀ y y', |f y - f y'| ≤ L * |y - y'|) (v : NNReal) :
    MemLp f 2 (gaussianReal 0 v) :=
  memLp_two_of_growth (lip_continuous hf).measurable (lip_growth' hf) v

/-- E Z² = 1 and Z² is integrable, Z ~ N(0, 1) (shorthands). -/
lemma integrable_sq_std : Integrable (fun z : ℝ => z ^ 2) (gaussianReal 0 1) :=
  integrable_of_growth (f := fun z : ℝ => z ^ 2) (by fun_prop) (C := 1) (p := 2)
    (fun y => by rw [abs_pow, one_mul]; linarith [sq_nonneg |y|]) 1

lemma integral_sq_gaussian (v : NNReal) : ∫ z, z ^ 2 ∂(gaussianReal 0 v) = v := gaussAvg_sq v

lemma integral_sq_std : ∫ z, z ^ 2 ∂(gaussianReal 0 1) = 1 := by simpa using integral_sq_gaussian 1

lemma integrable_sq_gaussian (v : NNReal) : Integrable (fun z : ℝ => z ^ 2) (gaussianReal 0 v) :=
  integrable_of_growth (f := fun z : ℝ => z ^ 2) (by fun_prop) (C := 1) (p := 2)
    (fun y => by rw [abs_pow, one_mul]; linarith [sq_nonneg |y|]) v

/-- ∫ (α z² + β (1 + z²)) dN(0, 1) = α + 2 β. -/
lemma integral_affine_sq_std (α β : ℝ) :
    ∫ z, (α * z ^ 2 + β * (1 + z ^ 2)) ∂(gaussianReal 0 1) = α + 2 * β := by
  have h : (fun z : ℝ => α * z ^ 2 + β * (1 + z ^ 2)) = fun z => (α + β) * z ^ 2 + β := by
    funext z
    ring
  rw [h, integral_add (f := fun z : ℝ => (α + β) * z ^ 2) (g := fun _ => β)
    (integrable_sq_std.const_mul _) (integrable_const _), integral_const_mul, integral_const,
    integral_sq_gaussian]
  simp only [probReal_univ, smul_eq_mul, one_mul, NNReal.coe_one]
  ring

/-! ### The exact mean-square error of an iid average -/

/-- Under the product of m copies of ν: E ((1/m) Σ_i ψ(y_i) − c)² = Var_ν(ψ)/m + (E_ν ψ − c)² (as a lower
    integral, so no integrability side condition appears in uses). -/
lemma pi_avg_sq_dev (ν : Measure ℝ) [IsProbabilityMeasure ν] {ψ : ℝ → ℝ} (hψ : MemLp ψ 2 ν) {m : ℕ}
    (hm : 0 < m) (c : ℝ) :
    ∫⁻ y, ENNReal.ofReal (((∑ i, ψ (y i)) / m - c) ^ 2) ∂(Measure.pi fun _ : Fin m => ν)
      = ENNReal.ofReal (Var[ψ; ν] / m + (∫ x, ψ x ∂ν - c) ^ 2) := by
  obtain ⟨hL2, hmean, hvar⟩ := pi_avg ν hψ hm
  set P := Measure.pi fun _ : Fin m => ν
  set X : (Fin m → ℝ) → ℝ := fun y => (∑ i, ψ (y i)) / m with hXdef
  have hXc : MemLp (fun y => X y - c) 2 P := hL2.sub (memLp_const c)
  rw [← ofReal_integral_eq_lintegral_ofReal hXc.integrable_sq
    (Eventually.of_forall fun y => sq_nonneg _)]
  congr 1
  have hX1 : Integrable X P := hL2.integrable one_le_two
  have hX2 : Integrable (fun y => X y ^ 2) P := hL2.integrable_sq
  have hE2 : ∫ y, X y ^ 2 ∂P = Var[X; P] + (∫ y, X y ∂P) ^ 2 := by
    rw [variance_eq_sub hL2]
    simp only [Pi.pow_apply]
    ring
  have hexp : (fun y => (X y - c) ^ 2) = fun y => (X y ^ 2 - (2 * c) * X y) + c ^ 2 := by
    funext y
    ring
  rw [hexp, integral_add (f := fun y => X y ^ 2 - (2 * c) * X y) (g := fun _ => c ^ 2)
      (hX2.sub (hX1.const_mul _)) (integrable_const _),
    integral_sub (f := fun y => X y ^ 2) (g := fun y => (2 * c) * X y) hX2 (hX1.const_mul _),
    integral_const_mul, integral_const, hE2]
  have hmean' : ∫ y, X y ∂P = ∫ x, ψ x ∂ν := hmean
  have hvar' : Var[X; P] = Var[ψ; ν] / m := hvar
  rw [hmean', hvar']
  simp only [probReal_univ, smul_eq_mul, one_mul]
  ring

/-! ### Moments and differences of Gaussian averages -/

lemma add_pow_four_le (x y : ℝ) : (x + y) ^ 4 ≤ 8 * (x ^ 4 + y ^ 4) := by
  have h : 0 ≤ 7 * x ^ 2 + 10 * x * y + 7 * y ^ 2 := by nlinarith [sq_nonneg (x + y), sq_nonneg (x - y)]
  nlinarith [mul_nonneg (sq_nonneg (x - y)) h]

/-- E φ(Z)⁴ ≤ 8 (|φ 0|⁴ + 3 L⁴ v²) for Z ~ N(0, v), φ L-Lipschitz. -/
lemma fourth_le {φ : ℝ → ℝ} {L : ℝ} (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (v : NNReal) :
    ∫ y, φ y ^ 4 ∂(gaussianReal 0 v) ≤ 8 * (|φ 0| ^ 4 + 3 * L ^ 4 * (v : ℝ) ^ 2) := by
  have hc := lip_continuous hφ
  have hg2 := growth_sq (growth_sq (lip_growth' hφ))
  have hint : Integrable (fun y => φ y ^ 4) (gaussianReal 0 v) := by
    have h := integrable_of_growth ((hc.measurable.pow_const 2).pow_const 2) hg2 v
    refine h.congr (Eventually.of_forall fun y => ?_)
    simp only
    ring
  have h4 : Integrable (fun y : ℝ => y ^ 4) (gaussianReal 0 v) := by
    refine (integrable_abs_pow_gaussian 4 v).congr (Eventually.of_forall fun y => ?_)
    exact Even.pow_abs ⟨2, rfl⟩ y
  have hb : Integrable (fun y : ℝ => 8 * (|φ 0| ^ 4 + L ^ 4 * y ^ 4)) (gaussianReal 0 v) :=
    ((integrable_const _).add (h4.const_mul _)).const_mul _
  calc ∫ y, φ y ^ 4 ∂(gaussianReal 0 v)
      ≤ ∫ y, 8 * (|φ 0| ^ 4 + L ^ 4 * y ^ 4) ∂(gaussianReal 0 v) := by
        refine integral_mono hint hb fun y => ?_
        have hL := lip_nonneg hφ
        have hy := lip_growth hφ y
        have h1 : φ y ^ 4 ≤ (|φ 0| + L * |y|) ^ 4 := by
          rw [← Even.pow_abs ⟨2, rfl⟩ (φ y)]
          exact pow_le_pow_left₀ (abs_nonneg _) hy 4
        refine h1.trans ((add_pow_four_le _ _).trans_eq ?_)
        rw [mul_pow, Even.pow_abs ⟨2, rfl⟩ y, Even.pow_abs ⟨2, rfl⟩ (φ 0)]
    _ = 8 * (|φ 0| ^ 4 + 3 * L ^ 4 * (v : ℝ) ^ 2) := by
        rw [integral_const_mul, integral_add (integrable_const _) (h4.const_mul _), integral_const,
          integral_const_mul, integral_pow_four_gaussianReal]
        simp only [probReal_univ, smul_eq_mul, one_mul]
        ring

/-- |E φ(√v Z)² − E φ(√w Z)²| ≤ L² |v − w| + 2 |φ 0| L |√v − √w|, φ L-Lipschitz (Z ~ N(0, 1)). -/
lemma gauss_sq_diff {φ : ℝ → ℝ} {L : ℝ} (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (v w : NNReal) :
    |gaussAvg (fun z => φ z ^ 2) v - gaussAvg (fun z => φ z ^ 2) w|
      ≤ L ^ 2 * |(v : ℝ) - w| + 2 * |φ 0| * L * |Real.sqrt v - Real.sqrt w| := by
  have hc := lip_continuous hφ
  have hL := lip_nonneg hφ
  set sv : ℝ := (NNReal.sqrt v : ℝ) with hsv
  set sw : ℝ := (NNReal.sqrt w : ℝ) with hsw
  have hsv0 : 0 ≤ sv := NNReal.coe_nonneg _
  have hsw0 : 0 ≤ sw := NNReal.coe_nonneg _
  have hsv2 : sv ^ 2 = v := by rw [hsv, ← NNReal.coe_pow, NNReal.sq_sqrt]
  have hsw2 : sw ^ 2 = w := by rw [hsw, ← NNReal.coe_pow, NNReal.sq_sqrt]
  have hsvR : Real.sqrt v = sv := by rw [hsv, Real.coe_sqrt]
  have hswR : Real.sqrt w = sw := by rw [hsw, Real.coe_sqrt]
  rw [hsvR, hswR]
  have hint : ∀ s : ℝ, Integrable (fun z => φ (s * z) ^ 2) (gaussianReal 0 1) := fun s =>
    (memLp_lip (lip_comp_mul hφ s) 1).integrable_sq
  rw [gaussAvg_eq_std _ (hc.measurable.pow_const 2) v, gaussAvg_eq_std _ (hc.measurable.pow_const 2) w,
    ← integral_sub (hint sv) (hint sw)]
  set Δ := |sv - sw|
  have hΔ : Δ * (sv + sw) = |(v : ℝ) - w| := by
    rw [← hsv2, ← hsw2, show sv ^ 2 - sw ^ 2 = (sv - sw) * (sv + sw) by ring, abs_mul,
      abs_of_nonneg (by linarith : 0 ≤ sv + sw)]
  have hb : Integrable (fun z : ℝ => L ^ 2 * |(v : ℝ) - w| * z ^ 2 + |φ 0| * L * Δ * (1 + z ^ 2))
      (gaussianReal 0 1) :=
    (integrable_sq_std.const_mul _).add (((integrable_const 1).add integrable_sq_std).const_mul _)
  refine (abs_integral_le_integral_abs).trans ?_
  calc ∫ z, |φ (sv * z) ^ 2 - φ (sw * z) ^ 2| ∂(gaussianReal 0 1)
      ≤ ∫ z, (L ^ 2 * |(v : ℝ) - w| * z ^ 2 + |φ 0| * L * Δ * (1 + z ^ 2)) ∂(gaussianReal 0 1) := by
        refine integral_mono ((hint sv).sub (hint sw)).abs hb fun z => ?_
        have h1 : |φ (sv * z) - φ (sw * z)| ≤ L * (Δ * |z|) := by
          refine (hφ _ _).trans_eq ?_
          rw [← sub_mul, abs_mul]
        have h2 : |φ (sv * z) + φ (sw * z)| ≤ 2 * |φ 0| + L * ((sv + sw) * |z|) := by
          have ha := lip_growth hφ (sv * z)
          have hb := lip_growth hφ (sw * z)
          rw [abs_mul, abs_of_nonneg hsv0] at ha
          rw [abs_mul, abs_of_nonneg hsw0] at hb
          have := abs_add_le (φ (sv * z)) (φ (sw * z))
          nlinarith
        have h3 : |φ (sv * z) ^ 2 - φ (sw * z) ^ 2|
            = |φ (sv * z) - φ (sw * z)| * |φ (sv * z) + φ (sw * z)| := by
          rw [← abs_mul]
          ring_nf
        have hΔ0 : 0 ≤ Δ := abs_nonneg _
        have hz0 : 0 ≤ |z| := abs_nonneg z
        have h4 : |φ (sv * z) ^ 2 - φ (sw * z) ^ 2|
            ≤ L * (Δ * |z|) * (2 * |φ 0| + L * ((sv + sw) * |z|)) := by
          rw [h3]
          exact mul_le_mul h1 h2 (abs_nonneg _) (by positivity)
        have h5 : 2 * |z| ≤ 1 + z ^ 2 := by nlinarith [sq_nonneg (|z| - 1), sq_abs z]
        have hz2 : |z| * |z| = z ^ 2 := by rw [← sq, sq_abs]
        have h6 : L * (Δ * |z|) * (L * ((sv + sw) * |z|)) = L ^ 2 * |(v : ℝ) - w| * z ^ 2 := by
          rw [← hΔ, ← hz2]
          ring
        have h7 : L * (Δ * |z|) * (2 * |φ 0|) ≤ |φ 0| * L * Δ * (1 + z ^ 2) := by
          have : 0 ≤ |φ 0| * L * Δ := by positivity
          nlinarith
        nlinarith
    _ = L ^ 2 * |(v : ℝ) - w| + 2 * |φ 0| * L * Δ := by
        rw [integral_affine_sq_std]
        ring

/-- |√v − √w| ≤ |v − w| / √w (w > 0). -/
lemma abs_sqrt_sub_le {v w : ℝ} (hv : 0 ≤ v) (hw : 0 < w) :
    |Real.sqrt v - Real.sqrt w| ≤ |v - w| / Real.sqrt w := by
  have hsw : 0 < Real.sqrt w := Real.sqrt_pos.mpr hw
  have hsv : 0 ≤ Real.sqrt v := Real.sqrt_nonneg v
  rw [le_div_iff₀ hsw]
  have h0 : v - w = (Real.sqrt v - Real.sqrt w) * (Real.sqrt v + Real.sqrt w) := by
    nlinarith [Real.sq_sqrt hv, Real.sq_sqrt hw.le]
  have h : |v - w| = |Real.sqrt v - Real.sqrt w| * (Real.sqrt v + Real.sqrt w) := by
    rw [h0, abs_mul, abs_of_nonneg (by linarith : 0 ≤ Real.sqrt v + Real.sqrt w)]
  rw [h]
  exact mul_le_mul_of_nonneg_left (by linarith) (abs_nonneg _)

/-- **Lipschitz dependence on the variance.** If φ 0 = 0 or w > 0:
    (E φ(√v Z)² − E φ(√w Z)²)² ≤ (L² + 2 |φ 0| L / √w)² (v − w)² = `gainSq L |φ 0| w` (v − w)². -/
lemma gauss_sq_lip {φ : ℝ → ℝ} {L : ℝ} (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (v w : NNReal)
    (hw : φ 0 = 0 ∨ 0 < (w : ℝ)) :
    (gaussAvg (fun z => φ z ^ 2) v - gaussAvg (fun z => φ z ^ 2) w) ^ 2
      ≤ gainSq L |φ 0| w * ((v : ℝ) - w) ^ 2 := by
  have hL := lip_nonneg hφ
  have h := gauss_sq_diff hφ v w
  have hK : 0 ≤ L ^ 2 + 2 * |φ 0| * L / Real.sqrt w := by positivity
  have h' : |gaussAvg (fun z => φ z ^ 2) v - gaussAvg (fun z => φ z ^ 2) w|
      ≤ (L ^ 2 + 2 * |φ 0| * L / Real.sqrt w) * |(v : ℝ) - w| := by
    refine h.trans ?_
    rcases hw with h0 | hpos
    · rw [h0, abs_zero]
      simp
    · have := abs_sqrt_sub_le (NNReal.coe_nonneg v) hpos
      have hc : 0 ≤ 2 * |φ 0| * L := by positivity
      calc L ^ 2 * |(v : ℝ) - w| + 2 * |φ 0| * L * |Real.sqrt v - Real.sqrt w|
          ≤ L ^ 2 * |(v : ℝ) - w| + 2 * |φ 0| * L * (|(v : ℝ) - w| / Real.sqrt w) := by gcongr
        _ = (L ^ 2 + 2 * |φ 0| * L / Real.sqrt w) * |(v : ℝ) - w| := by ring
  rw [gainSq, ← sq_abs, ← sq_abs ((v : ℝ) - w), ← mul_pow]
  exact pow_le_pow_left₀ (abs_nonneg _) h' 2

/-- Var ψ(Z) ≤ Lψ² v for Z ~ N(0, v), ψ Lψ-Lipschitz. -/
lemma var_lip_le {ψ : ℝ → ℝ} {L : ℝ} (hψ : ∀ y y', |ψ y - ψ y'| ≤ L * |y - y'|) (v : NNReal) :
    Var[ψ; gaussianReal 0 v] ≤ L ^ 2 * v := by
  have hm := (lip_continuous hψ).measurable
  rw [← variance_sub_const hm.aestronglyMeasurable (ψ 0)]
  refine (variance_le_expectation_sq (hm.sub_const _).aestronglyMeasurable).trans ?_
  have hi : Integrable (fun y => (ψ y - ψ 0) ^ 2) (gaussianReal 0 v) :=
    ((memLp_lip hψ v).sub (memLp_const _)).integrable_sq
  calc ∫ y, ((fun y => ψ y - ψ 0) ^ 2) y ∂(gaussianReal 0 v)
      = ∫ y, (ψ y - ψ 0) ^ 2 ∂(gaussianReal 0 v) := rfl
    _ ≤ ∫ y, L ^ 2 * y ^ 2 ∂(gaussianReal 0 v) := by
        refine integral_mono hi ((integrable_sq_gaussian v).const_mul _) fun y => ?_
        have h := hψ y 0
        rw [sub_zero] at h
        rw [← sq_abs, ← sq_abs y, ← mul_pow]
        exact pow_le_pow_left₀ (abs_nonneg _) h 2
    _ = L ^ 2 * v := by rw [integral_const_mul, integral_sq_gaussian]

/-- (E ψ(√v Z) − E ψ(√w Z))² ≤ Lψ² (v − w)² / w for w > 0, ψ Lψ-Lipschitz. -/
lemma gauss_lip_sq {ψ : ℝ → ℝ} {L : ℝ} (hψ : ∀ y y', |ψ y - ψ y'| ≤ L * |y - y'|) (v w : NNReal)
    (hw : 0 < (w : ℝ)) :
    (gaussAvg ψ v - gaussAvg ψ w) ^ 2 ≤ L ^ 2 * ((v : ℝ) - w) ^ 2 / w := by
  have hL := lip_nonneg hψ
  have hc := lip_continuous hψ
  set sv : ℝ := (NNReal.sqrt v : ℝ) with hsv
  set sw : ℝ := (NNReal.sqrt w : ℝ) with hsw
  have hint : ∀ s : ℝ, Integrable (fun z => ψ (s * z)) (gaussianReal 0 1) := fun s =>
    (memLp_lip (lip_comp_mul hψ s) 1).integrable one_le_two
  have hd : |gaussAvg ψ v - gaussAvg ψ w| ≤ L * |sv - sw| := by
    rw [gaussAvg_eq_std _ hc.measurable v, gaussAvg_eq_std _ hc.measurable w,
      ← integral_sub (hint sv) (hint sw)]
    refine (abs_integral_le_integral_abs).trans ?_
    have hb : Integrable (fun z : ℝ => L * |sv - sw| / 2 * (1 + z ^ 2)) (gaussianReal 0 1) :=
      ((integrable_const 1).add integrable_sq_std).const_mul _
    calc ∫ z, |ψ (sv * z) - ψ (sw * z)| ∂(gaussianReal 0 1)
        ≤ ∫ z, L * |sv - sw| / 2 * (1 + z ^ 2) ∂(gaussianReal 0 1) := by
          refine integral_mono ((hint sv).sub (hint sw)).abs hb fun z => ?_
          have h1 : |ψ (sv * z) - ψ (sw * z)| ≤ L * |sv - sw| * |z| := by
            refine (hψ _ _).trans_eq ?_
            rw [← sub_mul, abs_mul, mul_assoc]
          have h5 : 2 * |z| ≤ 1 + z ^ 2 := by nlinarith [sq_nonneg (|z| - 1), sq_abs z]
          have : 0 ≤ L * |sv - sw| := by positivity
          nlinarith
      _ = L * |sv - sw| := by
          have h := integral_affine_sq_std 0 (L * |sv - sw| / 2)
          simp only [zero_mul, zero_add] at h
          rw [h]
          ring
  have hs : |sv - sw| ≤ |(v : ℝ) - w| / Real.sqrt w := by
    have := abs_sqrt_sub_le (NNReal.coe_nonneg v) hw
    show |(NNReal.sqrt v : ℝ) - NNReal.sqrt w| ≤ _
    rw [Real.coe_sqrt, Real.coe_sqrt]
    exact this
  have hsq : Real.sqrt w ^ 2 = w := Real.sq_sqrt (NNReal.coe_nonneg w)
  have hsw0 : 0 < Real.sqrt w := Real.sqrt_pos.mpr hw
  have h' : |gaussAvg ψ v - gaussAvg ψ w| ≤ L * (|(v : ℝ) - w| / Real.sqrt w) :=
    hd.trans (mul_le_mul_of_nonneg_left hs hL)
  calc (gaussAvg ψ v - gaussAvg ψ w) ^ 2 = |gaussAvg ψ v - gaussAvg ψ w| ^ 2 := (sq_abs _).symm
    _ ≤ (L * (|(v : ℝ) - w| / Real.sqrt w)) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) h' 2
    _ = L ^ 2 * ((v : ℝ) - w) ^ 2 / w := by
        rw [mul_pow, div_pow, sq_abs, hsq]
        ring

end TensorEngine.Rates
