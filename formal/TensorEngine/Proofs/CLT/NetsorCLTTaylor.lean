/- The Gaussian mean of a pseudo-Lipschitz test along the last coordinate is differentiable in the variance
   with a slope that is pseudo-Lipschitz in the history and Lipschitz in the variance, so its first-order
   Taylor remainder is quadratic with polynomial growth in the history. -/
import Mathlib.Analysis.Calculus.MeanValue
import TensorEngine.Proofs.Blocks.TopKExpr
import TensorEngine.Proofs.CLT.NetsorCLTPL
import TensorEngine.Proofs.CLT.NetsorCLTScale
import TensorEngine.Proofs.CLT.ScaledGaussianDerivative

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Blocks (PLx)
open Limits

local notation "sn" => Fin.snoc (α := fun _ => ℝ)

/-- The variance derivative of the conditional mean at history u, written as a standard Gaussian integral. -/
lemma slope_eq_std {k : ℕ} (ψ : (Fin (k + 1) → ℝ) → ℝ) (hc : Continuous ψ) (u : Fin k → ℝ) {q : ℝ}
    (hq : 0 < q) :
    scaledGaussianSlope (fun y => ψ (sn u y)) 1 q =
      ∫ z, ψ (sn u (Real.sqrt q * z)) * ((z ^ 2 - 1) / (2 * q)) ∂gaussianReal 0 1 := by
  have hc' : Continuous fun y => ψ (sn u y) := hc.comp (continuous_const.finSnoc continuous_id)
  have hsq : (NNReal.sqrt q.toNNReal : ℝ) = Real.sqrt q := by
    rw [Real.coe_sqrt, Real.coe_toNNReal _ hq.le]
  unfold scaledGaussianSlope
  rw [gaussianReal_eq_map_sqrt, hsq, integral_map (by fun_prop) (by fun_prop)]
  refine integral_congr_ae (Eventually.of_forall fun z => ?_)
  have h2 : (Real.sqrt q * z) ^ 2 = q * z ^ 2 := by
    rw [mul_pow, Real.sq_sqrt hq.le]
  simp only [one_mul, h2]
  field_simp

lemma sqrt_sub_le {s q : ℝ} (hs : 0 ≤ s) (hq : 0 < q) :
    |Real.sqrt s - Real.sqrt q| ≤ |s - q| / Real.sqrt q := by
  have hqs : 0 < Real.sqrt q := Real.sqrt_pos.2 hq
  have h : (Real.sqrt s - Real.sqrt q) * (Real.sqrt s + Real.sqrt q) = s - q := by
    nlinarith [Real.sq_sqrt hs, Real.sq_sqrt hq.le]
  have hpos : 0 < Real.sqrt s + Real.sqrt q := by positivity
  rw [le_div_iff₀ hqs, ← h, abs_mul, abs_of_pos hpos]
  exact mul_le_mul_of_nonneg_left (by linarith [Real.sqrt_nonneg s]) (abs_nonneg _)

lemma integrable_snoc_mul_quad {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) (u : Fin k → ℝ) (r c : ℝ) :
    Integrable (fun z => ψ (sn u (r * z)) * ((z ^ 2 - 1) / c)) (gaussianReal 0 1) := by
  have hc : Continuous fun z => ψ (sn u (r * z)) :=
    hψ.continuous.comp (continuous_const.finSnoc (continuous_const.mul continuous_id))
  have h1 : MemLp (fun z => ψ (sn u (r * z))) 2 (gaussianReal 0 1) :=
    (memLp_two_iff_integrable_sq hc.aestronglyMeasurable).2 (integrable_snoc_mul hψ.sq u r)
  have h2 : MemLp (fun z : ℝ => (z ^ 2 - 1) / c) 2 (gaussianReal 0 1) := by
    refine memLp_two_of_growth (by fun_prop) (C := (1 + |c⁻¹|)) (p := 2) (fun x => ?_) 1
    have hx : |x ^ 2 - 1| ≤ 1 + |x| ^ 2 := by
      rw [← sq_abs x]
      exact (abs_sub _ _).trans (by rw [abs_of_nonneg (sq_nonneg _), abs_one]; linarith)
    rw [abs_div, div_eq_mul_inv, ← abs_inv]
    nlinarith [abs_nonneg c⁻¹, abs_nonneg (x ^ 2 - 1), sq_nonneg |x|]
  exact h1.integrable_mul h2

/-- The slope is Lipschitz in the variance, with polynomial growth in the history. -/
lemma slope_sub_le {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) {q : ℝ} (hq : 0 < q) :
    ∃ K, 0 ≤ K ∧ ∀ (u : Fin k → ℝ) (s : ℝ), |s - q| ≤ q / 2 →
      |scaledGaussianSlope (fun y => ψ (sn u y)) 1 s - scaledGaussianSlope (fun y => ψ (sn u y)) 1 q| ≤
        K * (1 + ‖u‖) ^ (p + 1) * |s - q| := by
  have hc := hψ.continuous
  set R := Real.sqrt (2 * q) with hR
  have hR0 : 0 ≤ R := Real.sqrt_nonneg _
  set A1 := (|ψ 0| + |L|) * (1 + R) ^ (p + 1) with hA1
  set A2 := |L| * 2 ^ p * (1 + R) ^ p with hA2
  have hqs : 0 < Real.sqrt q := Real.sqrt_pos.2 hq
  have hA1p : 0 ≤ A1 := by positivity
  have hA2p : 0 ≤ A2 := by positivity
  have hg := gMom_nonneg (p + 3)
  refine ⟨(A2 * (Real.sqrt q)⁻¹ * q⁻¹ + A1 * (q ^ 2)⁻¹) * gMom (p + 3), by positivity,
    fun u s hs => ?_⟩
  have hs0 : q / 2 ≤ s := by linarith [(abs_le.1 hs).1]
  have hspos : 0 < s := by linarith
  have hsR : |Real.sqrt s| ≤ R := by
    rw [abs_of_nonneg (Real.sqrt_nonneg s)]
    exact Real.sqrt_le_sqrt (by linarith [(abs_le.1 hs).2])
  have hqR : |Real.sqrt q| ≤ R := by
    rw [abs_of_nonneg (Real.sqrt_nonneg q)]
    exact Real.sqrt_le_sqrt (by linarith)
  rw [slope_eq_std ψ hc u hspos, slope_eq_std ψ hc u hq,
    ← integral_sub (integrable_snoc_mul_quad hψ u _ _) (integrable_snoc_mul_quad hψ u _ _)]
  have hpt : ∀ z, |ψ (sn u (Real.sqrt s * z)) * ((z ^ 2 - 1) / (2 * s)) -
        ψ (sn u (Real.sqrt q * z)) * ((z ^ 2 - 1) / (2 * q))| ≤
      ((A2 * (Real.sqrt q)⁻¹ * q⁻¹ + A1 * (q ^ 2)⁻¹) * (1 + ‖u‖) ^ (p + 1) * |s - q|) *
        (1 + |z|) ^ (p + 3) := by
    intro z
    have hz2 : |z ^ 2 - 1| ≤ (1 + |z|) ^ 2 := by
      rw [abs_le]
      constructor <;> nlinarith [abs_nonneg z, sq_abs z]
    have hd := snoc_scale_diff hψ hsR hqR u z
    have hb := snoc_scale_growth hψ hqR u z
    have hrt := sqrt_sub_le hspos.le hq
    have hu1 : (1 + ‖u‖) ^ p ≤ (1 + ‖u‖) ^ (p + 1) :=
      pow_le_pow_right₀ (by linarith [norm_nonneg u]) (Nat.le_succ p)
    have hz0 : 0 ≤ 1 + |z| := by positivity
    have h2s : q ≤ 2 * s := by linarith
    have hqpos : 0 < 2 * s := by linarith
    have hfrac : |(z ^ 2 - 1) / (2 * s)| ≤ (1 + |z|) ^ 2 / q := by
      rw [abs_div, abs_of_pos hqpos]
      calc |z ^ 2 - 1| / (2 * s) ≤ (1 + |z|) ^ 2 / (2 * s) := by gcongr
        _ ≤ (1 + |z|) ^ 2 / q := div_le_div_of_nonneg_left (sq_nonneg _) hq h2s
    have hfrac2 : |(z ^ 2 - 1) / (2 * s) - (z ^ 2 - 1) / (2 * q)| ≤ (1 + |z|) ^ 2 * |s - q| / q ^ 2 := by
      have e : (z ^ 2 - 1) / (2 * s) - (z ^ 2 - 1) / (2 * q) = (z ^ 2 - 1) * (q - s) / (2 * s * q) := by
        field_simp
      rw [e, abs_div, abs_mul, abs_of_pos (by positivity : 0 < 2 * s * q), abs_sub_comm q s]
      calc |z ^ 2 - 1| * |s - q| / (2 * s * q) ≤ (1 + |z|) ^ 2 * |s - q| / (2 * s * q) := by gcongr
        _ ≤ (1 + |z|) ^ 2 * |s - q| / q ^ 2 :=
            div_le_div_of_nonneg_left (by positivity) (by positivity) (by nlinarith)
    set a := ψ (sn u (Real.sqrt s * z))
    set b := ψ (sn u (Real.sqrt q * z))
    have e : a * ((z ^ 2 - 1) / (2 * s)) - b * ((z ^ 2 - 1) / (2 * q)) =
        (a - b) * ((z ^ 2 - 1) / (2 * s)) + b * ((z ^ 2 - 1) / (2 * s) - (z ^ 2 - 1) / (2 * q)) := by
      ring
    have hB1 : |(a - b) * ((z ^ 2 - 1) / (2 * s))| ≤
        A2 * (Real.sqrt q)⁻¹ * q⁻¹ * (1 + ‖u‖) ^ (p + 1) * |s - q| * (1 + |z|) ^ (p + 3) := by
      rw [abs_mul]
      have h1 : |a - b| * |(z ^ 2 - 1) / (2 * s)| ≤
          (A2 * (1 + ‖u‖) ^ p * (|s - q| / Real.sqrt q) * (1 + |z|) ^ (p + 1)) *
            ((1 + |z|) ^ 2 / q) := by
        refine mul_le_mul ?_ hfrac (abs_nonneg _) (by positivity)
        refine hd.trans ?_
        gcongr
      have h2 : (A2 * (1 + ‖u‖) ^ p * (|s - q| / Real.sqrt q) * (1 + |z|) ^ (p + 1)) *
            ((1 + |z|) ^ 2 / q) =
          A2 * (Real.sqrt q)⁻¹ * q⁻¹ * (1 + ‖u‖) ^ p * |s - q| * (1 + |z|) ^ (p + 3) := by
        field_simp
        ring
      refine h1.trans (h2.le.trans ?_)
      gcongr
    have hB2 : |b * ((z ^ 2 - 1) / (2 * s) - (z ^ 2 - 1) / (2 * q))| ≤
        A1 * (q ^ 2)⁻¹ * (1 + ‖u‖) ^ (p + 1) * |s - q| * (1 + |z|) ^ (p + 3) := by
      rw [abs_mul]
      have h := mul_le_mul hb hfrac2 (abs_nonneg _) (by positivity)
      refine h.trans (le_of_eq ?_)
      field_simp
      ring
    rw [e]
    refine (abs_add_le _ _).trans ?_
    calc _ ≤ A2 * (Real.sqrt q)⁻¹ * q⁻¹ * (1 + ‖u‖) ^ (p + 1) * |s - q| * (1 + |z|) ^ (p + 3) +
          A1 * (q ^ 2)⁻¹ * (1 + ‖u‖) ^ (p + 1) * |s - q| * (1 + |z|) ^ (p + 3) := add_le_add hB1 hB2
      _ = _ := by ring
  have := abs_integral_le_gMom hpt
  calc _ ≤ _ := this
    _ = _ := by ring

lemma hasDerivAt_scaleMean {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) (u : Fin k → ℝ) {s : ℝ} (hs : 0 < s) :
    HasDerivAt (fun v : ℝ => scaleMean ψ u (Real.sqrt v))
      (scaledGaussianSlope (fun y => ψ (sn u y)) 1 s) s := by
  have hc : Continuous fun y => ψ (sn u y) :=
    hψ.continuous.comp (continuous_const.finSnoc continuous_id)
  have hg : ∀ x, |ψ (sn u x)| ≤
      ((|ψ 0| + |L|) * 2 ^ (p + 1) * (1 + ‖u‖) ^ (p + 1) * 2 ^ (p + 1)) * (1 + |x| ^ (p + 1)) := by
    intro x
    have h1 := snoc_scale_growth hψ (R := 1) (r := 1) (by simp) u x
    have h2 := one_add_pow_le |x| (abs_nonneg x) (p + 1)
    rw [abs_abs] at h2
    rw [one_mul, one_add_one_eq_two] at h1
    refine h1.trans ?_
    calc (|ψ 0| + |L|) * 2 ^ (p + 1) * (1 + ‖u‖) ^ (p + 1) * (1 + |x|) ^ (p + 1)
        ≤ (|ψ 0| + |L|) * 2 ^ (p + 1) * (1 + ‖u‖) ^ (p + 1) * (2 ^ (p + 1) * (1 + |x| ^ (p + 1))) :=
          mul_le_mul_of_nonneg_left h2 (by positivity)
      _ = _ := by ring
  have h := scaledGaussian_hasDerivAt hc.measurable hg 1 hs
  simpa only [scaleMean, one_mul] using h

/-- First-order Taylor remainder of the Gaussian mean in the variance: quadratic, polynomial in the history. -/
lemma scaleMean_taylor {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) {q : ℝ} (hq : 0 < q) :
    ∃ K, 0 ≤ K ∧ ∀ (u : Fin k → ℝ) (v : ℝ), |v - q| ≤ q / 2 →
      |scaleMean ψ u (Real.sqrt v) - scaleMean ψ u (Real.sqrt q) -
          scaledGaussianSlope (fun y => ψ (sn u y)) 1 q * (v - q)| ≤
        K * (1 + ‖u‖) ^ (p + 1) * (v - q) ^ 2 := by
  obtain ⟨K, hK0, hK⟩ := slope_sub_le hψ hq
  refine ⟨K, hK0, fun u v hv => ?_⟩
  set sl := scaledGaussianSlope (fun y => ψ (sn u y)) 1 q
  set g : ℝ → ℝ := fun s => scaleMean ψ u (Real.sqrt s) - sl * s with hg
  have hmem : ∀ s ∈ Set.uIcc q v, |s - q| ≤ |v - q| := fun s hs => Set.abs_sub_left_of_mem_uIcc hs
  have hpos : ∀ s ∈ Set.uIcc q v, 0 < s := fun s hs => by
    have := (abs_le.1 ((hmem s hs).trans hv)).1
    linarith
  have hder : ∀ s ∈ Set.uIcc q v, HasDerivWithinAt g
      (scaledGaussianSlope (fun y => ψ (sn u y)) 1 s - sl) (Set.uIcc q v) s := fun s hs =>
    (((hasDerivAt_scaleMean hψ u (hpos s hs)).sub ((hasDerivAt_id s).const_mul sl)).congr_deriv
      (by simp)).hasDerivWithinAt
  have hb : ∀ s ∈ Set.uIcc q v, ‖scaledGaussianSlope (fun y => ψ (sn u y)) 1 s - sl‖ ≤
      K * (1 + ‖u‖) ^ (p + 1) * |v - q| := fun s hs => by
    rw [Real.norm_eq_abs]
    exact (hK u s ((hmem s hs).trans hv)).trans (mul_le_mul_of_nonneg_left (hmem s hs) (by positivity))
  have h := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le hder hb (convex_uIcc q v)
    Set.left_mem_uIcc Set.right_mem_uIcc
  rw [Real.norm_eq_abs, Real.norm_eq_abs] at h
  have e : g v - g q = scaleMean ψ u (Real.sqrt v) - scaleMean ψ u (Real.sqrt q) - sl * (v - q) := by
    simp only [hg]
    ring
  rw [e] at h
  calc _ ≤ K * (1 + ‖u‖) ^ (p + 1) * |v - q| * |v - q| := h
    _ = _ := by rw [mul_assoc, ← sq, sq_abs]

lemma slope_eq_condAvg {k : ℕ} (ψ : (Fin (k + 1) → ℝ) → ℝ) (q : ℝ) (u : Fin k → ℝ) :
    scaledGaussianSlope (fun y => ψ (sn u y)) 1 q =
      condAvg (fun y => (1 / (2 * q ^ 2)) * (ψ y * (y (Fin.last k) ^ 2 - q))) q.toNNReal u := by
  unfold scaledGaussianSlope condAvg
  refine integral_congr_ae (Eventually.of_forall fun x => ?_)
  simp only [one_mul, Fin.snoc_last]
  ring

lemma isPL_slope {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} (hψ : PLx ψ) (q : ℝ) :
    PLx (fun u => scaledGaussianSlope (fun y => ψ (sn u y)) 1 q) := by
  simp_rw [slope_eq_condAvg]
  exact (hψ.mul (PLx.last.sq.sub (PLx.const q))).const_mul (1 / (2 * q ^ 2)) |>.condAvg _

end TensorEngine.CLT
