/- Gaussian averages of a pseudo-Lipschitz test along the last coordinate at scale r: size, dependence on the
   scale, and the resulting variance, all with polynomial growth in the history. -/
import TensorEngine.Proofs.Limits.GaussianRows

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Limits

local notation "sn" => Fin.snoc (α := fun _ => ℝ)

/-- E ψ(u, r Z), Z ~ N(0, 1). -/
def scaleMean {k : ℕ} (ψ : (Fin (k + 1) → ℝ) → ℝ) (u : Fin k → ℝ) (r : ℝ) : ℝ :=
  ∫ z, ψ (sn u (r * z)) ∂gaussianReal 0 1

/-- Var ψ(u, r Z), Z ~ N(0, 1). -/
def scaleVar {k : ℕ} (ψ : (Fin (k + 1) → ℝ) → ℝ) (u : Fin k → ℝ) (r : ℝ) : ℝ :=
  ∫ z, ψ (sn u (r * z)) ^ 2 ∂gaussianReal 0 1 - scaleMean ψ u r ^ 2

/-- The Gaussian moment E (1 + |Z|)^q. -/
def gMom (q : ℕ) : ℝ := ∫ z, (1 + |z|) ^ q ∂gaussianReal 0 1

lemma gMom_nonneg (q : ℕ) : 0 ≤ gMom q :=
  integral_nonneg fun z => by positivity

lemma condAvg_eq_scaleMean {k : ℕ} (ψ : (Fin (k + 1) → ℝ) → ℝ) (hc : Continuous ψ) (v : NNReal)
    (u : Fin k → ℝ) : condAvg ψ v u = scaleMean ψ u (NNReal.sqrt v) := by
  unfold condAvg scaleMean
  have hc' : Continuous fun z => ψ (sn u z) := hc.comp (continuous_const.finSnoc continuous_id)
  rw [gaussianReal_eq_map_sqrt v, integral_map (by fun_prop) hc'.aestronglyMeasurable]

lemma abs_integral_le_gMom {h : ℝ → ℝ} {c : ℝ} {q : ℕ} (hb : ∀ z, |h z| ≤ c * (1 + |z|) ^ q) :
    |∫ z, h z ∂gaussianReal 0 1| ≤ c * gMom q := by
  have hint : Integrable (fun z : ℝ => c * (1 + |z|) ^ q) (gaussianReal 0 1) :=
    (integrable_one_add_abs_pow q 1).const_mul c
  have := norm_integral_le_of_norm_le (f := h) hint (Eventually.of_forall fun z => by
    simpa only [Real.norm_eq_abs] using hb z)
  rwa [Real.norm_eq_abs, integral_const_mul] at this

lemma snoc_scale_growth {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) {R r : ℝ} (hr : |r| ≤ R) (u : Fin k → ℝ) (z : ℝ) :
    |ψ (sn u (r * z))| ≤
      (|ψ 0| + |L|) * (1 + R) ^ (p + 1) * (1 + ‖u‖) ^ (p + 1) * (1 + |z|) ^ (p + 1) := by
  have hR : 0 ≤ R := (abs_nonneg r).trans hr
  have hg := hψ.growth (sn u (r * z))
  have h1 := one_add_norm_snoc_le u (r * z)
  have haz : 1 + |r * z| ≤ (1 + R) * (1 + |z|) := by
    rw [abs_mul]
    nlinarith [abs_nonneg z, mul_le_mul_of_nonneg_right hr (abs_nonneg z), abs_nonneg r]
  have hb : 1 + ‖(sn u (r * z) : Fin (k + 1) → ℝ)‖ ≤ (1 + ‖u‖) * ((1 + R) * (1 + |z|)) :=
    h1.trans (mul_le_mul_of_nonneg_left haz (by positivity))
  calc |ψ (sn u (r * z))|
      ≤ (|ψ 0| + |L|) * (1 + ‖(sn u (r * z) : Fin (k + 1) → ℝ)‖) ^ (p + 1) := hg
    _ ≤ (|ψ 0| + |L|) * ((1 + ‖u‖) * ((1 + R) * (1 + |z|))) ^ (p + 1) := by gcongr
    _ = _ := by
        rw [mul_pow, mul_pow]
        ring

lemma snoc_scale_diff {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) {R a b : ℝ} (ha : |a| ≤ R) (hb : |b| ≤ R) (u : Fin k → ℝ) (z : ℝ) :
    |ψ (sn u (a * z)) - ψ (sn u (b * z))| ≤
      |L| * 2 ^ p * (1 + R) ^ p * (1 + ‖u‖) ^ p * |a - b| * (1 + |z|) ^ (p + 1) := by
  have hR : 0 ≤ R := (abs_nonneg a).trans ha
  have h := hψ.abs_const (sn u (a * z)) (sn u (b * z))
  have h1 := norm_snoc_le u (a * z)
  have h2 := norm_snoc_le u (b * z)
  have haz : |a * z| ≤ R * |z| := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right ha (abs_nonneg z)
  have hbz : |b * z| ≤ R * |z| := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right hb (abs_nonneg z)
  have hw : 1 + ‖(sn u (a * z) : Fin (k + 1) → ℝ)‖ + ‖(sn u (b * z) : Fin (k + 1) → ℝ)‖ ≤
      2 * (1 + ‖u‖) * (1 + R) * (1 + |z|) := by
    nlinarith [abs_nonneg z, norm_nonneg u, mul_nonneg hR (abs_nonneg z),
      mul_nonneg (norm_nonneg u) (mul_nonneg hR (abs_nonneg z)), mul_nonneg (norm_nonneg u) hR,
      mul_nonneg (norm_nonneg u) (abs_nonneg z)]
  have hd : ‖(sn u (a * z) : Fin (k + 1) → ℝ) - sn u (b * z)‖ ≤ |a - b| * (1 + |z|) := by
    refine (norm_snoc_sub_right u _ _).trans ?_
    rw [← sub_mul, abs_mul]
    gcongr
    linarith
  calc |ψ (sn u (a * z)) - ψ (sn u (b * z))|
      ≤ |L| * (1 + ‖(sn u (a * z) : Fin (k + 1) → ℝ)‖ + ‖(sn u (b * z) : Fin (k + 1) → ℝ)‖) ^ p *
        ‖(sn u (a * z) : Fin (k + 1) → ℝ) - sn u (b * z)‖ := h
    _ ≤ |L| * (2 * (1 + ‖u‖) * (1 + R) * (1 + |z|)) ^ p * (|a - b| * (1 + |z|)) := by
        gcongr
    _ = _ := by
        rw [mul_pow, mul_pow, mul_pow, pow_succ]
        ring

lemma abs_scaleMean_le {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) {R r : ℝ} (hr : |r| ≤ R) (u : Fin k → ℝ) :
    |scaleMean ψ u r| ≤ (|ψ 0| + |L|) * (1 + R) ^ (p + 1) * (1 + ‖u‖) ^ (p + 1) * gMom (p + 1) :=
  abs_integral_le_gMom fun z => by
    have := snoc_scale_growth hψ hr u z
    linarith

lemma abs_scaleMean_sub_le {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) {R a b : ℝ} (ha : |a| ≤ R) (hb : |b| ≤ R) (u : Fin k → ℝ) :
    |scaleMean ψ u a - scaleMean ψ u b| ≤
      |L| * 2 ^ p * (1 + R) ^ p * (1 + ‖u‖) ^ p * |a - b| * gMom (p + 1) := by
  unfold scaleMean
  rw [← integral_sub (integrable_snoc_mul hψ u a) (integrable_snoc_mul hψ u b)]
  exact abs_integral_le_gMom fun z => snoc_scale_diff hψ ha hb u z

lemma scaleVar_sub_le {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) {R : ℝ} (hR : 0 ≤ R) :
    ∃ K, 0 ≤ K ∧ ∀ (u : Fin k → ℝ) (a b : ℝ), |a| ≤ R → |b| ≤ R →
      |scaleVar ψ u a - scaleVar ψ u b| ≤ K * (1 + ‖u‖) ^ (2 * p + 1) * |a - b| := by
  set A1 := (|ψ 0| + |L|) * (1 + R) ^ (p + 1) with hA1
  set A2 := |L| * 2 ^ p * (1 + R) ^ p with hA2
  have hA1p : 0 ≤ A1 := by positivity
  have hA2p : 0 ≤ A2 := by positivity
  have hg1 := gMom_nonneg (2 * p + 2)
  have hg2 := gMom_nonneg (p + 1)
  refine ⟨2 * A1 * A2 * (gMom (2 * p + 2) + gMom (p + 1) ^ 2), by positivity, fun u a b ha hb => ?_⟩
  have hia := integrable_snoc_mul hψ.sq u a
  have hib := integrable_snoc_mul hψ.sq u b
  have hsq : |∫ z, ψ (sn u (a * z)) ^ 2 ∂gaussianReal 0 1 - ∫ z, ψ (sn u (b * z)) ^ 2 ∂gaussianReal 0 1|
      ≤ 2 * A1 * A2 * (1 + ‖u‖) ^ (2 * p + 1) * |a - b| * gMom (2 * p + 2) := by
    rw [← integral_sub hia hib]
    refine abs_integral_le_gMom fun z => ?_
    have h1 := snoc_scale_diff hψ ha hb u z
    have h2 := snoc_scale_growth hψ ha u z
    have h3 := snoc_scale_growth hψ hb u z
    calc |ψ (sn u (a * z)) ^ 2 - ψ (sn u (b * z)) ^ 2|
        = |ψ (sn u (a * z)) - ψ (sn u (b * z))| * |ψ (sn u (a * z)) + ψ (sn u (b * z))| := by
          rw [← abs_mul]
          congr 1
          ring
      _ ≤ (A2 * (1 + ‖u‖) ^ p * |a - b| * (1 + |z|) ^ (p + 1)) *
          (2 * (A1 * (1 + ‖u‖) ^ (p + 1) * (1 + |z|) ^ (p + 1))) := by
          refine mul_le_mul h1 ?_ (abs_nonneg _) (by positivity)
          refine (abs_add_le _ _).trans ?_
          linarith
      _ = _ := by ring
  have hm : |scaleMean ψ u a ^ 2 - scaleMean ψ u b ^ 2|
      ≤ 2 * A1 * A2 * (1 + ‖u‖) ^ (2 * p + 1) * |a - b| * gMom (p + 1) ^ 2 := by
    have h1 := abs_scaleMean_sub_le hψ ha hb u
    have h2 := abs_scaleMean_le hψ ha u
    have h3 := abs_scaleMean_le hψ hb u
    calc |scaleMean ψ u a ^ 2 - scaleMean ψ u b ^ 2|
        = |scaleMean ψ u a - scaleMean ψ u b| * |scaleMean ψ u a + scaleMean ψ u b| := by
          rw [← abs_mul]
          congr 1
          ring
      _ ≤ (A2 * (1 + ‖u‖) ^ p * |a - b| * gMom (p + 1)) *
          (2 * (A1 * (1 + ‖u‖) ^ (p + 1) * gMom (p + 1))) := by
          refine mul_le_mul h1 ?_ (abs_nonneg _) (by positivity)
          refine (abs_add_le _ _).trans ?_
          linarith
      _ = _ := by ring
  unfold scaleVar
  have e : ∀ x y m n : ℝ, (x - m) - (y - n) = (x - y) - (m - n) := fun _ _ _ _ => by ring
  rw [e]
  refine (abs_sub _ _).trans ?_
  nlinarith

end TensorEngine.CLT
