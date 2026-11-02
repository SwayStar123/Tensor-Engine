/- The fresh Gaussian noise of one instruction: a pseudo-Lipschitz test at the new coordinate minus its mean
   given the history and the scale. Measurability, centring, variance and fourth-moment bounds. -/
import TensorEngine.Proofs.CLT.NetsorCLTScale

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Limits

local notation "sn" => Fin.snoc (α := fun _ => ℝ)

/-- ψ(u, √v Z) minus its mean over Z ~ N(0, 1), for a row x = (u, v). -/
def freshNoise {k : ℕ} (ψ : (Fin (k + 1) → ℝ) → ℝ) (x : (Fin k → ℝ) × ℝ) (z : ℝ) : ℝ :=
  ψ (sn x.1 (Real.sqrt x.2 * z)) - scaleMean ψ x.1 (Real.sqrt x.2)

lemma measurable_scaleMean {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} (hc : Continuous ψ) :
    Measurable fun x : (Fin k → ℝ) × ℝ => scaleMean ψ x.1 (Real.sqrt x.2) := by
  have hF : Continuous fun p : ((Fin k → ℝ) × ℝ) × ℝ => ψ (sn p.1.1 (Real.sqrt p.1.2 * p.2)) :=
    hc.comp (Continuous.finSnoc (continuous_fst.comp continuous_fst)
      ((Real.continuous_sqrt.comp (continuous_snd.comp continuous_fst)).mul continuous_snd))
  exact hF.stronglyMeasurable.integral_prod_right'.measurable

lemma measurable_freshNoise {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} (hc : Continuous ψ) :
    Measurable (Function.uncurry (freshNoise ψ)) := by
  have h1 : Continuous fun p : ((Fin k → ℝ) × ℝ) × ℝ => ψ (sn p.1.1 (Real.sqrt p.1.2 * p.2)) :=
    hc.comp (Continuous.finSnoc (continuous_fst.comp continuous_fst)
      ((Real.continuous_sqrt.comp (continuous_snd.comp continuous_fst)).mul continuous_snd))
  exact h1.measurable.sub ((measurable_scaleMean hc).comp measurable_fst)

lemma integral_freshNoise {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) (x : (Fin k → ℝ) × ℝ) :
    ∫ z, freshNoise ψ x z ∂gaussianReal 0 1 = 0 := by
  unfold freshNoise
  rw [integral_sub (integrable_snoc_mul hψ _ _) (integrable_const _)]
  simp [scaleMean]

lemma integral_freshNoise_sq {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) (x : (Fin k → ℝ) × ℝ) :
    ∫ z, freshNoise ψ x z ^ 2 ∂gaussianReal 0 1 = scaleVar ψ x.1 (Real.sqrt x.2) := by
  have h1 := integrable_snoc_mul hψ x.1 (Real.sqrt x.2)
  have h2 := integrable_snoc_mul hψ.sq x.1 (Real.sqrt x.2)
  set c := scaleMean ψ x.1 (Real.sqrt x.2) with hc
  have e : ∀ z, freshNoise ψ x z ^ 2 =
      ψ (sn x.1 (Real.sqrt x.2 * z)) ^ 2 - 2 * c * ψ (sn x.1 (Real.sqrt x.2 * z)) + c ^ 2 := by
    intro z
    simp only [freshNoise, hc]
    ring
  have hA : Integrable (fun z => ψ (sn x.1 (Real.sqrt x.2 * z)) ^ 2 -
      2 * c * ψ (sn x.1 (Real.sqrt x.2 * z))) (gaussianReal 0 1) := h2.sub (h1.const_mul _)
  simp_rw [e]
  rw [integral_add hA (integrable_const _), integral_sub h2 (h1.const_mul _),
    integral_const_mul, integral_const]
  simp only [scaleVar, probReal_univ, one_smul, ← hc]
  have : ∫ z, ψ (sn x.1 (Real.sqrt x.2 * z)) ∂gaussianReal 0 1 = c := rfl
  rw [this]
  ring

lemma abs_freshNoise_le {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) {R : ℝ} {x : (Fin k → ℝ) × ℝ} (hx : |Real.sqrt x.2| ≤ R) (z : ℝ) :
    |freshNoise ψ x z| ≤ ((|ψ 0| + |L|) * (1 + R) ^ (p + 1) * (1 + gMom (p + 1))) *
      (1 + ‖x.1‖) ^ (p + 1) * (1 + |z|) ^ (p + 1) := by
  have h1 := snoc_scale_growth hψ hx x.1 z
  have h2 := abs_scaleMean_le hψ hx x.1
  have hz : 1 ≤ (1 + |z|) ^ (p + 1) := one_le_pow₀ (by linarith [abs_nonneg z])
  have hg := gMom_nonneg (p + 1)
  unfold freshNoise
  refine (abs_sub _ _).trans ?_
  have : 0 ≤ (|ψ 0| + |L|) * (1 + R) ^ (p + 1) * (1 + ‖x.1‖) ^ (p + 1) * gMom (p + 1) := by
    have : 0 ≤ R := (abs_nonneg _).trans hx
    positivity
  nlinarith

lemma memLp_four_of_growth {f : ℝ → ℝ} (hf : Continuous f) {B : ℝ} {q : ℕ}
    (hb : ∀ z, |f z| ≤ B * (1 + |z|) ^ q) : MemLp f 4 (gaussianReal 0 1) := by
  refine (integrable_norm_rpow_iff hf.aestronglyMeasurable (by norm_num) (by norm_num)).1 ?_
  have hint : Integrable (fun z : ℝ => (B * (1 + |z|) ^ q) ^ 4) (gaussianReal 0 1) := by
    have := (integrable_one_add_abs_pow (4 * q) 1).const_mul (B ^ 4)
    refine this.congr (Eventually.of_forall fun z => ?_)
    simp only [mul_pow, ← pow_mul]
    ring_nf
  have e : ∀ z, ‖f z‖ ^ ((4 : ENNReal).toReal) = |f z| ^ 4 := by
    intro z
    have : ((4 : ENNReal).toReal) = ((4 : ℕ) : ℝ) := by norm_num
    rw [this, Real.rpow_natCast, Real.norm_eq_abs]
  simp_rw [e]
  refine Integrable.mono' hint (hf.abs.pow 4).aestronglyMeasurable (Eventually.of_forall fun z => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
  exact pow_le_pow_left₀ (abs_nonneg _) (hb z) 4

lemma integral_freshNoise_four_le {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) {R : ℝ} {x : (Fin k → ℝ) × ℝ} (hx : |Real.sqrt x.2| ≤ R) :
    ∫ z, freshNoise ψ x z ^ 4 ∂gaussianReal 0 1 ≤
      ((|ψ 0| + |L|) * (1 + R) ^ (p + 1) * (1 + gMom (p + 1))) ^ 4 * ((1 + ‖x.1‖) ^ (p + 1)) ^ 4 *
        gMom (4 * (p + 1)) := by
  set B := (|ψ 0| + |L|) * (1 + R) ^ (p + 1) * (1 + gMom (p + 1)) with hBdef
  have hbd : ∀ z, |freshNoise ψ x z| ≤ B * (1 + ‖x.1‖) ^ (p + 1) * (1 + |z|) ^ (p + 1) :=
    fun z => abs_freshNoise_le hψ hx z
  clear_value B
  have hint : Integrable (fun z : ℝ => (B * (1 + ‖x.1‖) ^ (p + 1) * (1 + |z|) ^ (p + 1)) ^ 4)
      (gaussianReal 0 1) := by
    have := (integrable_one_add_abs_pow (4 * (p + 1)) 1).const_mul (B ^ 4 * ((1 + ‖x.1‖) ^ (p + 1)) ^ 4)
    refine this.congr (Eventually.of_forall fun z => ?_)
    simp only [mul_pow, ← pow_mul]
    ring_nf
  have hle : ∀ z, freshNoise ψ x z ^ 4 ≤ (B * (1 + ‖x.1‖) ^ (p + 1) * (1 + |z|) ^ (p + 1)) ^ 4 := by
    intro z
    have h := hbd z
    have e : freshNoise ψ x z ^ 4 = |freshNoise ψ x z| ^ 4 := by
      rw [← abs_pow, abs_of_nonneg (by positivity)]
    rw [e]
    exact pow_le_pow_left₀ (abs_nonneg _) h 4
  have := integral_mono_of_nonneg (f := fun z => freshNoise ψ x z ^ 4)
    (Eventually.of_forall fun z => by positivity) hint (Eventually.of_forall hle)
  refine this.trans_eq ?_
  have e2 : ∀ z : ℝ, (B * (1 + ‖x.1‖) ^ (p + 1) * (1 + |z|) ^ (p + 1)) ^ 4 =
      (B ^ 4 * ((1 + ‖x.1‖) ^ (p + 1)) ^ 4) * (1 + |z|) ^ (4 * (p + 1)) := fun z => by ring
  simp_rw [e2]
  rw [integral_const_mul]
  rfl

end TensorEngine.CLT
