/- The R1h rate of the plain MLP at init for positively homogeneous φ (relu, leaky relu, id): G(v) = v G(1) and
   Var φ(Z)² = v² κ exactly, so the mean-square recursion of `Rates/MLP.lean` has the exact gain σ² G(1) and the
   exact conditional variance (constants `homConst`, `homMs` of `UsedOnceDefs.lean`). -/
import TensorEngine.Proofs.Rates.MLP
import TensorEngine.Proofs.Rates.UsedOnceDefs

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Rates

open Limits

/-- **Minkowski for a quadratic bound.** If E (r − P)² ≤ B (lower integral, P ≥ 0), then
    E (a r² + b (r − P)²) ≤ a (P + √B)² + b B. -/
lemma lintegral_quad_le {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (r : Ω → ℝ) {P B a b : ℝ} (hP : 0 ≤ P) (hB : 0 ≤ B) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (h : ∫⁻ ω, ENNReal.ofReal ((r ω - P) ^ 2) ∂μ ≤ ENNReal.ofReal B) :
    ∫⁻ ω, ENNReal.ofReal (a * r ω ^ 2 + b * (r ω - P) ^ 2) ∂μ
      ≤ ENNReal.ofReal (a * (P + Real.sqrt B) ^ 2 + b * B) := by
  have key : ∀ t : ℝ, 0 < t → ∫⁻ ω, ENNReal.ofReal (a * r ω ^ 2 + b * (r ω - P) ^ 2) ∂μ
      ≤ ENNReal.ofReal (a * ((1 + t) * P ^ 2) + (a * (1 + 1 / t) + b) * B) := by
    intro t ht
    refine lintegral_affine_le μ (fun ω => a * r ω ^ 2 + b * (r ω - P) ^ 2) (fun ω => (r ω - P) ^ 2)
      (by positivity) (by positivity) hB (fun ω => sq_nonneg _) (fun ω => ?_) h
    have h1 : r ω ^ 2 ≤ (1 + t) * P ^ 2 + (1 + 1 / t) * (r ω - P) ^ 2 := by
      rw [← sub_nonneg]
      have : (1 + t) * P ^ 2 + (1 + 1 / t) * (r ω - P) ^ 2 - r ω ^ 2 = (t * P - (r ω - P)) ^ 2 / t := by
        field_simp
        ring
      rw [this]
      positivity
    nlinarith [mul_le_mul_of_nonneg_left h1 ha]
  have hsB : Real.sqrt B ^ 2 = B := Real.sq_sqrt hB
  rcases hP.eq_or_lt with hP0 | hPpos
  · subst hP0
    refine (lintegral_affine_le μ (fun ω => a * r ω ^ 2 + b * (r ω - 0) ^ 2) (fun ω => (r ω - 0) ^ 2)
      (α := 0) (β := a + b) (le_refl 0) (by positivity) hB (fun ω => sq_nonneg _) (fun ω => ?_) h).trans_eq ?_
    · rw [sub_zero]
      nlinarith
    · congr 1
      have e : (0 + Real.sqrt B) ^ 2 = B := by rw [zero_add]; exact hsB
      rw [e]
      ring
  · rcases hB.lt_or_eq with hBpos | hB0
    · have hs : 0 < Real.sqrt B := Real.sqrt_pos.mpr hBpos
      refine (key (Real.sqrt B / P) (by positivity)).trans_eq ?_
      congr 1
      obtain ⟨s, hsdef⟩ : ∃ s, s = Real.sqrt B := ⟨_, rfl⟩
      rw [← hsdef] at hs hsB ⊢
      subst hsB
      field_simp
      ring
    · subst hB0
      rw [Real.sqrt_zero]
      refine ENNReal.le_of_forall_pos_le_add fun ε hε _ => ?_
      have ht : 0 < (ε : ℝ) / ((a + 1) * P ^ 2) := by positivity
      have hq : a / (a + 1) ≤ 1 := by
        rw [div_le_one (by positivity)]
        linarith
      calc ∫⁻ ω, ENNReal.ofReal (a * r ω ^ 2 + b * (r ω - P) ^ 2) ∂μ
          ≤ ENNReal.ofReal (a * ((1 + (ε : ℝ) / ((a + 1) * P ^ 2)) * P ^ 2)
              + (a * (1 + 1 / ((ε : ℝ) / ((a + 1) * P ^ 2))) + b) * 0) := key _ ht
        _ ≤ ENNReal.ofReal (a * (P + 0) ^ 2 + b * 0 + ε) := by
            refine ENNReal.ofReal_le_ofReal ?_
            have : a * ((1 + (ε : ℝ) / ((a + 1) * P ^ 2)) * P ^ 2) = a * P ^ 2 + a / (a + 1) * ε := by
              field_simp
            have e : a * (P + 0) ^ 2 + b * 0 = a * P ^ 2 := by ring
            rw [mul_zero, add_zero, this, e]
            linarith [mul_le_mul_of_nonneg_right hq ε.coe_nonneg]
        _ = ENNReal.ofReal (a * (P + 0) ^ 2 + b * 0) + ε := by
            rw [ENNReal.ofReal_add (by positivity) ε.coe_nonneg, ENNReal.ofReal_coe_nnreal]

/-! ### Exact Gaussian moments of a positively homogeneous φ -/

section Hom

variable {φ : ℝ → ℝ} {L : ℝ}

/-- E f(Z), Z ~ N(0, v), of a measurable f with f (s z) = s^k f z (s ≥ 0): (√v)^k E f(Z), Z ~ N(0, 1). -/
lemma gaussAvg_homog (f : ℝ → ℝ) (hm : Measurable f) (k : ℕ)
    (hf : ∀ s : ℝ, 0 ≤ s → ∀ z, f (s * z) = s ^ k * f z) (v : NNReal) :
    gaussAvg f v = (NNReal.sqrt v : ℝ) ^ k * gaussAvg f 1 := by
  have h1 : gaussAvg f 1 = ∫ z, f z ∂(gaussianReal 0 1) := rfl
  rw [gaussAvg_eq_std f hm v, h1, ← integral_const_mul]
  exact integral_congr_ae (Filter.Eventually.of_forall fun z => hf _ (NNReal.coe_nonneg _) z)

/-- E φ(Z)² = v G(1), Z ~ N(0, v). -/
lemma gaussAvg_hom_sq (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|)
    (hh : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y) (v : NNReal) :
    gaussAvg (fun z => φ z ^ 2) v = v * homG φ := by
  rw [gaussAvg_homog (fun z => φ z ^ 2) ((lip_continuous hφ).measurable.pow_const 2) 2
    (fun s hs z => by simp only [hh s z hs]; ring) v, ← NNReal.coe_pow, NNReal.sq_sqrt]
  rfl

/-- E φ(Z)⁴ = v² (κ + G(1)²), Z ~ N(0, v). -/
lemma gaussAvg_hom_fourth (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|)
    (hh : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y) (v : NNReal) :
    gaussAvg (fun z => φ z ^ 4) v = (v : ℝ) ^ 2 * (homKappa φ + homG φ ^ 2) := by
  rw [gaussAvg_homog (fun z => φ z ^ 4) ((lip_continuous hφ).measurable.pow_const 4) 4
    (fun s hs z => by simp only [hh s z hs]; ring) v, show (4 : ℕ) = 2 * 2 from rfl, pow_mul,
    ← NNReal.coe_pow, NNReal.sq_sqrt]
  simp only [homKappa]
  ring

/-- Var φ(Z)² = v² κ, Z ~ N(0, v). -/
lemma variance_hom (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|)
    (hh : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y) (v : NNReal) :
    Var[fun y => φ y ^ 2; gaussianReal 0 v] = (v : ℝ) ^ 2 * homKappa φ := by
  have hc := lip_continuous hφ
  rw [variance_eq_sub (memLp_two_of_growth (hc.measurable.pow_const 2) (growth_sq (lip_growth' hφ)) v)]
  have h4 : ∫ x, ((fun y => φ y ^ 2) ^ 2) x ∂(gaussianReal 0 v) = gaussAvg (fun z => φ z ^ 4) v := by
    refine integral_congr_ae (Filter.Eventually.of_forall fun y => ?_)
    simp only [Pi.pow_apply]
    ring
  rw [h4, gaussAvg_hom_fourth hφ hh]
  have h2 : ∫ x, (fun y => φ y ^ 2) x ∂(gaussianReal 0 v) = v * homG φ := gaussAvg_hom_sq hφ hh v
  rw [h2]
  ring

lemma homKappa_nonneg (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|)
    (hh : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y) : 0 ≤ homKappa φ := by
  have h := variance_hom hφ hh 1
  rw [NNReal.coe_one, one_pow, one_mul] at h
  rw [← h]
  exact variance_nonneg _ _

lemma postKernel_nonneg (σ : ℝ) (φ : ℝ → ℝ) {q0 : ℝ} (hq0 : 0 ≤ q0) : ∀ l, 0 ≤ postKernel σ φ q0 l
  | 0 => hq0
  | _ + 1 => integral_nonneg fun _ => sq_nonneg _

/-! ### The rate -/

/-- **The mean square of each layer's input, homogeneous φ.** As `post_mse` with the exact conditional variance
    and gain: E (ms(a^l) − P_l)² ≤ `homConst`_l / n. -/
theorem post_mse_hom (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|)
    (hh : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y) {n : ℕ} (hn : 0 < n) :
    ∀ l, ∫⁻ ω, ENNReal.ofReal ((Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)
        - postKernel σ φ (Ops.meanSquare d0 x) l) ^ 2) ∂(law d0 n l)
      ≤ ENNReal.ofReal (homConst σ φ (Ops.meanSquare d0 x) n l / n)
  | 0 => by
      have h0 : ∀ ω : Space d0 n 0, (Ops.meanSquare (fanIn d0 n 0) (post d0 n σ φ x 0 ω)
          - postKernel σ φ (Ops.meanSquare d0 x) 0) ^ 2 = 0 := fun ω => by
        simp only [post, postKernel, fanIn, sub_self]
        ring
      simp only [h0, ENNReal.ofReal_zero, lintegral_zero]
      exact zero_le
  | l + 1 => by
      have ih := post_mse_hom d0 x σ hφ hh hn l
      have hc := lip_continuous hφ
      set q0 := Ops.meanSquare d0 x with hq0
      have hq00 : 0 ≤ q0 := Ops.meanSquare_nonneg d0 x
      set P := postKernel σ φ q0 l with hP
      have hP0 : 0 ≤ P := postKernel_nonneg σ φ hq00 l
      set q := kernel σ φ q0 l with hqdef
      have hqP : q = σ ^ 2 * P := kernel_eq_postKernel σ φ q0 l
      have hq0' : 0 ≤ q := kernel_nonneg σ φ hq00 l
      set C := homConst σ φ q0 n l with hC
      have hC0 : 0 ≤ C := homConst_nonneg σ φ q0 n (homKappa_nonneg hφ hh) l
      have hκ := homKappa_nonneg hφ hh
      have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
      have hstep := layer_mse (law d0 n l) hn (post d0 n σ φ x l) σ (ψ := fun y => φ y ^ 2)
        (hc.measurable.pow_const 2) (fun v => memLp_two_of_growth (hc.measurable.pow_const 2)
          (growth_sq (lip_growth' hφ)) v) (postKernel σ φ q0 (l + 1))
      have hlhs : ∫⁻ ω, ENNReal.ofReal ((Ops.meanSquare (fanIn d0 n (l + 1)) (post d0 n σ φ x (l + 1) ω)
            - postKernel σ φ q0 (l + 1)) ^ 2) ∂(law d0 n (l + 1))
          = ∫⁻ z, ENNReal.ofReal (((∑ i, (fun y => φ y ^ 2) (Ops.linear (σ / Real.sqrt (fanIn d0 n l)) z.2
              (post d0 n σ φ x l z.1) i)) / n - postKernel σ φ q0 (l + 1)) ^ 2)
            ∂((law d0 n l).prod (weightLaw n (fanIn d0 n l))) := by
        have hfun : ∀ z : Space d0 n (l + 1), Ops.meanSquare (fanIn d0 n (l + 1)) (post d0 n σ φ x (l + 1) z)
            = (∑ i, (fun y => φ y ^ 2) (Ops.linear (σ / Real.sqrt (fanIn d0 n l)) z.2
              (post d0 n σ φ x l z.1) i)) / n := by
          intro z
          rw [Ops.meanSquare_eq]
          rfl
        simp_rw [hfun]
        rfl
      rw [hlhs]
      refine hstep.trans ?_
      -- the integrand is exactly a r² + b (r − P)²
      have hbound : ∀ ω, Var[fun y => φ y ^ 2; gaussianReal 0
            (σ ^ 2 * Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)).toNNReal] / n
          + (gaussAvg (fun y => φ y ^ 2) (σ ^ 2 * Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)).toNNReal
              - postKernel σ φ q0 (l + 1)) ^ 2
          = homKappa φ * σ ^ 4 / n * Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω) ^ 2
            + homG φ ^ 2 * σ ^ 4 * (Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω) - P) ^ 2 := by
        intro ω
        set r := Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)
        have hr : 0 ≤ r := Ops.meanSquare_nonneg _ _
        have hV : ((σ ^ 2 * r).toNNReal : ℝ) = σ ^ 2 * r := Real.coe_toNNReal _ (mul_nonneg (sq_nonneg _) hr)
        have hQ : ((q.toNNReal : NNReal) : ℝ) = q := Real.coe_toNNReal _ hq0'
        have hP1 : postKernel σ φ q0 (l + 1) = gaussAvg (fun y => φ y ^ 2) q.toNNReal := rfl
        rw [variance_hom hφ hh, gaussAvg_hom_sq hφ hh, hP1, gaussAvg_hom_sq hφ hh, hV, hQ, hqP]
        field_simp
      simp_rw [hbound]
      refine (lintegral_quad_le (law d0 n l) _ hP0 (div_nonneg hC0 hnpos.le) (by positivity)
        (by positivity) ih).trans_eq ?_
      congr 1
      show _ = σ ^ 4 * (homKappa φ * (P + Real.sqrt (C / n)) ^ 2 + homG φ ^ 2 * C) / n
      field_simp

end Hom

/-- **Mean square of the pre-activations, homogeneous φ** (relu, leaky relu, id):
    E (ms(h^(l+1)) − q_l)² ≤ `homMs`_l / n. -/
theorem mlp_init_rate_homogeneous (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) (φ : ℝ → ℝ) (L : ℝ)
    (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (hh : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y)
    (l n : ℕ) (hn : 0 < n) :
    ∫⁻ z, ENNReal.ofReal ((Ops.meanSquare n (pre d0 n σ φ x l z)
        - kernel σ φ (Ops.meanSquare d0 x) l) ^ 2) ∂(law d0 n (l + 1))
      ≤ ENNReal.ofReal (homMs σ φ (Ops.meanSquare d0 x) n l / n) := by
  have ih := post_mse_hom d0 x σ hφ hh hn l
  set q0 := Ops.meanSquare d0 x with hq0
  have hq00 : 0 ≤ q0 := Ops.meanSquare_nonneg d0 x
  set P := postKernel σ φ q0 l with hP
  have hP0 : 0 ≤ P := postKernel_nonneg σ φ hq00 l
  set q := kernel σ φ q0 l with hqdef
  have hqP : q = σ ^ 2 * P := kernel_eq_postKernel σ φ q0 l
  set C := homConst σ φ q0 n l with hC
  have hC0 : 0 ≤ C := homConst_nonneg σ φ q0 n (homKappa_nonneg hφ hh) l
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  have hstep := layer_mse (law d0 n l) hn (post d0 n σ φ x l) σ (ψ := fun y => y ^ 2) (by fun_prop)
    (fun v => memLp_two_of_growth (f := fun y : ℝ => y ^ 2) (by fun_prop) (C := 1) (p := 2)
      (fun y => by rw [abs_pow, one_mul]; linarith [sq_nonneg |y|]) v) q
  have hlhs : ∫⁻ z, ENNReal.ofReal ((Ops.meanSquare n (pre d0 n σ φ x l z) - q) ^ 2) ∂(law d0 n (l + 1))
      = ∫⁻ z, ENNReal.ofReal (((∑ i, (fun y : ℝ => y ^ 2) (Ops.linear (σ / Real.sqrt (fanIn d0 n l)) z.2
          (post d0 n σ φ x l z.1) i)) / n - q) ^ 2) ∂((law d0 n l).prod (weightLaw n (fanIn d0 n l))) := by
    have hfun : ∀ z : Space d0 n (l + 1), Ops.meanSquare n (pre d0 n σ φ x l z)
        = (∑ i, (fun y : ℝ => y ^ 2) (Ops.linear (σ / Real.sqrt (fanIn d0 n l)) z.2
          (post d0 n σ φ x l z.1) i)) / n := by
      intro z
      rw [Ops.meanSquare_eq]
      rfl
    simp_rw [hfun]
    rfl
  rw [hlhs]
  refine hstep.trans ?_
  have hbound : ∀ ω, Var[fun y : ℝ => y ^ 2; gaussianReal 0
        (σ ^ 2 * Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)).toNNReal] / n
      + (gaussAvg (fun y : ℝ => y ^ 2) (σ ^ 2 * Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)).toNNReal
          - q) ^ 2
      = 2 * σ ^ 4 / n * Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω) ^ 2
        + σ ^ 4 * (Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω) - P) ^ 2 := by
    intro ω
    set r := Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)
    have hr : 0 ≤ r := Ops.meanSquare_nonneg _ _
    have hV : ((σ ^ 2 * r).toNNReal : ℝ) = σ ^ 2 * r := Real.coe_toNNReal _ (mul_nonneg (sq_nonneg _) hr)
    rw [variance_sq_gaussianReal, gaussAvg_sq, hV, hqP]
    field_simp
  simp_rw [hbound]
  refine (lintegral_quad_le (law d0 n l) _ hP0 (div_nonneg hC0 hnpos.le) (by positivity)
    (by positivity) ih).trans_eq ?_
  congr 1
  show _ = σ ^ 4 * (2 * (P + Real.sqrt (C / n)) ^ 2 + C) / n
  field_simp

end TensorEngine.Rates
