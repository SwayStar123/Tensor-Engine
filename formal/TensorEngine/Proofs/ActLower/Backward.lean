/- Gaussian lower bounds for E φ'(z)², z ~ N(0, v), of the executed backward maps not covered by
   `Proofs/ActLower/Gaussian.lean`: abs, leaky ReLU, relu6, hardsigmoid, hardswish, gelu_tanh, sin, bounded_decay
   (φ' = `Ops.<act>Vjp 1`), and their independence factorisation (each map is dy · φ'(x), `mul_sq_indep`).

   The generic step (`gauss_sq_lower_interval`, `gauss_sq_lower_half`): pairing z with −z (`integral_symmetrize`), a
   lower bound c ≤ φ(z)² + φ(−z)² on (0, r) gives E φ(z)² ≥ (c/2)(1 − v/r²) for v ≠ 0 (the minorant c (1 − z²/r²) of
   the indicator of 0 < |z| < r, Chebyshev's), and c/2 when it holds on all of (0, ∞). -/
import Mathlib.Analysis.Complex.ExponentialBounds
import TensorEngine.Proofs.ActLower.Moments
import TensorEngine.Proofs.Elementwise

open MeasureTheory ProbabilityTheory

namespace TensorEngine.ActLower

open Ops

/-! ### The generic step -/

lemma integrable_sq_of_le {μ : Measure ℝ} [IsFiniteMeasure μ] {f : ℝ → ℝ} (hf : Measurable f) {B : ℝ}
    (hB : ∀ z, f z ^ 2 ≤ B) : Integrable (fun z => f z ^ 2) μ :=
  (integrable_const B).mono' (hf.pow_const 2).aestronglyMeasurable (Filter.Eventually.of_forall fun z => by
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    exact hB z)

/-- Pairing z with −z under N(0, v), v ≠ 0: a minorant g of φ(z)² + φ(−z)² off 0 gives E g / 2 ≤ E φ². -/
theorem gauss_sq_lower_pair {f g : ℝ → ℝ} (hf : Measurable f) {B : ℝ} (hB : ∀ z, f z ^ 2 ≤ B) {v : NNReal}
    (hg : Integrable g (gaussianReal 0 v)) (h : ∀ z, z ≠ 0 → g z ≤ f z ^ 2 + f (-z) ^ 2) (hv : v ≠ 0) :
    (∫ z, g z ∂(gaussianReal 0 v)) / 2 ≤ ∫ z, f z ^ 2 ∂(gaussianReal 0 v) := by
  have hI : Integrable (fun z => f z ^ 2) (gaussianReal 0 v) := integrable_sq_of_le hf hB
  have hneg : Integrable (fun z => f (-z) ^ 2) (gaussianReal 0 v) :=
    integrable_sq_of_le (hf.comp measurable_neg) fun z => hB (-z)
  rw [integral_symmetrize v (fun z => f z ^ 2) (hf.pow_const 2) hI]
  have h0 : gaussianReal 0 v {0} = 0 := by
    have := nullSingletonClass_gaussianReal (μ := 0) hv
    exact measure_singleton 0
  have hae : ∀ᵐ z ∂(gaussianReal 0 v), g z ≤ f z ^ 2 + f (-z) ^ 2 := by
    filter_upwards [measure_eq_zero_iff_ae_notMem.mp h0] with z hz
    exact h z (by simpa using hz)
  have := integral_mono_ae hg (hI.add hneg) hae
  simp only [Pi.add_apply] at this
  linarith

/-- **The generic lower bound**: c ≤ φ(z)² + φ(−z)² on (0, r) (c ≥ 0, φ² bounded) gives
    (c/2)(1 − v/r²) ≤ E φ(z)² for z ~ N(0, v), v ≠ 0. -/
theorem gauss_sq_lower_interval {f : ℝ → ℝ} (hf : Measurable f) {B : ℝ} (hB : ∀ z, f z ^ 2 ≤ B) {c r : ℝ}
    (hc : 0 ≤ c) (hr : 0 < r) (h : ∀ z, 0 < z → z < r → c ≤ f z ^ 2 + f (-z) ^ 2) {v : NNReal} (hv : v ≠ 0) :
    c / 2 * (1 - v / r ^ 2) ≤ ∫ z, f z ^ 2 ∂(gaussianReal 0 v) := by
  have hr2 : 0 < r ^ 2 := by positivity
  have hg : Integrable (fun z : ℝ => c * (1 - z ^ 2 / r ^ 2)) (gaussianReal 0 v) :=
    ((integrable_const 1).sub ((integrable_sq_gauss v).div_const _)).const_mul c
  have hint : ∫ z, c * (1 - z ^ 2 / r ^ 2) ∂(gaussianReal 0 v) = c * (1 - v / r ^ 2) := by
    rw [integral_const_mul, integral_sub (integrable_const 1) ((integrable_sq_gauss v).div_const _),
      integral_div, integral_sq_gauss]
    simp
  have key := gauss_sq_lower_pair hf hB hg (fun z hz => ?_) hv
  · rw [hint] at key
    linarith
  have hs := add_nonneg (sq_nonneg (f z)) (sq_nonneg (f (-z)))
  rcases le_or_gt r |z| with hzr | hzr
  · have : r ^ 2 ≤ z ^ 2 := by nlinarith [sq_abs z, abs_nonneg z]
    have : 1 - z ^ 2 / r ^ 2 ≤ 0 := by rw [sub_nonpos, le_div_iff₀ hr2]; linarith
    nlinarith
  · have hle : c * (1 - z ^ 2 / r ^ 2) ≤ c := by
      have : 0 ≤ z ^ 2 / r ^ 2 := by positivity
      nlinarith
    refine hle.trans ?_
    rcases lt_or_gt_of_ne hz with hn | hp
    · have := h (-z) (by linarith) (by linarith [neg_abs_le z, abs_lt.1 hzr])
      rw [neg_neg] at this
      linarith
    · exact h z hp (lt_of_le_of_lt (le_abs_self z) hzr)

/-- c ≤ φ(z)² + φ(−z)² on all of (0, ∞) gives c/2 ≤ E φ(z)², z ~ N(0, v), v ≠ 0. -/
theorem gauss_sq_lower_half {f : ℝ → ℝ} (hf : Measurable f) {B : ℝ} (hB : ∀ z, f z ^ 2 ≤ B) {c : ℝ}
    (h : ∀ z, 0 < z → c ≤ f z ^ 2 + f (-z) ^ 2) {v : NNReal} (hv : v ≠ 0) :
    c / 2 ≤ ∫ z, f z ^ 2 ∂(gaussianReal 0 v) := by
  have key := gauss_sq_lower_pair hf hB (integrable_const c) (fun z hz => ?_) hv
  · simpa using key
  rcases lt_or_gt_of_ne hz with hn | hp
  · have := h (-z) (by linarith)
    rw [neg_neg] at this
    linarith
  · exact h z hp

/-! ### The backward maps factor through dy -/

lemma absVjp_one (x : ℝ) : absVjp 1 x = reluVjp 1 x - reluVjp 1 (-x) := by
  rw [absVjp_real, reluVjp_real, reluVjp_real]
  rcases lt_trichotomy x 0 with h | h | h
  · simp [Real.sign_of_neg h, h.not_gt, neg_pos.2 h]
  · simp [h]
  · simp [Real.sign_of_pos h, h, (neg_neg_of_pos h).not_gt]

lemma measurable_absVjp_one : Measurable fun x : ℝ => absVjp 1 x := by
  simp_rw [absVjp_one]
  exact measurable_reluVjp_one.sub (measurable_reluVjp_one.comp measurable_neg)

lemma measurable_leakyReluVjp_one (s : ℝ) : Measurable fun x : ℝ => leakyReluVjp s 1 x := by
  simp_rw [leakyReluVjp_real]
  exact Measurable.ite measurableSet_Ioi measurable_const measurable_const

lemma measurable_relu6Vjp_one : Measurable fun x : ℝ => relu6Vjp 1 x := by
  simp_rw [relu6Vjp_real]
  exact Measurable.ite measurableSet_Ioo measurable_const measurable_const

lemma measurable_hardSigmoidVjp_one : Measurable fun x : ℝ => hardSigmoidVjp 1 x := by
  simp_rw [hardSigmoidVjp_real]
  exact Measurable.ite measurableSet_Ioo measurable_const measurable_const

lemma measurable_hardswishVjp_one : Measurable fun x : ℝ => hardswishVjp 1 x := by
  simp_rw [hardswishVjp_real]
  exact Measurable.ite measurableSet_Iic measurable_const
    (Measurable.ite measurableSet_Iio (by fun_prop) measurable_const)

lemma measurable_geluTanhVjp_one : Measurable fun x : ℝ => geluTanhVjp 1 x := by
  simp_rw [geluTanhVjp_real]
  fun_prop

lemma measurable_sinVjp_one : Measurable fun x : ℝ => sinVjp 1 x := by
  simp_rw [sinVjp_real]
  fun_prop

lemma measurable_boundedDecayVjp_one : Measurable fun x : ℝ => boundedDecayVjp 1 x := by
  simp_rw [boundedDecayVjp_real, sigmoid_real]
  have he : Measurable fun x : ℝ => Real.exp (-5 * Real.sigmoid x) := by fun_prop
  refine Measurable.mul (Measurable.mul (Measurable.mul (Measurable.mul ?_ he) measurable_const) (by fun_prop))
    (by fun_prop)
  exact Measurable.ite (measurableSet_lt he measurable_const) measurable_const
    (Measurable.ite (measurableSet_lt measurable_const he) measurable_const measurable_const)

/-- The newly covered backward maps, for an incoming gradient G independent of the pre-activation X:
    E[vjp(G, X)²] = E[G²] · E[vjp(1, X)²]. -/
theorem vjp_sq_indep_more {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (G X : Ω → ℝ) (hG : Measurable G) (hX : Measurable X) (hGX : IndepFun G X) :
    ∫ ω, (absVjp (G ω) (X ω)) ^ 2 = (∫ ω, G ω ^ 2) * ∫ ω, (absVjp 1 (X ω)) ^ 2 ∧
    ∫ ω, (relu6Vjp (G ω) (X ω)) ^ 2 = (∫ ω, G ω ^ 2) * ∫ ω, (relu6Vjp 1 (X ω)) ^ 2 ∧
    ∫ ω, (hardSigmoidVjp (G ω) (X ω)) ^ 2 = (∫ ω, G ω ^ 2) * ∫ ω, (hardSigmoidVjp 1 (X ω)) ^ 2 ∧
    ∫ ω, (hardswishVjp (G ω) (X ω)) ^ 2 = (∫ ω, G ω ^ 2) * ∫ ω, (hardswishVjp 1 (X ω)) ^ 2 ∧
    ∫ ω, (geluTanhVjp (G ω) (X ω)) ^ 2 = (∫ ω, G ω ^ 2) * ∫ ω, (geluTanhVjp 1 (X ω)) ^ 2 ∧
    ∫ ω, (sinVjp (G ω) (X ω)) ^ 2 = (∫ ω, G ω ^ 2) * ∫ ω, (sinVjp 1 (X ω)) ^ 2 ∧
    ∫ ω, (boundedDecayVjp (G ω) (X ω)) ^ 2 = (∫ ω, G ω ^ 2) * ∫ ω, (boundedDecayVjp 1 (X ω)) ^ 2 ∧
    ∀ s : ℝ, ∫ ω, (leakyReluVjp s (G ω) (X ω)) ^ 2 = (∫ ω, G ω ^ 2) * ∫ ω, (leakyReluVjp s 1 (X ω)) ^ 2 := by
  have fac : ∀ (f : ℝ → ℝ → ℝ), (∀ dy x, f dy x = dy * f 1 x) → Measurable (fun x => f 1 x) →
      ∫ ω, (f (G ω) (X ω)) ^ 2 = (∫ ω, G ω ^ 2) * ∫ ω, (f 1 (X ω)) ^ 2 := fun f hf hm => by
    simp_rw [hf (G _)]
    exact mul_sq_indep G X hG hX hGX _ hm
  refine ⟨fac _ (fun dy x => ?_) measurable_absVjp_one, fac _ (fun dy x => ?_) measurable_relu6Vjp_one,
    fac _ (fun dy x => ?_) measurable_hardSigmoidVjp_one, fac _ (fun dy x => ?_) measurable_hardswishVjp_one,
    fac _ (fun dy x => ?_) measurable_geluTanhVjp_one, fac _ (fun dy x => ?_) measurable_sinVjp_one,
    fac _ (fun dy x => ?_) measurable_boundedDecayVjp_one,
    fun s => fac _ (fun dy x => ?_) (measurable_leakyReluVjp_one s)⟩
  · rw [absVjp_real, absVjp_real]; ring
  · rw [relu6Vjp_real, relu6Vjp_real]; split_ifs <;> ring
  · rw [hardSigmoidVjp_real, hardSigmoidVjp_real]; split_ifs <;> ring
  · rw [hardswishVjp_real, hardswishVjp_real]; split_ifs <;> ring
  · rw [geluTanhVjp_real, geluTanhVjp_real]; ring
  · rw [sinVjp_real, sinVjp_real]; ring
  · rw [boundedDecayVjp_real, boundedDecayVjp_real]; split_ifs <;> ring
  · rw [leakyReluVjp_real, leakyReluVjp_real]; split_ifs <;> ring

/-! ### Gaussian lower bounds of E φ'(z)², z ~ N(0, v) -/

/-- (dy = 1) the backward's bound from `act_backward`: |vjp(1, x)| ≤ c. -/
lemma vjp_one_sq_le {f : ℝ → ℝ → ℝ} {c : ℝ}
    (h : ∀ x : ℝ, meanSquare 1 (fun _ : Fin 1 => f 1 x) ≤ c ^ 2 * meanSquare 1 (fun _ : Fin 1 => (1 : ℝ))) (x : ℝ) :
    f 1 x ^ 2 ≤ c ^ 2 := by
  simpa [meanSquare_eq] using h x

/-- abs' = sgn: E abs'(z)² = P(z ≠ 0) = 1 (v ≠ 0). -/
theorem gauss_absVjp_sq {v : NNReal} (hv : v ≠ 0) : ∫ z, (absVjp 1 z) ^ 2 ∂(gaussianReal 0 v) = 1 := by
  have e : ∀ z : ℝ, (absVjp 1 z) ^ 2 = (reluVjp 1 z) ^ 2 + (reluVjp 1 (-z)) ^ 2 := fun z => by
    rw [absVjp_one, reluVjp_real, reluVjp_real]
    split_ifs with h1 h2 <;> first | (exfalso; linarith) | ring
  have hm : Measurable fun z : ℝ => (reluVjp 1 z) ^ 2 := measurable_reluVjp_one.pow_const 2
  have hb : ∀ z : ℝ, (reluVjp 1 z) ^ 2 ≤ 1 := fun z => by rw [reluVjp_one_sq]; split_ifs <;> norm_num
  have hI : Integrable (fun z : ℝ => (reluVjp 1 z) ^ 2) (gaussianReal 0 v) :=
    integrable_sq_of_le measurable_reluVjp_one hb
  have hneg : Integrable (fun z : ℝ => (reluVjp 1 (-z)) ^ 2) (gaussianReal 0 v) :=
    integrable_sq_of_le (measurable_reluVjp_one.comp measurable_neg) fun z => hb (-z)
  simp_rw [e]
  rw [integral_add hI hneg, integral_comp_neg_gauss v (fun z => (reluVjp 1 z) ^ 2) hm, gauss_reluVjp_sq v hv]
  norm_num

/-- leaky ReLU at slope s ∈ [0, 1]: |φ'| ≥ s everywhere, so s² ≤ E φ'(X)² on any law. -/
theorem leakyReluVjp_sq_lower (s : ℝ) (μ : Measure ℝ) [IsProbabilityMeasure μ] (h0 : 0 ≤ s) (h1 : s ≤ 1) :
    s ^ 2 ≤ ∫ z, (leakyReluVjp s 1 z) ^ 2 ∂μ := by
  have hp : ∀ z, s ^ 2 ≤ (leakyReluVjp s 1 z) ^ 2 := fun z => by
    rw [leakyReluVjp_real]; split_ifs <;> nlinarith
  have hb : ∀ z, (leakyReluVjp s 1 z) ^ 2 ≤ 1 := fun z => by
    rw [leakyReluVjp_real]; split_ifs <;> nlinarith
  have := integral_mono (integrable_const (μ := μ) (s ^ 2)) (integrable_sq_of_le (measurable_leakyReluVjp_one s) hb) hp
  simpa using this

/-- relu6' = 1 on (0, 6): (1/2)(1 − v/36) ≤ E relu6'(z)². -/
theorem gauss_relu6Vjp_sq {v : NNReal} (hv : v ≠ 0) :
    1 / 2 * (1 - v / 36) ≤ ∫ z, (relu6Vjp 1 z) ^ 2 ∂(gaussianReal 0 v) := by
  have h := gauss_sq_lower_interval measurable_relu6Vjp_one (B := 1)
    (fun z => by rw [relu6Vjp_real]; split_ifs <;> norm_num) (c := 1) (r := 6) zero_le_one (by norm_num)
    (fun z h0 h6 => by rw [relu6Vjp_real, ite_eq_left ⟨h0, h6⟩]; nlinarith [sq_nonneg (relu6Vjp 1 (-z))]) hv
  norm_num at h ⊢
  linarith

/-- hardsigmoid' = fl32(1/6) ≥ 1/6 on (−3, 3): (1/36)(1 − v/9) ≤ E hardsigmoid'(z)². -/
theorem gauss_hardSigmoidVjp_sq {v : NNReal} (hv : v ≠ 0) :
    1 / 36 * (1 - v / 9) ≤ ∫ z, (hardSigmoidVjp 1 z) ^ 2 ∂(gaussianReal 0 v) := by
  have h := gauss_sq_lower_interval measurable_hardSigmoidVjp_one (B := 1)
    (fun z => by rw [hardSigmoidVjp_real]; split_ifs <;> norm_num) (c := 1 / 18) (r := 3) (by norm_num)
    (by norm_num) (fun z h0 h3 => by
      rw [hardSigmoidVjp_real, hardSigmoidVjp_real, ite_eq_left ⟨by linarith, h3⟩, ite_eq_left ⟨by linarith, by linarith⟩]
      norm_num) hv
  norm_num at h ⊢
  linarith

/-- hardswish' ≥ 1/2 on (0, ∞): 1/8 ≤ E hardswish'(z)², every v ≠ 0. -/
theorem gauss_hardswishVjp_sq {v : NNReal} (hv : v ≠ 0) :
    1 / 8 ≤ ∫ z, (hardswishVjp 1 z) ^ 2 ∂(gaussianReal 0 v) := by
  have h := gauss_sq_lower_half measurable_hardswishVjp_one (B := 9 / 4)
    (fun z => by
      rw [hardswishVjp_real]
      split_ifs with h1 h2
      · norm_num
      · nlinarith
      · norm_num) (c := 1 / 4)
    (fun z hz => by
      have hp : 1 / 4 ≤ (hardswishVjp 1 z) ^ 2 := by
        rw [hardswishVjp_real]
        split_ifs with h1 h2
        · linarith
        · nlinarith
        · norm_num
      nlinarith [sq_nonneg (hardswishVjp 1 (-z))]) hv
  linarith

/-- gelu_tanh' = (1 + t)/2 + (z/2)(1 − t²) β (1 + 3κ z²) ≥ 1/2 on (0, ∞) (t = tanh(β (z + κ z³)) ≥ 0):
    1/8 ≤ E gelu_tanh'(z)², every v ≠ 0. -/
theorem gauss_geluTanhVjp_sq {v : NNReal} (hv : v ≠ 0) :
    1 / 8 ≤ ∫ z, (geluTanhVjp 1 z) ^ 2 ∂(gaussianReal 0 v) := by
  have hB := vjp_one_sq_le (f := geluTanhVjp) fun x =>
    (act_backward_identity_holds 1 (fun _ => 1) (fun _ => x)).2.2.2.2.2.2.2.2.2.1
  have h := gauss_sq_lower_half measurable_geluTanhVjp_one hB (c := 1 / 4)
    (fun z hz => by
      have hp : 1 / 4 ≤ (geluTanhVjp 1 z) ^ 2 := by
        rw [geluTanhVjp_real, one_mul]
        set u := 7978845608028654 / 10000000000000000 * (z + 44715 / 1000000 * (z * z * z)) with hu
        have hu0 : 0 ≤ u := by rw [hu]; positivity
        have ht0 : 0 ≤ Real.tanh u := by
          rw [tanh_eq_div]; exact div_nonneg (Real.sinh_nonneg_iff.2 hu0) (Real.cosh_pos u).le
        have ht1 : 0 ≤ 1 - Real.tanh u ^ 2 := sech_sq_nonneg u
        have hrest : 0 ≤ z / 2 * ((1 - Real.tanh u ^ 2) *
            (7978845608028654 / 10000000000000000 * (1 + 44715 / 1000000 * (3 * z ^ 2)))) := by positivity
        nlinarith
      nlinarith [sq_nonneg (geluTanhVjp 1 (-z))]) hv
  linarith

/-- sin' = cos: E cos²(z) = (1 + e^(−2v))/2 (`gauss_sin_sq`), every v. -/
theorem gauss_sinVjp_sq (v : NNReal) :
    ∫ z, (sinVjp 1 z) ^ 2 ∂(gaussianReal 0 v) = (1 + Real.exp (-2 * v)) / 2 := by
  have e : ∀ z : ℝ, (sinVjp 1 z) ^ 2 = 1 - Real.sin z ^ 2 := fun z => by
    rw [sinVjp_real, one_mul, Real.cos_sq']
  have hs : Integrable (fun z : ℝ => Real.sin z ^ 2) (gaussianReal 0 v) :=
    integrable_sq_of_le (B := 1) Real.measurable_sin fun z => Real.sin_sq_le_one z
  simp_rw [e]
  rw [integral_sub (integrable_const 1) hs, gauss_sin_sq]
  simp
  ring

/-- bounded_decay's backward at x with s = σ(x) ∈ [1/10, 1/2]: 5 e s (1 − s) with e = exp(−5 s) ≥ exp(−5/2) ≥ 1/13
    (below the cap: e ≤ 2/3) and s (1 − s) ≥ 9/100, so |φ'(x)| ≥ 9/260. -/
lemma boundedDecayVjp_one_sq_ge {x : ℝ} (h1 : 1 / 10 ≤ Real.sigmoid x) (h2 : Real.sigmoid x ≤ 1 / 2) :
    (9 / 260) ^ 2 ≤ (boundedDecayVjp 1 x) ^ 2 := by
  rw [boundedDecayVjp_real, sigmoid_real]
  set s := Real.sigmoid x
  set e := Real.exp (-5 * s) with he
  have hq : 9 / 100 ≤ (1 - s) * s := by nlinarith
  have hinv : e * Real.exp (5 * s) = 1 := by rw [he, ← Real.exp_add]; simp
  have hcap : e < 1 - 1 / 16777216 := by
    nlinarith [Real.add_one_le_exp (5 * s), Real.exp_pos (-5 * s), Real.exp_pos (5 * s)]
  have he13 : 1 / 13 ≤ e := by
    -- exp(5/2) = e² exp(1/2) ≤ 13: exp(1/2)² = e < 2.7182818286
    have hd := Real.exp_one_lt_d9
    have hh : Real.exp (1 / 2) * Real.exp (1 / 2) = Real.exp 1 := by rw [← Real.exp_add]; norm_num
    have hh0 := Real.exp_pos (1 / 2)
    have hhalf : Real.exp (1 / 2) ≤ 165 / 100 := by nlinarith
    have h52 : Real.exp (5 / 2) = Real.exp 1 * Real.exp 1 * Real.exp (1 / 2) := by
      rw [← Real.exp_add, ← Real.exp_add]; norm_num
    have hle : Real.exp (5 / 2) ≤ 13 := by
      rw [h52]; nlinarith [Real.exp_pos 1, mul_pos (Real.exp_pos 1) (Real.exp_pos 1)]
    have hmono : Real.exp (-5 / 2) ≤ e := Real.exp_le_exp.2 (by linarith)
    have hinv' : Real.exp (-5 / 2) * Real.exp (5 / 2) = 1 := by rw [← Real.exp_add]; norm_num
    nlinarith [Real.exp_pos (-5 / 2), Real.exp_pos (5 / 2)]
  rw [ite_eq_left hcap]
  have : (9 / 260 : ℝ) ≤ 5 * e * ((1 - s) * s) := by nlinarith
  nlinarith

/-- bounded_decay pairs z ∈ (0, 2) with −z, where σ(−z) ∈ [1/10, 1/2] (e^z ≤ e² ≤ 9):
    (81/135200)(1 − v/4) ≤ E bounded_decay'(z)². -/
theorem gauss_boundedDecayVjp_sq {v : NNReal} (hv : v ≠ 0) :
    81 / 135200 * (1 - (v : ℝ) / 4) ≤ ∫ z, (boundedDecayVjp 1 z) ^ 2 ∂(gaussianReal 0 v) := by
  have hB := vjp_one_sq_le (f := boundedDecayVjp) fun x =>
    (act_backward_identity_holds 1 (fun _ => 1) (fun _ => x)).2.2.2.2.2.2.2.2.2.2.2.1
  have h := gauss_sq_lower_interval measurable_boundedDecayVjp_one hB (c := (9 / 260) ^ 2) (r := 2)
    (by positivity) (by norm_num) (fun z h0 h2 => ?_) hv
  · norm_num at h ⊢
    linarith
  suffices hp : (9 / 260) ^ 2 ≤ (boundedDecayVjp 1 (-z)) ^ 2 by nlinarith [sq_nonneg (boundedDecayVjp 1 z)]
  have he3 : Real.exp 1 < 3 := lt_trans Real.exp_one_lt_d9 (by norm_num)
  have hez : Real.exp z ≤ 9 := by
    have : Real.exp z ≤ Real.exp 2 := Real.exp_le_exp.2 h2.le
    have e2 : Real.exp 2 = Real.exp 1 * Real.exp 1 := by rw [← Real.exp_add]; norm_num
    nlinarith [Real.exp_pos 1]
  have hs : Real.sigmoid (-z) = 1 / (1 + Real.exp z) := by rw [Real.sigmoid_def, neg_neg, one_div]
  have hz1 : 1 ≤ Real.exp z := Real.one_le_exp h0.le
  refine boundedDecayVjp_one_sq_ge ?_ ?_ <;> rw [hs]
  · rw [div_le_div_iff₀ (by norm_num) (by positivity)]; linarith
  · rw [div_le_div_iff₀ (by positivity) (by norm_num)]; linarith

end TensorEngine.ActLower
