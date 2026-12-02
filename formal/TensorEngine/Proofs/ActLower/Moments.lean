/- Second moments of the executed relu6 and sin (Gaussian) and gelu_tanh and hardswish (any symmetric law: their
   pairing bounds): the analysis behind the claims act_relu6_lower, act_gelu_tanh_lower, act_hardswish_lower and
   act_sin_lower (`Proofs/ActLower.lean`), whose statements AbsInt's moment witnesses read (`AbsInt/Kinds/ActMore.lean`). -/
import Mathlib.Probability.Distributions.Gaussian.Real
import TensorEngine.OpsReal.GeluTanh
import TensorEngine.Proofs.ActLower.Pointwise
import TensorEngine.Proofs.ElementwiseBasic
import TensorEngine.Proofs.Limits.Gaussian

open MeasureTheory ProbabilityTheory

namespace TensorEngine.ActLower

/-- A measurable `φ` with `φ² ≤ b z²` has `φ²` Gaussian-integrable and `E φ(Z)² ≤ b v`. -/
theorem gauss_sq_le {φ : ℝ → ℝ} (hm : Measurable φ) {b : ℝ} (hb : ∀ z, φ z ^ 2 ≤ b * z ^ 2) (v : NNReal) :
    Integrable (fun z => φ z ^ 2) (gaussianReal 0 v) ∧ ∫ z, φ z ^ 2 ∂gaussianReal 0 v ≤ b * v := by
  have hsq : Integrable (fun z : ℝ => z ^ 2) (gaussianReal 0 v) :=
    (memLp_id_gaussianReal (μ := 0) (v := v) 2).integrable_sq
  have hi : Integrable (fun z => φ z ^ 2) (gaussianReal 0 v) :=
    (hsq.const_mul b).mono' (hm.pow_const 2).aestronglyMeasurable (Filter.Eventually.of_forall fun z => by
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      exact hb z)
  refine ⟨hi, ?_⟩
  rw [← integral_sq_gaussianReal_zero v, ← integral_const_mul]
  exact integral_mono hi (hsq.const_mul b) hb

theorem sq_le_one_mul {a z : ℝ} (h : |a| ≤ |z|) : a ^ 2 ≤ 1 * z ^ 2 := by
  rw [one_mul]
  exact sq_le_sq.mpr h

theorem measurable_relu6 : Measurable (Ops.relu6 : ℝ → ℝ) := by
  simp only [funext Ops.relu6_real]
  fun_prop

theorem relu_sq_le (z : ℝ) : Ops.relu z ^ 2 ≤ 1 * z ^ 2 := by
  nlinarith [relu_sq_add z, sq_nonneg (Ops.relu (-z))]

theorem relu6_sq_le (z : ℝ) : Ops.relu6 z ^ 2 ≤ 1 * z ^ 2 := sq_le_one_mul (by
  simp only [Ops.relu6_real]
  rw [abs_of_nonneg (le_min (le_max_right _ _) (by norm_num))]
  exact (min_le_left _ _).trans (max_le (le_abs_self z) (abs_nonneg z)))

/-! ### ReLU6 -/

/-- `λ relu(z)² ≤ relu6(z)² + λ² z⁴/144` for `λ ≤ 1` (above 6: `(λ z²/12 − 6)² ≥ 0`). -/
theorem relu6_quad {l : ℝ} (hl1 : l ≤ 1) (z : ℝ) :
    l * Ops.relu z ^ 2 ≤ Ops.relu6 z ^ 2 + l ^ 2 / 144 * z ^ 4 := by
  simp only [Ops.relu_real, Ops.relu6_real]
  rcases le_total z 0 with h | h
  · rw [max_eq_right h, min_eq_left (by norm_num : (0 : ℝ) ≤ 6)]
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero, zero_add]
    positivity
  rw [max_eq_left h]
  rcases le_total z 6 with h6 | h6
  · rw [min_eq_left h6]
    nlinarith [mul_nonneg (sub_nonneg.mpr hl1) (sq_nonneg z), sq_nonneg l, pow_two_nonneg (z ^ 2)]
  · rw [min_eq_right h6]
    nlinarith [sq_nonneg (l * z ^ 2 / 12 - 6)]

/-- The symmetric-law ReLU6 moment bound reaches positive multiples of the second moment for bounded fourth-moment
    ratios and bounded second moments. Symmetry and those bounds can fail at init or in training. -/
theorem relu6_quad_moments (μ : Measure ℝ) (hμ : μ.map (fun z => -z) = μ)
    (h2 : Integrable (fun z : ℝ => z ^ 2) μ) (h4 : Integrable (fun z : ℝ => z ^ 4) μ)
    (l : ℝ) (hl1 : l ≤ 1) :
    l * (∫ z, z ^ 2 ∂μ) / 2 ≤ (∫ z, Ops.relu6 z ^ 2 ∂μ) + l ^ 2 / 144 * (∫ z, z ^ 4 ∂μ) := by
  have h6 : Integrable (fun z => Ops.relu6 z ^ 2) μ := by
    refine h2.mono' (measurable_relu6.pow_const 2).aestronglyMeasurable (Filter.Eventually.of_forall fun z => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    simpa using relu6_sq_le z
  have hr : Integrable (fun z => Ops.relu z ^ 2) μ := by
    refine h2.mono' (measurable_relu.pow_const 2).aestronglyMeasurable (Filter.Eventually.of_forall fun z => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    simpa using relu_sq_le z
  have h := integral_mono (hr.const_mul l) (h6.add (h4.const_mul (l ^ 2 / 144))) (relu6_quad hl1)
  simp only [Pi.add_apply] at h
  rw [integral_const_mul, integral_add h6 (h4.const_mul _), integral_const_mul, relu_sq_symmetric μ hμ h2] at h
  convert h using 1 <;> ring

/-- ReLU6 on `N(0, v)`: `λ v/2 ≤ E relu6(Z)² + λ² v²/48` (`E relu² = v/2`, `E Z⁴ = 3v²`). -/
theorem gauss_relu6_quad (l : ℝ) (hl1 : l ≤ 1) (v : NNReal) :
    l * (1 / 2) * v ≤ ∫ z, Ops.relu6 z ^ 2 ∂gaussianReal 0 v + l ^ 2 * (1 / 48) * (v : ℝ) ^ 2 := by
  have h4 : Integrable (fun z : ℝ => z ^ 4) (gaussianReal 0 v) :=
    (memLp_id_gaussianReal (μ := 0) (v := v) 4).integrable_norm_pow (by norm_num) |>.congr
      (Filter.Eventually.of_forall fun z => by simp [Real.norm_eq_abs, Even.pow_abs ⟨2, rfl⟩])
  have h := relu6_quad_moments (gaussianReal 0 v) (by rw [gaussianReal_map_neg, neg_zero])
    (memLp_id_gaussianReal (μ := 0) (v := v) 2).integrable_sq h4 l hl1
  rw [integral_sq_gaussianReal_zero, Limits.integral_pow_four_gaussianReal] at h
  convert h using 1 <;> ring

theorem relu6_sq_le_relu (z : ℝ) : Ops.relu6 z ^ 2 ≤ Ops.relu z ^ 2 := by
  simp only [Ops.relu_real, Ops.relu6_real]
  exact pow_le_pow_left₀ (le_min (le_max_right _ _) (by norm_num)) (min_le_left _ _) 2

/-- ReLU6 on `N(0, v)`: `E relu6(Z)² ≤ v/2` (`relu6² ≤ relu²`). -/
theorem gauss_relu6_le (v : NNReal) : ∫ z, Ops.relu6 z ^ 2 ∂gaussianReal 0 v ≤ 1 / 2 * v :=
  (integral_mono (gauss_sq_le measurable_relu6 relu6_sq_le v).1 (gauss_sq_le measurable_relu relu_sq_le v).1
    relu6_sq_le_relu).trans_eq (by rw [gaussian_relu_sq, mul_comm])

/-! ### `z s(z)` activations with `s(z) + s(−z) = 1`, `s ∈ [0, 1]` -/

/-- `z²/2 ≤ z² (s² + (1 − s)²) ≤ z²` for `s ∈ [0, 1]`. -/
theorem pair_bounds {z s : ℝ} (h0 : 0 ≤ s) (h1 : s ≤ 1) :
    z ^ 2 / 2 ≤ (z * s) ^ 2 + (-z * (1 - s)) ^ 2 ∧ (z * s) ^ 2 + (-z * (1 - s)) ^ 2 ≤ z ^ 2 := by
  constructor <;> nlinarith [sq_nonneg (2 * s - 1), mul_nonneg h0 (sub_nonneg.mpr h1), sq_nonneg z,
    mul_nonneg (sq_nonneg z) (mul_nonneg h0 (sub_nonneg.mpr h1))]

/-- The tanh-approximated GELU is `z s(z)`, `s = (1 + tanh(β(z + κz³)))/2`, `s(−z) = 1 − s(z)`. -/
theorem geluTanh_pair (z : ℝ) :
    z ^ 2 / 2 ≤ Ops.geluTanh z ^ 2 + Ops.geluTanh (-z) ^ 2 ∧ Ops.geluTanh z ^ 2 + Ops.geluTanh (-z) ^ 2 ≤ z ^ 2 :=
        by
  set t := Real.tanh (7978845608028654 / 10000000000000000 * (z + 44715 / 1000000 * (z * z * z)))
  have hn : Ops.geluTanh (-z) = -z * (1 - (1 + t) / 2) := by
    rw [Ops.geluTanh_real, show 7978845608028654 / 10000000000000000 * (-z + 44715 / 1000000 * (-z * -z * -z)) =
      -(7978845608028654 / 10000000000000000 * (z + 44715 / 1000000 * (z * z * z))) by ring, Real.tanh_neg]
    ring
  have hp : Ops.geluTanh z = z * ((1 + t) / 2) := by
    rw [Ops.geluTanh_real]
    ring
  have ht : |t| ≤ 1 := (Real.abs_tanh_lt_one _).le
  rw [abs_le] at ht
  rw [hn, hp]
  exact pair_bounds (by linarith [ht.1]) (by linarith [ht.2])

theorem measurable_geluTanh : Measurable (Ops.geluTanh : ℝ → ℝ) := by
  rw [funext Ops.geluTanh_real]
  fun_prop

/-- Hardswish `z hardsigmoid(z)` (`Ops.hardswish_eq`), `hs(z) + hs(−z) = 1`. -/
theorem hardswish_pair (z : ℝ) :
    z ^ 2 / 2 ≤ Ops.hardswish z ^ 2 + Ops.hardswish (-z) ^ 2 ∧
      Ops.hardswish z ^ 2 + Ops.hardswish (-z) ^ 2 ≤ z ^ 2 := by
  rw [Ops.hardswish_eq, Ops.hardswish_eq,
    show Ops.hardSigmoid (-z) = 1 - Ops.hardSigmoid z by linarith [hardSigmoid_add_neg z]]
  exact pair_bounds (hardSigmoid_bounds z).1 (hardSigmoid_bounds z).2

/-! ### sin -/

/-- `e^(−y) ≤ 1 − y + y²/2` for `y ≥ 0` (`(1 + y + y²/2 + y³/6)(1 − y + y²/2) ≥ 1`). -/
theorem exp_neg_le_quad {y : ℝ} (hy : 0 ≤ y) : Real.exp (-y) ≤ 1 - y + y ^ 2 / 2 := by
  have h := Real.sum_le_exp_of_nonneg hy 4
  simp [Finset.sum_range_succ, Nat.factorial] at h
  rw [Real.exp_neg, inv_le_iff_one_le_mul₀ (Real.exp_pos y)]
  nlinarith [mul_le_mul_of_nonneg_right h (by nlinarith [sq_nonneg (y - 1)] : (0 : ℝ) ≤ 1 - y + y ^ 2 / 2),
    pow_nonneg hy 3, pow_nonneg hy 4, pow_nonneg hy 5]

/-- `E sin(Z)² = (1 − e^(−2v))/2` for `Z ~ N(0, v)` (`E cos 2Z = Re φ_Z(2) = e^(−2v)`). -/
theorem gauss_sin_sq (v : NNReal) : ∫ z, Real.sin z ^ 2 ∂gaussianReal 0 v = (1 - Real.exp (-2 * v)) / 2 := by
  have hc : Integrable (fun z : ℝ => Complex.exp (((2 * z : ℝ) : ℂ) * Complex.I)) (gaussianReal 0 v) :=
    (integrable_const (1 : ℝ)).mono' (by fun_prop) (Filter.Eventually.of_forall fun z => by
      rw [Complex.norm_exp_ofReal_mul_I])
  have hcf : charFun (gaussianReal 0 v) 2 = ∫ z,
      Complex.exp (((2 * z : ℝ) : ℂ) * Complex.I) ∂gaussianReal 0 v := by
    rw [charFun_apply_real]
    refine integral_congr_ae (Filter.Eventually.of_forall fun z => ?_)
    simp only
    push_cast
    ring_nf
  have hcos : ∫ z, Real.cos (2 * z) ∂gaussianReal 0 v = Real.exp (-2 * v) := by
    have hre : ∫ z, Real.cos (2 * z) ∂gaussianReal 0 v =
        (∫ z, Complex.exp (((2 * z : ℝ) : ℂ) * Complex.I) ∂gaussianReal 0 v).re := by
      rw [← RCLike.re_to_complex, ← integral_re hc]
      simp only [RCLike.re_to_complex, Complex.exp_ofReal_mul_I_re]
    rw [hre, ← hcf, charFun_gaussianReal,
      show ((2 : ℝ) : ℂ) * ((0 : ℝ) : ℂ) * Complex.I - ((v : ℝ) : ℂ) * ((2 : ℝ) : ℂ) ^ 2 / 2 =
          ((-2 * v : ℝ) : ℂ) by
        push_cast; ring, Complex.exp_ofReal_re]
  have hci : Integrable (fun z : ℝ => Real.cos (2 * z)) (gaussianReal 0 v) :=
    (integrable_const (1 : ℝ)).mono' (by fun_prop) (Filter.Eventually.of_forall fun z => by
      rw [Real.norm_eq_abs]; exact Real.abs_cos_le_one _)
  have e : ∀ z : ℝ, Real.sin z ^ 2 = 1 / 2 - Real.cos (2 * z) / 2 := fun z => by
    rw [Real.sin_sq, Real.cos_sq]
    ring
  simp_rw [e]
  rw [integral_sub (integrable_const _) (hci.div_const 2), integral_div (2 : ℝ) (fun z => Real.cos (2 * z)), hcos]
  simp
  ring

theorem sin_sq_le (z : ℝ) : Real.sin z ^ 2 ≤ 1 * z ^ 2 := by
  rw [one_mul]
  exact Real.sin_sq_le_sq

/-- sin on `N(0, v)`: `λ v ≤ E sin(Z)² + λ² v²` for `λ ∈ [0, 1]` (`e^(−2v) ≤ e^(−2λv) ≤ 1 − 2λv + 2λ²v²`). -/
theorem gauss_sin_quad (l : ℝ) (hl0 : 0 ≤ l) (hl1 : l ≤ 1) (v : NNReal) :
    l * 1 * v ≤ ∫ z, Real.sin z ^ 2 ∂gaussianReal 0 v + l ^ 2 * 1 * (v : ℝ) ^ 2 := by
  rw [gauss_sin_sq]
  have hv : (0 : ℝ) ≤ v := v.2
  have h1 : Real.exp (-2 * v) ≤ Real.exp (-(2 * l * v)) := Real.exp_le_exp.mpr (by nlinarith)
  have h2 := exp_neg_le_quad (by positivity : 0 ≤ 2 * l * (v : ℝ))
  nlinarith

/-! ### The exponent reading -/

/-- (N^ξ)² ∈ [0, 1] for N ≥ 1, ξ ≤ 0. -/
lemma rpow_sq_le_one {N ξ : ℝ} (hN : 1 ≤ N) (hξ : ξ ≤ 0) : (N ^ ξ) ^ 2 ≤ 1 := by
  have h1 : N ^ ξ ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos hN hξ
  have h0 : 0 ≤ N ^ ξ := Real.rpow_nonneg (by linarith) ξ
  nlinarith

/-- `λ a v ≤ E φ(Z)² + λ² b v²` (`λ ∈ [0, 1]`) and `E φ(Z)² ≤ hi v` at `v = (N^ξ)² ≤ 1` (`N ≥ 1`, `ξ ≤ 0`):
    `(λ a − λ² b) v ≤ E φ(Z)²`. -/
theorem quad_scaling {φ : ℝ → ℝ} {a b hi lo : ℝ} (l : ℝ) (hl0 : 0 ≤ l) (hl1 : l ≤ 1) (hb : 0 ≤ b)
    (hlo : lo = l * a - l ^ 2 * b)
    (hq : ∀ l : ℝ, 0 ≤ l → l ≤ 1 → ∀ v : NNReal,
      l * a * v ≤ ∫ z, φ z ^ 2 ∂gaussianReal 0 v + l ^ 2 * b * (v : ℝ) ^ 2)
    (hup : ∀ v : NNReal, ∫ z, φ z ^ 2 ∂gaussianReal 0 v ≤ hi * v) {N ξ : ℝ} (hN : 1 ≤ N) (hξ : ξ ≤ 0) :
    lo * (N ^ (1 * ξ)) ^ 2 ≤ ∫ z, φ z ^ 2 ∂gaussianReal 0 ((N ^ ξ) ^ 2).toNNReal ∧
      ∫ z, φ z ^ 2 ∂gaussianReal 0 ((N ^ ξ) ^ 2).toNNReal ≤ hi * (N ^ ξ) ^ 2 := by
  have hw0 : (0 : ℝ) ≤ (N ^ ξ) ^ 2 := sq_nonneg _
  have h1 := hq l hl0 hl1 ((N ^ ξ) ^ 2).toNNReal
  have h2 := hup ((N ^ ξ) ^ 2).toNNReal
  rw [Real.coe_toNNReal _ hw0] at h1 h2
  rw [one_mul, hlo]
  refine ⟨?_, h2⟩
  have hw1 := rpow_sq_le_one hN hξ
  have hsq : l ^ 2 * b * ((N ^ ξ) ^ 2) ^ 2 ≤ l ^ 2 * b * (N ^ ξ) ^ 2 :=
    mul_le_mul_of_nonneg_left (by nlinarith) (by positivity)
  nlinarith

/-- A symmetric-law bound `lo E z² ≤ E φ(Z)² ≤ hi E z²` at `E z² = (N^ξ)²`. -/
theorem sym_scaling {φ : ℝ → ℝ} {lo hi : ℝ}
    (h : ∀ μ : Measure ℝ, μ.map (fun z => -z) = μ → Integrable (fun z : ℝ => z ^ 2) μ →
      lo * ∫ z, z ^ 2 ∂μ ≤ ∫ z, φ z ^ 2 ∂μ ∧ ∫ z, φ z ^ 2 ∂μ ≤ hi * ∫ z, z ^ 2 ∂μ) {N ξ : ℝ} (μ : Measure ℝ)
    (hμ : μ.map (fun z => -z) = μ) (hz : Integrable (fun z : ℝ => z ^ 2) μ) (hv : ∫ z, z ^ 2 ∂μ = (N ^ ξ) ^ 2) :
    lo * (N ^ (1 * ξ)) ^ 2 ≤ ∫ z, φ z ^ 2 ∂μ ∧ ∫ z, φ z ^ 2 ∂μ ≤ hi * (N ^ ξ) ^ 2 := by
  rw [one_mul, ← hv]
  exact h μ hμ hz

end TensorEngine.ActLower
