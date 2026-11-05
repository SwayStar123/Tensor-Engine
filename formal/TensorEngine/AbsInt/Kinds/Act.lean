/- Local soundness of `act` at init under `Pre/Act.lean`: the rule's exponent (the input's, via `forwardNode_ok`, the
   generated claims ACT_RELU_FORWARD / ACT_BOUNDED_FORWARD and the identity fall-through, with the bounded-input
   requirement `x ≤ 0` for tanh / silu / gelu / relu6); the constants from the executed activation's Gaussian second
   moment integrated over the mixing laws the input's certificate carries (`gmix`), else from `φ² ≤ lip z²`; the
   fourth moment `lip² Q` (Q the input's, or `3 T hi` from `E Z⁴ = 3 v²`); sources passed through. Witnesses from the
   proved claims (act_relu_forward, act_bounded_forward, act_tanh_lower, act_silu_lower, act_gelu_lower; tanh's lower
   one on mixing laws of bounded moment ratio, `tanh_mix_lower`); a fresh Gaussian row on an independent input
   yields such a mixture (`hasLaw_gaussMix_of_indep`). -/
import TensorEngine.AbsInt.Pre.Act
import TensorEngine.AbsInt.Obligation
import TensorEngine.Proofs.ActLower
import TensorEngine.Proofs.ElementwiseClaims
import TensorEngine.Proofs.RuleCheck.Forward2Basic
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Probability.ProductMeasure
import TensorEngine.Proofs.Limits.Gaussian
import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory ProbabilityTheory Pre

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ}

/-- A moment witness's activation vanishes at 0 (`E φ(0)² ≤ hi · 0`). -/
theorem Pre.ActMoments.map_zero {fn : String} (w : ActMoments fn) : w.φ 0 = 0 := by
  have h0 := (w.upper 0).2
  rw [gaussianReal_zero_var, integral_dirac, NNReal.coe_zero, mul_zero] at h0
  exact pow_eq_zero_iff two_ne_zero |>.mp (le_antisymm h0 (sq_nonneg _))

/-- For an executed activation vanishing at 0, the act rule's output exponent is its input's, and the rule requires
    `x ≤ 0` for the bounded activations. -/
theorem act_rule_val (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {inputs : List ℕ} {p : Option ParamScales} {ctx : Ctx}
    {x e : Exp} {φ : ℝ → ℝ} (hk : op.kind = "act") (hng : pretrainedShape p = false) (hφ : actOp op.fn = some φ)
    (h0 : φ 0 = 0) (h : (forwardNode op inputs p ctx).rule [x] = some e) :
    val A r e = val A r x ∧ (op.fn ∈ actBoundedFns → val A r x ≤ 0) := by
  obtain ⟨ts, eff, hrun, hreq, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  unfold actOp at hφ
  split at hφ <;> rename_i hf
  all_goals first
    | (simp at hφ; done)
    | (obtain rfl := Option.some.inj hφ
       rw [Ops.sigmoid_real, Real.sigmoid_zero] at h0
       norm_num at h0)
    | skip
  all_goals
    simp [forwardPrim, hk, hf, nth, need, requireLe, Claim.exponent, Claim.termValue, Claims.ACT_RELU_FORWARD,
      Claims.ACT_BOUNDED_FORWARD] at hrun
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (ok_pure_inj hrun)
    simp only [maxList, Option.some.injEq] at hm
    subst hm
    refine ⟨by simp, fun hb => ?_⟩
    first
      | (simp [hf, actBoundedFns, Gen.act] at hb; done)
      | have h2 := val_mono A r hr ((le_true_iff _ _).mp (hreq (x.add one, one) (by simp)))
        simp at h2
        linarith

/-! ### The executed activation's second moment on Gaussian-mixture entries -/

theorem upperConst_nonneg {fn : String} (w : ActMoments fn) : 0 ≤ w.hi := by
  have := (w.upper 1).2
  simp only [NNReal.coe_one, mul_one] at this
  exact (integral_nonneg fun _ => sq_nonneg _).trans this

theorem measurable_gaussianReal_var : Measurable fun v : NNReal => gaussianReal 0 v :=
  measurable_gaussianReal.comp measurable_prodMk_left

/-- A Dirac mixing law is the Gaussian itself. -/
theorem gaussMix_dirac (v : NNReal) : gaussMix (Measure.dirac v) = gaussianReal 0 v :=
  Measure.dirac_bind measurable_gaussianReal_var v

/-- `E_{N(0,v)} ofReal(g²) = ofReal(E_{N(0,v)} g²)` for `g²` integrable. -/
theorem lintegral_sq_gauss {g : ℝ → ℝ} {v : NNReal} (hg : Integrable (fun z => g z ^ 2) (gaussianReal 0 v)) :
    ∫⁻ z, ENNReal.ofReal (g z ^ 2) ∂gaussianReal 0 v = ENNReal.ofReal (∫ z, g z ^ 2 ∂gaussianReal 0 v) :=
  (ofReal_integral_eq_lintegral_ofReal hg (Filter.Eventually.of_forall fun _ => sq_nonneg _)).symm

/-- A Gaussian mixture's second moment is its mixing law's mean. -/
theorem lintegral_sq_gaussMix (ρ : Measure NNReal) :
    ∫⁻ z, ENNReal.ofReal (z ^ 2) ∂gaussMix ρ = ∫⁻ v, ENNReal.ofReal v ∂ρ := by
  have hmz : Measurable fun z : ℝ => ENNReal.ofReal (z ^ 2) := (measurable_id.pow_const 2).ennreal_ofReal
  rw [gaussMix, Measure.lintegral_bind measurable_gaussianReal_var.aemeasurable hmz.aemeasurable]
  refine lintegral_congr fun v => ?_
  have hsq : Integrable (fun z : ℝ => z ^ 2) (gaussianReal 0 v) :=
    (memLp_id_gaussianReal (μ := 0) (v := v) 2).integrable_sq
  rw [lintegral_sq_gauss hsq]
  simpa using congrArg ENNReal.ofReal (integral_sq_gaussianReal_zero v)

/-- On a square-integrable Gaussian mixture, `φ²` is integrable, `E φ² ≤ hi E z²` (the Gaussian upper moment
    integrated over `ρ`), and `m V T E z² ≤ E φ²` when `ρ` meets the witness's mixing condition at `T`. -/
theorem gaussMix_moments {fn : String} (w : ActMoments fn) {ρ : Measure NNReal}
    (h2 : Integrable (fun z : ℝ => z ^ 2) (gaussMix ρ)) :
    Integrable (fun z => w.φ z ^ 2) (gaussMix ρ) ∧ ∫ z, w.φ z ^ 2 ∂gaussMix ρ ≤ w.hi * ∫ z, z ^ 2 ∂gaussMix ρ ∧
      ∀ m, w.lo = some m → ∀ V T, 0 < V → 0 ≤ T → (fn ∈ actBoundedFns → MixRatio T ρ) →
        m V T * ∫ z, z ^ 2 ∂gaussMix ρ ≤ ∫ z, w.φ z ^ 2 ∂gaussMix ρ := by
  have hb := measurable_gaussianReal_var.aemeasurable (μ := ρ)
  have hmφ : Measurable fun z => ENNReal.ofReal (w.φ z ^ 2) := (w.meas.pow_const 2).ennreal_ofReal
  have hz := lintegral_sq_gaussMix ρ
  have hφ : ∫⁻ z, ENNReal.ofReal (w.φ z ^ 2) ∂gaussMix ρ =
      ∫⁻ v, ENNReal.ofReal (∫ z, w.φ z ^ 2 ∂gaussianReal 0 v) ∂ρ := by
    rw [gaussMix, Measure.lintegral_bind hb hmφ.aemeasurable]
    exact lintegral_congr fun v => lintegral_sq_gauss (w.upper v).1
  have hup : ∫⁻ z, ENNReal.ofReal (w.φ z ^ 2) ∂gaussMix ρ ≤
      ENNReal.ofReal w.hi * ∫⁻ z, ENNReal.ofReal (z ^ 2) ∂gaussMix ρ := by
    rw [hφ, hz, ← lintegral_const_mul _ measurable_coe_nnreal_real.ennreal_ofReal]
    refine lintegral_mono fun v => ?_
    rw [← ENNReal.ofReal_mul (upperConst_nonneg w)]
    exact ENNReal.ofReal_le_ofReal (w.upper v).2
  have hL2 := h2.lintegral_lt_top
  have hLφ := hup.trans_lt (ENNReal.mul_lt_top ENNReal.ofReal_lt_top hL2)
  have hiφ : Integrable (fun z => w.φ z ^ 2) (gaussMix ρ) :=
    (integrable_toReal_of_lintegral_ne_top hmφ.aemeasurable hLφ.ne).congr
      (Filter.Eventually.of_forall fun z => ENNReal.toReal_ofReal (sq_nonneg _))
  have hI : ∀ {g : ℝ → ℝ}, AEStronglyMeasurable (fun z => g z ^ 2) (gaussMix ρ) →
      ∫ z, g z ^ 2 ∂gaussMix ρ = (∫⁻ z, ENNReal.ofReal (g z ^ 2) ∂gaussMix ρ).toReal := fun hg =>
    integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall fun _ => sq_nonneg _) hg
  rw [hI hiφ.aestronglyMeasurable, hI h2.aestronglyMeasurable]
  refine ⟨hiφ, ?_, fun m hm V T hV hT hmix => ?_⟩
  · refine (ENNReal.toReal_mono (ENNReal.mul_lt_top ENNReal.ofReal_lt_top hL2).ne hup).trans_eq ?_
    rw [ENNReal.toReal_mul, ENNReal.toReal_ofReal (upperConst_nonneg w)]
  obtain ⟨hmV, hlo⟩ := w.lower m hm V T hV hT
  have hle : ENNReal.ofReal (m V T) * ∫⁻ z, ENNReal.ofReal (z ^ 2) ∂gaussMix ρ ≤
      ∫⁻ z, ENNReal.ofReal (w.φ z ^ 2) ∂gaussMix ρ := by
    rw [hφ, hz]
    exact hlo ρ (hz ▸ hL2.ne) hmix
  refine le_of_eq_of_le ?_ (ENNReal.toReal_mono hLφ.ne hle)
  rw [ENNReal.toReal_mul, ENNReal.toReal_ofReal hmV.le]

/-- A Gaussian mixture's fourth moment is three times its mixing law's second moment (`E Z⁴ = 3 v²`). -/
theorem lintegral_pow_four_gaussMix (ρ : Measure NNReal) :
    ∫⁻ z, ENNReal.ofReal (z ^ 4) ∂gaussMix ρ = ENNReal.ofReal 3 * ∫⁻ v, ENNReal.ofReal ((v : ℝ) ^ 2) ∂ρ := by
  have hmz : Measurable fun z : ℝ => ENNReal.ofReal (z ^ 4) := (measurable_id.pow_const 4).ennreal_ofReal
  rw [gaussMix, Measure.lintegral_bind measurable_gaussianReal_var.aemeasurable hmz.aemeasurable,
    ← lintegral_const_mul _ (measurable_coe_nnreal_real.pow_const 2).ennreal_ofReal]
  refine lintegral_congr fun v => ?_
  have h4 : Integrable (fun z : ℝ => z ^ 4) (gaussianReal 0 v) :=
    (Limits.integrable_abs_pow_gaussian 4 v).congr (Filter.Eventually.of_forall fun z => Even.pow_abs ⟨2, rfl⟩ z)
  rw [← ofReal_integral_eq_lintegral_ofReal h4 (Filter.Eventually.of_forall fun z => by positivity),
    Limits.integral_pow_four_gaussianReal, ENNReal.ofReal_mul (by norm_num)]

/-- On a Gaussian mixture whose mixing law has finite mean and `MixRatio a`: `z⁴` is integrable with
    `E z⁴ ≤ 3 a E z²`. -/
theorem gaussMix_four {ρ : Measure NNReal} {a : ℝ} (ha : 0 ≤ a) (hfin : ∫⁻ v, ENNReal.ofReal v ∂ρ ≠ ⊤)
    (hmix : MixRatio a ρ) :
    Integrable (fun z : ℝ => z ^ 4) (gaussMix ρ) ∧ ∫ z, z ^ 4 ∂gaussMix ρ ≤ 3 * a * ∫ z, z ^ 2 ∂gaussMix ρ := by
  have hmz : Measurable fun z : ℝ => ENNReal.ofReal (z ^ 4) := (measurable_id.pow_const 4).ennreal_ofReal
  have hle : ∫⁻ z, ENNReal.ofReal (z ^ 4) ∂gaussMix ρ ≤
      ENNReal.ofReal (3 * a) * ∫⁻ z, ENNReal.ofReal (z ^ 2) ∂gaussMix ρ := by
    rw [lintegral_pow_four_gaussMix, lintegral_sq_gaussMix, ENNReal.ofReal_mul (by norm_num), mul_assoc]
    gcongr
    exact hmix
  have hfin' : ENNReal.ofReal (3 * a) * ∫⁻ z, ENNReal.ofReal (z ^ 2) ∂gaussMix ρ ≠ ⊤ := by
    rw [lintegral_sq_gaussMix]
    exact ENNReal.mul_ne_top ENNReal.ofReal_ne_top hfin
  have hi : Integrable (fun z : ℝ => z ^ 4) (gaussMix ρ) :=
    (integrable_toReal_of_lintegral_ne_top hmz.aemeasurable (ne_top_of_le_ne_top hfin' hle)).congr
      (Filter.Eventually.of_forall fun z => ENNReal.toReal_ofReal (by positivity))
  refine ⟨hi, ?_⟩
  rw [integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall fun z => by positivity)
      hi.aestronglyMeasurable,
    integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall fun z => sq_nonneg z)
      (measurable_id.pow_const 2).aestronglyMeasurable]
  refine (ENNReal.toReal_mono hfin' hle).trans_eq ?_
  rw [ENNReal.toReal_mul, ENNReal.toReal_ofReal (by positivity)]

/-- On entries of laws `γ i`, an entrywise map's mean square is integrable, with expectation the average of
    `E_{γ i} g²`. -/
theorem ms_comp_laws {μ : Measure Ω} {d : ℕ} {x : Ω → ℕ → ℝ} {γ : ℕ → Measure ℝ} {g : ℝ → ℝ}
    (hlaw : ∀ i < d, HasLaw (fun ω => x ω i) (γ i) μ) (hg : ∀ i < d, Integrable (fun z => g z ^ 2) (γ i)) :
    Integrable (fun ω => ms d fun i => g (x ω i)) μ ∧
      ∫ ω, ms d (fun i => g (x ω i)) ∂μ = (∑ i ∈ Finset.range d, ∫ z, g z ^ 2 ∂γ i) / d := by
  have hint : ∀ i ∈ Finset.range d, Integrable (fun ω => g (x ω i) ^ 2) μ := fun i hi =>
    (hlaw i (Finset.mem_range.mp hi)).integrable_comp (hg i (Finset.mem_range.mp hi))
  have heq : ∀ i ∈ Finset.range d, ∫ ω, g (x ω i) ^ 2 ∂μ = ∫ z, g z ^ 2 ∂γ i := fun i hi =>
    (hlaw i (Finset.mem_range.mp hi)).integral_comp (hg i (Finset.mem_range.mp hi)).aestronglyMeasurable
  refine ⟨(integrable_finsetSum _ hint).div_const _, ?_⟩
  simp only [ms]
  rw [integral_div, integral_finsetSum _ hint, Finset.sum_congr rfl heq]

/-- An integrable mean square makes each of its entries' squares integrable under the entry's law. -/
theorem sq_integrable_of_ms {μ : Measure Ω} {d : ℕ} {x : Ω → ℕ → ℝ} (hms : Integrable (fun ω => ms d (x ω)) μ)
    {γ : Measure ℝ} {i : ℕ} (hi : i < d) (hlaw : HasLaw (fun ω => x ω i) γ μ) :
    Integrable (fun z : ℝ => z ^ 2) γ := by
  have hd : (0 : ℝ) < d := Nat.cast_pos.mpr (Nat.zero_lt_of_lt hi)
  have hx : Integrable (fun ω => x ω i ^ 2) μ := (hms.const_mul d).mono'
    (hlaw.aemeasurable.pow_const 2).aestronglyMeasurable (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), ms, mul_div_cancel₀ _ hd.ne']
      exact Finset.single_le_sum (f := fun j => x ω j ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_range.mpr hi))
  rw [← hlaw.map_eq]
  exact (integrable_map_measure (by rw [hlaw.map_eq]; exact (measurable_id.pow_const 2).aestronglyMeasurable)
    hlaw.aemeasurable).mpr hx

/-- `ms(x)² ≤ avg x_i⁴` (Cauchy–Schwarz). -/
theorem ms_sq_le (d : ℕ) (x : ℕ → ℝ) : ms d x ^ 2 ≤ (∑ i ∈ Finset.range d, x i ^ 4) / d := by
  rcases Nat.eq_zero_or_pos d with rfl | hd
  · simp [ms]
  have hd' : (0 : ℝ) < d := Nat.cast_pos.mpr hd
  have h := sq_sum_le_card_mul_sum_sq (s := Finset.range d) (f := fun i => x i ^ 2)
  have h4 : ∀ i, (x i ^ 2) ^ 2 = x i ^ 4 := fun i => by ring
  simp only [Finset.card_range, h4] at h
  rw [ms, div_pow, div_le_div_iff₀ (by positivity) hd']
  calc (∑ i ∈ Finset.range d, x i ^ 2) ^ 2 * d ≤ (d * ∑ i ∈ Finset.range d, x i ^ 4) * d := by gcongr
    _ = _ := by ring

/-- On Gaussian-mixture entries whose mixing laws have finite mean and `MixRatio a`, measurable with an integrable
    mean square: `ms(x)²` is integrable with `E ms(x)² ≤ avg E x_i⁴ ≤ 3 a E ms(x)`. -/
theorem ems_sq_gaussMix_le {μ : Measure Ω} {d : ℕ} {x : Ω → ℕ → ℝ} {ρ : ℕ → Measure NNReal} {a : ℝ}
    (ha : 0 ≤ a) (hm : ∀ j, AEStronglyMeasurable (fun ω => x ω j) μ)
    (hlaw : ∀ i < d, HasLaw (fun ω => x ω i) (gaussMix (ρ i)) μ ∧ ∫⁻ t, ENNReal.ofReal t ∂ρ i ≠ ⊤ ∧
      MixRatio a (ρ i))
    (hint : Integrable (fun ω => ms d (x ω)) μ) :
    Integrable (fun ω => ms d (x ω) ^ 2) μ ∧ ∫ ω, ms d (x ω) ^ 2 ∂μ ≤ 3 * a * ∫ ω, ms d (x ω) ∂μ := by
  have F := fun i (hi : i < d) => gaussMix_four ha (hlaw i hi).2.1 (hlaw i hi).2.2
  have h4 : ∀ i ∈ Finset.range d, Integrable (fun ω => x ω i ^ 4) μ := fun i hi =>
    (hlaw i (Finset.mem_range.mp hi)).1.integrable_comp (F i (Finset.mem_range.mp hi)).1
  have hE : ∀ i ∈ Finset.range d, ∫ ω, x ω i ^ 4 ∂μ = ∫ z, z ^ 4 ∂gaussMix (ρ i) := fun i hi =>
    (hlaw i (Finset.mem_range.mp hi)).1.integral_comp (measurable_id.pow_const 4).aestronglyMeasurable
  have hB : Integrable (fun ω => (∑ i ∈ Finset.range d, x ω i ^ 4) / d) μ := (integrable_finsetSum _ h4).div_const _
  have hI : Integrable (fun ω => ms d (x ω) ^ 2) μ := hB.mono' ((aesm_ms hm).pow 2)
    (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      exact ms_sq_le d (x ω))
  have hx := (ms_comp_laws (g := id) (fun i hi => (hlaw i hi).1) fun i hi =>
    sq_integrable_of_ms hint hi (hlaw i hi).1).2
  simp only [id] at hx
  refine ⟨hI, ?_⟩
  calc ∫ ω, ms d (x ω) ^ 2 ∂μ ≤ ∫ ω, (∑ i ∈ Finset.range d, x ω i ^ 4) / d ∂μ :=
        integral_mono hI hB fun ω => ms_sq_le d (x ω)
    _ = (∑ i ∈ Finset.range d, ∫ z, z ^ 4 ∂gaussMix (ρ i)) / d := by
        rw [integral_div, integral_finsetSum _ h4, Finset.sum_congr rfl hE]
    _ ≤ (∑ i ∈ Finset.range d, 3 * a * ∫ z, z ^ 2 ∂gaussMix (ρ i)) / d := by
        gcongr with i hi
        exact (F i (Finset.mem_range.mp hi)).2
    _ = 3 * a * ∫ ω, ms d (x ω) ∂μ := by
        rw [hx, ← Finset.mul_sum]
        ring

/-- `ms(φ ∘ x) ≤ lip · ms x`. -/
theorem ms_act_le {fn : String} (w : ActMoments fn) (d : ℕ) (x : ℕ → ℝ) :
    ms d (fun i => w.φ (x i)) ≤ w.lip * ms d x := by
  unfold ms
  rw [← mul_div_assoc, Finset.mul_sum]
  exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => w.lip_sq (x i)) (Nat.cast_nonneg _)

/-- On measurable entries with an integrable mean square (any law), the activation's mean square is integrable,
    its expectation at most `lip` times the input's. -/
theorem act_ems_lip {fn : String} (w : ActMoments fn) {μ : Measure Ω} {d : ℕ} {x : Ω → ℕ → ℝ}
    (hm : ∀ j, AEStronglyMeasurable (fun ω => x ω j) μ) (hint : Integrable (fun ω => ms d (x ω)) μ) :
    Integrable (fun ω => ms d fun i => w.φ (x ω i)) μ ∧
      ∫ ω, ms d (fun i => w.φ (x ω i)) ∂μ ≤ w.lip * ∫ ω, ms d (x ω) ∂μ := by
  have hφ : Integrable (fun ω => ms d fun i => w.φ (x ω i)) μ :=
    (hint.const_mul w.lip).mono'
      (aesm_ms fun j => (w.meas.comp_aemeasurable (hm j).aemeasurable).aestronglyMeasurable)
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs, abs_of_nonneg (ms_nonneg _ _)]
        exact ms_act_le w d (x ω))
  refine ⟨hφ, ?_⟩
  rw [← integral_const_mul]
  exact integral_mono hφ (hint.const_mul _) fun ω => ms_act_le w d (x ω)

/-- On Gaussian-mixture entries with an integrable mean square, the activation's expected mean square is at most
    `w.hi` times the input's, and at least `m V T` times it when every entry's mixing law meets `MixRatio T` (for the
    bounded activations). -/
theorem act_ems {fn : String} (w : ActMoments fn) {μ : Measure Ω} {d : ℕ} {x : Ω → ℕ → ℝ}
    {ρ : ℕ → Measure NNReal} (hlaw : ∀ i < d, HasLaw (fun ω => x ω i) (gaussMix (ρ i)) μ)
    (hint : Integrable (fun ω => ms d (x ω)) μ) :
    ∫ ω, ms d (fun i => w.φ (x ω i)) ∂μ ≤ w.hi * ∫ ω, ms d (x ω) ∂μ ∧
      ∀ m, w.lo = some m → ∀ V T, 0 < V → 0 ≤ T → (fn ∈ actBoundedFns → ∀ i < d, MixRatio T (ρ i)) →
        m V T * ∫ ω, ms d (x ω) ∂μ ≤ ∫ ω, ms d (fun i => w.φ (x ω i)) ∂μ := by
  have M := fun i (hi : i < d) => gaussMix_moments w (sq_integrable_of_ms hint hi (hlaw i hi))
  have hφ := (ms_comp_laws hlaw fun i hi => (M i hi).1).2
  have hx := (ms_comp_laws (g := id) hlaw fun i hi => sq_integrable_of_ms hint hi (hlaw i hi)).2
  simp only [id] at hx
  rw [hφ, hx, ← mul_div_assoc, Finset.mul_sum]
  refine ⟨div_le_div_of_nonneg_right (Finset.sum_le_sum fun i hi => (M i (Finset.mem_range.mp hi)).2.1)
    (Nat.cast_nonneg _), fun m hm V T hV hT hmix => ?_⟩
  rw [← mul_div_assoc, Finset.mul_sum]
  exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun i hi => (M i (Finset.mem_range.mp hi)).2.2 m hm V T hV hT
    fun hb => hmix hb i (Finset.mem_range.mp hi)) (Nat.cast_nonneg _)

/-- Entries all of law `gaussMix ρ`, with an integrable mean square: the expected mean square is `E_ρ v`. -/
theorem ems_gaussMix {μ : Measure Ω} {d : ℝ → ℕ} {x : ℝ → Ω → ℕ → ℝ} {ρ : Measure NNReal} {N : ℝ} (hd : 0 < d N)
    (hlaw : ∀ i < d N, HasLaw (fun ω => x N ω i) (gaussMix ρ) μ) (hint : Integrable (fun ω => ms (d N) (x N ω)) μ) :
    ENNReal.ofReal (ems μ d x N) = ∫⁻ v, ENNReal.ofReal v ∂ρ := by
  have h2 := sq_integrable_of_ms hint hd (hlaw 0 hd)
  have hx := (ms_comp_laws (g := id) hlaw fun _ _ => h2).2
  have hd0 : (d N : ℝ) ≠ 0 := by positivity
  simp only [id, Finset.sum_const, Finset.card_range, nsmul_eq_mul, mul_div_cancel_left₀ _ hd0] at hx
  rw [ems, show (fun ω => ms (d N) (x N ω)) = fun ω => ms (d N) fun i => x N ω i from rfl, hx,
    ofReal_integral_eq_lintegral_ofReal h2 (Filter.Eventually.of_forall fun _ => sq_nonneg _), lintegral_sq_gaussMix]

/-- `actκ`'s threshold is the input's. -/
theorem actκ_N0 {fn : String} (w : ActMoments fn) (c : Cert) : (actκ w [c]).2.2 = c.N0 := by
  simp only [actκ]
  split <;> rfl

/-- **The activation's expected mean square within `actκ w`**, beyond the input's threshold: from the input's
    Gaussian-mixture law (`gmix = some T`; the rule's `x ≤ 0` for the bounded activations gives `MixRatio (max T 0)`)
    or, otherwise, from `φ² ≤ lip z²`. -/
theorem act_holds {fn : String} (w : ActMoments fn) {μ : Measure Ω} {d : ℝ → ℕ} {x : ℝ → Ω → ℕ → ℝ}
    (hm : ∀ N j, AEStronglyMeasurable (fun ω => x N ω j) μ)
    (hint : ∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms (d N) (x N ω)) μ) {c : Cert} (hc : Holds A r (ems μ d x) c)
    (hlaw : LawHolds μ d x (val A r c.exp) c.N0 c.law) (hb : fn ∈ actBoundedFns → val A r c.exp ≤ 0) :
    Within (actκ w [c]).1 (actκ w [c]).2.1 (actκ w [c]).2.2 (fun N => N ^ (2 * val A r c.exp))
      (ems μ d fun N ω i => w.φ (x N ω i)) := by
  cases hg : c.law.gmix with
  | none =>
    simp only [actκ, hg]
    refine ⟨fun l hl => by simp at hl, fun N hN hN0 => ⟨?_, fun l hl => by simp at hl⟩⟩
    calc ems μ d (fun N ω i => w.φ (x N ω i)) N ≤ w.lip * ems μ d x N := (act_ems_lip w (hm N) (hint N hN)).2
      _ ≤ w.lip * (c.hi * N ^ (2 * val A r c.exp)) := mul_le_mul_of_nonneg_left (hc.2 N hN hN0).1 w.lip_nonneg
      _ = _ := by ring
  | some T =>
    simp only [actκ, hg]
    have hT : 0 ≤ max T 0 := le_max_right _ _
    refine ⟨fun l hl => ?_, fun N hN hN0 => ?_⟩
    · simp only [Option.bind_eq_some_iff, Option.map_eq_some_iff] at hl
      obtain ⟨m, hm', l0, hl0, rfl⟩ := hl
      have hpos := hc.1 l0 hl0
      exact mul_pos (w.lower m hm' _ _ (hpos.trans_le (hc.lo_le_hi hl0)) hT).1 hpos
    obtain ⟨ρ, hρ⟩ := hlaw.2 T hg N hN hN0
    obtain ⟨hu, hlo⟩ := hc.2 N hN hN0
    obtain ⟨Eu, El⟩ := act_ems w (fun i hi => (hρ i hi).1) (hint N hN)
    have hp : 0 ≤ N ^ (2 * val A r c.exp) := Real.rpow_nonneg (by linarith) _
    refine ⟨?_, fun l hl => ?_⟩
    · calc ems μ d (fun N ω i => w.φ (x N ω i)) N ≤ w.hi * ems μ d x N := Eu
        _ ≤ w.hi * (c.hi * N ^ (2 * val A r c.exp)) := mul_le_mul_of_nonneg_left hu (upperConst_nonneg w)
        _ = _ := by ring
    simp only [Option.bind_eq_some_iff, Option.map_eq_some_iff] at hl
    obtain ⟨m, hm', l0, hl0, rfl⟩ := hl
    have hV : 0 < c.hi := (hc.1 l0 hl0).trans_le (hc.lo_le_hi hl0)
    have hmV := (w.lower m hm' _ _ hV hT).1
    refine le_trans ?_ (El m hm' c.hi (max T 0) hV hT fun hbd i hi => (hρ i hi).2.2.trans ?_)
    · rw [mul_assoc]
      exact mul_le_mul_of_nonneg_left (hlo l0 hl0) hmV.le
    gcongr
    exact (mul_le_mul_of_nonneg_right (le_max_left T 0) hp).trans
      (mul_le_of_le_one_right hT (Real.rpow_le_one_of_one_le_of_nonpos hN (by linarith [hb hbd])))

/-- **The activation's law fact `actLaw w`**: `E ms(φ x)² ≤ lip² E ms(x)²`, the input's fourth moment read from its
    `q4` or bounded from its Gaussian-mixture law and upper constant (`ems_sq_gaussMix_le`). -/
theorem act_lawHolds {fn : String} (w : ActMoments fn) {μ : Measure Ω} {d : ℝ → ℕ} {x : ℝ → Ω → ℕ → ℝ}
    (hm : ∀ N j, AEStronglyMeasurable (fun ω => x N ω j) μ)
    (hint : ∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms (d N) (x N ω)) μ) {c : Cert} (hc : Holds A r (ems μ d x) c)
    (hlaw : LawHolds μ d x (val A r c.exp) c.N0 c.law) :
    LawHolds μ d (fun N ω i => w.φ (x N ω i)) (val A r c.exp) c.N0 (actLaw w [c]) := by
  refine ⟨fun Q hQ N hN hN0 => ?_, fun T hT => by simp [actLaw] at hT⟩
  simp only [actLaw, Option.map_eq_some_iff] at hQ
  obtain ⟨Q', hQ', rfl⟩ := hQ
  have hN' : 0 < N := by linarith
  have h4 : Integrable (fun ω => ms (d N) (x N ω) ^ 2) μ ∧
      ∫ ω, ms (d N) (x N ω) ^ 2 ∂μ ≤ Q' * N ^ (4 * val A r c.exp) := by
    cases hq : c.law.q4 with
    | some Q0 =>
      simp only [hq, Option.some_or, Option.some.injEq] at hQ'
      subst hQ'
      exact hlaw.1 _ hq N hN hN0
    | none =>
      simp only [hq, Option.none_or, Option.map_eq_some_iff] at hQ'
      obtain ⟨T, hT, rfl⟩ := hQ'
      obtain ⟨ρ, hρ⟩ := hlaw.2 T hT N hN hN0
      have hp : 0 ≤ N ^ (2 * val A r c.exp) := Real.rpow_nonneg hN'.le _
      have ha : 0 ≤ max T 0 * N ^ (2 * val A r c.exp) := mul_nonneg (le_max_right _ _) hp
      obtain ⟨hi4, hE4⟩ := ems_sq_gaussMix_le ha (hm N) (fun i hi => ⟨(hρ i hi).1, (hρ i hi).2.1,
        (hρ i hi).2.2.trans (by gcongr; exact le_max_left _ _)⟩) (hint N hN)
      refine ⟨hi4, hE4.trans ?_⟩
      have h4 : N ^ (4 * val A r c.exp) = N ^ (2 * val A r c.exp) * N ^ (2 * val A r c.exp) := by
        rw [← Real.rpow_add hN']
        ring_nf
      rw [h4]
      calc 3 * (max T 0 * N ^ (2 * val A r c.exp)) * ems μ d x N
          ≤ 3 * (max T 0 * N ^ (2 * val A r c.exp)) * (c.hi * N ^ (2 * val A r c.exp)) :=
            mul_le_mul_of_nonneg_left (hc.2 N hN hN0).1 (by positivity)
        _ = _ := by ring
  obtain ⟨hi4, hE4⟩ := h4
  have hle : ∀ ω, ms (d N) (fun i => w.φ (x N ω i)) ^ 2 ≤ w.lip ^ 2 * ms (d N) (x N ω) ^ 2 := fun ω => by
    rw [← mul_pow]
    exact pow_le_pow_left₀ (ms_nonneg _ _) (ms_act_le w _ _) 2
  have hI : Integrable (fun ω => ms (d N) (fun i => w.φ (x N ω i)) ^ 2) μ :=
    (hi4.const_mul _).mono'
      ((aesm_ms fun j => (w.meas.comp_aemeasurable (hm N j).aemeasurable).aestronglyMeasurable).pow 2)
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
        exact hle ω)
  refine ⟨hI, (integral_mono hI (hi4.const_mul _) hle).trans ?_⟩
  rw [integral_const_mul, mul_assoc]
  exact mul_le_mul_of_nonneg_left hE4 (sq_nonneg _)

/-- An entrywise measurable map keeps a tensor a function of its sources (any sources containing them). -/
theorem depsHold_act {fn : String} (w : ActMoments fn) {S : String → ℝ → MeasurableSpace Ω} {d : ℝ → ℕ}
    {x : ℝ → Ω → ℕ → ℝ} {D D' : List String} (h : ∀ l ∈ D, l ∈ D') (hx : DepsHold S d x (some D)) :
    DepsHold S d (fun N ω i => w.φ (x N ω i)) (some D') := fun N hN =>
  measurable_deps_mono h ((measurable_pi_iff.mpr fun j => w.meas.comp (measurable_pi_apply j)).comp (hx N hN))

/-- **`act` at init, on the node's own data.** For an act node running the witness's executed activation on one
    input with measurable entries within certificate `c` (all components): if the engine's act rule maps `c.exp` to
    `e`, the output is within `Cert.of e (actκ w [c]) st (actLaw w [c]) D` (`st` containing `c`'s stated
    assumptions, `D` sources the output is a function of when the input is one of `c.deps`). -/
theorem act_local (hr : ∀ a, 0 ≤ r a) {fn : String} (w : ActMoments fn) {op : OpInfo} {inputs : List ℕ}
    {p : Option ParamScales} {ctx : Ctx} (hk : op.kind = "act") (hng : pretrainedShape p = false) (hf : op.fn = fn)
    {asm : String → Prop} {S : String → ℝ → MeasurableSpace Ω} {μ : Measure Ω} {d : ℝ → ℕ} {x : ℝ → Ω → ℕ → ℝ}
    (hm : ∀ N j, AEStronglyMeasurable (fun ω => x N ω j) μ) {c : Cert} (hc : ConcF A r asm S μ d x c) {e : Exp}
    (he : (forwardNode op inputs p ctx).rule [c.exp] = some e) {st : List String} (hst : ∀ s ∈ c.stated, s ∈ st)
    {D : Option (List String)} (hD : DepsHold S d x c.deps → DepsHold S d (fun N ω i => w.φ (x N ω i)) D) :
    ConcF A r asm S μ d (fun N ω i => w.φ (x N ω i)) (Cert.of e (actκ w [c]) st (actLaw w [c]) D) := by
  obtain ⟨hv, hb⟩ := act_rule_val (A := A) hr hk hng (hf ▸ w.exec) w.map_zero he
  have hb' : fn ∈ actBoundedFns → val A r c.exp ≤ 0 := fun h => hb (by rw [hf]; exact h)
  have hin : (∀ s ∈ st, asm s) → ∀ s ∈ c.stated, asm s := fun h s hs => h s (hst s hs)
  refine ⟨fun h => ?_, fun h => ?_⟩
  all_goals
    obtain ⟨hint, hc0⟩ := hc.1 (hin h)
    obtain ⟨hl, hd⟩ := hc.2 (hin h)
  · refine ⟨fun N hN => (act_ems_lip w (hm N) (hint N hN)).1, ?_⟩
    show Within _ _ _ (fun N => N ^ (2 * val A r e)) _
    rw [hv]
    exact act_holds w hm hint hc0 hl hb'
  · refine ⟨?_, hD hd⟩
    show LawHolds μ d _ (val A r e) (actκ w [c]).2.2 (actLaw w [c])
    rw [hv, actκ_N0]
    exact act_lawHolds w hm hint hc0 hl

/-- **`act` is sound at init** (`Pre.actExec w`): the certificate the engine's act rule, `actκ w` and `actLaw w`
    produce holds for the executed activation's output. -/
theorem act_kindSound {fn : String} (w : ActMoments fn) : KindSound "act" (actExec (Ω := Ω) w) := by
  intro A r hr asm S n μ ins od hk ⟨d, x, hd, hx, hng, hfn, hexec, hκ, hlaw, hsrc, hod, hm⟩ cs c hcs hc
  subst od
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hx hcs hc
  have hout : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) = fun N ω i => w.φ (x N ω i) := by
    rw [hexec, hx]
    rfl
  rw [hout, hκ, hlaw]
  refine act_local hr w hk hng hfn hm h0 he (stated_sub (List.Subset.refl _)) fun hD => ?_
  cases hc0 : c0.deps with
  | none => simp [Node.deps, hsrc, hc0, DepsHold]
  | some D =>
    rw [Node.deps_one hsrc hc0]
    rw [hc0] at hD
    exact depsHold_act w (fun l hl => List.mem_eraseDups.mpr (by simp [hl])) hD

/-! ### Moment witnesses, from the proved claims, and non-vacuity -/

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

theorem measurable_silu : Measurable (Ops.silu : ℝ → ℝ) := by
  rw [funext Ops.silu_real]
  exact (continuous_id.mul _root_.continuous_sigmoid).measurable

theorem measurable_relu6 : Measurable (Ops.relu6 : ℝ → ℝ) := by
  simp only [funext Ops.relu6_real]
  fun_prop

theorem relu_sq_le (z : ℝ) : Ops.relu z ^ 2 ≤ 1 * z ^ 2 := by
  nlinarith [relu_sq_add z, sq_nonneg (Ops.relu (-z))]

theorem tanh_sq_le (z : ℝ) : Ops.tanhAct z ^ 2 ≤ 1 * z ^ 2 :=
  sq_le_one_mul (act_bounded_forward_identity_holds.1 z).1

theorem silu_sq_le (z : ℝ) : Ops.silu z ^ 2 ≤ 1 * z ^ 2 :=
  sq_le_one_mul (act_bounded_forward_identity_holds.2.1 z).1

theorem gelu_sq_le (z : ℝ) : Ops.gelu z ^ 2 ≤ 1 * z ^ 2 :=
  sq_le_one_mul (act_bounded_forward_identity_holds.2.2.1 z).1

theorem relu6_sq_le (z : ℝ) : Ops.relu6 z ^ 2 ≤ 1 * z ^ 2 := sq_le_one_mul (by
  simp only [Ops.relu6_real]
  rw [abs_of_nonneg (le_min (le_max_right _ _) (by norm_num))]
  exact (min_le_left _ _).trans (max_le (le_abs_self z) (abs_nonneg z)))

/-- A lower moment `m₀ v ≤ E φ(Z)²` at every variance integrates over any mixing law. -/
theorem lower_of_pointwise {φ : ℝ → ℝ} {m₀ : ℝ} (hm : 0 ≤ m₀)
    (h : ∀ v : NNReal, m₀ * v ≤ ∫ z, φ z ^ 2 ∂gaussianReal 0 v) (ρ : Measure NNReal) :
    ENNReal.ofReal m₀ * ∫⁻ v, ENNReal.ofReal v ∂ρ ≤ ∫⁻ v, ENNReal.ofReal (∫ z, φ z ^ 2 ∂gaussianReal 0 v) ∂ρ := by
  rw [← lintegral_const_mul _ measurable_coe_nnreal_real.ennreal_ofReal]
  refine lintegral_mono fun v => ?_
  rw [← ENNReal.ofReal_mul hm]
  exact ENNReal.ofReal_le_ofReal (h v)

/-- ReLU, exact: `E relu(Z)² = v/2` (claims.ACT_RELU_FORWARD), on any mixing law. -/
noncomputable def reluMoments : ActMoments "relu" where
  φ := Ops.relu
  exec := by simp
  meas := measurable_relu
  hi := 1 / 2
  upper v := ⟨(gauss_sq_le measurable_relu relu_sq_le v).1, by rw [gaussian_relu_sq, mul_comm]⟩
  lip := 1
  lip_nonneg := zero_le_one
  lip_sq := relu_sq_le
  lo := some fun _ _ => 1 / 2
  lower m hm _ _ _ _ := by
    cases hm
    exact ⟨by norm_num, fun ρ _ _ => lower_of_pointwise (by norm_num)
      (fun v => by rw [gaussian_relu_sq, mul_comm]) ρ⟩

/-- `v/(1+3v) ≥ v (1+6t)/(1+3t)² − 3v²/(1+3t)²`, the tangent minorant of `1/(1+3v)` at `t` (gap `9v(t−v)²/…`). -/
theorem tanh_tangent {v t : ℝ} (hv : 0 ≤ v) (ht : 0 ≤ t) :
    (1 + 6 * t) / (1 + 3 * t) ^ 2 * v ≤ v / (1 + 3 * v) + 3 / (1 + 3 * t) ^ 2 * v ^ 2 := by
  have h : v / (1 + 3 * v) + 3 / (1 + 3 * t) ^ 2 * v ^ 2 - (1 + 6 * t) / (1 + 3 * t) ^ 2 * v =
      9 * v * (t - v) ^ 2 / ((1 + 3 * t) ^ 2 * (1 + 3 * v)) := by
    field_simp
    ring
  have : 0 ≤ 9 * v * (t - v) ^ 2 / ((1 + 3 * t) ^ 2 * (1 + 3 * v)) := by positivity
  linarith

/-- tanh on a mixing law with `MixRatio t`: `E ≥ E_ρ v / (1 + 3t)`, integrating `E tanh(Z_v)² ≥ v/(1+3v)`
    (claims.ACT_TANH_LOWER) through its tangent minorant at `t`. -/
theorem tanh_mix_lower {t : ℝ} (ht : 0 ≤ t) {ρ : Measure NNReal} (hmix : MixRatio t ρ)
    (hfin : ∫⁻ v, ENNReal.ofReal v ∂ρ ≠ ⊤) :
    ENNReal.ofReal (1 / (1 + 3 * t)) * ∫⁻ v, ENNReal.ofReal v ∂ρ ≤
      ∫⁻ v, ENNReal.ofReal (∫ z, Ops.tanhAct z ^ 2 ∂gaussianReal 0 v) ∂ρ := by
  set I := ∫⁻ v, ENNReal.ofReal v ∂ρ
  have hb : (0 : ℝ) ≤ 3 / (1 + 3 * t) ^ 2 := by positivity
  have hm : (0 : ℝ) ≤ 1 / (1 + 3 * t) := by positivity
  have hbt : (0 : ℝ) ≤ 3 / (1 + 3 * t) ^ 2 * t := by positivity
  have ha : (1 + 6 * t) / (1 + 3 * t) ^ 2 = 1 / (1 + 3 * t) + 3 / (1 + 3 * t) ^ 2 * t := by
    field_simp
    ring
  have hpt : ∀ v : NNReal, ENNReal.ofReal ((1 + 6 * t) / (1 + 3 * t) ^ 2) * ENNReal.ofReal v ≤
      ENNReal.ofReal (∫ z, Ops.tanhAct z ^ 2 ∂gaussianReal 0 v) +
        ENNReal.ofReal (3 / (1 + 3 * t) ^ 2) * ENNReal.ofReal ((v : ℝ) ^ 2) := fun v => by
    rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul hb,
      ← ENNReal.ofReal_add (integral_nonneg fun _ => sq_nonneg _) (by positivity)]
    exact ENNReal.ofReal_le_ofReal ((tanh_tangent v.2 ht).trans
      (add_le_add (act_tanh_lower_identity_holds.{0}.2 v).1 le_rfl))
  have hint := lintegral_mono (μ := ρ) hpt
  rw [lintegral_const_mul _ measurable_coe_nnreal_real.ennreal_ofReal,
    lintegral_add_right _ ((measurable_coe_nnreal_real.pow_const 2).ennreal_ofReal.const_mul _),
    lintegral_const_mul _ (measurable_coe_nnreal_real.pow_const 2).ennreal_ofReal, ha,
    ENNReal.ofReal_add hm hbt, add_mul] at hint
  have h2 : ENNReal.ofReal (3 / (1 + 3 * t) ^ 2) * ∫⁻ v, ENNReal.ofReal ((v : ℝ) ^ 2) ∂ρ ≤
      ENNReal.ofReal (3 / (1 + 3 * t) ^ 2 * t) * I := by
    rw [ENNReal.ofReal_mul hb, mul_assoc]
    exact mul_le_mul_right hmix _
  exact ENNReal.le_of_add_le_add_right (ENNReal.mul_ne_top ENNReal.ofReal_ne_top hfin)
    (hint.trans (add_le_add le_rfl h2))

/-- tanh: `E tanh(Z)² ≤ v` (|tanh z| ≤ |z|, claims.ACT_BOUNDED_FORWARD) on any input, and `≥ E_ρ v / (1 + 3T)`
    on mixing laws with `MixRatio T` (`tanh_mix_lower`). -/
noncomputable def tanhMoments : ActMoments "tanh" where
  φ := Ops.tanhAct
  exec := by simp
  meas := ActLower.continuous_tanh.measurable
  hi := 1
  upper := gauss_sq_le ActLower.continuous_tanh.measurable tanh_sq_le
  lip := 1
  lip_nonneg := zero_le_one
  lip_sq := tanh_sq_le
  lo := some fun _ T => 1 / (1 + 3 * T)
  lower m hm _ T _ hT := by
    cases hm
    exact ⟨by positivity, fun ρ hfin hmix => tanh_mix_lower hT (hmix (by simp [actBoundedFns, Gen.act])) hfin⟩

/-- SiLU: `v/4 ≤ E silu(Z)² ≤ v/2` on any mixing law (claims.ACT_SILU_LOWER). -/
noncomputable def siluMoments : ActMoments "silu" where
  φ := Ops.silu
  exec := by simp
  meas := measurable_silu
  hi := 1 / 2
  upper v := ⟨(gauss_sq_le measurable_silu silu_sq_le v).1, (act_silu_lower_identity_holds.{0}.1 v).2⟩
  lip := 1
  lip_nonneg := zero_le_one
  lip_sq := silu_sq_le
  lo := some fun _ _ => 1 / 4
  lower m hm _ _ _ _ := by
    cases hm
    exact ⟨by norm_num, fun ρ _ _ => lower_of_pointwise (by norm_num)
      (fun v => (act_silu_lower_identity_holds.{0}.1 v).1) ρ⟩

/-- Exact GELU: `v/4 ≤ E gelu(Z)² ≤ v/2` on any mixing law (claims.ACT_GELU_LOWER). -/
noncomputable def geluMoments : ActMoments "gelu" where
  φ := Ops.gelu
  exec := by simp
  meas := Gelu.measurable_gelu
  hi := 1 / 2
  upper v := ⟨(gauss_sq_le Gelu.measurable_gelu gelu_sq_le v).1, (act_gelu_lower_identity_holds.{0}.1 v).2⟩
  lip := 1
  lip_nonneg := zero_le_one
  lip_sq := gelu_sq_le
  lo := some fun _ _ => 1 / 4
  lower m hm _ _ _ _ := by
    cases hm
    exact ⟨by norm_num, fun ρ _ _ => lower_of_pointwise (by norm_num)
      (fun v => (act_gelu_lower_identity_holds.{0}.1 v).1) ρ⟩

/-- ReLU6: upper only (`|relu6 z| ≤ |z|`); no Gaussian lower moment is proved. -/
noncomputable def relu6Moments : ActMoments "relu6" where
  φ := Ops.relu6
  exec := by simp
  meas := measurable_relu6
  hi := 1
  upper := gauss_sq_le measurable_relu6 relu6_sq_le
  lip := 1
  lip_nonneg := zero_le_one
  lip_sq := relu6_sq_le
  lo := none
  lower _ hm := by cases hm

/-- The identity activation, exact: `E Z² = v`. -/
noncomputable def identityMoments : ActMoments "identity" where
  φ := id
  exec := by simp
  meas := measurable_id
  hi := 1
  upper := gauss_sq_le measurable_id fun z => by simp
  lip := 1
  lip_nonneg := zero_le_one
  lip_sq z := by simp
  lo := some fun _ _ => 1
  lower m hm _ _ _ _ := by
    cases hm
    exact ⟨one_pos, fun ρ _ _ => lower_of_pointwise zero_le_one
      (fun v => by simp [integral_sq_gaussianReal_zero]) ρ⟩

/-- `Pre.actExec w` is satisfiable for every witness and sources: an act node on the coordinates of a standard
    Gaussian vector of width `⌈N⌉` (`ω : ℕ → ℝ`, entry `i` = `ω i`). -/
theorem actExec_witness {fn : String} (w : ActMoments fn) (A : Finset String) (r : String → ℝ)
    (asm : String → Prop) (S : String → ℝ → MeasurableSpace (ℕ → ℝ)) :
    ∃ (n : Node (ℕ → ℝ)) (ins : Inputs (ℕ → ℝ)) (od : ℝ → ℕ), n.op.op.kind = "act" ∧
      actExec w A r asm S n (Measure.infinitePi fun _ => gaussianReal 0 1) ins od :=
  ⟨⟨⟨{ kind := "act", fn := fn }, [0], none, {}⟩, fun _ _ xs i => w.φ ((xs.headD fun _ => 0) i), actκ w,
    actLaw w, some []⟩, ⟨[fun N => ⌈N⌉₊], [fun _ ω i => ω i]⟩, fun N => ⌈N⌉₊, rfl, _, _, rfl, rfl, rfl, rfl, rfl,
    rfl, rfl, rfl, rfl, fun _ j => (measurable_pi_apply j).aestronglyMeasurable⟩

/-! ### A fresh Gaussian row against an independent input is a Gaussian mixture -/

/-- A weighted sum of independent standard Gaussians: `∑ a_j Z_j ~ N(0, ∑ a_j²)`. -/
theorem hasLaw_wsum {Ω' : Type*} [MeasurableSpace Ω'] {μ : Measure Ω'} [IsProbabilityMeasure μ] {n : ℕ}
    {Z : Fin n → Ω' → ℝ} (hZ : ∀ j, HasLaw (Z j) (gaussianReal 0 1) μ) (hind : iIndepFun Z μ) (a : Fin n → ℝ) :
    HasLaw (fun ω => ∑ j, a j * Z j ω) (gaussianReal 0 (∑ j, a j ^ 2).toNNReal) μ := by
  set X : Fin n → Ω' → ℝ := fun j ω => a j * Z j ω
  have hlaw : ∀ j, HasLaw (X j) (gaussianReal 0 (.mk (a j ^ 2) (sq_nonneg _) * 1)) μ := fun j => by
    simpa [X] using gaussianReal_const_mul (hZ j) (a j)
  have hindX : iIndepFun X μ := hind.comp (fun j x => a j * x) fun j => measurable_const_mul (a j)
  have hL2 : ∀ j, MemLp (X j) 2 μ := fun j => (hlaw j).hasGaussianLaw.memLp_two
  have hY := hindX.hasGaussianLaw_fun_sum fun j => (hlaw j).hasGaussianLaw
  have hmean : ∫ ω, ∑ j, X j ω ∂μ = 0 := by
    rw [integral_finsetSum _ fun j _ => (hL2 j).integrable one_le_two]
    exact Finset.sum_eq_zero fun j _ => by rw [(hlaw j).integral_eq, integral_id_gaussianReal]
  have hvar : Var[fun ω => ∑ j, X j ω; μ] = ∑ j, a j ^ 2 := by
    rw [show (fun ω => ∑ j, X j ω) = ∑ j, X j from (Finset.sum_fn _ _).symm,
      IndepFun.variance_sum (fun j _ => hL2 j) fun j _ j' _ h => hindX.indepFun h]
    simp [fun j => (hlaw j).variance_eq, variance_id_gaussianReal]
  exact ⟨hY.aemeasurable, by rw [hY.map_eq_gaussianReal, hmean, hvar]⟩

/-- **A fresh Gaussian linear map's output entry is a Gaussian mixture**: a standard Gaussian row `G`, scaled by `c`,
    against an input `X` independent of it has `c ∑ G_j X_j` of law `gaussMix ρ`, `ρ` the law of `c² ‖X‖²`
    (conditionally on `X`, `N(0, c² ‖X‖²)`). -/
theorem hasLaw_gaussMix_of_indep {μ : Measure Ω} [IsProbabilityMeasure μ] {n : ℕ} {G X : Ω → Fin n → ℝ}
    (hG : HasLaw G (Measure.pi fun _ => gaussianReal 0 1) μ) (hX : AEMeasurable X μ) (hind : IndepFun G X μ)
    (c : ℝ) :
    HasLaw (fun ω => ∑ j, c * G ω j * X ω j)
      (gaussMix (μ.map fun ω => (c ^ 2 * ∑ j, X ω j ^ 2).toNNReal)) μ := by
  set PG := Measure.pi fun _ : Fin n => gaussianReal 0 1
  have hGX := hind.hasLaw_prod hG (hasLaw_map hX)
  set F : (Fin n → ℝ) × (Fin n → ℝ) → ℝ := fun p => ∑ j, c * p.1 j * p.2 j
  have hF : Measurable F := by fun_prop
  set q : (Fin n → ℝ) → NNReal := fun x => (c ^ 2 * ∑ j, x j ^ 2).toNNReal
  have hq : Measurable q := by fun_prop
  have hcoord : iIndepFun (fun j (g : Fin n → ℝ) => g j) PG :=
    (iIndepFun_iff_hasLaw_pi_pi fun j => (measurePreserving_eval (fun _ => gaussianReal 0 1) j).hasLaw).mpr
      HasLaw.id
  refine ⟨hF.comp_aemeasurable hGX.aemeasurable, ?_⟩
  rw [show (fun ω => ∑ j, c * G ω j * X ω j) = F ∘ fun ω => (G ω, X ω) from rfl,
    ← AEMeasurable.map_map_of_aemeasurable (hGX.map_eq ▸ hF.aemeasurable) hGX.aemeasurable, hGX.map_eq,
    show (fun ω => q (X ω)) = q ∘ X from rfl, ← AEMeasurable.map_map_of_aemeasurable hq.aemeasurable hX]
  ext s hs
  rw [Measure.map_apply hF hs, Measure.prod_apply_symm (hF hs), gaussMix,
    Measure.bind_apply hs measurable_gaussianReal_var.aemeasurable,
    lintegral_map (f := fun v : NNReal => gaussianReal 0 v s)
      ((Measure.measurable_coe hs).comp measurable_gaussianReal_var) hq]
  refine lintegral_congr fun x => ?_
  have h := (hasLaw_wsum (Z := fun j (g : Fin n → ℝ) => g j)
    (fun j => (measurePreserving_eval (fun _ => gaussianReal 0 1) j).hasLaw) hcoord fun j => c * x j).map_eq
  have hqx : q x = (∑ j, (c * x j) ^ 2).toNNReal := by simp only [q, Finset.mul_sum, mul_pow]
  rw [hqx, ← h, Measure.map_apply (by fun_prop) hs]
  congr 1
  ext g
  simp only [Set.mem_preimage, F]
  rw [Finset.sum_congr rfl fun j _ => show c * g j * x j = c * x j * g j by ring]

end TensorEngine.AbsInt
