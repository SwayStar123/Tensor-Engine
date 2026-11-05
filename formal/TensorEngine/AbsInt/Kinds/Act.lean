/- Local soundness of `act` at init under `Pre/Act.lean`: the rule's exponent (the input's, via `forwardNode_ok`, the
   generated claims ACT_RELU_FORWARD / ACT_BOUNDED_FORWARD and the identity fall-through, with the bounded-input
   requirement `x ≤ 0` for tanh / silu / gelu / relu6); the constants from the executed activation's Gaussian second
   moment integrated over the mixing laws the input's certificate carries (`gmix`), else from `φ² ≤ lip z²`; the
   entry fourth moment `lip² M` (M the input's effective one, `Cert.m4e`); sources passed through. Witnesses from the
   proved claims (act_relu_forward, act_bounded_forward, act_tanh_lower, act_silu_lower, act_gelu_lower; tanh's lower
   one on mixing laws of bounded moment ratio, `tanh_mix_lower`); a fresh Gaussian row on an independent input
   yields such a mixture (`hasLaw_gaussMix_of_indep`, Kinds/Linear). -/
import TensorEngine.AbsInt.Law
import TensorEngine.AbsInt.Pre.Act
import TensorEngine.AbsInt.Obligation
import TensorEngine.Proofs.ActLower
import TensorEngine.Proofs.ElementwiseClaims
import TensorEngine.Proofs.RuleCheck.Forward2Basic
import Mathlib.Probability.ProductMeasure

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

/-- On a square-integrable Gaussian mixture, `φ²` is integrable, `E φ² ≤ hi E z²` (the Gaussian upper moment
    integrated over `ρ`), and `m T E z² ≤ E φ²` when `ρ` meets the witness's mixing condition at `T`. -/
theorem gaussMix_moments {fn : String} (w : ActMoments fn) {ρ : Measure NNReal}
    (h2 : Integrable (fun z : ℝ => z ^ 2) (gaussMix ρ)) :
    Integrable (fun z => w.φ z ^ 2) (gaussMix ρ) ∧ ∫ z, w.φ z ^ 2 ∂gaussMix ρ ≤ w.hi * ∫ z, z ^ 2 ∂gaussMix ρ ∧
      ∀ m, w.lo = some m → ∀ T, 0 ≤ T → (fn ∈ actBoundedFns → MixRatio T ρ) →
        m T * ∫ z, z ^ 2 ∂gaussMix ρ ≤ ∫ z, w.φ z ^ 2 ∂gaussMix ρ := by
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
  refine ⟨hiφ, ?_, fun m hm T hT hmix => ?_⟩
  · refine (ENNReal.toReal_mono (ENNReal.mul_lt_top ENNReal.ofReal_lt_top hL2).ne hup).trans_eq ?_
    rw [ENNReal.toReal_mul, ENNReal.toReal_ofReal (upperConst_nonneg w)]
  obtain ⟨hmV, hlo⟩ := w.lower m hm T hT
  have hle : ENNReal.ofReal (m T) * ∫⁻ z, ENNReal.ofReal (z ^ 2) ∂gaussMix ρ ≤
      ∫⁻ z, ENNReal.ofReal (w.φ z ^ 2) ∂gaussMix ρ := by
    rw [hφ, hz]
    exact hlo ρ (hz ▸ hL2.ne) hmix
  refine le_of_eq_of_le ?_ (ENNReal.toReal_mono hLφ.ne hle)
  rw [ENNReal.toReal_mul, ENNReal.toReal_ofReal hmV.le]

/-- `ms(φ ∘ x) ≤ lip · ms x`. -/
theorem ms_act_le {fn : String} (w : ActMoments fn) (d : ℕ) (x : ℕ → ℝ) :
    ms d (fun i => w.φ (x i)) ≤ w.lip * ms d x := by
  unfold ms
  rw [← mul_div_assoc, Finset.mul_sum]
  exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => w.lip_sq (x i)) (Nat.cast_nonneg _)

/-- `ms4(φ ∘ x) ≤ lip² · ms4 x` (`φ⁴ ≤ lip² z⁴`). -/
theorem ms4_act_le {fn : String} (w : ActMoments fn) (d : ℕ) (x : ℕ → ℝ) :
    ms4 d (fun i => w.φ (x i)) ≤ w.lip ^ 2 * ms4 d x := by
  unfold ms4
  rw [← mul_div_assoc, Finset.mul_sum]
  refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg _)
  calc w.φ (x i) ^ 4 = (w.φ (x i) ^ 2) ^ 2 := by ring
    _ ≤ (w.lip * x i ^ 2) ^ 2 := pow_le_pow_left₀ (sq_nonneg _) (w.lip_sq (x i)) 2
    _ = _ := by ring

omit [MeasurableSpace Ω] in
/-- The activation of measurable entries is measurable (any σ-algebra). -/
theorem measurable_act {fn : String} (w : ActMoments fn) {m : MeasurableSpace Ω} {d : ℕ} {x : Ω → ℕ → ℝ}
    (hm : Measurable[m] fun ω (j : Fin d) => x ω j) : Measurable[m] fun ω (j : Fin d) => w.φ (x ω j) :=
  measurable_pi_iff.mpr fun j => w.meas.comp ((measurable_pi_apply j).comp hm)

/-- On measurable entries with an integrable mean square (any law), the activation's mean square is integrable,
    its expectation at most `lip` times the input's. -/
theorem act_ems_lip {fn : String} (w : ActMoments fn) {μ : Measure Ω} {d : ℕ} {x : Ω → ℕ → ℝ}
    (hm : Measurable fun ω (j : Fin d) => x ω j) (hint : Integrable (fun ω => ms d (x ω)) μ) :
    Integrable (fun ω => ms d fun i => w.φ (x ω i)) μ ∧
      ∫ ω, ms d (fun i => w.φ (x ω i)) ∂μ ≤ w.lip * ∫ ω, ms d (x ω) ∂μ := by
  have hφ : Integrable (fun ω => ms d fun i => w.φ (x ω i)) μ :=
    (hint.const_mul w.lip).mono' (measurable_ms (measurable_act w hm)).aestronglyMeasurable
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs, abs_of_nonneg (ms_nonneg _ _)]
        exact ms_act_le w d (x ω))
  refine ⟨hφ, ?_⟩
  rw [← integral_const_mul]
  exact integral_mono hφ (hint.const_mul _) fun ω => ms_act_le w d (x ω)

/-- On Gaussian-mixture entries with an integrable mean square, the activation's expected mean square is at most
    `w.hi` times the input's, and at least `m T` times it when every entry's mixing law meets `MixRatio T` (for the
    bounded activations). -/
theorem act_ems {fn : String} (w : ActMoments fn) {μ : Measure Ω} {d : ℕ} {x : Ω → ℕ → ℝ}
    {ρ : ℕ → Measure NNReal} (hlaw : ∀ i < d, HasLaw (fun ω => x ω i) (gaussMix (ρ i)) μ)
    (hint : Integrable (fun ω => ms d (x ω)) μ) :
    ∫ ω, ms d (fun i => w.φ (x ω i)) ∂μ ≤ w.hi * ∫ ω, ms d (x ω) ∂μ ∧
      ∀ m, w.lo = some m → ∀ T, 0 ≤ T → (fn ∈ actBoundedFns → ∀ i < d, MixRatio T (ρ i)) →
        m T * ∫ ω, ms d (x ω) ∂μ ≤ ∫ ω, ms d (fun i => w.φ (x ω i)) ∂μ := by
  have M := fun i (hi : i < d) => gaussMix_moments w (sq_integrable_of_ms hint hi (hlaw i hi))
  have hφ := (ms_comp_laws hlaw fun i hi => (M i hi).1).2
  have hx := (ms_comp_laws (g := id) hlaw fun i hi => sq_integrable_of_ms hint hi (hlaw i hi)).2
  simp only [id] at hx
  rw [hφ, hx, ← mul_div_assoc, Finset.mul_sum]
  refine ⟨div_le_div_of_nonneg_right (Finset.sum_le_sum fun i hi => (M i (Finset.mem_range.mp hi)).2.1)
    (Nat.cast_nonneg _), fun m hm T hT hmix => ?_⟩
  rw [← mul_div_assoc, Finset.mul_sum]
  exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun i hi => (M i (Finset.mem_range.mp hi)).2.2 m hm T hT
    fun hb => hmix hb i (Finset.mem_range.mp hi)) (Nat.cast_nonneg _)

/-- `actκ`'s threshold is the input's. -/
theorem actκ_N0 {fn : String} (w : ActMoments fn) (c : Cert) : (actκ w [c]).2.2 = c.N0 := by
  simp only [actκ]
  split <;> rfl

/-- **The activation's expected mean square within `actκ w`**, beyond the input's threshold: from the input's
    Gaussian-mixture law (`gmix = some T`; the rule's `x ≤ 0` for the bounded activations gives `MixRatio (max T 0)`)
    or, otherwise, from `φ² ≤ lip z²`. -/
theorem act_holds {fn : String} (w : ActMoments fn) {μ : Measure Ω} {d : ℝ → ℕ} {x : ℝ → Ω → ℕ → ℝ}
    (hm : VecMeas (fun _ => ‹_›) d x)
    (hint : ∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms (d N) (x N ω)) μ) {c : Cert} (hc : Holds A r (ems μ d x) c)
    (hlaw : LawHolds μ d x (val A r c.exp) c.N0 c.law) (hb : fn ∈ actBoundedFns → val A r c.exp ≤ 0) :
    Within (actκ w [c]).1 (actκ w [c]).2.1 (actκ w [c]).2.2 (fun N => N ^ (2 * val A r c.exp))
      (ems μ d fun N ω i => w.φ (x N ω i)) := by
  cases hg : c.law.gmix with
  | none =>
    simp only [actκ, hg]
    refine ⟨fun l hl => by simp at hl, fun N hN hN0 => ⟨?_, fun l hl => by simp at hl⟩⟩
    calc ems μ d (fun N ω i => w.φ (x N ω i)) N ≤ w.lip * ems μ d x N := (act_ems_lip w (hm N hN) (hint N hN)).2
      _ ≤ w.lip * (c.hi * N ^ (2 * val A r c.exp)) := mul_le_mul_of_nonneg_left (hc.2 N hN hN0).1 w.lip_nonneg
      _ = _ := by ring
  | some T =>
    simp only [actκ, hg]
    have hT : 0 ≤ max T 0 := le_max_right _ _
    refine ⟨fun l hl => ?_, fun N hN hN0 => ?_⟩
    · simp only [Option.bind_eq_some_iff, Option.map_eq_some_iff] at hl
      obtain ⟨m, hm', l0, hl0, rfl⟩ := hl
      exact mul_pos (w.lower m hm' _ hT).1 (hc.1 l0 hl0)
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
    have hmT := (w.lower m hm' _ hT).1
    refine le_trans ?_ (El m hm' (max T 0) hT fun hbd i hi => (hρ i hi).2.2.trans ?_)
    · rw [mul_assoc]
      exact mul_le_mul_of_nonneg_left (hlo l0 hl0) hmT.le
    gcongr
    exact (mul_le_mul_of_nonneg_right (le_max_left T 0) hp).trans
      (mul_le_of_le_one_right hT (Real.rpow_le_one_of_one_le_of_nonpos hN (by linarith [hb hbd])))

/-- **The activation's law fact `actLaw w`**: `E ms4(φ x) ≤ lip² E ms4(x)`, the input's effective entry fourth
    moment (`m4e_sound`). -/
theorem act_lawHolds {fn : String} (w : ActMoments fn) {μ : Measure Ω} {d : ℝ → ℕ} {x : ℝ → Ω → ℕ → ℝ}
    (hm : VecMeas (fun _ => ‹_›) d x)
    (hint : ∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms (d N) (x N ω)) μ) {c : Cert} (hc : Holds A r (ems μ d x) c)
    (hlaw : LawHolds μ d x (val A r c.exp) c.N0 c.law) :
    LawHolds μ d (fun N ω i => w.φ (x N ω i)) (val A r c.exp) c.N0 (actLaw w [c]) := by
  refine ⟨fun M hM N hN hN0 => ?_, fun T hT => by simp [actLaw] at hT⟩
  simp only [actLaw, Option.map_eq_some_iff] at hM
  obtain ⟨M', hM', rfl⟩ := hM
  obtain ⟨hi4, hE4⟩ := (m4e_sound hint hc hlaw).1 M' hM' N hN hN0
  have hI : Integrable (fun ω => ms4 (d N) (fun i => w.φ (x N ω i))) μ :=
    (hi4.const_mul _).mono' (measurable_ms4 (measurable_act w (hm N hN))).aestronglyMeasurable
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs, abs_of_nonneg (ms4_nonneg _ _)]
        exact ms4_act_le w _ _)
  refine ⟨hI, (integral_mono hI (hi4.const_mul _) fun ω => ms4_act_le w _ _).trans ?_⟩
  rw [integral_const_mul, mul_assoc]
  exact mul_le_mul_of_nonneg_left hE4 (sq_nonneg _)

/-- **`act` at init, on the node's own data.** For a node `n` running the witness's executed activation on one
    input within certificate `c` (all components): if the engine's act rule maps `c.exp` to `e`, the output is
    within `Cert.of e (actκ w [c]) st (actLaw w [c]) (n.deps [c])` (`st` containing `c`'s stated assumptions). -/
theorem act_local (hr : ∀ a, 0 ≤ r a) {fn : String} (w : ActMoments fn) (n : Node Ω) {op : OpInfo}
    {inputs : List ℕ} {p : Option ParamScales} {ctx : Ctx} (hk : op.kind = "act") (hng : pretrainedShape p = false)
    (hf : op.fn = fn) {asm : String → Prop} {S : String → ℝ → MeasurableSpace Ω} {μ : Measure Ω} {d : ℝ → ℕ}
    {x : ℝ → Ω → ℕ → ℝ} {c : Cert} (hc : ConcF A r asm S μ d x c) {e : Exp}
    (he : (forwardNode op inputs p ctx).rule [c.exp] = some e) {st : List String} (hst : ∀ s ∈ c.stated, s ∈ st) :
    ConcF A r asm S μ d (fun N ω i => w.φ (x N ω i)) (Cert.of e (actκ w [c]) st (actLaw w [c]) (n.deps [c])) := by
  obtain ⟨hv, hb⟩ := act_rule_val (A := A) hr hk hng (hf ▸ w.exec) w.map_zero he
  have hb' : fn ∈ actBoundedFns → val A r c.exp ≤ 0 := fun h => hb (by rw [hf]; exact h)
  have hin : (∀ s ∈ st, asm s) → ∀ s ∈ c.stated, asm s := fun h s hs => h s (hst s hs)
  refine ⟨fun h => ?_, fun h => ?_⟩
  all_goals
    obtain ⟨hint, hc0⟩ := hc.1 (hin h)
    obtain ⟨hl, hd, hm⟩ := hc.2 (hin h)
  · refine ⟨fun N hN => (act_ems_lip w (hm N hN) (hint N hN)).1, ?_⟩
    show Within _ _ _ (fun N => N ^ (2 * val A r e)) _
    rw [hv]
    exact act_holds w hm hint hc0 hl hb'
  · refine ⟨?_, n.facts_of_outMeas (outMeas_one fun N _ hx => measurable_act w hx) (.cons ⟨hd, hm⟩ .nil)⟩
    show LawHolds μ d _ (val A r e) (actκ w [c]).2.2 (actLaw w [c])
    rw [hv, actκ_N0]
    exact act_lawHolds w hm hint hc0 hl

/-- **`act` is sound at init** (`Pre.actExec w`): the certificate the engine's act rule, `actκ w` and `actLaw w`
    produce holds for the executed activation's output. -/
theorem act_kindSound {fn : String} (w : ActMoments fn) : KindSound "act" (actExec (Ω := Ω) w) := by
  intro A r hr asm S n μ ins od hk ⟨d, x, hd, hx, hng, hfn, hexec, hκ, hlaw, hod⟩ cs c hcs hc
  subst od
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hx hcs hc
  have hout : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) = fun N ω i => w.φ (x N ω i) := by
    rw [hexec, hx]
    rfl
  rw [hout, hκ, hlaw]
  exact act_local hr w n hk hng hfn h0 he (stated_sub (List.Subset.refl _))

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
  lo := some fun _ => 1 / 2
  lower m hm _ _ := by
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
  lo := some fun T => 1 / (1 + 3 * T)
  lower m hm T hT := by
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
  lo := some fun _ => 1 / 4
  lower m hm _ _ := by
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
  lo := some fun _ => 1 / 4
  lower m hm _ _ := by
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
  lo := some fun _ => 1
  lower m hm _ _ := by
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
    actLaw w⟩, ⟨[fun N => ⌈N⌉₊], [fun _ ω i => ω i]⟩, fun N => ⌈N⌉₊, rfl, _, _, rfl, rfl, rfl, rfl, rfl,
    rfl, rfl, rfl⟩

end TensorEngine.AbsInt
