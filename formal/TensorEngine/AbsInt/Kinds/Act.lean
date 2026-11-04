/- Local soundness of `act` at init under `Pre/Act.lean`: the rule's exponent (the input's, via `forwardNode_ok`, the
   generated claims ACT_RELU_FORWARD / ACT_BOUNDED_FORWARD and the identity fall-through, with the bounded-input
   requirement `x ≤ 0` for tanh / silu / gelu / relu6), and the executed activation's Gaussian second moment
   integrated over the input's mixing law, with witnesses from the proved claims (act_relu_forward,
   act_bounded_forward, act_tanh_lower, act_silu_lower, act_gelu_lower; tanh's lower one on mixing laws of bounded
   moment ratio, `tanh_mix_lower`); a fresh Gaussian row on an independent
   input yields such a mixture (`hasLaw_gaussMix_of_indep`). -/
import TensorEngine.AbsInt.Pre.Act
import TensorEngine.Proofs.ActLower
import TensorEngine.Proofs.ElementwiseClaims
import Mathlib.Probability.ProductMeasure
import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory ProbabilityTheory Pre

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ}

/-- A moment witness's `fn` is covered by `actOp` and not sigmoid (`E φ(0)² ≤ hi · 0` forces `φ 0 = 0`). -/
theorem Pre.ActMoments.fns {fn : String} (w : ActMoments fn) :
    fn = "relu" ∨ fn = "tanh" ∨ fn = "silu" ∨ fn = "gelu" ∨ fn = "relu6" ∨ fn = "identity" := by
  have h0 := (w.upper 0).2
  rw [gaussianReal_zero_var, integral_dirac, NNReal.coe_zero, mul_zero] at h0
  have h := w.exec
  unfold actOp at h
  split at h <;> simp_all
  rw [← h, Ops.sigmoid_real, Real.sigmoid_zero] at h0
  norm_num at h0

/-- The act rule's output exponent is its input's, and the rule requires `x ≤ 0` for the bounded activations. -/
theorem act_rule_val (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {inputs : List ℕ} {p : Option ParamScales} {ctx : Ctx}
    {x e : Exp} (hk : op.kind = "act") (hng : pretrainedShape p = false)
    (hf : op.fn = "relu" ∨ op.fn = "tanh" ∨ op.fn = "silu" ∨ op.fn = "gelu" ∨ op.fn = "relu6" ∨ op.fn = "identity")
    (h : (forwardNode op inputs p ctx).rule [x] = some e) :
    val A r e = val A r x ∧ (op.fn ∈ actBoundedFns → val A r x ≤ 0) := by
  obtain ⟨ts, eff, hrun, hreq, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  rcases hf with hf | hf | hf | hf | hf | hf <;>
  · simp [forwardPrim, hk, hf, nth, need, requireLe, Claim.exponent, Claim.termValue, Claims.ACT_RELU_FORWARD,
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
    integrated over `ρ`), and `m V E z² ≤ E φ²` when `ρ` meets the witness's `mix`. -/
theorem gaussMix_moments {fn : String} (w : ActMoments fn) {ρ : Measure NNReal}
    (h2 : Integrable (fun z : ℝ => z ^ 2) (gaussMix ρ)) :
    Integrable (fun z => w.φ z ^ 2) (gaussMix ρ) ∧ ∫ z, w.φ z ^ 2 ∂gaussMix ρ ≤ w.hi * ∫ z, z ^ 2 ∂gaussMix ρ ∧
      ∀ m, w.lo = some m → ∀ V, 0 < V → ∀ M, 0 ≤ M → (fn ∈ actBoundedFns → M ≤ V) → w.mix M ρ →
        m V * ∫ z, z ^ 2 ∂gaussMix ρ ≤ ∫ z, w.φ z ^ 2 ∂gaussMix ρ := by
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
  refine ⟨hiφ, ?_, fun m hm V hV M hM hMV hmix => ?_⟩
  · refine (ENNReal.toReal_mono (ENNReal.mul_lt_top ENNReal.ofReal_lt_top hL2).ne hup).trans_eq ?_
    rw [ENNReal.toReal_mul, ENNReal.toReal_ofReal (upperConst_nonneg w)]
  obtain ⟨hmV, hlo⟩ := w.lower m hm V hV
  have hle : ENNReal.ofReal (m V) * ∫⁻ z, ENNReal.ofReal (z ^ 2) ∂gaussMix ρ ≤
      ∫⁻ z, ENNReal.ofReal (w.φ z ^ 2) ∂gaussMix ρ := by
    rw [hφ, hz]
    exact hlo M hM hMV ρ hmix (hz ▸ hL2.ne)
  refine le_of_eq_of_le ?_ (ENNReal.toReal_mono hLφ.ne hle)
  rw [ENNReal.toReal_mul, ENNReal.toReal_ofReal hmV.le]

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

/-- On Gaussian-mixture entries with an integrable mean square, the executed activation's mean square is
    integrable, its expectation at most `w.hi` times the input's, and at least `m V` times it when every entry's
    mixing law meets `w.mix` at the input's expected mean square. -/
theorem act_ems {fn : String} (w : ActMoments fn) {μ : Measure Ω} {d : ℝ → ℕ} {x : ℝ → Ω → ℕ → ℝ}
    {ρ : ℝ → ℕ → Measure NNReal} {N : ℝ} (hlaw : ∀ i < d N, HasLaw (fun ω => x N ω i) (gaussMix (ρ N i)) μ)
    (hint : Integrable (fun ω => ms (d N) (x N ω)) μ) :
    Integrable (fun ω => ms (d N) fun i => w.φ (x N ω i)) μ ∧
      ems μ d (fun N ω i => w.φ (x N ω i)) N ≤ w.hi * ems μ d x N ∧
      ∀ m, w.lo = some m → ∀ V, 0 < V → (fn ∈ actBoundedFns → ems μ d x N ≤ V) →
        (∀ i < d N, w.mix (ems μ d x N) (ρ N i)) → m V * ems μ d x N ≤ ems μ d (fun N ω i => w.φ (x N ω i)) N := by
  have hM0 : 0 ≤ ems μ d x N :=
    integral_nonneg fun ω => div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg _)
  have M := fun i (hi : i < d N) => gaussMix_moments w (sq_integrable_of_ms hint hi (hlaw i hi))
  obtain ⟨hI, hφ⟩ := ms_comp_laws hlaw fun i hi => (M i hi).1
  have hx := (ms_comp_laws (g := id) hlaw fun i hi => sq_integrable_of_ms hint hi (hlaw i hi)).2
  simp only [id] at hx
  refine ⟨hI, ?_, fun m hm V hV hb hmix => ?_⟩
  all_goals simp only [ems, hφ]
  all_goals rw [show (fun ω => ms (d N) (x N ω)) = fun ω => ms (d N) fun i => x N ω i from rfl, hx]
  · rw [← mul_div_assoc, Finset.mul_sum]
    exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun i hi => (M i (Finset.mem_range.mp hi)).2.1)
      (Nat.cast_nonneg _)
  · rw [← mul_div_assoc, Finset.mul_sum]
    exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun i hi => (M i (Finset.mem_range.mp hi)).2.2 m hm V hV
      _ hM0 hb (hmix i (Finset.mem_range.mp hi))) (Nat.cast_nonneg _)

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

/-- A two-sided certificate's lower constant is at most its upper one. -/
theorem Holds.lo_le_hi {q : ℝ → ℝ} {c : Cert} (h : Holds A r q c) {l : ℝ} (hl : c.lo = some l) : l ≤ c.hi := by
  have hN : (1 : ℝ) ≤ max 1 c.N0 := le_max_left _ _
  obtain ⟨hu, hlo⟩ := h.2 _ hN (le_max_right _ _)
  have hp : 0 < max 1 c.N0 ^ (2 * val A r c.exp) := Real.rpow_pos_of_pos (by linarith) _
  exact le_of_mul_le_mul_right ((hlo l hl).trans hu) hp

/-- **`act` at init, on the node's own data.** For an act node running the witness's executed activation on one
    input whose entries at `N ≥ 1` are Gaussian mixtures (meeting `w.mix` at the input's expected mean square when
    `w` has a lower constant), within certificate `c` with an integrable mean square: if the engine's act
    rule maps `c.exp` to `e`, the output is within `Cert.of e (actκ w [c])`: upper constant `w.hi · c.hi`, lower
    constant `m(c.hi) · c.lo` when the input is two-sided and the witness has a lower moment `m`, threshold
    `c.N0`. -/
theorem act_local (hr : ∀ a, 0 ≤ r a) {fn : String} (w : ActMoments fn) {op : OpInfo} {inputs : List ℕ}
    {p : Option ParamScales} {ctx : Ctx} (hk : op.kind = "act") (hng : pretrainedShape p = false) (hf : op.fn = fn)
    {μ : Measure Ω} {d : ℝ → ℕ} {x : ℝ → Ω → ℕ → ℝ} {ρ : ℝ → ℕ → Measure NNReal}
    (hlaw : ∀ N : ℝ, 1 ≤ N → ∀ i < d N, HasLaw (fun ω => x N ω i) (gaussMix (ρ N i)) μ ∧
      (w.lo.isSome → w.mix (ems μ d x N) (ρ N i)))
    (hint : ∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms (d N) (x N ω)) μ) {c : Cert}
    (hc : Holds A r (ems μ d x) c) {e : Exp} (he : (forwardNode op inputs p ctx).rule [c.exp] = some e)
    (st : List String) :
    (∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms (d N) fun i => w.φ (x N ω i)) μ) ∧
      Holds A r (ems μ d fun N ω i => w.φ (x N ω i)) (Cert.of e (actκ w [c]) st) := by
  obtain ⟨hv, hb⟩ := act_rule_val (A := A) hr hk hng (hf ▸ w.fns) he
  obtain ⟨hl0, hh0⟩ := hc
  have hhi := upperConst_nonneg w
  have E := fun N (hN : 1 ≤ N) => act_ems w (fun i hi => (hlaw N hN i hi).1) (hint N hN)
  refine ⟨fun N hN => (E N hN).1, fun l hl => ?_, fun N hN hN0 => ?_⟩
  · simp only [Cert.of, actκ, Option.bind_eq_some_iff, Option.map_eq_some_iff] at hl
    obtain ⟨m, hm, l0, hl0', rfl⟩ := hl
    exact mul_pos ((w.lower m hm _ ((hl0 l0 hl0').trans_le (Holds.lo_le_hi ⟨hl0, hh0⟩ hl0'))).1) (hl0 l0 hl0')
  simp only [Cert.of, actκ, hv] at hN0 ⊢
  obtain ⟨hu, hlo⟩ := hh0 N hN hN0
  obtain ⟨-, hqu, hql⟩ := E N hN
  have hp : 0 ≤ N ^ (2 * val A r c.exp) := Real.rpow_nonneg (by linarith) _
  refine ⟨hqu.trans ?_, fun l hl => ?_⟩
  · rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left hu hhi
  simp only [Option.bind_eq_some_iff, Option.map_eq_some_iff] at hl
  obtain ⟨m, hm, l0, hl0', rfl⟩ := hl
  have hpos := hl0 l0 hl0'
  have hV : 0 < c.hi := hpos.trans_le (Holds.lo_le_hi ⟨hl0, hh0⟩ hl0')
  have hmV := (w.lower m hm _ hV).1
  have hxV : fn ∈ actBoundedFns → ems μ d x N ≤ c.hi := fun hf' => hu.trans
    (mul_le_of_le_one_right hV.le (Real.rpow_le_one_of_one_le_of_nonpos hN (by linarith [hb (by rw [hf]; exact hf')])))
  refine le_trans ?_ (hql m hm c.hi hV hxV fun i hi => (hlaw N hN i hi).2 (by simp [hm]))
  rw [mul_assoc]
  exact mul_le_mul_of_nonneg_left (hlo l0 hl0') hmV.le

/-- **`act` is sound at init on Gaussian-mixture input** (`Pre.gaussianMixtureAct w`): the certificate the engine's
    act rule and `actκ w` produce holds for the executed activation's output. -/
theorem act_kindSound {fn : String} (w : ActMoments fn) : KindSound "act" (gaussianMixtureAct (Ω := Ω) w) := by
  intro A r hr asm n μ ins od hk ⟨d, x, hd, hx, hng, hfn, hexec, hκ, hod, ρ, hlaw⟩ cs c hcs hc
  subst od
  rw [hd, hx] at hcs
  obtain ⟨c0, h0, rfl⟩ : ∃ c0, Conc A r asm μ d x c0 ∧ cs = [c0] := by
    cases hcs with
    | cons h0 h1 => cases h1; exact ⟨_, h0, rfl⟩
  simp only [Node.certify, Node.rule, List.map_cons, List.map_nil, Option.map_eq_some_iff] at hc
  obtain ⟨e, he, rfl⟩ := hc
  have hout : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) = fun N ω i => w.φ (x N ω i) := by
    rw [hexec, hx]
    rfl
  rw [hout, hκ]
  intro hasm
  obtain ⟨hint, h0⟩ := h0 fun s hs => hasm s (by simp [Cert.of, List.mem_eraseDups, hs])
  exact act_local hr w hk hng hfn hlaw hint h0 he _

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

/-- A lower moment `m₀ v ≤ E φ(Z)²` at every variance integrates over any mixing law. -/
theorem lower_of_pointwise {φ : ℝ → ℝ} {m₀ : ℝ} (hm : 0 ≤ m₀)
    (h : ∀ v : NNReal, m₀ * v ≤ ∫ z, φ z ^ 2 ∂gaussianReal 0 v) (ρ : Measure NNReal) :
    ENNReal.ofReal m₀ * ∫⁻ v, ENNReal.ofReal v ∂ρ ≤ ∫⁻ v, ENNReal.ofReal (∫ z, φ z ^ 2 ∂gaussianReal 0 v) ∂ρ := by
  rw [← lintegral_const_mul _ measurable_coe_nnreal_real.ennreal_ofReal]
  refine lintegral_mono fun v => ?_
  rw [← ENNReal.ofReal_mul hm]
  exact ENNReal.ofReal_le_ofReal (h v)

/-- ReLU, exact: `E relu(Z)² = v/2` (claims.ACT_RELU_FORWARD), at every input scale and mixing law. -/
noncomputable def reluMoments : ActMoments "relu" where
  φ := Ops.relu
  exec := by simp
  meas := measurable_relu
  hi := 1 / 2
  upper v := ⟨(gauss_sq_le measurable_relu (b := 1) (fun z => by
    nlinarith [relu_sq_add z, sq_nonneg (Ops.relu (-z))]) v).1, by rw [gaussian_relu_sq, mul_comm]⟩
  lo := some fun _ => 1 / 2
  mix _ _ := True
  mix_dirac := trivial
  lower m hm _ _ := by
    cases hm
    exact ⟨by norm_num, fun _ _ _ ρ _ _ => lower_of_pointwise (by norm_num)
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

/-- tanh on a mixing law with `E_ρ v² ≤ K M E_ρ v` (`M ≤ V`): `E ≥ E_ρ v / (1 + 3KV)`, integrating
    `E tanh(Z_v)² ≥ v/(1+3v)` (claims.ACT_TANH_LOWER) through its tangent minorant at `t = K M`. -/
theorem tanh_mix_lower {K M V : ℝ} (hK : 0 ≤ K) (hM : 0 ≤ M) (hMV : M ≤ V) {ρ : Measure NNReal}
    (hmix : ∫⁻ v, ENNReal.ofReal ((v : ℝ) ^ 2) ∂ρ ≤ ENNReal.ofReal (K * M) * ∫⁻ v, ENNReal.ofReal v ∂ρ)
    (hfin : ∫⁻ v, ENNReal.ofReal v ∂ρ ≠ ⊤) :
    ENNReal.ofReal (1 / (1 + 3 * K * V)) * ∫⁻ v, ENNReal.ofReal v ∂ρ ≤
      ∫⁻ v, ENNReal.ofReal (∫ z, Ops.tanhAct z ^ 2 ∂gaussianReal 0 v) ∂ρ := by
  set t := K * M
  have ht : 0 ≤ t := mul_nonneg hK hM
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
  have hcan := ENNReal.le_of_add_le_add_right (ENNReal.mul_ne_top ENNReal.ofReal_ne_top hfin)
    (hint.trans (add_le_add le_rfl h2))
  refine le_trans (mul_le_mul_left (ENNReal.ofReal_le_ofReal ?_) _) hcan
  have : t ≤ K * V := mul_le_mul_of_nonneg_left hMV hK
  exact one_div_le_one_div_of_le (by positivity) (by linarith)

/-- tanh: `E tanh(Z)² ≤ v` (|tanh z| ≤ |z|, claims.ACT_BOUNDED_FORWARD) on any input, and `≥ E_ρ v / (1 + 3KV)`
    on mixing laws with `E_ρ v² ≤ K M E_ρ v`, i.e. `K (E_ρ v)²` on entries of mean square `M` (`tanh_mix_lower`). -/
noncomputable def tanhMoments (K : ℝ) (hK : 1 ≤ K) : ActMoments "tanh" where
  φ := Ops.tanhAct
  exec := by simp
  meas := ActLower.continuous_tanh.measurable
  hi := 1
  upper := gauss_sq_le ActLower.continuous_tanh.measurable
    fun z => sq_le_one_mul (act_bounded_forward_identity_holds.1 z).1
  lo := some fun V => 1 / (1 + 3 * K * V)
  mix M ρ := ∫⁻ v, ENNReal.ofReal ((v : ℝ) ^ 2) ∂ρ ≤ ENNReal.ofReal (K * M) * ∫⁻ v, ENNReal.ofReal v ∂ρ
  mix_dirac := by
    simp only [lintegral_dirac, NNReal.coe_one, one_pow, mul_one, ENNReal.ofReal_one]
    exact ENNReal.one_le_ofReal.mpr hK
  lower m hm V hV := by
    cases hm
    have hK0 : 0 ≤ K := by linarith
    exact ⟨by positivity, fun M hM hMV ρ hmix hfin =>
      tanh_mix_lower hK0 hM (hMV (by simp [actBoundedFns, Gen.act])) hmix hfin⟩

/-- SiLU: `v/4 ≤ E silu(Z)² ≤ v/2` at every input scale and mixing law (claims.ACT_SILU_LOWER). -/
noncomputable def siluMoments : ActMoments "silu" where
  φ := Ops.silu
  exec := by simp
  meas := measurable_silu
  hi := 1 / 2
  upper v := ⟨(gauss_sq_le measurable_silu
    (fun z => sq_le_one_mul (act_bounded_forward_identity_holds.2.1 z).1) v).1,
    (act_silu_lower_identity_holds.{0}.1 v).2⟩
  lo := some fun _ => 1 / 4
  mix _ _ := True
  mix_dirac := trivial
  lower m hm _ _ := by
    cases hm
    exact ⟨by norm_num, fun _ _ _ ρ _ _ => lower_of_pointwise (by norm_num)
      (fun v => (act_silu_lower_identity_holds.{0}.1 v).1) ρ⟩

/-- Exact GELU: `v/4 ≤ E gelu(Z)² ≤ v/2` at every input scale and mixing law (claims.ACT_GELU_LOWER). -/
noncomputable def geluMoments : ActMoments "gelu" where
  φ := Ops.gelu
  exec := by simp
  meas := Gelu.measurable_gelu
  hi := 1 / 2
  upper v := ⟨(gauss_sq_le Gelu.measurable_gelu
    (fun z => sq_le_one_mul (act_bounded_forward_identity_holds.2.2.1 z).1) v).1,
    (act_gelu_lower_identity_holds.{0}.1 v).2⟩
  lo := some fun _ => 1 / 4
  mix _ _ := True
  mix_dirac := trivial
  lower m hm _ _ := by
    cases hm
    exact ⟨by norm_num, fun _ _ _ ρ _ _ => lower_of_pointwise (by norm_num)
      (fun v => (act_gelu_lower_identity_holds.{0}.1 v).1) ρ⟩

/-- ReLU6: upper only (`|relu6 z| ≤ |z|`); no Gaussian lower moment is proved. -/
noncomputable def relu6Moments : ActMoments "relu6" where
  φ := Ops.relu6
  exec := by simp
  meas := measurable_relu6
  hi := 1
  upper := gauss_sq_le measurable_relu6 fun z => sq_le_one_mul (by
    simp only [Ops.relu6_real]
    rw [abs_of_nonneg (le_min (le_max_right _ _) (by norm_num))]
    exact (min_le_left _ _).trans (max_le (le_abs_self z) (abs_nonneg z)))
  lo := none
  mix _ _ := True
  mix_dirac := trivial
  lower _ hm := by cases hm

/-- The identity activation, exact: `E Z² = v`. -/
noncomputable def identityMoments : ActMoments "identity" where
  φ := id
  exec := by simp
  meas := measurable_id
  hi := 1
  upper := gauss_sq_le measurable_id fun z => by simp
  lo := some fun _ => 1
  mix _ _ := True
  mix_dirac := trivial
  lower m hm _ _ := by
    cases hm
    exact ⟨one_pos, fun _ _ _ ρ _ _ => lower_of_pointwise zero_le_one
      (fun v => by simp [integral_sq_gaussianReal_zero]) ρ⟩

/-- `Pre.gaussianMixtureAct w` is satisfiable for every witness: an act node on a standard Gaussian vector of width
    `⌈N⌉` (`ω : ℕ → ℝ` with i.i.d. `N(0, 1)` coordinates, entry `i` = `ω i`; mixing law the Dirac at 1, mean square
    1, so `w.mix_dirac`). -/
theorem gaussianMixtureAct_witness {fn : String} (w : ActMoments fn) (A : Finset String) (r : String → ℝ)
    (asm : String → Prop) : ∃ (n : Node (ℕ → ℝ)) (ins : Inputs (ℕ → ℝ)) (od : ℝ → ℕ), n.op.op.kind = "act" ∧
      gaussianMixtureAct w A r asm n (Measure.infinitePi fun _ => gaussianReal 0 1) ins od := by
  have hlaw : ∀ i, HasLaw (fun ω : ℕ → ℝ => ω i) (gaussMix (Measure.dirac 1))
      (Measure.infinitePi fun _ => gaussianReal 0 1) := fun i => by
    rw [gaussMix_dirac]
    exact ⟨(measurable_pi_apply i).aemeasurable, Measure.infinitePi_map_eval _ i⟩
  refine ⟨⟨⟨{ kind := "act", fn := fn }, [0], none, {}⟩, fun _ _ xs i => w.φ ((xs.headD fun _ => 0) i), actκ w⟩,
    ⟨[fun N => ⌈N⌉₊], [fun _ ω i => ω i]⟩, fun N => ⌈N⌉₊, rfl, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
    fun _ _ => Measure.dirac 1, fun N hN i _ => ⟨hlaw i, fun _ => ?_⟩⟩
  have hd : (⌈N⌉₊ : ℝ) ≠ 0 := by have : 0 < ⌈N⌉₊ := Nat.ceil_pos.mpr (by linarith); positivity
  have hems := (ms_comp_laws (g := id) (d := ⌈N⌉₊) (fun i _ => hlaw i) fun i _ => by
    rw [gaussMix_dirac]
    exact (memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable_sq).2
  simp only [gaussMix_dirac, id, integral_sq_gaussianReal_zero, NNReal.coe_one, Finset.sum_const,
    Finset.card_range, nsmul_eq_mul, mul_one, div_self hd] at hems
  have h1 : ems (Measure.infinitePi fun _ => gaussianReal 0 1) (fun N => ⌈N⌉₊) (fun _ ω i => ω i) N = 1 := hems
  rw [h1]
  exact w.mix_dirac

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
