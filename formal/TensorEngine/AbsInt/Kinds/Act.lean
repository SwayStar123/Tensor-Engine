/- Local soundness of `act` at init under `Pre/Act.lean`: the rule's exponent (the input's, via `forwardNode_ok`, the
   generated claims ACT_RELU_FORWARD / ACT_BOUNDED_FORWARD and the identity fall-through, with the bounded-input
   requirement `x ≤ 0` for tanh / silu / gelu / relu6), and the executed activation's Gaussian second moment, with
   witnesses from the proved claims (act_relu_forward, act_bounded_forward, act_tanh_lower, act_silu_lower,
   act_gelu_lower). -/
import TensorEngine.AbsInt.Pre.Act
import TensorEngine.Proofs.ActLower
import TensorEngine.Proofs.Elementwise
import Mathlib.Probability.ProductMeasure

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory ProbabilityTheory Pre

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ}

theorem actExec_fns {fn : String} {φ : ℝ → ℝ} (h : actExec fn = some φ) :
    fn = "relu" ∨ fn = "tanh" ∨ fn = "silu" ∨ fn = "gelu" ∨ fn = "relu6" ∨ fn = "identity" := by
  unfold actExec at h
  split at h <;> simp_all

/-- The act rule's output exponent is its input's, and the rule requires `x ≤ 0` for the bounded activations. -/
theorem act_rule_val (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {inputs : List ℕ} {p : Option ParamScales} {ctx : Ctx}
    {x e : Exp} {φ : ℝ → ℝ} (hk : op.kind = "act") (hng : pretrainedShape p = false) (hf : actExec op.fn = some φ)
    (h : (forwardNode op inputs p ctx).rule [x] = some e) :
    val A r e = val A r x ∧ (op.fn ∈ actBoundedFns → val A r x ≤ 0) := by
  obtain ⟨ts, eff, hrun, hreq, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  rcases actExec_fns hf with hf | hf | hf | hf | hf | hf <;>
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

/-! ### The executed activation's second moment on Gaussian entries -/

/-- On entries of law `γ`, an entrywise map's mean square is integrable, with expectation `E_γ g²` (0 if empty). -/
theorem ms_comp_law {μ : Measure Ω} {d : ℕ} {x : Ω → ℕ → ℝ} {γ : Measure ℝ} {g : ℝ → ℝ}
    (hlaw : ∀ i < d, HasLaw (fun ω => x ω i) γ μ) (hg : Integrable (fun z => g z ^ 2) γ) :
    Integrable (fun ω => ms d fun i => g (x ω i)) μ ∧
      ∫ ω, ms d (fun i => g (x ω i)) ∂μ = if d = 0 then 0 else ∫ z, g z ^ 2 ∂γ := by
  have hint : ∀ i ∈ Finset.range d, Integrable (fun ω => g (x ω i) ^ 2) μ := fun i hi =>
    (hlaw i (Finset.mem_range.mp hi)).integrable_comp hg
  have heq : ∀ i ∈ Finset.range d, ∫ ω, g (x ω i) ^ 2 ∂μ = ∫ z, g z ^ 2 ∂γ := fun i hi =>
    (hlaw i (Finset.mem_range.mp hi)).integral_comp hg.aestronglyMeasurable
  refine ⟨(integrable_finsetSum _ hint).div_const _, ?_⟩
  simp only [ms]
  rw [integral_div, integral_finsetSum _ hint, Finset.sum_congr rfl heq]
  simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  split_ifs with hd
  · simp [hd]
  · field_simp

/-- On entries of law `N(0, v N)`, the executed activation's mean square is integrable, its expectation at most
    `w.hi` times the input's, and at least `m V` times it when the input's is within the witness's range. -/
theorem act_ems {fn : String} (w : ActMoments fn) {μ : Measure Ω} {d : ℝ → ℕ} {x : ℝ → Ω → ℕ → ℝ}
    {v : ℝ → NNReal} (hlaw : ∀ N, ∀ i < d N, HasLaw (fun ω => x N ω i) (gaussianReal 0 (v N)) μ) (N : ℝ) :
    Integrable (fun ω => ms (d N) fun i => w.φ (x N ω i)) μ ∧
      ems μ d (fun N ω i => w.φ (x N ω i)) N ≤ w.hi * ems μ d x N ∧
      ∀ m, w.lo = some m → ∀ V, 0 < V → (fn ∈ actBoundedFns → ems μ d x N ≤ V) →
        m V * ems μ d x N ≤ ems μ d (fun N ω i => w.φ (x N ω i)) N := by
  obtain ⟨hφi, hφu⟩ := w.upper (v N)
  have hsq : Integrable (fun z : ℝ => id z ^ 2) (gaussianReal 0 (v N)) :=
    (memLp_id_gaussianReal (μ := 0) (v := v N) 2).integrable_sq
  obtain ⟨hI, hφ⟩ := ms_comp_law (hlaw N) hφi
  have hx := (ms_comp_law (hlaw N) hsq).2
  simp only [id, integral_sq_gaussianReal_zero] at hx
  simp only [ems, hφ]
  rw [show (fun ω => ms (d N) (x N ω)) = fun ω => ms (d N) fun i => x N ω i from rfl, hx]
  refine ⟨hI, ?_, fun m hm V hV hb => ?_⟩
  · split_ifs
    · simp
    · exact hφu
  · split_ifs with hd
    · simp
    · exact (w.lower m hm V hV).2 (v N) fun hf => by simpa [hd] using hb hf

theorem upperConst_nonneg {fn : String} (w : ActMoments fn) : 0 ≤ w.hi := by
  have := (w.upper 1).2
  simp only [NNReal.coe_one, mul_one] at this
  exact (integral_nonneg fun _ => sq_nonneg _).trans this

/-- A two-sided certificate's lower constant is at most its upper one. -/
theorem Holds.lo_le_hi {q : ℝ → ℝ} {c : Cert} (h : Holds A r q c) {l : ℝ} (hl : c.lo = some l) : l ≤ c.hi := by
  have hN : (1 : ℝ) ≤ max 1 c.N0 := le_max_left _ _
  obtain ⟨hu, hlo⟩ := h.2 _ hN (le_max_right _ _)
  have hp : 0 < max 1 c.N0 ^ (2 * val A r c.exp) := Real.rpow_pos_of_pos (by linarith) _
  exact le_of_mul_le_mul_right ((hlo l hl).trans hu) hp

/-- **`act` at init, on the node's own data.** For an act node running the witness's executed activation on one
    input whose entries are `N(0, v N)`, within certificate `c`: if the engine's act rule maps `c.exp` to `e`, the
    output is within `Cert.of e (actκ w [c])`: upper constant `w.hi · c.hi`, lower constant `m(c.hi) · c.lo` when
    the input is two-sided and the witness has a lower moment `m`, threshold `c.N0`. -/
theorem act_local (hr : ∀ a, 0 ≤ r a) {fn : String} (w : ActMoments fn) {op : OpInfo} {inputs : List ℕ}
    {p : Option ParamScales} {ctx : Ctx} (hk : op.kind = "act") (hng : pretrainedShape p = false) (hf : op.fn = fn)
    {μ : Measure Ω} {d : ℝ → ℕ} {x : ℝ → Ω → ℕ → ℝ} {v : ℝ → NNReal}
    (hlaw : ∀ N, ∀ i < d N, HasLaw (fun ω => x N ω i) (gaussianReal 0 (v N)) μ) {c : Cert}
    (hc : Holds A r (ems μ d x) c) {e : Exp} (he : (forwardNode op inputs p ctx).rule [c.exp] = some e)
    (st : List String) :
    (∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms (d N) fun i => w.φ (x N ω i)) μ) ∧
      Holds A r (ems μ d fun N ω i => w.φ (x N ω i)) (Cert.of e (actκ w [c]) st) := by
  obtain ⟨hv, hb⟩ := act_rule_val (A := A) hr hk hng (by rw [hf]; exact w.exec) he
  obtain ⟨hl0, hh0⟩ := hc
  have hhi := upperConst_nonneg w
  refine ⟨fun N _ => (act_ems w hlaw N).1, fun l hl => ?_, fun N hN hN0 => ?_⟩
  · simp only [Cert.of, actκ, Option.bind_eq_some_iff, Option.map_eq_some_iff] at hl
    obtain ⟨m, hm, l0, hl0', rfl⟩ := hl
    exact mul_pos ((w.lower m hm _ ((hl0 l0 hl0').trans_le (Holds.lo_le_hi ⟨hl0, hh0⟩ hl0'))).1) (hl0 l0 hl0')
  simp only [Cert.of, actκ, hv] at hN0 ⊢
  obtain ⟨hu, hlo⟩ := hh0 N hN hN0
  obtain ⟨-, hqu, hql⟩ := act_ems w hlaw N
  have hq0 : 0 ≤ ems μ d x N := integral_nonneg fun _ => div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _)
    (Nat.cast_nonneg _)
  have hp : 0 ≤ N ^ (2 * val A r c.exp) := Real.rpow_nonneg (by linarith) _
  refine ⟨hqu.trans ?_, fun l hl => ?_⟩
  · rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left hu hhi
  simp only [Option.bind_eq_some_iff, Option.map_eq_some_iff] at hl
  obtain ⟨m, hm, l0, hl0', rfl⟩ := hl
  have hpos := hl0 l0 hl0'
  have hV : 0 < c.hi := hpos.trans_le (Holds.lo_le_hi ⟨hl0, hh0⟩ hl0')
  have hmV := (w.lower m hm _ hV).1
  refine le_trans ?_ (hql m hm c.hi hV fun hf' => hu.trans ?_)
  · rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left (hlo l0 hl0') hmV.le
  · exact mul_le_of_le_one_right hV.le (Real.rpow_le_one_of_one_le_of_nonpos hN (by linarith [hb (by rw [hf]; exact hf')]))

/-- **`act` is sound at init on Gaussian input** (`Pre.gaussianInputAct w`): the certificate the engine's act rule
    and `actκ w` produce holds for the executed activation's output. -/
theorem act_kindSound {fn : String} (w : ActMoments fn) : KindSound "act" (gaussianInputAct (Ω := Ω) w) := by
  intro A r hr asm n μ ins od hk ⟨d, x, hd, hx, hng, hfn, hexec, hκ, hod, v, hlaw⟩ cs c hcs hc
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
  obtain ⟨-, h0⟩ := h0 fun s hs => hasm s (by simp [Cert.of, List.mem_eraseDups, hs])
  exact act_local hr w hk hng hfn hlaw h0 he _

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

/-- ReLU, exact: `E relu(Z)² = v/2` (claims.ACT_RELU_FORWARD), at every input scale. -/
noncomputable def reluMoments : ActMoments "relu" where
  φ := Ops.relu
  exec := by simp [actExec]
  hi := 1 / 2
  upper v := ⟨(gauss_sq_le measurable_relu (b := 1) (fun z => by
    nlinarith [relu_sq_add z, sq_nonneg (Ops.relu (-z))]) v).1, by rw [gaussian_relu_sq, mul_comm]⟩
  lo := some fun _ => 1 / 2
  lower m hm _ _ := by
    cases hm
    exact ⟨by norm_num, fun v _ => by rw [gaussian_relu_sq, mul_comm]⟩

/-- tanh: `E tanh(Z)² ≤ v` (|tanh z| ≤ |z|, claims.ACT_BOUNDED_FORWARD) and `≥ v / (1 + 3V)` for `v ≤ V`
    (claims.ACT_TANH_LOWER), the rule requiring a bounded input. -/
noncomputable def tanhMoments : ActMoments "tanh" where
  φ := Ops.tanhAct
  exec := by simp [actExec]
  hi := 1
  upper := gauss_sq_le ActLower.continuous_tanh.measurable
    fun z => sq_le_one_mul (act_bounded_forward_identity_holds.1 z).1
  lo := some fun V => 1 / (1 + 3 * V)
  lower m hm V hV := by
    cases hm
    refine ⟨by positivity, fun v hv => ?_⟩
    have hvV := hv (by simp [actBoundedFns, Gen.act])
    refine le_trans ?_ (act_tanh_lower_identity_holds.{0}.2 v).1
    rw [one_div_mul_eq_div]
    exact div_le_div_of_nonneg_left v.2 (by positivity) (by linarith)

/-- SiLU: `v/4 ≤ E silu(Z)² ≤ v/2` at every input scale (claims.ACT_SILU_LOWER). -/
noncomputable def siluMoments : ActMoments "silu" where
  φ := Ops.silu
  exec := by simp [actExec]
  hi := 1 / 2
  upper v := ⟨(gauss_sq_le (by
      rw [funext Ops.silu_real]
      exact (continuous_id.mul _root_.continuous_sigmoid).measurable)
    (fun z => sq_le_one_mul (act_bounded_forward_identity_holds.2.1 z).1) v).1,
    (act_silu_lower_identity_holds.{0}.1 v).2⟩
  lo := some fun _ => 1 / 4
  lower m hm _ _ := by
    cases hm
    exact ⟨by norm_num, fun v _ => (act_silu_lower_identity_holds.{0}.1 v).1⟩

/-- Exact GELU: `v/4 ≤ E gelu(Z)² ≤ v/2` at every input scale (claims.ACT_GELU_LOWER). -/
noncomputable def geluMoments : ActMoments "gelu" where
  φ := Ops.gelu
  exec := by simp [actExec]
  hi := 1 / 2
  upper v := ⟨(gauss_sq_le Gelu.measurable_gelu
    (fun z => sq_le_one_mul (act_bounded_forward_identity_holds.2.2.1 z).1) v).1,
    (act_gelu_lower_identity_holds.{0}.1 v).2⟩
  lo := some fun _ => 1 / 4
  lower m hm _ _ := by
    cases hm
    exact ⟨by norm_num, fun v _ => (act_gelu_lower_identity_holds.{0}.1 v).1⟩

/-- ReLU6: upper only (`|relu6 z| ≤ |z|`); no Gaussian lower moment is proved. -/
noncomputable def relu6Moments : ActMoments "relu6" where
  φ := Ops.relu6
  exec := by simp [actExec]
  hi := 1
  upper := gauss_sq_le (by simp only [funext Ops.relu6_real]; fun_prop) fun z => sq_le_one_mul (by
    simp only [Ops.relu6_real]
    rw [abs_of_nonneg (le_min (le_max_right _ _) (by norm_num))]
    exact (min_le_left _ _).trans (max_le (le_abs_self z) (abs_nonneg z)))
  lo := none
  lower _ hm := by cases hm

/-- The identity activation, exact: `E Z² = v`. -/
noncomputable def identityMoments : ActMoments "identity" where
  φ := id
  exec := by simp [actExec]
  hi := 1
  upper := gauss_sq_le measurable_id fun z => by simp
  lo := some fun _ => 1
  lower m hm _ _ := by
    cases hm
    exact ⟨one_pos, fun v _ => by simp [integral_sq_gaussianReal_zero]⟩

/-- `Pre.gaussianInputAct w` is satisfiable for every witness: an act node on a standard Gaussian vector of width
    `⌈N⌉` (`ω : ℕ → ℝ` with i.i.d. `N(0, 1)` coordinates, entry `i` = `ω i`). -/
theorem gaussianInputAct_witness {fn : String} (w : ActMoments fn) (A : Finset String) (r : String → ℝ) :
    ∃ (n : Node (ℕ → ℝ)) (ins : Inputs (ℕ → ℝ)) (od : ℝ → ℕ), n.op.op.kind = "act" ∧
      gaussianInputAct w A r n (Measure.infinitePi fun _ => gaussianReal 0 1) ins od :=
  ⟨⟨⟨{ kind := "act", fn := fn }, [0], none, {}⟩, fun _ _ xs i => w.φ ((xs.headD fun _ => 0) i), actκ w, []⟩,
    ⟨[fun N => ⌈N⌉₊], [fun _ ω i => ω i]⟩, fun N => ⌈N⌉₊, rfl, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
    fun _ => 1, fun _ i _ => ⟨(measurable_pi_apply i).aemeasurable, Measure.infinitePi_map_eval _ i⟩⟩

end TensorEngine.AbsInt
