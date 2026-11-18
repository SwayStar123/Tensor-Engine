/- Soundness of the model's forward rules, continued: activations, norms, shape ops, residuals, attention. -/
import TensorEngine.Proofs.RuleCheck.Forward2Basic
import TensorEngine.Proofs.RuleCheck.ForwardBasic
import TensorEngine.Proofs.RuleCheck.GenRules
import TensorEngine.Rules.Forward

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-! ### activations -/

/-- `forward` of ReLU: claims.ACT_RELU_FORWARD (relu(z)² ≤ z²; = z²/2 in mean for a symmetric input). -/
theorem forward_act_relu_sound (op : OpInfo) (hk : op.kind = "act") (hf : op.fn = "relu") (x : Exp)
    (rest : List Exp) (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) p ctx).run s = .ok (ts, s'))
    (qy qx : ℝ → ℝ) (hx : Upper A r qx x) (h0 : Nonneg qx) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * qx N) :
    ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  simp [forwardPrim, hk, hf, nth, need, Claim.exponent, Claim.termValue, ACT_RELU_FORWARD] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  exact ⟨_, rfl, upper_of_val_eq (upper_of_single hx K hid h0) (by simp)⟩

/-- `forward` of tanh / SiLU / GELU / ReLU6 / hardswish: claims.ACT_BOUNDED_FORWARD (|act z| ≤ |z|, so
    ms(act x) ≤ ms(x)). The `require_le` on the input is not needed for this upper bound. -/
theorem forward_act_bounded_sound (op : OpInfo) (hk : op.kind = "act")
    (hf : op.fn = "tanh" ∨ op.fn = "silu" ∨ op.fn = "gelu" ∨ op.fn = "relu6" ∨ op.fn = "hardswish")
    (x : Exp) (rest : List Exp) (p : Option ParamScales)
    (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects) (h : (forwardPrim op (x :: rest) p ctx).run s = .ok (ts, s'))
    (qy qx : ℝ → ℝ) (hx : Upper A r qx x) (h0 : Nonneg qx) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * qx N) :
    ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  rcases hf with hf | hf | hf | hf | hf <;>
  · simp [forwardPrim, hk, hf, nth, need, requireLe, Claim.exponent, Claim.termValue,
      ACT_BOUNDED_FORWARD] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact ⟨_, rfl, upper_of_val_eq (upper_of_single hx K hid h0) (by simp)⟩

/-- `forward` of sigmoid / hardsigmoid / bounded_decay: claims.ACT_SIGMOID_FORWARD, ACT_HARDSIGMOID_FORWARD,
    BOUNDED_DECAY_FORWARD (an O(1) output whatever the input). Here `hid` is essentially the conclusion (a bounded
    output): the theorem only checks that the model's term is the unit exponent; the content is the claim's own
    (proved) bound. -/
theorem forward_act_const_sound (op : OpInfo) (hk : op.kind = "act")
    (hf : op.fn = "sigmoid" ∨ op.fn = "hardsigmoid" ∨ op.fn = "bounded_decay") (x : Exp)
    (rest : List Exp) (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) p ctx).run s = .ok (ts, s'))
    (qy : ℝ → ℝ) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K) : ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  rcases hf with hf | hf | hf <;>
  · simp [forwardPrim, hk, hf, nth, need, requireLe, Claim.exponent, Claim.termValue, ACT_SIGMOID_FORWARD,
      ACT_HARDSIGMOID_FORWARD, BOUNDED_DECAY_FORWARD] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact ⟨_, rfl, K, fun N hN => by simpa [val] using hid N hN⟩

/-! ### norms -/

/-- `forward` of an RMS norm with a gain: claims.RMS_NORM_OUTPUT, ms(out) = g² ms/(ms + eps) ≤ g² (`qg` bounds
    the gain's squared entries). -/
theorem forward_norm_rms_sound (op : OpInfo) (hk : op.kind = "norm") (hl : op.normKind ≠ "l2") (x σ : Exp)
    (rest : List Exp) (μ g : Option Exp) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) (some ⟨some σ, μ, g⟩) ctx).run s = .ok (ts, s'))
    (qy qg : ℝ → ℝ) (hg : Upper A r qg σ) (h0 : Nonneg qg) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * qg N) :
    ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  simp [forwardPrim, hk, hl, normOutput, l2Shift, need, nth, Claim.exponent, Claim.termValue, RMS_NORM_OUTPUT] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  exact ⟨_, rfl, upper_of_val_eq (upper_of_single hg K hid h0) (by simp)⟩

/-- `forward` of an RMS norm without a gain: unit RMS (claims.RMS_NORM_OUTPUT with g = 1). Here `hid` is essentially the conclusion (a bounded output): the theorem only checks that the model's term is the
    unit exponent; the content is the claim's own (proved) bound. -/
theorem forward_norm_rms_nogain_sound (op : OpInfo) (hk : op.kind = "norm") (hl : op.normKind ≠ "l2") (x : Exp)
    (rest : List Exp) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) none ctx).run s = .ok (ts, s'))
    (qy : ℝ → ℝ) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K) : ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  simp [forwardPrim, hk, hl, normOutput, l2Shift, need, nth, Claim.exponent, Claim.termValue, RMS_NORM_OUTPUT] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  exact ⟨_, rfl, K, fun N hN => by simpa [val] using hid N hN⟩

/-- `forward` of a unit-L2 norm with a gain: claims.L2_NORM_OUTPUT, Σ_i out_i² = g² S/(S + eps) ≤ g², so the
    mean square over the D = n normalised entries is ≤ g²/n (`hid`: qy · n ≤ K · qg). -/
theorem forward_norm_l2_sound (op : OpInfo) (hk : op.kind = "norm") (hl : op.normKind = "l2") (o : Exp)
    (ho : op.over = some o) (x σ : Exp) (rest : List Exp) (μ g : Option Exp) (ctx : Ctx) (s : Effects)
    (ts : List Exp) (s' : Effects) (h : (forwardPrim op (x :: rest) (some ⟨some σ, μ, g⟩) ctx).run s = .ok (ts, s'))
    (qy qg n : ℝ → ℝ) (hg : Upper A r qg σ) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r o) (h0 : Nonneg qg) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N * n N ≤ K * qg N) : ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  simp [forwardPrim, hk, hl, ho, normOutput, l2Shift, need, nth, Claim.exponent, Claim.termValue, RMS_NORM_OUTPUT,
    L2_NORM_OUTPUT] at h
  norm_num at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  refine ⟨_, rfl, ?_⟩
  obtain ⟨C, hC0, hC⟩ := upper_nonneg_const hg
  refine ⟨max K 0 * C, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have hnpos : 0 < n N := by rw [hn N hN]; exact Real.rpow_pos_of_pos hN0 _
  have hv : val A r (List.foldl Exp.max ((one.add σ).add ((one.add one).add (smul (-(1 / 2)) o))) [])
      = val A r σ - val A r o / 2 := by
    simp; push_cast; ring
  rw [hv]
  have key : qy N * n N ≤ max K 0 * C * N ^ (2 * val A r σ) := by
    calc qy N * n N ≤ K * qg N := hid N hN
      _ ≤ max K 0 * qg N := mul_le_mul_of_nonneg_right (le_max_left _ _) (h0 N hN)
      _ ≤ max K 0 * (C * N ^ (2 * val A r σ)) := mul_le_mul_of_nonneg_left (hC N hN) (le_max_right _ _)
      _ = _ := by ring
  have hsplit : N ^ (2 * val A r σ) = N ^ (2 * (val A r σ - val A r o / 2)) * n N := by
    rw [hn N hN, ← Real.rpow_add hN0]; ring_nf
  rw [hsplit, ← mul_assoc] at key
  exact le_of_mul_le_mul_right key hnpos

/-! ### shape ops: reshape, expand, rope, stream -/

/-- `forward` of a reshape / slice: claims.RESHAPE_FORWARD (a bijection keeps the mean square; a slice keeps it up to
    the constant n/m when the kept entries are alike: `hid` with K = that constant). -/
theorem forward_reshape_sound (op : OpInfo) (hk : op.kind = "reshape") (x : Exp) (rest : List Exp)
    (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) p ctx).run s = .ok (ts, s'))
    (qy qx : ℝ → ℝ) (hx : Upper A r qx x) (h0 : Nonneg qx) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * qx N) :
    ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  simp [forwardPrim, hk, nth, need, Claim.exponent, Claim.termValue, RESHAPE_FORWARD] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  exact ⟨_, rfl, upper_of_val_eq (upper_of_single hx K hid h0) (by simp)⟩

/-- `forward` of `expand` (K exact copies): claims.EXPAND_FORWARD, the mean square is the input's. -/
theorem forward_expand_sound (op : OpInfo) (hk : op.kind = "expand") (x : Exp) (rest : List Exp)
    (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) p ctx).run s = .ok (ts, s'))
    (qy qx : ℝ → ℝ) (hx : Upper A r qx x) (h0 : Nonneg qx) (hid : ∀ N : ℝ, 1 ≤ N → qy N = qx N) :
    ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  simp [forwardPrim, hk, nth, need, Claim.exponent, Claim.termValue, EXPAND_FORWARD] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  exact ⟨_, rfl, upper_of_val_eq (upper_of_single hx 1 (fun N hN => by rw [hid N hN, one_mul]) h0) (by simp)⟩

/-- `forward` of RoPE: claims.ROPE_ROTATION (a rotation: Σ_j rope(x)_j² = Σ_j x_j²). -/
theorem forward_rope_sound (op : OpInfo) (hk : op.kind = "rope") (x : Exp) (rest : List Exp)
    (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) p ctx).run s = .ok (ts, s'))
    (qy qx : ℝ → ℝ) (hx : Upper A r qx x) (h0 : Nonneg qx) (hid : ∀ N : ℝ, 1 ≤ N → qy N = qx N) :
    ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  simp [forwardPrim, hk, nth, need, Claim.exponent, Claim.termValue, ROPE_ROTATION] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  exact ⟨_, rfl, upper_of_val_eq (upper_of_single hx 1 (fun N hN => by rw [hid N hN, one_mul]) h0) (by simp)⟩

/-- `forward` of `stream` (the start of a residual stream: the same tensor). -/
theorem forward_stream_sound (op : OpInfo) (hk : op.kind = "stream") (x : Exp) (rest : List Exp)
    (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) p ctx).run s = .ok (ts, s'))
    (qy qx : ℝ → ℝ) (hx : Upper A r qx x) (hid : ∀ N : ℝ, 1 ≤ N → qy N = qx N) :
    ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  simp [forwardPrim, hk, nth, need] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  obtain ⟨C, hC⟩ := hx
  exact ⟨_, rfl, C, fun N hN => by rw [hid N hN]; exact hC N hN⟩

/-! ### residual -/

/-- `forward` of a (pre-norm) residual: claims.RESIDUAL_FORWARD, E[out²] = x0² + L k² s² for L blocks with
    uncorrelated branches (`hid`, with L = N^depth blocks, kk = k², qb the branch's second moment), together with the
    requirement the rule records (claims.RESIDUAL_DEPTH_BOUND: factor + depth/2 + branch - stream ≤ 0, i.e. the
    branches do not dominate the stream). The rule returns only the stream's scale: sound exactly when the
    requirement holds. The stream is not depth-tied (`hu`): a tied stream reads the branches as coherent, and its bound is
    `forward_residual_tied_sound_from`. -/
theorem forward_residual_sound_from (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "residual")
    (hn : op.normalized = false) (x y k d : Exp) (rest : List Exp) (p : Option ParamScales) (ctx : Ctx)
    (hu : op.outputName ∉ ctx.assumptions.depthTied) (hf : ctx.factor = some k) (hd : op.depth = some d) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: y :: rest) p ctx).run s = .ok (ts, s'))
    (hreq : ∀ b ∈ s'.requires, b.1.le b.2 = true)
    (qz qx qy kk L : ℝ → ℝ) (hx : Upper A r qx x) (hy : Upper A r qy y) (hkk : Upper A r kk k)
    (hL : ∀ N : ℝ, 1 ≤ N → L N = N ^ val A r d) (h0 : Nonneg qx ∧ Nonneg qy ∧ Nonneg kk)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N = qx N + L N * kk N * qy N) : ∃ m, maxList ts = some m ∧ Upper A r qz m := by
  simp [forwardPrim, hk, hn, hf, hd, hu, nth, need, ctxFactor, Claim.exponent, Claim.termValue, RESIDUAL_FORWARD,
    RESIDUAL_DEPTH_BOUND, requireLe] at h
  norm_num at h
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (ok_pure_inj h)
  have hreq := hreq _ (List.mem_append_right _ (List.mem_singleton_self _))
  rw [le_true_iff] at hreq
  -- the requirement: factor + depth/2 + branch ≤ stream on every axis, hence in val
  have hgap : val A r k + val A r d / 2 + val A r y ≤ val A r x := by
    have := val_mono A r hr hreq
    simp at this
    push_cast at this
    linarith
  refine ⟨_, rfl, ?_⟩
  obtain ⟨Cx, hCx0, hCx⟩ := upper_nonneg_const hx
  obtain ⟨Cy, hCy0, hCy⟩ := upper_nonneg_const hy
  obtain ⟨Ck, hCk0, hCk⟩ := upper_nonneg_const hkk
  refine ⟨Cx + Ck * Cy, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have hv : val A r (List.foldl Exp.max (one.add x) []) = val A r x := by simp
  rw [hv, hid N hN]
  have hb : L N * kk N * qy N ≤ Ck * Cy * N ^ (2 * val A r x) := by
    calc L N * kk N * qy N ≤ N ^ val A r d * (Ck * N ^ (2 * val A r k)) * (Cy * N ^ (2 * val A r y)) := by
          rw [hL N hN]
          apply mul_le_mul (mul_le_mul_of_nonneg_left (hCk N hN) (Real.rpow_nonneg hN0.le _)) (hCy N hN)
            (h0.2.1 N hN)
          exact mul_nonneg (Real.rpow_nonneg hN0.le _) (mul_nonneg hCk0 (Real.rpow_nonneg hN0.le _))
      _ = Ck * Cy * N ^ (2 * (val A r k + val A r d / 2 + val A r y)) := by
          rw [show 2 * (val A r k + val A r d / 2 + val A r y) = val A r d + 2 * val A r k + 2 * val A r y by ring,
            Real.rpow_add hN0, Real.rpow_add hN0]; ring
      _ ≤ Ck * Cy * N ^ (2 * val A r x) :=
          mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hN (by linarith)) (mul_nonneg hCk0 hCy0)
  nlinarith [hCx N hN, hb]

/-- Soundness with initially empty effects. -/
theorem forward_residual_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "residual")
    (hn : op.normalized = false) (x y k d : Exp) (rest : List Exp) (p : Option ParamScales) (ctx : Ctx)
    (hu : op.outputName ∉ ctx.assumptions.depthTied) (hf : ctx.factor = some k) (hd : op.depth = some d) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: y :: rest) p ctx).run {} = .ok (ts, s'))
    (hreq : ∀ b ∈ s'.requires, b.1.le b.2 = true)
    (qz qx qy kk L : ℝ → ℝ) (hx : Upper A r qx x) (hy : Upper A r qy y) (hkk : Upper A r kk k)
    (hL : ∀ N : ℝ, 1 ≤ N → L N = N ^ val A r d) (h0 : Nonneg qx ∧ Nonneg qy ∧ Nonneg kk)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N = qx N + L N * kk N * qy N) : ∃ m, maxList ts = some m ∧ Upper A r qz m := by
  exact forward_residual_sound_from hr op hk hn x y k d rest p ctx hu hf hd {} ts s' h hreq qz qx qy kk L hx hy hkk hL h0 hid

/-- `forward` of a normalised (nGPT) residual: claims.NORMALIZED_RESIDUAL_FORWARD (renormalised to unit RMS). Here `hid` is essentially the conclusion (a bounded output): the theorem only checks that the model's term is the
    unit exponent; the content is the claim's own (proved) bound. -/
theorem forward_residual_normalized_sound (op : OpInfo) (hk : op.kind = "residual") (hn : op.normalized = true)
    (xs : List Exp) (hxs : xs ≠ []) (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op xs p ctx).run s = .ok (ts, s')) (qy : ℝ → ℝ) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K) :
    ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  obtain ⟨x, rest, rfl⟩ := List.exists_cons_of_ne_nil hxs
  simp [forwardPrim, hk, hn, nth, need, Claim.exponent, Claim.termValue, NORMALIZED_RESIDUAL_FORWARD] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  exact ⟨_, rfl, K, fun N hN => by simpa [val] using hid N hN⟩

end TensorEngine.Rules
