/- Forward per-op hypotheses (`FwdHyp`) discharged from the proven claim identities.

   One semantics for every tensor: along the ray, for each N a probability space Ω N carries the network's
   randomness, a tensor is a random vector X N : Ω N → Fin (n N) → ℝ, and its quantity is the expected mean square
   `EQ Ω n X N = E[ms(X N)]` (the second moment of a typical entry). The ops are the executable `Ops.*` (what
   GraphModel runs). A claim that holds for every input vector (a deterministic identity) holds for every ω and is
   integrated (`E_le`: only the bound side needs to be integrable); a claim about expectations is used as stated.
   What remains as hypotheses are the claim's own hypotheses (independence, orthogonality, bounded scores, ...), the
   integrability of the inputs' mean squares, and the scales of the parameters and sizes. Each theorem produces an
   `FwdHypPrim` or `GenFwdHyp` (the generated rule's reading), so it plugs into `FwdHyp.prim` / `FwdHyp.gen`. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Attention
import TensorEngine.Proofs.Elementwise
import TensorEngine.Proofs.Monomial.Bounds
import TensorEngine.Proofs.Norm
import TensorEngine.Proofs.Recurrence
import TensorEngine.Proofs.Routing
import TensorEngine.Proofs.RuleCheck.BridgeRule
import TensorEngine.Proofs.RuleCheck.LangAct
import TensorEngine.Proofs.RuleCheck.Link5Basic
import TensorEngine.Proofs.RuleCheck.PerOp4
import TensorEngine.Proofs.RuleCheck.Sizes

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

section Semantics

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]

end Semantics

/-! Sizes: a count n : ℝ → ℕ is an integer for every N, so it is of order N^e only up to constants
    (`SizeTheta`: c1 N^e ≤ n(N) ≤ c2 N^e), never an exact power. The per-op theorems read a size as the exact real
    power N^e; the ratio ρ(N) = n(N) / N^e (between two positive constants, `sizeRatio`) is absorbed into the
    quantity multiplying the count, or the bound that points the right way is used. -/

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]

/-- A bias (any init), from claims.ADD_BOUND: ms(x + b) ≤ 2 (ms x + ms b) for every x, b (no orthogonality). -/
theorem fwdHyp_bias_of_claim {op : OpInfo} (hk : op.kind = "bias") {σ : Exp} {μ g : Option Exp} {ctx : Ctx}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X B : ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω n X) (hB : MsInt Ω n B)
    (hb : Upper A r (EQ Ω n B) σ) :
    FwdHypPrim A r op (some ⟨some σ, μ, g⟩) ctx (EQ Ω n X :: rest)
      (EQ Ω n fun N ω i => Ops.biasAdd (X N ω i) (B N ω i)) :=
  FwdHypPrim.bias hk hb ⟨EQ_nonneg n X, EQ_nonneg n B⟩ 2
    (fun N _ => EQ_le_two _ X B hX hB 2 (by norm_num) N
      (fun ω => add_bound_identity_holds.2.2 (n N) (X N ω) (B N ω)))

/-- A zero-initialised bias at its grown value B (ms B with the grown scale gr), from claims.ADD_BOUND. -/
theorem fwdHyp_biasZero_of_claim {op : OpInfo} (hk : op.kind = "bias") {gr : Exp} {μ : Option Exp} {ctx : Ctx}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X B : ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω n X) (hB : MsInt Ω n B)
    (hb : Upper A r (EQ Ω n B) gr) :
    FwdHypPrim A r op (some ⟨none, μ, some gr⟩) ctx (EQ Ω n X :: rest)
      (EQ Ω n fun N ω i => Ops.biasAdd (X N ω i) (B N ω i)) :=
  FwdHypPrim.biasZero hk hb ⟨EQ_nonneg n X, EQ_nonneg n B⟩ 2
    (fun N _ => EQ_le_two _ X B hX hB 2 (by norm_num) N
      (fun ω => add_bound_identity_holds.2.2 (n N) (X N ω) (B N ω)))

/-- A sum of two tensors, from claims.ADD_BOUND (no orthogonality needed for the upper bound). -/
theorem fwdHyp_add_of_claim {op : OpInfo} (hk : op.kind = "add") {p : Option ParamScales} {ctx : Ctx}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X Y : ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω n X) (hY : MsInt Ω n Y) :
    FwdHypPrim A r op p ctx (EQ Ω n X :: EQ Ω n Y :: rest) (EQ Ω n fun N ω i => Ops.biasAdd (X N ω i) (Y N ω i)) :=
  FwdHypPrim.add hk ⟨EQ_nonneg n X, EQ_nonneg n Y⟩ 2
    (fun N _ => EQ_le_two _ X Y hX hY 2 (by norm_num) N
      (fun ω => add_bound_identity_holds.2.2 (n N) (X N ω) (Y N ω)))

/-- An offset by a constant c (`Ops.offsetBy x c = x + c`), from claims.ADD_BOUND with b = c. -/
theorem fwdHyp_offset_of_claim [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {op : OpInfo}
    (hk : op.kind = "offset") {p : Option ParamScales} {ctx : Ctx}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω n X) (c : ℝ) :
    FwdHypPrim A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => Ops.offsetBy (X N ω i) c) :=
  FwdHypPrim.offset hk (qc := fun _ => c ^ 2) (upper_one _) ⟨EQ_nonneg n X, fun _ _ => by positivity⟩ 2
    (fun N _ => EQ_le_add_const _ X hX 2 (c ^ 2) (by norm_num) N (fun ω => by
      have h := add_bound_identity_holds.2.2 (n N) (X N ω) (fun _ => c)
      have hc := meanSquare_const_le (n N) c
      calc Ops.meanSquare (n N) (fun i => Ops.offsetBy (X N ω i) c)
          = Ops.meanSquare (n N) (fun i => Ops.biasAdd (X N ω i) c) := rfl
        _ ≤ 2 * (Ops.meanSquare (n N) (X N ω) + Ops.meanSquare (n N) fun _ => c) := h
        _ ≤ 2 * (Ops.meanSquare (n N) (X N ω) + c ^ 2) := by linarith))

/-- A fixed multiplier k (`Ops.scaleBy`), from claims.GAIN_FORWARD: ms(x k) = k² ms x. -/
theorem fwdHyp_scale_of_claim {op : OpInfo} (hk : op.kind = "scale") {p : Option ParamScales} {ctx : Ctx} {k : Exp}
    (hf : ctx.factor = some k) {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (kf : ℝ → ℝ)
    (hkk : Upper A r (fun N => kf N ^ 2) k) :
    FwdHypPrim A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => Ops.scaleBy (X N ω i) (kf N)) :=
  FwdHypPrim.scale hk hf hkk ⟨EQ_nonneg n X, fun N _ => sq_nonneg _⟩ 1
    (fun N _ => by
      rw [one_mul]
      exact le_of_eq (EQ_eq_mul _ X (fun N => kf N ^ 2) N
        (fun ω => (gain_forward_identity_holds (n N) 0 0 (fun _ => 0) (X N ω)).2.1 (kf N))))

/-- A learned gain with squared entries ≤ hi (hi with the gain's scale σ), from claims.GAIN_FORWARD. -/
theorem fwdHyp_gain_of_claim {op : OpInfo} (hk : op.kind = "gain") {σ : Exp} {μ g : Option Exp} {ctx : Ctx}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω n X)
    (w : ∀ N, Ω N → Fin (n N) → ℝ) (hi : ℝ → ℝ) (hw : ∀ N ω i, w N ω i ^ 2 ≤ hi N) (hhi : Upper A r hi σ)
    (h0 : Nonneg hi) :
    FwdHypPrim A r op (some ⟨some σ, μ, g⟩) ctx (EQ Ω n X :: rest)
      (EQ Ω n fun N ω i => Ops.gainMul (X N ω i) (w N ω i)) :=
  FwdHypPrim.gain hk hhi ⟨EQ_nonneg n X, h0⟩ 1 (fun N _ => by
    rw [one_mul, mul_comm]
    exact EQ_le_one _ X hX (hi N) N (fun ω => (gain_forward_identity_holds (n N) 0 (hi N) (w N ω)
      (X N ω)).2.2.2 (hw N ω)) |>.trans_eq (by ring))

/-- ReLU, from claims.ACT_RELU_CHANGE at the base point 0 (relu 0 = 0): ms(relu x) ≤ ms x for every input. -/
theorem genFwdHyp_act_relu_of_claim (hr : ∀ a, 0 ≤ r a) {op : OpInfo} (hk : op.kind = "act") (hf : op.fn = "relu")
    {p : Option ParamScales} {ctx : Ctx} {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (hX : MsInt Ω n X) :
    GenFwdHyp A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => Ops.relu (X N ω i)) :=
  genFwdHyp_act_linear hr hk (c := ACT_RELU_FORWARD) rfl (by rw [hf]; rfl) (EQ_nonneg n X) 1
    (fun N _ => EQ_le_one _ X hX 1 N (fun ω => by
    have h := (act_relu_change_identity_holds.2.2.2.2 (n N) 0 (X N ω)).2.2
    simpa [Ops.relu] using h))

/-- tanh, from claims.ACT_BOUNDED_FORWARD: ms(tanh x) ≤ ms x for every input. -/
theorem genFwdHyp_act_tanh_of_claim (hr : ∀ a, 0 ≤ r a) {op : OpInfo} (hk : op.kind = "act") (hf : op.fn = "tanh")
    {p : Option ParamScales} {ctx : Ctx} {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (hX : MsInt Ω n X) :
    GenFwdHyp A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => Ops.tanhAct (X N ω i)) :=
  genFwdHyp_act_linear hr hk (c := ACT_BOUNDED_FORWARD) rfl (by rw [hf]; rfl) (EQ_nonneg n X) 1
    (fun N _ => EQ_le_one _ X hX 1 N (fun ω => by
    rw [one_mul]
    exact (act_bounded_forward_identity_holds.2.2.2.2.2.2.2 (n N) _ (X N ω) (abs_le_sum_abs (X N ω))).1))

/-- SiLU, from claims.ACT_BOUNDED_FORWARD: ms(silu x) ≤ ms x for every input. -/
theorem genFwdHyp_act_silu_of_claim (hr : ∀ a, 0 ≤ r a) {op : OpInfo} (hk : op.kind = "act") (hf : op.fn = "silu")
    {p : Option ParamScales} {ctx : Ctx} {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (hX : MsInt Ω n X) :
    GenFwdHyp A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => Ops.silu (X N ω i)) :=
  genFwdHyp_act_linear hr hk (c := ACT_BOUNDED_FORWARD) rfl (by rw [hf]; rfl) (EQ_nonneg n X) 1
    (fun N _ => EQ_le_one _ X hX 1 N (fun ω => by
    rw [one_mul]
    exact (act_bounded_forward_identity_holds.2.2.2.2.2.2.2 (n N) _ (X N ω) (abs_le_sum_abs (X N ω))).2.2.2.1))

/-- The sigmoid, from claims.ACT_SIGMOID_FORWARD: ms(σ(x)) ≤ 1 (an empty vector has mean square 0). -/
theorem genFwdHyp_act_sigmoid_of_claim (hr : ∀ a, 0 ≤ r a) [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    {op : OpInfo}
    (hk : op.kind = "act") (hf : op.fn = "sigmoid") {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (hq : Nonneg qx) :
    GenFwdHyp A r op p ctx (qx :: rest) (EQ Ω n fun N ω i => Ops.sigmoid (X N ω i)) :=
  genFwdHyp_act_bound hr hk (c := ACT_SIGMOID_FORWARD) rfl (by rw [hf]; rfl) hq fun _ =>
    ⟨1, fun N _ => EQ_le_const _ 1 N (fun ω => by
    rcases Nat.eq_zero_or_pos (n N) with h0 | h0
    · rw [Ops.meanSquare_eq]; simp [h0]
    · exact (act_sigmoid_forward_identity_holds.2.1 (n N) _ (X N ω) h0 (abs_le_sum_abs (X N ω))).2)⟩

/-- An RMS norm with a uniform gain g (any input), from claims.RMS_NORM_OUTPUT: ms ≤ g². -/
theorem fwdHyp_normRms_of_claim [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {op : OpInfo}
    (hk : op.kind = "norm") (hfb : op.floorBound = false) (hl : op.normKind ≠ "l2") {σ : Exp} {μ g : Option Exp}
    {ctx : Ctx} {qx : ℝ → ℝ}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (eps gv : ℝ → ℝ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (heps : ∀ N, 0 ≤ eps N)
    (hg : Upper A r (fun N => gv N ^ 2) σ) :
    FwdHypPrim A r op (some ⟨some σ, μ, g⟩) ctx (qx :: rest)
      (EQ Ω n fun N ω => Ops.rmsnormGain (eps N) (fun _ => gv N) (X N ω)) :=
  FwdHypPrim.normRms hk hfb hl hg (fun N _ => sq_nonneg _) 1 (fun N _ => by
    rw [one_mul]
    exact EQ_le_const _ _ N (fun ω => (rms_norm_output_identity_holds (n N) (eps N) (gv N) (X N ω)
      (heps N)).2))

/-- An RMS norm without a gain, from claims.RMS_NORM_OUTPUT with g = 1: ms ≤ 1. -/
theorem fwdHyp_normRmsNoGain_of_claim [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {op : OpInfo}
    (hk : op.kind = "norm") (hfb : op.floorBound = false) (hl : op.normKind ≠ "l2") {ctx : Ctx} {qx : ℝ → ℝ}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ)
    (eps : ℝ → ℝ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (heps : ∀ N, 0 ≤ eps N) :
    FwdHypPrim A r op none ctx (qx :: rest) (EQ Ω n fun N ω => Ops.rmsnorm (eps N) (X N ω)) :=
  FwdHypPrim.normRmsNoGain hk hfb hl 1 (fun N _ => EQ_le_const _ 1 N (fun ω => by
    have h := (rms_norm_output_identity_holds (n N) (eps N) 1 (X N ω) (heps N)).2
    have he : Ops.rmsnormGain (eps N) (fun _ => (1 : ℝ)) (X N ω) = Ops.rmsnorm (eps N) (X N ω) := by
      funext i; simp [Ops.rmsnormGain]
    rw [he] at h
    simpa using h))

/-- A unit-L2 norm with a uniform gain g over D entries, D of order N^o (`SizeTheta`), from claims.L2_NORM_OUTPUT:
    ms · D ≤ g². -/
theorem fwdHyp_normL2_of_claim [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {op : OpInfo}
    (hk : op.kind = "norm") (hfb : op.floorBound = false) (hl : op.normKind = "l2") {o σ : Exp}
    (ho : op.over = some o) {μ g : Option Exp}
    {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (eps gv : ℝ → ℝ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (heps : ∀ N, 0 ≤ eps N) (hn : SizeTheta A r n o)
    (hg : Upper A r (fun N => gv N ^ 2) σ) :
    FwdHypPrim A r op (some ⟨some σ, μ, g⟩) ctx (qx :: rest)
      (EQ Ω n fun N ω => Ops.l2normGain (eps N) (fun _ => gv N) (X N ω)) := by
  obtain ⟨c1, c2, hc1, hc2, hb⟩ := hn
  refine FwdHypPrim.normL2 hk hfb hl ho hg (n := fun N => N ^ val A r o) (fun N _ => rfl) (fun N _ => sq_nonneg _)
    (1 / c1) (fun N hN => ?_)
  have hpos : (0 : ℝ) < n N := (lt_of_lt_of_le (by have := Real.rpow_pos_of_pos (by linarith : (0:ℝ) < N) (val A r o); positivity)
    (hb N hN).1)
  have hP : (0 : ℝ) < N ^ val A r o := Real.rpow_pos_of_pos (by linarith) _
  have h1 : EQ Ω n (fun N ω => Ops.l2normGain (eps N) (fun _ => gv N) (X N ω)) N ≤ gv N ^ 2 / n N :=
    EQ_le_const _ _ N (fun ω => by
      obtain ⟨heq, hle, hms⟩ := l2_norm_output_identity_holds (n N) (eps N) (gv N) (X N ω) (heps N)
      rw [hms, ← heq]
      exact div_le_div_of_nonneg_right hle hpos.le)
  have h2 : gv N ^ 2 / n N ≤ gv N ^ 2 / (c1 * N ^ val A r o) :=
    div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) (hb N hN).1
  calc EQ Ω n (fun N ω => Ops.l2normGain (eps N) (fun _ => gv N) (X N ω)) N * N ^ val A r o
      ≤ gv N ^ 2 / (c1 * N ^ val A r o) * N ^ val A r o :=
        mul_le_mul_of_nonneg_right (h1.trans h2) hP.le
    _ = 1 / c1 * gv N ^ 2 := by field_simp

/-- A unit-L2 norm without a gain, from claims.L2_NORM_OUTPUT with g = 1. -/
theorem fwdHyp_normL2NoGain_of_claim [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {op : OpInfo}
    (hk : op.kind = "norm") (hfb : op.floorBound = false) (hl : op.normKind = "l2") {o : Exp} (ho : op.over = some o)
    {ctx : Ctx} {qx : ℝ → ℝ}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (eps : ℝ → ℝ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (heps : ∀ N, 0 ≤ eps N)
    (hn : SizeTheta A r n o) :
    FwdHypPrim A r op none ctx (qx :: rest) (EQ Ω n fun N ω => Ops.l2norm (eps N) (X N ω)) := by
  obtain ⟨c1, c2, hc1, hc2, hb⟩ := hn
  refine FwdHypPrim.normL2NoGain hk hfb hl ho (n := fun N => N ^ val A r o) (fun N _ => rfl) (1 / c1) (fun N hN => ?_)
  have hP : (0 : ℝ) < N ^ val A r o := Real.rpow_pos_of_pos (by linarith) _
  have hpos : (0 : ℝ) < n N := lt_of_lt_of_le (by positivity) (hb N hN).1
  have h1 : EQ Ω n (fun N ω => Ops.l2norm (eps N) (X N ω)) N ≤ 1 / n N := EQ_le_const _ _ N (fun ω => by
    obtain ⟨heq, hle, hms⟩ := l2_norm_output_identity_holds (n N) (eps N) 1 (X N ω) (heps N)
    have he : Ops.l2normGain (eps N) (fun _ => (1 : ℝ)) (X N ω) = Ops.l2norm (eps N) (X N ω) := by
      funext i; simp [Ops.l2normGain]
    rw [he] at heq hle hms
    rw [hms, ← heq]
    simpa using div_le_div_of_nonneg_right hle hpos.le)
  have h2 : 1 / (n N : ℝ) ≤ 1 / (c1 * N ^ val A r o) :=
    one_div_le_one_div_of_le (by positivity) (hb N hN).1
  calc EQ Ω n (fun N ω => Ops.l2norm (eps N) (X N ω)) N * N ^ val A r o
      ≤ 1 / (c1 * N ^ val A r o) * N ^ val A r o := mul_le_mul_of_nonneg_right (h1.trans h2) hP.le
    _ = 1 / c1 := by field_simp

/-- A reshape / permutation of the entries (a bijection σ), from claims.RESHAPE_FORWARD: the same mean square. -/
theorem fwdHyp_reshape_of_claim {op : OpInfo} (hk : op.kind = "reshape") {p : Option ParamScales} {ctx : Ctx}
    {rest : List (ℝ → ℝ)} (m n : ℝ → ℕ) (σ : ∀ N, Fin (m N) → Fin (n N)) (hσ : ∀ N, Function.Bijective (σ N))
    (X : ∀ N, Ω N → Fin (n N) → ℝ) :
    FwdHypPrim A r op p ctx (EQ Ω n X :: rest) (EQ Ω m fun N ω => Ops.reindex (σ N) (X N ω)) :=
  FwdHypPrim.reshape hk (EQ_nonneg n X) 1 (fun N _ => le_of_eq (EQ_eq_mul _ X (fun _ => 1) N (fun ω => by
    rw [one_mul]; exact reshape_forward_identity_holds (m N) (n N) (σ N) (X N ω) (hσ N))))

/-- A broadcast into K ≥ 1 copies, from claims.EXPAND_FORWARD: the copies' mean square is the input's. -/
theorem fwdHyp_expand_of_claim {op : OpInfo} (hk : op.kind = "expand") {p : Option ParamScales} {ctx : Ctx}
    {rest : List (ℝ → ℝ)} (n K : ℝ → ℕ) (hK : ∀ N, 0 < K N) (X : ∀ N, Ω N → Fin (n N) → ℝ) :
    FwdHypPrim A r op p ctx (EQ Ω n X :: rest)
      (fun N => ∫ ω, (∑ j, ∑ c, (Ops.expandCopies (K N) (X N ω) j c) ^ 2) / ((n N : ℝ) * K N)) :=
  FwdHypPrim.expand hk (EQ_nonneg n X) 1 (fun N _ => by
    rw [one_mul]
    exact le_of_eq (integral_congr_ae (ae_of_all _ fun ω =>
      (expand_forward_identity_holds (n N) (K N) (X N ω)).2 (hK N))))

/-- RoPE at any position, from claims.ROPE_ROTATION: a rotation of each pair keeps the mean square. -/
theorem fwdHyp_rope_of_claim {op : OpInfo} (hk : op.kind = "rope") {p : Option ParamScales} {ctx : Ctx}
    {rest : List (ℝ → ℝ)} (h : ℝ → ℕ) (freq : ∀ N, Fin (h N) → ℝ) (scale : ℝ → ℝ) (inverse : ℝ → Bool)
    (t : ℝ → ℕ) (X : ∀ N, Ω N → Fin (h N + h N) → ℝ) :
    FwdHypPrim A r op p ctx (EQ Ω (fun N => h N + h N) X :: rest)
      (EQ Ω (fun N => h N + h N) fun N ω => Ops.ropeFreq (freq N) (scale N) (inverse N) (t N) (X N ω)) :=
  FwdHypPrim.rope hk (EQ_nonneg _ X) 1 (fun N _ => by
    have := EQ_eq_mul (Ω := Ω) (n := fun N => h N + h N) (m := fun N => h N + h N)
      (fun N ω => Ops.ropeFreq (freq N) (scale N) (inverse N) (t N) (X N ω)) X (fun _ => 1) N (fun ω => by
        rw [one_mul, Ops.meanSquare_eq, Ops.meanSquare_eq,
          (rope_rotation_identity_holds (h N) (freq N) (scale N) (inverse N) (t N) (X N ω) 0).1])
    rw [this])

/-- A normalised residual (nGPT), from claims.NORMALIZED_RESIDUAL_FORWARD: the output's mean square is ≤ 1. -/
theorem fwdHyp_residualNormalized_of_claim [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {op : OpInfo}
    (hk : op.kind = "residual") (hn : op.normalized = true) {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (eps kf : ℝ → ℝ) (heps : ∀ N, 0 ≤ eps N)
    (step X B : ∀ N, Ω N → Fin (n N) → ℝ) :
    FwdHypPrim A r op p ctx (qx :: rest)
      (EQ Ω n fun N ω => Ops.normResidual (eps N) (kf N) (step N ω) (X N ω) (B N ω)) :=
  FwdHypPrim.residualNormalized hk hn 1 (fun N _ => by
    exact EQ_le_const _ 1 N (fun ω =>
      (normalized_residual_forward_identity_holds (n N) (eps N) (kf N) (step N ω) (X N ω) (B N ω) (heps N)).2.2))

/-- A learned lerp with weight entries w_i² ≤ wb (wb with the weight's scale), from claims.LERP_FORWARD (its
    entrywise bound): ms(lerp(a, b, w)) ≤ 3 (ms a + wb ms b + wb ms a). -/
theorem fwdHyp_lerp_of_claim {op : OpInfo} (hk : op.kind = "lerp") {σ : Exp} {μ g : Option Exp} {ctx : Ctx}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X Y w : ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω n X) (hY : MsInt Ω n Y)
    (wb : ℝ → ℝ) (hw : ∀ N ω i, w N ω i ^ 2 ≤ wb N) (hwb : Upper A r wb σ) (hwb0 : Nonneg wb) :
    FwdHypPrim A r op (some ⟨some σ, μ, g⟩) ctx (EQ Ω n X :: EQ Ω n Y :: rest)
      (EQ Ω n fun N ω i => Ops.lerpMix (X N ω i) (Y N ω i) (w N ω i)) := by
  refine FwdHypPrim.lerp hk hwb ⟨EQ_nonneg n X, EQ_nonneg n Y, hwb0⟩ 3 (fun N hN => ?_)
  have hpt : ∀ ω, Ops.meanSquare (n N) (fun i => Ops.lerpMix (X N ω i) (Y N ω i) (w N ω i))
      ≤ 3 * (Ops.meanSquare (n N) (X N ω) + wb N * Ops.meanSquare (n N) (Y N ω)
        + wb N * Ops.meanSquare (n N) (X N ω)) := by
    intro ω
    rw [Ops.meanSquare_eq, Ops.meanSquare_eq, Ops.meanSquare_eq]
    have hn0 : (0 : ℝ) ≤ n N := Nat.cast_nonneg _
    have hpt : ∀ i, (Ops.lerpMix (X N ω i) (Y N ω i) (w N ω i)) ^ 2
        ≤ 3 * (X N ω i ^ 2 + wb N * Y N ω i ^ 2 + wb N * X N ω i ^ 2) := by
      intro i
      have h := (@lerp_forward_identity_holds Unit ⟨Measure.dirac ()⟩
        (inferInstanceAs (IsProbabilityMeasure (Measure.dirac ()))) (fun _ => 0) (fun _ => 0)
        (w N ω i)).2.1 (X N ω i) (Y N ω i)
      have h1 := mul_le_mul_of_nonneg_right (hw N ω i) (sq_nonneg (Y N ω i))
      have h2 := mul_le_mul_of_nonneg_right (hw N ω i) (sq_nonneg (X N ω i))
      nlinarith
    have hsum : ∑ i, (Ops.lerpMix (X N ω i) (Y N ω i) (w N ω i)) ^ 2
        ≤ 3 * (∑ i, X N ω i ^ 2 + wb N * ∑ i, Y N ω i ^ 2 + wb N * ∑ i, X N ω i ^ 2) := by
      calc ∑ i, (Ops.lerpMix (X N ω i) (Y N ω i) (w N ω i)) ^ 2
          ≤ ∑ i, 3 * (X N ω i ^ 2 + wb N * Y N ω i ^ 2 + wb N * X N ω i ^ 2) :=
            Finset.sum_le_sum fun i _ => hpt i
        _ = 3 * (∑ i, X N ω i ^ 2 + wb N * ∑ i, Y N ω i ^ 2 + wb N * ∑ i, X N ω i ^ 2) := by
            simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
    have := div_le_div_of_nonneg_right hsum hn0
    calc (∑ i, (Ops.lerpMix (X N ω i) (Y N ω i) (w N ω i)) ^ 2) / n N
        ≤ 3 * (∑ i, X N ω i ^ 2 + wb N * ∑ i, Y N ω i ^ 2 + wb N * ∑ i, X N ω i ^ 2) / n N := this
      _ = _ := by ring
  have hX' := hX N
  have hY' := hY N
  have hint : Integrable (fun ω => 3 * (Ops.meanSquare (n N) (X N ω) + wb N * Ops.meanSquare (n N) (Y N ω)
      + wb N * Ops.meanSquare (n N) (X N ω))) :=
    ((hX'.add (hY'.const_mul (wb N))).add (hX'.const_mul (wb N))).const_mul 3
  have := E_le (fun _ => Ops.meanSquare_nonneg _ _) hint hpt
  unfold EQ
  have h1 : Integrable (fun ω => Ops.meanSquare (n N) (X N ω) + wb N * Ops.meanSquare (n N) (Y N ω)) :=
    hX'.add (hY'.const_mul (wb N))
  have h2 : Integrable (fun ω => wb N * Ops.meanSquare (n N) (X N ω)) := hX'.const_mul (wb N)
  have h3 : Integrable (fun ω => wb N * Ops.meanSquare (n N) (Y N ω)) := hY'.const_mul (wb N)
  rw [integral_const_mul, integral_add h1 h2, integral_add hX' h3, integral_const_mul, integral_const_mul] at this
  exact this

/-- A product of two tensors with independent entries, every entry of A with second moment sa², every entry of B
    with sb², from claims.MUL_FORWARD: E ms(A ⊙ B) = sa² sb² (the inputs' quantities are sa², sb²). -/
theorem fwdHyp_mul_of_claim [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {op : OpInfo}
    (hk : op.kind = "mul") {p : Option ParamScales} {ctx : Ctx} {rest : List (ℝ → ℝ)}
    (n : ℝ → ℕ) (X Y : ∀ N, Ω N → Fin (n N) → ℝ) (sa sb : ℝ → ℝ) (hX2 : ∀ N i, MemLp (fun ω => X N ω i) 2)
    (hY2 : ∀ N i, MemLp (fun ω => Y N ω i) 2) (hind : ∀ N i, IndepFun (fun ω => X N ω i) (fun ω => Y N ω i))
    (hsa : ∀ N i, ∫ ω, (X N ω i) ^ 2 = sa N) (hsb : ∀ N i, ∫ ω, (Y N ω i) ^ 2 = sb N) (hpos : ∀ N, 0 < n N) :
    FwdHypPrim A r op p ctx (sa :: sb :: rest) (EQ Ω n fun N ω i => Ops.mulElem (X N ω i) (Y N ω i)) := by
  refine FwdHypPrim.mul hk ⟨fun N _ => (hsa N ⟨0, hpos N⟩) ▸ integral_nonneg fun _ => sq_nonneg _,
    fun N _ => (hsb N ⟨0, hpos N⟩) ▸ integral_nonneg fun _ => sq_nonneg _⟩ 1 (fun N _ => le_of_eq ?_)
  have hint : ∀ i, Integrable (fun ω => (Ops.mulElem (X N ω i) (Y N ω i)) ^ 2) := by
    intro i
    have h := ((hind N i).comp (measurable_id.pow_const 2) (measurable_id.pow_const 2)).integrable_mul
      (hX2 N i).integrable_sq (hY2 N i).integrable_sq
    refine h.congr (ae_of_all _ fun ω => ?_)
    simp [Ops.mulElem]; ring
  unfold EQ
  simp only [Ops.meanSquare_eq]
  rw [integral_div, integral_finset_sum _ fun i _ => hint i]
  have hi : ∀ i, ∫ ω, (Ops.mulElem (X N ω i) (Y N ω i)) ^ 2 = sa N * sb N := by
    intro i
    rw [mul_forward_identity_holds _ _ (hX2 N i) (hY2 N i) (hind N i), hsa, hsb]
  simp only [hi, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have : (n N : ℝ) ≠ 0 := by exact_mod_cast (hpos N).ne'
  field_simp

/-- A product of two tensors under any coupling (the joint law; claims.MONOMIAL_UPPER at k = (1, 1)): entries of A
    with second moment sa > 0, of B with sb > 0, normalised entries U = |X|/‖X‖₂ with ‖U_A‖_{2/wa} ≤ Ha,
    ‖U_B‖_{2/wb} ≤ Hb, wa + wb ≤ 1. Then E ms(A ⊙ B) ≤ (Ha Hb)² sa sb, with no independence. -/
theorem fwdHyp_mulJoint_of_claim [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {op : OpInfo}
    (hk : op.kind = "mul") {p : Option ParamScales} {ctx : Ctx} {rest : List (ℝ → ℝ)}
    (n : ℝ → ℕ) (X Y : ∀ N, Ω N → Fin (n N) → ℝ) (sa sb : ℝ → ℝ) (hX2 : ∀ N i, MemLp (fun ω => X N ω i) 2)
    (hY2 : ∀ N i, MemLp (fun ω => Y N ω i) 2) (hsa : ∀ N i, ∫ ω, (X N ω i) ^ 2 = sa N)
    (hsb : ∀ N i, ∫ ω, (Y N ω i) ^ 2 = sb N) (hsa0 : ∀ N, 0 < sa N) (hsb0 : ∀ N, 0 < sb N)
    (wa wb Ha Hb : ℝ) (hwa : 0 ≤ wa) (hwb : 0 ≤ wb) (hw : wa + wb ≤ 1)
    (hFa : ∀ N i, MemLp (Monomial.factor (fun ω => X N ω i) 1) (Monomial.order wa))
    (hFb : ∀ N i, MemLp (Monomial.factor (fun ω => Y N ω i) 1) (Monomial.order wb))
    (hHa : ∀ N i, lpNorm (Monomial.factor (fun ω => X N ω i) 1) (Monomial.order wa) volume ≤ Ha)
    (hHb : ∀ N i, lpNorm (Monomial.factor (fun ω => Y N ω i) 1) (Monomial.order wb) volume ≤ Hb) :
    FwdHypPrim A r op p ctx (sa :: sb :: rest) (EQ Ω n fun N ω i => Ops.mulElem (X N ω i) (Y N ω i)) := by
  refine FwdHypPrim.mul hk ⟨fun N _ => (hsa0 N).le, fun N _ => (hsb0 N).le⟩ ((Ha * Hb) ^ 2)
    (fun N _ => ?_)
  have hent : ∀ i, Integrable (fun ω => (Ops.mulElem (X N ω i) (Y N ω i)) ^ 2) ∧
      ∫ ω, (Ops.mulElem (X N ω i) (Y N ω i)) ^ 2 ≤ (Ha * Hb) ^ 2 * (sa N * sb N) := by
    intro i
    let Z : Fin 2 → Ω N → ℝ := ![fun ω => X N ω i, fun ω => Y N ω i]
    let k : Fin 2 → ℝ := fun _ => 1
    let w : Fin 2 → ℝ := ![wa, wb]
    have hZ2 : ∀ j, MemLp (Z j) 2 := Fin.forall_fin_two.2 ⟨hX2 N i, hY2 N i⟩
    have hl : ∀ j, lpNorm (Z j) 2 volume = Real.sqrt (∫ ω, Z j ω ^ 2) := fun j => by
      rw [← Monomial.rms_sq (hZ2 j), Real.sqrt_sq lpNorm_nonneg]
    have hla : lpNorm (Z 0) 2 volume = Real.sqrt (sa N) := (hl 0).trans (by simp [Z, hsa])
    have hlb : lpNorm (Z 1) 2 volume = Real.sqrt (sb N) := (hl 1).trans (by simp [Z, hsb])
    have hs : ∀ j, 0 < lpNorm (Z j) 2 volume :=
      Fin.forall_fin_two.2 ⟨hla ▸ Real.sqrt_pos.2 (hsa0 N), hlb ▸ Real.sqrt_pos.2 (hsb0 N)⟩
    have hF : ∀ j, MemLp (Monomial.factor (Z j) (k j)) (Monomial.order (w j)) :=
      Fin.forall_fin_two.2 ⟨hFa N i, hFb N i⟩
    have up := monomial_upper_identity_holds 2 Z k hZ2 hs
      (ae_of_all _ fun _ j hj => absurd hj (by norm_num [k])) w (Fin.forall_fin_two.2 ⟨hwa, hwb⟩)
      (by simpa [w, Fin.sum_univ_two] using hw) hF
    have hsq : ∀ ω, (Ops.mulElem (X N ω i) (Y N ω i)) ^ 2 = Monomial.raw Z k ω ^ 2 := fun ω => by
      simp [Monomial.raw, Fin.prod_univ_two, Z, k, Ops.mulElem, mul_pow]
    refine ⟨((memLp_two_iff_integrable_sq up.2.1.aestronglyMeasurable).1 up.2.1).congr
      (ae_of_all _ fun ω => (hsq ω).symm), ?_⟩
    have hscale : Monomial.scale Z k = Real.sqrt (sa N) * Real.sqrt (sb N) := by
      simp only [Monomial.scale, Fin.prod_univ_two, k, Real.rpow_one]
      rw [hla, hlb]
    have hprod : ∏ j, lpNorm (Monomial.factor (Z j) (k j)) (Monomial.order (w j)) volume ≤ Ha * Hb := by
      rw [Fin.prod_univ_two]
      exact mul_le_mul (hHa N i) (hHb N i) lpNorm_nonneg (lpNorm_nonneg.trans (hHa N i))
    calc ∫ ω, (Ops.mulElem (X N ω i) (Y N ω i)) ^ 2 = lpNorm (Monomial.raw Z k) 2 volume ^ 2 := by
          rw [Monomial.rms_sq up.2.1]
          exact integral_congr_ae (ae_of_all _ hsq)
      _ ≤ (Real.sqrt (sa N) * Real.sqrt (sb N) * (Ha * Hb)) ^ 2 := by
          refine pow_le_pow_left₀ lpNorm_nonneg (up.2.2.trans ?_) 2
          rw [hscale]
          exact mul_le_mul_of_nonneg_left hprod (mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
      _ = (Ha * Hb) ^ 2 * (sa N * sb N) := by
          rw [mul_pow, mul_pow, Real.sq_sqrt (hsa0 N).le, Real.sq_sqrt (hsb0 N).le]
          ring
  unfold EQ
  simp only [Ops.meanSquare_eq]
  rw [integral_div, integral_finset_sum _ fun i _ => (hent i).1]
  have hc : 0 ≤ (Ha * Hb) ^ 2 * (sa N * sb N) := mul_nonneg (sq_nonneg _) (mul_nonneg (hsa0 N).le (hsb0 N).le)
  refine (div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => (hent i).2) (Nat.cast_nonneg _)).trans ?_
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  rcases (Nat.cast_nonneg (n N) : (0 : ℝ) ≤ n N).eq_or_lt with h | h
  · rw [← h, zero_mul, zero_div]
    exact hc
  · rw [mul_div_cancel_left₀ _ h.ne']

/-- Exact GELU, from claims.ACT_BOUNDED_FORWARD: ms(gelu x) ≤ ms x for every input. -/
theorem genFwdHyp_act_gelu_of_claim (hr : ∀ a, 0 ≤ r a) {op : OpInfo} (hk : op.kind = "act") (hf : op.fn = "gelu")
    {p : Option ParamScales} {ctx : Ctx} {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (hX : MsInt Ω n X) :
    GenFwdHyp A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => Ops.gelu (X N ω i)) :=
  genFwdHyp_act_linear hr hk (c := ACT_BOUNDED_FORWARD) rfl (by rw [hf]; rfl) (EQ_nonneg n X) 1
    (fun N _ => EQ_le_one _ X hX 1 N (fun ω => by
    rw [one_mul]
    exact (act_bounded_forward_identity_holds.2.2.2.2.2.2.2 (n N) _ (X N ω) (abs_le_sum_abs (X N ω))).2.2.2.2.2.1))

/-- ReLU6, from claims.ACT_BOUNDED_FORWARD: ms(relu6 x) ≤ ms x for every input. -/
theorem genFwdHyp_act_relu6_of_claim (hr : ∀ a, 0 ≤ r a) {op : OpInfo} (hk : op.kind = "act") (hf : op.fn = "relu6")
    {p : Option ParamScales} {ctx : Ctx} {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (hX : MsInt Ω n X) :
    GenFwdHyp A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => Ops.relu6 (X N ω i)) :=
  genFwdHyp_act_linear hr hk (c := ACT_BOUNDED_FORWARD) rfl (by rw [hf]; rfl) (EQ_nonneg n X) 1
    (fun N _ => EQ_le_one _ X hX 1 N (fun ω => by
      rw [one_mul]
      exact (act_bounded_forward_identity_holds.2.2.2.2.2.2.2 (n N) _ (X N ω)
        (abs_le_sum_abs (X N ω))).2.2.2.2.2.2.2.1))

/-- Hardswish, from claims.ACT_BOUNDED_FORWARD: ms(hardswish x) ≤ ms x for every input. -/
theorem genFwdHyp_act_hardswish_of_claim (hr : ∀ a, 0 ≤ r a) {op : OpInfo} (hk : op.kind = "act")
    (hf : op.fn = "hardswish")
    {p : Option ParamScales} {ctx : Ctx} {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (hX : MsInt Ω n X) :
    GenFwdHyp A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => Ops.hardswish (X N ω i)) :=
  genFwdHyp_act_linear hr hk (c := ACT_BOUNDED_FORWARD) rfl (by rw [hf]; rfl) (EQ_nonneg n X) 1
    (fun N _ => EQ_le_one _ X hX 1 N (fun ω => by
      rw [one_mul]
      exact (act_bounded_forward_identity_holds.2.2.2.2.2.2.2 (n N) _ (X N ω)
        (abs_le_sum_abs (X N ω))).2.2.2.2.2.2.2.2.1))

/-- The identity, which the act rule reads without a forward claim: ms(id x) = ms x. -/
theorem genFwdHyp_act_pass_of_claim (hr : ∀ a, 0 ≤ r a) {op : OpInfo} (hk : op.kind = "act")
    (hf : op.fn = "identity")
    {p : Option ParamScales} {ctx : Ctx} {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (hX : MsInt Ω n X) :
    GenFwdHyp A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => actFn op.fn (X N ω i)) :=
  genFwdHyp_act_input hr hk (by rw [hf]; rfl) (EQ_nonneg n X) 1
    (fun N _ => EQ_le_one _ X hX 1 N (fun ω => by simp [hf, actFn, actOp]))

/-- The tanh-approximated GELU, from claims.ACT_BOUNDED_FORWARD: ms(gelu_tanh x) ≤ ms x for every input. -/
theorem genFwdHyp_act_gelu_tanh_of_claim (hr : ∀ a, 0 ≤ r a) {op : OpInfo} (hk : op.kind = "act")
    (hf : op.fn = "gelu_tanh")
    {p : Option ParamScales} {ctx : Ctx} {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (hX : MsInt Ω n X) :
    GenFwdHyp A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => Ops.geluTanh (X N ω i)) :=
  genFwdHyp_act_linear hr hk (c := ACT_BOUNDED_FORWARD) rfl (by rw [hf]; rfl) (EQ_nonneg n X) 1
    (fun N _ => EQ_le_one _ X hX 1 N (fun ω => by
    rw [one_mul]
    exact (act_bounded_forward_identity_holds.2.2.2.2.2.2.1 (n N) (X N ω)).1))

/-- sin, from claims.ACT_BOUNDED_FORWARD: ms(sin x) ≤ ms x for every input. -/
theorem genFwdHyp_act_sin_of_claim (hr : ∀ a, 0 ≤ r a) {op : OpInfo} (hk : op.kind = "act") (hf : op.fn = "sin")
    {p : Option ParamScales} {ctx : Ctx} {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (hX : MsInt Ω n X) :
    GenFwdHyp A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => Ops.Scalar.sin (X N ω i)) :=
  genFwdHyp_act_linear hr hk (c := ACT_BOUNDED_FORWARD) rfl (by rw [hf]; rfl) (EQ_nonneg n X) 1
    (fun N _ => EQ_le_one _ X hX 1 N (fun ω => by
    rw [one_mul]
    exact (act_bounded_forward_identity_holds.2.2.2.2.2.2.1 (n N) (X N ω)).2))

/-- Hard-sigmoid, from claims.ACT_HARDSIGMOID_FORWARD: 0 ≤ hardsigmoid ≤ 1 entrywise, so ms ≤ 1 for every input. -/
theorem genFwdHyp_act_hardsigmoid_of_claim (hr : ∀ a, 0 ≤ r a) [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    {op : OpInfo}
    (hk : op.kind = "act") (hf : op.fn = "hardsigmoid") {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (hq : Nonneg qx) :
    GenFwdHyp A r op p ctx (qx :: rest) (EQ Ω n fun N ω i => Ops.hardSigmoid (X N ω i)) :=
  genFwdHyp_act_bound hr hk (c := ACT_HARDSIGMOID_FORWARD) rfl (by rw [hf]; rfl) hq fun _ =>
    ⟨1, fun N _ => EQ_le_const _ 1 N (fun ω =>
    meanSquare_le_one _ fun i => by
      obtain ⟨h0, h1⟩ := act_hardsigmoid_forward_identity_holds.1 (X N ω i)
      nlinarith)⟩

/-- The decay gate, from claims.BOUNDED_DECAY_FORWARD: exp(-5) ≤ bounded_decay ≤ 1 entrywise, so ms ≤ 1 for every
    input. -/
theorem genFwdHyp_act_bounded_decay_of_claim (hr : ∀ a, 0 ≤ r a) [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    {op : OpInfo}
    (hk : op.kind = "act") (hf : op.fn = "bounded_decay") {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (hq : Nonneg qx) :
    GenFwdHyp A r op p ctx (qx :: rest) (EQ Ω n fun N ω i => Ops.boundedDecay (X N ω i)) :=
  genFwdHyp_act_bound hr hk (c := BOUNDED_DECAY_FORWARD) rfl (by rw [hf]; rfl) hq fun _ =>
    ⟨1, fun N _ => EQ_le_const _ 1 N (fun ω =>
    meanSquare_le_one _ fun i => by
      obtain ⟨h0, h1⟩ := bounded_decay_forward_identity_holds.1 (X N ω i)
      nlinarith [Real.exp_pos (-5)])⟩

/-- Softplus, from claims.ACT_SOFTPLUS_FORWARD: ms(softplus x) ≤ 2 (log 2)² + 2 ms x ≤ 2 (ms x + 1) for every input. -/
theorem genFwdHyp_act_softplus_of_claim (hr : ∀ a, 0 ≤ r a) [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    {op : OpInfo}
    (hk : op.kind = "act") (hf : op.fn = "softplus") {p : Option ParamScales} {ctx : Ctx} {rest : List (ℝ → ℝ)}
    (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω n X) :
    GenFwdHyp A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => Ops.softplus (X N ω i)) :=
  genFwdHyp_act_bound hr hk (c := ACT_SOFTPLUS_FORWARD) rfl (by rw [hf]; rfl) (EQ_nonneg n X) fun hb => by
    obtain ⟨C, hC⟩ := hb (by rw [hf]; decide)
    refine ⟨2 * (C + 1), fun N hN => (EQ_le_add_const _ X hX 2 1 (by norm_num) N (fun ω => by
      have h := (act_softplus_forward_identity_holds.2.1 (n N) (X N ω)).1
      nlinarith [Real.log_nonneg (one_le_two (α := ℝ)), Real.log_le_sub_one_of_pos (two_pos (α := ℝ))])).trans ?_⟩
    nlinarith [hC N hN]

/-- sqrt_softplus, from claims.ACT_SOFTPLUS_FORWARD: ms(sqrt_softplus x) ≤ log 2 + (1 + ms x)/2 ≤ 2 (ms x + 1) for
    every input. -/
theorem genFwdHyp_act_sqrt_softplus_of_claim (hr : ∀ a, 0 ≤ r a) [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    {op : OpInfo}
    (hk : op.kind = "act") (hf : op.fn = "sqrt_softplus") {p : Option ParamScales} {ctx : Ctx}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω n X) :
    GenFwdHyp A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => Ops.sqrtSoftplus (X N ω i)) :=
  genFwdHyp_act_bound hr hk (c := ACT_SOFTPLUS_FORWARD) rfl (by rw [hf]; rfl) (EQ_nonneg n X) fun hb => by
    obtain ⟨C, hC⟩ := hb (by rw [hf]; decide)
    refine ⟨2 * (C + 1), fun N hN => (EQ_le_add_const _ X hX 2 1 (by norm_num) N (fun ω => by
      have h := (act_softplus_forward_identity_holds.2.1 (n N) (X N ω)).2
      nlinarith [Real.log_le_sub_one_of_pos (two_pos (α := ℝ)), Ops.meanSquare_nonneg (n N) (X N ω)])).trans ?_⟩
    nlinarith [hC N hN]

/-- abs, from claims.ACT_ABS_FORWARD: abs(z)² = z², so ms(abs x) = ms x for every input. -/
theorem genFwdHyp_act_abs_of_claim (hr : ∀ a, 0 ≤ r a) {op : OpInfo} (hk : op.kind = "act") (hf : op.fn = "abs")
    {p : Option ParamScales} {ctx : Ctx} {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (hX : MsInt Ω n X) :
    GenFwdHyp A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => Ops.absAct (X N ω i)) := by
  have hsq : ∀ z : ℝ, Ops.absAct z ^ 2 = z ^ 2 := act_abs_forward_identity_holds.2
  exact genFwdHyp_act_linear hr hk (c := ACT_ABS_FORWARD) rfl (by rw [hf]; rfl) (EQ_nonneg n X) 1
    (fun N _ => EQ_le_one _ X hX 1 N (fun ω => by
    simp only [one_mul, Ops.meanSquare_eq, hsq, le_refl]))

/-- exp, from claims.ACT_EXP_FORWARD: ms(exp x) ≤ e^(2R), given every input entry in [-R, R] at
    every N ≥ 1 (`hR`: assumptions.bounded_input_range, as the engine states; an empty vector has mean square 0). -/
theorem genFwdHyp_act_exp_of_claim (hr : ∀ a, 0 ≤ r a) [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    {op : OpInfo}
    (hk : op.kind = "act") (hf : op.fn = "exp") {p : Option ParamScales} {ctx : Ctx} {rest : List (ℝ → ℝ)}
    (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (R : ℝ) (hR : ∀ N : ℝ, 1 ≤ N → ∀ ω i, |X N ω i| ≤ R) :
    GenFwdHyp A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => actFn op.fn (X N ω i)) :=
  genFwdHyp_act_exp hr hk hf (EQ_nonneg n X) (Real.exp R ^ 2) (fun N hN => by
    simp only [hf, actFn, actOp, Option.getD_some]
    exact EQ_le_const (fun N ω i => Ops.Scalar.exp (X N ω i)) (Real.exp R ^ 2) N (fun ω => by
      rcases Nat.eq_zero_or_pos (n N) with h0 | h0
      · simpa [Ops.meanSquare_eq, h0] using sq_nonneg (Real.exp R)
      · exact (act_exp_forward_identity_holds.2.2 (n N) R (X N ω) h0 (hR N hN ω)).2))

/-- sqrt, from claims.ACT_SQRT_FORWARD: ms(sqrt x)² ≤ ms x, so ms(sqrt x) ≤ ms x + 1, given every input entry at least
    m > 0 at every N ≥ 1 (`hm`: assumptions.positive_input_floor, as the engine states; an empty vector has mean
    square 0). -/
theorem genFwdHyp_act_sqrt_of_claim (hr : ∀ a, 0 ≤ r a) [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    {op : OpInfo}
    (hk : op.kind = "act") (hf : op.fn = "sqrt") {p : Option ParamScales} {ctx : Ctx} {rest : List (ℝ → ℝ)}
    (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω n X) (m : ℝ) (hm0 : 0 < m)
    (hm : ∀ N : ℝ, 1 ≤ N → ∀ ω i, m ≤ X N ω i) :
    GenFwdHyp A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => actFn op.fn (X N ω i)) :=
  genFwdHyp_act_bound hr hk (c := ACT_SQRT_FORWARD) rfl (by rw [hf]; rfl) (EQ_nonneg n X) fun hb => by
    obtain ⟨C, hC⟩ := hb (by rw [hf]; decide)
    refine ⟨1 * (C + 1), fun N hN => (?_ : _ ≤ 1 * (EQ Ω n X N + 1)).trans ?_⟩
    · simp only [hf, actFn, actOp, Option.getD_some]
      exact EQ_le_add_const _ X hX 1 1 zero_le_one N (fun ω => by
        rcases Nat.eq_zero_or_pos (n N) with h0 | h0
        · simp only [Ops.meanSquare_eq, h0, Nat.cast_zero, div_zero, zero_add, one_mul, zero_le_one]
        · have h := (act_sqrt_forward_identity_holds.2 (n N) m (X N ω) h0 hm0 (hm N hN ω)).2
          nlinarith [sq_nonneg (Ops.meanSquare (n N) (fun i => Ops.sqrtAct (X N ω i)) - 1),
            Ops.meanSquare_nonneg (n N) (X N ω)])
    · nlinarith [hC N hN]

end TensorEngine.Rules
