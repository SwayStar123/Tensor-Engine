/- Forward per-op hypotheses (`FwdHyp`) discharged from the proven claim identities.

   One semantics for every tensor: along the ray, for each N a probability space Ω N carries the network's
   randomness, a tensor is a random vector X N : Ω N → Fin (n N) → ℝ, and its quantity is the expected mean square
   `EQ Ω n X N = E[ms(X N)]` (the second moment of a typical entry). The ops are the executable `Ops.*` (what
   GraphModel runs). A claim that holds for every input vector (a deterministic identity) holds for every ω and is
   integrated (`E_le`: only the bound side needs to be integrable); a claim about expectations is used as stated.
   What remains as hypotheses are the claim's own hypotheses (independence, orthogonality, bounded scores, ...), the
   integrability of the inputs' mean squares, and the scales of the parameters and sizes. Each theorem produces an
   `FwdHyp` constructor, so it plugs into the graph theorems directly. -/
import TensorEngine.Proofs.RuleCheck.Link2
import TensorEngine.Proofs.RuleCheck.Bridge
import TensorEngine.Proofs.Attention

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

section Semantics

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]

/-- The quantity of a random tensor: its expected mean square, along the ray. -/
noncomputable def EQ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) :
    ℝ → ℝ :=
  fun N => ∫ ω, Ops.meanSquare (n N) (X N ω)

/-- The tensor's mean square is integrable at every N (its quantity is a real expectation). -/
def MsInt (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) : Prop :=
  ∀ N, Integrable (fun ω => Ops.meanSquare (n N) (X N ω))

theorem EQ_nonneg (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) : Nonneg (EQ Ω n X) :=
  fun _ _ => integral_nonneg fun _ => Ops.meanSquare_nonneg _ _

/-- Integrating a pointwise bound: only the bound needs to be integrable. -/
theorem E_le {α : Type} [MeasureSpace α] {f g : α → ℝ} (hf : ∀ ω, 0 ≤ f ω) (hg : Integrable g)
    (h : ∀ ω, f ω ≤ g ω) : ∫ ω, f ω ≤ ∫ ω, g ω :=
  integral_mono_of_nonneg (ae_of_all _ hf) hg (ae_of_all _ h)

/-- A pointwise bound ms(F) ≤ K (ms X + ms Y) gives E ms(F) ≤ K (E ms X + E ms Y). -/
theorem EQ_le_two {n m : ℝ → ℕ} (F : ∀ N, Ω N → Fin (m N) → ℝ) (X Y : ∀ N, Ω N → Fin (n N) → ℝ)
    (hX : MsInt Ω n X) (hY : MsInt Ω n Y) (K : ℝ) (hK : 0 ≤ K)
    (N : ℝ) (h : ∀ ω, Ops.meanSquare (m N) (F N ω) ≤ K * (Ops.meanSquare (n N) (X N ω) + Ops.meanSquare (n N) (Y N ω))) :
    EQ Ω m F N ≤ K * (EQ Ω n X N + EQ Ω n Y N) := by
  unfold EQ
  rw [← integral_add (hX N) (hY N), ← integral_const_mul]
  exact E_le (fun _ => Ops.meanSquare_nonneg _ _) (((hX N).add (hY N)).const_mul K) h

/-- A pointwise bound ms(F) ≤ K ms X gives E ms(F) ≤ K E ms X. -/
theorem EQ_le_one {n m : ℝ → ℕ} (F : ∀ N, Ω N → Fin (m N) → ℝ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (hX : MsInt Ω n X) (K : ℝ) (N : ℝ)
    (h : ∀ ω, Ops.meanSquare (m N) (F N ω) ≤ K * Ops.meanSquare (n N) (X N ω)) : EQ Ω m F N ≤ K * EQ Ω n X N := by
  unfold EQ
  rw [← integral_const_mul]
  exact E_le (fun _ => Ops.meanSquare_nonneg _ _) ((hX N).const_mul K) h

/-- A pointwise identity ms(F) = c ms X gives E ms(F) = c E ms X (no integrability needed). -/
theorem EQ_eq_mul {n m : ℝ → ℕ} (F : ∀ N, Ω N → Fin (m N) → ℝ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (c : ℝ → ℝ)
    (N : ℝ) (h : ∀ ω, Ops.meanSquare (m N) (F N ω) = c N * Ops.meanSquare (n N) (X N ω)) :
    EQ Ω m F N = c N * EQ Ω n X N := by
  unfold EQ
  rw [← integral_const_mul]
  exact integral_congr_ae (ae_of_all _ h)

/-- A pointwise bound ms(F) ≤ c (a constant) gives E ms(F) ≤ c on a probability space. -/
theorem EQ_le_const [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {m : ℝ → ℕ}
    (F : ∀ N, Ω N → Fin (m N) → ℝ) (c : ℝ) (N : ℝ) (h : ∀ ω, Ops.meanSquare (m N) (F N ω) ≤ c) :
    EQ Ω m F N ≤ c := by
  unfold EQ
  calc ∫ ω, Ops.meanSquare (m N) (F N ω) ≤ ∫ _ : Ω N, c :=
        E_le (fun _ => Ops.meanSquare_nonneg _ _) (integrable_const c) h
    _ = c := by simp

end Semantics

/-! Sizes: a count n(N) with n(N) = c N^e for a constant c > 0 (a size growing as a power of N, with any constant
    prefactor, e.g. a fixed input dimension for e = 0); the per-op theorems read sizes as exact powers, and the
    constant is absorbed into the multiplier's quantity or the claim's constant. -/

theorem upper_cmul {q : ℝ → ℝ} {e : Exp} {c : ℝ} (hc : 0 ≤ c) (h : Upper A r q e) :
    Upper A r (fun N => c * q N) e := by
  obtain ⟨C, hC⟩ := h
  exact ⟨c * C, fun N hN => by
    calc c * q N ≤ c * (C * N ^ (2 * val A r e)) := mul_le_mul_of_nonneg_left (hC N hN) hc
      _ = c * C * N ^ (2 * val A r e) := by ring⟩

theorem lower_cmul {q : ℝ → ℝ} {e : Exp} {c : ℝ} (hc : 0 < c) (h : Lower A r q e) :
    Lower A r (fun N => c * q N) e := by
  obtain ⟨c0, hc0, hq⟩ := h
  exact ⟨c * c0, mul_pos hc hc0, fun N hN => by
    calc c * c0 * N ^ (2 * val A r e) = c * (c0 * N ^ (2 * val A r e)) := by ring
      _ ≤ c * q N := mul_le_mul_of_nonneg_left (hq N hN) hc.le⟩

theorem count_pos_c {n : ℝ → ℕ} {e : Exp} {c : ℝ} (hc : 0 < c) (hn : ∀ N : ℝ, 1 ≤ N → (n N : ℝ) = c * N ^ val A r e) :
    ∀ N : ℝ, 1 ≤ N → (0 : ℝ) < n N := fun N hN => by
  rw [hn N hN]; exact mul_pos hc (Real.rpow_pos_of_pos (by linarith) _)

/-- A count c N^e as a quantity of scale e/2 (its square root's exponent). -/
theorem upper_count_c {n : ℝ → ℕ} {e : Exp} {c : ℝ} (hc : 0 ≤ c)
    (hn : ∀ N : ℝ, 1 ≤ N → (n N : ℝ) = c * N ^ val A r e) : Upper A r (fun N => (n N : ℝ)) (e.smul (1 / 2)) :=
  ⟨c, fun N hN => by
    show (n N : ℝ) ≤ _
    rw [hn N hN, val_smul]; push_cast; rw [show 2 * (1 / 2 * val A r e) = val A r e by ring]⟩

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]

/-- A bias (any init), from claims.ADD_BOUND: ms(x + b) ≤ 2 (ms x + ms b) for every x, b (no orthogonality). -/
theorem fwdHyp_bias_of_claim {op : OpInfo} (hk : op.kind = "bias") {σ : Exp} {μ g : Option Exp} {ctx : Ctx}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X B : ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω n X) (hB : MsInt Ω n B)
    (hb : Upper A r (EQ Ω n B) σ) :
    FwdHyp A r op (some ⟨some σ, μ, g⟩) ctx (EQ Ω n X :: rest)
      (EQ Ω n fun N ω i => Ops.biasAdd (X N ω i) (B N ω i)) :=
  FwdHyp.bias hk hb ⟨EQ_nonneg n X, EQ_nonneg n B⟩ 2
    (fun N _ => EQ_le_two _ X B hX hB 2 (by norm_num) N
      (fun ω => add_bound_identity_holds.2.2 (n N) (X N ω) (B N ω)))

/-- A zero-initialised bias at its grown value B (ms B with the grown scale gr), from claims.ADD_BOUND. -/
theorem fwdHyp_biasZero_of_claim {op : OpInfo} (hk : op.kind = "bias") {gr : Exp} {μ : Option Exp} {ctx : Ctx}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X B : ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω n X) (hB : MsInt Ω n B)
    (hb : Upper A r (EQ Ω n B) gr) :
    FwdHyp A r op (some ⟨none, μ, some gr⟩) ctx (EQ Ω n X :: rest)
      (EQ Ω n fun N ω i => Ops.biasAdd (X N ω i) (B N ω i)) :=
  FwdHyp.biasZero hk hb ⟨EQ_nonneg n X, EQ_nonneg n B⟩ 2
    (fun N _ => EQ_le_two _ X B hX hB 2 (by norm_num) N
      (fun ω => add_bound_identity_holds.2.2 (n N) (X N ω) (B N ω)))

/-- A sum of two tensors, from claims.ADD_BOUND (no orthogonality needed for the upper bound). -/
theorem fwdHyp_add_of_claim {op : OpInfo} (hk : op.kind = "add") {p : Option ParamScales} {ctx : Ctx}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X Y : ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω n X) (hY : MsInt Ω n Y) :
    FwdHyp A r op p ctx (EQ Ω n X :: EQ Ω n Y :: rest) (EQ Ω n fun N ω i => Ops.biasAdd (X N ω i) (Y N ω i)) :=
  FwdHyp.add hk ⟨EQ_nonneg n X, EQ_nonneg n Y⟩ 2
    (fun N _ => EQ_le_two _ X Y hX hY 2 (by norm_num) N
      (fun ω => add_bound_identity_holds.2.2 (n N) (X N ω) (Y N ω)))

/-- The mean square of a constant vector is at most the constant's square. -/
theorem meanSquare_const_le (n : ℕ) (c : ℝ) : Ops.meanSquare n (fun _ : Fin n => c) ≤ c ^ 2 := by
  rw [Ops.meanSquare_eq]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  rcases Nat.eq_zero_or_pos n with h0 | h0
  · simp [h0]; positivity
  · rw [mul_div_assoc, mul_comm, div_mul_cancel₀ _ (by exact_mod_cast h0.ne')]

/-- A pointwise bound ms(F) ≤ K (ms X + c) gives E ms(F) ≤ K (E ms X + c) on a probability space. -/
theorem EQ_le_add_const [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {n m : ℝ → ℕ}
    (F : ∀ N, Ω N → Fin (m N) → ℝ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω n X) (K c : ℝ) (hK : 0 ≤ K)
    (N : ℝ) (h : ∀ ω, Ops.meanSquare (m N) (F N ω) ≤ K * (Ops.meanSquare (n N) (X N ω) + c)) :
    EQ Ω m F N ≤ K * (EQ Ω n X N + c) := by
  unfold EQ
  have hc : ∫ _ : Ω N, c = c := by simp
  rw [← hc, ← integral_add (hX N) (integrable_const c), ← integral_const_mul]
  exact E_le (fun _ => Ops.meanSquare_nonneg _ _) (((hX N).add (integrable_const c)).const_mul K) h

/-- An offset by a constant c (`Ops.offsetBy x c = x + c`), from claims.ADD_BOUND with b = c. -/
theorem fwdHyp_offset_of_claim [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {op : OpInfo}
    (hk : op.kind = "offset") {p : Option ParamScales} {ctx : Ctx}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω n X) (c : ℝ) :
    FwdHyp A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => Ops.offsetBy (X N ω i) c) :=
  FwdHyp.offset hk (qc := fun _ => c ^ 2) (upper_one _) ⟨EQ_nonneg n X, fun _ _ => by positivity⟩ 2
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
    FwdHyp A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => Ops.scaleBy (X N ω i) (kf N)) :=
  FwdHyp.scale hk hf hkk ⟨EQ_nonneg n X, fun N _ => sq_nonneg _⟩
    (fun N _ => EQ_eq_mul _ X (fun N => kf N ^ 2) N
      (fun ω => (gain_forward_identity_holds (n N) 0 0 (fun _ => 0) (X N ω)).2.1 (kf N)))

/-- A learned gain with squared entries ≤ hi (hi with the gain's scale σ), from claims.GAIN_FORWARD. -/
theorem fwdHyp_gain_of_claim {op : OpInfo} (hk : op.kind = "gain") {σ : Exp} {μ g : Option Exp} {ctx : Ctx}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω n X)
    (w : ∀ N, Ω N → Fin (n N) → ℝ) (hi : ℝ → ℝ) (hw : ∀ N ω i, w N ω i ^ 2 ≤ hi N) (hhi : Upper A r hi σ)
    (h0 : Nonneg hi) :
    FwdHyp A r op (some ⟨some σ, μ, g⟩) ctx (EQ Ω n X :: rest)
      (EQ Ω n fun N ω i => Ops.gainMul (X N ω i) (w N ω i)) :=
  FwdHyp.gain hk hhi ⟨EQ_nonneg n X, h0⟩ 1 (fun N _ => by
    rw [one_mul, mul_comm]
    exact EQ_le_one _ X hX (hi N) N (fun ω => (gain_forward_identity_holds (n N) 0 (hi N) (w N ω)
      (X N ω)).2.2.2 (hw N ω)) |>.trans_eq (by ring))

/-- The bound R = Σ|x_i| on the entries (a claim's hypothesis "every |x_i| ≤ R" holds with it). -/
theorem abs_le_sum_abs {n : ℕ} (x : Fin n → ℝ) (i : Fin n) : |x i| ≤ ∑ j, |x j| :=
  Finset.single_le_sum (f := fun j => |x j|) (fun _ _ => abs_nonneg _) (Finset.mem_univ i)

/-- ReLU, from claims.ACT_LIPSCHITZ at the base point 0 (relu 0 = 0): ms(relu x) ≤ ms x for every input. -/
theorem fwdHyp_act_relu_of_claim {op : OpInfo} (hk : op.kind = "act") (hf : op.fn = "relu")
    {p : Option ParamScales} {ctx : Ctx} {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (hX : MsInt Ω n X) :
    FwdHyp A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => Ops.relu (X N ω i)) :=
  FwdHyp.actRelu hk hf (EQ_nonneg n X) 1 (fun N _ => EQ_le_one _ X hX 1 N (fun ω => by
    have h := (act_lipschitz_identity_holds (n N) 0 (X N ω)).1
    simpa [Ops.relu] using h))

/-- tanh, from claims.ACT_BOUNDED_FORWARD: ms(tanh x) ≤ ms x for every input. -/
theorem fwdHyp_act_tanh_of_claim {op : OpInfo} (hk : op.kind = "act") (hf : op.fn = "tanh")
    {p : Option ParamScales} {ctx : Ctx} {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (hX : MsInt Ω n X) :
    FwdHyp A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => Ops.tanhAct (X N ω i)) :=
  FwdHyp.actBounded hk (Or.inl hf) (EQ_nonneg n X) 1 (fun N _ => EQ_le_one _ X hX 1 N (fun ω => by
    rw [one_mul]
    exact (act_bounded_forward_identity_holds.2.2.2 (n N) _ (X N ω) (abs_le_sum_abs (X N ω))).1))

/-- SiLU, from claims.ACT_BOUNDED_FORWARD: ms(silu x) ≤ ms x for every input. -/
theorem fwdHyp_act_silu_of_claim {op : OpInfo} (hk : op.kind = "act") (hf : op.fn = "silu")
    {p : Option ParamScales} {ctx : Ctx} {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (hX : MsInt Ω n X) :
    FwdHyp A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => Ops.silu (X N ω i)) :=
  FwdHyp.actBounded hk (Or.inr (Or.inl hf)) (EQ_nonneg n X) 1 (fun N _ => EQ_le_one _ X hX 1 N (fun ω => by
    rw [one_mul]
    exact (act_bounded_forward_identity_holds.2.2.2 (n N) _ (X N ω) (abs_le_sum_abs (X N ω))).2.2.2.1))

/-- The sigmoid, from claims.ACT_SIGMOID_FORWARD: ms(σ(x)) ≤ 1 (an empty vector has mean square 0). -/
theorem fwdHyp_act_sigmoid_of_claim [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {op : OpInfo}
    (hk : op.kind = "act") (hf : op.fn = "sigmoid") {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) :
    FwdHyp A r op p ctx (qx :: rest) (EQ Ω n fun N ω i => Ops.sigmoid (X N ω i)) :=
  FwdHyp.actSigmoid hk hf 1 (fun N _ => EQ_le_const _ 1 N (fun ω => by
    rcases Nat.eq_zero_or_pos (n N) with h0 | h0
    · rw [Ops.meanSquare_eq]; simp [h0]
    · exact (act_sigmoid_forward_identity_holds.2 (n N) _ (X N ω) h0 (abs_le_sum_abs (X N ω))).2))

/-- An RMS norm with a uniform gain g (any input), from claims.RMS_NORM_OUTPUT: ms ≤ g². -/
theorem fwdHyp_normRms_of_claim [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {op : OpInfo}
    (hk : op.kind = "norm") (hl : op.normKind ≠ "l2") {σ : Exp} {μ g : Option Exp} {ctx : Ctx} {qx : ℝ → ℝ}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (eps gv : ℝ → ℝ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (heps : ∀ N, 0 ≤ eps N)
    (hg : Upper A r (fun N => gv N ^ 2) σ) :
    FwdHyp A r op (some ⟨some σ, μ, g⟩) ctx (qx :: rest)
      (EQ Ω n fun N ω => Ops.rmsnormGain (eps N) (fun _ => gv N) (X N ω)) :=
  FwdHyp.normRms hk hl hg (fun N _ => sq_nonneg _) 1 (fun N _ => by
    rw [one_mul]
    exact EQ_le_const _ _ N (fun ω => (rms_norm_output_identity_holds (n N) (eps N) (gv N) (X N ω)
      (heps N)).2))

/-- An RMS norm without a gain, from claims.RMS_NORM_OUTPUT with g = 1: ms ≤ 1. -/
theorem fwdHyp_normRmsNoGain_of_claim [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {op : OpInfo}
    (hk : op.kind = "norm") (hl : op.normKind ≠ "l2") {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} (n : ℝ → ℕ)
    (eps : ℝ → ℝ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (heps : ∀ N, 0 ≤ eps N) :
    FwdHyp A r op none ctx (qx :: rest) (EQ Ω n fun N ω => Ops.rmsnorm (eps N) (X N ω)) :=
  FwdHyp.normRmsNoGain hk hl 1 (fun N _ => EQ_le_const _ 1 N (fun ω => by
    have h := (rms_norm_output_identity_holds (n N) (eps N) 1 (X N ω) (heps N)).2
    have he : Ops.rmsnormGain (eps N) (fun _ => (1 : ℝ)) (X N ω) = Ops.rmsnorm (eps N) (X N ω) := by
      funext i; simp [Ops.rmsnormGain]
    rw [he] at h
    simpa using h))

/-- A unit-L2 norm with a uniform gain g over D = c N^o entries (c > 0), from claims.L2_NORM_OUTPUT: ms · D ≤ g². -/
theorem fwdHyp_normL2_of_claim [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {op : OpInfo}
    (hk : op.kind = "norm") (hl : op.normKind = "l2") {o σ : Exp} (ho : op.over = some o) {μ g : Option Exp}
    {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (eps gv : ℝ → ℝ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (heps : ∀ N, 0 ≤ eps N) (cn : ℝ) (hcn : 0 < cn) (hn : ∀ N : ℝ, 1 ≤ N → (n N : ℝ) = cn * N ^ val A r o)
    (hg : Upper A r (fun N => gv N ^ 2) σ) :
    FwdHyp A r op (some ⟨some σ, μ, g⟩) ctx (qx :: rest)
      (EQ Ω n fun N ω => Ops.l2normGain (eps N) (fun _ => gv N) (X N ω)) :=
  FwdHyp.normL2 hk hl ho hg (n := fun N => N ^ val A r o) (fun N _ => rfl) (fun N _ => sq_nonneg _) (1 / cn)
    (fun N hN => by
    have hpos : (0 : ℝ) < n N := count_pos_c hcn hn N hN
    have hP : (0 : ℝ) < N ^ val A r o := Real.rpow_pos_of_pos (by linarith) _
    have h1 : EQ Ω n (fun N ω => Ops.l2normGain (eps N) (fun _ => gv N) (X N ω)) N ≤ gv N ^ 2 / n N :=
      EQ_le_const _ _ N (fun ω => by
        obtain ⟨heq, hle, hms⟩ := l2_norm_output_identity_holds (n N) (eps N) (gv N) (X N ω) (heps N)
        rw [hms, ← heq]
        exact div_le_div_of_nonneg_right hle hpos.le)
    rw [hn N hN] at h1
    rw [show 1 / cn * gv N ^ 2 = gv N ^ 2 / (cn * N ^ val A r o) * N ^ val A r o by field_simp]
    exact mul_le_mul_of_nonneg_right h1 hP.le)

/-- A unit-L2 norm without a gain, from claims.L2_NORM_OUTPUT with g = 1. -/
theorem fwdHyp_normL2NoGain_of_claim [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {op : OpInfo}
    (hk : op.kind = "norm") (hl : op.normKind = "l2") {o : Exp} (ho : op.over = some o) {ctx : Ctx} {qx : ℝ → ℝ}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (eps : ℝ → ℝ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (heps : ∀ N, 0 ≤ eps N)
    (cn : ℝ) (hcn : 0 < cn) (hn : ∀ N : ℝ, 1 ≤ N → (n N : ℝ) = cn * N ^ val A r o) :
    FwdHyp A r op none ctx (qx :: rest) (EQ Ω n fun N ω => Ops.l2norm (eps N) (X N ω)) :=
  FwdHyp.normL2NoGain hk hl ho (n := fun N => N ^ val A r o) (fun N _ => rfl) (1 / cn) (fun N hN => by
    have hpos : (0 : ℝ) < n N := count_pos_c hcn hn N hN
    have hP : (0 : ℝ) < N ^ val A r o := Real.rpow_pos_of_pos (by linarith) _
    have h1 : EQ Ω n (fun N ω => Ops.l2norm (eps N) (X N ω)) N ≤ 1 / n N := EQ_le_const _ _ N (fun ω => by
      obtain ⟨heq, hle, hms⟩ := l2_norm_output_identity_holds (n N) (eps N) 1 (X N ω) (heps N)
      have he : Ops.l2normGain (eps N) (fun _ => (1 : ℝ)) (X N ω) = Ops.l2norm (eps N) (X N ω) := by
        funext i; simp [Ops.l2normGain]
      rw [he] at heq hle hms
      rw [hms, ← heq]
      simpa using div_le_div_of_nonneg_right hle hpos.le)
    rw [hn N hN] at h1
    rw [show 1 / cn = 1 / (cn * N ^ val A r o) * N ^ val A r o by field_simp]
    exact mul_le_mul_of_nonneg_right h1 hP.le)

/-- A reshape / permutation of the entries (a bijection σ), from claims.RESHAPE_FORWARD: the same mean square. -/
theorem fwdHyp_reshape_of_claim {op : OpInfo} (hk : op.kind = "reshape") {p : Option ParamScales} {ctx : Ctx}
    {rest : List (ℝ → ℝ)} (m n : ℝ → ℕ) (σ : ∀ N, Fin (m N) → Fin (n N)) (hσ : ∀ N, Function.Bijective (σ N))
    (X : ∀ N, Ω N → Fin (n N) → ℝ) :
    FwdHyp A r op p ctx (EQ Ω n X :: rest) (EQ Ω m fun N ω => Ops.reindex (σ N) (X N ω)) :=
  FwdHyp.reshape hk (EQ_nonneg n X) 1 (fun N _ => le_of_eq (EQ_eq_mul _ X (fun _ => 1) N (fun ω => by
    rw [one_mul]; exact (reshape_forward_identity_holds (m N) (n N) (σ N) (X N ω)).2 (hσ N))))

/-- A broadcast into K ≥ 1 copies, from claims.EXPAND_FORWARD: the copies' mean square is the input's. -/
theorem fwdHyp_expand_of_claim {op : OpInfo} (hk : op.kind = "expand") {p : Option ParamScales} {ctx : Ctx}
    {rest : List (ℝ → ℝ)} (n K : ℝ → ℕ) (hK : ∀ N, 0 < K N) (X : ∀ N, Ω N → Fin (n N) → ℝ) :
    FwdHyp A r op p ctx (EQ Ω n X :: rest)
      (fun N => ∫ ω, (∑ j, ∑ c, (Ops.expandCopies (K N) (X N ω) j c) ^ 2) / ((n N : ℝ) * K N)) :=
  FwdHyp.expand hk (EQ_nonneg n X) (fun N _ => integral_congr_ae (ae_of_all _ fun ω =>
    (expand_forward_identity_holds (n N) (K N) (X N ω)).2 (hK N)))

/-- RoPE at any position, from claims.ROPE_ROTATION: a rotation of each pair keeps the mean square. -/
theorem fwdHyp_rope_of_claim {op : OpInfo} (hk : op.kind = "rope") {p : Option ParamScales} {ctx : Ctx}
    {rest : List (ℝ → ℝ)} (h : ℝ → ℕ) (base : ℝ) (t : ℝ → ℕ) (X : ∀ N, Ω N → Fin (h N + h N) → ℝ) :
    FwdHyp A r op p ctx (EQ Ω (fun N => h N + h N) X :: rest)
      (EQ Ω (fun N => h N + h N) fun N ω => Ops.rope base (t N) (h N) (X N ω)) :=
  FwdHyp.rope hk (EQ_nonneg _ X) (fun N _ => by
    have := EQ_eq_mul (Ω := Ω) (n := fun N => h N + h N) (m := fun N => h N + h N)
      (fun N ω => Ops.rope base (t N) (h N) (X N ω)) X (fun _ => 1) N (fun ω => by
        rw [one_mul, Ops.meanSquare_eq, Ops.meanSquare_eq,
          (rope_rotation_identity_holds base (t N) (h N) (X N ω) 0).1])
    rw [this, one_mul])

/-- A normalised residual (nGPT), from claims.NORMALIZED_RESIDUAL_FORWARD: the output's mean square is ≤ 1. -/
theorem fwdHyp_residualNormalized_of_claim [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {op : OpInfo}
    (hk : op.kind = "residual") (hn : op.normalized = true) {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (eps kf : ℝ → ℝ) (heps : ∀ N, 0 ≤ eps N)
    (step X B : ∀ N, Ω N → Fin (n N) → ℝ) :
    FwdHyp A r op p ctx (qx :: rest)
      (EQ Ω n fun N ω => Ops.normResidual (eps N) (kf N) (step N ω) (X N ω) (B N ω)) :=
  FwdHyp.residualNormalized hk hn 1 (fun N _ => by
    exact EQ_le_const _ 1 N (fun ω =>
      (normalized_residual_forward_identity_holds (n N) (eps N) (kf N) (step N ω) (X N ω) (B N ω) (heps N)).2.2))

/-- A learned lerp with weight entries w_i² ≤ wb (wb with the weight's scale), from claims.LERP_FORWARD (its
    entrywise bound): ms(lerp(a, b, w)) ≤ 3 (ms a + wb ms b + wb ms a). -/
theorem fwdHyp_lerp_of_claim {op : OpInfo} (hk : op.kind = "lerp") {σ : Exp} {μ g : Option Exp} {ctx : Ctx}
    {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X Y w : ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω n X) (hY : MsInt Ω n Y)
    (wb : ℝ → ℝ) (hw : ∀ N ω i, w N ω i ^ 2 ≤ wb N) (hwb : Upper A r wb σ) (hwb0 : Nonneg wb) :
    FwdHyp A r op (some ⟨some σ, μ, g⟩) ctx (EQ Ω n X :: EQ Ω n Y :: rest)
      (EQ Ω n fun N ω i => Ops.lerpMix (X N ω i) (Y N ω i) (w N ω i)) := by
  refine FwdHyp.lerp hk hwb ⟨EQ_nonneg n X, EQ_nonneg n Y, hwb0⟩ 3 (fun N hN => ?_)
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
    (hk : op.kind = "mul") {p : Option ParamScales} {ctx : Ctx} {rest : List (ℝ → ℝ)} (n : ℝ → ℕ)
    (X Y : ∀ N, Ω N → Fin (n N) → ℝ) (sa sb : ℝ → ℝ) (hX2 : ∀ N i, MemLp (fun ω => X N ω i) 2)
    (hY2 : ∀ N i, MemLp (fun ω => Y N ω i) 2) (hind : ∀ N i, IndepFun (fun ω => X N ω i) (fun ω => Y N ω i))
    (hsa : ∀ N i, ∫ ω, (X N ω i) ^ 2 = sa N) (hsb : ∀ N i, ∫ ω, (Y N ω i) ^ 2 = sb N) (hpos : ∀ N, 0 < n N) :
    FwdHyp A r op p ctx (sa :: sb :: rest) (EQ Ω n fun N ω i => Ops.mulElem (X N ω i) (Y N ω i)) := by
  refine FwdHyp.mul hk ⟨fun N _ => (hsa N ⟨0, hpos N⟩) ▸ integral_nonneg fun _ => sq_nonneg _,
    fun N _ => (hsb N ⟨0, hpos N⟩) ▸ integral_nonneg fun _ => sq_nonneg _⟩ (fun N _ => ?_)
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

/-- Exact GELU, from claims.ACT_BOUNDED_FORWARD: ms(gelu x) ≤ ms x for every input. -/
theorem fwdHyp_act_gelu_of_claim {op : OpInfo} (hk : op.kind = "act") (hf : op.fn = "gelu")
    {p : Option ParamScales} {ctx : Ctx} {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (hX : MsInt Ω n X) :
    FwdHyp A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => Ops.gelu (X N ω i)) :=
  FwdHyp.actBounded hk (Or.inr (Or.inr hf)) (EQ_nonneg n X) 1 (fun N _ => EQ_le_one _ X hX 1 N (fun ω => by
    rw [one_mul]
    exact (act_bounded_forward_identity_holds.2.2.2 (n N) _ (X N ω) (abs_le_sum_abs (X N ω))).2.2.2.2.2.1))

end TensorEngine.Rules
