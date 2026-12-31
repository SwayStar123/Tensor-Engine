/- Delta per-op hypotheses (`DeltaHyp`) discharged from the proven claim identities, for the elementwise and
   structural ops. Semantics (Link3.lean): a tensor X with a change D c in each channel c (shared, local, prop,
   prop_grown) has the change quantities `CQ Ω n X D = (E ms X, E ms D_shared, E ms D_local, E ms D_prop,
   E ms D_prop_grown)`; an op's change in channel c
   is the change of the executed op when its inputs move by their channel-c changes (and, in the shared channel only,
   its parameter by its step). The claim gives the per-channel bound for every draw; it is integrated. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Attention
import TensorEngine.Proofs.RuleCheck.Link5Claims
import TensorEngine.Proofs.RuleCheck.Link5Rule

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

section Defs

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]

end Defs

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]

/-- A sum, from claims.ADD_BOUND: the change of x + y in channel c is dx_c + dy_c, ms ≤ 2 (ms dx_c + ms dy_c). -/
theorem deltaHyp_add_of_claim {op : OpInfo} (hk : op.kind = "add") {p : Option ParamScales} {ctx : Ctx}
    {rest : List ChangeQ} (n : ℝ → ℕ) (X Y : ∀ N, Ω N → Fin (n N) → ℝ) (DX DY : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ)
    (hDX : ∀ c, MsInt Ω n (DX c)) (hDY : ∀ c, MsInt Ω n (DY c)) (fz : ℝ → ℝ) :
    DeltaHyp A r op p ctx (CQ Ω n X DX :: CQ Ω n Y DY :: rest)
      (CQ Ω n (fun N ω i => Ops.biasAdd (X N ω i) (Y N ω i)) fun c N ω i =>
        Ops.biasAdd (X N ω i + DX c N ω i) (Y N ω i + DY c N ω i) - Ops.biasAdd (X N ω i) (Y N ω i)) :=
  DeltaHyp.add hk (fun c => ⟨CQ_nonneg n X DX c, CQ_nonneg n Y DY c⟩) 2 (fun c N _ => by
    simp only [chq_CQ]
    exact EQ_le_two _ (DX c) (DY c) (hDX c) (hDY c) 2 (by norm_num) N (fun ω => by
      have h := add_bound_identity_holds.2.2 (n N) (DX c N ω) (DY c N ω)
      have he : (fun i => Ops.biasAdd (X N ω i + DX c N ω i) (Y N ω i + DY c N ω i) - Ops.biasAdd (X N ω i) (Y N ω i))
          = fun i => Ops.biasAdd (DX c N ω i) (DY c N ω i) := by
        funext i; simp [Ops.biasAdd]; ring
      rw [he]; exact h))

/-- A bias with step ΔB (shared channel only; `hmu`: its expected mean square has the step's scale, or vanishes
    when there is none), from claims.ADD_BOUND. -/
theorem deltaHyp_bias_of_claim {op : OpInfo} (hk : op.kind = "bias") {σ mu gr : Option Exp} {ctx : Ctx}
    {rest : List ChangeQ} (n : ℝ → ℕ) (X B ΔB : ∀ N, Ω N → Fin (n N) → ℝ) (DX : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ)
    (hDX : ∀ c, MsInt Ω n (DX c)) (hΔB : MsInt Ω n ΔB) (hmu : OptScale A r (EQ Ω n ΔB) mu) :
    DeltaHyp A r op (some ⟨σ, mu, gr⟩) ctx (CQ Ω n X DX :: rest)
      (CQ Ω n (fun N ω i => Ops.biasAdd (X N ω i) (B N ω i)) fun c N ω i =>
        Ops.biasAdd (X N ω i + DX c N ω i) (B N ω i + stepIn ΔB c N ω i) - Ops.biasAdd (X N ω i) (B N ω i)) := by
  have hstep : ∀ c, MsInt Ω n (stepIn ΔB c) := fun c => by
    match c with
    | 0 => exact hΔB
    | 1 => exact fun N => by simp [stepIn, Ops.meanSquare_eq]
    | 2 => exact fun N => by simp [stepIn, Ops.meanSquare_eq]
    | 3 => exact fun N => by simp [stepIn, Ops.meanSquare_eq]
  refine DeltaHyp.bias hk hmu (fun c => CQ_nonneg n X DX c) (EQ_nonneg n ΔB) 2 (fun c N _ => ?_)
  simp only [chq_CQ, ← EQ_stepIn]
  exact EQ_le_two _ (DX c) (stepIn ΔB c) (hDX c) (hstep c) 2 (by norm_num) N (fun ω => by
    have h := add_bound_identity_holds.2.2 (n N) (DX c N ω) (stepIn ΔB c N ω)
    have he : (fun i => Ops.biasAdd (X N ω i + DX c N ω i) (B N ω i + stepIn ΔB c N ω i)
          - Ops.biasAdd (X N ω i) (B N ω i)) = fun i => Ops.biasAdd (DX c N ω i) (stepIn ΔB c N ω i) := by
      funext i; simp [Ops.biasAdd]; ring
    rw [he]; exact h)

/-- A reshape (a bijection σ of the entries), from claims.RESHAPE_FORWARD: the change is the reindexed change, with
    the same mean square. -/
theorem deltaHyp_reshape_of_claim {op : OpInfo} (hk : op.kind = "reshape") {p : Option ParamScales} {ctx : Ctx}
    {rest : List ChangeQ} (m n : ℝ → ℕ) (σ : ∀ N, Fin (m N) → Fin (n N)) (hσ : ∀ N, Function.Bijective (σ N))
    (X : ∀ N, Ω N → Fin (n N) → ℝ) (DX : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ) :
    DeltaHyp A r op p ctx (CQ Ω n X DX :: rest)
      (CQ Ω m (fun N ω => Ops.reindex (σ N) (X N ω)) fun c N ω =>
        Ops.reindex (σ N) (fun i => X N ω i + DX c N ω i) - Ops.reindex (σ N) (X N ω)) :=
  DeltaHyp.passthrough (Or.inl hk) (fun c => CQ_nonneg n X DX c) 1 (fun c N _ => by
    simp only [chq_CQ]
    refine le_of_eq (EQ_eq_mul _ (DX c) (fun _ => 1) N (fun ω => ?_))
    have he : Ops.reindex (σ N) (fun i => X N ω i + DX c N ω i) - Ops.reindex (σ N) (X N ω)
        = Ops.reindex (σ N) (DX c N ω) := by
      funext i; simp [Ops.reindex]
    rw [he, one_mul]
    exact reshape_forward_identity_holds (m N) (n N) (σ N) (DX c N ω) (hσ N))

/-- RoPE: linear, so the change is the rotated change (claims.ROPE_ROTATION), with the same mean square. -/
theorem deltaHyp_rope_of_claim {op : OpInfo} (hk : op.kind = "rope") {p : Option ParamScales} {ctx : Ctx}
    {rest : List ChangeQ} (h : ℝ → ℕ) (freq : ∀ N, Fin (h N) → ℝ) (scale : ℝ → ℝ) (inverse : ℝ → Bool)
    (t : ℝ → ℕ) (X : ∀ N, Ω N → Fin (h N + h N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (h N + h N) → ℝ) :
    DeltaHyp A r op p ctx (CQ Ω (fun N => h N + h N) X DX :: rest)
      (CQ Ω (fun N => h N + h N) (fun N ω => Ops.ropeFreq (freq N) (scale N) (inverse N) (t N) (X N ω)) fun c N ω =>
        Ops.ropeFreq (freq N) (scale N) (inverse N) (t N) (fun j => X N ω j + DX c N ω j) -
          Ops.ropeFreq (freq N) (scale N) (inverse N) (t N) (X N ω)) :=
  DeltaHyp.passthrough (Or.inr (Or.inr (Or.inl hk))) (fun c => CQ_nonneg _ X DX c) 1 (fun c N _ => by
    simp only [chq_CQ]
    refine le_of_eq (EQ_eq_mul (n := fun N => h N + h N) (m := fun N => h N + h N) _ (DX c) (fun _ => 1) N
      (fun ω => ?_))
    have he : Ops.ropeFreq (freq N) (scale N) (inverse N) (t N) (fun j => X N ω j + DX c N ω j) -
        Ops.ropeFreq (freq N) (scale N) (inverse N) (t N) (X N ω)
        = Ops.ropeFreq (freq N) (scale N) (inverse N) (t N) (DX c N ω) := by
      funext j; simp only [Pi.sub_apply]
      exact (rope_rotation_identity_holds (h N) (freq N) (scale N) (inverse N) (t N) (X N ω) (DX c N ω)).2 j
    rw [he, one_mul, Ops.meanSquare_eq, Ops.meanSquare_eq,
      (rope_rotation_identity_holds (h N) (freq N) (scale N) (inverse N) (t N) (DX c N ω) 0).1])

/-- A fixed multiplier: its change is the scaled change, ms = k² ms (claims.GAIN_FORWARD). -/
theorem deltaHyp_scale_of_claim {op : OpInfo} (hk : op.kind = "scale") {p : Option ParamScales} {ctx : Ctx} {k : Exp}
    (hf : ctx.factor = some k) {rest : List ChangeQ} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ) (kf : ℝ → ℝ) (hkk : Upper A r (fun N => kf N ^ 2) k) :
    DeltaHyp A r op p ctx (CQ Ω n X DX :: rest)
      (CQ Ω n (fun N ω i => Ops.scaleBy (X N ω i) (kf N)) fun c N ω i =>
        Ops.scaleBy (X N ω i + DX c N ω i) (kf N) - Ops.scaleBy (X N ω i) (kf N)) :=
  DeltaHyp.scale hk hf hkk ⟨fun N _ => sq_nonneg _, fun c => CQ_nonneg n X DX c⟩ 1 (fun c N _ => by
    simp only [chq_CQ, one_mul]
    refine le_of_eq ?_
    refine EQ_eq_mul _ (DX c) (fun N => kf N ^ 2) N (fun ω => ?_)
    have he : (fun i => Ops.scaleBy (X N ω i + DX c N ω i) (kf N) - Ops.scaleBy (X N ω i) (kf N))
        = fun i => Ops.scaleBy (DX c N ω i) (kf N) := by
      funext i; simp [Ops.scaleBy]; ring
    rw [he]
    exact (gain_forward_identity_holds (n N) 0 0 (fun _ => 0) (DX c N ω)).2.1 (kf N))

/-- An activation claims.ACT_LIPSCHITZ covers: its change in each channel. -/
theorem deltaHyp_act_of_claim {op : OpInfo} (hk : op.kind = "act")
    (hf : op.fn = "silu" ∨ op.fn = "gelu" ∨ op.fn = "identity" ∨ op.fn = "relu6" ∨ op.fn = "hardsigmoid" ∨
      op.fn = "hardswish" ∨ op.fn = "gelu_tanh" ∨ op.fn = "sin" ∨ op.fn = "bounded_decay" ∨ op.fn = "abs")
    {p : Option ParamScales} {ctx : Ctx} {rest : List ChangeQ} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ) (hDX : ∀ c, MsInt Ω n (DX c)) :
    DeltaHyp A r op p ctx (CQ Ω n X DX :: rest)
      (CQ Ω n (fun N ω i => actFn op.fn (X N ω i)) fun c N ω i =>
        actFn op.fn (X N ω i + DX c N ω i) - actFn op.fn (X N ω i)) :=
  DeltaHyp.act hk (fun c => CQ_nonneg n X DX c) ((7 / 4) ^ 2) (fun c N _ => by
    simp only [chq_CQ]
    exact EQ_le_one _ (DX c) (hDX c) ((7 / 4) ^ 2) N (fun ω => act_change_le op.fn hf (n N) (X N ω) (DX c N ω)))

/-- ReLU, from claims.ACT_RELU_CHANGE (its upper side, no premise): its change in each channel. -/
theorem deltaHyp_act_relu_of_claim {op : OpInfo} (hk : op.kind = "act") (hf : op.fn = "relu")
    {p : Option ParamScales} {ctx : Ctx} {rest : List ChangeQ} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ) (hDX : ∀ c, MsInt Ω n (DX c)) :
    DeltaHyp A r op p ctx (CQ Ω n X DX :: rest)
      (CQ Ω n (fun N ω i => actFn op.fn (X N ω i)) fun c N ω i =>
        actFn op.fn (X N ω i + DX c N ω i) - actFn op.fn (X N ω i)) := by
  have e : actFn op.fn = Ops.relu := by rw [hf]; unfold actFn; simp
  refine DeltaHyp.act hk (fun c => CQ_nonneg n X DX c) 1 (fun c N _ => ?_)
  simp only [chq_CQ]
  refine EQ_le_one _ (DX c) (hDX c) 1 N (fun ω => ?_)
  have h := (act_relu_change_identity_holds.2.2.2.2 (n N) (X N ω) (DX c N ω)).2.2
  rw [e]
  rwa [one_pow] at h

/-- tanh or sigmoid, from claims.ACT_SATURATING_CHANGE (its upper side, no premise): its change in each channel. -/
theorem deltaHyp_act_saturating_of_claim {op : OpInfo} (hk : op.kind = "act")
    (hf : op.fn = "tanh" ∨ op.fn = "sigmoid")
    {p : Option ParamScales} {ctx : Ctx} {rest : List ChangeQ} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ) (hDX : ∀ c, MsInt Ω n (DX c)) :
    DeltaHyp A r op p ctx (CQ Ω n X DX :: rest)
      (CQ Ω n (fun N ω i => actFn op.fn (X N ω i)) fun c N ω i =>
        actFn op.fn (X N ω i + DX c N ω i) - actFn op.fn (X N ω i)) :=
  DeltaHyp.act hk (fun c => CQ_nonneg n X DX c) 1 (fun c N _ => by
    simp only [chq_CQ]
    exact EQ_le_one _ (DX c) (hDX c) 1 N (fun ω => act_saturating_change_le op.fn hf (n N) (X N ω) (DX c N ω)))

/-- An activation claims.ACT_SOFTPLUS_LIPSCHITZ covers: its change in each channel, given that the expected fraction
    of entries straddling torch's threshold 20 is at most `K` times the change's expected mean square (`hs`:
    assumptions.SOFTPLUS_RARE_STRADDLE, as the engine states). -/
theorem deltaHyp_act_softplus_of_claim {op : OpInfo} (hk : op.kind = "act")
    (hf : op.fn = "softplus" ∨ op.fn = "sqrt_softplus")
    {p : Option ParamScales} {ctx : Ctx} {rest : List ChangeQ} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ) (hDX : ∀ c, MsInt Ω n (DX c)) (K : ℝ)
    (hsI : ∀ c, MsInt Ω n fun N ω i => if (X N ω i ≤ 20 ↔ X N ω i + DX c N ω i ≤ 20) then (0 : ℝ) else 1)
    (hs : ∀ c (N : ℝ), 1 ≤ N →
      EQ Ω n (fun N ω i => if (X N ω i ≤ 20 ↔ X N ω i + DX c N ω i ≤ 20) then (0 : ℝ) else 1) N
        ≤ K * EQ Ω n (DX c) N) :
    DeltaHyp A r op p ctx (CQ Ω n X DX :: rest)
      (CQ Ω n (fun N ω i => actFn op.fn (X N ω i)) fun c N ω i =>
        actFn op.fn (X N ω i + DX c N ω i) - actFn op.fn (X N ω i)) :=
  DeltaHyp.act hk (fun c => CQ_nonneg n X DX c) (2 * (1 + K)) (fun c N hN => by
    simp only [chq_CQ]
    have h := EQ_le_two (m := n) (fun N ω i => actFn op.fn (X N ω i + DX c N ω i) - actFn op.fn (X N ω i)) (DX c) _
      (hDX c) (hsI c) 2 (by norm_num) N fun ω =>
      act_softplus_change_le op.fn hf (n N) (X N ω) (DX c N ω)
    nlinarith [hs c N hN])

/-- exp, from claims.ACT_EXP_LIPSCHITZ: its change in each channel, given every input entry and its changed value in
    [-R, R] at every N ≥ 1 (`hR`: assumptions.bounded_input_range, as the engine states). -/
theorem deltaHyp_act_exp_of_claim {op : OpInfo} (hk : op.kind = "act") (hf : op.fn = "exp")
    {p : Option ParamScales} {ctx : Ctx} {rest : List ChangeQ} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ) (hDX : ∀ c, MsInt Ω n (DX c)) (R : ℝ)
    (hR : ∀ c (N : ℝ), 1 ≤ N → ∀ ω i, |X N ω i| ≤ R ∧ |X N ω i + DX c N ω i| ≤ R) :
    DeltaHyp A r op p ctx (CQ Ω n X DX :: rest)
      (CQ Ω n (fun N ω i => actFn op.fn (X N ω i)) fun c N ω i =>
        actFn op.fn (X N ω i + DX c N ω i) - actFn op.fn (X N ω i)) :=
  DeltaHyp.act hk (fun c => CQ_nonneg n X DX c) (Real.exp R ^ 2) (fun c N hN => by
    simp only [chq_CQ, hf, actFn, actOp, Option.getD_some]
    exact EQ_le_one _ (DX c) (hDX c) (Real.exp R ^ 2) N (fun ω => by
      simpa only [Ops.exp_real] using
        (act_exp_lipschitz_identity_holds (n N) R (X N ω) (DX c N ω) (fun i => hR c N hN ω i)).2))

/-- sqrt, from claims.ACT_SQRT_LIPSCHITZ: its change in each channel, given every input entry and its changed value at
    least m > 0 at every N ≥ 1 (`hm`: assumptions.positive_input_floor, as the engine states). -/
theorem deltaHyp_act_sqrt_of_claim {op : OpInfo} (hk : op.kind = "act") (hf : op.fn = "sqrt")
    {p : Option ParamScales} {ctx : Ctx} {rest : List ChangeQ} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ) (hDX : ∀ c, MsInt Ω n (DX c)) (m : ℝ) (hm0 : 0 < m)
    (hm : ∀ c (N : ℝ), 1 ≤ N → ∀ ω i, m ≤ X N ω i ∧ m ≤ X N ω i + DX c N ω i) :
    DeltaHyp A r op p ctx (CQ Ω n X DX :: rest)
      (CQ Ω n (fun N ω i => actFn op.fn (X N ω i)) fun c N ω i =>
        actFn op.fn (X N ω i + DX c N ω i) - actFn op.fn (X N ω i)) :=
  DeltaHyp.act hk (fun c => CQ_nonneg n X DX c) (1 / (4 * m)) (fun c N hN => by
    simp only [chq_CQ, hf, actFn, actOp, Option.getD_some]
    exact EQ_le_one _ (DX c) (hDX c) (1 / (4 * m)) N (fun ω =>
      act_sqrt_lipschitz_identity_holds (n N) m (X N ω) (DX c N ω) hm0 (fun i => hm c N hN ω i)))

end TensorEngine.Rules
