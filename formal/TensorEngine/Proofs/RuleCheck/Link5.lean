/- Delta per-op hypotheses (`DeltaHyp`) discharged from the proven claim identities, for the elementwise and
   structural ops. Semantics (Link3.lean): a tensor X with a change D c in each channel c (shared, local, prop) has
   the change quantities `CQ Ω n X D = (E ms X, E ms D_shared, E ms D_local, E ms D_prop)`; an op's change in channel c
   is the change of the executed op when its inputs move by their channel-c changes (and, in the shared channel only,
   its parameter by its step). The claim gives the per-channel bound for every draw; it is integrated. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleCheck.Link4
import TensorEngine.Proofs.RuleCheck.ChannelBridge

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

section Defs

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]

/-- The change quantities of a random tensor X with channel changes D: forward E ms X, then E ms D c per channel. -/
noncomputable def CQ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (D : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) : ChangeQ :=
  (EQ Ω n X, EQ Ω n (D 0), EQ Ω n (D 1), EQ Ω n (D 2))

theorem chq_CQ (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (D : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) (c : Fin 3) :
    chq (CQ Ω n X D) c = EQ Ω n (D c) := by
  match c with
  | 0 => rfl
  | 1 => rfl
  | 2 => rfl

theorem CQ_fst (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (D : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) :
    (CQ Ω n X D).1 = EQ Ω n X := rfl

theorem CQ_nonneg (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (D : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) (c : Fin 3) :
    Nonneg (chq (CQ Ω n X D) c) := by
  rw [chq_CQ]; exact EQ_nonneg n (D c)

/-- The parameter's step in channel c: the step in the shared channel, none (zero) in the others. -/
def stepIn {β : Type} [Zero β] (step : β) : Fin 3 → β
  | 0 => step
  | _ => 0

theorem EQ_zero (n : ℝ → ℕ) : EQ Ω n (fun _ _ _ => (0 : ℝ)) = fun _ => 0 := by
  funext N; unfold EQ; simp [Ops.meanSquare_eq]

theorem EQ_stepIn (n : ℝ → ℕ) (step : ∀ N, Ω N → Fin (n N) → ℝ) (c : Fin 3) :
    EQ Ω n (stepIn step c) = muQ (EQ Ω n step) c := by
  match c with
  | 0 => rfl
  | 1 => exact EQ_zero n
  | 2 => exact EQ_zero n

end Defs

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]

/-- A sum, from claims.ADD_BOUND: the change of x + y in channel c is dx_c + dy_c, ms ≤ 2 (ms dx_c + ms dy_c). -/
theorem deltaHyp_add_of_claim {op : OpInfo} (hk : op.kind = "add") {p : Option ParamScales} {ctx : Ctx}
    {rest : List ChangeQ} (n : ℝ → ℕ) (X Y : ∀ N, Ω N → Fin (n N) → ℝ) (DX DY : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ)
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
    {rest : List ChangeQ} (n : ℝ → ℕ) (X B ΔB : ∀ N, Ω N → Fin (n N) → ℝ) (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ)
    (hDX : ∀ c, MsInt Ω n (DX c)) (hΔB : MsInt Ω n ΔB) (hmu : OptScale A r (EQ Ω n ΔB) mu) :
    DeltaHyp A r op (some ⟨σ, mu, gr⟩) ctx (CQ Ω n X DX :: rest)
      (CQ Ω n (fun N ω i => Ops.biasAdd (X N ω i) (B N ω i)) fun c N ω i =>
        Ops.biasAdd (X N ω i + DX c N ω i) (B N ω i + stepIn ΔB c N ω i) - Ops.biasAdd (X N ω i) (B N ω i)) := by
  have hstep : ∀ c, MsInt Ω n (stepIn ΔB c) := fun c => by
    match c with
    | 0 => exact hΔB
    | 1 => exact fun N => by simp [stepIn, Ops.meanSquare_eq]
    | 2 => exact fun N => by simp [stepIn, Ops.meanSquare_eq]
  refine DeltaHyp.bias hk hmu (fun c => CQ_nonneg n X DX c) (EQ_nonneg n ΔB) 2 (fun c N _ => ?_)
  simp only [chq_CQ, ← EQ_stepIn]
  exact EQ_le_two _ (DX c) (stepIn ΔB c) (hDX c) (hstep c) 2 (by norm_num) N (fun ω => by
    have h := add_bound_identity_holds.2.2 (n N) (DX c N ω) (stepIn ΔB c N ω)
    have he : (fun i => Ops.biasAdd (X N ω i + DX c N ω i) (B N ω i + stepIn ΔB c N ω i)
          - Ops.biasAdd (X N ω i) (B N ω i)) = fun i => Ops.biasAdd (DX c N ω i) (stepIn ΔB c N ω i) := by
      funext i; simp [Ops.biasAdd]; ring
    rw [he]; exact h)

/-- An offset: its change is the input's (claims.ADD_BOUND, b = c fixed). -/
theorem deltaHyp_offset_of_claim {op : OpInfo} (hk : op.kind = "offset") {p : Option ParamScales} {ctx : Ctx}
    {rest : List ChangeQ} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ)
    (cst : ℝ) :
    DeltaHyp A r op p ctx (CQ Ω n X DX :: rest)
      (CQ Ω n (fun N ω i => Ops.offsetBy (X N ω i) cst) fun c N ω i =>
        Ops.offsetBy (X N ω i + DX c N ω i) cst - Ops.offsetBy (X N ω i) cst) :=
  DeltaHyp.passthrough (Or.inr (Or.inr (Or.inr hk))) (fun c => CQ_nonneg n X DX c) 1 (fun c N _ => by
    simp only [chq_CQ, one_mul]
    have he : (fun N (ω : Ω N) (i : Fin (n N)) => Ops.offsetBy (X N ω i + DX c N ω i) cst
        - Ops.offsetBy (X N ω i) cst) = DX c := by
      funext N ω i; simp [Ops.offsetBy]
    rw [he])

/-- A reshape (a bijection σ of the entries), from claims.RESHAPE_FORWARD: the change is the reindexed change, with
    the same mean square. -/
theorem deltaHyp_reshape_of_claim {op : OpInfo} (hk : op.kind = "reshape") {p : Option ParamScales} {ctx : Ctx}
    {rest : List ChangeQ} (m n : ℝ → ℕ) (σ : ∀ N, Fin (m N) → Fin (n N)) (hσ : ∀ N, Function.Bijective (σ N))
    (X : ∀ N, Ω N → Fin (n N) → ℝ) (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) :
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
    exact (reshape_forward_identity_holds (m N) (n N) (σ N) (DX c N ω)).2 (hσ N))

/-- RoPE: linear, so the change is the rotated change (claims.ROPE_ROTATION), with the same mean square. -/
theorem deltaHyp_rope_of_claim {op : OpInfo} (hk : op.kind = "rope") {p : Option ParamScales} {ctx : Ctx}
    {rest : List ChangeQ} (h : ℝ → ℕ) (base : ℝ) (t : ℝ → ℕ) (X : ∀ N, Ω N → Fin (h N + h N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (h N + h N) → ℝ) :
    DeltaHyp A r op p ctx (CQ Ω (fun N => h N + h N) X DX :: rest)
      (CQ Ω (fun N => h N + h N) (fun N ω => Ops.rope base (t N) (h N) (X N ω)) fun c N ω =>
        Ops.rope base (t N) (h N) (fun j => X N ω j + DX c N ω j) - Ops.rope base (t N) (h N) (X N ω)) :=
  DeltaHyp.passthrough (Or.inr (Or.inr (Or.inl hk))) (fun c => CQ_nonneg _ X DX c) 1 (fun c N _ => by
    simp only [chq_CQ]
    refine le_of_eq (EQ_eq_mul (n := fun N => h N + h N) (m := fun N => h N + h N) _ (DX c) (fun _ => 1) N
      (fun ω => ?_))
    have he : Ops.rope base (t N) (h N) (fun j => X N ω j + DX c N ω j) - Ops.rope base (t N) (h N) (X N ω)
        = Ops.rope base (t N) (h N) (DX c N ω) := by
      funext j; simp only [Pi.sub_apply]
      exact (rope_rotation_identity_holds base (t N) (h N) (X N ω) (DX c N ω)).2 j
    rw [he, one_mul, Ops.meanSquare_eq, Ops.meanSquare_eq,
      (rope_rotation_identity_holds base (t N) (h N) (DX c N ω) 0).1])

/-- A fixed multiplier: its change is the scaled change, ms = k² ms (claims.GAIN_FORWARD). -/
theorem deltaHyp_scale_of_claim {op : OpInfo} (hk : op.kind = "scale") {p : Option ParamScales} {ctx : Ctx} {k : Exp}
    (hf : ctx.factor = some k) {rest : List ChangeQ} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) (kf : ℝ → ℝ) (hkk : Upper A r (fun N => kf N ^ 2) k) :
    DeltaHyp A r op p ctx (CQ Ω n X DX :: rest)
      (CQ Ω n (fun N ω i => Ops.scaleBy (X N ω i) (kf N)) fun c N ω i =>
        Ops.scaleBy (X N ω i + DX c N ω i) (kf N) - Ops.scaleBy (X N ω i) (kf N)) :=
  DeltaHyp.scale hk hf hkk ⟨fun N _ => sq_nonneg _, fun c => CQ_nonneg n X DX c⟩ (fun c N _ => by
    simp only [chq_CQ]
    refine EQ_eq_mul _ (DX c) (fun N => kf N ^ 2) N (fun ω => ?_)
    have he : (fun i => Ops.scaleBy (X N ω i + DX c N ω i) (kf N) - Ops.scaleBy (X N ω i) (kf N))
        = fun i => Ops.scaleBy (DX c N ω i) (kf N) := by
      funext i; simp [Ops.scaleBy]; ring
    rw [he]
    exact (gain_forward_identity_holds (n N) 0 0 (fun _ => 0) (DX c N ω)).2.1 (kf N))

/-- The executed activation named f (`Ops.relu`, `Ops.tanhAct`, `Ops.sigmoid`, `Ops.silu`, `Ops.gelu`; the identity
    otherwise). -/
noncomputable def actFn (f : String) : ℝ → ℝ :=
  if f = "relu" then Ops.relu else if f = "tanh" then Ops.tanhAct else if f = "sigmoid" then Ops.sigmoid
  else if f = "silu" then Ops.silu else if f = "gelu" then Ops.gelu else id

/-- An activation f ∈ {relu, tanh, sigmoid, SiLU, GELU}, from claims.ACT_LIPSCHITZ: ms(f(x + d) - f(x)) ≤ L² ms d
    for every x and d (L² = 1, 1, 1/16, 9/4, 25/16; all ≤ 9/4). -/
theorem act_change_le (f : String) (hf : f = "relu" ∨ f = "tanh" ∨ f = "sigmoid" ∨ f = "silu" ∨ f = "gelu")
    (n : ℕ) (x d : Fin n → ℝ) :
    Ops.meanSquare n (fun i => actFn f (x i + d i) - actFn f (x i)) ≤ 9 / 4 * Ops.meanSquare n d := by
  have h0 := Ops.meanSquare_nonneg n d
  obtain ⟨h1, h2, h3, h4, h5⟩ := act_lipschitz_identity_holds n x d
  rcases hf with rfl | rfl | rfl | rfl | rfl
  · have e : actFn "relu" = Ops.relu := by unfold actFn; simp
    rw [e]; linarith
  · have e : actFn "tanh" = Ops.tanhAct := by unfold actFn; simp
    rw [e]; linarith
  · have e : actFn "sigmoid" = Ops.sigmoid := by unfold actFn; simp
    rw [e]; nlinarith
  · have e : actFn "silu" = Ops.silu := by unfold actFn; simp
    rw [e]; nlinarith
  · have e : actFn "gelu" = Ops.gelu := by unfold actFn; simp
    rw [e]; nlinarith

/-- An activation f ∈ {relu, tanh, sigmoid, SiLU, GELU}: its change in each channel, from claims.ACT_LIPSCHITZ. -/
theorem deltaHyp_act_of_claim {op : OpInfo} (hk : op.kind = "act")
    (hf : op.fn = "relu" ∨ op.fn = "tanh" ∨ op.fn = "sigmoid" ∨ op.fn = "silu" ∨ op.fn = "gelu")
    {p : Option ParamScales} {ctx : Ctx} {rest : List ChangeQ} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) (hDX : ∀ c, MsInt Ω n (DX c)) :
    DeltaHyp A r op p ctx (CQ Ω n X DX :: rest)
      (CQ Ω n (fun N ω i => actFn op.fn (X N ω i)) fun c N ω i =>
        actFn op.fn (X N ω i + DX c N ω i) - actFn op.fn (X N ω i)) :=
  DeltaHyp.act hk (fun c => CQ_nonneg n X DX c) (9 / 4) (fun c N _ => by
    simp only [chq_CQ]
    exact EQ_le_one _ (DX c) (hDX c) (9 / 4) N (fun ω => act_change_le op.fn hf (n N) (X N ω) (DX c N ω)))

end TensorEngine.Rules
