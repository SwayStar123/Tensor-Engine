/- T μP Adam steps of an MLP with an n × n hidden matrix: definitions (Tensor Programs IVb).

   Network (that of `netsor_mlp_t_steps`, `GenX.netOut`): x ↦ f = ⟨v, act(W act(U x)/√n)⟩_n (readout multiplier 1/n), trained on the
   input x0 = (1, 0) for T steps, batch size 1, by the shipped Adam (`calculus.Elementwise.execute`: EMA moments
   m ← β₁ m + (1 − β₁) g, w ← β₂ w + (1 − β₂) g g, update (m/(1 − β₁^t))/(√(w/(1 − β₂^t)) + ε_p), parameter
   ← parameter − lr_p · update) with the μP learning rates and epsilons of this gauge:
     U (fan-in 2):   lr η,      eps ε/n          (gradient entries Θ(1/n))
     W (n × n):      lr η/√n,   eps ε/(n √n)     (gradient entries Θ(1/(n √n)))
     v (readout):    lr η,      eps ε/n          (gradient entries Θ(1/n))
   (`step`, `run`; the gradients are `GenX.netGradU/W/V`, the coordinate derivatives of the loss through the
   executed ops, `netsor_mlp_sgd_step_executed`). In the engine's standard gauge (no multipliers) this is
   hidden lr ∝ 1/n, eps ∝ 1/n; input lr Θ(1), eps ∝ 1/n; readout lr ∝ 1/n, eps Θ(1) (tests).

   Every quantity of the run is a function of the G-vars of W_0 (forward on x1_t = act(h1_t), transposed on
   δh2_t) and of "events": per step t, the forward outer term yF_t (event 3t), the output f_t (event 3t + 1, a
   scalar) and the transposed outer term yB_t (event 3t + 2). With the scaled Adam update `adS` (the update of the
   history of n √n times the W-gradients, eps ε):
     W_t x/√n = W_0 x/√n − (1/n) η Σ_j Σ_(s<t) adS(δh2_(≤s), i ⊙ x1_(≤s), j) x_j      (no width factor)
   so yF_t,i = (1/n) Σ_j Q_t(row i, row j) x1_t,j, an OUTER nonlinearity: not a function of row i alone. Row
   functions (`h1`, `x1`, `h2`, `vv`, `dd`) take a row u (G-vars by index) and its events z (by index).
   Layout (`K T = 3T + 4` instructions): 0 = h1_0 = U_0 x0, 1 = v_0, then per step t ≤ T: `fI t = 2 + 3t` (W
   forward on x1_t), `oI t = 3 + 3t` (a placeholder hosting the moment f_t), `bI t = 4 + 3t` (W transposed on δh2_t,
   t < T). Matrix 0 is W; every other instruction k has its own matrix k + 1 (input 1).
   * the executed program (`Xexec`): a `GenX` program with an abstract input map whose events are the exact
     finite-n outer averages (`execZ`);
   * the ideal program (`idealPhi`, `idealPsi`): a NETSOR⊤+ program (`GenX.xM`) whose forward / transposed outer
     terms are deterministic functions Fs_t(δh2_(<t)) and Gs_t(x1_(<t)) of the row (the limits of the outer
     averages, `Consistent`), and whose output events are its moments.
   Adam of a constant history is its first step `AdamNet.adS₁` g = g/(|g| + ε) (`AdamNet.adS_const_hist`). -/
import TensorEngine.Proofs.Programs.General.X.Events
import TensorEngine.Proofs.Programs.UpdateMap
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.X.MlpDefs
import TensorEngine.Proofs.Programs.Training.Defs

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX

/-- The hyperparameters: activation, its derivative, the loss derivative ℓ', base learning rate η, Adam's β₁, β₂
    and the base epsilon ε. -/
structure Cfg where
  act : ℝ → ℝ
  dact : ℝ → ℝ
  dl : ℝ → ℝ
  η : ℝ
  β₁ : ℝ
  β₂ : ℝ
  ε : ℝ

variable (c : Cfg)

/-! ### Adam's update of a gradient history -/

/-- The EMA moment after t steps from 0 of the history g_0, ..., g_(t-1): Σ_r (1 − β) β^(t−1−r) g_r. -/
def ema (β : ℝ) {t : ℕ} (g : Fin t → ℝ) : ℝ := ∑ r : Fin t, (1 - β) * β ^ (t - 1 - (r : ℕ)) * g r

/-- Adam's update at step t (1-based) from the gradient history g_0, ..., g_(t-1): the shipped formula
    `Training.adamUpd` (bias correction, ε outside the square root) on the EMA moments. -/
def adS {t : ℕ} (g : Fin t → ℝ) : ℝ :=
  Training.adamUpd c.β₁ c.β₂ c.ε t (ema c.β₁ g) (ema c.β₂ fun r => g r * g r)

/-- Entry forms supply retention and directions; the program multiplies their increments by −η. -/
class Plan (c : Cfg) where
  matrix : Σ F : MatMap, F.EntryForm
  input : Σ f : EntMap, f.EntryForm
  readout : Σ f : EntMap, f.EntryForm
  /-- Preserve the identity carry definitionally in the no-decay program. -/
  noDecay : Bool
  matrix_keep : noDecay = true → matrix.2.c = 1
  input_keep : noDecay = true → input.2.c = 1
  readout_keep : noDecay = true → readout.2.c = 1

/-- Use the supplied forms for retention and the unscaled directions. -/
def Plan.ofForms {F : MatMap} {U V : EntMap} (m : F.EntryForm) (u : U.EntryForm) (v : V.EntryForm) : Plan c where
  matrix := ⟨F, m⟩
  input := ⟨U, u⟩
  readout := ⟨V, v⟩
  noDecay := false
  matrix_keep := nofun
  input_keep := nofun
  readout_keep := nofun

/-- Adam uses the unchanged entry plus its direction times the program's signed rate. -/
instance adamPlan : Plan c where
  matrix := ⟨fun n t w g i j => w i j + adS c (fun s => g s i j) / Real.sqrt n,
    ⟨1, fun _ => adS c, fun n t w g => by simp⟩⟩
  input := ⟨fun _ w g => w + adS c g, ⟨1, fun _ => adS c, fun t w g => by simp⟩⟩
  readout := ⟨fun _ w g => w + adS c g, ⟨1, fun _ => adS c, fun t w g => by simp⟩⟩
  noDecay := true
  matrix_keep := fun _ => rfl
  input_keep := fun _ => rfl
  readout_keep := fun _ => rfl

/-- The remaining initial entry, or the remaining part of an earlier increment. -/
def carry (d : ℝ) (keep : Bool) (t : ℕ) (x : ℝ) : ℝ := if keep then x else d ^ t * x

theorem carry_eq (d : ℝ) (keep : Bool) (h : keep = true → d = 1) (t : ℕ) (x : ℝ) :
    carry d keep t x = d ^ t * x := by
  cases keep
  · rfl
  · simp [carry, h rfl]

section Entry

variable [p : Plan c]

abbrev mCarry := carry p.matrix.2.c p.noDecay
abbrev uCarry := carry p.input.2.c p.noDecay
abbrev vCarry := carry p.readout.2.c p.noDecay
abbrev mDir := p.matrix.2.U
abbrev uDir := p.input.2.U
abbrev vDir := p.readout.2.U

theorem mCarry_eq (t : ℕ) (x : ℝ) : mCarry c t x = p.matrix.2.c ^ t * x :=
  carry_eq _ _ p.matrix_keep t x

theorem uCarry_eq (t : ℕ) (x : ℝ) : uCarry c t x = p.input.2.c ^ t * x :=
  carry_eq _ _ p.input_keep t x

theorem vCarry_eq (t : ℕ) (x : ℝ) : vCarry c t x = p.readout.2.c ^ t * x :=
  carry_eq _ _ p.readout_keep t x

end Entry

@[simp] theorem mCarry_adam (t : ℕ) (x : ℝ) : mCarry c t x = x := rfl
@[simp] theorem uCarry_adam (t : ℕ) (x : ℝ) : uCarry c t x = x := rfl
@[simp] theorem vCarry_adam (t : ℕ) (x : ℝ) : vCarry c t x = x := rfl
@[simp] theorem mDir_adam (t : ℕ) (g : Fin (t + 1) → ℝ) : mDir c t g = adS c g := rfl
@[simp] theorem uDir_adam (t : ℕ) (g : Fin (t + 1) → ℝ) : uDir c t g = adS c g := rfl
@[simp] theorem vDir_adam (t : ℕ) (g : Fin (t + 1) → ℝ) : vDir c t g = adS c g := rfl

/-! ### Layout -/

/-- W forward on x1_t. -/
def fI (t : ℕ) : ℕ := 2 + 3 * t
/-- The placeholder hosting the moment f_t. -/
def oI (t : ℕ) : ℕ := 3 + 3 * t
/-- W transposed on δh2_t. -/
def bI (t : ℕ) : ℕ := 4 + 3 * t
/-- The number of instructions. -/
def K (T : ℕ) : ℕ := 3 * T + 4

/-- The uses of W. -/
def IsW (k : ℕ) : Prop := 2 ≤ k ∧ (k - 2) % 3 ≠ 1

instance (k : ℕ) : Decidable (IsW k) := by unfold IsW; infer_instance

/-- Matrices: 0 = W; every other instruction k has its own matrix k + 1 (capped, beyond the program). -/
def aMat (T : ℕ) (k : ℕ) : Fin (K T + 1) := if IsW k then 0 else ⟨min (k + 1) (K T), by omega⟩

/-- The transposed uses. -/
def aTr (k : ℕ) : Bool := decide (2 ≤ k ∧ (k - 2) % 3 = 2)

section Program

variable [Plan c]

/-! ### Row functions: a row u (G-vars by index) and its events z (by index) -/

/-- The backprop signal at act(h1) (times n): δx1_s = (W_s^T δh2_s)/√n = g^(bI s) − η yB_s. -/
def d1 (u z : ℕ → ℝ) (s : ℕ) : ℝ := mCarry c s (u (bI s)) - c.η * z (3 * s + 2)

/-- The first-layer pre-activation h1_t = U_t x0 (Adam on U with the scaled gradients δx1_s act'(h1_s)). -/
def h1 (u z : ℕ → ℝ) : ℕ → ℝ
  | 0 => u 0
  | t + 1 => uCarry c 1 (h1 u z t) - c.η * uDir c t (fun r : Fin (t + 1) => d1 c u z r * c.dact (h1 u z r))
termination_by t => t
decreasing_by all_goals first | exact Nat.lt_succ_self _ | exact Fin.isLt _

/-- x1_t = act(h1_t). -/
def x1 (u z : ℕ → ℝ) (t : ℕ) : ℝ := c.act (h1 c u z t)

/-- The second-layer pre-activation h2_t = W_t x1_t/√n = g^(fI t) − η yF_t. -/
def h2 (u z : ℕ → ℝ) (t : ℕ) : ℝ := mCarry c t (u (fI t)) - c.η * z (3 * t)

/-- The scaled readout gradient ℓ'(f_r) act(h2_r). -/
def gV (u z : ℕ → ℝ) (r : ℕ) : ℝ := c.dl (z (3 * r + 1)) * c.act (h2 c u z r)

/-- The readout weights v_t = v_0 − η Σ_(s<t) adS(gV_(≤s)). -/
def vv (u z : ℕ → ℝ) (t : ℕ) : ℝ :=
  vCarry c t (u 1) - c.η * ∑ s : Fin t, vCarry c (t - 1 - s) (vDir c s (fun r => gV c u z r))

/-- The backprop signal at h2 (times n): δh2_t = ℓ'(f_t) v_t act'(h2_t). -/
def dd (u z : ℕ → ℝ) (t : ℕ) : ℝ := c.dl (z (3 * t + 1)) * vv c u z t * c.dact (h2 c u z t)

/-- The input of instruction k: x1_t at `fI t`, δh2_t at `bI t`, 1 otherwise. -/
def phiRow (k : ℕ) (u z : ℕ → ℝ) : ℝ :=
  if 2 ≤ k ∧ (k - 2) % 3 = 0 then x1 c u z ((k - 2) / 3)
  else if 2 ≤ k ∧ (k - 2) % 3 = 2 then dd c u z ((k - 2) / 3)
  else 1

/-- The moment summand of instruction k: v_t act(h2_t) at `oI t` (the output f_t), 0 otherwise. -/
def psiRow (k : ℕ) (u z : ℕ → ℝ) : ℝ :=
  if 2 ≤ k ∧ (k - 2) % 3 = 1 then vv c u z ((k - 2) / 3) * c.act (h2 c u z ((k - 2) / 3)) else 0

/-! ### The executed events: exact outer averages over the n rows -/

section Exec

variable {n : ℕ}

/-- The Adam update of entry (i, j) of W at step s + 1 (scaled): adS of δh2_r,i x1_r,j, r ≤ s. -/
def qW (A Z : Fin n → ℕ → ℝ) (i j : Fin n) (s : ℕ) : ℝ :=
  mDir c s (fun r => dd c (A i) (Z i) r * x1 c (A j) (Z j) r)

/-- The value of event e at row i, given the rows A and all events Z: yF_t,i = (1/n) Σ_j Σ_(s<t) qW_ij(s) x1_t,j
    (e = 3t), f_t = (1/n) Σ_l v_t,l act(h2_t,l) (e = 3t + 1), yB_t,i = (1/n) Σ_l Σ_(s<t) qW_li(s) δh2_t,l
    (e = 3t + 2). -/
def evExec (A Z : Fin n → ℕ → ℝ) (e : ℕ) (i : Fin n) : ℝ :=
  if e % 3 = 0 then (∑ j, (∑ s : Fin (e / 3), mCarry c (e / 3 - 1 - s) (qW c A Z i j s)) * x1 c (A j) (Z j) (e / 3)) / n
  else if e % 3 = 1 then (∑ l, vv c (A l) (Z l) (e / 3) * c.act (h2 c (A l) (Z l) (e / 3))) / n
  else (∑ l, (∑ s : Fin (e / 3), mCarry c (e / 3 - 1 - s) (qW c A Z l i s)) * dd c (A l) (Z l) (e / 3)) / n

/-- The executed events (each reads the earlier ones only). -/
def execZ (A : Fin n → ℕ → ℝ) (e : ℕ) : Fin n → ℝ :=
  GenX.events (fun A z => evExec c A (fun i b => z b i)) A e

/-- The executed program's input map: instruction a reads the rows of the array of the first a G-vars and the
    events computed from that array. -/
def Xexec : InMap := GenX.eventInput (fun {_} => evExec c) (phiRow c)

end Exec

/-! ### The ideal events: outer averages replaced by deterministic functions of the row -/

/-- Limit outer functions: Fs t (forward, of δh2_(<t)) and Gs t (transposed, of x1_(<t)). -/
abbrev OuterFns : Type := (t : ℕ) → (Fin t → ℝ) → ℝ

variable (Fs Gs : OuterFns)

/-- The value of event e of a row u with moments m, given its events z: Fs_t(δh2_(<t)) (e = 3t), the moment f_t
    = m (oI t) (e = 3t + 1), Gs_t(x1_(<t)) (e = 3t + 2). -/
def evIdeal (u m z : ℕ → ℝ) (e : ℕ) : ℝ :=
  if e % 3 = 0 then Fs (e / 3) (fun r : Fin (e / 3) => dd c u z r)
  else if e % 3 = 1 then m (oI (e / 3))
  else Gs (e / 3) (fun r : Fin (e / 3) => x1 c u z r)

/-- The ideal events of a row. -/
def idealZ (u m : ℕ → ℝ) (e : ℕ) : ℝ :=
  GenX.events (fun (p : (ℕ → ℝ) × (ℕ → ℝ)) => evIdeal c Fs Gs p.1 p.2) (u, m) e

/-- The ideal program's inputs (NETSOR⊤+: moments m, row u). -/
def idealPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  phiRow c k (eg u) (idealZ c Fs Gs (eg u) (eg m))

/-- The ideal program's moments (f_t at `oI t`). -/
def idealPsi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  psiRow c k (eg u) (idealZ c Fs Gs (eg u) (eg m))

end Program

/-! ### The executed network and its Adam run -/

/-- The network's weights and Adam moments. -/
structure Net (n : ℕ) where
  U : Fin n → Fin 2 → ℝ
  W : Fin n → Fin n → ℝ
  v : Fin n → ℝ
  mU : Fin n → Fin 2 → ℝ
  wU : Fin n → Fin 2 → ℝ
  mW : Fin n → Fin n → ℝ
  wW : Fin n → Fin n → ℝ
  mv : Fin n → ℝ
  wv : Fin n → ℝ

section Run

variable {n : ℕ}

/-- The training input x0 = (1, 0). -/
abbrev x0 : Fin 2 → ℝ := ![1, 0]

/-- One executed Adam step (the step count after it is t + 1): gradients of ℓ(f(x0)) (`netGradU/W/V`), EMA moments,
    bias-corrected update with lr η, eps ε/n on U and v and lr η/√n, eps ε/(n√n) on W. -/
def step (S : Net n) (t : ℕ) : Net n :=
  let gU := netGradU c.act c.dact c.dl S.W S.U S.v x0
  let gW := netGradW c.act c.dact c.dl S.W S.U S.v x0
  let gv := netGradV c.act c.dl S.W S.U S.v x0
  let mU := fun i j => c.β₁ * S.mU i j + (1 - c.β₁) * gU i j
  let wU := fun i j => c.β₂ * S.wU i j + (1 - c.β₂) * (gU i j * gU i j)
  let mW := fun i j => c.β₁ * S.mW i j + (1 - c.β₁) * gW i j
  let wW := fun i j => c.β₂ * S.wW i j + (1 - c.β₂) * (gW i j * gW i j)
  let mv := fun i => c.β₁ * S.mv i + (1 - c.β₁) * gv i
  let wv := fun i => c.β₂ * S.wv i + (1 - c.β₂) * (gv i * gv i)
  { U := fun i j => S.U i j - c.η * Training.adamUpd c.β₁ c.β₂ (c.ε / n) (t + 1) (mU i j) (wU i j)
    W := fun i j => S.W i j
      - c.η / Real.sqrt n * Training.adamUpd c.β₁ c.β₂ (c.ε / (n * Real.sqrt n)) (t + 1) (mW i j) (wW i j)
    v := fun i => S.v i - c.η * Training.adamUpd c.β₁ c.β₂ (c.ε / n) (t + 1) (mv i) (wv i)
    mU := mU, wU := wU, mW := mW, wW := wW, mv := mv, wv := wv }

/-- t executed Adam steps from S0. -/
def run (S0 : Net n) : ℕ → Net n
  | 0 => S0
  | t + 1 => step c (run S0 t) t

variable (T : ℕ)

section Arrays

variable [Plan c]

/-- The executed program's G-vars. -/
abbrev aG (Ws : Idx (K T + 1) n → ℝ) : Fin n → Fin (K T) → ℝ := GenX.gvarsT (aMat T) aTr (Xexec c) n (K T) Ws

/-- Its rows by index. -/
abbrev aA (Ws : Idx (K T + 1) n → ℝ) : Fin n → ℕ → ℝ := fun i => eg (aG c T Ws i)

/-- Its events. -/
abbrev aZ (Ws : Idx (K T + 1) n → ℝ) : Fin n → ℕ → ℝ := fun i e => execZ c (aA c T Ws) e i

end Arrays

/-- The initial network read from the program's arrays: U = [g0, 0], W = W_0 (matrix 0), v = g1, moments 0. -/
def init (Ws : Idx (K T + 1) n → ℝ) : Net n :=
  { U := fun i => ![aA c T Ws i 0, 0], W := blk Ws 0, v := fun i => aA c T Ws i 1,
    mU := 0, wU := 0, mW := 0, wW := 0, mv := 0, wv := 0 }

end Run

end TensorEngine.Programs.AdamMlp

/-! ### Adam's update of a constant history: its first step -/

namespace TensorEngine.Programs.AdamNet

/-- Adam's step-1 update of the single gradient x. -/
abbrev adS₁ (c : AdamMlp.Cfg) (x : ℝ) : ℝ := AdamMlp.adS c fun _ : Fin 1 => x

/-- The Adam hyperparameters of the alignment lemmas: β ∈ [0, 1), ε > 0. -/
structure StepReg (c : AdamMlp.Cfg) : Prop where
  β₁_nonneg : 0 ≤ c.β₁
  β₁_lt : c.β₁ < 1
  β₂_nonneg : 0 ≤ c.β₂
  β₂_lt : c.β₂ < 1
  ε_pos : 0 < c.ε

lemma ema_const (β : ℝ) (n : ℕ) (g : ℝ) : AdamMlp.ema β (fun _ : Fin n => g) = (1 - β ^ n) * g := by
  unfold AdamMlp.ema
  rw [← Finset.sum_mul, Fin.sum_univ_eq_sum_range (fun r => (1 - β) * β ^ (n - 1 - r)) n,
    Finset.sum_range_reflect (fun j => (1 - β) * β ^ j) n, ← Finset.mul_sum, mul_neg_geom_sum]

/-- **Adam of a constant history is its first step**: g/(|g| + ε) after any number t + 1 of equal gradients. -/
lemma adS_const_hist (c : AdamMlp.Cfg) (h : StepReg c) (t : ℕ) (g : ℝ) :
    AdamMlp.adS c (fun _ : Fin (t + 1) => g) = g / (|g| + c.ε) := by
  have h1 : 1 - c.β₁ ^ (t + 1) ≠ 0 := (sub_pos.2 (pow_lt_one₀ h.β₁_nonneg h.β₁_lt t.succ_ne_zero)).ne'
  have h2 : 1 - c.β₂ ^ (t + 1) ≠ 0 := (sub_pos.2 (pow_lt_one₀ h.β₂_nonneg h.β₂_lt t.succ_ne_zero)).ne'
  unfold AdamMlp.adS Training.adamUpd
  rw [ema_const c.β₁, show AdamMlp.ema c.β₂ (fun r : Fin (t + 1) => g * g) = (1 - c.β₂ ^ (t + 1)) * (g * g) from
    ema_const c.β₂ (t + 1) (g * g), mul_div_cancel_left₀ _ h1, mul_div_cancel_left₀ _ h2,
    Real.sqrt_mul_self_eq_abs]

lemma adS₁_eq (c : AdamMlp.Cfg) (h : StepReg c) (x : ℝ) : adS₁ c x = x / (|x| + c.ε) :=
  adS_const_hist c h 0 x

lemma abs_adS₁_le (c : AdamMlp.Cfg) (h : StepReg c) (x : ℝ) : |adS₁ c x| ≤ 1 := by
  have hp : 0 < |x| + c.ε := add_pos_of_nonneg_of_pos (abs_nonneg x) h.ε_pos
  rw [adS₁_eq c h, abs_div, abs_of_pos hp, div_le_one hp]
  exact le_add_of_nonneg_right h.ε_pos.le

lemma continuous_adS₁ (c : AdamMlp.Cfg) (h : StepReg c) : Continuous (adS₁ c) := by
  have e : adS₁ c = fun x => x / (|x| + c.ε) := funext (adS₁_eq c h)
  rw [e]
  exact continuous_id.div (continuous_abs.add continuous_const) fun x =>
    (add_pos_of_nonneg_of_pos (abs_nonneg x) h.ε_pos).ne'

/-- **Adam's first step moves with the sign of the gradient**: x · adS₁ x > 0 for x ≠ 0. -/
lemma mul_adS₁_pos (c : AdamMlp.Cfg) (h : StepReg c) {x : ℝ} (hx : x ≠ 0) : 0 < x * adS₁ c x := by
  rw [adS₁_eq c h, mul_div_assoc', div_pos_iff_of_pos_right (add_pos_of_nonneg_of_pos (abs_nonneg x) h.ε_pos)]
  exact mul_self_pos.2 hx

lemma mul_adS₁_nonneg (c : AdamMlp.Cfg) (h : StepReg c) (x : ℝ) : 0 ≤ x * adS₁ c x := by
  rcases eq_or_ne x 0 with rfl | hx
  · rw [zero_mul]
  · exact (mul_adS₁_pos c h hx).le

lemma mul_adS₁_eq_zero_iff (c : AdamMlp.Cfg) (h : StepReg c) {x : ℝ} : x * adS₁ c x = 0 ↔ x = 0 := by
  refine ⟨fun h0 => by_contra fun hx => (mul_adS₁_pos c h hx).ne' h0, fun hx => by rw [hx, zero_mul]⟩

end TensorEngine.Programs.AdamNet
