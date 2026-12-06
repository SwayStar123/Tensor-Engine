/- T μP Adam steps of the MLP with an n × n hidden matrix on a batch of B > 1 inputs: definitions (batch version of
   `Programs/Adam/Defs.lean`).

   Network (`Net.lean`): x ↦ ⟨v, act(W act(U x)/√n)⟩_n, U : n × d, trained on the fixed batch x_b = `xs b`
   (b < B) with the batch-mean loss (1/B) Σ_b ℓ_b(f(x_b)), by the shipped Adam (`calculus.Elementwise.execute`) with the μP
   learning rates and epsilons of this gauge:
     U (fan-in d, gradient entries Θ(1/n)):  lr η,      eps ε/n
     W (n × n, gradient entries Θ(1/(n √n))): lr η/√n,   eps ε/(n √n)
     v (readout, gradient entries Θ(1/n)):   lr η,      eps ε/n.
   Every quantity of the run is a function of the G-vars of W_0 (forward on x1_(t,b) = act(h1_(t,b)), transposed on
   δh2_(t,b)) and of "events" per (step t, sample b): the forward outer term yF_(t,b) (event 3(tB + b)), the output
   f_(t,b) (event 3(tB + b) + 1) and the transposed outer term yB_(t,b) (event 3(tB + b) + 2). With the scaled Adam
   update `adS` of the batch-mean gradient history (1/B) Σ_b δh2_(r,b),i x1_(r,b),j:
     W_t x/√n = W_0 x/√n − η (1/n) Σ_j Σ_(s<t) adS(...) x_j.
   Layout (ω = d + 1, `K B d T = ω + 3 (T + 1) B` instructions): 0..d−1 = the columns of U_0 (own matrices, input 1),
   d = v_0, then per slot p = tB + b (t ≤ T, b < B): `fI t b = ω + 3p` (W forward on x1_(t,b)), `oI t b = ω + 3p + 1`
   (a placeholder hosting the moment f_(t,b)), `bI t b = ω + 3p + 2` (W transposed on δh2_(t,b)). The transposed
   uses at step T are not read by the trained quantities (the layout is kept uniform). Matrix 0 is W; every other
   instruction k has its own matrix k + 1 (input 1).
   * the executed program (`Xexec`): a `GenX` program with an abstract input map whose events are the exact
     finite-n outer averages (`execZ`);
   * the ideal program (`idealPhi`, `idealPsi`): a NETSOR⊤+ program (`GenX.xM`) whose forward / transposed outer
     terms are deterministic functions Fs_(t,b)(δh2 history) and Gs_(t,b)(x1 history) of the row (the limits of the
     outer averages, `Consistent`), and whose output events are its moments. -/
import TensorEngine.Proofs.Programs.General.X.Events
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AdamBatch.Net
import TensorEngine.Proofs.Programs.Adam.Defs

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX

/-- The hyperparameters and the batch: batch size B > 0, activation, its derivative, per-sample loss derivatives
    ℓ'_b (b < B), the inputs x_b ∈ ℝ^d (b < B; entries beyond B are unused), base learning rate η, Adam's β₁, β₂ and
    the base epsilon ε. -/
structure Cfg (d : ℕ) where
  B : ℕ
  Bpos : 0 < B
  act : ℝ → ℝ
  dact : ℝ → ℝ
  dl : ℕ → ℝ → ℝ
  xs : ℕ → Fin d → ℝ
  η : ℝ
  β₁ : ℝ
  β₂ : ℝ
  ε : ℝ

variable {d : ℕ} (c : Cfg d)

/-- The batch-1 configuration carrying Adam's hyperparameters (so that the shipped update `adS` is reused). -/
def Cfg.ad : AdamMlp.Cfg := ⟨c.act, c.dact, fun _ => 0, c.η, c.β₁, c.β₂, c.ε⟩

/-- Adam's update at step t from the gradient history g_0, ..., g_(t−1): the shipped formula (`AdamMlp.adS`). -/
abbrev adS {t : ℕ} (g : Fin t → ℝ) : ℝ := AdamMlp.adS c.ad g

/-! ### Layout -/

/-- The first instruction of the stage of step t: ω + 3 t B. -/
def sI (B d t : ℕ) : ℕ := d + 1 + 3 * (t * B)
/-- W forward on x1_(t,b). -/
def fI (B d t b : ℕ) : ℕ := d + 1 + 3 * (t * B + b)
/-- The placeholder hosting the moment f_(t,b). -/
def oI (B d t b : ℕ) : ℕ := d + 1 + 3 * (t * B + b) + 1
/-- W transposed on δh2_(t,b). -/
def bI (B d t b : ℕ) : ℕ := d + 1 + 3 * (t * B + b) + 2
/-- The events of slot (t, b): forward outer term, output, transposed outer term. -/
def eF (B t b : ℕ) : ℕ := 3 * (t * B + b)
def eO (B t b : ℕ) : ℕ := 3 * (t * B + b) + 1
def eB (B t b : ℕ) : ℕ := 3 * (t * B + b) + 2
/-- The number of instructions. -/
def K (B d T : ℕ) : ℕ := d + 1 + 3 * ((T + 1) * B)

/-- The uses of W. -/
def IsW (d k : ℕ) : Prop := d + 1 ≤ k ∧ (k - (d + 1)) % 3 ≠ 1

instance (d k : ℕ) : Decidable (IsW d k) := by unfold IsW; infer_instance

/-- Matrices: 0 = W; every other instruction k has its own matrix k + 1 (capped, beyond the program). -/
def aMat (B d T : ℕ) (k : ℕ) : Fin (K B d T + 1) :=
  if IsW d k then 0 else ⟨min (k + 1) (K B d T), by omega⟩

/-- The transposed uses. -/
def aTr (d k : ℕ) : Bool := decide (d + 1 ≤ k ∧ (k - (d + 1)) % 3 = 2)

/-- The slot (step, sample) read off an instruction / event index. -/
def tOf (B p : ℕ) : ℕ := p / B
def bOf (B p : ℕ) : ℕ := p % B

section Program

variable [AdamMlp.Plan c.ad]

/-! ### Row functions: a row u (G-vars by index) and its events z (by index) -/

/-- The first-layer pre-activation of sample b from the first-layer columns w (one entry per input coordinate). -/
def h1of (w : Fin d → ℝ) (b : ℕ) : ℝ := ∑ j, c.xs b j * w j

/-- The backprop signal at act(h1) (times n): δx1_(s,b) = (W_s^T δh2_(s,b))/√n = g^(bI s b) − η yB_(s,b). -/
def d1 (u z : ℕ → ℝ) (s b : ℕ) : ℝ := AdamMlp.mCarry c.ad s (u (bI c.B d s b)) - c.η * z (eB c.B s b)

/-- The first-layer weights after t steps (the row of U_t of a neuron, one entry per input coordinate): Adam on U
    with the batch-mean scaled gradient (1/B) Σ_b δx1_(r,b) act'(h1_(r,b)) x_b,j. -/
def hh (u z : ℕ → ℝ) : ℕ → Fin d → ℝ
  | 0 => fun j => u j
  | t + 1 => fun j => AdamMlp.uCarry c.ad 1 (hh u z t j) - c.η * AdamMlp.uDir c.ad t (fun r : Fin (t + 1) =>
      (∑ b ∈ range c.B, d1 c u z r b * c.dact (h1of c (hh u z r) b) * c.xs b j) / c.B)
termination_by t => t
decreasing_by all_goals first | exact Nat.lt_succ_self _ | exact Fin.isLt _

/-- The first-layer pre-activation h1_(t,b) = U_t x_b. -/
def h1 (u z : ℕ → ℝ) (t b : ℕ) : ℝ := h1of c (hh c u z t) b

/-- x1_(t,b) = act(h1_(t,b)). -/
def x1 (u z : ℕ → ℝ) (t b : ℕ) : ℝ := c.act (h1 c u z t b)

/-- The second-layer pre-activation h2_(t,b) = W_t x1_(t,b)/√n = g^(fI t b) − η yF_(t,b). -/
def h2 (u z : ℕ → ℝ) (t b : ℕ) : ℝ := AdamMlp.mCarry c.ad t (u (fI c.B d t b)) - c.η * z (eF c.B t b)

/-- The scaled batch-mean readout gradient (1/B) Σ_b ℓ_b'(f_(r,b)) act(h2_(r,b)). -/
def gV (u z : ℕ → ℝ) (r : ℕ) : ℝ :=
  (∑ b ∈ range c.B, c.dl b (z (eO c.B r b)) * c.act (h2 c u z r b)) / c.B

/-- The readout weights v_t = v_0 − η Σ_(s<t) adS(gV_(≤s)). -/
def vv (u z : ℕ → ℝ) (t : ℕ) : ℝ :=
  AdamMlp.vCarry c.ad t (u d) - c.η *
    ∑ s : Fin t, AdamMlp.vCarry c.ad (t - 1 - s) (AdamMlp.vDir c.ad s (fun r => gV c u z r))

/-- The backprop signal at h2 (times n): δh2_(t,b) = ℓ_b'(f_(t,b)) v_t act'(h2_(t,b)). -/
def dd (u z : ℕ → ℝ) (t b : ℕ) : ℝ := c.dl b (z (eO c.B t b)) * vv c u z t * c.dact (h2 c u z t b)

/-- The input of instruction k: x1_(t,b) at `fI t b`, δh2_(t,b) at `bI t b`, 1 otherwise. -/
def phiRow (k : ℕ) (u z : ℕ → ℝ) : ℝ :=
  if d + 1 ≤ k ∧ (k - (d + 1)) % 3 = 0 then x1 c u z (tOf c.B ((k - (d + 1)) / 3)) (bOf c.B ((k - (d + 1)) / 3))
  else if d + 1 ≤ k ∧ (k - (d + 1)) % 3 = 2 then
    dd c u z (tOf c.B ((k - (d + 1)) / 3)) (bOf c.B ((k - (d + 1)) / 3))
  else 1

/-- The moment summand of instruction k: v_t act(h2_(t,b)) at `oI t b` (the output f_(t,b)), 0 otherwise. -/
def psiRow (k : ℕ) (u z : ℕ → ℝ) : ℝ :=
  if d + 1 ≤ k ∧ (k - (d + 1)) % 3 = 1 then
    vv c u z (tOf c.B ((k - (d + 1)) / 3)) * c.act (h2 c u z (tOf c.B ((k - (d + 1)) / 3))
      (bOf c.B ((k - (d + 1)) / 3)))
  else 0

/-! ### The executed events: exact outer averages over the n rows -/

section Exec

variable {n : ℕ}

/-- The Adam update of entry (i, j) of W at step s + 1 (scaled): adS of the batch-mean products
    (1/B) Σ_b δh2_(r,b),i x1_(r,b),j, r ≤ s. -/
def qW (A Z : Fin n → ℕ → ℝ) (i j : Fin n) (s : ℕ) : ℝ :=
  AdamMlp.mDir c.ad s (fun r => (∑ b ∈ range c.B, dd c (A i) (Z i) r b * x1 c (A j) (Z j) r b) / c.B)

/-- The value of event e (slot p = e/3 = tB + b) at row i, given the rows A and all events Z:
    yF_(t,b),i = (1/n) Σ_j Σ_(s<t) qW_ij(s) x1_(t,b),j (e = 3p), f_(t,b) = (1/n) Σ_l v_t,l act(h2_(t,b),l)
    (e = 3p + 1), yB_(t,b),i = (1/n) Σ_l Σ_(s<t) qW_li(s) δh2_(t,b),l (e = 3p + 2). -/
def evExec (A Z : Fin n → ℕ → ℝ) (e : ℕ) (i : Fin n) : ℝ :=
  if e % 3 = 0 then (∑ j, (∑ s : Fin (tOf c.B (e / 3)), AdamMlp.mCarry c.ad (tOf c.B (e / 3) - 1 - s) (qW c A Z i j s))
      * x1 c (A j) (Z j) (tOf c.B (e / 3)) (bOf c.B (e / 3))) / n
  else if e % 3 = 1 then (∑ l, vv c (A l) (Z l) (tOf c.B (e / 3))
      * c.act (h2 c (A l) (Z l) (tOf c.B (e / 3)) (bOf c.B (e / 3)))) / n
  else (∑ l, (∑ s : Fin (tOf c.B (e / 3)), AdamMlp.mCarry c.ad (tOf c.B (e / 3) - 1 - s) (qW c A Z l i s))
      * dd c (A l) (Z l) (tOf c.B (e / 3)) (bOf c.B (e / 3))) / n

/-- The executed events (each reads the earlier ones only). -/
def execZ (A : Fin n → ℕ → ℝ) (e : ℕ) : Fin n → ℝ :=
  GenX.events (fun A z => evExec c A (fun i b => z b i)) A e

/-- The executed program's input map: instruction a reads the rows of the array of the first a G-vars and the
    events computed from that array. -/
def Xexec : InMap := GenX.eventInput (fun {_} => evExec c) (phiRow c)

end Exec

/-! ### The ideal events: outer averages replaced by deterministic functions of the row -/

/-- Limit outer functions: Fs t b (forward, of the δh2 history of steps < t) and Gs t b (transposed, of the x1
    history), for the slot (t, b). Histories are flat: entry r = s B + b' is (s, b'). -/
abbrev OuterFns (B : ℕ) : Type := (t b : ℕ) → (Fin (t * B) → ℝ) → ℝ

/-- The δh2 history of steps < t of a row, flat. -/
def histD (u z : ℕ → ℝ) (t : ℕ) : Fin (t * c.B) → ℝ := fun r => dd c u z (r / c.B) (r % c.B)

/-- The x1 history of steps < t of a row, flat. -/
def histX (u z : ℕ → ℝ) (t : ℕ) : Fin (t * c.B) → ℝ := fun r => x1 c u z (r / c.B) (r % c.B)

variable (Fs Gs : OuterFns c.B)

/-- The value of event e of a row u with moments m, given its events z: Fs_(t,b)(δh2 history) (e = 3p), the
    moment f_(t,b) = m (oI t b) (e = 3p + 1), Gs_(t,b)(x1 history) (e = 3p + 2). -/
def evIdeal (u m z : ℕ → ℝ) (e : ℕ) : ℝ :=
  if e % 3 = 0 then Fs (tOf c.B (e / 3)) (bOf c.B (e / 3)) (histD c u z (tOf c.B (e / 3)))
  else if e % 3 = 1 then m (oI c.B d (tOf c.B (e / 3)) (bOf c.B (e / 3)))
  else Gs (tOf c.B (e / 3)) (bOf c.B (e / 3)) (histX c u z (tOf c.B (e / 3)))

/-- The ideal events of a row. -/
def idealZ (u m : ℕ → ℝ) (e : ℕ) : ℝ :=
  GenX.events (fun (p : (ℕ → ℝ) × (ℕ → ℝ)) => evIdeal c Fs Gs p.1 p.2) (u, m) e

/-- The ideal program's inputs (NETSOR⊤+: moments m, row u). -/
def idealPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  phiRow c k (eg u) (idealZ c Fs Gs (eg u) (eg m))

/-- The ideal program's moments (f_(t,b) at `oI t b`). -/
def idealPsi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  psiRow c k (eg u) (idealZ c Fs Gs (eg u) (eg m))

end Program

/-! ### The executed network and its Adam run -/

/-- The network's weights and Adam moments. -/
structure Net (n d : ℕ) where
  U : Fin n → Fin d → ℝ
  W : Fin n → Fin n → ℝ
  v : Fin n → ℝ
  mU : Fin n → Fin d → ℝ
  wU : Fin n → Fin d → ℝ
  mW : Fin n → Fin n → ℝ
  wW : Fin n → Fin n → ℝ
  mv : Fin n → ℝ
  wv : Fin n → ℝ

section Run

variable {n : ℕ}

/-- One executed Adam step (the step count after it is t + 1): batch-mean gradients (`gradU/W/V`), EMA moments,
    bias-corrected update with lr η, eps ε/n on U and v and lr η/√n, eps ε/(n√n) on W. -/
def step (S : Net n d) (t : ℕ) : Net n d :=
  let gU := gradU c.act c.dact c.B c.xs c.dl S.W S.U S.v
  let gW := gradW c.act c.dact c.B c.xs c.dl S.W S.U S.v
  let gv := gradV c.act c.B c.xs c.dl S.W S.U S.v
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
def run (S0 : Net n d) : ℕ → Net n d
  | 0 => S0
  | t + 1 => step c (run S0 t) t

variable (T : ℕ)

section Arrays

variable [AdamMlp.Plan c.ad]

/-- The executed program's G-vars. -/
abbrev aG (Ws : Idx (K c.B d T + 1) n → ℝ) : Fin n → Fin (K c.B d T) → ℝ :=
  GenX.gvarsT (aMat c.B d T) (aTr d) (Xexec c) n (K c.B d T) Ws

/-- Its rows by index. -/
abbrev aA (Ws : Idx (K c.B d T + 1) n → ℝ) : Fin n → ℕ → ℝ := fun i => eg (aG c T Ws i)

/-- Its events. -/
abbrev aZ (Ws : Idx (K c.B d T + 1) n → ℝ) : Fin n → ℕ → ℝ := fun i e => execZ c (aA c T Ws) e i

end Arrays

/-- The initial network read from the program's arrays: U = [g_0, ..., g_(d−1)], W = W_0 (matrix 0), v = g_d,
    moments 0. -/
def init (Ws : Idx (K c.B d T + 1) n → ℝ) : Net n d :=
  { U := fun i j => aA c T Ws i j, W := blk Ws 0, v := fun i => aA c T Ws i d,
    mU := 0, wU := 0, mW := 0, wW := 0, mv := 0, wv := 0 }

end Run

end TensorEngine.Programs.AdamBatch
