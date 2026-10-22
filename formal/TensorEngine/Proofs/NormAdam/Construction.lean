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
     averages, `Consistent`), and whose output events are its moments. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MlpDefs
import TensorEngine.Proofs.NormAdam.Observables

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX

/-- The hyperparameters: activation, its derivative, the loss derivative ℓ', base learning rate η, Adam's β₁, β₂
    and the base epsilon ε. -/
abbrev Cfg := TensorEngine.Programs.NormAdam.Cfg

variable (c : Cfg)

/-! ### Adam's update of a gradient history -/

/-- The EMA moment after t steps from 0 of the history g_0, ..., g_(t-1): Σ_r (1 − β) β^(t−1−r) g_r. -/
def ema (β : ℝ) {t : ℕ} (g : Fin t → ℝ) : ℝ := ∑ r : Fin t, (1 - β) * β ^ (t - 1 - (r : ℕ)) * g r

/-- Adam's update at step t (1-based) from the gradient history g_0, ..., g_(t-1): the shipped formula
    `Training.adamUpd` (bias correction, ε outside the square root) on the EMA moments. -/
def adS {t : ℕ} (g : Fin t → ℝ) : ℝ :=
  Training.adamUpd c.β₁ c.β₂ c.εAdam t (ema c.β₁ g) (ema c.β₂ fun r => g r * g r)

/-! ### Layout and causal row/event functions -/

def muI (t : ℕ) : ℕ := 2 + 5 * t
def fI (t : ℕ) : ℕ := 3 + 5 * t
def oI (t : ℕ) : ℕ := 4 + 5 * t
def bI (t : ℕ) : ℕ := 5 + 5 * t
def tauI (t : ℕ) : ℕ := 6 + 5 * t
def K (T : ℕ) : ℕ := 5 * T + 7

def IsW (k : ℕ) : Prop := 2 ≤ k ∧ ((k - 2) % 5 = 1 ∨ (k - 2) % 5 = 3)
instance (k : ℕ) : Decidable (IsW k) := by unfold IsW; infer_instance
def aMat (T : ℕ) (k : ℕ) : Fin (K T + 1) := if IsW k then 0 else ⟨min (k + 1) (K T), by omega⟩
def aTr (k : ℕ) : Bool := decide (2 ≤ k ∧ (k - 2) % 5 = 3)

def h1 (u z : ℕ → ℝ) : ℕ → ℝ
  | 0 => u 0
  | t + 1 => h1 u z t - c.η * adS c (fun r : Fin (t + 1) =>
      c.dact (h1 u z r) *
        (c.γ * (u (bI r) - c.η * z (5 * r + 3)) / Real.sqrt (z (5 * r) + c.εNorm) -
          c.act (h1 u z r) * z (5 * r + 4) / (Real.sqrt (z (5 * r) + c.εNorm)) ^ 3))
termination_by t => t

def aa (u z : ℕ → ℝ) (t : ℕ) : ℝ := c.act (h1 c u z t)
def dx (u z : ℕ → ℝ) (t : ℕ) : ℝ := u (bI t) - c.η * z (5 * t + 3)
def dA (u z : ℕ → ℝ) (t : ℕ) : ℝ :=
  c.γ * dx c u z t / Real.sqrt (z (5 * t) + c.εNorm) -
    aa c u z t * z (5 * t + 4) / (Real.sqrt (z (5 * t) + c.εNorm)) ^ 3

def x1 (u z : ℕ → ℝ) (t : ℕ) : ℝ := c.γ * aa c u z t / Real.sqrt (z (5 * t) + c.εNorm)
def h2 (u z : ℕ → ℝ) (t : ℕ) : ℝ := u (fI t) - c.η * z (5 * t + 1)
def gV (u z : ℕ → ℝ) (r : ℕ) : ℝ := c.dl (z (5 * r + 2)) * c.act (h2 c u z r)
def vv (u z : ℕ → ℝ) (t : ℕ) : ℝ := u 1 - c.η * ∑ s : Fin t, adS c (fun r : Fin (s + 1) => gV c u z r)
def dd (u z : ℕ → ℝ) (t : ℕ) : ℝ := c.dl (z (5 * t + 2)) * vv c u z t * c.dact (h2 c u z t)

def phiRow (k : ℕ) (u z : ℕ → ℝ) : ℝ :=
  if 2 ≤ k ∧ (k - 2) % 5 = 1 then x1 c u z ((k - 2) / 5)
  else if 2 ≤ k ∧ (k - 2) % 5 = 3 then dd c u z ((k - 2) / 5)
  else 1

def psiRow (k : ℕ) (u z : ℕ → ℝ) : ℝ :=
  if 2 ≤ k ∧ (k - 2) % 5 = 0 then aa c u z ((k - 2) / 5) ^ 2
  else if 2 ≤ k ∧ (k - 2) % 5 = 2 then vv c u z ((k - 2) / 5) * c.act (h2 c u z ((k - 2) / 5))
  else if 2 ≤ k ∧ (k - 2) % 5 = 4 then c.γ * dx c u z ((k - 2) / 5) * aa c u z ((k - 2) / 5)
  else 0

section Exec
variable {n : ℕ}
def qW (A Z : Fin n → ℕ → ℝ) (i j : Fin n) (s : ℕ) : ℝ :=
  adS c (fun r : Fin (s + 1) => dd c (A i) (Z i) r * x1 c (A j) (Z j) r)
def evExec (A Z : Fin n → ℕ → ℝ) (e : ℕ) (i : Fin n) : ℝ :=
  if e % 5 = 0 then (∑ j, aa c (A j) (Z j) (e / 5) ^ 2) / n
  else if e % 5 = 1 then (∑ j, (∑ s : Fin (e / 5), qW c A Z i j s) * x1 c (A j) (Z j) (e / 5)) / n
  else if e % 5 = 2 then (∑ l, vv c (A l) (Z l) (e / 5) * c.act (h2 c (A l) (Z l) (e / 5))) / n
  else if e % 5 = 3 then (∑ l, (∑ s : Fin (e / 5), qW c A Z l i s) * dd c (A l) (Z l) (e / 5)) / n
  else (∑ j, c.γ * dx c (A j) (Z j) (e / 5) * aa c (A j) (Z j) (e / 5)) / n
def execZ (A : Fin n → ℕ → ℝ) (e : ℕ) : Fin n → ℝ :=
  evExec c A (fun i e' => if h : e' < e then execZ A e' i else 0) e
termination_by e
decreasing_by exact h
def Xexec : InMap := fun {_} a G j => phiRow c a (eg (G j)) (fun e => execZ c (fun i => eg (G i)) e j)
end Exec

/-! ### The executed network and its Adam run -/

abbrev Net := TensorEngine.Programs.NormAdam.Net
abbrev x0 := TensorEngine.Programs.NormAdam.x0
abbrev run := TensorEngine.Programs.NormAdam.run

variable (T : ℕ) {n : ℕ}

abbrev aG (Ws : Idx (K T + 1) n → ℝ) : Fin n → Fin (K T) → ℝ := GenX.gvarsT (aMat T) aTr (Xexec c) n (K T) Ws
abbrev aA (Ws : Idx (K T + 1) n → ℝ) : Fin n → ℕ → ℝ := fun i => eg (aG c T Ws i)
abbrev aZ (Ws : Idx (K T + 1) n → ℝ) : Fin n → ℕ → ℝ := fun i e => execZ c (aA c T Ws) e i
def init (Ws : Idx (K T + 1) n → ℝ) : Net n :=
  { U := fun i => ![aA c T Ws i 0, 0], W := blk Ws 0, v := fun i => aA c T Ws i 1,
    mU := 0, wU := 0, mW := 0, wW := 0, mv := 0, wv := 0 }

end TensorEngine.Programs.NormAdamExec
