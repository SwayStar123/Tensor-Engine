/- The causal GenX programs of the RMS-normalised MLP's Adam run: the executed one (`Xexec`, exact finite-width
   events) and the ideal one (`idealPhi`, `idealPsi`, outer averages replaced by limit outer functions).

   Layout (`K T = 5T + 5`): 0 = h1_0, 1 = v_0, then per step t: `muI t` (host of μ_t = ms(act(h1_t))), `fI t`
   (W forward on x1_t), `oI t` (host of f_t), and for t < T `bI t` (W transposed on δh2_t), `tauI t` (host of
   τ_t = ⟨g_t δx1_t, act(h1_t)⟩_n). Events: 5t = μ_t, 5t + 1 = forward outer term, 5t + 2 = f_t, 5t + 3 = transposed
   outer term, 5t + 4 = τ_t. A program reads the norm through its scale s(μ_t) (`Cfg.scale`); the network's is
   `NormNet.sN ε μ` = 1/sqrt(max μ 0 + ε) (`Cfg.ofNet`, the coercion), Lipschitz for ε > 0 and equal to the executed
   1/sqrt(μ + ε) at every μ = ms(·) ≥ 0. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.NormAdam.Run
import TensorEngine.Proofs.NormLimit.Scale

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX

/-- A program: the network's configuration and the norm scale s(μ) of the RMS moment μ. -/
structure Cfg extends TensorEngine.Programs.NormAdam.Cfg where
  scale : ℝ → ℝ

/-- The network's program: s = `NormNet.sN ε_norm`. -/
@[coe] def Cfg.ofNet (c : NormAdam.Cfg) : Cfg := ⟨c, NormNet.sN c.εNorm⟩

instance : Coe NormAdam.Cfg Cfg := ⟨Cfg.ofNet⟩

@[simp] lemma Cfg.ofNet_toCfg (c : NormAdam.Cfg) : (c : Cfg).toCfg = c := rfl
@[simp] lemma Cfg.ofNet_scale (c : NormAdam.Cfg) : (c : Cfg).scale = NormNet.sN c.εNorm := rfl

variable (c : Cfg)

/-- Adam's update of an unscaled row gradient history with the base epsilon; width factors cancel. -/
abbrev adS {t : ℕ} (g : Fin t → ℝ) : ℝ := AdamMlp.adS c.adam g

/-! ### Layout and causal row/event functions -/

def muI (t : ℕ) : ℕ := 2 + 5 * t
def fI (t : ℕ) : ℕ := 3 + 5 * t
def oI (t : ℕ) : ℕ := 4 + 5 * t
def bI (t : ℕ) : ℕ := 5 + 5 * t
def tauI (t : ℕ) : ℕ := 6 + 5 * t
def K (T : ℕ) : ℕ := 5 * T + 5

def IsW (k : ℕ) : Prop := 2 ≤ k ∧ ((k - 2) % 5 = 1 ∨ (k - 2) % 5 = 3)
instance (k : ℕ) : Decidable (IsW k) := by unfold IsW; infer_instance
def aMat (T : ℕ) (k : ℕ) : Fin (K T + 1) := if IsW k then 0 else ⟨min (k + 1) (K T), by omega⟩
def aTr (k : ℕ) : Bool := decide (2 ≤ k ∧ (k - 2) % 5 = 3)

/-- The norm scale s(μ_t) of step t (μ_t is event 5t). -/
def sc (z : ℕ → ℝ) (t : ℕ) : ℝ := c.scale (z (5 * t))

/-- δx1_t (times n) = g^(bI t) − η yB_t. -/
def dx (u z : ℕ → ℝ) (t : ℕ) : ℝ := u (bI t) - c.η * z (5 * t + 3)

/-- (h1_t, g_t), the first layer and the gain: h1_(t+1) = h1_t − η adS(act'(h1_r) dA_r, r ≤ t) and
    g_(t+1) = g_t − ηG adS(gG_r, r ≤ t) (`h1_succ`, `gm_succ`; dA and gG are unfolded to keep the recursion
    structural). -/
def hg (u z : ℕ → ℝ) : ℕ → ℝ × ℝ
  | 0 => (u 0, c.γ)
  | t + 1 => ((hg u z t).1 - c.η * adS c (fun r : Fin (t + 1) =>
        c.dact (hg u z r).1 * ((hg u z r).2 * dx c u z r * sc c z r -
          c.act (hg u z r).1 * z (5 * r + 4) * sc c z r ^ 3)),
      (hg u z t).2 - c.ηG * adS c (fun r : Fin (t + 1) => dx c u z r * c.act (hg u z r).1 * sc c z r))
termination_by t => t

def h1 (u z : ℕ → ℝ) (t : ℕ) : ℝ := (hg c u z t).1
/-- The trained gain g_t of the row. -/
def gm (u z : ℕ → ℝ) (t : ℕ) : ℝ := (hg c u z t).2

def aa (u z : ℕ → ℝ) (t : ℕ) : ℝ := c.act (h1 c u z t)
/-- The executed RMS backward row: dA_t = g_t δx1_t s(μ_t) − act(h1_t) τ_t s(μ_t)³. -/
def dA (u z : ℕ → ℝ) (t : ℕ) : ℝ := gm c u z t * dx c u z t * sc c z t - aa c u z t * z (5 * t + 4) * sc c z t ^ 3
/-- The gain's gradient row (times n): δx1_t act(h1_t) s(μ_t). -/
def gG (u z : ℕ → ℝ) (t : ℕ) : ℝ := dx c u z t * aa c u z t * sc c z t

/-- The normalised activation x1_t = g_t act(h1_t) s(μ_t). -/
def x1 (u z : ℕ → ℝ) (t : ℕ) : ℝ := gm c u z t * aa c u z t * sc c z t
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
  else if 2 ≤ k ∧ (k - 2) % 5 = 4 then gm c u z ((k - 2) / 5) * dx c u z ((k - 2) / 5) * aa c u z ((k - 2) / 5)
  else 0

/-! ### The executed events: exact finite-width averages -/

section Exec
variable {n : ℕ}
def qW (A Z : Fin n → ℕ → ℝ) (i j : Fin n) (s : ℕ) : ℝ :=
  adS c (fun r : Fin (s + 1) => dd c (A i) (Z i) r * x1 c (A j) (Z j) r)
def evExec (A Z : Fin n → ℕ → ℝ) (e : ℕ) (i : Fin n) : ℝ :=
  if e % 5 = 0 then (∑ j, aa c (A j) (Z j) (e / 5) ^ 2) / n
  else if e % 5 = 1 then (∑ j, (∑ s : Fin (e / 5), qW c A Z i j s) * x1 c (A j) (Z j) (e / 5)) / n
  else if e % 5 = 2 then (∑ l, vv c (A l) (Z l) (e / 5) * c.act (h2 c (A l) (Z l) (e / 5))) / n
  else if e % 5 = 3 then (∑ l, (∑ s : Fin (e / 5), qW c A Z l i s) * dd c (A l) (Z l) (e / 5)) / n
  else (∑ j, gm c (A j) (Z j) (e / 5) * dx c (A j) (Z j) (e / 5) * aa c (A j) (Z j) (e / 5)) / n
def execZ (A : Fin n → ℕ → ℝ) (e : ℕ) : Fin n → ℝ :=
  evExec c A (fun i e' => if _h : e' < e then execZ A e' i else 0) e
termination_by e
decreasing_by exact _h
def Xexec : InMap := fun {_} a G j => phiRow c a (eg (G j)) (fun e => execZ c (fun i => eg (G i)) e j)
end Exec

/-! ### The ideal events: outer averages replaced by limit outer functions, averages by moments -/

abbrev OuterFns := AdamMlp.OuterFns

variable (Fs Gs : OuterFns)

/-- Event e of a row u with moments m: μ_t = m (muI t), Fs_t(δh2_(<t)), f_t = m (oI t), Gs_t(x1_(<t)),
    τ_t = m (tauI t). -/
def evIdeal (u m z : ℕ → ℝ) (e : ℕ) : ℝ :=
  if e % 5 = 0 then m (muI (e / 5))
  else if e % 5 = 1 then Fs (e / 5) (fun r : Fin (e / 5) => dd c u z r)
  else if e % 5 = 2 then m (oI (e / 5))
  else if e % 5 = 3 then Gs (e / 5) (fun r : Fin (e / 5) => x1 c u z r)
  else m (tauI (e / 5))

def idealZ (u m : ℕ → ℝ) (e : ℕ) : ℝ :=
  evIdeal c Fs Gs u m (fun e' => if _h : e' < e then idealZ u m e' else 0) e
termination_by e
decreasing_by exact _h

/-- The ideal program's inputs and moments (NETSOR⊤+: moments m, row u). -/
def idealPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  phiRow c k (eg u) (idealZ c Fs Gs (eg u) (eg m))
def idealPsi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  psiRow c k (eg u) (idealZ c Fs Gs (eg u) (eg m))

/-! ### The executed network and its Adam run -/

abbrev Net := TensorEngine.Programs.NormAdam.Net
abbrev x0 := TensorEngine.Programs.NormAdam.x0
abbrev run := TensorEngine.Programs.NormAdam.run

variable (T : ℕ) {n : ℕ}

abbrev aG (Ws : Idx (K T + 1) n → ℝ) : Fin n → Fin (K T) → ℝ := GenX.gvarsT (aMat T) aTr (Xexec c) n (K T) Ws
abbrev aA (Ws : Idx (K T + 1) n → ℝ) : Fin n → ℕ → ℝ := fun i => eg (aG c T Ws i)
abbrev aZ (Ws : Idx (K T + 1) n → ℝ) : Fin n → ℕ → ℝ := fun i e => execZ c (aA c T Ws) e i
def init (Ws : Idx (K T + 1) n → ℝ) : Net n :=
  NormAdam.netState c.toCfg (fun i => ![aA c T Ws i 0, 0], blk Ws 0, fun i => aA c T Ws i 1)

end TensorEngine.Programs.NormAdamExec
