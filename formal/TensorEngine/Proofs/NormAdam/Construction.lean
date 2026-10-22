/- Finite-width causal GenX layout for the RMS-normalised MLP's Adam run.

   Each step records the RMS moment, forward correction, output, backward correction, and radial
   moment. The executed-run identity and limit remain open. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MlpDefs
import TensorEngine.Proofs.NormAdam.Observables

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX

abbrev Cfg := TensorEngine.Programs.NormAdam.Cfg

variable (c : Cfg)

/-- Use the unscaled row gradient and base epsilon; width factors cancel in Adam. -/
def adS {t : ℕ} (g : Fin t → ℝ) : ℝ :=
  Training.adamUpd c.β₁ c.β₂ c.εAdam t (AdamMlp.ema c.β₁ g)
    (AdamMlp.ema c.β₂ fun r => g r * g r)

/-! ### Layout and causal row/event functions -/

def muI (t : ℕ) : ℕ := 2 + 5 * t
def fI (t : ℕ) : ℕ := 3 + 5 * t
def oI (t : ℕ) : ℕ := 4 + 5 * t
def bI (t : ℕ) : ℕ := 5 + 5 * t
def tauI (t : ℕ) : ℕ := 6 + 5 * t
def K (T : ℕ) : ℕ := 5 * T + 2

lemma muI_lt_K {t T : ℕ} (ht : t < T) : muI t < K T := by
  unfold muI K
  omega
lemma fI_lt_K {t T : ℕ} (ht : t < T) : fI t < K T := by
  unfold fI K
  omega
lemma oI_lt_K {t T : ℕ} (ht : t < T) : oI t < K T := by
  unfold oI K
  omega
lemma bI_lt_K {t T : ℕ} (ht : t < T) : bI t < K T := by
  unfold bI K
  omega
lemma tauI_lt_K {t T : ℕ} (ht : t < T) : tauI t < K T := by
  unfold tauI K
  omega

/-- Extending the run adds exactly one five-event block ending at its radial event. -/
lemma K_succ (T : ℕ) : K (T + 1) = tauI T + 1 := by
  unfold K tauI
  omega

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
  evExec c A (fun i e' => if _h : e' < e then execZ A e' i else 0) e
termination_by e
decreasing_by exact _h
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
