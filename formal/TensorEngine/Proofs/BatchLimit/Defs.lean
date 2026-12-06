/- Batch SGD training of the deep MLP x ↦ ⟨v, act(W act(U x)/√n)⟩_n as a NETSOR⊤+ program (definitions; statements in
   `Exec.lean`, `Limit.lean`).

   Round 3's T-step program (`Programs.GenX.tPhi` / `tPsi`, `MlpTDefs.lean`) trains on ONE input; here each step
   uses the MEAN gradient of a batch of B inputs x_0, ..., x_(B-1) ∈ ℝ^d (any Gram matrix, repeated inputs
   allowed), and E further inputs x_B, ..., x_(B+E-1) are only evaluated (they carry no gradient). Let
   P = B + E. The P examples of one step are laid out as P consecutive "sub-steps" s = t·P + b (step t, example b):
   sub-step s sees the weights after t steps, i.e. after the updates of the sub-steps r < cut s := P·⌊s/P⌋ (all
   examples of the earlier steps), the example weight wt b = 1/B (b < B, batch) or 0 (b ≥ B, evaluation). With
   W_0 the initial hidden matrix, U_0 = [g_0, ..., g_(d-1)] (columns), v_0 = g_d:
     h1_s  = Σ_j x_(b s),j g_j − η Σ_(r < cut s) wt_r ⟨x_(b r), x_(b s)⟩ δx1_r act'(h1_r),
     δx1_r = (W_0ᵀ δh2_r/√n) − η Σ_(q < cut r) wt_q ⟨δh2_q, δh2_r⟩_n act(h1_q),
     h2_s  = (W_0 act(h1_s)/√n) − η Σ_(r < cut s) wt_r ⟨act(h1_r), act(h1_s)⟩_n δh2_r,
     v_s   = v_0 − η Σ_(r < cut s) wt_r ℓ'_r(f_r) act(h2_r),   f_s = ⟨v_s, act(h2_s)⟩_n,   δh2_s = ℓ'_s(f_s) v_s act'(h2_s).
   Layout: instructions 0..d−1 (A_c 1: the columns of U), d (C 1: v), then P(T+1) blocks of `bsz = 2N + 3`
   instructions, N = T·P: block s starts at `bS s = o + bsz·s` (o = d + 1); positions r < N host the moment
   ⟨act h1_r, act h1_s⟩ (r < cut s), N is W forward on act(h1_s) (`fIdx`), N + 1 hosts f_s (`outIdx`), N + 2 + r
   host ⟨δh2_r, δh2_s⟩ (r < cut s), 2N + 2 is W transposed on δh2_s (`bIdx`, s < N). Every instruction that is not a
   use of W has its own fresh matrix with the constant input 1. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.Defs

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs

/-- The configuration of a batch run: input dimension `d`, `B ≥ 1` batch inputs and `E` evaluation inputs (the
    inputs are `X b ·` for b < B + E), `T` steps, activation `act` with derivative `dact`, per-example loss
    derivatives `dl b` (b < B), learning rate `η` (the μP rate η·n on every weight). -/
structure Cfg where
  d : ℕ
  B : ℕ
  E : ℕ
  T : ℕ
  hB : 0 < B
  X : ℕ → ℕ → ℝ
  act : ℝ → ℝ
  dact : ℝ → ℝ
  dl : ℕ → ℝ → ℝ
  η : ℝ

namespace Cfg

variable (c : Cfg)

/-- The number of examples per step (batch and evaluation). -/
def P : ℕ := c.B + c.E
/-- The number of training sub-steps. -/
def N : ℕ := c.T * c.P
/-- The number of initial instructions (the d columns of U and v). -/
def o : ℕ := c.d + 1
/-- Block size. -/
def bsz : ℕ := 2 * c.N + 3
/-- The number of blocks (sub-steps, training and the evaluation-only ones of the last step). -/
def nb : ℕ := c.N + c.P
/-- The number of instructions. -/
def K : ℕ := c.o + c.bsz * c.nb

/-- The example weight in the mean gradient: 1/B for a batch example, 0 for an evaluation example. -/
def wt (b : ℕ) : ℝ := if b < c.B then 1 / (c.B : ℝ) else 0
/-- The example of sub-step s. -/
def ex (s : ℕ) : ℕ := s % c.P
/-- The sub-steps before the step of sub-step s: the updates seen by s. -/
def cut (s : ℕ) : ℕ := c.P * (s / c.P)
/-- The Gram matrix of the inputs. -/
def gram (a b : ℕ) : ℝ := ∑ j : Fin c.d, c.X a j * c.X b j

/-- The start of block s. -/
def bS (s : ℕ) : ℕ := c.o + c.bsz * s
/-- Host of the moment ⟨act h1_r, act h1_s⟩. -/
def pIdx (r s : ℕ) : ℕ := c.o + (r + c.bsz * s)
/-- W forward on act(h1_s). -/
def fIdx (s : ℕ) : ℕ := c.o + (c.N + c.bsz * s)
/-- Host of the output moment f_s. -/
def outIdx (s : ℕ) : ℕ := c.o + (c.N + 1 + c.bsz * s)
/-- Host of the moment ⟨δh2_r, δh2_s⟩. -/
def qIdx (r s : ℕ) : ℕ := c.o + (c.N + 2 + r + c.bsz * s)
/-- W transposed on δh2_s. -/
def bIdx (s : ℕ) : ℕ := c.o + (2 * c.N + 2 + c.bsz * s)

lemma cut_le (s : ℕ) : c.cut s ≤ s := Nat.mul_div_le s c.P

/-- h1_s: the first-layer pre-activation of example (ex s) after the updates of the sub-steps before cut s, from the
    G-vars (by index, `u`) and the moments (by index, `m`). -/
def h1F (u m : ℕ → ℝ) (s : ℕ) : ℝ :=
  (∑ j : Fin c.d, c.X (c.ex s) j * u j)
    - c.η * ∑ r : Fin (c.cut s), c.wt (c.ex r) * (c.gram (c.ex r) (c.ex s) *
        ((u (c.bIdx r) - c.η * ∑ q : Fin (c.cut r), c.wt (c.ex q) * (m (c.qIdx q r) * c.act (h1F u m q)))
          * c.dact (h1F u m r)))
termination_by s
decreasing_by
  all_goals
    have h1 := c.cut_le s
    have h2 := Fin.isLt r
    first
      | omega
      | (have h3 := c.cut_le r
         have h4 := Fin.isLt q
         omega)

/-- h2_s from the G-vars and the moments (with v_r = v_0 − η Σ_(q<cut r) wt_q ℓ'_q(f_q) act(h2_q) inside δh2_r). -/
def h2F (u m : ℕ → ℝ) (s : ℕ) : ℝ :=
  u (c.fIdx s) - c.η * ∑ r : Fin (c.cut s), c.wt (c.ex r) * (m (c.pIdx r s) *
      (c.dl (c.ex r) (m (c.outIdx r))
        * (u c.d - c.η * ∑ q : Fin (c.cut r), c.wt (c.ex q) * (c.dl (c.ex q) (m (c.outIdx q)) * c.act (h2F u m q)))
        * c.dact (h2F u m r)))
termination_by s
decreasing_by
  all_goals
    have h1 := c.cut_le s
    have h2 := Fin.isLt r
    first
      | omega
      | (have h3 := c.cut_le r
         have h4 := Fin.isLt q
         omega)

/-- The readout weights seen by sub-step s: v = v_0 − η Σ_(r<cut s) wt_r ℓ'_r(f_r) act(h2_r). -/
def vF (u m : ℕ → ℝ) (s : ℕ) : ℝ :=
  u c.d - c.η * ∑ q : Fin (c.cut s), c.wt (c.ex q) * (c.dl (c.ex q) (m (c.outIdx q)) * c.act (c.h2F u m q))

/-- δh2_s = ℓ'_s(f_s) v act'(h2_s). -/
def d2F (u m : ℕ → ℝ) (s : ℕ) : ℝ :=
  c.dl (c.ex s) (m (c.outIdx s)) * c.vF u m s * c.dact (c.h2F u m s)

/-- Block coordinates of an instruction k ≥ o: sub-step and position. -/
def stepOf (k : ℕ) : ℕ := (k - c.o) / c.bsz
def posOf (k : ℕ) : ℕ := (k - c.o) % c.bsz

/-- The uses of W: forward on act(h1_s) (every sub-step), transposed on δh2_s (batch sub-steps only: s < N and
    ex s < B; the evaluation sub-steps have no transposed use, their instruction is a placeholder with input 1). -/
def isW (k : ℕ) : Prop := c.o ≤ k ∧ (c.posOf k = c.N ∨ (c.posOf k = 2 * c.N + 2 ∧ c.stepOf k < c.N ∧ c.ex (c.stepOf k) < c.B))

instance (k : ℕ) : Decidable (c.isW k) := by unfold isW; infer_instance

/-- Matrices: 0 = W; every other instruction k < K has its own matrix k + 1. -/
def tMat (k : ℕ) : Fin (c.K + 1) := if c.isW k then 0 else ⟨min (k + 1) c.K, by omega⟩

/-- The transposed uses. -/
def tTr (k : ℕ) : Bool := decide (c.o ≤ k ∧ c.posOf k = 2 * c.N + 2 ∧ c.stepOf k < c.N ∧ c.ex (c.stepOf k) < c.B)

/-- Inputs: x^(fIdx s) = act(h1_s), x^(bIdx s) = δh2_s, constant 1 otherwise. -/
def tPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  if c.o ≤ k ∧ c.posOf k = c.N then c.act (c.h1F (eg u) (eg m) (c.stepOf k))
  else if c.o ≤ k ∧ c.posOf k = 2 * c.N + 2 ∧ c.stepOf k < c.N ∧ c.ex (c.stepOf k) < c.B then c.d2F (eg u) (eg m) (c.stepOf k)
  else 1

/-- Moments: ⟨act h1_r, act h1_s⟩ (r < cut s), f_s = ⟨v, act(h2_s)⟩, ⟨δh2_r, δh2_s⟩ (r < cut s), 0 otherwise. -/
def tPsi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  if c.o ≤ k ∧ c.posOf k < c.N ∧ c.posOf k < c.cut (c.stepOf k) then
    c.act (c.h1F (eg u) (eg m) (c.posOf k)) * c.act (c.h1F (eg u) (eg m) (c.stepOf k))
  else if c.o ≤ k ∧ c.posOf k = c.N + 1 then
    c.vF (eg u) (eg m) (c.stepOf k) * c.act (c.h2F (eg u) (eg m) (c.stepOf k))
  else if c.o ≤ k ∧ c.N + 2 ≤ c.posOf k ∧ c.posOf k < 2 * c.N + 2 ∧ c.posOf k - (c.N + 2) < c.cut (c.stepOf k) then
    c.d2F (eg u) (eg m) (c.posOf k - (c.N + 2)) * c.d2F (eg u) (eg m) (c.stepOf k)
  else 0

lemma lt_of_cut {r s : ℕ} (h : r < c.cut s) : r < s := lt_of_lt_of_le h (c.cut_le s)

lemma lt_of_cut2 {q r s : ℕ} (hq : q < c.cut r) (hr : r < c.cut s) : q < s := by
  have := c.cut_le r
  have := c.cut_le s
  omega

lemma h1F_eq (u m : ℕ → ℝ) (s : ℕ) :
    c.h1F u m s = (∑ j : Fin c.d, c.X (c.ex s) j * u j)
      - c.η * ∑ r : Fin (c.cut s), c.wt (c.ex r) * (c.gram (c.ex r) (c.ex s) *
          ((u (c.bIdx r) - c.η * ∑ q : Fin (c.cut r), c.wt (c.ex q) * (m (c.qIdx q r) * c.act (c.h1F u m q)))
            * c.dact (c.h1F u m r))) := by
  rw [h1F]

lemma h2F_eq (u m : ℕ → ℝ) (s : ℕ) :
    c.h2F u m s = u (c.fIdx s) - c.η * ∑ r : Fin (c.cut s), c.wt (c.ex r) * (m (c.pIdx r s) * c.d2F u m r) := by
  rw [h2F]
  rfl

end Cfg

end TensorEngine.BatchLimit
