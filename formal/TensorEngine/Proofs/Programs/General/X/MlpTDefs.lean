/- NETSOR⊤+ program of T μP SGD steps of an MLP with an n x n hidden matrix W (definitions; statements in
   `MlpT.lean`).

   Network x ↦ ⟨v, act(W act(U x)/√n)⟩_n trained on one input ξ (|ξ| = 1) for T SGD steps with learning rate η n on
   U, W and v. With W_t = W_0 − η Σ_(s<t) δh2_s x1_sᵀ/√n, U_t ξ = U_0 ξ − η Σ_(s<t) δh1_s and
   v_t = v_0 − η Σ_(s<t) ℓ'(f_s) act(h2_s), every quantity is a function of the G-vars of W_0 (forward on x1_t,
   transposed on δh2_t) and of scalar moments:
     h1_0 = g_0 (= U_0 ξ),   v = g_1,
     x1_t = act(h1_t),   h2_t = (W_0 x1_t/√n) − η Σ_(r<t) ⟨x1_r, x1_t⟩_n δh2_r,   f_t = ⟨v_t, act(h2_t)⟩_n,
     δh2_t = ℓ'(f_t) v_t act'(h2_t),   δx1_t = (W_0ᵀ δh2_t/√n) − η Σ_(r<t) ⟨δh2_r, δh2_t⟩_n x1_r,
     h1_(t+1) = h1_t − η δx1_t act'(h1_t).
   Layout: instructions 0 (A 1: h1_0) and 1 (C 1: v), then T + 1 blocks of `bsz T = 2T + 3` instructions; block t
   starts at 2 + t·bsz: positions r < T host the moments ⟨x1_r, x1_t⟩ (r < t), T is W forward on x1_t (`fIdx`), T + 1
   hosts f_t (`outIdx`), T + 2 + r host ⟨δh2_r, δh2_t⟩ (r < t), 2T + 2 is W transposed on δh2_t (`bIdx`, t < T).
   Every instruction that is not a use of W has its own fresh matrix with the constant input 1 (a placeholder: a
   moment of stage b is visible only to the inputs of later stages). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MDefs
import TensorEngine.Proofs.Programs.General.X.MlpDefs

noncomputable section

namespace TensorEngine.Programs.GenX

section MlpT

variable (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ)

/-- Block size. -/
def bsz : ℕ := 2 * T + 3

/-- W forward on x1_t. -/
def fIdx (t : ℕ) : ℕ := 2 + (T + bsz T * t)

/-- Host of the output moment f_t. -/
def outIdx (t : ℕ) : ℕ := 2 + (T + 1 + bsz T * t)

/-- Host of the moment ⟨x1_r, x1_t⟩. -/
def pIdx (r t : ℕ) : ℕ := 2 + (r + bsz T * t)

/-- Host of the moment ⟨δh2_r, δh2_t⟩. -/
def qIdx (r t : ℕ) : ℕ := 2 + (T + 2 + r + bsz T * t)

/-- W transposed on δh2_t. -/
def bIdx (t : ℕ) : ℕ := 2 + (2 * T + 2 + bsz T * t)

/-- The number of instructions. -/
def tK : ℕ := 2 + bsz T * (T + 1)

/-- h1_t from the G-vars (by index, `u`) and the moments (by index, `m`). -/
def h1F (u m : ℕ → ℝ) : ℕ → ℝ
  | 0 => u 0
  | t + 1 => h1F u m t
      - η * (u (bIdx T t) - η * ∑ r : Fin t, m (qIdx T r t) * act (h1F u m r)) * dact (h1F u m t)
termination_by t => t
decreasing_by all_goals first | exact Nat.lt_succ_self _ | exact Nat.lt_succ_of_lt (Fin.isLt _)

/-- h2_t from the G-vars and the moments (with v_r = v_0 − η Σ_(s<r) ℓ'(f_s) act(h2_s) inside δh2_r). -/
def h2F (u m : ℕ → ℝ) (t : ℕ) : ℝ :=
  u (fIdx T t) - η * ∑ r : Fin t, m (pIdx T r t) * (dl (m (outIdx T r))
      * (u 1 - η * ∑ s : Fin r, dl (m (outIdx T s)) * act (h2F u m s)) * dact (h2F u m r))
termination_by t
decreasing_by all_goals first | exact r.isLt | exact (Fin.isLt _).trans r.isLt

/-- The readout weights at step t: v_t = v_0 − η Σ_(s<t) ℓ'(f_s) act(h2_s). -/
def vF (u m : ℕ → ℝ) (t : ℕ) : ℝ :=
  u 1 - η * ∑ s : Fin t, dl (m (outIdx T s)) * act (h2F act dact dl η T u m s)

/-- δh2_t = ℓ'(f_t) v_t act'(h2_t). -/
def d2F (u m : ℕ → ℝ) (t : ℕ) : ℝ :=
  dl (m (outIdx T t)) * vF act dact dl η T u m t * dact (h2F act dact dl η T u m t)

/-- Block coordinates of an instruction k ≥ 2: step and position. -/
def stepOf (k : ℕ) : ℕ := (k - 2) / bsz T
def posOf (k : ℕ) : ℕ := (k - 2) % bsz T

/-- The uses of W: forward on x1_t (any t), transposed on δh2_t (t < T). -/
def isW (k : ℕ) : Prop := 2 ≤ k ∧ (posOf T k = T ∨ (posOf T k = 2 * T + 2 ∧ stepOf T k < T))

instance (k : ℕ) : Decidable (isW T k) := by unfold isW; infer_instance

/-- Matrices: 0 = W; every other instruction k < tK has its own matrix k + 1. -/
def tMat (k : ℕ) : Fin (tK T + 1) := if isW T k then 0 else ⟨min (k + 1) (tK T), by omega⟩

/-- The transposed uses. -/
def tTr (k : ℕ) : Bool := decide (2 ≤ k ∧ posOf T k = 2 * T + 2 ∧ stepOf T k < T)

/-- Inputs: x^(fIdx t) = act(h1_t), x^(bIdx t) = δh2_t, constant 1 otherwise. -/
def tPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  if 2 ≤ k ∧ posOf T k = T then act (h1F act dact η T (eg u) (eg m) (stepOf T k))
  else if 2 ≤ k ∧ posOf T k = 2 * T + 2 ∧ stepOf T k < T then d2F act dact dl η T (eg u) (eg m) (stepOf T k)
  else 1

/-- Moments: ⟨x1_r, x1_t⟩ (r < t), f_t = ⟨v_t, act(h2_t)⟩, ⟨δh2_r, δh2_t⟩ (r < t), 0 otherwise. -/
def tPsi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  if 2 ≤ k ∧ posOf T k < T ∧ posOf T k < stepOf T k then
    act (h1F act dact η T (eg u) (eg m) (posOf T k)) * act (h1F act dact η T (eg u) (eg m) (stepOf T k))
  else if 2 ≤ k ∧ posOf T k = T + 1 then
    vF act dact dl η T (eg u) (eg m) (stepOf T k) * act (h2F act dact dl η T (eg u) (eg m) (stepOf T k))
  else if 2 ≤ k ∧ T + 2 ≤ posOf T k ∧ posOf T k < 2 * T + 2 ∧ posOf T k - (T + 2) < stepOf T k then
    d2F act dact dl η T (eg u) (eg m) (posOf T k - (T + 2)) * d2F act dact dl η T (eg u) (eg m) (stepOf T k)
  else 0

end MlpT

/-! ### The program's arrays and the executed T-step training (statements in `MlpTExec.lean`) -/

section Exec

variable (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) {n : ℕ} (Ws : Idx (tK T + 1) n → ℝ)

/-- The G-vars of the T-step program at width n. -/
abbrev tG : Fin n → Fin (tK T) → ℝ :=
  gvarsT (tMat T) (tTr T) (xM (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T)) n (tK T) Ws

/-- The empirical moments of the T-step program, by index. -/
abbrev tMo : ℕ → ℝ := fun b => momF (tPsi act dact dl η T) (tG act dact dl η T Ws) b

/-- The row of the full array, by index. -/
abbrev tRw (j : Fin n) : ℕ → ℝ := eg (tG act dact dl η T Ws j)

/-- The executed network's weights after t SGD steps on x0 = (1, 0), starting from the program's arrays:
    U = [g0, 0], W = W_0 (matrix 0), v = g1. -/
def tState : ℕ → (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)
  | 0 => (fun i => ![tRw act dact dl η T Ws i 0, 0], blk Ws 0, fun i => tRw act dact dl η T Ws i 1)
  | t + 1 => (netStepU act dact dl η (tState t).2.1 (tState t).1 (tState t).2.2 ![1, 0],
      netStepW act dact dl η (tState t).2.1 (tState t).1 (tState t).2.2 ![1, 0],
      netStepV act dl η (tState t).2.1 (tState t).1 (tState t).2.2 ![1, 0])

end Exec

end TensorEngine.Programs.GenX
