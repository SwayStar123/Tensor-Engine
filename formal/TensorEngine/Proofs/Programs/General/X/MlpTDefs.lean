/- Fixed-horizon GenX MLP for linear entry filters and diagonal matrix span maps.

   Block t stores the overlaps of the current right factors with the previous right factors, the forward use
   of W₀, the output moment, the left-factor overlaps, and the transposed use of W₀. The two initial rows
   are the input and readout weights. Retention and accumulated history coefficients account for W − W₀
   without introducing new random matrix uses. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MlpDefs
import TensorEngine.Proofs.Programs.UpdateMap.LinearFilter
import TensorEngine.Proofs.Programs.UpdateMap.History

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

/-- The first layer from the initialized matrix products and the past moments. -/
def filterH1 (U W : LinearFilter) (u m : ℕ → ℝ) : ℕ → ℝ
  | 0 => u 0
  | t + 1 => U.ent t (filterH1 U W u m t) fun s =>
    (W.base s * u (bIdx T s) + ∑ r : Fin s, W.weight s r *
      (m (qIdx T r s) * act (filterH1 U W u m r))) * dact (filterH1 U W u m s)
termination_by t => t
decreasing_by all_goals first | exact Nat.lt_succ_self _ | exact s.isLt | exact r.isLt.trans s.isLt

/-- The second layer from the initialized matrix products and the past moments. -/
def filterH2 (W V : LinearFilter) (u m : ℕ → ℝ) (t : ℕ) : ℝ :=
  W.base t * u (fIdx T t) + ∑ r : Fin t, W.weight t r * (m (pIdx T r t) * (dl (m (outIdx T r))
      * (V.base r * u 1 + ∑ s : Fin r, V.weight r s * (dl (m (outIdx T s)) * act (filterH2 W V u m s)))
      * dact (filterH2 W V u m r)))
termination_by t
decreasing_by all_goals first | exact r.isLt | exact (Fin.isLt _).trans r.isLt

/-- Readout weights from the row and its past outputs. -/
def filterV (W V : LinearFilter) (u m : ℕ → ℝ) (t : ℕ) : ℝ :=
  V.base t * u 1 + ∑ s : Fin t, V.weight t s *
    (dl (m (outIdx T s)) * act (filterH2 act dact dl T W V u m s))

/-- The left factor of the coherent hidden-matrix gradient. -/
def filterD2 (W V : LinearFilter) (u m : ℕ → ℝ) (t : ℕ) : ℝ :=
  dl (m (outIdx T t)) * filterV act dact dl T W V u m t * dact (filterH2 act dact dl T W V u m t)

lemma filterH2_eq {act dact dl T} {W V : LinearFilter} (u m : ℕ → ℝ) (t : ℕ) :
    filterH2 act dact dl T W V u m t = W.base t * u (fIdx T t) +
      ∑ r : Fin t, W.weight t r * (m (pIdx T r t) * filterD2 act dact dl T W V u m r) := by
  conv_lhs => rw [filterH2]
  rfl

abbrev h1F (act dact : ℝ → ℝ) (η : ℝ) (T : ℕ) := filterH1 act dact T (LinearFilter.sgd η) (LinearFilter.sgd η)
abbrev h2F (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) := filterH2 act dact dl T (LinearFilter.sgd η) (LinearFilter.sgd η)
abbrev vF (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) := filterV act dact dl T (LinearFilter.sgd η) (LinearFilter.sgd η)
abbrev d2F (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) := filterD2 act dact dl T (LinearFilter.sgd η) (LinearFilter.sgd η)

section SgdRows

variable {act dact dl η T}

lemma h1F_succ (u m : ℕ → ℝ) (t : ℕ) :
    h1F act dact η T u m (t + 1) = h1F act dact η T u m t
      - η * (u (bIdx T t) - η * ∑ r : Fin t, m (qIdx T r t) * act (h1F act dact η T u m r))
        * dact (h1F act dact η T u m t) := by
  rw [h1F, filterH1, LinearFilter.sgd_ent_apply]
  simp only [LinearFilter.base_sgd, one_mul, Fin.val_last, LinearFilter.weight_sgd, ← Finset.mul_sum]
  ring

lemma h1F_zero (u m : ℕ → ℝ) : h1F act dact η T u m 0 = u 0 := by rw [h1F, filterH1]

lemma vF_eq (u m : ℕ → ℝ) (t : ℕ) :
    vF act dact dl η T u m t = u 1 - η * ∑ s : Fin t,
      dl (m (outIdx T s)) * act (h2F act dact dl η T u m s) := by
  simp only [vF, filterV, LinearFilter.base_sgd, one_mul, LinearFilter.weight_sgd, ← Finset.mul_sum]
  ring

lemma d2F_eq (u m : ℕ → ℝ) (t : ℕ) :
    d2F act dact dl η T u m t = dl (m (outIdx T t)) *
      vF act dact dl η T u m t * dact (h2F act dact dl η T u m t) := rfl

lemma h2F_unroll (u m : ℕ → ℝ) (t : ℕ) :
    h2F act dact dl η T u m t = u (fIdx T t) - η * ∑ r : Fin t, m (pIdx T r t)
      * (dl (m (outIdx T r)) * (u 1 - η * ∑ s : Fin r, dl (m (outIdx T s)) * act (h2F act dact dl η T u m s))
        * dact (h2F act dact dl η T u m r)) := by
  conv_lhs => rw [h2F, filterH2]
  simp only [LinearFilter.base_sgd, one_mul, LinearFilter.weight_sgd, sub_eq_add_neg, Finset.mul_sum, ← Finset.sum_neg_distrib, neg_mul]

lemma h2F_eq (u m : ℕ → ℝ) (t : ℕ) :
    h2F act dact dl η T u m t = u (fIdx T t)
      - η * ∑ r : Fin t, m (pIdx T r t) * d2F act dact dl η T u m r := by
  rw [h2F_unroll]
  simp only [d2F, filterD2, vF_eq]

end SgdRows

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
def filterPhi (U W V : LinearFilter) : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  if 2 ≤ k ∧ posOf T k = T then act (filterH1 act dact T U W (eg u) (eg m) (stepOf T k))
  else if 2 ≤ k ∧ posOf T k = 2 * T + 2 ∧ stepOf T k < T then filterD2 act dact dl T W V (eg u) (eg m) (stepOf T k)
  else 1

/-- Moments: ⟨x1_r, x1_t⟩ (r < t), f_t = ⟨v_t, act(h2_t)⟩, ⟨δh2_r, δh2_t⟩ (r < t), 0 otherwise. -/
def filterPsi (U W V : LinearFilter) : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  if 2 ≤ k ∧ posOf T k < T ∧ posOf T k < stepOf T k then
    act (filterH1 act dact T U W (eg u) (eg m) (posOf T k)) * act (filterH1 act dact T U W (eg u) (eg m) (stepOf T k))
  else if 2 ≤ k ∧ posOf T k = T + 1 then
    filterV act dact dl T W V (eg u) (eg m) (stepOf T k) * act (filterH2 act dact dl T W V (eg u) (eg m) (stepOf T k))
  else if 2 ≤ k ∧ T + 2 ≤ posOf T k ∧ posOf T k < 2 * T + 2 ∧ posOf T k - (T + 2) < stepOf T k then
    filterD2 act dact dl T W V (eg u) (eg m) (posOf T k - (T + 2)) * filterD2 act dact dl T W V (eg u) (eg m) (stepOf T k)
  else 0

abbrev tPhi (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) := filterPhi act dact dl T (LinearFilter.sgd η) (LinearFilter.sgd η) (LinearFilter.sgd η)
abbrev tPsi (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) := filterPsi act dact dl T (LinearFilter.sgd η) (LinearFilter.sgd η) (LinearFilter.sgd η)

end MlpT

/-! ### The program's arrays and the executed T-step training (statements in `MlpTExec.lean`) -/

/-- The trainable arrays of the finite-width network. -/
abbrev NetState (n : ℕ) := (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)

/-- Coherent gradients on the single training input (1, 0). -/
def trainCoherentGrad (act dact dl : ℝ → ℝ) {n : ℕ} (s : NetState n) : NetState n :=
  let (u, w, v) := s
  let x : Fin 2 → ℝ := ![1, 0]
  (fun i j => netDx1 act dact dl w u v x i * dact (netH1 u x i) * x j,
    fun i j => netDelta2 act dact dl w u v x i * act (netH1 u x j),
    fun i => dl (netOut act w u v x) * act (netH2 act w u x i))

/-- The updates act on coherent gradients with the μP width factors removed. -/
def trainHistoryStep (act dact dl : ℝ → ℝ) (U : EntMap) (W : MatMap) (V : EntMap)
    {n : ℕ} (t : ℕ) (state : ℕ → NetState n) : NetState n :=
  let grad := fun r : Fin (t + 1) => trainCoherentGrad act dact dl (state r)
  (fun i j => historyStep (fun s => s.1 i j) U t (state t) grad,
    historyStep (fun s => s.2.1) (W n) t (state t) grad,
    fun i => historyStep (fun s => s.2.2 i) V t (state t) grad)

section Exec

variable (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) {n : ℕ} (Ws : Idx (tK T + 1) n → ℝ)

/-- The G-vars of the T-step program at width n. -/
abbrev filterG (act dact dl : ℝ → ℝ) (T : ℕ) (U W V : LinearFilter) {n : ℕ} (Ws : Idx (tK T + 1) n → ℝ) : Fin n → Fin (tK T) → ℝ :=
  gvarsT (tMat T) (tTr T) (xM (fun _ => 1) (filterPhi act dact dl T U W V) (filterPsi act dact dl T U W V)) n (tK T) Ws

/-- The empirical moments of the T-step program, by index. -/
abbrev filterMo (act dact dl : ℝ → ℝ) (T : ℕ) (U W V : LinearFilter) {n : ℕ} (Ws : Idx (tK T + 1) n → ℝ) : ℕ → ℝ := fun b => momF (filterPsi act dact dl T U W V) (filterG act dact dl T U W V Ws) b

/-- The row of the full array, by index. -/
abbrev filterRow (act dact dl : ℝ → ℝ) (T : ℕ) (U W V : LinearFilter) {n : ℕ} (Ws : Idx (tK T + 1) n → ℝ) (j : Fin n) : ℕ → ℝ := eg (filterG act dact dl T U W V Ws j)

abbrev tG := filterG act dact dl T (LinearFilter.sgd η) (LinearFilter.sgd η) (LinearFilter.sgd η) Ws
abbrev tMo := filterMo act dact dl T (LinearFilter.sgd η) (LinearFilter.sgd η) (LinearFilter.sgd η) Ws
abbrev tRw := filterRow act dact dl T (LinearFilter.sgd η) (LinearFilter.sgd η) (LinearFilter.sgd η) Ws

/-- The executed network's weights after t SGD steps on x0 = (1, 0), starting from the program's arrays:
    U = [g0, 0], W = W_0 (matrix 0), v = g1. -/
def tState : ℕ → (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)
  | 0 => (fun i => ![tRw act dact dl η T Ws i 0, 0], blk Ws 0, fun i => tRw act dact dl η T Ws i 1)
  | t + 1 => (netStepU act dact dl η (tState t).2.1 (tState t).1 (tState t).2.2 ![1, 0],
      netStepW act dact dl η (tState t).2.1 (tState t).1 (tState t).2.2 ![1, 0],
      netStepV act dl η (tState t).2.1 (tState t).1 (tState t).2.2 ![1, 0])

end Exec

end TensorEngine.Programs.GenX
