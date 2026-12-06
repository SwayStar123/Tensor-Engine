/- Finite-width execution with an abstract coherent W-gradient history. -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.SpanBatch.Cols
import TensorEngine.Proofs.MuonBatch.Net
import TensorEngine.Proofs.SpanBatch.RowsProg

set_option linter.deprecated false

open Finset Matrix
open TensorEngine.BatchLimit (meanGradU batchMean)

noncomputable section

namespace TensorEngine.Programs.GenX.SpanBatch

open MuonBatch


/-! ### Coordinates -/

section Coord

variable (act dact : ℝ → ℝ) {n d : ℕ}

lemma nz_of {n : ℕ} (i : Fin n) : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'

variable (dl : ℕ → ℝ → ℝ) (C : Cfg)

/-- One SGD step on U changes h1 on x' by −(η/B) Σ_b δx1_b act'(h1_b) ⟨x_b, x'⟩. -/
lemma netH1_stepU (η : ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ)
    (x' : Fin C.d → ℝ) (i : Fin n) :
    BatchLimit.netH1 (bStepU C act dact dl η W U v) x' i = BatchLimit.netH1 U x' i - η * (1 / (C.B : ℝ)) * ∑ b : Fin C.B,
      (BatchLimit.netDx1 act dact (dl b) W U v (C.x b) i * dact (BatchLimit.netH1 U (C.x b) i)) * ∑ k, C.x b k * x' k := by
  have hn := nz_of i
  simp only [BatchLimit.netH1_apply, bStepU, meanGradU, batchMean, BatchLimit.netGradU, sub_mul, Finset.sum_sub_distrib]
  congr 1
  simp only [Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun b _ => ?_
  refine Finset.sum_congr rfl fun k _ => ?_
  field_simp

end Coord

section Exec

variable (C : Cfg) (c : ℕ → ℝ) (K : Core C.B) (act dact : ℝ → ℝ)
  (dl : ℕ → ℝ → ℝ) (η lam : ℝ) {n : ℕ} (Ws : Idx (C.lay.tK + 1) n → ℝ)

/-- The coherent W-gradient, summed over the batch before averaging. -/
def gradient (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) :
    Fin n → Fin n → ℝ :=
  fun i j => ∑ b : Fin C.B, BatchLimit.netDelta2 act dact (dl b) W U v (C.x b) i
    * act (BatchLimit.netH1 U (C.x b) j)

variable (F : MatMap)

local notation "RW" => row C c K act dact dl η lam Ws
local notation "MO" => moments C c K act dact dl η lam Ws
local notation "XX " s:max j:max => act (h1 C c K act dact η lam (RW j) MO s)
local notation "DD " s:max i:max => delta C c K act dact dl η lam (RW i) MO s
local notation "CC" => K MO

/-- Train U and v by batch-mean SGD and W by the history map. -/
def state : ℕ → (Fin n → Fin C.d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) × (ℕ → Fin n → Fin n → ℝ)
  | 0 => (fun i k => RW i k, blk Ws 0, fun i => RW i C.d, fun _ _ _ => 0)
  | t + 1 =>
    let S := state t
    let G := fun s => if s = t then gradient C act dact dl S.2.1 S.1 S.2.2.1 else S.2.2.2 s
    (bStepU C act dact dl η S.2.1 S.1 S.2.2.1, F n t S.2.1 (fun s => G s),
      bStepV C act dl η S.2.1 S.1 S.2.2.1, G)

local notation "ST" => state C c K act dact dl η lam Ws F

/-- The state invariant: hidden signals, gradient history, and both actions of W. -/
def Inv (t : ℕ) : Prop :=
  (∀ b < C.B, ∀ i, BatchLimit.netH1 (ST t).1 (C.x b) i = h1 C c K act dact η lam (RW i) MO (t * C.B + b)) ∧
  (∀ i, (ST t).2.2.1 i = readout C c K act dact dl η lam (RW i) MO (t * C.B)) ∧
  (∀ s < t, ∀ i j, (ST t).2.2.2 s i j = ∑ a : Fin C.B, DD (s * C.B + a) i * XX (s * C.B + a) j) ∧
  (∀ (x : Fin n → ℝ) i, (∑ j, (ST t).2.1 i j * x j) * (1 / Real.sqrt n)
      = decay c 0 t * ((∑ j, blk Ws 0 i j * x j) * (1 / Real.sqrt n))
        - lam * ∑ w : Fin t, decay c (w + 1) t * ∑ s : Fin ((w + 1) * C.B),
            (∑ r : Fin ((w + 1) * C.B), CC w s r * ((∑ j, XX r j * x j) / n)) * DD s i) ∧
  (∀ (y : Fin n → ℝ) j, (∑ l, y l * (ST t).2.1 l j) * (1 / Real.sqrt n)
      = decay c 0 t * ((∑ l, y l * blk Ws 0 l j) * (1 / Real.sqrt n))
        - lam * ∑ w : Fin t, decay c (w + 1) t * ∑ r : Fin ((w + 1) * C.B),
            (∑ s : Fin ((w + 1) * C.B), CC w s r * ((∑ l, DD s l * y l) / n)) * XX r j)

lemma inv_zero : Inv C c K act dact dl η lam Ws F 0 := by
  refine ⟨fun b hb i => ?_, fun i => ?_, fun s hs => (Nat.not_lt_zero s hs).elim, fun x i => ?_, fun y j => ?_⟩
  · rw [h1_col C c K act dact η lam _ _ 0 hb, BatchLimit.netH1_apply]
    simp only [state, Finset.univ_eq_empty, Finset.sum_empty, mul_zero, sub_zero]
    exact Finset.sum_congr rfl fun j _ => mul_comm _ _
  · simp [state, readout, Nat.zero_div]
  · simp [state, decay]
  · simp [state, decay]

variable {C c K act dact dl η lam Ws F}
variable (hK : Causal C K)
include hK

lemma inv_h2 {t : ℕ} (htT : t ≤ C.T) (hI : Inv C c K act dact dl η lam Ws F t) {b : ℕ} (hb : b < C.B)
    (i : Fin n) :
    BatchLimit.netH2 act (ST t).2.1 (ST t).1 (C.x b) i = h2 C c K act dact dl η lam (RW i) MO (t * C.B + b) := by
  obtain ⟨h1, -, -, h4, -⟩ := hI
  have hp := lt_nb htT hb
  rw [BatchLimit.netH2_apply]
  simp_rw [h1 b hb]
  rw [h4, h2_col C c K act dact dl η lam _ _ t hb,
    ← rows_fIdx C c K act dact dl η lam Ws hK hp i]
  congr 2
  refine Finset.sum_congr rfl fun w _ => congrArg (decay c (w + 1) t * ·) (Finset.sum_congr rfl fun s _ => ?_)
  congr 1
  refine Finset.sum_congr rfl fun r _ => ?_
  have hw := w.isLt
  have hr := r.isLt
  rw [moments_p C c K act dact dl η lam Ws hK (by have := N_le_col (C := C) (b := b) hw; omega)
    (lt_S_of' htT hw hr) hp]

lemma inv_out {t : ℕ} (htT : t ≤ C.T) (hI : Inv C c K act dact dl η lam Ws F t) {b : ℕ} (hb : b < C.B) :
    BatchLimit.netOut act (ST t).2.1 (ST t).1 (ST t).2.2.1 (C.x b) = MO (C.lay.outIdx (t * C.B + b)) := by
  rw [BatchLimit.netOut_apply, moments_out C c K act dact dl η lam Ws hK (lt_nb htT hb), mul_one_div]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [hI.2.1 i, readout_col C c K act dact dl η lam _ _ t hb, inv_h2 hK htT hI hb i]

lemma inv_delta {t : ℕ} (htT : t ≤ C.T) (hI : Inv C c K act dact dl η lam Ws F t) {b : ℕ} (hb : b < C.B)
    (i : Fin n) :
    BatchLimit.netDelta2 act dact (dl b) (ST t).2.1 (ST t).1 (ST t).2.2.1 (C.x b) i = DD (t * C.B + b) i := by
  unfold BatchLimit.netDelta2 delta
  rw [Nat.mul_add_mod_of_lt hb, inv_out hK htT hI hb, hI.2.1 i, readout_col C c K act dact dl η lam _ _ t hb,
    inv_h2 hK htT hI hb i]

lemma inv_dx1 {t : ℕ} (htT : t < C.T) (hI : Inv C c K act dact dl η lam Ws F t) {b : ℕ} (hb : b < C.B)
    (i : Fin n) :
    BatchLimit.netDx1 act dact (dl b) (ST t).2.1 (ST t).1 (ST t).2.2.1 (C.x b) i
      = dx1 C c K act dact η lam (RW i) MO t b := by
  rw [BatchLimit.netDx1_apply]
  simp_rw [inv_delta hK htT.le hI hb]
  unfold dx1
  rw [hI.2.2.2.2 (fun l => DD (t * C.B + b) l) i,
    rows_bIdx C c K act dact dl η lam Ws hK (lt_S htT hb) i]
  congr 2
  refine Finset.sum_congr rfl fun w _ => congrArg (decay c (w + 1) t * ·) (Finset.sum_congr rfl fun r _ => ?_)
  congr 1
  refine Finset.sum_congr rfl fun s _ => ?_
  have hw := w.isLt
  have hs := s.isLt
  rw [moments_q C c K act dact dl η lam Ws hK (by have := N_le_col (C := C) (b := b) hw; omega)
    (lt_S_of' htT.le hw hs) (lt_nb htT.le hb)]

lemma inv_grad {t : ℕ} (htT : t ≤ C.T) (hI : Inv C c K act dact dl η lam Ws F t) (i j : Fin n) :
    gradient C act dact dl (ST t).2.1 (ST t).1 (ST t).2.2.1 i j
      = ∑ a : Fin C.B, DD (t * C.B + a) i * XX (t * C.B + a) j := by
  unfold gradient
  exact Finset.sum_congr rfl fun a _ => by rw [inv_delta hK htT hI a.isLt i, hI.1 a a.isLt j]

end Exec

end TensorEngine.Programs.GenX.SpanBatch
