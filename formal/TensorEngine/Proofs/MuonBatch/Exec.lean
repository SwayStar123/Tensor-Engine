/- The batch Muon program (`Defs.lean`) IS T executed training steps: Muon (`Ops.orthogonalise`, Nesterov momentum)
   on the hidden matrix W, μP SGD on U and v, all on the gradient of the batch-mean loss over B inputs. Induction on
   the steps with the invariant `muInv`: the first layer on every x_b is h1_(tB + b), the readout is v_t, the
   momentum buffer is Σ_(s<t) μ^(t−1−s) G_s, and W_t acts as W_0 − λ√n Σ_(w<t) A_w (R_w/n) B_wᵀ
   (`orthogonalise_core` with K = (w + 1) B columns). Every width n ≥ 1, every weight value, B ≥ 1. -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.MuonBatch.Cols
import TensorEngine.Proofs.MuonBatch.Net
import TensorEngine.Proofs.MuonBatch.RowsProg

set_option linter.deprecated false

open Finset Matrix

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open TensorEngine.Programs.GenX.Muon (muonStep nzExec orthogonalise_core gramN)

/-! ### Coordinates -/

section Coord

variable (act dact : ℝ → ℝ) {n d : ℕ}

lemma nH1_apply (U : Fin n → Fin d → ℝ) (x : Fin d → ℝ) (i : Fin n) : nH1 U x i = ∑ j, U i j * x j := by
  simp [nH1]

lemma nH2_apply (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (x : Fin d → ℝ) (i : Fin n) :
    nH2 act W U x i = (∑ j, W i j * act (nH1 U x j)) * (1 / Real.sqrt n) := by
  simp [nH2]

lemma nOut_apply (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) :
    nOut act W U v x = (∑ i, v i * act (nH2 act W U x i)) * (1 / (n : ℝ)) := by
  simp [nOut]

lemma nDx1_apply (dl : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) (i : Fin n) :
    nDx1 act dact dl W U v x i = (∑ l, nDelta2 act dact dl W U v x l * W l i) * (1 / Real.sqrt n) := by
  simp [nDx1]

lemma nz_of {n : ℕ} (i : Fin n) : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'

variable (dl : ℕ → ℝ → ℝ) (C : Cfg)

/-- One SGD step on U changes h1 on x' by −(η/B) Σ_b δx1_b act'(h1_b) ⟨x_b, x'⟩. -/
lemma nH1_stepU (η : ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ)
    (x' : Fin C.d → ℝ) (i : Fin n) :
    nH1 (bStepU C act dact dl η W U v) x' i = nH1 U x' i - η * (1 / (C.B : ℝ)) * ∑ b : Fin C.B,
      (nDx1 act dact (dl b) W U v (C.x b) i * dact (nH1 U (C.x b) i)) * ∑ k, C.x b k * x' k := by
  have hn := nz_of i
  simp only [nH1_apply, bStepU, bGradU, nGradU, sub_mul, Finset.sum_sub_distrib]
  congr 1
  simp only [Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun b _ => ?_
  refine Finset.sum_congr rfl fun k _ => ?_
  field_simp

end Coord

/-! ### The executed steps -/

section Exec

variable (C : Cfg) (μ : ℝ) (ks : ℕ) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam ε0 : ℝ) {n : ℕ}
  (Ws : Idx (C.lay.tK + 1) n → ℝ)

/-- Row i of the program (executed normalisation). -/
local notation "RW" => muRw C μ ks (nzExec ε0) act dact dl η lam Ws
/-- The program's moments. -/
local notation "MO" => muMo C μ ks (nzExec ε0) act dact dl η lam Ws
/-- x_s = act(h1_s) at row j. -/
local notation "XX " s:max j:max => act (h1B C μ ks (nzExec ε0) act dact η lam (RW j) MO s)
/-- δh2_s at row i. -/
local notation "DD " s:max i:max => d2B C μ ks (nzExec ε0) act dact dl η lam (RW i) MO s
/-- The core R_w. -/
local notation "CC" => coreB C μ ks (nzExec ε0) MO
/-- The executed state after t steps. -/
local notation "ST" => muState C μ ks act dact dl η lam Ws ε0

/-- The invariant after t executed steps. -/
def muInv (t : ℕ) : Prop :=
  (∀ b < C.B, ∀ i, nH1 (ST t).1 (C.x b) i = h1B C μ ks (nzExec ε0) act dact η lam (RW i) MO (t * C.B + b)) ∧
  (∀ i, (ST t).2.2.1 i = vB C μ ks (nzExec ε0) act dact dl η lam (RW i) MO (t * C.B)) ∧
  (∀ i j, (ST t).2.2.2 i j
      = ∑ s : Fin t, μ ^ (t - 1 - s) * (1 / (C.B : ℝ) * ∑ a : Fin C.B,
          1 / (n : ℝ) * DD (s * C.B + a) i * XX (s * C.B + a) j * (1 / Real.sqrt n))) ∧
  (∀ (x : Fin n → ℝ) i, (∑ j, (ST t).2.1 i j * x j) * (1 / Real.sqrt n)
      = (∑ j, blk Ws 0 i j * x j) * (1 / Real.sqrt n)
        - lam * ∑ w : Fin t, ∑ s : Fin ((w + 1) * C.B),
            (∑ r : Fin ((w + 1) * C.B), CC w s r * ((∑ j, XX r j * x j) / n)) * DD s i) ∧
  (∀ (y : Fin n → ℝ) j, (∑ l, y l * (ST t).2.1 l j) * (1 / Real.sqrt n)
      = (∑ l, y l * blk Ws 0 l j) * (1 / Real.sqrt n)
        - lam * ∑ w : Fin t, ∑ r : Fin ((w + 1) * C.B),
            (∑ s : Fin ((w + 1) * C.B), CC w s r * ((∑ l, DD s l * y l) / n)) * XX r j)

lemma muInv_zero : muInv C μ ks act dact dl η lam ε0 Ws 0 := by
  refine ⟨fun b hb i => ?_, fun i => ?_, fun i j => ?_, fun x i => ?_, fun y j => ?_⟩
  · rw [h1B_col C μ ks (nzExec ε0) act dact η lam _ _ 0 hb, nH1_apply]
    simp [muState, mul_comm]
  · simp [muState, vB]
  · simp [muState]
  · simp [muState]
  · simp [muState]

variable {C μ ks act dact dl η lam ε0 Ws}

lemma lt_nb {t b : ℕ} (htT : t ≤ C.T) (hb : b < C.B) : t * C.B + b < C.lay.nb := by
  have : t * C.B ≤ C.T * C.B := Nat.mul_le_mul_right _ htT
  show t * C.B + b < C.T * C.B + C.B
  omega

lemma lt_S {t b : ℕ} (htT : t < C.T) (hb : b < C.B) : t * C.B + b < C.lay.S := by
  have : (t + 1) * C.B ≤ C.T * C.B := Nat.mul_le_mul_right _ htT
  show t * C.B + b < C.T * C.B
  have h2 : (t + 1) * C.B = t * C.B + C.B := by ring
  omega

lemma N_le_S' {t w : ℕ} (htT : t ≤ C.T) (hw : w < t) : (w + 1) * C.B ≤ C.lay.S := by
  have : (w + 1) * C.B ≤ C.T * C.B := Nat.mul_le_mul_right _ (by omega)
  exact this

lemma N_le_col {t b w : ℕ} (hw : w < t) : (w + 1) * C.B ≤ t * C.B + b := by
  have : (w + 1) * C.B ≤ t * C.B := Nat.mul_le_mul_right _ hw
  omega

lemma lt_S_of' {t w r : ℕ} (htT : t ≤ C.T) (hw : w < t) (hr : r < (w + 1) * C.B) : r < C.lay.S :=
  lt_of_lt_of_le hr (N_le_S' htT hw)

lemma muInv_h2 {t : ℕ} (htT : t ≤ C.T) (hI : muInv C μ ks act dact dl η lam ε0 Ws t) {b : ℕ} (hb : b < C.B)
    (i : Fin n) :
    nH2 act (ST t).2.1 (ST t).1 (C.x b) i = h2B C μ ks (nzExec ε0) act dact dl η lam (RW i) MO (t * C.B + b) := by
  obtain ⟨h1, -, -, h4, -⟩ := hI
  have hp := lt_nb htT hb
  rw [nH2_apply]
  simp_rw [h1 b hb]
  rw [h4, h2B_col C μ ks (nzExec ε0) act dact dl η lam _ _ t hb,
    ← muG_fIdx C μ ks (nzExec ε0) act dact dl η lam Ws hp i]
  congr 2
  refine Finset.sum_congr rfl fun w _ => Finset.sum_congr rfl fun s _ => ?_
  congr 1
  refine Finset.sum_congr rfl fun r _ => ?_
  have hw := w.isLt
  have hr := r.isLt
  rw [muMo_p C μ ks (nzExec ε0) act dact dl η lam Ws (by have := N_le_col (C := C) (b := b) hw; omega)
    (lt_S_of' htT hw hr) hp]

lemma muInv_out {t : ℕ} (htT : t ≤ C.T) (hI : muInv C μ ks act dact dl η lam ε0 Ws t) {b : ℕ} (hb : b < C.B) :
    nOut act (ST t).2.1 (ST t).1 (ST t).2.2.1 (C.x b) = MO (C.lay.outIdx (t * C.B + b)) := by
  rw [nOut_apply, muMo_out C μ ks (nzExec ε0) act dact dl η lam Ws (lt_nb htT hb), mul_one_div]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [hI.2.1 i, vB_col C μ ks (nzExec ε0) act dact dl η lam _ _ t hb, muInv_h2 htT hI hb i]

lemma muInv_delta2 {t : ℕ} (htT : t ≤ C.T) (hI : muInv C μ ks act dact dl η lam ε0 Ws t) {b : ℕ} (hb : b < C.B)
    (i : Fin n) :
    nDelta2 act dact (dl b) (ST t).2.1 (ST t).1 (ST t).2.2.1 (C.x b) i = DD (t * C.B + b) i := by
  unfold nDelta2 d2B
  rw [Nat.mul_add_mod_of_lt hb, muInv_out htT hI hb, hI.2.1 i, vB_col C μ ks (nzExec ε0) act dact dl η lam _ _ t hb,
    muInv_h2 htT hI hb i]

lemma muInv_dx1 {t : ℕ} (htT : t < C.T) (hI : muInv C μ ks act dact dl η lam ε0 Ws t) {b : ℕ} (hb : b < C.B)
    (i : Fin n) :
    nDx1 act dact (dl b) (ST t).2.1 (ST t).1 (ST t).2.2.1 (C.x b) i
      = dx1B C μ ks (nzExec ε0) act dact η lam (RW i) MO t b := by
  rw [nDx1_apply]
  simp_rw [muInv_delta2 htT.le hI hb]
  unfold dx1B
  rw [hI.2.2.2.2 (fun l => DD (t * C.B + b) l) i,
    muG_bIdx C μ ks (nzExec ε0) act dact dl η lam Ws (lt_S htT hb) i]
  congr 2
  refine Finset.sum_congr rfl fun w _ => Finset.sum_congr rfl fun r _ => ?_
  congr 1
  refine Finset.sum_congr rfl fun s _ => ?_
  have hw := w.isLt
  have hs := s.isLt
  rw [muMo_q C μ ks (nzExec ε0) act dact dl η lam Ws (by have := N_le_col (C := C) (b := b) hw; omega)
    (lt_S_of' htT.le hw hs) (lt_nb htT.le hb)]

lemma muInv_gradW {t : ℕ} (htT : t ≤ C.T) (hI : muInv C μ ks act dact dl η lam ε0 Ws t) (i j : Fin n) :
    bGradW C act dact dl (ST t).2.1 (ST t).1 (ST t).2.2.1 i j
      = 1 / (C.B : ℝ) * ∑ a : Fin C.B, 1 / (n : ℝ) * DD (t * C.B + a) i * XX (t * C.B + a) j
          * (1 / Real.sqrt n) := by
  unfold bGradW nGradW
  congr 1
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [muInv_delta2 htT hI a.isLt i, hI.1 a a.isLt j]

end Exec

end TensorEngine.Programs.GenX.MuonBatch
