/- The outer nonlinearities of the Adam MLP program in the form of `Outer.outer_lln`.

   Step t: rows R ∈ ℝ^(t + t + 1) (`rowF`: δh2_0..δh2_(t-1), x1_0..x1_(t-1), x1_t; `rowG`: the same with δh2_t
   last). The forward outer term at row i is (1/n) Σ_j QF(R_i, R_j) with QF(u, w) = Uf(u_a ⊙ w_b) w_c, the
   transposed one at row j is (1/n) Σ_l QG(R_j, R_l) with QG(u, w) = Uf(w_a ⊙ u_b) w_c, where
   Uf(p) = Σ_(s<t) adS(p_0, ..., p_s) is the accumulated Adam update of an entry of W (`Uf_bound`, `Uf_lip`:
   bounded and Lipschitz), so both are `Outer.Regular` (`regular_QF`, `regular_QG`). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Adam.IdealPL
import TensorEngine.Proofs.Programs.Adam.History
import TensorEngine.Proofs.Programs.Outer.Regular

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX Limits

variable (c : Cfg) [p : Plan c]

/-! ### The accumulated Adam update of an entry of W -/

/-- Uf_t(p) = Σ_(s<t) adS(p_0, ..., p_s). -/
def Uf (t : ℕ) (p : Fin t → ℝ) : ℝ :=
  ∑ s : Fin t, mCarry c (t - 1 - s) (mDir c s (fun r => p ⟨r, by omega⟩))

variable {c}

lemma Uf_eq_accum (t : ℕ) (g : Fin t → ℝ) : Uf c t g = historyAccum p.matrix.2.c (mDir c) t g := by
  simp only [Uf, mCarry_eq, historyAccum]

lemma Uf_bound (hc : EntryRegA c) (t : ℕ) : ∃ B, 0 ≤ B ∧ ∀ p : Fin t → ℝ, |Uf c t p| ≤ B := by
  obtain ⟨B, -, hB0, -, hB, -⟩ := hc.matrix.accumulate p.matrix.2.c t
  exact ⟨B, hB0, fun p => by simpa only [Uf_eq_accum] using hB p⟩

lemma Uf_lip (hc : EntryRegA c) (t : ℕ) : ∃ L, 0 ≤ L ∧ ∀ p p' : Fin t → ℝ, |Uf c t p - Uf c t p'| ≤ L * ‖p - p'‖ := by
  obtain ⟨-, L, -, hL0, -, hL⟩ := hc.matrix.accumulate p.matrix.2.c t
  exact ⟨L, hL0, fun p q => by simpa only [Uf_eq_accum] using hL p q⟩

/-! ### Rows and outer nonlinearities -/

variable (c)

/-- Coordinates of the rows of step t. -/
def iA (t : ℕ) (s : Fin t) : Fin (t + t + 1) := ⟨s, by omega⟩
def iB (t : ℕ) (s : Fin t) : Fin (t + t + 1) := ⟨t + s, by omega⟩
def iC (t : ℕ) : Fin (t + t + 1) := ⟨t + t, by omega⟩

/-- The forward row: (δh2_r)_(r<t), (x1_r)_(r<t), x1_t. -/
def rowF (t : ℕ) (u z : ℕ → ℝ) : Fin (t + t + 1) → ℝ := fun d =>
  if (d : ℕ) < t then dd c u z d else if (d : ℕ) < t + t then x1 c u z (d - t) else x1 c u z t

/-- The transposed row: (δh2_r)_(r<t), (x1_r)_(r<t), δh2_t. -/
def rowG (t : ℕ) (u z : ℕ → ℝ) : Fin (t + t + 1) → ℝ := fun d =>
  if (d : ℕ) < t then dd c u z d else if (d : ℕ) < t + t then x1 c u z (d - t) else dd c u z t

/-- QF(u, w) = Uf(u_a ⊙ w_b) w_c (forward: outer row u, summed row w). -/
def QF (t : ℕ) (u w : Fin (t + t + 1) → ℝ) : ℝ := Uf c t (fun s => u (iA t s) * w (iB t s)) * w (iC t)

/-- QG(u, w) = Uf(w_a ⊙ u_b) w_c (transposed: outer row u, summed row w). -/
def QG (t : ℕ) (u w : Fin (t + t + 1) → ℝ) : ℝ := Uf c t (fun s => w (iA t s) * u (iB t s)) * w (iC t)

variable {c}

lemma regular_QF (hc : EntryRegA c) (t : ℕ) : ∃ B L, 0 ≤ L ∧ Outer.Regular (QF c t) B L := by
  obtain ⟨B, -, hB⟩ := Uf_bound hc t
  obtain ⟨L, hL0, hL⟩ := Uf_lip hc t
  exact ⟨B, L, hL0, Outer.elementwise_form_regular (Uf c t) hL0 hB hL (iA t) (iB t) (iC t)⟩

lemma regular_QG (hc : EntryRegA c) (t : ℕ) : ∃ B L, 0 ≤ L ∧ Outer.Regular (QG c t) B L := by
  obtain ⟨B, -, hB⟩ := Uf_bound hc t
  obtain ⟨L, hL0, hL⟩ := Uf_lip hc t
  exact ⟨B, L, hL0, Outer.elementwise_form_regular_T (Uf c t) hL0 hB hL (iA t) (iB t) (iC t)⟩

/-- QF reads the outer row through its first t coordinates only. -/
lemma QF_congr (t : ℕ) {u u' : Fin (t + t + 1) → ℝ} (h : ∀ s, u (iA t s) = u' (iA t s)) (w : Fin (t + t + 1) → ℝ) :
    QF c t u w = QF c t u' w := by
  unfold QF; simp only [h]

/-- QG reads the outer row through its middle t coordinates only. -/
lemma QG_congr (t : ℕ) {u u' : Fin (t + t + 1) → ℝ} (h : ∀ s, u (iB t s) = u' (iB t s)) (w : Fin (t + t + 1) → ℝ) :
    QG c t u w = QG c t u' w := by
  unfold QG; simp only [h]

lemma rowF_iA (t : ℕ) (u z : ℕ → ℝ) (s : Fin t) : rowF c t u z (iA t s) = dd c u z s := by
  unfold rowF iA; simp [s.isLt]
lemma rowF_iB (t : ℕ) (u z : ℕ → ℝ) (s : Fin t) : rowF c t u z (iB t s) = x1 c u z s := by
  unfold rowF iB; simp
lemma rowF_iC (t : ℕ) (u z : ℕ → ℝ) : rowF c t u z (iC t) = x1 c u z t := by
  unfold rowF iC; simp
lemma rowG_iA (t : ℕ) (u z : ℕ → ℝ) (s : Fin t) : rowG c t u z (iA t s) = dd c u z s := by
  unfold rowG iA; simp [s.isLt]
lemma rowG_iB (t : ℕ) (u z : ℕ → ℝ) (s : Fin t) : rowG c t u z (iB t s) = x1 c u z s := by
  unfold rowG iB; simp
lemma rowG_iC (t : ℕ) (u z : ℕ → ℝ) : rowG c t u z (iC t) = dd c u z t := by
  unfold rowG iC; simp

/-- The accumulated W update of entry (i, j) is Uf of the products δh2_r,i x1_r,j. -/
lemma sum_qW {n : ℕ} (A Z : Fin n → ℕ → ℝ) (i j : Fin n) (t : ℕ) :
    ∑ s : Fin t, mCarry c (t - 1 - s) (qW c A Z i j s) = Uf c t (fun s => rowF c t (A i) (Z i) (iA t s) * rowF c t (A j) (Z j) (iB t s)) := by
  unfold Uf qW
  simp only [rowF_iA, rowF_iB]

lemma sum_qW' {n : ℕ} (A Z : Fin n → ℕ → ℝ) (i j : Fin n) (t : ℕ) :
    ∑ s : Fin t, mCarry c (t - 1 - s) (qW c A Z i j s) = Uf c t (fun s => rowG c t (A i) (Z i) (iA t s) * rowG c t (A j) (Z j) (iB t s)) := by
  unfold Uf qW
  simp only [rowG_iA, rowG_iB]

end TensorEngine.Programs.AdamMlp
