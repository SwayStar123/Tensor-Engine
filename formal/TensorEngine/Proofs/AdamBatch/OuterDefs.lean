/- The outer nonlinearities of the batch Adam program in the form of `Outer.outer_lln`.

   Slot (t, b): rows R ∈ ℝ^(tB + tB + 1) (`rowF t b`: δh2_(r,b'), r < t, b' < B (flat, index rB + b'); x1_(r,b')
   (flat); x1_(t,b) last; `rowG`: the same with δh2_(t,b) last). The forward outer term at row i is
   (1/n) Σ_j QF(R_i, R_j) with QF(u, w) = Uf(P_(a,b)(u, w)) w_c, the transposed one at row j is (1/n) Σ_l QG(R_j, R_l)
   with QG(u, w) = Uf(P_(b,a)(u, w)) w_c, where P_(a,b)(u, w)_s = (1/B) Σ_(b') u_(a(s,b')) w_(b(s,b')) is the
   batch-mean gradient history of an entry of W and Uf_t(p) = Σ_(s<t) adS(p_0, ..., p_s) is the accumulated Adam update
   (`AdamMlp.Uf`, bounded and Lipschitz), so both are `Outer.Regular` (`regular_QF`, `regular_QG`). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AdamBatch.IdealPL
import TensorEngine.Proofs.Programs.Adam.OuterDefs
import TensorEngine.Proofs.Programs.Outer.Basic
import TensorEngine.Proofs.Programs.InProb.Outer

open MeasureTheory Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX Limits

variable {d : ℕ}

/-! ### Regularity of Uf ∘ (a bilinear-type pairing) -/

section Pair

variable {K t : ℕ}

/-- **Adam-type outer forms are regular.** For U : ℝ^t → ℝ bounded and Lipschitz and a pairing P of two rows with
    ‖P(u, w) − P(u', w)‖ ≤ ‖u − u'‖ ‖w‖ and ‖P(u, w) − P(u, w')‖ ≤ ‖u‖ ‖w − w'‖, Q(u, w) = U(P(u, w)) w_c is
    `Outer.Regular` (the batch generalisation of `Outer.elementwise_form_regular`). -/
lemma regular_of_pair (U : (Fin t → ℝ) → ℝ) {BU LU : ℝ} (hLU : 0 ≤ LU) (hUB : ∀ x, |U x| ≤ BU)
    (hUL : ∀ x y, |U x - U y| ≤ LU * ‖x - y‖) (P : (Fin K → ℝ) → (Fin K → ℝ) → Fin t → ℝ)
    (hP1 : ∀ u u' w, ‖P u w - P u' w‖ ≤ ‖u - u'‖ * ‖w‖) (hP2 : ∀ u w w', ‖P u w - P u w'‖ ≤ ‖u‖ * ‖w - w'‖)
    (cc : Fin K) : Outer.Regular (fun u w => U (P u w) * w cc) BU LU := by
  have hBU : 0 ≤ BU := (abs_nonneg _).trans (hUB 0)
  have hwc : ∀ w : Fin K → ℝ, |w cc| ≤ ‖w‖ := fun w => by
    rw [← Real.norm_eq_abs]; exact norm_le_pi_norm w cc
  have hw2 : ∀ w : Fin K → ℝ, ‖w‖ ≤ (1 + ‖w‖) ^ 2 := fun w => by nlinarith [norm_nonneg w]
  refine ⟨fun u w => ?_, fun u u' w => ?_, fun u => ⟨LU * ‖u‖ + BU, fun w w' => ?_⟩⟩
  · rw [abs_mul]
    calc |U _| * |w cc| ≤ BU * ‖w‖ := mul_le_mul (hUB _) (hwc w) (abs_nonneg _) hBU
      _ ≤ BU * (1 + ‖w‖) ^ 2 := mul_le_mul_of_nonneg_left (hw2 w) hBU
  · rw [← sub_mul, abs_mul]
    have h1 := hUL (P u w) (P u' w)
    have h2 := hP1 u u' w
    have hn := norm_nonneg w
    have hd := norm_nonneg (u - u')
    calc |U _ - U _| * |w cc| ≤ (LU * (‖u - u'‖ * ‖w‖)) * ‖w‖ :=
          mul_le_mul (h1.trans (mul_le_mul_of_nonneg_left h2 hLU)) (hwc w) (abs_nonneg _) (by positivity)
      _ = LU * ‖u - u'‖ * (‖w‖ * ‖w‖) := by ring
      _ ≤ LU * ‖u - u'‖ * (1 + ‖w‖) ^ 2 := by
          apply mul_le_mul_of_nonneg_left _ (by positivity); nlinarith
  · show |U (P u w) * w cc - U (P u w') * w' cc| ≤ (LU * ‖u‖ + BU) * (1 + ‖w‖ + ‖w'‖) ^ 1 * ‖w - w'‖
    have h1 := hUL (P u w) (P u w')
    have h2 := hP2 u w w'
    have hc : |w cc - w' cc| ≤ ‖w - w'‖ := by
      rw [← Real.norm_eq_abs, ← Pi.sub_apply]; exact norm_le_pi_norm (w - w') cc
    have hsplit : U (P u w) * w cc - U (P u w') * w' cc
        = (U (P u w) - U (P u w')) * w cc + U (P u w') * (w cc - w' cc) := by ring
    have hnu := norm_nonneg u
    have hnw := norm_nonneg w
    have hnw' := norm_nonneg w'
    have hd := norm_nonneg (w - w')
    have hA : |(U (P u w) - U (P u w')) * w cc| ≤ LU * ‖u‖ * ‖w - w'‖ * ‖w‖ := by
      rw [abs_mul]
      calc _ ≤ (LU * (‖u‖ * ‖w - w'‖)) * ‖w‖ :=
            mul_le_mul (h1.trans (mul_le_mul_of_nonneg_left h2 hLU)) (hwc w) (abs_nonneg _) (by positivity)
        _ = LU * ‖u‖ * ‖w - w'‖ * ‖w‖ := by ring
    have hB' : |U (P u w') * (w cc - w' cc)| ≤ BU * ‖w - w'‖ := by
      rw [abs_mul]; exact mul_le_mul (hUB _) hc (abs_nonneg _) hBU
    rw [hsplit, pow_one]
    have hLnu : 0 ≤ LU * ‖u‖ := mul_nonneg hLU hnu
    calc _ ≤ |(U (P u w) - U (P u w')) * w cc| + |U (P u w') * (w cc - w' cc)| := abs_add_le _ _
      _ ≤ LU * ‖u‖ * ‖w - w'‖ * ‖w‖ + BU * ‖w - w'‖ := add_le_add hA hB'
      _ ≤ (LU * ‖u‖ + BU) * (1 + ‖w‖ + ‖w'‖) * ‖w - w'‖ := by
          nlinarith [mul_nonneg hLnu hd, mul_nonneg (mul_nonneg hLnu hd) hnw',
            mul_nonneg (mul_nonneg hBU hd) hnw, mul_nonneg (mul_nonneg hBU hd) hnw']

/-- The Lipschitz-type bound `InProb.OuterLipT` of the same forms. -/
lemma lipT_of_pair (U : (Fin t → ℝ) → ℝ) {BU LU : ℝ} (hLU : 0 ≤ LU) (hBU : 0 ≤ BU) (hUB : ∀ x, |U x| ≤ BU)
    (hUL : ∀ x y, |U x - U y| ≤ LU * ‖x - y‖) (P : (Fin K → ℝ) → (Fin K → ℝ) → Fin t → ℝ)
    (hP1 : ∀ u u' w, ‖P u w - P u' w‖ ≤ ‖u - u'‖ * ‖w‖) (hP2 : ∀ u w w', ‖P u w - P u w'‖ ≤ ‖u‖ * ‖w - w'‖)
    (cc : Fin K) : InProb.OuterLipT (fun u w => U (P u w) * w cc) LU BU := by
  intro u u' w w'
  have hwc : |w cc| ≤ ‖w‖ := by rw [← Real.norm_eq_abs]; exact norm_le_pi_norm w cc
  have hdc : |w cc - w' cc| ≤ ‖w - w'‖ := by
    rw [← Real.norm_eq_abs, ← Pi.sub_apply]; exact norm_le_pi_norm (w - w') cc
  have hsplit : U (P u w) * w cc - U (P u' w') * w' cc
      = (U (P u w) - U (P u' w')) * w cc + U (P u' w') * (w cc - w' cc) := by ring
  have hP : ‖P u w - P u' w'‖ ≤ ‖u - u'‖ * ‖w‖ + ‖u'‖ * ‖w - w'‖ := by
    have h3 := norm_sub_le_norm_sub_add_norm_sub (P u w) (P u' w) (P u' w')
    have := hP1 u u' w
    have := hP2 u' w w'
    linarith
  have h1 := (hUL _ _).trans (mul_le_mul_of_nonneg_left hP hLU)
  rw [hsplit]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul]
  have hn := norm_nonneg w
  calc _ ≤ LU * (‖u - u'‖ * ‖w‖ + ‖u'‖ * ‖w - w'‖) * ‖w‖ + BU * ‖w - w'‖ :=
        add_le_add (mul_le_mul h1 hwc (abs_nonneg _) (by positivity)) (mul_le_mul (hUB _) hdc (abs_nonneg _) hBU)
    _ = _ := by ring

end Pair

/-! ### Rows and outer nonlinearities of the batch program -/

section Rows

variable (B t : ℕ)

/-- Coordinates of the rows of step t (K_t = tB + tB + 1): the δh2 history (A), the x1 history (B), the last one (C). -/
def iA (s : Fin t) (b : Fin B) : Fin (t * B + t * B + 1) :=
  ⟨s * B + b, by have := slot_lt (B := B) (r := s) (t := t) (b := b) s.isLt b.isLt; omega⟩
def iB (s : Fin t) (b : Fin B) : Fin (t * B + t * B + 1) :=
  ⟨t * B + (s * B + b), by have := slot_lt (B := B) (r := s) (t := t) (b := b) s.isLt b.isLt; omega⟩
def iC : Fin (t * B + t * B + 1) := ⟨t * B + t * B, by omega⟩

/-- The batch-mean gradient history of an entry (the pairing P_(a,b) of two rows). -/
def pairP (a b : Fin t → Fin B → Fin (t * B + t * B + 1)) (u w : Fin (t * B + t * B + 1) → ℝ) : Fin t → ℝ :=
  fun s => (∑ b' : Fin B, u (a s b') * w (b s b')) / B

end Rows

variable (c : Cfg d)

/-- The forward row of slot (t, b): (δh2_(r,b'))_(r<t, b'<B) flat, (x1_(r,b')) flat, x1_(t,b). -/
def rowF (t b : ℕ) (u z : ℕ → ℝ) : Fin (t * c.B + t * c.B + 1) → ℝ := fun e =>
  if (e : ℕ) < t * c.B then dd c u z ((e : ℕ) / c.B) ((e : ℕ) % c.B)
  else if (e : ℕ) < t * c.B + t * c.B then x1 c u z (((e : ℕ) - t * c.B) / c.B) (((e : ℕ) - t * c.B) % c.B)
  else x1 c u z t b

/-- The transposed row of slot (t, b): the same with δh2_(t,b) last. -/
def rowG (t b : ℕ) (u z : ℕ → ℝ) : Fin (t * c.B + t * c.B + 1) → ℝ := fun e =>
  if (e : ℕ) < t * c.B then dd c u z ((e : ℕ) / c.B) ((e : ℕ) % c.B)
  else if (e : ℕ) < t * c.B + t * c.B then x1 c u z (((e : ℕ) - t * c.B) / c.B) (((e : ℕ) - t * c.B) % c.B)
  else dd c u z t b

/-- QF(u, w) = Uf(P_(A,B)(u, w)) w_c (forward: outer row u, summed row w). -/
def QF (t : ℕ) (u w : Fin (t * c.B + t * c.B + 1) → ℝ) : ℝ :=
  AdamMlp.Uf c.ad t (pairP c.B t (iA c.B t) (iB c.B t) u w) * w (iC c.B t)

/-- QG(u, w) = Uf(P_(B,A)(u, w)) w_c (transposed: outer row u, summed row w). -/
def QG (t : ℕ) (u w : Fin (t * c.B + t * c.B + 1) → ℝ) : ℝ :=
  AdamMlp.Uf c.ad t (pairP c.B t (iB c.B t) (iA c.B t) u w) * w (iC c.B t)

variable {c}

lemma pairP_sub_left (hB : 0 < c.B) (t : ℕ) (a b : Fin t → Fin c.B → Fin (t * c.B + t * c.B + 1))
    (u u' w : Fin (t * c.B + t * c.B + 1) → ℝ) :
    ‖pairP c.B t a b u w - pairP c.B t a b u' w‖ ≤ ‖u - u'‖ * ‖w‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun s => ?_
  rw [Pi.sub_apply, Real.norm_eq_abs]
  unfold pairP
  rw [← sub_div, ← Finset.sum_sub_distrib, abs_div, Nat.abs_cast, div_le_iff₀ (Nat.cast_pos.2 hB)]
  refine (abs_sum_le_sum_abs _ _).trans ?_
  have : ∀ b' : Fin c.B, |u (a s b') * w (b s b') - u' (a s b') * w (b s b')| ≤ ‖u - u'‖ * ‖w‖ := fun b' => by
    rw [← sub_mul, abs_mul]
    have h1 : |u (a s b') - u' (a s b')| ≤ ‖u - u'‖ := by
      rw [← Real.norm_eq_abs, ← Pi.sub_apply]; exact norm_le_pi_norm (u - u') _
    have h2 : |w (b s b')| ≤ ‖w‖ := by rw [← Real.norm_eq_abs]; exact norm_le_pi_norm w _
    exact mul_le_mul h1 h2 (abs_nonneg _) (norm_nonneg _)
  calc _ ≤ ∑ _b' : Fin c.B, ‖u - u'‖ * ‖w‖ := Finset.sum_le_sum fun b' _ => this b'
    _ = ‖u - u'‖ * ‖w‖ * c.B := by simp [mul_comm]

lemma pairP_sub_right (hB : 0 < c.B) (t : ℕ) (a b : Fin t → Fin c.B → Fin (t * c.B + t * c.B + 1))
    (u w w' : Fin (t * c.B + t * c.B + 1) → ℝ) :
    ‖pairP c.B t a b u w - pairP c.B t a b u w'‖ ≤ ‖u‖ * ‖w - w'‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun s => ?_
  rw [Pi.sub_apply, Real.norm_eq_abs]
  unfold pairP
  rw [← sub_div, ← Finset.sum_sub_distrib, abs_div, Nat.abs_cast, div_le_iff₀ (Nat.cast_pos.2 hB)]
  refine (abs_sum_le_sum_abs _ _).trans ?_
  have : ∀ b' : Fin c.B, |u (a s b') * w (b s b') - u (a s b') * w' (b s b')| ≤ ‖u‖ * ‖w - w'‖ := fun b' => by
    rw [← mul_sub, abs_mul]
    have h1 : |u (a s b')| ≤ ‖u‖ := by rw [← Real.norm_eq_abs]; exact norm_le_pi_norm u _
    have h2 : |w (b s b') - w' (b s b')| ≤ ‖w - w'‖ := by
      rw [← Real.norm_eq_abs, ← Pi.sub_apply]; exact norm_le_pi_norm (w - w') _
    exact mul_le_mul h1 h2 (abs_nonneg _) (norm_nonneg _)
  calc _ ≤ ∑ _b' : Fin c.B, ‖u‖ * ‖w - w'‖ := Finset.sum_le_sum fun b' _ => this b'
    _ = ‖u‖ * ‖w - w'‖ * c.B := by simp [mul_comm]

section RegSec

variable (hc : Reg c)
include hc

lemma regular_QF (t : ℕ) : ∃ B L, 0 ≤ L ∧ Outer.Regular (QF c t) B L := by
  obtain ⟨B, -, hB⟩ := AdamMlp.Uf_bound hc.ad t
  obtain ⟨L, hL0, hL⟩ := AdamMlp.Uf_lip hc.ad t
  exact ⟨B, L, hL0, regular_of_pair _ hL0 hB hL _ (pairP_sub_left c.Bpos t _ _) (pairP_sub_right c.Bpos t _ _) _⟩

lemma regular_QG (t : ℕ) : ∃ B L, 0 ≤ L ∧ Outer.Regular (QG c t) B L := by
  obtain ⟨B, -, hB⟩ := AdamMlp.Uf_bound hc.ad t
  obtain ⟨L, hL0, hL⟩ := AdamMlp.Uf_lip hc.ad t
  exact ⟨B, L, hL0, regular_of_pair _ hL0 hB hL _ (pairP_sub_left c.Bpos t _ _) (pairP_sub_right c.Bpos t _ _) _⟩

lemma QF_lipT (t : ℕ) : ∃ L B, 0 ≤ L ∧ 0 ≤ B ∧ InProb.OuterLipT (QF c t) L B := by
  obtain ⟨B, hB0, hB⟩ := AdamMlp.Uf_bound hc.ad t
  obtain ⟨L, hL0, hL⟩ := AdamMlp.Uf_lip hc.ad t
  exact ⟨L, B, hL0, hB0, lipT_of_pair _ hL0 hB0 hB hL _ (pairP_sub_left c.Bpos t _ _) (pairP_sub_right c.Bpos t _ _) _⟩

lemma QG_lipT (t : ℕ) : ∃ L B, 0 ≤ L ∧ 0 ≤ B ∧ InProb.OuterLipT (QG c t) L B := by
  obtain ⟨B, hB0, hB⟩ := AdamMlp.Uf_bound hc.ad t
  obtain ⟨L, hL0, hL⟩ := AdamMlp.Uf_lip hc.ad t
  exact ⟨L, B, hL0, hB0, lipT_of_pair _ hL0 hB0 hB hL _ (pairP_sub_left c.Bpos t _ _) (pairP_sub_right c.Bpos t _ _) _⟩

end RegSec

/-- QF reads the outer row through its first tB coordinates only. -/
lemma QF_congr (t : ℕ) {u u' : Fin (t * c.B + t * c.B + 1) → ℝ}
    (h : ∀ s b', u (iA c.B t s b') = u' (iA c.B t s b')) (w : Fin (t * c.B + t * c.B + 1) → ℝ) :
    QF c t u w = QF c t u' w := by
  unfold QF pairP
  simp only [h]

/-- QG reads the outer row through its middle tB coordinates only. -/
lemma QG_congr (t : ℕ) {u u' : Fin (t * c.B + t * c.B + 1) → ℝ}
    (h : ∀ s b', u (iB c.B t s b') = u' (iB c.B t s b')) (w : Fin (t * c.B + t * c.B + 1) → ℝ) :
    QG c t u w = QG c t u' w := by
  unfold QG pairP
  simp only [h]

section RowLemmas

variable {t b : ℕ} (u z : ℕ → ℝ) (s : Fin t) (b' : Fin c.B)

lemma rowF_iA : rowF c t b u z (iA c.B t s b') = dd c u z s b' := by
  have := slot_lt (B := c.B) (r := s) (t := t) (b := b') s.isLt b'.isLt
  unfold rowF iA
  simp only [this, if_true, slot_div b'.isLt, slot_mod b'.isLt]

lemma rowF_iB : rowF c t b u z (iB c.B t s b') = x1 c u z s b' := by
  have := slot_lt (B := c.B) (r := s) (t := t) (b := b') s.isLt b'.isLt
  unfold rowF iB
  have h1 : ¬ (t * c.B + (s * c.B + b') < t * c.B) := by omega
  have h2 : t * c.B + (s * c.B + b') < t * c.B + t * c.B := by omega
  simp only [h1, h2, if_false, if_true, show t * c.B + (s * c.B + b') - t * c.B = s * c.B + b' by omega,
    slot_div b'.isLt, slot_mod b'.isLt]

lemma rowF_iC : rowF c t b u z (iC c.B t) = x1 c u z t b := by
  unfold rowF iC
  simp

lemma rowG_iA : rowG c t b u z (iA c.B t s b') = dd c u z s b' := by
  have := slot_lt (B := c.B) (r := s) (t := t) (b := b') s.isLt b'.isLt
  unfold rowG iA
  simp only [this, if_true, slot_div b'.isLt, slot_mod b'.isLt]

lemma rowG_iB : rowG c t b u z (iB c.B t s b') = x1 c u z s b' := by
  have := slot_lt (B := c.B) (r := s) (t := t) (b := b') s.isLt b'.isLt
  unfold rowG iB
  have h1 : ¬ (t * c.B + (s * c.B + b') < t * c.B) := by omega
  have h2 : t * c.B + (s * c.B + b') < t * c.B + t * c.B := by omega
  simp only [h1, h2, if_false, if_true, show t * c.B + (s * c.B + b') - t * c.B = s * c.B + b' by omega,
    slot_div b'.isLt, slot_mod b'.isLt]

lemma rowG_iC : rowG c t b u z (iC c.B t) = dd c u z t b := by
  unfold rowG iC
  simp

end RowLemmas

/-- The accumulated W update of entry (i, j) is Uf of the batch-mean products δh2_(r,b'),i x1_(r,b'),j, read from any
    rows Ri, Rj whose A / B blocks hold them. -/
lemma sum_qW_gen {n : ℕ} (A Z : Fin n → ℕ → ℝ) (i j : Fin n) (t : ℕ) (Ri Rj : Fin (t * c.B + t * c.B + 1) → ℝ)
    (hi : ∀ (s : Fin t) (b' : Fin c.B), Ri (iA c.B t s b') = dd c (A i) (Z i) s b')
    (hj : ∀ (s : Fin t) (b' : Fin c.B), Rj (iB c.B t s b') = x1 c (A j) (Z j) s b') :
    ∑ s : Fin t, qW c A Z i j s = AdamMlp.Uf c.ad t (pairP c.B t (iA c.B t) (iB c.B t) Ri Rj) := by
  unfold AdamMlp.Uf qW pairP
  refine sum_congr rfl fun s _ => ?_
  congr 1
  funext r
  congr 1
  rw [← Fin.sum_univ_eq_sum_range (fun b' => dd c (A i) (Z i) r b' * x1 c (A j) (Z j) r b') c.B]
  refine sum_congr rfl fun b' _ => ?_
  have hr : (r : ℕ) < t := lt_of_lt_of_le r.isLt (by have := s.isLt; omega)
  have e1 := hi ⟨r, hr⟩ b'
  have e2 := hj ⟨r, hr⟩ b'
  simp only at e1 e2
  rw [e1, e2]

lemma sum_qW {n : ℕ} (A Z : Fin n → ℕ → ℝ) (i j : Fin n) (t b : ℕ) :
    ∑ s : Fin t, qW c A Z i j s
      = AdamMlp.Uf c.ad t (pairP c.B t (iA c.B t) (iB c.B t) (rowF c t b (A i) (Z i)) (rowF c t b (A j) (Z j))) :=
  sum_qW_gen A Z i j t _ _ (fun s b' => rowF_iA _ _ s b') (fun s b' => rowF_iB _ _ s b')

lemma sum_qW' {n : ℕ} (A Z : Fin n → ℕ → ℝ) (i j : Fin n) (t b : ℕ) :
    ∑ s : Fin t, qW c A Z i j s
      = AdamMlp.Uf c.ad t (pairP c.B t (iA c.B t) (iB c.B t) (rowG c t b (A i) (Z i)) (rowG c t b (A j) (Z j))) :=
  sum_qW_gen A Z i j t _ _ (fun s b' => rowG_iA _ _ s b') (fun s b' => rowG_iB _ _ s b')

lemma pairP_swap (t : ℕ) (a b : Fin t → Fin c.B → Fin (t * c.B + t * c.B + 1))
    (u w : Fin (t * c.B + t * c.B + 1) → ℝ) : pairP c.B t a b u w = pairP c.B t b a w u := by
  unfold pairP
  funext s
  congr 1
  exact sum_congr rfl fun b' _ => mul_comm _ _

/-! ### Rows with pseudo-Lipschitz coordinates -/

section PlRow

variable (hc : Reg c) {m : ℕ} {U Zs : (Fin m → ℝ) → ℕ → ℝ} (hU : ∀ b, Plx fun v => U v b)
  (hZ : ∀ e, Plx fun v => Zs v e)
include hc hU hZ

lemma plx_rowF (t b : ℕ) (e : Fin (t * c.B + t * c.B + 1)) : Plx fun v => rowF c t b (U v) (Zs v) e := by
  unfold rowF
  have hbB := bOf_lt c.Bpos (e : ℕ)
  by_cases h1 : (e : ℕ) < t * c.B
  · simp only [if_pos h1]
    exact plx_dd hc hU (E := eO c.B ((e : ℕ) / c.B) ((e : ℕ) % c.B) + 1) (fun e' _ => hZ e') (Nat.mod_lt _ c.Bpos) (by omega)
  simp only [if_neg h1]
  by_cases h2 : (e : ℕ) < t * c.B + t * c.B
  · simp only [if_pos h2]
    exact plx_x1 hc hU (E := 3 * ((((e : ℕ) - t * c.B) / c.B) * c.B)) (fun e' _ => hZ e') _ le_rfl
  simp only [if_neg h2]
  exact plx_x1 hc hU (E := 3 * (t * c.B)) (fun e' _ => hZ e') _ le_rfl

lemma plx_rowG (t b : ℕ) (hb : b < c.B) (e : Fin (t * c.B + t * c.B + 1)) : Plx fun v => rowG c t b (U v) (Zs v) e := by
  unfold rowG
  by_cases h1 : (e : ℕ) < t * c.B
  · simp only [if_pos h1]
    exact plx_dd hc hU (E := eO c.B ((e : ℕ) / c.B) ((e : ℕ) % c.B) + 1) (fun e' _ => hZ e') (Nat.mod_lt _ c.Bpos) (by omega)
  simp only [if_neg h1]
  by_cases h2 : (e : ℕ) < t * c.B + t * c.B
  · simp only [if_pos h2]
    exact plx_x1 hc hU (E := 3 * ((((e : ℕ) - t * c.B) / c.B) * c.B)) (fun e' _ => hZ e') _ le_rfl
  simp only [if_neg h2]
  exact plx_dd hc hU (E := eO c.B t b + 1) (fun e' _ => hZ e') hb (by omega)

end PlRow

end TensorEngine.Programs.AdamBatch
