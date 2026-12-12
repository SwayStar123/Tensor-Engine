/- The outer nonlinearities of the batch Adam program in the form of `Outer.outer_lln`.

   Slot (t, b): rows R ∈ ℝ^(tB + tB + 1) (`rowF t b`: δh2_(r,b'), r < t, b' < B (flat, index rB + b'); x1_(r,b')
   (flat); x1_(t,b) last; `rowG`: the same with δh2_(t,b) last). The forward outer term at row i is
   (1/n) Σ_j QF(R_i, R_j) with QF(u, w) = Uf(P_(a,b)(u, w)) w_c, the transposed one at row j is (1/n) Σ_l QG(R_j, R_l)
   with QG(u, w) = Uf(P_(b,a)(u, w)) w_c, where P_(a,b)(u, w)_s = (1/B) Σ_(b') u_(a(s,b')) w_(b(s,b')) is the
   batch-mean gradient history of an entry of W and Uf_t(p) = Σ_(s<t) adS(p_0, ..., p_s) is the accumulated Adam update
   (`AdamMlp.Uf`, bounded and Lipschitz), so both are `Outer.Regular` (`regular_QF`, `regular_QG`). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AdamBatch.Layout
import TensorEngine.Proofs.Programs.Adam.OuterDefs

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX Limits

variable {d : ℕ}

/-! ### Regularity of Uf ∘ (a bilinear-type pairing) -/

section Pair

variable {K t : ℕ}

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

section RowLemmas

variable {t b : ℕ} (u z : ℕ → ℝ) (s : Fin t) (b' : Fin c.B)

lemma rowF_iB : rowF c t b u z (iB c.B t s b') = x1 c u z s b' := by
  have := slot_lt (B := c.B) (r := s) (t := t) (b := b') s.isLt b'.isLt
  unfold rowF iB
  have h1 : ¬ (t * c.B + (s * c.B + b') < t * c.B) := by omega
  have h2 : t * c.B + (s * c.B + b') < t * c.B + t * c.B := by omega
  simp only [h1, h2, ite_false, ite_true, show t * c.B + (s * c.B + b') - t * c.B = s * c.B + b' by omega,
    slot_div b'.isLt, slot_mod b'.isLt]

lemma rowF_iC : rowF c t b u z (iC c.B t) = x1 c u z t b := by
  unfold rowF iC
  simp

lemma rowG_iA : rowG c t b u z (iA c.B t s b') = dd c u z s b' := by
  have := slot_lt (B := c.B) (r := s) (t := t) (b := b') s.isLt b'.isLt
  unfold rowG iA
  simp only [this, ite_true, slot_div b'.isLt, slot_mod b'.isLt]

lemma rowG_iC : rowG c t b u z (iC c.B t) = dd c u z t b := by
  unfold rowG iC
  simp

end RowLemmas

end TensorEngine.Programs.AdamBatch
