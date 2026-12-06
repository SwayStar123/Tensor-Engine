import TensorEngine.Proofs.SpanBatch.Layout

noncomputable section

open Finset

namespace TensorEngine.Programs.GenX.SpanBatch

/-- The configuration: T steps of batch size B on the inputs x b ∈ ℝ^d (b < B). -/
structure Cfg where
  T : ℕ
  B : ℕ
  d : ℕ
  x : ℕ → Fin d → ℝ

namespace Cfg

variable (C : Cfg)

/-- The layout: d + 1 initial instructions (the columns of U, then v), S = T B training columns, S + B blocks. -/
def lay : Lay := ⟨C.d + 1, C.T * C.B, C.T * C.B + C.B⟩

/-- The input Gram matrix ⟨x_a, x_b⟩. -/
def ker (a b : ℕ) : ℝ := ∑ k, C.x a k * C.x b k

end Cfg

lemma step_bound {B p w : ℕ} (hw : w < p / B) : (w + 1) * B ≤ p :=
  (Nat.mul_le_mul_right B (Nat.succ_le_of_lt hw)).trans (Nat.div_mul_le_self p B)

lemma col_lt {B p w w' r : ℕ} (hw : w < p / B) (hw' : w' < w) (hr : r < (w' + 1) * B) : r < p := by
  have h1 : (w' + 1) * B ≤ w * B := Nat.mul_le_mul_right B (Nat.succ_le_of_lt hw')
  have h2 := step_bound hw
  have h3 : w * B ≤ (w + 1) * B := Nat.mul_le_mul_right B (Nat.le_succ w)
  omega

lemma col_lt' {B p w a : ℕ} (hw : w < p / B) (ha : a < B) : w * B + a < p := by
  have h2 := step_bound hw
  have : (w + 1) * B = w * B + B := by ring
  omega

lemma col_lt'' {B p s q : ℕ} (hs : s < p) (hq : q < (s / B) * B) : q < p := by
  have : (s / B) * B ≤ s := Nat.div_mul_le_self s B
  omega

lemma col_lt''' {B p w s : ℕ} (hw : w < p / B) (hs : s < (w + 1) * B) : s < p :=
  lt_of_lt_of_le hs (step_bound hw)

section Arith

variable {C : Cfg}

lemma div_le_T {p : ℕ} (hp : p < C.lay.nb) : p / C.B ≤ C.T := by
  have h : p < C.B * (C.T + 1) := by
    have : p < C.T * C.B + C.B := hp
    nlinarith
  have := Nat.div_lt_of_lt_mul h
  omega

lemma N_le_S {p w : ℕ} (hp : p < C.lay.nb) (hw : w < p / C.B) : (w + 1) * C.B ≤ C.lay.S := by
  have h1 := div_le_T hp
  have : (w + 1) * C.B ≤ C.T * C.B := Nat.mul_le_mul_right _ (by omega)
  exact this

lemma lt_S_of {p w r : ℕ} (hp : p < C.lay.nb) (hw : w < p / C.B) (hr : r < (w + 1) * C.B) : r < C.lay.S :=
  lt_of_lt_of_le hr (N_le_S hp hw)

lemma pos_lt_bsz {r : ℕ} (hr : r < C.lay.S) : r < C.lay.bsz := by unfold Lay.bsz; omega

lemma pos2_lt_bsz {r : ℕ} (hr : r < C.lay.S) : C.lay.S + 2 + r < C.lay.bsz := by unfold Lay.bsz; omega

end Arith

variable (C : Cfg) in
lemma S_le_nb : C.lay.S ≤ C.lay.nb := by
  show C.T * C.B ≤ C.T * C.B + C.B
  omega

variable {C : Cfg}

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

lemma stepOf_div_le (hB : 0 < C.B) {a : ℕ} (ha : a < C.lay.tK) : C.lay.stepOf a / C.B ≤ C.T := by
  have hnb : 0 < C.lay.nb := by show 0 < C.T * C.B + C.B; omega
  exact div_le_T (C := C) (C.lay.stepOf_lt_nb hnb ha)

end TensorEngine.Programs.GenX.SpanBatch
