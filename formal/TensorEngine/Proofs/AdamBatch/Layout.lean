/- Layout facts of the batch program (`AdamBatch/Defs.lean`): the slot p = tB + b, instruction and event indices,
   the matrices / classes of the uses of W, and the inputs / moments of the instructions of a slot. -/
import TensorEngine.Proofs.AdamBatch.Defs

open Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX

/-! ### Slots -/

lemma slot_div {B t b : ℕ} (hb : b < B) : (t * B + b) / B = t := by
  have hB : 0 < B := lt_of_le_of_lt (Nat.zero_le b) hb
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hB, Nat.div_eq_of_lt hb, zero_add]

lemma slot_mod {B t b : ℕ} (hb : b < B) : (t * B + b) % B = b := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb]

lemma slot_lt {B r t b : ℕ} (hr : r < t) (hb : b < B) : r * B + b < t * B := by
  have : (r + 1) * B ≤ t * B := Nat.mul_le_mul_right B hr
  nlinarith

lemma slot_succ_le {B s t : ℕ} (h : s < t) : (s + 1) * B ≤ t * B := Nat.mul_le_mul_right B h

lemma slot_mono {B s t : ℕ} (h : s ≤ t) : s * B ≤ t * B := Nat.mul_le_mul_right B h

lemma tOf_slot {B t b : ℕ} (hb : b < B) : tOf B (t * B + b) = t := slot_div hb
lemma bOf_slot {B t b : ℕ} (hb : b < B) : bOf B (t * B + b) = b := slot_mod hb

/-- p = (p / B) B + p % B. -/
lemma slot_decomp (B p : ℕ) : tOf B p * B + bOf B p = p := Nat.div_add_mod' p B

lemma bOf_lt {B : ℕ} (hB : 0 < B) (p : ℕ) : bOf B p < B := Nat.mod_lt _ hB

lemma tOf_mul_le (B p : ℕ) : tOf B p * B ≤ p := Nat.div_mul_le_self p B

lemma tOf_lt {B t : ℕ} (p : ℕ) (h : p < t * B) : tOf B p < t := by
  unfold tOf
  rw [mul_comm] at h
  exact Nat.div_lt_of_lt_mul h

/-! ### Instructions of a slot -/

section Inst

variable {B d T : ℕ}

lemma isW_fI (t b : ℕ) : IsW d (fI B d t b) := by unfold IsW fI; omega
lemma isW_bI (t b : ℕ) : IsW d (bI B d t b) := by unfold IsW bI; omega
lemma aMat_fI (t b : ℕ) : aMat B d T (fI B d t b) = 0 := by unfold aMat; rw [if_pos (isW_fI t b)]
lemma aMat_bI (t b : ℕ) : aMat B d T (bI B d t b) = 0 := by unfold aMat; rw [if_pos (isW_bI t b)]
/-- The first d + 1 instructions have their own matrices k + 1. -/
lemma aMat_val_init {k : ℕ} (hk : k < d + 1) : (aMat B d T k : ℕ) = k + 1 := by
  unfold aMat
  rw [if_neg (by unfold IsW; omega)]
  simp only
  unfold K
  omega

/-- The uses of W come after the first d + 1 instructions. -/
lemma le_of_aMat_zero {k : ℕ} (h : aMat B d T k = 0) : d + 1 ≤ k := by
  by_contra hk
  have := aMat_val_init (B := B) (T := T) (show k < d + 1 by omega)
  rw [h] at this
  simp at this

lemma aTr_fI (t b : ℕ) : aTr d (fI B d t b) = false := by unfold aTr fI; simp
lemma aTr_bI (t b : ℕ) : aTr d (bI B d t b) = true := by unfold aTr bI; simp; omega

lemma fI_lt_K {t b : ℕ} (ht : t ≤ T) (hb : b < B) : fI B d t b < K B d T := by
  unfold fI K
  have := slot_lt (B := B) (r := t) (t := T + 1) (b := b) (by omega) hb
  omega

lemma oI_lt_K {t b : ℕ} (ht : t ≤ T) (hb : b < B) : oI B d t b < K B d T := by
  unfold oI K
  have := slot_lt (B := B) (r := t) (t := T + 1) (b := b) (by omega) hb
  omega

lemma bI_lt_K {t b : ℕ} (ht : t ≤ T) (hb : b < B) : bI B d t b < K B d T := by
  unfold bI K
  have := slot_lt (B := B) (r := t) (t := T + 1) (b := b) (by omega) hb
  omega

lemma sI_le_fI (t b : ℕ) : sI B d t ≤ fI B d t b := by unfold sI fI; omega

lemma sI_mono {s t : ℕ} (h : s ≤ t) : sI B d s ≤ sI B d t := by
  unfold sI
  have := slot_mono (B := B) h
  omega

lemma fI_succ_le {r s b : ℕ} (hr : r ≤ s) (hb : b < B) : fI B d r b + 1 ≤ sI B d (s + 1) := by
  unfold fI sI
  have := slot_lt (B := B) (r := r) (t := s + 1) (b := b) (by omega) hb
  omega

lemma bI_lt_sI {r s b : ℕ} (hr : r < s) (hb : b < B) : bI B d r b < sI B d s := by
  unfold bI sI
  have := slot_lt (B := B) (r := r) (t := s) (b := b) hr hb
  omega

lemma eB_lt {r s b : ℕ} (hr : r < s) (hb : b < B) : eB B r b < 3 * (s * B) := by
  unfold eB
  have := slot_lt (B := B) (r := r) (t := s) (b := b) hr hb
  omega

lemma phiRow_fI (c : Cfg d) [AdamMlp.Plan c.ad] {b : ℕ} (hb : b < c.B) (t : ℕ) (u z : ℕ → ℝ) : phiRow c (fI c.B d t b) u z = x1 c u z t b := by
  unfold phiRow fI
  rw [if_pos (by omega), show (d + 1 + 3 * (t * c.B + b) - (d + 1)) / 3 = t * c.B + b by omega, tOf_slot hb,
    bOf_slot hb]

lemma phiRow_bI (c : Cfg d) [AdamMlp.Plan c.ad] {b : ℕ} (hb : b < c.B) (t : ℕ) (u z : ℕ → ℝ) : phiRow c (bI c.B d t b) u z = dd c u z t b := by
  unfold phiRow bI
  rw [if_neg (by omega), if_pos (by omega),
    show (d + 1 + 3 * (t * c.B + b) + 2 - (d + 1)) / 3 = t * c.B + b by omega, tOf_slot hb, bOf_slot hb]

lemma psiRow_oI (c : Cfg d) [AdamMlp.Plan c.ad] {b : ℕ} (hb : b < c.B) (t : ℕ) (u z : ℕ → ℝ) :
    psiRow c (oI c.B d t b) u z = vv c u z t * c.act (h2 c u z t b) := by
  unfold psiRow oI
  rw [if_pos (by omega), show (d + 1 + 3 * (t * c.B + b) + 1 - (d + 1)) / 3 = t * c.B + b by omega, tOf_slot hb,
    bOf_slot hb]

end Inst

end TensorEngine.Programs.AdamBatch
