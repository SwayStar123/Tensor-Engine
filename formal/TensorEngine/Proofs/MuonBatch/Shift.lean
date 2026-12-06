/- Shifting G-vars of a row of the batch Muon program: which columns of h1, h2, v read which G-vars, and how a shift of
   the G-vars of the transposed uses of one step (resp. of the forward use of one column) shifts h1 of the next step
   (resp. h2 of that column). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.MuonBatch.Rows

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open SpanBatch

section Shift

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {nz : ℝ → ℝ} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam : ℝ}

lemma blk_le {B q c : ℕ} (h : q ≤ c) : (q / B) * B ≤ c := (Nat.div_mul_le_self q B).trans h

/-- h1 at column p reads the G-vars below bIdx c only, when (p / B) B ≤ c (every earlier step is complete before the
    transposed uses of column c). -/
lemma h1B_congr (u u' m : ℕ → ℝ) (c : ℕ) (h : ∀ i, i < C.lay.bIdx c → u i = u' i) :
    ∀ p, (p / C.B) * C.B ≤ c →
      h1B C μ ks nz act dact η lam u m p = h1B C μ ks nz act dact η lam u' m p := by
  intro p
  induction p using Nat.strong_induction_on with
  | _ p ih =>
  intro hpc
  rw [h1B_eq, h1B_eq]
  have hd : ∀ k : Fin C.d, u k = u' k := fun k => h k (by
    have := k.isLt
    have := C.lay.e_le_bIdx c
    have : C.lay.e = C.d + 1 := rfl
    omega)
  congr 1
  · exact Finset.sum_congr rfl fun k _ => by rw [hd k]
  · congr 1
    refine Finset.sum_congr rfl fun w _ => Finset.sum_congr rfl fun a _ => ?_
    have hwp := w.isLt
    have hq : (w : ℕ) * C.B + a < p := col_lt' w.isLt a.isLt
    have hwB : ((w : ℕ) + 1) * C.B ≤ c := (Nat.mul_le_mul_right C.B (Nat.succ_le_of_lt hwp)).trans hpc
    have hqc : (w : ℕ) * C.B + a < c := by
      have : ((w : ℕ) + 1) * C.B = (w : ℕ) * C.B + C.B := by ring
      have := a.isLt
      omega
    have hbq : C.lay.bIdx (w * C.B + a) < C.lay.bIdx c := C.lay.bIdx_lt_bIdx hqc
    have hdd : h1B C μ ks nz act dact η lam u m (w * C.B + a) = h1B C μ ks nz act dact η lam u' m (w * C.B + a) :=
      ih _ hq (blk_le hqc.le)
    have hS : (∑ w' : Fin w, ∑ r : Fin ((w' + 1) * C.B),
          (∑ s : Fin ((w' + 1) * C.B), coreB C μ ks nz m w' s r * m (C.lay.qIdx s (w * C.B + a)))
            * act (h1B C μ ks nz act dact η lam u m r))
        = ∑ w' : Fin w, ∑ r : Fin ((w' + 1) * C.B),
          (∑ s : Fin ((w' + 1) * C.B), coreB C μ ks nz m w' s r * m (C.lay.qIdx s (w * C.B + a)))
            * act (h1B C μ ks nz act dact η lam u' m r) := by
      refine Finset.sum_congr rfl fun w' _ => Finset.sum_congr rfl fun r _ => ?_
      have hw' := w'.isLt
      have hr := r.isLt
      have hrp : (r : ℕ) < p := col_lt w.isLt w'.isLt r.isLt
      have hrc : (r : ℕ) < c := by
        have h1 : ((w' : ℕ) + 1) * C.B ≤ (w : ℕ) * C.B := Nat.mul_le_mul_right C.B (Nat.succ_le_of_lt w'.isLt)
        have h2 : (w : ℕ) * C.B ≤ ((w : ℕ) + 1) * C.B := Nat.mul_le_mul_right C.B (Nat.le_succ w)
        omega
      rw [ih r hrp (blk_le hrc.le)]
    rw [hdd, h _ hbq, hS]

/-- The δx1 of column t' B + a shifts with the G-var of its transposed use. -/
lemma dx1B_shift (u u' m : ℕ → ℝ) (t' a : ℕ) (h : ∀ i, i < C.lay.bIdx (t' * C.B) → u i = u' i) :
    dx1B C μ ks nz act dact η lam u' m t' a
      = dx1B C μ ks nz act dact η lam u m t' a
        + (u' (C.lay.bIdx (t' * C.B + a)) - u (C.lay.bIdx (t' * C.B + a))) := by
  simp only [dx1B, SpanBatch.dx1, SpanBatch.decay_one, one_mul]
  have hS : (∑ w' : Fin t', ∑ r : Fin ((w' + 1) * C.B),
        (∑ s : Fin ((w' + 1) * C.B), coreB C μ ks nz m w' s r * m (C.lay.qIdx s (t' * C.B + a)))
          * act (h1B C μ ks nz act dact η lam u' m r))
      = ∑ w' : Fin t', ∑ r : Fin ((w' + 1) * C.B),
        (∑ s : Fin ((w' + 1) * C.B), coreB C μ ks nz m w' s r * m (C.lay.qIdx s (t' * C.B + a)))
          * act (h1B C μ ks nz act dact η lam u m r) := by
    refine Finset.sum_congr rfl fun w' _ => Finset.sum_congr rfl fun r _ => ?_
    have hw' := w'.isLt
    have hr := r.isLt
    have hrc : (r : ℕ) < t' * C.B := by
      have h1 : ((w' : ℕ) + 1) * C.B ≤ t' * C.B := Nat.mul_le_mul_right C.B (Nat.succ_le_of_lt w'.isLt)
      omega
    rw [h1B_congr u u' m (t' * C.B) h r (blk_le hrc.le)]
  rw [hS]
  ring

/-- Shifting the G-vars of the transposed uses of the columns t' B + a (a < B), with every earlier G-var unchanged,
    shifts h1 of the next step by the weighted shifts of their δx1. -/
lemma h1B_shift (u u' m : ℕ → ℝ) (t' : ℕ) {b : ℕ} (hb : b < C.B)
    (h : ∀ i, i < C.lay.bIdx (t' * C.B) → u i = u' i) :
    h1B C μ ks nz act dact η lam u' m ((t' + 1) * C.B + b)
      = h1B C μ ks nz act dact η lam u m ((t' + 1) * C.B + b)
        - η / C.B * ∑ a : Fin C.B, C.ker a b *
          ((u' (C.lay.bIdx (t' * C.B + a)) - u (C.lay.bIdx (t' * C.B + a)))
            * dact (h1B C μ ks nz act dact η lam u m (t' * C.B + a))) := by
  rw [h1B_col_succ C μ ks nz act dact η lam u' m t' hb, h1B_col_succ C μ ks nz act dact η lam u m t' hb]
  have h0 : h1B C μ ks nz act dact η lam u' m (t' * C.B + b) = h1B C μ ks nz act dact η lam u m (t' * C.B + b) :=
    (h1B_congr u u' m (t' * C.B) h _ (by rw [col_div hb])).symm
  have hd : ∀ a : Fin C.B,
      dx1B C μ ks nz act dact η lam u' m t' a * dact (h1B C μ ks nz act dact η lam u' m (t' * C.B + a))
      = (dx1B C μ ks nz act dact η lam u m t' a
          + (u' (C.lay.bIdx (t' * C.B + a)) - u (C.lay.bIdx (t' * C.B + a))))
        * dact (h1B C μ ks nz act dact η lam u m (t' * C.B + a)) := by
    intro a
    rw [dx1B_shift u u' m t' a h,
      (h1B_congr u u' m (t' * C.B) h (t' * C.B + a) (by rw [col_div a.isLt])).symm]
  rw [h0]
  simp only [hd, add_mul, mul_add, Finset.sum_add_distrib]
  ring

/-- h2 and v at the columns r < c read the G-vars below fIdx c only. -/
lemma h2B_congr' (u u' m : ℕ → ℝ) (c : ℕ) (hc : ∀ i, i < C.lay.fIdx c → u i = u' i) :
    ∀ r < c, h2B C μ ks nz act dact dl η lam u m r = h2B C μ ks nz act dact dl η lam u' m r ∧
      vB C μ ks nz act dact dl η lam u m r = vB C μ ks nz act dact dl η lam u' m r := by
  intro r
  induction r using Nat.strong_induction_on with
  | _ r ih =>
  intro hr
  have hd : u C.d = u' C.d := hc _ (by
    have : C.lay.e = C.d + 1 := rfl
    unfold Lay.fIdx
    omega)
  have ih' : ∀ s < r, h2B C μ ks nz act dact dl η lam u m s = h2B C μ ks nz act dact dl η lam u' m s ∧
      vB C μ ks nz act dact dl η lam u m s = vB C μ ks nz act dact dl η lam u' m s :=
    fun s hs => ih s hs (hs.trans hr)
  have hv : vB C μ ks nz act dact dl η lam u m r = vB C μ ks nz act dact dl η lam u' m r := by
    unfold vB SpanBatch.readout
    rw [hd]
    congr 2
    refine Finset.sum_congr rfl fun q _ => ?_
    have hq : (q : ℕ) < r := lt_of_lt_of_le q.isLt (Nat.div_mul_le_self r C.B)
    rw [show SpanBatch.h2 C (fun _ => 1) (muCore C μ ks nz) act dact dl η lam u m q =
      SpanBatch.h2 C (fun _ => 1) (muCore C μ ks nz) act dact dl η lam u' m q from (ih' q hq).1]
  refine ⟨?_, hv⟩
  rw [h2B_eq, h2B_eq, hc _ (C.lay.fIdx_lt_fIdx hr)]
  congr 2
  refine Finset.sum_congr rfl fun w _ => Finset.sum_congr rfl fun s _ => ?_
  have hsp : (s : ℕ) < r := col_lt''' w.isLt s.isLt
  unfold d2B SpanBatch.delta
  have hxy := ih' s hsp
  simp only [h2B, vB] at hxy
  rw [hxy.1, hxy.2]

lemma vB_congr (u u' m : ℕ → ℝ) (c : ℕ) (hc : ∀ i, i < C.lay.fIdx c → u i = u' i) :
    vB C μ ks nz act dact dl η lam u m c = vB C μ ks nz act dact dl η lam u' m c := by
  have hd : u C.d = u' C.d := hc _ (by
    have : C.lay.e = C.d + 1 := rfl
    unfold Lay.fIdx
    omega)
  unfold vB SpanBatch.readout
  rw [hd]
  congr 2
  refine Finset.sum_congr rfl fun q _ => ?_
  have hq : (q : ℕ) < c := lt_of_lt_of_le q.isLt (Nat.div_mul_le_self c C.B)
  rw [show SpanBatch.h2 C (fun _ => 1) (muCore C μ ks nz) act dact dl η lam u m q =
      SpanBatch.h2 C (fun _ => 1) (muCore C μ ks nz) act dact dl η lam u' m q from (h2B_congr' u u' m c hc q hq).1]

/-- Shifting the G-var of the forward use of column c shifts h2 of column c by the same amount. -/
lemma h2B_shift (u u' m : ℕ → ℝ) (c : ℕ) (δ : ℝ) (h : ∀ i, i < C.lay.fIdx c → u i = u' i)
    (hj : u' (C.lay.fIdx c) = u (C.lay.fIdx c) + δ) :
    h2B C μ ks nz act dact dl η lam u' m c = h2B C μ ks nz act dact dl η lam u m c + δ := by
  rw [h2B_eq, h2B_eq, hj]
  have hsum : (∑ w : Fin (c / C.B), ∑ s : Fin ((w + 1) * C.B),
        (∑ r : Fin ((w + 1) * C.B), coreB C μ ks nz m w s r * m (C.lay.pIdx r c))
          * d2B C μ ks nz act dact dl η lam u' m s)
      = ∑ w : Fin (c / C.B), ∑ s : Fin ((w + 1) * C.B),
        (∑ r : Fin ((w + 1) * C.B), coreB C μ ks nz m w s r * m (C.lay.pIdx r c))
          * d2B C μ ks nz act dact dl η lam u m s := by
    refine Finset.sum_congr rfl fun w _ => Finset.sum_congr rfl fun s _ => ?_
    have hsp : (s : ℕ) < c := col_lt''' w.isLt s.isLt
    unfold d2B SpanBatch.delta
    have hxy := h2B_congr' (μ := μ) (ks := ks) (nz := nz) (act := act) (dact := dact)
      (dl := dl) (η := η) (lam := lam) u u' m c h s hsp
    simp only [h2B, vB] at hxy
    rw [hxy.1, hxy.2]
  rw [hsum]
  ring

end Shift

end TensorEngine.Programs.GenX.MuonBatch
