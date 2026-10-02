/- Index arithmetic of the batch program (`Defs.lean`): block coordinates, the order of the instructions of a block
   and of different blocks, the uses of W. -/
import TensorEngine.Proofs.BatchLimit.Defs

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs

namespace Cfg

variable (c : Cfg)

lemma bsz_eq : c.bsz = 2 * c.N + 3 := rfl

lemma P_pos : 0 < c.P := Nat.add_pos_left c.hB _

lemma two_le_bsz : 2 ≤ c.bsz := by unfold bsz; omega

lemma bsz_pos : 0 < c.bsz := by unfold bsz; omega

lemma posOf_eq {p s : ℕ} (hp : p < c.bsz) : c.posOf (c.o + (p + c.bsz * s)) = p := by
  unfold posOf
  rw [show c.o + (p + c.bsz * s) - c.o = p + c.bsz * s by omega, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hp]

lemma stepOf_eq {p s : ℕ} (hp : p < c.bsz) : c.stepOf (c.o + (p + c.bsz * s)) = s := by
  unfold stepOf
  rw [show c.o + (p + c.bsz * s) - c.o = p + c.bsz * s by omega, Nat.add_mul_div_left _ _ c.bsz_pos,
    Nat.div_eq_of_lt hp, zero_add]

lemma decode {k : ℕ} (hk : c.o ≤ k) : k = c.o + (c.posOf k + c.bsz * c.stepOf k) := by
  unfold posOf stepOf
  have := Nat.mod_add_div (k - c.o) c.bsz
  omega

lemma posOf_lt (k : ℕ) : c.posOf k < c.bsz := Nat.mod_lt _ c.bsz_pos

lemma bsz_mul_lt {s t : ℕ} (h : s < t) : c.bsz * s + c.bsz ≤ c.bsz * t := by
  have := Nat.mul_le_mul_left c.bsz (Nat.succ_le_of_lt h)
  rw [Nat.mul_succ] at this
  exact this

lemma bsz_mul_le {s t : ℕ} (h : s ≤ t) : c.bsz * s ≤ c.bsz * t := Nat.mul_le_mul_left c.bsz h

lemma N_lt_bsz : c.N < c.bsz := by unfold bsz; omega

lemma posOf_fIdx (s : ℕ) : c.posOf (c.fIdx s) = c.N := c.posOf_eq (by unfold bsz; omega)
lemma stepOf_fIdx (s : ℕ) : c.stepOf (c.fIdx s) = s := c.stepOf_eq (by unfold bsz; omega)
lemma posOf_bIdx (s : ℕ) : c.posOf (c.bIdx s) = 2 * c.N + 2 := c.posOf_eq (by unfold bsz; omega)
lemma stepOf_bIdx (s : ℕ) : c.stepOf (c.bIdx s) = s := c.stepOf_eq (by unfold bsz; omega)
lemma posOf_outIdx (s : ℕ) : c.posOf (c.outIdx s) = c.N + 1 := c.posOf_eq (by unfold bsz; omega)
lemma stepOf_outIdx (s : ℕ) : c.stepOf (c.outIdx s) = s := c.stepOf_eq (by unfold bsz; omega)
lemma posOf_pIdx {r : ℕ} (hr : r < c.N) (s : ℕ) : c.posOf (c.pIdx r s) = r := c.posOf_eq (by unfold bsz; omega)
lemma stepOf_pIdx {r : ℕ} (hr : r < c.N) (s : ℕ) : c.stepOf (c.pIdx r s) = s :=
  c.stepOf_eq (by unfold bsz; omega)
lemma posOf_qIdx {r : ℕ} (hr : r < c.N) (s : ℕ) : c.posOf (c.qIdx r s) = c.N + 2 + r :=
  c.posOf_eq (by unfold bsz; omega)
lemma stepOf_qIdx {r : ℕ} (hr : r < c.N) (s : ℕ) : c.stepOf (c.qIdx r s) = s :=
  c.stepOf_eq (by unfold bsz; omega)

/-- Every instruction of a block precedes the next block. -/
lemma idx_lt_bS {p r s : ℕ} (hp : p < c.bsz) (h : r < s) : c.o + (p + c.bsz * r) < c.bS s := by
  have := c.bsz_mul_lt h
  unfold bS
  omega

lemma bS_le_bS {s t : ℕ} (h : s ≤ t) : c.bS s ≤ c.bS t := by
  have := c.bsz_mul_le h
  unfold bS
  omega

lemma bS_le_fIdx (s : ℕ) : c.bS s ≤ c.fIdx s := by unfold bS fIdx; omega

lemma bIdx_lt_bS {r s : ℕ} (h : r < s) : c.bIdx r < c.bS s := c.idx_lt_bS (by unfold bsz; omega) h

lemma outIdx_lt_bS {r s : ℕ} (h : r < s) : c.outIdx r < c.bS s := c.idx_lt_bS (by unfold bsz; omega) h

lemma qIdx_lt_bIdx {q : ℕ} (hq : q < c.N) (r : ℕ) : c.qIdx q r < c.bIdx r := by unfold qIdx bIdx; omega

lemma pIdx_lt_fIdx {r : ℕ} (hr : r < c.N) (s : ℕ) : c.pIdx r s < c.fIdx s := by unfold pIdx fIdx; omega

lemma fIdx_lt_outIdx (s : ℕ) : c.fIdx s < c.outIdx s := by unfold fIdx outIdx; omega
lemma fIdx_lt_bIdx (s : ℕ) : c.fIdx s < c.bIdx s := by unfold fIdx bIdx; omega
lemma outIdx_lt_bIdx (s : ℕ) : c.outIdx s < c.bIdx s := by unfold outIdx bIdx; omega
lemma fIdx_lt_qIdx {r : ℕ} (hr : r < c.N) (s : ℕ) : c.fIdx s < c.qIdx r s := by unfold fIdx qIdx; omega
lemma outIdx_lt_qIdx {r : ℕ} (hr : r < c.N) (s : ℕ) : c.outIdx s < c.qIdx r s := by unfold outIdx qIdx; omega
lemma pIdx_lt_fIdx' {r : ℕ} (hr : r < c.N) (s : ℕ) : c.pIdx r s < c.fIdx s := c.pIdx_lt_fIdx hr s

lemma fIdx_lt_fIdx {r s : ℕ} (h : r < s) : c.fIdx r < c.fIdx s := by
  have := c.bsz_mul_lt h; have := c.bsz_pos; unfold fIdx; omega
lemma outIdx_lt_fIdx {r s : ℕ} (h : r < s) : c.outIdx r < c.fIdx s := by
  have := c.bsz_mul_lt h; have := c.two_le_bsz; have := c.bsz_eq; unfold outIdx fIdx; omega
lemma bIdx_lt_fIdx {r s : ℕ} (h : r < s) : c.bIdx r < c.fIdx s := by
  have := c.bsz_mul_lt h; have := c.two_le_bsz; have := c.bsz_eq; unfold bIdx fIdx; omega
lemma bIdx_lt_bIdx {r s : ℕ} (h : r < s) : c.bIdx r < c.bIdx s := by
  have := c.bsz_mul_lt h; have := c.bsz_pos; unfold bIdx; omega

lemma o_le_fIdx (s : ℕ) : c.o ≤ c.fIdx s := by unfold fIdx; omega
lemma o_le_bIdx (s : ℕ) : c.o ≤ c.bIdx s := by unfold bIdx; omega
lemma o_le_outIdx (s : ℕ) : c.o ≤ c.outIdx s := by unfold outIdx; omega
lemma o_le_bS (s : ℕ) : c.o ≤ c.bS s := by unfold bS; omega
/-- The readout weights g_d come before every block. -/
lemma d_lt_fIdx (s : ℕ) : c.d < c.fIdx s := by unfold fIdx o; omega
lemma d_lt_bIdx (s : ℕ) : c.d < c.bIdx s := by unfold bIdx o; omega
lemma d_lt_bS (s : ℕ) : c.d < c.bS s := by unfold bS o; omega
lemma j_lt_bS {j : ℕ} (hj : j < c.d) (s : ℕ) : j < c.bS s := by unfold bS o; omega

/-- Instruction index of block s ≤ T-th... : every instruction of block s < nb is below K. -/
lemma idx_lt_K {p s : ℕ} (hp : p < c.bsz) (hs : s < c.nb) : c.o + (p + c.bsz * s) < c.K := by
  have h2 := c.bsz_mul_le (Nat.succ_le_of_lt hs)
  rw [Nat.mul_succ] at h2
  unfold K
  omega

lemma fIdx_lt_K {s : ℕ} (hs : s < c.nb) : c.fIdx s < c.K := c.idx_lt_K (p := c.N) (by unfold bsz; omega) hs
lemma outIdx_lt_K {s : ℕ} (hs : s < c.nb) : c.outIdx s < c.K :=
  c.idx_lt_K (p := c.N + 1) (by unfold bsz; omega) hs
lemma bIdx_lt_K {s : ℕ} (hs : s < c.nb) : c.bIdx s < c.K :=
  c.idx_lt_K (p := 2 * c.N + 2) (by unfold bsz; omega) hs
lemma pIdx_lt_K {r s : ℕ} (hr : r < c.N) (hs : s < c.nb) : c.pIdx r s < c.K :=
  c.idx_lt_K (p := r) (by unfold bsz; omega) hs
lemma qIdx_lt_K {r s : ℕ} (hr : r < c.N) (hs : s < c.nb) : c.qIdx r s < c.K := by
  have := c.idx_lt_K (p := c.N + 2 + r) (by unfold bsz; omega) hs
  unfold qIdx
  convert this using 2

lemma cut_le_N {s : ℕ} (hs : s < c.nb) : c.cut s ≤ c.N := by
  have h1 : s / c.P < c.T + 1 := by
    rw [Nat.div_lt_iff_lt_mul c.P_pos, Nat.add_mul, one_mul]
    exact hs
  unfold cut N
  rw [Nat.mul_comm c.T]
  exact Nat.mul_le_mul_left _ (Nat.lt_succ_iff.1 h1)

end Cfg

end TensorEngine.BatchLimit
