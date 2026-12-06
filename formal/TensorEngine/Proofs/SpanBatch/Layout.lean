/- Instruction layout of the batch Muon program (round 3's `MlpTDefs.lean` layout with a general number of initial
   instructions and of blocks).

   Instructions 0 .. e − 1 are the initial G-vars (the d columns of U, then the readout v; e = d + 1), followed by
   `nb` blocks of `bsz = 4S + 3` instructions: block p (pseudo-column p, the p-th pair (step, batch element)) hosts
   the moments ⟨x_r, x_p⟩ at positions r < S, W forward on x_p at position S (`fIdx`), the output f_p at S + 1
   (`outIdx`), the moments ⟨δ_r, δ_p⟩ at S + 2 + r, and W transposed on δ_p at 2S + 2 (`bIdx`, only for p < S).
   The final 2S positions host the mixed Gram blocks in both orders.
   S is the number of training columns (T steps of B samples: S = T B), nb = S + B blocks (the last B blocks are
   evaluation forward uses only). Every instruction that is not a use of W has its own fresh matrix. -/
import TensorEngine.Proofs.Programs.General.X.Algebra

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch


/-- The layout parameters: e initial instructions, S training columns, nb blocks. -/
structure Lay where
  e : ℕ
  S : ℕ
  nb : ℕ

namespace Lay

variable (L : Lay)

/-- Block size. -/
def bsz : ℕ := 4 * L.S + 3
/-- The start of block t. -/
def bS (t : ℕ) : ℕ := L.e + L.bsz * t
/-- W forward on x_t. -/
def fIdx (t : ℕ) : ℕ := L.e + (L.S + L.bsz * t)
/-- Host of the output moment f_t. -/
def outIdx (t : ℕ) : ℕ := L.e + (L.S + 1 + L.bsz * t)
/-- Host of the moment ⟨x_r, x_t⟩. -/
def pIdx (r t : ℕ) : ℕ := L.e + (r + L.bsz * t)
/-- Host of the moment ⟨δ_r, δ_t⟩. -/
def qIdx (r t : ℕ) : ℕ := L.e + (L.S + 2 + r + L.bsz * t)
/-- W transposed on δ_t. -/
def bIdx (t : ℕ) : ℕ := L.e + (2 * L.S + 2 + L.bsz * t)
/-- A mixed moment with the earlier column's left or right factor first. -/
def mixPos (right : Bool) (r : ℕ) : ℕ := 2 * L.S + 3 + (if right then L.S else 0) + r

/-- Host of a mixed moment. -/
def mixIdx (right : Bool) (r t : ℕ) : ℕ := L.e + (L.mixPos right r + L.bsz * t)

lemma mixPos_lt_bsz (right : Bool) {r : ℕ} (hr : r < L.S) : L.mixPos right r < L.bsz := by
  cases right <;> simp [mixPos, bsz] <;> omega

/-- The number of instructions. -/
def tK : ℕ := L.e + L.bsz * L.nb
/-- Block coordinates of an instruction k ≥ e: block and position. -/
def stepOf (k : ℕ) : ℕ := (k - L.e) / L.bsz
def posOf (k : ℕ) : ℕ := (k - L.e) % L.bsz

/-- The uses of W: forward on x_t (any block), transposed on δ_t (training columns t < S). -/
def isW (k : ℕ) : Prop :=
  L.e ≤ k ∧ (L.posOf k = L.S ∨ (L.posOf k = 2 * L.S + 2 ∧ L.stepOf k < L.S))

instance (k : ℕ) : Decidable (L.isW k) := by unfold isW; infer_instance

/-- Matrices: 0 = W; every other instruction k < tK has its own matrix k + 1. -/
def tMat (k : ℕ) : Fin (L.tK + 1) := if L.isW k then 0 else ⟨min (k + 1) L.tK, by omega⟩

/-- The transposed uses. -/
def tTr (k : ℕ) : Bool := decide (L.e ≤ k ∧ L.posOf k = 2 * L.S + 2 ∧ L.stepOf k < L.S)

lemma bsz_pos : 0 < L.bsz := by unfold bsz; omega

lemma posOf_eq {r t : ℕ} (hr : r < L.bsz) : L.posOf (L.e + (r + L.bsz * t)) = r := by
  unfold posOf
  rw [show L.e + (r + L.bsz * t) - L.e = r + L.bsz * t by omega, Nat.add_mul_mod_self_left,
    Nat.mod_eq_of_lt hr]

lemma stepOf_eq {r t : ℕ} (hr : r < L.bsz) : L.stepOf (L.e + (r + L.bsz * t)) = t := by
  unfold stepOf
  rw [show L.e + (r + L.bsz * t) - L.e = r + L.bsz * t by omega, Nat.add_mul_div_left _ _ L.bsz_pos,
    Nat.div_eq_of_lt hr, zero_add]

lemma decode {k : ℕ} (hk : L.e ≤ k) : k = L.e + (L.posOf k + L.bsz * L.stepOf k) := by
  unfold posOf stepOf
  have := Nat.mod_add_div (k - L.e) L.bsz
  omega

lemma posOf_lt (k : ℕ) : L.posOf k < L.bsz := Nat.mod_lt _ L.bsz_pos

lemma bsz_mul_succ (t : ℕ) : L.bsz * (t + 1) = L.bsz * t + L.bsz := by
  rw [Nat.mul_succ]

lemma bsz_mul_lt {s t : ℕ} (h : s < t) : L.bsz * s + L.bsz ≤ L.bsz * t := by
  have := Nat.mul_le_mul_left L.bsz (Nat.succ_le_of_lt h)
  rw [bsz_mul_succ] at this
  exact this

lemma posOf_fIdx (t : ℕ) : L.posOf (L.fIdx t) = L.S := L.posOf_eq (by unfold bsz; omega)
lemma stepOf_fIdx (t : ℕ) : L.stepOf (L.fIdx t) = t := L.stepOf_eq (by unfold bsz; omega)
lemma posOf_bIdx (t : ℕ) : L.posOf (L.bIdx t) = 2 * L.S + 2 := L.posOf_eq (by unfold bsz; omega)
lemma stepOf_bIdx (t : ℕ) : L.stepOf (L.bIdx t) = t := L.stepOf_eq (by unfold bsz; omega)
lemma posOf_outIdx (t : ℕ) : L.posOf (L.outIdx t) = L.S + 1 := L.posOf_eq (by unfold bsz; omega)
lemma stepOf_outIdx (t : ℕ) : L.stepOf (L.outIdx t) = t := L.stepOf_eq (by unfold bsz; omega)

lemma fIdx_lt_bIdx (t : ℕ) : L.fIdx t < L.bIdx t := by unfold fIdx bIdx; omega
lemma outIdx_lt_bIdx (t : ℕ) : L.outIdx t < L.bIdx t := by unfold outIdx bIdx; omega
lemma fIdx_lt_outIdx (t : ℕ) : L.fIdx t < L.outIdx t := by unfold fIdx outIdx; omega
lemma bIdx_lt_fIdx_succ (t : ℕ) : L.bIdx t < L.fIdx (t + 1) := by
  unfold bIdx fIdx; rw [bsz_mul_succ]; unfold bsz; omega
lemma bIdx_lt_fIdx {s t : ℕ} (h : s < t) : L.bIdx s < L.fIdx t := by
  have := L.bsz_mul_lt h; unfold bIdx fIdx; unfold bsz at this ⊢; omega
lemma fIdx_lt_fIdx {s t : ℕ} (h : s < t) : L.fIdx s < L.fIdx t := by
  have := L.bsz_mul_lt h; unfold fIdx; unfold bsz at this ⊢; omega
lemma bIdx_lt_bIdx {s t : ℕ} (h : s < t) : L.bIdx s < L.bIdx t := by
  have := L.bsz_mul_lt h; unfold bIdx; unfold bsz at this ⊢; omega
lemma fIdx_lt_bIdx_of_le {s t : ℕ} (h : s ≤ t) : L.fIdx s < L.bIdx t := by
  rcases h.lt_or_eq with h | rfl
  · exact (L.fIdx_lt_fIdx h).trans (L.fIdx_lt_bIdx t)
  · exact L.fIdx_lt_bIdx s
lemma fIdx_le_fIdx {a b : ℕ} (h : a ≤ b) : L.fIdx a ≤ L.fIdx b := by
  rcases h.lt_or_eq with h | rfl
  · exact (L.fIdx_lt_fIdx h).le
  · exact le_rfl
lemma bIdx_le_bIdx {a b : ℕ} (h : a ≤ b) : L.bIdx a ≤ L.bIdx b := by
  rcases h.lt_or_eq with h | rfl
  · exact (L.bIdx_lt_bIdx h).le
  · exact le_rfl
lemma bIdx_inj {a b : ℕ} (h : L.bIdx a = L.bIdx b) : a = b := by
  unfold bIdx at h
  exact Nat.eq_of_mul_eq_mul_left L.bsz_pos (by omega)
lemma fIdx_inj {a b : ℕ} (h : L.fIdx a = L.fIdx b) : a = b := by
  unfold fIdx at h
  exact Nat.eq_of_mul_eq_mul_left L.bsz_pos (by omega)

lemma e_le_fIdx (t : ℕ) : L.e ≤ L.fIdx t := by unfold fIdx; omega
lemma e_le_bIdx (t : ℕ) : L.e ≤ L.bIdx t := by unfold bIdx; omega
lemma e_le_pIdx (r t : ℕ) : L.e ≤ L.pIdx r t := by unfold pIdx; omega
lemma e_le_qIdx (r t : ℕ) : L.e ≤ L.qIdx r t := by unfold qIdx; omega
lemma e_le_outIdx (t : ℕ) : L.e ≤ L.outIdx t := by unfold outIdx; omega

lemma fIdx_lt_tK {t : ℕ} (h : t < L.nb) : L.fIdx t < L.tK := by
  have : L.bsz * t + L.bsz ≤ L.bsz * L.nb := by
    have := L.bsz_mul_lt h; exact this
  unfold fIdx tK; unfold bsz at this ⊢; omega
lemma bIdx_lt_tK {t : ℕ} (h : t < L.nb) : L.bIdx t < L.tK := by
  have : L.bsz * t + L.bsz ≤ L.bsz * L.nb := by
    have := L.bsz_mul_lt h; exact this
  unfold bIdx tK; unfold bsz at this ⊢; omega
lemma idx_lt_tK {p t : ℕ} (hp : p < L.bsz) (ht : t < L.nb) : L.e + (p + L.bsz * t) < L.tK := by
  have := Nat.mul_le_mul_left L.bsz (show t + 1 ≤ L.nb by omega)
  rw [Nat.mul_add, mul_one] at this
  unfold tK
  omega
lemma tK_le_fIdx {t : ℕ} (h : L.nb ≤ t) : L.tK ≤ L.fIdx t := by
  have := Nat.mul_le_mul_left L.bsz h
  unfold tK fIdx
  omega

/-- The uses of W are exactly the forward uses (any block) and the transposed uses at columns t < S. -/
lemma isW_iff {k : ℕ} : L.isW k ↔ (∃ t, k = L.fIdx t) ∨ (∃ t, t < L.S ∧ k = L.bIdx t) := by
  constructor
  · rintro ⟨hk, h | ⟨h1, h2⟩⟩
    · left
      refine ⟨L.stepOf k, ?_⟩
      conv_lhs => rw [L.decode hk, h]
      rfl
    · right
      refine ⟨L.stepOf k, h2, ?_⟩
      conv_lhs => rw [L.decode hk, h1]
      rfl
  · rintro (⟨t, rfl⟩ | ⟨t, ht, rfl⟩)
    · exact ⟨L.e_le_fIdx t, Or.inl (L.posOf_fIdx t)⟩
    · exact ⟨L.e_le_bIdx t, Or.inr ⟨L.posOf_bIdx t, by rw [stepOf_bIdx]; exact ht⟩⟩

lemma tTr_fIdx (t : ℕ) : L.tTr (L.fIdx t) = false := by
  unfold tTr
  rw [posOf_fIdx]
  simp only [decide_eq_false_iff_not, not_and]
  intro _ h
  omega

lemma tTr_bIdx {t : ℕ} (ht : t < L.S) : L.tTr (L.bIdx t) = true := by
  unfold tTr
  rw [posOf_bIdx, stepOf_bIdx]
  simp [L.e_le_bIdx t, ht]

lemma tMat_fIdx (t : ℕ) : L.tMat (L.fIdx t) = 0 := by
  unfold tMat; rw [if_pos ((isW_iff L).2 (Or.inl ⟨t, rfl⟩))]
lemma tMat_bIdx {t : ℕ} (ht : t < L.S) : L.tMat (L.bIdx t) = 0 := by
  unfold tMat; rw [if_pos ((isW_iff L).2 (Or.inr ⟨t, ht, rfl⟩))]

lemma tMat_ne_zero {k : ℕ} (hk : k < L.tK) (h : ¬ L.isW k) : L.tMat k ≠ 0 := by
  unfold tMat; rw [if_neg h]
  intro h0
  have := congrArg Fin.val h0
  simp at this
  omega

lemma tMat_inj {k k' : ℕ} (hk : k < L.tK) (hk' : k' < L.tK) (h : ¬ L.isW k) (h' : ¬ L.isW k')
    (he : L.tMat k = L.tMat k') : k = k' := by
  unfold tMat at he; rw [if_neg h, if_neg h'] at he
  have := congrArg Fin.val he
  simp only at this
  omega

lemma not_isW_of_lt {k : ℕ} (hk : k < L.e) : ¬ L.isW k := fun h => by have := h.1; omega

/-- An initial instruction (k < e) is the first use of its own matrix. -/
lemma cls_first {k : ℕ} (hk : k < L.e) :
    ∀ t < k, cls L.tMat L.tTr t ≠ cls L.tMat L.tTr k := by
  intro t ht hc
  have hm := ((cls_eq_iff L.tMat L.tTr).1 hc).1
  have hkK : k < L.tK := by unfold tK; omega
  have := L.tMat_inj (by omega) hkK (L.not_isW_of_lt (by omega)) (L.not_isW_of_lt hk) hm
  omega

lemma cls_eq_fwd {s t : ℕ} (hs : s < L.tK)
    (hc : cls L.tMat L.tTr s = cls L.tMat L.tTr (L.fIdx t)) : ∃ t', s = L.fIdx t' := by
  obtain ⟨hm, htr⟩ := (cls_eq_iff _ _).1 hc
  rw [tMat_fIdx, tTr_fIdx] at *
  have hW : L.isW s := by
    by_contra h
    exact L.tMat_ne_zero hs h hm
  rcases (isW_iff L).1 hW with h | ⟨t', ht', rfl⟩
  · exact h
  · rw [tTr_bIdx L ht'] at htr
    exact absurd htr (by simp)

lemma cls_eq_bwd {s t : ℕ} (ht : t < L.S) (hs : s < L.tK)
    (hc : cls L.tMat L.tTr s = cls L.tMat L.tTr (L.bIdx t)) : ∃ t' < L.S, s = L.bIdx t' := by
  obtain ⟨hm, htr⟩ := (cls_eq_iff _ _).1 hc
  rw [tMat_bIdx L ht, tTr_bIdx L ht] at *
  have hW : L.isW s := by
    by_contra h
    exact L.tMat_ne_zero hs h hm
  rcases (isW_iff L).1 hW with ⟨t', rfl⟩ | h
  · rw [tTr_fIdx] at htr
    exact absurd htr (by simp)
  · exact h

lemma lt_bS {p q w : ℕ} (hp : p < L.bsz) (hq : q ≤ w) : L.e + (p + L.bsz * q) < L.bS (w + 1) := by
  have := Nat.mul_le_mul_left L.bsz hq
  unfold bS
  rw [Nat.mul_succ]
  omega

lemma lt_bS' {p q N : ℕ} (hp : p < L.bsz) (hq : q < N) : L.e + (p + L.bsz * q) < L.bS N := by
  have := Nat.mul_le_mul_left L.bsz (Nat.succ_le_of_lt hq)
  unfold bS
  rw [Nat.mul_succ] at this
  omega

lemma bS_le_tK {N : ℕ} (h : N ≤ L.nb) : L.bS N ≤ L.tK := by
  have := Nat.mul_le_mul_left L.bsz h
  unfold bS tK
  omega

lemma bIdx_lt_bS {r t : ℕ} (h : r < t) : L.bIdx r < L.bS t := by
  have := L.bsz_mul_lt h; unfold bS bIdx; unfold bsz at this ⊢; omega
lemma qIdx_lt_bIdx {q r : ℕ} (hq : q < L.S) : L.qIdx q r < L.bIdx r := by unfold qIdx bIdx; omega
lemma bS_le_bS {s t : ℕ} (h : s ≤ t) : L.bS s ≤ L.bS t := by
  have := Nat.mul_le_mul_left L.bsz h; unfold bS; omega
lemma bS_le_fIdx (t : ℕ) : L.bS t ≤ L.fIdx t := by unfold bS fIdx; omega
lemma pIdx_lt_fIdx {r t : ℕ} (hr : r < L.S) : L.pIdx r t < L.fIdx t := by unfold pIdx fIdx; omega
lemma outIdx_lt_fIdx {r t : ℕ} (h : r < t) : L.outIdx r < L.fIdx t := by
  have := L.bsz_mul_lt h; unfold outIdx fIdx; unfold bsz at this ⊢; omega
lemma qIdx_lt_fIdx {q r t : ℕ} (hq : q < L.S) (h : r < t) : L.qIdx q r < L.fIdx t := by
  have := L.bsz_mul_lt h; unfold qIdx fIdx; unfold bsz at this ⊢; omega
lemma bS_stepOf_le {k : ℕ} (hk : L.e ≤ k) : L.bS (L.stepOf k) ≤ k := by
  have := L.decode hk
  unfold bS
  omega
lemma stepOf_lt_nb (hnb : 0 < L.nb) {k : ℕ} (hk : k < L.tK) : L.stepOf k < L.nb := by
  unfold stepOf tK at *
  by_cases hke : L.e ≤ k
  · have h1 : (k - L.e) < L.bsz * L.nb := by omega
    exact Nat.div_lt_of_lt_mul h1
  · have : k - L.e = 0 := by omega
    rw [this, Nat.zero_div]
    exact hnb

lemma stepOf_le_of_lt_bS {a w : ℕ} (h : a < L.bS (w + 1)) : L.stepOf a ≤ w := by
  have hp : 0 < L.bsz * (w + 1) := Nat.mul_pos L.bsz_pos (Nat.succ_pos w)
  unfold stepOf
  unfold bS at h
  by_cases hae : L.e ≤ a
  · have : a - L.e < L.bsz * (w + 1) := by omega
    have := Nat.div_lt_of_lt_mul this
    omega
  · have : a - L.e = 0 := by omega
    rw [this, Nat.zero_div]
    omega

end Lay

end TensorEngine.Programs.GenX.MuonBatch
