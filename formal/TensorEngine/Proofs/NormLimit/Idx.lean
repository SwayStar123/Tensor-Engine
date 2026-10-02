/- Index arithmetic of the normalised MLP program's layout (`Defs.lean`) and the facts about which G-vars and moments the
   row functions read (congruence lemmas), used to identify the program's G-vars and moments with the executed network. -/
import TensorEngine.Proofs.NormLimit.Stab

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX

section Idx

variable (T : ℕ)

lemma bzN_pos : 0 < bzN T := by unfold bzN; omega

lemma poN_idx {t p : ℕ} (hp : p < bzN T) : poN T (idxN T t p) = p := by
  unfold poN idxN
  rw [show 2 + (p + bzN T * t) - 2 = p + bzN T * t by omega, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hp]

lemma stN_idx {t p : ℕ} (hp : p < bzN T) : stN T (idxN T t p) = t := by
  unfold stN idxN
  rw [show 2 + (p + bzN T * t) - 2 = p + bzN T * t by omega, Nat.add_mul_div_left _ _ (bzN_pos T),
    Nat.div_eq_of_lt hp, zero_add]

lemma two_le_idx (t p : ℕ) : 2 ≤ idxN T t p := by unfold idxN; omega

lemma bzN_mul_succ (t : ℕ) : bzN T * (t + 1) = bzN T * t + bzN T := by rw [Nat.mul_succ]

lemma bzN_mul_lt {s t : ℕ} (h : s < t) : bzN T * s + bzN T ≤ bzN T * t := by
  have := Nat.mul_le_mul_left (bzN T) (Nat.succ_le_of_lt h)
  rwa [bzN_mul_succ] at this

lemma idx_lt_idx_of_lt {s t p p' : ℕ} (hp : p < bzN T) (h : s < t) : idxN T s p < idxN T t p' := by
  have := bzN_mul_lt T h
  unfold idxN
  omega

lemma idx_lt_idx_pos {t p p' : ℕ} (h : p < p') : idxN T t p < idxN T t p' := by
  unfold idxN
  omega

lemma idx_le_idx_of_le {s t p p' : ℕ} (hp : p < bzN T) (hs : s ≤ t) (hpp : s = t → p ≤ p') :
    idxN T s p ≤ idxN T t p' := by
  rcases hs.lt_or_eq with h | rfl
  · exact (idx_lt_idx_of_lt T hp h).le
  · unfold idxN
    have := hpp rfl
    omega

/-- Start of block t. -/
abbrev bSN (t : ℕ) : ℕ := 2 + bzN T * t

lemma bSN_le_idx (t p : ℕ) : bSN T t ≤ idxN T t p := by unfold bSN idxN; omega

lemma bSN_le_bSN {s t : ℕ} (h : s ≤ t) : bSN T s ≤ bSN T t := by
  have := Nat.mul_le_mul_left (bzN T) h
  unfold bSN
  omega

lemma muI_eq (t : ℕ) : muI T t = bSN T t := by unfold muI idxN bSN; omega

lemma idx_lt_bSN {r t p : ℕ} (hp : p < bzN T) (h : r < t) : idxN T r p < bSN T t := by
  have := bzN_mul_lt T h
  unfold idxN bSN
  omega

lemma bzN_val : bzN T = 2 * T + 7 := rfl

lemma idx_lt_kN {p t : ℕ} (hp : p < bzN T) (ht : t ≤ T) : idxN T t p < kN T := by
  have := Nat.mul_le_mul_left (bzN T) (show t + 1 ≤ T + 1 by omega)
  rw [bzN_mul_succ] at this
  unfold kN idxN
  omega
/-! ### Positions and steps of the hosts -/

lemma poN_muI (t : ℕ) : poN T (muI T t) = 0 := poN_idx T (by unfold bzN; omega)
lemma stN_muI (t : ℕ) : stN T (muI T t) = t := stN_idx T (by unfold bzN; omega)
lemma poN_pI {r : ℕ} (t : ℕ) (hr : r < T) : poN T (pI T r t) = 1 + r := poN_idx T (by unfold bzN; omega)
lemma stN_pI {r : ℕ} (t : ℕ) (hr : r < T) : stN T (pI T r t) = t := stN_idx T (by unfold bzN; omega)
lemma poN_fI (t : ℕ) : poN T (fI T t) = T + 1 := poN_idx T (by unfold bzN; omega)
lemma stN_fI (t : ℕ) : stN T (fI T t) = t := stN_idx T (by unfold bzN; omega)
lemma poN_oI (t : ℕ) : poN T (oI T t) = T + 2 := poN_idx T (by unfold bzN; omega)
lemma stN_oI (t : ℕ) : stN T (oI T t) = t := stN_idx T (by unfold bzN; omega)
lemma poN_qI {r : ℕ} (t : ℕ) (hr : r < T) : poN T (qI T r t) = T + 3 + r := poN_idx T (by unfold bzN; omega)
lemma stN_qI {r : ℕ} (t : ℕ) (hr : r < T) : stN T (qI T r t) = t := stN_idx T (by unfold bzN; omega)
lemma poN_bI (t : ℕ) : poN T (bI T t) = 2 * T + 3 := poN_idx T (by unfold bzN; omega)
lemma stN_bI (t : ℕ) : stN T (bI T t) = t := stN_idx T (by unfold bzN; omega)
lemma poN_tauI (t : ℕ) : poN T (tauI T t) = 2 * T + 4 := poN_idx T (by unfold bzN; omega)
lemma stN_tauI (t : ℕ) : stN T (tauI T t) = t := stN_idx T (by unfold bzN; omega)
lemma poN_upI (t : ℕ) : poN T (upI T t) = 2 * T + 5 := poN_idx T (by unfold bzN; omega)
lemma stN_upI (t : ℕ) : stN T (upI T t) = t := stN_idx T (by unfold bzN; omega)
lemma poN_dI (t : ℕ) : poN T (dI T t) = 2 * T + 6 := poN_idx T (by unfold bzN; omega)
lemma stN_dI (t : ℕ) : stN T (dI T t) = t := stN_idx T (by unfold bzN; omega)

lemma two_le_fI (t : ℕ) : 2 ≤ fI T t := two_le_idx T _ _
lemma two_le_bI (t : ℕ) : 2 ≤ bI T t := two_le_idx T _ _

lemma isWN_fI (t : ℕ) : isWN T (fI T t) := ⟨two_le_fI T t, Or.inl (poN_fI T t)⟩
lemma isWN_bI (t : ℕ) : isWN T (bI T t) := ⟨two_le_bI T t, Or.inr (poN_bI T t)⟩

lemma trN_fI (t : ℕ) : trN T (fI T t) = false := by
  unfold trN
  rw [poN_fI]
  simp only [decide_eq_false_iff_not, not_and]
  intro _ h
  omega

lemma trN_bI (t : ℕ) : trN T (bI T t) = true := by
  unfold trN
  rw [poN_bI]
  simp [two_le_bI T t]

lemma matN_fI (t : ℕ) : matN T (fI T t) = 0 := by unfold matN; rw [if_pos (isWN_fI T t)]
lemma matN_bI (t : ℕ) : matN T (bI T t) = 0 := by unfold matN; rw [if_pos (isWN_bI T t)]

lemma phiN_fI (act dact dl s : ℝ → ℝ) (η γ : ℝ) (t : ℕ) (m u : Fin (fI T t) → ℝ) :
    phiN act dact dl s η γ T (fI T t) m u = x1N act dact s η γ T (eg u) (eg m) t := by
  unfold phiN
  rw [if_pos ⟨two_le_fI T t, poN_fI T t⟩, stN_fI]

lemma phiN_bI (act dact dl s : ℝ → ℝ) (η γ : ℝ) (t : ℕ) (m u : Fin (bI T t) → ℝ) :
    phiN act dact dl s η γ T (bI T t) m u = d2N act dact dl η T (eg u) (eg m) t := by
  unfold phiN
  rw [if_neg (by rw [poN_bI]; omega), if_pos ⟨two_le_bI T t, poN_bI T t⟩, stN_bI]

/-! ### Order of the hosts -/

lemma one_lt_fI (t : ℕ) : 1 < fI T t := by unfold fI idxN; omega

lemma idx_lt_bSN_succ {t p : ℕ} (hp : p < bzN T) : idxN T t p < bSN T (t + 1) := idx_lt_bSN T hp (Nat.lt_succ_self t)

lemma bSN_lt_idx_of_pos {t p : ℕ} (hp : 0 < p) : bSN T t < idxN T t p := by unfold bSN idxN; omega

lemma muI_lt_idx {t p : ℕ} (hp : 0 < p) : muI T t < idxN T t p := by rw [muI_eq]; exact bSN_lt_idx_of_pos T hp

lemma bSN_succ_le_fI {r t : ℕ} (h : r < t) : bSN T (r + 1) ≤ fI T t := by
  have := bzN_mul_lt T (Nat.succ_le_of_lt h)
  have h2 := bzN_mul_succ T r
  unfold bSN fI idxN
  have : bzN T * (r + 1) + bzN T ≤ bzN T * t ∨ r + 1 = t := by
    rcases Nat.lt_or_ge (r + 1) t with h' | h'
    · left; exact bzN_mul_lt T h'
    · right; omega
  rcases this with h' | h'
  · omega
  · subst h'; omega

lemma fI_lt_fI {r t : ℕ} (h : r < t) : fI T r < fI T t := idx_lt_idx_of_lt T (by unfold bzN; omega) h
lemma oI_lt_fI {r t : ℕ} (h : r < t) : oI T r < fI T t := idx_lt_idx_of_lt T (by unfold bzN; omega) h
lemma pI_lt_fI {r t : ℕ} (hr : r < T) : pI T r t < fI T t := idx_lt_idx_pos T (by omega)
lemma fI_lt_oI (t : ℕ) : fI T t < oI T t := idx_lt_idx_pos T (by omega)
lemma fI_lt_bI (t : ℕ) : fI T t < bI T t := idx_lt_idx_pos T (by omega)
lemma oI_lt_bI (t : ℕ) : oI T t < bI T t := idx_lt_idx_pos T (by omega)
lemma fI_lt_qI {r : ℕ} (t : ℕ) : fI T t < qI T r t := idx_lt_idx_pos T (by omega)
lemma oI_lt_qI {r : ℕ} (t : ℕ) : oI T t < qI T r t := idx_lt_idx_pos T (by omega)
lemma qI_lt_bI {r : ℕ} (t : ℕ) (hr : r < T) : qI T r t < bI T t := idx_lt_idx_pos T (by omega)
lemma bI_lt_tauI (t : ℕ) : bI T t < tauI T t := idx_lt_idx_pos T (by omega)
lemma tauI_lt_upI (t : ℕ) : tauI T t < upI T t := idx_lt_idx_pos T (by omega)
lemma tauI_lt_dI (t : ℕ) : tauI T t < dI T t := idx_lt_idx_pos T (by omega)
lemma upI_lt_dI (t : ℕ) : upI T t < dI T t := idx_lt_idx_pos T (by omega)

end Idx

end TensorEngine.Programs.NormNet
