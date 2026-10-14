/- The row values read the G-vars and moments of a bounded prefix only: slot s of step t reads the indices below
   `need L T t s` (the start of the first instruction that consumes it). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.PreNormLimit.Order
import TensorEngine.Proofs.PreNormLimit.Rows

noncomputable section

namespace TensorEngine.Programs.PreNorm

section Congr

variable {act dact dl sc : ℝ → ℝ} {c ηu ηW ηv γ : ℝ} {L T : ℕ}

/-- The prefix length that slot s of step t depends on. -/
def need (L T t s : ℕ) : ℕ :=
  if s ≤ L then iS L T s t else if s = L + 1 then iS L T L t else jS L T (2 * L + 2 - s) t

lemma need_X {t s : ℕ} (h : s ≤ L) : need L T t s = iS L T s t := by unfold need; rw [if_pos h]
lemma need_V (t : ℕ) : need L T t (L + 1) = iS L T L t := by
  unfold need; rw [if_neg (by omega), if_pos rfl]
lemma need_D {t s : ℕ} (h : L + 2 ≤ s) : need L T t s = jS L T (2 * L + 2 - s) t := by
  unfold need; rw [if_neg (by omega), if_neg (by omega)]

theorem val_congr (u u' m m' : ℕ → ℝ) :
    ∀ t, t ≤ T → ∀ s, s ≤ 2 * L + 2 → ∀ N, need L T t s ≤ N → (∀ i, i < N → u i = u' i) →
      (∀ b, b < N → m b = m' b) →
      val act dact dl sc c ηu ηW ηv γ L T u m t s = val act dact dl sc c ηu ηW ηv γ L T u' m' t s := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ihT =>
  intro htT s
  induction s using Nat.strong_induction_on with
  | _ s ihS =>
  intro hs N hN hu hm
  have hstep : ∀ r < t, ∀ s' ≤ 2 * L + 2, need L T r s' ≤ N →
      val act dact dl sc c ηu ηW ηv γ L T u m r s' = val act dact dl sc c ηu ηW ηv γ L T u' m' r s' :=
    fun r hr s' hs' hn => ihT r hr (by omega) s' hs' N hn hu hm
  -- every earlier step ends before step t's first forward block
  have hearly : ∀ r < t, 2 + bz L T * (r + 1) ≤ iS L T 0 t := fun r hr => (step_lt hr).trans (iS_zero_ge t)
  have hS0 : iS L T 0 t ≤ iS L T s t ∨ L < s := by
    by_cases h : s ≤ L
    · exact Or.inl (iS_mono (Nat.zero_le s) t)
    · exact Or.inr (by omega)
  by_cases h0 : s = 0
  · subst h0
    rw [val_X0, val_X0]
    have hN0 : iS L T 0 t ≤ N := by rw [need_X (Nat.zero_le L)] at hN; exact hN
    have h2 : 2 ≤ iS L T 0 t := by unfold iS; omega
    have e : ∑ r : Fin t, val act dact dl sc c ηu ηW ηv γ L T u m r (2 * L + 2)
        = ∑ r : Fin t, val act dact dl sc c ηu ηW ηv γ L T u' m' r (2 * L + 2) := by
      refine Finset.sum_congr rfl fun r _ => hstep r r.isLt _ le_rfl ?_
      rw [need_D (by omega), Nat.sub_self, jS_zero]
      exact (hearly r r.isLt).trans hN0
    rw [e, hu 0 (by omega)]
  by_cases h1 : s ≤ L
  · have hs1 : 1 ≤ s := by omega
    rw [val_X t hs1 h1, val_X t hs1 h1]
    have hNs : iS L T s t ≤ N := by rw [need_X h1] at hN; exact hN
    have hprev := ihS (s - 1) (by omega) (by omega) N
      (by rw [need_X (by omega)]; exact (iS_mono (by omega) t).trans hNs) hu hm
    have hF : iF L T (s - 1) t < N := by
      have := iF_lt_iS (L := L) (T := T) (l := s - 1) t (by omega)
      rw [Nat.sub_add_cancel hs1] at this
      omega
    have e : ∑ r : Fin t, m (iP L T (s - 1) r t) * val act dact dl sc c ηu ηW ηv γ L T u m r (2 * L + 2 - s)
        = ∑ r : Fin t, m' (iP L T (s - 1) r t) * val act dact dl sc c ηu ηW ηv γ L T u' m' r (2 * L + 2 - s) := by
      refine Finset.sum_congr rfl fun r _ => ?_
      have hrT : (r : ℕ) < T := lt_of_lt_of_le r.isLt htT
      have hP : iP L T (s - 1) r t < N := by
        have h := iP_lt_iF (L := L) (T := T) (l := s - 1) (r := r) t hrT
        have h' := iF_lt_iS (L := L) (T := T) (l := s - 1) t (by omega)
        rw [Nat.sub_add_cancel hs1] at h'
        omega
      rw [hm _ hP, hstep r r.isLt (2 * L + 2 - s) (by omega) ?_]
      rw [need_D (by omega), show 2 * L + 2 - (2 * L + 2 - s) = s by omega]
      have := jS_le_step (L := L) (T := T) (l := s) h1 r
      have h3 := hearly r r.isLt
      have h4 : iS L T 0 t ≤ iS L T s t := iS_mono (Nat.zero_le s) t
      omega
    rw [hprev, e, hu _ hF]
  by_cases h2 : s = L + 1
  · subst h2
    rw [val_V, val_V]
    have hNo : iO L T t ≤ N := by rw [need_V, iS_L] at hN; exact hN
    have hge := iO_ge_step (L := L) (T := T) t
    have e : ∑ r : Fin t, dl (m (iO L T r)) * val act dact dl sc c ηu ηW ηv γ L T u m r L
        = ∑ r : Fin t, dl (m' (iO L T r)) * val act dact dl sc c ηu ηW ηv γ L T u' m' r L := by
      refine Finset.sum_congr rfl fun r _ => ?_
      have hr := iO_lt_step (L := L) (T := T) r
      have hs := step_lt (L := L) (T := T) r.isLt
      have hO : iO L T r < N := by omega
      rw [hm _ hO, hstep r r.isLt L (by omega) ?_]
      rw [need_X le_rfl, iS_L]
      omega
    rw [e, hu 1 (by unfold iO at hNo; omega)]
  by_cases h3 : s = L + 2
  · subst h3
    rw [val_DL, val_DL]
    have hNj : jS L T L t ≤ N := by
      rw [need_D le_rfl, show 2 * L + 2 - (L + 2) = L by omega] at hN; exact hN
    have hO := iO_lt_jS (L := L) (T := T) t
    have hV := ihS (L + 1) (by omega) (by omega) N
      (by rw [need_V, iS_L]; omega) hu hm
    rw [hV, hm _ (by omega)]
  · have hs3 : L + 3 ≤ s := by omega
    rw [val_D t hs3, val_D t hs3]
    set l := 2 * L + 2 - s with hl
    have hlL : l < L := by omega
    have hNj : jS L T l t ≤ N := by rw [need_D (by omega)] at hN; exact hN
    have hprev := ihS (s - 1) (by omega) (by omega) N (by
      rw [need_D (by omega), show 2 * L + 2 - (s - 1) = l + 1 by omega]
      exact (jS_mono (Nat.le_succ l) (by omega) t).trans hNj) hu hm
    have hX := ihS l (by omega) (by omega) N (by
      rw [need_X hlL.le]; exact (iS_le_jS hlL.le t).trans hNj) hu hm
    have hB : iB L T l t < N := by have := iB_succ (L := L) (T := T) hlL t; omega
    have hA : iA L T l t < N := by have := iA_succ (L := L) (T := T) hlL t; omega
    have hMt : iM L T l t < N := by
      have h1 := iM_eq_iS (L := L) (T := T) l t
      have h2 := iS_mono (L := L) (T := T) hlL.le t
      rw [iS_L] at h2
      have h3 := iO_lt_jS (L := L) (T := T) t
      have h4 := jS_mono (L := L) (T := T) (Nat.zero_le l) hlL.le t
      have h5 := jS_mono (L := L) (T := T) hlL.le le_rfl t
      omega
    have hMr : ∀ r : Fin t, iM L T l r < N := by
      intro r
      have h1 := iM_lt_step (L := L) (T := T) hlL r
      have h2 := hearly r r.isLt
      have h3 : iS L T 0 t ≤ iS L T l t := iS_mono (Nat.zero_le l) t
      have h4 := iS_le_jS (L := L) (T := T) hlL.le t
      omega
    have e : ∑ r : Fin t, m (iQ L T l r t)
          * act (γ * sc (m (iM L T l r)) * val act dact dl sc c ηu ηW ηv γ L T u m r l)
        = ∑ r : Fin t, m' (iQ L T l r t)
          * act (γ * sc (m' (iM L T l r)) * val act dact dl sc c ηu ηW ηv γ L T u' m' r l) := by
      refine Finset.sum_congr rfl fun r _ => ?_
      have hrT : (r : ℕ) < T := lt_of_lt_of_le r.isLt htT
      have hQ : iQ L T l r t < N := by
        have := iQ_le_iB (L := L) (T := T) (l := l) (r := r) hrT.le t
        omega
      rw [hm _ hQ, hm _ (hMr r), hstep r r.isLt l (by omega) ?_]
      rw [need_X hlL.le]
      have h5 := iS_mono (L := L) (T := T) hlL.le r
      rw [iS_L] at h5
      have h6 := iO_lt_step (L := L) (T := T) r
      have h7 := hearly r r.isLt
      have h8 : iS L T 0 t ≤ iS L T l t := iS_mono (Nat.zero_le l) t
      have h9 := iS_le_jS (L := L) (T := T) hlL.le t
      omega
    simp only [wRow]
    rw [hm _ hMt, hm _ hA, hprev, hX, e, hu _ hB]

end Congr

end TensorEngine.Programs.PreNorm
