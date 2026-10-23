/- τ*_0 = 0 at initialisation: the limit of ⟨γ δx1_0, act(h1_0)⟩_n vanishes (the backward at init is Gaussian-independent of the
   forward: the transposed use of W_0 has coefficient c* = E[ξ_f ℓ'(f*) v act'(h2)] = 0, because the readout v is an independent
   mean-zero coordinate). Then the program's G-var of the transposed use is its pivot times its own fresh coordinate, which is
   independent of act(h1_0). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.NormLimit.Idx
import TensorEngine.Proofs.Programs.General.X.Algebra

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX

section Classes

variable (T : ℕ)

lemma kN_ge_two (T : ℕ) : 2 ≤ kN T := by unfold kN; omega

lemma bI_zero : bI T 0 = 2 * T + 5 := by unfold bI idxN; simp; omega
lemma fI_zero : fI T 0 = T + 3 := by unfold fI idxN; simp; omega

lemma matN_ne_zero_of_not_W {k : ℕ} (hk : ¬ isWN T k) : matN T k ≠ 0 := by
  unfold matN
  rw [if_neg hk]
  intro h0
  have := congrArg Fin.val h0
  have h2 := kN_ge_two T
  simp at this
  omega

lemma isWN_below_bI {s : ℕ} (hs : s < bI T 0) (h : isWN T s) : s = fI T 0 := by
  rw [bI_zero] at hs
  rw [fI_zero]
  obtain ⟨h2, h | h⟩ := h
  · have : poN T s = s - 2 := by unfold poN; exact Nat.mod_eq_of_lt (by unfold bzN; omega)
    omega
  · have : poN T s = s - 2 := by unfold poN; exact Nat.mod_eq_of_lt (by unfold bzN; omega)
    omega

lemma cls_bI_first : ∀ s < bI T 0, cls (matN T) (trN T) s ≠ cls (matN T) (trN T) (bI T 0) := by
  intro s hs hc
  obtain ⟨hm, htr⟩ := (GenX.cls_eq_iff (matN T) (trN T)).1 hc
  rw [matN_bI] at hm
  by_cases hW : isWN T s
  · have := isWN_below_bI T hs hW
    rw [this, trN_fI, trN_bI] at htr
    simp at htr
  · exact matN_ne_zero_of_not_W T hW hm

lemma cls_opp_bI : ∀ t < bI T 0, cls (matN T) (trN T) t = oppClass (matN T) (trN T) (bI T 0) → t = fI T 0 := by
  intro t ht hc
  obtain ⟨hm, -⟩ := (GenX.cls_eq_opp_iff (matN T) (trN T)).1 hc
  rw [matN_bI] at hm
  by_cases hW : isWN T t
  · exact isWN_below_bI T ht hW
  · exact absurd hm (matN_ne_zero_of_not_W T hW)

lemma cls_fI_opp : cls (matN T) (trN T) (fI T 0) = oppClass (matN T) (trN T) (bI T 0) := by
  refine (GenX.cls_eq_opp_iff (matN T) (trN T)).2 ⟨by rw [matN_fI, matN_bI], ?_⟩
  rw [trN_fI, trN_bI]
  simp

lemma matN_first_fI : ∀ s < fI T 0, matN T s ≠ matN T (fI T 0) := by
  intro s hs h
  rw [matN_fI] at h
  have hW : ¬ isWN T s := by
    rintro ⟨h2, h' | h'⟩
    · have : poN T s = s - 2 := by
        unfold poN; exact Nat.mod_eq_of_lt (by rw [fI_zero] at hs; unfold bzN; omega)
      rw [fI_zero] at hs
      omega
    · have : poN T s = s - 2 := by
        unfold poN; exact Nat.mod_eq_of_lt (by rw [fI_zero] at hs; unfold bzN; omega)
      rw [fI_zero] at hs
      omega
  exact matN_ne_zero_of_not_W T hW h

lemma matN_first_one : ∀ s < 1, matN T s ≠ matN T 1 := by
  intro s hs h
  have : s = 0 := by omega
  subst this
  have h2 := kN_ge_two T
  have hn0 : ¬ isWN T 0 := fun h' => by have := h'.1; omega
  have hn1 : ¬ isWN T 1 := fun h' => by have := h'.1; omega
  unfold matN at h
  rw [if_neg hn0, if_neg hn1] at h
  have := congrArg Fin.val h
  simp at this
  omega

end Classes

end TensorEngine.Programs.NormNet
