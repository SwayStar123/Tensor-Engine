/- Non-vacuity of `NonDegenerate`: a program that reuses ONE matrix at every instruction and is nondegenerate
   at every horizon. M = 1, σ = 1, x^0 = 1 (constant), x^(k+1) = g^k (instruction k + 1 multiplies W by the
   previous G-var: a linear recurrence g^(k+1) = W g^k / √n). The limit inputs are orthonormal (E 1·1 = 1,
   E ξ_i = 0, E ξ_i ξ_j = δ_ij), so the limit coefficient matrix is the identity and every pivot is 1. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Kernel

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs

/-- `cholRec` of the identity Gram matrix is the identity (for any assignment of matrices). -/
lemma cholRec_delta {M : ℕ} (mat : ℕ → Fin M) :
    ∀ k s, cholRec mat (fun a b => if a = b then (1 : ℝ) else 0) k s = if s = k then 1 else 0 := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ihk =>
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ihs =>
  rcases lt_trichotomy s k with h | rfl | h
  · rw [if_neg h.ne]
    by_cases hm : mat s = mat k
    · rw [cholRec_lt_same mat _ h hm, if_neg h.ne', ihk s h s, if_pos rfl]
      have : ∑ t : Fin s, (if mat t = mat k then
          cholRec mat (fun a b => if a = b then (1 : ℝ) else 0) s t
            * cholRec mat (fun a b => if a = b then (1 : ℝ) else 0) k t else 0) = 0 := by
        refine sum_eq_zero fun t _ => ?_
        rw [ihs t t.isLt, if_neg (Nat.ne_of_lt (t.isLt.trans h))]
        simp
      rw [this]
      simp
    · exact cholRec_lt_ne mat _ h hm
  · have : ∑ t : Fin s, (if mat t = mat s then
        cholRec mat (fun a b => if a = b then (1 : ℝ) else 0) s t ^ 2 else 0) = 0 := by
      refine sum_eq_zero fun t _ => ?_
      rw [ihs t t.isLt, if_neg (Nat.ne_of_lt t.isLt)]
      simp
    rw [cholRec_diag, this]
    simp
  · rw [if_neg h.ne', cholRec_gt mat _ h]

/-- The example's nonlinearities: x^0 = 1, x^(k+1) = g^k. -/
def phiEx : (k : ℕ) → (Fin k → ℝ) → ℝ
  | 0 => fun _ => 1
  | k + 1 => fun u => u (Fin.last k)

lemma mv_id {k : ℕ} (ξ : Fin k → ℝ) : mv (fun a b : Fin k => if a = b then (1 : ℝ) else 0) ξ = ξ := by
  funext a
  simp [mv]

lemma inp_ex {k c : ℕ} (hc : c ≤ k) (ξ : Fin k → ℝ) :
    inp (fun _ => (1 : ℝ)) phiEx k c ξ = if h : c = 0 then 1 else ξ ⟨c - 1, by omega⟩ := by
  unfold inp
  rw [dif_pos hc, one_mul]
  cases c with
  | zero => simp [phiEx]
  | succ c =>
      simp only [phiEx, Nat.succ_ne_zero, dif_neg, not_false_eq_true]
      rfl

lemma gram_ex {k c d : ℕ} (hc : c ≤ k) (hd : d ≤ k) :
    limGram (fun _ => (1 : ℝ)) phiEx (fun a b : Fin k => if a = b then (1 : ℝ) else 0) c d
      = if c = d then 1 else 0 := by
  unfold limGram
  simp_rw [mv_id, inp_ex hc, inp_ex hd]
  rcases Nat.eq_zero_or_pos c with rfl | hc0 <;> rcases Nat.eq_zero_or_pos d with rfl | hd0
  · simp
  · simp only [dif_pos, dif_neg (Nat.pos_iff_ne_zero.1 hd0), one_mul]
    rw [integral_coord, if_neg (by omega)]
  · simp only [dif_pos, dif_neg (Nat.pos_iff_ne_zero.1 hc0), mul_one]
    rw [integral_coord, if_neg (by omega)]
  · simp only [dif_neg (Nat.pos_iff_ne_zero.1 hc0), dif_neg (Nat.pos_iff_ne_zero.1 hd0)]
    rw [integral_coord_mul]
    by_cases h : c = d
    · subst h
      simp
    · rw [if_neg h, if_neg]
      intro he
      exact h (by have := congrArg Fin.val he; simp at this; omega)

/-- The example's limit coefficient matrix is the identity at every stage. -/
lemma limStage_ex :
    ∀ k, limStage (fun _ => (0 : Fin 1)) (fun _ => (1 : ℝ)) phiEx k = fun a b => if a = b then 1 else 0
  | 0 => funext fun a => a.elim0
  | k + 1 => by
      have ih := limStage_ex k
      funext a t
      refine Fin.lastCases ?_ (fun a' => ?_) a
      · simp only [limStage, Fin.lastCases_last]
        rw [ih, cholRec_congr _ k (Γ' := fun a b => if a = b then (1 : ℝ) else 0)
          (fun c d hc hd => gram_ex hc hd), cholRec_delta]
        by_cases h : (t : ℕ) = k
        · rw [if_pos h, if_pos (Fin.ext (by simp [h]))]
        · rw [if_neg h, if_neg (fun he => h (by rw [← he]; simp))]
      · simp only [limStage, Fin.lastCases_castSucc]
        by_cases ht : (t : ℕ) < k
        · rw [dif_pos ht, ih]
          beta_reduce
          by_cases h : a' = ⟨t, ht⟩
          · rw [if_pos h, if_pos (Fin.ext (by simp [h]))]
          · rw [if_neg h, if_neg (fun he => h (Fin.ext (by have := congrArg Fin.val he; simpa using this)))]
        · rw [dif_neg ht, if_neg (fun he => ht (by rw [← he]; simp))]

/-- **Non-vacuity of `NonDegenerate`.** The linear recurrence g^(k+1) = W g^k / √n through one matrix (reused at
    every instruction) is nondegenerate at every horizon K: every limit pivot is 1. -/
theorem nonDegenerate_example (K : ℕ) :
    NonDegenerate (fun _ => (0 : Fin 1)) (fun _ => (1 : ℝ)) phiEx K := by
  intro j s hs _ _
  rw [limStage_ex j, cholRec_congr _ s (Γ' := fun a b => if a = b then (1 : ℝ) else 0)
    (fun c d hc hd => gram_ex (hc.trans hs.le) (hd.trans hs.le)), cholRec_delta, if_pos rfl]
  exact one_ne_zero

end TensorEngine.Programs
