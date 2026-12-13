/- Resampled answers read at the current stage. -/
import TensorEngine.Proofs.Programs.General.X.LawG

noncomputable section

namespace TensorEngine.Programs.GenX

variable {M n : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : InMap)

lemma ansS_succ {k : ℕ} (E : Fin n → Fin (k + 1) → ℝ) :
    ansS mat tr X (k + 1) E = fun i => Fin.snoc (α := fun _ => ℝ)
      (ansS mat tr X k (initCol E) i) (ansStepS mat tr X (resGen mat tr X k (initCol E)) (lastCol E) i) := rfl

section

variable {X}

lemma resGen_succ {k : ℕ} (E : Fin n → Fin (k + 1) → ℝ) :
    resGen mat tr X (k + 1) E = fun i => Fin.snoc (α := fun _ => ℝ) (resGen mat tr X k (initCol E) i)
      (newCoord mat tr X (resGen mat tr X k (initCol E))
        (colOf (ansS mat tr X (k + 1) E)) i) := by
  unfold resGen
  conv_lhs => rw [ansS_succ]
  rw [Fprog_snoc]
  rfl

lemma xin_resGen_succ {k a : ℕ} (ha : a ≤ k) (E : Fin n → Fin (k + 1) → ℝ) :
    xin X (resGen mat tr X (k + 1) E) a = xin X (resGen mat tr X k (initCol E)) a := by
  rw [resGen_succ]
  exact xin_snoc X _ _ ha

end

/-- All answers through k can be computed with the directions at stage k. -/
lemma answer_at {k s : ℕ} (hs : s ≤ k) (E : Fin n → Fin (k + 1) → ℝ) :
    colOf (ansS mat tr X (k + 1) E) s =
      if gsNrm (cls mat tr) (xin X (resGen mat tr X k (initCol E))) s = 0 then 0
      else projOut mat tr X (resGen mat tr X k (initCol E)) (oppClass mat tr s) s (colOf E s) := by
  induction k, hs using Nat.le_induction with
  | base =>
    rw [ansS_succ, colOf_snoc_last, ansStepS]
    have he : colOf E s = lastCol E := by
      funext i
      simp only [colOf, dite_eq_left (Nat.lt_succ_self s)]
      rfl
    rw [he]
  | succ k hs ih =>
    rw [ansS_succ, colOf_snoc_lt _ _ (Nat.lt_succ_of_le hs), ih (initCol E)]
    have he : colOf (initCol E) s = colOf E s := by
      funext i
      simp only [colOf, dite_eq_left (Nat.lt_succ_of_le hs), dite_eq_left (Nat.lt_succ_of_le (Nat.le_succ_of_le hs))]
      rfl
    rw [he, resGen_succ mat tr (initCol E), projOut_snoc mat tr X _ _ _ (by omega)]
    exact if_congr (by rw [(gs_congr (cls mat tr) _ s fun a ha => xin_snoc X _ _ (ha.trans hs)).2.2.1]) rfl rfl

end TensorEngine.Programs.GenX
