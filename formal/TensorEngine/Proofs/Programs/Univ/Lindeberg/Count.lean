/- Lindeberg replacement (task 41), moment bound, step 1: the weighted counting bound
   `Σ_{f : Fin t → Fin n} Π_{β ∈ range f} p_β ≤ t!` for weights p ≥ 0 of total mass ≤ 1 (the weighted form of
   `sum_inv_pow_card_image_le`, which is the case p = 1/n). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic

noncomputable section

namespace TensorEngine.Programs.Univ

variable {n : ℕ} {p : Fin n → ℝ}

/-- Prepending a value to a tuple whose range is S costs at most a factor |S| + 1 ≤ t + 1. -/
private lemma sum_cons_prod_image_le (hp : ∀ β, 0 ≤ p β) (hs : ∑ β, p β ≤ 1) (t : ℕ) (g : Fin t → Fin n) :
    ∑ v : Fin n, ∏ β ∈ Finset.univ.image (Fin.cons v g : Fin (t + 1) → Fin n), p β
      ≤ (t + 1) * ∏ β ∈ Finset.univ.image g, p β := by
  classical
  set S := Finset.univ.image g with hS
  have himg : ∀ v : Fin n, Finset.univ.image (Fin.cons v g : Fin (t + 1) → Fin n) = insert v S := fun v => by
    ext b
    simp only [hS, Finset.mem_image, Finset.mem_univ, true_and, Finset.mem_insert, Fin.exists_fin_succ,
      Fin.cons_zero, Fin.cons_succ]
    exact or_congr_left eq_comm
  have hcard : (S.card : ℝ) ≤ t := by exact_mod_cast Finset.card_image_le.trans (by simp)
  have hS0 : 0 ≤ ∏ β ∈ S, p β := Finset.prod_nonneg fun β _ => hp β
  have hterm : ∀ v : Fin n, ∏ β ∈ Finset.univ.image (Fin.cons v g : Fin (t + 1) → Fin n), p β
      ≤ ((if v ∈ S then 1 else 0) + p v) * ∏ β ∈ S, p β := fun v => by
    rw [himg]
    have h : ∏ β ∈ insert v S, p β = (if v ∈ S then 1 else p v) * ∏ β ∈ S, p β := by
      by_cases h : v ∈ S
      · simp [Finset.insert_eq_of_mem h, h]
      · simp [Finset.prod_insert h, h]
    rw [h]
    refine mul_le_mul_of_nonneg_right ?_ hS0
    split_ifs <;> linarith [hp v]
  calc _ ≤ ∑ v : Fin n, ((if v ∈ S then 1 else 0) + p v) * ∏ β ∈ S, p β := Finset.sum_le_sum fun v _ => hterm v
    _ = (S.card + ∑ v, p v) * ∏ β ∈ S, p β := by
      rw [← Finset.sum_mul, Finset.sum_add_distrib, Finset.sum_boole]
      simp
    _ ≤ (t + 1) * ∏ β ∈ S, p β := mul_le_mul_of_nonneg_right (by linarith) hS0

/-- **Weighted counting bound.** -/
theorem sum_prod_image_le (hp : ∀ β, 0 ≤ p β) (hs : ∑ β, p β ≤ 1) (t : ℕ) :
    ∑ f : Fin t → Fin n, ∏ β ∈ Finset.univ.image f, p β ≤ t.factorial := by
  induction t with
  | zero => simp
  | succ t ih =>
    have hequiv : ∑ f : Fin (t + 1) → Fin n, ∏ β ∈ Finset.univ.image f, p β
        = ∑ g : Fin t → Fin n, ∑ v : Fin n, ∏ β ∈ Finset.univ.image (Fin.cons v g : Fin (t + 1) → Fin n), p β := by
      rw [← (Fin.consEquiv fun _ : Fin (t + 1) => Fin n).sum_comp, Fintype.sum_prod_type, Finset.sum_comm]
      rfl
    rw [hequiv, Nat.factorial_succ, Nat.cast_mul]
    calc _ ≤ ∑ g : Fin t → Fin n, ((t : ℝ) + 1) * ∏ β ∈ Finset.univ.image g, p β :=
          Finset.sum_le_sum fun g _ => sum_cons_prod_image_le hp hs t g
      _ = ((t : ℝ) + 1) * ∑ g : Fin t → Fin n, ∏ β ∈ Finset.univ.image g, p β := by rw [Finset.mul_sum]
      _ ≤ ((t + 1 : ℕ) : ℝ) * (t.factorial : ℝ) := by
          push_cast
          exact mul_le_mul_of_nonneg_left ih (by positivity)

end TensorEngine.Programs.Univ
