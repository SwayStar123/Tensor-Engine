/- Deterministic product estimates for the training-program equicontinuity proof. -/
import TensorEngine.Proofs.Programs.Stability.Inputs

open Finset

noncomputable section

namespace TensorEngine.LearningRateTransfer

open Programs

lemma ms_const_eq_square {n : ℕ} (hn : 0 < n) (c : ℝ) :
    Stab.ms (fun _ : Fin n => c) = c ^ 2 := by
  simp only [Stab.ms, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  exact mul_div_cancel_left₀ _ (Nat.cast_ne_zero.mpr hn.ne')

/-- A bounded factor preserves mean-square closeness after truncating the other factor. -/
lemma ms_bounded_product_le {n : ℕ} (a a' b b' : Fin n → ℝ) {B : ℝ} (R : ℝ)
    (hb : ∀ i, |b i| ≤ B) (hb' : ∀ i, |b' i| ≤ B) :
    Stab.ms (fun i => a i * b i - a' i * b' i) ≤
      2 * B ^ 2 * Stab.ms (fun i => a i - a' i) +
        2 * R ^ 2 * Stab.ms (fun i => b i - b' i) +
          8 * B ^ 2 * ((∑ i, if R < |a i| then a i ^ 2 else 0) / n) := by
  have hi : ∀ i, (a i * b i - a' i * b' i) ^ 2 ≤
      2 * B ^ 2 * (a i - a' i) ^ 2 + 2 * R ^ 2 * (b i - b' i) ^ 2 +
        8 * B ^ 2 * (if R < |a i| then a i ^ 2 else 0) := by
    intro i
    have h := Stab.sq_mul_sub_le (R := R) (a := a i) (a' := a' i)
      (L := 1) (d := |b i - b' i|) (hb i) (hb' i) (by simp)
    simpa only [one_pow, mul_one, sq_abs, mul_assoc, mul_comm, mul_left_comm] using h
  calc Stab.ms (fun i => a i * b i - a' i * b' i)
      ≤ (∑ i, (2 * B ^ 2 * (a i - a' i) ^ 2 + 2 * R ^ 2 * (b i - b' i) ^ 2 +
        8 * B ^ 2 * (if R < |a i| then a i ^ 2 else 0))) / n :=
          div_le_div_of_nonneg_right (sum_le_sum fun i _ => hi i) (Nat.cast_nonneg n)
    _ = _ := by
      simp only [Stab.ms, sum_add_distrib, ← mul_sum]
      ring

/-- Simultaneous variation of a scalar coefficient and its vector. -/
lemma ms_scalar_product_sub_le {n : ℕ} (c d : ℝ) (u v : Fin n → ℝ) :
    Stab.ms (fun i => c * u i - d * v i) ≤
      2 * c ^ 2 * Stab.ms (fun i => u i - v i) +
        2 * (c - d) ^ 2 * Stab.ms v := by
  have hi : ∀ i, (c * u i - d * v i) ^ 2 ≤
      2 * c ^ 2 * (u i - v i) ^ 2 + 2 * (c - d) ^ 2 * v i ^ 2 := by
    intro i
    nlinarith [sq_nonneg (c * (u i - v i) - (c - d) * v i)]
  calc Stab.ms (fun i => c * u i - d * v i)
      ≤ (∑ i, (2 * c ^ 2 * (u i - v i) ^ 2 + 2 * (c - d) ^ 2 * v i ^ 2)) / n :=
          div_le_div_of_nonneg_right (sum_le_sum fun i _ => hi i) (Nat.cast_nonneg n)
    _ = _ := by
      simp only [Stab.ms, sum_add_distrib, ← mul_sum]
      ring

/-- Mean inner products vary continuously when both factors vary in mean square. -/
lemma avg_inner_sub_sq_le {n : ℕ} (u u' v v' : Fin n → ℝ) :
    ((∑ i, u i * v i) / n - (∑ i, u' i * v' i) / n) ^ 2 ≤
      2 * Stab.ms u * Stab.ms (fun i => v i - v' i) +
        2 * Stab.ms (fun i => u i - u' i) * Stab.ms v' := by
  let p := (∑ i, u i * (v i - v' i)) / n
  let q := (∑ i, (u i - u' i) * v' i) / n
  have hp : p ^ 2 ≤ Stab.ms u * Stab.ms (fun i => v i - v' i) :=
    Stab.avg_mul_sq_le _ _
  have hq : q ^ 2 ≤ Stab.ms (fun i => u i - u' i) * Stab.ms v' :=
    Stab.avg_mul_sq_le _ _
  have he : (∑ i, u i * v i) / n - (∑ i, u' i * v' i) / n = p + q := by
    dsimp [p, q]
    rw [← sub_div, ← add_div]
    congr 1
    rw [← sum_sub_distrib, ← sum_add_distrib]
    apply sum_congr rfl
    intro i _
    ring
  rw [he]
  nlinarith [sq_nonneg (p - q)]

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.ms_const_eq_square
#print axioms TensorEngine.LearningRateTransfer.ms_bounded_product_le
#print axioms TensorEngine.LearningRateTransfer.ms_scalar_product_sub_le
#print axioms TensorEngine.LearningRateTransfer.avg_inner_sub_sq_le
