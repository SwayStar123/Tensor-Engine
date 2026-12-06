/- Signed copies of a sample for tanh with the logistic loss: tanh is odd and tanh' even, so an input s x with a sign
   s ∈ {1, −1, 0} has tanh(s z) = s tanh(z) and, for s ≠ 0, tanh'(s z) = tanh'(z); the logistic loss derivative with
   label y at s f, times s, is the derivative with label s y at f (`ylogistic_smul`). Used by the signed deduplication of
   batches (`Programs.Agg`). `signed_fibers_witness`: four samples in two classes, one of them antipodal and one zero,
   with consistent signed labels and unequal multiplicities. -/
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import TensorEngine.Proofs.Programs.General.X.YLogistic

noncomputable section

namespace TensorEngine.Programs.GenX

lemma ylogistic_smul (s y f : ℝ) : s * ylogistic y (s * f) = ylogistic (s * y) f := by
  unfold ylogistic
  rw [show y * (s * f) = s * y * f by ring]
  ring

lemma multiplicity_weight_ne_zero {B B' m : ℕ} (hB : 0 < B) (hB' : 0 < B') (hm : 0 < m) :
    (B' : ℝ) * m / B ≠ 0 := by positivity

lemma lip_weighted_ylogistic (w y : ℝ) : Lip (fun f => w * ylogistic y f) := by
  obtain ⟨L, hL0, hL⟩ := lip_ylogistic y
  refine ⟨|w| * L, by positivity, fun f f' => ?_⟩
  rw [← mul_sub, abs_mul, mul_assoc]
  exact mul_le_mul_of_nonneg_left (hL f f') (abs_nonneg _)

lemma tanh_sign {s : ℝ} (h : s = 1 ∨ s = -1 ∨ s = 0) (z : ℝ) : Real.tanh (s * z) = s * Real.tanh z := by
  rcases h with rfl | rfl | rfl <;> simp [Real.tanh_neg]

lemma dtanh_sign {s : ℝ} (h : s = 1 ∨ s = -1 ∨ s = 0) (h0 : s ≠ 0) (z : ℝ) :
    1 - Real.tanh (s * z) ^ 2 = 1 - Real.tanh z ^ 2 := by
  rcases h with rfl | rfl | rfl
  · simp
  · simp [Real.tanh_neg]
  · exact absurd rfl h0

/-- Four samples, two classes (σ = 0, 0, 0, 1): sample 1 is the antipodal copy of class 0 (s = −1, label −1), sample 2
    a zero input (s = 0); the signed labels s_b y_b are 1 on every class; the classes have 2 and 1 samples with s_b ≠ 0. -/
theorem signed_fibers_witness :
    let σ : ℕ → ℕ := fun b => if b < 3 then 0 else 1
    let s : ℕ → ℝ := fun b => if b = 1 then -1 else if b = 2 then 0 else 1
    let ys : ℕ → ℝ := fun b => if b = 1 then -1 else 1
    let mult : ℕ → ℕ := fun u => if u = 0 then 2 else 1
    (∀ b < 4, σ b < 2) ∧ (∀ b < 4, s b = 1 ∨ s b = -1 ∨ s b = 0) ∧ (∀ b < 4, s b ≠ 0 → s b * ys b = 1) ∧
      (∀ u < 2, ((Finset.range 4).filter fun b => σ b = u ∧ s b ≠ 0).card = mult u) ∧ (∀ u < 2, 0 < mult u) ∧
      mult 0 ≠ mult 1 ∧ s 1 = -1 ∧ s 2 = 0 := by
  intro σ s ys mult
  refine ⟨by decide, fun b hb => ?_, fun b hb h0 => ?_, fun u hu => ?_, by decide, by decide, by simp [s], by simp [s]⟩
  · interval_cases b <;> simp [s]
  · interval_cases b <;> simp_all [s, ys]
  · interval_cases u <;> simp [Finset.range_add_one, Finset.filter_insert, Finset.filter_singleton, σ, s, mult]

end TensorEngine.Programs.GenX
