/- Mean-square helpers and the executed one-step update of the GenX MLP's input and readout layers. -/
import TensorEngine.Proofs.Programs.General.X.MlpNet
import TensorEngine.Proofs.Programs.Stability.Basic

open Finset

noncomputable section

namespace TensorEngine.LearningRateTransferOneStep

open Programs.GenX Programs.Stab

lemma ms_mono {n : ℕ} {u v : Fin n → ℝ} (h : ∀ i, u i ^ 2 ≤ v i ^ 2) : ms u ≤ ms v := by
  exact div_le_div_of_nonneg_right (sum_le_sum fun i _ => h i) (Nat.cast_nonneg n)

lemma ms_mul_const {n : ℕ} (c : ℝ) (u : Fin n → ℝ) :
    ms (fun i => c * u i) = c ^ 2 * ms u := by
  simp only [ms, mul_pow, ← mul_sum, mul_div_assoc]

lemma ms_le_const {n : ℕ} (hn : 0 < n) {u : Fin n → ℝ} {c : ℝ}
    (h : ∀ i, |u i| ≤ c) : ms u ≤ c ^ 2 := by
  have hnR : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  apply (div_le_iff₀ hnR).mpr
  calc
    (∑ i, u i ^ 2) ≤ (∑ _ : Fin n, c ^ 2) := by
      apply sum_le_sum
      intro i _
      have hi := h i
      nlinarith [sq_abs (u i), abs_nonneg (u i)]
    _ = c ^ 2 * n := by
      simp
      ring

lemma ms_mul_bounded {n : ℕ} (u v : Fin n → ℝ) {c : ℝ}
    (hc : 0 ≤ c) (h : ∀ i, |v i| ≤ c) :
    ms (fun i => u i * v i) ≤ c ^ 2 * ms u := by
  rw [← ms_mul_const]
  apply ms_mono
  intro i
  have hv : (v i) ^ 2 ≤ c ^ 2 := by nlinarith [h i, abs_nonneg (v i), sq_abs (v i)]
  simpa [mul_pow, mul_comm] using mul_le_mul_of_nonneg_left hv (sq_nonneg (u i))

lemma ms_lip {n : ℕ} {act : ℝ → ℝ} {κ : ℝ} (hκ : 0 ≤ κ)
    (ha : ∀ x y, |act x - act y| ≤ κ * |x - y|) (u v : Fin n → ℝ) :
    ms (fun i => act (u i) - act (v i)) ≤ κ ^ 2 * ms (u - v) := by
  rw [← ms_mul_const]
  apply ms_mono
  intro i
  have h := ha (u i) (v i)
  have h' := (sq_le_sq₀ (abs_nonneg _) (mul_nonneg hκ (abs_nonneg _))).mpr h
  simpa [mul_pow, sq_abs] using h'

section Step

variable (act dact dl : ℝ → ℝ) {n : ℕ} (hn : 0 < n)
  (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ)

include hn

lemma step_h1 (η : ℝ) (i : Fin n) :
    netH1 (netStepU act dact dl η W U v ![1, 0]) ![1, 0] i =
      netH1 U ![1, 0] i - η * netDx1 act dact dl W U v ![1, 0] i * dact (netH1 U ![1, 0] i) := by
  have hnR : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  simp only [netH1_apply, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.cons_val_fin_one, mul_one, mul_zero, add_zero, netStepU, netGradU]
  field_simp

lemma step_v (η : ℝ) (i : Fin n) :
    netStepV act dl η W U v ![1, 0] i =
      v i - η * dl (netOut act W U v ![1, 0]) * act (netH2 act W U ![1, 0] i) := by
  have hnR : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  unfold netStepV netGradV
  field_simp

end Step

theorem initial_output_bound {act : ℝ → ℝ} {κ V : ℝ}
    (hκ : 0 ≤ κ) (hV : 0 ≤ V) (hab : ∀ x, |act x| ≤ κ)
    {n : ℕ} (hn : 0 < n) (W : Fin n → Fin n → ℝ)
    (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (hv : ms v ≤ V) :
    |netOut act W U v ![1, 0]| ≤ κ * Real.sqrt V := by
  apply (sq_le_sq₀ (abs_nonneg _) (mul_nonneg hκ (Real.sqrt_nonneg _))).mp
  rw [sq_abs, mul_pow, Real.sq_sqrt hV, netOut_apply, mul_one_div]
  calc _ ≤ ms v * ms (fun i => act (netH2 act W U ![1, 0] i)) := avg_mul_sq_le _ _
    _ ≤ V * κ ^ 2 := mul_le_mul hv (ms_le_const hn (fun i => hab _)) (ms_nonneg _) hV
    _ = _ := by ring

/-- A Lipschitz loss derivative is bounded at initialization by the readout RMS alone. -/
theorem initial_derivative_bound {act dl : ℝ → ℝ} {κ V : ℝ}
    (hκ : 0 ≤ κ) (hV : 0 ≤ V) (hab : ∀ x, |act x| ≤ κ)
    (hl : ∀ x y, |dl x - dl y| ≤ κ * |x - y|) (hl0 : |dl 0| ≤ κ)
    {n : ℕ} (hn : 0 < n) (W : Fin n → Fin n → ℝ)
    (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (hv : ms v ≤ V) :
    |dl (netOut act W U v ![1, 0])| ≤ κ * (1 + κ * Real.sqrt V) := by
  have ho := initial_output_bound hκ hV hab hn W U v hv
  have hb := hl (netOut act W U v ![1, 0]) 0
  rw [sub_zero] at hb
  have habs := abs_add_le (dl (netOut act W U v ![1, 0]) - dl 0) (dl 0)
  have hm := mul_le_mul_of_nonneg_left ho hκ
  rw [sub_add_cancel] at habs
  nlinarith

end TensorEngine.LearningRateTransferOneStep

#print axioms TensorEngine.LearningRateTransferOneStep.initial_derivative_bound
