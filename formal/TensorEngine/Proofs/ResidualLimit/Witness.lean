/- Non-vacuity witnesses: the hypotheses of the depth and one-step theorems are met on a growing ray (depth L → ∞ with the
   engine's multiplier c = c0 L^-α and hidden learning rate η0 L^(2α-1)) by relu with the logistic loss; tanh meets the
   regularity hypotheses of the program limit. -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.Programs.General.X.MlpTanh
import TensorEngine.Proofs.ResidualLimit.OneStep
import TensorEngine.Proofs.ResidualLimit.Relu

open Finset

noncomputable section

namespace TensorEngine.Programs.ResNet

/-- relu satisfies the two-sided Gaussian bound C' q ≤ F(q) ≤ C q of the depth theorem, C' = C = 1/2. -/
lemma fsq_relu_bounds : ∀ q : ℝ, 0 ≤ q → 1 / 2 * q ≤ Fsq Ops.relu q ∧ Fsq Ops.relu q ≤ 1 / 2 * q := fun q hq => by
  rw [Fsq_relu hq]
  constructor <;> linarith

/-- relu with the logistic loss meets the pointwise bounds of the one-step theorem (A = B_d = B_ℓ = 1). -/
lemma bounds_relu_logistic :
    Bounds Ops.relu (fun x => if 0 < x then (1 : ℝ) else 0) GenX.dlogistic 1 1 1 where
  hA := zero_le_one
  hBd := zero_le_one
  hBl := zero_le_one
  act0 := by simp [Ops.relu_real]
  lipA := fun x y => by
    simp only [Ops.relu_real, one_mul]
    exact (abs_max_sub_max_le_abs x y 0).trans (by simp)
  bdd := fun x => by split_ifs <;> simp
  bddl := fun f => by
    unfold GenX.dlogistic
    rw [abs_neg, abs_of_nonneg (by positivity)]
    exact inv_le_one_of_one_le₀ (by linarith [Real.exp_pos f])

/-- The engine's SGD rule along the depth ray: c² η_W L = c0² η0 for every exponent α (c = c0 L^-α, η_W = η0 L^(2α-1)). -/
lemma engine_ray_theta (c0 η0 α : ℝ) (hc0 : 0 ≤ c0) (hη0 : 0 ≤ η0) {L : ℕ} (hL : 1 ≤ L) :
    |c0 * (L : ℝ) ^ (-α)| * (|η0 * (L : ℝ) ^ (2 * α - 1)| * |c0 * (L : ℝ) ^ (-α)|) * L = c0 ^ 2 * η0 := by
  have hLp : (0 : ℝ) < L := by exact_mod_cast hL
  rw [abs_of_nonneg (mul_nonneg hc0 (Real.rpow_nonneg hLp.le _)),
    abs_of_nonneg (mul_nonneg hη0 (Real.rpow_nonneg hLp.le _))]
  have : (L : ℝ) ^ (-α) * ((L : ℝ) ^ (2 * α - 1) * (L : ℝ) ^ (-α)) * (L : ℝ) ^ (1 : ℝ) = 1 := by
    rw [← Real.rpow_add hLp, ← Real.rpow_add hLp, ← Real.rpow_add hLp]
    have : -α + (2 * α - 1 + -α) + 1 = 0 := by ring
    rw [this, Real.rpow_zero]
  rw [Real.rpow_one] at this
  calc c0 * (L : ℝ) ^ (-α) * (η0 * (L : ℝ) ^ (2 * α - 1) * (c0 * (L : ℝ) ^ (-α))) * L
      = c0 * (c0 * η0) * ((L : ℝ) ^ (-α) * ((L : ℝ) ^ (2 * α - 1) * (L : ℝ) ^ (-α)) * L) := by ring
    _ = c0 ^ 2 * η0 := by rw [this]; ring

/-- At α = 1 the stream multiplier satisfies |c| L = c0 for every depth. -/
lemma engine_ray_stream (c0 : ℝ) (hc0 : 0 ≤ c0) {L : ℕ} (hL : 1 ≤ L) :
    |c0 * (L : ℝ) ^ (-(1 : ℝ))| * L = c0 := by
  have hLp : (0 : ℝ) < L := by exact_mod_cast hL
  rw [abs_of_nonneg (mul_nonneg hc0 (Real.rpow_nonneg hLp.le _)), Real.rpow_neg_one]
  field_simp

/-- tanh and the logistic loss meet the regularity hypotheses of the program limit. -/
lemma tanh_logistic_regular :
    GenX.Lip Real.tanh ∧ GenX.Lip (fun y => 1 - Real.tanh y ^ 2) ∧ (∃ B : ℝ, ∀ x, |1 - Real.tanh x ^ 2| ≤ B) ∧
      GenX.Lip GenX.dlogistic :=
  ⟨GenX.lip_tanh, GenX.lip_dtanh, ⟨1, fun x => by
    rw [abs_of_nonneg (by linarith [GenX.tanh_sq_le_one x])]
    nlinarith [sq_nonneg (Real.tanh x)]⟩, GenX.lip_dlogistic⟩

/-- **α = 1 corollary.** For c = c0/L, η_W = η0 L, η_u = η0 (the engine's SGD rule at α = 1) and every depth L ≥ 1, on the
    operator-norm event the one-step change of the stream is bounded by a constant K(c0, η0, ‖u‖, ‖v‖) independent of L. -/
theorem oneStep_alpha1 {act dact dl : ℝ → ℝ} {A Bd Bl : ℝ} (hb : Bounds act dact dl A Bd Bl) (c0 η0 ηv : ℝ)
    (hc0 : 0 ≤ c0) (hη0 : 0 ≤ η0) {L : ℕ} (hL : 1 ≤ L) {n : ℕ} (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ)
    (hW : ∀ l, l < L → Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8) :
    nrm (fun i => netX act (c0 * (L : ℝ) ^ (-(1 : ℝ)))
        (netStep act dact dl (c0 * (L : ℝ) ^ (-(1 : ℝ))) L η0 (η0 * L) ηv (u, W, v)).2.1
        (netStep act dact dl (c0 * (L : ℝ) ^ (-(1 : ℝ))) L η0 (η0 * L) ηv (u, W, v)).1 L i
          - netX act (c0 * (L : ℝ) ^ (-(1 : ℝ))) W u L i)
      ≤ Real.exp (8 * c0 * A + c0 ^ 2 * η0 * (Real.exp (8 * c0 * Bd) * (Bl * nrm v)) * (A * A)
            * (Real.exp (8 * c0 * A) * nrm u))
        * (η0 * (Real.exp (8 * c0 * Bd) * (Bl * nrm v))
          + c0 ^ 2 * η0 * (Real.exp (8 * c0 * Bd) * (Bl * nrm v)) * (A * A)
            * (Real.exp (8 * c0 * A) * nrm u) * (Real.exp (8 * c0 * A) * nrm u)) := by
  have h2 := engine_ray_theta c0 η0 1 hc0 hη0 hL
  rw [show 2 * (1 : ℝ) - 1 = 1 by norm_num, Real.rpow_one] at h2
  have h := oneStep_uniform (c := c0 * (L : ℝ) ^ (-(1 : ℝ))) (ηu := η0) (ηW := η0 * L) (ηv := ηv) W u v hb hW
    (S := c0) (Θ := c0 ^ 2 * η0) (engine_ray_stream c0 hc0 hL).le h2.le
  rwa [abs_of_nonneg hη0] at h

end TensorEngine.Programs.ResNet
