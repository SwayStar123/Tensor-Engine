import TensorEngine.Proofs.Sphere.Power
import TensorEngine.Proofs.Sphere.Tilt

/-! Matched rank-one selections: the same inequalities apply forward and transposed. -/
noncomputable section
namespace TensorEngine.Sphere
open scoped RealInnerProductSpace
variable {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {d ε s : ℝ} {x w : E}

lemma beta_eq (he : 0 < ε) (hs : 0 ≤ s) (d : ℝ) :
    1 - weight d ε s = ε / (s ^ d + ε) := by
  have hp : 0 < s ^ d + ε := by positivity
  unfold weight
  field_simp
  ring

lemma weight_le (he : 0 < ε) (hs : 0 ≤ s) (d : ℝ) {b : ℝ} (hb : s ^ d ≤ b * ε) :
    weight d ε s ≤ b / (1 + b) := by
  have hp := Real.rpow_nonneg hs d
  have := nonneg_of_mul_nonneg_left (hp.trans hb) he
  unfold weight
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  linarith

lemma shift_bound {a b τ σ : ℝ} (ha : 0 ≤ a) (g : E) :
    ‖a • tilt τ x w g - b • tilt σ x w g‖ ≤
      |a - b| * ‖tilt σ x w g‖ + a * |σ - τ| * (‖x‖ * ‖w‖ * ‖g‖) := by
  have eq : a • tilt τ x w g - b • tilt σ x w g =
      (a - b) • tilt σ x w g + (a * (σ - τ) * ⟪w, g⟫) • x := by
    unfold tilt
    module
  rw [eq]
  apply norm_add_le_of_le
  · rw [norm_smul, Real.norm_eq_abs]
  rw [norm_smul, Real.norm_eq_abs, abs_mul, abs_mul, abs_of_nonneg ha]
  exact (mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_left (abs_real_inner_le_norm w g) (by positivity))
      (norm_nonneg x)).trans_eq (by ring)

lemma diff_errors (hd : 0 < d) (he : 0 < ε) (hs : 0 < s) (dot : ⟪w, x⟫ = 1) (g : E) :
    let t := weight d ε s
    let r := rate d ε s
    let k := ‖x‖ * ‖w‖
    ‖r • tilt t x w g - s⁻¹ • tilt 1 x w g‖ ≤ s⁻¹ * k * (1 + d⁻¹) * (ε / s ^ d) * ‖g‖ ∧
    ‖r • tilt t x w g - ε ^ (-d⁻¹) • g‖ ≤ ε ^ (-d⁻¹) * (d⁻¹ + k) * (s ^ d / ε) * ‖g‖ := by
  have hp := rate_pos he hs.le d
  have ht := (weights hd he hs.le).2.2
  have hs' : 0 < s ^ d := by positivity
  constructor
  · obtain ⟨_, ub, e, _⟩ := decay_error hd (show 0 ≤ ε / s ^ d by positivity)
    rw [← high hd he hs, damp] at ub e
    have le : rate d ε s ≤ s⁻¹ := by
      rw [← one_div, le_div_iff₀ hs, mul_comm]
      exact ub
    have err : |rate d ε s - s⁻¹| ≤ s⁻¹ * (ε / s ^ d / d) := by
      rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr le)]
      have h := e.trans (min_le_right _ _)
      field_simp at h ⊢
      exact h
    have beta : |1 - weight d ε s| ≤ ε / s ^ d := by
      rw [abs_of_nonneg (sub_nonneg.mpr ht.2.le), beta_eq he hs.le]
      exact div_le_div_of_nonneg_left he.le hs' (by linarith)
    apply (shift_bound hp.le g).trans
    apply (add_le_add (mul_le_mul err (tilt_bound dot zero_le_one le_rfl g) (norm_nonneg _) (by positivity))
      (mul_le_mul_of_nonneg_right (mul_le_mul le beta (abs_nonneg _) (by positivity))
        (by positivity : 0 ≤ ‖x‖ * ‖w‖ * ‖g‖))).trans_eq
    ring
  · obtain ⟨_, ub, e, _⟩ := decay_error hd (show 0 ≤ s ^ d / ε by positivity)
    have le : rate d ε s ≤ ε ^ (-d⁻¹) := by
      rw [low he hs.le]
      exact mul_le_of_le_one_left (by positivity) ub
    have err : |rate d ε s - ε ^ (-d⁻¹)| ≤ ε ^ (-d⁻¹) * (s ^ d / ε / d) := by
      rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr le), low he hs.le]
      linarith only [mul_le_mul_of_nonneg_left (e.trans (min_le_right _ _)) (by positivity : 0 ≤ ε ^ (-d⁻¹))]
    have t : |0 - weight d ε s| ≤ s ^ d / ε := by
      rw [zero_sub, abs_neg, abs_of_nonneg ht.1, weight]
      exact div_le_div_of_nonneg_left hs'.le he (by linarith)
    have bd := shift_bound (x := x) (w := w) (τ := weight d ε s) (σ := 0)
      (b := ε ^ (-d⁻¹)) hp.le g
    rw [show tilt 0 x w g = g by simp [tilt]] at bd
    apply bd.trans
    apply (add_le_add (mul_le_mul_of_nonneg_right err (norm_nonneg g))
      (mul_le_mul_of_nonneg_right (mul_le_mul le t (abs_nonneg _) (by positivity))
        (by positivity : 0 ≤ ‖x‖ * ‖w‖ * ‖g‖))).trans_eq
    ring

lemma crossover_gain (hd : 0 < d) (he : 0 < ε) (hs : 0 ≤ s) (dot : ⟪w, x⟫ = 1) (g : E)
    {K b : ℝ} (hk : ‖x‖ * ‖w‖ ≤ K) (hb : s ^ d ≤ b * ε) :
    ε ^ (-d⁻¹) / (K * (1 + b) ^ (1 + d⁻¹)) * ‖g‖ ≤
      ‖rate d ε s • tilt (weight d ε s) x w g‖ ∧
    ‖rate d ε s • tilt (weight d ε s) x w g‖ ≤ ε ^ (-d⁻¹) * K * ‖g‖ := by
  have hp := rate_pos he hs d
  have ht := (weights hd he hs).2.2
  have hb' := nonneg_of_mul_nonneg_left ((Real.rpow_nonneg hs d).trans hb) he
  have hk' := zero_lt_one.trans_le ((kappa dot).trans hk)
  let t := weight d ε s
  let k := ‖x‖ * ‖w‖
  let u := extreme t k
  obtain ⟨hu, ub, eq⟩ := extreme_spec ht.1 ht.2.le (kappa dot)
  have hlo : (1 + b)⁻¹ / K ≤ u - t * k := by
    have hu' : u ≤ K := ub.trans (by nlinarith [kappa dot, ht.2])
    have hn := nonneg_of_mul_nonneg_right (eq.ge.trans' (sub_nonneg.mpr ht.2.le)) (by linarith)
    rw [div_le_iff₀ hk', mul_comm _ K]
    apply le_trans _ (mul_le_mul_of_nonneg_right hu' hn)
    change _ ≤ extreme _ _ * _
    rw [eq]
    have h := weight_le he hs d hb
    rw [show (1 + b)⁻¹ = 1 - b / (1 + b) by
      field_simp
      ring]
    linarith
  rw [norm_smul, Real.norm_of_nonneg hp.le, low he hs]
  constructor
  · have hl := (mul_le_mul_of_nonneg_right hlo (norm_nonneg g)).trans
      ((le_max_right _ _).trans (tilt_bounds dot ht.1 ht.2.le g).1)
    have hr := decay_mono hd (by positivity) ((div_le_iff₀ he).mpr hb)
    apply le_trans _ (mul_le_mul (mul_le_mul_of_nonneg_right hr (by positivity : 0 ≤ ε ^ (-d⁻¹))) hl
      (by positivity) (by
        unfold decay
        positivity))
    rw [decay, Real.rpow_add (by positivity), Real.rpow_one, Real.rpow_neg (by positivity : 0 ≤ 1 + b)]
    apply le_of_eq
    simp only [div_eq_mul_inv, mul_inv_rev]
    ring
  · have h := (decay_error hd (show 0 ≤ s ^ d / ε by positivity)).2.1
    rw [mul_assoc (ε ^ _) K]
    exact mul_le_mul (mul_le_of_le_one_left (by positivity) h)
      ((tilt_bound dot ht.1 ht.2.le g).trans (mul_le_mul_of_nonneg_right hk (norm_nonneg _)))
      (norm_nonneg _) (by positivity)

end TensorEngine.Sphere
