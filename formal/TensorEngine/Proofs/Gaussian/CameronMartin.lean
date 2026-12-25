/- Cameron–Martin derivative for N(0, Σ), Σ = L Lᵀ ≻ 0, on `Fin d → ℝ`: with Z = L ξ, ξ ~ `stdG (Fin d)`, and Y = Σ⁻¹ Z,
   h ↦ E R(Z + h e_t) is differentiable at every h with derivative E[Y_t R(Z + h e_t)] for Borel R of polynomial
   growth (`AdamSde.hasDerivAt_shift` along d = L⁻¹ e_t), and N(0, L Lᵀ) has every polynomial moment. -/
import TensorEngine.Proofs.AdamSde.Shift
import TensorEngine.Proofs.Blocks.GaussRows
import TensorEngine.Proofs.Programs.GaussianGrowth

open MeasureTheory ProbabilityTheory Matrix

noncomputable section

namespace TensorEngine.CameronMartin

open Programs

variable {d : ℕ}

/-- N(0, L Lᵀ): the image of iid N(0, 1) under L. -/
def gaussLaw (L : Matrix (Fin d) (Fin d) ℝ) : Measure (Fin d → ℝ) := (stdG (Fin d)).map L.mulVec

/-- Y_t = (Σ⁻¹ z)_t for Σ = L Lᵀ. -/
def dual (L : Matrix (Fin d) (Fin d) ℝ) (t : Fin d) (z : Fin d → ℝ) : ℝ := ((L * Lᵀ)⁻¹ *ᵥ z) t

instance (L : Matrix (Fin d) (Fin d) ℝ) : IsProbabilityMeasure (gaussLaw L) := by
  unfold gaussLaw
  infer_instance

/-- The ℓ¹ size of a point of iid coordinates. -/
private abbrev T (x : Fin d → ℝ) : ℝ := ∑ k, |x k|

private lemma T_nonneg (x : Fin d → ℝ) : 0 ≤ T x := Finset.sum_nonneg fun _ _ => abs_nonneg _

lemma measurable_dual (L : Matrix (Fin d) (Fin d) ℝ) (t : Fin d) : Measurable (dual L t) :=
  (measurable_pi_apply t).comp (Blocks.measurable_mulVec _)

lemma integral_gaussLaw (L : Matrix (Fin d) (Fin d) ℝ) {G : (Fin d → ℝ) → ℝ} (hG : Measurable G) :
    ∫ z, G z ∂gaussLaw L = ∫ x, G (L *ᵥ x) ∂stdG (Fin d) :=
  integral_map (Blocks.measurable_mulVec L).aemeasurable hG.aestronglyMeasurable

private lemma one_add_mul_pow_le {c : ℝ} (hc : 0 ≤ c) (q : ℕ) {s : ℝ} (hs : 0 ≤ s) :
    (1 + c * s) ^ q ≤ (1 + c) ^ q * q.factorial * Real.exp 1 * Real.exp s := by
  have h1 : 1 + c * s ≤ (1 + c) * (1 + s) := by nlinarith [mul_nonneg hc hs]
  have h2 : (1 + s) ^ q ≤ q.factorial * Real.exp (1 + s) := by
    have := Real.pow_div_factorial_le_exp (1 + s) (by linarith) q
    rw [div_le_iff₀ (by exact_mod_cast Nat.factorial_pos q)] at this
    linarith
  calc (1 + c * s) ^ q ≤ ((1 + c) * (1 + s)) ^ q := pow_le_pow_left₀ (by positivity) h1 q
    _ = (1 + c) ^ q * (1 + s) ^ q := mul_pow _ _ _
    _ ≤ (1 + c) ^ q * (q.factorial * Real.exp (1 + s)) := by gcongr
    _ = (1 + c) ^ q * q.factorial * Real.exp 1 * Real.exp s := by
        rw [Real.exp_add]
        ring

/-- The ℓ¹ · ℓ∞ bound. -/
lemma abs_dot_le {c : Fin d → ℝ} {Cc : ℝ} (hc : ∑ a, |c a| ≤ Cc) (x : Fin d → ℝ) : |c ⬝ᵥ x| ≤ Cc * ‖x‖ := by
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc ∑ a, |c a * x a| ≤ ∑ a, |c a| * ‖x‖ := Finset.sum_le_sum fun a _ => by
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_left (norm_le_pi_norm x a) (abs_nonneg _)
    _ ≤ Cc * ‖x‖ := by
        rw [← Finset.sum_mul]
        exact mul_le_mul_of_nonneg_right hc (norm_nonneg _)

/-- ‖L x‖ ≤ (Σ|L_ij|) ‖x‖. -/
private lemma norm_mulVec_le (L : Matrix (Fin d) (Fin d) ℝ) (x : Fin d → ℝ) :
    ‖L *ᵥ x‖ ≤ (∑ i, ∑ j, |L i j|) * ‖x‖ := by
  refine (pi_norm_le_iff_of_nonneg (mul_nonneg (Finset.sum_nonneg fun i _ =>
    Finset.sum_nonneg fun j _ => abs_nonneg _) (norm_nonneg _))).2 fun i => ?_
  rw [Real.norm_eq_abs]
  exact (abs_dot_le le_rfl x).trans (mul_le_mul_of_nonneg_right (Finset.single_le_sum
    (f := fun i => ∑ j, |L i j|) (fun i _ => Finset.sum_nonneg fun j _ => abs_nonneg _) (Finset.mem_univ i))
    (norm_nonneg _))

private lemma norm_le_T (x : Fin d → ℝ) : ‖x‖ ≤ T x :=
  (pi_norm_le_iff_of_nonneg (T_nonneg x)).2 fun k => by
    rw [Real.norm_eq_abs]
    exact Finset.single_le_sum (f := fun l => |x l|) (fun l _ => abs_nonneg _) (Finset.mem_univ k)

/-- The shift direction d = L⁻¹ e_t. -/
private abbrev dir (L : Matrix (Fin d) (Fin d) ℝ) (t : Fin d) : Fin d → ℝ := L⁻¹ *ᵥ Pi.single t 1

private lemma mulVec_shift {L : Matrix (Fin d) (Fin d) ℝ} (hL : IsUnit L.det) (t : Fin d) (x : Fin d → ℝ) (h : ℝ) :
    L *ᵥ (fun k => x k + h * dir L t k) = L *ᵥ x + h • Pi.single t 1 := by
  have : (fun k => x k + h * dir L t k) = x + h • dir L t := by
    funext k
    simp
  rw [this, Matrix.mulVec_add, Matrix.mulVec_smul, Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hL,
    Matrix.one_mulVec]

private lemma dual_mulVec {L : Matrix (Fin d) (Fin d) ℝ} (hL : IsUnit L.det) (t : Fin d) (x : Fin d → ℝ) :
    dual L t (L *ᵥ x) = ∑ k, dir L t k * x k := by
  have hLT : IsUnit Lᵀ.det := by rwa [Matrix.det_transpose]
  have h1 : (L * Lᵀ)⁻¹ *ᵥ (L *ᵥ x) = (L⁻¹)ᵀ *ᵥ x := by
    rw [Matrix.mul_inv_rev, Matrix.mulVec_mulVec, Matrix.mul_assoc, Matrix.nonsing_inv_mul _ hL, Matrix.mul_one,
      Matrix.transpose_nonsing_inv]
  show ((L * Lᵀ)⁻¹ *ᵥ (L *ᵥ x)) t = _
  rw [h1]
  simp [Matrix.mulVec, dotProduct]

private lemma abs_le_exp_growth (L : Matrix (Fin d) (Fin d) ℝ) {R : (Fin d → ℝ) → ℝ} {B : ℝ} {p : ℕ}
    (hB : ∀ z, |R z| ≤ B * (1 + ‖z‖) ^ p) (x : Fin d → ℝ) :
    |R (L *ᵥ x)| ≤ B * ((1 + ∑ i, ∑ j, |L i j|) ^ p * p.factorial * Real.exp 1) * Real.exp (T x) := by
  have hB0 : 0 ≤ B := by
    have := hB 0
    simpa using (abs_nonneg _).trans this
  have hM : 0 ≤ ∑ i, ∑ j, |L i j| := Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => abs_nonneg _
  calc |R (L *ᵥ x)| ≤ B * (1 + ‖L *ᵥ x‖) ^ p := hB _
    _ ≤ B * (1 + (∑ i, ∑ j, |L i j|) * T x) ^ p := by
        gcongr
        exact (norm_mulVec_le L x).trans (mul_le_mul_of_nonneg_left (norm_le_T x) hM)
    _ ≤ B * ((1 + ∑ i, ∑ j, |L i j|) ^ p * p.factorial * Real.exp 1 * Real.exp (T x)) := by
        gcongr
        exact one_add_mul_pow_le hM p (T_nonneg x)
    _ = _ := by ring

/-- E R(Z + h e_t) has derivative E[Y_t R(Z + h₀ e_t)] at every h₀, for Borel R with |R z| ≤ B (1 + ‖z‖)^p. -/
theorem hasDerivAt_shift_gaussLaw {L : Matrix (Fin d) (Fin d) ℝ} (hL : IsUnit L.det) {R : (Fin d → ℝ) → ℝ}
    (hR : Measurable R) {B : ℝ} {p : ℕ} (hB : ∀ z, |R z| ≤ B * (1 + ‖z‖) ^ p) (t : Fin d) (h₀ : ℝ) :
    HasDerivAt (fun h => ∫ z, R (z + h • Pi.single t 1) ∂gaussLaw L)
      (∫ z, dual L t z * R (z + h₀ • Pi.single t 1) ∂gaussLaw L) h₀ := by
  have hF : Measurable fun x => R (L *ᵥ x) := hR.comp (Blocks.measurable_mulVec L)
  have hder := AdamSde.hasDerivAt_shift (dir L t) hF
    (A := B * ((1 + ∑ i, ∑ j, |L i j|) ^ p * p.factorial * Real.exp 1)) (abs_le_exp_growth L hB) h₀
  have hm : ∀ h : ℝ, Measurable fun z : Fin d → ℝ => R (z + h • Pi.single t 1) := fun h =>
    hR.comp (measurable_id.add_const _)
  have hint : ∀ h : ℝ, ∫ z, R (z + h • Pi.single t 1) ∂gaussLaw L =
      ∫ x, R (L *ᵥ (fun k => x k + h * dir L t k)) ∂stdG (Fin d) := fun h => by
    rw [integral_gaussLaw L (hm h)]
    simp only [mulVec_shift hL]
  simp only [hint]
  rw [integral_gaussLaw L (G := fun z => dual L t z * R (z + h₀ • Pi.single t 1))
    ((measurable_dual L t).mul (hm h₀))]
  refine hder.congr_deriv (integral_congr_ae (ae_of_all _ fun x => ?_))
  simp only [dual_mulVec hL, mulVec_shift hL]
  ring

/-- N(0, L Lᵀ) has every polynomial moment. -/
lemma integrable_pow_gaussLaw (L : Matrix (Fin d) (Fin d) ℝ) (p : ℕ) :
    Integrable (fun z => (1 + ‖z‖) ^ p) (gaussLaw L) := by
  have hm : Measurable fun z : Fin d → ℝ => (1 + ‖z‖) ^ p := by fun_prop
  refine (integrable_map_measure hm.aestronglyMeasurable (Blocks.measurable_mulVec L).aemeasurable).2 ?_
  refine ((Programs.integrable_one_add_norm_pow_stdPi d p).const_mul
    ((1 + ∑ i, ∑ j, |L i j|) ^ p)).mono' (hm.comp (Blocks.measurable_mulVec L)).aestronglyMeasurable
    (Filter.Eventually.of_forall fun x => ?_)
  have hM : 0 ≤ ∑ i, ∑ j, |L i j| := Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => abs_nonneg _
  have h1 : 1 + ‖L *ᵥ x‖ ≤ (1 + ∑ i, ∑ j, |L i j|) * (1 + ‖x‖) := by
    nlinarith [norm_mulVec_le L x, norm_nonneg x]
  show ‖(1 + ‖L *ᵥ x‖) ^ p‖ ≤ _
  rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
  calc (1 + ‖L *ᵥ x‖) ^ p ≤ ((1 + ∑ i, ∑ j, |L i j|) * (1 + ‖x‖)) ^ p := pow_le_pow_left₀ (by positivity) h1 p
    _ = _ := mul_pow _ _ _

end TensorEngine.CameronMartin
