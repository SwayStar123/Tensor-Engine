/- Cameron–Martin derivative for N(0, Σ), Σ = L Lᵀ ≻ 0, on `ι → ℝ`: with Z = L ξ, ξ ~ `stdG ι`, and Y = Σ⁻¹ Z,
   h ↦ E R(Z + h e_t) is differentiable at every h with derivative E[Y_t R(Z + h e_t)] for Borel R of polynomial
   growth (`AdamSde.hasDerivAt_shift` along d = L⁻¹ e_t), hence Lipschitz in h on |h| ≤ 1. -/
import TensorEngine.Proofs.AdamSde.Shift
import TensorEngine.Proofs.Programs.Gauss

open MeasureTheory ProbabilityTheory Matrix

noncomputable section

namespace TensorEngine.CameronMartin

open Programs

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- N(0, L Lᵀ): the image of iid N(0, 1) under L. -/
def gaussLaw (L : Matrix ι ι ℝ) : Measure (ι → ℝ) := (stdG ι).map L.mulVec

/-- Y_t = (Σ⁻¹ z)_t for Σ = L Lᵀ. -/
def dual (L : Matrix ι ι ℝ) (t : ι) (z : ι → ℝ) : ℝ := ((L * Lᵀ)⁻¹ *ᵥ z) t

/-- E |Y_t| (1 + ‖Z‖)^p for Z ~ N(0, L Lᵀ): the Lipschitz constant of E R(Z + h e_t) per unit growth bound,
up to the factor 2^p. -/
def lipMoment (L : Matrix ι ι ℝ) (t : ι) (p : ℕ) : ℝ :=
  ∫ z, |dual L t z| * (1 + ‖z‖) ^ p ∂gaussLaw L

/-- The ℓ¹ size of a point of iid coordinates. -/
private abbrev T (x : ι → ℝ) : ℝ := ∑ k, |x k|

omit [DecidableEq ι] in
private lemma T_nonneg (x : ι → ℝ) : 0 ≤ T x := Finset.sum_nonneg fun _ _ => abs_nonneg _

omit [DecidableEq ι] in
lemma measurable_mulVec (L : Matrix ι ι ℝ) : Measurable L.mulVec :=
  (continuous_const.matrix_mulVec continuous_id).measurable

lemma measurable_dual (L : Matrix ι ι ℝ) (t : ι) : Measurable (dual L t) :=
  (measurable_pi_apply t).comp (measurable_mulVec _)

omit [DecidableEq ι] in
lemma integral_gaussLaw (L : Matrix ι ι ℝ) {G : (ι → ℝ) → ℝ} (hG : Measurable G) :
    ∫ z, G z ∂gaussLaw L = ∫ x, G (L *ᵥ x) ∂stdG ι :=
  integral_map (measurable_mulVec L).aemeasurable hG.aestronglyMeasurable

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

omit [DecidableEq ι] in
private lemma abs_sum_mul_le (d x : ι → ℝ) : |∑ k, d k * x k| ≤ (∑ k, |d k|) * T x := by
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  rw [Finset.sum_mul]
  exact Finset.sum_le_sum fun k _ => by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left
      (Finset.single_le_sum (f := fun l => |x l|) (fun l _ => abs_nonneg _) (Finset.mem_univ k)) (abs_nonneg _)

omit [DecidableEq ι] in
/-- ‖L x‖ ≤ (Σ|L_ij|) Σ|x_j|. -/
private lemma norm_mulVec_le (L : Matrix ι ι ℝ) (x : ι → ℝ) :
    ‖L *ᵥ x‖ ≤ (∑ i, ∑ j, |L i j|) * T x := by
  refine (pi_norm_le_iff_of_nonneg (mul_nonneg (Finset.sum_nonneg fun i _ =>
    Finset.sum_nonneg fun j _ => abs_nonneg _) (T_nonneg x))).2 fun i => ?_
  rw [Real.norm_eq_abs]
  refine (abs_sum_mul_le (L i) x).trans (mul_le_mul_of_nonneg_right ?_ (T_nonneg x))
  exact Finset.single_le_sum (f := fun i => ∑ j, |L i j|) (fun i _ => Finset.sum_nonneg fun j _ => abs_nonneg _)
    (Finset.mem_univ i)

/-- The shift direction d = L⁻¹ e_t. -/
private abbrev dir (L : Matrix ι ι ℝ) (t : ι) : ι → ℝ := L⁻¹ *ᵥ Pi.single t 1

private lemma mulVec_shift {L : Matrix ι ι ℝ} (hL : IsUnit L.det) (t : ι) (x : ι → ℝ) (h : ℝ) :
    L *ᵥ (fun k => x k + h * dir L t k) = L *ᵥ x + h • Pi.single t 1 := by
  have : (fun k => x k + h * dir L t k) = x + h • dir L t := by
    funext k
    simp
  rw [this, Matrix.mulVec_add, Matrix.mulVec_smul, Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hL,
    Matrix.one_mulVec]

private lemma dual_mulVec {L : Matrix ι ι ℝ} (hL : IsUnit L.det) (t : ι) (x : ι → ℝ) :
    dual L t (L *ᵥ x) = ∑ k, dir L t k * x k := by
  have hLT : IsUnit Lᵀ.det := by rwa [Matrix.det_transpose]
  have h1 : (L * Lᵀ)⁻¹ *ᵥ (L *ᵥ x) = (L⁻¹)ᵀ *ᵥ x := by
    rw [Matrix.mul_inv_rev, Matrix.mulVec_mulVec, Matrix.mul_assoc, Matrix.nonsing_inv_mul _ hL, Matrix.mul_one,
      Matrix.transpose_nonsing_inv]
  show ((L * Lᵀ)⁻¹ *ᵥ (L *ᵥ x)) t = _
  rw [h1]
  simp [Matrix.mulVec, dotProduct]

omit [DecidableEq ι] in
private lemma abs_le_exp_growth (L : Matrix ι ι ℝ) {R : (ι → ℝ) → ℝ} {B : ℝ} {p : ℕ}
    (hB : ∀ z, |R z| ≤ B * (1 + ‖z‖) ^ p) (x : ι → ℝ) :
    |R (L *ᵥ x)| ≤ B * ((1 + ∑ i, ∑ j, |L i j|) ^ p * p.factorial * Real.exp 1) * Real.exp (T x) := by
  have hB0 : 0 ≤ B := by
    have := hB 0
    simpa using (abs_nonneg _).trans this
  have hM : 0 ≤ ∑ i, ∑ j, |L i j| := Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => abs_nonneg _
  calc |R (L *ᵥ x)| ≤ B * (1 + ‖L *ᵥ x‖) ^ p := hB _
    _ ≤ B * (1 + (∑ i, ∑ j, |L i j|) * T x) ^ p := by
        gcongr
        exact norm_mulVec_le L x
    _ ≤ B * ((1 + ∑ i, ∑ j, |L i j|) ^ p * p.factorial * Real.exp 1 * Real.exp (T x)) := by
        gcongr
        exact one_add_mul_pow_le hM p (T_nonneg x)
    _ = _ := by ring

/-- E R(Z + h e_t) has derivative E[Y_t R(Z + h₀ e_t)] at every h₀, for Borel R with |R z| ≤ B (1 + ‖z‖)^p. -/
theorem hasDerivAt_shift_gaussLaw {L : Matrix ι ι ℝ} (hL : IsUnit L.det) {R : (ι → ℝ) → ℝ}
    (hR : Measurable R) {B : ℝ} {p : ℕ} (hB : ∀ z, |R z| ≤ B * (1 + ‖z‖) ^ p) (t : ι) (h₀ : ℝ) :
    HasDerivAt (fun h => ∫ z, R (z + h • Pi.single t 1) ∂gaussLaw L)
      (∫ z, dual L t z * R (z + h₀ • Pi.single t 1) ∂gaussLaw L) h₀ := by
  have hF : Measurable fun x => R (L *ᵥ x) := hR.comp (measurable_mulVec L)
  have hder := AdamSde.hasDerivAt_shift (dir L t) hF
    (A := B * ((1 + ∑ i, ∑ j, |L i j|) ^ p * p.factorial * Real.exp 1)) (abs_le_exp_growth L hB) h₀
  have hm : ∀ h : ℝ, Measurable fun z : ι → ℝ => R (z + h • Pi.single t 1) := fun h =>
    hR.comp (measurable_id.add_const _)
  have hint : ∀ h : ℝ, ∫ z, R (z + h • Pi.single t 1) ∂gaussLaw L =
      ∫ x, R (L *ᵥ (fun k => x k + h * dir L t k)) ∂stdG ι := fun h => by
    rw [integral_gaussLaw L (hm h)]
    simp only [mulVec_shift hL]
  simp only [hint]
  rw [integral_gaussLaw L (G := fun z => dual L t z * R (z + h₀ • Pi.single t 1))
    ((measurable_dual L t).mul (hm h₀))]
  refine hder.congr_deriv (integral_congr_ae (ae_of_all _ fun x => ?_))
  simp only [dual_mulVec hL, mulVec_shift hL]
  ring

private lemma integrable_lipMoment {L : Matrix ι ι ℝ} (hL : IsUnit L.det) (t : ι) (p : ℕ) :
    Integrable (fun z => |dual L t z| * (1 + ‖z‖) ^ p) (gaussLaw L) := by
  have hm : Measurable fun z : ι → ℝ => |dual L t z| * (1 + ‖z‖) ^ p :=
    (continuous_abs.measurable.comp (measurable_dual L t)).mul (by fun_prop)
  refine (integrable_map_measure hm.aestronglyMeasurable (measurable_mulVec L).aemeasurable).2 ?_
  set M := ∑ i, ∑ j, |L i j|
  set c := (∑ k, |dir L t k|) + M
  have hM : 0 ≤ M := Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => abs_nonneg _
  have hd : 0 ≤ ∑ k, |dir L t k| := Finset.sum_nonneg fun k _ => abs_nonneg _
  have hc : 0 ≤ c := add_nonneg hd hM
  refine Integrable.mono' (AdamSde.integrable_prod_exp_abs ((1 + c) ^ (p + 1) * (p + 1).factorial * Real.exp 1) 1)
    (hm.comp (measurable_mulVec L)).aestronglyMeasurable (Filter.Eventually.of_forall fun x => ?_)
  simp only [Function.comp, dual_mulVec hL, one_mul, Real.norm_eq_abs, abs_mul, abs_abs, abs_pow,
    abs_of_nonneg (by positivity : 0 ≤ 1 + ‖L *ᵥ x‖)]
  have h1 : |∑ k, dir L t k * x k| ≤ 1 + c * T x := by
    refine (abs_sum_mul_le _ _).trans ?_
    nlinarith [mul_nonneg hM (T_nonneg x)]
  have h2 : 1 + ‖L *ᵥ x‖ ≤ 1 + c * T x := by
    have := norm_mulVec_le L x
    nlinarith [mul_nonneg hd (T_nonneg x)]
  calc |∑ k, dir L t k * x k| * (1 + ‖L *ᵥ x‖) ^ p ≤ (1 + c * T x) * (1 + c * T x) ^ p :=
        mul_le_mul h1 (pow_le_pow_left₀ (by positivity) h2 p) (by positivity) (by positivity)
    _ = (1 + c * T x) ^ (p + 1) := by ring
    _ ≤ _ := one_add_mul_pow_le hc (p + 1) (T_nonneg x)

/-- |E R(Z + h e_t) − E R(Z)| ≤ 2^p · E[|Y_t| (1 + ‖Z‖)^p] · B · |h| for |h| ≤ 1: the shift is Lipschitz with the
explicit constant `2^p * lipMoment L t p`, which depends on Σ = L Lᵀ, t and p only. -/
theorem abs_sub_le_lipMoment {L : Matrix ι ι ℝ} (hL : IsUnit L.det) {R : (ι → ℝ) → ℝ} (hR : Measurable R)
    {B : ℝ} {p : ℕ} (hB : ∀ z, |R z| ≤ B * (1 + ‖z‖) ^ p) (t : ι) {h : ℝ} (hh : |h| ≤ 1) :
    |∫ z, R (z + h • Pi.single t 1) ∂gaussLaw L - ∫ z, R z ∂gaussLaw L| ≤
      2 ^ p * lipMoment L t p * B * |h| := by
  have hB0 : 0 ≤ B := by
    have := hB 0
    simpa using (abs_nonneg _).trans this
  have hbound : ∀ s ∈ Set.Icc (-1 : ℝ) 1,
      ‖∫ z, dual L t z * R (z + s • Pi.single t 1) ∂gaussLaw L‖ ≤ 2 ^ p * lipMoment L t p * B := by
    intro s hs
    have hs1 : |s| ≤ 1 := abs_le.2 ⟨hs.1, hs.2⟩
    have hpt : ∀ z : ι → ℝ, |dual L t z * R (z + s • Pi.single t 1)| ≤
        (2 ^ p * B) * (|dual L t z| * (1 + ‖z‖) ^ p) := fun z => by
      have hn : ‖z + s • Pi.single t (1 : ℝ)‖ ≤ ‖z‖ + 1 := by
        refine (norm_add_le _ _).trans (add_le_add_right ?_ _)
        rw [norm_smul, Pi.norm_single]
        simpa using hs1
      calc |dual L t z * R (z + s • Pi.single t 1)| = |dual L t z| * |R (z + s • Pi.single t 1)| := abs_mul _ _
        _ ≤ |dual L t z| * (B * (2 * (1 + ‖z‖)) ^ p) := by
            gcongr
            refine (hB _).trans ?_
            gcongr
            linarith [norm_nonneg z]
        _ = _ := by
          rw [mul_pow]
          ring
    refine (norm_integral_le_of_norm_le ((integrable_lipMoment hL t p).const_mul (2 ^ p * B))
      (ae_of_all _ hpt)).trans ?_
    rw [integral_const_mul]
    refine le_of_eq ?_
    unfold lipMoment
    ring
  have hf : ∀ s ∈ Set.Icc (-1 : ℝ) 1, HasDerivWithinAt (fun h => ∫ z, R (z + h • Pi.single t 1) ∂gaussLaw L)
      (∫ z, dual L t z * R (z + s • Pi.single t 1) ∂gaussLaw L) (Set.Icc (-1 : ℝ) 1) s := fun s _ =>
    (hasDerivAt_shift_gaussLaw hL hR hB t s).hasDerivWithinAt
  have h1 := (convex_Icc (-1 : ℝ) 1).norm_image_sub_le_of_norm_hasDerivWithin_le hf hbound
    (x := 0) (y := h) (by simp) (abs_le.1 hh)
  simpa [Real.norm_eq_abs] using h1

end TensorEngine.CameronMartin
