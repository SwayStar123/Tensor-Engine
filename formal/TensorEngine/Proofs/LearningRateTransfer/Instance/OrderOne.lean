import TensorEngine.Proofs.LearningRateTransfer.Instance.Identify
import TensorEngine.Proofs.LearningRateTransfer.Instance.Selector
import Mathlib.Analysis.Calculus.ParametricIntegral
import Mathlib.Analysis.Calculus.Deriv.MeanValue

/-! Analytic infrastructure for a conditional order-one learning-rate transfer certificate. -/

open MeasureTheory ProbabilityTheory Set Filter Topology
open TensorEngine.Programs TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

/-- A positive derivative on a compact window gives a unique root and a quantitative inverse bound. -/
theorem root_of_derivative_lower_bound {f f' : ℝ → ℝ} {a b c y : ℝ}
    (hab : a < b) (hc : 0 < c) (hcont : ContinuousOn f (Icc a b))
    (hdiff : ∀ s ∈ Ioo a b, HasDerivAt f (f' s) s)
    (hlo : f a < y) (hhi : y < f b) (hbound : ∀ s ∈ Ioo a b, c ≤ f' s) :
    ∃ ηStar ∈ Ioo a b, f ηStar = y ∧
      (∀ η ∈ Icc a b, c * |η - ηStar| ≤ |f η - y|) ∧
      (∀ η ∈ Icc a b, f η = y → η = ηStar) := by
  have hinc : ∀ x ∈ Icc a b, ∀ z ∈ Icc a b, x ≤ z → c * (z - x) ≤ f z - f x := by
    apply (convex_Icc a b).mul_sub_le_image_sub_of_le_deriv hcont
    · rw [interior_Icc]
      exact fun s hs => (hdiff s hs).differentiableAt.differentiableWithinAt
    · rw [interior_Icc]
      intro s hs
      rw [(hdiff s hs).deriv]
      exact hbound s hs
  obtain ⟨ηStar, hStar, hroot⟩ := intermediate_value_Icc hab.le hcont ⟨hlo.le, hhi.le⟩
  have hinterior : ηStar ∈ Ioo a b := by
    constructor
    · exact lt_of_le_of_ne hStar.1 (fun h => by
        subst ηStar
        linarith)
    · exact lt_of_le_of_ne hStar.2 (fun h => by
        subst ηStar
        linarith)
  have hsep (η : ℝ) (hη : η ∈ Icc a b) : c * |η - ηStar| ≤ |f η - y| := by
    rcases le_total ηStar η with h | h
    · have hi := hinc ηStar hStar η hη h
      rw [hroot] at hi
      rw [abs_of_nonneg (sub_nonneg.mpr h)]
      exact hi.trans (le_abs_self _)
    · have hi := hinc η hη ηStar hStar h
      rw [hroot] at hi
      rw [abs_of_nonpos (sub_nonpos.mpr h)]
      linarith [neg_le_abs (f η - y)]
  refine ⟨ηStar, hinterior, hroot, hsep, ?_⟩
  intro η hη heq
  have hi := hsep η hη
  rw [heq, sub_self, abs_zero] at hi
  have hz : |η - ηStar| = 0 := by nlinarith [abs_nonneg (η - ηStar)]
  exact sub_eq_zero.mp (abs_eq_zero.mp hz)

lemma continuous_C : Continuous C := by
  exact (LipschitzWith.of_dist_le' (K := 1) (fun s t => by
    simpa only [Real.dist_eq, one_mul] using C_lipschitz s t)).continuous

lemma continuous_D : Continuous D := by
  exact (LipschitzWith.of_dist_le' (fun s t => by
    simpa only [Real.dist_eq] using D_lipschitz s t)).continuous

lemma continuous_rowD : Continuous rowD := by
  apply continuous_iff_continuousAt.mpr
  intro s
  apply continuousAt_of_locally_lipschitz zero_lt_one (2 * (3 + 3 * |s|))
  intro t _
  simp only [Real.dist_eq]
  calc
    _ ≤ 2 * ∫ w, |Hplus t w - Hplus s w| ∂rowLaw := rowD_difference t s
    _ ≤ _ := by nlinarith [Hplus_increment_abs (s := t) (le_refl |s|)]

lemma continuous_rowC : Continuous rowC := by
  apply continuous_iff_continuousAt.mpr
  intro s
  apply continuousAt_of_locally_lipschitz zero_lt_one (3 + 3 * |s|)
  intro t _
  simp only [Real.dist_eq]
  exact (rowC_difference t s).trans (Hplus_increment_abs (le_refl |s|))

lemma continuous_A : Continuous A :=
  (continuous_C.add continuous_D).mul continuous_rowD |>.add continuous_rowC

/-- The closed one-step law is continuous on the entire real line, including zero. -/
theorem continuous_F : Continuous F := by
  rw [show F = fun s => s * A s from funext F_factor]
  exact continuous_id.mul continuous_A

/-- The initial tangent coefficient is the derivative of the closed one-step law at zero. -/
theorem hasDerivAt_F_zero : HasDerivAt F K 0 := by
  apply hasDerivAt_iff_tendsto_slope.mpr
  have hA : Tendsto A (𝓝[≠] (0 : ℝ)) (𝓝 (A 0)) :=
    continuous_A.continuousAt.tendsto.mono_left nhdsWithin_le_nhds
  rw [A_zero] at hA
  apply hA.congr'
  filter_upwards [self_mem_nhdsWithin] with s hs
  have hs0 : s ≠ 0 := hs
  simp [slope_def_field, F_factor, hs0]

/-- The kernel prediction solves the target-one linearisation of the program output at zero. -/
theorem kernel_root : HasDerivAt (fun η => programOutput 1 η) K 0 ∧ K * (1 / K) = 1 := by
  constructor
  · simpa only [programOutput_eq_F, mul_one] using hasDerivAt_F_zero
  · have hK : 0 < K := lt_of_lt_of_le (by norm_num : (0 : ℝ) < 2 / 3) K_bounds.1
    field_simp [hK.ne']

/-- The linearisation root identified by `kernel_root` lies between one and three halves. -/
theorem kernel_rate_bounds : 1 ≤ 1 / K ∧ 1 / K ≤ 3 / 2 := by
  have hK : 0 < K := lt_of_lt_of_le (by norm_num : (0 : ℝ) < 2 / 3) K_bounds.1
  constructor
  · exact (le_div_iff₀ hK).mpr (by linarith [K_bounds.2])
  · exact (div_le_iff₀ hK).mpr (by linarith [K_bounds.1])

/-- A root beyond the left endpoint has a margin over the linearisation root from `kernel_root`. -/
theorem kernel_margin {a ηStar : ℝ} (ha : a ≤ ηStar) : ηStar - 1 / K ≥ a - 3 / 2 := by
  linarith [kernel_rate_bounds.2]

/-- The residual variance in the canonical Cholesky representation. -/
def sigmaSq (s : ℝ) : ℝ := Q s - C s ^ 2 / q

/-- Gaussian integration by parts gives the crude variance lower bound used by the certificate. -/
theorem q_ge_quarter : (1 / 4 : ℝ) ≤ q := by
  have hi : Integrable (fun z : ℝ => z ^ 2) γ := (memLp_id_gaussianReal 2).integrable_sq
  have ht : Integrable (fun z : ℝ => Real.tanh z ^ 2) γ :=
    integrable_tanh_sq (μ := γ) (h := id) measurable_id
  have hp : Integrable (fun z : ℝ => z * Real.tanh z) γ := by
    apply ((memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable one_le_two).abs.mono'
      (continuous_id.mul continuous_tanh).measurable.aestronglyMeasurable
    filter_upwards [] with z
    change |z * Real.tanh z| ≤ |z|
    simpa only [abs_mul] using
      mul_le_of_le_one_right (abs_nonneg z) (Real.abs_tanh_lt_one z).le
  have h := integral_mono hp ((hi.add ht).div_const 2) (fun z => by
    change z * Real.tanh z ≤ (z ^ 2 + Real.tanh z ^ 2) / 2
    nlinarith [sq_nonneg (z - Real.tanh z)])
  have hstein := gaussian_stein_tanh 0 1
  have hd : (∫ z : ℝ, d z ∂γ) = 1 - q := by
    unfold d
    rw [integral_sub (integrable_const _) ht]
    simp [q]
  simp only [one_mul, zero_add] at hstein
  simp only [Pi.add_apply] at h
  rw [hstein, hd, integral_div, integral_add hi ht, gaussian_sq] at h
  change 1 - q ≤ (1 + q) / 2 at h
  linarith

/-- The residual Cholesky variance is positive away from the initial step. -/
theorem residual_variance_pos {s : ℝ} (hs : s ≠ 0) : 0 < sigmaSq s := by
  change 0 < Q s - C s ^ 2 / q
  have hnon : 0 ≤ Q s - C s ^ 2 / q := by
    rw [← residualL2_norm_sq]
    positivity
  by_contra hnot
  have hz : residualL2 s = 0 := by
    apply norm_eq_zero.mp
    nlinarith [residualL2_norm_sq s, norm_nonneg (residualL2 s)]
  have he : X s =ᵐ[columnLaw] fun w => (C s / q) * Real.tanh w.1 := by
    have hzero : (fun w => (residualL2 s) w) =ᵐ[columnLaw] fun _ => 0 := by
      rw [hz]
      exact Lp.coeFn_zero _ _ _
    have hsub := Lp.coeFn_sub (xL2 s) ((C s / q) • phiL2)
    have hsmul := Lp.coeFn_smul (C s / q) phiL2
    filter_upwards [hzero, hsub, hsmul, (memLp_X s).coeFn_toLp, memLp_phi.coeFn_toLp]
      with w h0 h1 h2 h3 h4
    change (xL2 s) w = X s w at h3
    change phiL2 w = Real.tanh w.1 at h4
    simp only [residualL2] at h0
    have hr := h1.symm.trans h0
    simpa only [Pi.sub_apply, h2, Pi.smul_apply, smul_eq_mul, h3, h4] using sub_eq_zero.mp hr
  have : Measure.IsOpenPosMeasure γ :=
    (gaussianReal_absolutelyContinuous' 0 (by norm_num : (1 : NNReal) ≠ 0)).isOpenPosMeasure
  have hall := congrFun (MeasureTheory.Measure.eq_of_ae_eq he (continuous_X s)
    (continuous_const.mul (continuous_tanh.comp continuous_fst))) (0, 1)
  have hu : u s (0, 1) = s * Real.sqrt beta := by simp [u, d]
  have htan : Real.tanh (s * Real.sqrt beta) = 0 := by simpa [X, hu] using hall
  have harg : s * Real.sqrt beta = 0 := Real.tanh_injective (htan.trans Real.tanh_zero.symm)
  exact (mul_ne_zero hs (Real.sqrt_pos.mpr beta_pos).ne') harg

/-- The velocity of the updated first-layer preactivation. -/
def uSlope (w : ℝ × ℝ) : ℝ := d w.1 * (Real.sqrt beta * w.2)

/-- The covariance derivative integrand in equation (20). -/
def cSlope (s : ℝ) (w : ℝ × ℝ) : ℝ := Real.tanh w.1 * d (u s w) * uSlope w

/-- The activation variance derivative integrand in equation (20). -/
def qSlope (s : ℝ) (w : ℝ × ℝ) : ℝ := 2 * X s w * d (u s w) * uSlope w

/-- The transpose correlation derivative integrand in equation (20). -/
def dSlope (s : ℝ) (w : ℝ × ℝ) : ℝ := -2 * d w.1 * Real.tanh (u s w) * d (u s w) * uSlope w

/-- The covariance derivative expectation in equation (20). -/
def C' (s : ℝ) : ℝ := ∫ w, cSlope s w ∂columnLaw

/-- The activation variance derivative expectation in equation (20). -/
def Q' (s : ℝ) : ℝ := ∫ w, qSlope s w ∂columnLaw

/-- The transpose correlation derivative expectation in equation (20). -/
def D' (s : ℝ) : ℝ := ∫ w, dSlope s w ∂columnLaw

lemma hasDerivAt_d (x : ℝ) : HasDerivAt d (-2 * Real.tanh x * d x) x := by
  convert (hasDerivAt_const x (1 : ℝ)).sub ((hasDerivAt_tanh x).pow 2) using 1
  · rfl
  · ring

lemma hasDerivAt_u (s : ℝ) (w : ℝ × ℝ) : HasDerivAt (fun t => u t w) (uSlope w) s := by
  convert (((hasDerivAt_id s).mul_const (d w.1)).mul_const (Real.sqrt beta * w.2)).const_add w.1 using 1
  · rfl
  · simp [uSlope]

lemma hasDerivAt_X (s : ℝ) (w : ℝ × ℝ) :
    HasDerivAt (fun t => X t w) (d (u s w) * uSlope w) s :=
  (hasDerivAt_tanh (u s w)).comp s (hasDerivAt_u s w)

lemma column_differentiation {f f' : ℝ → (ℝ × ℝ) → ℝ} {L : ℝ} (hL : 0 ≤ L)
    (hf : ∀ t, Integrable (f t) columnLaw) (hm : ∀ t, AEStronglyMeasurable (f' t) columnLaw)
    (hlip : ∀ s t w, |f s w - f t w| ≤ L * |Real.sqrt beta * w.2| * |s - t|)
    (hd : ∀ t w, HasDerivAt (fun s => f s w) (f' t w) t) (s : ℝ) :
    HasDerivAt (fun t => ∫ w, f t w ∂columnLaw) (∫ w, f' s w ∂columnLaw) s := by
  apply (hasDerivAt_integral_of_dominated_loc_of_deriv_le (s := univ) (bound := fun w =>
    L * |Real.sqrt beta * w.2|) (by simp) (Eventually.of_forall fun t => (hf t).aestronglyMeasurable)
    (hf s) (hm s) ?_ (integrable_abs_B.const_mul L) ?_).2
  · filter_upwards [] with w t _
    exact (hd t w).le_of_lip' (mul_nonneg hL (abs_nonneg _))
      (Eventually.of_forall fun r => by simpa only [Real.norm_eq_abs] using hlip r t w)
  · exact Eventually.of_forall fun w t _ => hd t w

attribute [local fun_prop] continuous_tanh continuous_d continuous_u continuous_X continuous_H

/-- Differentiation of the covariance expectation is dominated by the absolute backward Gaussian. -/
theorem hasDerivAt_C (s : ℝ) : HasDerivAt C (C' s) s := by
  apply column_differentiation (L := 1) (by norm_num) integrable_C
  · intro t
    have hm : Continuous (cSlope t) := by
      unfold cSlope uSlope
      fun_prop
    exact hm.measurable.aestronglyMeasurable
  · intro r t w
    rw [← mul_sub, abs_mul]
    calc
      _ ≤ |X r w - X t w| := mul_le_of_le_one_left (abs_nonneg _) (Real.abs_tanh_lt_one _).le
      _ ≤ _ := by simpa [mul_comm] using X_difference r t w
  · intro t w
    simpa only [cSlope, mul_assoc] using (hasDerivAt_X t w).const_mul (Real.tanh w.1)

lemma X_sq_difference (r t : ℝ) (w : ℝ × ℝ) :
    |X r w ^ 2 - X t w ^ 2| ≤ 2 * |Real.sqrt beta * w.2| * |r - t| := by
  have hsum : |X r w + X t w| ≤ 2 := by
    have hr : |X r w| ≤ 1 := (Real.abs_tanh_lt_one (u r w)).le
    have ht : |X t w| ≤ 1 := (Real.abs_tanh_lt_one (u t w)).le
    exact (abs_add_le _ _).trans (by linarith)
  calc
    _ = |X r w - X t w| * |X r w + X t w| := by
      rw [← abs_mul]
      dsimp [X]
      congr 1
      ring
    _ ≤ (|r - t| * |Real.sqrt beta * w.2|) * 2 :=
      mul_le_mul (X_difference r t w) hsum (abs_nonneg _) (by positivity)
    _ = _ := by ring

/-- Differentiation of the variance expectation is dominated by twice the absolute backward Gaussian. -/
theorem hasDerivAt_Q (s : ℝ) : HasDerivAt Q (Q' s) s := by
  apply column_differentiation (L := 2) (by norm_num)
    (fun t => integrable_tanh_sq (continuous_u t).measurable)
  · intro t
    have hm : Continuous (qSlope t) := by
      unfold qSlope uSlope
      fun_prop
    exact hm.measurable.aestronglyMeasurable
  · intro r t w
    exact X_sq_difference r t w
  · intro t w
    simpa only [qSlope, Pi.pow_apply, X, Nat.cast_ofNat, Nat.reduceSub, pow_one, mul_assoc] using!
      (hasDerivAt_X t w).pow 2

/-- Differentiation of the transpose correlation is dominated by twice the absolute backward Gaussian. -/
theorem hasDerivAt_D (s : ℝ) : HasDerivAt D (D' s) s := by
  apply column_differentiation (L := 2) (by norm_num) integrable_D
  · intro t
    have hm : Continuous (dSlope t) := by
      unfold dSlope uSlope
      fun_prop
    exact hm.measurable.aestronglyMeasurable
  · intro r t w
    rw [← mul_sub, abs_mul, abs_of_nonneg (d_bounds _).1]
    calc
      _ ≤ |d (u r w) - d (u t w)| := mul_le_of_le_one_left (abs_nonneg _) (d_bounds _).2
      _ ≤ 2 * |u r w - u t w| := d_lipschitz _ _
      _ ≤ _ := by nlinarith [u_difference r t w]
  · intro t w
    convert ((hasDerivAt_d (u t w)).comp t (hasDerivAt_u t w)).const_mul (d w.1) using 1
    · rfl
    · dsimp [dSlope]
      ring

/-- The covariance derivative satisfies the certificate's crude bound. -/
theorem C'_bound (s : ℝ) : |C' s| ≤ 1 := by
  simpa only [Real.norm_eq_abs, one_mul] using (hasDerivAt_C s).le_of_lip' (by norm_num : (0 : ℝ) ≤ 1)
    (Eventually.of_forall fun t => by simpa only [Real.norm_eq_abs, one_mul] using C_lipschitz t s)

/-- The updated activation variance has the same coarse Lipschitz constant as the transpose correlation. -/
theorem Q_lipschitz (s t : ℝ) : |Q s - Q t| ≤ 2 * |s - t| := by
  have hi (r : ℝ) : Integrable (fun w => X r w ^ 2) columnLaw :=
    integrable_tanh_sq (continuous_u r).measurable
  rw [Q, Q, ← integral_sub (hi s) (hi t)]
  apply abs_integral_le_integral_abs.trans
  calc
    _ ≤ ∫ w : ℝ × ℝ, (2 * |s - t|) * |Real.sqrt beta * w.2| ∂columnLaw := by
      apply integral_mono ((hi s).sub (hi t)).abs (integrable_abs_B.const_mul _)
      intro w
      simpa only [Pi.sub_apply, X, mul_assoc, mul_comm, mul_left_comm] using X_sq_difference s t w
    _ ≤ _ := by
      rw [integral_const_mul]
      exact mul_le_of_le_one_right (by positivity) mean_abs_B_le_one

/-- The updated activation variance derivative satisfies the certificate's crude bound. -/
theorem Q'_bound (s : ℝ) : |Q' s| ≤ 2 := by
  simpa only [Real.norm_eq_abs] using (hasDerivAt_Q s).le_of_lip' (by norm_num : (0 : ℝ) ≤ 2)
    (Eventually.of_forall fun t => by simpa only [Real.norm_eq_abs] using Q_lipschitz t s)

/-- The transpose correlation derivative satisfies the certificate's crude bound. -/
theorem D'_bound (s : ℝ) : |D' s| ≤ 2 := by
  simpa only [Real.norm_eq_abs] using (hasDerivAt_D s).le_of_lip' (by norm_num : (0 : ℝ) ≤ 2)
    (Eventually.of_forall fun t => by simpa only [Real.norm_eq_abs] using D_lipschitz t s)

/-- The variance after combining the fresh forward and readout Gaussians. -/
def R (s h : ℝ) : ℝ := sigmaSq s + J s ^ 2 * d h ^ 2

/-- The two-dimensional outer Gaussian preactivation in equation (15). -/
def Y (s : ℝ) (w : ℝ × ℝ) : ℝ := C s / q * H w.1 + Real.sqrt (R s (H w.1)) * w.2

/-- The derivative of the corrected update coefficient in equation (22). -/
def J' (s : ℝ) : ℝ := C s + D s + s * (C' s + D' s)

/-- The two-dimensional Cholesky velocity in equation (22). -/
def Y' (s : ℝ) (w : ℝ × ℝ) : ℝ := C' s / q * H w.1 +
  (Q' s - 2 * C s * C' s / q + 2 * J s * J' s * d (H w.1) ^ 2) /
    (2 * Real.sqrt (R s (H w.1))) * w.2

/-- The derivative of the Stein integrand. -/
def outerSlope (s : ℝ) (w : ℝ × ℝ) : ℝ :=
  J' s * d (H w.1) * d (Y s w) -
    2 * J s * d (H w.1) * Real.tanh (Y s w) * d (Y s w) * Y' s w +
    Real.tanh (H w.1) * Real.tanh (Y s w) +
    s * Real.tanh (H w.1) * d (Y s w) * Y' s w

/-- The explicit derivative expectation in equation (23). -/
def F' (s : ℝ) : ℝ := ∫ w, outerSlope s w ∂columnLaw

/-- The explicit derivative expectation agrees with the initial tangent coefficient at zero. -/
theorem F'_zero : F' 0 = K := by
  have hσ : sigmaSq 0 = 0 := by
    simp only [sigmaSq, Q_zero, C_zero]
    field_simp [q_pos.ne']
    ring
  have hY (w : ℝ × ℝ) : Y 0 w = H w.1 := by
    simp [Y, R, hσ, J, C_zero, q_pos.ne']
  have hd := (integrable_d_sq (μ := γ) continuous_H.measurable).comp_fst γ
  have ht := (integrable_tanh_sq (μ := γ) continuous_H.measurable).comp_fst γ
  simp only [F', outerSlope, J, J', C_zero, D_zero, zero_mul, mul_zero, add_zero, sub_zero, hY]
  simp only [mul_assoc, ← sq]
  rw [integral_add (hd.const_mul (q + alpha)) ht, integral_const_mul]
  rw [integral_fun_fst (μ := γ) (ν := γ) (fun z : ℝ => d (H z) ^ 2),
    integral_fun_fst (μ := γ) (ν := γ) (fun z : ℝ => Real.tanh (H z) ^ 2)]
  simp only [probReal_univ, one_smul]
  change (q + alpha) * beta + chi = K
  unfold K
  ring

lemma hasDerivAt_J (s : ℝ) : HasDerivAt J (J' s) s := by
  simpa only [J, J', one_mul, Pi.add_apply, Pi.mul_apply, id_eq] using!
    (hasDerivAt_id s).mul ((hasDerivAt_C s).add (hasDerivAt_D s))

lemma continuous_sigmaSq : Continuous sigmaSq := by
  exact (continuous_iff_continuousAt.mpr fun s => (hasDerivAt_Q s).continuousAt).sub
    ((continuous_C.pow 2).div_const q)

lemma hasDerivAt_R (s h : ℝ) : HasDerivAt (fun t => R t h)
    (Q' s - 2 * C s * C' s / q + 2 * J s * J' s * d h ^ 2) s := by
  convert ((hasDerivAt_Q s).sub (((hasDerivAt_C s).pow 2).div_const q)).add
    (((hasDerivAt_J s).pow 2).mul_const (d h ^ 2)) using 1
  · rfl
  · ring

lemma R_pos {s : ℝ} (hs : 0 < sigmaSq s) (h : ℝ) : 0 < R s h := by
  exact add_pos_of_pos_of_nonneg hs (mul_nonneg (sq_nonneg _) (sq_nonneg _))

lemma hasDerivAt_Y {s : ℝ} (hs : 0 < sigmaSq s) (w : ℝ × ℝ) :
    HasDerivAt (fun t => Y t w) (Y' s w) s := by
  exact (((hasDerivAt_C s).div_const q).mul_const (H w.1)).add
    (((hasDerivAt_R s (H w.1)).sqrt (R_pos hs _).ne').mul_const w.2)

lemma gaussian_affine_integral (a b c : ℝ) (f : ℝ → ℝ) (hf : Continuous f) :
    (∫ w : ℝ × ℝ, f (a + b * w.1 + c * w.2) ∂columnLaw) =
      ∫ z : ℝ, f (a + Real.sqrt (b ^ 2 + c ^ 2) * z) ∂γ := by
  let v : NNReal := NNReal.mk (b ^ 2 + c ^ 2) (by positivity)
  have hx : HasLaw (fun w : ℝ × ℝ => b * w.1)
      (gaussianReal 0 (NNReal.mk (b ^ 2) (sq_nonneg b))) columnLaw := by
    simpa [γ] using! gaussianReal_const_mul (measurePreserving_fst (μ := γ) (ν := γ)).hasLaw b
  have hz : HasLaw (fun w : ℝ × ℝ => c * w.2)
      (gaussianReal 0 (NNReal.mk (c ^ 2) (sq_nonneg c))) columnLaw := by
    simpa [γ] using! gaussianReal_const_mul (measurePreserving_snd (μ := γ) (ν := γ)).hasLaw c
  have hsum : HasLaw (fun w : ℝ × ℝ => b * w.1 + c * w.2) (gaussianReal 0 v) columnLaw := by
    refine ⟨by fun_prop, ?_⟩
    simpa [v, γ] using! gaussianReal_add_gaussianReal_of_indepFun
      (indepFun_prod (μ := γ) (ν := γ) (X := fun z : ℝ => b * z) (Y := fun z : ℝ => c * z)
        (by fun_prop) (by fun_prop)) hx hz
  have hscale : HasLaw (fun z : ℝ => Real.sqrt (b ^ 2 + c ^ 2) * z) (gaussianReal 0 v) γ := by
    have hv : NNReal.mk (Real.sqrt (b ^ 2 + c ^ 2) ^ 2) (sq_nonneg _) = v := by
      apply NNReal.eq
      exact Real.sq_sqrt (by positivity)
    have h := gaussianReal_const_mul (HasLaw.id (μ := γ)) (Real.sqrt (b ^ 2 + c ^ 2))
    simp only [mul_zero, mul_one] at h
    rw [hv] at h
    exact h
  have hm : AEStronglyMeasurable (fun z => f (a + z)) (gaussianReal 0 v) :=
    (hf.comp (continuous_const.add continuous_id)).measurable.aestronglyMeasurable
  calc
    _ = ∫ z, f (a + z) ∂gaussianReal 0 v := by
      simpa only [Function.comp_def, add_assoc] using hsum.integral_comp hm
    _ = _ := (hscale.integral_comp hm).symm

lemma merge_row_integral (s : ℝ) (k : ℝ → ℝ → ℝ)
    (hk : Continuous (fun p : ℝ × ℝ => k p.1 p.2)) {B : ℝ} (hb : ∀ h z, |k h z| ≤ B) :
    (∫ w, k (H w.1.1) (Hplus s w) ∂rowLaw) = ∫ w, k (H w.1) (Y s w) ∂columnLaw := by
  let f : ℝ × (ℝ × ℝ) → ℝ := fun w => k (H w.1)
    (C s / q * H w.1 + Real.sqrt (sigmaSq s) * w.2.1 + J s * d (H w.1) * w.2.2)
  have hf : Continuous f := by
    dsimp only [f]
    exact hk.comp ((continuous_H.comp continuous_fst).prodMk (by fun_prop))
  have hi : Integrable f (γ.prod columnLaw) := integrable_bounded hf.measurable.aestronglyMeasurable
    (fun w => hb _ _)
  have hy : Continuous (Y s) := by
    unfold Y R
    fun_prop
  have hiY : Integrable (fun w : ℝ × ℝ => k (H w.1) (Y s w)) columnLaw :=
    integrable_bounded (hk.comp ((continuous_H.comp continuous_fst).prodMk hy)).measurable.aestronglyMeasurable
      (fun w => hb _ _)
  have hmap := measurePreserving_prodAssoc γ γ γ
  have he : (∫ w, f w ∂γ.prod columnLaw) = ∫ w, f (MeasurableEquiv.prodAssoc w) ∂rowLaw := by
    rw [← hmap.map_eq]
    exact integral_map hmap.measurable.aemeasurable hf.measurable.aestronglyMeasurable
  calc
    _ = ∫ w, f w ∂γ.prod columnLaw := by
      rw [he]
      apply integral_congr_ae
      filter_upwards [] with w
      change k (H w.1.1)
        (C s / q * H w.1.1 + Real.sqrt (sigmaSq s) * w.1.2 + J s * w.2 * d (H w.1.1)) =
          k (H w.1.1)
            (C s / q * H w.1.1 + Real.sqrt (sigmaSq s) * w.1.2 + J s * d (H w.1.1) * w.2)
      congr 1
      ring
    _ = ∫ x, ∫ w : ℝ × ℝ, f (x, w) ∂columnLaw ∂γ := integral_prod _ hi
    _ = ∫ x, ∫ z, k (H x) (Y s (x, z)) ∂γ ∂γ := by
      apply integral_congr_ae
      filter_upwards [] with x
      have h := gaussian_affine_integral (C s / q * H x) (Real.sqrt (sigmaSq s))
        (J s * d (H x)) (k (H x)) (hk.comp (continuous_const.prodMk continuous_id))
      have hv : Real.sqrt (sigmaSq s) ^ 2 + (J s * d (H x)) ^ 2 = R s (H x) := by
        rw [Real.sq_sqrt (by
          rw [sigmaSq, ← residualL2_norm_sq]
          positivity)]
        simp only [R, mul_pow]
      simpa only [f, Y, hv] using h
    _ = _ := (integral_prod _ hiY).symm

/-- The closed law F has the two-dimensional Stein representation used by the certificate. -/
theorem F_eq_outer (s : ℝ) : F s = ∫ w : ℝ × ℝ,
    J s * d (H w.1) * d (Y s w) + s * Real.tanh (H w.1) * Real.tanh (Y s w) ∂columnLaw := by
  let k := fun h z => J s * d h * d z + s * Real.tanh h * Real.tanh z
  have hk : Continuous (fun p : ℝ × ℝ => k p.1 p.2) := by
    dsimp [k]
    fun_prop
  have hb (h z : ℝ) : |k h z| ≤ |J s| + |s| := by
    calc
      _ ≤ |J s| * |d h * d z| + |s| * |Real.tanh h * Real.tanh z| := by
        simpa only [k, mul_assoc, abs_mul] using abs_add_le (J s * (d h * d z))
          (s * (Real.tanh h * Real.tanh z))
      _ ≤ _ := add_le_add
        (mul_le_of_le_one_right (abs_nonneg _) (d_pair_bound h z))
        (mul_le_of_le_one_right (abs_nonneg _) (tanh_pair_bound h z))
  rw [← merge_row_integral s k hk hb]
  dsimp only [k]
  simp only [mul_assoc]
  rw [integral_add ((integrable_rowD s).const_mul (J s)) ((integrable_rowC s).const_mul s)]
  simp only [integral_const_mul]
  rw [F_factor]
  dsimp [A, rowD, rowC, J]
  ring

lemma J_bound (s : ℝ) : |J s| ≤ 2 * |s| := by
  rw [J, abs_mul]
  nlinarith [k_bound s, abs_nonneg s]

lemma J'_bound {r s : ℝ} (hs : |s| ≤ r) : |J' s| ≤ 2 + 3 * r := by
  have hd : |C' s + D' s| ≤ 3 := (abs_add_le _ _).trans (by linarith [C'_bound s, D'_bound s])
  calc
    _ ≤ |C s + D s| + |s| * |C' s + D' s| := by
      simpa only [J', abs_mul] using abs_add_le (C s + D s) (s * (C' s + D' s))
    _ ≤ _ := by nlinarith [k_bound s, abs_nonneg s, abs_nonneg (C' s + D' s)]

lemma Y'_bound {s δ r : ℝ} (hδ : 0 < δ) (hv : δ ≤ sigmaSq s) (hs : |s| ≤ r) (w : ℝ × ℝ) :
    |Y' s w| ≤ 4 * |H w.1| + (10 + 4 * r * (2 + 3 * r)) / (2 * Real.sqrt δ) * |w.2| := by
  have hr : 0 ≤ r := (abs_nonneg s).trans hs
  have hdsq : d (H w.1) ^ 2 ≤ 1 := by nlinarith [(d_bounds (H w.1)).1, (d_bounds (H w.1)).2]
  have hC : |C' s / q| ≤ 4 := by
    rw [abs_div, abs_of_pos q_pos, div_le_iff₀ q_pos]
    linarith [C'_bound s, q_ge_quarter]
  have hCC : |2 * C s * C' s / q| ≤ 8 := by
    rw [abs_div, abs_of_pos q_pos, abs_mul, abs_mul]
    norm_num
    apply (div_le_iff₀ q_pos).mpr
    have hmul : |C s| * |C' s| ≤ 1 := by
      exact (mul_le_mul (C_bound s) (C'_bound s) (abs_nonneg _) (by norm_num)).trans_eq (one_mul 1)
    nlinarith [q_ge_quarter]
  have hJJ : |2 * J s * J' s * d (H w.1) ^ 2| ≤ 4 * r * (2 + 3 * r) := by
    simp only [abs_mul, abs_of_nonneg (sq_nonneg (d (H w.1))), abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
    calc
      _ ≤ 2 * (2 * r) * (2 + 3 * r) * 1 := by
        gcongr
        · exact (J_bound s).trans (by linarith)
        · exact J'_bound hs
      _ = _ := by ring
  have hn : |Q' s - 2 * C s * C' s / q + 2 * J s * J' s * d (H w.1) ^ 2| ≤
      10 + 4 * r * (2 + 3 * r) := by
    calc
      _ ≤ |Q' s - 2 * C s * C' s / q| + |2 * J s * J' s * d (H w.1) ^ 2| := abs_add_le _ _
      _ ≤ |Q' s| + |2 * C s * C' s / q| + |2 * J s * J' s * d (H w.1) ^ 2| :=
        by linarith [abs_sub (Q' s) (2 * C s * C' s / q)]
      _ ≤ _ := by linarith [Q'_bound s]
  have hR : δ ≤ R s (H w.1) := hv.trans (le_add_of_nonneg_right (by positivity))
  have hsqrt : 0 < Real.sqrt (R s (H w.1)) := Real.sqrt_pos.mpr (hδ.trans_le hR)
  have hcoef : |(Q' s - 2 * C s * C' s / q + 2 * J s * J' s * d (H w.1) ^ 2) /
      (2 * Real.sqrt (R s (H w.1)))| ≤ (10 + 4 * r * (2 + 3 * r)) / (2 * Real.sqrt δ) := by
    rw [abs_div, abs_of_pos (mul_pos (by norm_num) hsqrt)]
    exact div_le_div₀ (by positivity) hn (by positivity) (by gcongr)
  calc
    _ ≤ |C' s / q| * |H w.1| +
        |(Q' s - 2 * C s * C' s / q + 2 * J s * J' s * d (H w.1) ^ 2) /
          (2 * Real.sqrt (R s (H w.1)))| * |w.2| := by
      unfold Y'
      convert abs_add_le (C' s / q * H w.1)
        ((Q' s - 2 * C s * C' s / q + 2 * J s * J' s * d (H w.1) ^ 2) /
          (2 * Real.sqrt (R s (H w.1))) * w.2) using 1
      rw [abs_mul, abs_mul]
    _ ≤ _ := add_le_add (mul_le_mul_of_nonneg_right hC (abs_nonneg _))
      (mul_le_mul_of_nonneg_right hcoef (abs_nonneg _))

/-- The Stein integrand before differentiation. -/
def outerValue (s : ℝ) (w : ℝ × ℝ) : ℝ :=
  J s * d (H w.1) * d (Y s w) + s * Real.tanh (H w.1) * Real.tanh (Y s w)

lemma hasDerivAt_outerValue {s : ℝ} (hs : 0 < sigmaSq s) (w : ℝ × ℝ) :
    HasDerivAt (fun t => outerValue t w) (outerSlope s w) s := by
  have hy := hasDerivAt_Y hs w
  convert (((hasDerivAt_J s).mul_const (d (H w.1))).mul ((hasDerivAt_d _).comp s hy)).add
    (((hasDerivAt_id s).mul_const (Real.tanh (H w.1))).mul ((hasDerivAt_tanh _).comp s hy)) using 1
  · rfl
  · dsimp [outerSlope]
    ring

lemma abs_sub_add_add_le (a b c d : ℝ) : |a - b + c + d| ≤ |a| + |b| + |c| + |d| := by
  linarith [abs_add_le (a - b + c) d, abs_add_le (a - b) c, abs_sub a b]

lemma outerSlope_bound {s r : ℝ} (hs : |s| ≤ r) (w : ℝ × ℝ) :
    |outerSlope s w| ≤ 3 + 3 * r + 5 * r * |Y' s w| := by
  have hr : 0 ≤ r := (abs_nonneg s).trans hs
  have hmid : |d (H w.1) * Real.tanh (Y s w) * d (Y s w)| ≤ 1 := by
    have h1 : |d (H w.1)| ≤ 1 := by
      rw [abs_of_nonneg (d_bounds _).1]
      exact (d_bounds _).2
    have h2 : |Real.tanh (Y s w) * d (Y s w)| ≤ 1 := by
      rw [abs_mul, abs_of_nonneg (d_bounds _).1]
      exact (mul_le_mul (Real.abs_tanh_lt_one _).le (d_bounds _).2 (d_bounds _).1 (by norm_num)).trans_eq
        (one_mul 1)
    rw [mul_assoc, abs_mul]
    exact (mul_le_mul h1 h2 (abs_nonneg _) (by norm_num)).trans_eq (one_mul 1)
  have hlast : |Real.tanh (H w.1) * d (Y s w)| ≤ 1 := by
    rw [abs_mul, abs_of_nonneg (d_bounds _).1]
    exact (mul_le_mul (Real.abs_tanh_lt_one _).le (d_bounds _).2 (d_bounds _).1 (by norm_num)).trans_eq
      (one_mul 1)
  calc
    _ ≤ |J' s| * |d (H w.1) * d (Y s w)| +
        2 * |J s| * |d (H w.1) * Real.tanh (Y s w) * d (Y s w)| * |Y' s w| +
        |Real.tanh (H w.1) * Real.tanh (Y s w)| +
        |s| * |Real.tanh (H w.1) * d (Y s w)| * |Y' s w| := by
      convert abs_sub_add_add_le (J' s * d (H w.1) * d (Y s w))
        (2 * J s * d (H w.1) * Real.tanh (Y s w) * d (Y s w) * Y' s w)
        (Real.tanh (H w.1) * Real.tanh (Y s w))
        (s * Real.tanh (H w.1) * d (Y s w) * Y' s w) using 1
      · rfl
      · simp only [abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
        ring
    _ ≤ (2 + 3 * r) * 1 + 2 * (2 * r) * 1 * |Y' s w| + 1 + r * 1 * |Y' s w| := by
      gcongr
      · exact J'_bound hs
      · exact d_pair_bound _ _
      · exact (J_bound s).trans (by linarith)
      · exact tanh_pair_bound _ _
    _ = _ := by ring

/-- The certificate's explicit expectation is the derivative of the executed limit away from zero. -/
theorem hasDerivAt_F {s : ℝ} (hs : s ≠ 0) : HasDerivAt F (F' s) s := by
  let δ := sigmaSq s / 2
  let r := |s| + 1
  let S := {t : ℝ | δ < sigmaSq t ∧ |t| < r}
  have hσ : 0 < sigmaSq s := residual_variance_pos hs
  have hδ : 0 < δ := half_pos hσ
  have hr : 0 ≤ r := by
    dsimp [r]
    positivity
  have hS : S ∈ 𝓝 s := by
    apply ((isOpen_lt continuous_const continuous_sigmaSq).inter
      (isOpen_lt continuous_abs continuous_const)).mem_nhds
    constructor
    · dsimp [δ]
      linarith [hσ]
    · dsimp [r]
      linarith
  let bound := fun w : ℝ × ℝ => 3 + 3 * r + 5 * r *
    (4 * |H w.1| + (10 + 4 * r * (2 + 3 * r)) / (2 * Real.sqrt δ) * |w.2|)
  have hb : Integrable bound columnLaw := by
    have hh : Integrable (fun w : ℝ × ℝ => |H w.1|) columnLaw :=
      (((memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable one_le_two).const_mul (Real.sqrt q)).abs.comp_fst γ
    have hz : Integrable (fun w : ℝ × ℝ => |w.2|) columnLaw :=
      ((memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable one_le_two).abs.comp_snd γ
    exact (integrable_const (3 + 3 * r)).add
      (((hh.const_mul 4).add (hz.const_mul _)).const_mul (5 * r))
  have hv (t : ℝ) : Continuous (outerValue t) := by
    unfold outerValue Y R
    fun_prop
  have hi (t : ℝ) : Integrable (outerValue t) columnLaw := by
    apply integrable_bounded (hv t).measurable.aestronglyMeasurable (B := |J t| + |t|)
    intro w
    calc
      _ ≤ |J t| * |d (H w.1) * d (Y t w)| + |t| * |Real.tanh (H w.1) * Real.tanh (Y t w)| := by
        simpa only [outerValue, mul_assoc, abs_mul] using abs_add_le (J t * (d (H w.1) * d (Y t w)))
          (t * (Real.tanh (H w.1) * Real.tanh (Y t w)))
      _ ≤ _ := by nlinarith [d_pair_bound (H w.1) (Y t w), tanh_pair_bound (H w.1) (Y t w),
        abs_nonneg (J t), abs_nonneg t]
  have hm : AEStronglyMeasurable (outerSlope s) columnLaw := by
    apply Measurable.aestronglyMeasurable
    unfold outerSlope Y' Y R
    fun_prop
  have hder := (hasDerivAt_integral_of_dominated_loc_of_deriv_le (F := outerValue) (F' := outerSlope)
    (bound := bound) hS (Eventually.of_forall fun t => (hi t).aestronglyMeasurable) (hi s) hm ?_ hb ?_).2
  · simpa only [← F_eq_outer, outerValue, outerSlope, F'] using hder
  · filter_upwards [] with w t ht
    rw [Real.norm_eq_abs]
    calc
      _ ≤ 3 + 3 * r + 5 * r * |Y' t w| := outerSlope_bound ht.2.le w
      _ ≤ bound w := by
        dsimp [bound]
        gcongr
        exact Y'_bound hδ ht.1.le ht.2.le w
  · filter_upwards [] with w t ht
    exact hasDerivAt_outerValue (hδ.trans ht.1) w

/-- Coarse exclusion and a positive slope certify a wide window containing the kernel prediction. -/
structure OrderOneWindow (a₀ a b c₀ c : ℝ) : Prop where
  a₀_le_one : a₀ ≤ 1
  kernel_lt_a : 3 / 2 < a
  a_lt_b : a < b
  c₀_pos : 0 < c₀
  c_pos : 0 < c
  coarse : ∀ s ∈ Icc a₀ a, F s ≤ 1 - c₀
  right : 1 < F b
  slope : ∀ s ∈ Ioo a b, c ≤ F' s

/-- A wide-window certificate gives a separated unique root, kernel margin, and measurable selectors. -/
theorem order_one_window_root_selector {a₀ a b c₀ c : ℝ} (w : OrderOneWindow a₀ a b c₀ c) :
    ∃ ηStar ∈ Ioo a b, programOutput 1 ηStar = 1 ∧
      (∀ η ∈ Icc a b, c * |η - ηStar| ≤ |programOutput 1 η - 1|) ∧
      (∀ η ∈ Icc a₀ a, c₀ ≤ |programOutput 1 η - 1|) ∧
      (∀ η ∈ Icc a₀ b, min c₀ (c * |η - ηStar|) ≤ |programOutput 1 η - 1|) ∧
      (∀ η ∈ Icc a₀ b, programOutput 1 η = 1 → η = ηStar) ∧
      (ηStar - 1 / K ≥ a - 3 / 2 ∧ 0 < a - 3 / 2) ∧
      1 / K ∈ Icc a₀ b ∧
      (HasDerivAt (fun η => programOutput 1 η) K 0 ∧ K * (1 / K) = 1) ∧
      (∃ eta : ∀ n, (Idx (tK 1 + 1) n → ℝ) → ℝ, (∀ n, Measurable (eta n)) ∧
        ∀ n Ws, IsArgminOn (executedLoss 1 n Ws) a₀ b (eta n Ws)) := by
  have ha₀ : a₀ ≤ a := by linarith [w.a₀_le_one, w.kernel_lt_a]
  have ha : 0 < a := by linarith [w.kernel_lt_a]
  have hleft : F a < 1 := lt_of_le_of_lt (w.coarse a ⟨ha₀, le_rfl⟩) (by linarith [w.c₀_pos])
  obtain ⟨ηStar, hStar, hroot, hsep, huniq⟩ := root_of_derivative_lower_bound
    w.a_lt_b w.c_pos continuous_F.continuousOn
    (fun s hs => hasDerivAt_F (ne_of_gt (ha.trans hs.1))) hleft w.right w.slope
  have hcoarse (η : ℝ) (hη : η ∈ Icc a₀ a) : c₀ ≤ |F η - 1| := by
    linarith [w.coarse η hη, neg_le_abs (F η - 1)]
  have hwide (η : ℝ) (hη : η ∈ Icc a₀ b) : min c₀ (c * |η - ηStar|) ≤ |F η - 1| := by
    rcases le_total η a with h | h
    · exact (min_le_left _ _).trans (hcoarse η ⟨hη.1, h⟩)
    · exact (min_le_right _ _).trans (hsep η ⟨h, hη.2⟩)
  have hwideuniq (η : ℝ) (hη : η ∈ Icc a₀ b) (heq : F η = 1) : η = ηStar := by
    rcases le_total η a with h | h
    · have hc := w.coarse η ⟨hη.1, h⟩
      rw [heq] at hc
      linarith [w.c₀_pos]
    · exact huniq η ⟨h, hη.2⟩ heq
  refine ⟨ηStar, hStar, ?_, ?_, ?_, ?_, ?_,
    ⟨kernel_margin hStar.1.le, sub_pos.mpr w.kernel_lt_a⟩, ?_, kernel_root,
    exists_measurable_argmin_selector_on 1 a₀ b (ha₀.trans w.a_lt_b.le)⟩
  · simpa only [programOutput_eq_F, mul_one] using hroot
  · simpa only [programOutput_eq_F, mul_one] using hsep
  · simpa only [programOutput_eq_F, mul_one] using hcoarse
  · simpa only [programOutput_eq_F, mul_one] using hwide
  · simpa only [programOutput_eq_F, mul_one] using hwideuniq
  · exact ⟨w.a₀_le_one.trans kernel_rate_bounds.1,
      kernel_rate_bounds.2.trans (w.kernel_lt_a.le.trans w.a_lt_b.le)⟩

/-- A unique exact root is the unique compact-window minimizer of squared loss. -/
theorem unique_root_squared_loss {f : ℝ → ℝ} {a b y ηStar : ℝ}
    (hStar : ηStar ∈ Icc a b) (hroot : f ηStar = y)
    (huniq : ∀ η ∈ Icc a b, f η = y → η = ηStar) :
    IsArgminOn (fun η => (f η - y) ^ 2 / 2) a b ηStar ∧
      (∀ η ∈ Icc a b, (f η - y) ^ 2 / 2 = (f ηStar - y) ^ 2 / 2 → η = ηStar) := by
  constructor
  · refine ⟨hStar, ?_⟩
    intro η _
    change (f ηStar - y) ^ 2 / 2 ≤ (f η - y) ^ 2 / 2
    rw [hroot]
    nlinarith [sq_nonneg (f η - y)]
  · intro η hη heq
    apply huniq η hη
    rw [hroot] at heq
    nlinarith [sq_nonneg (f η - y)]

-- Cloud glue obtains hmin and huniq from unique_root_squared_loss on [a₀, b] using the returned root and uniqueness.
-- The limiting and executed losses at T = t = y = 1 reduce definitionally to these local losses.
-- Cloud glue: exact tanh_argmin_transfer (T := 1) (t := 1) 1 a₀ b ηStar le_rfl eta hmin huniq harg

end TensorEngine.LearningRateTransfer.Instance

#print axioms TensorEngine.LearningRateTransfer.Instance.hasDerivAt_F
#print axioms TensorEngine.LearningRateTransfer.Instance.hasDerivAt_F_zero
#print axioms TensorEngine.LearningRateTransfer.Instance.F_eq_outer
#print axioms TensorEngine.LearningRateTransfer.Instance.order_one_window_root_selector
