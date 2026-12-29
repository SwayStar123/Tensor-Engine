import TensorEngine.Proofs.LearningRateTransfer.Instance.OneStep.Stein

/-! One-step tanh instance: Gaussian Stein identity, F = s·A, evenness and the coefficient-to-increment reduction. -/

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

lemma integrable_gaussian_density {f : ℝ → ℝ} (hf : Integrable f γ) :
    Integrable (fun x => gaussianPDFReal 0 1 x * f x) := by
  rw [γ, gaussianReal_of_var_ne_zero 0 (by norm_num : (1 : NNReal) ≠ 0)] at hf
  have hi := (integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF 0 1)
    (Filter.Eventually.of_forall fun _ => gaussianPDF_lt_top)).mp hf
  simpa only [toReal_gaussianPDF, smul_eq_mul] using hi

lemma gaussian_density_deriv (x : ℝ) :
    HasDerivAt (gaussianPDFReal 0 1) (-x * gaussianPDFReal 0 1 x) x := by
  have hp : gaussianPDFReal 0 1 =
      (fun y : ℝ => (Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-y ^ 2 / 2)) := by
    funext y
    simp only [gaussianPDFReal, NNReal.coe_one, sub_zero, mul_one]
  simp only [hp]
  have hd := (((((hasDerivAt_id x).pow 2).neg.div_const 2).exp).const_mul
    (Real.sqrt (2 * Real.pi))⁻¹)
  convert hd using 1 <;> try simp only [Pi.neg_apply, Pi.pow_apply, id_eq,
    Nat.cast_ofNat, Nat.reduceSub, pow_one, mul_one]
  all_goals ring

/-- Gaussian integration by parts for an affine tanh argument. -/
theorem gaussian_stein_tanh (a b : ℝ) :
    (∫ v : ℝ, v * Real.tanh (a + b * v) ∂γ) = b * ∫ v : ℝ, d (a + b * v) ∂γ := by
  have hc : Continuous (fun v : ℝ => a + b * v) := continuous_const.add (continuous_const.mul continuous_id)
  have hf : Integrable (fun v : ℝ => Real.tanh (a + b * v)) γ :=
    integrable_bounded (continuous_tanh'.comp hc).measurable.aestronglyMeasurable
      (fun v => (Real.abs_tanh_lt_one _).le)
  have hd : Integrable (fun v : ℝ => d (a + b * v)) γ :=
    integrable_bounded (B := 1) (continuous_d.comp hc).measurable.aestronglyMeasurable
      (fun v => (abs_of_nonneg (d_bounds _).1).trans_le (d_bounds _).2)
  have hxf : Integrable (fun v : ℝ => v * Real.tanh (a + b * v)) γ :=
    ((memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable one_le_two).mul_bdd
      (continuous_tanh'.comp hc).measurable.aestronglyMeasurable
      (Filter.Eventually.of_forall fun v => (Real.abs_tanh_lt_one _).le)
  have hφ : ∀ x : ℝ, HasDerivAt (fun v : ℝ => Real.tanh (a + b * v)) (b * d (a + b * x)) x := by
    intro x
    convert (hasDerivAt_tanh' (a + b * x)).comp x
      (((hasDerivAt_id x).const_mul b).const_add a) using 1
    · funext v
      rfl
    · simp only [d]
      ring
  have huv' : Integrable (fun x : ℝ => gaussianPDFReal 0 1 x * (b * d (a + b * x))) :=
    integrable_gaussian_density (hd.const_mul b)
  have hu'v : Integrable (fun x : ℝ => (-x * gaussianPDFReal 0 1 x) * Real.tanh (a + b * x)) := by
    convert (integrable_gaussian_density hxf).neg using 1
    funext x
    dsimp only [Pi.neg_apply]
    ring
  have hibp := integral_mul_deriv_eq_deriv_mul_of_integrable
    (u := gaussianPDFReal 0 1) (u' := fun x => -x * gaussianPDFReal 0 1 x)
    (v := fun x => Real.tanh (a + b * x)) (v' := fun x => b * d (a + b * x))
    (fun x _ => gaussian_density_deriv x) (fun x _ => hφ x)
    huv' hu'v (integrable_gaussian_density hf)
  have hleft : (∫ x : ℝ, gaussianPDFReal 0 1 x * (b * d (a + b * x))) =
      b * ∫ x : ℝ, gaussianPDFReal 0 1 x * d (a + b * x) := by
    rw [← integral_const_mul]
    congr 1
    funext x
    ring
  have hright : -(∫ x : ℝ, (-x * gaussianPDFReal 0 1 x) * Real.tanh (a + b * x)) =
      ∫ x : ℝ, gaussianPDFReal 0 1 x * (x * Real.tanh (a + b * x)) := by
    rw [← integral_neg]
    congr 1
    funext x
    ring
  change (∫ x : ℝ, gaussianPDFReal 0 1 x * (b * d (a + b * x))) =
    -(∫ x : ℝ, (-x * gaussianPDFReal 0 1 x) * Real.tanh (a + b * x)) at hibp
  rw [hleft, hright] at hibp
  rw [integral_gaussianReal_eq_integral_smul (by norm_num : (1 : NNReal) ≠ 0),
    integral_gaussianReal_eq_integral_smul (by norm_num : (1 : NNReal) ≠ 0)]
  simp only [smul_eq_mul]
  exact hibp.symm

lemma Hplus_zero (w : (ℝ × ℝ) × ℝ) : Hplus 0 w = H w.1.1 := by
  have hsigma : Q 0 - C 0 ^ 2 / q = 0 := by
    rw [Q_zero, C_zero]
    field_simp [q_pos.ne']
    ring
  simp only [Hplus, J, zero_mul, add_zero]
  unfold G
  rw [hsigma, C_zero]
  simp [q_pos.ne']

lemma A_zero : A 0 = K := by
  have hd : (∫ w : (ℝ × ℝ) × ℝ, d (H w.1.1) ^ 2 ∂rowLaw) = beta := by
    rw [integral_fun_fst (μ := γ.prod γ) (ν := γ) (fun w : ℝ × ℝ => d (H w.1) ^ 2)]
    simp only [probReal_univ, one_smul]
    rw [integral_fun_fst (μ := γ) (ν := γ) (fun z : ℝ => d (H z) ^ 2)]
    simp [beta]
  have ht : (∫ w : (ℝ × ℝ) × ℝ, Real.tanh (H w.1.1) ^ 2 ∂rowLaw) = chi := by
    rw [integral_fun_fst (μ := γ.prod γ) (ν := γ) (fun w : ℝ × ℝ => Real.tanh (H w.1) ^ 2)]
    simp only [probReal_univ, one_smul]
    rw [integral_fun_fst (μ := γ) (ν := γ) (fun z : ℝ => Real.tanh (H z) ^ 2)]
    simp [chi]
  simp only [A, C_zero, D_zero, Hplus_zero, ← sq]
  rw [hd, ht]
  dsimp [K]
  ring

/-- The Stein factorization F(s) = s A(s) of the one-step output law. -/
theorem F_factor (s : ℝ) : F s = s * A s := by
  have ho := (integrable_rowC s).const_mul s
  have hv : Integrable (fun w : (ℝ × ℝ) × ℝ => w.2 * Real.tanh (Hplus s w)) rowLaw := by
    convert (integrable_F s).sub ho using 1
    funext w
    dsimp only [Pi.sub_apply]
    ring
  have hpoint : ∀ w : ℝ × ℝ,
      (∫ v : ℝ, v * Real.tanh (Hplus s (w, v)) ∂γ) =
        J s * (∫ v : ℝ, d (H w.1) * d (Hplus s (w, v)) ∂γ) := by
    intro w
    have he : ∀ v : ℝ, Hplus s (w, v) = G s w + (J s * d (H w.1)) * v := by
      intro v
      dsimp [Hplus]
      ring
    simp_rw [he]
    rw [gaussian_stein_tanh, integral_const_mul]
    ring
  have he : (∫ w : (ℝ × ℝ) × ℝ, w.2 * Real.tanh (Hplus s w) ∂rowLaw) = J s * rowD s := by
    rw [integral_prod _ hv, rowD, integral_prod _ (integrable_rowD s), ← integral_const_mul]
    exact integral_congr_ae (Filter.Eventually.of_forall hpoint)
  calc
    F s = (∫ w : (ℝ × ℝ) × ℝ, w.2 * Real.tanh (Hplus s w) ∂rowLaw) + s * rowC s := by
      rw [rowC, ← integral_const_mul, ← integral_add hv ho]
      unfold F
      congr 1
      funext w
      ring
    _ = s * A s := by
      rw [he]
      dsimp [J, A, rowD, rowC]
      ring

lemma gamma_reflection : MeasurePreserving (fun z : ℝ => -z) γ γ := by
  refine ⟨measurable_neg, ?_⟩
  simpa only [neg_zero] using (gaussianReal_map_neg (μ := 0) (v := 1))

lemma column_reflection (f : ℝ × ℝ → ℝ) :
    (∫ w, f (w.1, -w.2) ∂columnLaw) = ∫ w, f w ∂columnLaw :=
  ((MeasurePreserving.id γ).prod gamma_reflection).integral_comp
    (MeasurableEmbedding.id.prodMap measurableEmbedding_neg) f

lemma u_neg (s : ℝ) (w : ℝ × ℝ) : u (-s) w = u s (w.1, -w.2) := by
  dsimp [u]
  ring

lemma C_even (s : ℝ) : C (-s) = C s := by
  unfold C
  rw [← column_reflection (fun w => Real.tanh w.1 * X s w)]
  apply integral_congr_ae
  exact Filter.Eventually.of_forall fun w => by simp only [X, u_neg]

lemma Q_even (s : ℝ) : Q (-s) = Q s := by
  unfold Q
  rw [← column_reflection (fun w => X s w ^ 2)]
  apply integral_congr_ae
  exact Filter.Eventually.of_forall fun w => by simp only [X, u_neg]

lemma D_even (s : ℝ) : D (-s) = D s := by
  unfold D
  rw [← column_reflection (fun w => d w.1 * d (u s w))]
  apply integral_congr_ae
  exact Filter.Eventually.of_forall fun w => by simp only [u_neg]

/-- The coefficient-to-increment reduction: a 20-Lipschitz coefficient `B` makes `s B s` affine up to `40 R`. -/
lemma coefficient_increment {B : ℝ → ℝ} {R : ℝ} (hR : 0 ≤ R)
    (hLip : ∀ s ∈ Set.Icc 0 R, ∀ t ∈ Set.Icc 0 R, |B s - B t| ≤ 20 * |s - t|)
    {s t : ℝ} (hs : s ∈ Set.Icc 0 R) (ht : t ∈ Set.Icc 0 R) (hst : s ≤ t) :
    |t * B t - s * B s - B 0 * (t - s)| ≤ 40 * R * (t - s) := by
  have h0 : (0 : ℝ) ∈ Set.Icc 0 R := ⟨le_rfl, hR⟩
  have hT := abs_le.mp (hLip t ht 0 h0)
  have hTS := abs_le.mp (hLip t ht s hs)
  rw [sub_zero, abs_of_nonneg ht.1] at hT
  rw [abs_of_nonneg (sub_nonneg.mpr hst)] at hTS
  have he : t * B t - s * B s - B 0 * (t - s) =
      (t - s) * (B t - B 0) + s * (B t - B s) := by ring
  rw [he]
  apply abs_le.mpr
  have h1 := mul_le_mul_of_nonneg_left hT.1 (sub_nonneg.mpr hst)
  have h2 := mul_le_mul_of_nonneg_left hT.2 (sub_nonneg.mpr hst)
  have h3 := mul_le_mul_of_nonneg_left hTS.1 hs.1
  have h4 := mul_le_mul_of_nonneg_left hTS.2 hs.1
  constructor <;> nlinarith [mul_nonneg (sub_nonneg.mpr ht.2) (sub_nonneg.mpr hst),
    mul_nonneg (sub_nonneg.mpr hs.2) (sub_nonneg.mpr hst)]

end TensorEngine.LearningRateTransfer.Instance
