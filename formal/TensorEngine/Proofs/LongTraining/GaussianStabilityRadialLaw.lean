/- Contiguity under a radial perturbation of the active Gaussian input column. -/
import TensorEngine.Proofs.LongTraining.GaussianStabilityInit
import TensorEngine.Proofs.ActLower.Gaussian
import Mathlib.MeasureTheory.Integral.Pi
import Mathlib.MeasureTheory.Measure.WithDensity

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section
namespace TensorEngine.LongTraining

def radialScale (α : ℝ) {n : ℕ} (θ : GaussianNetwork n) : GaussianNetwork n :=
  ((fun i => ![α * θ.1 i 0, θ.1 i 1]), θ.2)

def radialLikelihood (α x : ℝ) : ℝ :=
  α⁻¹ * Real.exp (-(((α ^ 2)⁻¹ - 1) / 2 * x ^ 2))

lemma radialLikelihood_nonneg {α : ℝ} (hα : 0 < α) (x : ℝ) : 0 ≤ radialLikelihood α x := by
  unfold radialLikelihood
  positivity

@[fun_prop] lemma radialLikelihood_measurable (α : ℝ) : Measurable (radialLikelihood α) := by
  unfold radialLikelihood
  fun_prop

lemma radialLikelihood_integrable {α : ℝ} (hα : 0 < α) (hα1 : α ≤ 1) :
    Integrable (radialLikelihood α) (gaussianReal 0 1) := by
  refine Integrable.of_bound (radialLikelihood_measurable α).aestronglyMeasurable α⁻¹
    (Filter.Eventually.of_forall fun x => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (radialLikelihood_nonneg hα x)]
  apply mul_le_of_le_one_right (inv_nonneg.mpr hα.le)
  apply Real.exp_le_one_iff.mpr
  have hs : (α ^ 2)⁻¹ ≥ 1 := (one_le_inv₀ (sq_pos_of_pos hα)).mpr (by nlinarith)
  exact neg_nonpos.mpr (mul_nonneg (div_nonneg (sub_nonneg.mpr hs) (by norm_num)) (sq_nonneg x))

lemma gaussian_radial_pdf {α : ℝ} (hα : 0 < α) (x : ℝ) :
    gaussianPDFReal 0 1 x * radialLikelihood α x =
      gaussianPDFReal 0 (.mk (α ^ 2) (sq_nonneg α)) x := by
  have hs : Real.sqrt (2 * Real.pi * α ^ 2) = Real.sqrt (2 * Real.pi) * α := by
    rw [Real.sqrt_mul (by positivity), Real.sqrt_sq_eq_abs, abs_of_pos hα]
  simp only [gaussianPDFReal, NNReal.coe_one, mul_one, sub_zero, NNReal.coe_mk,
    radialLikelihood, hs]
  rw [mul_mul_mul_comm, ← Real.exp_add, mul_inv_rev]
  have he : -x ^ 2 / 2 + -(((α ^ 2)⁻¹ - 1) / 2 * x ^ 2) = -x ^ 2 / (2 * α ^ 2) := by
    field_simp
    ring
  rw [he]
  ring

lemma gaussian_radial_density {α : ℝ} (hα : 0 < α) :
    (gaussianReal 0 1).map (fun x : ℝ => α * x) =
      (gaussianReal 0 1).withDensity (fun x => ENNReal.ofReal (radialLikelihood α x)) := by
  rw [gaussianReal_map_const_mul]
  simp only [mul_zero, mul_one]
  rw [gaussianReal_of_var_ne_zero 0 (by
      intro h
      have hc := congrArg (fun z : NNReal => (z : ℝ)) h
      exact (sq_pos_of_pos hα).ne' hc),
    gaussianReal_of_var_ne_zero 0 (by norm_num : (1 : NNReal) ≠ 0),
    ← withDensity_mul _ (measurable_gaussianPDF 0 1) ((radialLikelihood_measurable α).ennreal_ofReal)]
  congr 1
  funext x
  simp only [Pi.mul_apply, gaussianPDF]
  rw [← ENNReal.ofReal_mul (gaussianPDFReal_nonneg 0 1 x),
    gaussian_radial_pdf hα]

lemma radialLikelihood_sq_integrable {α : ℝ} (hα : 0 < α) (hα1 : α ≤ 1) :
    Integrable (fun x => radialLikelihood α x ^ 2) (gaussianReal 0 1) := by
  refine Integrable.of_bound (by unfold radialLikelihood; fun_prop) (α⁻¹ ^ 2)
    (Filter.Eventually.of_forall fun x => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
  have hs : (α ^ 2)⁻¹ ≥ 1 := (one_le_inv₀ (sq_pos_of_pos hα)).mpr (by nlinarith)
  have he : Real.exp (-(((α ^ 2)⁻¹ - 1) / 2 * x ^ 2)) ≤ 1 := by
    apply Real.exp_le_one_iff.mpr
    exact neg_nonpos.mpr (mul_nonneg (div_nonneg (sub_nonneg.mpr hs) (by norm_num)) (sq_nonneg x))
  dsimp [radialLikelihood]
  exact pow_le_pow_left₀ (by positivity)
    (mul_le_of_le_one_right (inv_nonneg.mpr hα.le) he) 2

lemma radialLikelihood_sq_integral {α : ℝ} (hα : 0 < α) (hα1 : α ≤ 1) :
    ∫ x, radialLikelihood α x ^ 2 ∂(gaussianReal 0 1) =
      (α * Real.sqrt (2 - α ^ 2))⁻¹ := by
  have hs : (α ^ 2)⁻¹ ≥ 1 := (one_le_inv₀ (sq_pos_of_pos hα)).mpr (by nlinarith)
  have heq : (fun x => radialLikelihood α x ^ 2) =
      fun x => α⁻¹ ^ 2 * Real.exp (-(((α ^ 2)⁻¹ - 1) * x ^ 2)) := by
    funext x
    rw [radialLikelihood, mul_pow, ← Real.exp_nat_mul]
    congr 1
    congr 1
    ring
  rw [heq, integral_const_mul, ActLower.integral_exp_neg_mul_sq 1 (by linarith)]
  have hden : 1 + 2 * ((α ^ 2)⁻¹ - 1) * (1 : NNReal) = (2 - α ^ 2) / α ^ 2 := by
    push_cast
    field_simp
    ring
  rw [hden, Real.sqrt_div, Real.sqrt_sq_eq_abs, abs_of_pos hα]
  have hsqrt : Real.sqrt (2 - α ^ 2) ≠ 0 := Real.sqrt_ne_zero'.mpr (by nlinarith)
  field_simp
  all_goals nlinarith

lemma pi_density_of_integrable {ι Ω : Type*} [Fintype ι] [MeasurableSpace Ω]
    (μ ν : ι → Measure Ω) [∀ i, SigmaFinite (μ i)] [∀ i, SigmaFinite (ν i)]
    (f : ι → Ω → ℝ) (hf : ∀ i, Integrable (f i) (μ i)) (hf0 : ∀ i x, 0 ≤ f i x)
    (hν : ∀ i, ν i = (μ i).withDensity (fun x => ENNReal.ofReal (f i x))) :
    Measure.pi ν = (Measure.pi μ).withDensity (fun x => ENNReal.ofReal (∏ i, f i (x i))) := by
  apply Measure.pi_eq
  intro s hs
  have hi := (Integrable.fintype_prod hf).integrableOn (s := Set.univ.pi s)
  rw [withDensity_apply _ (MeasurableSet.univ_pi hs),
    ← ofReal_integral_eq_lintegral_ofReal hi (Filter.Eventually.of_forall fun x =>
      Finset.prod_nonneg fun i _ => hf0 i (x i))]
  rw [Measure.restrict_pi_pi, integral_fintype_prod_eq_prod]
  rw [ENNReal.ofReal_prod_of_nonneg (fun i _ => integral_nonneg fun x => hf0 i x)]
  apply Finset.prod_congr rfl
  intro i _
  rw [hν i, withDensity_apply _ (hs i)]
  exact ofReal_integral_eq_lintegral_ofReal (hf i).integrableOn
    (Filter.Eventually.of_forall fun x => hf0 i x)

lemma pi_map_density {ι Ω : Type*} [Fintype ι] [MeasurableSpace Ω]
    (μ : ι → Measure Ω) [∀ i, IsProbabilityMeasure (μ i)]
    (g : ι → Ω → Ω) (hg : ∀ i, Measurable (g i))
    (f : ι → Ω → ℝ) (hf : ∀ i, Integrable (f i) (μ i)) (hf0 : ∀ i x, 0 ≤ f i x)
    (hmap : ∀ i, (μ i).map (g i) = (μ i).withDensity (fun x => ENNReal.ofReal (f i x))) :
    (Measure.pi μ).map (fun x i => g i (x i)) =
      (Measure.pi μ).withDensity (fun x => ENNReal.ofReal (∏ i, f i (x i))) := by
  rw [Measure.pi_map_pi (fun i => (hg i).aemeasurable)]
  exact pi_density_of_integrable μ (fun i => (μ i).map (g i)) f hf hf0 hmap

lemma radial_row_density {α : ℝ} (hα : 0 < α) (hα1 : α ≤ 1) :
    (Programs.stdPi 2).map (fun x : Fin 2 → ℝ => ![α * x 0, x 1]) =
      (Programs.stdPi 2).withDensity (fun x => ENNReal.ofReal (radialLikelihood α (x 0))) := by
  let g : Fin 2 → ℝ → ℝ := fun j x => if j = 0 then α * x else x
  let f : Fin 2 → ℝ → ℝ := fun j x => if j = 0 then radialLikelihood α x else 1
  have h := pi_map_density (fun _ : Fin 2 => gaussianReal 0 1) g
    (fun j => by fin_cases j <;> dsimp [g] <;> fun_prop) f
    (fun j => by
      fin_cases j
      · exact radialLikelihood_integrable hα hα1
      · exact integrable_const 1)
    (fun j x => by fin_cases j; exact radialLikelihood_nonneg hα x; exact zero_le_one)
    (fun j => by
      fin_cases j
      · exact gaussian_radial_density hα
      · simp [g, f])
  convert h using 1
  · congr 1
    funext x j
    fin_cases j <;> simp [g]
  · congr 1
    funext x
    simp [f]

lemma radial_input_density {α : ℝ} (hα : 0 < α) (hα1 : α ≤ 1) (n : ℕ) :
    (Limits.weightLaw n 2).map (fun U : Fin n → Fin 2 → ℝ => fun i => ![α * U i 0, U i 1]) =
      (Limits.weightLaw n 2).withDensity
        (fun U => ENNReal.ofReal (∏ i, radialLikelihood α (U i 0))) := by
  apply pi_map_density
    (fun _ : Fin n => Programs.stdPi 2) (fun _ x => ![α * x 0, x 1])
    (fun _ => by fun_prop) (fun _ x => radialLikelihood α (x 0))
  · intro i
    exact integrable_comp_eval (radialLikelihood_integrable hα hα1)
  · intro i x
    exact radialLikelihood_nonneg hα _
  · intro i
    exact radial_row_density hα hα1

lemma radial_network_density {α : ℝ} (hα : 0 < α) (hα1 : α ≤ 1) (n : ℕ) :
    (Programs.GenX.netLawD 2 n).map (radialScale α) =
      (Programs.GenX.netLawD 2 n).withDensity
        (fun θ => ENNReal.ofReal (∏ i, radialLikelihood α (θ.1 i 0))) := by
  unfold Programs.GenX.netLawD
  change ((Limits.weightLaw n 2).prod ((Limits.weightLaw n n).prod (Programs.stdPi n))).map
    (Prod.map (fun U : Fin n → Fin 2 → ℝ => fun i => ![α * U i 0, U i 1]) id) = _
  rw [← Measure.map_prod_map _ _ (by fun_prop) measurable_id, Measure.map_id,
    radial_input_density hα hα1, prod_withDensity_left]
  fun_prop

lemma radial_network_likelihood_sq_integrable {α : ℝ} (hα : 0 < α) (hα1 : α ≤ 1) (n : ℕ) :
    Integrable (fun θ : GaussianNetwork n => (∏ i, radialLikelihood α (θ.1 i 0)) ^ 2)
      (Programs.GenX.netLawD 2 n) := by
  have hrow : Integrable (fun x : Fin 2 → ℝ => radialLikelihood α (x 0) ^ 2)
      (Programs.stdPi 2) := integrable_comp_eval (i := (0 : Fin 2))
        (f := fun x => radialLikelihood α x ^ 2) (μ := fun _ => gaussianReal 0 1)
        (radialLikelihood_sq_integrable hα hα1)
  have hi := (Integrable.fintype_prod (fun _ : Fin n => hrow)).comp_fst
    ((Limits.weightLaw n n).prod (Programs.stdPi n))
  simpa only [Programs.GenX.netLawD, Limits.weightLaw, Programs.stdPi, ← Finset.prod_pow] using hi

lemma radial_network_likelihood_sq_integral {α : ℝ} (hα : 0 < α) (hα1 : α ≤ 1) (n : ℕ) :
    (∫ θ : GaussianNetwork n, (∏ i, radialLikelihood α (θ.1 i 0)) ^ 2
      ∂(Programs.GenX.netLawD 2 n)) = (α * Real.sqrt (2 - α ^ 2))⁻¹ ^ n := by
  unfold Programs.GenX.netLawD
  rw [integral_fun_fst (fun U : Fin n → Fin 2 → ℝ => (∏ i, radialLikelihood α (U i 0)) ^ 2)]
  simp only [probReal_univ, one_smul]
  simp_rw [← Finset.prod_pow]
  rw [show Limits.weightLaw n 2 = Measure.pi (fun _ : Fin n => Programs.stdPi 2) from rfl,
    integral_fintype_prod_eq_pow (fun x : Fin 2 → ℝ => radialLikelihood α (x 0) ^ 2)]
  have hrow : (∫ x : Fin 2 → ℝ, radialLikelihood α (x 0) ^ 2 ∂(Programs.stdPi 2)) =
      ∫ x, radialLikelihood α x ^ 2 ∂(gaussianReal 0 1) :=
    integral_comp_eval (i := (0 : Fin 2)) (f := fun x => radialLikelihood α x ^ 2)
      (μ := fun _ => gaussianReal 0 1) (by fun_prop)
  rw [hrow, radialLikelihood_sq_integral hα hα1]
  simp only [Fintype.card_fin]

lemma density_event_cauchy_schwarz {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ] {L : Ω → ℝ} (hL : Measurable L)
    (hL0 : ∀ x, 0 ≤ L x) (hL2 : Integrable (fun x => L x ^ 2) μ)
    {E : Set Ω} (hE : MeasurableSet E) :
    (μ.withDensity (fun x => ENNReal.ofReal (L x))).real E ≤
      Real.sqrt (μ.real E) * Real.sqrt (∫ x, L x ^ 2 ∂μ) := by
  have hLp : MemLp L 2 μ := (memLp_two_iff_integrable_sq hL.aestronglyMeasurable).mpr hL2
  have hI := hLp.integrable (by norm_num : (1 : ENNReal) ≤ 2)
  have hcs := integral_mul_le_Lp_mul_Lq_of_nonneg Real.HolderConjugate.two_two
    (μ := μ) (f := E.indicator fun _ => (1 : ℝ)) (g := L)
    (Filter.Eventually.of_forall fun x => Set.indicator_nonneg (fun _ _ => zero_le_one) _)
    (Filter.Eventually.of_forall hL0)
    (by simpa using (memLp_const (1 : ℝ) (μ := μ) (p := 2)).indicator hE)
    (by simpa using hLp)
  have hleft : (∫ x, (E.indicator fun _ => (1 : ℝ)) x * L x ∂μ) = ∫ x in E, L x ∂μ := by
    rw [← integral_indicator hE]
    apply integral_congr_ae
    filter_upwards with x
    by_cases hx : x ∈ E <;> simp [hx]
  have hone : (∫ x, (E.indicator fun _ => (1 : ℝ)) x ^ (2 : ℝ) ∂μ) = μ.real E := by
    rw [show (fun x => (E.indicator fun _ => (1 : ℝ)) x ^ (2 : ℝ)) =
      E.indicator (fun _ => (1 : ℝ)) by
        funext x
        by_cases hx : x ∈ E <;> simp [hx]]
    rw [integral_indicator hE, setIntegral_const, smul_eq_mul, mul_one]
  rw [hleft, hone] at hcs
  simp only [Real.rpow_two, ← Real.sqrt_eq_rpow] at hcs
  rw [measureReal_def, withDensity_apply _ hE,
    ← ofReal_integral_eq_lintegral_ofReal hI.integrableOn (Filter.Eventually.of_forall hL0),
    ENNReal.toReal_ofReal (integral_nonneg hL0)]
  exact hcs

theorem radial_network_event_bound {α : ℝ} (hα : 0 < α) (hα1 : α ≤ 1) (n : ℕ)
    (E : Set (GaussianNetwork n)) (hE : MeasurableSet E) :
    (Programs.GenX.netLawD 2 n).real ((radialScale α) ⁻¹' E) ≤
      Real.sqrt ((Programs.GenX.netLawD 2 n).real E) *
        Real.sqrt ((α * Real.sqrt (2 - α ^ 2))⁻¹ ^ n) := by
  rw [measureReal_def, ← Measure.map_apply (by unfold radialScale; fun_prop) hE,
    radial_network_density hα hα1, ← measureReal_def]
  have h := density_event_cauchy_schwarz (Programs.GenX.netLawD 2 n)
    (L := fun θ => ∏ i, radialLikelihood α (θ.1 i 0)) (by fun_prop)
    (fun θ => Finset.prod_nonneg fun i _ => radialLikelihood_nonneg hα _)
    (radial_network_likelihood_sq_integrable hα hα1 n) hE
  rw [radial_network_likelihood_sq_integral hα hα1 n] at h
  exact h

lemma radial_likelihood_power_bound {a : ℝ} (ha : 0 ≤ a) {n : ℕ} (hn : 0 < n)
    (hsmall : a / Real.sqrt n ≤ 1 / 4) :
    ((1 - a / Real.sqrt n) * Real.sqrt (2 - (1 - a / Real.sqrt n) ^ 2))⁻¹ ^ n ≤
      Real.exp (8 * a ^ 2) := by
  let z := a / Real.sqrt n
  have hz : 0 ≤ z := div_nonneg ha (Real.sqrt_nonneg _)
  have hz1 : z ≤ 1 / 4 := hsmall
  let D := (1 - z) * Real.sqrt (2 - (1 - z) ^ 2)
  have hα : 0 < 1 - z := by linarith
  have harg : 0 < 2 - (1 - z) ^ 2 := by nlinarith
  have hD : 0 < D := mul_pos hα (Real.sqrt_pos.mpr harg)
  have hDsq : D ^ 2 = 1 - (2 * z - z ^ 2) ^ 2 := by
    dsimp [D]
    rw [mul_pow, Real.sq_sqrt harg.le]
    ring
  have hx : 0 ≤ 2 * z - z ^ 2 := by nlinarith
  have hx1 : 2 * z - z ^ 2 ≤ 2 * z := by nlinarith
  have hx2 : (2 * z - z ^ 2) ^ 2 ≤ 4 * z ^ 2 := by nlinarith
  have hD1 : D ≤ 1 := by nlinarith [sq_nonneg (2 * z - z ^ 2)]
  have hDhalf : 1 / 2 ≤ D := by nlinarith
  have hDnear : 1 - 4 * z ^ 2 ≤ D := by nlinarith
  have hinv : D⁻¹ ≤ 1 + 8 * z ^ 2 := by
    rw [← one_div]
    apply (div_le_iff₀ hD).mpr
    nlinarith
  have hbase : D⁻¹ ≤ Real.exp (8 * z ^ 2) :=
    hinv.trans (by simpa [add_comm] using Real.add_one_le_exp (8 * z ^ 2))
  have hp := pow_le_pow_left₀ (inv_nonneg.mpr hD.le) hbase n
  rw [← Real.exp_nat_mul] at hp
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hn)
  have hsz : Real.sqrt (n : ℝ) ^ 2 = n := Real.sq_sqrt (Nat.cast_nonneg n)
  have heq : (n : ℝ) * (8 * z ^ 2) = 8 * a ^ 2 := by
    dsimp [z]
    rw [div_pow, hsz]
    field_simp
  rw [heq] at hp
  exact hp

/-- Events whose Gaussian probability vanishes still have vanishing probability
    after an O(n^{-1/2}) radial shrink of the active input column. -/
theorem radialScale_contiguous {a : ℝ} (ha : 0 < a)
    (E : ∀ n, Set (GaussianNetwork n)) (hE : ∀ n, MeasurableSet (E n))
    (hzero : Tendsto (fun n => Programs.GenX.netLawD 2 n (E n)) atTop (𝓝 0)) :
    Tendsto (fun n => Programs.GenX.netLawD 2 n
      ((radialScale (1 - a / Real.sqrt n)) ⁻¹' E n)) atTop (𝓝 0) := by
  have hsmall : Tendsto (fun n : ℕ => a / Real.sqrt n) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop)
  have hevent : ∀ᶠ n : ℕ in atTop, a / Real.sqrt n ≤ 1 / 4 :=
    hsmall.eventually (ge_mem_nhds (by norm_num : (0 : ℝ) < 1 / 4))
  have hreal : Tendsto (fun n => (Programs.GenX.netLawD 2 n).real (E n)) atTop (𝓝 0) :=
    (ENNReal.tendsto_toReal_zero_iff (fun n => measure_ne_top _ _)).mpr hzero
  apply (ENNReal.tendsto_toReal_zero_iff (fun n => measure_ne_top _ _)).mp
  have hbound := hreal.sqrt.mul_const (Real.sqrt (Real.exp (8 * a ^ 2)))
  simp only [Real.sqrt_zero, zero_mul] at hbound
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hbound
    (Filter.Eventually.of_forall fun n => ENNReal.toReal_nonneg)
  filter_upwards [hevent, eventually_gt_atTop 0] with n hnsmall hn
  have hnonneg : 0 ≤ a / Real.sqrt n := by positivity
  have hα : 0 < 1 - a / Real.sqrt n := by linarith
  have hb := radial_network_event_bound hα (by linarith) n (E n) (hE n)
  exact hb.trans (mul_le_mul_of_nonneg_left
    (Real.sqrt_le_sqrt (radial_likelihood_power_bound ha.le hn hnsmall))
    (Real.sqrt_nonneg _))

#print axioms radialScale_contiguous

#print axioms radial_network_event_bound

end TensorEngine.LongTraining
