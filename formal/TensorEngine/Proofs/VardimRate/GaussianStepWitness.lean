/- A step-gate witness of the Borel VarDim theorem with TP1's Gaussian input vectors (gaps G5a, G9; target (a)).

   Two input coordinates of two classes (class true holds coordinate 0, class false coordinate 1), mean (1, 2), the
   singular loading [[1, 1], [1, 1]]: `classMean` and `classLoading` mask each class to its own coordinate. One
   fresh matrix maps the class-true input row through the step 1{u₀ > 1} (Borel, bounded, not continuous) to the
   class-false G-var g = ξ₂/√2 (E 1{1 + ξ₀ > 1} = 1/2). The tested class-false average of
   u₀ + u₁ + 1{g > 1} reads both inputs and the G-var, and converges (rate (min n)⁻ˢ, every s, and almost surely
   along the widths (m + 1, (m + 1)²)) to E ψ(Z^false) = 0 + 2 + (1 − Φ(√2)), evaluated from `limitRow`. -/
import TensorEngine.Proofs.VardimRate.BorelInitial
import TensorEngine.Proofs.VardimRate.BorelWitness

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Matrix

noncomputable section

namespace TensorEngine.VardimRate

open Programs VardimReal Programs.Measurable

/-- Class true reads coordinate 0 and class false coordinate 1; the loading is singular. -/
abbrev gaussStepInputs : GaussianInputs Bool where
  d := 2
  cls := ![true, false]
  mean := ![1, 2]
  loading := !![1, 1; 1, 1]

/-- One matrix from the class-true input row to a class-false G-var. -/
abbrev gaussStepSpec : Spec Bool where
  M := 1
  source := ![true]
  target := ![false]
  mat := fun _ => 0
  tr := fun _ => false
  σ := fun _ => 1
  φ := fun _ _ _ => 0
  ψ := fun _ _ _ => 0
  momentClass := fun _ => false

/-- The step 1{u₀ > 1} of the first input coordinate. -/
def gaussStepGate (k : ℕ) (u : Fin (gaussStepInputs.d + k) → ℝ) : ℝ :=
  if 1 < u ⟨0, by simp⟩ then 1 else 0

/-- The test u₀ + u₁ + 1{g > 1}: both input coordinates and the G-var. -/
def gaussStepTest (u : Fin (gaussStepInputs.d + 1) → ℝ) : ℝ :=
  u ⟨0, by simp⟩ + u ⟨1, by simp⟩ +
    if 1 < u ⟨2, by simp⟩ then 1 else 0

abbrev gaussEnc := gaussStepInputs.encoded gaussStepSpec gaussStepGate

local notation "R" => Forward.refFactor gaussEnc 3

lemma gaussEnc_mat_ne {a b : ℕ} (ha : a < 3) (hb : b < 3) (h : a ≠ b) : gaussEnc.mat a ≠ gaussEnc.mat b := by
  interval_cases a <;> interval_cases b <;>
    simp_all [gaussEnc, GaussianInputs.encoded, IV.encMat, gaussStepSpec, gaussStepInputs]

lemma integral_stdPi_coord {k : ℕ} (i : Fin k) {F : ℝ → ℝ} (hF : Measurable F) :
    ∫ ξ, F (ξ i) ∂stdPi k = ∫ x, F x ∂gaussianReal 0 1 := by
  have hmap : (stdPi k).map (fun ξ : Fin k → ℝ => ξ i) = gaussianReal 0 1 :=
    (measurePreserving_eval (μ := fun _ : Fin k => gaussianReal 0 1) i).map_eq
  rw [← hmap, integral_map (measurable_pi_apply i).aemeasurable hF.aestronglyMeasurable]

lemma integrable_stdPi_coord {k : ℕ} (i : Fin k) {F : ℝ → ℝ} (hF : Measurable F)
    (hI : Integrable F (gaussianReal 0 1)) : Integrable (fun ξ => F (ξ i)) (stdPi k) := by
  have hmap : (stdPi k).map (fun ξ : Fin k → ℝ => ξ i) = gaussianReal 0 1 :=
    (measurePreserving_eval (μ := fun _ : Fin k => gaussianReal 0 1) i).map_eq
  rw [← hmap] at hI
  exact (integrable_map_measure hF.aestronglyMeasurable (measurable_pi_apply i).aemeasurable).1 hI

/-- The seed instructions read the constant 1 at every stage. -/
lemma seed_inp {k a : ℕ} (hk : a ≤ k) (ha : a < 2) (u : Fin k → ℝ) :
    inp (fun _ => 1) (Forward.rowGate gaussEnc 3) k a u = 1 := by
  have h3 : a < 3 := by omega
  have h4 : ¬ 2 ≤ a := by omega
  simp only [inp, hk, ↓reduceDIte, Forward.rowGate, h3, ↓reduceIte, one_mul, Spec.rowInput]
  change IV.encSig gaussStepSpec.σ 2 a * (if 2 ≤ a then _ else 1) = 1
  rw [ite_eq_right h4, IV.encSig, ite_eq_left ha, mul_one]

/-- Instruction 2 reads the step of the class-true input row, whose coordinate 0 is 1 + u₀. -/
lemma gate_inp (u : Fin 2 → ℝ) :
    inp (fun _ => 1) (Forward.rowGate gaussEnc 3) 2 2 u = if 1 < 1 + u 0 then 1 else 0 := by
  have hc0 : gaussEnc.outputClass 0 = true := by decide
  have hc1 : gaussEnc.outputClass 1 = false := by decide
  have hc2 : gaussEnc.inputClass 2 = true := by decide
  have hφ (w : Fin 2 → ℝ) : gaussEnc.φ 2 0 w = gaussStepGate 0 (gaussStepInputs.decode true w 0) := rfl
  have hσ : gaussEnc.σ 2 = 1 := rfl
  simp only [inp, le_refl, ↓reduceDIte, Forward.rowGate, Nat.reduceLT, ↓reduceIte, Spec.rowInput, hφ, hσ, one_mul]
  simp [gaussStepGate, GaussianInputs.decode, IV.encRow, GaussianInputs.classMean, GaussianInputs.classLoading, eg,
    Fin.sum_univ_two, hc0, hc1, hc2]

lemma mat_ne_two : gaussEnc.mat 0 ≠ gaussEnc.mat 2 ∧ gaussEnc.mat 1 ≠ gaussEnc.mat 2 :=
  ⟨gaussEnc_mat_ne (by norm_num) (by norm_num) (by norm_num),
    gaussEnc_mat_ne (by norm_num) (by norm_num) (by norm_num)⟩

lemma refFactor_one : R 1 0 0 = 1 := by
  show cholRec gaussEnc.mat _ 0 0 = 1
  rw [cholRec]
  simp [limGram, seed_inp (k := 0) (a := 0) le_rfl (by norm_num)]

lemma mv_refFactor_one (ζ : Fin 1 → ℝ) : mv (R 1) ζ 0 = ζ 0 := by
  simp [mv, refFactor_one]

lemma refFactor_two : R 2 1 0 = 0 ∧ R 2 1 1 = 1 := by
  have h01 : gaussEnc.mat 0 ≠ gaussEnc.mat 1 := gaussEnc_mat_ne (by norm_num) (by norm_num) (by norm_num)
  rw [show (1 : Fin 2) = Fin.last 1 from rfl]
  simp only [Forward.refFactor]
  rw [limStage]
  simp only [Fin.lastCases_last, Fin.val_last, Fin.val_zero]
  refine ⟨cholRec_eq_zero_of_ne _ _ h01, ?_⟩
  rw [cholRec_diag]
  simp [h01, limGram, seed_inp (k := 1) (a := 1) le_rfl (by norm_num)]

lemma mv_refFactor_two (η : Fin 2 → ℝ) : mv (R 2) η 0 = η 0 ∧ mv (R 2) η 1 = η 1 := by
  have h0 : mv (R 2) η 0 = mv (R 1) (Fin.init η) 0 := mv_limStage_castSucc _ _ _ 1 η 0
  refine ⟨h0.trans (mv_refFactor_one _), ?_⟩
  simp [mv, Fin.sum_univ_two, refFactor_two.1, refFactor_two.2]

lemma gram_two : limGram (fun _ => 1) (Forward.rowGate gaussEnc 3) (R 2) 2 2 = 1 / 2 := by
  have h : ∀ ξ : Fin 2 → ℝ, inp (fun _ => 1) (Forward.rowGate gaussEnc 3) 2 2 (mv (R 2) ξ) *
      inp (fun _ => 1) (Forward.rowGate gaussEnc 3) 2 2 (mv (R 2) ξ) = if 0 < ξ 0 then 1 else 0 := fun ξ => by
    rw [gate_inp, (mv_refFactor_two ξ).1, step_sq]
    simp only [lt_add_iff_pos_right]
  simp only [limGram, h]
  rw [integral_stdPi_coord (0 : Fin 2) (measurable_step 0), integral_step_gaussian, Gelu.normCdf_zero]
  norm_num

lemma refFactor_three : R 3 2 0 = 0 ∧ R 3 2 1 = 0 ∧ R 3 2 2 = (Real.sqrt 2)⁻¹ := by
  obtain ⟨h02, h12⟩ := mat_ne_two
  rw [show (2 : Fin 3) = Fin.last 2 from rfl]
  simp only [Forward.refFactor]
  rw [limStage]
  simp only [Fin.lastCases_last, Fin.val_last, Fin.val_zero, Fin.val_one]
  refine ⟨cholRec_eq_zero_of_ne _ _ h02, cholRec_eq_zero_of_ne _ _ h12, ?_⟩
  rw [cholRec_diag]
  have hg := gram_two
  simp only [Forward.refFactor] at hg
  simp [Fin.sum_univ_two, h02, h12, hg, Real.sqrt_inv]

lemma mv_refFactor (ξ : Fin 3 → ℝ) : mv (R 3) ξ = ![ξ 0, ξ 1, (Real.sqrt 2)⁻¹ * ξ 2] := by
  have h0 : mv (R 3) ξ 0 = mv (R 2) (Fin.init ξ) 0 := mv_limStage_castSucc _ _ _ 2 ξ 0
  have h1 : mv (R 3) ξ 1 = mv (R 2) (Fin.init ξ) 1 := mv_limStage_castSucc _ _ _ 2 ξ 1
  obtain ⟨e0, e1⟩ := mv_refFactor_two (Fin.init ξ)
  funext a
  fin_cases a
  · exact h0.trans e0
  · exact h1.trans e1
  · simp [mv, Fin.sum_univ_three, refFactor_three.1, refFactor_three.2.1, refFactor_three.2.2]

lemma limitRow_false (ξ : Fin 3 → ℝ) :
    gaussStepInputs.limitRow gaussStepSpec gaussStepGate 1 false ξ = ![0, 2 + ξ 1, (Real.sqrt 2)⁻¹ * ξ 2] := by
  have hm : mv (Forward.refFactor gaussEnc (gaussStepInputs.d + 1) (gaussStepInputs.d + 1)) ξ =
      ![ξ 0, ξ 1, (Real.sqrt 2)⁻¹ * ξ 2] := mv_refFactor ξ
  have hc (l : Fin 2) : ![ξ 0, ξ 1, (Real.sqrt 2)⁻¹ * ξ 2] (Fin.castAdd 1 l) = ![ξ 0, ξ 1] l := by
    fin_cases l <;> rfl
  have h0 := gaussStepInputs.limitRow_input gaussStepSpec gaussStepGate (T := 1) false ξ 0
  have h1 := gaussStepInputs.limitRow_input gaussStepSpec gaussStepGate (T := 1) false ξ 1
  have h2 := gaussStepInputs.limitRow_gvar gaussStepSpec gaussStepGate (T := 1) false ξ 0
  rw [hm] at h0 h1 h2
  simp only [hc] at h0 h1
  simp [GaussianInputs.classMean, GaussianInputs.classLoading, Fin.sum_univ_two] at h0 h1
  funext a
  fin_cases a
  · exact h0
  · exact h1
  · have ho : gaussStepSpec.outputClass 0 = false := by decide
    simp [ho] at h2
    exact h2

lemma integral_test :
    ∫ ξ, gaussStepTest (gaussStepInputs.limitRow gaussStepSpec gaussStepGate 1 false ξ)
      ∂stdPi (gaussStepInputs.d + 1) =
      3 - Ops.normCdf (Real.sqrt 2) := by
  have e (ξ : Fin (gaussStepInputs.d + 1) → ℝ) :
      gaussStepTest (gaussStepInputs.limitRow gaussStepSpec gaussStepGate 1 false ξ) =
        (2 + ξ 1) + if Real.sqrt 2 < ξ 2 then 1 else 0 := by
    rw [limitRow_false ξ]
    change 0 + (2 + ξ 1) + (if 1 < (Real.sqrt 2)⁻¹ * ξ 2 then 1 else 0) = _
    simp only [lt_inv_mul_iff₀ (Real.sqrt_pos.2 zero_lt_two), mul_one, zero_add]
  have hA : Integrable (fun ξ : Fin (gaussStepInputs.d + 1) → ℝ => 2 + ξ 1) (stdPi (gaussStepInputs.d + 1)) :=
    integrable_stdPi_coord (F := fun x => 2 + x) 1 (by fun_prop)
      ((integrable_const _).add IsGaussian.integrable_id)
  have hB : Integrable (fun ξ : Fin (gaussStepInputs.d + 1) → ℝ => if Real.sqrt 2 < ξ 2 then (1 : ℝ) else 0)
      (stdPi (gaussStepInputs.d + 1)) :=
    integrable_stdPi_coord (F := fun x => if Real.sqrt 2 < x then (1 : ℝ) else 0) 2 (measurable_step _)
      ((integrable_const (1 : ℝ)).mono' (measurable_step _).aestronglyMeasurable
        (ae_of_all _ fun x => by
          simp only [Real.norm_eq_abs]
          split_ifs <;> norm_num))
  rw [integral_congr_ae (Filter.Eventually.of_forall e), integral_add hA hB,
    integral_stdPi_coord (F := fun x => 2 + x) 1 (by fun_prop),
    integral_stdPi_coord (F := fun x => if Real.sqrt 2 < x then (1 : ℝ) else 0) 2 (measurable_step _),
    integral_step_gaussian, integral_add (integrable_const (2 : ℝ)) (g := fun x : ℝ => x) IsGaussian.integrable_id,
    integral_const, integral_id_gaussianReal]
  simp only [probReal_univ, one_smul]
  ring

lemma polyBounded_coord {k : ℕ} (i : Fin k) : PolyBounded fun u : Fin k → ℝ => u i :=
  ⟨1, 1, fun u => by simpa using (norm_le_pi_norm u i).trans (le_add_of_nonneg_left zero_le_one)⟩

lemma gaussStepGate_measurable (k : ℕ) : Measurable (gaussStepGate k) :=
  (measurable_step 1).comp (measurable_pi_apply _)

lemma gaussStepGate_polyBounded (k : ℕ) : PolyBounded (gaussStepGate k) :=
  polyBounded_step 1 _

lemma gaussStepTest_measurable : Measurable gaussStepTest := by
  unfold gaussStepTest
  refine Measurable.add (Measurable.add ?_ ?_) ?_
  · exact measurable_pi_apply _
  · exact measurable_pi_apply _
  · exact (measurable_step 1).comp (measurable_pi_apply _)

lemma gaussStepTest_polyBounded : PolyBounded gaussStepTest :=
  ((polyBounded_coord _).add (polyBounded_coord _)).add (polyBounded_step 1 _)

lemma not_continuous_gaussStepGate : ¬ Continuous (gaussStepGate 0) := fun h =>
  not_continuous_step 1 (h.comp (continuous_pi fun _ => continuous_id))

lemma not_continuous_gaussStepTest : ¬ Continuous gaussStepTest := fun h => by
  have hc : Continuous fun t : ℝ => gaussStepTest (fun _ => t) := h.comp (continuous_pi fun _ => continuous_id)
  refine not_continuous_step 1 ?_
  convert hc.sub (continuous_id.const_mul 2) using 1
  funext t
  simp only [gaussStepTest, id, Pi.sub_apply]
  ring

/-- **The Gaussian-input step witness**: with nonzero mean, a singular loading, inputs of two classes and a
    discontinuous gate on an input coordinate, the hypotheses of `vardim_borel_gaussian_forward_rate` and
    `vardim_borel_gaussian_as_of_summable` hold and the class-false average of u₀ + u₁ + 1{g > 1} concentrates at
    rate (min n)⁻ˢ, every s, and converges almost surely along the widths (m + 1, (m + 1)²) to
    E ψ(Z^false) = 3 − Φ(√2): the masked class-true coordinate contributes 0, the class-false mean 2 and the
    G-var 1 − Φ(√2). -/
theorem gaussian_step_witness :
    gaussStepInputs.mean ≠ 0 ∧ gaussStepInputs.loading.det = 0 ∧
    gaussStepInputs.cls 0 ≠ gaussStepInputs.cls 1 ∧
    gaussStepSpec.Forward 1 ∧
    (∀ k < 1, Measurable fun u => gaussStepSpec.σ k * gaussStepGate k u) ∧
    (∀ k < 1, PolyBounded fun u => gaussStepSpec.σ k * gaussStepGate k u) ∧
    Measurable gaussStepTest ∧ PolyBounded gaussStepTest ∧
    ¬ Continuous (gaussStepGate 0) ∧ ¬ Continuous gaussStepTest ∧
    ∫ ξ, gaussStepTest (gaussStepInputs.limitRow gaussStepSpec gaussStepGate 1 false ξ)
      ∂stdPi (gaussStepInputs.d + 1) =
      3 - Ops.normCdf (Real.sqrt 2) ∧
    (∀ ε > (0 : ℝ), ∀ s : ℕ, ProfileBound s fun n => gaussStepInputs.inputLaw gaussStepSpec n
      {q | ε ≤ |gaussStepInputs.inputAverage gaussStepSpec gaussStepGate n false gaussStepTest q -
        (3 - Ops.normCdf (Real.sqrt 2))|}) ∧
    ∀ {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
      (q : ∀ m, Ω → gaussStepInputs.Rows (stepProfile m) × (WIdx gaussStepSpec (stepProfile m) → ℝ)),
      (∀ m, Measurable (q m)) → (∀ m, μ.map (q m) = gaussStepInputs.inputLaw gaussStepSpec (stepProfile m)) →
      ∀ᵐ ω ∂μ, Tendsto (fun m => gaussStepInputs.inputAverage gaussStepSpec gaussStepGate (stepProfile m) false
        gaussStepTest (q m ω)) atTop (𝓝 (3 - Ops.normCdf (Real.sqrt 2))) := by
  have hφm : ∀ k < 1, Measurable fun u => gaussStepSpec.σ k * gaussStepGate k u := fun k _ => by
    simpa only [gaussStepSpec, one_mul] using gaussStepGate_measurable k
  have hφ : ∀ k < 1, PolyBounded fun u => gaussStepSpec.σ k * gaussStepGate k u := fun k _ => by
    simpa only [gaussStepSpec, one_mul] using gaussStepGate_polyBounded k
  have hf : gaussStepSpec.Forward 1 := fun _ _ => rfl
  have h := gaussStepInputs.forward_limit_of_class gaussStepSpec gaussStepGate
    (fun _ _ hA hr hf => TPCor.polynomial_comp_of_growth hf hA hr) hf hφm
    (polyClass (Forward.measurable_rowGate _ (gaussStepInputs.encoded_measProgram gaussStepSpec gaussStepGate hφm)))
    (fun _ => PolyBounded.const 0) (fun _ => PolyBounded.const 1) hφ
  have hrate := (h.2.2.2.2 false gaussStepTest gaussStepTest_measurable gaussStepTest_polyBounded).2
  rw [integral_test] at hrate
  refine ⟨fun h0 => by simpa using congrFun h0 0, by simp [Matrix.det_fin_two_of], by simp, hf, hφm, hφ,
    gaussStepTest_measurable, gaussStepTest_polyBounded, not_continuous_gaussStepGate,
    not_continuous_gaussStepTest, integral_test, hrate, fun μ q hq hlaw => ?_⟩
  have hs : (∑' m, ((minDim (stepProfile m) : ℝ≥0∞)⁻¹) ^ 2) ≠ ∞ := by
    convert Rate.tsum_inv_sq_ne_top (C := 1) ENNReal.one_ne_top using 2
    funext m
    rw [minDim_stepProfile, ← ENNReal.inv_pow, one_div, Nat.cast_add_one]
  exact ProgramsAS.ae_tendsto_of_summable
    (X := fun m => gaussStepInputs.inputAverage gaussStepSpec gaussStepGate (stepProfile m) false gaussStepTest)
    (fun ε hε => ((hrate ε hε 2).tsum_ne_top stepProfile stepProfile_pos hs)) μ q hq hlaw


end TensorEngine.VardimRate
