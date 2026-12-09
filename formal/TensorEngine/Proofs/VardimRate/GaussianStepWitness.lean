/- A step-gate witness of the Borel VarDim theorems with TP1's Gaussian input vectors (gaps G5a, G9; target (a)).

   Three input coordinates: class true holds coordinate 0 (mean 1, loading 1), class false holds coordinates 1 and 2
   (mean 2 each) with the singular block [[1, 1], [1, 1]], so u₁ = u₂ = 2 + ξ₁ + ξ₂ and both off-diagonal entries
   enter. One fresh matrix maps the class-true input row through the step 1{u₀ > 1} to the class-false G-var
   g = ξ₃/√2. The tested class-false average of u₁ + u₂ + 1{g > 1} has centre E ψ(Z^false) = 5 − Φ(√2) from `limitRow`.
   The final statement is `vardim_borel_gaussian_witness_identity_holds` (Proofs/Vardim.lean). -/
import TensorEngine.Proofs.VardimRate.BorelInitial
import TensorEngine.Proofs.VardimRate.BorelWitness

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Matrix

noncomputable section

namespace TensorEngine.VardimRate

open Programs VardimReal Programs.Measurable

/-- Class true reads coordinate 0, class false coordinates 1 and 2 with a rank-one correlated block. -/
abbrev gaussStepInputs : GaussianInputs Bool where
  d := 3
  cls := ![true, false, false]
  mean := ![1, 2, 2]
  loading := !![1, 0, 0; 0, 1, 1; 0, 1, 1]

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

/-- The step 1{u₀ > 1} of the class-true input coordinate. -/
def gaussStepGate (k : ℕ) (u : Fin (gaussStepInputs.d + k) → ℝ) : ℝ :=
  if 1 < u 0 then 1 else 0

/-- The test u₁ + u₂ + 1{g > 1}. -/
def gaussStepTest (u : Fin (gaussStepInputs.d + 1) → ℝ) : ℝ :=
  u 1 + u 2 + if 1 < u 3 then 1 else 0

abbrev gaussEnc := gaussStepInputs.encoded gaussStepSpec gaussStepGate

local notation "R" => Forward.refFactor gaussEnc 4

lemma gaussEnc_mat_ne {a b : ℕ} (ha : a < 4) (hb : b < 4) (h : a ≠ b) : gaussEnc.mat a ≠ gaussEnc.mat b := by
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
lemma seed_inp {k a : ℕ} (hk : a ≤ k) (ha : a < 3) (u : Fin k → ℝ) :
    inp (fun _ => 1) (Forward.rowGate gaussEnc 4) k a u = 1 := by
  have h3 : a < 4 := by omega
  have h4 : ¬ 3 ≤ a := by omega
  simp only [inp, hk, ↓reduceDIte, Forward.rowGate, h3, ↓reduceIte, one_mul, Spec.rowInput]
  change IV.encSig gaussStepSpec.σ 3 a * (if 3 ≤ a then _ else 1) = 1
  rw [ite_eq_right h4, IV.encSig, ite_eq_left ha, mul_one]

/-- Instruction 3 reads the step of the class-true input row, whose coordinate 0 is 1 + ξ₀. -/
lemma gate_inp (u : Fin 3 → ℝ) :
    inp (fun _ => 1) (Forward.rowGate gaussEnc 4) 3 3 u = if 1 < 1 + u 0 then 1 else 0 := by
  have hc0 : gaussEnc.outputClass 0 = true := by decide
  have hc1 : gaussEnc.outputClass 1 = false := by decide
  have hc2 : gaussEnc.outputClass 2 = false := by decide
  have hc3 : gaussEnc.inputClass 3 = true := by decide
  have hφ (w : Fin 3 → ℝ) : gaussEnc.φ 3 0 w = gaussStepGate 0 (gaussStepInputs.decode true w 0) := rfl
  have hσ : gaussEnc.σ 3 = 1 := rfl
  simp only [inp, le_refl, ↓reduceDIte, Forward.rowGate, Nat.reduceLT, ↓reduceIte, Spec.rowInput, hφ, hσ, one_mul]
  simp [gaussStepGate, GaussianInputs.decode, IV.encRow, GaussianInputs.classMean, GaussianInputs.classLoading, eg,
    Fin.sum_univ_three, hc0, hc1, hc2, hc3]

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

lemma refFactor_three : R 3 2 0 = 0 ∧ R 3 2 1 = 0 ∧ R 3 2 2 = 1 := by
  have h02 : gaussEnc.mat 0 ≠ gaussEnc.mat 2 := gaussEnc_mat_ne (by norm_num) (by norm_num) (by norm_num)
  have h12 : gaussEnc.mat 1 ≠ gaussEnc.mat 2 := gaussEnc_mat_ne (by norm_num) (by norm_num) (by norm_num)
  rw [show (2 : Fin 3) = Fin.last 2 from rfl]
  simp only [Forward.refFactor]
  rw [limStage]
  simp only [Fin.lastCases_last, Fin.val_last, Fin.val_zero, Fin.val_one]
  refine ⟨cholRec_eq_zero_of_ne _ _ h02, cholRec_eq_zero_of_ne _ _ h12, ?_⟩
  rw [cholRec_diag]
  simp [Fin.sum_univ_two, h02, h12, limGram, seed_inp (k := 2) (a := 2) le_rfl (by norm_num)]

lemma mv_refFactor_three (η : Fin 3 → ℝ) :
    mv (R 3) η 0 = η 0 ∧ mv (R 3) η 1 = η 1 ∧ mv (R 3) η 2 = η 2 := by
  have h0 : mv (R 3) η 0 = mv (R 2) (Fin.init η) 0 := mv_limStage_castSucc _ _ _ 2 η 0
  have h1 : mv (R 3) η 1 = mv (R 2) (Fin.init η) 1 := mv_limStage_castSucc _ _ _ 2 η 1
  obtain ⟨e0, e1⟩ := mv_refFactor_two (Fin.init η)
  refine ⟨h0.trans e0, h1.trans e1, ?_⟩
  simp [mv, Fin.sum_univ_three, refFactor_three.1, refFactor_three.2.1, refFactor_three.2.2]

lemma gram_three : limGram (fun _ => 1) (Forward.rowGate gaussEnc 4) (R 3) 3 3 = 1 / 2 := by
  have h : ∀ ξ : Fin 3 → ℝ, inp (fun _ => 1) (Forward.rowGate gaussEnc 4) 3 3 (mv (R 3) ξ) *
      inp (fun _ => 1) (Forward.rowGate gaussEnc 4) 3 3 (mv (R 3) ξ) = if 0 < ξ 0 then 1 else 0 := fun ξ => by
    rw [gate_inp, (mv_refFactor_three ξ).1, step_sq]
    simp only [lt_add_iff_pos_right]
  simp only [limGram, h]
  rw [integral_stdPi_coord (0 : Fin 3) (measurable_step 0), integral_step_gaussian, Gelu.normCdf_zero]
  norm_num

lemma refFactor_four : R 4 3 0 = 0 ∧ R 4 3 1 = 0 ∧ R 4 3 2 = 0 ∧ R 4 3 3 = (Real.sqrt 2)⁻¹ := by
  have h03 : gaussEnc.mat 0 ≠ gaussEnc.mat 3 := gaussEnc_mat_ne (by norm_num) (by norm_num) (by norm_num)
  have h13 : gaussEnc.mat 1 ≠ gaussEnc.mat 3 := gaussEnc_mat_ne (by norm_num) (by norm_num) (by norm_num)
  have h23 : gaussEnc.mat 2 ≠ gaussEnc.mat 3 := gaussEnc_mat_ne (by norm_num) (by norm_num) (by norm_num)
  rw [show (3 : Fin 4) = Fin.last 3 from rfl]
  simp only [Forward.refFactor]
  rw [limStage]
  simp only [Fin.lastCases_last, Fin.val_last, Fin.val_zero, Fin.val_one]
  refine ⟨cholRec_eq_zero_of_ne _ _ h03, cholRec_eq_zero_of_ne _ _ h13, cholRec_eq_zero_of_ne _ _ h23, ?_⟩
  rw [cholRec_diag]
  have hg := gram_three
  simp only [Forward.refFactor] at hg
  simp [Fin.sum_univ_three, h03, h13, h23, hg, Real.sqrt_inv]

lemma mv_refFactor (ξ : Fin 4 → ℝ) : mv (R 4) ξ = ![ξ 0, ξ 1, ξ 2, (Real.sqrt 2)⁻¹ * ξ 3] := by
  have h (i : ℕ) (hi : i < 3) : mv (R 4) ξ ⟨i, by omega⟩ = mv (R 3) (Fin.init ξ) ⟨i, hi⟩ :=
    mv_limStage_castSucc _ _ _ 3 ξ ⟨i, hi⟩
  obtain ⟨e0, e1, e2⟩ := mv_refFactor_three (Fin.init ξ)
  funext a
  fin_cases a
  · exact (h 0 (by norm_num)).trans e0
  · exact (h 1 (by norm_num)).trans e1
  · exact (h 2 (by norm_num)).trans e2
  · simp [mv, Fin.sum_univ_four, refFactor_four.1, refFactor_four.2.1, refFactor_four.2.2.1,
      refFactor_four.2.2.2]

lemma limitRow_false (ξ : Fin 4 → ℝ) :
    gaussStepInputs.limitRow gaussStepSpec gaussStepGate 1 false ξ =
      ![0, 2 + ξ 1 + ξ 2, 2 + ξ 1 + ξ 2, (Real.sqrt 2)⁻¹ * ξ 3] := by
  have hm : mv (Forward.refFactor gaussEnc (gaussStepInputs.d + 1) (gaussStepInputs.d + 1)) ξ =
      ![ξ 0, ξ 1, ξ 2, (Real.sqrt 2)⁻¹ * ξ 3] := mv_refFactor ξ
  have hc (l : Fin 3) : ![ξ 0, ξ 1, ξ 2, (Real.sqrt 2)⁻¹ * ξ 3] (Fin.castAdd 1 l) = ![ξ 0, ξ 1, ξ 2] l := by
    fin_cases l <;> rfl
  have h0 := gaussStepInputs.limitRow_input gaussStepSpec gaussStepGate (T := 1) false ξ 0
  have h1 := gaussStepInputs.limitRow_input gaussStepSpec gaussStepGate (T := 1) false ξ 1
  have h2 := gaussStepInputs.limitRow_input gaussStepSpec gaussStepGate (T := 1) false ξ 2
  have h3 := gaussStepInputs.limitRow_gvar gaussStepSpec gaussStepGate (T := 1) false ξ 0
  rw [hm] at h0 h1 h2 h3
  simp only [hc] at h0 h1 h2
  simp [GaussianInputs.classMean, GaussianInputs.classLoading, Fin.sum_univ_three] at h0 h1 h2
  funext a
  fin_cases a
  · exact h0
  · simpa [add_assoc] using h1
  · simpa [add_assoc] using h2
  · have ho : gaussStepSpec.outputClass 0 = false := by decide
    simp [ho] at h3
    exact h3

lemma integral_test :
    ∫ ξ, gaussStepTest (gaussStepInputs.limitRow gaussStepSpec gaussStepGate 1 false ξ)
      ∂stdPi (gaussStepInputs.d + 1) =
      5 - Ops.normCdf (Real.sqrt 2) := by
  have e (ξ : Fin (gaussStepInputs.d + 1) → ℝ) :
      gaussStepTest (gaussStepInputs.limitRow gaussStepSpec gaussStepGate 1 false ξ) =
        (2 + 2 * ξ 1) + (2 + 2 * ξ 2) + if Real.sqrt 2 < ξ 3 then 1 else 0 := by
    rw [limitRow_false ξ]
    change (2 + ξ 1 + ξ 2) + (2 + ξ 1 + ξ 2) + (if 1 < (Real.sqrt 2)⁻¹ * ξ 3 then 1 else 0) = _
    simp only [lt_inv_mul_iff₀ (Real.sqrt_pos.2 zero_lt_two), mul_one]
    ring
  have hl : Integrable (fun x : ℝ => 2 + 2 * x) (gaussianReal 0 1) :=
    (integrable_const _).add (IsGaussian.integrable_id.const_mul 2)
  have hm : ∫ x : ℝ, 2 + 2 * x ∂gaussianReal 0 1 = 2 := by
    rw [integral_add (f := fun _ : ℝ => (2 : ℝ)) (g := fun x : ℝ => 2 * x) (integrable_const (2 : ℝ))
      (IsGaussian.integrable_id.const_mul 2), integral_const, integral_const_mul, integral_id_gaussianReal]
    simp
  have hA (i : Fin (gaussStepInputs.d + 1)) :
      Integrable (fun ξ : Fin (gaussStepInputs.d + 1) → ℝ => 2 + 2 * ξ i) (stdPi (gaussStepInputs.d + 1)) :=
    integrable_stdPi_coord (F := fun x => 2 + 2 * x) i (by fun_prop) hl
  have hB : Integrable (fun ξ : Fin (gaussStepInputs.d + 1) → ℝ => if Real.sqrt 2 < ξ 3 then (1 : ℝ) else 0)
      (stdPi (gaussStepInputs.d + 1)) :=
    integrable_stdPi_coord (F := fun x => if Real.sqrt 2 < x then (1 : ℝ) else 0) 3 (measurable_step _)
      ((integrable_const (1 : ℝ)).mono' (measurable_step _).aestronglyMeasurable
        (ae_of_all _ fun x => by
          simp only [Real.norm_eq_abs]
          split_ifs <;> norm_num))
  have hAA : Integrable (fun ξ : Fin (gaussStepInputs.d + 1) → ℝ => 2 + 2 * ξ 1 + (2 + 2 * ξ 2))
      (stdPi (gaussStepInputs.d + 1)) := (hA 1).add (hA 2)
  rw [integral_congr_ae (Filter.Eventually.of_forall e), integral_add hAA hB, integral_add (hA 1) (hA 2),
    integral_stdPi_coord (F := fun x => 2 + 2 * x) 1 (by fun_prop),
    integral_stdPi_coord (F := fun x => 2 + 2 * x) 2 (by fun_prop),
    integral_stdPi_coord (F := fun x => if Real.sqrt 2 < x then (1 : ℝ) else 0) 3 (measurable_step _),
    integral_step_gaussian, hm]
  ring

lemma classLoading_block :
    (gaussStepInputs.classLoading false).submatrix ![1, 2] ![1, 2] ≠ 0 ∧
      ((gaussStepInputs.classLoading false).submatrix ![1, 2] ![1, 2]).det = 0 := by
  have h : (gaussStepInputs.classLoading false).submatrix ![1, 2] ![1, 2] = !![1, 1; 1, 1] := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [GaussianInputs.classLoading]
  rw [h]
  exact ⟨fun h0 => by simpa using congrFun (congrFun h0 0) 0, by simp [Matrix.det_fin_two_of]⟩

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

end TensorEngine.VardimRate
