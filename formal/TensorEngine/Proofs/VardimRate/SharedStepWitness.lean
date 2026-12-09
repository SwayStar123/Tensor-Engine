/- The step witness under shared innovations (gap G9). `stepSpec`'s gate 1{g⁰ > 0} and test 1{g¹ > 1} are not
   continuous, but the reference rows read g⁰ = ξ₀ and g¹ = ξ₁/√2 (`step_refFactor_one`, `step_refFactor_two`), so
   each is continuous at almost every point of its limit law and `vardim_shared_innovations_as` gives almost sure
   convergence to 1 − Φ(√2) uniformly over the whole width lattice (`step_shared_as`). -/
import TensorEngine.Proofs.VardimRate.BorelWitness
import TensorEngine.Proofs.VardimRate.Shared

open Filter MeasureTheory ProbabilityTheory
open scoped Topology

noncomputable section

namespace TensorEngine.VardimRate

open Programs VardimReal Programs.Measurable

/-- A standard Gaussian coordinate avoids any fixed value almost surely. -/
lemma ae_eval_ne {k : ℕ} (i : Fin k) (c : ℝ) : ∀ᵐ ξ ∂stdPi k, ξ i ≠ c := by
  have : NullSingletonClass (gaussianReal 0 1) := nullSingletonClass_gaussianReal one_ne_zero
  have h : ∀ᵐ x ∂gaussianReal 0 1, x ≠ c := ae_iff.2 (by
    simpa only [ne_eq, not_not, Set.ofPred_eq_eq_singleton] using measure_singleton (μ := gaussianReal 0 1) c)
  exact (measurePreserving_eval (μ := fun _ : Fin k => gaussianReal 0 1) i).quasiMeasurePreserving.ae h

/-- The step u ↦ 1{a < u i} is continuous wherever u i ≠ a. -/
lemma continuousAt_step {k : ℕ} (i : Fin k) (a : ℝ) {u : Fin k → ℝ} (h : u i ≠ a) :
    ContinuousAt (fun v : Fin k → ℝ => if a < v i then (1 : ℝ) else 0) u := by
  have hi : Tendsto (fun v : Fin k → ℝ => v i) (𝓝 u) (𝓝 (u i)) := (continuous_apply i).continuousAt
  rcases lt_or_gt_of_ne h with h | h
  · exact (continuousAt_const : ContinuousAt (fun _ : Fin k → ℝ => (0 : ℝ)) u).congr
      ((hi.eventually (gt_mem_nhds h)).mono fun v hv => by simp [not_lt.2 hv.le])
  · exact (continuousAt_const : ContinuousAt (fun _ : Fin k → ℝ => (1 : ℝ)) u).congr
      ((hi.eventually (lt_mem_nhds h)).mono fun v hv => by simp [hv])

local notation "L" => Forward.refFactor stepSpec 2

lemma step_mat_ne : stepSpec.mat 0 ≠ stepSpec.mat 1 := by
  simp [stepSpec]

lemma step_rowInput_zero {j : ℕ} (u : Fin j → ℝ) : stepSpec.rowInput u 0 = 1 := by
  simp [Spec.rowInput, stepSpec, stepGate]

lemma step_rowInput_one (u : Fin 1 → ℝ) : stepSpec.rowInput u 1 = if 0 < u 0 then 1 else 0 := by
  simp [Spec.rowInput, Spec.outputClass, Spec.inputClass, stepSpec, stepGate]

/-- Stage 1 reads g⁰ = ξ₀. -/
lemma step_refFactor_one : L 1 0 0 = 1 := by
  rw [show (0 : Fin 1) = Fin.last 0 from rfl]
  simp only [Forward.refFactor, limStage, Fin.lastCases_last, Fin.val_last, cholRec_diag]
  simp [limGram, inp, Forward.rowGate, step_rowInput_zero]

/-- Stage 2 reads g¹ = ξ₁/√2: the matrices differ, so the cross entry vanishes, and E 1{ξ₀ > 0} = 1/2. -/
lemma step_refFactor_two : L 2 1 0 = 0 ∧ L 2 1 1 = Real.sqrt (1 / 2) := by
  have hinp (u : Fin 1 → ℝ) : inp (fun _ => 1) (Forward.rowGate stepSpec 2) 1 1 u = if 0 < u 0 then 1 else 0 := by
    simp [inp, Forward.rowGate, step_rowInput_one]
  have hmv (ξ : Fin 1 → ℝ) : mv (L 1) ξ 0 = ξ 0 := by
    simp [mv, step_refFactor_one]
  have hmap : (stdPi 1).map (fun ξ : Fin 1 → ℝ => ξ 0) = gaussianReal 0 1 :=
    (measurePreserving_eval (μ := fun _ : Fin 1 => gaussianReal 0 1) 0).map_eq
  have hΓ : limGram (fun _ => 1) (Forward.rowGate stepSpec 2) (L 1) 1 1 = 1 / 2 := by
    simp only [limGram, hinp, hmv, step_sq]
    change ∫ ξ : Fin 1 → ℝ, (fun x : ℝ => if 0 < x then (1 : ℝ) else 0) (ξ 0) ∂stdPi 1 = _
    have hev : Measurable fun ξ : Fin 1 → ℝ => ξ 0 := measurable_pi_apply 0
    rw [← integral_map hev.aemeasurable (measurable_step 0).aestronglyMeasurable, hmap,
      integral_step_gaussian, Gelu.normCdf_zero]
    norm_num
  rw [show (1 : Fin 2) = Fin.last 1 from rfl]
  simp only [Forward.refFactor]
  rw [limStage]
  simp only [Fin.lastCases_last, Fin.val_last, Fin.val_zero]
  refine ⟨cholRec_eq_zero_of_ne _ _ step_mat_ne, ?_⟩
  rw [cholRec_diag]
  simp [step_mat_ne, hΓ]

/-- **The step witness under shared innovations**: the program and test meet `vardim_shared_innovations_as`'s
hypotheses; gate and test are not continuous, yet continuous at almost every point of their limit laws, so the class
average of 1{g¹ > 1} converges to 1 − Φ(√2) almost surely, uniformly over the whole width lattice. -/
theorem step_shared_as :
    Forward.MeasProgram stepSpec 2 ∧ stepSpec.Forward 2 ∧
    (∀ k < 2, Controlled fun u : Fin k → ℝ => stepSpec.σ k * stepSpec.φ k 0 u) ∧
    Measurable stepTest ∧ Controlled stepTest ∧ ¬ Continuous (stepGate 1) ∧ ¬ Continuous stepTest ∧ L 1 0 0 = 1 ∧ L 2 1 0 = 0 ∧ L 2 1 1 = Real.sqrt (1 / 2) ∧
    (∀ k < 2, ∀ᵐ ξ ∂stdPi k, ContinuousAt (fun u => stepSpec.rowInput u k) (mv (L k) ξ)) ∧
    (∀ᵐ ξ ∂stdPi 2, ContinuousAt stepTest fun t : Fin 2 =>
      if stepSpec.outputClass t = false then mv (L 2) ξ t else 0) ∧
    ∀ᵐ E ∂Forward.sharedLaw 2, ∀ ε > 0, ∃ N : ℕ, ∀ n : Bool → ℕ, N ≤ minDim n →
      |empiricalAverage stepSpec n (Forward.sharedHistory stepSpec n E) false stepTest -
        (1 - Ops.normCdf (Real.sqrt 2))| < ε := by
  obtain ⟨h10, h11⟩ := step_refFactor_two
  have hgate : ∀ k < 2, ∀ᵐ ξ ∂stdPi k, ContinuousAt (fun u => stepSpec.rowInput u k) (mv (L k) ξ) := by
    intro k hk
    interval_cases k
    · refine ae_of_all _ fun ξ => ?_
      simp only [step_rowInput_zero]
      exact continuousAt_const
    · filter_upwards [ae_eval_ne 0 0] with ξ hξ
      simp only [step_rowInput_one]
      refine continuousAt_step 0 0 ?_
      simpa [mv, step_refFactor_one] using hξ
  have htest : ∀ᵐ ξ ∂stdPi 2, ContinuousAt stepTest fun t : Fin 2 =>
      if stepSpec.outputClass t = false then mv (L 2) ξ t else 0 := by
    filter_upwards [ae_eval_ne 1 (L 2 1 1)⁻¹] with ξ hξ
    have hout : stepSpec.outputClass 1 = false := rfl
    have hmv : mv (L 2) ξ 1 = L 2 1 1 * ξ 1 := by
      simp [mv, Fin.sum_univ_two, h10]
    refine continuousAt_step 1 1 ?_
    simp only [Fin.val_one, hout, ↓reduceIte, hmv]
    exact fun h => hξ (eq_inv_of_mul_eq_one_right h)
  obtain ⟨hP, -⟩ := stepGate_program (S := stepSpec) (fun _ => rfl) rfl
  have hctrl : ∀ k < 2, Controlled fun u : Fin k → ℝ => stepSpec.σ k * stepSpec.φ k 0 u := fun k hk =>
    (controlled_const 1).of_abs_le fun u => by
      interval_cases k <;> simp only [stepSpec, stepGate, one_mul] <;> (try split_ifs) <;> norm_num
  have hψm : Measurable stepTest := (measurable_step 1).comp (measurable_pi_apply 1)
  have hψ : Controlled stepTest := (controlled_const 1).of_abs_le fun u => by
    unfold stepTest
    split_ifs <;> norm_num
  refine ⟨hP, fun _ _ => rfl, hctrl, hψm, hψ,
    fun h => not_continuous_step 0 (h.comp (continuous_pi fun _ => continuous_id)),
    fun h => not_continuous_step 1 (h.comp (continuous_pi fun _ => continuous_id)), step_refFactor_one, h10, h11,
    hgate, htest, ?_⟩
  filter_upwards [(vardim_shared_innovations_as stepSpec hP (fun _ _ => rfl) hctrl hgate).2] with E hE
  rw [← step_realLimit]
  exact hE false stepTest hψm hψ htest

#print axioms step_shared_as

end TensorEngine.VardimRate
