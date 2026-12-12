-- owner: S-G5sq
import Mathlib.Data.Rat.Denumerable
import TensorEngine.Proofs.Blocks.Witness
import TensorEngine.Proofs.BorelFeedback.ModeGeometry
import TensorEngine.Proofs.BorelFeedback.Counterexamples
import TensorEngine.Proofs.BorelFeedback.RankModel
import TensorEngine.Proofs.BorelFeedback.Transfer

open Finset Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs.Measurable (PolyMoments PolyBounded measurable_eg polyBounded_eg)

open TensorEngine.Programs

/-- A one-matrix program: A1, A1, then Aᵀ((1+mean(g₀))g₀). -/
def exactWitness : Program 1 1 where
  mat := fun _ => 0
  tr := fun k => decide (k = 2)
  time := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  scalar := fun _ => .moment (fun x => x.1 0)
  φ := fun k x => if h : 2 ≤ k then
    (1 + x.2 ⟨0, by omega⟩) * eg x.1 0 else 1

/-- An inexact dead step A(1+mean(g₀)g₀), followed by a fresh B reading it. -/
def deadWitness : Program 2 1 where
  mat := fun k => if k < 2 then 0 else 1
  tr := fun _ => false
  time := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  scalar := fun _ => .moment (fun x => x.1 0)
  φ := fun k x => if h : 1 ≤ k then
    if k = 1 then 1 + x.2 ⟨0, h⟩ * eg x.1 0 else eg x.1 0 + eg x.1 1 else 1

/-- Parameter-free observable on the actual metric row space of the witness. -/
def witnessTest : Row 3 × Row 1 → ℝ := fun x => x.1 2

lemma witness_11a :
    ConstantHyp exactWitness 3 ∧ H1 (exactWitness.pop 3).law (exactWitness.pop 3).θ witnessTest ∧
    0 < exactWitness.pivot 0 ∧ exactWitness.pivot 1 = 0 ∧ 0 < exactWitness.pivot 2 := by
  sorry

/-- G4's second output genuinely reads the parameter-dependent exact reconstruction. -/
def g4Test : Row 2 × Row 1 → ℝ := fun x => x.1 1

lemma witness_11b :
    HybridHyp g4 2 ∅ g4Coef ∧ ¬ ConstantHyp g4 2 ∧
      Measurable g4Test ∧ H1 (g4.reducedLaw 2) (g4.pop 2).θ (g4.comp g4Coef g4Test) := by
  refine ⟨g4_strict.1, g4_strict.2, (measurable_pi_apply 1).comp measurable_fst, ?_⟩
  change H1 (g4.reducedLaw 2) (g4.pop 2).θ (g4.comp g4Coef (fun x : Row 2 × Row 1 => x.1 1))
  simpa only [Fin.append_left] using
    packed_pseudoLipschitz_comp g4_strict.1 (Blocks.pl_coord (Fin.castAdd 1 (1 : Fin 2)))

lemma witness_11b_rel : exactWitness.osc witnessTest ∧ ConstantHyp exactWitness 3 := by
  refine ⟨?_, witness_11a.1⟩
  change exactWitness.osc (fun x : Row 3 × Row 1 => x.1 2)
  simpa only [Fin.append_left] using
    packed_pseudoLipschitz_osc witness_11a.1.standing (Blocks.pl_coord (Fin.castAdd 1 (2 : Fin 3)))

/-- One-sided perturbation of a population-zero pivot, followed by a third use of A. -/
def prefixWitness : Program 1 1 where
  mat := fun _ => 0
  tr := fun _ => false
  time := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  scalar := fun _ => .moment (fun x => x.1 0)
  φ := fun k x => if h : 1 ≤ k then
    let m := x.2 ⟨0,h⟩
    if k = 1 then 1 + (if 0 < m then m else 0) * eg x.1 0
    else (1 + m) * eg x.1 1
    else 1

/-- The restricted test reads the zero-pivot column rather than only the reduced row. -/
def prefixTest : Row 3 × Row 1 → ℝ := fun x => x.1 1

lemma prefix_witness_hypotheses :
    Standing prefixWitness 3 ∧ prefixWitness.integrands 3 (fun _ F => prefixWitness.osc F) ∧
    Measurable prefixTest ∧ prefixWitness.osc prefixTest ∧
    ¬ ∃ c : Coefficients 1, HybridHyp prefixWitness 3 ∅ c := by
  sorry

lemma prefix_witness_rank_probability :
    ∀ n ≥ 2, (matsLaw 1 n) (prefixWitness.run n 3 ⁻¹' prefixWitness.rankEvent) = 1/2 := by
  sorry

lemma witness_13 :
    Standing prefixWitness 3 ∧ prefixWitness.integrands 3 (fun _ F => prefixWitness.osc F) ∧
    Measurable prefixTest ∧ prefixWitness.osc prefixTest ∧
    (¬ ∃ c : Coefficients 1, HybridHyp prefixWitness 3 ∅ c) ∧
    ∀ n ≥ 2, (matsLaw 1 n) (prefixWitness.run n 3 ⁻¹' prefixWitness.rankEvent) = 1/2 :=
  ⟨prefix_witness_hypotheses.1, prefix_witness_hypotheses.2.1, prefix_witness_hypotheses.2.2.1,
    prefix_witness_hypotheses.2.2.2.1, prefix_witness_hypotheses.2.2.2.2, prefix_witness_rank_probability⟩

lemma witness_12 :
    HybridHyp deadWitness 3 {1} (fun k _ => deadWitness.coef k) ∧
      deadWitness.deadOsc {1} (fun k _ => deadWitness.coef k) witnessTest ∧
      deadWitness.pivot 1 = 0 ∧
      ∀ n ≥ 2, ∀ᵐ W ∂matsLaw 2 n, ¬ deadWitness.inSpan (deadWitness.run n 3 W) 1 := by
  sorry

/-- A bounded Borel indicator admitted by both modes branches. -/
def witnessIndicator : Row 3 × Row 1 → ℝ := fun x => if 0 < x.1 0 then 1 else 0

lemma witness_14 : GlobalProgram exactWitness 3 ∧ BoundedTest witnessIndicator ∧
    Measurable witnessIndicator ∧
    (StagePolicy.hybrid ∅ (fun k _ => exactWitness.coef k)).Test exactWitness witnessIndicator := by
  sorry

lemma witness_15 : Standing exactWitness 3 ∧ 0 < exactWitness.pivot 2 :=
  ⟨witness_11a.1.standing, witness_11a.2.2.2.2⟩

/-- G4's Gram features are the two proportional output coordinates. -/
def witnessGram : Row 2 × Row 1 → Row 2 := Prod.fst

/-- Its kernel rotates with the feedback mean. -/
def witnessLift : Fin 1 → Row 1 → Row 2 := fun _ t j => if j = 0 then 1 + t 0 else -1

lemma witness_24 :
    HybridHyp g4 2 ∅ g4Coef ∧
    UniformRelation g4 g4Coef g4Test
      (fun x : Row 2 × Row 1 => fun _ : Fin 1 => x.1 0) (fun t _ => 1 + t 0) ∧
    Measurable witnessGram ∧
    (∀ j, (StagePolicy.hybrid ∅ g4Coef).Test g4 (fun x => witnessGram x j)) ∧
    KernelLifts g4 g4Coef witnessGram witnessLift := by
  sorry

private lemma standing_exactWitness : Standing exactWitness 3 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro k _
    simp only [exactWitness]
    split_ifs
    · exact (measurable_const.add ((measurable_pi_apply _).comp measurable_snd)).mul
        ((measurable_eg k 0).comp measurable_fst)
    · exact measurable_const
  · intro k _
    unfold Program.freeze Program.input
    simp only [exactWitness]
    split_ifs
    · exact (PolyBounded.const _).mul (polyBounded_eg 0)
    · exact PolyBounded.const 1
  · intro j
    change 1 ≤ 3
    decide
  · intro j
    change Measurable (fun x : Row 1 × Row j.val => x.1 0) ∧
      PolyBounded (fun u : Row 1 => u 0)
    have hm : Measurable (fun x : Row 1 × Row j.val => x.1 0) :=
      (measurable_pi_apply _).comp measurable_fst
    refine ⟨hm, 1, 1, fun u => ?_⟩
    rw [← Real.norm_eq_abs, pow_one, one_mul]
    exact (norm_le_pi_norm u (0 : Fin 1)).trans (le_add_of_nonneg_left zero_le_one)

lemma witness_interp : PolyMoments (exactWitness.pop 3).law ∧
    H1 (exactWitness.pop 3).law (exactWitness.pop 3).θ witnessTest := by
  refine ⟨(probability_moments_pop standing_exactWitness 3 le_rfl).2,
    h1_parameterFree (measurable_pi_apply (2 : Fin 3)) ⟨1, 1, fun u => ?_⟩ _ _⟩
  simp only [pow_one, one_mul]
  exact (norm_le_pi_norm u 2).trans (le_add_of_nonneg_left (by norm_num))

lemma witness_cutoff :
    H2b (exactWitness.pop 1).law (0 : Row 1 →L[ℝ] Row 1)
      (0 : Row 1) (fun x => x.1.2 0 + x.2 0) := by
  let ν := (exactWitness.pop 1).law
  letI : IsProbabilityMeasure ν := (probability_moments_pop standing_exactWitness 1 (by decide)).1
  let D : ℝ → Row 1 → ℝ := fun r _ => 2*r
  have hEnv : Envelope ν 1 D := by
    refine ⟨one_pos, ⟨2, 0, fun r hr hr₁ => ⟨measurable_const, fun u => ?_⟩⟩,
      fun r _ _ => integrable_const _, ?_⟩
    · simp only [D,pow_zero,mul_one]
      constructor <;> linarith
    · have hc : Continuous (fun r : ℝ => 2*r) := continuous_const.mul continuous_id
      have h : Tendsto (fun r : ℝ => 2*r) (𝓝[Set.Ioi 0] 0) (𝓝 0) := by
        simpa only [mul_zero] using (hc.tendsto (0:ℝ)).mono_left nhdsWithin_le_nhds
      simpa [D,ν,integral_const] using h
  have hMe : Measurable (fun x : (Row 1 × Row 1) × Row 1 => x.1.2 0 + x.2 0) :=
    ((measurable_pi_apply _).comp (measurable_snd.comp measurable_fst)).add
      ((measurable_pi_apply _).comp measurable_snd)
  refine ⟨1, 1, 1, ∅, D, hMe, hEnv, MeasurableSet.empty, measure_empty, ?_, ?_⟩
  · intro u v t ht
    have h₁ := norm_le_pi_norm v 0
    have h₂ := norm_le_pi_norm t 0
    have ht' : ‖t‖ ≤ 1 := by simpa using ht
    rw [pow_one, one_mul]
    exact (abs_add_le _ _).trans (by rw [← Real.norm_eq_abs, ← Real.norm_eq_abs]; linarith [norm_nonneg u])
  · intro r hr hr₁ u hu v t hv ht
    have hv' : ‖v‖ ≤ r := by simpa using hv
    have ht' : ‖t‖ ≤ r := by simpa using ht
    have h₁ : |v 0| ≤ r := by
      simpa only [Real.norm_eq_abs] using (norm_le_pi_norm v (0 : Fin 1)).trans hv'
    have h₂ : |t 0| ≤ r := by
      simpa only [Real.norm_eq_abs] using (norm_le_pi_norm t (0 : Fin 1)).trans ht'
    simp only [ContinuousLinearMap.zero_apply, Pi.zero_apply, add_zero, sub_zero]
    exact (abs_add_le _ _).trans (by
      dsimp [D]
      linarith only [h₁, h₂])

lemma witness_smoothing :
    Measurable (fun x : Row 1 × ℝ => if 0 < x.2 then (1 : ℝ) else 0) ∧
    ∀ (u : Row 1) (y : ℝ), |(if 0 < y then (1 : ℝ) else 0)| ≤ 1 * (1 + ‖u‖ + |y|) ^ (0 : ℕ) := by
  refine ⟨measurable_const.ite (measurableSet_lt measurable_const measurable_snd) measurable_const, ?_⟩
  intro u y
  split_ifs <;> norm_num

lemma witness_selector : ∃ q : ℕ ≃ ℚ, selectorTarget q ≠ ∅ := by
  let q : ℕ ≃ ℚ := (Denumerable.eqv ℚ).symm
  exact ⟨q, (baire_target_regular q).2.2.1.nonempty_iff.2 inferInstance |>.ne_empty⟩

/-- The square samples of the positive initial Gaussian coordinate and its empirical mean. -/
def transferWitness : Sample ℕ 1 1 where
  Ω n := Idx 1 (n+1) → ℝ
  measurableSpace _ := inferInstance
  P n := matsLaw 1 (n+1)
  size n := n+1
  row n i W := exactWitness.run (n+1) 1 W i
  param n W := exactWitness.evalScalars (exactWitness.run (n+1) 1 W)

lemma witness_transfer :
    TransferReady transferWitness (exactWitness.pop 1).law (exactWitness.pop 1).θ
      atTop (fun n => n+1) (fun _ => Set.univ) (fun _ => Set.univ) ∧
    PolyMoments (exactWitness.pop 1).law ∧
    H1 (exactWitness.pop 1).law (exactWitness.pop 1).θ (fun x => x.1 0 + x.2 0) := by
  sorry

end TensorEngine.BorelFeedback
