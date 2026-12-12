import Mathlib.Data.Rat.Denumerable
import TensorEngine.Proofs.Blocks.Witness
import TensorEngine.Proofs.BorelFeedback.ModeGeometry
import TensorEngine.Proofs.BorelFeedback.GaussianColumn
import TensorEngine.Proofs.BorelFeedback.FirstRepeat
import TensorEngine.Proofs.BorelFeedback.Counterexamples
import TensorEngine.Proofs.BorelFeedback.RankModel
import TensorEngine.Proofs.BorelFeedback.PopulationRetained
import TensorEngine.Proofs.BorelFeedback.FrozenPopulation
import TensorEngine.Proofs.BorelFeedback.ScalarInstructions
import TensorEngine.Proofs.Programs.Measurable.WitnessLimit
import TensorEngine.Proofs.BorelFeedback.Transfer
import TensorEngine.Proofs.BorelFeedback.Master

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

private lemma exactWitness_theta_one : (exactWitness.pop 1).θ = 0 := by
  funext j
  rw [population_instruction (P := exactWitness) j (k := 1) rfl]
  change (∫ u, u 0 ∂(exactWitness.pop 1).law) = _
  exact first_pop_mean exactWitness rfl

private lemma exactWitness_pivot_zero : 0 < exactWitness.pivot 0 := by
  rw [pivot_zero_of_const_one exactWitness (fun _ => rfl)]
  exact one_pos

private lemma exactWitness_same_one : exactWitness.same 1 = {0} := by
  ext a
  change a ∈ Programs.Measurable.retained exactWitness.mat exactWitness.tr 1 exactWitness.freeze
    (exactWitness.pop 1).law (cls exactWitness.mat exactWitness.tr 1) ↔ _
  rw [mem_retained_population standing_exactWitness (by decide)]
  simp only [Finset.mem_singleton]
  constructor
  · intro h
    omega
  · rintro rfl
    exact ⟨by decide, rfl, exactWitness_pivot_zero⟩

private lemma exactWitness_freeze_zero (u : Row 0) : exactWitness.freeze 0 u = 1 := rfl

private lemma exactWitness_freeze_one (u : Row 1) : exactWitness.freeze 1 u = 1 := rfl

private lemma exactWitness_coef_one : exactWitness.coef 1 0 = 1 := by
  let Γ := Programs.Measurable.popGram 1 exactWitness.freeze (exactWitness.pop 1).law
  letI := (probability_moments_pop standing_exactWitness 1 (by decide)).1
  have h00 : Γ 0 0 = 1 := by
    simp [Γ, Programs.Measurable.popGram, inp, exactWitness_freeze_zero]
  have h01 : Γ 0 1 = 1 := by
    simp [Γ, Programs.Measurable.popGram, inp, exactWitness_freeze_zero, exactWitness_freeze_one]
  have hDet : IsUnit (Programs.Measurable.gramMat Γ (exactWitness.same 1)).det :=
    Programs.Measurable.isUnit_det_gramMat_retained
      (memLp_population_inp standing_exactWitness 1 (by decide)) subset_rfl
  have hmem : 0 ∈ exactWitness.same 1 := by simp [exactWitness_same_one]
  have he := Programs.Measurable.sum_mul_solveMat hDet (fun i => Γ i 1) hmem
  change (∑ j ∈ exactWitness.same 1, Γ 0 j * exactWitness.coef 1 j) = Γ 0 1 at he
  simpa only [exactWitness_same_one, Finset.sum_singleton, h00, h01, one_mul] using he

private lemma exactWitness_pivot_one : exactWitness.pivot 1 = 0 := by
  have hr (u : Row 1) :
      Programs.Measurable.resStar exactWitness.mat exactWitness.tr 1 exactWitness.freeze
        (exactWitness.pop 1).law u = 0 := by
    change inp 1 exactWitness.freeze 1 1 u -
      ∑ j ∈ exactWitness.same 1, exactWitness.coef 1 j * inp 1 exactWitness.freeze 1 j u = 0
    simp [exactWitness_same_one, exactWitness_coef_one, inp, exactWitness_freeze_zero, exactWitness_freeze_one]
  simp only [Program.pivot, Programs.Measurable.qStar, hr, zero_pow (by decide : (2:ℕ) ≠ 0), integral_zero]

private lemma exactWitness_pivot_two : 0 < exactWitness.pivot 2 := by
  have hS : exactWitness.same 2 = ∅ := by
    ext j
    change j ∈ Programs.Measurable.retained exactWitness.mat exactWitness.tr 1 exactWitness.freeze
        (exactWitness.pop 2).law (cls exactWitness.mat exactWitness.tr 2) ↔ j ∈ (∅ : Finset ℕ)
    rw [Programs.Measurable.mem_retained_iff]
    constructor
    · rintro ⟨hj, hc, _⟩
      interval_cases j
      · exact ((by decide : cls exactWitness.mat exactWitness.tr 0 ≠ cls exactWitness.mat exactWitness.tr 2) hc).elim
      · exact ((by decide : cls exactWitness.mat exactWitness.tr 1 ≠ cls exactWitness.mat exactWitness.tr 2) hc).elim
    · simp
  have hθ : (exactWitness.pop 2).θ = 0 := by
    funext j
    rw [population_scalar_preserved exactWitness j (j := 1) (k := 2) le_rfl (by decide), exactWitness_theta_one]
  have hF (u : Row 2) : exactWitness.freeze 2 u = u 0 := by
    unfold Program.freeze
    rw [hθ]
    change (1 + (0:ℝ)) * eg u 0 = u 0
    simp [eg]
  have hr (u : Row 2) :
      Programs.Measurable.resStar exactWitness.mat exactWitness.tr 1 exactWitness.freeze
        (exactWitness.pop 2).law u = u 0 := by
    change inp 1 exactWitness.freeze 2 2 u -
      ∑ a ∈ exactWitness.same 2, exactWitness.coef 2 a * inp 1 exactWitness.freeze 2 a u = u 0
    simp only [hS, Finset.sum_empty, sub_zero, inp, dite_eq_left le_rfl, Pi.one_apply, one_mul, hF]
    rfl
  have hν := population_law_restrRow standing_exactWitness (show 1 ≤ 2 by decide) (by decide : 2 ≤ 3)
  have hm := integral_map (μ := (exactWitness.pop 2).law) (φ := GenX.restrRow (show 1 ≤ 2 by decide))
    (GenX.measurable_restrRow (show 1 ≤ 2 by decide)).aemeasurable
    (f := fun u : Row 1 => u 0 ^ 2)
    (((measurable_pi_apply 0).pow_const 2).aestronglyMeasurable)
  rw [hν] at hm
  have hm' : (∫ u : Row 1, u 0 ^ 2 ∂(exactWitness.pop 1).law) =
      ∫ u : Row 2, u 0 ^ 2 ∂(exactWitness.pop 2).law := hm
  have hbase : (∫ u : Row 1, u 0 ^ 2 ∂(exactWitness.pop 1).law) = 1 := by
    rw [first_pop_constant_law exactWitness rfl,
      Programs.Measurable.integral_limLaw_one (fun _ => measurable_const) (by norm_num)
        ((measurable_pi_apply 0).pow_const 2)]
    exact standard_gaussian_square
  simp only [Program.pivot, Programs.Measurable.qStar, hr, ← hm', hbase]
  exact one_pos

lemma witness_11a :
    ConstantHyp exactWitness 3 ∧ H1 (exactWitness.pop 3).law (exactWitness.pop 3).θ witnessTest ∧
    0 < exactWitness.pivot 0 ∧ exactWitness.pivot 1 = 0 ∧ 0 < exactWitness.pivot 2 := by
  refine ⟨⟨standing_exactWitness, ⟨?_, ?_⟩, ?_⟩, ?_, ?_, ?_, ?_⟩
  · intro k hk
    interval_cases k
    · exact h1_const _ _ 1
    · exact h1_const _ _ 1
    · have hprob := probability_moments_pop standing_exactWitness 2 (by decide)
      letI := hprob.1
      let ν := (exactWitness.pop 2).law
      let θ := (exactWitness.pop 2).θ
      have hparam : H1 ν θ (fun x => 1 + x.2 0) := by
        simpa only [one_mul] using h1_linear (h1_const ν θ 1) (h1_parameter_coord ν θ 0) 1 1
      have hrow := h1_parameterFree (measurable_eg 2 0) (polyBounded_eg 0) ν θ
      exact h1_product hprob.2 hparam hrow
  · intro j
    change H1 (exactWitness.pop 1).law (exactWitness.pop 1).θ (fun x : Row 1 × Row 1 => x.1 0)
    refine h1_parameterFree (measurable_pi_apply 0) ⟨1, 1, fun u => ?_⟩ _ _
    rw [← Real.norm_eq_abs, pow_one, one_mul]
    exact (norm_le_pi_norm u (0 : Fin 1)).trans (le_add_of_nonneg_left zero_le_one)
  · intro k hk hz
    have hk1 : k = 1 := by
      interval_cases k
      · exact (exactWitness_pivot_zero.ne' hz).elim
      · rfl
      · exact (exactWitness_pivot_two.ne' hz).elim
    subst k
    refine ⟨1, zero_lt_one, ∅, MeasurableSet.empty, measure_empty, ?_⟩
    intro u hu t ht
    rw [exactWitness_same_one, Finset.sum_singleton, exactWitness_coef_one]
    change (1 : ℝ) = 1*1
    norm_num
  · exact h1_parameterFree (measurable_pi_apply 2) ⟨1, 1, fun u => by
      rw [← Real.norm_eq_abs, pow_one, one_mul]
      exact (norm_le_pi_norm u (2 : Fin 3)).trans (le_add_of_nonneg_left zero_le_one)⟩ _ _
  · exact exactWitness_pivot_zero
  · exact exactWitness_pivot_one
  · exact exactWitness_pivot_two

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

private def singletonRow (x : ℝ) : Row 1 := fun _ => x

private lemma measurable_singletonRow : Measurable singletonRow :=
  measurable_pi_iff.2 fun _ => measurable_id

private lemma first_pop_gaussian_map {M L : ℕ} (P : Program M L) (h0 : P.freeze 0 Fin.elim0 = 1) :
    (P.pop 1).law = (gaussianReal 0 1).map singletonRow := by
  ext B hB
  rw [first_pop_constant_law P h0]
  let μ := Programs.Measurable.limLaw P.mat P.tr 1 (fun _ _ => 1) 1 1
  let γ := gaussianReal 0 1
  haveI : IsProbabilityMeasure μ :=
    Programs.Measurable.isProbabilityMeasure_limLaw (fun _ => measurable_const) 1
  haveI : IsProbabilityMeasure (γ.map singletonRow) :=
    (Measure.isProbabilityMeasure_map_iff measurable_singletonRow.aemeasurable).2 inferInstance
  have hm : Measurable (B.indicator (fun _ => (1:ℝ))) := measurable_const.indicator hB
  have he := Programs.Measurable.integral_limLaw_one (mat := P.mat) (tr := P.tr) (σ := 1)
    (φ := fun _ _ => 1) (fun _ => measurable_const) (by norm_num) hm
  change (∫ x, B.indicator (fun _ => (1:ℝ)) x ∂μ) =
    ∫ z, B.indicator (fun _ => (1:ℝ)) (singletonRow z) ∂γ at he
  rw [integral_indicator_const 1 hB, smul_eq_mul, mul_one,
    ← integral_map measurable_singletonRow.aemeasurable hm.aestronglyMeasurable,
    integral_indicator_const 1 hB, smul_eq_mul, mul_one] at he
  exact (ENNReal.ofReal_toReal (measure_ne_top μ B)).symm.trans
    ((congrArg ENNReal.ofReal he).trans (ENNReal.ofReal_toReal (measure_ne_top _ _)))

private lemma first_pop_not_const {M L : ℕ} (P : Program M L) (h0 : P.freeze 0 Fin.elim0 = 1)
    (b : ℝ) : ¬ ∀ᵐ u ∂(P.pop 1).law, u 0 = b := by
  rw [first_pop_gaussian_map P h0]
  intro h
  have h' := (ae_map_iff measurable_singletonRow.aemeasurable
    (measurableSet_eq_fun (measurable_pi_apply (0 : Fin 1)) measurable_const)).1 h
  letI : NullSingletonClass (gaussianReal 0 1) := nullSingletonClass_gaussianReal one_ne_zero
  have hnot : ∀ᵐ z ∂gaussianReal 0 1, z ≠ b := by
    apply ae_iff.2
    rw [show {z : ℝ | ¬ z ≠ b} = {b} by ext z; simp, measure_singleton]
  have hh : ∀ᵐ z ∂gaussianReal 0 1, False := by
    filter_upwards [h', hnot] with z hz hn
    exact hn hz
  have hEq : gaussianReal 0 1 = 0 := by simpa using hh
  simpa using congrArg (fun μ : Measure ℝ => μ Set.univ) hEq

private lemma positivePart_eq_max (x : ℝ) : (if 0 < x then x else 0) = max x 0 := by
  split_ifs with hx
  · exact (max_eq_left hx.le).symm
  · exact (max_eq_right (le_of_not_gt hx)).symm

private lemma pl_max_coord {n : ℕ} (j : Fin n) :
    Limits.PseudoLipschitz (fun u => max (u j) 0) 1 0 := by
  intro u v
  simpa only [pow_zero, one_mul, ← Real.norm_eq_abs, Pi.sub_apply] using
    (abs_max_sub_max_le_abs (u j) (v j) 0).trans
      (by simpa only [Real.norm_eq_abs, Pi.sub_apply] using norm_le_pi_norm (u-v) j)

private lemma pl_one_add {n : ℕ} {f : Row n → ℝ} {C : ℝ} {p : ℕ}
    (h : Limits.PseudoLipschitz f C p) : Limits.PseudoLipschitz (fun u => 1 + f u) C p := by
  intro u v
  simpa only [add_sub_add_left_eq_sub] using h u v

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

private lemma prefix_theta_one : (prefixWitness.pop 1).θ = 0 := by
  funext j
  rw [population_instruction (P := prefixWitness) j (k := 1) rfl]
  change (∫ u, u 0 ∂(prefixWitness.pop 1).law) = 0
  exact first_pop_mean prefixWitness rfl

private lemma prefix_theta_two : (prefixWitness.pop 2).θ = 0 := by
  funext j
  rw [population_scalar_preserved prefixWitness j (j := 1) (k := 2) le_rfl (by decide),
    prefix_theta_one]

private lemma standing_prefixWitness : Standing prefixWitness 3 := by
  refine ⟨?_, ?_, fun _ => by change 1 ≤ 3; decide, ?_⟩
  · intro k hk
    interval_cases k
    · exact measurable_const
    · simp only [prefixWitness, le_rfl, dite_true, ite_true, positivePart_eq_max]
      exact ((((measurable_pi_apply _).comp measurable_snd).max measurable_const).mul
        ((measurable_eg 1 0).comp measurable_fst)).const_add 1
    · simp only [prefixWitness, show 1 ≤ 2 by decide, dite_true, show (2:ℕ) ≠ 1 by decide, ite_false]
      exact ((measurable_pi_apply _).comp measurable_snd).const_add 1 |>.mul
        ((measurable_eg 2 1).comp measurable_fst)
  · intro k hk
    interval_cases k
    · exact PolyBounded.const 1
    · unfold Program.freeze
      rw [prefix_theta_one]
      simpa [Program.input, prefixWitness] using (PolyBounded.const (k := 1) 1)
    · unfold Program.freeze
      rw [prefix_theta_two]
      simpa [Program.input, prefixWitness] using (polyBounded_eg (k := 2) 1)
  · intro j
    change Measurable (fun x : Row 1 × Row j.val => x.1 0) ∧ PolyBounded (fun u : Row 1 => u 0)
    exact ⟨(measurable_pi_apply _).comp measurable_fst, by simpa [eg] using
      (polyBounded_eg (k := 1) 0)⟩

private lemma prefix_repeat :
    prefixWitness.same 1 = {0} ∧ prefixWitness.coef 1 0 = 1 ∧ prefixWitness.pivot 1 = 0 ∧
      ∀ᵐ u ∂(prefixWitness.pop 2).law, u 1 = u 0 := by
  apply first_repeat_geometry standing_prefixWitness (by decide) rfl
    (show 0 < prefixWitness.pivot 0 by rw [pivot_zero_of_const_one _ (fun _ => rfl)]; exact one_pos)
    (fun _ => rfl)
  intro u
  unfold Program.freeze
  rw [prefix_theta_one]
  simp [Program.input, prefixWitness]

private lemma prefix_pivot_two : 0 < prefixWitness.pivot 2 := by
  refine pivot_pos_of_nonconstant standing_prefixWitness (by decide) ?_ (fun _ => rfl) ?_
  · intro a ha
    have h := (mem_retained_population standing_prefixWitness (by decide : 2 < 3)).1 ha
    have ha₂ := h.1
    interval_cases a
    · simp
    · rw [prefix_repeat.2.2.1] at h
      exact ((lt_irrefl 0) h.2.2).elim
  · refine prefix_two_nonconstant standing_prefixWitness (by decide) (first_pop_not_const _ rfl)
      (F := prefixWitness.freeze 2) (q := 1) one_ne_zero ?_
    filter_upwards [prefix_repeat.2.2.2] with u hu
    unfold Program.freeze
    rw [prefix_theta_two]
    simpa [Program.input, prefixWitness, eg] using hu

private lemma prefix_osc_integrands :
    prefixWitness.integrands 3 (fun _ F => prefixWitness.osc F) := by
  refine ⟨fun k hk => ?_, fun j => ?_⟩
  · interval_cases k
    · have h := (reduced_probability_moments standing_prefixWitness 0 (by decide)).2
      exact (oscillation_algebra h (prefixWitness.surrogate Set.univ 0)).1 1
    · change prefixWitness.osc (fun x : Row 1 × Row 1 =>
        1 + (if 0 < x.2 0 then x.2 0 else 0) * x.1 0)
      simp only [positivePart_eq_max]
      simpa only [Fin.append_left, Fin.append_right] using
        packed_pseudoLipschitz_osc_before standing_prefixWitness (by decide : 1 ≤ 3)
          (pl_one_add (TensorEngine.Programs.PseudoLipschitz.mul' (pl_max_coord (Fin.natAdd 1 (0 : Fin 1))) (Blocks.pl_coord (Fin.castAdd 1 (0 : Fin 1)))))
    · change prefixWitness.osc (fun x : Row 2 × Row 1 => (1 + x.2 0) * x.1 1)
      simpa only [Fin.append_left, Fin.append_right] using
        packed_pseudoLipschitz_osc_before standing_prefixWitness (by decide : 2 ≤ 3)
          (TensorEngine.Programs.PseudoLipschitz.mul' (pl_one_add (Blocks.pl_coord (Fin.natAdd 2 (0 : Fin 1)))) (Blocks.pl_coord (Fin.castAdd 1 (1 : Fin 2))))
  · change prefixWitness.osc (fun x : Row 1 × Row 1 => x.1 0)
    simpa only [Fin.append_left] using packed_pseudoLipschitz_osc_before standing_prefixWitness
      (by decide : 1 ≤ 3) (Blocks.pl_coord (Fin.castAdd 1 (0 : Fin 1)))

private lemma first_affine_xin {M n : ℕ} (P : Program M 1) (w : Fin M) (g : ℝ → ℝ)
    (hm : P.mat 0 = w) (ht : P.tr 0 = false) (h₀ : ∀ u t, P.input 0 u t = 1)
    (h₁ : ∀ u t, P.input 1 u t = 1 + g (t 0) * u 0)
    (he : ∀ G : Fin n → Row 1, P.evalScalars G 0 = avg fun i => G i 0)
    (W : Idx M n → ℝ) :
    GenX.xin P.X (P.run n 3 W) 0 = 1 ∧
    GenX.xin P.X (P.run n 3 W) 1 = fun i => 1 + g (avg (gaussianColumn w W)) * gaussianColumn w W i := by
  have hG : (fun i => GenX.restrRow (show 1 ≤ 3 by decide) (P.run n 3 W i)) = P.run n 1 W :=
    GenX.gvarsT_restrict P.mat P.tr P.X W (show 1 ≤ 3 by decide)
  have hz (i : Fin n) : P.run n 1 W i 0 = gaussianColumn w W i := by
    rw [first_run_const P ht (fun G j => h₀ (G j) _), hm]
    rfl
  refine ⟨?_, ?_⟩
  · funext i
    simp [GenX.xin, Program.X, h₀]
  · unfold GenX.xin
    rw [dite_eq_left (show 1 ≤ 3 by decide)]
    change P.X 1 (fun i => GenX.restrRow _ (P.run n 3 W i)) = _
    rw [hG]
    funext i
    rw [Program.X, h₁, he]
    simp only [hz]

lemma prefix_witness_hypotheses :
    Standing prefixWitness 3 ∧ prefixWitness.integrands 3 (fun _ F => prefixWitness.osc F) ∧
    Measurable prefixTest ∧ prefixWitness.osc prefixTest ∧
    ¬ ∃ c : Coefficients 1, HybridHyp prefixWitness 3 ∅ c := by
  refine ⟨standing_prefixWitness, prefix_osc_integrands, (measurable_pi_apply _).comp measurable_fst, ?_, ?_⟩
  · change prefixWitness.osc (fun x : Row 3 × Row 1 => x.1 1)
    simpa only [Fin.append_left] using packed_pseudoLipschitz_osc standing_prefixWitness
      (Blocks.pl_coord (Fin.castAdd 1 (1 : Fin 3)))
  · apply no_hybrid_first_affine (j := 0) (by rw [prefix_theta_one]; rfl)
      (show 0 < prefixWitness.pivot 0 by rw [pivot_zero_of_const_one _ (fun _ => rfl)]; exact one_pos)
      prefix_repeat.1 prefix_repeat.2.2.1 (by decide) (fun _ _ => rfl) ?_ (first_pop_not_const _ rfl)
    intro u t ht
    change 1 + (if 0 < t 0 then t 0 else 0) * eg u 0 = _
    simp [ht, eg]

lemma prefix_witness_rank_probability :
    ∀ n ≥ 2, (matsLaw 1 n) (prefixWitness.run n 3 ⁻¹' prefixWitness.rankEvent) = 1/2 := by
  intro n hn
  have hp₀ : 0 < prefixWitness.pivot 0 := by
    rw [pivot_zero_of_const_one _ (fun _ => rfl)]
    exact one_pos
  have he := gaussianColumn_mean_nonpos (M := 1) (n := n) 0 (by omega)
  refine (measure_congr ?_).trans he
  filter_upwards [gaussianColumn_injective_ae (M := 1) (n := n) 0] with W hW
  let i : Fin n := ⟨0, by omega⟩
  let j : Fin n := ⟨1, by omega⟩
  have hij : i ≠ j := by intro h; simpa [i,j] using congrArg Fin.val h
  have hnc : ∃ i j, gaussianColumn (M := 1) 0 W i ≠ gaussianColumn 0 W j := ⟨i,j,fun h => hij (hW h)⟩
  obtain ⟨hX₀,hX₁⟩ := first_affine_xin prefixWitness 0 (fun m => if 0 < m then m else 0)
    rfl rfl (fun _ _ => rfl) (fun u t => by simp [Program.input, prefixWitness, eg])
    (fun G => by rw [evalScalars_instruction (P := prefixWitness) G 0 (by decide)]; rfl) W
  have hspan := first_affine_inSpan_iff prefix_repeat.1 hX₀ hX₁ hnc
  change (prefixWitness.run n 3 W ∈ prefixWitness.rankEvent) =
    (avg (gaussianColumn (M := 1) 0 W) ≤ 0)
  apply propext
  constructor
  · intro h
    have he := hspan.1 (h 1 (by decide) prefix_repeat.2.2.1)
    by_contra! hn
    simpa [hn, hn.ne'] using he
  · intro h a ha hq
    interval_cases a
    · exact (hp₀.ne' hq).elim
    · exact hspan.2 (if_neg (not_lt_of_ge h))
    · exact (prefix_pivot_two.ne' hq).elim

lemma witness_13 :
    Standing prefixWitness 3 ∧ prefixWitness.integrands 3 (fun _ F => prefixWitness.osc F) ∧
    Measurable prefixTest ∧ prefixWitness.osc prefixTest ∧
    (¬ ∃ c : Coefficients 1, HybridHyp prefixWitness 3 ∅ c) ∧
    ∀ n ≥ 2, (matsLaw 1 n) (prefixWitness.run n 3 ⁻¹' prefixWitness.rankEvent) = 1/2 :=
  ⟨prefix_witness_hypotheses.1, prefix_witness_hypotheses.2.1, prefix_witness_hypotheses.2.2.1,
    prefix_witness_hypotheses.2.2.2.1, prefix_witness_hypotheses.2.2.2.2, prefix_witness_rank_probability⟩

private lemma dead_theta_one : (deadWitness.pop 1).θ = 0 := by
  funext j
  rw [population_instruction (P := deadWitness) j (k := 1) rfl]
  change (∫ u, u 0 ∂(deadWitness.pop 1).law) = 0
  exact first_pop_mean deadWitness rfl

private lemma standing_deadWitness : Standing deadWitness 3 := by
  refine ⟨?_, ?_, fun _ => by change 1 ≤ 3; decide, ?_⟩
  · intro k hk
    interval_cases k
    · exact measurable_const
    · simp only [deadWitness, le_rfl, dite_true, ite_true]
      exact (((measurable_pi_apply _).comp measurable_snd).mul
        ((measurable_eg 1 0).comp measurable_fst)).const_add 1
    · simp only [deadWitness, show 1 ≤ 2 by decide, dite_true, show (2:ℕ) ≠ 1 by decide, ite_false]
      exact ((measurable_eg 2 0).comp measurable_fst).add ((measurable_eg 2 1).comp measurable_fst)
  · intro k hk
    interval_cases k
    · exact PolyBounded.const 1
    · unfold Program.freeze
      rw [dead_theta_one]
      simpa [Program.input, deadWitness] using (PolyBounded.const (k := 1) 1)
    · exact (polyBounded_eg (k := 2) 0).add (polyBounded_eg (k := 2) 1)
  · intro j
    change Measurable (fun x : Row 1 × Row j.val => x.1 0) ∧ PolyBounded (fun u : Row 1 => u 0)
    exact ⟨(measurable_pi_apply _).comp measurable_fst, by simpa [eg] using
      (polyBounded_eg (k := 1) 0)⟩

private lemma dead_pivot_zero : 0 < deadWitness.pivot 0 := by
  rw [pivot_zero_of_const_one _ (fun _ => rfl)]
  exact one_pos

private lemma dead_repeat :
    deadWitness.same 1 = {0} ∧ deadWitness.coef 1 0 = 1 ∧ deadWitness.pivot 1 = 0 ∧
      ∀ᵐ u ∂(deadWitness.pop 2).law, u 1 = u 0 := by
  apply first_repeat_geometry standing_deadWitness (by decide) rfl dead_pivot_zero (fun _ => rfl)
  intro u
  unfold Program.freeze
  rw [dead_theta_one]
  simp [Program.input, deadWitness]

private lemma dead_pivot_two : 0 < deadWitness.pivot 2 := by
  refine pivot_pos_of_nonconstant standing_deadWitness (by decide) ?_ (fun _ => rfl) ?_
  · intro a ha
    have h := (mem_retained_population standing_deadWitness (by decide : 2 < 3)).1 ha
    have ha₂ := h.1
    interval_cases a
    · simp
    · rw [dead_repeat.2.2.1] at h
      exact ((lt_irrefl 0) h.2.2).elim
  · refine prefix_two_nonconstant standing_deadWitness (by decide) (first_pop_not_const _ rfl)
      (F := deadWitness.freeze 2) (q := 2) (by norm_num) ?_
    filter_upwards [dead_repeat.2.2.2] with u hu
    change u 0 + u 1 = 2 * u 0
    linarith

private lemma dead_strict_pivots {k : ℕ} (hk : k < 3) (hz : deadWitness.pivot k = 0) : k = 1 := by
  interval_cases k
  · exact (dead_pivot_zero.ne' hz).elim
  · rfl
  · exact (dead_pivot_two.ne' hz).elim

private lemma dead_full_osc {k : ℕ} (hk : k ≤ 3) {F : Row k × Row 1 → ℝ}
    (h : deadWitness.osc F) : deadWitness.deadOsc {1} (fun k _ => deadWitness.coef k) F := by
  have hD : deadWitness.deadAt {1} k = deadWitness.deadAt Set.univ k := by
    ext j
    simp only [Program.deadAt, Finset.mem_filter, Set.mem_univ, and_true, Set.mem_singleton_iff]
    exact ⟨And.left, fun hj => ⟨hj, dead_strict_pivots (j.isLt.trans_le hk) ((Finset.mem_filter.1 hj).2)⟩⟩
  let D := deadWitness.pos k
  let T := deadWitness.deadAt {1} k
  let merger (S : Finset (Fin k)) (u : Row (Fintype.card ↑D)) (v : Row (Fintype.card ↑S)) : Row k :=
    fun j => if j ∈ D then picked D u j.val else picked S v j.val
  let withDead (S : Finset (Fin k)) : Prop :=
    H2b (deadWitness.reducedLaw k)
      (LinearMap.toContinuousLinearMap (Matrix.toLin' (Matrix.of fun i j =>
        let m := ((Fintype.equivFin ↑S).symm i).val
        let a := ((Fintype.equivFin ↑D).symm j).val
        if a.val ∈ deadWitness.same m.val then deadWitness.coef m.val a.val else 0)))
      (deadWitness.pop k).θ (fun x => F (merger S x.1.1 x.1.2, x.2))
  have hh : withDead T := by
    change withDead (deadWitness.deadAt {1} k)
    rw [hD]
    exact h
  have he (t : Row 1) (u : Row (Fintype.card ↑D)) (v : Row (Fintype.card ↑T)) :
      deadWitness.embed {1} (fun a _ => deadWitness.coef a) k t u v = merger T u v := by
    funext j
    by_cases hj : j ∈ D
    · simp [Program.embed, merger, D] at hj ⊢
      simp [hj]
    · have hp : ¬ 0 < deadWitness.pivot j.val := fun h => hj (by simp [D,Program.pos,h])
      have hz : deadWitness.pivot j.val = 0 :=
        le_antisymm (le_of_not_gt hp) (integral_nonneg fun _ => sq_nonneg _)
      have hd : j ∈ T := by
        change j ∈ deadWitness.deadAt {1} k
        rw [hD]
        simp [Program.deadAt, Program.zeros, hz]
      change j ∉ deadWitness.pos k at hj
      change j ∈ deadWitness.deadAt {1} k at hd
      simp [Program.embed, merger, D, T, hj, hd]
  unfold Program.deadOsc
  simp_rw [he]
  exact hh

private lemma pl_add_coords {n : ℕ} (i j : Fin n) :
    Limits.PseudoLipschitz (fun u => u i + u j) 2 0 := by
  intro u v
  rw [show u i + u j - (v i + v j) = (u i - v i) + (u j - v j) by ring]
  have hi : |u i - v i| ≤ ‖u-v‖ := by simpa only [Real.norm_eq_abs, Pi.sub_apply] using norm_le_pi_norm (u-v) i
  have hj : |u j - v j| ≤ ‖u-v‖ := by simpa only [Real.norm_eq_abs, Pi.sub_apply] using norm_le_pi_norm (u-v) j
  exact (abs_add_le _ _).trans (by simp only [pow_zero,mul_one]; linarith)

private lemma dead_osc_integrands :
    deadWitness.integrands 3 (fun _ F => deadWitness.deadOsc {1} (fun k _ => deadWitness.coef k) F) := by
  refine ⟨fun k hk => dead_full_osc hk.le ?_, fun j => ?_⟩
  · interval_cases k
    · have hm := (reduced_probability_moments standing_deadWitness 0 (by decide)).2
      exact (oscillation_algebra hm (deadWitness.surrogate Set.univ 0)).1 1
    · change deadWitness.osc (fun x : Row 1 × Row 1 => 1 + x.2 0 * x.1 0)
      simpa only [Fin.append_left, Fin.append_right] using
        packed_pseudoLipschitz_osc_before standing_deadWitness (by decide : 1 ≤ 3)
          (pl_one_add (TensorEngine.Programs.PseudoLipschitz.mul' (Blocks.pl_coord (Fin.natAdd 1 (0 : Fin 1))) (Blocks.pl_coord (Fin.castAdd 1 (0 : Fin 1)))))
    · change deadWitness.osc (fun x : Row 2 × Row 1 => x.1 0 + x.1 1)
      simpa only [Fin.append_left] using packed_pseudoLipschitz_osc_before standing_deadWitness
        (by decide : 2 ≤ 3) (pl_add_coords (Fin.castAdd 1 (0 : Fin 2)) (Fin.castAdd 1 (1 : Fin 2)))
  · apply dead_full_osc (show 1 ≤ 3 by decide)
    change deadWitness.osc (fun x : Row 1 × Row 1 => x.1 0)
    simpa only [Fin.append_left] using packed_pseudoLipschitz_osc_before standing_deadWitness
      (by decide : 1 ≤ 3) (Blocks.pl_coord (Fin.castAdd 1 (0 : Fin 1)))

lemma witness_12 :
    HybridHyp deadWitness 3 {1} (fun k _ => deadWitness.coef k) ∧
      deadWitness.deadOsc {1} (fun k _ => deadWitness.coef k) witnessTest ∧
      deadWitness.pivot 1 = 0 ∧
      ∀ n ≥ 2, ∀ᵐ W ∂matsLaw 2 n, ¬ deadWitness.inSpan (deadWitness.run n 3 W) 1 := by
  refine ⟨⟨standing_deadWitness, fun _ _ _ _ _ => rfl, fun _ _ _ => measurable_const,
    ?_, ?_, ?_, dead_osc_integrands⟩, ?_, dead_repeat.2.2.1, ?_⟩
  · intro k hk
    have he : k = 1 := hk
    subst k
    exact ⟨by decide, dead_repeat.2.2.1⟩
  · intro k hk j hj hkj
    have he : k = 1 := hk
    subst k
    have hj₂ : j = 2 := by omega
    subst j
    decide
  · intro k hk hz hn
    have he := dead_strict_pivots hk hz
    subst k
    exact (hn (by simp)).elim
  · apply dead_full_osc le_rfl
    change deadWitness.osc (fun x : Row 3 × Row 1 => x.1 2)
    simpa only [Fin.append_left] using packed_pseudoLipschitz_osc standing_deadWitness
      (Blocks.pl_coord (Fin.castAdd 1 (2 : Fin 3)))
  · intro n hn
    filter_upwards [gaussianColumn_mean_ne_zero (M := 2) (n := n) 0 (by omega),
      gaussianColumn_injective_ae (M := 2) (n := n) 0] with W hm hW
    let i : Fin n := ⟨0, by omega⟩
    let j : Fin n := ⟨1, by omega⟩
    have hij : i ≠ j := by intro h; simpa [i,j] using congrArg Fin.val h
    have hnc : ∃ i j, gaussianColumn (M := 2) 0 W i ≠ gaussianColumn 0 W j := ⟨i,j,fun h => hij (hW h)⟩
    obtain ⟨hX₀,hX₁⟩ := first_affine_xin deadWitness 0 id rfl rfl (fun _ _ => rfl)
      (fun u t => by simp [Program.input, deadWitness, eg])
      (fun G => by rw [evalScalars_instruction (P := deadWitness) G 0 (by decide)]; rfl) W
    exact fun h => hm ((first_affine_inSpan_iff dead_repeat.1 hX₀ hX₁ hnc).1 h)

/-- A bounded Borel indicator admitted by both modes branches. -/
def witnessIndicator : Row 3 × Row 1 → ℝ := fun x => if 0 < x.1 0 then 1 else 0

lemma witness_14 : GlobalProgram exactWitness 3 ∧ BoundedTest witnessIndicator ∧
    Measurable witnessIndicator ∧
    (StagePolicy.hybrid ∅ (fun k _ => exactWitness.coef k)).Test exactWitness witnessIndicator := by
  have hmeas : Measurable witnessIndicator :=
    Measurable.ite (measurableSet_lt measurable_const ((measurable_pi_apply 0).comp measurable_fst))
      measurable_const measurable_const
  have hb (x : Row 3 × Row 1) : |witnessIndicator x| ≤ 1 := by
    unfold witnessIndicator
    split_ifs <;> norm_num
  refine ⟨⟨⟨?_, ?_⟩, fun _ => trivial⟩, ⟨1, hb⟩, hmeas, ?_⟩
  · intro k hk
    refine ⟨1, 2, fun u t => ?_⟩
    unfold Program.inputTest Program.input
    simp only [exactWitness, one_mul]
    split_ifs
    · have hv : |t 0| ≤ ‖t‖ := by
        simpa only [Real.norm_eq_abs] using norm_le_pi_norm t (0 : Fin 1)
      have hu : |eg u 0| ≤ ‖u‖ := by
        unfold eg
        split_ifs
        · simpa only [Real.norm_eq_abs] using norm_le_pi_norm u _
        · simp
      have hvt : |1 + t 0| ≤ 1+‖t‖ :=
        ((abs_add_le (1 : ℝ) (t 0)).trans_eq (by rw [abs_one])).trans (add_le_add le_rfl hv)
      rw [abs_mul]
      calc
        _ ≤ (1 + ‖t‖) * ‖u‖ := mul_le_mul hvt hu (abs_nonneg _) (by positivity)
        _ ≤ _ := by nlinarith [mul_nonneg (norm_nonneg t) (norm_nonneg u), norm_nonneg t, norm_nonneg u]
    · rw [abs_one]
      exact one_le_pow₀ (by linarith [norm_nonneg u, norm_nonneg t])
  · intro j
    change GlobalPoly (fun x : Row 1 × Row 1 => x.1 0)
    refine ⟨1, 1, fun u t => ?_⟩
    rw [one_mul, pow_one, ← Real.norm_eq_abs]
    exact (norm_le_pi_norm u (0 : Fin 1)).trans (by linarith [norm_nonneg t])
  · change exactWitness.deadOsc ∅ (fun k _ => exactWitness.coef k) witnessIndicator
    apply (deadOsc_empty_iff exactWitness _ _).2
    have hp : (0 : Fin 3) ∈ exactWitness.pos 3 := by
      have h0 := witness_11a.2.2.1
      simp [Program.pos, h0]
    let F (u : Row (Fintype.card ↑(exactWitness.pos 3))) : ℝ :=
      if 0 < picked (exactWitness.pos 3) u 0 then 1 else 0
    have he :
        exactWitness.comp (fun k _ => exactWitness.coef k) witnessIndicator = fun x => F x.1 := by
      funext x
      simp only [F, witnessIndicator, Program.comp, Program.embed, hp, ite_true, Fin.val_zero]
    rw [he]
    have hm : Measurable (fun u : Row (Fintype.card ↑(exactWitness.pos 3)) =>
        picked (exactWitness.pos 3) u 0) := by
      unfold picked
      split_ifs <;> fun_prop
    refine h1_parameterFree (F := F) (measurable_const.ite (measurableSet_lt measurable_const hm)
      measurable_const) ⟨1, 0, fun u => ?_⟩ _ _
    unfold F
    split_ifs <;> norm_num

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
  have h₀ : (0 : Fin 2) ∈ g4.pos 2 := by simp [Program.pos, g4_pivot_zero]
  have h₁ : (1 : Fin 2) ∉ g4.pos 2 := by simp [Program.pos, g4_pivot_one]
  have hd : (1 : Fin 2) ∉ g4.deadAt ∅ 2 := by simp [Program.deadAt]
  have he (t : Row 1) (u : Row (Fintype.card ↑(g4.pos 2))) :
      g4.embed ∅ g4Coef 2 t u 0 1 = (1+t 0) * g4.embed ∅ g4Coef 2 t u 0 0 := by
    simp [Program.embed, h₀, h₁, hd, g4_same_one, g4Coef]
  have hθ : (g4.pop 2).θ = 0 := by
    funext j
    rw [population_scalar_preserved g4 j (j := 1) (k := 2) le_rfl (by decide), g4_theta_one]
  have hfr (u : Row (Fintype.card ↑(g4.pos 2))) (j : Fin 2) :
      g4.frozenEmbed 2 u j = g4.frozenEmbed 2 u 0 := by
    fin_cases j
    · rfl
    · simp [Program.frozenEmbed, Program.embed, h₀, h₁, hd, g4_same_one, g4_coef_one]
  have hg : populationGram g4 witnessGram = (fun _ _ => 1 : Matrix (Fin 2) (Fin 2) ℝ) := by
    ext a b
    change (∫ u : Row 2, u a * u b ∂(g4.pop 2).law) = 1
    have hs : (∫ u : Row 2, u a * u b ∂(g4.pop 2).law) =
        ∫ u : Row 2, u 0 ^ 2 ∂(g4.pop 2).law := by
      have hm₁ : Measurable (fun u : Row 2 => u a * u b) :=
        (measurable_pi_apply a).mul (measurable_pi_apply b)
      have hm₂ : Measurable (fun u : Row 2 => u 0 ^ 2) := (measurable_pi_apply _).pow_const 2
      rw [← reduced_frozen_pushforward g4_standing 2 le_rfl,
        integral_map (measurable_frozen_embed g4 2).aemeasurable hm₁.aestronglyMeasurable,
        integral_map (measurable_frozen_embed g4 2).aemeasurable hm₂.aestronglyMeasurable]
      apply integral_congr_ae
      exact ae_of_all _ fun u => by simp [Function.comp_def, hfr u a, hfr u b, pow_two]
    have hm := integral_map (μ := (g4.pop 2).law) (φ := GenX.restrRow (show 1 ≤ 2 by decide))
      (GenX.measurable_restrRow (show 1 ≤ 2 by decide)).aemeasurable
      (f := fun u : Row 1 => u 0 ^ 2)
      (((measurable_pi_apply (0 : Fin 1)).pow_const 2).aestronglyMeasurable)
    rw [population_law_restrRow g4_standing (by decide : 1 ≤ 2) le_rfl] at hm
    rw [hs, ← (show (∫ u : Row 1, u 0 ^ 2 ∂(g4.pop 1).law) =
      ∫ u : Row 2, u 0 ^ 2 ∂(g4.pop 2).law from hm), first_pop_constant_law g4 rfl,
      Programs.Measurable.integral_limLaw_one (fun _ => measurable_const) (by norm_num)
        ((measurable_pi_apply (0 : Fin 1)).pow_const 2)]
    exact standard_gaussian_square
  have hker (v : Row 2) : v ∈ matrixKer (populationGram g4 witnessGram) ↔ v 0 + v 1 = 0 := by
    rw [hg]
    unfold matrixKer
    rw [LinearMap.mem_ker]
    change Matrix.mulVec (fun _ _ : Fin 2 => (1 : ℝ)) v = 0 ↔ _
    constructor
    · intro h
      simpa [Matrix.mulVec, dotProduct, Fin.sum_univ_two] using congrFun h 0
    · intro h
      funext j
      simpa [Matrix.mulVec, dotProduct, Fin.sum_univ_two] using h
  refine ⟨g4_strict.1, ?_, measurable_fst, ?_, ?_⟩
  · refine ⟨(measurable_pi_apply 1).comp measurable_fst,
      measurable_pi_iff.2 fun _ => (measurable_pi_apply 0).comp measurable_fst,
      measurable_pi_iff.2 fun _ => (measurable_pi_apply 0).const_add 1,
      1, zero_lt_one, ∅, MeasurableSet.empty, measure_empty, ?_⟩
    intro u _ t _
    simpa [g4Test] using he t u
  · intro j
    change g4.deadOsc ∅ g4Coef (fun x => x.1 j)
    apply (deadOsc_empty_iff g4 g4Coef _).2
    simpa only [Fin.append_left] using
      packed_pseudoLipschitz_comp g4_strict.1 (Blocks.pl_coord (Fin.castAdd 1 j))
  · unfold KernelLifts
    dsimp only
    rw [hθ]
    refine ⟨fun a => ?_, ?_, ?_, 1, zero_lt_one, ∅, MeasurableSet.empty, measure_empty, ?_⟩
    · have hc : Continuous (witnessLift a) := continuous_pi fun j => by
        by_cases hj : j = 0
        · simp only [witnessLift, hj, if_true]
          change Continuous ((fun _ : Row 1 => (1 : ℝ)) + fun a => a 0)
          exact continuous_const.add (continuous_apply _)
        · simpa [witnessLift, hj] using (continuous_const : Continuous (fun _ : Row 1 => (-1 : ℝ)))
      exact ⟨hc.measurable,hc.continuousAt⟩
    · apply (linearIndependent_subsingleton_index_iff (fun a => witnessLift a 0)).2
      intro a ha
      have hz := congrFun ha 0
      norm_num [witnessLift] at hz
    · ext v
      rw [Set.range_unique, Submodule.mem_span_singleton, hker]
      constructor
      · rintro ⟨r,rfl⟩
        simp [witnessLift]
      · intro hv
        refine ⟨v 0, ?_⟩
        funext j
        fin_cases j
        · simp [witnessLift]
        · simp [witnessLift]
          linarith
    · intro u _ t _ a
      simp [Fin.sum_univ_two, witnessLift, witnessGram, he]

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

private lemma transferWitness_row_law (n : ℕ) (i : Fin (n+1)) :
    (transferWitness.P n).map (transferWitness.row n i) = (exactWitness.pop 1).law := by
  have he : transferWitness.row n i = singletonRow ∘ (fun W => gaussianColumn 0 W i) := by
    funext W j
    have hj : j = 0 := Subsingleton.elim _ _
    subst j
    exact first_run_const exactWitness (by decide) (fun _ _ => rfl) W i
  have hm : Measurable (fun W => gaussianColumn (M := 1) 0 W i) :=
    (measurable_pi_apply i).comp (measurable_gaussianColumn 0)
  rw [he]
  change (matsLaw 1 (n+1)).map (singletonRow ∘ (fun W => gaussianColumn 0 W i)) = _
  rw [← Measure.map_map measurable_singletonRow hm]
  change ((matsLaw 1 (n+1)).map (fun W => gaussianColumn 0 W i)).map singletonRow =
    (exactWitness.pop 1).law
  rw [gaussianColumn_coordinate_law 0 i, first_pop_gaussian_map exactWitness rfl]

lemma witness_transfer :
    TransferReady transferWitness (exactWitness.pop 1).law (exactWitness.pop 1).θ
      atTop (fun n => n+1) (fun _ => Set.univ) (fun _ => Set.univ) ∧
    PolyMoments (exactWitness.pop 1).law ∧
    H1 (exactWitness.pop 1).law (exactWitness.pop 1).θ (fun x => x.1 0 + x.2 0) := by
  have hs : Standing exactWitness 1 :=
    ⟨fun k hk => standing_exactWitness.input k (by omega),
      fun k hk => standing_exactWitness.inputGrowth k (by omega),
      fun _ => le_rfl, standing_exactWitness.scalar⟩
  have hconst : ConstantHyp exactWitness 1 := by
    refine ⟨hs, ⟨?_, ?_⟩, ?_⟩
    · intro k hk
      have hk0 : k = 0 := by omega
      subst k
      exact h1_const _ _ 1
    · intro j
      change H1 (exactWitness.pop 1).law (exactWitness.pop 1).θ (fun x : Row 1 × Row 1 => x.1 0)
      refine h1_parameterFree (measurable_pi_apply 0) ⟨1, 1, fun u => ?_⟩ _ _
      rw [← Real.norm_eq_abs, pow_one, one_mul]
      exact (norm_le_pi_norm u (0 : Fin 1)).trans (le_add_of_nonneg_left zero_le_one)
    · intro k hk hz
      have hk0 : k = 0 := by omega
      subst k
      exact (exactWitness_pivot_zero.ne' hz).elim
  have hrow (n : ℕ) (i : Fin (n+1)) : Measurable (transferWitness.row n i) :=
    (measurable_pi_apply i).comp (measurable_run_before hs (n+1) 1 le_rfl)
  have hpars (n : ℕ) : Measurable (transferWitness.param n) :=
    (measurable_evalScalars hs (n+1) 1).comp (measurable_run_before hs (n+1) 1 le_rfl)
  have hν := probability_moments_pop hs 1 le_rfl
  letI := hν.1
  refine ⟨⟨fun n => (inferInstance : IsProbabilityMeasure (matsLaw 1 (n+1))), ⟨hrow,hpars⟩, fun n => ⟨by omega,le_rfl⟩,
    fun _ => ⟨MeasurableSet.univ,MeasurableSet.univ,Set.Subset.rfl⟩, ?_, ?_, ?_, ?_⟩, hν.2, ?_⟩
  · intro s
    exact ⟨0, ENNReal.zero_ne_top, Eventually.of_forall fun _ => by simp⟩
  · intro n B hB hnull i
    rw [Set.univ_inter, ← Measure.map_apply (hrow n i) hB]
    have he := transferWitness_row_law n (show Fin (n+1) from i)
    exact (congrArg (fun μ : Measure (Row 1) => μ B) he).trans hnull
  · intro g hg hp η hη s
    obtain ⟨C,hC,h⟩ := ((borel_feedback_constant.{0} hconst).2 g hg hp).1 η hη s
    refine ⟨C,hC, Eventually.of_forall fun (z : ℕ) => ?_⟩
    change matsLaw 1 (z+1) (Set.univ ∩
        {W | η ≤ |(avg fun i => g (exactWitness.run (z+1) 1 W i)) -
          ∫ u, g u ∂(exactWitness.pop 1).law|}) ≤ C / ((max 1 (z+1) : ℕ) : ℝ≥0∞)^s
    rw [Set.univ_inter, max_eq_right (by omega : 1 ≤ z+1)]
    simpa [Program.stat, Program.center] using h (z+1) (by omega)
  · intro δ hδ s
    have hsrate := ((borel_feedback_constant.{0} hconst).2 (fun _ => 0) measurable_const (PolyBounded.const 0)).2.1
    obtain ⟨C,hC,h⟩ := hsrate δ hδ s
    refine ⟨C,hC,Eventually.of_forall fun (z : ℕ) => ?_⟩
    have hz := h (z+1) (by omega)
    have hsmall :
        (transferWitness.P z) (Set.univ ∩
          {w | δ < ‖transferWitness.param z w - (exactWitness.pop 1).θ‖}) ≤
        matsLaw 1 (z+1) (exactWitness.run (z+1) 1 ⁻¹' (Set.univ ∩
          {G | δ ≤ ‖exactWitness.evalScalars G - (exactWitness.pop 1).θ‖})) := by
      apply measure_mono
      intro W hW
      refine ⟨Set.mem_univ _, ?_⟩
      change δ ≤ ‖exactWitness.evalScalars (exactWitness.run (z+1) 1 W) - (exactWitness.pop 1).θ‖
      exact le_of_lt (show δ < ‖transferWitness.param z W - (exactWitness.pop 1).θ‖ from hW.2)
    simpa [rateDesign, max_eq_right (by omega : 1 ≤ z+1)] using hsmall.trans hz
  · simpa only [one_mul] using h1_linear
      (h1_parameterFree (measurable_pi_apply (0 : Fin 1))
        ⟨1,1,fun u => by
          rw [← Real.norm_eq_abs, pow_one, one_mul]
          exact (norm_le_pi_norm u 0).trans (le_add_of_nonneg_left zero_le_one)⟩
        (exactWitness.pop 1).law (exactWitness.pop 1).θ)
      (h1_parameter_coord (exactWitness.pop 1).law (exactWitness.pop 1).θ 0) 1 1

end TensorEngine.BorelFeedback
