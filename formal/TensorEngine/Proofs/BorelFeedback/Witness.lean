import Mathlib.Data.Rat.Denumerable
import TensorEngine.Proofs.Blocks.Witness
import TensorEngine.Proofs.BorelFeedback.ModeGeometry
import TensorEngine.Proofs.BorelFeedback.GaussianColumn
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
