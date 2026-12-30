import TensorEngine.Proofs.GaussMoments
import TensorEngine.Proofs.BorelFeedback.ModeGeometry
import TensorEngine.Proofs.BorelFeedback.G4
import TensorEngine.Proofs.BorelFeedback.RankModel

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

/-- Parameter-free observable on the actual metric row space of the witness. -/
def witnessTest : Row 3 × Row 1 → ℝ := fun x => x.1 2

lemma standing_exactWitness : Standing exactWitness 3 := by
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

lemma exactWitness_pivot_zero : 0 < exactWitness.pivot 0 := by
  rw [pivot_zero_of_const_one exactWitness (fun _ => rfl)]
  exact one_pos

private lemma exactWitness_repeat :
    exactWitness.same 1 = {0} ∧ exactWitness.coef 1 0 = 1 ∧ exactWitness.pivot 1 = 0 ∧
      ∀ᵐ u ∂(exactWitness.pop 2).law, u 1 = u 0 :=
  first_repeat_geometry standing_exactWitness (by decide) rfl exactWitness_pivot_zero
    (fun _ => rfl) (fun _ => rfl)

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
    exact integral_sq_std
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
    rw [exactWitness_repeat.1, Finset.sum_singleton, exactWitness_repeat.2.1]
    change (1 : ℝ) = 1*1
    norm_num
  · exact h1_parameterFree (measurable_pi_apply 2) ⟨1, 1, fun u => by
      rw [← Real.norm_eq_abs, pow_one, one_mul]
      exact (norm_le_pi_norm u (2 : Fin 3)).trans (le_add_of_nonneg_left zero_le_one)⟩ _ _
  · exact exactWitness_pivot_zero
  · exact exactWitness_repeat.2.2.1
  · exact exactWitness_pivot_two

/-- The test reads the output reconstructed with a varying coefficient. -/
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
      simp [Program.pos, positiveSlots, h0]
    let F (u : Row (Fintype.card ↑(exactWitness.pos 3))) : ℝ :=
      if 0 < picked (exactWitness.pos 3) u 0 then 1 else 0
    have he :
        exactWitness.comp (fun k _ => exactWitness.coef k) witnessIndicator = fun x => F x.1 := by
      funext x
      simp only [F, witnessIndicator, Program.comp, Program.embed, rebuildRow, hp, ite_true, Fin.val_zero]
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

/-- The two proportional outputs have a rotating Gram kernel. -/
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
  have h₀ : (0 : Fin 2) ∈ g4.pos 2 := by simp [Program.pos, positiveSlots, g4_pivot_zero]
  have h₁ : (1 : Fin 2) ∉ g4.pos 2 := by simp [Program.pos, positiveSlots, g4_repeat.2.2.1]
  have hd : (1 : Fin 2) ∉ g4.deadAt ∅ 2 := by simp [Program.deadAt, zeroSlots]
  have he (t : Row 1) (u : Row (Fintype.card ↑(g4.pos 2))) :
      g4.embed ∅ g4Coef 2 t u 0 1 = (1+t 0) * g4.embed ∅ g4Coef 2 t u 0 0 := by
    simp [Program.embed, rebuildRow, h₀, h₁, hd, g4_repeat.1, g4Coef]
  have hθ : (g4.pop 2).θ = 0 := by
    funext j
    rw [population_scalar_preserved g4 j (j := 1) (k := 2) le_rfl (by decide), g4_theta_one]
  have hfr (u : Row (Fintype.card ↑(g4.pos 2))) (j : Fin 2) :
      g4.frozenEmbed 2 u j = g4.frozenEmbed 2 u 0 := by
    fin_cases j
    · rfl
    · simp [Program.frozenEmbed, Program.embed, rebuildRow, h₀, h₁, hd, g4_repeat.1, g4_repeat.2.1]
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
    exact integral_sq_std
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

end TensorEngine.BorelFeedback
