import TensorEngine.Proofs.BorelFeedback.Master
import TensorEngine.Proofs.ZeroPivot.NoGoColumns
import TensorEngine.Proofs.ZeroPivot.NoGoProgram
import TensorEngine.Proofs.ZeroPivot.NoGoTransfer

open Finset Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded measurable_eg)
open TensorEngine.Rate (FastRate)

universe u

/-- The program whose scalars read column 0, the column the gate is evaluated on. -/
abbrev nogoPlus : Program 3 2 := nogo 0 nogoGate

/-- The program whose scalars read the independent column 1. -/
abbrev nogoMinus : Program 3 2 := nogo 1 nogoGate

/-- The test of the third executed column being nonzero. -/
def nogoTest (x : Row 3 × Row 2) : ℝ := if x.1 2 = 0 then 0 else 1

lemma measurable_nogoGate : Measurable fun p : ℝ × ℝ × ℝ => nogoGate p.1 p.2.1 p.2.2 := by
  have hset : MeasurableSet {p : ℝ × ℝ × ℝ | p.1 ∈ decoded p.2.2} :=
    measurableSet_decoded.preimage (measurable_fst.prodMk (measurable_snd.comp measurable_snd))
  exact Measurable.ite hset measurable_const (measurable_fst.comp measurable_snd)

lemma nogoGate_zero (u t₁ : ℝ) : nogoGate u 0 t₁ = 0 := by
  unfold nogoGate
  split_ifs <;> rfl

lemma abs_nogoGate_le (u t₀ t₁ : ℝ) : |nogoGate u t₀ t₁| ≤ |t₀| := by
  unfold nogoGate
  split_ifs
  · simp
  · exact le_rfl

lemma nogo_gate_standing {c : ℕ} (hc : c < 2) : Standing (nogo c nogoGate) 3 :=
  nogo_standing hc measurable_nogoGate nogoGate_zero

lemma nogo_gate_integrands {c : ℕ} (hc : c < 2) :
    (nogo c nogoGate).integrands 3 fun k F => H1 ((nogo c nogoGate).pop k).law ((nogo c nogoGate).pop k).θ F := by
  have hs := nogo_gate_standing hc
  have hν := (probability_moments_pop hs 2 (by omega)).1
  refine nogo_integrands (h1_of_bound_coord _ _ (0 : Fin 2) (nogo_theta_zero hc) ?_ fun x => ?_)
  · change Measurable fun x : Row 2 × Row 2 => (nogo c nogoGate).input 2 x.1 x.2
    simp only [nogo_input le_rfl]
    have h₀ : Measurable fun x : Row 2 × Row 2 => x.2 0 := (measurable_pi_apply _).comp measurable_snd
    have h₁ : Measurable fun x : Row 2 × Row 2 => x.2 1 := (measurable_pi_apply _).comp measurable_snd
    exact measurable_nogoGate.comp (((measurable_eg 2 0).comp measurable_fst).prodMk (h₀.prodMk h₁))
  · change |(nogo c nogoGate).input 2 x.1 x.2| ≤ |x.2 0|
    rw [nogo_input le_rfl]
    exact abs_nogoGate_le _ _ _

/-! ### The frozen comparison program -/

lemma nogoPlus_pop : (nogoPlus.withInput nogoZero.φ).pop 3 = nogoPlus.pop 3 := by
  refine pop_withInput (fun k hk u => ?_) 3 le_rfl
  by_cases h2 : 2 ≤ k
  · obtain rfl : k = 2 := by omega
    change nogoZero.input 2 u _ = nogoPlus.input 2 u _
    rw [nogo_input le_rfl, nogo_input le_rfl, nogo_theta_zero (by omega : 0 < 2), nogoGate_zero]
  · change nogoZero.input k u _ = nogoPlus.input k u _
    rw [nogo_input_early (by omega), nogo_input_early (by omega)]

lemma plus_gate_zero (n : ℕ) : ∀ᵐ W ∂matsLaw 3 n, ∀ i, nogoGate (gaussianColumn 0 W i)
    (avg (gaussianColumn 0 W)) (sampleCode (gaussianColumn 0 W)) = 0 := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · exact ae_of_all _ fun W i => i.elim0
  · filter_upwards [gaussianColumn_injective_ae (M := 3) (n := n) 0] with W hW i
    unfold nogoGate
    rw [if_pos]
    rw [decoded_sampleCode hn hW]
    exact ⟨i, rfl⟩

lemma nogoPlus_run (n : ℕ) : ∀ᵐ W ∂matsLaw 3 n, (nogoPlus.withInput nogoZero.φ).run n 3 W = nogoPlus.run n 3 W := by
  filter_upwards [plus_gate_zero n] with W hW
  refine run_withInput W fun j hj => funext fun i => ?_
  by_cases h2 : 2 ≤ j
  · obtain rfl : j = 2 := by omega
    have hL : (nogoPlus.withInput nogoZero.φ).X 2 (nogoPlus.run n 2 W) i = 0 :=
      nogo_input (c := 0) (g := fun _ _ _ => 0) le_rfl _ _
    rw [hL, nogo_X_two (c := 0) (g := nogoGate) (w := 0) rfl (by omega) W i, hW i]
  · change nogoZero.X j _ i = nogoPlus.X j _ i
    rw [nogo_X_early (by omega), nogo_X_early (by omega)]

lemma nogoPlus_success :
    (∀ F : Row 3 × Row 2 → ℝ, H1 (nogoPlus.pop 3).law (nogoPlus.pop 3).θ F →
      TestRate nogoPlus (fun _ => Set.univ) F ∧ ScalarRate (k := 3) nogoPlus (fun _ => Set.univ) ∧
        ASLimit.{u} nogoPlus F) ∧
    ∀ g : Row 3 → ℝ, Measurable g → PolyBounded g →
      TestRate nogoPlus (fun _ => Set.univ) (fun x => g x.1) ∧
        ScalarRate (k := 3) nogoPlus (fun _ => Set.univ) ∧ ASLimit.{u} nogoPlus (fun x => g x.1) := by
  have hc := borel_feedback_constant.{u} nogoZero_constantHyp
  have key (F : Row 3 × Row 2 → ℝ) :
      (TestRate nogoZero (fun _ => Set.univ) F ∧ ScalarRate (k := 3) nogoZero (fun _ => Set.univ) ∧
        ASLimit.{u} nogoZero F) →
      TestRate nogoPlus (fun _ => Set.univ) F ∧ ScalarRate (k := 3) nogoPlus (fun _ => Set.univ) ∧
        ASLimit.{u} nogoPlus F := fun h =>
    ⟨(testRate_withInput nogoPlus_run nogoPlus_pop _ F).1 h.1,
      (scalarRate_withInput nogoPlus_run nogoPlus_pop _).1 h.2.1,
      (asLimit_withInput.{u} nogoPlus_run nogoPlus_pop F).1 h.2.2⟩
  refine ⟨fun F hF => key F (hc.1 F ?_), fun g hg hp => key _ (hc.2 g hg hp)⟩
  rw [show nogoZero.pop 3 = nogoPlus.pop 3 from nogoPlus_pop]
  exact hF

/-! ### The independent column fails -/

lemma not_fastRate_of_one_le {a : ℕ → ℝ≥0∞} (h : ∀ n, 1 ≤ n → 1 ≤ a n) : ¬ FastRate a := by
  intro hf
  obtain ⟨C, hC, hb⟩ := hf 1
  obtain ⟨m, hm⟩ := ENNReal.exists_nat_gt hC
  have h1 := (h (m + 1) (by omega)).trans (hb (m + 1) (by omega))
  rw [ENNReal.le_div_iff_mul_le (Or.inl (by simp)) (Or.inl (by simp)), one_mul, pow_one] at h1
  have : ((m + 1 : ℕ) : ℝ≥0∞) ≤ C := h1
  exact absurd (hm.trans_le (by exact_mod_cast Nat.le_succ m)) (not_lt.2 this)

lemma nogoMinus_exec {n : ℕ} (hn : 0 < n) : ∀ᵐ W ∂matsLaw 3 n, ∀ i, nogoMinus.run n 3 W i 2 ≠ 0 := by
  have h2 : ∀ᵐ W ∂matsLaw 3 n, ∀ i j, gaussianColumn 0 W i ≠ gaussianColumn 1 W j :=
    ae_all_iff.2 fun i => ae_all_iff.2 fun j => ae_column_ne hn (by decide) i j
  have h4 : ∀ᵐ W ∂matsLaw 3 n, ∀ i, gaussianColumn 2 W i ≠ 0 :=
    ae_all_iff.2 fun i => ae_column_entry_ne_zero 2 i
  filter_upwards [gaussianColumn_injective_ae (M := 3) (n := n) 1, h2, h4,
    gaussianColumn_mean_ne_zero (M := 3) (n := n) 1 hn] with W hinj h2 h4 hm i
  rw [nogo_run_three (c := 1) (g := nogoGate) (w := 1) rfl (by omega) W i]
  have hgate (j : Fin n) : nogoGate (gaussianColumn 0 W j) (avg (gaussianColumn 1 W))
      (sampleCode (gaussianColumn 1 W)) = avg (gaussianColumn 1 W) := by
    unfold nogoGate
    rw [if_neg]
    rw [decoded_sampleCode hn hinj]
    rintro ⟨k, hk⟩
    exact h2 j k hk.symm
  simp only [hgate]
  have hsum : (1 / Real.sqrt n) * ∑ j, W (2, i, j) * avg (gaussianColumn 1 W) =
      avg (gaussianColumn 1 W) * gaussianColumn 2 W i := by
    rw [← Finset.sum_mul]
    unfold gaussianColumn
    ring
  rw [hsum]
  exact mul_ne_zero hm (h4 i)

lemma nogoMinus_center : nogoMinus.center nogoTest = 0 := by
  have h := nogo_pop_three_last (c := 1) (g := nogoGate) (by omega) measurable_nogoGate nogoGate_zero
  unfold Program.center
  calc (∫ x, nogoTest (x, (nogoMinus.pop 3).θ) ∂(nogoMinus.pop 3).law) = ∫ _ : Row 3, (0 : ℝ) ∂(nogoMinus.pop 3).law :=
        integral_congr_ae (by
          filter_upwards [h] with x hx
          simp [nogoTest, hx])
    _ = 0 := integral_zero _ _

lemma nogoMinus_stat {n : ℕ} (hn : 0 < n) :
    ∀ᵐ W ∂matsLaw 3 n, nogoMinus.stat nogoTest (nogoMinus.run n 3 W) = 1 := by
  filter_upwards [nogoMinus_exec hn] with W hW
  unfold Program.stat
  rw [show (fun i => nogoTest ((nogoMinus.run n 3 W) i, nogoMinus.evalScalars (nogoMinus.run n 3 W))) =
    fun _ => 1 from funext fun i => by simp [nogoTest, hW i]]
  exact Programs.Measurable.winAvg_const hn le_rfl 1

lemma nogoMinus_not_testRate : ¬ TestRate nogoMinus (fun _ => Set.univ) nogoTest := by
  intro h
  have h' := h (1 / 2) (by norm_num)
  unfold Program.badRate at h'
  refine not_fastRate_of_one_le (fun n hn => ?_) h'
  calc (1 : ℝ≥0∞) = matsLaw 3 n Set.univ := measure_univ.symm
    _ ≤ _ := measure_mono_ae (by
      filter_upwards [nogoMinus_stat hn] with W hW _
      simp only [Set.mem_preimage, Set.mem_inter_iff, Set.mem_univ, true_and, Set.mem_setOf_eq,
        hW, nogoMinus_center]
      norm_num)

/-! ### Equal scalar laws -/

/-- The scalars of a program reading column `w`: its mean and its code. -/
def nogoScalars {n : ℕ} (x : Row n) : Row 2 := fun j => if j = 0 then avg x else sampleCode x

lemma measurable_nogoScalars (n : ℕ) : Measurable (@nogoScalars n) := by
  refine measurable_pi_iff.2 fun j => ?_
  by_cases hj : j = 0
  · simp only [nogoScalars, hj, if_true, avg, Programs.Measurable.winAvg, Fin.is_lt, if_true]
    exact measurable_const.mul (Finset.measurable_sum _ fun i _ => measurable_pi_apply i)
  · simp only [nogoScalars, hj, if_false, sampleCode]
    exact (Finset.measurable_sum _ fun i _ => code_borel.comp (measurable_pi_apply i)).div_const _

lemma nogo_evalScalars_three {c : ℕ} {w : Fin 3} (hw : (w : ℕ) = c) (hc : c < 2) {n : ℕ}
    (W : Idx 3 n → ℝ) :
    (nogo c nogoGate).evalScalars ((nogo c nogoGate).run n 3 W) = nogoScalars (gaussianColumn w W) := by
  have hG : ∀ i, GenX.restrRow (show 2 ≤ 3 by decide) ((nogo c nogoGate).run n 3 W i) =
      (nogo c nogoGate).run n 2 W i := fun i =>
    congrFun (GenX.gvarsT_restrict (nogo c nogoGate).mat (nogo c nogoGate).tr
      (nogo c nogoGate).X W (show 2 ≤ 3 by decide)) i
  obtain ⟨h0, h1⟩ := nogo_scalars (g := nogoGate) hw hc (show 2 ≤ 3 by decide) W _ hG
  funext j
  fin_cases j
  · exact h0
  · exact h1

lemma column_law_eq (n : ℕ) :
    (matsLaw 3 n).map (gaussianColumn 0) = (matsLaw 3 n).map (gaussianColumn 1) := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · have : (gaussianColumn (M := 3) (n := 0) 0) = gaussianColumn 1 := funext fun W => funext fun i => i.elim0
    rw [this]
  · rw [gaussianColumn_law 0 hn, gaussianColumn_law 1 hn]

lemma nogo_scalar_laws (n : ℕ) :
    (matsLaw 3 n).map (fun W => nogoPlus.evalScalars (nogoPlus.run n 3 W)) =
      (matsLaw 3 n).map (fun W => nogoMinus.evalScalars (nogoMinus.run n 3 W)) := by
  have h0 : (fun W => nogoPlus.evalScalars (nogoPlus.run n 3 W)) =
      nogoScalars ∘ gaussianColumn (M := 3) 0 :=
    funext fun W => nogo_evalScalars_three (w := 0) rfl (by omega) W
  have h1 : (fun W => nogoMinus.evalScalars (nogoMinus.run n 3 W)) =
      nogoScalars ∘ gaussianColumn (M := 3) 1 :=
    funext fun W => nogo_evalScalars_three (w := 1) rfl (by omega) W
  rw [h0, h1, ← Measure.map_map (measurable_nogoScalars n) (measurable_gaussianColumn 0),
    ← Measure.map_map (measurable_nogoScalars n) (measurable_gaussianColumn 1), column_law_eq]

/-! ### The theorem -/

/-- No program-level criterion decides success: two programs with the same matrices, transposes, times
and inputs and the same scalar laws at every width, both standing with `H1` integrands, where one
satisfies every conclusion of the constant-coefficient theorem and the other fails a bounded Borel test. -/
theorem zero_pivot_no_program_iff :
    ∃ Qp Qm : Program 3 2, Qp.mat = Qm.mat ∧ Qp.tr = Qm.tr ∧ Qp.time = Qm.time ∧ Qp.input = Qm.input ∧
      (∀ n, (matsLaw 3 n).map (fun W => Qp.evalScalars (Qp.run n 3 W)) =
        (matsLaw 3 n).map (fun W => Qm.evalScalars (Qm.run n 3 W))) ∧
      Standing Qp 3 ∧ Standing Qm 3 ∧
      Qp.integrands 3 (fun k F => H1 (Qp.pop k).law (Qp.pop k).θ F) ∧
      Qm.integrands 3 (fun k F => H1 (Qm.pop k).law (Qm.pop k).θ F) ∧
      ((∀ F : Row 3 × Row 2 → ℝ, H1 (Qp.pop 3).law (Qp.pop 3).θ F →
        TestRate Qp (fun _ => Set.univ) F ∧ ScalarRate (k := 3) Qp (fun _ => Set.univ) ∧
          ASLimit.{u} Qp F) ∧
      ∀ g : Row 3 → ℝ, Measurable g → PolyBounded g →
        TestRate Qp (fun _ => Set.univ) (fun x => g x.1) ∧ ScalarRate (k := 3) Qp (fun _ => Set.univ) ∧
          ASLimit.{u} Qp (fun x => g x.1)) ∧
      ∃ F : Row 3 × Row 2 → ℝ, (∀ x, F x = if x.1 2 = 0 then 0 else 1) ∧
        H1 (Qm.pop 3).law (Qm.pop 3).θ F ∧ ¬ TestRate Qm (fun _ => Set.univ) F := by
  refine ⟨nogoPlus, nogoMinus, rfl, rfl, rfl, rfl, nogo_scalar_laws, nogo_gate_standing (by omega),
    nogo_gate_standing (by omega), nogo_gate_integrands (by omega), nogo_gate_integrands (by omega),
    nogoPlus_success.{u}, nogoTest, fun _ => rfl, ?_, nogoMinus_not_testRate⟩
  exact h1_parameterFree (F := fun u : Row 3 => if u 2 = 0 then (0 : ℝ) else 1)
    (Measurable.ite (measurableSet_eq_fun (measurable_pi_apply 2) measurable_const)
      measurable_const measurable_const)
    ⟨1, 0, fun u => by
      dsimp only
      split_ifs <;> simp⟩ _ _

end TensorEngine.BorelFeedback
