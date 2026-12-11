-- owner: S-G5b
import Mathlib.Probability.Independence.InfinitePi
import TensorEngine.Proofs.ParamControlled.Anticipative
import TensorEngine.Proofs.ParamControlled.Bridge
import TensorEngine.Proofs.ParamControlled.External
import TensorEngine.Proofs.ParamControlled.Modes

open Filter MeasureTheory ProbabilityTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate ProgramsAS NoRank

/-- Yang's existing witness: duplicate forward uses and a moment-dependent input. -/
def yangExample : Spec 1 := ⟨ywMat, ywTr, ywSig, ywPhi, ywPsi, 4⟩

/-- Constant input, duplicate input, then a transposed multiply reading the first output. -/
def transposeExample : Spec 1 :=
  ⟨fun _ => 0, fun a => decide (a = 2), fun _ => 1,
    fun a _ u => if a = 2 then eg u 0 else 1,
    fun b m u => if b = 3 then (eg u 0)^2 else ywPsi b m u, 3⟩

/-- A final test that actually reads the last moment. -/
def testExample : transposeExample.Test := fun m u => m (Fin.last _) + eg u 0 ^ 2

/-- Example for the global stage, clamp, bridge, rank, and mixed and all-degrees readouts. -/
lemma transpose_hypotheses :
    transposeExample.Global ∧ ClassALoc transposeExample ∧ transposeExample.rank InvSqRate ∧
    DegMomentFree transposeExample.mat transposeExample.tr transposeExample.σ
      transposeExample.φ transposeExample.ψ transposeExample.K ∧
    transposeExample.pivotStar 1 = 0 ∧
    (∀ a, Measurable (transposeExample.frozen a)) ∧
    (∀ a, Programs.Measurable.PolyBounded (transposeExample.frozen a)) ∧
    RankStableOpp transposeExample.mat transposeExample.tr transposeExample.σ
      transposeExample.φ transposeExample.ψ transposeExample.K ∧
    ZdotMom transposeExample.mat transposeExample.tr
      (xM transposeExample.σ transposeExample.φ transposeExample.ψ) transposeExample.K ∧
    MomBdd (transposeExample.rows transposeExample.K) ∧
    (∀ a < transposeExample.K, Admissible Set.univ 2 (transposeExample.φ a)
      (fun b => transposeExample.mstar b) (transposeExample.row a)) ∧
    (∀ b ≤ transposeExample.K, Admissible Set.univ 1 (transposeExample.ψ b)
      (fun c => transposeExample.mstar c) (transposeExample.row b)) ∧
    OppCondition transposeExample Set.univ ∧
    Admissible Set.univ 1 testExample (fun b => transposeExample.mstar b)
      (transposeExample.row transposeExample.K) ∧
    transposeExample.GlobalTest testExample ∧ transposeExample.LocalTest testExample := by
  sorry

/-- The transposed use normalises by a positive limiting moment that can be singular away from the limit. -/
def normalizationExample : Spec 1 :=
  { transposeExample with
    φ := fun a m u => if a = 2 then eg u 0 / eg m 1 else 1
    ψ := fun b _ u => if b = 1 then 1 + (eg u 0)^2 else 0 }

/-- Nonvacuity of the clamp reduction on a genuinely local program. -/
lemma normalization_hypotheses :
    ClassALoc normalizationExample ∧ ¬ normalizationExample.Global ∧
    normalizationExample.mstar 1 = 2 ∧ normalizationExample.rank InvSqRate := by
  sorry

/-- Witness for both product-coupling modes, with a non-moment-free degenerate input. -/
lemma yang_hypotheses :
    ClassALoc yangExample ∧
    YangRankStable yangExample.mat yangExample.tr yangExample.σ yangExample.φ yangExample.ψ
      (productLaw 1) (fun n ω => ω n) yangExample.K ∧
    YangRankStableCond yangExample.mat yangExample.tr yangExample.σ yangExample.φ yangExample.ψ
      (productLaw 1) (fun n ω => ω n) yangExample.K := by
  sorry

/-- The final transposed use has an external coefficient near one. -/
def externalExample : ExtSpec 1 1 :=
  ⟨transposeExample.mat, transposeExample.tr, transposeExample.σ,
    fun a x u => if a = 2 then x.2 0 * eg u 0 else 1,
    fun b x => transposeExample.ψ b x.1, transposeExample.K, fun _ => 1⟩

/-- Nonconstant parameter sequence selected from the current Gaussian matrix entry. -/
def anticipatingExample (n : ℕ) (ω : ∀ n, Idx 1 n → ℝ) : Fin 1 → ℝ :=
  fun _ => 1 + Real.sin (∑ j, ω n j) / (n + 1)

/-- Use the next, independent width's draw to randomize the parameter. -/
def independentExample (n : ℕ) (ω : ∀ n, Idx 1 n → ℝ) : Fin 1 → ℝ :=
  fun _ => 1 + Real.sin (ω (n+1) (0, 0, 0)) / (n + 1)

lemma independentExample_nonconstant (n : ℕ) :
    ∃ ω ω', independentExample n ω ≠ independentExample n ω' := by
  refine ⟨fun _ _ => 0, fun _ _ => Real.pi / 2, ?_⟩
  intro h
  have he := congrFun h (0 : Fin 1)
  simp only [independentExample, Real.sin_zero, zero_div, add_zero, Real.sin_pi_div_two] at he
  have hpos : (0 : ℝ) < 1 / (n + 1) := by positivity
  linarith

lemma independentExample_measurable (n : ℕ) : Measurable (independentExample n) := by
  unfold independentExample
  fun_prop

lemma independentExample_indep (n : ℕ) :
    IndepFun (independentExample n) ((productCoupling 1).weights n) (productLaw 1) := by
  let f : (Idx 1 (n+1) → ℝ) → Fin 1 → ℝ :=
    fun x _ => 1 + Real.sin (x (0, 0, 0)) / (n + 1)
  have hi := (iIndepFun_infinitePi (P := matsLaw 1) (X := fun _ x => x)
    (fun _ => measurable_id)).indepFun (Nat.succ_ne_self n)
  exact hi.comp (show Measurable f by dsimp [f]; fun_prop) measurable_id

lemma independentExample_bound (n : ℕ) (ω : ∀ n, Idx 1 n → ℝ) :
    ‖independentExample n ω - externalExample.center‖ ≤ (1 : ℝ) / (n + 1) := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
  change ‖1 + Real.sin (ω (n+1) (0, 0, 0)) / (n + 1) - 1‖ ≤ _
  rw [add_sub_cancel_left, Real.norm_eq_abs, abs_div, abs_of_pos (by positivity : (0 : ℝ) < n + 1)]
  exact div_le_div_of_nonneg_right (abs_le.2 ⟨Real.neg_one_le_sin _, Real.sin_le_one _⟩) (by positivity)

lemma independentExample_as :
    ConvergesAS (productLaw 1) independentExample externalExample.center := by
  exact ae_of_all _ fun ω => tendsto_iff_norm_sub_tendsto_zero.mpr
    (tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
      tendsto_one_div_add_atTop_nhds_zero_nat (fun _ => norm_nonneg _) (fun n => independentExample_bound n ω))

lemma independentExample_rate (I : (ℕ → ENNReal) → Prop) (hI : RateIdeal I 2) :
    ParamCvI I (productLaw 1) independentExample externalExample.center := by
  intro ε hε
  refine hI.mono_eventually (b := fun _ => 0) (fun _ => (measure_mono (Set.subset_univ _)).trans_eq measure_univ) ?_ hI.zero
  · filter_upwards [(tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).eventually_lt_const hε]
      with n hn
    have hz : {ω | ε ≤ ‖independentExample n ω - externalExample.center‖} = ∅ :=
      Set.eq_empty_iff_forall_notMem.mpr fun ω hω =>
        (not_lt_of_ge hω) ((independentExample_bound n ω).trans_lt hn)
    rw [hz, measure_empty]

lemma externalExample_no_rank_failure (θ : Fin 1 → ℝ) (n : ℕ) (W : Idx 1 n → ℝ) :
    W ∉ externalExample.badRank θ externalExample.K n := by
  rintro ⟨a, ha, hl, hz, hp⟩
  change a < 3 at ha
  interval_cases a
  · have h0 : externalExample.limit.pivotStar 0 = 1 := by
      change cholRec _ _ 0 0 = 1
      rw [cholRec_diag]
      norm_num [gramG, inpM, externalExample, ExtSpec.atParam, transposeExample]
    rw [h0] at hz
    norm_num at hz
  · apply hp
    refine empPivot_eq_zero_of_rel _ _ _ _ _ W (fun _ => 1) fun j => ?_
    simp [xin, xM, externalExample, ExtSpec.atParam, transposeExample, cls]
  · obtain ⟨j, hj, _⟩ := hl
    have hj' := Finset.mem_Ioo.mp hj
    change 2 < j ∧ j < 3 at hj'
    omega

lemma independentExample_eventualRank :
    EventualRank externalExample (productCoupling 1) independentExample :=
  ae_of_all _ fun ω => Eventually.of_forall fun n =>
    externalExample_no_rank_failure (independentExample n ω) n ((productCoupling 1).weights n ω)

/-- The independent parameter is always in the good-rank event, even before taking limits. -/
lemma independentExample_rank_rate (I : (ℕ → ENNReal) → Prop) (hI : RateIdeal I 2) :
    I (fun n => productLaw 1 {ω | ω n ∈ externalExample.badRank
      (independentExample n ω) externalExample.K n}) := by
  refine hI.mono (b := fun _ => 0) (fun n => ?_) hI.zero
  have hz : {ω | ω n ∈ externalExample.badRank (independentExample n ω) externalExample.K n} = ∅ :=
    Set.eq_empty_iff_forall_notMem.mpr fun ω => externalExample_no_rank_failure (independentExample n ω) n (ω n)
  rw [hz, measure_empty]

/-- A joint mixed-growth witness with an anticipative parameter and a parameter-free prefix. -/
lemma external_hypotheses :
    ExtLocal externalExample ∧
    (∀ a < externalExample.K, DegreeAtMost 1 (externalExample.φ a)
      ((fun b => externalExample.limit.mstar b), externalExample.center)) ∧
    (∀ b ≤ externalExample.K, DegreeAtMost 2 (externalExample.ψ b)
      ((fun c => externalExample.limit.mstar c), externalExample.center)) ∧
    (∀ n, Measurable (anticipatingExample n)) ∧
    ParamCvI ProbRate (productLaw 1) anticipatingExample externalExample.center ∧
    ConvergesAS (productLaw 1) anticipatingExample externalExample.center ∧
    (∀ a < externalExample.K, Admissible {0, 1} 2 (externalExample.φ a)
      ((fun b => externalExample.limit.mstar b), externalExample.center) (externalExample.limit.row a)) ∧
    (∀ b ≤ externalExample.K, Admissible {0, 1} 1 (externalExample.ψ b)
      ((fun c => externalExample.limit.mstar c), externalExample.center) (externalExample.limit.row b)) ∧
    DrivenOpp externalExample (productCoupling 1) anticipatingExample {0, 1} ∧
    PrefixFree externalExample {0, 1} := by
  sorry

/-- The external readout combines the coefficient with a polynomial row statistic. -/
def exampleReadout : externalExample.Test := fun x u => x.2 0 * (1 + ‖u‖^2) + x.1 (Fin.last _)

/-- The external test appearing in the deterministic, independent and anticipative instances. -/
lemma example_readout_hypotheses :
    externalExample.LocalTest exampleReadout ∧
    DegreeAtMost 2 exampleReadout ((fun b => externalExample.limit.mstar b), externalExample.center) ∧
    Admissible {0, 1} 1 exampleReadout ((fun b => externalExample.limit.mstar b), externalExample.center)
      (externalExample.limit.row externalExample.K) := by
  sorry

/-- Borel parameter feedback that varies with the first nonconstant moment. -/
def exampleFeedback (a : ℕ) (m : Fin a → ℝ) : Fin 1 → ℝ :=
  fun _ => 1 + (eg m 1 - externalExample.limit.mstar 1) * (if 1 < a then 1 else 0)

/-- Witness for encoding the external coefficient via internal moments. -/
lemma example_feedback_hypotheses :
    (∀ a, Measurable (exampleFeedback a)) ∧
    (∀ a ≤ externalExample.K,
      ContinuousAt (exampleFeedback a) (fun b => externalExample.limit.mstar b) ∧
      exampleFeedback a (fun b => externalExample.limit.mstar b) = externalExample.center) ∧
    (externalExample.internalize exampleFeedback).rank ProbRate := by
  sorry

#print axioms independentExample_nonconstant
#print axioms independentExample_indep
#print axioms independentExample_rate
#print axioms independentExample_as
#print axioms independentExample_eventualRank
#print axioms independentExample_rank_rate

end TensorEngine.Programs.GenX.ParamControlled
