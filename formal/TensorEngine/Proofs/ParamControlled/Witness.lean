import TensorEngine.Proofs.ParamControlled.Modes
import TensorEngine.Proofs.ParamControlled.Regularity
import TensorEngine.Proofs.ParamControlled.Anticipative
import TensorEngine.Proofs.ProgramsAS.YangWitness

open Filter MeasureTheory ProbabilityTheory Topology

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate ProgramsAS NoRank

/-- Yang's existing witness: duplicate forward uses and a moment-dependent input. -/
def yangExample : Spec 1 := ⟨ywMat, ywTr, ywSig, ywPhi, ywPsi, 4⟩

/-- Constant input, duplicate input, then a transposed multiply reading the first output. -/
def transposeExample : Spec 1 :=
  ⟨fun _ => 0, fun a => decide (a = 2), fun _ => 1,
    fun a _ u => if a = 2 then eg u 0 else 1, ywPsi, 3⟩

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

/-- Pin the independent instance at the center and allow anticipation in the linear/quadratic instance. -/
lemma external_hypotheses :
    ExtLocal externalExample ∧
    (∀ a < externalExample.K, DegreeAtMost 1 (externalExample.φ a)
      ((fun b => externalExample.limit.mstar b), externalExample.center)) ∧
    (∀ b ≤ externalExample.K, DegreeAtMost 2 (externalExample.ψ b)
      ((fun c => externalExample.limit.mstar c), externalExample.center)) ∧
    (∀ n, Measurable (anticipatingExample n)) ∧
    ParamCvI ProbRate (productLaw 1) anticipatingExample externalExample.center ∧
    ConvergesAS (productLaw 1) anticipatingExample externalExample.center ∧
    (∀ n, IndepFun (fun _ : (∀ n, Idx 1 n → ℝ) => externalExample.center)
      ((productCoupling 1).weights n) (productLaw 1)) ∧
    EventualRank externalExample (productCoupling 1) (fun _ _ => externalExample.center) ∧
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

end TensorEngine.Programs.GenX.ParamControlled
