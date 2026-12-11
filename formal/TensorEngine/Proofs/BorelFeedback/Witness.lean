import TensorEngine.Proofs.BorelFeedback.Modes
import TensorEngine.Proofs.BorelFeedback.Rank
import TensorEngine.Proofs.BorelFeedback.Selector

open Finset Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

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

lemma witness_11b :
    Hyp exactWitness 3 (fun k _ => exactWitness.coef k) ∧
      (StagePolicy.exact (fun k _ => exactWitness.coef k)).Test exactWitness witnessTest :=
  ⟨constant_hyp_to_hyp witness_11a.1, fixed_h1_comp witness_11a.1.standing le_rfl witness_11a.2.1⟩

lemma witness_11b_rel : exactWitness.osc witnessTest ∧ ConstantHyp exactWitness 3 := by
  sorry

lemma witness_13 :
    Standing exactWitness 3 ∧ exactWitness.integrands 3 (fun _ F => exactWitness.osc F) ∧
    Measurable witnessTest ∧ exactWitness.osc witnessTest ∧
    ∀ n, (matsLaw 1 n) (exactWitness.run n 3 ⁻¹' exactWitness.rankEventᶜ) = 0 := by
  sorry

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
    (StagePolicy.exact (fun k _ => exactWitness.coef k)).Test exactWitness witnessIndicator := by
  sorry

lemma witness_15 : Standing exactWitness 3 ∧ 0 < exactWitness.pivot 2 :=
  ⟨witness_11a.1.standing, witness_11a.2.2.2.2⟩

/-- Two exactly equal output coordinates give a one-dimensional kernel. -/
def witnessGram : Row 3 × Row 1 → Row 2 := fun x j => x.1 (Fin.castAdd 1 j)

/-- The constant (1,-1) kernel lift. -/
def witnessLift : Fin 1 → Row 1 → Row 2 := fun _ _ j => if j = 0 then 1 else -1

lemma witness_24 :
    Hyp exactWitness 3 (fun k _ => exactWitness.coef k) ∧
    UniformRelation exactWitness (fun k _ => exactWitness.coef k) (fun x : Row 3 × Row 1 => x.1 1)
      (fun x : Row 3 × Row 1 => fun _ : Fin 1 => x.1 0) (fun _ _ => 1) ∧
    Measurable witnessGram ∧
    (∀ j, (StagePolicy.exact (fun k _ => exactWitness.coef k)).Test exactWitness (fun x => witnessGram x j)) ∧
    KernelLifts exactWitness (fun k _ => exactWitness.coef k) witnessGram witnessLift := by
  sorry

lemma witness_interp : AllMoments (exactWitness.pop 3).law ∧
    H1 (exactWitness.pop 3).law (exactWitness.pop 3).θ witnessTest := by
  sorry

lemma witness_cutoff :
    H2b (exactWitness.pop 1).law (0 : Row 1 →L[ℝ] Row 1)
      (0 : Row 1) (fun x => x.1.2 0 + x.2 0) := by
  sorry

lemma witness_smoothing :
    Measurable (fun x : Row 1 × ℝ => if 0 < x.2 then (1 : ℝ) else 0) ∧
    ∀ (u : Row 1) (y : ℝ), |(if 0 < y then (1 : ℝ) else 0)| ≤ 1 * (1 + ‖u‖ + |y|) ^ (0 : ℕ) := by
  sorry

lemma witness_selector : ∃ q : ℕ ≃ ℚ, selectorTarget q ≠ ∅ := by
  sorry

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
    AllMoments (exactWitness.pop 1).law ∧
    H1 (exactWitness.pop 1).law (exactWitness.pop 1).θ (fun x => x.1 0 + x.2 0) := by
  sorry

end TensorEngine.BorelFeedback
