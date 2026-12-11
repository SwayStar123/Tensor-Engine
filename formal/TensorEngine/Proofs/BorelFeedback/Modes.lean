-- owner: S-G5sq
import TensorEngine.Proofs.ProgramsModes.Measurable
import TensorEngine.Proofs.BorelFeedback.Master

open Finset Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

universe u

open TensorEngine.Programs

variable {M L K : ℕ} {P : Program M L} {c : Coefficients L}

/-- Global polynomial growth in both row and scalar norms. -/
def GlobalPoly {k l : ℕ} (F : Row k × Row l → ℝ) : Prop :=
  ∃ C : ℝ, ∃ p : ℕ, ∀ u t, |F (u,t)| ≤ C * (1 + ‖u‖ + ‖t‖) ^ p

/-- Global growth of the G-inputs, moment integrands and scalar maps. -/
def GlobalProgram (P : Program M L) (K : ℕ) : Prop :=
  P.integrands K (fun _ F => GlobalPoly F) ∧ ∀ j, match P.scalar j with
    | .moment _ => True
    | .map Φ => ∃ C : ℝ, ∃ p : ℕ, ∀ t, |Φ t| ≤ C * (1 + ‖t‖) ^ p

/-- Bounded tests, equivalently global polynomial growth of degree zero. -/
def BoundedTest {α : Type*} (F : α → ℝ) : Prop := ∃ B : ℝ, ∀ x, |F x| ≤ B

/-- The row array augmented by the shared output scalar vector. -/
def Program.augmented (P : Program M L) (n k : ℕ) (W : Idx M n → ℝ) (i : Fin n) : Row k × Row L :=
  (P.run n k W i, P.evalScalars (P.run n k W))

/-- Exchangeability is the repository's permutation-invariance predicate for a row law. -/
def AugmentedExchangeable (P : Program M L) (K : ℕ) : Prop :=
  ∀ n, Blocks.Exchangeable ((matsLaw M n).map (P.augmented n K))

/-- Encode an augmented row as a single finite row for the shared mode calculus. -/
def unpackAugmented {k l : ℕ} (u : Row (k+l)) : Row k × Row l :=
  (fun i => u (Fin.castAdd l i), fun j => u (Fin.natAdd k j))

/-- The finite-width law and frozen augmented limit for the shared mode calculus. -/
def Program.modeModel (P : Program M L) (k : ℕ) (hp : IsProbabilityMeasure (P.pop k).law) :
    ProgramsModes.RowModel (fun n => Idx M n → ℝ) (Row k) id (k+L) where
  law := matsLaw M
  row n W i := Fin.append (P.augmented n k W i).1 (P.augmented n k W i).2
  noise := (P.pop k).law
  limitRow u := Fin.append u (P.pop k).θ
  law_prob _ := inferInstance
  noise_prob := hp

/-- Admitted augmented observables, restricted to the requested growth regime. -/
def ModeTests (P : Program M L) (c : Coefficients L) (k : ℕ) (bounded : Bool) :
    Set (Row (k+L) → ℝ) :=
  {f | Measurable f ∧ (if bounded then BoundedTest f else Programs.Measurable.PolyBounded f) ∧
    H1 (P.reducedLaw k) (P.pop k).θ (P.comp c (fun x => f (Fin.append x.1 x.2)))}

/-- With the constant reduction, admit all full-row H1 observables without requiring user composition. -/
def ConstantModeTests (P : Program M L) (k : ℕ) (bounded : Bool) : Set (Row (k+L) → ℝ) :=
  {f | (if bounded then BoundedTest f else Programs.Measurable.PolyBounded f) ∧
    H1 (P.pop k).law (P.pop k).θ (fun x => f (Fin.append x.1 x.2))}

/-- Setwise convergence uniformly over the choice of one row (constant-coefficient branch only). -/
def SetwiseRows (P : Program M L) (K : ℕ) : Prop :=
  ∀ B : Set (Row K), MeasurableSet B → ∀ ε > 0, ∀ᶠ n in atTop, ∀ i : Fin n,
    |((matsLaw M n) {W | P.run n K W i ∈ B}).toReal - ((P.pop K).law B).toReal| < ε

lemma permute_feedback (h : Standing P K) : AugmentedExchangeable P K := by
  sorry

lemma mode_limit_prob (h : Standing P K) : IsProbabilityMeasure (P.pop K).law := by
  sorry

lemma bounded_row_modes (h : HybridHyp P K ∅ c) (hp : IsProbabilityMeasure (P.pop K).law)
    (he : AugmentedExchangeable P K) :
    (P.modeModel K hp).Modes.{u} (ModeTests P c K true) := by
  sorry

lemma joint_growth_moments (h : HybridHyp P K ∅ c) (hg : GlobalProgram P K)
    (hp : IsProbabilityMeasure (P.pop K).law) :
    ∀ p, (P.modeModel K hp).PolyRowMoments p := by
  sorry

lemma polynomial_row_modes (h : HybridHyp P K ∅ c) (hp : IsProbabilityMeasure (P.pop K).law)
    (he : AugmentedExchangeable P K) (hm : ∀ p, (P.modeModel K hp).PolyRowMoments p) :
    (P.modeModel K hp).Modes.{u} (ModeTests P c K false) := by
  sorry

lemma constant_setwise (h : ConstantHyp P K) (he : AugmentedExchangeable P K)
    (hm : ∀ g : Row K → ℝ, Measurable g → Programs.Measurable.PolyBounded g →
      TestRate P (fun _ => Set.univ) (fun x => g x.1)) : SetwiseRows P K := by
  sorry

lemma constant_modes_restrict (h : ConstantHyp P K) (hp : IsProbabilityMeasure (P.pop K).law)
    (b : Bool) (hm : (P.modeModel K hp).Modes.{u} (ModeTests P (fun j _ => P.coef j) K b)) :
    (P.modeModel K hp).Modes.{u} (ConstantModeTests P K b) := by
  sorry

/-- Thm 1.4: apply the existing modes calculus to the augmented rows; the limit repeats the deterministic scalar. -/
theorem borel_feedback_modes (h : HybridHyp P K ∅ c) :
    AugmentedExchangeable P K ∧
    ∃ hp : IsProbabilityMeasure (P.pop K).law,
      (P.modeModel K hp).Modes.{u} (ModeTests P c K true) ∧
      (∀ F : Row K × Row L → ℝ, H1 (P.reducedLaw K) (P.pop K).θ (P.comp c F) →
        Measurable F → BoundedTest F → ASLimit.{u} P F) ∧
      (GlobalProgram P K → (∀ p, (P.modeModel K hp).PolyRowMoments p) ∧
        (P.modeModel K hp).Modes.{u} (ModeTests P c K false)) := by
  have hp := mode_limit_prob h.standing
  have he := permute_feedback h.standing
  refine ⟨he, hp, bounded_row_modes h hp he, ?_, ?_⟩
  · intro F hF hm _
    exact (borel_feedback_master.{u} h hm hF).2.2
  · intro hg
    have hm := joint_growth_moments h hg hp
    exact ⟨hm, polynomial_row_modes h hp he hm⟩

/-- Thm 1.4 under 1.1A: additionally the row law converges setwise. -/
theorem borel_feedback_modes_constant (h : ConstantHyp P K) :
    AugmentedExchangeable P K ∧ SetwiseRows P K ∧
    ∃ hp : IsProbabilityMeasure (P.pop K).law,
      (P.modeModel K hp).Modes.{u} (ConstantModeTests P K true) ∧
      (∀ F : Row K × Row L → ℝ, H1 (P.pop K).law (P.pop K).θ F → BoundedTest F → ASLimit.{u} P F) ∧
      (GlobalProgram P K → (∀ p, (P.modeModel K hp).PolyRowMoments p) ∧
        (P.modeModel K hp).Modes.{u} (ConstantModeTests P K false)) := by
  obtain ⟨he, hp, hb, ha, hg⟩ := borel_feedback_modes.{u} (constant_hyp_to_hyp h)
  refine ⟨he, constant_setwise h he (fun g hm hg => ((borel_feedback_constant.{u} h).2 g hm hg).1), hp,
    constant_modes_restrict h hp true hb, ?_, ?_⟩
  · intro F hF
    exact ha F (fixed_h1_comp h.standing le_rfl hF) hF.1.1
  · intro hs
    exact ⟨(hg hs).1, constant_modes_restrict h hp false (hg hs).2⟩

end TensorEngine.BorelFeedback
