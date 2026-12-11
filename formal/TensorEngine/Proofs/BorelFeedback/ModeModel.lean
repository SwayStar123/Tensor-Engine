-- owner: S-G5sq
import TensorEngine.Proofs.ProgramsModes.Measurable
import TensorEngine.Proofs.Programs.ClipMom.Seed
import TensorEngine.Proofs.BorelFeedback.Population
import TensorEngine.Proofs.BorelFeedback.ProgramResampling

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

private lemma evalScalars_permute (P : Program M L) {n k : ℕ} (π : Equiv.Perm (Fin n)) (G : Fin n → Row k) :
    P.evalScalars (fun i => G (π i)) = P.evalScalars G := by
  unfold Program.evalScalars
  congr 1
  funext t j
  split_ifs with hj
  · cases P.scalar j with
    | map => rfl
    | moment ψ =>
      simp only [Programs.Measurable.winAvg, Fin.isLt, if_true]
      rw [Equiv.sum_comp π (fun i => ψ (GenX.restrRow hj (G i), prior j t))]
  · rfl

lemma permute_feedback (h : Standing P K) : AugmentedExchangeable P K := by
  intro n π
  have hX : ClipMom.Equivariant P.X := by
    intro m k p G
    funext i
    simp only [Program.X, evalScalars_permute]
  have hrun := measurable_run_before h n K le_rfl
  have ha : Measurable (P.augmented n K) := measurable_pi_iff.2 fun i =>
    ((measurable_pi_apply i).comp hrun).prodMk ((measurable_evalScalars h n K).comp hrun)
  have hrow : Measurable (fun G : Fin n → Row K × Row L => fun i => G (π i)) :=
    measurable_pi_iff.2 fun i => measurable_pi_apply (π i)
  let e : Equiv.Perm (Idx M n) := (Equiv.refl _).prodCongr (π.prodCongr π)
  have hperm : MeasurePreserving (ClipMom.permW (M := M) π) (matsLaw M n) (matsLaw M n) := by
    have he : ClipMom.permW (M := M) π = MeasurableEquiv.piCongrLeft (fun _ => ℝ) e.symm := by
      funext W i
      change W (e i) = _
      simpa only [Equiv.symm_apply_apply] using
        (MeasurableEquiv.piCongrLeft_apply_apply e.symm (β := fun _ => ℝ) W (e i)).symm
    rw [he]
    exact measurePreserving_piCongrLeft (fun _ : Idx M n => ProbabilityTheory.gaussianReal 0 1) e.symm
  have he : (fun G : Fin n → Row K × Row L => fun i => G (π i)) ∘ P.augmented n K =
      P.augmented n K ∘ ClipMom.permW π := by
    funext W i
    have hg : P.run n K (ClipMom.permW π W) = fun i => P.run n K W (π i) :=
      ClipMom.gvarsT_perm (mat := P.mat) (tr := P.tr) hX π W K
    simp only [Function.comp_apply, Program.augmented, hg, evalScalars_permute]
  rw [Measure.map_map hrow ha, he, ← Measure.map_map ha hperm.measurable, hperm.map_eq]

lemma mode_limit_prob (h : Standing P K) : IsProbabilityMeasure (P.pop K).law := by
  exact (probability_moments_pop h K le_rfl).1

end TensorEngine.BorelFeedback
