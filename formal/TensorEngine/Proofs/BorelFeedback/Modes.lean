import TensorEngine.Proofs.BorelFeedback.Master
import TensorEngine.Proofs.ProgramsModes.MeasurablePoly
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic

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
def BoundedTest {k l : ℕ} (F : Row k × Row l → ℝ) : Prop := ∃ B : ℝ, ∀ x, |F x| ≤ B

/-- The row array augmented by the shared output scalar vector. -/
def Program.augmented (P : Program M L) (n k : ℕ) (W : Idx M n → ℝ) (i : Fin n) : Row k × Row L :=
  (P.run n k W i, P.evalScalars (P.run n k W))

/-- Equality in law after an arbitrary permutation of the augmented rows. -/
def AugmentedExchangeable (P : Program M L) (K : ℕ) : Prop :=
  ∀ n (π : Equiv.Perm (Fin n)),
    (matsLaw M n).map (fun W i => P.augmented n K W (π i)) =
      (matsLaw M n).map (P.augmented n K)

/-- Uniform polynomial moments of the empirical augmented radial envelope. -/
def AugmentedMoments (P : Program M L) (K : ℕ) : Prop :=
  ∀ p q : ℕ, ∃ C : ℝ, ∀ n, 1 ≤ n →
    let Y := fun W => avg fun i =>
      let x := P.augmented n K W i
      (1 + ‖x.1‖ + ‖x.2‖) ^ p
    Integrable (fun W => (Y W) ^ q) (matsLaw M n) ∧
      (∫ W, (Y W) ^ q ∂matsLaw M n) ≤ C

/-- Conditional L¹ and a.s. convergence for arbitrary width-dependent sub-sigma algebras. -/
def ConditionalModes (P : Program M L) {k : ℕ} (F : Row k × Row L → ℝ) : Prop :=
  ∀ {Ω : Type u} [mΩ : MeasurableSpace Ω] (μ : Measure Ω)
    (W : ∀ n, Ω → Idx M n → ℝ), Coupled μ W →
    ∀ (B : ℕ → MeasurableSpace Ω), (∀ n, B n ≤ mΩ) →
      let X := fun n w => P.stat F (P.run n k (W n w))
      Tendsto (fun n => ∫ w, |μ[X n | B n] w - P.center F| ∂μ) atTop (𝓝 0) ∧
      ∀ᵐ w ∂μ, Tendsto (fun n => μ[X n | B n] w) atTop (𝓝 (P.center F))

/-- Lʳ, uniform single-row mean, and conditional modes for one admitted test. -/
def TestModes (P : Program M L) {k : ℕ} (F : Row k × Row L → ℝ) : Prop :=
  (∀ r : ℝ, 1 ≤ r →
    (∀ n, Integrable (fun W => |P.stat F (P.run n k W) - P.center F| ^ r) (matsLaw M n)) ∧
    Tendsto (fun n => ∫ W, |P.stat F (P.run n k W) - P.center F| ^ r ∂matsLaw M n) atTop (𝓝 0)) ∧
  (∀ n (i : Fin n), Integrable (fun W => F (P.augmented n k W i)) (matsLaw M n)) ∧
  (∀ ε > 0, ∀ᶠ n in atTop, ∀ i : Fin n,
    |(∫ W, F (P.augmented n k W i) ∂matsLaw M n) - P.center F| < ε) ∧
  ConditionalModes.{u} P F

/-- Product-law convergence with the terminal scalar, tested against all bounded continuous observables.
    Width n+r removes the irrelevant widths n<r. -/
def DistinctRowsLimit (P : Program M L) (K : ℕ) : Prop :=
  ∀ r > 0, ∀ indices : (n : ℕ) → Fin r ↪ Fin (n+r),
    ∀ f : (Fin r → Row K) × Row L → ℝ, Continuous f → (∃ C : ℝ, ∀ x, |f x| ≤ C) →
      Tendsto (fun n => ∫ W, f ((fun j => P.run (n+r) K W (indices n j)),
          P.evalScalars (P.run (n+r) K W)) ∂matsLaw M (n+r)) atTop
        (𝓝 (∫ x, f x ∂(Measure.pi (fun _ : Fin r => (P.pop K).law)).prod (Measure.dirac (P.pop K).θ)))

/-- Setwise convergence uniformly over the choice of one row (constant-coefficient branch only). -/
def SetwiseRows (P : Program M L) (K : ℕ) : Prop :=
  ∀ B : Set (Row K), MeasurableSet B → ∀ ε > 0, ∀ᶠ n in atTop, ∀ i : Fin n,
    |((matsLaw M n) {W | P.run n K W i ∈ B}).toReal - ((P.pop K).law B).toReal| < ε

lemma permute_feedback (h : Standing P K) : AugmentedExchangeable P K := by
  sorry

lemma feedback_product_mode (h : Hyp P K c) (he : AugmentedExchangeable P K)
    (hs : (StagePolicy.exact c).Invariant P K) : DistinctRowsLimit P K := by
  sorry

lemma joint_growth_moments (h : Hyp P K c) (hg : GlobalProgram P K)
    (hs : (StagePolicy.exact c).Invariant P K) : AugmentedMoments P K := by
  sorry

lemma uniform_integrability_modes (h : Standing P K) (he : AugmentedExchangeable P K) {F : Row K × Row L → ℝ}
    (hFm : Measurable F) (hr : TestRate P (fun _ => Set.univ) F)
    (hu : BoundedTest F ∨ (GlobalPoly F ∧ AugmentedMoments P K)) : TestModes.{u} P F := by
  sorry

lemma constant_setwise (h : ConstantHyp P K) (he : AugmentedExchangeable P K)
    (hm : ∀ g : Row K → ℝ, Measurable g → Programs.Measurable.PolyBounded g →
      TestRate P (fun _ => Set.univ) (fun x => g x.1)) : SetwiseRows P K := by
  sorry

/-- Thm 1.4 under 1.1B: bounded modes, and polynomial modes under joint global growth. -/
theorem borel_feedback_modes (h : Hyp P K c) :
    AugmentedExchangeable P K ∧ DistinctRowsLimit P K ∧
    (∀ F : Row K × Row L → ℝ, Measurable F → (StagePolicy.exact c).Test P F →
      BoundedTest F → TestModes.{u} P F ∧ ASLimit.{u} P F) ∧
    (GlobalProgram P K → AugmentedMoments P K ∧
      ∀ F : Row K × Row L → ℝ, Measurable F → (StagePolicy.exact c).Test P F →
        GlobalPoly F → TestModes.{u} P F) := by
  have he := permute_feedback h.standing
  have hs := feedback_prefix_induction (.exact c) h K le_rfl
  refine ⟨he, feedback_product_mode h he hs, ?_, ?_⟩
  · intro F hm hF hb
    obtain ⟨ht, _, ha⟩ := borel_feedback_master.{u} h hm hF
    exact ⟨uniform_integrability_modes h.standing he hm ht (Or.inl hb), ha⟩
  · intro hg
    have hu := joint_growth_moments h hg hs
    exact ⟨hu, fun _ hm hF hp =>
      uniform_integrability_modes h.standing he hm (borel_feedback_master.{u} h hm hF).1 (Or.inr ⟨hp,hu⟩)⟩

/-- Thm 1.4 under 1.1A: additionally the row law converges setwise. -/
theorem borel_feedback_modes_constant (h : ConstantHyp P K) :
    AugmentedExchangeable P K ∧ DistinctRowsLimit P K ∧ SetwiseRows P K ∧
    (∀ F : Row K × Row L → ℝ, H1 (P.pop K).law (P.pop K).θ F →
      BoundedTest F → TestModes.{u} P F ∧ ASLimit.{u} P F) ∧
    (GlobalProgram P K → AugmentedMoments P K ∧
      ∀ F : Row K × Row L → ℝ, H1 (P.pop K).law (P.pop K).θ F →
        GlobalPoly F → TestModes.{u} P F) := by
  obtain ⟨he, hd, hb, hp⟩ := borel_feedback_modes.{u} (constant_hyp_to_hyp h)
  exact ⟨he, hd, constant_setwise h he (fun g hm hg => ((borel_feedback_constant.{u} h).2 g hm hg).1),
    fun F hF => hb F hF.1.1 (fixed_h1_comp h.standing le_rfl hF),
    fun hg => ⟨(hp hg).1, fun F hF => (hp hg).2 F hF.1.1 (fixed_h1_comp h.standing le_rfl hF)⟩⟩

end TensorEngine.BorelFeedback
