import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import TensorEngine.Proofs.BorelFeedback.VarDim.ClassFactor
import TensorEngine.Proofs.BorelFeedback.VarDim.ClassPermutations
import TensorEngine.Proofs.BorelFeedback.VarDim.ObservedRows
import TensorEngine.Proofs.BorelFeedback.VarDim.Schedules

open Set Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (v : Convention) (c : C) (f : Row K × Row L → ℝ)

/-- Joint class-row and scalar array on the active rectangles. -/
def jointRows (n : PosProfile C) (W : Draw M n) : (∀ b : C, Fin (n.1 b) → Row K) × Row L :=
  (fun b i => (Program.observe P v b n W ⟨i.val, i.isLt.trans_le (le_outerWidth n.1 b)⟩).1,
    P.parameters v n K W)

/-- Independent permutations of each class leave the joint row/scalar law invariant. -/
def ClassExchangeable (K : ℕ) : Prop :=
  ∀ (n : PosProfile C) (π : ∀ b : C, Equiv.Perm (Fin (n.1 b))),
    (matsLaw M (Width n)).map (fun W =>
      let z := jointRows P v (K := K) n W
      (fun b i => z.1 b (π b i), z.2)) = (matsLaw M (Width n)).map (jointRows P v (K := K) n)

lemma measurable_jointRows (h : P.jointBorel K) (n : PosProfile C) :
    Measurable (jointRows P v (K := K) n) := by
  have hr := measurable_window_run (v := v) h le_rfl n
  apply Measurable.prodMk
  · refine measurable_pi_iff.2 fun b => measurable_pi_iff.2 fun i => ?_
    exact (measurable_mask (P := P) b).comp ((measurable_pi_apply _).comp hr)
  · exact (measurable_window_scalars h n (Width n) K).comp hr

lemma class_exchangeable (K : ℕ) (h : P.jointBorel K) : ClassExchangeable P v K := by
  intro n π
  have hj := measurable_jointRows P v h n
  have hp := permuteDraw_law P n π
  have he : (fun W =>
      let z := jointRows P v (K := K) n W
      (fun b i => z.1 b (π b i), z.2)) =
      jointRows P v (K := K) n ∘ (fun W => W ∘ permuteDrawEquiv P n π) := by
    funext W
    apply Prod.ext
    · funext b i
      change P.mask b (P.run v n K W (Fin.castLE (le_outerWidth n.1 b) (π b i))) =
        P.mask b (P.run v n K (W ∘ permuteDrawEquiv P n π)
          (Fin.castLE (le_outerWidth n.1 b) i))
      rw [run_permuteDraw, mask_permuteRows, padPerm_apply_active]
    · change P.parameters v n K W = P.parameters v n K (W ∘ permuteDrawEquiv P n π)
      unfold Program.parameters
      rw [run_permuteDraw, scalars_permuteRows]
  rw [he, ← Measure.map_map hj hp.measurable, hp.map_eq]

/-- The envelope used to pass from polynomial bounds to uniform integrability. -/
def empiricalEnvelope (K p : ℕ) (n : PosProfile C) (W : Draw M n) : ℝ :=
  winAvg (n.1 c) fun i =>
    let x := Program.observe P v c (k := K) n W i
    (1 + ‖x.1‖ + ‖x.2‖) ^ p

/-- All polynomial moments of the empirical envelope are uniformly bounded on the family. -/
def EnvelopeMoments {ι : Type*} (n : ι → PosProfile C) : Prop :=
  ∀ p q : ℕ, ∃ H : ℝ, ∀ j,
    Integrable (fun W => empiricalEnvelope P v c K p (n j) W ^ q) (matsLaw M (Width (n j))) ∧
    ∫ W, empiricalEnvelope P v c K p (n j) W ^ q ∂matsLaw M (Width (n j)) ≤ H

/-- Empirical Lʳ, uniform row-mean and conditional L¹ convergence on profile-indexed spaces. -/
def MarginalModes {ι : Type*} (B : Filter ι) (n : ι → PosProfile C) (p : ι → Scales) : Prop :=
  (∀ r : ℝ, 1 ≤ r →
    (∀ᶠ j in B, Integrable (fun W => |P.average v (n j) c f W - P.realLimit (p j) c f| ^ r)
      (matsLaw M (Width (n j)))) ∧ Tendsto (fun j =>
    ∫ W, |P.average v (n j) c f W - P.realLimit (p j) c f| ^ r ∂matsLaw M (Width (n j))) B (𝓝 0)) ∧
  (∀ j, ∀ i : Fin (Width (n j)), i.val < (n j).1 c →
    Integrable (fun W => f (Program.observe P v c (n j) W i)) (matsLaw M (Width (n j)))) ∧
  (∀ ε > (0 : ℝ), ∀ᶠ j in B, ∀ i : Fin (Width (n j)), i.val < (n j).1 c →
    |(∫ W, f (Program.observe P v c (n j) W i) ∂matsLaw M (Width (n j))) - P.realLimit (p j) c f| ≤ ε) ∧
  ∀ (A : ∀ j, MeasurableSpace (Draw M (n j))), (∀ j, A j ≤ MeasurableSpace.pi) →
    Tendsto (fun j => ∫ W, |((matsLaw M (Width (n j)))[P.average v (n j) c f | A j]) W -
      P.realLimit (p j) c f| ∂matsLaw M (Width (n j))) B (𝓝 0)

/-- Conditional a.s. tracking for arbitrary sub-sigma algebras on a schedule coupling. -/
def ConditionalAS (n : ℕ → PosProfile C) (p : ℕ → Scales) : Prop :=
  ∀ {Ω : Type u} [m : MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (W : ∀ j, Ω → Draw M (n j)), DrawCoupling μ n W →
    ∀ (A : ℕ → MeasurableSpace Ω), (∀ j, A j ≤ m) →
      ∀ᵐ ω ∂μ, Tendsto (fun j =>
        (μ[(fun w => P.average v (n j) c f (W j w)) | A j]) ω - P.realLimit (p j) c f) atTop (𝓝 0)

/-- Bounded tests are globally bounded in both arguments. -/
def TestBounded : Prop := ∃ B : ℝ, ∀ u, |f u| ≤ B

/-- Box modes at the moving centre; powers are of the minimum width. -/
def BalancedModes (R : ℝ) : Prop :=
  MarginalModes P v c f
    (comap (fun n : PosProfile C => minDim n.1) atTop ⊓ Filter.principal (widthBox R)) id
    (fun n => P.balanced (minimumRatios n.1)) ∧
    ∀ n : ℕ → PosProfile C, (∀ j, n j ∈ widthBox R) →
      (∃ s : ℕ, Summable (fun j => ((minDim (n j).1 : ℝ)⁻¹) ^ s)) →
      ConditionalAS.{u} P v c f n (fun j => P.balanced (minimumRatios (n j).1))

/-- Finite arrays of distinct active rows converge to the independent class laws and frozen scalar. -/
def DistinctRows (n : ℕ → PosProfile C) (p : Scales) : Prop :=
  ∀ (k : C → ℕ) (idx : ∀ j b, Fin (k b) → Fin ((n j).1 b)), (∀ᶠ j in atTop, ∀ b, Function.Injective (idx j b)) →
  ∀ g : ((∀ b, Fin (k b) → Row K) × Row L) → ℝ, Continuous g → (∃ B : ℝ, ∀ x, |g x| ≤ B) →
    Tendsto (fun j => ∫ W,
      let z := jointRows P v (K := K) (n j) W
      g (fun b i => z.1 b (idx j b i), z.2) ∂matsLaw M (Width (n j))) atTop
      (𝓝 (∫ u, g (u, (P.pop p K).θ) ∂Measure.pi (fun b => Measure.pi (fun _ : Fin (k b) => P.classLaw p K b))))

end TensorEngine.BorelFeedback.VarDim
