import TensorEngine.Proofs.BorelFeedback.VarDim.RankBox
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic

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
def Exchangeable (K : ℕ) : Prop :=
  ∀ (n : PosProfile C) (π : ∀ b : C, Equiv.Perm (Fin (n.1 b))),
    (matsLaw M (Width n)).map (fun W =>
      let z := jointRows P v (K := K) n W
      (fun b i => z.1 b (π b i), z.2)) = (matsLaw M (Width n)).map (jointRows P v (K := K) n)

lemma class_exchangeable (K : ℕ) (h : P.jointBorel K) : Exchangeable P v K := by
  sorry

/-- The envelope used to pass from polynomial bounds to uniform integrability. -/
def empiricalEnvelope (K p : ℕ) (n : PosProfile C) (W : Draw M n) : ℝ :=
  winAvg (n.1 c) fun i =>
    let x := Program.observe P v c (k := K) n W i
    (1 + ‖x.1‖ + ‖x.2‖) ^ p

/-- All polynomial moments of the empirical envelope are uniformly bounded on the family. -/
def EnvelopeMoments {ι : Type*} (n : ι → PosProfile C) : Prop :=
  ∀ p q : ℕ, ∃ H : ℝ, ∀ j,
    ∫ W, empiricalEnvelope P v c K p (n j) W ^ q ∂matsLaw M (Width (n j)) ≤ H

/-- Empirical Lʳ, uniform row-mean and conditional L¹ convergence on profile-indexed spaces. -/
def MarginalModes {ι : Type*} (B : Filter ι) (n : ι → PosProfile C) (p : ι → Scales) : Prop :=
  (∀ r : ℝ, 1 ≤ r → Tendsto (fun j =>
    ∫ W, |P.average v (n j) c f W - P.realLimit (p j) c f| ^ r ∂matsLaw M (Width (n j))) B (𝓝 0)) ∧
  (∀ ε > (0 : ℝ), ∀ᶠ j in B, ∀ i : Fin (Width (n j)), i.val < (n j).1 c →
    |(∫ W, f (Program.observe P v c (n j) W i) ∂matsLaw M (Width (n j))) - P.realLimit (p j) c f| ≤ ε) ∧
  ∀ (A : ∀ j, MeasurableSpace (Draw M (n j))), (∀ j, A j ≤ (inferInstance : MeasurableSpace (Draw M (n j)))) →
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

/-- Bounded-test modes follow by exchangeability and the all-order moving-centre tails. -/
lemma bounded_box_modes {R : ℝ} (ht : BoxTails P R c f (allDraws M))
    (hb : TestBounded f) : BalancedModes.{u} P .source c f R := by
  sorry

/-- Polynomial bounds plus every-order envelope tails upgrade the balanced-box modes. -/
lemma polynomial_box_modes {R : ℝ} (hg : P.globalPoly K) (hf : GlobalPoly f)
    (ht : ∀ p : ℕ, BoxTails P R c (fun x : Row K × Row L => (1 + ‖x.1‖ + ‖x.2‖) ^ p) (allDraws M))
    (h : BoxTails P R c f (allDraws M)) :
    EnvelopeMoments P .source c (K := K) (fun n : widthBox (C := C) R => n.val) ∧
      BalancedModes.{u} P .source c f R := by
  sorry

/-- P446 3.2(4b): all upgrades along one ratio schedule, without box hypotheses. -/
lemma ratio_modes {ρ : C → ℝ} (hρ : ∀ b, 0 < ρ b) (h : ExactHyp P (P.balanced ρ) K c f)
    (n : ℕ → PosProfile C) (w : ℕ → ℝ) (hn : RatioSchedule n w ρ) (hw : Tendsto w atTop atTop) :
    (TestBounded f → MarginalModes P .source c f atTop n (fun _ => P.balanced ρ)) ∧
    (P.globalPoly K → EnvelopeMoments P .source c (K := K) n) ∧
    (P.globalPoly K → GlobalPoly f → MarginalModes P .source c f atTop n (fun _ => P.balanced ρ)) ∧
    ((TestBounded f ∨ (P.globalPoly K ∧ GlobalPoly f)) →
      (∃ s : ℕ, Summable (fun j => (w j)⁻¹ ^ s)) →
      ConditionalAS.{u} P .source c f n (fun _ => P.balanced ρ)) ∧
    DistinctRows (K := K) P .source n (P.balanced ρ) := by
  sorry

/-- The smooth envelope is admitted under either exact-composed or repaired hybrid hypotheses. -/
lemma envelope_hybrid {p : Scales} (h : HybridHyp P p K c f) (q : ℕ) :
    HybridHyp P p K c (fun x => (1 + ‖x.1‖ + ‖x.2‖) ^ q) := by
  sorry

/-- The all-one reference in a nonempty box supplies effective Borel measurability. -/
lemma hybrid_joint_borel {p : Scales} (h : HybridHyp P p K c f) : P.jointBorel K := by
  sorry

/-- Parameter-free Borel indicators give setwise class-row convergence in the constant branch. -/
lemma ratio_setwise_rows {ρ : C → ℝ} (hρ : ∀ b, 0 < ρ b) (h : ConstantHyp P (P.balanced ρ) K)
    (n : ℕ → PosProfile C) (w : ℕ → ℝ) (hn : RatioSchedule n w ρ) (hw : Tendsto w atTop atTop) :
    ∀ N : Set (Row K), MeasurableSet N → ∀ ε > (0 : ℝ), ∀ᶠ j in atTop,
    ∀ i : Fin (Width (n j)), i.val < (n j).1 c →
      |(matsLaw M (Width (n j)) {W | (Program.observe P .source c (k := K) (n j) W i).1 ∈ N}).toReal -
        (P.classLaw (P.balanced ρ) K c N).toReal| < ε := by
  sorry

/-- P446 3.2(4b): bounded and polynomial modes need only the single positive limiting ratio. -/
theorem vardim_feedback_ratio_modes {ρ : C → ℝ} (hρ : ∀ b, 0 < ρ b) (h : ExactHyp P (P.balanced ρ) K c f)
    (n : ℕ → PosProfile C) (w : ℕ → ℝ) (hn : RatioSchedule n w ρ) (hw : Tendsto w atTop atTop) :
    Exchangeable P .source K ∧
    (TestBounded f → MarginalModes P .source c f atTop n (fun _ => P.balanced ρ)) ∧
    (P.globalPoly K → EnvelopeMoments P .source c (K := K) n) ∧
    (P.globalPoly K → GlobalPoly f → MarginalModes P .source c f atTop n (fun _ => P.balanced ρ)) ∧
    ((TestBounded f ∨ (P.globalPoly K ∧ GlobalPoly f)) →
      (∃ s : ℕ, Summable (fun j => (w j)⁻¹ ^ s)) →
      ConditionalAS.{u} P .source c f n (fun _ => P.balanced ρ)) ∧
    DistinctRows (K := K) P .source n (P.balanced ρ) :=
  ⟨class_exchangeable P .source K (hybrid_joint_borel P c f (comp_to_hybrid h)),
    ratio_modes P c f hρ h n w hn hw⟩

/-- P449 6.2: partitions may vary with ratio; bounded and globally polynomial modes on the box. -/
theorem vardim_hybrid_box {R : ℝ} (hR : 1 ≤ R) (h : ∀ r ∈ ratioBox R, HybridHyp P (P.balanced r) K c f) :
    CentersContinuous P (ratioBox R) P.balanced c f ∧ BoxTails P R c f (allDraws M) ∧
    BoxAS.{u} P .source c f (widthBox R) (fun n => P.balanced (minimumRatios n.1)) (allDraws M) ∧
    Exchangeable P .source K ∧
    (TestBounded f → BalancedModes.{u} P .source c f R) ∧
    (P.globalPoly K → GlobalPoly f →
      EnvelopeMoments P .source c (K := K) (fun n : widthBox (C := C) R => n.val) ∧
      BalancedModes.{u} P .source c f R) := by
  have hlocal (g : Row K × Row L → ℝ) (hg : ∀ r ∈ ratioBox R, HybridHyp P (P.balanced r) K c g) :
      ∀ r ∈ ratioBox R, LocalTails P r c g (allDraws M) :=
    fun r hr => (vardim_hybrid_local.{u} (fun b => zero_lt_one.trans_le (hr.1 b).1) (hg r hr)).1
  obtain ⟨hc, ht, ha⟩ := unconditional_box.{u} P c f (hlocal f h)
  have h1 : (1 : C → ℝ) ∈ ratioBox R := ⟨fun _ => ⟨le_rfl,hR⟩, Classical.choice ‹Nonempty C›, rfl⟩
  refine ⟨hc, ht, ha, class_exchangeable P .source K (hybrid_joint_borel P c f (h 1 h1)),
    bounded_box_modes P c f ht, ?_⟩
  intro hg hf
  apply polynomial_box_modes P c f hg hf _ ht
  intro q
  exact (unconditional_box.{u} P c _ (hlocal _ fun r hr => envelope_hybrid P c f (h r hr) q)).2.1

/-- P446 3.2: moving centres and box modes use box hypotheses, ratio-schedule modes use only the local ratio. -/
theorem vardim_feedback_box {R : ℝ} (hR : 1 ≤ R) (h : ∀ r ∈ ratioBox R, ExactHyp P (P.balanced r) K c f) :
    CentersContinuous P (ratioBox R) P.balanced c f ∧ BoxTails P R c f (allDraws M) ∧
    BoxAS.{u} P .source c f (widthBox R) (fun n => P.balanced (minimumRatios n.1)) (allDraws M) ∧
    Exchangeable P .source K ∧
    (TestBounded f → BalancedModes.{u} P .source c f R) ∧
    (P.globalPoly K → GlobalPoly f →
      EnvelopeMoments P .source c (K := K) (fun n : widthBox (C := C) R => n.val) ∧
      BalancedModes.{u} P .source c f R) :=
  vardim_hybrid_box P c f hR (fun r hr => comp_to_hybrid (h r hr))

end TensorEngine.BorelFeedback.VarDim
