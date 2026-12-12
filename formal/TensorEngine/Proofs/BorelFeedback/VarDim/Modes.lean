import TensorEngine.Proofs.BorelFeedback.VarDim.ModeState
import TensorEngine.Proofs.BorelFeedback.VarDim.BalancedLocal
import TensorEngine.Proofs.BorelFeedback.VarDim.FrozenReconstruction
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic

open Set Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (v : Convention) (c : C) (f : Row K × Row L → ℝ)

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
  obtain ⟨dead,b,he,hi,_⟩ := h
  exact valid_jointBorel (q := .hybrid dead b) ⟨he,hi⟩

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
    ClassExchangeable P .source K ∧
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
    ClassExchangeable P .source K ∧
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
    ClassExchangeable P .source K ∧
    (TestBounded f → BalancedModes.{u} P .source c f R) ∧
    (P.globalPoly K → GlobalPoly f →
      EnvelopeMoments P .source c (K := K) (fun n : widthBox (C := C) R => n.val) ∧
      BalancedModes.{u} P .source c f R) :=
  vardim_hybrid_box P c f hR (fun r hr => comp_to_hybrid (h r hr))

end TensorEngine.BorelFeedback.VarDim
