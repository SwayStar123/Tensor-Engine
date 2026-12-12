import TensorEngine.Proofs.BorelFeedback.VarDim.BoundedModeTransfer
import TensorEngine.Proofs.BorelFeedback.VarDim.ModeState
import TensorEngine.Proofs.BorelFeedback.VarDim.BalancedLocal
import TensorEngine.Proofs.BorelFeedback.VarDim.ClassSupport
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic

open Set Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (v : Convention) (c : C) (f : Row K × Row L → ℝ)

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
  intro N hN ε hε
  classical
  let g : Row K → ℝ := N.indicator (fun _ => 1)
  let f₀ : Row K × Row L → ℝ := g ∘ Prod.fst
  let p : Scales := P.balanced ρ
  have hp := constant_jointBorel h
  have hg : Measurable g := measurable_const.indicator hN
  have hgb (u : Row K) : |g u| ≤ 1 := by
    by_cases hu : u ∈ N <;> simp [g,hu]
  have hTest : Measurable (P.classTest c f₀) :=
    hg.comp ((measurable_mask c).comp measurable_fst)
  have he := constant_bounded_exact h c g hg ⟨1,hgb⟩
  have hRatio := (vardim_feedback_local.{0} hρ he).2.2 n w hn
  have hProb : InProbability P .source c f₀ n (fun _ => p) := by
    apply hRatio.1 hw
    simpa only [allDraws,compl_univ,measure_empty] using
      (tendsto_const_nhds : Tendsto (fun _ : ℕ => (0 : ℝ≥0∞)) atTop (𝓝 0))
  have hModes := bounded_marginal_modes_of_tails P .source c f₀ atTop n (fun _ => p)
    hp hTest ⟨1,fun x => hgb x.1⟩ (fun δ hδ => by
      apply tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (hProb δ hδ) (fun _ => bot_le)
      intro j
      exact measure_mono fun _ he => Or.inl he)
  have hμ : P.realLimit p c f₀ = (P.classLaw p K c N).toReal := by
    change (∫ u, g (P.mask c u) ∂(P.pop p K).law) = _
    rw [← integral_map (μ := (P.pop p K).law) (measurable_mask (P := P) c).aemeasurable hg.aestronglyMeasurable]
    change (∫ u, N.indicator (fun _ => (1 : ℝ)) u ∂P.classLaw p K c) = _
    exact integral_indicator_one hN
  filter_upwards [hModes.2.1 (ε/2) (half_pos hε)] with j hj i hi
  let E := {W | (Program.observe P .source c (k := K) (n j) W i).1 ∈ N}
  have hEm : MeasurableSet E := hN.preimage
    ((measurable_mask (P := P) c).comp ((measurable_pi_apply i).comp
      (measurable_window_run (v := .source) hp le_rfl (n j))))
  have he : (∫ W, f₀ (Program.observe P .source c (n j) W i) ∂matsLaw M (Width (n j))) =
      (matsLaw M (Width (n j)) E).toReal := by
    have hEq (W : Draw M (n j)) : f₀ (Program.observe P .source c (n j) W i) =
        E.indicator (fun _ => 1) W := by
      change N.indicator (fun _ => (1 : ℝ)) (Program.observe P .source c (k := K) (n j) W i).1 = _
      by_cases hw : W ∈ E
      · rw [Set.indicator_of_mem hw,Set.indicator_of_mem (show
          (Program.observe P .source c (k := K) (n j) W i).1 ∈ N from hw)]
      · rw [Set.indicator_of_notMem hw,Set.indicator_of_notMem (show
          (Program.observe P .source c (k := K) (n j) W i).1 ∉ N from hw)]
    simp_rw [hEq]
    exact integral_indicator_one hEm
  have H := hj i hi
  rw [he,hμ] at H
  exact H.trans_lt (half_lt_self hε)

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
    DistinctRows (K := K) P .source n (P.balanced ρ) ∧
    (ConstantHyp P (P.balanced ρ) K →
      ∀ N : Set (Row K), MeasurableSet N → ∀ ε > (0 : ℝ), ∀ᶠ j in atTop,
      ∀ i : Fin (Width (n j)), i.val < (n j).1 c →
        |(matsLaw M (Width (n j)) {W | (Program.observe P .source c (k := K) (n j) W i).1 ∈ N}).toReal -
          (P.classLaw (P.balanced ρ) K c N).toReal| < ε) := by
  obtain ⟨hb, he, hm, ha, hd⟩ := ratio_modes P c f hρ h n w hn hw
  exact ⟨class_exchangeable P .source K (hybrid_joint_borel P c f (comp_to_hybrid h)),
    hb, he, hm, ha, hd, fun hc => ratio_setwise_rows P c hρ hc n w hn hw⟩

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
  have hm : Measurable (P.classTest c f) := by
    obtain ⟨_,_,_,_,hf⟩ := h 1 h1
    exact hf.1
  have hp := hybrid_joint_borel P c f (h 1 h1)
  refine ⟨hc, ht, ha, class_exchangeable P .source K hp,
    bounded_box_modes P c f hp hm ht, ?_⟩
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
