import TensorEngine.Proofs.BorelFeedback.VarDim.RankRestricted

open Set Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (c : C) (f : Row K × Row L → ℝ) {R : ℝ}

/-- Weighted L¹ continuity of innovation densities and H2(b) cutoffs give population continuity even on null events. -/
lemma restricted_population_continuity (hz : ConstantZeros P K R)
    (h : ∀ r ∈ ratioBox R, RestrictedHyp P (P.balanced r) K)
    (hf : ∀ r ∈ ratioBox R, P.zeroOsc (P.balanced r) (P.classTest c f)) :
    CentersContinuous P (ratioBox R) P.balanced c f ∧ SeedContinuity P K R ∧ SurrogateContinuity P K R := by
  sorry

/-- P449 6.4: fixed-pattern continuity independent of the probability of the fixed rank event. -/
theorem vardim_rank_box {a : C → ℝ} (ha : a ∈ ratioBox R) (hz : ConstantZeros P K R)
    (h : ∀ r ∈ ratioBox R, RestrictedHyp P (P.balanced r) K)
    (hf : ∀ r ∈ ratioBox R, P.zeroOsc (P.balanced r) (P.classTest c f)) :
    CentersContinuous P (ratioBox R) P.balanced c f ∧ SeedContinuity P K R ∧ SurrogateContinuity P K R ∧
    BoxTails P R c f (fun n => P.rankEvent (P.balanced a) .source n K) ∧
    BoxAS.{u} P .source c f (widthBox R) (fun n => P.balanced (minimumRatios n.1))
      (fun n => P.rankEvent (P.balanced a) .source n K) ∧
    RankBoxCorollaries P c f (R := R) (fun n => P.rankEvent (P.balanced a) .source n K) := by
  obtain ⟨hc,hs,hA⟩ := restricted_population_continuity P c f hz h hf
  have hl r (hr : r ∈ ratioBox R) :
      P.Tails (comap (fun n : PosProfile C => minimumRatios n.1) (𝓝 r))
        .source K c f (fun _ => P.balanced r) (fun n => P.rankEvent (P.balanced a) .source n K) := by
    have h₀ := (vardim_rank_local.{u} (fun b => zero_lt_one.trans_le (hr.1 b).1) (h r hr) (hf r hr)).1
    have he := funext (rank_event_constant P hz hr ha (h r hr) (h a ha))
    simpa only [LocalTails, normalise_eq (fun b => (hr.1 b).1) hr.2, he] using h₀
  have ht := moving_of_local P .source c f (balanced_geometry (C := C) R).1
    (balanced_geometry (C := C) R).2.1 hc hl
  exact ⟨hc, hs, hA, ht, box_as_of_tails.{u} P .source c f ht, restricted_box_corollaries P c f ht⟩

end TensorEngine.BorelFeedback.VarDim
