import TensorEngine.Proofs.BorelFeedback.VarDim.RankRestricted
import TensorEngine.Proofs.BorelFeedback.VarDim.RankScalars

open Set Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (c : C) (f : Row K × Row L → ℝ) {R : ℝ}

/-- Weighted setwise continuity of retained rows and H2(b) cutoffs give population continuity even on null events. -/
lemma restricted_population_continuity (hz : ConstantZeros P K R)
    (h : ∀ r ∈ ratioBox R, RestrictedHyp P (P.balanced r) K)
    (hf : ∀ r ∈ ratioBox R, P.zeroOsc (P.balanced r) (P.classTest c f)) :
    CentersContinuous P (ratioBox R) P.balanced c f ∧ SeedContinuity P K R ∧ SurrogateContinuity P K R := by
  let X := ↥(ratioBox (C := C) R)
  have he (i j : C) : Continuous (fun r : X => √(r.val i / r.val j)) := by
    have hc (b : C) : Continuous (fun r : X => r.val b) :=
      (continuous_apply b).comp continuous_subtype_val
    exact ((hc i).div (hc j) (fun r => (zero_lt_one.trans_le (r.property.1 j).1).ne')).sqrt
  let T : RankPath P K X := {
    scale := fun r => P.balanced r.val
    hyp := fun r => h r.val r.property
    sigma := fun j => he _ _
    gamma := fun j => he _ _
    zeros := fun a b => hz _ a.property _ b.property
    keep := fun a b k hk => keep_eq_of_earlier_zeros P hk (h _ a.property) (h _ b.property)
      (fun j hj => hz _ a.property _ b.property j (hj.trans hk)) }
  have hc : SeedContinuity P K R := by
    intro k hk
    refine ⟨continuousOn_iff_continuous_restrict.2 (continuous_iff_continuousAt.2 fun a => ?_),
      continuousOn_iff_continuous_restrict.2 (continuous_iff_continuousAt.2 fun a => ?_),
      continuousOn_iff_continuous_restrict.2 (continuous_iff_continuousAt.2 fun a => ?_)⟩
    · exact (T.ready a hk.le).coef hk
    · exact (T.ready a hk.le).stein hk
    · exact (T.ready a hk.le).pivot hk
  refine ⟨⟨continuousOn_iff_continuous_restrict.2 (continuous_iff_continuousAt.2 fun a =>
      (T.ready a le_rfl).theta),continuousOn_iff_continuous_restrict.2
        (continuous_iff_continuousAt.2 fun a => T.limit a c f (hf _ a.property))⟩,hc,?_⟩
  intro k hk
  refine continuousOn_iff_continuous_restrict.2 (continuous_iff_continuousAt.2 fun a =>
    continuousAt_pi.2 fun j => continuousAt_pi.2 fun i => ?_)
  have hj := j.isLt.trans_le hk
  change ContinuousAt (fun b : X =>
    if P.pivot (T.scale b) j = 0 ∧ i.val ∈ P.keep (T.scale b) j (cls P.mat P.tr j)
    then P.coef (T.scale b) j i else 0) a
  simp_rw [fun b => T.zeros b a j hj,fun b => T.keep b a j hj]
  split_ifs
  · exact continuousAt_pi.1 ((T.ready a hj.le).coef hj) i
  · exact continuousAt_const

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
