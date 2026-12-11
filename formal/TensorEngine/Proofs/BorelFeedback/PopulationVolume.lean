-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.FrozenPopulation
import TensorEngine.Proofs.BorelFeedback.ReducedProjection
import TensorEngine.Proofs.BorelFeedback.ReducedPositive

open Finset MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (limLaw stepRow meanStar PolyMoments)

variable {M L K k : ℕ} {P : Program M L}

private lemma map_ac {Ω Ω' : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω']
    {μ ν : Measure Ω} (h : μ ≪ ν) {f : Ω → Ω'} (hf : Measurable f) :
    μ.map f ≪ ν.map f := by
  refine Measure.AbsolutelyContinuous.mk fun B hB hN => ?_
  rw [Measure.map_apply hf hB] at hN ⊢
  exact h hN

private lemma population_successor_push (h : Standing P K) (hk : k < K) :
    (P.pop (k+1)).law = ((P.pop k).law.prod (gaussianReal 0 1)).map
      (stepRow P.mat P.tr 1 P.freeze 1 (P.pop k).law) := by
  rw [pop_eq_frozen h (k+1) hk, pop_eq_frozen h k hk.le]
  rfl

private lemma measurable_population_stepRow (h : Standing P K) (hk : k < K) :
    Measurable (stepRow P.mat P.tr 1 P.freeze 1 (P.pop k).law) := by
  rw [← stepRow_congr_prefix _ _ _ (f := clipFrozen P K) (g := P.freeze)
    (fun a ha => if_pos (ha.trans_lt hk))]
  exact Programs.Measurable.measurable_stepRow (measurable_clipFrozen h) _

private lemma reduced_pos_split_law (h : Standing P K) (hk : k < K) (hp : 0 < P.pivot k) :
    let μ := (P.pop k).law
    let m := meanStar P.mat P.tr 1 P.freeze 1 μ
    let σ := Real.sqrt (P.pivot k)
    (P.reducedLaw (k+1)).map (positiveSplit P k hp) =
      (μ.prod (gaussianReal 0 1)).map (fun p => (pick (P.pos k) p.1,m p.1 + σ*p.2)) := by
  intro μ m σ
  have hS := measurable_population_stepRow h hk
  unfold Program.reducedLaw
  rw [population_successor_push h hk, Measure.map_map (measurable_pick _) hS,
    Measure.map_map (positiveSplit P k hp).measurable ((measurable_pick _).comp hS)]
  congr 1
  funext p
  rw [Function.comp_apply, Function.comp_apply, positiveSplit_pick hp]
  simp [stepRow, Program.pivot, μ, m, σ]

/-- Each positive pivot appends an affine Gaussian; zero pivots only reindex the marginal. -/
lemma reduced_law_equiv_volume (h : Standing P K) (k : ℕ) (hk : k ≤ K) :
    P.reducedLaw k ≪ volume ∧ volume ≪ P.reducedLaw k := by
  induction k with
  | zero =>
    unfold Program.reducedLaw
    rw [Program.pop, Measure.map_dirac' (measurable_pick _)]
    have hcard : Fintype.card ↑(P.pos 0) = 0 := by
      have h0 : P.pos 0 = ∅ := Finset.eq_empty_of_forall_notMem fun i _ => Fin.elim0 i
      simp [h0]
    haveI : IsEmpty (Fin (Fintype.card ↑(P.pos 0))) := by rw [hcard]; infer_instance
    rw [Measure.volume_pi_eq_dirac (pick (P.pos 0) Fin.elim0)]
    exact ⟨Measure.AbsolutelyContinuous.rfl, Measure.AbsolutelyContinuous.rfl⟩
  | succ k ih =>
    obtain ⟨h₁,h₂⟩ := ih (Nat.le_of_succ_le hk)
    rcases (integral_nonneg (fun _ => sq_nonneg _) : 0 ≤ P.pivot k).eq_or_lt with hq | hq
    · have hz := hq.symm
      have hV := volume_preserving_zeroReducedLift hz
      rw [← reducedLaw_zero_succ h hk hz, ← hV.map_eq]
      exact ⟨map_ac h₁ hV.measurable, map_ac h₂ hV.measurable⟩
    · let e := positiveSplit P k hq
      let μ := (P.pop k).law
      let m := meanStar P.mat P.tr 1 P.freeze 1 μ
      let σ := Real.sqrt (P.pivot k)
      have hS := measurable_population_stepRow h hk
      have hm : Measurable m := by
        have heq (u : Row k) : m u = stepRow P.mat P.tr 1 P.freeze 1 μ (u,0) (Fin.last k) := by
          rw [stepRow, Fin.snoc_last]
          simp only [mul_zero, add_zero, m]
        rw [show m = _ from funext heq]
        exact (measurable_pi_apply _).comp (hS.comp (measurable_id.prodMk measurable_const))
      have hV := volume_preserving_positiveSplit hq
      have he := reduced_pos_split_law h hk hq
      obtain ⟨ha,hb⟩ := gaussian_append_null_sets μ (measurable_pick (P.pos k)) hm
        (σ := σ) (Real.sqrt_pos.2 hq).ne'
      have hleft : (P.reducedLaw (k+1)).map e ≪ (volume : Measure (Row _ × ℝ)) := by
        rw [he]
        exact ha.trans (h₁.prod Measure.AbsolutelyContinuous.rfl)
      have hright : (volume : Measure (Row _ × ℝ)) ≪ (P.reducedLaw (k+1)).map e := by
        rw [he]
        exact (h₂.prod Measure.AbsolutelyContinuous.rfl).trans hb
      have heq (A : Measure (Row (Fintype.card ↑(P.pos (k+1))))) : (A.map e).map e.symm = A := by
        rw [Measure.map_map e.symm.measurable e.measurable, MeasurableEquiv.symm_comp_self, Measure.map_id]
      rw [← heq (P.reducedLaw (k+1)), ← heq (volume : Measure (Row _)), hV.map_eq]
      exact ⟨map_ac hleft e.symm.measurable, map_ac hright e.symm.measurable⟩

lemma population_reduction (h : Standing P K) (k : ℕ) (hk : k ≤ K) :
    IsProbabilityMeasure (P.reducedLaw k) ∧ PolyMoments (P.reducedLaw k) ∧
    P.reducedLaw k ≪ volume ∧ volume ≪ P.reducedLaw k ∧
    (P.reducedLaw k).map (P.frozenEmbed k) = (P.pop k).law :=
  ⟨(reduced_probability_moments h k hk).1, (reduced_probability_moments h k hk).2,
    (reduced_law_equiv_volume h k hk).1, (reduced_law_equiv_volume h k hk).2,
    reduced_frozen_pushforward h k hk⟩

end TensorEngine.BorelFeedback
