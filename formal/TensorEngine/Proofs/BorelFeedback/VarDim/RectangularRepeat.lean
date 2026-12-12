import TensorEngine.Proofs.BorelFeedback.VarDim.FrozenReconstruction
import TensorEngine.Proofs.BorelFeedback.VarDim.ScalarEvaluation
import TensorEngine.Proofs.BorelFeedback.VarDim.RankRestricted
import TensorEngine.Proofs.BorelFeedback.Counterexamples

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

set_option maxHeartbeats 800000

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate

/-- Reuse C1's scalar block and first gates in a rectangular lift of the exact witness. -/
def rectWitness : Program (Fin 2) 1 1 where
  toProgram := {BorelFeedback.c1 with
    tr := fun k => decide (k = 2)
    φ := fun k x => if h : 2 ≤ k then
      (1 + x.2 ⟨0, by
        change 1 ≤ k
        omega⟩) * eg x.1 0 else BorelFeedback.c1.φ k x}
  source _ := 0
  target _ := 1
  momentClass _ := 1

/-- Repeating a unit input retains the first use and has unit regression coefficient. -/
lemma repeat_unit {C : Type} [DecidableEq C] {M L : ℕ} (P : Program C M L) (p : Scales)
    (hc : cls P.mat P.tr 0 = cls P.mat P.tr 1) (hσ0 : p.σ 0 = 1) (hσ1 : p.σ 1 = 1)
    (h0 : ∀ u, P.freeze p 0 u = 1) (h1 : ∀ u, P.freeze p 1 u = 1)
    [IsProbabilityMeasure (P.pop p 1).law] :
    0 < P.pivot p 0 ∧ P.pivot p 1 = 0 ∧ P.keep p 1 (cls P.mat P.tr 1) = {0} ∧
      P.coef p 1 0 = 1 := by
  let f := P.freeze p
  let ν := (P.pop p 1).law
  have hp0 : 0 < P.pivot p 0 := by
    change 0 < qStar P.mat P.tr p.σ (P.freeze p) (Measure.dirac Fin.elim0)
    simp only [qStar, resStar, retained, Finset.range_zero, Finset.filter_empty, Finset.sum_empty, sub_zero]
    simp [inp, hσ0, h0]
  let Γ := popGram p.σ f ν
  have hΓ₀ : Γ 0 0 = 1 := by simp [Γ, popGram, inp, f, hσ0, h0]
  have hΓ₁ : Γ 0 1 = 1 := by simp [Γ, popGram, inp, f, hσ0, hσ1, h0, h1]
  have hpiv : cholRec (cls P.mat P.tr) Γ 0 0 = 1 := by
    rw [cholRec]
    simp [hΓ₀]
  have hs : retained P.mat P.tr p.σ f ν (cls P.mat P.tr 1) = {0} := by
    ext j
    simp only [retained, Finset.mem_filter, Finset.mem_range, Finset.mem_singleton]
    constructor
    · exact fun h => by omega
    · rintro rfl
      exact ⟨by decide, hc, by
        change cholRec (cls P.mat P.tr) Γ 0 0 ≠ 0
        simp [hpiv]⟩
  have hgram : gramMat Γ {0} = 1 := by
    ext i j
    have hi := Finset.mem_singleton.1 i.2
    have hj := Finset.mem_singleton.1 j.2
    have heq : i = j := Subtype.ext (hi.trans hj.symm)
    subst j
    simp [gramMat, hi, hΓ₀]
  have hc : cStar P.mat P.tr p.σ f ν 0 = 1 := by
    rw [cStar, hs]
    change solveMat Γ {0} (fun j => Γ j 1) 0 = 1
    rw [solveMat, dite_eq_left (mem_singleton_self 0), hgram, inv_one, Matrix.one_mulVec]
    exact hΓ₁
  refine ⟨hp0, ?_, hs, hc⟩
  change qStar P.mat P.tr p.σ f ν = 0
  simp only [qStar, resStar, hs, Finset.sum_singleton, hc, one_mul]
  simp [inp, f, hσ0, hσ1, h0, h1]

private lemma rect_borel : rectWitness.jointBorel 2 := by
  refine ⟨⟨?_, ?_⟩, fun _ => trivial⟩
  · intro k hk
    interval_cases k <;> exact measurable_const
  · intro j
    change Measurable (fun x : Row 1 × Row 1 => x.1 0)
    exact (measurable_pi_apply 0).comp measurable_fst

/-- The initial column is standard normal; the cross multiplier is unused at step zero. -/
lemma first_unit_integral {M L : ℕ} (P : Program (Fin 2) M L) (p : Scales)
    (hu : ∀ u, P.freeze p 0 u = 1) (hp : p.σ 0 = 1)
    {g : Row 1 → ℝ} (hg : Measurable g) :
    (∫ u, g u ∂(P.pop p 1).law) = ∫ z, g (fun _ => z) ∂ProbabilityTheory.gaussianReal 0 1 := by
  let f := fun k (_ : Row k) => (1 : ℝ)
  have hl : (P.pop p 1).law =
      limLaw P.mat P.tr p.σ f 1 1 := by
    rw [pop_law_of_frozen P p f (fun j hj => by
      have : j = 0 := by omega
      subst j
      exact funext fun u => (hu u).symm)]
    simp only [limLaw]
    congr 1
  rw [hl]
  exact integral_limLaw_one (fun _ => measurable_const) (by simp [hp]) hg

/-- A fresh orientation reading a nonzero multiple of the first unit column has positive pivot. -/
lemma positive_third {M L K : ℕ} (P : Program (Fin 2) M L) (p : Scales)
    (hB : P.jointBorel K) (hk : 2 ≤ K) (hu : ∀ u, P.freeze p 0 u = 1)
    (h0 : p.σ 0 = 1) (h2 : 0 < p.σ 2)
    (hempty : P.keep p 2 (cls P.mat P.tr 2) = ∅)
    {c : ℝ} (hc : 0 < c) (hf : ∀ᵐ u ∂(P.pop p 2).law, P.freeze p 2 u = c * u 0) :
    0 < P.pivot p 2 := by
  have hr : ∀ᵐ u ∂(P.pop p 2).law,
      resStar P.mat P.tr p.σ (P.freeze p) (P.pop p 2).law u ^ 2 = (p.σ 2 * c)^2 * u 0 ^ 2 := by
    filter_upwards [hf] with u hu'
    change (inp p.σ (P.freeze p) 2 2 u -
      ∑ i ∈ P.keep p 2 (cls P.mat P.tr 2), P.coef p 2 i * inp p.σ (P.freeze p) 2 i u)^2 = _
    rw [hempty,Finset.sum_empty,sub_zero]
    change (p.σ 2 * P.freeze p 2 u)^2 = _
    rw [hu',← mul_assoc,mul_pow]
  have hsq : (∫ u : Row 2, u 0 ^ 2 ∂(P.pop p 2).law) = 1 := by
    let h : 1 ≤ 2 := by decide
    have hm := integral_map (μ := (P.pop p 2).law) (GenX.measurable_restrRow h).aemeasurable
      (f := fun u : Row 1 => u 0 ^ 2) ((measurable_pi_apply 0).pow_const 2).aestronglyMeasurable
    erw [population_window_restrRow hB h hk, first_unit_integral P p hu h0 ((measurable_pi_apply 0).pow_const 2)] at hm
    exact hm.symm.trans (by simpa using integral_sq_gaussianReal_zero 1)
  unfold Program.pivot qStar
  rw [integral_congr_ae hr, integral_const_mul, hsq, mul_one]
  exact sq_pos_of_pos (mul_pos h2 hc)

lemma rect_pivots (p : Scales) (h0 : p.σ 0 = 1) (h1 : p.σ 1 = 1) (h2 : 0 < p.σ 2) :
    0 < rectWitness.pivot p 0 ∧ rectWitness.pivot p 1 = 0 ∧
      0 < rectWitness.pivot p 2 ∧
      rectWitness.keep p 1 (cls rectWitness.mat rectWitness.tr 1) = {0} ∧ rectWitness.coef p 1 0 = 1 := by
  let P := rectWitness
  haveI : IsProbabilityMeasure (P.pop p 1).law := population_probability rect_borel (by decide : 1 ≤ 2)
  obtain ⟨ha,hb,hs,hc⟩ := repeat_unit P p rfl h0 h1 (fun _ => rfl) (fun _ => rfl)
  refine ⟨ha,hb,?_,hs,hc⟩
  have hθ : (P.pop p 2).θ 0 = 0 := by
    rw [windowPopulation_earlier_slot p _ (show P.time 0 ≤ 1 from le_rfl)]
    refine (windowPopulation_instruction (P := P) p 0 (k := 1) rfl).trans ?_
    change (∫ u : Row 1, u 0 ∂(rectWitness.pop p 1).law) = 0
    rw [first_unit_integral P p (fun _ => rfl) h0 (measurable_pi_apply 0)]
    exact ProbabilityTheory.integral_id_gaussianReal
  have hf (u : Row 2) : P.freeze p 2 u = u 0 := by
    change (1 + (P.pop p 2).θ 0) * u 0 = _
    rw [hθ, add_zero, one_mul]
  have hempty : P.keep p 2 (cls P.mat P.tr 2) = ∅ := by
    apply Finset.eq_empty_of_forall_notMem
    intro j hj
    obtain ⟨hlt,hcls,_⟩ := mem_retained_iff.1 hj
    have ht := ((cls_eq_iff P.mat P.tr).1 hcls).2
    interval_cases j <;> exact Bool.false_ne_true ht
  apply positive_third P p rect_borel le_rfl (fun _ => rfl) h0 h2 hempty one_pos
  exact ae_of_all _ fun u => (hf u).trans (one_mul _).symm

private lemma balanced_rect_pivots {r : Fin 2 → ℝ} (hr : r ∈ ratioBox 2) :
    let p := rectWitness.balanced r
    (∀ j < 3, rectWitness.pivot p j = 0 ↔ j = 1) ∧
      rectWitness.keep p 1 (cls rectWitness.mat rectWitness.tr 1) = {0} := by
  have hpos (i : Fin 2) : 0 < r i := zero_lt_one.trans_le (hr.1 i).1
  have hs : √(r 0 / r 0) = 1 := by rw [div_self (hpos _).ne', Real.sqrt_one]
  obtain ⟨h0,h1,h2,hs,_⟩ := rect_pivots (rectWitness.balanced r) hs hs
    (Real.sqrt_pos.2 (div_pos (hpos 1) (hpos 0)))
  refine ⟨?_, hs⟩
  intro j hj
  interval_cases j
  · exact iff_of_false h0.ne' (by decide)
  · exact iff_of_true h1 rfl
  · exact iff_of_false h2.ne' (by decide)

private lemma rect_rank {r : Fin 2 → ℝ} (hr : r ∈ ratioBox 2) (n : PosProfile (Fin 2)) :
    rectWitness.rankEvent (rectWitness.balanced r) .source n 3 = Set.univ := by
  obtain ⟨hz, hs⟩ := balanced_rect_pivots hr
  apply Set.eq_univ_of_forall
  intro W j hj he
  obtain rfl := (hz j hj).1 he
  refine ⟨fun _ => 1, ?_⟩
  rw [hs, Finset.sum_singleton, one_smul]
  unfold GenX.xin
  rw [dite_eq_left (by decide : 1 ≤ 3), dite_eq_left (by decide : 0 ≤ 3)]
  rfl

/-- The duplicate first input persists exactly, so the rank events have full mass on a genuine box. -/
lemma instance_box_rank :
    ConstantZeros rectWitness 3 2 ∧
    (∀ n, rectWitness.rankEvent (rectWitness.balanced 1) .source n 3 = Set.univ) ∧
    DominatesLocally rectWitness (allDraws 1) 3 2 ∧ FloorNonvanishing (C := Fin 2) (allDraws 1) 2 := by
  have hone : (1 : Fin 2 → ℝ) ∈ ratioBox 2 :=
    ⟨fun _ => ⟨le_rfl, by norm_num⟩, 0, rfl⟩
  refine ⟨?_, rect_rank hone, ?_, ?_⟩
  · intro a ha b hb j hj
    exact ((balanced_rect_pivots ha).1 j hj).trans ((balanced_rect_pivots hb).1 j hj).symm
  · intro a ha
    refine ⟨Set.univ, Filter.univ_mem, ?_⟩
    have he (n : PosProfile (Fin 2)) : matsLaw 1 (Width n)
        (allDraws 1 n \ rectWitness.rankEvent (rectWitness.balanced a) .source n 3) = 0 := by
      simp [rect_rank ha, allDraws]
    simp only [he]
    exact tendsto_const_nhds
  · intro a ha
    exact ⟨1, one_pos, Filter.Eventually.of_forall fun j => by simp [allDraws]⟩

#print axioms instance_box_rank

end TensorEngine.BorelFeedback.VarDim
