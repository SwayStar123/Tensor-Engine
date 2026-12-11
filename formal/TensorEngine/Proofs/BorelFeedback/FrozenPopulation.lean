-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.PopulationRetained
import TensorEngine.Proofs.BorelFeedback.RetainedUniqueness
import TensorEngine.Proofs.Programs.Measurable.ACZero

open Finset MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (limLaw stepRow meanStar resStar cStar PolyMoments)

variable {M L K : ℕ} {P : Program M L}

/-- The population marginal at any earlier prefix. -/
lemma population_law_restrRow (h : Standing P K) {j k : ℕ} (hjk : j ≤ k) (hk : k ≤ K) :
    ((P.pop k).law).map (GenX.restrRow hjk) = (P.pop j).law := by
  induction k with
  | zero =>
    have he : j = 0 := by omega
    subst j
    exact Measure.map_id
  | succ k ih =>
    by_cases hj : j ≤ k
    · have hm : Measurable (GenX.restrRow hj) := GenX.measurable_restrRow hj
      have hi : Measurable (Fin.init (α := fun _ : Fin (k+1) => ℝ)) :=
        measurable_pi_iff.2 fun _ => measurable_pi_apply _
      change (Measure.map (GenX.restrRow hj ∘ Fin.init) (P.pop (k+1)).law) = _
      rw [← Measure.map_map hm hi, population_law_init h hk]
      exact ih hj (Nat.le_of_succ_le hk)
    · have hEq : j = k+1 := by omega
      subst j
      exact Measure.map_id

lemma population_resStar_sq_integrable (h : Standing P K) {j : ℕ} (hj : j < K) :
    Integrable (fun u => resStar P.mat P.tr 1 P.freeze (P.pop j).law u ^ 2) (P.pop j).law := by
  have hL2 := memLp_population_inp h j hj
  have hmSum : MemLp (fun u => ∑ a ∈ P.same j,
      P.coef j a * inp 1 P.freeze j a u) 2 (P.pop j).law :=
    memLp_finsetSum _ fun a _ => (hL2 a).const_mul _
  have hm : MemLp (resStar P.mat P.tr 1 P.freeze (P.pop j).law) 2 (P.pop j).law :=
    (hL2 j).sub hmSum
  exact (memLp_two_iff_integrable_sq hm.aestronglyMeasurable).1 hm

private lemma population_succ_witness (h : Standing P K) {j : ℕ} (hj : j < K) (hz : P.pivot j = 0) :
    ∀ᵐ u ∂(P.pop (j+1)).law, eg u j = ∑ a ∈ P.same j, P.coef j a * eg u a := by
  let μ := (P.pop j).law
  let F := stepRow P.mat P.tr 1 P.freeze 1 μ
  have hM : Measurable F := by
    rw [show F = stepRow P.mat P.tr 1 (clipFrozen P K) 1 μ from
      (stepRow_congr_prefix _ _ _ (fun a ha => if_pos (ha.trans_lt hj))).symm]
    exact Programs.Measurable.measurable_stepRow (measurable_clipFrozen h) μ
  have hEq : (P.pop (j+1)).law = (μ.prod (gaussianReal 0 1)).map F := by
    unfold F μ
    rw [pop_eq_frozen h (j+1) hj, pop_eq_frozen h j hj.le]
    rfl
  let E := {u : Row (j+1) | eg u j = ∑ a ∈ P.same j, P.coef j a * eg u a}
  have hE : MeasurableSet E :=
    measurableSet_eq_fun (Programs.Measurable.measurable_eg (j+1) j)
      (Finset.measurable_sum _ fun a _ => (Programs.Measurable.measurable_eg (j+1) a).const_mul _)
  change ∀ᵐ u ∂(P.pop (j+1)).law, u ∈ E
  rw [hEq]
  apply (ae_map_iff (p := fun u => u ∈ E) hM.aemeasurable hE).2
  refine ae_of_all _ fun p => ?_
  have hInt := population_resStar_sq_integrable h hj
  have hm := Programs.Measurable.meanStar_of_qStar_eq_zero (θ := 1) hInt hz p.1
  have he (a : ℕ) (ha : a ∈ P.same j) : eg (F p) a = eg p.1 a := by
    have hl := (Programs.Measurable.mem_retained_iff.1 ha).1
    simp only [eg, dite_eq_left hl, dite_eq_left (hl.trans (Nat.lt_succ_self j)), F, stepRow]
    exact Fin.snoc_castSucc _ _ ⟨a,hl⟩
  change eg (F p) j = ∑ a ∈ P.same j, P.coef j a * eg (F p) a
  rw [Finset.sum_congr rfl (fun a ha => congrArg (fun b => P.coef j a * b) (he a ha))]
  have hq : Programs.Measurable.qStar P.mat P.tr 1 P.freeze μ = 0 := hz
  have hLast : eg (F p) j = meanStar P.mat P.tr 1 P.freeze 1 μ p.1 := by
    have hfin : (⟨j,Nat.lt_succ_self j⟩ : Fin (j+1)) = Fin.last j := rfl
    simp only [F,eg,Nat.lt_succ_self,dite_eq_left,hfin,stepRow,Fin.snoc_last,hq,Real.sqrt_zero,zero_mul,add_zero]
  exact hLast.trans hm

private lemma population_zero_coordinate (h : Standing P K) {j k : ℕ} (hjk : j < k)
    (hk : k ≤ K) (hz : P.pivot j = 0) :
    ∀ᵐ u ∂(P.pop k).law, eg u j = ∑ a ∈ P.same j, P.coef j a * eg u a := by
  have ha := Nat.succ_le_of_lt hjk
  have hs := population_succ_witness h (hjk.trans_le hk) hz
  rw [← population_law_restrRow h ha hk] at hs
  have hM : MeasurableSet {u : Row (j+1) | eg u j = ∑ a ∈ P.same j, P.coef j a * eg u a} :=
    measurableSet_eq_fun (Programs.Measurable.measurable_eg _ _)
      (Finset.measurable_sum _ fun a _ => (Programs.Measurable.measurable_eg _ _).const_mul _)
  have ht := (ae_map_iff (GenX.measurable_restrRow ha).aemeasurable hM).1 hs
  filter_upwards [ht] with u hu
  have hei (a : ℕ) (haj : a < j+1) : eg (GenX.restrRow ha u) a = eg u a := by
    simp only [eg, dite_eq_left haj, dite_eq_left (haj.trans_le ha)]
    rfl
  rw [hei j (Nat.lt_succ_self _)] at hu
  refine hu.trans (Finset.sum_congr rfl fun a ham => ?_)
  rw [hei a ((Programs.Measurable.mem_retained_iff.1 ham).1.trans (Nat.lt_succ_self j))]

private lemma picked_pick {k : ℕ} (S : Finset (Fin k)) (u : Row k) (i : Fin k) (hi : i ∈ S) :
    picked S (pick S u) i = u i := by
  simp [picked,pick,i.isLt,hi]

lemma measurable_frozenEmbed_aux (P : Program M L) (k : ℕ) :
    Measurable (P.frozenEmbed k) := by
  have hm (j : ℕ) : Measurable (fun u => picked (P.pos k) u j) := by
    unfold picked
    split_ifs
    · exact measurable_pi_apply _
    · exact measurable_const
    · exact measurable_const
  apply measurable_pi_iff.2
  intro i
  unfold Program.frozenEmbed Program.embed
  split_ifs
  · exact hm i
  · exact measurable_const
  · exact Finset.measurable_sum _ fun a _ => (hm a).const_mul _

/-- The frozen population row is recovered from its positive coordinates almost everywhere. -/
lemma population_row_frozen_ae (h : Standing P K) (k : ℕ) (hk : k ≤ K) :
    P.frozenEmbed k ∘ pick (P.pos k) =ᵐ[(P.pop k).law] id := by
  have hA : ∀ᵐ u ∂(P.pop k).law, ∀ i : Fin k, P.pivot i.val = 0 →
      eg u i.val = ∑ a ∈ P.same i.val, P.coef i.val a * eg u a := by
    apply ae_all_iff.2
    intro i
    by_cases hz : P.pivot i.val = 0
    · simpa only [hz, true_implies] using population_zero_coordinate h i.isLt hk hz
    · exact ae_of_all _ fun u hu => (hz hu).elim
  filter_upwards [hA] with u hu
  funext i
  by_cases hi : i ∈ P.pos k
  · simp only [Function.comp_apply,Program.frozenEmbed,Program.embed,hi,if_true,id_eq]
    exact picked_pick _ u i hi
  · have hzero : P.pivot i.val = 0 := le_antisymm
      (le_of_not_gt fun hp => hi (Finset.mem_filter.2 ⟨mem_univ _,hp⟩)) (integral_nonneg fun _ => sq_nonneg _)
    have hE : P.deadAt (∅ : Set ℕ) k = ∅ := by simp [Program.deadAt]
    simp only [Function.comp_apply,Program.frozenEmbed,Program.embed,hi,hE,Finset.notMem_empty,if_false,id_eq]
    rw [← show eg u i.val = u i by simp [eg,i.isLt], hu i hzero]
    apply Finset.sum_congr rfl
    intro a ha
    have ak : a < k := (Programs.Measurable.mem_retained_iff.1 ha).1.trans i.isLt
    have hpos : 0 < P.pivot a :=
      ((mem_retained_population h (i.isLt.trans_le hk)).1 ha).2.2
    have hmem : (⟨a,ak⟩ : Fin k) ∈ P.pos k := Finset.mem_filter.2 ⟨mem_univ _,hpos⟩
    rw [show picked (P.pos k) (pick (P.pos k) u) a = u ⟨a,ak⟩ from picked_pick _ u ⟨a,ak⟩ hmem,
      show eg u a = u ⟨a,ak⟩ by simp [eg,ak]]

/-- At each population zero pivot the fixed-coefficient regression reconstructs its row. -/
lemma reduced_frozen_pushforward_aux (h : Standing P K) (k : ℕ) (hk : k ≤ K) :
    (P.reducedLaw k).map (P.frozenEmbed k) = (P.pop k).law := by
  rw [Program.reducedLaw, Measure.map_map (measurable_frozenEmbed_aux P k) (measurable_pick _),
    Measure.map_congr (population_row_frozen_ae h k hk), Measure.map_id]

end TensorEngine.BorelFeedback
