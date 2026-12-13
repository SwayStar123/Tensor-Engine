import TensorEngine.Proofs.BorelFeedback.VarDim.RankKernel
import TensorEngine.Proofs.BorelFeedback.VarDim.RankSeeds

open Filter MeasureTheory ProbabilityTheory Finset
open scoped Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.RankPath

open Programs Programs.Measurable

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
    {P : Program C M L} {I : Type} [TopologicalSpace I] {T : RankPath P K I} {a : I}

/-- Read the successor projection from the old projection and one candidate coordinate. -/
private lemma append_index (P : Program C M L) (p : Scales) (k : ℕ) :
    ∃ e : Fin (Fintype.card ↑(P.pos p (k+1))) → Fin (Fintype.card ↑(P.pos p k)+1),
      (∀ (u : Row k) (y : ℝ), pick (P.pos p (k+1)) (Fin.snoc u y) =
        fun i => Fin.snoc (α := fun _ => ℝ) (pick (P.pos p k) u) y (e i)) ∧
      (¬ 0 < P.pivot p k → ∀ i, e i ≠ Fin.last _) := by
  let J := P.pos p k
  let S := P.pos p (k+1)
  let m (i : Fin (Fintype.card ↑S)) := (Fintype.equivFin ↑S).symm i
  have hm (i) : 0 < P.pivot p (m i).val := (mem_filter.1 (m i).property).2
  have hj (i) (hi : (m i).val.val < k) : (⟨(m i).val.val,hi⟩ : Fin k) ∈ J :=
    mem_filter.2 ⟨mem_univ _,hm i⟩
  let e (i : Fin (Fintype.card ↑S)) := if hi : (m i).val.val < k then
    (Fintype.equivFin ↑J ⟨⟨_,hi⟩,hj i hi⟩).castSucc else Fin.last _
  have last (i) (hi : ¬ (m i).val.val < k) : (m i).val = Fin.last k :=
    Fin.ext (le_antisymm (Nat.le_of_lt_succ (m i).val.isLt) (Nat.le_of_not_gt hi))
  refine ⟨e,?_,?_⟩
  · intro u y
    funext i
    change Fin.snoc (α := fun _ => ℝ) u y (m i).val = _
    unfold e
    split_ifs with hi
    · have he : (m i).val = (⟨_,hi⟩ : Fin k).castSucc := rfl
      conv_lhs => rw [he,Fin.snoc_castSucc]
      rw [Fin.snoc_castSucc]
      simp only [pick,J,Equiv.symm_apply_apply]
    · rw [last i hi,Fin.snoc_last,Fin.snoc_last]
  · intro hz i
    have hi : (m i).val.val < k := by
      by_contra hn
      have hh := hm i
      rw [last i hn] at hh
      exact hz hh
    rw [show e i = _ from dif_pos hi]
    exact Fin.castSucc_ne_last _

/-- At a zero pivot the selected test ignores the last coordinate. At a positive
    pivot use the density path on that one coordinate, not a continuity assumption on g. -/
lemma Ready.next_law (h : T.Ready a k) (hk : k < K) : LawSweep (T.law a (k+1)) a := by
  refine ⟨T.moments a hk,?_⟩
  intro g hg hG
  let d := Fintype.card ↑(P.pos (T.scale a) k)
  obtain ⟨e,he,hz⟩ := append_index P (T.scale a) k
  let G (x : Row (d+1)) := g (fun i => x (e i))
  have hm : Measurable G := hg.comp (measurable_pi_iff.2 fun i => measurable_pi_apply _)
  have hpoly : PolyBounded G := hG.comp _ fun x =>
    (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 fun i => norm_le_pi_norm x _
  let Y (b : I) (u : T.Reduced a k) := smooth (fun z => G (Fin.snoc z.1 z.2)) u
    (T.mean k b (T.recover a k b u)) √(P.pivot (T.scale b) k)
  have hY : Sweep (T.law a k a) a Y := by
    by_cases hp : 0 < P.pivot (T.scale a) k
    · exact Sweep.gaussian (h.rows.moments a) (h.mean hk) (h.pivot hk).sqrt (Real.sqrt_pos.2 hp) hm hpoly
    have hignore (u : Row d) (y : ℝ) :
        G (Fin.snoc u y) = G (Fin.snoc u 0) := by
      apply congrArg g
      funext i
      obtain ⟨j,hj⟩ := Fin.eq_castSucc_of_ne_last (hz hp i)
      rw [← hj,Fin.snoc_castSucc,Fin.snoc_castSucc]
    have hy : Y = fun _ u => G (Fin.snoc u 0) := by
      funext b u
      unfold Y smooth
      simp only [hignore,integral_const,probReal_univ,one_smul]
    rw [hy]
    refine Sweep.fixed (hm.comp ((measurable_snoc _).comp (measurable_id.prodMk measurable_const)))
      (hpoly.comp _ fun u => ?_)
    simpa using Limits.norm_snoc_le u 0
  have eq (b : I) : (∫ u, g u ∂T.law a (k+1) b) = ∫ u, Y b u ∂T.law a k b := by
    let p := T.scale b
    let μ := (P.pop p k).law
    let Z := stepRow P.mat P.tr p.σ (P.freeze p) p.γ μ
    let F := g ∘ pick (P.pos (T.scale a) (k+1))
    have hF := hg.comp (measurable_pick (P.pos (T.scale a) (k+1)))
    have hZ : Measurable Z := measurable_population_step (valid_jointBorel (T.valid b)) hk
    have hI : Integrable (F ∘ Z) (μ.prod (gaussianReal 0 1)) := by
      apply (integrable_map_measure hF.aestronglyMeasurable hZ.aemeasurable).1
      unfold Z μ
      rw [← population_step_law]
      exact (valid_polynomial_population (T.valid b) hk).integrable hF.aestronglyMeasurable
        (hG.comp _ (norm_pick_le_reduced _))
    letI : IsProbabilityMeasure μ := population_probability (valid_jointBorel (T.valid b)) hk.le
    unfold law
    rw [integral_map (measurable_pick _).aemeasurable hg.aestronglyMeasurable,
      integral_map (measurable_pick _).aemeasurable (hY.meas b).aestronglyMeasurable,
      population_step_law]
    change (∫ u, F u ∂(μ.prod (gaussianReal 0 1)).map Z) = _
    rw [integral_map hZ.aemeasurable hF.aestronglyMeasurable]
    change (∫ u, (F ∘ Z) u ∂μ.prod (gaussianReal 0 1)) = _
    rw [integral_prod _ hI]
    apply integral_congr_ae
    filter_upwards [T.recover_ae a hk.le b] with u hu
    change T.recover a k b (pick _ u) = u at hu
    unfold Y smooth
    rw [hu]
    apply integral_congr_ae
    refine ae_of_all _ fun z => ?_
    change g (pick _ (Fin.snoc u (T.mean k b u + √(P.pivot p k)*z))) = _
    rw [he]
  simp_rw [eq]
  exact h.rows.moving hY

end TensorEngine.BorelFeedback.VarDim.RankPath
