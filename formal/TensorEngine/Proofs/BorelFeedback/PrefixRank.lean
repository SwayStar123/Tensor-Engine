-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.RankModel
import TensorEngine.Proofs.BorelFeedback.PopulationRank
import TensorEngine.Proofs.BorelFeedback.RetainedSpans
import TensorEngine.Proofs.BorelFeedback.RankSeedProjection
import TensorEngine.Proofs.BorelFeedback.Terminal
import Mathlib.Analysis.Matrix.Normed
import Mathlib.Topology.Algebra.Group.Matrix

open Finset Filter MeasureTheory
open scoped Topology ENNReal Matrix Matrix.Norms.Elementwise

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (popGram)

variable {M L K d : ℕ} {P : Program M L} {c : Coefficients L}

/-- A common exact support at each prefix controls the rank-event complement. -/
lemma rank_event_rates (h : HybridHyp P K ∅ c) (hs : ∀ k ≤ K, (StagePolicy.hybrid ∅ c).Invariant P k) :
    ∀ k ≤ K, P.badRate k (fun _ => P.rankEventᶜ) := by
  intro k hk
  apply resampled_event_rate_before h.standing hk
  · intro n
    exact (measurableSet_rankEvent_before h.standing n k hk).compl
  · obtain ⟨S, hS⟩ := (hs k hk).1
    have hhigh : resRate (k := k) fun n => (S.good n)ᶜ := by
      simpa [StagePolicy.event, Set.diff_eq] using S.high
    apply Rate.FastRate.mono _ hhigh
    intro n _
    apply measure_mono
    intro E hE hgood
    have hrel := (hS.1 n E hgood).2
    exact hE (fun j hj hz => ⟨c j (P.evalScalars (P.resampled E)), hrel j hj hz (by simp)⟩)

/-- The retained Gram controls the lower rank bound; exact zero inputs control the upper rank bound. -/
lemma rank_class_rates (h : HybridHyp P K ∅ c) (hs : ∀ k ≤ K, (StagePolicy.hybrid ∅ c).Invariant P k)
    (hSeeds : ∀ j < K, SeedRates P (.hybrid ∅ c) j) :
    ∀ k ≤ K, ∀ w, P.badRate k fun _ =>
      {G | Module.finrank ℝ (finiteInputSpan P w G) ≠ popInputRank P k w} := by
  classical
  intro k hk w
  let S := P.retainedClass k w
  let ι := P.retainedClassIndex k w
  let F : Row k × Row L → Row k := P.classInputFeatures w
  let A := (populationGram P F).submatrix ι ι
  have hDet : IsUnit A.det := population_retained_minor_unit h.standing hk w
  have hDc : Continuous (fun A : Matrix S S ℝ => A.det) := continuous_id.matrix_det
  obtain ⟨δ,hδ,hClose⟩ := Metric.continuousAt_iff.1
    (hDc.continuousAt (x := A)) |A.det| (abs_pos.2 hDet.ne_zero)
  let B (ij : S × S) (n : ℕ) : Set (Fin n → Row k) := P.rankEvent ∩ {G |
    δ ≤ |empiricalGram P F G (ι ij.1) (ι ij.2)-A ij.1 ij.2|}
  have hm (ij : S × S) (n : ℕ) : MeasurableSet (B ij n) := by
    have hInput (a : S) : Measurable (fun p : Row k × Row L => P.inputAt a.val p.1 p.2) := by
      have ha := ((mem_retainedClass w a.val).1 a.property).1
      unfold Program.inputAt Program.input
      simp only [dite_eq_left ha.le]
      exact (h.standing.input a.val (ha.trans_le hk)).comp
        (((GenX.measurable_restrRow ha.le).comp measurable_fst).prodMk
          (measurable_pi_iff.2 fun i => (measurable_pi_apply i.val).comp measurable_snd))
    have hg (a : S) : Measurable (fun x => F x (ι a)) := by
      have ha := ((mem_retainedClass w a.val).1 a.property).2.1
      simpa only [F,ι,Program.retainedClassIndex,Program.classInputFeatures,ha,if_true] using hInput a
    have hM : Measurable (fun G : Fin n → Row k => empiricalGram P F G (ι ij.1) (ι ij.2)) :=
      Programs.Measurable.measurable_winAvg n fun i =>
        ((hg ij.1).mul (hg ij.2)).comp ((measurable_pi_apply i).prodMk (measurable_evalScalars h.standing n k))
    exact (measurableSet_rankEvent_before h.standing n k hk).inter
      (measurableSet_le measurable_const (hM.sub_const _).abs)
  have hr (ij : S × S) : P.badRate k (B ij) := by
    apply resampled_event_rate_before h.standing hk (hm ij)
    obtain ⟨ha,hca,hpa⟩ := (mem_retainedClass w ij.1.val).1 ij.1.property
    obtain ⟨hb,hcb,hpb⟩ := (mem_retainedClass w ij.2.val).1 ij.2.property
    have hRate := retained_seed_projection_rate (q := .hybrid ∅ c) h hSeeds hk ha hb hpa hpb (hca.trans hcb.symm) δ hδ
    have he {n : ℕ} (E : Fin n → Row k) :
        empiricalGram P F (P.resampled E) (ι ij.1) (ι ij.2) =
          ip (GenX.xin P.X (P.resampled E) ij.1.val) (GenX.xin P.X (P.resampled E) ij.2.val) := by
      simp only [empiricalGram,Matrix.of_apply,avg,Programs.Measurable.winAvg_self,F,ι,Program.retainedClassIndex,
        Program.classInputFeatures,hca,hcb,if_true,xin_eq_inputAt,ip]
      ring
    have he₀ : A ij.1 ij.2 = popGram 1 P.freeze (P.pop k).law ij.1.val ij.2.val := by
      simp only [A,populationGram,Matrix.submatrix_apply,Matrix.of_apply,F,ι,Program.retainedClassIndex,
        Program.classInputFeatures,hca,hcb,if_true,Program.center,popGram,
        inputAt_population P ha.le,inputAt_population P hb.le]
    apply Rate.FastRate.mono _ hRate
    intro n _
    apply measure_mono
    intro E hE
    have hd : δ ≤ |empiricalGram P F (P.resampled E) (ι ij.1) (ι ij.2)-A ij.1 ij.2| := hE.2
    rw [he, he₀] at hd
    exact ⟨Set.mem_univ _, hd⟩
  have hBad := rank_event_rates h hs k hk
  refine Rate.FastRate.mono ?_ (hBad.add (Rate.FastRate.finset_sum Finset.univ fun a _ => hr a))
  intro n hn
  refine (measure_mono (t := (P.run n k ⁻¹' P.rankEventᶜ) ∪ (⋃ p : S × S, P.run n k ⁻¹' B p n)) ?_).trans
    ((measure_union_le _ _).trans (add_le_add le_rfl (measure_iUnion_fintype_le _ _)))
  intro W hW
  by_contra H
  let G := P.run n k W
  have hRank : G ∈ P.rankEvent := not_not.1 fun he => H (Or.inl he)
  have hT : ‖(empiricalGram P F G).submatrix ι ι - A‖ < δ := by
    apply (Matrix.norm_lt_iff hδ).2
    intro i j
    rw [Matrix.sub_apply,Matrix.submatrix_apply,Real.norm_eq_abs]
    exact lt_of_not_ge fun h => H (Or.inr (Set.mem_iUnion.2 ⟨(i,j),hRank,h⟩))
  have hT' := hClose (show dist ((empiricalGram P F G).submatrix ι ι) A < δ from
    by simpa only [dist_eq_norm] using hT)
  have hDetE : IsUnit ((empiricalGram P F G).submatrix ι ι).det := isUnit_iff_ne_zero.2 (fun hzero => by
    rw [Real.dist_eq,hzero,zero_sub,abs_neg] at hT'
    exact (lt_irrefl _) hT')
  have hLo := retained_minor_le_class_rank (P := P) (by omega : 0 < n) w G ι hDetE
  have hU : Module.finrank ℝ (finiteInputSpan P w G) ≤ Fintype.card S := by
    rw [finiteInputSpan_eq_span_positive h.standing hk w hRank]
    have hSet : {x | ∃ a < k, cls P.mat P.tr a = w ∧ 0 < P.pivot a ∧ x = GenX.xin P.X G a} =
       Set.range (fun a : S => GenX.xin P.X G a.val) := by
      ext x
      constructor
      · rintro ⟨a,ha,hc,hp,rfl⟩
        exact ⟨⟨a,(mem_retainedClass w a).2 ⟨ha,hc,hp⟩⟩,rfl⟩
      · rintro ⟨a,rfl⟩
        obtain ⟨ha,hc,hp⟩ := (mem_retainedClass w a.val).1 a.property
        exact ⟨a.val,ha,hc,hp,rfl⟩
    rw [hSet]
    exact finrank_range_le_card (R := ℝ) _
  exact hW ((le_antisymm hU hLo).trans (by rw [popInputRank_eq_retained_card h.standing hk w]; exact Fintype.card_coe S))

/-- Transfer finitely many summable rank events under an arbitrary coupling. -/
lemma rank_events_eventually {Ω : Type*} [MeasurableSpace Ω]
    (hr : ∀ k ≤ K, ∀ w, P.badRate k fun _ =>
      {G | Module.finrank ℝ (finiteInputSpan P w G) ≠ popInputRank P k w})
    (he : ∀ k ≤ K, P.badRate k (fun _ => P.rankEventᶜ))
    (μ : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ) (hc : Coupled μ W) :
    ∀ᵐ x ∂μ, ∀ᶠ n in atTop, ∀ k ≤ K, (P.run n k (W n x) ∈ P.rankEvent) ∧
      ∀ w, Module.finrank ℝ (finiteInputSpan P w (P.run n k (W n x))) = popInputRank P k w := by
  have hM {B : ∀ n, Set (Idx M n → ℝ)} (hB : Rate.FastRate fun n => matsLaw M n (B n)) :
      ∀ᵐ x ∂μ, ∀ᶠ n in atTop, W n x ∉ B n :=
    ProgramsAS.ae_eventually_of_summable (Rate.invSq_summable (fun _ => prob_le_one) hB.invSqRate)
      μ W hc.1 hc.2
  have hs : ∀ᵐ x ∂μ, ∀ k : Fin (K+1), ∀ᶠ n in atTop, P.run n k (W n x) ∈ P.rankEvent := by
    refine ae_all_iff.2 fun k => ?_
    exact (hM (he k (Nat.le_of_lt_succ k.isLt))).mono fun x hx =>
      hx.mono fun _ h => by simpa using h
  have ht : ∀ᵐ x ∂μ, ∀ k : Fin (K+1), ∀ w : Fin (2*M), ∀ᶠ n in atTop,
      Module.finrank ℝ (finiteInputSpan P w (P.run n k (W n x))) = popInputRank P k w := by
    refine ae_all_iff.2 fun k => ae_all_iff.2 fun w => ?_
    exact (hM (hr k (Nat.le_of_lt_succ k.isLt) w)).mono fun x hx =>
      hx.mono fun _ h => by simpa using h
  filter_upwards [hs, ht] with x hxs hxt
  have hxs' := Filter.eventually_all.2 hxs
  have hxt' := Filter.eventually_all.2 (fun k => Filter.eventually_all.2 (hxt k))
  filter_upwards [hxs', hxt'] with n h1 h2 k hk
  exact ⟨h1 ⟨k, Nat.lt_succ_of_le hk⟩, h2 ⟨k, Nat.lt_succ_of_le hk⟩⟩

lemma rank_from_feedback (h : HybridHyp P K ∅ c) (hs : ∀ k ≤ K, (StagePolicy.hybrid ∅ c).Invariant P k)
    (hSeeds : ∀ j < K, SeedRates P (.hybrid ∅ c) j) :
    PrefixRankStable P K :=
  ⟨rank_class_rates h hs hSeeds, rank_event_rates h hs,
    rank_events_eventually (rank_class_rates h hs hSeeds) (rank_event_rates h hs)⟩

lemma relation_from_feedback (h : HybridHyp P K ∅ c) (hs : (StagePolicy.hybrid ∅ c).Invariant P K)
    {y : Row K × Row L → ℝ} {Y : Row K × Row L → Row d} {b : Row L → Row d}
    (hr : UniformRelation P c y Y b) : RelationRate P y Y b := by
  rcases hr with ⟨hym, hYm, hbm, r, hr, N, hmN, hN, hex⟩
  obtain ⟨S, hS⟩ := hs.1
  apply resampled_event_rate h.standing
  · intro n
    have hU : {G : Fin n → Row K | ∃ i : Fin n, y (G i,P.evalScalars G) ≠
        ∑ j, b (P.evalScalars G) j * Y (G i,P.evalScalars G) j} =
        ⋃ i : Fin n, {G | y (G i,P.evalScalars G) ≠
        ∑ j, b (P.evalScalars G) j * Y (G i,P.evalScalars G) j} := by ext G; simp
    change MeasurableSet {G : Fin n → Row K | ∃ i : Fin n, y (G i,P.evalScalars G) ≠
      ∑ j, b (P.evalScalars G) j * Y (G i,P.evalScalars G) j}
    rw [hU]
    apply MeasurableSet.iUnion
    intro i
    have hSc := measurable_evalScalars h.standing n K
    have hx := (measurable_pi_apply i).prodMk hSc
    exact (measurableSet_eq_fun (hym.comp hx) (Finset.measurable_sum _ fun j _ =>
      ((measurable_pi_apply j).comp (hbm.comp hSc)).mul
        ((measurable_pi_apply j).comp (hYm.comp hx)))).compl
  · have hhigh : resRate (k := K) fun n => (S.good n)ᶜ := by
      simpa [StagePolicy.event, Set.diff_eq] using S.high
    have hsc : resRate (k := K) fun n => {E : Fin n → Row K |
        r ≤ ‖P.evalScalars (P.resampled E) - (P.pop K).θ‖} := by
      simpa [StagePolicy.event] using hs.2.2 r hr
    apply Rate.FastRate.mono _ (hhigh.add hsc)
    intro n _
    let U : Set (Fin n → Row K) := ⋃ i : Fin n,
      S.good n ∩ {E | pick (P.pos K) (P.resampled E i) ∈ N}
    have hU : Limits.weightLaw n K U = 0 :=
      measure_iUnion_null_iff.2 fun i => S.ac n N hmN hN i
    refine (measure_mono (t := (S.good n)ᶜ ∪
        {E | r ≤ ‖P.evalScalars (P.resampled E) - (P.pop K).θ‖} ∪ U) ?_).trans
      ((measure_union_le _ _).trans ?_)
    · intro E hE
      by_cases hgood : E ∈ S.good n
      · by_cases hcut : r ≤ ‖P.evalScalars (P.resampled E) - (P.pop K).θ‖
        · exact Or.inl (Or.inr hcut)
        · rcases hE with ⟨i, hi⟩
          apply Or.inr
          apply Set.mem_iUnion.2
          refine ⟨i, hgood, ?_⟩
          by_contra hu
          apply hi
          have hrec := (hS.1 n E hgood).1 i
          have hv (x : Row (Fintype.card ↑(P.deadAt (∅ : Set ℕ) K))) : x = 0 := by
            have hcard : Fintype.card ↑(P.deadAt (∅ : Set ℕ) K) = 0 := by simp [Program.deadAt]
            haveI : Subsingleton (Row (Fintype.card ↑(P.deadAt (∅ : Set ℕ) K))) := by
              rw [hcard]
              infer_instance
            exact Subsingleton.elim _ _
          rw [hv (pick (P.deadAt (∅ : Set ℕ) K) (P.resampled E i))] at hrec
          exact (congrArg (fun G => y (G, P.evalScalars (P.resampled E))) hrec).trans
            ((hex _ hu _ (le_of_lt (not_le.1 hcut))).trans (by rw [← hrec]))
      · exact Or.inl (Or.inl hgood)
    · have hUnion := measure_union_le (μ := Limits.weightLaw n K) (S.good n)ᶜ
        {E | r ≤ ‖P.evalScalars (P.resampled E) - (P.pop K).θ‖}
      rw [hU, add_zero]
      exact hUnion

end TensorEngine.BorelFeedback
