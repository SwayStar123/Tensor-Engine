import TensorEngine.Proofs.BorelFeedback.VarDim.RankZeroLocal
import TensorEngine.Proofs.Programs.Measurable.GSRegress

open MeasureTheory Filter Finset
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
    {P : Program C M L} {b : Coefficients L} {p : Scales} {v : Convention}
    {F : Filter (PosProfile C)}

/-- Read a vanishing combination against its last nonzero innovation direction. -/
private lemma independent_of_nonzero_pivots {N n : ℕ} (c : ℕ → Fin N) (x : ℕ → Row n)
    (J : Finset ℕ) (w : Fin N) (hc : ∀ i ∈ J, c i = w)
    (hp : ∀ i ∈ J, gsNrm c x i ≠ 0) : LinearIndependent ℝ (fun i : J => x i) := by
  refine Fintype.linearIndependent_iff.2 fun f hf j => ?_
  by_contra hj
  obtain ⟨m,hm,hmax⟩ := exists_max_image (univ.filter fun i : J => f i ≠ 0) Subtype.val
    ⟨j,mem_filter.2 ⟨mem_univ _,hj⟩⟩
  have hn := hp m m.property
  have he := congrArg (fun y => ip y (gsDir c x m)) hf
  rw [ip_sum_left,ip_zero_left,sum_eq_single m] at he
  · rw [ip_smul_left,ip_eq_gsL c x rfl hn,gsL_diag] at he
    exact (mul_ne_zero (mem_filter.1 hm).2 hn) he
  · intro i _ hi
    rw [ip_smul_left]
    by_cases hz : f i = 0
    · rw [hz,zero_mul]
    have hlt : i.val < m.val := (hmax i (mem_filter.2 ⟨mem_univ _,hz⟩)).lt_of_ne
      (fun he => hi (Subtype.ext he))
    rw [ip_eq_gsL c x ((hc _ m.property).trans (hc _ i.property).symm) hn,
      gsL_gt c x hlt,mul_zero]
  · exact fun h => (h (mem_univ _)).elim

/-- Population pivots defining the retained rank, including at the terminal prefix. -/
def liveInputs (P : Program C M L) (p : Scales) (k : ℕ) (w : Fin (2*M)) :=
  (range k).filter fun j => cls P.mat P.tr j = w ∧ 0 < P.pivot p j

def windowSpan (P : Program C M L) (v : Convention) (k : ℕ) (w : Fin (2*M))
    (n : PosProfile C) (W : Draw M n) : Submodule ℝ (Row (Width n)) :=
  Submodule.span ℝ {y | ∃ j < k, cls P.mat P.tr j = w ∧
    y = GenX.xin (P.paddedWith v n (fun _ => none)) (P.run v n k W) j}

lemma exact_rank_event_rate (h : Valid P p (.hybrid ∅ b) K) (hl : ActiveLimits P v p F K)
    (hk : k ≤ K) :
    Rate F fun n => matsLaw M (Width n) (P.rankEvent p v n k)ᶜ := by
  obtain ⟨S,hS⟩ := (active_prefix_induction h hl k hk).1
  apply matrix_rate_of_resampled h hk (fun n => {G | rankRows P v p n G}ᶜ)
    (fun n => (measurableSet_window_rankRows (valid_jointBorel h) hk n).compl)
  refine resRate_mono ?_ S.rare
  intro n E hE
  refine ⟨Set.mem_univ _,fun he => hE ?_⟩
  intro j hj hz
  exact ⟨_,(hS.1 n E he).2 j hj hz (Set.notMem_empty _)⟩

private lemma window_span_rank (h : Valid P p (.hybrid ∅ b) K) (hk : k ≤ K)
    (w : Fin (2*M)) (n : PosProfile C) (W : Draw M n) (hW : W ∈ P.rankEvent p v n k)
    (hp : ∀ j ∈ liveInputs P p k w, gsNrm (cls P.mat P.tr)
      (GenX.xin (P.paddedWith v n (fun _ => none)) (P.run v n j W)) j ≠ 0) :
    Module.finrank ℝ (windowSpan P v k w n W) = (liveInputs P p k w).card := by
  let J := liveInputs P p k w
  let x := GenX.xin (P.paddedWith v n (fun _ => none)) (P.run v n k W)
  have hj (i : ℕ) (hi : i ∈ J) : i < k ∧ cls P.mat P.tr i = w ∧ 0 < P.pivot p i :=
    ⟨mem_range.1 (mem_filter.1 hi).1,(mem_filter.1 hi).2⟩
  have hspan : windowSpan P v k w n W = Submodule.span ℝ (Set.range fun i : J => x i) := by
    refine le_antisymm (Submodule.span_le.2 ?_) (Submodule.span_mono ?_)
    · rintro _ ⟨j,hj,hc,rfl⟩
      rcases (integral_nonneg fun _ => sq_nonneg _ : 0 ≤ P.pivot p j).eq_or_lt with hz | hp
      · obtain ⟨a,ha⟩ := hW j hj hz.symm
        rw [ha]
        refine Submodule.sum_mem _ fun i hi => Submodule.smul_mem _ _ (Submodule.subset_span ?_)
        have hi' := (mem_keep_iff_positive_of_memLp (valid_jointBorel h)
          (fun _ hl => valid_population_inp_memLp h hl) (hj.trans_le hk)).1 hi
        exact ⟨⟨i,mem_filter.2 ⟨mem_range.2 (hi'.1.trans hj),hi'.2.1.trans hc,hi'.2.2⟩⟩,rfl⟩
      · exact Submodule.subset_span ⟨⟨j,mem_filter.2 ⟨mem_range.2 hj,hc,hp⟩⟩,rfl⟩
    · rintro _ ⟨i,rfl⟩
      exact ⟨i,(hj i i.property).1,(hj i i.property).2.1,rfl⟩
  have hi := independent_of_nonzero_pivots (cls P.mat P.tr) x J w (fun i h => (hj i h).2.1)
    (fun i hi => by
      have he := gs_congr (cls P.mat P.tr) (x' := x) _ i (fun j hj' =>
        window_run_inputs_prefix (P := P) (v := v) n W (hj i hi).1.le j hj')
      rw [← he.2.2.1]
      exact hp i hi)
  rw [hspan,finrank_span_eq_card hi,Fintype.card_coe]

/-- Every input-class span has the retained population dimension at every prefix. -/
lemma exact_prefix_rank_rate (h : Valid P p (.hybrid ∅ b) K) (hl : ActiveLimits P v p F K)
    (hk : k ≤ K) (w : Fin (2*M)) :
    Rate F fun n => matsLaw M (Width n) {W |
      Module.finrank ℝ (windowSpan P v k w n W) ≠ (liveInputs P p k w).card} := by
  let B (j : ℕ) (n : PosProfile C) := {W : Draw M n | gsNrm (cls P.mat P.tr)
    (GenX.xin (P.paddedWith v n (fun _ => none)) (P.run v n j W)) j = 0}
  have hd := fixed_window_rate_algebra (F := F) (L := L)
  have hB (j : ℕ) (hj : j ∈ liveInputs P p k w) :
      Rate F fun n => matsLaw M (Width n) (B j n) := by
    obtain ⟨hj,_,hp⟩ := mem_filter.1 hj
    simpa only [restrictDraw,Set.univ_inter] using
      active_positive_zero_tail h hl ((mem_range.1 hj).trans_le hk) hp
  have hu := family_rate_biUnion hd (fun n => matsLaw M (Width n)) (liveInputs P p k w) B hB
  refine hd.mono ?_ (hd.add (exact_rank_event_rate h hl hk) hu)
  intro n
  refine (measure_mono ?_).trans (measure_union_le _ _)
  intro W hW
  by_contra hn
  exact hW (window_span_rank h hk w n W (not_not.1 (fun hw => hn (Or.inl hw)))
    (fun j hj he => hn (Or.inr (Set.mem_iUnion₂.2 ⟨j,hj,he⟩))))

end TensorEngine.BorelFeedback.VarDim
