import TensorEngine.Proofs.BorelFeedback.VarDim.PositiveEventGeometry
import TensorEngine.Proofs.BorelFeedback.VarDim.BalancedLocal
import TensorEngine.Proofs.Programs.Degenerate.Exact

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimRate VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
  {P : Program C M L} {p : Scales} {v : Convention} {F : Filter (PosProfile C)}

lemma window_run_inputs_prefix (n : PosProfile C) (W : Draw M n) {j : ℕ} (hk : k ≤ j) (a : ℕ) (ha : a ≤ k) :
    GenX.xin (P.paddedWith v n (fun _ => none)) (P.run v n k W) a =
      GenX.xin (P.paddedWith v n (fun _ => none)) (P.run v n j W) a := by
  exact (GenX.xin_gvarsT_stage P.mat P.tr (P.paddedWith v n (fun _ => none)) ha hk W).symm

/-- Transfer a Borel failure event from the innovation array to the execution. -/
lemma matrix_rate_of_resampled {q : StagePolicy L} (h : Valid P p q K) (hk : k ≤ K)
    (Evt : ∀ n : PosProfile C, Set (Fin (Width n) → Row k))
    (hEm : ∀ n, MeasurableSet (Evt n))
    (hRare : resRate F (fun n => (P.resampled v n) ⁻¹' Evt n)) :
    Rate F fun n => matsLaw M (Width n) ((P.run v n k) ⁻¹' Evt n) := by
  have hB := valid_jointBorel h
  intro s
  obtain ⟨A,hA,ht⟩ := hRare s
  refine ⟨A,hA,ht.mono fun n hn => ?_⟩
  change matsLaw M (Width n) ((P.run v n k) ⁻¹' Evt n) ≤ _
  rw [← Measure.map_apply (measurable_window_run (v := v) hB hk n) (hEm n),padded_resampled_law (v := v) h hk n,
    Measure.map_apply (measurable_window_resampled (v := v) hB hk n) (hEm n)]
  exact hn

/-- A reference positive pivot makes the corresponding finite-width zero
    regression unlikely on the reference restricted event. -/
lemma active_positive_zero_tail {q : StagePolicy L} (h : Valid P p q K) (hl : ActiveLimits P v p F K)
    (hk : k < K) (hp : 0 < P.pivot p k) :
    Rate F (fun n => matsLaw M (Width n)
      (restrictDraw P v p q k n ∩ {W |
        gsNrm (cls P.mat P.tr) (GenX.xin (P.paddedWith v n (fun _ => none)) (P.run v n k W)) k = 0})) := by
  have hs := active_prefix_induction h hl k hk.le
  have hb := family_seed_rates fixed_window_rate_algebra h hk hs
  obtain ⟨S,hS⟩ := hs.1
  obtain ⟨T,hT⟩ := family_positive_window_event_of_seeds fixed_window_rate_algebra
    fixed_lifts_profile_rates h.facts hl hk hp S hS hb
  have hB := valid_jointBorel h
  let R (n : PosProfile C) : Set (Fin (Width n) → Row k) :=
    match q with
    | .restricted => {G | rankRows P v p n G}
    | .hybrid _ _ => Set.univ
  let Evt (n : PosProfile C) := {G : Fin (Width n) → Row k |
    G ∈ R n ∧ gsNrm (cls P.mat P.tr) (GenX.xin (P.paddedWith v n (fun _ => none)) G) k = 0}
  have hEm (n : PosProfile C) : MeasurableSet (Evt n) := by
    let X : GenX.InMap := P.paddedWith v n (fun _ => none)
    let Y : GenX.InMap := clipInput X K
    have hm := GenX.measurable_gsNrm_of P.mat P.tr Y (measurable_clip_padded (v := v) hB n)
      (measurable_id (α := Fin (Width n) → Row k))
    have he : (fun G : Fin (Width n) → Row k => gsNrm (cls P.mat P.tr) (GenX.xin Y G) k) =
        fun G => gsNrm (cls P.mat P.tr) (GenX.xin X G) k := funext fun G => by rw [clip_xin X hk G]
    simp only [id_eq] at hm
    rw [he] at hm
    have hR : MeasurableSet (R n) := by
      unfold R
      cases q with
      | restricted => exact measurableSet_window_rankRows hB hk.le n
      | hybrid _ _ => exact MeasurableSet.univ
    exact hR.inter (measurableSet_eq_fun hm measurable_const)
  have hRare : resRate F (fun n => (P.resampled v n) ⁻¹' Evt n) := by
    apply resRate_mono _ T.rare
    rintro n E ⟨hE,hz⟩
    refine ⟨by cases q <;> exact hE,?_⟩
    intro hBad
    exact (T.fullBasis n E hBad).2.2.2.2.1 hz
  have ht := matrix_rate_of_resampled h hk.le Evt hEm hRare
  cases q <;> exact ht

/-- Finite rank constraints at an earlier prefix use the same input columns. -/
lemma window_rankEvent_prefix (n : PosProfile C) (h : k ≤ K) :
    P.rankEvent p v n K ⊆ P.rankEvent p v n k := by
  intro W hW a ha hza
  obtain ⟨b,hb⟩ := hW a (ha.trans_le h) hza
  refine ⟨b,?_⟩
  rw [window_run_inputs_prefix n W h a ha.le,hb]
  exact Finset.sum_congr rfl fun j hj => by
    rw [window_run_inputs_prefix (P := P) (v := v) n W h j ((mem_retained_iff.1 hj).1.trans ha).le]

/-- At a common retained basis the zero reference event forces a zero
    empirical innovation for the positive reference's test. -/
lemma rank_event_incompatible_subset
    (hk : k < K) {p' : Scales} (hz : P.pivot p' k = 0)
    (hkeep : P.keep p k (cls P.mat P.tr k) = P.keep p' k (cls P.mat P.tr k))
    (n : PosProfile C) :
    P.rankEvent p v n K ∩ P.rankEvent p' v n K ⊆
      P.rankEvent p v n k ∩ {W |
        gsNrm (cls P.mat P.tr) (GenX.xin (P.paddedWith v n (fun _ => none)) (P.run v n k W)) k = 0} := by
  rintro W ⟨hW,hW'⟩
  refine ⟨window_rankEvent_prefix n hk.le hW,?_⟩
  let X : GenX.InMap := P.paddedWith v n (fun _ => none)
  let J := P.keep p k (cls P.mat P.tr k)
  let x := GenX.xin X (P.run v n k W)
  obtain ⟨a,ha⟩ := hW' k hk hz
  have hx : x k = ∑ j ∈ J, a j • x j := by
    change GenX.xin X (P.run v n k W) k = _
    rw [window_run_inputs_prefix n W hk.le k le_rfl]
    rw [ha,← hkeep]
    exact Finset.sum_congr rfl fun j hj => by
      exact congrArg (a j • ·) (window_run_inputs_prefix (P := P) (v := v) n W hk.le j
        (mem_retained_iff.1 hj).1.le).symm
  change gsNrm (cls P.mat P.tr) x k = 0
  rw [(gs_chol (cls P.mat P.tr) x k).2]
  have hSpan : x k = ∑ j : Fin k, if cls P.mat P.tr j = cls P.mat P.tr k
      then (if j.val ∈ J then a j else 0) • x j else 0 := by
    let f (j : ℕ) := if cls P.mat P.tr j = cls P.mat P.tr k
      then (if j ∈ J then a j else 0) • x j else 0
    change x k = ∑ j : Fin k, f j
    rw [Fin.sum_univ_eq_sum_range,hx]
    rw [← Finset.sum_subset (show J ⊆ Finset.range k from fun j hj => mem_range.2 (mem_retained_iff.1 hj).1)]
    · exact Finset.sum_congr rfl fun j hj => by simp [f,hj,(mem_retained_iff.1 hj).2.1]
    · intro j _ hj
      simp [f,hj]
  exact pivot_zero_of_span (GenX.ipForm (Width n)) (cls P.mat P.tr) x
    (GenX.ipForm_symm _) (GenX.ipForm_pos _)
    (fun j => if j ∈ J then a j else 0) hSpan

end TensorEngine.BorelFeedback.VarDim
