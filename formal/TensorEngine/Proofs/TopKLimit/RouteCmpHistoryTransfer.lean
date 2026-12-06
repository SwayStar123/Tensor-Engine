/- Proof of `route_cmp_history_transfer_identity` (`tensor_engine/claims/topk_limit.py`). -/
import Mathlib.MeasureTheory.Measure.Portmanteau
import TensorEngine.Generated.TopKLimit
import TensorEngine.Proofs.RouteFlips.TwoScale

open MeasureTheory Filter Topology Set

noncomputable section

namespace TensorEngine
open TopKLimit

variable {T B N : ℕ}

private abbrev Cmp (T B N : ℕ) := CmpIdx T B N → ℝ

private theorem cutSel_eq_of_cut {k : ℕ} {S : Finset (Fin N)} {d : Fin N → Fin N → ℝ}
    (h : CutTop k S d) : cutSel k d = S := by
  classical
  unfold cutSel
  rw [dite_eq_left_of_eq_true (eq_true ⟨S, h⟩)]
  generalize_proofs hp
  have hA := hp.choose_spec
  apply Finset.eq_of_subset_of_card_le _ (hA.1.trans h.1.symm).ge
  intro e he
  by_contra hes
  obtain ⟨g, hg, hga⟩ : ∃ g ∈ S, g ∉ hp.choose := by
    by_contra hn
    push Not at hn
    exact hes (Finset.eq_of_subset_of_card_le hn (hA.1.trans h.1.symm).le ▸ he)
  linarith [(hA.2 e he g hga).2, (h.2 g hg e hes).1]

/-- The comparison fields whose limit history is `H` with a strict cut at every decision. -/
def cutRegion (k : ℕ) (H : Hist T B N) : Set (CmpIdx T B N → ℝ) :=
  {D | ∀ t b, CutTop k (H t b) fun e g => D (prefixH H t, t, b, e, g)}

theorem mem_cutRegion_iff {k : ℕ} {H : Hist T B N} {D : CmpIdx T B N → ℝ} :
    D ∈ cutRegion k H ↔ CutStrictHist k D ∧ cutHist k D = H := by
  constructor
  · intro hD
    have hh : cutHist k D = H := histRec_eq_of_prefix _ H fun t b => cutSel_eq_of_cut (hD t b)
    exact ⟨by simpa [CutStrictHist, hh, cutRegion] using hD, hh⟩
  · rintro ⟨hD, rfl⟩
    exact hD

theorem cutRegion_open (k : ℕ) (H : Hist T B N) : IsOpen (cutRegion k H) := by
  have allOpen {ι : Type} [Finite ι] {p : ι → Cmp T B N → Prop}
      (h : ∀ i, IsOpen {D | p i D}) : IsOpen {D | ∀ i, p i D} := by
    simpa only [← Set.ofPred_forall] using isOpen_iInter_of_finite h
  have impOpen {p : Prop} {q : Cmp T B N → Prop} (hq : IsOpen {D | q D}) : IsOpen {D | p → q D} := by
    classical
    by_cases hp : p <;> simp [hp, hq]
  refine allOpen (p := fun (t : Fin T) D => _) fun t => allOpen (p := fun (b : Fin B) D => _) fun b => ?_
  apply IsOpen.inter
  · change IsOpen {D : Cmp T B N | (H t b).card = k}
    by_cases hc : (H t b).card = k <;> simp [hc]
  refine allOpen (p := fun (e : Fin N) D => _) fun e => impOpen <|
    allOpen (p := fun (g : Fin N) D => _) fun g => impOpen ?_
  exact (isOpen_lt continuous_const (continuous_apply _)).inter
    (isOpen_lt (continuous_apply _) continuous_const)

private theorem cutRegion_disjoint {k : ℕ} {H H' : Hist T B N} (hne : H ≠ H') :
    Disjoint (cutRegion k H) (cutRegion k H') := by
  refine Set.disjoint_left.mpr fun D h h' => hne ?_
  exact (mem_cutRegion_iff.mp h).2.symm.trans (mem_cutRegion_iff.mp h').2

/-- The limit history is almost surely measurable where the cut is almost surely strict. -/
theorem aemeasurable_cutHist (k : ℕ) (ν : Measure (CmpIdx T B N → ℝ)) (hs : ν {D | ¬ CutStrictHist k D} = 0) :
    AEMeasurable (cutHist k) ν := by
  classical
  let E := ⋃ H : Hist T B N, cutRegion k H
  have hE : MeasurableSet E := MeasurableSet.iUnion fun H => (cutRegion_open k H).measurableSet
  let Z (D : Cmp T B N) := if D ∈ E then cutHist k D else (fun _ _ => ∅)
  refine ⟨Z, measurable_to_countable' fun H => ?_, ?_⟩
  · have hset : Z ⁻¹' {H} = cutRegion k H ∪ {D | D ∉ E ∧ (fun _ _ => (∅ : Finset (Fin N))) = H} := by
      ext D
      simp only [Z, mem_preimage, mem_singleton_iff, mem_union, mem_ofPred_eq, mem_cutRegion_iff, E, mem_iUnion]
      by_cases hD : CutStrictHist k D <;> simp [hD]
    rw [hset]
    refine (cutRegion_open k H).measurableSet.union ?_
    by_cases he : (fun _ _ => (∅ : Finset (Fin N))) = H
    · simp only [he, and_true]
      exact hE.compl
    · simp [he]
  · filter_upwards [ae_iff.mpr hs] with D hD
    have hm : D ∈ E := mem_iUnion.mpr ⟨cutHist k D, mem_cutRegion_iff.mpr ⟨hD, rfl⟩⟩
    simp [Z, hm]

/-- On a strict cut of the scaled differences, the executed history is the cut's. -/
private theorem exec_of_cut {k : ℕ} {r : CmpIdx T B N → ℝ} (hr : ∀ i, 0 < r i)
    {s : Hist T B N × Fin T × Fin B × Fin N → ℝ} {H : Hist T B N} (hD : cmpField r s ∈ cutRegion k H) :
    histRec (fun A t b => Ops.routeSel (fun e => s (A, t, b, e)) k none) = H := by
  refine histRec_eq_of_prefix _ H fun t b => ?_
  refine RouteFlips.routeSel_comp_eq_of_strictTopK k (H t b) _ id strictMono_id ⟨(hD t b).1, fun e he g hg => ?_⟩
  have h := (hD t b).2 e he g hg
  exact sub_pos.mp (pos_of_mul_pos_right h.1 (hr _).le)

/-- The cut regions cover the strict comparison fields. -/
private theorem iUnion_cutRegion (k : ℕ) (s : Set (Hist T B N)) :
    (⋃ H ∈ s, cutRegion k H) = {D | CutStrictHist k D ∧ cutHist k D ∈ s} := by
  ext D
  simp only [mem_iUnion, mem_cutRegion_iff, mem_ofPred_eq, exists_prop]
  exact ⟨fun ⟨H, hs, hD, he⟩ => ⟨hD, he ▸ hs⟩, fun ⟨hD, hs⟩ => ⟨_, hs, hD, rfl⟩⟩

/-- The comparison fields without a strict cut at some decision form a measurable set. -/
theorem measurableSet_not_cutStrictHist (k : ℕ) : MeasurableSet {D : Cmp T B N | ¬ CutStrictHist k D} := by
  have he : (⋃ H ∈ (univ : Set (Hist T B N)), cutRegion k H) = {D | CutStrictHist k D} := by
    rw [iUnion_cutRegion]
    simp
  exact (he ▸ (isOpen_biUnion fun H _ => cutRegion_open k H).measurableSet).compl

/-- Comparison fields whose signs are not those of real keys: two distinct members beating each other, or losing to
    each other, or an intransitive triple. -/
private def signBad (T B N : ℕ) : Set (Cmp T B N) :=
  (⋃ (A : Hist T B N) (t : Fin T) (b : Fin B) (e : Fin N) (g : Fin N) (_ : e ≠ g),
    ({D | 0 < D (A, t, b, e, g)} ∩ {D | 0 < D (A, t, b, g, e)}) ∪
      ({D | D (A, t, b, e, g) < 0} ∩ {D | D (A, t, b, g, e) < 0})) ∪
  ⋃ (A : Hist T B N) (t : Fin T) (b : Fin B) (e : Fin N) (g : Fin N) (h : Fin N),
    {D | 0 < D (A, t, b, e, g)} ∩ {D | 0 < D (A, t, b, g, h)} ∩ {D | D (A, t, b, e, h) < 0}

private theorem signBad_open : IsOpen (signBad T B N) := by
  have pos (i : CmpIdx T B N) : IsOpen {D : Cmp T B N | 0 < D i} := isOpen_lt continuous_const (continuous_apply i)
  have neg (i : CmpIdx T B N) : IsOpen {D : Cmp T B N | D i < 0} := isOpen_lt (continuous_apply i) continuous_const
  refine IsOpen.union ?_ ?_
  · exact isOpen_iUnion fun A => isOpen_iUnion fun t => isOpen_iUnion fun b => isOpen_iUnion fun e =>
      isOpen_iUnion fun g => isOpen_iUnion fun _ => ((pos _).inter (pos _)).union ((neg _).inter (neg _))
  · exact isOpen_iUnion fun A => isOpen_iUnion fun t => isOpen_iUnion fun b => isOpen_iUnion fun e =>
      isOpen_iUnion fun g => isOpen_iUnion fun h => ((pos _).inter (pos _)).inter (neg _)

/-- Scaled differences of real keys have the keys' signs. -/
private theorem cmpField_not_signBad {r : CmpIdx T B N → ℝ} (hr : ∀ i, 0 < r i)
    (s : Hist T B N × Fin T × Fin B × Fin N → ℝ) : cmpField r s ∉ signBad T B N := by
  have sgn (i : CmpIdx T B N) (x : ℝ) : (0 < r i * x ↔ 0 < x) ∧ (r i * x < 0 ↔ x < 0) :=
    ⟨⟨fun h => pos_of_mul_pos_right h (hr i).le, fun h => mul_pos (hr i) h⟩,
      ⟨fun h => neg_of_mul_neg_right h (hr i).le, fun h => mul_neg_of_pos_of_neg (hr i) h⟩⟩
  simp only [signBad, mem_union, mem_iUnion, mem_inter_iff, mem_ofPred_eq, cmpField, sgn, not_or, not_exists,
    not_and, sub_pos, sub_neg]
  exact ⟨fun A t b e g _ => ⟨fun h => lt_asymm h, fun h => lt_asymm h⟩,
    fun A t b e g h h1 h3 => lt_asymm (h1.2.trans h1.1) h3⟩

/-- A strict total order on the members has a strict top-k cut for every k ≤ N: rank by the number beaten. -/
private theorem exists_cutTop {k : ℕ} (hk : k ≤ N) {d : Fin N → Fin N → ℝ}
    (htot : ∀ e g, e ≠ g → (0 < d e g ∧ d g e < 0) ∨ (d e g < 0 ∧ 0 < d g e))
    (htr : ∀ e g h, 0 < d e g → 0 < d g h → ¬ d e h < 0) : ∃ S, CutTop k S d := by
  classical
  let beaten (e : Fin N) := Finset.univ.filter fun h => h ≠ e ∧ 0 < d e h
  have hlt {e g : Fin N} (heg : e ≠ g) (h : 0 < d e g) : (beaten g).card < (beaten e).card := by
    refine Finset.card_lt_card ⟨fun h' hh' => ?_, fun hsub => ?_⟩
    · obtain ⟨hne, hpos⟩ := (Finset.mem_filter.mp hh').2
      have hhe : h' ≠ e := by
        rintro rfl
        rcases htot h' g heg with ⟨_, hn⟩ | ⟨hn, _⟩ <;> linarith
      refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, hhe, ?_⟩
      rcases htot e h' (Ne.symm hhe) with ⟨hp, _⟩ | ⟨hn, _⟩
      · exact hp
      · exact (htr e g h' h hpos hn).elim
    · exact (Finset.mem_filter.mp (hsub (Finset.mem_filter.mpr ⟨Finset.mem_univ _, Ne.symm heg, h⟩))).2.1 rfl
  let score (e : Fin N) : ℝ := (beaten e).card
  refine ⟨Ops.routeSel score k none, by rw [Ops.routeSel_card, Nat.min_eq_left hk], fun e he g hg => ?_⟩
  have heg : e ≠ g := fun h => hg (h ▸ he)
  have hge := Ops.routeSel_key_ge score k none e he g hg
  simp only [add_zero, score, Nat.cast_le] at hge
  rcases htot e g heg with h | ⟨_, hpos⟩
  · exact h
  · exact absurd hge (not_le.mpr (hlt (Ne.symm heg) hpos))

/-- With k ≤ N and no atom at 0 in any comparison of distinct members, a limit of real-key comparison fields has a
    strict cut at every decision almost surely. -/
private theorem cutStrictHist_ae {k : ℕ} (hk : k ≤ N) {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {P : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (P n)]
    {s : ∀ n, Ω n → Hist T B N × Fin T × Fin B × Fin N → ℝ} {r : ∀ n, Ω n → CmpIdx T B N → ℝ}
    (hr : ∀ n ω i, 0 < r n ω i)
    {ν : Measure (Cmp T B N)} [IsProbabilityMeasure ν] (hD : InLawTo P (fun n ω => cmpField (r n ω) (s n ω)) ν)
    (hatom : ∀ i : CmpIdx T B N, i.2.2.2.1 ≠ i.2.2.2.2 → ν {D | D i = 0} = 0) :
    ν {D | ¬ CutStrictHist k D} = 0 := by
  let μ (n : ℕ) : ProbabilityMeasure (Cmp T B N) :=
    ⟨(P n).map fun ω => cmpField (r n ω) (s n ω), inferInstance⟩
  have hw : Tendsto μ atTop (𝓝 (⟨ν, inferInstance⟩ : ProbabilityMeasure (Cmp T B N))) := by
    simpa only [μ, Measure.map_id] using (inLawTo_iff_tendstoInDistribution.1 hD).tendsto
  have hbad : ν (signBad T B N) = 0 := by
    refine le_antisymm ((ProbabilityMeasure.le_liminf_measure_open_of_tendsto hw signBad_open).trans ?_) zero_le
    refine (liminf_le_liminf (Eventually.of_forall fun n => ?_)).trans_eq (liminf_const 0)
    change ((P n).map _) (signBad T B N) ≤ 0
    rw [Measure.map_apply_of_aemeasurable (hD.1 n) signBad_open.measurableSet]
    exact (measure_mono_null (fun ω hω => cmpField_not_signBad (hr n ω) (s n ω) hω) measure_empty).le
  have hnz : ∀ᵐ D ∂ν, ∀ i : CmpIdx T B N, i.2.2.2.1 ≠ i.2.2.2.2 → D i ≠ 0 :=
    ae_all_iff.mpr fun i => by
      by_cases he : i.2.2.2.1 ≠ i.2.2.2.2
      · filter_upwards [measure_eq_zero_iff_ae_notMem.mp (hatom i he)] with D hD _ using hD
      · exact Eventually.of_forall fun _ h => (he h).elim
  refine ae_iff.mp ?_
  filter_upwards [hnz, measure_eq_zero_iff_ae_notMem.mp hbad] with D hD0 hDb t b
  set d := fun e g => D (prefixH (cutHist k D) t, t, b, e, g)
  have hc : cutHist k D t b = cutSel k d := histRec_at_prefix _ t b
  rw [hc]
  have hsign {e g : Fin N} (heg : e ≠ g) : (0 < d e g ∧ d g e < 0) ∨ (d e g < 0 ∧ 0 < d g e) := by
    have h1 := hD0 (prefixH (cutHist k D) t, t, b, e, g) heg
    have h2 := hD0 (prefixH (cutHist k D) t, t, b, g, e) (Ne.symm heg)
    have hn : ¬ ((0 < d e g ∧ 0 < d g e) ∨ (d e g < 0 ∧ d g e < 0)) := fun h =>
      hDb (Or.inl (mem_iUnion.mpr ⟨_, mem_iUnion.mpr ⟨t, mem_iUnion.mpr ⟨b, mem_iUnion.mpr ⟨e, mem_iUnion.mpr
        ⟨g, mem_iUnion.mpr ⟨heg, h⟩⟩⟩⟩⟩⟩))
    rcases h1.lt_or_gt with h | h <;> rcases h2.lt_or_gt with h' | h' <;> tauto
  have htr (e g h : Fin N) (h1 : 0 < d e g) (h2 : 0 < d g h) : ¬ d e h < 0 := fun h3 =>
    hDb (Or.inr (mem_iUnion.mpr ⟨_, mem_iUnion.mpr ⟨t, mem_iUnion.mpr ⟨b, mem_iUnion.mpr ⟨e, mem_iUnion.mpr
      ⟨g, mem_iUnion.mpr ⟨h, ⟨⟨h1, h2⟩, h3⟩⟩⟩⟩⟩⟩⟩))
  obtain ⟨S, hS⟩ := exists_cutTop hk (fun e g heg => hsign heg) htr
  rw [cutSel_eq_of_cut hS]
  exact hS

theorem route_cmp_history_transfer_identity_holds : route_cmp_history_transfer_identity := by
  intro T B N k Ω _ P _ s r hr ν _ hD
  refine ⟨fun hs H => ?_, fun hk hatom => cutStrictHist_ae hk hr hD hatom⟩
  let D n (ω : Ω n) := cmpField (r n ω) (s n ω)
  let μ (n : ℕ) : ProbabilityMeasure (Cmp T B N) := ⟨(P n).map (D n), inferInstance⟩
  let νp : ProbabilityMeasure (Cmp T B N) := ⟨ν, inferInstance⟩
  have hw : Tendsto μ atTop (𝓝 νp) := by
    simpa only [μ, νp, Measure.map_id] using (inLawTo_iff_tendstoInDistribution.1 hD).tendsto
  let G := cutRegion k H
  let G' := ⋃ H' ∈ ({H}ᶜ : Set (Hist T B N)), cutRegion k H'
  have hG : IsOpen G := cutRegion_open k H
  have hG' : IsOpen G' := isOpen_biUnion fun H' _ => cutRegion_open k H'
  have hμ n (U : Set (Cmp T B N)) (hU : MeasurableSet U) : (μ n : Measure (Cmp T B N)) U = P n (D n ⁻¹' U) :=
    Measure.map_apply_of_aemeasurable (hD.1 n) hU
  have hstrict : ∀ᵐ D ∂ν, CutStrictHist k D := ae_iff.mpr hs
  -- `G` and `G'` split the strict fields by whether the limit history is `H`.
  have hlim : ν {D | cutHist k D = H} = ν G := by
    refine measure_congr ?_
    filter_upwards [hstrict] with D hD
    change (cutHist k D = H) = (D ∈ cutRegion k H)
    rw [mem_cutRegion_iff]
    simp [hD]
  have hsum : ν G + ν G' = 1 := by
    have hdisj : Disjoint G G' := Set.disjoint_iUnion₂_right.mpr fun H' hH' =>
      cutRegion_disjoint (Ne.symm hH')
    rw [← measure_union hdisj hG'.measurableSet]
    have hall : G ∪ G' = ⋃ H' ∈ (univ : Set (Hist T B N)), cutRegion k H' := by
      ext D
      simp only [G, G', mem_union, mem_iUnion, mem_compl_iff, mem_singleton_iff, mem_univ, exists_const,
        exists_prop]
      exact ⟨fun h => h.elim (fun h => ⟨H, h⟩) fun ⟨H', _, h⟩ => ⟨H', h⟩,
        fun ⟨H', h⟩ => (eq_or_ne H' H).elim (fun he => Or.inl (he ▸ h)) fun he => Or.inr ⟨H', he, h⟩⟩
    rw [hall, iUnion_cutRegion]
    refine (measure_congr ?_).trans measure_univ
    filter_upwards [hstrict] with D hD
    simp [hD]
  have lower : ν G ≤ atTop.liminf fun n => P n {ω | histRec (fun A t b =>
      Ops.routeSel (fun e => s n ω (A, t, b, e)) k none) = H} := by
    refine (ProbabilityMeasure.le_liminf_measure_open_of_tendsto hw hG).trans
      (liminf_le_liminf (Eventually.of_forall fun n => ?_))
    rw [hμ n G hG.measurableSet]
    exact measure_mono fun ω hω => exec_of_cut (hr n ω) hω
  have upper : atTop.limsup (fun n => P n {ω | histRec (fun A t b =>
      Ops.routeSel (fun e => s n ω (A, t, b, e)) k none) = H}) ≤ ν G'ᶜ := by
    refine (limsup_le_limsup (Eventually.of_forall fun n => ?_)).trans
      (ProbabilityMeasure.limsup_measure_closed_le_of_tendsto hw hG'.isClosed_compl)
    rw [hμ n G'ᶜ hG'.isClosed_compl.measurableSet]
    refine measure_mono fun ω hω hG'ω => ?_
    obtain ⟨H', hH', hc⟩ := mem_iUnion₂.mp hG'ω
    exact hH' ((exec_of_cut (hr n ω) hc).symm.trans hω)
  have hc : ν G'ᶜ = ν G := by
    rw [measure_compl hG'.measurableSet (measure_ne_top _ _), measure_univ, ← hsum,
      ENNReal.add_sub_cancel_right (measure_ne_top _ _)]
  rw [hlim]
  exact tendsto_of_le_liminf_of_limsup_le lower (upper.trans_eq hc)

end TensorEngine
