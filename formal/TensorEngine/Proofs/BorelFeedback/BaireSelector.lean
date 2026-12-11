-- owner: S-G5sq
import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.Probability.Distributions.Gaussian.Basic
import Mathlib.Topology.Baire.CompleteMetrizable
import TensorEngine.Proofs.BorelFeedback.Envelope

open Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

/-- Rational interval cover at scale 2⁻ᵐ. -/
def rationalCover (q : ℕ ≃ ℚ) (m : ℕ) : Set ℝ :=
  ⋃ j : ℕ, let w := (2 : ℝ) ^ (-(m + j + 2 : ℤ))
    Set.Ioo ((q j : ℝ) - w) ((q j : ℝ) + w)

/-- Countable intersection of the open rational covers. -/
def selectorTarget (q : ℕ ≃ ℚ) : Set ℝ := ⋂ m, rationalCover q m

/-- Uniformly small Borel dilation into a specified dense null G-delta set. -/
def BaireSelection (q : ℕ ≃ ℚ) : Prop :=
  MeasurableSet (selectorTarget q) ∧ IsGδ (selectorTarget q) ∧ Dense (selectorTarget q) ∧
  volume (selectorTarget q) = 0 ∧
  ∀ l > 0, ∃ s : ({u : Row l // ∀ i, u i ≠ 0} × Set.Ioi (0 : ℝ)) → ℝ,
    Measurable s ∧ ∀ x, |s x| < min x.2.val (1/2) ∧
      ∀ i, (1 + s x) * x.1.val i ∈ selectorTarget q

lemma baire_target_regular (q : ℕ ≃ ℚ) :
    MeasurableSet (selectorTarget q) ∧ IsGδ (selectorTarget q) ∧ Dense (selectorTarget q) ∧
    volume (selectorTarget q) = 0 := by
  have hOpen (m : ℕ) : IsOpen (rationalCover q m) := isOpen_iUnion fun _ => isOpen_Ioo
  have hG : IsGδ (selectorTarget q) := IsGδ.iInter_of_isOpen hOpen
  have hDense : Dense (selectorTarget q) := by
    apply (Rat.denseRange_cast (𝕜 := ℝ)).mono
    rintro _ ⟨r, rfl⟩
    apply Set.mem_iInter.2
    intro m
    obtain ⟨j,hj⟩ := q.surjective r
    apply Set.mem_iUnion.2
    refine ⟨j, ?_⟩
    rw [← hj]
    have hp : 0 < (2:ℝ)^(-(m+j+2:ℤ)) := by positivity
    exact ⟨sub_lt_self _ hp, lt_add_of_pos_right _ hp⟩
  refine ⟨MeasurableSet.iInter fun m => (hOpen m).measurableSet, hG, hDense, ?_⟩
  let c : ℝ := 2⁻¹
  have hc0 : 0 ≤ c := by norm_num [c]
  have hc1 : c < 1 := by norm_num [c]
  have hg : Summable (fun j : ℕ => c^j) := summable_geometric_of_lt_one hc0 hc1
  have hlength (m j : ℕ) :
      2 * (2:ℝ)^(-(m+j+2:ℤ)) = c^(m+1)*c^j := by
    have he : (m+j+2 : ℤ) = ((m+j+2 : ℕ) : ℤ) := by push_cast <;> norm_num
    rw [he, zpow_neg, zpow_natCast, ← inv_pow]
    dsimp [c]
    simp only [pow_add, pow_one]
    norm_num
    ring
  have hCover (m : ℕ) : volume (rationalCover q m) ≤ ENNReal.ofReal (c^m) := by
    calc
      volume (rationalCover q m) ≤ ∑' j : ℕ,
          volume (let w := (2:ℝ)^(-(m+j+2:ℤ)); Set.Ioo ((q j : ℝ)-w) ((q j : ℝ)+w)) :=
        measure_iUnion_le _
      _ = ∑' j : ℕ, ENNReal.ofReal (c^(m+1)*c^j) := by
        apply tsum_congr
        intro j
        dsimp
        rw [Real.volume_Ioo, ← hlength m j]
        congr 1
        ring
      _ = ENNReal.ofReal (c^m) := by
        rw [← ENNReal.ofReal_tsum_of_nonneg (fun j => by positivity) (hg.mul_left (c^(m+1))),
          tsum_mul_left, tsum_geometric_of_lt_one hc0 hc1]
        congr 1
        rw [pow_succ]
        norm_num [c] <;> ring
  have h0 : Tendsto (fun m => ENNReal.ofReal (c^m)) atTop (𝓝 0) := by
    simpa using ENNReal.tendsto_ofReal (tendsto_pow_atTop_nhds_zero_of_lt_one hc0 hc1)
  refine le_antisymm (ge_of_tendsto h0 (Eventually.of_forall fun m => ?_)) bot_le
  exact (measure_mono (Set.iInter_subset (fun m => rationalCover q m) m)).trans (hCover m)

/-- Open, nonempty intervals specified by their endpoints. -/
private abbrev BaireBox := {p : ℝ × ℝ // p.1 < p.2}

private abbrev SelectorInput (l : ℕ) :=
  {u : Row l // ∀ i, u i ≠ 0} × Set.Ioi (0 : ℝ)

variable {l : ℕ}

private def boxClosed (I : BaireBox) : Set ℝ := Set.Icc I.val.1 I.val.2

private def coverInterval (q : ℕ ≃ ℚ) (m j : ℕ) : Set ℝ :=
  let w := (2 : ℝ) ^ (-(m + j + 2 : ℤ))
  Set.Ioo ((q j : ℝ) - w) ((q j : ℝ) + w)

private def boxCandidate (x : SelectorInput l) (I : BaireBox) (q : ℕ ≃ ℚ) (m : ℕ) (ab : ℚ × ℚ) : Prop :=
  I.val.1 < (ab.1 : ℝ) ∧ (ab.1 : ℝ) < (ab.2 : ℝ) ∧ (ab.2 : ℝ) < I.val.2 ∧
  (ab.2 : ℝ) - (ab.1 : ℝ) ≤ (1/2 : ℝ)^(m+1) ∧
  ∀ i : Fin l, ∃ j : ℕ, (1 + (ab.1 : ℝ)) * x.1.val i ∈ coverInterval q m j ∧
    (1 + (ab.2 : ℝ)) * x.1.val i ∈ coverInterval q m j

private lemma measurableSet_boxCandidate (q : ℕ ≃ ℚ) (m : ℕ) (ab : ℚ × ℚ) :
    MeasurableSet {y : SelectorInput l × BaireBox | boxCandidate y.1 y.2 q m ab} := by
  have he (i : Fin l) : Measurable fun y : SelectorInput l × BaireBox => y.1.1.val i :=
    (measurable_pi_apply i).comp (measurable_subtype_coe.comp (measurable_fst.comp measurable_fst))
  have hi : Measurable fun y : SelectorInput l × BaireBox => y.2.val :=
    measurable_subtype_coe.comp measurable_snd
  refine (measurableSet_lt hi.fst measurable_const).inter
    ((MeasurableSet.const _).inter ((measurableSet_lt measurable_const hi.snd).inter
      ((MeasurableSet.const _).inter ?_)))
  have hset : {y : SelectorInput l × BaireBox | ∀ i : Fin l, ∃ j : ℕ,
      (1+(ab.1:ℝ))*y.1.1.val i ∈ coverInterval q m j ∧
      (1+(ab.2:ℝ))*y.1.1.val i ∈ coverInterval q m j} =
      ⋂ i : Fin l, ⋃ j : ℕ, {y | (1+(ab.1:ℝ))*y.1.1.val i ∈ coverInterval q m j ∧
        (1+(ab.2:ℝ))*y.1.1.val i ∈ coverInterval q m j} := by
    ext y
    simp
  change MeasurableSet {y : SelectorInput l × BaireBox | ∀ i : Fin l, ∃ j : ℕ,
    (1+(ab.1:ℝ))*y.1.1.val i ∈ coverInterval q m j ∧
    (1+(ab.2:ℝ))*y.1.1.val i ∈ coverInterval q m j}
  rw [hset]
  exact MeasurableSet.iInter fun i => MeasurableSet.iUnion fun j =>
    ((isOpen_Ioo.measurableSet.preimage ((he i).const_mul _)).inter
      (isOpen_Ioo.measurableSet.preimage ((he i).const_mul _)))

private lemma exists_boxCandidate (x : SelectorInput l) (I : BaireBox) (q : ℕ ≃ ℚ) (m : ℕ) :
    ∃ ab, boxCandidate x I q m ab := by
  let f (i : Fin l) (t : ℝ) := (1+t)*x.1.val i
  have hf (i : Fin l) : Continuous (f i) := by dsimp [f]; fun_prop
  have hm (i : Fin l) : IsOpenMap (f i) := by
    have hs : IsOpenMap (fun t : ℝ => t*x.1.val i) := by
      simpa only [smul_eq_mul, mul_comm] using (isOpenMap_smul₀ (x.1.property i) :
        IsOpenMap (fun t : ℝ => x.1.val i • t))
    exact hs.comp (isOpenMap_add_left (1:ℝ))
  have hC : IsOpen (rationalCover q m) := isOpen_iUnion fun _ => isOpen_Ioo
  have hd : Dense (rationalCover q m) :=
    (baire_target_regular q).2.2.1.mono (Set.iInter_subset (rationalCover q) m)
  have hU : Dense (⋂ i : Fin l, f i ⁻¹' rationalCover q m) :=
    dense_iInter_of_isOpen (fun i => hC.preimage (hf i)) (fun i => hd.preimage (hm i))
  obtain ⟨z, hz, hzI⟩ := hU.exists_mem_open isOpen_Ioo (Set.nonempty_Ioo.2 I.property)
  have hj (i : Fin l) : ∃ j, f i z ∈ coverInterval q m j :=
    Set.mem_iUnion.1 (Set.mem_iInter.1 hz i)
  choose j hj using hj
  let U := Set.Ioo I.val.1 I.val.2 ∩ ⋂ i : Fin l, f i ⁻¹' coverInterval q m (j i)
  have hUo : IsOpen U :=
    isOpen_Ioo.inter (isOpen_iInter_of_finite fun i => isOpen_Ioo.preimage (hf i))
  have hzU : z ∈ U := ⟨hzI, Set.mem_iInter.2 hj⟩
  obtain ⟨r, hr, hrU⟩ := Metric.isOpen_iff.1 hUo z hzU
  let d := min r ((1/2 : ℝ)^(m+1)/2)
  have hd₀ : 0 < d := lt_min hr (by positivity)
  obtain ⟨a, ha, haz⟩ := exists_rat_btwn (show z-d < z by linarith)
  obtain ⟨b, hzb, hb⟩ := exists_rat_btwn (show z < z+d by linarith)
  have haU : (a : ℝ) ∈ U := hrU (Metric.mem_ball.2 (by
    rw [Real.dist_eq, abs_of_neg (sub_neg.2 haz)]
    have := min_le_left r ((1/2 : ℝ)^(m+1)/2)
    linarith))
  have hbU : (b : ℝ) ∈ U := hrU (Metric.mem_ball.2 (by
    rw [Real.dist_eq, abs_of_pos (sub_pos.2 hzb)]
    have := min_le_left r ((1/2 : ℝ)^(m+1)/2)
    linarith))
  refine ⟨(a,b), haU.1.1, haz.trans hzb, hbU.1.2, ?_, fun i => ?_⟩
  · have := min_le_right r ((1/2 : ℝ)^(m+1)/2)
    change (b:ℝ) - (a:ℝ) ≤ _
    linarith
  · exact ⟨j i, Set.mem_iInter.1 haU.2 i, Set.mem_iInter.1 hbU.2 i⟩

private def enumerateBoxes (n : ℕ) : ℚ × ℚ := (Encodable.decode n).getD (0,0)

private lemma exists_enumerateBoxes (q : ℕ ≃ ℚ) (m : ℕ) (y : SelectorInput l × BaireBox) :
    ∃ n, boxCandidate y.1 y.2 q m (enumerateBoxes n) := by
  obtain ⟨ab, hab⟩ := exists_boxCandidate y.1 y.2 q m
  obtain ⟨n, hn⟩ := Encodable.surjective_decode_getD (ℚ × ℚ) (0,0) ab
  change enumerateBoxes n = ab at hn
  exact ⟨n, by rw [hn]; exact hab⟩

private def nextBaireBox (q : ℕ ≃ ℚ) (m : ℕ) (y : SelectorInput l × BaireBox) : BaireBox :=
  let ab := enumerateBoxes (Nat.find (exists_enumerateBoxes q m y))
  ⟨((ab.1:ℝ), (ab.2:ℝ)), (Nat.find_spec (exists_enumerateBoxes q m y)).2.1⟩

private lemma measurable_nextBaireBox (q : ℕ ≃ ℚ) (m : ℕ) :
    Measurable (nextBaireBox q m : SelectorInput l × BaireBox → BaireBox) := by
  apply Measurable.subtype_mk
  exact (measurable_of_countable (fun n =>
    (((enumerateBoxes n).1 : ℝ), ((enumerateBoxes n).2 : ℝ)))).comp
      (measurable_find (exists_enumerateBoxes q m) fun n => measurableSet_boxCandidate q m _)

private lemma nextBaireBox_spec (q : ℕ ≃ ℚ) (m : ℕ) (x : SelectorInput l) (I : BaireBox) :
    let J := nextBaireBox q m (x,I)
    boxClosed J ⊆ Set.Ioo I.val.1 I.val.2 ∧ J.val.2-J.val.1 ≤ (1/2:ℝ)^(m+1) ∧
      ∀ t ∈ boxClosed J, ∀ i : Fin l, (1+t)*x.1.val i ∈ rationalCover q m := by
  obtain ⟨ha,hab,hb,hwidth,hcover⟩ := Nat.find_spec (exists_enumerateBoxes q m (x,I))
  refine ⟨fun t ht => ⟨ha.trans_le ht.1, ht.2.trans_lt hb⟩, hwidth, fun t ht i => ?_⟩
  obtain ⟨j,haj,hbj⟩ := hcover i
  apply Set.mem_iUnion.2
  refine ⟨j, ?_⟩
  change _ ∈ coverInterval q m j
  have hmul (u v : ℝ) (huv : u ≤ v) (h : 0 ≤ x.1.val i) :
      (1+u)*x.1.val i ≤ (1+v)*x.1.val i :=
    mul_le_mul_of_nonneg_right (add_le_add_right huv 1) h
  by_cases h : 0 ≤ x.1.val i
  · exact ⟨haj.1.trans_le (hmul _ _ ht.1 h), (hmul _ _ ht.2 h).trans_lt hbj.2⟩
  · exact ⟨hbj.1.trans_le (mul_le_mul_of_nonpos_right (add_le_add_right ht.2 1) (le_of_not_ge h)),
      (mul_le_mul_of_nonpos_right (add_le_add_right ht.1 1) (le_of_not_ge h)).trans_lt haj.2⟩

private def baireBoxes (q : ℕ ≃ ℚ) (x : SelectorInput l) : ℕ → BaireBox
  | 0 => let r := min x.2.val (1/2:ℝ)
         ⟨(-r,r), by have : 0 < r := lt_min x.2.property (by norm_num); linarith⟩
  | m+1 => nextBaireBox q m (x,baireBoxes q x m)

private lemma measurable_baireBoxes (q : ℕ ≃ ℚ) (m : ℕ) :
    Measurable (fun x : SelectorInput l => baireBoxes q x m) := by
  induction m with
  | zero =>
    have h : Measurable (fun x : SelectorInput l => min x.2.val (1/2:ℝ)) :=
      (measurable_subtype_coe.comp measurable_snd).min measurable_const
    exact (h.neg.prodMk h).subtype_mk
  | succ m ih =>
    exact (measurable_nextBaireBox q m).comp (measurable_id.prodMk ih)

lemma baire_nested_selection (q : ℕ ≃ ℚ) (l : ℕ) (_hl : 0 < l) :
    ∃ s : ({u : Row l // ∀ i, u i ≠ 0} × Set.Ioi (0 : ℝ)) → ℝ,
      Measurable s ∧ ∀ x, |s x| < min x.2.val (1/2) ∧
        ∀ i, (1 + s x) * x.1.val i ∈ selectorTarget q := by
  let a (n : ℕ) (x : SelectorInput l) := (baireBoxes q x n).val.1
  have hmono (x : SelectorInput l) : Antitone (fun n => boxClosed (baireBoxes q x n)) :=
    antitone_nat_of_succ_le (fun n =>
      (nextBaireBox_spec q n x (baireBoxes q x n)).1.trans Set.Ioo_subset_Icc_self)
  have hw (x : SelectorInput l) (n : ℕ) :
      (baireBoxes q x n).val.2 - a n x ≤ (1/2:ℝ)^n := by
    cases n with
    | zero =>
      have h := min_le_right x.2.val (1/2:ℝ)
      dsimp [baireBoxes,a]
      linarith
    | succ n => exact (nextBaireBox_spec q n x (baireBoxes q x n)).2.1
  have ha (x : SelectorInput l) (n : ℕ) : a n x ∈ boxClosed (baireBoxes q x n) :=
    ⟨le_rfl, (baireBoxes q x n).property.le⟩
  have hlim (x : SelectorInput l) : ∃ s, Tendsto (fun n => a n x) atTop (𝓝 s) := by
    apply cauchySeq_tendsto_of_complete
    apply cauchySeq_of_le_tendsto_0' ((1/2:ℝ)^·) _ (tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num))
    intro n m hnm
    have hm := hmono x hnm (ha x m)
    rw [Real.dist_eq, abs_of_nonpos (sub_nonpos.2 hm.1)]
    linarith [hm.2, hw x n]
  choose s hs using hlim
  have hclosed (x : SelectorInput l) (n : ℕ) : s x ∈ boxClosed (baireBoxes q x n) :=
    isClosed_Icc.mem_of_tendsto (hs x) ((eventually_ge_atTop n).mono fun m hm =>
      hmono x hm (ha x m))
  refine ⟨s, measurable_of_tendsto_metrizable (fun n =>
    measurable_fst.comp (measurable_subtype_coe.comp (measurable_baireBoxes q n)))
      (tendsto_pi_nhds.2 hs), fun x => ⟨?_, fun i => ?_⟩⟩
  · exact abs_lt.2 ((nextBaireBox_spec q 0 x (baireBoxes q x 0)).1 (hclosed x 1))
  · exact Set.mem_iInter.2 fun n =>
      (nextBaireBox_spec q n x (baireBoxes q x n)).2.2 (s x) (hclosed x (n+1)) i

lemma borel_baire_selection (q : ℕ ≃ ℚ) : BaireSelection q :=
  ⟨(baire_target_regular q).1, (baire_target_regular q).2.1, (baire_target_regular q).2.2.1,
    (baire_target_regular q).2.2.2, baire_nested_selection q⟩

end TensorEngine.BorelFeedback
