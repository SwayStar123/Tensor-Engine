/- A row-major regroup's feature transfer (`Regroup.pull`): the input parts hold every input point a `Regroup.Links`
   output point reads (`regroup_upper`), and where the pull is exact every such point is read (`regroup_lower`). -/
import Mathlib.Data.Rat.Floor
import TensorEngine.Proofs.Core.ReadsPull

namespace TensorEngine.Core.Reads

open private inParts_merged from TensorEngine.Proofs.Core.ReadsJoin
open private outFeatureParts clip_parts_iff outFeatureParts_of_box merged_positive from TensorEngine.Proofs.Core.ReadsPull

theorem floorQ_eq (q : Rat) : floorQ q = ⌊q⌋ := by
  rw [Rat.floor_def', floorQ]
  rw [Int.fdiv_eq_ediv]; simp

theorem ceilQ_eq (q : Rat) : ceilQ q = ⌈q⌉ := by
  have : ⌈q⌉ = -⌊-q⌋ := by rw [Int.floor_neg, neg_neg]
  rw [this, ← floorQ_eq, ceilQ, floorQ]
  simp [Rat.neg_num, Rat.neg_den]

theorem floorQ_le (q : Rat) : (floorQ q : Rat) ≤ q := by rw [floorQ_eq]; exact Int.floor_le q

theorem lt_floorQ_add_one (q : Rat) : q < floorQ q + 1 := by rw [floorQ_eq]; exact Int.lt_floor_add_one q

theorem floorQ_le_iff {k : Int} {q : Rat} : k ≤ floorQ q ↔ (k : Rat) ≤ q := by
  rw [floorQ_eq]; exact Int.le_floor

theorem floorQ_lt_iff {k : Int} {q : Rat} : floorQ q < k ↔ q < k := by
  rw [floorQ_eq]; exact Int.floor_lt

theorem le_ceilQ (q : Rat) : q ≤ ceilQ q := by rw [ceilQ_eq]; exact Int.le_ceil q

theorem ceilQ_le_iff {k : Int} {q : Rat} : ceilQ q ≤ k ↔ q ≤ k := by
  rw [ceilQ_eq]; exact Int.ceil_le

theorem lt_ceilQ_iff {k : Int} {q : Rat} : k < ceilQ q ↔ (k : Rat) < q := by
  rw [ceilQ_eq]; exact Int.lt_ceil


/-- The parts `Regroup.pull` takes of a dim of the output read: its listed parts (all of it where unlisted), in [0, 1). -/
def rparts (out : Flat) (d : String) : Parts :=
  merged ((partsOf out.features d).map fun (a, b) => (Max.max a 0, Min.min b 1))

theorem inParts_rparts {out : Flat} {d : String} {v : Rat} :
    inParts (rparts out d) v ↔ inParts (outFeatureParts out d) v := by
  rw [rparts, outFeatureParts, clip_parts_iff, clip_parts_iff, partsOf, inParts_merged]

theorem merged_ends {ps : Parts} :
    ∀ p ∈ merged ps, (∃ q ∈ ps, q.1 = p.1) ∧ ∃ q ∈ ps, q.2 = p.2 := by
  let step (out : Parts) (p : Rat × Rat) : Parts :=
    match out with
    | (a, b) :: rest => if p.1 ≤ b then (a, max b p.2) :: rest
      else if p.2 > p.1 then p :: out else out
    | [] => if p.2 > p.1 then [p] else []
  let Ok (q : Rat × Rat) : Prop := (∃ r ∈ ps, r.1 = q.1) ∧ ∃ r ∈ ps, r.2 = q.2
  have hstep (out : Parts) (p : Rat × Rat) (hp : p ∈ ps) (h : ∀ q ∈ out, Ok q) :
      ∀ q ∈ step out p, Ok q := by
    have hpp : Ok p := ⟨⟨p, hp, rfl⟩, ⟨p, hp, rfl⟩⟩
    intro q hq
    cases out with
    | nil =>
      simp only [step] at hq
      split at hq
      · have : q = p := by simpa using hq
        subst q
        exact hpp
      · simp at hq
    | cons hd tl =>
      obtain ⟨a, b⟩ := hd
      simp only [step] at hq
      split at hq
      · rcases List.mem_cons.mp hq with rfl | hq
        · refine ⟨(h (a, b) List.mem_cons_self).1, ?_⟩
          rcases max_choice b p.2 with hm | hm
          · simpa only [hm] using (h (a, b) List.mem_cons_self).2
          · simpa only [hm] using hpp.2
        · exact h q (List.mem_cons_of_mem _ hq)
      · split at hq
        · rcases List.mem_cons.mp hq with rfl | hq
          · exact hpp
          · exact h q hq
        · exact h q hq
  have hfold (xs out : Parts) (hxs : ∀ p ∈ xs, p ∈ ps) (ha : ∀ p ∈ out, Ok p) :
      ∀ p ∈ xs.foldl step out, Ok p := by
    induction xs generalizing out with
    | nil => exact ha
    | cons a xs ih =>
      exact ih _ (fun p hp => hxs p (List.mem_cons_of_mem _ hp)) (hstep out a (hxs a List.mem_cons_self) ha)
  intro p hp
  change p ∈ ((ps.mergeSort (fun p q => p.1 < q.1 || (p.1 == q.1 && p.2 ≤ q.2))).foldl step []).reverse at hp
  exact hfold _ [] (fun p hp => (List.mem_mergeSort.mp hp)) (by simp) _ (List.mem_reverse.mp hp)

theorem inParts_cover {n : Rat} {ps : Parts} {m : Rat} :
    inParts (cover n ps) m ↔ ∃ p ∈ ps, (floorQ (n * p.1) : Rat) / n ≤ m ∧ m < (ceilQ (n * p.2) : Rat) / n := by
  rw [cover, inParts_merged]
  constructor
  · rintro ⟨q, hq, h1, h2⟩
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hq
    exact ⟨p, hp, h1, h2⟩
  · rintro ⟨p, hp, h1, h2⟩
    exact ⟨_, List.mem_map.mpr ⟨p, hp, rfl⟩, h1, h2⟩


theorem floorQ_intCast (c : Int) : floorQ (c : Rat) = c := by rw [floorQ_eq]; exact Int.floor_intCast c

theorem ceilQ_intCast (c : Int) : ceilQ (c : Rat) = c := by rw [ceilQ_eq]; exact Int.ceil_intCast c

theorem cell_cover {n lo hi a m : Rat} (hn : 0 < n) (h1 : lo ≤ a) (h2 : a < hi)
    (h : floorQ (n * m) = floorQ (n * a)) :
    (floorQ (n * lo) : Rat) / n ≤ m ∧ m < (ceilQ (n * hi) : Rat) / n := by
  have hlo : (floorQ (n * lo) : Rat) ≤ floorQ (n * a) :=
    Int.cast_le.mpr (floorQ_le_iff.mpr ((floorQ_le _).trans (mul_le_mul_of_nonneg_left h1 hn.le)))
  have hfa := floorQ_le (n * a)
  have hfm := floorQ_le (n * m)
  have hlt := lt_floorQ_add_one (n * m)
  have hh : floorQ (n * a) < ceilQ (n * hi) := lt_ceilQ_iff.mpr
    (lt_of_le_of_lt hfa (mul_lt_mul_of_pos_left h2 hn))
  have hh' : ((floorQ (n * a) : Int) : Rat) + 1 ≤ ceilQ (n * hi) := by exact_mod_cast hh
  rw [h] at hfm hlt
  constructor
  · rw [div_le_iff₀ hn]; nlinarith
  · rw [lt_div_iff₀ hn]; nlinarith

theorem cover_cells {n : Rat} (hn : 0 < n) {ps : Parts} {m : Rat} (h : inParts (cover n ps) m) :
    ∃ p ∈ cover n ps, floorQ (n * p.1) ≤ floorQ (n * m) ∧ floorQ (n * m) < ceilQ (n * p.2) := by
  obtain ⟨p, hp, h1, h2⟩ := h
  obtain ⟨⟨q1, hq1, e1⟩, ⟨q2, hq2, e2⟩⟩ := merged_ends p hp
  obtain ⟨r1, -, rfl⟩ := List.mem_map.mp hq1
  obtain ⟨r2, -, rfl⟩ := List.mem_map.mp hq2
  have hn0 : n ≠ 0 := hn.ne'
  have a1 : n * p.1 = (floorQ (n * r1.1) : Int) := by rw [← e1]; field_simp
  have a2 : n * p.2 = (ceilQ (n * r2.2) : Int) := by rw [← e2]; field_simp
  refine ⟨p, hp, ?_, ?_⟩
  · rw [a1, floorQ_intCast]
    exact floorQ_le_iff.mpr (a1 ▸ mul_le_mul_of_nonneg_left h1 hn.le)
  · rw [a2, ceilQ_intCast]
    exact floorQ_lt_iff.mpr (a2 ▸ mul_lt_mul_of_pos_left h2 hn)


theorem split_upper {g : Regroup} (hs : g.split = true) (hn : 0 < g.cells) {out : Flat} {x y : String → Rat}
    (hM : inParts (rparts out g.major) (x g.major)) (hm : inParts (rparts out g.minor) (x g.minor))
    (hL : g.Links x y) : ∀ dp ∈ (g.pull out).1, inParts dp.2 (y dp.1) := by
  have hn' : (0 : Rat) < g.cells := by exact_mod_cast hn
  obtain ⟨h1, h2⟩ : floorQ ((g.cells : Rat) * y g.joint) = floorQ ((g.cells : Rat) * x g.major) ∧
      x g.minor = (g.cells : Rat) * y g.joint - floorQ ((g.cells : Rat) * y g.joint) := by
    simpa [Regroup.Links, hs] using hL
  intro dp hdp
  unfold Regroup.pull at hdp
  simp only [hs, ite_true] at hdp
  have hA : inParts (cover (g.cells : Rat) (rparts out g.major)) (y g.joint) := by
    obtain ⟨p, hp, hlo, hhi⟩ := hM
    exact inParts_cover.mpr ⟨p, hp, cell_cover hn' hlo hhi h1⟩
  split at hdp
  · rcases List.mem_singleton.mp hdp with rfl
    exact hA
  · split at hdp
    · rcases List.mem_singleton.mp hdp with rfl
      exact hA
    · rcases List.mem_singleton.mp hdp with rfl
      obtain ⟨p, hp, hp1, hp2⟩ := cover_cells hn' hA
      obtain ⟨q, hq, hq1, hq2⟩ := hm
      rw [inParts_merged]
      refine ⟨_, List.mem_flatMap.mpr ⟨floorQ ((g.cells : Rat) * y g.joint), ?_, List.mem_map.mpr ⟨q, hq, rfl⟩⟩, ?_, ?_⟩
      · exact List.mem_flatMap.mpr ⟨p, hp, List.mem_map.mpr ⟨(floorQ ((g.cells : Rat) * y g.joint) -
          floorQ ((g.cells : Rat) * p.1)).toNat, List.mem_range.mpr (by omega), by omega⟩⟩
      · show (_ + q.1) / _ ≤ _
        rw [div_le_iff₀ hn']
        linarith
      · show _ < (_ + q.2) / _
        rw [lt_div_iff₀ hn']
        linarith


theorem merge_one_cell {n : Rat} (hn : 0 < n) {pm : Parts} {k : Int} {xj ya yb : Rat}
    (hall : (pm.all fun x => floorQ (n * x.1) == k && decide (n * x.2 ≤ (k : Rat) + 1)) = true)
    (hx : inParts pm xj) (h1 : floorQ (n * xj) = floorQ (n * ya)) (h2 : yb = n * xj - floorQ (n * xj)) :
    inParts [((k : Rat) / n, ((k : Rat) + 1) / n)] ya ∧
      inParts (merged (pm.map fun x => (n * x.1 - k, n * x.2 - k))) yb := by
  obtain ⟨⟨lo, hi⟩, hp, hlo, hhi⟩ := hx
  obtain ⟨e1, e2⟩ := Bool.and_eq_true _ _ |>.mp (List.all_eq_true.mp hall _ hp)
  have e1' : floorQ (n * lo) = k := beq_iff_eq.mp e1
  have e2' : n * hi ≤ (k : Rat) + 1 := of_decide_eq_true e2
  have hkl : (k : Rat) ≤ n * lo := e1' ▸ floorQ_le _
  have hnlo : n * lo ≤ n * xj := mul_le_mul_of_nonneg_left hlo hn.le
  have hnhi : n * xj < n * hi := mul_lt_mul_of_pos_left hhi hn
  have hfl : floorQ (n * xj) = k := by
    apply le_antisymm
    · exact Int.lt_add_one_iff.mp (floorQ_lt_iff.mpr (by push_cast; linarith))
    · exact floorQ_le_iff.mpr (by linarith)
  have hfa := floorQ_le (n * ya)
  have hfb := lt_floorQ_add_one (n * ya)
  rw [← h1, hfl] at hfa hfb
  constructor
  · refine ⟨_, List.mem_singleton_self _, ?_, ?_⟩
    · show _ ≤ _
      rw [div_le_iff₀ hn]; linarith
    · show _ < _
      rw [lt_div_iff₀ hn]; linarith
  · rw [inParts_merged]
    refine ⟨_, List.mem_map.mpr ⟨(lo, hi), hp, rfl⟩, ?_, ?_⟩
    · show _ ≤ _
      rw [h2, hfl]; linarith
    · show _ < _
      rw [h2, hfl]; linarith

theorem merge_upper {g : Regroup} (hs : g.split = false) (hn : 0 < g.cells) {out : Flat} {x y : String → Rat}
    (hJ : inParts (rparts out g.joint) (x g.joint)) (hL : g.Links x y) :
    ∀ dp ∈ (g.pull out).1, inParts dp.2 (y dp.1) := by
  have hn' : (0 : Rat) < g.cells := by exact_mod_cast hn
  obtain ⟨h1, h2⟩ : floorQ ((g.cells : Rat) * x g.joint) = floorQ ((g.cells : Rat) * y g.major) ∧
      y g.minor = (g.cells : Rat) * x g.joint - floorQ ((g.cells : Rat) * x g.joint) := by
    simpa [Regroup.Links, hs] using hL
  obtain ⟨⟨lo, hi⟩, hp, hlo, hhi⟩ := hJ
  have ha1 := floorQ_le ((g.cells : Rat) * y g.major)
  have ha2 := lt_floorQ_add_one ((g.cells : Rat) * y g.major)
  have hk1 := floorQ_le ((g.cells : Rat) * x g.joint)
  have hk2 := lt_floorQ_add_one ((g.cells : Rat) * x g.joint)
  rw [← h1] at ha1 ha2
  have hnlo : (g.cells : Rat) * lo ≤ (g.cells : Rat) * x g.joint := mul_le_mul_of_nonneg_left hlo hn'.le
  have hnhi : (g.cells : Rat) * x g.joint < (g.cells : Rat) * hi := mul_lt_mul_of_pos_left hhi hn'
  intro dp hdp
  unfold Regroup.pull at hdp
  simp only [hs, Bool.false_eq_true, ite_false] at hdp
  split at hdp
  · rename_i hall
    rcases List.mem_singleton.mp hdp with rfl
    obtain ⟨e1, e2⟩ := Bool.and_eq_true _ _ |>.mp (List.all_eq_true.mp hall _ hp)
    have e1' : (floorQ ((g.cells : Rat) * lo) : Rat) = (g.cells : Rat) * lo := beq_iff_eq.mp e1
    have e2' : (ceilQ ((g.cells : Rat) * hi) : Rat) = (g.cells : Rat) * hi := beq_iff_eq.mp e2
    have l1 : floorQ ((g.cells : Rat) * lo) ≤ floorQ ((g.cells : Rat) * x g.joint) :=
      floorQ_le_iff.mpr (by rw [e1']; exact hnlo)
    have l2 : floorQ ((g.cells : Rat) * x g.joint) < ceilQ ((g.cells : Rat) * hi) :=
      floorQ_lt_iff.mpr (by rw [e2']; exact hnhi)
    have l1' : ((floorQ ((g.cells : Rat) * lo) : Int) : Rat) ≤ floorQ ((g.cells : Rat) * x g.joint) := by exact_mod_cast l1
    have l2' : ((floorQ ((g.cells : Rat) * x g.joint) : Int) : Rat) + 1 ≤ ceilQ ((g.cells : Rat) * hi) := by
      exact_mod_cast l2
    refine ⟨(lo, hi), hp, ?_, ?_⟩
    · show lo ≤ _
      by_contra hc
      have hc := not_le.mp hc
      have := mul_lt_mul_of_pos_left hc hn'
      linarith
    · show _ < hi
      by_contra hc
      have hc := not_lt.mp hc
      have := mul_le_mul_of_nonneg_left hc hn'.le
      linarith
  · rename_i hall
    split at hdp
    · rename_i hall2
      have hh := merge_one_cell hn' hall2 ⟨(lo, hi), hp, hlo, hhi⟩ h1 h2
      rcases List.mem_cons.mp hdp with rfl | hdp
      · exact hh.1
      · rcases List.mem_singleton.mp hdp with rfl
        exact hh.2
    · rcases List.mem_singleton.mp hdp with rfl
      exact inParts_cover.mpr ⟨(lo, hi), hp, cell_cover hn' hlo hhi h1.symm⟩

theorem exists_cell_point {n lo hi : Rat} {k : Int} (hn : 0 < n) (hlh : lo < hi)
    (h1 : floorQ (n * lo) ≤ k) (h2 : k < ceilQ (n * hi)) : ∃ a, lo ≤ a ∧ a < hi ∧ floorQ (n * a) = k := by
  have hk : (k : Rat) < n * hi := lt_ceilQ_iff.mp h2
  have hkn : (k : Rat) / n < hi := by rw [div_lt_iff₀ hn]; linarith
  by_cases hc : (k : Rat) / n ≤ lo
  · refine ⟨lo, le_rfl, hlh, ?_⟩
    apply le_antisymm h1
    apply floorQ_le_iff.mpr
    rw [div_le_iff₀ hn] at hc
    linarith
  · have hc := not_le.mp hc
    refine ⟨(k : Rat) / n, hc.le, hkn, ?_⟩
    rw [mul_div_cancel₀ _ hn.ne', floorQ_intCast]

theorem rparts_bounds {out : Flat} {d : String} : ∀ p ∈ rparts out d, 0 ≤ p.1 ∧ p.2 ≤ 1 ∧ p.1 < p.2 := by
  intro p hp
  obtain ⟨⟨q1, hq1, e1⟩, ⟨q2, hq2, e2⟩⟩ := merged_ends p hp
  obtain ⟨r1, -, rfl⟩ := List.mem_map.mp hq1
  obtain ⟨r2, -, rfl⟩ := List.mem_map.mp hq2
  exact ⟨e1 ▸ le_max_right _ _, e2 ▸ min_le_right _ _, merged_positive p hp⟩


/-- Cell `k` of a cover meets one of the covered parts. -/
theorem cover_cell_part {n : Rat} (hn : 0 < n) {ps : Parts} {k : Int} {p : Rat × Rat} (hp : p ∈ cover n ps)
    (h1 : floorQ (n * p.1) ≤ k) (h2 : k < ceilQ (n * p.2)) :
    ∃ r ∈ ps, floorQ (n * r.1) ≤ k ∧ k < ceilQ (n * r.2) := by
  obtain ⟨⟨q1, hq1, e1⟩, ⟨q2, hq2, e2⟩⟩ := merged_ends p hp
  obtain ⟨r1, -, rfl⟩ := List.mem_map.mp hq1
  obtain ⟨r2, -, rfl⟩ := List.mem_map.mp hq2
  have hn0 : n ≠ 0 := hn.ne'
  have a1 : n * p.1 = (floorQ (n * r1.1) : Int) := by rw [← e1]; field_simp
  have a2 : n * p.2 = (ceilQ (n * r2.2) : Int) := by rw [← e2]; field_simp
  have hk1 : p.1 ≤ (k : Rat) / n := by
    rw [le_div_iff₀ hn, mul_comm, a1]
    rw [a1, floorQ_intCast] at h1
    exact_mod_cast h1
  have hk2 : (k : Rat) / n < p.2 := by
    rw [div_lt_iff₀ hn, mul_comm, a2]
    rw [a2, ceilQ_intCast] at h2
    exact_mod_cast h2
  obtain ⟨r, hr, h3, h4⟩ := inParts_cover.mp (⟨p, hp, hk1, hk2⟩ : inParts (cover n ps) ((k : Rat) / n))
  refine ⟨r, hr, ?_, ?_⟩
  · have := (div_le_div_iff_of_pos_right hn).mp h3
    exact_mod_cast this
  · have := (div_lt_div_iff_of_pos_right hn).mp h4
    exact_mod_cast this


theorem split_lower {g : Regroup} (hs : g.split = true) (hn : 0 < g.cells) {out : Flat} {y : String → Rat}
    (hex : (g.pull out).2 = true) (hP : ∀ dp ∈ (g.pull out).1, inParts dp.2 (y dp.1)) :
    ∃ a b, inParts (rparts out g.major) a ∧ inParts (rparts out g.minor) b ∧
      ∀ x : String → Rat, x g.major = a → x g.minor = b → g.Links x y := by
  have hn' : (0 : Rat) < g.cells := by exact_mod_cast hn
  have hfl := floorQ_le ((g.cells : Rat) * y g.joint)
  have hfu := lt_floorQ_add_one ((g.cells : Rat) * y g.joint)
  have links (a b : Rat) (ha : floorQ ((g.cells : Rat) * a) = floorQ ((g.cells : Rat) * y g.joint))
      (hb : b = (g.cells : Rat) * y g.joint - floorQ ((g.cells : Rat) * y g.joint)) :
      ∀ x : String → Rat, x g.major = a → x g.minor = b → g.Links x y := by
    intro x h1 h2
    simp only [Regroup.Links, hs, ite_true, h1, h2]
    exact ⟨ha.symm, hb⟩
  unfold Regroup.pull at hex hP
  simp only [hs, ite_true] at hex hP
  split at hex
  · rename_i hb
    have hA := hP _ (by simp only [hb, ite_true]; exact List.mem_singleton_self _)
    obtain ⟨p, hp, h1, h2⟩ := inParts_cover.mp hA
    have l1 : floorQ ((g.cells : Rat) * p.1) ≤ floorQ ((g.cells : Rat) * y g.joint) :=
      floorQ_le_iff.mpr (by rw [div_le_iff₀ hn'] at h1; linarith)
    have l2 : floorQ ((g.cells : Rat) * y g.joint) < ceilQ ((g.cells : Rat) * p.2) :=
      floorQ_lt_iff.mpr (by rw [lt_div_iff₀ hn'] at h2; linarith)
    obtain ⟨a, ha1, ha2, ha3⟩ := exists_cell_point hn' (rparts_bounds p hp).2.2 l1 l2
    have hbm : rparts out g.minor = [(0, 1)] := beq_iff_eq.mp hb
    refine ⟨a, (g.cells : Rat) * y g.joint - floorQ ((g.cells : Rat) * y g.joint), ⟨_, hp, ha1, ha2⟩, ?_,
      links _ _ ha3 rfl⟩
    rw [hbm]
    exact ⟨(0, 1), List.mem_singleton_self _, by linarith, by linarith⟩
  · split at hex
    · simp at hex
    · rename_i hb hlen
      have hA := hP _ (by simp only [hb, hlen, ite_false]; exact List.mem_singleton_self _)
      rw [inParts_merged] at hA
      obtain ⟨q, hq, h1, h2⟩ := hA
      obtain ⟨k', hk', hq'⟩ := List.mem_flatMap.mp hq
      obtain ⟨⟨lo2, hi2⟩, hb2, rfl⟩ := List.mem_map.mp hq'
      obtain ⟨p, hp, hjk⟩ := List.mem_flatMap.mp hk'
      obtain ⟨j, hj, hjeq⟩ := List.mem_map.mp hjk
      have hj' := List.mem_range.mp hj
      obtain ⟨hlo0, hhi1, -⟩ := rparts_bounds _ hb2
      simp only at hlo0 hhi1 h1 h2
      rw [div_le_iff₀ hn'] at h1
      rw [lt_div_iff₀ hn'] at h2
      have hfk : floorQ ((g.cells : Rat) * y g.joint) = k' := by
        apply le_antisymm
        · exact Int.lt_add_one_iff.mp (floorQ_lt_iff.mpr (by push_cast; linarith))
        · exact floorQ_le_iff.mpr (by linarith)
      have l1 : floorQ ((g.cells : Rat) * p.1) ≤ k' := by omega
      have l2 : k' < ceilQ ((g.cells : Rat) * p.2) := by omega
      obtain ⟨r, hr, r1, r2⟩ := cover_cell_part hn' ‹p ∈ cover _ _› l1 l2
      obtain ⟨a, ha1, ha2, ha3⟩ := exists_cell_point hn' (rparts_bounds r hr).2.2 r1 r2
      refine ⟨a, (g.cells : Rat) * y g.joint - floorQ ((g.cells : Rat) * y g.joint), ⟨r, hr, ha1, ha2⟩,
        ⟨(lo2, hi2), hb2, ?_, ?_⟩, links _ _ (ha3.trans hfk.symm) rfl⟩
      · show lo2 ≤ _
        rw [hfk]; linarith
      · show _ < hi2
        rw [hfk]; linarith


theorem merge_two {n : Rat} (hn : 0 < n) {pm : Parts} {k : Int} {ya yb : Rat}
    (h1 : inParts [((k : Rat) / n, ((k : Rat) + 1) / n)] ya)
    (h2 : inParts (merged (pm.map fun x => (n * x.1 - k, n * x.2 - k))) yb) :
    floorQ (n * ya) = k ∧ ∃ c, inParts pm c ∧ n * c = k + yb := by
  obtain ⟨q, hq, hq1, hq2⟩ := h1
  rw [List.mem_singleton] at hq
  subst hq
  simp only at hq1 hq2
  rw [div_le_iff₀ hn] at hq1
  rw [lt_div_iff₀ hn] at hq2
  rw [inParts_merged] at h2
  obtain ⟨q, hq, h3, h4⟩ := h2
  obtain ⟨⟨lo, hi⟩, hp, rfl⟩ := List.mem_map.mp hq
  simp only at h3 h4
  refine ⟨?_, (k + yb) / n, ⟨(lo, hi), hp, ?_, ?_⟩, by field_simp⟩
  · apply le_antisymm
    · exact Int.lt_add_one_iff.mp (floorQ_lt_iff.mpr (by push_cast; linarith))
    · exact floorQ_le_iff.mpr (by linarith)
  · show lo ≤ _
    rw [le_div_iff₀ hn]; linarith
  · show _ < hi
    rw [div_lt_iff₀ hn]; linarith

theorem merge_lower {g : Regroup} (hs : g.split = false) (hn : 0 < g.cells) {out : Flat} {y : String → Rat}
    (hy : 0 ≤ y g.minor ∧ y g.minor < 1)
    (hex : (g.pull out).2 = true) (hP : ∀ dp ∈ (g.pull out).1, inParts dp.2 (y dp.1)) :
    ∃ c, inParts (rparts out g.joint) c ∧ ∀ x : String → Rat, x g.joint = c → g.Links x y := by
  have hn' : (0 : Rat) < g.cells := by exact_mod_cast hn
  have links (c : Rat) (hc : (g.cells : Rat) * c = floorQ ((g.cells : Rat) * y g.major) + y g.minor) :
      ∀ x : String → Rat, x g.joint = c → g.Links x y := by
    intro x h1
    have hf : floorQ ((g.cells : Rat) * c) = floorQ ((g.cells : Rat) * y g.major) := by
      rw [hc]
      apply le_antisymm
      · exact Int.lt_add_one_iff.mp (floorQ_lt_iff.mpr (by push_cast; linarith [hy.2]))
      · exact floorQ_le_iff.mpr (by linarith [hy.1])
    simp only [Regroup.Links, hs, Bool.false_eq_true, ite_false, h1]
    exact ⟨hf, by rw [hf, hc]; ring⟩
  unfold Regroup.pull at hex hP
  simp only [hs, Bool.false_eq_true, ite_false] at hex hP
  split at hex
  · rename_i hall
    have hA := hP _ (by simp only [hall, ite_true]; exact List.mem_singleton_self _)
    obtain ⟨⟨lo, hi⟩, hp, hlo, hhi⟩ := hA
    simp only at hlo hhi
    obtain ⟨e1, e2⟩ := Bool.and_eq_true _ _ |>.mp (List.all_eq_true.mp hall _ hp)
    have e1' : (floorQ ((g.cells : Rat) * lo) : Rat) = (g.cells : Rat) * lo := beq_iff_eq.mp e1
    have e2' : (ceilQ ((g.cells : Rat) * hi) : Rat) = (g.cells : Rat) * hi := beq_iff_eq.mp e2
    have hnlo : (g.cells : Rat) * lo ≤ (g.cells : Rat) * y g.major := mul_le_mul_of_nonneg_left hlo hn'.le
    have hnhi : (g.cells : Rat) * y g.major < (g.cells : Rat) * hi := mul_lt_mul_of_pos_left hhi hn'
    have l1 : floorQ ((g.cells : Rat) * lo) ≤ floorQ ((g.cells : Rat) * y g.major) :=
      floorQ_le_iff.mpr (by rw [e1']; exact hnlo)
    have l2 : floorQ ((g.cells : Rat) * y g.major) < ceilQ ((g.cells : Rat) * hi) :=
      floorQ_lt_iff.mpr (by rw [e2']; exact hnhi)
    have l1' : ((floorQ ((g.cells : Rat) * lo) : Int) : Rat) ≤ floorQ ((g.cells : Rat) * y g.major) := by
      exact_mod_cast l1
    have l2' : ((floorQ ((g.cells : Rat) * y g.major) : Int) : Rat) + 1 ≤ ceilQ ((g.cells : Rat) * hi) := by
      exact_mod_cast l2
    refine ⟨(floorQ ((g.cells : Rat) * y g.major) + y g.minor) / g.cells, ⟨(lo, hi), hp, ?_, ?_⟩,
      links _ (by field_simp)⟩
    · show lo ≤ _
      rw [le_div_iff₀ hn']; linarith [hy.1]
    · show _ < hi
      rw [div_lt_iff₀ hn']; linarith [hy.2]
  · rename_i hall0
    split at hex
    · rename_i hall
      have h1 := hP _ (by simp only [hall0, hall, ite_true]; exact List.mem_cons_self)
      have h2 := hP _ (by simp only [hall0, hall, ite_true]; exact List.mem_cons_of_mem _ (List.mem_singleton_self _))
      obtain ⟨hf, c, hc, hnc⟩ := merge_two hn' h1 h2
      exact ⟨c, hc, links c (by rw [hf]; exact hnc)⟩
    · simp at hex


/-- Equal cells of `n * t` cells are equal cells of `n` cells. -/
theorem coarse_cell {n : Rat} {t : Nat} (hn : 0 < n) (ht : 0 < t) {m a : Rat}
    (h : floorQ (n * t * m) = floorQ (n * t * a)) : floorQ (n * m) = floorQ (n * a) := by
  have key (v : Rat) : (floorQ (n * v) : Int) * t ≤ floorQ (n * t * v) ∧ floorQ (n * t * v) < (floorQ (n * v) + 1) * t := by
    have h1 := floorQ_le (n * v)
    have h2 := lt_floorQ_add_one (n * v)
    have htr : (0 : Rat) < t := by exact_mod_cast ht
    constructor
    · apply floorQ_le_iff.mpr
      push_cast
      calc (floorQ (n * v) : Rat) * t ≤ n * v * t := mul_le_mul_of_nonneg_right h1 htr.le
        _ = n * t * v := by ring
    · apply floorQ_lt_iff.mpr
      push_cast
      calc n * t * v = n * v * t := by ring
        _ < (floorQ (n * v) + 1) * t := mul_lt_mul_of_pos_right h2 htr
  obtain ⟨a1, a2⟩ := key m
  obtain ⟨b1, b2⟩ := key a
  rw [h] at a1 a2
  by_contra hne
  rcases lt_or_gt_of_ne hne with hlt | hlt
  · have : (floorQ (n * m) + 1) * (t : Int) ≤ floorQ (n * a) * t :=
      mul_le_mul_of_nonneg_right (by omega) (by omega)
    omega
  · have : (floorQ (n * a) + 1) * (t : Int) ≤ floorQ (n * m) * t :=
      mul_le_mul_of_nonneg_right (by omega) (by omega)
    omega


/-- A point in a part whose ends are cell ends has its whole cell in the part. -/
theorem aligned_cell_mem {n lo hi xj ya : Rat} (hn : 0 < n) (e1 : (floorQ (n * lo) : Rat) = n * lo)
    (e2 : (ceilQ (n * hi) : Rat) = n * hi) (hlo : lo ≤ xj) (hhi : xj < hi)
    (h : floorQ (n * xj) = floorQ (n * ya)) : lo ≤ ya ∧ ya < hi := by
  have hnlo : n * lo ≤ n * xj := mul_le_mul_of_nonneg_left hlo hn.le
  have hnhi : n * xj < n * hi := mul_lt_mul_of_pos_left hhi hn
  have l1 : floorQ (n * lo) ≤ floorQ (n * xj) := floorQ_le_iff.mpr (by rw [e1]; exact hnlo)
  have l2 : floorQ (n * xj) < ceilQ (n * hi) := floorQ_lt_iff.mpr (by rw [e2]; exact hnhi)
  have l1' : ((floorQ (n * lo) : Int) : Rat) ≤ floorQ (n * xj) := by exact_mod_cast l1
  have l2' : ((floorQ (n * xj) : Int) : Rat) + 1 ≤ ceilQ (n * hi) := by exact_mod_cast l2
  have ha1 := floorQ_le (n * ya)
  have ha2 := lt_floorQ_add_one (n * ya)
  rw [← h] at ha1 ha2
  constructor
  · by_contra hc
    have := mul_lt_mul_of_pos_left (not_le.mp hc) hn
    linarith
  · by_contra hc
    have := mul_le_mul_of_nonneg_left (not_lt.mp hc) hn.le
    linarith

theorem links_split {g : Regroup} (hs : g.split = true) {c : Nat} {x y : String → Rat} :
    ({ g with cells := c } : Regroup).Links x y ↔
      floorQ ((c : Rat) * y g.joint) = floorQ ((c : Rat) * x g.major) ∧
        x g.minor = (c : Rat) * y g.joint - floorQ ((c : Rat) * y g.joint) := by
  simp [Regroup.Links, hs]

theorem links_merge {g : Regroup} (hs : g.split = false) {c : Nat} {x y : String → Rat} :
    ({ g with cells := c } : Regroup).Links x y ↔
      floorQ ((c : Rat) * x g.joint) = floorQ ((c : Rat) * y g.major) ∧
        y g.minor = (c : Rat) * x g.joint - floorQ ((c : Rat) * x g.joint) := by
  simp [Regroup.Links, hs]

theorem scaled_upper {g : Regroup} {c : Nat} (hn : 0 < g.cells) (hc : g.cells ∣ c) (hc0 : 0 < c) {out : Flat}
    {x y : String → Rat} (hM : g.split = true → inParts (rparts out g.major) (x g.major))
    (hJ : g.split = false → inParts (rparts out g.joint) (x g.joint))
    (hL : ({ g with cells := c } : Regroup).Links x y) : ∀ dp ∈ (g.pullScaled out).1, inParts dp.2 (y dp.1) := by
  have hn' : (0 : Rat) < g.cells := by exact_mod_cast hn
  obtain ⟨t, rfl⟩ := hc
  have ht : 0 < t := Nat.pos_of_mul_pos_left hc0
  have hcast : ((g.cells * t : Nat) : Rat) = (g.cells : Rat) * t := by push_cast; ring
  intro dp hdp
  unfold Regroup.pullScaled at hdp
  cases hs : g.split
  · simp only [hs, Bool.false_eq_true, ite_false] at hdp
    obtain ⟨h1, -⟩ := (links_merge hs).mp hL
    rw [hcast] at h1
    have h1' := coarse_cell hn' ht h1
    obtain ⟨⟨lo, hi⟩, hp, hlo, hhi⟩ := hJ hs
    split at hdp
    · rename_i hall
      rcases List.mem_singleton.mp hdp with rfl
      obtain ⟨e1, e2⟩ := Bool.and_eq_true _ _ |>.mp (List.all_eq_true.mp hall _ hp)
      obtain ⟨b1, b2⟩ := aligned_cell_mem hn' (beq_iff_eq.mp e1) (beq_iff_eq.mp e2) hlo hhi h1'
      exact ⟨(lo, hi), hp, b1, b2⟩
    · rcases List.mem_singleton.mp hdp with rfl
      exact inParts_cover.mpr ⟨(lo, hi), hp, cell_cover hn' hlo hhi h1'.symm⟩
  · simp only [hs, ite_true] at hdp
    obtain ⟨h1, -⟩ := (links_split hs).mp hL
    rw [hcast] at h1
    have h1' := coarse_cell hn' ht h1
    obtain ⟨⟨lo, hi⟩, hp, hlo, hhi⟩ := hM hs
    rcases List.mem_singleton.mp (by simpa using hdp) with rfl
    exact inParts_cover.mpr ⟨(lo, hi), hp, cell_cover hn' hlo hhi h1'⟩


theorem scaled_split_lower {g : Regroup} {c : Nat} (hs : g.split = true) (hn : 0 < g.cells) (hc : g.cells ∣ c)
    (hc0 : 0 < c) {out : Flat} {y : String → Rat} (hex : (g.pullScaled out).2 = true)
    (hP : ∀ dp ∈ (g.pullScaled out).1, inParts dp.2 (y dp.1)) :
    ∃ a b, inParts (rparts out g.major) a ∧ inParts (rparts out g.minor) b ∧
      ∀ x : String → Rat, x g.major = a → x g.minor = b → ({ g with cells := c } : Regroup).Links x y := by
  have hn' : (0 : Rat) < g.cells := by exact_mod_cast hn
  obtain ⟨t, rfl⟩ := hc
  have hcast : ((g.cells * t : Nat) : Rat) = (g.cells : Rat) * t := by push_cast; ring
  have hN : (0 : Rat) < ((g.cells * t : Nat) : Rat) := by exact_mod_cast hc0
  unfold Regroup.pullScaled at hex hP
  simp only [hs, ite_true] at hex hP
  obtain ⟨hb, hall⟩ := Bool.and_eq_true _ _ |>.mp hex
  have hbm : rparts out g.minor = [(0, 1)] := beq_iff_eq.mp hb
  have hA := hP _ (List.mem_singleton_self _)
  obtain ⟨⟨lo, hi⟩, hp, h1, h2⟩ := inParts_cover.mp hA
  obtain ⟨e1, e2⟩ := Bool.and_eq_true _ _ |>.mp (List.all_eq_true.mp hall _ hp)
  have e1' : (floorQ ((g.cells : Rat) * lo) : Rat) = (g.cells : Rat) * lo := beq_iff_eq.mp e1
  have e2' : (ceilQ ((g.cells : Rat) * hi) : Rat) = (g.cells : Rat) * hi := beq_iff_eq.mp e2
  simp only [e1', e2'] at h1 h2
  rw [mul_div_cancel_left₀ _ hn'.ne'] at h1 h2
  set N : Rat := ((g.cells * t : Nat) : Rat) with hNdef
  set m := y g.joint
  have hJ1 := floorQ_le (N * m)
  have hJ2 := lt_floorQ_add_one (N * m)
  have hNlo : N * lo = ((t * floorQ ((g.cells : Rat) * lo) : Int) : Rat) := by
    rw [hcast]; push_cast; rw [e1']; ring
  have hle : t * floorQ ((g.cells : Rat) * lo) ≤ floorQ (N * m) :=
    floorQ_le_iff.mpr (by rw [← hNlo]; exact mul_le_mul_of_nonneg_left h1 hN.le)
  have hle' : N * lo ≤ floorQ (N * m) := by rw [hNlo]; exact_mod_cast hle
  refine ⟨(floorQ (N * m) : Rat) / N, N * m - floorQ (N * m), ⟨(lo, hi), hp, ?_, ?_⟩, ?_, ?_⟩
  · show lo ≤ _
    rw [le_div_iff₀ hN]; linarith
  · show _ < hi
    rw [div_lt_iff₀ hN]
    nlinarith
  · rw [hbm]
    exact ⟨(0, 1), List.mem_singleton_self _, by linarith, by linarith⟩
  · intro x hx1 hx2
    rw [links_split hs]
    refine ⟨?_, by rw [hx2]⟩
    rw [hx1, mul_div_cancel₀ _ hN.ne', floorQ_intCast]


theorem scaled_merge_lower {g : Regroup} {c : Nat} (hs : g.split = false) (hn : 0 < g.cells) (hc : g.cells ∣ c)
    (hc0 : 0 < c) {out : Flat} {y : String → Rat} (hy : 0 ≤ y g.minor ∧ y g.minor < 1)
    (hex : (g.pullScaled out).2 = true) (hP : ∀ dp ∈ (g.pullScaled out).1, inParts dp.2 (y dp.1)) :
    ∃ cc, inParts (rparts out g.joint) cc ∧
      ∀ x : String → Rat, x g.joint = cc → ({ g with cells := c } : Regroup).Links x y := by
  have hn' : (0 : Rat) < g.cells := by exact_mod_cast hn
  obtain ⟨t, rfl⟩ := hc
  have hcast : ((g.cells * t : Nat) : Rat) = (g.cells : Rat) * t := by push_cast; ring
  have hN : (0 : Rat) < ((g.cells * t : Nat) : Rat) := by exact_mod_cast hc0
  unfold Regroup.pullScaled at hex hP
  simp only [hs, Bool.false_eq_true, ite_false] at hex hP
  split at hex
  · rename_i hall
    have hA := hP _ (by simp only [hall, ite_true]; exact List.mem_singleton_self _)
    obtain ⟨⟨lo, hi⟩, hp, hlo, hhi⟩ := hA
    simp only at hlo hhi
    obtain ⟨e1, e2⟩ := Bool.and_eq_true _ _ |>.mp (List.all_eq_true.mp hall _ hp)
    have e1' : (floorQ ((g.cells : Rat) * lo) : Rat) = (g.cells : Rat) * lo := beq_iff_eq.mp e1
    have e2' : (ceilQ ((g.cells : Rat) * hi) : Rat) = (g.cells : Rat) * hi := beq_iff_eq.mp e2
    set N : Rat := ((g.cells * t : Nat) : Rat) with hNdef
    set ya := y g.major
    have hJ1 := floorQ_le (N * ya)
    have hJ2 := lt_floorQ_add_one (N * ya)
    have hNlo : N * lo = ((t * floorQ ((g.cells : Rat) * lo) : Int) : Rat) := by
      rw [hcast]; push_cast; rw [e1']; ring
    have hNhi : N * hi = ((t * ceilQ ((g.cells : Rat) * hi) : Int) : Rat) := by
      rw [hcast]; push_cast; rw [e2']; ring
    have hle : t * floorQ ((g.cells : Rat) * lo) ≤ floorQ (N * ya) :=
      floorQ_le_iff.mpr (by rw [← hNlo]; exact mul_le_mul_of_nonneg_left hlo hN.le)
    have hlt : floorQ (N * ya) < t * ceilQ ((g.cells : Rat) * hi) :=
      floorQ_lt_iff.mpr (by rw [← hNhi]; exact mul_lt_mul_of_pos_left hhi hN)
    have hle' : N * lo ≤ floorQ (N * ya) := by rw [hNlo]; exact_mod_cast hle
    have hlt' : ((floorQ (N * ya) : Int) : Rat) + 1 ≤ N * hi := by rw [hNhi]; exact_mod_cast hlt
    have hnc : N * ((floorQ (N * ya) + y g.minor) / N) = floorQ (N * ya) + y g.minor :=
      mul_div_cancel₀ _ hN.ne'
    refine ⟨(floorQ (N * ya) + y g.minor) / N, ⟨(lo, hi), hp, ?_, ?_⟩, ?_⟩
    · show lo ≤ _
      rw [le_div_iff₀ hN]; linarith [hy.1]
    · show _ < hi
      rw [div_lt_iff₀ hN]; linarith [hy.2]
    · intro x hx
      have hf : floorQ (N * x g.joint) = floorQ (N * ya) := by
        rw [hx, hnc]
        apply le_antisymm
        · exact Int.lt_add_one_iff.mp (floorQ_lt_iff.mpr (by push_cast; linarith [hy.2]))
        · exact floorQ_le_iff.mpr (by linarith [hy.1])
      rw [links_merge hs]
      exact ⟨hf, by rw [hf, hx, hnc]; ring⟩
  · simp at hex


theorem regroup_cells_eq {g : Regroup} {c : Nat} (h : c = g.cells) : ({ g with cells := c } : Regroup) = g := by
  subst h; rfl

/-- `Regroup.read` at `c` cells: the pull's parts hold every input point an output point reads. -/
theorem read_upper {g : Regroup} {c : Nat} (hn : 0 < g.cells) (hc : g.cells ∣ c) (hc0 : 0 < c)
    (hcs : g.scaled = false → c = g.cells) {out : Flat} {x y : String → Rat}
    (hM : g.split = true → inParts (rparts out g.major) (x g.major) ∧ inParts (rparts out g.minor) (x g.minor))
    (hJ : g.split = false → inParts (rparts out g.joint) (x g.joint))
    (hL : ({ g with cells := c } : Regroup).Links x y) : ∀ dp ∈ (g.read out).1, inParts dp.2 (y dp.1) := by
  unfold Regroup.read
  by_cases hsc : g.scaled = true
  · simp only [hsc, ite_true]
    exact scaled_upper hn hc hc0 (fun h => (hM h).1) hJ hL
  · have hsf : g.scaled = false := by simpa using hsc
    rw [regroup_cells_eq (hcs hsf)] at hL
    simp only [hsc]
    cases hs : g.split
    · exact merge_upper hs hn (hJ hs) hL
    · exact split_upper hs hn (hM hs).1 (hM hs).2 hL

theorem read_split_lower {g : Regroup} {c : Nat} (hs : g.split = true) (hn : 0 < g.cells) (hc : g.cells ∣ c)
    (hc0 : 0 < c) (hcs : g.scaled = false → c = g.cells) {out : Flat} {y : String → Rat}
    (hex : (g.read out).2 = true) (hP : ∀ dp ∈ (g.read out).1, inParts dp.2 (y dp.1)) :
    ∃ a b, inParts (rparts out g.major) a ∧ inParts (rparts out g.minor) b ∧
      ∀ x : String → Rat, x g.major = a → x g.minor = b → ({ g with cells := c } : Regroup).Links x y := by
  unfold Regroup.read at hex hP
  by_cases hsc : g.scaled = true
  · simp only [hsc, ite_true] at hex hP
    exact scaled_split_lower hs hn hc hc0 hex hP
  · have hsf : g.scaled = false := by simpa using hsc
    rw [regroup_cells_eq (hcs hsf)]
    simp only [hsc] at hex hP
    exact split_lower hs hn hex hP

theorem read_merge_lower {g : Regroup} {c : Nat} (hs : g.split = false) (hn : 0 < g.cells) (hc : g.cells ∣ c)
    (hc0 : 0 < c) (hcs : g.scaled = false → c = g.cells) {out : Flat} {y : String → Rat}
    (hy : 0 ≤ y g.minor ∧ y g.minor < 1) (hex : (g.read out).2 = true)
    (hP : ∀ dp ∈ (g.read out).1, inParts dp.2 (y dp.1)) :
    ∃ cc, inParts (rparts out g.joint) cc ∧
      ∀ x : String → Rat, x g.joint = cc → ({ g with cells := c } : Regroup).Links x y := by
  unfold Regroup.read at hex hP
  by_cases hsc : g.scaled = true
  · simp only [hsc, ite_true] at hex hP
    exact scaled_merge_lower hs hn hc hc0 hy hex hP
  · have hsf : g.scaled = false := by simpa using hsc
    rw [regroup_cells_eq (hcs hsf)]
    simp only [hsc] at hex hP
    exact merge_lower hs hn hy hex hP

/-- A split regroup's output point (in range) reads an input point (in range). -/
theorem split_exists {g : Regroup} {c : Nat} (hs : g.split = true) (hn : 0 < c) {x : String → Rat}
    (ha : 0 ≤ x g.major ∧ x g.major < 1) (hb : 0 ≤ x g.minor ∧ x g.minor < 1) :
    ∃ m : Rat, (0 ≤ m ∧ m < 1) ∧ ∀ y : String → Rat, y g.joint = m → ({ g with cells := c } : Regroup).Links x y := by
  have hN : (0 : Rat) < c := by exact_mod_cast hn
  have h1 := floorQ_le ((c : Rat) * x g.major)
  have h0 : (0 : Int) ≤ floorQ ((c : Rat) * x g.major) := floorQ_le_iff.mpr (by push_cast; nlinarith [ha.1])
  have h2 : floorQ ((c : Rat) * x g.major) < c := floorQ_lt_iff.mpr (by push_cast; nlinarith [ha.2])
  have h2' : ((floorQ ((c : Rat) * x g.major) : Int) : Rat) + 1 ≤ c := by exact_mod_cast h2
  have h0' : (0 : Rat) ≤ floorQ ((c : Rat) * x g.major) := by exact_mod_cast h0
  have hnc : (c : Rat) * ((floorQ ((c : Rat) * x g.major) + x g.minor) / c) =
      floorQ ((c : Rat) * x g.major) + x g.minor := mul_div_cancel₀ _ hN.ne'
  refine ⟨(floorQ ((c : Rat) * x g.major) + x g.minor) / c, ⟨?_, ?_⟩, ?_⟩
  · exact div_nonneg (by linarith [hb.1]) hN.le
  · rw [div_lt_iff₀ hN]; linarith [hb.2]
  · intro y hy
    have hf : floorQ ((c : Rat) * y g.joint) = floorQ ((c : Rat) * x g.major) := by
      rw [hy, hnc]
      apply le_antisymm
      · exact Int.lt_add_one_iff.mp (floorQ_lt_iff.mpr (by push_cast; linarith [hb.2]))
      · exact floorQ_le_iff.mpr (by linarith [hb.1])
    rw [links_split hs]
    exact ⟨hf, by rw [hf, hy, hnc]; ring⟩

/-- A merge regroup's output point (in range) reads an input point (in range). -/
theorem merge_exists {g : Regroup} {c : Nat} (hs : g.split = false) (hn : 0 < c) {x : String → Rat}
    (hj : 0 ≤ x g.joint ∧ x g.joint < 1) :
    ∃ a b : Rat, (0 ≤ a ∧ a < 1) ∧ (0 ≤ b ∧ b < 1) ∧
      ∀ y : String → Rat, y g.major = a → y g.minor = b → ({ g with cells := c } : Regroup).Links x y := by
  have hN : (0 : Rat) < c := by exact_mod_cast hn
  have h1 := floorQ_le ((c : Rat) * x g.joint)
  have h2 := lt_floorQ_add_one ((c : Rat) * x g.joint)
  have h0 : (0 : Int) ≤ floorQ ((c : Rat) * x g.joint) := floorQ_le_iff.mpr (by push_cast; nlinarith [hj.1])
  have h0' : (0 : Rat) ≤ floorQ ((c : Rat) * x g.joint) := by exact_mod_cast h0
  have hnc : (c : Rat) * ((floorQ ((c : Rat) * x g.joint) : Rat) / c) = floorQ ((c : Rat) * x g.joint) :=
    mul_div_cancel₀ _ hN.ne'
  refine ⟨(floorQ ((c : Rat) * x g.joint) : Rat) / c, (c : Rat) * x g.joint - floorQ ((c : Rat) * x g.joint),
    ⟨div_nonneg h0' hN.le, ?_⟩, ⟨by linarith, by linarith⟩, ?_⟩
  · rw [div_lt_iff₀ hN]; nlinarith [hj.2]
  · intro y ha hb
    rw [links_merge hs, ha, hb, hnc, floorQ_intCast]
    exact ⟨rfl, rfl⟩

end TensorEngine.Core.Reads
