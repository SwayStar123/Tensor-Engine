/- Soundness of the verified core's scales (`TensorEngine/Core/Scale.lean`): the value of a scale on a ray of growth
   rates (`sval`), and what `le`, `violation`, `max`, `min`, `add`, `neg`, `smul` and `sub` compute about it. Where
   `le` answers it is exact both ways: `true` means at most on every nonnegative ray, `false` exhibits one where it
   fails. It can fail to answer (`propose` is untrusted), on well-formed scales only through its search (`le_error`). -/
import Mathlib.Data.Rat.BigOperators
import TensorEngine.Core.Scale
import TensorEngine.Proofs.RuleCheck.Exp

namespace TensorEngine.Core.Scale

open TensorEngine.Rules TensorEngine.Rules.Exp

variable (A : Finset String) (r : String → ℝ)

/-- The min over a group of its monomials' exponents along `r` (0 for no monomial, which `wf` excludes). -/
noncomputable def gval : List Exp → ℝ
  | [] => 0
  | [m] => val A r m
  | m :: n :: g => Min.min (val A r m) (gval (n :: g))

/-- The exponent of a scale along the rates `r` over the axes `A`: the max over groups of `gval`. -/
noncomputable def sval : Scale → ℝ
  | [] => 0
  | [g] => gval A r g
  | g :: h :: s => Max.max (gval A r g) (sval (h :: s))

variable {A r}

theorem gval_le {g : List Exp} {m : Exp} (hm : m ∈ g) : gval A r g ≤ val A r m := by
  induction g with
  | nil => simp at hm
  | cons n g ih =>
    cases g with
    | nil =>
      simp only [List.mem_singleton] at hm
      subst m
      exact le_rfl
    | cons k g =>
      rw [gval]
      rcases List.mem_cons.mp hm with rfl | hm
      · exact min_le_left _ _
      · exact (min_le_right _ _).trans (ih hm)

theorem exists_gval_eq {g : List Exp} (hg : g ≠ []) : ∃ m ∈ g, gval A r g = val A r m := by
  induction g with
  | nil => exact (hg rfl).elim
  | cons n g ih =>
    cases g with
    | nil => exact ⟨n, by simp, rfl⟩
    | cons k g =>
      rw [gval]
      rcases le_total (val A r n) (gval A r (k :: g)) with h | h
      · exact ⟨n, by simp, min_eq_left h⟩
      · obtain ⟨m, hm, he⟩ := ih (by simp)
        exact ⟨m, List.mem_cons_of_mem _ hm, (min_eq_right h).trans he⟩

theorem le_sval {s : Scale} {g : List Exp} (hg : g ∈ s) : gval A r g ≤ sval A r s := by
  induction s with
  | nil => simp at hg
  | cons h s ih =>
    cases s with
    | nil =>
      simp only [List.mem_singleton] at hg
      subst g
      exact le_rfl
    | cons k s =>
      rw [sval]
      rcases List.mem_cons.mp hg with rfl | hg
      · exact le_max_left _ _
      · exact (ih hg).trans (le_max_right _ _)

theorem exists_sval_eq {s : Scale} (hs : s ≠ []) : ∃ g ∈ s, sval A r s = gval A r g := by
  induction s with
  | nil => exact (hs rfl).elim
  | cons h s ih =>
    cases s with
    | nil => exact ⟨h, by simp, rfl⟩
    | cons k s =>
      rw [sval]
      rcases le_total (sval A r (k :: s)) (gval A r h) with hle | hle
      · exact ⟨h, by simp, max_eq_left hle⟩
      · obtain ⟨g, hg, he⟩ := ih (by simp)
        exact ⟨g, List.mem_cons_of_mem _ hg, (max_eq_right hle).trans he⟩

private theorem get_of_all {e : Exp} {P : Rat → Prop} (h0 : P 0)
    (h : ∀ p ∈ e, P p.2) (a : String) : P (e.get a) := by
  induction e with
  | nil => exact h0
  | cons p e ih =>
    rw [get_cons]
    split
    · exact h p (by simp)
    · exact ih (fun q hq => h q (List.mem_cons_of_mem _ hq))

private theorem val_fold_combo (terms : List (Exp × Rat)) (acc : Exp) :
    val A r (terms.foldl (fun acc (row, k) => Exp.add acc (Exp.smul k row)) acc) =
      val A r acc + (terms.map fun (row, k) => (k : ℝ) * val A r row).sum := by
  induction terms generalizing acc with
  | nil => simp
  | cons t terms ih =>
    rcases t with ⟨row, k⟩
    simp [ih, add_assoc]

private theorem weighted_rows_pos {rows : List Exp} {y : List Rat}
    (hlen : y.length = rows.length) (hnn : ∀ k ∈ y, 0 ≤ k)
    (hpos : ∃ k ∈ y, 0 < k) (hrows : ∀ row ∈ rows, 0 < val A r row) :
    0 < ((rows.zip y).map fun (row, k) => (k : ℝ) * val A r row).sum := by
  induction rows generalizing y with
  | nil =>
    have : y = [] := by simpa using hlen
    subst y
    simp at hpos
  | cons row rows ih =>
    cases y with
    | nil => simp at hlen
    | cons k y =>
      have hlen' : y.length = rows.length := by simpa using hlen
      have hk : (0 : ℝ) ≤ k := by exact_mod_cast hnn k (by simp)
      have hrow := hrows row (by simp)
      have htail : ∀ row ∈ rows, 0 < val A r row :=
        fun row hm => hrows row (List.mem_cons_of_mem _ hm)
      simp only [List.zip_cons_cons, List.map_cons, List.sum_cons]
      obtain ⟨j, hj, hj'⟩ := hpos
      rcases List.mem_cons.mp hj with rfl | hj
      · apply add_pos_of_pos_of_nonneg (mul_pos (by exact_mod_cast hj') hrow)
        apply List.sum_nonneg
        intro v hv
        obtain ⟨⟨m, j⟩, hmem, rfl⟩ := List.mem_map.mp hv
        obtain ⟨hm, hj⟩ := List.of_mem_zip hmem
        exact mul_nonneg (by exact_mod_cast hnn j (List.mem_cons_of_mem _ hj)) (htail m hm).le
      · exact add_pos_of_nonneg_of_pos (mul_nonneg hk hrow.le)
          (ih hlen' (fun j hm => hnn j (List.mem_cons_of_mem _ hm)) ⟨j, hj, hj'⟩ htail)

/-- A certificate refutes every nonnegative ray positive on all rows. -/
theorem certifies_sound {rows : List Exp} {y : List Rat} (h : certifies rows y = true) (hr : ∀ a, 0 ≤ r a) :
    ¬ ∀ row ∈ rows, 0 < val A r row := by
  simp only [certifies, Bool.and_eq_true, beq_iff_eq, List.all_eq_true,
    List.any_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨hlen, hnn⟩, hpos⟩, hcombo⟩ := h
  intro hrows
  have hval : val A r (combo rows y) ≤ 0 := by
    unfold val
    refine Finset.sum_nonpos fun a _ => mul_nonpos_of_nonpos_of_nonneg ?_ (hr a)
    exact_mod_cast get_of_all (P := fun k => k ≤ 0) le_rfl hcombo a
  have hp := weighted_rows_pos (A := A) (r := r) hlen hnn hpos hrows
  rw [combo, val_fold_combo, val_one, zero_add] at hval
  exact (not_lt_of_ge hval) hp

private theorem firstSome_none {α : Type} {k : α → Except String (Option Ray)}
    {xs : List α} (h : firstSome k xs = .ok none) : ∀ a ∈ xs, k a = .ok none := by
  induction xs with
  | nil => simp
  | cons a xs ih =>
    rw [firstSome] at h
    cases ha : k a with
    | error err => simp [ha] at h
    | ok o =>
      cases o with
      | some w => simp [ha] at h
      | none =>
        rw [ha] at h
        intro x hx
        rcases List.mem_cons.mp hx with rfl | hx
        · exact ha
        · exact ih h x hx

/-- `search` answering no ray refutes every nonnegative ray positive on `rows` where `min F` exceeds each group's min
    (through a monomial of the group below every monomial of `F`). -/
theorem search_none {F : List Exp} {Hs : List (List Exp)} {rows : List Exp}
    (h : search F Hs rows = .ok none) (hr : ∀ a, 0 ≤ r a) :
    ¬ ((∀ row ∈ rows, 0 < val A r row) ∧ ∀ H ∈ Hs, ∃ h ∈ H, ∀ m ∈ F, val A r h < val A r m) := by
  induction Hs generalizing rows with
  | nil =>
    rw [search] at h
    cases hp : propose rows with
    | none => simp [hp] at h
    | some ans =>
      cases ans with
      | ray w => simp [hp] at h
      | cert y =>
        by_cases hc : certifies rows y = true
        · exact fun hv => certifies_sound hc hr hv.1
        · simp [hp, hc] at h
  | cons H Hs ih =>
    rw [search] at h
    let pruned := match propose rows with
      | some (.cert y) => certifies rows y
      | _ => false
    change (if pruned then (Except.ok none : Except String (Option Ray)) else _) = .ok none at h
    by_cases hpruned : pruned = true
    · unfold pruned at hpruned
      cases hp : propose rows with
      | none => simp [hp] at hpruned
      | some ans =>
        cases ans with
        | ray w => simp [hp] at hpruned
        | cert y =>
          have hc : certifies rows y = true := by simpa [hp] using hpruned
          exact fun hv => certifies_sound hc hr hv.1
    · rw [ite_eq_right hpruned] at h
      intro ⟨hrows, hgroups⟩
      obtain ⟨a, ha, hbelow⟩ := hgroups H (by simp)
      have hkeep : a ∈ H.filter (fun h => !F.any (Exp.le · h)) := by
        refine List.mem_filter.mpr ⟨ha, ?_⟩
        simp only [Bool.not_eq_true', Bool.eq_false_iff]
        intro hany
        obtain ⟨m, hm, hle⟩ := List.any_eq_true.mp hany
        exact (not_le_of_gt (hbelow m hm)) (val_mono A r hr ((Exp.le_true_iff m a).mp hle))
      apply ih (firstSome_none h a hkeep)
      refine ⟨?_, fun G hG => hgroups G (List.mem_cons_of_mem _ hG)⟩
      intro row hrow
      rcases List.mem_append.mp hrow with hrow | hrow
      · exact hrows row hrow
      · obtain ⟨m, hm, rfl⟩ := List.mem_map.mp hrow
        rw [val_sub]
        exact sub_pos.mpr (hbelow m hm)

private theorem violation_wf {f g : Scale} {o : Option Ray} (h : violation f g = .ok o) :
    f.wf = true ∧ g.wf = true := by
  cases hf : f.wf <;> cases hg : g.wf <;>
    simp_all [violation, Bind.bind, Except.bind]

private theorem wf_iff {s : Scale} : s.wf = true ↔ s ≠ [] ∧ ∀ g ∈ s, g ≠ [] := by
  simp [wf, List.all_eq_true, List.isEmpty_eq_false_iff]

private theorem violation_none_search {f g : Scale} (h : violation f g = .ok none) :
    firstSome (fun F => search F g []) f = .ok none := by
  obtain ⟨hf, hg⟩ := violation_wf h
  simp only [violation, hf, hg, Bool.and_self, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
  cases hs : firstSome (fun F => search F g []) f with
  | error err => simp [hs, Bind.bind, Except.bind] at h
  | ok o =>
    cases o with
    | none => rfl
    | some w =>
      simp only [hs, Bind.bind, Except.bind] at h
      split at h <;> cases h

private theorem violation_some_checked {f g : Scale} {w : Ray} (h : violation f g = .ok (some w)) :
    w.all (0 ≤ ·.2) = true ∧ atOn (Exp.sortAxes (f.axes ++ g.axes)) w g <
      atOn (Exp.sortAxes (f.axes ++ g.axes)) w f := by
  obtain ⟨hf, hg⟩ := violation_wf h
  simp only [violation, hf, hg, Bool.and_self, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
  cases hs : firstSome (fun F => search F g []) f with
  | error err => simp [hs, Bind.bind, Except.bind] at h
  | ok o =>
    cases o with
    | none => simp [hs, Bind.bind, Except.bind, Pure.pure, Except.pure] at h
    | some v =>
      simp only [hs, Bind.bind, Except.bind] at h
      split at h
      · rename_i hcheck
        cases h
        simpa using hcheck
      · cases h

private theorem le_answer {f g : Scale} {b : Bool} (h : le f g = .ok b) :
    ∃ o, violation f g = .ok o ∧ o.isNone = b := by
  unfold le at h
  cases hv : violation f g with
  | error err => simp [hv, Except.map] at h
  | ok o => exact ⟨o, rfl, Except.ok.inj (by simpa only [hv, Except.map] using h)⟩

private theorem nodup_eraseDups {α : Type} [BEq α] [LawfulBEq α] :
    ∀ l : List α, l.eraseDups.Nodup
  | [] => by simp
  | a :: l => by
    rw [List.eraseDups_cons, List.nodup_cons]
    refine ⟨by simp [List.mem_eraseDups], nodup_eraseDups _⟩
termination_by l => l.length
decreasing_by exact Nat.lt_succ_of_le (List.length_filter_le ..)

private theorem nodup_sortAxes (L : List String) : (Exp.sortAxes L).Nodup :=
  (perm_isort L.eraseDups).nodup_iff.mpr (nodup_eraseDups L)

private theorem cast_dotOn {L : List String} {w : Ray} {m : Exp}
    (hn : L.Nodup) (hA : ∀ a ∈ L, a ∈ A) (hm : ∀ a ∈ m.axes, a ∈ L) :
    (dotOn L w m : ℝ) = val A (fun a => (w.get a : ℝ)) m := by
  rw [dotOn, val, ← List.sum_toFinset _ hn]
  simp only [Rat.cast_sum, Rat.cast_mul]
  refine Finset.sum_subset (fun a ha => hA a (List.mem_toFinset.mp ha)) ?_
  intro a _ ha
  have haz : m.get a = 0 := get_eq_zero_of_not_mem _ _ fun h => ha (List.mem_toFinset.mpr (hm a h))
  simp [haz]

private theorem cast_minOn {L : List String} {w : Ray} {g : List Exp}
    (hd : ∀ m ∈ g, (dotOn L w m : ℝ) = val A (fun a => (w.get a : ℝ)) m) :
    (minOn L w g : ℝ) = gval A (fun a => (w.get a : ℝ)) g := by
  induction g with
  | nil => simp [minOn, gval]
  | cons m g ih =>
    cases g with
    | nil => exact hd m (by simp)
    | cons n g =>
      rw [minOn, gval, Rat.cast_min, hd m (by simp)]
      rw [ih (fun k hk => hd k (List.mem_cons_of_mem _ hk))]

private theorem cast_atOn {L : List String} {w : Ray} {s : Scale}
    (hd : ∀ g ∈ s, ∀ m ∈ g, (dotOn L w m : ℝ) = val A (fun a => (w.get a : ℝ)) m) :
    (atOn L w s : ℝ) = sval A (fun a => (w.get a : ℝ)) s := by
  induction s with
  | nil => simp [atOn, sval]
  | cons g s ih =>
    cases s with
    | nil => exact cast_minOn (hd g (by simp))
    | cons h s =>
      rw [atOn, sval, Rat.cast_max, cast_minOn (hd g (by simp))]
      rw [ih (fun k hk => hd k (List.mem_cons_of_mem _ hk))]

private theorem mem_axes_of_mem {s : Scale} {g : List Exp} {m : Exp}
    (hg : g ∈ s) (hm : m ∈ g) {a : String} (ha : a ∈ m.axes) : a ∈ s.axes := by
  exact (mem_sortAxes _ _).mpr (List.mem_flatMap.mpr ⟨g, hg, List.mem_flatMap.mpr ⟨m, hm, ha⟩⟩)

/-- `violation` answering no ray: `f ≤ g` on every nonnegative ray, over any axes. -/
theorem violation_none {f g : Scale} (h : violation f g = .ok none) (hr : ∀ a, 0 ≤ r a) :
    sval A r f ≤ sval A r g := by
  obtain ⟨hf, hg⟩ := violation_wf h
  by_contra! hlt
  obtain ⟨F, hF, he⟩ := exists_sval_eq (A := A) (r := r) (wf_iff.mp hf).1
  have hs := firstSome_none (violation_none_search h) F hF
  apply search_none hs hr
  refine ⟨by simp, ?_⟩
  intro H hH
  obtain ⟨m, hm, hmval⟩ := exists_gval_eq (A := A) (r := r) ((wf_iff.mp hg).2 H hH)
  refine ⟨m, hm, fun n hn => ?_⟩
  rw [← hmval]
  exact (le_sval hH).trans_lt (hlt.trans_le (he.le.trans (gval_le hn)))

/-- `violation` answering a ray `w`: nonnegative, on the scales' axes, and `f > g` on it, over any axes containing
    theirs. -/
theorem violation_some {f g : Scale} {w : Ray} (h : violation f g = .ok (some w))
    (hA : ∀ a ∈ f.axes ++ g.axes, a ∈ A) :
    (∀ a, 0 ≤ (w.get a : ℝ)) ∧ sval A (fun a => (w.get a : ℝ)) g < sval A (fun a => (w.get a : ℝ)) f := by
  obtain ⟨hw, hlt⟩ := violation_some_checked h
  simp only [List.all_eq_true, decide_eq_true_eq] at hw
  refine ⟨?_, ?_⟩
  · intro a
    exact_mod_cast get_of_all (P := fun k => 0 ≤ k) le_rfl hw a
  let L := Exp.sortAxes (f.axes ++ g.axes)
  have hd {s : Scale} (hs : ∀ a ∈ s.axes, a ∈ f.axes ++ g.axes) :
      (atOn L w s : ℝ) = sval A (fun a => (w.get a : ℝ)) s := by
    apply cast_atOn
    intro G hG m hm
    apply cast_dotOn (nodup_sortAxes _)
    · exact fun a ha => hA a ((mem_sortAxes _ _).mp ha)
    · exact fun a ha => (mem_sortAxes _ _).mpr (hs a (mem_axes_of_mem hG hm ha))
  rw [← hd (fun _ ha => List.mem_append_right _ ha), ← hd (fun _ ha => List.mem_append_left _ ha)]
  exact_mod_cast hlt

/-- `le f g = true`: `f ≤ g` on every nonnegative ray, over any axes. -/
theorem le_true {f g : Scale} (h : le f g = .ok true) (hr : ∀ a, 0 ≤ r a) : sval A r f ≤ sval A r g := by
  obtain ⟨o, ho, hb⟩ := le_answer h
  cases o with
  | none => exact violation_none ho hr
  | some w => cases hb

/-- `le f g = false`: a nonnegative ray, rational, on which `f > g`, over any axes containing theirs. -/
theorem le_false {f g : Scale} (h : le f g = .ok false) (hA : ∀ a ∈ f.axes ++ g.axes, a ∈ A) :
    ∃ w : Ray, (∀ a, 0 ≤ (w.get a : ℝ)) ∧ sval A (fun a => (w.get a : ℝ)) g < sval A (fun a => (w.get a : ℝ)) f := by
  obtain ⟨o, ho, hb⟩ := le_answer h
  cases o with
  | none => cases hb
  | some w => exact ⟨w, violation_some ho hA⟩

private theorem firstSome_error {α : Type} {k : α → Except String (Option Ray)}
    {xs : List α} {e : String} (h : firstSome k xs = .error e) : ∃ a ∈ xs, k a = .error e := by
  induction xs with
  | nil => simp [firstSome] at h
  | cons a xs ih =>
    rw [firstSome] at h
    cases ha : k a with
    | error err =>
      have he : err = e := by simpa [ha] using h
      exact ⟨a, by simp, ha.trans (congrArg Except.error he)⟩
    | ok o =>
      cases o with
      | some w => simp [ha] at h
      | none =>
        rw [ha] at h
        obtain ⟨x, hx, hk⟩ := ih h
        exact ⟨x, List.mem_cons_of_mem _ hx, hk⟩

private theorem search_error {F : List Exp} {Hs : List (List Exp)} {rows : List Exp} {e : String}
    (h : search F Hs rows = .error e) :
    e = "a certificate failed its check" ∨ e = "the ray search found neither a ray nor a certificate" := by
  induction Hs generalizing rows with
  | nil =>
    rw [search] at h
    cases hp : propose rows with
    | none => exact Or.inr (by simpa [hp, eq_comm] using h)
    | some ans =>
      cases ans with
      | ray w => simp [hp] at h
      | cert y =>
        by_cases hc : certifies rows y = true
        · simp [hp, hc] at h
        · exact Or.inl (by simpa [hp, hc, eq_comm] using h)
  | cons H Hs ih =>
    rw [search] at h
    let pruned := match propose rows with
      | some (.cert y) => certifies rows y
      | _ => false
    change (if pruned then (Except.ok none : Except String (Option Ray)) else _) = .error e at h
    by_cases hpruned : pruned = true
    · simp [hpruned] at h
    · rw [ite_eq_right hpruned] at h
      obtain ⟨a, _, ha⟩ := firstSome_error h
      exact ih ha

/-- On well-formed scales `le` fails to answer only when its search does: no ray or certificate, or one failing its
    check. -/
theorem le_error {f g : Scale} {e : String} (hf : f.wf = true) (hg : g.wf = true) (h : le f g = .error e) :
    e ∈ ["a certificate failed its check", "the ray search found neither a ray nor a certificate",
      "a ray failed its check"] := by
  unfold le at h
  cases hv : violation f g with
  | ok o => simp [hv, Except.map] at h
  | error err =>
    have he : err = e := by simpa [hv, Except.map] using h
    subst err
    simp only [violation, hf, hg, Bool.and_self, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hv
    cases hs : firstSome (fun F => search F g []) f with
    | error err =>
      have he : err = e := by simpa [hs, Bind.bind, Except.bind] using hv
      subst err
      obtain ⟨F, _, hF⟩ := firstSome_error hs
      rcases search_error hF with rfl | rfl
      · simp
      · simp
    | ok o =>
      cases o with
      | none => simp [hs, Bind.bind, Except.bind, Pure.pure, Except.pure] at hv
      | some w =>
        simp only [hs, Bind.bind, Except.bind] at hv
        split at hv
        · cases hv
        · have he : "a ray failed its check" = e := Except.error.inj hv
          simp [← he]

/-- `le` answers only on well-formed scales. -/
theorem le_wf {f g : Scale} {b : Bool} (h : le f g = .ok b) : f.wf = true ∧ g.wf = true := by
  obtain ⟨o, ho, _⟩ := le_answer h
  exact violation_wf ho

theorem sval_max {f g : Scale} (hf : f.wf = true) (hg : g.wf = true) :
    sval A r (max f g) = Max.max (sval A r f) (sval A r g) := by
  obtain ⟨F, hF, hfval⟩ := exists_sval_eq (A := A) (r := r) (wf_iff.mp hf).1
  obtain ⟨G, hG, hgval⟩ := exists_sval_eq (A := A) (r := r) (wf_iff.mp hg).1
  have hF' : F ∈ max f g := List.mem_append_left _ hF
  have hG' : G ∈ max f g := List.mem_append_right _ hG
  apply le_antisymm
  · obtain ⟨H, hH, he⟩ := exists_sval_eq (A := A) (r := r)
      (List.ne_nil_of_mem hF')
    rw [he]
    rcases List.mem_append.mp hH with hH | hH
    · exact (le_sval hH).trans (le_max_left _ _)
    · exact (le_sval hH).trans (le_max_right _ _)
  · exact max_le (hfval.trans_le (le_sval hF')) (hgval.trans_le (le_sval hG'))

private theorem mem_add_iff {f g : Scale} {K : List Exp} :
    K ∈ add f g ↔ ∃ F ∈ f, ∃ H ∈ g, F.flatMap (fun m => H.map (Exp.add m)) = K := by
  simp only [add, List.mem_flatMap, List.mem_map]

private theorem mem_group_add_iff {F H : List Exp} {k : Exp} :
    k ∈ F.flatMap (fun m => H.map (Exp.add m)) ↔ ∃ m ∈ F, ∃ n ∈ H, Exp.add m n = k := by
  simp only [List.mem_flatMap, List.mem_map]

private theorem group_add_ne_nil {F H : List Exp} (hF : F ≠ []) (hH : H ≠ []) :
    F.flatMap (fun m => H.map (Exp.add m)) ≠ [] := by
  obtain ⟨m, hm⟩ := List.exists_mem_of_ne_nil F hF
  obtain ⟨n, hn⟩ := List.exists_mem_of_ne_nil H hH
  exact List.ne_nil_of_mem (mem_group_add_iff.mpr ⟨m, hm, n, hn, rfl⟩)

private theorem gval_group_add {F H : List Exp} (hF : F ≠ []) (hH : H ≠ []) :
    gval A r (F.flatMap fun m => H.map (Exp.add m)) = gval A r F + gval A r H := by
  apply le_antisymm
  · obtain ⟨m, hm, hmv⟩ := exists_gval_eq (A := A) (r := r) hF
    obtain ⟨n, hn, hnv⟩ := exists_gval_eq (A := A) (r := r) hH
    rw [hmv, hnv, ← val_add]
    exact gval_le (mem_group_add_iff.mpr ⟨m, hm, n, hn, rfl⟩)
  · obtain ⟨k, hk, hkv⟩ := exists_gval_eq (A := A) (r := r) (group_add_ne_nil hF hH)
    obtain ⟨m, hm, n, hn, rfl⟩ := mem_group_add_iff.mp hk
    rw [hkv, val_add]
    exact add_le_add (gval_le hm) (gval_le hn)

theorem sval_add {f g : Scale} (hf : f.wf = true) (hg : g.wf = true) :
    sval A r (add f g) = sval A r f + sval A r g := by
  obtain ⟨hf, hf'⟩ := wf_iff.mp hf
  obtain ⟨hg, hg'⟩ := wf_iff.mp hg
  obtain ⟨F, hF, hFv⟩ := exists_sval_eq (A := A) (r := r) hf
  obtain ⟨H, hH, hHv⟩ := exists_sval_eq (A := A) (r := r) hg
  have hmem : F.flatMap (fun m => H.map (Exp.add m)) ∈ add f g :=
    mem_add_iff.mpr ⟨F, hF, H, hH, rfl⟩
  apply le_antisymm
  · obtain ⟨K, hK, hKv⟩ := exists_sval_eq (A := A) (r := r) (List.ne_nil_of_mem hmem)
    obtain ⟨F', hF', H', hH', rfl⟩ := mem_add_iff.mp hK
    rw [hKv, gval_group_add (hf' F' hF') (hg' H' hH')]
    exact add_le_add (le_sval hF') (le_sval hH')
  · rw [hFv, hHv, ← gval_group_add (hf' F hF) (hg' H hH)]
    exact le_sval hmem

theorem wf_max {f g : Scale} (hf : f.wf = true) (hg : g.wf = true) : (max f g).wf = true := by
  obtain ⟨hf, hf'⟩ := wf_iff.mp hf
  obtain ⟨_, hg'⟩ := wf_iff.mp hg
  refine wf_iff.mpr ⟨?_, ?_⟩
  · simp [max, hf]
  · intro H hH
    exact (List.mem_append.mp hH).elim (hf' H) (hg' H)

theorem wf_add {f g : Scale} (hf : f.wf = true) (hg : g.wf = true) : (add f g).wf = true := by
  obtain ⟨hf, hf'⟩ := wf_iff.mp hf
  obtain ⟨hg, hg'⟩ := wf_iff.mp hg
  refine wf_iff.mpr ⟨?_, ?_⟩
  · obtain ⟨F, hF⟩ := List.exists_mem_of_ne_nil f hf
    obtain ⟨H, hH⟩ := List.exists_mem_of_ne_nil g hg
    exact List.ne_nil_of_mem (mem_add_iff.mpr ⟨F, hF, H, hH, rfl⟩)
  · intro K hK
    obtain ⟨F, hF, H, hH, rfl⟩ := mem_add_iff.mp hK
    exact group_add_ne_nil (hf' F hF) (hg' H hH)

private theorem mem_min_iff {f g : Scale} {K : List Exp} :
    K ∈ min f g ↔ ∃ F ∈ f, ∃ G ∈ g, F ++ G = K := by
  simp only [min, List.mem_flatMap, List.mem_map]

private theorem gval_append {F G : List Exp} (hF : F ≠ []) (hG : G ≠ []) :
    gval A r (F ++ G) = Min.min (gval A r F) (gval A r G) := by
  induction F with
  | nil => exact (hF rfl).elim
  | cons m F ih =>
    cases F with
    | nil =>
      cases G with
      | nil => exact (hG rfl).elim
      | cons n G => simp [gval]
    | cons n F =>
      have := ih (by simp)
      simp only [List.cons_append] at this ⊢
      rw [gval, this, gval, min_assoc]

theorem sval_min {f g : Scale} (hf : f.wf = true) (hg : g.wf = true) :
    sval A r (min f g) = Min.min (sval A r f) (sval A r g) := by
  obtain ⟨hf, hf'⟩ := wf_iff.mp hf
  obtain ⟨hg, hg'⟩ := wf_iff.mp hg
  obtain ⟨F, hF, hFv⟩ := exists_sval_eq (A := A) (r := r) hf
  obtain ⟨G, hG, hGv⟩ := exists_sval_eq (A := A) (r := r) hg
  have hmem : F ++ G ∈ min f g := mem_min_iff.mpr ⟨F, hF, G, hG, rfl⟩
  apply le_antisymm
  · obtain ⟨K, hK, hKv⟩ := exists_sval_eq (A := A) (r := r) (List.ne_nil_of_mem hmem)
    obtain ⟨F', hF', G', hG', rfl⟩ := mem_min_iff.mp hK
    rw [hKv, gval_append (hf' F' hF') (hg' G' hG')]
    exact min_le_min (le_sval hF') (le_sval hG')
  · rw [hFv, hGv, ← gval_append (hf' F hF) (hg' G hG)]
    exact le_sval hmem

theorem wf_min {f g : Scale} (hf : f.wf = true) (hg : g.wf = true) : (min f g).wf = true := by
  obtain ⟨hf, hf'⟩ := wf_iff.mp hf
  obtain ⟨hg, hg'⟩ := wf_iff.mp hg
  refine wf_iff.mpr ⟨?_, ?_⟩
  · obtain ⟨F, hF⟩ := List.exists_mem_of_ne_nil f hf
    obtain ⟨G, hG⟩ := List.exists_mem_of_ne_nil g hg
    exact List.ne_nil_of_mem (mem_min_iff.mpr ⟨F, hF, G, hG, rfl⟩)
  · intro K hK
    obtain ⟨F, hF, G, hG, rfl⟩ := mem_min_iff.mp hK
    simp [hf' F hF]

private theorem sval_neg_group {G : List Exp} (hG : G ≠ []) :
    sval A r (G.map fun m => [Exp.neg m]) = - gval A r G := by
  induction G with
  | nil => exact (hG rfl).elim
  | cons m G ih =>
    cases G with
    | nil => simp [sval, gval]
    | cons n G =>
      have := ih (by simp)
      simp only [List.map_cons] at this ⊢
      rw [sval, this, gval]
      simp [gval, max_neg_neg]

private theorem wf_neg_group {G : List Exp} (hG : G ≠ []) : wf (G.map fun m => [Exp.neg m]) = true := by
  refine wf_iff.mpr ⟨by simpa using hG, ?_⟩
  intro K hK
  obtain ⟨m, _, rfl⟩ := List.mem_map.mp hK
  simp

private theorem tail_wf {G : List Exp} {s : Scale} (h : wf (G :: s) = true) (hs : s ≠ []) : wf s = true := by
  obtain ⟨_, h'⟩ := wf_iff.mp h
  exact wf_iff.mpr ⟨hs, fun H hH => h' H (List.mem_cons_of_mem _ hH)⟩

theorem wf_neg {f : Scale} (hf : f.wf = true) : (neg f).wf = true := by
  induction f with
  | nil => exact hf
  | cons G s ih =>
    have hG := (wf_iff.mp hf).2 G (by simp)
    cases s with
    | nil => exact wf_neg_group hG
    | cons H s =>
      exact wf_min (wf_neg_group hG) (ih (tail_wf hf (by simp)))

theorem sval_neg {f : Scale} (hf : f.wf = true) : sval A r (neg f) = - sval A r f := by
  induction f with
  | nil => simp [neg, sval]
  | cons G s ih =>
    have hG := (wf_iff.mp hf).2 G (by simp)
    cases s with
    | nil => rw [neg, sval, sval_neg_group hG]
    | cons H s =>
      have ht := tail_wf hf (by simp)
      rw [neg, sval_min (wf_neg_group hG) (wf_neg ht), sval_neg_group hG, ih ht, sval]
      simp [min_neg_neg]

private theorem gval_scaleBy {k : Rat} (hk : 0 < k) (G : List Exp) :
    gval A r (G.map (Exp.smul k)) = k * gval A r G := by
  induction G with
  | nil => simp [gval]
  | cons m G ih =>
    cases G with
    | nil => simp [gval]
    | cons n G =>
      simp only [List.map_cons] at ih ⊢
      rw [gval, ih, gval, val_smul, mul_min_of_nonneg _ _ (by exact_mod_cast hk.le)]

private theorem sval_scaleBy {k : Rat} (hk : 0 < k) (f : Scale) :
    sval A r (scaleBy k f) = k * sval A r f := by
  induction f with
  | nil => simp [scaleBy, sval]
  | cons G s ih =>
    cases s with
    | nil => simp [scaleBy, sval, gval_scaleBy hk]
    | cons H s =>
      unfold scaleBy at ih ⊢
      simp only [List.map_cons] at ih ⊢
      rw [sval, ih, sval, gval_scaleBy hk, mul_max_of_nonneg _ _ (by exact_mod_cast hk.le)]

theorem sval_smul (k : Rat) {f : Scale} (hf : f.wf = true) : sval A r (smul k f) = k * sval A r f := by
  unfold smul
  split_ifs with h0 hp
  · subst h0
    simp [sval, gval]
  · exact sval_scaleBy hp f
  · have hk : 0 < -k := by linarith [lt_of_le_of_ne (not_lt.mp hp) h0]
    rw [sval_scaleBy hk, sval_neg hf]
    push_cast
    ring

private theorem wf_scaleBy (k : Rat) {f : Scale} (hf : f.wf = true) : (scaleBy k f).wf = true := by
  obtain ⟨hne, hf'⟩ := wf_iff.mp hf
  refine wf_iff.mpr ⟨by simpa [scaleBy] using hne, ?_⟩
  intro K hK
  obtain ⟨G, hG, rfl⟩ := List.mem_map.mp hK
  simpa using hf' G hG

theorem wf_smul (k : Rat) {f : Scale} (hf : f.wf = true) : (smul k f).wf = true := by
  unfold smul
  split_ifs
  · rfl
  · exact wf_scaleBy k hf
  · exact wf_scaleBy _ (wf_neg hf)

theorem sval_sub {f g : Scale} (hf : f.wf = true) (hg : g.wf = true) :
    sval A r (sub f g) = sval A r f - sval A r g := by
  rw [sub, sval_add hf (wf_neg hg), sval_neg hg, sub_eq_add_neg]

theorem wf_sub {f g : Scale} (hf : f.wf = true) (hg : g.wf = true) : (sub f g).wf = true :=
  wf_add hf (wf_neg hg)

private theorem filterMap_build (f : String → Rat) (l : List String) :
    (l.filterMap fun a => if f a == 0 then none else some (a, f a)) =
      (l.filter fun a => f a != 0).map fun a => (a, f a) := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    by_cases h : f a = 0
    · simp only [List.filterMap_cons, List.filter_cons, h, beq_self_eq_true, bne_self_eq_false, ite_true,
        Bool.false_eq_true, ite_false, ih]
    · have h1 : (f a == 0) = false := by simpa using h
      have h2 : (f a != 0) = true := by simpa using h
      simp only [List.filterMap_cons, List.filter_cons, h1, h2, Bool.false_eq_true, ite_false, ite_true,
        List.map_cons, ih]

private theorem build_eq (L : List String) (f : String → Rat) :
    Exp.build L f = ((Exp.sortAxes L).filter fun a => f a != 0).map fun a => (a, f a) :=
  filterMap_build f _

/-- Rebuilding an exponent from its coordinates or from its printed pairs leaves it unchanged. -/
theorem build_facts (L : List String) (f : String → Rat) :
    let m := Exp.build L f
    m.axes.Nodup ∧ m.axes ⊆ L ∧ Exp.normalize m = m ∧ Exp.add m Exp.one = m := by
  set S := (Exp.sortAxes L).filter fun a => f a != 0 with hSdef
  have hnd : S.Nodup := (nodup_sortAxes L).filter _
  have hS : Exp.sortAxes S = S :=
    List.Perm.eq_of_pairwise' (sorted_isort _) ((sorted_isort _ : (Exp.sortAxes L).Pairwise (· ≤ ·)).filter _)
      ((List.perm_ext_iff_of_nodup (nodup_sortAxes _) hnd).mpr (mem_sortAxes _))
  have hax : (Exp.build L f).axes = S := by
    rw [build_eq]
    simp [Exp.axes, Function.comp_def, hSdef]
  have hg : ∀ a ∈ S, Exp.get (Exp.build L f) a + Exp.get Exp.one a = f a := by
    intro a ha
    have hL : a ∈ L := (mem_sortAxes _ _).mp (List.mem_filter.mp ha).1
    simp [get_build, hL]
  have hne : ∀ a ∈ S, (f a != 0) = true := fun a ha => (List.mem_filter.mp ha).2
  have key : ∀ g : String → Rat, (∀ a ∈ S, g a = f a) → Exp.build S g = S.map fun a => (a, f a) := by
    intro g hgf
    rw [build_eq, hS, List.filter_eq_self.mpr (fun a ha => by rw [hgf a ha]; exact hne a ha)]
    exact List.map_congr_left (fun a ha => by rw [hgf a ha])
  dsimp only
  rw [hax]
  refine ⟨hnd, fun a ha => (mem_sortAxes L a).mp (List.mem_filter.mp ha).1, ?_, ?_⟩
  · unfold Exp.normalize
    rw [show (Exp.build L f).map Prod.fst = S from hax, key, build_eq L f]
    intro a ha
    rw [build_eq, ← List.map_reverse, List.find?_map]
    have he : S.reverse.find? (fun b => b == a) = some a := by
      cases h : S.reverse.find? (fun b => b == a) with
      | none =>
        have := List.find?_eq_none.mp h a (by simpa using ha)
        simp at this
      | some b =>
        have hb : b = a := by simpa using List.find?_some h
        rw [hb]
    change (match (S.reverse.find? (fun b => b == a)).map (fun b => (b, f b)) with
      | some p => p.2
      | none => 0) = f a
    rw [he]
    rfl
  · unfold Exp.add Exp.combine
    rw [hax, show Exp.one.axes = [] from rfl, List.append_nil, key _ hg, build_eq L f]

private theorem flatMap_singleton_eq_map {α β : Type} (g : α → β) (l : List α) :
    l.flatMap (fun a => [g a]) = l.map g := by
  induction l <;> simp_all

/-- Adding `ONE = [[Exp.one]]` returns a scale of canonical monomials unchanged (`Exp.add m Exp.one = m`). The
    protocol parser (`ScaleCodec.mono`) builds every monomial as `Exp.normalize pairs`, which is canonical. -/
theorem add_one_of_canonical {s : Scale} (hc : ∀ G ∈ s, ∀ m ∈ G, ∃ pairs, Exp.normalize pairs = m) :
    add s [[Exp.one]] = s := by
  have hmono : ∀ m, (∃ pairs, Exp.normalize pairs = m) → Exp.add m Exp.one = m := by
    rintro m ⟨pairs, rfl⟩
    exact (build_facts _ _).2.2.2
  have hadd : add s [[Exp.one]] = s.map (fun F => F.map fun m => Exp.add m Exp.one) := by
    simp [add, flatMap_singleton_eq_map]
  calc add s [[Exp.one]] = s.map (fun F => F.map fun m => Exp.add m Exp.one) := hadd
    _ = s.map id := List.map_congr_left fun F hF =>
        (List.map_congr_left fun m hm => hmono m (hc F hF m hm)).trans (List.map_id _)
    _ = s := List.map_id _

end TensorEngine.Core.Scale
