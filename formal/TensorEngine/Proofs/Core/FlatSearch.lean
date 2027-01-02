/- Soundness of the flat scales' order search (`Core/FlatNormal.lean`: `search`, `violation`, `below`, `same`) and of
   the witness op (`Core/FlatApi.lean`). The search is complete: at a ray where each option has a strict minimiser
   below the option's group it answers a ray, and past any ray where `f` exceeds `g` a generic ray is such a ray
   (`exists_generic_near`), so no ray means `f ≤ g` on every nonnegative ray. -/
import TensorEngine.Core.FlatApi
import Mathlib.Data.Rat.Cast.Order
import TensorEngine.Proofs.Core.FlatGeneric

namespace TensorEngine.Core.Flat

/-- `x` runs to `a` under some budget and starting step count, without a refusal. -/
def Answers {α : Type} (x : M α) (a : α) : Prop := ∃ limit n n', (x.run limit).run n = .ok (a, n')

theorem Answers.bind {α β : Type} {x : M α} {f : α → M β} {b : β} (h : Answers (x >>= f) b) :
    ∃ a, Answers x a ∧ Answers (f a) b := by
  obtain ⟨limit, n, n'', h⟩ := h
  simp only [ReaderT.run_bind, StateT.run_bind] at h
  cases hx : (x.run limit).run n with
  | error e =>
    rw [hx] at h
    cases h
  | ok p =>
    rw [hx] at h
    exact ⟨p.1, ⟨limit, n, p.2, hx⟩, ⟨limit, p.2, n'', h⟩⟩

theorem Answers.pure {α : Type} {a b : α} (h : Answers (Pure.pure a : M α) b) : a = b := by
  obtain ⟨limit, n, n', h⟩ := h
  simp only [ReaderT.run_pure, StateT.run_pure] at h
  cases h
  rfl

private theorem not_answers_throw {α : Type} {e : Stop} {b : α} : ¬ Answers (throw e : M α) b := by
  rintro ⟨limit, n, n', h⟩
  cases h

private theorem answers_lift {α : Type} {e : Except String α} {a : α} (h : Answers (lift e) a) : e = .ok a := by
  cases e with
  | error why => exact absurd h not_answers_throw
  | ok b => rw [Answers.pure h]

/-- A `firstSome` answering none: every candidate answered none. -/
private theorem firstSome_none {α β : Type} {k : α → M (Option β)} {xs : List α}
    (h : Answers (firstSome k xs) none) : ∀ a ∈ xs, Answers (k a) none := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    rw [firstSome] at h
    obtain ⟨o, hx, hrest⟩ := h.bind
    cases o with
    | some b => cases hrest.pure
    | none =>
      intro a ha
      rcases List.mem_cons.mp ha with rfl | ha
      · exact hx
      · exact ih hrest a ha

/-- A `firstSome` over a list with a candidate that can only answer some answers some. -/
private theorem firstSome_isSome {α β : Type} {k : α → M (Option β)} {xs : List α} {o : Option β}
    (h : Answers (firstSome k xs) o) {a : α} (ha : a ∈ xs) (hk : ∀ b, Answers (k a) b → b.isSome) : o.isSome := by
  induction xs with
  | nil => cases ha
  | cons x xs ih =>
    rw [firstSome] at h
    obtain ⟨b, hx, hrest⟩ := h.bind
    cases b with
    | some v =>
      rw [← hrest.pure]
      rfl
    | none =>
      rcases List.mem_cons.mp ha with rfl | ha
      · cases hk none hx
      · exact ih hrest ha

variable {r : Int → ℝ}

private theorem axesFrom_toList (m : Mono) (i : Nat) (out : Array Int) :
    (Mono.axesFrom m i out).toList = out.toList ++ (Mono.pairsFrom m i).map (·.1) := by
  fun_induction Mono.axesFrom m i out with
  | case1 i out h ih =>
    conv_rhs => rw [Mono.pairsFrom, dite_eq_left h]
    rw [ih]
    simp
  | case2 i out h =>
    rw [Mono.pairsFrom, dite_eq_right h]
    simp

/-- A canonical monomial's axes are those with a nonzero exponent. -/
theorem mem_axes {m : Mono} (hm : Mono.wf m = true) (i : Int) :
    i ∈ (Mono.axes m).toList ↔ Mono.get m i ≠ 0 := by
  rw [Mono.axes, axesFrom_toList]
  simp only [List.nil_append, List.mem_map]
  constructor
  · rintro ⟨p, hp, rfl⟩
    rw [get_of_mem hm hp]
    exact ((pairs_wf hm).2 p hp).2
  · intro h
    by_contra hc
    exact h (get_of_not_mem fun p hp e => hc ⟨p, hp, e⟩)

/-- `choose` answers a ray where `r` is positive on the rows and picks a strict minimiser in every option. -/
private theorem choose_some (hr : ∀ i, 0 ≤ r i) {options : List (Group × List Mono)}
    (hw : ∀ p ∈ options, (∀ m ∈ p.1, Mono.wf m = true) ∧ ∀ m ∈ p.2, Mono.wf m = true)
    (hp : ∀ p ∈ options, ∃ h ∈ p.2, (∀ m ∈ p.1, m ≠ h → val r h < val r m) ∧
      ∀ o ∈ p.2, o ≠ h → val r h < val r o)
    {rows : List Mono} (hrows : ∀ row ∈ rows, Mono.wf row = true ∧ 0 < val r row)
    {ray o : Option Mono} (h : Answers (choose options rows ray) o) (hne : options ≠ [] ∨ ray.isSome) :
    o.isSome := by
  induction options generalizing rows ray o with
  | nil =>
    rw [choose] at h
    rw [← h.pure]
    exact hne.resolve_left (fun c => c rfl)
  | cons p rest ih =>
    obtain ⟨F, first⟩ := p
    obtain ⟨hwF, hwfirst⟩ := hw (F, first) List.mem_cons_self
    obtain ⟨c, hc, hcF, hcfirst⟩ := hp (F, first) List.mem_cons_self
    rw [choose] at h
    refine firstSome_isSome h hc fun b hb => ?_
    obtain ⟨_, _, hb⟩ := hb.bind
    -- the new rows are canonical and positive at `r`
    have hnew : ∀ row ∈ rows ++ ((F.filter (· != c)).map (Mono.sub · c) ++
        (first.filter (· != c)).map (Mono.sub · c)), Mono.wf row = true ∧ 0 < val r row := by
      have hsub : ∀ m, Mono.wf m = true → val r c < val r m →
          Mono.wf (Mono.sub m c) = true ∧ 0 < val r (Mono.sub m c) := by
        intro m hm hlt
        refine ⟨wf_sub hm (hwfirst c hc), ?_⟩
        rw [val_sub hm (hwfirst c hc)]
        exact sub_pos.mpr hlt
      intro row hrow
      simp only [List.mem_append, List.mem_map, List.mem_filter, bne_iff_ne] at hrow
      rcases hrow with hrow | ⟨m, ⟨hm, hmc⟩, rfl⟩ | ⟨m, ⟨hm, hmc⟩, rfl⟩
      · exact hrows row hrow
      · exact hsub m (hwF m hm) (hcF m hm hmc)
      · exact hsub m (hwfirst m hm) (hcfirst m hm hmc)
    have hlift : ∀ {v}, Answers (lift (positive (rows ++ ((F.filter (· != c)).map (Mono.sub · c) ++
        (first.filter (· != c)).map (Mono.sub · c))))) v → v.isSome := by
      intro v hv
      cases v with
      | some _ => rfl
      | none =>
        exact absurd (fun row hrow => (hnew row hrow).2)
          (positive_none (fun row hrow => (hnew row hrow).1) (answers_lift hv) hr)
    -- the ray found for the new rows is one, and the recursion on `rest` keeps it
    have hnext : ∀ w : Option Mono, w.isSome → Answers (match w, rest with
        | some w, _ :: _ => choose rest (rows ++ ((F.filter (· != c)).map (Mono.sub · c) ++
            (first.filter (· != c)).map (Mono.sub · c))) (some w)
        | w, _ => pure w) b → b.isSome := by
      intro w hsome hb
      obtain ⟨v, rfl⟩ := Option.isSome_iff_exists.mp hsome
      cases rest with
      | nil =>
        rw [← hb.pure]
        rfl
      | cons q rest =>
        exact ih (fun p hp' => hw p (List.mem_cons_of_mem _ hp'))
          (fun p hp' => hp p (List.mem_cons_of_mem _ hp')) hnew hb (Or.inr rfl)
    dsimp only at hb
    cases ray with
    | none =>
      obtain ⟨w, hwray, hb⟩ := hb.bind
      exact hnext w (hlift hwray) hb
    | some s =>
      dsimp only at hb
      split at hb
      · obtain ⟨w, hwray, hb⟩ := hb.bind
        exact hnext w (hwray.pure ▸ rfl) hb
      · obtain ⟨w, hwray, hb⟩ := hb.bind
        exact hnext w (hlift hwray) hb

/-- `search` is complete: at a nonnegative ray where each option `(F, H)` has a member `h` of `H` below every other
    member of `H` and every member of `F` other than `h`, it answers a ray. -/
theorem search_some {options : List (Group × List Mono)} {o : Option Mono} (h : Answers (search options) o)
    (hw : ∀ p ∈ options, (∀ m ∈ p.1, Mono.wf m = true) ∧ ∀ m ∈ p.2, Mono.wf m = true) (hr : ∀ i, 0 ≤ r i)
    (hp : ∀ p ∈ options, ∃ h ∈ p.2, (∀ m ∈ p.1, m ≠ h → val r h < val r m) ∧
      ∀ o ∈ p.2, o ≠ h → val r h < val r o) :
    o.isSome := by
  unfold search at h
  split at h
  · rename_i hempty
    obtain ⟨p, hpmem, hpe⟩ := List.any_eq_true.mp hempty
    obtain ⟨c, hc, _⟩ := hp p hpmem
    rw [List.isEmpty_iff.mp hpe] at hc
    cases hc
  · split at h
    · rw [← h.pure]
      rfl
    · rename_i hne
      have hperm := List.mergeSort_perm options fun a b => a.2.length ≤ b.2.length
      refine choose_some hr (fun p hp' => hw p (hperm.mem_iff.mp hp')) (fun p hp' => hp p (hperm.mem_iff.mp hp'))
        (by simp) h (Or.inl fun hnil => hne ?_)
      rw [hnil] at hperm
      rw [List.nil_perm.mp hperm]
      rfl

/-- `violation` answering no ray: `f ≤ g` on every nonnegative ray. -/
theorem violation_none {f g : Scale} (h : Answers (violation f g) none) (hf : f ≠ []) (cf : Canonical f)
    (cg : Canonical g) (hr : ∀ i, 0 ≤ r i) : sval r f ≤ sval r g := by
  classical
  by_contra! hlt
  obtain ⟨F, hF, hFval⟩ := exists_sval_eq (r := r) hf
  have hs := firstSome_none (show Answers (firstSome _ f) none from h) F hF
  -- a generic ray `r'` near `r`, keeping the strict inequalities from `g`'s members to `F`'s
  have hS : ∀ m ∈ f.flatten ++ g.flatten, Mono.wf m = true := by
    intro m hm
    rcases List.mem_append.mp hm with hm | hm
    · obtain ⟨G, hG, hmG⟩ := List.mem_flatten.mp hm
      exact (cf G hG).2 m hmG
    · obtain ⟨G, hG, hmG⟩ := List.mem_flatten.mp hm
      exact (cg G hG).2 m hmG
  obtain ⟨r', hr', hP, hsep⟩ := exists_generic_near (r := r) (f.flatten ++ g.flatten) hS hr
    ((g.flatten.product F).filter fun p => decide (val r p.1 < val r p.2))
    (fun p hp => of_decide_eq_true (List.mem_filter.mp hp).2)
  have hwF : ∀ m ∈ F, Mono.wf m = true := (cf F hF).2
  refine Bool.false_ne_true (search_some (r := r') hs ?_ hr' ?_)
  · intro p hp
    obtain ⟨H, hH, rfl⟩ := List.mem_map.mp hp
    exact ⟨hwF, fun m hm => (cg H hH).2 m (List.mem_filter.mp hm).1⟩
  · intro p hp
    obtain ⟨H, hH, rfl⟩ := List.mem_map.mp hp
    obtain ⟨c, hc, hcval⟩ := exists_gval_eq (r := r) (cg H hH).1
    have hbelow : ∀ m ∈ F, val r c < val r m := fun m hm => by
      rw [← hcval]
      exact (le_sval hH).trans_lt (hlt.trans_le (hFval.le.trans (gval_le hm)))
    have hkeep : c ∈ H.filter fun h => !F.any (Mono.le · h) := by
      refine List.mem_filter.mpr ⟨hc, ?_⟩
      rw [Bool.not_eq_true', List.any_eq_false]
      intro m hm hle
      exact not_le_of_gt (hbelow m hm) (val_le (hwF m hm) ((cg H hH).2 c hc) hle hr)
    obtain ⟨d, hd, hdval⟩ := exists_gval_eq (r := r') (List.ne_nil_of_mem hkeep)
    have hdH : d ∈ H := (List.mem_filter.mp hd).1
    have hdmin : ∀ o ∈ H.filter fun h => !F.any (Mono.le · h), val r' d ≤ val r' o := fun o ho => by
      rw [← hdval]
      exact gval_le ho
    refine ⟨d, hd, fun m hm _ => ?_, fun o ho hne => ?_⟩
    · refine (hdmin c hkeep).trans_lt (hP (c, m) (List.mem_filter.mpr ⟨?_, decide_eq_true (hbelow m hm)⟩))
      exact List.pair_mem_product.mpr ⟨List.mem_flatten.mpr ⟨H, hH, hc⟩, hm⟩
    · have hmemS : ∀ x ∈ H, x ∈ f.flatten ++ g.flatten := fun x hx =>
        List.mem_append_right _ (List.mem_flatten.mpr ⟨H, hH, hx⟩)
      exact lt_of_le_of_ne (hdmin o ho)
        (hsep d (hmemS d hdH) o (hmemS o (List.mem_filter.mp ho).1) hne.symm)

theorem below_true {f g : Scale} (h : Answers (below f g) true) (hf : f ≠ []) (cf : Canonical f)
    (cg : Canonical g) (hr : ∀ i, 0 ≤ r i) : sval r f ≤ sval r g := by
  obtain ⟨o, ho, htrue⟩ := Answers.bind (show Answers (violation f g >>= fun o => pure o.isNone) true from h)
  rw [Option.isNone_iff_eq_none.mp htrue.pure] at ho
  exact violation_none ho hf cf cg hr

theorem same_true {f g : Scale} (h : Answers (same f g) true) (hf : f ≠ []) (hg : g ≠ []) (cf : Canonical f)
    (cg : Canonical g) (hr : ∀ i, 0 ≤ r i) : sval r f = sval r g := by
  unfold same at h
  obtain ⟨b, hfg, hrest⟩ := h.bind
  cases b with
  | false => cases hrest.pure
  | true => exact le_antisymm (below_true hfg hf cf cg hr) (below_true hrest hg cg cf hr)

namespace Api

/-- The witness check's value of a group is `gval` on the ray. -/
private theorem cast_min (w : Mono) (G : List Mono) :
    (((G.map (Mono.dot w)).min?.getD 0 : Rat) : ℝ) = gval (fun i => (Mono.get w i : ℝ)) G := by
  induction G with
  | nil => simp [gval]
  | cons m G ih =>
    cases G with
    | nil => simp [gval, dot_eq_val]
    | cons n G =>
      rw [gval, ← ih, ← dot_eq_val, List.map_cons, List.min?_cons]
      simp [List.min?_cons, Rat.cast_min]

/-- The witness check's value of a scale is `sval` on the ray. -/
private theorem cast_on (w : Mono) (s : Scale) :
    (((s.map fun G => (G.map (Mono.dot w)).min?.getD 0).max?.getD 0 : Rat) : ℝ) =
      sval (fun i => (Mono.get w i : ℝ)) s := by
  induction s with
  | nil => simp [sval]
  | cons G s ih =>
    cases s with
    | nil => simp [sval, cast_min]
    | cons H s =>
      rw [sval, ← ih, ← cast_min, List.map_cons, List.max?_cons]
      simp [List.max?_cons, Rat.cast_max]

/-- The witness op answering none: `f ≤ g` on every nonnegative ray. -/
theorem witness_none {f g : Scale} (h : Answers (witness f g) none) (hf : f ≠ []) (cf : Canonical f)
    (cg : Canonical g) (hr : ∀ i, 0 ≤ r i) : sval r f ≤ sval r g := by
  unfold witness at h
  obtain ⟨o, ho, hrest⟩ := h.bind
  cases o with
  | none => exact violation_none ho hf cf cg hr
  | some w =>
    dsimp only at hrest
    split at hrest
    · cases hrest.pure
    · exact absurd hrest not_answers_throw

/-- The witness op answering a ray `w`: a canonical monomial on the scales' axes, nonnegative rates on which `f`
    exceeds `g`. -/
theorem witness_some {f g : Scale} {w : Mono} (h : Answers (witness f g) (some w)) :
    Mono.wf w = true ∧ (∀ i, Mono.get w i ≠ 0 → ∃ G ∈ f ++ g, ∃ m ∈ G, Mono.get m i ≠ 0) ∧
    (∀ i, 0 ≤ Mono.get w i) ∧ sval (fun i => (Mono.get w i : ℝ)) g < sval (fun i => (Mono.get w i : ℝ)) f := by
  unfold witness at h
  obtain ⟨o, _, hrest⟩ := h.bind
  cases o with
  | none => cases hrest.pure
  | some v =>
    dsimp only at hrest
    split at hrest
    · rename_i hcheck
      cases hrest.pure
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hcheck
      obtain ⟨⟨⟨hwf, hnonneg⟩, hnamed⟩, hlt⟩ := hcheck
      refine ⟨hwf, fun i hi => ?_, fun i => get_nonneg hnonneg i, ?_⟩
      · rw [← Array.all_toList, List.all_eq_true] at hnamed
        simpa only [List.any_eq_true, bne_iff_ne] using hnamed i ((mem_axes hwf i).2 hi)
      · rw [← cast_on, ← cast_on]
        exact Rat.cast_lt.mpr hlt
    · exact absurd hrest not_answers_throw

end Api

end TensorEngine.Core.Flat
