/- Soundness of the flat scales' normal form (`Core/FlatNormal.lean`): `normal` keeps a scale's value on every
   nonnegative ray, answers nonempty groups of canonical monomials and names no axis the scale does not. -/
import TensorEngine.Proofs.Core.FlatSearch
import TensorEngine.Proofs.Core.FlatExp

namespace TensorEngine.Core.Flat

variable {r : Int → ℝ}

/-! ## Answers through the list combinators -/

private theorem Answers.throw_false {α : Type} {e : Stop} {a : α} (h : Answers (throw e : M α) a) : False := by
  obtain ⟨_, _, _, h⟩ := h
  cases h

/-- A fold's invariant, read on the processed prefix. -/
private theorem answers_foldlM {α β : Type} {f : β → α → M β} (P : List α → β → Prop) :
    ∀ (l pre : List α) (init out : β), Answers (l.foldlM f init) out → P pre init →
      (∀ pre b a c, a ∈ l → P pre b → Answers (f b a) c → P (pre ++ [a]) c) → P (pre ++ l) out := by
  intro l
  induction l with
  | nil =>
    intro pre init out h hp _
    rw [List.foldlM_nil] at h
    rw [List.append_nil, ← h.pure]
    exact hp
  | cons a l ih =>
    intro pre init out h hp step
    rw [List.foldlM_cons] at h
    obtain ⟨b, h1, h2⟩ := h.bind
    have := ih (pre ++ [a]) b out h2 (step pre init a b List.mem_cons_self hp h1)
      (fun pre b x c hx => step pre b x c (List.mem_cons_of_mem _ hx))
    simpa using this

private theorem answers_mapM {α β : Type} {f : α → M β} :
    ∀ (l : List α) (out : List β), Answers (l.mapM f) out →
      (∀ a ∈ l, ∃ b ∈ out, Answers (f a) b) ∧ ∀ b ∈ out, ∃ a ∈ l, Answers (f a) b := by
  intro l
  induction l with
  | nil =>
    intro out h
    rw [List.mapM_nil] at h
    rw [← h.pure]
    simp
  | cons a l ih =>
    intro out h
    rw [List.mapM_cons] at h
    obtain ⟨b, h1, h2⟩ := h.bind
    obtain ⟨bs, h3, h4⟩ := h2.bind
    rw [← h4.pure]
    obtain ⟨i1, i2⟩ := ih bs h3
    constructor
    · intro x hx
      rcases List.mem_cons.1 hx with rfl | hx
      · exact ⟨b, List.mem_cons_self, h1⟩
      · obtain ⟨y, hy, h⟩ := i1 x hx
        exact ⟨y, List.mem_cons_of_mem _ hy, h⟩
    · intro y hy
      rcases List.mem_cons.1 hy with rfl | hy
      · exact ⟨a, List.mem_cons_self, h1⟩
      · obtain ⟨x, hx, h⟩ := i2 y hy
        exact ⟨x, List.mem_cons_of_mem _ hx, h⟩

private theorem answers_filterAuxM {α : Type} {p : α → M Bool} :
    ∀ (l acc out : List α), Answers (l.filterAuxM p acc) out → ∀ x ∈ out, x ∈ l ∨ x ∈ acc := by
  intro l
  induction l with
  | nil =>
    intro acc out h x hx
    simp only [List.filterAuxM] at h
    rw [← h.pure] at hx
    exact Or.inr hx
  | cons a l ih =>
    intro acc out h x hx
    simp only [List.filterAuxM] at h
    obtain ⟨b, _, h2⟩ := h.bind
    rcases ih _ out h2 x hx with hl | hc
    · exact Or.inl (List.mem_cons_of_mem _ hl)
    · cases b with
      | false => exact Or.inr hc
      | true =>
        rcases List.mem_cons.1 hc with rfl | hc
        · exact Or.inl List.mem_cons_self
        · exact Or.inr hc

private theorem answers_filterM {α : Type} {p : α → M Bool} {l out : List α} (h : Answers (l.filterM p) out) :
    ∀ x ∈ out, x ∈ l := by
  unfold List.filterM at h
  obtain ⟨a, h1, h2⟩ := h.bind
  intro x hx
  rw [← h2.pure, List.mem_reverse] at hx
  simpa using answers_filterAuxM l [] a h1 x hx

/-- Nothing nonempty lies below the empty scale: the search has no option to fail on. -/
private theorem below_nil {F : Group} {f : Scale} : ¬ Answers (below (F :: f) []) true := by
  intro h
  have hs : search [] = pure (some #[]) := by simp [search]
  have hv : violation (F :: f) [] = pure (some #[]) := by
    simp [violation, firstSome, hs]
  unfold below at h
  rw [hv, pure_bind] at h
  cases h.pure

/-! ## Values and well-formedness of scales -/

/-- A nonempty scale of nonempty groups of canonical monomials. -/
private def Good (s : Scale) : Prop := s ≠ [] ∧ Canonical s

/-- Every group of `s` is dominated by one of `t` on every nonnegative ray. -/
private def Dom (s t : Scale) : Prop :=
  ∀ r : Int → ℝ, (∀ i, 0 ≤ r i) → ∀ g ∈ s, ∃ h ∈ t, gval r g ≤ gval r h

/-- Every axis of a monomial of `t` is an axis of one of `s`. -/
private def Supp (s t : Scale) : Prop :=
  ∀ G ∈ t, ∀ m ∈ G, ∀ i, Mono.get m i ≠ 0 → ∃ G' ∈ s, ∃ m' ∈ G', Mono.get m' i ≠ 0

/-- `t` is good, has `s`'s value and no axis beyond `s`'s. -/
private def Step (s t : Scale) : Prop :=
  Good t ∧ (∀ r : Int → ℝ, (∀ i, 0 ≤ r i) → sval r t = sval r s) ∧ Supp s t

private theorem Supp.of_mem {s t : Scale} (h : ∀ G ∈ t, ∀ m ∈ G, ∃ G' ∈ s, m ∈ G') : Supp s t := by
  intro G hG m hm i hi
  obtain ⟨G', hG', hm'⟩ := h G hG m hm
  exact ⟨G', hG', m, hm', hi⟩

private theorem Supp.trans {s t u : Scale} (a : Supp s t) (b : Supp t u) : Supp s u := by
  intro G hG m hm i hi
  obtain ⟨G', hG', m', hm', hi'⟩ := b G hG m hm i hi
  exact a G' hG' m' hm' i hi'

private theorem Step.trans {s t u : Scale} (a : Step s t) (b : Step t u) : Step s u :=
  ⟨b.1, fun r hr => (b.2.1 r hr).trans (a.2.1 r hr), a.2.2.trans b.2.2⟩

private theorem Dom.of_subset {s t : Scale} (h : ∀ g ∈ s, g ∈ t) : Dom s t :=
  fun _ _ g hg => ⟨g, h g hg, le_rfl⟩

private theorem Dom.trans {s t u : Scale} (a : Dom s t) (b : Dom t u) : Dom s u := by
  intro r hr g hg
  obtain ⟨h, hh, le1⟩ := a r hr g hg
  obtain ⟨k, hk, le2⟩ := b r hr h hh
  exact ⟨k, hk, le1.trans le2⟩

private theorem Dom.sval_le {s t : Scale} (d : Dom s t) (hs : s ≠ []) (hr : ∀ i, 0 ≤ r i) :
    sval r s ≤ sval r t := by
  obtain ⟨g, hg, e⟩ := exists_sval_eq (r := r) hs
  obtain ⟨h, hh, le⟩ := d r hr g hg
  exact e ▸ le.trans (le_sval hh)

private theorem step_of_dom {s t : Scale} (hs : s ≠ []) (gt : Good t) (a : Dom s t) (b : Dom t s)
    (sub : ∀ G ∈ t, ∀ m ∈ G, ∃ G' ∈ s, m ∈ G') : Step s t :=
  ⟨gt, fun _ hr => le_antisymm (b.sval_le gt.1 hr) (a.sval_le hs hr), Supp.of_mem sub⟩

private theorem le_gval {g : Group} {x : ℝ} (hg : g ≠ []) (h : ∀ m ∈ g, x ≤ val r m) : x ≤ gval r g := by
  obtain ⟨m, hm, e⟩ := exists_gval_eq (r := r) hg
  exact e ▸ h m hm

private theorem gval_subset {g h : Group} (hg : g ≠ []) (sub : ∀ m ∈ g, m ∈ h) : gval r h ≤ gval r g :=
  le_gval hg fun m hm => gval_le (sub m hm)

private theorem gval_congr {g h : Group} (hg : g ≠ []) (e : ∀ m, m ∈ g ↔ m ∈ h) : gval r g = gval r h := by
  have hh : h ≠ [] := by
    obtain ⟨m, hm⟩ := List.exists_mem_of_ne_nil g hg
    exact List.ne_nil_of_mem ((e m).1 hm)
  exact le_antisymm (gval_subset hh fun m hm => (e m).2 hm) (gval_subset hg fun m hm => (e m).1 hm)

private theorem good_single {g : Group} (hg : g ≠ []) (w : ∀ m ∈ g, Mono.wf m = true) : Good [g] := by
  refine ⟨by simp, fun G hG => ?_⟩
  rw [List.mem_singleton] at hG
  exact hG ▸ ⟨hg, w⟩

private theorem good_mono {m : Mono} (w : Mono.wf m = true) : Good [[m]] :=
  good_single (by simp) (by simpa using w)

/-! ## Sorting -/

private theorem mem_dedup {α : Type} [BEq α] [LawfulBEq α] (l : List α) (x : α) : x ∈ dedup l ↔ x ∈ l := by
  fun_induction dedup l with
  | case1 a b rest hab ih =>
    rw [ih, eq_of_beq hab]
    simp
  | case2 a b rest _ ih =>
    rw [List.mem_cons, ih, List.mem_cons (a := x) (b := a)]
  | case3 => rfl

private theorem step_sorted {s : Scale} (gs : Good s) : Step s (sorted s) := by
  let f : Group → Group := fun g => dedup (g.mergeSort fun a b => Mono.cmp a b != .gt)
  have mem : ∀ g, g ∈ sorted s ↔ ∃ g0 ∈ s, f g0 = g := by
    intro g
    simp only [sorted, mem_dedup, List.mem_mergeSort, List.mem_map, f]
  have members : ∀ g m, m ∈ f g ↔ m ∈ g := by
    intro g m
    simp only [f, mem_dedup, List.mem_mergeSort]
  have ne : ∀ g ∈ s, f g ≠ [] := by
    intro g hg
    obtain ⟨m, hm⟩ := List.exists_mem_of_ne_nil g (gs.2 g hg).1
    exact List.ne_nil_of_mem ((members g m).2 hm)
  have good : Good (sorted s) := by
    refine ⟨?_, fun g hg => ?_⟩
    · obtain ⟨g, hg⟩ := List.exists_mem_of_ne_nil s gs.1
      exact List.ne_nil_of_mem ((mem _).2 ⟨g, hg, rfl⟩)
    · obtain ⟨g0, h0, rfl⟩ := (mem g).1 hg
      exact ⟨ne g0 h0, fun m hm => (gs.2 g0 h0).2 m ((members g0 m).1 hm)⟩
  apply step_of_dom gs.1 good
  · intro r _ g hg
    exact ⟨f g, (mem _).2 ⟨g, hg, rfl⟩, (gval_congr (ne g hg) (members g)).ge⟩
  · intro r _ g hg
    obtain ⟨g0, h0, rfl⟩ := (mem g).1 hg
    exact ⟨g0, h0, (gval_congr (ne g0 h0) (members g0)).le⟩
  · intro g hg m hm
    obtain ⟨g0, h0, rfl⟩ := (mem g).1 hg
    exact ⟨g0, h0, (members g0 m).1 hm⟩

/-! ## Dominated monomials and groups -/

private theorem le_refl_wf {a : Mono} (ha : Mono.wf a = true) : Mono.le a a = true :=
  (le_iff_get ha ha).2 fun _ => le_rfl

private theorem le_trans_wf {a b c : Mono} (ha : Mono.wf a = true) (hb : Mono.wf b = true)
    (hc : Mono.wf c = true) (ab : Mono.le a b = true) (bc : Mono.le b c = true) : Mono.le a c = true :=
  (le_iff_get ha hc).2 fun i => ((le_iff_get ha hb).1 ab i).trans ((le_iff_get hb hc).1 bc i)

private theorem le_antisymm_wf {a b : Mono} (ha : Mono.wf a = true) (hb : Mono.wf b = true)
    (ab : Mono.le a b = true) (ba : Mono.le b a = true) : a = b :=
  eq_of_get ha hb fun i => le_antisymm ((le_iff_get ha hb).1 ab i) ((le_iff_get hb ha).1 ba i)

/-- In a finite set, every member reaches a `P` one along a partial order, if each other one has a step. -/
private theorem exists_end {α : Type} (l : List α) (R : α → α → Prop) (P : α → Prop)
    (refl : ∀ a ∈ l, R a a) (trans : ∀ a ∈ l, ∀ b ∈ l, ∀ c ∈ l, R a b → R b c → R a c)
    (anti : ∀ a ∈ l, ∀ b ∈ l, R a b → R b a → a = b)
    (step : ∀ m ∈ l, ¬ P m → ∃ o ∈ l, o ≠ m ∧ R o m) : ∀ m ∈ l, ∃ o ∈ l, P o ∧ R o m := by
  classical
  intro m
  induction hn : (l.toFinset.filter (R · m)).card using Nat.strong_induction_on generalizing m with
  | _ n ih =>
    intro hm
    by_cases hP : P m
    · exact ⟨m, hm, hP, refl m hm⟩
    obtain ⟨o, ho, ne, om⟩ := step m hm hP
    have lt : (l.toFinset.filter (R · o)).card < n := by
      rw [← hn]
      apply Finset.card_lt_card
      rw [Finset.ssubset_iff_of_subset]
      · refine ⟨m, by simp [hm, refl m hm], ?_⟩
        simp only [Finset.mem_filter, List.mem_toFinset, not_and]
        exact fun _ mo => ne (anti o ho m hm om mo)
      · intro x hx
        simp only [Finset.mem_filter, List.mem_toFinset] at hx ⊢
        exact ⟨hx.1, trans x hx.1 o ho m hm hx.2 om⟩
    obtain ⟨k, hk, hP, ko⟩ := ih _ lt o rfl ho
    exact ⟨k, hk, hP, trans k hk o ho m hm ko om⟩

private theorem exists_undominated {g : Group} (w : ∀ m ∈ g, Mono.wf m = true) :
    ∀ m ∈ g, ∃ o ∈ undominated g, Mono.le o m = true := by
  intro m hm
  have := exists_end g (fun a b => Mono.le a b = true) (· ∈ undominated g) (fun a ha => le_refl_wf (w a ha))
    (fun a ha b hb c hc => le_trans_wf (w a ha) (w b hb) (w c hc))
    (fun a ha b hb => le_antisymm_wf (w a ha) (w b hb))
    (fun x hx nx => by
      simp only [undominated, List.mem_filter, hx, true_and, Bool.not_eq_true', Bool.not_eq_false,
        List.any_eq_true, Bool.and_eq_true, bne_iff_ne] at nx
      obtain ⟨o, ho, le, ne⟩ := nx
      exact ⟨o, ho, ne, le⟩) m hm
  obtain ⟨o, _, ho, le⟩ := this
  exact ⟨o, ho, le⟩

private theorem step_undominated {s : Scale} (gs : Good s) : Step s (s.map undominated) := by
  have sub : ∀ g : Group, ∀ m ∈ undominated g, m ∈ g := fun g m hm => (List.mem_filter.1 hm).1
  have ne : ∀ g ∈ s, undominated g ≠ [] := by
    intro g hg
    obtain ⟨m, hm⟩ := List.exists_mem_of_ne_nil g (gs.2 g hg).1
    obtain ⟨o, ho, _⟩ := exists_undominated (gs.2 g hg).2 m hm
    exact List.ne_nil_of_mem ho
  have good : Good (s.map undominated) := by
    refine ⟨by simpa using gs.1, fun g hg => ?_⟩
    obtain ⟨g0, h0, rfl⟩ := List.mem_map.1 hg
    exact ⟨ne g0 h0, fun m hm => (gs.2 g0 h0).2 m (sub g0 m hm)⟩
  apply step_of_dom gs.1 good
  · intro r _ g hg
    exact ⟨_, List.mem_map_of_mem hg, gval_subset (ne g hg) (sub g)⟩
  · intro r hr g hg
    obtain ⟨g0, h0, rfl⟩ := List.mem_map.1 hg
    refine ⟨g0, h0, le_gval (gs.2 g0 h0).1 fun m hm => ?_⟩
    have w := (gs.2 g0 h0).2
    obtain ⟨o, ho, le⟩ := exists_undominated w m hm
    exact (gval_le ho).trans (val_le (w o (sub g0 o ho)) (w m hm) le hr)
  · intro g hg m hm
    obtain ⟨g0, h0, rfl⟩ := List.mem_map.1 hg
    exact ⟨g0, h0, sub g0 m hm⟩

private theorem step_singles {s : Scale} (gs : Good s) (singles : List Mono)
    (hsing : ∀ h, h ∈ singles ↔ [h] ∈ s) :
    Step s (s.filter fun g => !g.any fun m => singles.any fun h => Mono.le m h && g != [h]) := by
  set t := s.filter fun g => !g.any fun m => singles.any fun h => Mono.le m h && g != [h] with ht
  have removed : ∀ g ∈ s, g ∉ t → ∃ m ∈ g, ∃ h ∈ singles, Mono.le m h = true ∧ g ≠ [h] := by
    intro g hg ng
    rw [ht, List.mem_filter] at ng
    simpa [hg] using ng
  have w : ∀ h ∈ singles, Mono.wf h = true := fun h hh => (gs.2 _ ((hsing h).1 hh)).2 h List.mem_cons_self
  have top : ∀ h ∈ singles, ∃ k ∈ singles, [k] ∈ t ∧ Mono.le h k = true := by
    refine exists_end singles (fun a b => Mono.le b a = true) (fun k => [k] ∈ t) (fun a ha => le_refl_wf (w a ha))
      (fun a ha b hb c hc ab bc => le_trans_wf (w c hc) (w b hb) (w a ha) bc ab)
      (fun a ha b hb ab ba => le_antisymm_wf (w a ha) (w b hb) ba ab) fun h hh nt => ?_
    obtain ⟨m, hm, k, hk, le, ne⟩ := removed _ ((hsing h).1 hh) nt
    rw [List.mem_singleton] at hm
    exact ⟨k, hk, fun e => ne (e ▸ rfl), hm ▸ le⟩
  have dom : Dom s t := by
    intro r hr g hg
    by_cases hgt : g ∈ t
    · exact ⟨g, hgt, le_rfl⟩
    obtain ⟨m, hm, h, hh, le, _⟩ := removed g hg hgt
    obtain ⟨k, hk, kt, hk'⟩ := top h hh
    have wm := (gs.2 g hg).2 m hm
    refine ⟨[k], kt, (gval_le hm).trans ?_⟩
    exact (val_le wm (w h hh) le hr).trans (val_le (w h hh) (w k hk) hk' hr)
  have sub : ∀ g ∈ t, g ∈ s := fun g hg => (List.mem_filter.1 hg).1
  have good : Good t := by
    refine ⟨?_, fun g hg => gs.2 g (sub g hg)⟩
    obtain ⟨g, hg⟩ := List.exists_mem_of_ne_nil s gs.1
    obtain ⟨h, hh, _⟩ := dom (fun _ => 0) (fun _ => le_rfl) g hg
    exact List.ne_nil_of_mem hh
  exact step_of_dom gs.1 good dom (Dom.of_subset sub) fun g hg m hm => ⟨g, sub g hg, hm⟩

/-! ## The trimming phases -/

private theorem trimGroup_spec {g out : Group} (h : Answers (trimGroup g) out) (hg : g ≠ [])
    (w : ∀ m ∈ g, Mono.wf m = true) :
    out ≠ [] ∧ (∀ m ∈ out, m ∈ g) ∧ ∀ r : Int → ℝ, (∀ i, 0 ≤ r i) → gval r out = gval r g := by
  have gs := good_single hg w
  have u := step_undominated gs
  have une : undominated g ≠ [] := (u.1.2 (undominated g) (by simp)).1
  have usub : ∀ m ∈ undominated g, m ∈ g := fun m hm => (List.mem_filter.1 hm).1
  unfold trimGroup at h
  refine answers_foldlM (fun _ b => b ≠ [] ∧ (∀ m ∈ b, m ∈ g) ∧
    ∀ r : Int → ℝ, (∀ i, 0 ≤ r i) → gval r b = gval r g) _ [] _ _ h ⟨une, usub, fun r hr => u.2.1 r hr⟩ ?_
  intro _ b m c hm ⟨bne, bsub, bval⟩ hc
  dsimp only at hc
  split at hc
  · rw [← hc.pure]
    exact ⟨bne, bsub, bval⟩
  rename_i hrest
  obtain ⟨x, hx, hc⟩ := hc.bind
  cases x with
  | false =>
    rw [← hc.pure]
    exact ⟨bne, bsub, bval⟩
  | true =>
    rw [← hc.pure]
    have rne : b.filter (· != m) ≠ [] := by simpa only [List.isEmpty_iff] using hrest
    have rsub : ∀ y ∈ b.filter (· != m), y ∈ b := fun y hy => (List.mem_filter.1 hy).1
    refine ⟨rne, fun y hy => bsub y (rsub y hy), fun r hr => ?_⟩
    have le : gval r (b.filter (· != m)) ≤ val r m :=
      below_true hx (by simp) (good_single rne fun y hy => w y (bsub y (rsub y hy))).2
        (good_mono (w m (usub m hm))).2 hr
    rw [← bval r hr]
    refine le_antisymm (le_gval bne fun y hy => ?_) (gval_subset rne rsub)
    by_cases e : y = m
    · exact e ▸ le
    · exact gval_le (List.mem_filter.2 ⟨hy, by simpa using e⟩)

private theorem step_trimGroups {s out : Scale} (h : Answers (s.mapM trimGroup) out) (gs : Good s) : Step s out := by
  obtain ⟨fwd, bwd⟩ := answers_mapM s out h
  have spec : ∀ g ∈ s, ∀ g', Answers (trimGroup g) g' →
      g' ≠ [] ∧ (∀ m ∈ g', m ∈ g) ∧ ∀ r : Int → ℝ, (∀ i, 0 ≤ r i) → gval r g' = gval r g :=
    fun g hg g' h => trimGroup_spec h (gs.2 g hg).1 (gs.2 g hg).2
  have good : Good out := by
    refine ⟨?_, fun g' hg' => ?_⟩
    · obtain ⟨g, hg⟩ := List.exists_mem_of_ne_nil s gs.1
      obtain ⟨g', hg', _⟩ := fwd g hg
      exact List.ne_nil_of_mem hg'
    · obtain ⟨g, hg, h⟩ := bwd g' hg'
      have sp := spec g hg g' h
      exact ⟨sp.1, fun m hm => (gs.2 g hg).2 m (sp.2.1 m hm)⟩
  apply step_of_dom gs.1 good
  · intro r hr g hg
    obtain ⟨g', hg', h⟩ := fwd g hg
    exact ⟨g', hg', ((spec g hg g' h).2.2 r hr).ge⟩
  · intro r hr g' hg'
    obtain ⟨g, hg, h⟩ := bwd g' hg'
    exact ⟨g, hg, ((spec g hg g' h).2.2 r hr).le⟩
  · intro g' hg' m hm
    obtain ⟨g, hg, h⟩ := bwd g' hg'
    exact ⟨g, hg, (spec g hg g' h).2.1 m hm⟩

/-- Dropping a group that lies below the others keeps every group dominated. -/
private theorem dom_erase {t u : Scale} {h : Group} (ch : Canonical [h]) (cu : Canonical (u.filter (· != h)))
    (b : Answers (below [h] (u.filter (· != h))) true) (hsub : ∀ x ∈ u.filter (· != h), x ∈ t)
    (hrest : ∀ x ∈ u, x ≠ h → x ∈ t) : Dom u t := by
  intro r hr x hx
  by_cases e : x = h
  · have ne : u.filter (· != h) ≠ [] := fun n => below_nil (n ▸ b)
    have le : gval r h ≤ sval r (u.filter (· != h)) := below_true b (by simp) ch cu hr
    obtain ⟨y, hy, ey⟩ := exists_sval_eq (r := r) ne
    exact ⟨y, hsub y hy, e ▸ ey ▸ le⟩
  · exact ⟨x, hrest x hx e, le_rfl⟩

private theorem step_insertGroups {s out : Scale} (h : Answers (insertGroups s) out) (gs : Good s) :
    Step s out := by
  unfold insertGroups at h
  set l := s.mergeSort fun g h => g.length ≤ h.length with hl
  have lmem : ∀ g, g ∈ l ↔ g ∈ s := fun g => List.mem_mergeSort
  have lne : l ≠ [] := by
    obtain ⟨g, hg⟩ := List.exists_mem_of_ne_nil s gs.1
    exact List.ne_nil_of_mem ((lmem g).2 hg)
  have canon : ∀ t : Scale, (∀ g ∈ t, g ∈ s) → Canonical t := fun t ht g hg => gs.2 g (ht g hg)
  have inv : (l ≠ [] → out ≠ []) ∧ (∀ k ∈ out, k ∈ s) ∧ Dom l out := by
    refine answers_foldlM (fun pre kept => (pre ≠ [] → kept ≠ []) ∧ (∀ k ∈ kept, k ∈ s) ∧ Dom pre kept)
      l [] [] out h ⟨by simp, by simp, fun _ _ _ hg => by simp at hg⟩ ?_
    intro pre kept g c hg ⟨kne, ksub, kdom⟩ hc
    have gin : g ∈ s := (lmem g).1 hg
    have cg : Canonical [g] := canon _ (by simpa using gin)
    -- the step that adds `g`
    have add : ∀ c, Answers (do
        let kept' ← kept.foldlM (init := kept) fun kept h => do
          if ← below [h] ((kept ++ [g]).filter (· != h)) then pure (kept.erase h) else pure kept
        pure (kept' ++ [g])) c →
          (pre ++ [g] ≠ [] → c ≠ []) ∧ (∀ k ∈ c, k ∈ s) ∧ Dom (pre ++ [g]) c := by
      intro c hc
      obtain ⟨acc, hf, hc⟩ := hc.bind
      have q : (∀ k ∈ acc, k ∈ kept) ∧ Dom (kept ++ [g]) (acc ++ [g]) := by
        refine answers_foldlM (fun _ acc => (∀ k ∈ acc, k ∈ kept) ∧ Dom (kept ++ [g]) (acc ++ [g]))
          kept [] kept acc hf ⟨fun _ hk => hk, Dom.of_subset fun _ hx => hx⟩ ?_
        intro _ a x c' hx ⟨asub, adom⟩ hc'
        obtain ⟨b, hb, hc'⟩ := hc'.bind
        cases b with
        | false =>
          rw [← hc'.pure]
          exact ⟨asub, adom⟩
        | true =>
          rw [← hc'.pure]
          refine ⟨fun k hk => asub k (List.mem_of_mem_erase hk), adom.trans ?_⟩
          have asg : ∀ y ∈ a ++ [g], y ∈ s := by
            intro y hy
            rcases List.mem_append.1 hy with hy | hy
            · exact ksub y (asub y hy)
            · rw [List.mem_singleton] at hy
              exact hy ▸ gin
          have keep : ∀ y ∈ a ++ [g], y ≠ x → y ∈ a.erase x ++ [g] := by
            intro y hy ne
            rcases List.mem_append.1 hy with hy | hy
            · exact List.mem_append_left _ ((List.mem_erase_of_ne ne).2 hy)
            · exact List.mem_append_right _ hy
          refine dom_erase (canon _ (by simpa using ksub x hx))
            (canon _ fun y hy => asg y (List.mem_filter.1 hy).1) hb (fun y hy => ?_) keep
          obtain ⟨hy, ne⟩ := List.mem_filter.1 hy
          exact keep y hy (by simpa using ne)
      rw [← hc.pure]
      refine ⟨by simp, fun k hk => ?_, ?_⟩
      · rcases List.mem_append.1 hk with hk | hk
        · exact ksub k (q.1 k hk)
        · rw [List.mem_singleton] at hk
          exact hk ▸ gin
      · refine Dom.trans (t := kept ++ [g]) (fun r hr x hx => ?_) q.2
        rcases List.mem_append.1 hx with hx | hx
        · obtain ⟨y, hy, le⟩ := kdom r hr x hx
          exact ⟨y, List.mem_append_left _ hy, le⟩
        · exact ⟨x, List.mem_append_right _ hx, le_rfl⟩
    dsimp only at hc
    split at hc
    · rename_i hk
      have hk : kept ≠ [] := by simpa using hk
      obtain ⟨b, hb, hc⟩ := hc.bind
      cases b with
      | false => exact add c hc
      | true =>
        rw [← hc.pure]
        refine ⟨fun _ => hk, ksub, fun r hr x hx => ?_⟩
        rcases List.mem_append.1 hx with hx | hx
        · exact kdom r hr x hx
        rw [List.mem_singleton] at hx
        have le : gval r g ≤ sval r kept := below_true hb (by simp) cg (canon _ ksub) hr
        obtain ⟨y, hy, ey⟩ := exists_sval_eq (r := r) hk
        exact ⟨y, hy, hx ▸ ey ▸ le⟩
    · exact add c hc
  obtain ⟨one, sub, dom⟩ := inv
  have good : Good out := ⟨one lne, canon _ sub⟩
  exact step_of_dom gs.1 good ((Dom.of_subset fun g hg => (lmem g).2 hg).trans dom) (Dom.of_subset sub)
    fun g hg m hm => ⟨g, sub g hg, hm⟩

private theorem step_shrink {s : Scale} (gs : Good s) {i : Nat} (hi : i < s.length) {m : Mono}
    (ne : s[i]!.filter (· != m) ≠ []) (b : Answers (below [s[i]!.filter (· != m)] s) true) :
    Step s (s.set i (s[i]!.filter (· != m))) := by
  set fewer := s[i]!.filter (· != m) with hf
  have gi : s[i]! = s[i] := getElem!_pos s i hi
  have fsub : ∀ x ∈ fewer, x ∈ s[i] := fun x hx => gi ▸ (List.mem_filter.1 hx).1
  have wf : ∀ x ∈ fewer, Mono.wf x = true := fun x hx => (gs.2 _ (List.getElem_mem hi)).2 x (fsub x hx)
  have fin : fewer ∈ s.set i fewer := List.mem_set hi fewer
  have good : Good (s.set i fewer) := by
    refine ⟨List.ne_nil_of_mem fin, fun g hg => ?_⟩
    rcases List.mem_or_eq_of_mem_set hg with hg | rfl
    · exact gs.2 g hg
    · exact ⟨ne, wf⟩
  apply step_of_dom gs.1 good
  · intro r _ g hg
    obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.1 hg
    by_cases e : i = j
    · subst e
      exact ⟨fewer, fin, gval_subset ne fsub⟩
    · refine ⟨s[j], List.mem_iff_getElem.2 ⟨j, by simpa using hj, ?_⟩, le_rfl⟩
      rw [List.getElem_set_ne e]
  · intro r hr g hg
    rcases List.mem_or_eq_of_mem_set hg with hg | rfl
    · exact ⟨g, hg, le_rfl⟩
    have le : gval r fewer ≤ sval r s := below_true b (by simp) (good_single ne wf).2 gs.2 hr
    obtain ⟨y, hy, ey⟩ := exists_sval_eq (r := r) gs.1
    exact ⟨y, hy, ey ▸ le⟩
  · intro g hg m hm
    rcases List.mem_or_eq_of_mem_set hg with hg | rfl
    · exact ⟨g, hg, hm⟩
    · exact ⟨_, List.getElem_mem hi, fsub m hm⟩

private theorem step_trimPass {s : Scale} {out : Scale × Bool} (h : Answers (trimPass s) out) (gs : Good s) :
    Step s out.1 := by
  unfold trimPass at h
  obtain ⟨⟨kept, changed⟩, hfold, h⟩ := h.bind
  have first : Step s kept ∧ kept.length = s.length := by
    refine answers_foldlM (fun _ (p : Scale × Bool) => Step s p.1 ∧ p.1.length = s.length)
      _ [] _ _ hfold ⟨⟨gs, fun _ _ => rfl, Supp.of_mem fun G hG _ hm => ⟨G, hG, hm⟩⟩, rfl⟩ ?_
    intro _ p i c hi hp hc
    obtain ⟨k, ch⟩ := p
    have hi : i < s.length := List.mem_range.1 hi
    refine answers_foldlM (fun _ (p : Scale × Bool) => Step s p.1 ∧ p.1.length = s.length)
      _ [] _ _ hc hp ?_
    intro _ p m c _ hp hc
    obtain ⟨k', ch'⟩ := p
    dsimp only at hc
    split at hc
    · rw [← hc.pure]
      exact hp
    rename_i hne
    obtain ⟨b, hb, hc⟩ := hc.bind
    cases b with
    | false =>
      rw [← hc.pure]
      exact hp
    | true =>
      rw [← hc.pure]
      have step := step_shrink hp.1.1 (hp.2.symm ▸ hi) (by simpa only [List.isEmpty_iff] using hne) hb
      exact ⟨hp.1.trans step, by simpa using hp.2⟩
  have gk := first.1.1
  change Answers (if (!changed) = true then _ else _) out at h
  split at h
  · rw [← h.pure]
    exact first.1.trans (step_sorted gk)
  obtain ⟨t, hfold, h⟩ := h.bind
  rw [← h.pure]
  have second : Step kept t := by
    refine answers_foldlM (fun _ t => Step kept t) _ [] _ _ hfold
      ⟨gk, fun _ _ => rfl, Supp.of_mem fun G hG _ hm => ⟨G, hG, hm⟩⟩ ?_
    intro _ a g c hg ha hc
    dsimp only at hc
    split at hc
    · rw [← hc.pure]
      exact ha
    rename_i hne
    obtain ⟨b, hb, hc⟩ := hc.bind
    cases b with
    | false =>
      rw [← hc.pure]
      exact ha
    | true =>
      rw [← hc.pure]
      have rne : a.filter (· != g) ≠ [] := by simpa only [List.isEmpty_iff] using hne
      have rsub : ∀ x ∈ a.filter (· != g), x ∈ a.erase g := by
        intro x hx
        obtain ⟨hx, ne⟩ := List.mem_filter.1 hx
        exact (List.mem_erase_of_ne (by simpa using ne)).2 hx
      have good : Good (a.erase g) := by
        obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil _ rne
        exact ⟨List.ne_nil_of_mem (rsub x hx), fun y hy => ha.1.2 y (List.mem_of_mem_erase hy)⟩
      have dom : Dom a (a.erase g) :=
        dom_erase (fun x hx => gk.2 x (by rwa [List.mem_singleton.1 hx]))
          (fun x hx => ha.1.2 x (List.mem_filter.1 hx).1) hb rsub
          (fun x hx ne => (List.mem_erase_of_ne ne).2 hx)
      exact ha.trans (step_of_dom ha.1.1 good dom (Dom.of_subset fun x hx => List.mem_of_mem_erase hx)
        fun x hx _ hm => ⟨x, List.mem_of_mem_erase hx, hm⟩)
  exact first.1.trans (second.trans (step_sorted second.1))

private theorem step_trim {fuel : Nat} {s out : Scale} (h : Answers (trim fuel s) out) (gs : Good s) :
    Step s out := by
  induction fuel generalizing s with
  | zero => exact h.throw_false.elim
  | succ fuel ih =>
    unfold trim at h
    obtain ⟨⟨kept, changed⟩, hp, h⟩ := h.bind
    have step := step_trimPass hp gs
    dsimp only at h
    split at h
    · exact step.trans (ih h step.1)
    · rw [← h.pure]
      exact step

/-! ## The linear candidate -/

private theorem wfFrom_triples (l : List (Int × Rat)) : ∀ (pre : Array Int) (last : Int),
    (l.map (·.1)).Pairwise (· < ·) → (∀ p ∈ l, last < p.1 ∧ p.2 ≠ 0) →
      Mono.wfFrom (pre ++ (l.flatMap fun p => [p.1, p.2.num, (p.2.den : Int)]).toArray) last pre.size = true := by
  induction l with
  | nil =>
    intro pre last _ _
    rw [Mono.wfFrom]
    simp
  | cons p l ih =>
    intro pre last sorted above
    rw [List.map_cons, List.pairwise_cons] at sorted
    have step := ih (pre ++ #[p.1, p.2.num, (p.2.den : Int)]) p.1 sorted.2 fun q hq =>
      ⟨sorted.1 _ (List.mem_map_of_mem hq), (above q (List.mem_cons_of_mem _ hq)).2⟩
    have e : pre ++ ((p :: l).flatMap fun p => [p.1, p.2.num, (p.2.den : Int)]).toArray
        = (pre ++ #[p.1, p.2.num, (p.2.den : Int)])
          ++ (l.flatMap fun p => [p.1, p.2.num, (p.2.den : Int)]).toArray := by
      apply Array.toList_inj.1
      simp
    rw [e, Mono.wfFrom]
    rw [Array.size_append] at step
    have hp := above p List.mem_cons_self
    have size : pre.size + 2 < ((pre ++ #[p.1, p.2.num, (p.2.den : Int)])
        ++ (l.flatMap fun p => [p.1, p.2.num, (p.2.den : Int)]).toArray).size := by
      simp only [Array.size_append, List.size_toArray, List.length_cons, List.length_nil]
      omega
    rw [dite_eq_left size]
    have g : ∀ (j : Nat) (hj : j < 3), ((pre ++ #[p.1, p.2.num, (p.2.den : Int)])
        ++ (l.flatMap fun p => [p.1, p.2.num, (p.2.den : Int)]).toArray)[pre.size + j]'(by omega)
          = #[p.1, p.2.num, (p.2.den : Int)][j]'(by simpa using hj) := by
      intro j hj
      rw [Array.getElem_append_left (by simpa using hj), Array.getElem_append_right (by omega)]
      simp
    have g0 := g 0 (by omega)
    simp only [Nat.add_zero] at g0
    rw [g0, g 1 (by omega), g 2 (by omega)]
    have red : Nat.gcd p.2.num.natAbs p.2.den = 1 := p.2.reduced
    simpa [hp.1, hp.2, red, p.2.den_pos] using step

private theorem toList_ofValues (xs : List (Int × Rat)) :
    (Mono.ofValues xs).toList = (xs.filter (·.2 != 0)).flatMap fun p => [p.1, p.2.num, (p.2.den : Int)] := by
  have flat : ∀ (xs : List (Int × Rat)) (out : Array Int),
      (xs.foldl (init := out) fun out (x, q) =>
        if q == 0 then out else ((out.push x).push q.num).push q.den).toList
        = out.toList ++ (xs.filter (·.2 != 0)).flatMap fun p => [p.1, p.2.num, (p.2.den : Int)] := by
    intro xs
    induction xs with
    | nil => simp
    | cons p xs ih =>
      intro out
      rw [List.foldl_cons, ih]
      by_cases h : p.2 = 0
      · simp [h]
      · simp [h]
  unfold Mono.ofValues
  rw [flat]
  simp

private theorem wf_ofValues (xs : List (Int × Rat)) (sorted : (xs.map (·.1)).Pairwise (· < ·))
    (nonneg : ∀ p ∈ xs, 0 ≤ p.1) : Mono.wf (Mono.ofValues xs) = true := by
  have e : Mono.ofValues xs
      = #[] ++ ((xs.filter (·.2 != 0)).flatMap fun p => [p.1, p.2.num, (p.2.den : Int)]).toArray := by
    apply Array.toList_inj.1
    rw [toList_ofValues]
    simp
  rw [Mono.wf, e]
  refine wfFrom_triples _ #[] (-1) (sorted.sublist (List.filter_sublist.map _)) fun p hp => ?_
  obtain ⟨hp, ne⟩ := List.mem_filter.1 hp
  have := nonneg p hp
  exact ⟨by omega, by simpa using ne⟩

private theorem pairwise_dedup (l : List Int) (h : l.Pairwise (· ≤ ·)) : (dedup l).Pairwise (· < ·) := by
  fun_induction dedup l with
  | case1 a b rest _ ih => exact ih h.of_cons
  | case2 a b rest hab ih =>
    rw [List.pairwise_cons] at h
    refine List.pairwise_cons.2 ⟨fun x hx => ?_, ih h.2⟩
    have ne : a ≠ b := by simpa using hab
    have ab : a < b := lt_of_le_of_ne (h.1 b List.mem_cons_self) ne
    rcases List.mem_cons.1 ((mem_dedup _ _).1 hx) with rfl | hx
    · exact ab
    · exact ab.trans_le (List.rel_of_pairwise_cons h.2 hx)
  | case3 l hl =>
    match l, hl with
    | [], _ => exact List.Pairwise.nil
    | [a], _ => exact List.pairwise_singleton _ _
    | a :: b :: rest, hl => exact (hl a b rest rfl).elim

private theorem wf_linear {s : Scale} (cs : Canonical s) (v : Int → Rat) :
    Mono.wf (Mono.ofValues ((dedup ((s.flatMap fun g => g.flatMap fun m => (Mono.axes m).toList).mergeSort
      (· ≤ ·))).map fun x => (x, v x))) = true := by
  apply wf_ofValues
  · rw [List.map_map]
    have id : ((fun p : Int × Rat => p.1) ∘ fun x => (x, v x)) = id := rfl
    rw [id, List.map_id]
    apply pairwise_dedup
    have := List.pairwise_mergeSort (le := fun a b : Int => decide (a ≤ b))
      (fun a b c ab bc => by
        simp only [decide_eq_true_eq] at ab bc ⊢
        omega)
      (fun a b => by
        simp only [Bool.or_eq_true, decide_eq_true_eq]
        omega)
      (s.flatMap fun g => g.flatMap fun m => (Mono.axes m).toList)
    simpa using this
  · intro p hp
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hp
    rw [mem_dedup, List.mem_mergeSort, List.mem_flatMap] at hx
    obtain ⟨g, hg, hx⟩ := hx
    obtain ⟨m, hm, hx⟩ := List.mem_flatMap.1 hx
    have wm := (cs g hg).2 m hm
    have ne := (mem_axes wm x).1 hx
    by_contra neg
    exact ne (get_of_not_mem fun p hp e => neg (e ▸ ((pairs_wf wm).2 p hp).1))

private theorem getFrom_triples (x : Int) (l : List (Int × Rat)) : ∀ (pre : Array Int),
    Mono.getFrom (pre ++ (l.flatMap fun p => [p.1, p.2.num, (p.2.den : Int)]).toArray) x pre.size ≠ 0 →
      x ∈ l.map (·.1) := by
  induction l with
  | nil =>
    intro pre h
    rw [Mono.getFrom] at h
    simp at h
  | cons p l ih =>
    intro pre h
    have e : pre ++ ((p :: l).flatMap fun p => [p.1, p.2.num, (p.2.den : Int)]).toArray
        = (pre ++ #[p.1, p.2.num, (p.2.den : Int)])
          ++ (l.flatMap fun p => [p.1, p.2.num, (p.2.den : Int)]).toArray := by
      apply Array.toList_inj.1
      simp
    rw [e, Mono.getFrom] at h
    have size : pre.size + 2 < ((pre ++ #[p.1, p.2.num, (p.2.den : Int)])
        ++ (l.flatMap fun p => [p.1, p.2.num, (p.2.den : Int)]).toArray).size := by
      simp only [Array.size_append, List.size_toArray, List.length_cons, List.length_nil]
      omega
    have first : ((pre ++ #[p.1, p.2.num, (p.2.den : Int)])
        ++ (l.flatMap fun p => [p.1, p.2.num, (p.2.den : Int)]).toArray)[pre.size]'(by omega) = p.1 := by
      rw [Array.getElem_append_left (by simp), Array.getElem_append_right (by omega)]
      simp
    rw [dite_eq_left size, first] at h
    rw [List.map_cons, List.mem_cons]
    split at h
    · rename_i hx
      exact Or.inl (eq_of_beq hx).symm
    · have step := ih (pre ++ #[p.1, p.2.num, (p.2.den : Int)])
      rw [Array.size_append] at step
      exact Or.inr (step h)

private theorem mem_of_get_ofValues {xs : List (Int × Rat)} {x : Int} (h : Mono.get (Mono.ofValues xs) x ≠ 0) :
    x ∈ xs.map (·.1) := by
  have e : Mono.ofValues xs
      = #[] ++ ((xs.filter (·.2 != 0)).flatMap fun p => [p.1, p.2.num, (p.2.den : Int)]).toArray := by
    apply Array.toList_inj.1
    rw [toList_ofValues]
    simp
  rw [e] at h
  exact (List.filter_sublist.map _).subset (getFrom_triples x _ #[] h)

private theorem supp_linear {s : Scale} (cs : Canonical s) (v : Int → Rat) :
    Supp s [[Mono.ofValues ((dedup ((s.flatMap fun g => g.flatMap fun m => (Mono.axes m).toList).mergeSort
      (· ≤ ·))).map fun x => (x, v x))]] := by
  intro G hG m hm i hi
  rw [List.mem_singleton] at hG
  subst hG
  rw [List.mem_singleton] at hm
  subst hm
  have := mem_of_get_ofValues hi
  rw [List.map_map] at this
  have id : ((fun p : Int × Rat => p.1) ∘ fun x => (x, v x)) = id := rfl
  rw [id, List.map_id, mem_dedup, List.mem_mergeSort, List.mem_flatMap] at this
  obtain ⟨g, hg, h⟩ := this
  obtain ⟨m, hm, h⟩ := List.mem_flatMap.1 h
  exact ⟨g, hg, m, hm, (mem_axes ((cs g hg).2 m hm) i).1 h⟩

/-! ## The normal form -/

private theorem step_normal {fuel : Nat} {s out : Scale} (h : Answers (normal fuel s) out) (gs : Good s) :
    Step s out := by
  induction fuel generalizing s out with
  | zero => exact h.throw_false.elim
  | succ fuel ih =>
    unfold normal at h
    extract_lets groups0 singles groups at h
    have s1 := step_sorted gs
    have s2 := s1.trans (step_undominated s1.1)
    have s3 : Step s groups0 := s2.trans (step_sorted s2.1)
    have s4 : Step s groups := by
      refine s3.trans (step_singles s3.1 singles fun h => ?_)
      simp only [singles, List.mem_filterMap]
      constructor
      · rintro ⟨g, hg, e⟩
        split at e
        · cases e
          exact hg
        · cases e
      · exact fun hh => ⟨_, hh, rfl⟩
    obtain ⟨trimmed, htrim, h⟩ := h.bind
    have s5 := s4.trans (step_trimGroups htrim s4.1)
    have s6 := s5.trans (step_sorted s5.1)
    obtain ⟨inserted, hins, h⟩ := h.bind
    have s7 := s6.trans (step_insertGroups hins s6.1)
    have s8 := s7.trans (step_sorted s7.1)
    obtain ⟨kept, hkept, h⟩ := h.bind
    have sk : Step s kept := s8.trans (step_trim hkept s8.1)
    have gk := sk.1
    split at h
    · rw [← h.pure]
      exact sk
    extract_lets axes linear done monos underPass at h
    have glin : Good [[linear]] := good_mono (wf_linear gk.2 (value kept))
    -- a scale `same` as the kept one
    have equal : ∀ t, Good t → Supp kept t → Answers (same kept t) true → Step s t := fun t gt sup e =>
      sk.trans ⟨gt, fun r hr => (same_true e gk.1 gt.1 gk.2 gt.2 hr).symm, sup⟩
    obtain ⟨b, hb, h⟩ := h.bind
    cases b with
    | true =>
      rw [ite_eq_left rfl] at h
      rw [← h.pure]
      exact equal _ glin (supp_linear gk.2 (value kept)) hb
    | false =>
      rw [ite_eq_right Bool.false_ne_true] at h
      split at h
      swap
      · rw [← h.pure]
        exact sk
      have wm : ∀ m ∈ monos, Mono.wf m = true := by
        intro m hm
        obtain ⟨g, hg, hm⟩ := List.mem_flatten.1 (List.mem_eraseDups.1 hm)
        exact (gk.2 g hg).2 m hm
      obtain ⟨above, habove, h⟩ := h.bind
      have asub := answers_filterM habove
      have hrest : ∀ u, Answers (underPass u) out → Step s out := by
        intro u h
        obtain ⟨under, hunder, h⟩ := h.bind
        have usub := answers_filterM hunder
        extract_lets singletons at h
        split at h
        swap
        · rw [← h.pure]
          exact sk
        rename_i hne
        have gu : Good singletons := by
          refine ⟨by simpa using hne, fun g hg => ?_⟩
          obtain ⟨m, hm, rfl⟩ := List.mem_map.1 hg
          exact (good_mono (wm m (usub m hm))).2 _ List.mem_cons_self
        have su : Supp kept singletons := Supp.of_mem fun g hg x hx => by
          obtain ⟨m, hm, rfl⟩ := List.mem_map.1 hg
          rw [List.mem_singleton] at hx
          exact List.mem_flatten.1 (List.mem_eraseDups.1 (hx ▸ usub m hm))
        obtain ⟨b, hb, h⟩ := h.bind
        cases b with
        | true =>
          have e := equal _ gu su hb
          exact e.trans (ih h e.1)
        | false =>
          rw [← h.pure]
          exact sk
      split at h
      swap
      · exact hrest () h
      rename_i hne
      have ga : Good [above] := good_single (by simpa using hne) fun m hm => wm m (asub m hm)
      have sa : Supp kept [above] := Supp.of_mem fun g hg x hx => by
        rw [List.mem_singleton] at hg
        exact List.mem_flatten.1 (List.mem_eraseDups.1 (asub x (hg ▸ hx)))
      obtain ⟨b, hb, h⟩ := h.bind
      cases b with
      | true =>
        have e := equal _ ga sa hb
        exact e.trans (ih h e.1)
      | false => exact hrest () h

theorem normal_sval {fuel : Nat} {s out : Scale} (h : Answers (normal fuel s) out) (hs : s ≠ [])
    (cs : Canonical s) (hr : ∀ i, 0 ≤ r i) : sval r out = sval r s :=
  (step_normal h ⟨hs, cs⟩).2.1 r hr

theorem normal_canonical {fuel : Nat} {s out : Scale} (h : Answers (normal fuel s) out) (hs : s ≠ [])
    (cs : Canonical s) : out ≠ [] ∧ Canonical out :=
  (step_normal h ⟨hs, cs⟩).1

/-- The empty scale is its own normal form. -/
private theorem normal_nil {fuel : Nat} {out : Scale} (h : Answers (normal fuel []) out) : out = [] := by
  cases fuel with
  | zero => exact h.throw_false.elim
  | succ fuel =>
    have e : normal (fuel + 1) [] = pure [] := by
      simp [normal, sorted, dedup, insertGroups, trim, trimPass, same, below, violation, firstSome, search]
    rw [e] at h
    exact h.pure.symm

/-- The normal form names no axis its scale does not. -/
theorem normal_support {fuel : Nat} {s out : Scale} (h : Answers (normal fuel s) out) (cs : Canonical s) :
    ∀ G ∈ out, ∀ m ∈ G, ∀ i, Mono.get m i ≠ 0 → ∃ G' ∈ s, ∃ m' ∈ G', Mono.get m' i ≠ 0 := by
  by_cases hs : s = []
  · subst hs
    rw [normal_nil h]
    simp
  exact (step_normal h ⟨hs, cs⟩).2.2

/-- The normal form keeps the value `Core/Scale.lean` gives a scale's image over names. -/
theorem normal_toExp {fuel : Nat} {s out : Scale} {names : Array String} (h : Answers (normal fuel s) out)
    (hne : s ≠ []) (cs : Canonical s) (hn : Ordered names) (hs : ∀ G ∈ s, ∀ m ∈ G, Named names m)
    (A : Finset String) (hA : ∀ x ∈ names.toList, x ∈ A) (r : String → ℝ) (hr : ∀ x, 0 ≤ r x) :
    Core.Scale.sval A r (out.map (·.map (toExp names))) = Core.Scale.sval A r (s.map (·.map (toExp names))) := by
  have co := (normal_canonical h hne cs).2
  have named : ∀ G ∈ out, ∀ m ∈ G, Named names m := by
    intro G hG m hm p hp
    have wm := (co G hG).2 m hm
    have ne : Mono.get m p.1 ≠ 0 := get_of_mem wm hp ▸ ((pairs_wf wm).2 p hp).2
    obtain ⟨G', hG', m', hm', ne'⟩ := normal_support h cs G hG m hm p.1 ne
    by_contra neg
    exact ne' (get_of_not_mem fun q hq e => neg (e ▸ hs G' hG' m' hm' q hq))
  rw [sval_toExp hn (fun G hG m hm => ⟨(co G hG).2 m hm, named G hG m hm⟩) A hA r,
    sval_toExp hn (fun G hG m hm => ⟨(cs G hG).2 m hm, hs G hG m hm⟩) A hA r]
  exact normal_sval h hne cs fun _ => hr _

end TensorEngine.Core.Flat
