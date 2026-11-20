import Mathlib.Order.FixedPoints
import Mathlib.Tactic.Linarith
import TensorEngine.Generated.Fixpoint
import TensorEngine.Proofs.Fixpoint.Defs

namespace TensorEngine

open Fixpoint

private theorem list_argmin {α : Type*} (f : α → ℝ) {xs : List α} (hne : xs ≠ []) :
    ∃ p ∈ xs, xs.argmin f = some p ∧ ∀ q ∈ xs, f p ≤ f q := by
  classical
  have hsome : xs.argmin f ≠ none := fun h => hne (List.argmin_eq_none.mp h)
  obtain ⟨p, h⟩ := Option.ne_none_iff_exists'.mp hsome
  have hp := List.argmin_eq_some_iff.mp h
  exact ⟨p, hp.1, h, hp.2.1⟩

private theorem groupMin_attained {f : (ℝ × ℝ) → ℝ} {g : List (ℝ × ℝ)} (hne : g ≠ []) :
    ∃ p ∈ g, groupMin f g = f p ∧ ∀ q ∈ g, f p ≤ f q := by
  obtain ⟨p, hp, h, hmin⟩ := list_argmin f hne
  exact ⟨p, hp, by simp [groupMin, h], hmin⟩

private theorem groupMin_le_iff {f : (ℝ × ℝ) → ℝ} {g : List (ℝ × ℝ)} {v : ℝ} (hne : g ≠ []) :
    groupMin f g ≤ v ↔ ∃ p ∈ g, f p ≤ v := by
  obtain ⟨p, hp, heq, hmin⟩ := groupMin_attained (f := f) hne
  rw [heq]
  exact ⟨fun h => ⟨p, hp, h⟩, fun ⟨q, hq, h⟩ => (hmin q hq).trans h⟩

private theorem le_groupMin_iff {f : (ℝ × ℝ) → ℝ} {g : List (ℝ × ℝ)} {v : ℝ} (hne : g ≠ []) :
    v ≤ groupMin f g ↔ ∀ p ∈ g, v ≤ f p := by
  obtain ⟨p, hp, heq, hmin⟩ := groupMin_attained (f := f) hne
  rw [heq]
  exact ⟨fun h q hq => h.trans (hmin q hq), fun h => h p hp⟩

private theorem maxGroupMin_le_iff (f : (ℝ × ℝ) → ℝ) (gs : Groups) (v : ℝ) :
    maxGroupMin f gs ≤ v ↔ 0 ≤ v ∧ ∀ g ∈ gs, groupMin f g ≤ v := by
  induction gs with
  | nil => simp [maxGroupMin]
  | cons g gs ih =>
    change max (groupMin f g) (maxGroupMin f gs) ≤ v ↔ _
    rw [max_le_iff, ih, List.forall_mem_cons]
    exact and_left_comm

private theorem le_maxGroupMin_iff (f : (ℝ × ℝ) → ℝ) (gs : Groups) (v : ℝ) :
    v ≤ maxGroupMin f gs ↔ v ≤ 0 ∨ ∃ g ∈ gs, v ≤ groupMin f g := by
  induction gs with
  | nil => simp [maxGroupMin]
  | cons g gs ih =>
    change v ≤ max (groupMin f g) (maxGroupMin f gs) ↔ _
    rw [le_max_iff, ih]
    constructor
    · rintro (h | h0 | ⟨g', hg', h⟩)
      · exact Or.inr ⟨g, List.mem_cons.mpr (Or.inl rfl), h⟩
      · exact Or.inl h0
      · exact Or.inr ⟨g', List.mem_cons.mpr (Or.inr hg'), h⟩
    · rintro (h0 | ⟨g', hg', h⟩)
      · exact Or.inr (Or.inl h0)
      · rcases List.mem_cons.mp hg' with rfl | hg'
        · exact Or.inl h
        · exact Or.inr (Or.inr ⟨g', hg', h⟩)

private theorem step_spec {gs : Groups} (hne : ∀ g ∈ gs, g ≠ []) (v : ℝ) :
    (Pre gs v ↔ step gs v ≤ v) ∧ (Post gs v ↔ v ≤ step gs v) := by
  constructor
  · rw [Pre, step, maxGroupMin_le_iff]
    exact ⟨fun h => ⟨h.1, fun g hg => (groupMin_le_iff (hne g hg)).2 (h.2 g hg)⟩,
      fun h => ⟨h.1, fun g hg => (groupMin_le_iff (hne g hg)).1 (h.2 g hg)⟩⟩
  · rw [Post, step, le_maxGroupMin_iff]
    constructor
    · rintro (h0 | ⟨g, hg, h⟩)
      · exact Or.inl h0
      · exact Or.inr ⟨g, hg, (le_groupMin_iff (hne g hg)).2 h⟩
    · rintro (h0 | ⟨g, hg, h⟩)
      · exact Or.inl h0
      · exact Or.inr ⟨g, hg, (le_groupMin_iff (hne g hg)).1 h⟩

private theorem candidate_min_exists (gs : Groups) (hex : ∃ k ∈ candidates gs, Pre gs k) :
    ∃ k ∈ candidates gs, Pre gs k ∧ ∀ k' ∈ candidates gs, Pre gs k' → k ≤ k' := by
  classical
  let found := (candidates gs).filter (fun k => decide (Pre gs k))
  have hmem (k : ℝ) : k ∈ found ↔ k ∈ candidates gs ∧ Pre gs k := by
    simp only [found, List.mem_filter, decide_eq_true_eq]
  have hne : found ≠ [] := by
    obtain ⟨k, hk, hpre⟩ := hex
    have hfound := (hmem k).2 ⟨hk, hpre⟩
    intro hnil
    exact List.not_mem_nil (hnil ▸ hfound)
  obtain ⟨k, hk, _, hmin⟩ := list_argmin (fun k : ℝ => k) hne
  obtain ⟨hkc, hpre⟩ := (hmem k).1 hk
  exact ⟨k, hkc, hpre, fun k' hk' hpre' => hmin k' ((hmem k').2 ⟨hk', hpre'⟩)⟩

private theorem zero_mem_candidates (gs : Groups) : (0 : ℝ) ∈ candidates gs := by
  unfold candidates
  exact List.mem_cons.mpr (Or.inl rfl)

private theorem threshold_mem_candidates {gs : Groups} {g : List (ℝ × ℝ)} {p : ℝ × ℝ}
    (hg : g ∈ gs) (hp : p ∈ g) (ha : p.1 < 1) : p.2 / (1 - p.1) ∈ candidates gs := by
  unfold candidates
  refine List.mem_cons.mpr (Or.inr (List.mem_map.mpr ⟨p, ?_, rfl⟩))
  exact List.mem_filter.mpr ⟨List.mem_flatten.mpr ⟨g, hg, hp⟩, decide_eq_true ha⟩

private theorem mem_candidates_cons {gs : Groups} {u : ℝ} (g : List (ℝ × ℝ)) (hu : u ∈ candidates gs) :
    u ∈ candidates (g :: gs) := by
  unfold candidates at hu ⊢
  rw [List.flatten_cons, List.filter_append, List.map_append]
  rcases List.mem_cons.mp hu with h | h
  · exact List.mem_cons.mpr (Or.inl h)
  · exact List.mem_cons.mpr (Or.inr (List.mem_append.mpr (Or.inr h)))

private theorem threshold_iff {p : ℝ × ℝ} {x : ℝ} (ha : p.1 < 1) :
    p.2 / (1 - p.1) ≤ x ↔ p.2 + p.1 * x ≤ x := by
  rw [div_le_iff₀' (sub_pos.mpr ha), sub_mul, one_mul, le_sub_iff_add_le]

private theorem slope_one_iff {p : ℝ × ℝ} {k : ℝ} (ha : p.1 = 1) :
    p.2 ≤ 0 ↔ p.2 + p.1 * k ≤ k := by
  rw [ha, one_mul]
  constructor <;> intro h <;> linarith only [h]

private theorem holdsPiece_iff (p : ℝ × ℝ) (k : ℝ) :
    holdsPiece p k ↔ 0 ≤ k ∧ p.2 + p.1 * k ≤ k := by
  have habove (ha : 1 < p.1) : k ≤ p.2 / (1 - p.1) ↔ p.2 + p.1 * k ≤ k := by
    rw [le_div_iff_of_neg' (sub_neg.mpr ha), sub_mul, one_mul, le_sub_iff_add_le]
  unfold holdsPiece
  constructor
  · intro h
    refine ⟨h.1, ?_⟩
    rcases lt_trichotomy p.1 1 with ha | ha | ha
    · exact (threshold_iff (p := p) (x := k) ha).1 (h.2.1 ha)
    · exact (slope_one_iff (p := p) (k := k) ha).1 (h.2.2.1 ha)
    · exact (habove ha).1 (h.2.2.2 ha)
  · intro h
    exact ⟨h.1, fun ha => (threshold_iff (p := p) (x := k) ha).2 h.2,
      fun ha => (slope_one_iff (p := p) (k := k) ha).2 h.2, fun ha => (habove ha).2 h.2⟩

private theorem group_threshold {gs : Groups} {v : ℝ} (hv : Pre gs v) {g : List (ℝ × ℝ)}
    (hg : g ∈ gs) (ha : ∀ p ∈ g, p.1 < 1) : ∃ p ∈ g, p.2 / (1 - p.1) ≤ v := by
  obtain ⟨p, hp, hpv⟩ := hv.2 g hg
  exact ⟨p, hp, (threshold_iff (p := p) (x := v) (ha p hp)).2 hpv⟩

private theorem decidedLower_isLeast {gs : Groups} (decided rest : Groups)
    (hsplit : ∀ g, g ∈ gs ↔ g ∈ decided ∨ g ∈ rest)
    (hdecided : ∀ g ∈ decided, g ≠ [] ∧ ∀ p ∈ g, p.1 < 1)
    (hrest : ∀ g ∈ rest, ∃ p ∈ g, p.2 + p.1 * decidedLower decided ≤ decidedLower decided) :
    IsLeast {v | Pre gs v} (decidedLower decided) := by
  let f (p : ℝ × ℝ) : ℝ := p.2 / (1 - p.1)
  let lower := decidedLower decided
  have hfold := (maxGroupMin_le_iff f decided lower).1
    (show maxGroupMin f decided ≤ lower from le_rfl)
  have hpre : Pre gs lower := by
    refine ⟨hfold.1, ?_⟩
    intro g hg
    rcases (hsplit g).1 hg with hgd | hgr
    · obtain ⟨hne, ha⟩ := hdecided g hgd
      obtain ⟨p, hp, hpl⟩ := (groupMin_le_iff hne).1 (hfold.2 g hgd)
      exact ⟨p, hp, (threshold_iff (p := p) (x := lower) (ha p hp)).1 hpl⟩
    · exact hrest g hgr
  refine ⟨hpre, ?_⟩
  intro v hv
  change Pre gs v at hv
  change maxGroupMin f decided ≤ v
  refine (maxGroupMin_le_iff f decided v).2 ⟨hv.1, ?_⟩
  intro g hg
  obtain ⟨hne, ha⟩ := hdecided g hg
  exact (groupMin_le_iff hne).2 (group_threshold hv ((hsplit g).2 (Or.inl hg)) ha)

-- Pick one witness per group at v and keep it valid throughout the interval down to a candidate.
private theorem candidate_interval {gs : Groups} {v : ℝ} (hv : Pre gs v) :
    ∃ u ∈ candidates gs, u ≤ v ∧ ∀ x, u ≤ x → x ≤ v → Pre gs x := by
  induction gs with
  | nil =>
    exact ⟨0, zero_mem_candidates [], hv.1,
      fun x hx _ => ⟨hx, fun _ hg => (List.not_mem_nil hg).elim⟩⟩
  | cons g gs ih =>
    have htail : Pre gs v := ⟨hv.1, fun j hj => hv.2 j (List.mem_cons.mpr (Or.inr hj))⟩
    obtain ⟨u, hu, huv, hi⟩ := ih htail
    have hg : g ∈ g :: gs := List.mem_cons.mpr (Or.inl rfl)
    obtain ⟨p, hp, hpv⟩ := hv.2 g hg
    have hthreshold : ∃ t ∈ candidates (g :: gs), t ≤ v ∧
        ∀ x, t ≤ x → x ≤ v → p.2 + p.1 * x ≤ x := by
      by_cases ha : p.1 < 1
      · exact ⟨_, threshold_mem_candidates hg hp ha, (threshold_iff (p := p) (x := v) ha).2 hpv,
          fun x htx _ => (threshold_iff (p := p) (x := x) ha).1 htx⟩
      · refine ⟨0, zero_mem_candidates _, hv.1, ?_⟩
        intro x _ hxv
        have hmul := mul_le_mul_of_nonneg_left hxv (sub_nonneg.mpr (le_of_not_gt ha))
        rw [sub_mul, sub_mul, one_mul, one_mul] at hmul
        linarith only [hpv, hmul]
    obtain ⟨t, ht, htv, hpiece⟩ := hthreshold
    have hmem : max u t ∈ candidates (g :: gs) := by
      rcases le_total u t with h | h
      · rw [max_eq_right h]
        exact ht
      · rw [max_eq_left h]
        exact mem_candidates_cons g hu
    refine ⟨max u t, hmem, max_le huv htv, ?_⟩
    intro x hx hxv
    have hpre := hi x ((le_max_left u t).trans hx) hxv
    refine ⟨hpre.1, ?_⟩
    intro j hj
    rcases List.mem_cons.mp hj with rfl | hj
    · exact ⟨p, hp, hpiece x ((le_max_right u t).trans hx) hxv⟩
    · exact hpre.2 j hj

private theorem candidate_below {gs : Groups} {v : ℝ} (hv : Pre gs v) :
    ∃ u ∈ candidates gs, Pre gs u ∧ u ≤ v := by
  obtain ⟨u, hu, huv, hi⟩ := candidate_interval hv
  exact ⟨u, hu, hi u le_rfl huv, huv⟩

-- Bound selected pieces strictly below v before evaluating them at the smaller point.
private theorem strict_piece_bound (gs : Groups) {v : ℝ} (hv : 0 < v)
    (h : ∀ g ∈ gs, ∃ p ∈ g, p.2 + p.1 * v < v) :
    ∃ r, 0 ≤ r ∧ r < v ∧ ∀ g ∈ gs, ∃ p ∈ g, p.2 + p.1 * v ≤ r := by
  induction gs with
  | nil => exact ⟨0, le_rfl, hv, fun _ hg => (List.not_mem_nil hg).elim⟩
  | cons g gs ih =>
    obtain ⟨r, hr0, hrv, hr⟩ := ih (fun j hj => h j (List.mem_cons.mpr (Or.inr hj)))
    obtain ⟨p, hp, hpv⟩ := h g (List.mem_cons.mpr (Or.inl rfl))
    refine ⟨max r (p.2 + p.1 * v), hr0.trans (le_max_left _ _), max_lt_iff.mpr ⟨hrv, hpv⟩, ?_⟩
    intro j hj
    rcases List.mem_cons.mp hj with rfl | hj
    · exact ⟨p, hp, le_max_right _ _⟩
    · obtain ⟨q, hq, hqv⟩ := hr j hj
      exact ⟨q, hq, hqv.trans (le_max_left _ _)⟩

private theorem least_candidate_spec {gs : Groups} {k : ℝ}
    (hs : ∀ g ∈ gs, ∀ p ∈ g, 0 ≤ p.1)
    (hleast : ∀ k' ∈ candidates gs, Pre gs k' → k ≤ k') :
    Post gs k ∧ ∀ v, Pre gs v → k ≤ v := by
  have hmin : ∀ v, Pre gs v → k ≤ v := by
    intro v hv
    obtain ⟨u, hu, hpre, huv⟩ := candidate_below hv
    exact (hleast u hu hpre).trans huv
  refine ⟨?_, hmin⟩
  apply Classical.byContradiction
  intro hpost
  have hk0 : 0 < k := lt_of_not_ge (fun h => hpost (Or.inl h))
  have hstrict : ∀ g ∈ gs, ∃ p ∈ g, p.2 + p.1 * k < k := by
    intro g hg
    apply Classical.byContradiction
    intro hn
    exact hpost (Or.inr ⟨g, hg, fun p hp => le_of_not_gt (fun h => hn ⟨p, hp, h⟩)⟩)
  obtain ⟨r, hr0, hrk, hbound⟩ := strict_piece_bound gs hk0 hstrict
  have hr : Pre gs r := by
    refine ⟨hr0, ?_⟩
    intro g hg
    obtain ⟨p, hp, hpr⟩ := hbound g hg
    have hm := mul_le_mul_of_nonneg_left hrk.le (hs g hg p hp)
    exact ⟨p, hp, by linarith⟩
  exact (not_le_of_gt hrk) (hmin r hr)

theorem fixpoint_least_candidate_identity_holds : fixpoint_least_candidate_identity := by
  unfold fixpoint_least_candidate_identity
  intro gs hs
  refine ⟨?_, ?_, ?_, ?_, ?_, candidate_min_exists gs, holdsPiece_iff, ?_, ?_⟩
  · intro k _ _ hleast
    exact least_candidate_spec (k := k) hs hleast
  · intro hn v hv
    obtain ⟨u, hu, hpre, _⟩ := candidate_below hv
    exact hn u hu hpre
  · intro v hv g hg ha
    exact group_threshold hv hg ha
  · intro hne v _
    exact step_spec hne v
  · intro k _ hk hleast
    have hne : ∀ g ∈ gs, g ≠ [] := by
      intro g hg hnil
      obtain ⟨p, hp, _⟩ := hk.2 g hg
      exact List.not_mem_nil (hnil ▸ hp)
    obtain ⟨hpost, hmin⟩ := least_candidate_spec (k := k) hs hleast
    have hstep := step_spec hne k
    refine ⟨le_antisymm (hstep.1.1 hk) (hstep.2.1 hpost), ?_, ⟨hk, fun v hv => hmin v hv⟩⟩
    intro v _ hv
    exact hmin v ((step_spec hne v).1.2 hv.le)
  · intro decided rest hsplit hdecided
    exact decidedLower_isLeast decided rest hsplit hdecided
  · rintro g ⟨p, hp, ha, hc⟩ v _
    exact ⟨p, hp, (slope_one_iff (p := p) (k := v) ha).1 hc⟩

theorem fixpoint_least_candidate_least_pre_fixed_candidate_holds :
    fixpoint_least_candidate_least_pre_fixed_candidate := by
  unfold fixpoint_least_candidate_least_pre_fixed_candidate
  intro gs hs
  have h := fixpoint_least_candidate_identity_holds gs hs
  exact ⟨h.1, h.2.1⟩

theorem fixpoint_least_candidate_threshold_lower_bound_holds : fixpoint_least_candidate_threshold_lower_bound := by
  unfold fixpoint_least_candidate_threshold_lower_bound
  intro gs hs
  exact (fixpoint_least_candidate_identity_holds gs hs).2.2.1

theorem fixpoint_bekic_identity_holds : fixpoint_bekic_identity := by
  unfold fixpoint_bekic_identity
  intro α β _ _ F hF
  let f (z : β) : α →o α :=
    ⟨fun a => (F (a, z)).1, fun a b hab =>
      (Prod.le_def.mp (hF (show (a, z) ≤ (b, z) from Prod.le_def.mpr ⟨hab, le_rfl⟩))).1⟩
  let x (z : β) := (f z).lfp
  have hx : Monotone x := by
    intro z t hzt
    change (f z).lfp ≤ (f t).lfp
    apply (OrderHom.lfp (α := α)).monotone
    apply OrderHom.le_def.mpr
    intro a
    exact (Prod.le_def.mp (hF (show (a, z) ≤ (a, t) from Prod.le_def.mpr ⟨le_rfl, hzt⟩))).1
  let g : β →o β :=
    ⟨fun z => (F (x z, z)).2, fun z t hzt =>
      (Prod.le_def.mp (hF (show (x z, z) ≤ (x t, t) from Prod.le_def.mpr ⟨hx hzt, hzt⟩))).2⟩
  let w := g.lfp
  have hfixed : F (x w, w) = (x w, w) := Prod.ext (f w).map_lfp g.map_lfp
  have hleast : IsLeast {p : α × β | F p ≤ p} (x w, w) := by
    refine ⟨hfixed.le, ?_⟩
    intro p hp
    rcases p with ⟨a, b⟩
    change F (a, b) ≤ (a, b) at hp
    obtain ⟨ha, hb⟩ := Prod.le_def.mp hp
    have hxb : x b ≤ a := (f b).lfp_le ha
    have hpair : (x b, b) ≤ (a, b) := Prod.le_def.mpr ⟨hxb, le_rfl⟩
    have hwb : w ≤ b := g.lfp_le ((Prod.le_def.mp (hF hpair)).2.trans hb)
    exact Prod.le_def.mpr ⟨(hx hwb).trans hxb, hwb⟩
  have hinf : sInf {p : α × β | F p ≤ p} = (x w, w) :=
    le_antisymm (sInf_le hleast.1) (le_sInf fun _ hp => hleast.2 hp)
  refine ⟨hinf, hfixed, hleast, ?_⟩
  intro y hy z hz
  have hpre : F (y z, z) ≤ (y z, z) := Prod.le_def.mpr ⟨hy z, hz⟩
  exact ⟨hpre, hleast.2 hpre⟩

theorem fixpoint_bekic_variable_elimination_holds : fixpoint_bekic_variable_elimination :=
  fixpoint_bekic_identity_holds

end TensorEngine
