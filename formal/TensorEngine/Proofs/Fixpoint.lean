import Mathlib.Order.FixedPoints
import Mathlib.Tactic.Linarith
import TensorEngine.Generated.Fixpoint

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

section SweepPhase

variable {σ ι : Type} [DecidableEq σ] [DecidableEq ι] (sweep : σ → σ) (support : σ → Finset ι) (K : ℕ)

/-- Each iteration either reaches a leaf (the unreached ones shrink) or counts: the fuel
    `K * (unreached + 1) + 1 - count` is never exhausted. -/
private theorem sweepPhase_ne_none (leaves : Finset ι) (hsup : ∀ t, support t ⊆ leaves) :
    ∀ (fuel count : ℕ) (seen : Finset ι) (s : σ), count ≤ K →
      K * ((leaves \ seen).card + 1) + 1 ≤ fuel + count → sweepPhase sweep support K fuel count seen s ≠ none := by
  intro fuel
  induction fuel with
  | zero =>
    intro count seen s hc hf
    have : K ≤ K * ((leaves \ seen).card + 1) := Nat.le_mul_of_pos_right K (Nat.succ_pos _)
    omega
  | succ fuel ih =>
    intro count seen s hc hf
    rw [sweepPhase]
    by_cases h1 : K ≤ count
    · simp [h1]
    by_cases h2 : sweep s = s
    · simp [h1, h2]
    simp only [h1, h2, ↓reduceIte]
    by_cases h3 : (support (sweep s) \ seen).Nonempty
    · simp only [h3, ↓reduceIte]
      apply ih _ _ _ (by omega)
      have hlt : (leaves \ (seen ∪ (support (sweep s) \ seen))).card < (leaves \ seen).card := by
        apply Finset.card_lt_card
        rw [Finset.ssubset_iff_of_subset (fun x hx => by simp at hx ⊢; tauto)]
        obtain ⟨x, hx⟩ := h3
        have hxl := hsup _ (Finset.mem_sdiff.mp hx).1
        exact ⟨x, by simp at hx ⊢; tauto, by simp at hx ⊢; tauto⟩
      have e : K * ((leaves \ (seen ∪ (support (sweep s) \ seen))).card + 1)
          ≤ K * (leaves \ seen).card := Nat.mul_le_mul_left K hlt
      have e2 : K * ((leaves \ seen).card + 1) = K * (leaves \ seen).card + K := by rw [Nat.mul_add, Nat.mul_one]
      omega
    · simp only [h3, ↓reduceIte]
      apply ih _ _ _ (by omega)
      have : support (sweep s) \ seen = ∅ := Finset.not_nonempty_iff_eq_empty.mp h3
      simp only [this, Finset.union_empty]
      omega

omit [DecidableEq σ] in
private theorem reached_succ (s : σ) (m : ℕ) :
    reached sweep support s (m + 1) = reached sweep support s m ∪ support (sweep^[m + 1] s) := by
  simp [reached, Finset.range_add_one, Finset.biUnion_insert, Finset.union_comm]

/-- Along the loop `seen` is the leaves of the states so far and `count` the trailing sweeps adding none. -/
private theorem sweepPhase_result (s₀ : σ) :
    ∀ (fuel count : ℕ) (seen : Finset ι) (s : σ) (m : ℕ) (r : σ × Bool),
      seen = reached sweep support s₀ m → s = sweep^[m + count] s₀ →
      (∀ i, m < i → i ≤ m + count → support (sweep^[i] s₀) ⊆ seen) →
      sweepPhase sweep support K fuel count seen s = some r → PhaseResult sweep support K s₀ r := by
  intro fuel
  induction fuel with
  | zero => intro _ _ _ _ _ _ _ _ h; simp [sweepPhase] at h
  | succ fuel ih =>
    intro count seen s m r hseen hs hnew h
    rw [sweepPhase] at h
    by_cases h1 : K ≤ count
    · simp only [h1, ↓reduceIte] at h
      cases h
      exact ⟨by simp, fun _ => ⟨m + count, m, by omega, hs, fun i hi hj => hseen ▸ hnew i hi hj⟩⟩
    simp only [h1, ↓reduceIte] at h
    by_cases h2 : sweep s = s
    · simp only [h2, ↓reduceIte] at h
      cases h
      exact ⟨fun _ => h2, by simp⟩
    simp only [h2, ↓reduceIte] at h
    by_cases h3 : (support (sweep s) \ seen).Nonempty
    · simp only [h3, ↓reduceIte] at h
      have hnext : sweep s = sweep^[m + count + 1] s₀ := by
        rw [hs, Function.iterate_succ_apply']
      have hU : reached sweep support s₀ (m + count) = seen := by
        subst hseen
        clear hs h h3 h2 h1 hnext
        induction count with
        | zero => rfl
        | succ c ihc =>
          rw [← add_assoc, reached_succ, ihc (fun i h1 h2 => hnew i h1 (by omega))]
          exact Finset.union_eq_left.mpr (hnew _ (by omega) le_rfl)
      refine ih _ _ _ (m + count + 1) r ?_ ?_ (fun i hi hj => by omega) h
      · rw [reached_succ, hU, ← hnext]
        simp
      · simpa [add_assoc] using hnext
    · simp only [h3, ↓reduceIte] at h
      have hempty : support (sweep s) \ seen = ∅ := Finset.not_nonempty_iff_eq_empty.mp h3
      have hnext : sweep s = sweep^[m + (count + 1)] s₀ := by
        rw [← add_assoc, hs, Function.iterate_succ_apply']
      have hsub := Finset.sdiff_eq_empty_iff_subset.mp hempty
      rw [hempty, Finset.union_empty] at h
      refine ih _ _ _ m r hseen hnext ?_ h
      intro i hi hj
      by_cases hcase : i = m + count + 1
      · have : sweep^[i] s₀ = sweep s := by rw [hnext, hcase, add_assoc]
        rw [this]
        exact hsub
      · exact hnew i hi (by omega)

/-- **Sweep phase termination** (`solve.least_swept`): for every sweep map (no monotonicity), with the leaves of
    every state inside `leaves` the phase never runs out of `K * (unreached + 1) + 1` iterations, and its result
    is a fixed point or an iterate whose last `K` sweeps reached no new leaf. -/
theorem sweep_phase_terminates (leaves : Finset ι) (hsup : ∀ t, support t ⊆ leaves) (s : σ) :
    (∀ fuel, K * ((leaves \ support s).card + 1) + 1 ≤ fuel →
      ∃ r, sweepPhase sweep support K fuel 0 (support s) s = some r ∧ PhaseResult sweep support K s r) ∧
    ∃ r, sweepPhase sweep support K (K * (leaves.card + 1) + 1) 0 (support s) s = some r ∧
      PhaseResult sweep support K s r := by
  have key : ∀ fuel, K * ((leaves \ support s).card + 1) + 1 ≤ fuel →
      ∃ r, sweepPhase sweep support K fuel 0 (support s) s = some r ∧ PhaseResult sweep support K s r := by
    intro fuel hfuel
    obtain ⟨r, hr⟩ := Option.ne_none_iff_exists'.mp
      (sweepPhase_ne_none sweep support K leaves hsup fuel 0 (support s) s (Nat.zero_le _) (by omega))
    exact ⟨r, hr, sweepPhase_result sweep support K s fuel 0 (support s) s 0 r
      (by simp [reached]) (by simp) (by intro i hi hj; omega) hr⟩
  refine ⟨key, key _ ?_⟩
  have h : (leaves \ support s).card + 1 ≤ leaves.card + 1 :=
    Nat.succ_le_succ (Finset.card_le_card Finset.sdiff_subset)
  have := Nat.mul_le_mul_left K h
  omega

end SweepPhase

/-- The bound is attained: one leaf, one counted sweep, `K (n + 1) + 1 = 3` iterations are needed and 2 run out. -/
example : sweepPhase (fun n : ℕ => n + 1) (fun n : ℕ => if n = 0 then (∅ : Finset ℕ) else {0}) 1 3 0 ∅ 0 =
    some (2, false) ∧
    sweepPhase (fun n : ℕ => n + 1) (fun n : ℕ => if n = 0 then (∅ : Finset ℕ) else {0}) 1 2 0 ∅ 0 = none := by
  decide

theorem fixpoint_sweep_phase_identity_holds : fixpoint_sweep_phase_identity := by
  intro σ ι _ _ sweep support K leaves hsup s
  exact sweep_phase_terminates sweep support K leaves hsup s

theorem fixpoint_sweep_phase_sweep_phase_terminates_holds : fixpoint_sweep_phase_sweep_phase_terminates :=
  fixpoint_sweep_phase_identity_holds


end TensorEngine
