import Mathlib.Order.FixedPoints
import Mathlib.Tactic.Linarith
import TensorEngine.Generated.Fixpoint
import TensorEngine.Proofs.Fixpoint.Defs

namespace TensorEngine

open Fixpoint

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

theorem fixpoint_least_candidate_identity_holds : fixpoint_least_candidate_identity := by
  unfold fixpoint_least_candidate_identity
  intro gs hs
  refine ⟨?_, ?_, ?_⟩
  · intro k _ _ hleast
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
      exact ⟨p, hp, (add_le_add_left hm p.2).trans hpr⟩
    exact (not_le_of_gt hrk) (hmin r hr)
  · intro hn v hv
    obtain ⟨u, hu, hpre, _⟩ := candidate_below hv
    exact hn u hu hpre
  · intro v hv g hg ha
    obtain ⟨p, hp, hpv⟩ := hv.2 g hg
    exact ⟨p, hp, (threshold_iff (p := p) (x := v) (ha p hp)).2 hpv⟩

theorem fixpoint_least_candidate_least_pre_fixed_candidate_holds :
    fixpoint_least_candidate_least_pre_fixed_candidate := by
  unfold fixpoint_least_candidate_least_pre_fixed_candidate
  intro gs hs
  have h := fixpoint_least_candidate_identity_holds gs hs
  exact ⟨h.1, h.2.1⟩

theorem fixpoint_least_candidate_threshold_lower_bound_holds : fixpoint_least_candidate_threshold_lower_bound := by
  unfold fixpoint_least_candidate_threshold_lower_bound
  intro gs hs
  exact (fixpoint_least_candidate_identity_holds gs hs).2.2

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
  change sInf {p : α × β | F p ≤ p} = (x w, w)
  apply le_antisymm
  · apply sInf_le
    change F (x w, w) ≤ (x w, w)
    exact Prod.le_def.mpr ⟨(f w).map_lfp.le, g.map_lfp.le⟩
  · apply le_sInf
    intro p hp
    rcases p with ⟨a, b⟩
    change F (a, b) ≤ (a, b) at hp
    obtain ⟨ha, hb⟩ := Prod.le_def.mp hp
    have hxb : x b ≤ a := (f b).lfp_le ha
    have hpair : (x b, b) ≤ (a, b) := Prod.le_def.mpr ⟨hxb, le_rfl⟩
    have hwb : w ≤ b := g.lfp_le ((Prod.le_def.mp (hF hpair)).2.trans hb)
    exact Prod.le_def.mpr ⟨(hx hwb).trans hxb, hwb⟩

theorem fixpoint_bekic_variable_elimination_holds : fixpoint_bekic_variable_elimination :=
  fixpoint_bekic_identity_holds

end TensorEngine
