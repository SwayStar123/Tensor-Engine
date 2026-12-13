/- P479 H_k induction and Theorem 1 on matrix draws, both on input normalisation. -/
import TensorEngine.Proofs.DyckTracking.Adaptive
import TensorEngine.Proofs.DyckTracking.Support

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : ℝ} {U : Usage C M}
local notation "outC" => U.skeleton.outputClass k

private lemma tracks_empty (U : Usage C M) (K : ℕ) (R : ℝ) : Tracks U K R 0 := by
  have he (i : Region U K R) : laws U K R 0 i = Measure.dirac Fin.elim0 := rfl
  refine ⟨?_,fun _ _ hj => (Nat.not_lt_zero _ hj).elim,?_⟩
  · intro a I _ v hv A hA p F hf ε he'
    refine Eventually.of_forall fun x j => ?_
    have hrow (i) : rows x i = Fin.elim0 := Subsingleton.elim _ _
    simp only [follows,emp,pop,he,integral_dirac,hrow,
      winAvg_const (x.i.val.property a) (le_outerWidth _ _), sub_self,abs_zero]
    positivity
  · intro a F hm hr hz
    refine Eventually.of_forall fun x j _ => ?_
    have h := hz x.i
    rw [he] at h
    rw [Subsingleton.elim (rows x j) Fin.elim0]
    exact (ae_dirac_iff (measurableSet_eq_fun (hm x.i) measurable_const)).mp h

private lemma advance_all (H : Step U K R k t) (a : C) :
    Plain U K R (k+1) a ∧ Avoids U K R (k+1) a ∧
    ∀ j < k+1, U.skeleton.outputClass j = a → U.partners j = ∅ → Signed U K R (k+1) a j := by
  by_cases hs : Skip U K R k a
  · exact ⟨skip_plain H hs,skip_avoid H hs,fun _ => skip_signed H hs⟩
  obtain rfl : a = outC := of_not_not fun h => hs (skip_other h)
  obtain ⟨b⟩ := H.cases.resolve_right (fun hz => hs (H.skip_zero hz))
  refine ⟨live_plain H b,live_avoid H b,fun j hj ha h0 => ?_⟩
  rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | he
  · exact live_signed H b hj ha h0
  · subst j
    exact live_opening H b h0

theorem dyck_tracks (h : Admissible U K) (hk : k ≤ K) : Tracks U K R k := by
  induction k with
  | zero => exact tracks_empty U K R
  | succ k ih =>
    obtain ⟨t,ht⟩ : ∃ t, Link U k t := by
      rcases (U.partners k).eq_empty_or_nonempty with he | ⟨t,ht⟩
      · exact ⟨k,.inl ⟨rfl,he⟩⟩
      · exact ⟨t,.inr (U.mem_partners.mp ht)⟩
    have H := advance_all (show Step U K R k t from ⟨h,ht,hk,ih (Nat.le_of_succ_le hk)⟩)
    exact ⟨fun a => (H a).1,fun a => (H a).2.2,fun a => (H a).2.1⟩


abbrev Observable (K : ℕ) := Row K × Row 0 → ℝ

def observe (U : Usage C M) (c : C) (f : Observable K) (u : Row K) := f (U.skeleton.mask c u,0)

variable (h : Admissible U K) (c : C)

lemma observe_test {A : ℝ} {p : ℕ} {f : Observable K} (hA : 0 ≤ A)
    (hm : Measurable fun u => f (u,0)) (hg : ∀ u, |f (u,0)| ≤ A * (1 + ‖u‖)^p) :
    Test U c A p (observe U c f) := by
  refine ⟨?_, hm.comp (measurable_mask c),fun u => ?_⟩
  · intro u v h
    have he : U.skeleton.mask c u = U.skeleton.mask c v := by
      funext i
      unfold VarDim.Program.mask
      split_ifs with hi
      exacts [h i hi, rfl]
    rw [observe,observe,he]
  · exact (hg _).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (add_le_add le_rfl (norm_window_mask_le _ _)) _) hA)

include h

private lemma on_matrices (i : Region U K R) (f : Observable K) (hm : Measurable fun u => f (u,0)) (ε : ℝ) :
    matsLaw M (Width i.val) {W | ε ≤ |U.skeleton.average .input i.val c f W -
      U.skeleton.realLimit (moving U i.val) c f|} =
      seedLaw i K {e | ε ≤ |follows ⟨i,e⟩ c (observe U c f)|} := by
  let P := U.skeleton
  let test := observe U c f
  let event := {G : Fin (Width i.val) → Row K |
    ε ≤ |winAvg (width i c) (fun j => test (G j)) - pop i test|}
  have ht : Measurable test := hm.comp (measurable_mask c)
  have he : MeasurableSet event := measurableSet_le measurable_const
    ((measurable_winAvg _ (fun j => ht.comp (measurable_pi_apply j))).sub_const _).abs
  have heq : P.realLimit (moving U i.val) c f = pop i test := by
    unfold VarDim.Program.realLimit
    rw [Subsingleton.elim (P.pop (moving U i.val) K).θ 0]
    rfl
  have hθ (G : Fin (Width i.val) → Row K) : P.scalars i.val G = 0 := Subsingleton.elim _ _
  have hlaw : (matsLaw M (Width i.val)).map (P.run .input i.val K) =
      (seedLaw i K).map (P.resampled .input i.val) :=
    family_resampled_law (v := .input) (WindowFamily.fixed (L := 0) ⊤) h.borel le_rfl i.val
  have H := congrArg (fun μ : Measure (Fin (Width i.val) → Row K) => μ event) hlaw
  dsimp only at H
  rw [Measure.map_apply (measurable_window_run h.borel le_rfl _) he,
    Measure.map_apply (rows_meas h le_rfl i) he] at H
  change matsLaw M (Width i.val) {W | ε ≤ |P.average .input i.val c f W - P.realLimit (moving U i.val) c f|} = _
  simp only [heq,VarDim.Program.average,hθ]
  exact H

/-- Uniform over profiles, with a different Borel observable allowed at each profile and tolerance. -/
theorem dyck_profile_rate {ε : ℝ} (hε : 0 < ε) (F : PosProfile C → Observable K)
    (hm : ∀ n ∈ DyckRegion U K R, Measurable fun u => F n (u,0))
    (hg : ∃ A : ℝ, 0 ≤ A ∧ ∃ p : ℕ, ∀ n ∈ DyckRegion U K R, ∀ u, |F n (u,0)| ≤ A * (1 + ‖u‖)^p)
    (s : ℕ) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion U K R, matsLaw M (Width n)
      {W | ε ≤ |U.skeleton.average .input n c (F n) W - U.skeleton.realLimit (moving U n) c (F n)|} ≤
        ENNReal.ofReal (B / (minDim n.val : ℝ)^s) := by
  obtain ⟨A,hA,p,hg⟩ := hg
  have hp := (dyck_tracks h le_rfl).plain c _ unit_tariff A hA p
    (fun i _ => observe U c (F i.val))
    (fun i _ => observe_test c hA (hm _ i.property) (hg _ i.property)) _ (half_pos hε)
  obtain ⟨D,hD,hd⟩ := high_iff.mp hp s
  refine ⟨D.toReal, ENNReal.toReal_nonneg, fun n hn => ?_⟩
  let i : Region U K R := ⟨n,hn⟩
  have hpos : 0 < (minDim n.val : ℝ) := Nat.cast_pos.mpr (least_pos i)
  rw [on_matrices h c i _ (hm n hn), ENNReal.ofReal_div_of_pos (by positivity),
    ENNReal.ofReal_toReal hD, ENNReal.ofReal_pow hpos.le, ENNReal.ofReal_natCast]
  refine (measure_mono ?_).trans (eventually_top.mp hd i)
  intro e he hx
  have H : |follows (Sample.mk i e) c (observe U c (F n))| ≤ ε/2 := by simpa using hx ()
  exact (not_le_of_gt (half_lt_self hε)) (le_trans he H)

/-- P479 Theorem 1: moment-free Borel tracking at the exact Convention II ratios, at every order. -/
theorem vardim_dyck_moment_free_rate (f : Observable K)
    (hm : Measurable fun u => f (u,0)) (hg : PolyBounded fun u => f (u,0))
    {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion U K R, matsLaw M (Width n)
      {W | ε ≤ |U.skeleton.average .input n c f W - U.skeleton.realLimit (moving U n) c f|} ≤
        ENNReal.ofReal (B / (minDim n.val : ℝ)^s) := by
  obtain ⟨A,hA,p,hg⟩ := hg.exists_nonneg
  exact dyck_profile_rate h c hε (fun _ => f) (fun _ _ => hm) ⟨A,hA,p,fun _ _ => hg⟩ s

private lemma dyck_tails (f : Observable K) (hm : Measurable fun u => f (u,0)) (hg : PolyBounded fun u => f (u,0)) :
    U.skeleton.Tails (𝓟 (DyckRegion U K R)) .input K c f (moving U) (allDraws M) := by
  intro ε hε s
  obtain ⟨B,hB,hbd⟩ := vardim_dyck_moment_free_rate h c f hm hg hε s
  refine ⟨ENNReal.ofReal B, ENNReal.ofReal_ne_top, mem_principal.2 fun n hn => ?_⟩
  refine (measure_mono ?_).trans ((hbd n hn).trans_eq ?_)
  · rintro W ⟨-,hW | hW⟩
    · exact hW
    · have h0 : ∀ x : Fin 0 → ℝ, ‖x‖ = 0 := fun x => by rw [Subsingleton.elim x 0, norm_zero]
      exact absurd hW (not_le.2 (by rw [h0]; exact hε))
  · have hpos : 0 < (minDim n.val : ℝ) := Nat.cast_pos.2 (minDim_pos n.2)
    rw [ENNReal.ofReal_div_of_pos (by positivity), ENNReal.ofReal_pow hpos.le, ENNReal.ofReal_natCast]

/-- P479 Theorem 1 along schedules: almost sure tracking of the moving centre on summable inverse widths. -/
theorem dyck_schedule_as (f : Observable K) (hm : Measurable fun u => f (u,0)) (hg : PolyBounded fun u => f (u,0)) :
    BoxAS.{0} U.skeleton .input c f (DyckRegion U K R) (moving U) (allDraws M) :=
  box_as_of_tails _ _ c f (dyck_tails h c f hm hg)

end TensorEngine.DyckTracking
