/- Under the dichotomy of each gate, the Dyck region has bounded size and scalars, agreeing live steps and a density
minorant, so the per-profile population constants become uniform. -/
import TensorEngine.Proofs.DyckTracking.Dichotomy

open MeasureTheory ProbabilityTheory Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k t : ℕ} {R : WithTop ℝ} {U : Usage C M L}

omit [Fintype C] [Nonempty C] in
/-- On a set of profiles whose live steps agree, no step branches. -/
lemma branched_of_liveAgree {S : Set (PosProfile C)} (h : Admissible U K) (hd : LiveAgree U S k) (hk : k ≤ K)
    {ι : Type} {N : ι → PosProfile C} (hN : ∀ i, N i ∈ S) {ρ : ι → ℝ} {j : ℕ} (hj : j < k) : Branched U N ρ j :=
  fun _ => by
  by_cases hp : ∃ i, 0 < pivot U (N i) j
  · obtain ⟨i, hi⟩ := hp
    exact .inr fun i' => hd ⟨j, hj⟩ _ (hN i) hi _ (hN i')
  · push Not at hp
    exact .inl fun i => le_antisymm (hp i) (h.pivot_nonneg (hj.trans_le hk) _)

/-- The population invariants of the regions at the size of their first `k` instructions. -/
theorem region_population (h : Admissible U K) (hl : LocalJets U K R) (hd : LiveAgree U (DyckRegion U K R) k)
    (hk : k ≤ K) (hs : ∃ s, ∀ i : Region U K R, size U k i.val ≤ s) :
    Population U (fun i : Region U K R => i.val) (fun i => size U k i.val) k :=
  dyck_population h hl.jetted (h.toReusable.mapsCtl (fun _ => one_le_size) hs)
    (fun _ hj => branched_of_liveAgree h hd hk (fun i => i.2) hj) hk fun _ => le_rfl

omit [Fintype C] [Nonempty C] in
/-- The population scalars are bounded over the region where the size is. -/
lemma region_theta_bdd {ρ : Region U K R → ℝ} {s : ℝ} (H : Ctl ρ fun i => ‖thetaStar U i.val k‖)
    (h1 : ∀ i, 1 ≤ ρ i) (hs : ∀ i, ρ i ≤ s) : ∃ B : ℝ, ∀ i : Region U K R, ‖thetaStar U i.val k‖ ≤ B :=
  let ⟨B, _, hB⟩ := H.bdd hs h1
  ⟨B, fun i => (le_abs_self _).trans (hB i)⟩

section Uniform

variable {ι : Type} {N : ι → PosProfile C} {ρ : ι → ℝ} {s : ℝ} (h1 : ∀ i, 1 ≤ ρ i) (hs : ∀ i, ρ i ≤ s)
include h1 hs

omit [Fintype C] [Nonempty C] in
private lemma step_uniform {k : ℕ} (hb : BoundedStep U N ρ k) :
    ∃ (d : ℕ) (V l S : ℝ) (Vi li Si : ι → ℝ), 0 < l ∧ (∀ i, Vi i ≤ V) ∧ (∀ i, l ≤ li i) ∧ (∀ i, Si i ≤ S) ∧
      PTransition (popLaws U N k) (popLaws U N (k+1)) d Vi li Si (fun i => popW U N i k) (popMean U N k)
        (popStd U N k) := by
  obtain ⟨d,V,l,S,hV,hS,hl,-,H⟩ := hb
  obtain ⟨BV,_,hBV⟩ := hV.bdd hs h1
  obtain ⟨BS,_,hBS⟩ := hS.bdd hs h1
  obtain ⟨Bl,hBl,hbl⟩ := hl.bdd hs h1
  refine ⟨d, BV, 1 / (Bl + 1), BS, V, l, S, by positivity, fun i => (le_abs_self _).trans (hBV i), fun i => ?_,
    fun i => (le_abs_self _).trans (hBS i), H⟩
  have hli := H.low_pos i
  have hx : (l i)⁻¹ ≤ Bl + 1 := ((le_abs_self _).trans (hbl i)).trans (by linarith)
  calc 1 / (Bl + 1) ≤ 1 / (l i)⁻¹ := one_div_le_one_div_of_le (inv_pos.mpr hli) hx
    _ = l i := by rw [one_div, inv_inv]

end Uniform

omit [Fintype C] [Nonempty C] in
private lemma size_zero (n : PosProfile C) : size U 0 n = 1 := by
  simp [size, refocusMass, pivotFloor]

section Finite

variable {R : ℝ}

omit [Fintype C] [Nonempty C] [DecidableEq C] in
lemma refocus_upper (n : Region U K R) (hk : k < K) (t : ℕ) :
    U.refocusSum n.val k t ≤ Fintype.card (Refocusing U k t) * max R 0 :=
  (sum_le_sum fun T _ => (WithTop.coe_le_coe.mp (n.property k hk t T)).trans (le_max_left R 0)).trans_eq (by simp)

omit [Fintype C] [DecidableEq C] [Nonempty C] in
/-- The refocusing mass is bounded on the region. -/
lemma refocusMass_region (n : Region U K R) (hk : k ≤ K) :
    refocusMass U k n.val ≤ 1 + ∑ j ∈ range k, ∑ t ∈ range j, Fintype.card (Refocusing U j t) * max R 0 :=
  add_le_add le_rfl (sum_le_sum fun _ hj => sum_le_sum fun t _ =>
    refocus_upper n ((mem_range.mp hj).trans_le hk) t)

/-- Sizes and population scalars are bounded on the region, the live steps agree, and the population laws sit above
a positive density minorant against the active Lebesgue measure. -/
theorem region_size (h : Admissible U K) (hl : LocalJets U K R) (hd : ∀ j < k, Inactive U K R j ∨ Active U K R j)
    (hk : k ≤ K) :
    (∃ r : ℝ, ∀ i : Region U K R, size U k i.val ≤ r) ∧
      (∃ B : ℝ, ∀ i : Region U K R, ‖thetaStar U i.val k‖ ≤ B) ∧ LiveAgree U (DyckRegion U K R) k ∧
      ∃ w, Minor (laws U K R k) (act U (DyckRegion U K R) k) w := by
  induction k with
  | zero =>
    have he (i : Region U K R) : laws U K R 0 i = Measure.dirac Fin.elim0 := rfl
    refine ⟨⟨1, fun i => (size_zero i.val).le⟩, region_theta_bdd
      (region_population h hl (fun j => j.elim0) hk ⟨1, fun i => (size_zero i.val).le⟩).theta
      (fun _ => one_le_size) fun i => (size_zero i.val).le, fun j => j.elim0, 1, measurable_const, fun _ => one_pos,
      fun i => ?_⟩
    rw [he i, actLeb_zero, withDensity_one]
  | succ k ih =>
    obtain ⟨⟨r,hr⟩,hB,hag,w,hw⟩ := ih (fun j hj => hd j (hj.trans (Nat.lt_succ_self k))) (Nat.le_of_succ_le hk)
    have hk' : k < K := hk
    have hdi := (hd k (Nat.lt_succ_self k)).imp (pivot_zero_of_inactive h hl.frozenPoly hk' hag)
      (pivot_floor_of_active h hl hk' hw hB)
    obtain ⟨δ,hδ,hfl⟩ : ∃ δ : ℝ, 0 < δ ∧ ∀ i : Region U K R, 0 < pivot U i.val k → δ ≤ pivot U i.val k := by
      rcases hdi with hz | ⟨δ, hδ, hl⟩
      · exact ⟨1, one_pos, fun i hp => absurd (hz i.val i.2) hp.ne'⟩
      · exact ⟨δ, hδ, fun i _ => hl i.val i.2⟩
    have hag' : LiveAgree U (DyckRegion U K R) (k+1) := by
      intro j m hm hp n hn
      induction j using Fin.lastCases with
      | last =>
        simp only [Fin.val_last] at hp ⊢
        rcases hdi with hz | ⟨δ', hδ', hl⟩
        · exact absurd (hz m hm) hp.ne'
        · exact hδ'.trans_le (hl n hn)
      | cast j => exact hag j m hm hp n hn
    have hr0 : 0 < max r 1 := lt_of_lt_of_le one_pos (le_max_right _ _)
    have hm0 : 0 < min (1 / max r 1) δ := lt_min (by positivity) hδ
    have hfl' (i : Region U K R) : min (1 / max r 1) δ ≤ pivotFloor U (k+1) i.val := by
      refine (min_le_min ?_ le_rfl).trans (pivotFloor_succ (hfl i))
      rw [div_le_iff₀ hr0]
      have := inv_pivotFloor_le_size (U := U) (k := k) (n := i.val)
      have hp := pivotFloor_pos (U := U) (k := k) (n := i.val)
      calc 1 = pivotFloor U k i.val * (pivotFloor U k i.val)⁻¹ := (mul_inv_cancel₀ hp.ne').symm
        _ ≤ pivotFloor U k i.val * max r 1 := mul_le_mul_of_nonneg_left
            (this.trans ((hr i).trans (le_max_left _ _))) hp.le
    let ΛR := 1 + ∑ j ∈ range (k+1), ∑ t ∈ range j, Fintype.card (Refocusing U j t) * max R 0
    have hbd (i : Region U K R) : size U (k+1) i.val ≤ ΛR / min (1 / max r 1) δ :=
      div_le_div₀ (zero_le_one.trans (one_le_refocusMass.trans (refocusMass_region i hk)))
        (refocusMass_region i hk) hm0 (hfl' i)
    have H := region_population (R := R) h hl hag' hk ⟨_, hbd⟩
    refine ⟨⟨_, hbd⟩, region_theta_bdd H.theta (fun _ => one_le_size) hbd, hag', ?_⟩
    obtain ⟨d,V,l,S,Vi,li,Si,hl0,hV,hl,hS,Hu⟩ :=
      step_uniform (fun i : Region U K R => one_le_size) hbd (H.steps k (Nat.lt_succ_self k))
    refine Hu.minor inside_zero hV hl0 hl hS hw (fun j => by simp [act]) fun i => ?_
    simp only [act, mem_filter, mem_univ, true_and, Fin.val_last, scaleAtP, popStd, Real.sqrt_pos]
    exact ⟨fun ⟨m, hm, hp⟩ => hag' (Fin.last k) m hm hp i i.2, fun hp => ⟨i, i.2, hp⟩⟩

end Finite

end TensorEngine.DyckTracking
