/- On the Dyck region the size is bounded, so the per-profile population constants become uniform. -/
import TensorEngine.Proofs.DyckTracking.Nondegenerate
import TensorEngine.Proofs.DyckTracking.Population

open MeasureTheory ProbabilityTheory Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : WithTop ℝ} (U : Usage C M 0)

abbrev Region (K : ℕ) (R : WithTop ℝ) := ↥(DyckRegion U K R)

abbrev laws (K : ℕ) (R : WithTop ℝ) (k : ℕ) := lawsAt U (fun i : Region U K R => i.val) k

variable {U}

/-- The population invariants of the regions at the size of their first `k` instructions. -/
theorem region_population (h : Admissible U K) (hk : k ≤ K) :
    Population U (fun i : Region U K R => i.val) (fun i => size U k i.val) k :=
  dyck_population h (fun _ hj => branched_of_subsingleton h hj) hk fun _ => le_rfl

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

/-- Sizes are bounded on the region, positive pivots stay uniformly separated from zero, and the population laws sit
above a positive density minorant against the active Lebesgue measure. -/
theorem region_size (h : Admissible U K) (hk : k ≤ K) :
    (∃ r : ℝ, ∀ i : Region U K R, size U k i.val ≤ r) ∧
      ∃ w, Minor (laws U K R k) (act U (DyckRegion U K R) k) w := by
  induction k with
  | zero =>
    have he (i : Region U K R) : laws U K R 0 i = Measure.dirac Fin.elim0 := rfl
    refine ⟨⟨1, fun i => (size_zero i.val).le⟩, 1, measurable_const, fun _ => one_pos, fun i => ?_⟩
    rw [he i, actLeb_zero, withDensity_one]
  | succ k ih =>
    obtain ⟨⟨r,hr⟩,w,hw⟩ := ih (Nat.le_of_succ_le hk)
    have H := region_population (R := R) h hk
    have hd : Dichotomy U (DyckRegion U K R) (k+1) := by
      simpa using (H.dichotomy : Dichotomy U (Set.range fun i : Region U K R => i.val) (k+1))
    have hpoly (i : Region U K R) : PolyMoments (laws U K R k i) :=
      polynomial_population h.borel (h.growth i.val) (Nat.le_of_succ_le hk)
    obtain ⟨δ,hδ,hfl⟩ : ∃ δ : ℝ, 0 < δ ∧ ∀ i : Region U K R, 0 < pivot U i.val k → δ ≤ pivot U i.val k := by
      obtain ⟨A,p,e,-,hs⟩ := gate_sq h hk
      have he (i : Region U K R) : pivot U i.val k = ∫ u, gate U k u 0 ^ 2 ∂laws U K R k i := by
        rw [h.simple.pivot_eq i.val hk]
        simp only [Subsingleton.elim (thetaStar U i.val k) 0]
      by_cases hex : ∃ i : Region U K R, 0 < pivot U i.val k
      · obtain ⟨i,hi⟩ := hex
        have hac (j : Region U K R) : laws U K R k j ≪ actLeb (act U (DyckRegion U K R) k) :=
          (lawAt_equiv_actLeb h (Nat.le_of_succ_le hk) (fun j' => hd ⟨j', Nat.lt_succ_of_lt j'.2⟩) j.2).1
        obtain ⟨δ,hδ,hl⟩ := floor_of_minor hw hac hpoly (hs 0).1 ⟨_,_,(hs 0).2⟩ (fun _ => sq_nonneg _)
          ⟨i, by rw [← he]; exact hi⟩
        exact ⟨δ,hδ,fun j _ => by rw [he]; exact hl j⟩
      · exact ⟨1,one_pos,fun i hp => absurd ⟨i,hp⟩ hex⟩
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
    refine ⟨⟨_, hbd⟩, ?_⟩
    obtain ⟨d,V,l,S,Vi,li,Si,hl0,hV,hl,hS,Hu⟩ :=
      step_uniform (fun i : Region U K R => one_le_size) hbd (H.steps k (Nat.lt_succ_self k))
    have : ∀ i : Region U K R, IsProbabilityMeasure (laws U K R k i) :=
      fun i => population_probability h.borel (Nat.le_of_succ_le hk)
    refine Hu.minor inside_zero hV hl0 hl hS hw (fun j => by simp [act]) fun i => ?_
    simp only [act, mem_filter, mem_univ, true_and, Fin.val_last, scaleAtP, popStd, Real.sqrt_pos]
    exact ⟨fun ⟨m, hm, hp⟩ => hd (Fin.last k) m hm hp i i.2, fun hp => ⟨i, i.2, hp⟩⟩

end Finite

end TensorEngine.DyckTracking
