/- On the Dyck region the size is bounded, so the per-profile population constants become uniform. -/
import TensorEngine.Proofs.DyckTracking.Nondegenerate
import TensorEngine.Proofs.DyckTracking.Population

open MeasureTheory ProbabilityTheory Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : WithTop ℝ} (U : Usage C M)

abbrev Region (K : ℕ) (R : WithTop ℝ) := ↥(DyckRegion U K R)

abbrev laws (K : ℕ) (R : WithTop ℝ) (k : ℕ) := lawsAt U (fun i : Region U K R => i.val) k

variable {U}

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

end Finite

/-- The population invariants on the region, with uniform constants. -/
structure RegionPopulation (U : Usage C M) (K : ℕ) (R : WithTop ℝ) (k : ℕ) : Prop where
  poly : ∀ i : Region U K R, PolyMoments (laws U K R k i)
  moments : ∀ p : ℕ, ∃ B : ℝ, 0 ≤ B ∧ ∀ i : Region U K R, ∫ u, (1 + ‖u‖)^p ∂laws U K R k i ≤ B
  cancel : ∀ p : ℕ, ∃ B : ℝ, 0 ≤ B ∧ ∀ (i : Region U K R) t, t < k → U.partners t = ∅ →
    ∀ A w (f : Row k → ℝ), Osc A p w f →
      |∫ u, eg u t * f u ∂laws U K R k i| ≤ B * A * budget U i.val k t w
  pivots : ∀ j < k, ∃ l S : ℝ, 0 < l ∧ 0 < S ∧ (∀ i : Region U K R, pivot U i.val j ≤ S) ∧
    ((∀ i : Region U K R, l ≤ pivot U i.val j) ∨ ∀ i : Region U K R, pivot U i.val j = 0)
  steins : ∀ j < k, ∀ t, U.Opp t j → ∃ B : ℝ, 0 ≤ B ∧ ∀ i : Region U K R,
    |stein U i.val j t| ≤ B * U.refocusSum i.val j t
  steps : ∀ j < k, ∃ (V : ℝ) (d : ℕ) (l S : ℝ), Transition (laws U K R j) (laws U K R (j+1)) d
    (fun _ => V) (fun _ => l) (fun _ => S) (fun i => transfer U i.val j) (fun i => meanAt U i.val j)
    (fun i => √(pivot U i.val j))

/-- The population step from prefix `k` to `k+1` is a transition of the region laws. -/
theorem region_step (h : Admissible U K) (hk : k < K) :
    ∃ (d : ℕ) (V l S : Region U K R → ℝ), Transition (laws U K R k) (laws U K R (k+1)) d V l S
      (fun i => transfer U i.val k) (fun i => meanAt U i.val k) (fun i => √(pivot U i.val k)) := by
  obtain ⟨d,V,l,S,-,-,-,-,H⟩ := (dyck_population (N := fun i : Region U K R => i.val)
    (ρ := fun i : Region U K R => size U (k+1) i.val) h hk fun _ => le_rfl).steps k (Nat.lt_succ_self _)
  exact ⟨d,V,l,S,H.at inside_zero⟩

section Uniform

variable {ι : Type} {N : ι → PosProfile C} {ρ : ι → ℝ} {s : ℝ} (h1 : ∀ i, 1 ≤ ρ i) (hs : ∀ i, ρ i ≤ s)
include h1 hs

private lemma bdd_pow {B : ℝ} {c : ℕ} (hB : 0 ≤ B) (i : ι) : B * ρ i ^ c ≤ B * max s 1 ^ c :=
  mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (zero_le_one.trans (h1 i))
    ((hs i).trans (le_max_left _ _)) c) hB

omit [Fintype C] [Nonempty C] in
private lemma cancel_uniform {k : ℕ} (hc : PCancellation U ρ (popW U N) (popLaws U N) k) (p : ℕ) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ i t, t < k → U.partners t = ∅ → ∀ A w (f : Row k → ℝ), Osc A p w f →
      |∫ u, eg u t * f u ∂lawAt U (N i) k| ≤ B * A * budget U (N i) k t w := by
  obtain ⟨B,c,hB,hb⟩ := hc p
  refine ⟨B * max s 1 ^ c, by positivity, fun i t ht h0 A w f hf => ?_⟩
  obtain ⟨G, -, hv, hbd⟩ := hb t ht i h0 A w (fun u _ _ => f u) (hf.toPOsc (w := fun _ => w) fun _ => rfl)
  exact ((congrArg abs (hv 0 inside_zero)).trans_le (hbd _ 0 inside_zero)).trans
    (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (bdd_pow h1 hs hB i) hf.nonneg)
      (budget_nonneg U (N i) k t hf.weights))

omit [Fintype C] [Nonempty C] in
private lemma stein_uniform {k t : ℕ} (hD : SteinBound U N ρ k t) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ i, |stein U (N i) k t| ≤ B * U.refocusSum (N i) k t := by
  obtain ⟨B,c,hB,hb⟩ := hD
  exact ⟨B * max s 1 ^ c, by positivity, fun i => (hb i).trans
    (mul_le_mul_of_nonneg_right (bdd_pow h1 hs hB i) (refocus_nonneg U _ _ _))⟩

omit [Fintype C] [Nonempty C] in
private lemma pivot_uniform {j k : ℕ} (hj : j < k) (hσ : ∀ i, size U k (N i) ≤ ρ i) (hq : PivotBounds U N ρ j) :
    ∃ l S : ℝ, 0 < l ∧ 0 < S ∧ (∀ i, pivot U (N i) j ≤ S) ∧
      ((∀ i, l ≤ pivot U (N i) j) ∨ ∀ i, pivot U (N i) j = 0) := by
  obtain ⟨hz,hpc⟩ := hq
  obtain ⟨B,hB,hb⟩ := hpc.bdd hs h1
  have hs1 : 0 < max s 1 := lt_of_lt_of_le one_pos (le_max_right _ _)
  refine ⟨1 / max s 1, B + 1, by positivity, by positivity,
    fun i => (le_abs_self _).trans ((hb i).trans (by linarith)), hz.symm.imp (fun hp i => ?_) id⟩
  rw [div_le_iff₀ hs1]
  calc 1 ≤ size U k (N i) * pivot U (N i) j := one_le_size_mul_pivot hj (hp i)
    _ ≤ max s 1 * pivot U (N i) j := mul_le_mul_of_nonneg_right
        ((hσ i).trans ((hs i).trans (le_max_left _ _))) (hp i).le
    _ = pivot U (N i) j * max s 1 := mul_comm _ _

omit [Fintype C] [Nonempty C] in
private lemma step_uniform {k : ℕ} (hb : BoundedStep U N ρ k) :
    ∃ (V : ℝ) (d : ℕ) (l S : ℝ), Transition (lawsAt U N k) (lawsAt U N (k+1)) d
      (fun _ => V) (fun _ => l) (fun _ => S) (fun i => transfer U (N i) k) (fun i => meanAt U (N i) k)
      (fun i => √(pivot U (N i) k)) := by
  obtain ⟨d,V,l,S,hV,hS,hl,-,H⟩ := hb
  obtain ⟨BV,_,hBV⟩ := hV.bdd hs h1
  obtain ⟨BS,_,hBS⟩ := hS.bdd hs h1
  obtain ⟨Bl,hBl,hbl⟩ := hl.bdd hs h1
  refine ⟨BV, d, 1 / (Bl + 1), BS, (H.at inside_zero).relax (fun i => (le_abs_self _).trans (hBV i)) (by positivity)
    (fun i => ?_) (fun i => (le_abs_self _).trans (hBS i))⟩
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

/-- Sizes are bounded on the region, and positive pivots stay uniformly separated from zero. -/
theorem region_size (h : Admissible U K) (hk : k ≤ K) :
    (∃ r : ℝ, ∀ i : Region U K R, size U k i.val ≤ r) ∧ Lower (laws U K R k) := by
  induction k with
  | zero =>
    have he (i : Region U K R) : laws U K R 0 i = Measure.dirac Fin.elim0 := rfl
    refine ⟨⟨1, fun i => (size_zero i.val).le⟩, fun f _ _ _ ⟨i,hi⟩ => ⟨_, hi, fun j => ?_⟩⟩
    rw [he i, he j]
  | succ k ih =>
    obtain ⟨⟨r,hr⟩,hlow⟩ := ih (Nat.le_of_succ_le hk)
    obtain ⟨δ,hδ,hfl⟩ : ∃ δ : ℝ, 0 < δ ∧ ∀ i : Region U K R, 0 < pivot U i.val k → δ ≤ pivot U i.val k := by
      obtain ⟨A,p,hm,hf⟩ := gate_sq h hk
      have he (i : Region U K R) : pivot U i.val k = ∫ u, gate U k u ^ 2 ∂laws U K R k i :=
        h.pivot_eq i.val hk
      by_cases hex : ∃ i : Region U K R, 0 < pivot U i.val k
      · obtain ⟨i,hi⟩ := hex
        obtain ⟨δ,hδ,hl⟩ := hlow _ hm ⟨_,_,hf⟩ (fun _ => sq_nonneg _) ⟨i, by rw [← he]; exact hi⟩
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
    have H := dyck_population (N := fun i : Region U K R => i.val)
      (ρ := fun i : Region U K R => size U (k+1) i.val) h hk fun _ => le_rfl
    obtain ⟨V,d,l,S,Hu⟩ := step_uniform (fun i : Region U K R => one_le_size) hbd (H.steps k (Nat.lt_succ_self k))
    have : ∀ i : Region U K R, IsProbabilityMeasure (laws U K R k i) :=
      fun i => population_probability h.borel (Nat.le_of_succ_le hk)
    exact Hu.lower (fun i => polynomial_population h.borel (h.growth i.val) (Nat.le_of_succ_le hk)) hlow

/-- The uniform population invariants on the Dyck region. -/
theorem region_population (h : Admissible U K) (hk : k ≤ K) : RegionPopulation U K R k := by
  obtain ⟨⟨s,hs⟩,_⟩ := region_size (R := R) h hk
  have H := dyck_population (N := fun i : Region U K R => i.val)
    (ρ := fun i : Region U K R => size U k i.val) h hk fun _ => le_rfl
  have h1 (i : Region U K R) : 1 ≤ size U k i.val := one_le_size
  refine ⟨H.regular.poly, fun p => ?_, cancel_uniform h1 hs H.cancel,
    fun j hj => pivot_uniform h1 hs hj (fun _ => le_rfl) (H.pivots j hj),
    fun j hj t ht => stein_uniform h1 hs (H.steins j hj t ht),
    fun j hj => step_uniform h1 hs (H.steps j hj)⟩
  obtain ⟨B,hB,hb⟩ := (H.regular.moments p).bdd hs h1
  exact ⟨B,hB,fun i => (le_abs_self _).trans (hb i)⟩

end Finite

end TensorEngine.DyckTracking
