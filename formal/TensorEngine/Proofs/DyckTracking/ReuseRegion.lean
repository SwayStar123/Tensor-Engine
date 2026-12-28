/- Quantitative nondegeneracy on the Dyck region under matrix reuse. -/
import TensorEngine.Proofs.DyckTracking.ReusePoly
import TensorEngine.Proofs.DyckTracking.ReuseWitness
import TensorEngine.Proofs.DyckTracking.Uniform

open MeasureTheory Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ} {U : Usage C M 0}
  {R δ c : ℝ} {n : PosProfile C}

local notation "cl" => cls U.skeleton.mat U.skeleton.tr

omit [Fintype C] [Nonempty C] in
lemma GateFloor.weaken {μ : Measure (Row k)} (hf : GateFloor U k μ c) (hle : δ ≤ c) :
    GateFloor U k μ δ :=
  fun w v => (mul_le_mul_of_nonneg_right hle (sum_nonneg fun _ _ => sq_nonneg _)).trans (hf w v)

/-- The residual has coefficient one at the new gate. -/
lemma GateFloor.le_pivot (hf : GateFloor U k (lawAt U n k) c) (hc : 0 ≤ c) : c ≤ pivot U n k := by
  have hsub : insert k (U.skeleton.keep (moving U n) k (cl k)) ⊆ classBlock U k (cl k) := fun a ha =>
    mem_classBlock.2 ((mem_insert.1 ha).elim (fun e => e ▸ ⟨le_rfl, rfl⟩) fun hm =>
      ⟨(mem_keep_lt hm).1.le, (mem_keep_lt hm).2⟩)
  have h1 : 1 ≤ ∑ a ∈ classBlock U k (cl k), resVec U n k a ^ 2 := by
    have := single_le_sum (f := fun a => resVec U n k a ^ 2) (fun _ _ => sq_nonneg _)
      (mem_classBlock.2 ⟨le_rfl, rfl⟩ : k ∈ classBlock U k (cl k))
    simpa [resVec] using this
  have h2 := hf (cl k) (resVec U n k)
  simp_rw [← inpAt_eq_xg (n := n), ← resStar_eq_sum hsub] at h2
  exact (le_mul_of_one_le_right hc h1).trans h2

/-- Pad a retained coefficient vector by zeros in the full orientation block. -/
lemma GateFloor.gram (hf : GateFloor U k (lawAt U n k) c) (h : FreeReusable U K) (hk : k < K)
    (w : Fin (2 * M)) (s : Finset ℕ) (hs : ∀ a ∈ s, a < k ∧ cl a = w) (v : ℕ → ℝ) :
    c * ∑ a ∈ s, v a ^ 2 ≤
      ∑ a ∈ s, ∑ b ∈ s, v a * v b * popGram (moving U n).σ (frz U n) (lawAt U n k) a b := by
  have hsub : s ⊆ classBlock U k w := fun a ha => mem_classBlock.2 ⟨(hs a ha).1.le, (hs a ha).2⟩
  have hz : ∀ a ∈ classBlock U k w, a ∉ s → (if a ∈ s then v a else 0) = 0 := fun a _ ha => by simp [ha]
  have e1 : ∑ a ∈ classBlock U k w, (if a ∈ s then v a else 0) ^ 2 = ∑ a ∈ s, v a ^ 2 := by
    rw [← sum_subset hsub fun a ha hns => by simp [hz a ha hns]]
    exact sum_congr rfl fun a ha => by simp [ha]
  have e2 (u : Row k) : ∑ a ∈ classBlock U k w, (if a ∈ s then v a else 0) * inpAt U n k a u =
      ∑ a ∈ s, v a * inpAt U n k a u := by
    rw [← sum_subset hsub fun a ha hns => by simp [hz a ha hns]]
    exact sum_congr rfl fun a ha => by simp [ha]
  have := hf w fun a => if a ∈ s then v a else 0
  simp_rw [← inpAt_eq_xg (n := n), e1, e2] at this
  rwa [integral_sq_sum fun a _ b _ => integrable_inp_mul h hk a b] at this

/-- Common floor through the prefix, including the entire span of every orientation at each step. -/
structure FamilyFloor (U : Usage C M 0) (K : ℕ) (R : ℝ) (k : ℕ) (δ : ℝ) : Prop where
  pos : 0 < δ
  piv : ∀ i : Region U K R, δ ≤ pivotFloor U k i.val
  gram : ∀ i : Region U K R, ∀ j < k, GateFloor U j (lawAt U i.val j) δ

omit [Fintype C] [Nonempty C] in
lemma FamilyFloor.zero : FamilyFloor U K R 0 1 :=
  ⟨one_pos, fun i => by simp [pivotFloor], fun _ j hj => absurd hj (Nat.not_lt_zero _)⟩

omit [Fintype C] [Nonempty C] in
lemma FamilyFloor.weaken (H : FamilyFloor U K R k δ) (hc : 0 < c) (hle : c ≤ δ) : FamilyFloor U K R k c :=
  ⟨hc, fun i => hle.trans (H.piv i), fun i j hj => (H.gram i j hj).weaken hle⟩

lemma FamilyFloor.extend (H : FamilyFloor U K R k δ) (hc : 0 < c)
    (hnew : ∀ i : Region U K R, GateFloor U k (lawAt U i.val k) c) :
    FamilyFloor U K R (k + 1) (min δ c) := by
  refine ⟨lt_min H.pos hc, fun i => (min_le_min (H.piv i) le_rfl).trans
    (pivotFloor_succ fun _ => (hnew i).le_pivot hc.le), fun i j hj => ?_⟩
  rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
  · exact (H.gram i j hj).weaken (min_le_left _ _)
  · exact (hnew i).weaken (min_le_right _ _)

/-- The mass up to the penultimate step and the previous floor pay for the new block. -/
lemma FamilyFloor.succ (H : FamilyFloor U K R k δ) (h : FreeReusable U K)
    (hp : ∀ n : PosProfile C, ∀ j < K, 0 < pivot U n j) (hk : k < K) {d : FloorStep} (hd : d.Valid U k) :
    FamilyFloor U K R (k + 1) (min δ (d.bound k (massCap U (k - 1) R / δ) (massCap U k R))) := by
  let c := d.bound k (massCap U (k - 1) R / δ) (massCap U k R)
  have hc : 0 < c := mul_pos (exp_pos _) hd.pos
  have hnew (i : Region U K R) : GateFloor U k (lawAt U i.val k) c := by
    have hL : refocusMass U k i.val ≤ massCap U k R := refocusMass_region i hk.le
    have hρ : priorSize U k i.val ≤ massCap U (k - 1) R / δ :=
      div_le_div₀ (zero_le_one.trans (one_le_refocusMass.trans
        (refocusMass_region i ((Nat.sub_le k 1).trans hk.le))))
        (refocusMass_region i ((Nat.sub_le k 1).trans hk.le)) H.pos (H.piv i)
    have hρ0 := zero_le_one.trans (one_le_priorSize (U := U) (k := k) i.val)
    have hρ1 := hρ0.trans hρ
    have hB : 0 ≤ d.B := add_nonneg (mul_nonneg (sqrt_nonneg _) hd.nonneg) (sq_nonneg _)
    have hb := hd.pos
    have hL' := zero_le_one.trans (one_le_refocusMass (U := U) (k := k) (n := i.val))
    have hm := reuse_density h hk.le (fun j hj => hp i.val j (hj.trans hk)) hd.radius hd.nonneg hd.envelope
    have hg : GateFloor U k (lawAt U i.val k) (d.bound k (priorSize U k i.val) (refocusMass U k i.val)) :=
      hd.box.transfer h hk (exp_pos _).le hm
    apply hg.weaken
    unfold c FloorStep.bound
    gcongr
  exact H.extend hc hnew

lemma FamilyFloor.all (h : FreeReusable U K) (hn₀ : ∃ n₀ : PosProfile C, ∀ j < K, 0 < pivot U n₀ j)
    (R : ℝ) : ∀ k ≤ K, FamilyFloor U K R k (reuseFloor h hn₀ R k) := by
  intro k hk
  induction k with
  | zero => exact FamilyFloor.zero
  | succ k ih =>
    rw [reuseFloor, dite_eq_left (show k < K from hk)]
    exact (ih (Nat.le_of_succ_le hk)).succ h (reuse_all_profiles h hn₀.choose_spec) hk
      (exists_floorStep h hn₀ hk).choose_spec

variable (U) in
/-- A common lower bound for all pivots and retained quadratic forms on the region. -/
def RegionFloor (K : ℕ) (R ℓ : ℝ) : Prop :=
    0 < ℓ ∧ ∀ n ∈ DyckRegion U K (R : WithTop ℝ), (∀ j < K, ℓ ≤ pivot U n j) ∧
      ∀ k < K, ∀ w : Fin (2 * M), ∀ v : ℕ → ℝ,
        ℓ * ∑ a ∈ U.skeleton.keep (moving U n) k w, v a ^ 2 ≤
          ∑ a ∈ U.skeleton.keep (moving U n) k w, ∑ b ∈ U.skeleton.keep (moving U n) k w,
            v a * v b * popGram (moving U n).σ (frz U n) (lawAt U n k) a b

lemma FamilyFloor.region (H : FamilyFloor U K R K δ) (h : FreeReusable U K)
    (hn₀ : ∃ n₀ : PosProfile C, ∀ j < K, 0 < pivot U n₀ j) : RegionFloor U K R δ := by
  obtain ⟨n₀, hp⟩ := hn₀
  refine ⟨H.pos, fun n hn => ⟨fun j hj => (H.piv ⟨n, hn⟩).trans
    (pivotFloor_le_pivot hj (reuse_all_profiles h hp n j hj)), fun k hk w v => ?_⟩⟩
  exact (H.gram ⟨n, hn⟩ k hk).gram h hk w _ (fun a ha => by
    obtain ⟨h1, h2, -⟩ := mem_retained_iff.1 ha
    exact ⟨h1, h2⟩) v

/-- On the Dyck region the same explicit recursion bounds every pivot and every retained
population Gram block below. All its constants are chosen before the radius. -/
theorem reuse_region (h : FreeReusable U K) (hn₀ : ∃ n₀ : PosProfile C, ∀ j < K, 0 < pivot U n₀ j) (R : ℝ) :
    RegionFloor U K R (reuseFloor h hn₀ R K) :=
  (FamilyFloor.all h hn₀ R K le_rfl).region h hn₀

/-- A common positive density on the entire row space for an arbitrary bounded-mass family. -/
theorem reuse_minor {ι : Type} {N : ι → PosProfile C} {Λ : ℝ} (h : FreeReusable U K)
    (hn₀ : ∃ n₀ : PosProfile C, ∀ j < K, 0 < pivot U n₀ j) (hΛ : ∀ i, refocusMass U K (N i) ≤ Λ) :
    ∀ k ≤ K, ∃ w, Minor (lawsAt U N k) univ w := by
  let R := max Λ 1
  have hL i : refocusMass U K (N i) ≤ R := (hΛ i).trans (le_max_left _ _)
  have hR : 0 ≤ R := zero_le_one.trans (le_max_right _ _)
  have hN (i) : N i ∈ DyckRegion U K (R : WithTop ℝ) := by
    intro j hj t T
    exact WithTop.coe_le_coe.mpr ((single_le_sum (f := fun S : Refocusing U j t => S.monomial U (N i))
      (fun S _ => (S.monomial_pos U _).le) (mem_univ T)).trans ((refocusSum_le_mass hj T.root.1).trans (hL i)))
  have hp := reuse_all_profiles h hn₀.choose_spec
  have H := FamilyFloor.all h hn₀ R K le_rfl
  let δ := reuseFloor h hn₀ R K
  have hδ : 0 < δ := H.pos
  obtain ⟨B, c, hB, he⟩ := hat_envelope h hp le_rfl
  let S := B * (R / δ) ^ c
  have hS (i) : B * priorSize U K (N i) ^ c ≤ S := by
    have hu : priorSize U K (N i) ≤ R / δ :=
      div_le_div₀ hR ((refocusMass_mono (Nat.sub_le K 1)).trans (hL i)) hδ (H.piv ⟨N i, hN i⟩)
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (zero_le_one.trans (one_le_priorSize _)) hu c) hB
  have hS0 : 0 ≤ S := mul_nonneg hB (pow_nonneg (div_nonneg hR hδ.le) _)
  obtain ⟨A, d, hd, hg⟩ := h.gate_osc_all
  intro k hk
  induction k with
  | zero =>
    refine ⟨1, measurable_const, fun _ => one_pos, fun i => ?_⟩
    rw [actLeb_zero, withDensity_one]
    exact le_rfl
  | succ k ih =>
    have hk' : k < K := hk
    obtain ⟨w, hw⟩ := ih hk'.le
    have hl i := (H.piv ⟨N i, hN i⟩).trans (pivotFloor_le_pivot hk' (hp (N i) k hk'))
    have hy i j (hj : j < K) : ∑ t : Fin j, |yangLink U (N i) j t| ≤ S * R :=
      (he j hj (N i)).2.2.trans (mul_le_mul (hS i) (hL i) (zero_le_one.trans one_le_refocusMass) hS0)
    exact Minor.extend_live (m := fun i => rowMean U (N i) k) (s := fun i => √(pivot U (N i) k))
      hw (by simp) (mem_univ _) (sqrt_pos.mpr hδ) (show 0 < 1 + S by positivity)
      (fun i => measurable_rowMean h hk'.le)
      (fun i => abs_rowMean_le (hg k hk').nonneg hd hg le_rfl (hy i) hk' ((he k hk' (N i)).2.1.trans (hS i)))
      (fun i => ⟨sqrt_le_sqrt (hl i), (he k hk' (N i)).1.trans ((hS i).trans (le_add_of_nonneg_left one_pos.le))⟩)
      fun i => lawAt_succ_eq h hk' (fun j hj => hp (N i) j (hj.trans_le hk))

section Polynomial

local notation "ρ" => (fun R : ℝ => 1 + max R 0)

private lemma radius_one (R : ℝ) : 1 ≤ ρ R := le_add_of_nonneg_right (le_max_right ..)

omit [Fintype C] [Nonempty C] [DecidableEq C] in
private lemma ctl_massCap : Ctl ρ (massCap U K) := by
  have hr : Ctl ρ (fun R => max R 0) := (Ctl.size ρ fun R => zero_le_one.trans (radius_one R)).mono fun R => by
    rw [abs_of_nonneg (le_max_right R 0), abs_of_nonneg (zero_le_one.trans (radius_one R))]
    exact le_add_of_nonneg_left zero_le_one
  unfold massCap
  exact (Ctl.const ρ 1).add radius_one (Ctl.sum radius_one (range K) fun j _ =>
    Ctl.sum radius_one (range j) fun t _ => (Ctl.const ρ (Fintype.card (Refocusing U j t))).mul radius_one hr)

/-- Each step multiplies the preceding inverse floor by at most a polynomial in that floor
and the radius. -/
private lemma polynomial_prefix (h : FreeReusable U K) (hn₀ : ∃ n : PosProfile C, ∀ j < K, 0 < pivot U n j)
    (hg : RowPolynomial U K) : ∀ k ≤ K, ∃ F, Ctl ρ F ∧ ∀ R, FamilyFloor U K R k (F R)⁻¹ := by
  intro k hk
  induction k with
  | zero =>
    exact ⟨_, Ctl.const ρ 1, fun R => by simpa using (FamilyFloor.zero (U := U) (K := K) (R := R))⟩
  | succ k ih =>
    have hk' : k < K := hk
    obtain ⟨F, hf, H⟩ := ih hk'.le
    obtain ⟨B, a, hB, hfloor⟩ := polynomial_gate_floor h hn₀ hg hk'
    let G (R : ℝ) := B * (massCap U K R * F R)^a
    have hG : Ctl ρ G := (Ctl.const ρ B).mul radius_one
      ((ctl_massCap.mul radius_one hf).pow radius_one a)
    refine ⟨_, hf.add radius_one hG, fun R => ?_⟩
    have hf0 : 0 < F R := inv_pos.mp (H R).pos
    have hm : 0 < massCap U K R := by
      unfold massCap
      positivity
    have hg0 : 0 < G R := mul_pos hB (pow_pos (mul_pos hm hf0) _)
    have hnew (i : Region U K R) : GateFloor U k (lawAt U i.val k) (G R)⁻¹ := by
      have hs : size U k i.val ≤ massCap U K R * F R := by
        rw [size, div_eq_mul_inv]
        exact mul_le_mul ((refocusMass_mono hk'.le).trans (refocusMass_region i le_rfl))
          ((inv_le_iff_one_le_mul₀ pivotFloor_pos).mpr
            (by simpa [mul_comm] using (inv_le_iff_one_le_mul₀ hf0).mp ((H R).piv i)))
          (inv_nonneg.mpr pivotFloor_pos.le) hm.le
      have hs0 := zero_lt_one.trans_le (one_le_size (U := U) (k := k) (n := i.val))
      exact (hfloor i.val).weaken (inv_anti₀ (by positivity)
        (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hs0.le hs a) hB.le))
    exact ((H R).extend (inv_pos.mpr hg0) hnew).weaken (inv_pos.mpr (add_pos hf0 hg0))
      (le_min (inv_anti₀ hf0 (le_add_of_nonneg_right hg0.le))
        (inv_anti₀ hg0 (le_add_of_nonneg_left hf0.le)))

/-- With actual polynomial row gates, the pivot and Gram floors are inverse polynomial in
the radius, even with repeated orientations. -/
theorem reuse_polynomial_floor (h : FreeReusable U K)
    (hn₀ : ∃ n₀ : PosProfile C, ∀ j < K, 0 < pivot U n₀ j) (hg : RowPolynomial U K) :
    ∃ (B : ℝ) (a : ℕ), 0 < B ∧ ∀ R : ℝ, RegionFloor U K R (B * (1 + max R 0)^a)⁻¹ := by
  obtain ⟨F, ⟨B, a, hB, hf⟩, H⟩ := polynomial_prefix h hn₀ hg K le_rfl
  refine ⟨1+B, a, by positivity, fun R => ?_⟩
  have hf0 : 0 < F R := inv_pos.mp (H R).pos
  have hle : F R ≤ (1+B) * (1 + max R 0)^a :=
    ((le_abs_self _).trans (hf R)).trans (mul_le_mul_of_nonneg_right
      (le_add_of_nonneg_left zero_le_one) (pow_nonneg (zero_le_one.trans (radius_one R)) _))
  exact ((H R).weaken (inv_pos.mpr (hf0.trans_le hle)) (inv_anti₀ hf0 hle)).region h hn₀

/-- The gate z₁² gives a positive fourth pivot with both 1 and z₁ retained in the forward block. -/
theorem square_floor_witness :
    FreeReusable squareUsage 4 ∧ RowPolynomial squareUsage 4 ∧
    (∀ n : PosProfile Bool, (∀ j < 4, 0 < pivot squareUsage n j) ∧
      squareUsage.skeleton.keep (moving squareUsage n) 3
        (cls squareUsage.skeleton.mat squareUsage.skeleton.tr 3) = {0, 2}) ∧
    ∃ (B : ℝ) (a : ℕ), 0 < B ∧ ∀ R : ℝ, RegionFloor squareUsage 4 R (B * (1 + max R 0)^a)⁻¹ :=
  ⟨square_reusable, square_polynomial, fun n => ⟨square_positive n, square_keep n⟩,
    reuse_polynomial_floor square_reusable ⟨⟨fun _ => 1, fun _ => Nat.one_pos⟩, square_positive _⟩ square_polynomial⟩

end Polynomial

end TensorEngine.DyckTracking
