/- P486 Corollary 2*(2)(b): on the Dyck region of a reusable program whose gates are independent, every pivot and every
   retained population Gram block of the prefix is bounded below, by one induction over the prefix: the floors give a
   size bound, the size bound gives the hat controls of Corollary 2*(1), and those give a positive density minorant of
   the next row law, which gives the next floors. -/
import TensorEngine.Proofs.DyckTracking.Reuse
import TensorEngine.Proofs.DyckTracking.ReuseLeast
import TensorEngine.Proofs.DyckTracking.ReuseMean
import TensorEngine.Proofs.DyckTracking.Uniform

open MeasureTheory ProbabilityTheory Finset Real
open scoped Classical ENNReal

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ} {U : Usage C M 0} {N : ι → PosProfile C}

local notation "cl" => cls U.skeleton.mat U.skeleton.tr

variable (U N) in
/-- Floors for the first `k` steps of a family of profiles: the pivots, the retained Gram blocks, and a positive
density minorant of the row law. -/
structure FamilyFloor (k : ℕ) : Prop where
  piv : ∃ δ : ℝ, 0 < δ ∧ ∀ i, ∀ j < k, δ ≤ pivot U (N i) j
  gram : ∃ c : ℝ, 0 < c ∧ ∀ i, ∀ j < k, ∀ w : Fin (2 * M), ∀ s : Finset ℕ, (∀ a ∈ s, a < j ∧ cl a = w) →
    ∀ v : ℕ → ℝ, c * ∑ a ∈ s, v a ^ 2 ≤
      ∑ a ∈ s, ∑ b ∈ s, v a * v b * popGram (moving U (N i)).σ (frz U (N i)) (lawAt U (N i) j) a b
  minor : ∃ w, Minor (lawsAt U N k) univ w

omit [Fintype C] [Nonempty C] in
lemma FamilyFloor.zero : FamilyFloor U N 0 := by
  refine ⟨⟨1, one_pos, fun _ j hj => absurd hj (Nat.not_lt_zero _)⟩,
    ⟨1, one_pos, fun _ j hj => absurd hj (Nat.not_lt_zero _)⟩, 1, measurable_const, fun _ => one_pos, fun i => ?_⟩
  have he : lawsAt U N 0 i = Measure.dirac Fin.elim0 := rfl
  rw [he, actLeb_zero, withDensity_one]

omit [Fintype C] [Nonempty C] in
lemma FamilyFloor.of_isEmpty [IsEmpty ι] (k : ℕ) : FamilyFloor U N k :=
  ⟨⟨1, one_pos, fun i => isEmptyElim i⟩, ⟨1, one_pos, fun i => isEmptyElim i⟩,
    1, measurable_const, fun _ => one_pos, fun i => isEmptyElim i⟩

variable (U) in
/-- The inputs of one orientation among the first `k + 1`. -/
def classBlock (k : ℕ) (w : Fin (2 * M)) : Finset ℕ := (range (k + 1)).filter fun a => cl a = w

omit [Fintype C] [Nonempty C] [DecidableEq C] in
private lemma mem_classBlock {a : ℕ} {w : Fin (2 * M)} : a ∈ classBlock U k w ↔ a ≤ k ∧ cl a = w := by
  simp [classBlock]

omit [Fintype C] [Nonempty C] [DecidableEq C] in
private lemma refocusMass_mono {k' : ℕ} {n : PosProfile C} (hk : k ≤ k') : refocusMass U k n ≤ refocusMass U k' n :=
  add_le_add le_rfl (sum_le_sum_of_subset_of_nonneg (range_mono hk)
    fun _ _ _ => sum_nonneg fun _ _ => refocus_nonneg U _ _ _)

omit [Fintype C] [Nonempty C] in
private lemma min_le_pivotFloor {δ : ℝ} {n : PosProfile C} (hδ : ∀ j < k, δ ≤ pivot U n j) :
    min 1 δ ≤ pivotFloor U k n := by
  unfold pivotFloor
  refine le_min' _ _ _ fun x hx => ?_
  rcases mem_insert.mp hx with rfl | hx
  · exact min_le_left _ _
  · obtain ⟨j, hj, rfl⟩ := mem_image.mp hx
    exact (min_le_right _ _).trans (hδ j (mem_range.mp (mem_filter.mp hj).1))

section Step

variable (h : Reusable U K) (hli : GateIndep U K)
include h hli

/-- The quadratic forms of the inputs of each orientation among the first `k + 1` have a common floor, given a density
minorant of the row laws. -/
private lemma class_floor [Nonempty ι] (hk : k < K) {w : Row k → ℝ≥0∞} (hw : Minor (lawsAt U N k) univ w) :
    ∃ c : ℝ, 0 < c ∧ ∀ i, ∀ w' : Fin (2 * M), ∀ v : ℕ → ℝ,
      c * ∑ a ∈ classBlock U k w', v a ^ 2 ≤
        ∫ u, (∑ a ∈ classBlock U k w', v a * inpAt U (N i) k a u) ^ 2 ∂lawAt U (N i) k := by
  obtain ⟨i₀⟩ := ‹Nonempty ι›
  have hint (i : ι) (a b : ℕ) : Integrable (fun u => xg U k a u * xg U k b u) (lawAt U (N i) k) := by
    simpa only [inpAt_eq_xg] using integrable_inp_mul h hk a b
  have hper (w' : Fin (2 * M)) : ∃ c : ℝ, 0 < c ∧ ∀ i, ∀ v : ℕ → ℝ,
      c * ∑ a ∈ classBlock U k w', v a ^ 2 ≤
        ∫ u, (∑ a ∈ classBlock U k w', v a * inpAt U (N i) k a u) ^ 2 ∂lawAt U (N i) k := by
    obtain ⟨c, hc, hcf⟩ := gram_floor (s := classBlock U k w') (F := fun a => xg U k a) (μ := lawsAt U N k)
      (β := (actLeb (univ : Finset (Fin k))).withDensity w) hw.le (fun a _ b _ => (hint i₀ a b).mono_measure (hw.le i₀))
      (fun v hv => by
        have hl : actLeb (univ : Finset (Fin k)) ≪ (actLeb (univ : Finset (Fin k))).withDensity w :=
          withDensity_absolutelyContinuous' hw.meas.aemeasurable (ae_of_all _ fun u => (hw.pos u).ne')
        exact hli k hk _ (fun a ha => (mem_classBlock.1 ha).1) (fun a ha b hb => by
          rw [(mem_classBlock.1 ha).2, (mem_classBlock.1 hb).2]) v (hl.ae_le hv))
      fun i v => integrable_sq_sum (fun a _ b _ => hint i a b) v
    exact ⟨c, hc, fun i v => by simpa only [inpAt_eq_xg] using hcf i v⟩
  choose c hc hcf using hper
  obtain ⟨c₀, hc₀, hle⟩ := exists_pos_le_fin c hc
  exact ⟨c₀, hc₀, fun i w' v => (mul_le_mul_of_nonneg_right (hle w') (sum_nonneg fun _ _ => sq_nonneg _)).trans
    (hcf w' i v)⟩

/-- One step of the induction over the prefix. -/
theorem FamilyFloor.succ [Nonempty ι] (hΛ : ∃ Λ : ℝ, ∀ i, ∀ k ≤ K, refocusMass U k (N i) ≤ Λ) (hk : k < K)
    (H : FamilyFloor U N k) : FamilyFloor U N (k + 1) := by
  obtain ⟨δ, hδ, hfl⟩ := H.piv
  obtain ⟨g₀, hg₀, hgr⟩ := H.gram
  obtain ⟨w, hw⟩ := H.minor
  obtain ⟨c, hc, hcf⟩ := class_floor h hli hk hw
  have hblock (i : ι) (w' : Fin (2 * M)) (s : Finset ℕ) (hs : ∀ a ∈ s, a < k ∧ cl a = w') (v : ℕ → ℝ) :
      c * ∑ a ∈ s, v a ^ 2 ≤
        ∑ a ∈ s, ∑ b ∈ s, v a * v b * popGram (moving U (N i)).σ (frz U (N i)) (lawAt U (N i) k) a b := by
    have hsub : s ⊆ classBlock U k w' := fun a ha => mem_classBlock.2 ⟨(hs a ha).1.le, (hs a ha).2⟩
    have hz : ∀ a ∈ classBlock U k w', a ∉ s → (if a ∈ s then v a else 0) = 0 := fun a _ ha => by simp [ha]
    have e1 : ∑ a ∈ classBlock U k w', (if a ∈ s then v a else 0) ^ 2 = ∑ a ∈ s, v a ^ 2 := by
      rw [← sum_subset hsub fun a ha hns => by rw [hz a ha hns]; simp]
      exact sum_congr rfl fun a ha => by simp [ha]
    have e2 (u : Row k) : ∑ a ∈ classBlock U k w', (if a ∈ s then v a else 0) * inpAt U (N i) k a u =
        ∑ a ∈ s, v a * inpAt U (N i) k a u := by
      rw [← sum_subset hsub fun a ha hns => by rw [hz a ha hns]; simp]
      exact sum_congr rfl fun a ha => by simp [ha]
    have := hcf i w' fun a => if a ∈ s then v a else 0
    simp_rw [e1, e2] at this
    rwa [integral_sq_sum fun a _ b _ => integrable_inp_mul h hk a b] at this
  have hpk (i : ι) : c ≤ pivot U (N i) k := by
    have hsub : insert k (U.skeleton.keep (moving U (N i)) k (cl k)) ⊆ classBlock U k (cl k) := fun a ha =>
      mem_classBlock.2 ((mem_insert.1 ha).elim (fun e => e ▸ ⟨le_rfl, rfl⟩) fun hm =>
        ⟨(mem_keep_lt hm).1.le, (mem_keep_lt hm).2⟩)
    have h1 : 1 ≤ ∑ a ∈ classBlock U k (cl k), resVec U (N i) k a ^ 2 := by
      have := single_le_sum (f := fun a => resVec U (N i) k a ^ 2) (fun _ _ => sq_nonneg _)
        (mem_classBlock.2 ⟨le_rfl, rfl⟩ : k ∈ classBlock U k (cl k))
      simpa [resVec] using this
    have h2 := hcf i (cl k) (resVec U (N i) k)
    simp_rw [← resStar_eq_sum hsub] at h2
    exact (le_mul_of_one_le_right hc.le h1).trans h2
  have hδ'0 : 0 < min δ c := lt_min hδ hc
  have hpiv (i : ι) (j : ℕ) (hj : j < k + 1) : min δ c ≤ pivot U (N i) j := by
    rcases Nat.lt_succ_iff_lt_or_eq.1 hj with hj | rfl
    · exact (min_le_left _ _).trans (hfl i j hj)
    · exact (min_le_right _ _).trans (hpk i)
  have hz (i : ι) : ∀ j < k + 1, 0 < pivot U (N i) j := fun j hj => hδ'0.trans_le (hpiv i j hj)
  obtain ⟨i₀⟩ := ‹Nonempty ι›
  obtain ⟨Λ, hΛ⟩ := hΛ
  have hΛ0 : 0 ≤ Λ := zero_le_one.trans (one_le_refocusMass.trans (hΛ i₀ (k + 1) hk))
  have hρ (i : ι) : size U (k + 1) (N i) ≤ Λ / min 1 (min δ c) :=
    div_le_div₀ hΛ0 ((refocusMass_mono hk).trans (hΛ i K le_rfl)) (lt_min one_pos hδ'0)
      (min_le_pivotFloor fun j hj => hpiv i j hj)
  have h1 (i : ι) : 1 ≤ Λ / min 1 (min δ c) := one_le_size.trans (hρ i)
  have HP := reuse_population (N := N) (ρ := fun _ => Λ / min 1 (min δ c)) h hk hz hρ
  have hs : ∀ _ : ι, Λ / min 1 (min δ c) ≤ Λ / min 1 (min δ c) := fun _ => le_rfl
  obtain ⟨Bq, hBq0, hBq⟩ := (HP.hat.scale k (Nat.lt_succ_self k)).bdd hs h1
  obtain ⟨Cc, hCc0, hCc⟩ := (HP.hat.coef k (Nat.lt_succ_self k)).bdd hs h1
  have hlink : ∀ j < k + 1, ∃ B : ℝ, 0 ≤ B ∧ ∀ i, abs (∑ t : Fin j, |yangLink U (N i) j t|) ≤ B := fun j hj =>
    (HP.hat.link j hj).bdd hs h1
  choose! Bl hBl0 hBl using hlink
  have hΛ' (j : ℕ) (hj : j < k + 1) (i : ι) : ∑ t : Fin j, |yangLink U (N i) j t| ≤ ∑ l ∈ range (k + 1), Bl l :=
    (le_abs_self _).trans ((hBl j hj i).trans
      (single_le_sum (f := Bl) (fun l hl => hBl0 l (mem_range.1 hl)) (mem_range.2 hj)))
  obtain ⟨A, d, hd, hg⟩ := h.gate_osc_all
  have hA : 0 ≤ A := (hg k hk).nonneg
  have hgrow (i : ι) (u : Row k) : |rowMean U (N i) k u| ≤
      (A * (1 + ∑ l ∈ range (k + 1), Bl l) + Cc * (((k + 1 : ℕ) : ℝ) * (1 + A * (1 + ∑ l ∈ range (k + 1), Bl l)))) *
        (1 + ‖u‖) ^ d :=
    abs_rowMean_le hA hd hg hk (fun j hj => hΛ' j hj i) (Nat.lt_succ_self k) ((le_abs_self _).trans (hCc i)) u
  obtain ⟨wd, hwd⟩ := Minor.extend_live (μ := lawsAt U N k) (ν := lawsAt U N (k + 1)) (A := univ) (A' := univ)
    (m := fun i => rowMean U (N i) k) (s := fun i => √(pivot U (N i) k)) (l := √(min δ c))
    (S := √(max Bq 1)) hw (fun j => by simp) (mem_univ _) (sqrt_pos.2 hδ'0) (sqrt_pos.2 (lt_max_of_lt_right one_pos))
    (fun i => measurable_rowMean h hk.le) hgrow
    (fun i => ⟨sqrt_le_sqrt (hpiv i k (Nat.lt_succ_self k)), sqrt_le_sqrt
      (((le_abs_self _).trans (hBq i)).trans (le_max_left _ _))⟩) fun i => lawAt_succ_eq h hk (hz i)
  refine ⟨⟨min δ c, hδ'0, hpiv⟩, ⟨min g₀ c, lt_min hg₀ hc, fun i j hj w' s hs v => ?_⟩, wd, hwd⟩
  have hnn : 0 ≤ ∑ a ∈ s, v a ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
  rcases Nat.lt_succ_iff_lt_or_eq.1 hj with hj | rfl
  · exact (mul_le_mul_of_nonneg_right (min_le_left _ _) hnn).trans (hgr i j hj w' s hs v)
  · exact (mul_le_mul_of_nonneg_right (min_le_right _ _) hnn).trans (hblock i w' s hs v)

/-- The floors of the first `k` steps of a family whose refocusing masses are bounded. -/
theorem FamilyFloor.all (hΛ : ∃ Λ : ℝ, ∀ i, ∀ k ≤ K, refocusMass U k (N i) ≤ Λ) :
    ∀ k ≤ K, FamilyFloor U N k := by
  rcases isEmpty_or_nonempty ι with hι | hι
  · exact fun k _ => FamilyFloor.of_isEmpty k
  intro k
  induction k with
  | zero => exact fun _ => FamilyFloor.zero
  | succ k ih => exact fun hk => (ih (Nat.le_of_succ_le hk)).succ h hli hΛ hk

end Step

/-- **Corollary 2*(2)**: on the Dyck region of a reusable program with a positive pivot at some profile, every pivot is
bounded below, and so is every retained population Gram block. -/
theorem reuse_region (h : Reusable U K) (hn₀ : ∃ n₀ : PosProfile C, ∀ j < K, 0 < pivot U n₀ j) (R : ℝ) :
    ∃ ℓ : ℝ, 0 < ℓ ∧ ∀ n ∈ DyckRegion U K (R : WithTop ℝ), (∀ j < K, ℓ ≤ pivot U n j) ∧
      ∀ k < K, ∀ w : Fin (2 * M), ∀ v : ℕ → ℝ,
        ℓ * ∑ a ∈ U.skeleton.keep (moving U n) k w, v a ^ 2 ≤
          ∑ a ∈ U.skeleton.keep (moving U n) k w, ∑ b ∈ U.skeleton.keep (moving U n) k w,
            v a * v b * popGram (moving U n).σ (frz U n) (lawAt U n k) a b := by
  obtain ⟨n₀, hn₀⟩ := hn₀
  have hF := FamilyFloor.all (U := U) (N := fun i : Region U K R => i.val) h (gateIndep_of_pivot h hn₀)
    ⟨1 + ∑ j ∈ range K, ∑ t ∈ range j, Fintype.card (Refocusing U j t) * max R 0, fun i k hk =>
      (refocusMass_mono hk).trans (refocusMass_region i le_rfl)⟩ K le_rfl
  obtain ⟨δ, hδ, hfl⟩ := hF.piv
  obtain ⟨g, hg, hgr⟩ := hF.gram
  refine ⟨min δ g, lt_min hδ hg, fun n hn => ⟨fun j hj => (min_le_left _ _).trans (hfl ⟨n, hn⟩ j hj),
    fun k hk w v => ?_⟩⟩
  exact (mul_le_mul_of_nonneg_right (min_le_right _ _) (sum_nonneg fun _ _ => sq_nonneg _)).trans
    (hgr ⟨n, hn⟩ k hk w _ (fun a ha => by
      obtain ⟨h1, h2, -⟩ := mem_retained_iff.1 ha
      exact ⟨h1, h2⟩) v)

end TensorEngine.DyckTracking
