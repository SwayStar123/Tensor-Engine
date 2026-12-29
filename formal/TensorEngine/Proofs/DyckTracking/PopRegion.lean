/- Simultaneous induction on positive pivot floors, moment bounds and
   normal-equation solutions on *all* opposite uses. -/
import TensorEngine.Proofs.DyckTracking.PopDirections
import TensorEngine.Proofs.DyckTracking.PopEnvelope
import TensorEngine.Proofs.DyckTracking.Uniform

open MeasureTheory Finset
open scoped Matrix Classical

noncomputable section

namespace TensorEngine.DyckTracking.AllRoots

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {C ι : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ}
  {U : Usage C M 0} {N : ι → PosProfile C} {a : ι → Entries k} {D A Λ : ℝ}

/-- The bound before reduction to retained columns. Each column pays only for
its own trees. -/
def Priced (U : Usage C M 0) (N : ι → PosProfile C) (k : ℕ) : Prop :=
  ∃ B : ℝ, 0 ≤ B ∧ ∀ i, ∃ b, Normal U (N i) k k b ∧
    ∀ r ∈ U.partners k, |b r| ≤ B * U.refocusSum (N i) k r

omit [Fintype C] [Nonempty C] in
lemma prepare (hk : k ≤ K) (hΛ : 1 ≤ Λ) (hm : ∀ i, refocusMass U K (N i) ≤ Λ)
    (ht : ∀ j < k, Priced U N j) :
    ∃ (a : ι → Entries k) (D : ℝ), Ready U N a D := by
  choose B hB hb using fun j : Fin k => ht j j.isLt
  choose b hn hl using hb
  let a (i : ι) (p : Fin k × Fin k) := if p.2.val ∈ U.partners p.1 then b p.1 i p.2 else 0
  have he (i) (j r : ℕ) (hj : j < k) (hr : r ∈ U.partners j) :
      entry (a i) j r = b ⟨j, hj⟩ i r := by
    simp [entry, a, hj, ((U.mem_partners.mp hr).1.trans hj), hr]
  have hz (i j r) (h : ¬ (j < k ∧ r ∈ U.partners j)) : entry (a i) j r = 0 := by
    by_cases hj : j < k
    · simp [entry, a, hj, show r ∉ U.partners j from fun hr => h ⟨hj, hr⟩]
    · simp [entry, hj]
  let S := ∑ j, B j
  let D := 1 + S * Λ
  have hS : 0 ≤ S := sum_nonneg fun _ _ => hB _
  have hD : 0 < D := add_pos_of_pos_of_nonneg one_pos (mul_nonneg hS (zero_le_one.trans hΛ))
  have hs (j) : B j ≤ S := single_le_sum (f := B) (fun _ _ => hB _) (mem_univ j)
  refine ⟨a, D, hD, fun i j hj t ht => ?_, fun i j r => ?_, fun i j r => ?_⟩
  · exact Eq.trans (sum_congr rfl fun r hr => congrArg (· * _) (he i j r hj hr)) (hn ⟨j, hj⟩ i t ht)
  · by_cases h : j < k ∧ r ∈ U.partners j
    · rw [he i j r h.1 h.2]
      exact (hl ⟨j, h.1⟩ i r h.2).trans ((mul_le_mul (hs _) ((refocusSum_le_mass
        (h.1.trans_le hk) (U.mem_partners.mp h.2).1).trans (hm i)) (refocus_nonneg _ _ _ _) hS).trans
          (le_add_of_nonneg_left zero_le_one))
    rw [hz i j r h, abs_zero]
    exact hD.le
  · by_cases h : j < k ∧ r ∈ U.partners j
    · rw [he i j r h.1 h.2]
      exact (hl ⟨j, h.1⟩ i r h.2).trans (mul_le_mul_of_nonneg_right
        ((hs _).trans ((le_mul_of_one_le_right hS hΛ).trans (le_add_of_nonneg_left zero_le_one)))
          (refocus_nonneg _ _ _ _))
    rw [hz i j r h, abs_zero]
    exact mul_nonneg hD.le (refocus_nonneg _ _ _ _)

variable (h : FreeReusable U K)
include h

lemma Ready.solve (hk : k < K) (ha : Ready U N a D)
    (hw : Envelope (fun i => liftEquiv h hk.le (N i)) A) (m : PosProfile C) : Priced U N k := by
  obtain ⟨y, B, hB, hy, hb⟩ := ha.innovations h hk hw m
  refine ⟨B, hB, fun i => ?_⟩
  obtain ⟨b, hle, he⟩ := ShiftBox.represent (hatMat U (N i) k) (fun j => B * incoming U (N i) k j)
    (y i) (fun _ => mul_nonneg hB (incoming_nonneg _ _)) (hb i)
  refine ⟨_, normal_of_shift (n := N i) (prefix_free h hk.le) le_rfl b
    (fun j hj => absurd j.isLt (not_lt.mpr hj)) (fun v => (hy i v).symm.trans (he v)), fun r hr => ?_⟩
  rw [GenX.eg_fin _ (U.mem_partners.mp hr).1, abs_mul, abs_of_pos (U.edgeRatio_pos k _),
    Usage.refocusSum, ← refocusing_path_sum U (U.mem_partners.mp hr) (N i), mul_left_comm B]
  exact mul_le_mul_of_nonneg_left (hle _) (U.edgeRatio_pos _ _).le

/-- Bounded refocusing mass suffices, without a pivot, regularity or table hypothesis
beyond the polynomial-growth Borel usage. -/
theorem controlled_population [Countable ι] (hΛ : 1 ≤ Λ) (hm : ∀ i, refocusMass U K (N i) ≤ Λ)
    (hk : k ≤ K) : Levels U N k ∧ ∀ j < k, Priced U N j := by
  induction k with
  | zero => exact ⟨Levels.zero, fun j hj => absurd hj (Nat.not_lt_zero j)⟩
  | succ k ih =>
    obtain ⟨hs, ht⟩ := ih (Nat.le_of_succ_le hk)
    obtain ⟨a, D, ha⟩ := prepare (Nat.le_of_succ_le hk) hΛ hm ht
    obtain ⟨A, hw⟩ := hs.envelope h (Nat.le_of_succ_le hk)
    let m : PosProfile C := ⟨fun _ => 1, fun _ => one_pos⟩
    obtain ⟨E, hu⟩ := ha.upper h hk hw m
    obtain ⟨δ, hδ, hl⟩ := ha.lower h hk hw
    refine ⟨hs.extend hδ hu hl, fun j hj => ?_⟩
    rcases (Nat.lt_succ_iff.mp hj).eq_or_lt with rfl | hj
    · exact ha.solve h hk hw m
    · exact ht j hj

theorem borel_population (R : ℝ) :
    Levels U (fun i : Region U K R => i.val) K ∧
      ∀ j < K, Priced U (fun i : Region U K R => i.val) j :=
  controlled_population h (le_add_of_nonneg_right (sum_nonneg fun _ _ =>
    sum_nonneg fun _ _ => mul_nonneg (Nat.cast_nonneg _) (le_max_right _ _)))
      (fun i => refocusMass_region (R := R) i le_rfl) le_rfl

/-- Moment-free Borel gates under reuse, including arbitrary zero pivots. On a
finite Dyck region the retained coefficients obey the all-root tree bound. -/
theorem reuse_borel_region (R : ℝ) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion U K (R : WithTop ℝ), ∀ k < K,
      Normal U n K k (retainedLink U n K k) ∧
        ∀ t, |retainedLink U n K k t| ≤ B * ∑ r ∈ U.partners k, U.refocusSum n k r := by
  refine retained_region h R fun k hk => ?_
  obtain ⟨A, hA, ha⟩ := (borel_population h R).2 k hk
  refine ⟨A, hA, fun n hn => ?_⟩
  obtain ⟨b, hb, hbo⟩ := ha ⟨n, hn⟩
  exact ⟨b, (normal_stage h le_rfl hk.le hk b).mpr hb, hbo⟩

/-- The pseudo-Lipschitz specialization. Polynomial growth is already part of
`FreeReusable`; no continuity is needed for the region bound. -/
theorem reuse_zero_region (_hl : ∀ j < K, PolyLip (gate₀ U j)) (R : ℝ) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion U K (R : WithTop ℝ), ∀ k < K,
      Normal U n K k (retainedLink U n K k) ∧
        ∀ t, |retainedLink U n K k t| ≤ B * ∑ r ∈ U.partners k, U.refocusSum n k r :=
  reuse_borel_region h R

end TensorEngine.DyckTracking.AllRoots
