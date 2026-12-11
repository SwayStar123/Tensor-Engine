-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.DirectionBounds
import TensorEngine.Proofs.RankFree.SinglePivot
import TensorEngine.Proofs.RankFree.PrefixLaw
import TensorEngine.Proofs.RankFree.Transfer
import TensorEngine.Proofs.Programs.Measurable.GSRegress

open Finset MeasureTheory
open scoped Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

lemma admitted_col (S : Set ℕ) {k : ℕ} (hk : k < K) (h : P.Mixed S)
    (hp : P.prefix .fast S k) (hadm : P.admits S k)
    (hx : Mode.fast.bdd fun n W => Stab.ms (GenX.xin P.input (P.rows k n W) k)) :
    ∀ r > 0, Mode.fast.bdd fun n W => mom (2 * r) (GenX.colOf (P.rows (k + 1) n W) k) := by
  have hX := input_measurable P S h
  apply (sum_moment_iff P .fast hk
    (pivot_free_moments P .fast hX hk hx
      (fun s hs _ hr => bdd_ans P .fast hX (hs.trans_lt hk) hr))).mpr
  apply sum_of_terms P
  rcases hadm with hn | hs | hd | ⟨t₀, ht₀⟩
  · exact fun t ht => (hn t ht).elim
  · exact fun t ht => zdot_flat P hX hk ht hx (flat_of_stable P S hk h hp hs t ht)
  · exact fun t ht => zdot_flat P hX hk ht hx (hd t ht)
  · intro t ht
    by_cases he : t = t₀
    · subst t
      exact zdot_single_pivot P S hk h hp ht₀
    · have hh : t < t₀ := by
        by_contra! hge
        have hm := (GenX.cls_eq_opp_iff P.mat P.tr).mp ht.2
        exact ht₀.noReuse t (lt_of_le_of_ne hge (Ne.symm he)) ht.1 hm.1
      exact zdot_flat P hX hk ht hx (ht₀.earlierFlat t hh ht)

/-- The mixed-program premise ensures consistency of the scalar centers across prefixes. -/
lemma pivot_stable_of_exact {k t : ℕ} (hk : k < K) (ht : t < k)
    {S : Set ℕ} (hm : P.Mixed S)
    (hθ : P.scalarCv Rate.FastRate k) (h : P.exactInput t) : P.pivotStable t := by
  obtain ⟨ρ, hρ, a, _, ha⟩ := h
  let c : Row (count L P.stage t) := fun l => P.star t l
  let θ (n : ℕ) (W : Draw M n) : Row (count L P.stage t) := fun l => P.emp (P.rows t n W) l
  have hθ' := P.scalarCv_prefix_of_mixed hm ht.le hk.le hθ
  have hcont : ContinuousAt (fun v : Row (count L P.stage t) => ‖v - c‖) c :=
    (continuous_id.sub continuous_const).norm.continuousAt
  have hcube := Mode.fast.cv_map_tuple θ c (fun l => hθ' l l.isLt) _ hcont
  refine Rate.FastRate.mono (fun n _ => ?_) (hcube ρ hρ)
  apply measure_mono
  intro W hW
  by_contra hbad
  have hle : ‖θ n W - c‖ ≤ ρ := by
    change ¬ ρ ≤ |‖θ n W - c‖ - ‖c - c‖| at hbad
    simpa only [sub_self, norm_zero, sub_zero, abs_of_nonneg (norm_nonneg _)] using (not_le.mp hbad).le
  let T := Measurable.retained P.mat P.tr 1 (P.frozen K) (P.law t) (cls P.mat P.tr t)
  let x := GenX.xin P.input (P.rows t n W)
  let a' (j : ℕ) : ℝ := if j ∈ T then a j (θ n W) else 0
  have hT (j : ℕ) (hj : j ∈ T) : j < t ∧ cls P.mat P.tr j = cls P.mat P.tr t :=
    (Measurable.mem_retained_iff.1 hj).imp_right And.left
  have hcf : ∀ j < t, a' j ≠ 0 → cls P.mat P.tr j = cls P.mat P.tr t := by
    intro j _ hj
    by_cases hmem : j ∈ T
    · exact (hT j hmem).2
    · exact (hj (if_neg hmem)).elim
  have hxt : x t = ∑ j ∈ T, a j (θ n W) • x j := by
    funext i
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    have hh := ha (P.rows t n W i) (θ n W) hle
    change P.φ t (P.rows t n W i, θ n W) =
      (∑ j ∈ T, a j (θ n W) * P.φ j
        (read (P.rows t n W i) j, read (θ n W) (count L P.stage j))) at hh
    have hx (j : ℕ) (hj : j ≤ t) : x j i =
        P.φ j (read (P.rows t n W i) j, read (θ n W) (count L P.stage j)) := by
      rw [read_eq_restrRow hj]
      simp only [x, GenX.xin, dite_eq_left hj, Program.input, ite_eq_left (hj.trans_lt (ht.trans hk))]
      apply congrArg (fun z => P.φ j (_, z))
      funext l
      rw [read_eq_restrRow (P.count_mono hj)]
      exact (P.emp_prefix hj (P.rows t n W) l.isLt).symm
    have hself : read (P.rows t n W i) t = P.rows t n W i := read_eq_restrRow le_rfl _
    have hθself : read (θ n W) (count L P.stage t) = θ n W := read_eq_restrRow le_rfl _
    rw [hx t le_rfl, hself, hθself, hh]
    exact Finset.sum_congr rfl fun j hj => congrArg (a j (θ n W) * ·) (hx j (hT j hj).1.le).symm
  have hres : x t - ∑ j ∈ range t, a' j • x j = 0 := by
    rw [show (∑ j ∈ range t, a' j • x j) = ∑ j ∈ T, a j (θ n W) • x j by
      unfold a'
      simp only [ite_smul, zero_smul, sum_ite_mem,
        inter_eq_right.2 (fun j hj => Finset.mem_range.2 (hT j hj).1)]]
    rw [← hxt, sub_self]
  have horth : ∀ j < t, cls P.mat P.tr j = cls P.mat P.tr t →
      ip (x t - ∑ a ∈ range t, a' a • x a) (x j) = 0 := by
    intro j _ _
    rw [hres, ip_zero_left]
  apply hW
  change gsNrm (cls P.mat P.tr) x t = 0
  rw [gsNrm, ← Measurable.resid_eq_gsRes (cls P.mat P.tr) x hcf horth, hres, ip_zero_left, Real.sqrt_zero]

lemma mixed_of_local_admission (S : Set ℕ) (h : P.Mixed S)
    (hadm : ∀ k < K, k ∈ S → P.prefix .fast S k → P.admits S k)
    (f : Kernel K (count L P.stage K)) (hf : Admissible S 1 f (P.law K) (fun l => P.star K l)) :
    P.momBdd .fast S K ∧ P.transfer Rate.FastRate f := by
  have hp := transfer_prefix P .fast S h fun k hk hp _ hx =>
    add_col_moments P .fast S k hp.2.2 fun hs => admitted_col P S hk h hp (hadm k hk hs hp) hx
  exact ⟨hp.2.2, hp.1, hp.2.1, transfer_test P .fast S le_rfl h hp f hf⟩

/-- P449 T2.3: repaired square mixed-growth theorem with zero-based G-vars. -/
theorem mixed_growth_rate (S : Set ℕ) (h : P.Mixed S) (ha : ∀ k < K, k ∈ S → P.admits S k)
    (f : Kernel K (count L P.stage K)) (hf : Admissible S 1 f (P.law K) (fun l => P.star K l)) :
    P.momBdd .fast S K ∧ P.transfer Rate.FastRate f :=
  mixed_of_local_admission P S h (fun k hk hs _ => ha k hk hs) f hf

/-- P449 T2.6: square admissible programs with all-row identities at opposite-class zero pivots. -/
theorem exact_opposite_rate (S : Set ℕ) (h : P.Mixed S) (ha : P.exactOpposite S)
    (f : Kernel K (count L P.stage K)) (hf : Admissible S 1 f (P.law K) (fun l => P.star K l)) :
    P.momBdd .fast S K ∧ P.transfer Rate.FastRate f := by
  apply mixed_of_local_admission P S h _ f hf
  intro k hk hs hp
  apply Or.inr
  apply Or.inl
  intro t ht
  obtain ⟨hg, he⟩ := ha k hk hs t ht
  refine ⟨hg, fun hzero => ?_⟩
  rcases he with hpos | hex
  · exact ((ne_of_gt hpos) hzero).elim
  · exact pivot_stable_of_exact P hk ht.1 h hp.2.1 hex

end TensorEngine.Programs.RankFree
