import TensorEngine.Proofs.RankFree.SinglePivot

open Finset

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

lemma pure_growth_moments (S : Set ℕ) {k t : ℕ} (hk : k < K) (ht : t < k)
    (hp : P.prefix .fast S k) (hg : P.pureGrowth S t) :
    ∀ r > 0, Mode.fast.bdd fun n W => mom (2 * r) (GenX.xin P.input (P.rows k n W) t) := by
  sorry

lemma opposite_gram_cv (S : Set ℕ) {k a b : ℕ} (hk : k < K) (ha : P.opp a k) (hb : P.opp b k)
    (h : P.Mixed S) (hp : P.prefix .fast S k) (hga : P.pureGrowth S a) (hgb : P.pureGrowth S b) :
    Conv Rate.FastRate (fun n W => GenX.empGram P.input (P.rows k n W) a b)
      (Measurable.popGram 1 (P.frozen K) (P.law k) a b) := by
  sorry

lemma flat_of_gram_and_stable {k : ℕ} (hk : k < K)
    (hg : ∀ a b, P.opp a k → P.opp b k →
      Conv Rate.FastRate (fun n W => GenX.empGram P.input (P.rows k n W) a b)
        (Measurable.popGram 1 (P.frozen K) (P.law k) a b))
    (hx : ∀ t, P.opp t k → ∀ r > 0,
      Mode.fast.bdd fun n W => mom (2 * r) (GenX.xin P.input (P.rows k n W) t))
    (hs : ∀ t, P.opp t k → P.pivot t = 0 → P.pivotStable t) :
    ∀ t, P.opp t k → P.dirFlat t := by
  sorry

lemma flat_of_stable (S : Set ℕ) {k : ℕ} (hk : k < K) (h : P.Mixed S)
    (hp : P.prefix .fast S k)
    (hopp : ∀ t, P.opp t k → P.pureGrowth S t ∧ (P.pivot t = 0 → P.pivotStable t)) :
    ∀ t, P.opp t k → P.dirFlat t :=
  flat_of_gram_and_stable P hk
    (fun a b ha hb => opposite_gram_cv P S hk ha hb h hp (hopp a ha).1 (hopp b hb).1)
    (fun t ht => pure_growth_moments P S hk ht.1 hp (hopp t ht).1) (fun t ht => (hopp t ht).2)

lemma zdot_flat (hX : GenX.Meas P.input) {k t : ℕ} (hk : k < K) (ht : P.opp t k)
    (hx : Mode.fast.bdd fun n W => Stab.ms (GenX.xin P.input (P.rows k n W) k))
    (hd : P.dirFlat t) :
    ∀ r > 0, Mode.fast.bdd fun n W => mom (2 * r) (NoRank.zdot P.mat P.tr P.input n K W k t) := by
  sorry

lemma sum_of_terms {k : ℕ}
    (h : ∀ t, P.opp t k →
      ∀ r > 0, Mode.fast.bdd fun n W => mom (2 * r) (NoRank.zdot P.mat P.tr P.input n K W k t)) :
    ∀ r > 0, Mode.fast.bdd fun n W => mom (2 * r)
      (∑ t ∈ range k, if cls P.mat P.tr t = oppClass P.mat P.tr k then
        NoRank.zdot P.mat P.tr P.input n K W k t else 0) := by
  sorry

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

lemma pivot_stable_of_exact {k t : ℕ} (hk : k < K) (ht : t < k)
    (hθ : P.scalarCv Rate.FastRate k) (h : P.exactInput t) : P.pivotStable t := by
  sorry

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
  · exact pivot_stable_of_exact P hk ht.1 hp.2.1 hex

end TensorEngine.Programs.RankFree
