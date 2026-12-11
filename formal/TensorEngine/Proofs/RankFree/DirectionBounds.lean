-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.AdmissionDefs
import TensorEngine.Proofs.RankFree.ExecMoments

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

lemma inverse_pivots_bdd {k : ℕ} (hk : k < K) {S : Set ℕ} (h : P.Mixed S)
    (hg : ∀ a b, P.opp a k → P.opp b k →
      Conv Rate.FastRate (fun n W => GenX.empGram P.input (P.rows k n W) a b)
        (Measurable.popGram 1 (P.frozen K) (P.law k) a b))
    (hs : ∀ t, P.opp t k → P.pivot t = 0 → P.pivotStable t) :
    ∀ t, P.opp t k → Mode.fast.bdd fun n W =>
      (gsNrm (cls P.mat P.tr) (GenX.xin P.input (P.rows K n W)) t)⁻¹ := by
  sorry

lemma direction_step_bdd {k t : ℕ} (hk : k < K) (ht : P.opp t k)
    (hInv : Mode.fast.bdd fun n W =>
      (gsNrm (cls P.mat P.tr) (GenX.xin P.input (P.rows K n W)) t)⁻¹)
    (hx : ∀ r > 0, Mode.fast.bdd fun n W => mom (2 * r) (GenX.xin P.input (P.rows k n W) t))
    (hprev : ∀ j < t, P.opp j k → P.dirFlat j)
    (hdet : ∀ n W r, 0 < r →
      let x := GenX.xin P.input (P.rows K n W)
      let c := cls P.mat P.tr
      mom (2 * r) (gsDir c x t) ≤ ((gsNrm c x t)⁻¹) ^ (2 * r) *
        (((t : ℝ) + 1) ^ (2 * r) * (mom (2 * r) (x t) +
          ∑ j ∈ range t, if c j = c t then ip (x t) (x t) ^ r * mom (2 * r) (gsDir c x j) else 0))) :
    P.dirFlat t := by
  sorry

lemma flat_of_gram_and_stable {k : ℕ} (hk : k < K) {S : Set ℕ} (h : P.Mixed S)
    (hg : ∀ a b, P.opp a k → P.opp b k →
      Conv Rate.FastRate (fun n W => GenX.empGram P.input (P.rows k n W) a b)
        (Measurable.popGram 1 (P.frozen K) (P.law k) a b))
    (hx : ∀ t, P.opp t k → ∀ r > 0,
      Mode.fast.bdd fun n W => mom (2 * r) (GenX.xin P.input (P.rows k n W) t))
    (hs : ∀ t, P.opp t k → P.pivot t = 0 → P.pivotStable t) :
    ∀ t, P.opp t k → P.dirFlat t := by
  have hi := inverse_pivots_bdd P hk h hg hs
  intro t
  induction t using Nat.strong_induction_on with
  | h t ih =>
    intro ht
    exact direction_step_bdd P hk ht (hi t ht) (hx t ht) (fun j hj => ih j hj)
      (fun n W r hr => StableDeg.mom_gsDir_le _ _ _ hr)

lemma flat_of_stable (S : Set ℕ) {k : ℕ} (hk : k < K) (h : P.Mixed S)
    (hp : P.prefix .fast S k)
    (hopp : ∀ t, P.opp t k → P.pureGrowth S t ∧ (P.pivot t = 0 → P.pivotStable t)) :
    ∀ t, P.opp t k → P.dirFlat t :=
  flat_of_gram_and_stable P hk h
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

end TensorEngine.Programs.RankFree
