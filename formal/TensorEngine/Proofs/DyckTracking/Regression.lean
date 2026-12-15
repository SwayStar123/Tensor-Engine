/- The existing Convention II population recursion on an executed simple prefix. -/
import TensorEngine.Proofs.DyckTracking.Paths
import TensorEngine.Proofs.DyckTracking.Kernel
import TensorEngine.Proofs.BorelFeedback.VarDim.DirectedMomentFree

open MeasureTheory ProbabilityTheory Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} (U : Usage C M 0)

/-- Regular gates whose reads cover their actual dependencies: any reuse, simple or not. -/
structure Reusable (K : ℕ) : Prop where
  regular : MomentFreeRegular U.skeleton K
  reads : ∀ k < K, ∀ u v : Row k, (∀ i : Fin k, i.val ∈ U.reads k → u i = v i) →
    U.skeleton.gate k u 0 = U.skeleton.gate k v 0

/-- Reusable, with every matrix orientation used at most once on the executed prefix. -/
structure Admissible (K : ℕ) : Prop extends Reusable U K where
  simple : simplePrefix U K

def moving (n : PosProfile C) : Scales := ⟨1, fun k => U.edgeRatio k n⟩

abbrev lawAt (n : PosProfile C) (k : ℕ) := (U.skeleton.pop (moving U n) k).law
abbrev pivot (n : PosProfile C) (k : ℕ) := U.skeleton.pivot (moving U n) k
abbrev stein (n : PosProfile C) (k t : ℕ) := U.skeleton.stein (moving U n) k t
abbrev gate (k : ℕ) (u : Row k) := U.skeleton.gate k u 0

def meanAt (n : PosProfile C) (k : ℕ) :=
  meanStar U.skeleton.mat U.skeleton.tr 1 (U.skeleton.freeze (moving U n)) (U.edgeRatio · n) (lawAt U n k)

def touched (k j : ℕ) : ℝ := if j ∈ U.reads k then 1 else 0

variable {U}

section Gates

variable (h : Reusable U K)
include h

lemma Reusable.borel : U.skeleton.jointBorel K := moment_free_borel h.regular.1

lemma Reusable.growth (n : PosProfile C) : ∀ j < K, PolyBounded (U.skeleton.freeze (moving U n) j) := by
  intro j hj
  rw [moment_free_freeze]
  exact h.regular.2 j hj

omit [Fintype C] [Nonempty C] in
lemma Reusable.gate_osc (hk : k < K) :
    ∃ A d, 1 ≤ d ∧ Osc A d (touched U k) (gate U k) := by
  obtain ⟨B,hB,p,hb⟩ := (h.regular.2 k hk).exists_nonneg
  have he (u : Row k) {R : ℝ} (hu : ‖u‖ ≤ R) : |gate U k u| ≤ B * (1 + R)^(p+1) := by
    refine (hb u).trans (mul_le_mul_of_nonneg_left ?_ hB)
    exact (pow_le_pow_right₀ (one_le_one_add_norm u) (Nat.le_succ p)).trans
      (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl hu) _)
  refine ⟨2*B,p+1,by omega,h.regular.1 k hk,by positivity,fun j => ?_,fun u => ?_,fun j _ u v huv => ?_⟩
  · unfold touched
    split <;> simp
  · exact (he u le_rfl).trans (mul_le_mul_of_nonneg_right (by linarith) (by positivity))
  · by_cases hj : j ∈ U.reads k
    · rw [touched, ite_eq_left hj, mul_one]
      refine (abs_sub _ _).trans
        ((add_le_add (he u (le_max_left _ ‖v‖)) (he v (le_max_right ‖u‖ _))).trans_eq ?_)
      rw [Prod.norm_def]
      ring
    · have eq := h.reads k hk u v fun i hi => huv i (by
      rintro rfl
      contradiction)
      simp only [gate, eq, sub_self, abs_zero, touched, ite_eq_right hj, mul_zero, zero_mul, le_refl]

end Gates

variable (n : PosProfile C) (hk : k < K)
include hk

local notation "P" => U.skeleton
local notation "a" => moving U n
local notation "J" => VarDim.Program.keep P a k (oppClass U.skeleton.mat U.skeleton.tr k)

section Reuse

variable (h : Reusable U K)
include h

/-- The positive-pivot opposite uses of an earlier step are retained. -/
private lemma Reusable.mem_block (ht : U.Opp t k) (hp : 0 < pivot U n t) : t ∈ J :=
  (mem_keep_iff_positive h.borel (h.growth n) hk).mpr ⟨ht.1,ht.2,hp⟩

private lemma Reusable.stein_zero (hz : pivot U n t ≤ 0) : stein U n k t = 0 := by
  unfold stein VarDim.Program.stein dStar
  apply solveMat_of_not_mem
  exact fun hi => hz.not_gt ((mem_keep_iff_positive h.borel (h.growth n) hk).mp hi).2.2

/-- The Gram solve defining the Stein vector on the retained opposite block. -/
private lemma Reusable.stein_normal (ht : t ∈ J) :
    ∑ j ∈ J, popGram (a).σ ((P).freeze a) (lawAt U n k) t j * stein U n k j =
      (a).γ k * ∫ u, eg u t * resStar (P).mat (P).tr (a).σ ((P).freeze a) (lawAt U n k) u ∂lawAt U n k :=
  sum_mul_solveMat (isUnit_det_gramMat_retained (population_inp_memLp h.borel (h.growth n) hk) subset_rfl)
    (fun j => (a).γ k * ∫ u, eg u j * resStar (P).mat (P).tr (a).σ ((P).freeze a) (lawAt U n k) u ∂lawAt U n k) ht

omit h hk [Fintype C] [Nonempty C] in
/-- The conditional mean: regression on the retained same-class hats plus the Stein sum over the opposite block. -/
private lemma meanAt_eq (u : Row k) :
    meanAt U n k u = ∑ j ∈ (P).keep a k (cls (P).mat (P).tr k),
        cStar (P).mat (P).tr (a).σ ((P).freeze a) (lawAt U n k) j * eg u j +
      ∑ j ∈ J, stein U n k j * inp (a).σ ((P).freeze a) k j u := rfl

end Reuse

section Simple

variable (h : Admissible U K)
include h

omit [Fintype C] [Nonempty C] in
lemma Admissible.no_same : (P).keep a k (cls (P).mat (P).tr k) = ∅ := by
  refine eq_empty_of_forall_notMem fun j hj => ?_
  obtain ⟨hl,he,_⟩ := mem_retained_iff.mp hj
  exact hl.ne (h.simple (hl.trans hk) hk he)

lemma Admissible.residual (u : Row k) :
    resStar (P).mat (P).tr (a).σ ((P).freeze a) (lawAt U n k) u = gate U k u := by
  change inp (a).σ ((P).freeze a) k k u - ∑ j ∈ (P).keep a k (cls (P).mat (P).tr k), _ = _
  rw [h.no_same n hk, sum_empty, sub_zero]
  rw [inp, dite_eq_left le_rfl]
  change 1 * (P).freeze a k u = _
  rw [moment_free_freeze, one_mul]

lemma Admissible.pivot_eq : pivot U n k = ∫ u, gate U k u ^ 2 ∂lawAt U n k := by
  unfold pivot VarDim.Program.pivot qStar
  simp_rw [h.residual n hk]

omit [Fintype C] [Nonempty C] in
lemma Admissible.mean_eq (u : Row k) :
    meanAt U n k u = ∑ j ∈ J, stein U n k j * inp (a).σ ((P).freeze a) k j u := by
  rw [meanAt_eq n u, h.no_same n hk, sum_empty, zero_add]

omit [Fintype C] [Nonempty C] in
lemma Admissible.first_mean (h₀ : U.partners k = ∅) : meanAt U n k = 0 := by
  have hz : J = ∅ := by
    refine eq_empty_of_forall_notMem fun j hj => ?_
    obtain ⟨hl,he,_⟩ := mem_retained_iff.mp hj
    exact notMem_empty _ (h₀ ▸ U.mem_partners.mpr (show U.Opp j k from ⟨hl,he⟩))
  funext u
  rw [h.mean_eq n hk, hz, sum_empty]
  rfl

variable (ht : U.Opp t k)
include ht

lemma Admissible.return_mean (u : Row k) :
    meanAt U n k u = stein U n k t * gate U t (GenX.restrRow ht.1.le u) := by
  rw [h.mean_eq n hk, sum_eq_single t]
  · rw [inp, dite_eq_left ht.1.le, moment_free_freeze]
    simp only [moving, Pi.one_apply, one_mul]
    rfl
  · intro j hj hne
    obtain ⟨hl,he,_⟩ := mem_retained_iff.mp hj
    exact absurd (h.simple (hl.trans hk) (ht.1.trans hk) (he.trans ht.2.symm)) hne
  · intro hn
    unfold stein VarDim.Program.stein dStar
    unfold VarDim.Program.keep at hn
    rw [solveMat_of_not_mem hn, zero_mul]

lemma Admissible.regression :
    (pivot U n t ≤ 0 → stein U n k t = 0) ∧
    (0 < pivot U n t → pivot U n t * stein U n k t =
      U.edgeRatio k n * ∫ u, eg u t * gate U k u ∂lawAt U n k) := by
  rw [show pivot U n t = (P).pivot a t from rfl]
  refine ⟨h.toReusable.stein_zero n hk, fun hp => ?_⟩
  have hj := h.toReusable.mem_block n hk ht hp
  have hJ : J = {t} := by
    refine eq_singleton_iff_unique_mem.mpr ⟨hj,fun j hj' => ?_⟩
    obtain ⟨hl,he,_⟩ := mem_retained_iff.mp hj'
    exact h.simple (hl.trans hk) (ht.1.trans hk) (he.trans ht.2.symm)
  have H := h.toReusable.stein_normal n hk hj
  rw [hJ, sum_singleton, ← scaled_population_gram_stage h.borel ht.1.le hk.le (ht.1.trans hk) le_rfl le_rfl] at H
  have he : popGram (a).σ ((P).freeze a) (lawAt U n t) t t = (P).pivot a t := by
    rw [popGram, VarDim.Program.pivot, qStar]
    have he := h.no_same n (ht.1.trans hk)
    unfold VarDim.Program.keep at he
    simp only [resStar, he, sum_empty, sub_zero, sq]
  simp_rw [he, h.residual n hk] at H
  exact H

end Simple

end TensorEngine.DyckTracking
