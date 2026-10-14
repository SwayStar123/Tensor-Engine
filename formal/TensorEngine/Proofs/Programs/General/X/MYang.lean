/- Yang's form of the Ż coefficients, for any number of correlated uses.

   Fix an instruction k and the class C' of uses opposite to k (same matrix, other direction), with nonzero limit
   pivots L = `cholK` (the Cholesky factor of the stage-k limit Gram matrix of the inputs). The Ż term of k in the
   row map is Σ_(t<k, C') c*_tk dir_t. With Yang's coefficients a = `yangA` (back substitution,
   c*_t = Σ_j a_j L_jt, `zdotC_eq_sum`) and the Gram-Schmidt identity x̃^j = Σ_s L_js dir_s (`xin_eq_sum_dir`):
     Σ_t c*_tk dir_t = Σ_j a_j x̃^j(Z)                                  (`yang_form`)
   and a_j is the expected derivative of the residual of k along the direction w_j = `yangDir` in which the Gaussian
   part Ẑ_j = Σ_s L_js ξ_s of use j moves by 1 and the Gaussian parts of the other uses of C' do not
   (`yangW_dual`): a_j = E[⟨w_j, ξ⟩ res_k(ξ)] (`yangA_eq_cov`) = E[∂res_k/∂w_j] (`yangA_eq_deriv`, φ differentiable).
   This is Yang's Ż = Σ_j x̃^j E[∂x̃^k/∂Ẑ^j] with ∂/∂Ẑ_j the derivative along w_j (total in the row). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MPivot

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K k : ℕ)

/-- Nonzero limit pivots of the uses of the class opposite to k. -/
def OppPivots : Prop :=
  ∀ t < k, cls mat tr t = oppClass mat tr k → cholK mat tr σ φ ψ K k t t ≠ 0

variable {mat tr σ φ ψ K k}

lemma cholK_gt {i t : ℕ} (h : i < t) : cholK mat tr σ φ ψ K k i t = 0 := cholRec_gt _ _ h

/-- A sum over Fin k of a function vanishing beyond i, as a sum over Fin i plus the term i. -/
lemma sum_fin_upto {f : ℕ → ℝ} {i : ℕ} (hi : i < k) (hz : ∀ s, i < s → f s = 0) :
    ∑ s : Fin k, f s = (∑ s : Fin i, f s) + f i := by
  rw [Fin.sum_univ_eq_sum_range (fun s => f s) k, Fin.sum_univ_eq_sum_range (fun s => f s) i,
    ← Finset.sum_range_add_sum_Ico _ (Nat.succ_le_of_lt hi), Finset.sum_range_succ]
  have : ∑ s ∈ Finset.Ico (i + 1) k, f s = 0 :=
    Finset.sum_eq_zero fun s hs => hz s (by have := (Finset.mem_Ico.1 hs).1; omega)
  rw [this, add_zero]

/-- **The directions w_j are dual to the Gaussian parts**: Σ_s L_is w_j(s) = δ_ij for the uses i, j of C'. -/
theorem yangW_dual (hpiv : OppPivots mat tr σ φ ψ K k) {i : ℕ} (hi : i < k)
    (hic : cls mat tr i = oppClass mat tr k) (j : ℕ) :
    ∑ s : Fin k, (if cls mat tr s = oppClass mat tr k then cholK mat tr σ φ ψ K k i s * yangW mat tr σ φ ψ K k j s
      else 0) = if i = j then 1 else 0 := by
  rw [sum_fin_upto (f := fun s => if cls mat tr s = oppClass mat tr k then
      cholK mat tr σ φ ψ K k i s * yangW mat tr σ φ ψ K k j s else 0) hi
    (fun s hs => by simp only [cholK_gt hs, zero_mul, ite_self])]
  simp only [hic, if_true]
  have hW : yangW mat tr σ φ ψ K k j i = ((if i = j then 1 else 0) - ∑ s : Fin i,
      if cls mat tr s = oppClass mat tr k then cholK mat tr σ φ ψ K k i s * yangW mat tr σ φ ψ K k j s else 0)
      / cholK mat tr σ φ ψ K k i i := by
    rw [yangW, if_pos ⟨hi, hic⟩]
  rw [hW]
  field_simp [hpiv i hi hic]
  ring

/-- **Back substitution**: c*_t = Σ_(j, C') a_j L_jt for every use t of C'. -/
theorem zdotC_eq_sum (hpiv : OppPivots mat tr σ φ ψ K k) {t : ℕ} (ht : t < k)
    (htc : cls mat tr t = oppClass mat tr k) :
    zdotC mat tr σ φ ψ K k t = ∑ i : Fin k, if cls mat tr i = oppClass mat tr k then
      yangA mat tr σ φ ψ K k i * cholK mat tr σ φ ψ K k i t else 0 := by
  have hA : yangA mat tr σ φ ψ K k t = (zdotC mat tr σ φ ψ K k t - ∑ i : Fin k,
      if h : t < (i : ℕ) ∧ cls mat tr i = oppClass mat tr k then
        yangA mat tr σ φ ψ K k i * cholK mat tr σ φ ψ K k i t else 0) / cholK mat tr σ φ ψ K k t t := by
    rw [yangA, if_pos ⟨ht, htc⟩]
  have hsplit : ∀ i : Fin k, (if cls mat tr i = oppClass mat tr k then
      yangA mat tr σ φ ψ K k i * cholK mat tr σ φ ψ K k i t else 0)
      = (if h : t < (i : ℕ) ∧ cls mat tr i = oppClass mat tr k then
          yangA mat tr σ φ ψ K k i * cholK mat tr σ φ ψ K k i t else 0)
        + (if (i : ℕ) = t then yangA mat tr σ φ ψ K k t * cholK mat tr σ φ ψ K k t t else 0) := by
    intro i
    rcases lt_trichotomy (i : ℕ) t with h | h | h
    · have hz : cholK mat tr σ φ ψ K k i t = 0 := cholK_gt h
      simp [hz, show ¬ t < (i : ℕ) by omega, show (i : ℕ) ≠ t by omega]
    · subst h
      simp [htc]
    · simp [h, show (i : ℕ) ≠ t by omega]
  rw [Finset.sum_congr rfl fun i _ => hsplit i, Finset.sum_add_distrib]
  have hone : (∑ i : Fin k, if (i : ℕ) = t then yangA mat tr σ φ ψ K k t * cholK mat tr σ φ ψ K k t t else 0)
      = yangA mat tr σ φ ψ K k t * cholK mat tr σ φ ψ K k t t := by
    rw [Finset.sum_eq_single ⟨t, ht⟩ (fun b _ hb => if_neg (fun h => hb (Fin.ext h)))
      (fun h => absurd (Finset.mem_univ _) h)]
    simp
  rw [hone, hA]
  field_simp [hpiv t ht htc]
  ring

/-- Yang's coefficient a_j is the w_j-combination of the Ż coefficients. -/
theorem yangA_eq_sum (hpiv : OppPivots mat tr σ φ ψ K k) {j : ℕ} (hj : j < k)
    (hjc : cls mat tr j = oppClass mat tr k) :
    yangA mat tr σ φ ψ K k j = ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
      yangW mat tr σ φ ψ K k j t * zdotC mat tr σ φ ψ K k t else 0 := by
  have h1 : (∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
      yangW mat tr σ φ ψ K k j t * zdotC mat tr σ φ ψ K k t else 0)
      = ∑ t : Fin k, ∑ i : Fin k, if cls mat tr t = oppClass mat tr k then (if cls mat tr i = oppClass mat tr k then
          yangA mat tr σ φ ψ K k i * (cholK mat tr σ φ ψ K k i t * yangW mat tr σ φ ψ K k j t) else 0) else 0 := by
    refine Finset.sum_congr rfl fun t _ => ?_
    split_ifs with htc
    · rw [zdotC_eq_sum hpiv t.isLt htc, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      split_ifs <;> ring
    · simp
  rw [h1, Finset.sum_comm]
  have h2 : ∀ i : Fin k, (∑ t : Fin k, if cls mat tr t = oppClass mat tr k then (if cls mat tr i = oppClass mat tr k then
        yangA mat tr σ φ ψ K k i * (cholK mat tr σ φ ψ K k i t * yangW mat tr σ φ ψ K k j t) else 0) else 0)
      = if (i : ℕ) = j then yangA mat tr σ φ ψ K k j else 0 := by
    intro i
    by_cases hic : cls mat tr i = oppClass mat tr k
    · have hd := yangW_dual hpiv i.isLt hic j
      have : (∑ t : Fin k, if cls mat tr t = oppClass mat tr k then (if cls mat tr i = oppClass mat tr k then
            yangA mat tr σ φ ψ K k i * (cholK mat tr σ φ ψ K k i t * yangW mat tr σ φ ψ K k j t) else 0) else 0)
          = yangA mat tr σ φ ψ K k i * ∑ s : Fin k, (if cls mat tr s = oppClass mat tr k then
              cholK mat tr σ φ ψ K k i s * yangW mat tr σ φ ψ K k j s else 0) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun t _ => ?_
        simp only [hic, if_true]
        split_ifs <;> ring
      rw [this, hd]
      split_ifs with h
      · subst h; ring
      · ring
    · have hij : (i : ℕ) ≠ j := fun h => hic (h ▸ hjc)
      simp [hic, hij]
  rw [Finset.sum_congr rfl fun i _ => h2 i]
  rw [Finset.sum_eq_single ⟨j, hj⟩ (fun b _ hb => if_neg (fun h => hb (Fin.ext h)))
    (fun h => absurd (Finset.mem_univ _) h)]
  simp

variable (hφ : JointPL φ) (hK : k < K)
include hφ hK

/-- **Gram-Schmidt in the limit row map**: x̃^j(Z) = Σ_(s, C') L_js dir_s for the uses j of C'. -/
theorem xin_eq_sum_dir (hpiv : OppPivots mat tr σ φ ψ K k) {j : ℕ} (hj : j < k)
    (hjc : cls mat tr j = oppClass mat tr k) (ξ : Fin k → ℝ) :
    inpM σ φ (thetaStarG mat tr σ φ ψ K k) k j (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ)
      = ∑ s : Fin k, if cls mat tr s = oppClass mat tr k then
          cholK mat tr σ φ ψ K k j s * sg (stG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ) 1 s else 0 := by
  have hm : mat k = mat j := (((cls_eq_opp_iff mat tr).1 hjc).1).symm
  have hd := sg_dir_rec mat tr σ φ hj (thetaStarG mat tr σ φ ψ K k) ξ
  rw [pg_star_inv mat tr σ ψ hφ hj hK hm] at hd
  have hL := hpiv j hj hjc
  have hsum : (∑ t : Fin j, if cls mat tr t = cls mat tr j then
        pg (thetaStarG mat tr σ φ ψ K k) 0 j t * sg (stG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ) 1 t else 0)
      = ∑ t : Fin j, if cls mat tr t = oppClass mat tr k then
        cholK mat tr σ φ ψ K k j t * sg (stG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ) 1 t else 0 := by
    refine Finset.sum_congr rfl fun t _ => ?_
    rw [hjc]
    split_ifs
    · rw [pg_star_chol mat tr σ ψ hφ hj t.isLt.le]
      rfl
    · rfl
  rw [hsum] at hd
  rw [sum_fin_upto (f := fun s => if cls mat tr s = oppClass mat tr k then
      cholK mat tr σ φ ψ K k j s * sg (stG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ) 1 s else 0) hj
    (fun s hs => by simp only [cholK_gt hs, zero_mul, ite_self])]
  simp only [hjc, if_true]
  change cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) j j ≠ 0 at hL
  rw [hd]
  unfold cholK
  field_simp
  ring

/-- **Yang's form of the Ż term**: Σ_(t, C') c*_tk dir_t = Σ_(j, C') a_j x̃^j(Z), pointwise in the Gaussian row. -/
theorem yang_form (hpiv : OppPivots mat tr σ φ ψ K k) (ξ : Fin k → ℝ) :
    (∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
        zdotC mat tr σ φ ψ K k t * sg (stG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ) 1 t else 0)
      = ∑ j : Fin k, if cls mat tr j = oppClass mat tr k then
        yangA mat tr σ φ ψ K k j
          * inpM σ φ (thetaStarG mat tr σ φ ψ K k) k j (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ) else 0 := by
  set D := fun s : ℕ => sg (stG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ) 1 s
  have h1 : (∑ j : Fin k, if cls mat tr j = oppClass mat tr k then
        yangA mat tr σ φ ψ K k j
          * inpM σ φ (thetaStarG mat tr σ φ ψ K k) k j (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ) else 0)
      = ∑ j : Fin k, ∑ s : Fin k, if cls mat tr j = oppClass mat tr k then (if cls mat tr s = oppClass mat tr k then
          yangA mat tr σ φ ψ K k j * cholK mat tr σ φ ψ K k j s * D s else 0) else 0 := by
    refine Finset.sum_congr rfl fun j _ => ?_
    split_ifs with hjc
    · rw [xin_eq_sum_dir hφ hK hpiv j.isLt hjc ξ, Finset.mul_sum]
      refine Finset.sum_congr rfl fun s _ => ?_
      split_ifs <;> simp [D, mul_assoc]
    · simp
  rw [h1, Finset.sum_comm]
  refine Finset.sum_congr rfl fun s _ => ?_
  by_cases hsc : cls mat tr s = oppClass mat tr k
  · rw [if_pos hsc, zdotC_eq_sum hpiv s.isLt hsc, Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [hsc, if_true]
    split_ifs <;> simp [D]
  · simp [hsc]

omit hK in
/-- Yang's coefficient as a covariance: a_j = E[⟨w_j, ξ⟩ res_k(ξ)]. -/
theorem yangA_eq_cov (hpiv : OppPivots mat tr σ φ ψ K k) {j : ℕ} (hj : j < k)
    (hjc : cls mat tr j = oppClass mat tr k) :
    yangA mat tr σ φ ψ K k j
      = ∫ ξ, (∑ t, yangDir mat tr σ φ ψ K k j t * ξ t) * resStar mat tr σ φ ψ K k ξ ∂(stdPi k) := by
  rw [yangA_eq_sum hpiv hj hjc]
  obtain ⟨L, p, hpl⟩ := locPL_resStar mat tr σ ψ hφ K k
  simp_rw [Finset.sum_mul]
  rw [integral_finset_sum _ fun t _ => ((integrable_coord_mul_pl t hpl).const_mul (yangDir mat tr σ φ ψ K k j t)).congr
    (ae_of_all _ fun ξ => by ring)]
  refine Finset.sum_congr rfl fun t _ => ?_
  by_cases htc : cls mat tr t = oppClass mat tr k
  · rw [if_pos htc, zdotC, zdotStar_eq_cov mat tr σ ψ hφ t.isLt htc, ← integral_const_mul]
    congr 1
    funext ξ
    simp only [yangDir]
    ring
  · have hw : yangW mat tr σ φ ψ K k j t = 0 := by rw [yangW, if_neg (fun h => htc h.2)]
    simp [if_neg htc, yangDir, hw]

omit hK in
/-- Yang's coefficient as an expected derivative: a_j = E[∂res_k/∂w_j] (φ differentiable in the row). -/
theorem yangA_eq_deriv (hφd : ∀ a (v : Fin a → ℝ), Differentiable ℝ (φ a v)) (hpiv : OppPivots mat tr σ φ ψ K k)
    {j : ℕ} (hj : j < k) (hjc : cls mat tr j = oppClass mat tr k) :
    yangA mat tr σ φ ψ K k j
      = ∫ ξ, fderiv ℝ (resStar mat tr σ φ ψ K k) ξ (yangDir mat tr σ φ ψ K k j) ∂(stdPi k) := by
  rw [yangA_eq_sum hpiv hj hjc]
  obtain ⟨L, p, hpl⟩ := locPL_resStar mat tr σ ψ hφ K k
  have hint : ∀ t : Fin k, Integrable (fun ξ => fderiv ℝ (resStar mat tr σ φ ψ K k) ξ (Pi.single t 1)) (stdPi k) := by
    intro t
    refine integrable_stdPi_of_growth (measurable_fderiv_apply_const ℝ _ _).aestronglyMeasurable
      (C := |L| * 2 ^ p) (r := p) fun ξ => ?_
    have h1 := (fderiv ℝ (resStar mat tr σ φ ψ K k) ξ).le_opNorm (Pi.single t 1)
    have h2 : ‖(Pi.single t (1 : ℝ) : Fin k → ℝ)‖ = 1 := by rw [Pi.norm_single, norm_one]
    rw [h2, mul_one, Real.norm_eq_abs] at h1
    exact h1.trans (norm_fderiv_le_of_pl hpl ξ)
  have hexp : ∀ ξ, fderiv ℝ (resStar mat tr σ φ ψ K k) ξ (yangDir mat tr σ φ ψ K k j)
      = ∑ t, yangDir mat tr σ φ ψ K k j t * fderiv ℝ (resStar mat tr σ φ ψ K k) ξ (Pi.single t 1) := by
    intro ξ
    conv_lhs => rw [pi_eq_sum_univ (yangDir mat tr σ φ ψ K k j)]
    rw [map_sum]
    refine Finset.sum_congr rfl fun t _ => ?_
    rw [map_smul, smul_eq_mul]
    congr 2
    funext i
    simp [Pi.single_apply, eq_comm]
  simp_rw [hexp]
  rw [integral_finset_sum _ fun t _ => (hint t).const_mul _]
  refine Finset.sum_congr rfl fun t _ => ?_
  by_cases htc : cls mat tr t = oppClass mat tr k
  · rw [if_pos htc, zdotC, zdotGM_stein mat tr σ ψ hφ hφd t.isLt htc, integral_const_mul]
    rfl
  · have hw : yangW mat tr σ φ ψ K k j t = 0 := by rw [yangW, if_neg (fun h => htc h.2)]
    simp [if_neg htc, yangDir, hw]

end TensorEngine.Programs.GenX
