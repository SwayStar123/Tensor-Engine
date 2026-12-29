/- Null-test transfer implies all the required column spans, including the
   chronological restriction on the opposite block. -/
import TensorEngine.Proofs.DyckTracking.EmpZero

open MeasureTheory Finset Filter Real Matrix
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking.Empirical

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward GenX AllRoots

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k j : ℕ}
  {U : Usage C M 0} {R : WithTop ℝ} {x : Sample U K R k} {i : Region U K R}

local notation "cl" => cls U.skeleton.mat U.skeleton.tr
local notation "opp" => oppClass U.skeleton.mat U.skeleton.tr k

/-- Only determinants and the nondegeneracy of each live conditional
marginal are needed for null-test transfer. -/
structure Rank (x : Sample U K R k) : Prop where
  same : IsUnit (gramOn (inputCols x) (prev U x.i.val k)).det
  opposite : IsUnit (gramOn (inputCols x) (basisAt U x.i.val k)).det
  live : 0 < pivot U x.i.val k → 0 < sigma x ∧ ∀ j, restrictP x j j ≤ 1/2

def Ranked : ∀ {k}, Sample U K R k → Prop
  | 0, _ => True
  | _+1, x => Ranked x.prev ∧ Rank x.prev

def Support (i : Region U K R) (k : ℕ) :=
  ∀ (c : C) (f : Row k → ℝ), Measurable f → Reads U c f → f =ᵐ[lawAt U i.val k] 0 →
    ∀ᵐ e ∂seedLaw i k, Ranked (⟨i,e⟩ : Sample U K R k) →
      ∀ j : Fin (Width i.val), j.val < width i c → f (rows (⟨i,e⟩ : Sample U K R k) j) = 0

def Exact (x : Sample U K R k) (j : ℕ) : Prop :=
  inputCols x j = ∑ r ∈ prev U x.i.val j, U.skeleton.coef (moving U x.i.val) j r • inputCols x r

omit [Fintype C] [Nonempty C] [DecidableEq C] in
private lemma same_input (he : cl k = cl j) : U.skeleton.inputClass k = U.skeleton.inputClass j := by
  obtain ⟨hm,ht⟩ := (cls_eq_iff U.skeleton.mat U.skeleton.tr).mp he
  simp [inputClass_eq, hm, ht]

variable (h : FreeReusable U K) (hk : k < K)
include h hk

lemma Support.exact (ht : Support i k) (hj : j ≤ k) (hp : pivot U i.val j = 0) :
    ∀ᵐ e ∂seedLaw i k, Ranked (⟨i,e⟩ : Sample U K R k) → Exact (⟨i,e⟩ : Sample U K R k) j := by
  let S := insert j (prev U i.val j)
  let v := resVec U i.val j
  let F (u : Row k) := ∑ r ∈ S, v r * inpAt U i.val k r u
  have hs (r) (hr : r ∈ S) : r ≤ j ∧ cl r = cl j := by
    rcases mem_insert.mp hr with rfl | hr
    · exact ⟨le_rfl, rfl⟩
    exact ⟨(mem_keep_lt hr).1.le, (mem_keep_lt hr).2⟩
  have hm : Measurable F := by
    refine Finset.measurable_sum S fun r hr => measurable_const.mul ?_
    have hl := (hs r hr).1.trans hj
    rw [show inpAt U i.val k r = _ from funext (inpAt_eq hl)]
    exact (h.gate_meas (hl.trans_lt hk) 0).comp (measurable_restrRow hl)
  have hr : Reads U (U.skeleton.inputClass j) F := by
    intro u w hw
    refine sum_congr rfl fun r hmem => congrArg _ ?_
    obtain ⟨hl, he⟩ := hs r hmem
    rw [inpAt_eq (hl.trans hj), inpAt_eq (hl.trans hj)]
    exact gate_reads U r 0 _ _ fun t htc => hw (Fin.castLE (hl.trans hj) t)
      (htc.trans (same_input he))
  have hz : F =ᵐ[lawAt U i.val k] 0 := by
    have hi : Integrable (fun u => F u ^ 2) (lawAt U i.val k) :=
      integrable_sq_sum (fun a _ b _ => integrable_inp_mul h hk a b) v
    have he : ∫ u, F u ^ 2 ∂lawAt U i.val k = 0 := by
      unfold F
      rw [integral_sq_sum_stage h hj hk S (fun r hr => (hs r hr).1)]
      refine Eq.trans ?_ hp
      exact integral_congr_ae (ae_of_all _ fun u => congrArg (· ^ 2) (resStar_eq_sum subset_rfl u).symm)
    filter_upwards [(integral_eq_zero_iff_of_nonneg (fun _ => sq_nonneg _) hi).mp he] with u hu
    exact (pow_eq_zero_iff two_ne_zero).mp hu
  filter_upwards [ht _ _ hm hr hz] with e he
  intro hg
  let y : Sample U K R k := ⟨i,e⟩
  have hc : ∑ r ∈ S, v r • inputCols y r = 0 := by
    ext t
    rw [Finset.sum_apply]
    have heq (r) (hr : r ∈ S) : inputCols y r t =
        if t.val < width i (U.skeleton.inputClass j) then
          √((Width i.val : ℝ) / width i (U.skeleton.inputClass j)) * inpAt U i.val k r (rows y t)
        else 0 := by
      obtain ⟨hl, hh⟩ := hs r hr
      rw [inputCols_eq y (hl.trans hj), same_input hh, inpAt_eq (hl.trans hj),
        show thetaHat y = 0 from Subsingleton.elim _ _, block]
    by_cases hlt : t.val < width i (U.skeleton.inputClass j)
    · refine Eq.trans ?_ (show √((Width i.val : ℝ) / width i (U.skeleton.inputClass j)) *
        F (rows y t) = 0 by rw [he hg t hlt, mul_zero])
      unfold F
      rw [mul_sum]
      exact sum_congr rfl fun r hr => by rw [Pi.smul_apply, smul_eq_mul, heq r hr, ite_eq_left hlt, mul_left_comm]
    · exact sum_eq_zero fun r hr => by rw [Pi.smul_apply, smul_eq_mul, heq r hr, ite_eq_right hlt, mul_zero]
  have hnot : j ∉ prev U i.val j := fun hj => (mem_keep_lt hj).1.false
  have hv (r) (hr : r ∈ prev U i.val j) : v r = -U.skeleton.coef (moving U i.val) j r := by
    simp only [v, resVec, ite_eq_right (mem_keep_lt hr).1.ne, ite_eq_left hr]
    rfl
  unfold S at hc
  rw [sum_insert hnot, sum_congr rfl fun r hr => by rw [hv r hr, neg_smul], sum_neg_distrib,
    show v j = 1 by simp [v, resVec], one_smul, ← sub_eq_add_neg, sub_eq_zero] at hc
  exact hc

end TensorEngine.DyckTracking.Empirical
