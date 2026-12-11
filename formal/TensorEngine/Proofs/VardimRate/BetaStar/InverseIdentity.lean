-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.ObservedAction
import TensorEngine.Proofs.VardimRate.BetaStar.QueryOrthogonality

open Finset MeasureTheory
open scoped Matrix InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Queries

variable {M I : Type} [DecidableEq M] [Fintype I] [DecidableEq I] (Q : Queries M)

/-- A transpose interchanges the two arguments of the Euclidean bilinear form. -/
theorem inner_mv_transpose (B : Matrix I I ℝ) (v w : Vec I) :
    ⟪v,mv B w⟫_ℝ = ⟪w,mv B.transpose v⟫_ℝ := by
  simp only [PiLp.inner_apply, RCLike.inner_apply, conj_trivial,
    mv,WithLp.ofLp_toLp,Matrix.mulVec_apply_eq_sum,Matrix.transpose_apply]
  simp_rw [Finset.sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/-- Pointwise inverse-free identity (2.1); degenerate Gram directions are included. -/
theorem inverse_free (A : M → Matrix I I ℝ) (h ξ : ℕ → Vec I) (t : ℕ)
    (hn : 0 < Q.width (Q.key t)) : Q.InverseEq A h ξ t := by
  let u := Q.unit h
  let G := Q.innovation A h ξ
  let d := Real.sqrt (Q.width (Q.key t))
  let U (r : ℕ) := Real.sqrt (Q.width (Q.key r)) • mv (Q.orient A r) (u r)
  let H := insert t (Q.prev t false)
  let a (r : ℕ) := if r = t then Q.diag h t else Q.coeff h t r
  let O := Q.prev t true
  have hd : d ≠ 0 := (Real.sqrt_pos.2 (by exact_mod_cast hn)).ne'
  have htS : t ∉ Q.prev t false := fun ht => (lt_irrefl t) (Q.mem_prev_same.mp ht).1
  have hkey (r : ℕ) (hr : r ∈ H) : Q.key r = Q.key t ∧ Q.tr r = Q.tr t := by
    rcases mem_insert.mp hr with rfl | hr
    · exact ⟨rfl,rfl⟩
    · exact (Q.mem_prev_same.mp hr).2
  have hO (s : ℕ) (hs : s ∈ O) : Q.key s = Q.key t ∧ Q.tr s ≠ Q.tr t :=
    (Q.mem_prev_reverse.mp hs).2
  have hzero (r : ℕ) (hr : r ∈ H) (hu : u r = 0) : a r = 0 := by
    by_cases he : r = t
    · subst r
      have hp := Q.input_split h t
      change h t = project (Q.prev t false) u (h t) + _ • u t at hp
      rw [hu,smul_zero,add_zero] at hp
      have hz : h t - project (Q.prev t false) u (h t) = 0 := sub_eq_zero.mpr hp
      change (if t = t then Q.diag h t else Q.coeff h t t) = 0
      rw [if_pos rfl]
      change ‖h t - project (Q.prev t false) u (h t)‖ / d = 0
      rw [hz,norm_zero,zero_div]
    · change (if r = t then Q.diag h t else Q.coeff h t r) = 0
      rw [if_neg he]
      change ⟪u r,h t⟫_ℝ / d = 0
      rw [hu,inner_zero_left,zero_div]
  have hexpand : h t = ∑ r ∈ H, (d*a r) • u r := by
    rw [sum_insert htS]
    have hsum : (∑ r ∈ Q.prev t false, (d*a r) • u r) = project (Q.prev t false) u (h t) := by
      unfold project
      refine sum_congr rfl fun r hr => ?_
      have hrt := (Q.mem_prev_same.mp hr).1.ne
      simp only [a,if_neg hrt,coeff,d,show Q.unit h r = u r from rfl,mul_div_cancel₀ _ hd]
    rw [hsum]
    have hdiag : d*a t = ‖h t - project (Q.prev t false) u (h t)‖ := by
      simp only [a,if_pos rfl,diag,d,u,mul_div_cancel₀ _ hd]
    rw [hdiag,add_comm]
    exact Q.input_split h t
  have hUv : mv (Q.orient A t) (h t) = ∑ r ∈ H, a r • U r := by
    conv_lhs => rw [hexpand]
    simp only [← mvLinear_apply, map_sum,map_smul]
    refine sum_congr rfl fun r hr => ?_
    obtain ⟨hk,ht⟩ := hkey r hr
    simp only [U,hk,d,orient,ht,smul_smul,mvLinear_apply]
    rw [mul_comm d]
  have hG (r : ℕ) (hr : r ∈ H) :
      a r • U r = a r • G r + ∑ s ∈ (Q.prev r true),
        (a r * (⟪u s,U r⟫_ℝ - ⟪u s,G r⟫_ℝ)) • u s := by
    by_cases hu : u r = 0
    · simp [hzero r hr hu]
    have he : G r = U r - project (Q.prev r true) u (U r) + project (Q.prev r true) u (ξ r) := by
      simp only [G,U,u,innovation,if_neg hu]
    have hi (s : ℕ) (hs : s ∈ Q.prev r true) : ⟪u s,G r⟫_ℝ = ⟪u s,ξ r⟫_ℝ := by
      rw [he,inner_add_right,inner_sub_right,Q.inner_project_opposite h r s hs,
        Q.inner_project_opposite h r s hs,sub_self,zero_add]
    have hsum : (∑ s ∈ Q.prev r true, (a r*(⟪u s,U r⟫_ℝ-⟪u s,G r⟫_ℝ)) • u s) =
        a r • (project (Q.prev r true) u (U r) - project (Q.prev r true) u (ξ r)) := by
      simp only [smul_sub,project,smul_sum,← sum_sub_distrib,smul_smul]
      refine sum_congr rfl fun s hs => ?_
      rw [hi s hs, mul_sub, sub_smul]
    rw [hsum,he,smul_add,smul_sub,smul_sub]
    abel
  have hswap (r : ℕ) (hr : r ∈ H) :
      Q.prev r true = O.filter (· < r) := by
    ext s
    rw [mem_filter,Q.mem_prev_reverse,Q.mem_prev_reverse]
    obtain ⟨hk,ht⟩ := hkey r hr
    have hrt : r ≤ t := by
      rcases mem_insert.mp hr with rfl | hr
      · exact le_rfl
      · exact (Q.mem_prev_same.mp hr).1.le
    simp only [hk,ht]
    constructor
    · exact fun ⟨hlt,h⟩ => ⟨⟨hlt.trans_le hrt,h⟩,hlt⟩
    · exact fun ⟨⟨_,h⟩,hlt⟩ => ⟨hlt,h⟩
  have htrans (s : ℕ) (hs : s ∈ O) (r : ℕ) (hr : r ∈ H) :
      ⟪u s,U r⟫_ℝ = ⟪u r,U s⟫_ℝ := by
    obtain ⟨hk,ht⟩ := hkey r hr
    obtain ⟨hskey,hstr⟩ := hO s hs
    have he : Q.orient A s = (Q.orient A r).transpose := by
      unfold orient
      rw [hk,ht,hskey]
      revert hstr
      cases Q.tr t <;> cases Q.tr s <;> simp
    simp only [U,hk,hskey,real_inner_smul_right]
    rw [inner_mv_transpose (Q.orient A r),← he]
  have hUeq (s : ℕ) (hs : s ∈ O) (r : ℕ) (hr : r ∈ H) (hsr : s < r) (hu : u s ≠ 0) :
      ⟪u r,U s⟫_ℝ = ⟪u r,G s⟫_ℝ := by
    have hs' : G s = U s - project (Q.prev s true) u (U s) + project (Q.prev s true) u (ξ s) := by
      simp [G,U,u,innovation,hu]
    have hop (v : Vec I) : ⟪u r,project (Q.prev s true) u v⟫_ℝ = 0 := by
      simp only [project,inner_sum,real_inner_smul_right]
      apply sum_eq_zero
      intro j hj
      obtain ⟨hjs,hjkey,hjtr⟩ := Q.mem_prev_reverse.mp hj
      obtain ⟨hk,ht⟩ := hkey r hr
      obtain ⟨hsk,hst⟩ := hO s hs
      have he : Q.tr r = Q.tr j := by
        exact ht.trans (bool_same_of_ne _ _ _ hst.symm hjtr)
      rw [Q.unit_inner_eq_zero_of_same h (hjs.trans hsr).ne' (hk.trans (hjkey.trans hsk).symm) he,mul_zero]
    simp only [hs',inner_add_right,inner_sub_right,hop,sub_zero,add_zero]
  have hsub (s : ℕ) (hs : s ∈ O) : Q.prev s true = H.filter (· < s) := by
    ext r
    rw [Q.mem_prev_reverse, mem_filter]
    obtain ⟨_,hsk,hst⟩ := Q.mem_prev_reverse.mp hs
    constructor
    · rintro ⟨hrs,hrk,hrt⟩
      have he : Q.tr r = Q.tr t := bool_same_of_ne _ _ _ hrt hst.symm
      exact ⟨mem_insert_of_mem (Q.mem_prev_same.mpr
        ⟨hrs.trans (Q.mem_prev_reverse.mp hs).1,hrk.trans hsk,he⟩),hrs⟩
    · rintro ⟨hr,hrs⟩
      obtain ⟨hk,ht⟩ := hkey r hr
      exact ⟨hrs,hk.trans hsk.symm,ht ▸ Ne.symm hst⟩
  have hmain : (∑ r ∈ H, a r • G r) =
      (∑ r ∈ Q.prev t false, Q.coeff h t r • G r) + Q.diag h t • G t := by
    rw [sum_insert htS,add_comm]
    simp only [a,if_pos rfl]
    congr 1
    exact sum_congr rfl fun r hr => by simp [a,(Q.mem_prev_same.mp hr).1.ne]
  let F (r s : ℕ) := (a r*(⟪u s,U r⟫_ℝ-⟪u s,G r⟫_ℝ)) • u s
  have hcomm : (∑ r ∈ H, ∑ s ∈ Q.prev r true, F r s) =
      ∑ s ∈ O, ∑ r ∈ H.filter (s < ·), F r s := by
    calc
      _ = ∑ r ∈ H, ∑ s ∈ O, if s < r then F r s else 0 := by
        exact sum_congr rfl fun r hr => by rw [hswap r hr,sum_filter]
      _ = ∑ s ∈ O, ∑ r ∈ H, if s < r then F r s else 0 := sum_comm
      _ = _ := by simp_rw [sum_filter]
  have hsum (s : ℕ) (hs : s ∈ O) :
      (∑ r ∈ H.filter (s < ·), F r s) =
        (⟪G s,h t⟫_ℝ/d - ∑ r ∈ Q.prev s true, Q.coeff h t r * ⟪u r,G s⟫_ℝ) • u s -
        ((∑ r ∈ (Q.prev t false).filter (s < ·), Q.coeff h t r * ⟪u s,G r⟫_ℝ) +
          Q.diag h t * ⟪u s,G t⟫_ℝ) • u s := by
    by_cases hu : u s = 0
    · simp [F,hu]
    have hdistrib :
        (∑ r ∈ H.filter (s < ·), F r s) =
          (∑ r ∈ H.filter (s < ·), a r * ⟪u r,G s⟫_ℝ) • u s -
          (∑ r ∈ H.filter (s < ·), a r * ⟪u s,G r⟫_ℝ) • u s := by
      simp only [sum_smul, ← sum_sub_distrib]
      refine sum_congr rfl fun r hr => ?_
      obtain ⟨hr',hsr⟩ := mem_filter.mp hr
      simp only [F,htrans s hs r hr',hUeq s hs r hr' hsr hu,mul_sub,sub_smul]
    have hpres : (∑ r ∈ Q.prev s true, a r * ⟪u r,G s⟫_ℝ) =
        ∑ r ∈ Q.prev s true, Q.coeff h t r * ⟪u r,G s⟫_ℝ := by
      refine sum_congr rfl fun r hr => ?_
      simp only [a,if_neg (((Q.mem_prev_reverse.mp hr).1.trans (Q.mem_prev_reverse.mp hs).1).ne)]
    have hfull : (∑ r ∈ H, a r * ⟪u r,G s⟫_ℝ) = ⟪G s,h t⟫_ℝ/d := by
      apply (eq_div_iff hd).2
      conv_rhs => rw [hexpand]
      simp_rw [inner_sum,real_inner_smul_right,real_inner_comm (G s),sum_mul]
      exact sum_congr rfl fun r _ => by ring
    have hfilter : (∑ r ∈ H.filter (s < ·), a r * ⟪u r,G s⟫_ℝ) =
         ⟪G s,h t⟫_ℝ/d - ∑ r ∈ Q.prev s true, Q.coeff h t r * ⟪u r,G s⟫_ℝ := by
      rw [← hpres, hsub s hs, ← hfull]
      have hsplit : (∑ r ∈ H.filter (s < ·), a r * ⟪u r,G s⟫_ℝ) +
          (∑ r ∈ H.filter (· < s), a r * ⟪u r,G s⟫_ℝ) = ∑ r ∈ H, a r * ⟪u r,G s⟫_ℝ := by
        simp only [sum_filter, ← sum_add_distrib]
        refine sum_congr rfl fun r hr => ?_
        have hne : r ≠ s := by
          intro he
          exact (hO s hs).2 (he ▸ (hkey r hr).2)
        rcases lt_or_gt_of_ne hne with hrs | hsr
        · simp [hrs, not_lt_of_gt hrs]
        · simp [hsr, not_lt_of_gt hsr]
      linarith only [hsplit]
    have hdiag : (∑ r ∈ H.filter (s < ·), a r * ⟪u s,G r⟫_ℝ) =
        (∑ r ∈ (Q.prev t false).filter (s < ·), Q.coeff h t r * ⟪u s,G r⟫_ℝ) +
          Q.diag h t * ⟪u s,G t⟫_ℝ := by
      unfold H
      rw [filter_insert,if_pos (Q.mem_prev_reverse.mp hs).1,sum_insert (fun ht => htS (mem_filter.mp ht).1),
        add_comm]
      simp only [a,if_pos rfl]
      congr 1
      refine sum_congr rfl fun r hr => ?_
      rw [if_neg (Q.mem_prev_same.mp (mem_filter.mp hr).1).1.ne]
    rw [hdistrib,hfilter,hdiag]
  unfold InverseEq
  change _ = _ + _ + _ - _
  calc
    _ = ∑ r ∈ H, a r • U r := hUv
    _ = (∑ r ∈ H, a r • G r) + ∑ r ∈ H, ∑ s ∈ Q.prev r true, F r s := by
      rw [← sum_add_distrib]
      exact sum_congr rfl fun r hr => hG r hr
    _ = _ := by
      rw [hcomm]
      rw [hmain]
      have hh := sum_congr rfl (fun s (hs : s ∈ O) => hsum s hs)
      rw [hh,sum_sub_distrib]
      abel

end TensorEngine.VardimReal.BetaStar.Queries
