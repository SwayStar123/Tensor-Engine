-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Empirical
import TensorEngine.Proofs.VardimRate.BetaStar.InnovationSupport
import TensorEngine.Proofs.VardimRate.BetaStar.QueryGram

open Finset
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- Same-block membership in the symbolic and executed index spaces agrees. -/
theorem same_iff_prev (n : C → ℕ) (t r : Fin P.T) :
    r ∈ P.same t ↔ r.val ∈ (P.queries n).prev t false := by
  constructor
  · intro hr
    obtain ⟨_,hlt,hm,ht⟩ := Finset.mem_filter.mp hr
    exact (P.queries n).mem_prev_same.mpr ⟨hlt,hm.symm,ht.symm⟩
  · intro hr
    obtain ⟨hlt,hm,ht⟩ := (P.queries n).mem_prev_same.mp hr
    exact Finset.mem_filter.mpr ⟨mem_univ _,hlt,hm.symm,ht.symm⟩

theorem inputClass_same {r t : Fin P.T} (hr : r ∈ insert t (P.same t)) :
    P.spec.inputClass r = P.spec.inputClass t := by
  rcases mem_insert.mp hr with rfl | hr
  · rfl
  · obtain ⟨_,hm,ht⟩ := (mem_filter.mp hr).2
    simp only [Spec.inputClass,← hm,← ht]

theorem reverse_classes {t r : Fin P.T} (hr : r ∈ P.opposite t) :
    P.spec.inputClass r = P.spec.outputClass t ∧ P.spec.outputClass r = P.spec.inputClass t := by
  obtain ⟨_,hm,ht⟩ := (mem_filter.mp hr).2
  unfold Spec.inputClass Spec.outputClass
  rw [hm]
  cases h₁ : P.spec.tr r <;> cases h₂ : P.spec.tr t <;> simp_all

/-- Both presentations of the earlier transpose query set have the same indices. -/
theorem opposite_iff_prev (n : C → ℕ) (t r : Fin P.T) :
    r ∈ P.opposite t ↔ r.val ∈ (P.queries n).prev t true := by
  constructor
  · intro hr
    exact (P.queries n).mem_prev_reverse.mpr (Finset.mem_filter.mp hr).2
  · intro hr
    exact Finset.mem_filter.mpr ⟨mem_univ _,(P.queries n).mem_prev_reverse.mp hr⟩

theorem previous_set_map (n : C → ℕ) (t : Fin P.T) (b : Bool) :
    (if b then P.opposite t else P.same t).map Fin.valEmbedding = (P.queries n).prev t b := by
  classical
  have hmem (j : Fin P.T) :
      j ∈ (if b then P.opposite t else P.same t) ↔ j.val ∈ (P.queries n).prev t b := by
    cases b
    · exact P.same_iff_prev n t j
    · exact P.opposite_iff_prev n t j
  ext s
  constructor
  · intro hs
    obtain ⟨j,hj,rfl⟩ := mem_map.mp hs
    exact (hmem j).mp hj
  · intro hs
    have hst := (mem_range.mp (mem_filter.mp hs).1).trans t.isLt
    exact mem_map.mpr ⟨⟨s,hst⟩,(hmem ⟨s,hst⟩).mpr hs,rfl⟩

theorem query_entry_eq (n : C → ℕ) (x : P.Sample n) (θ : P.Params) (r s : Fin P.T)
    (h : θ.a r s = if r=s then (P.queries n).diag (P.inputs n x.1) r
      else if s ∈ P.same r then (P.queries n).coeff (P.inputs n x.1) r s else 0) :
    (if s ≤ r then θ.a r s else 0) = (P.queries n).entry (P.inputs n x.1) r s := by
  unfold Queries.entry
  by_cases hsr : s ≤ r
  · simp only [if_pos hsr,h,Fin.val_inj,← P.same_iff_prev n]
  · have hlt : r.val < s.val := lt_of_not_ge hsr
    have hno : s.val ∉ (P.queries n).prev r false := fun h => hlt.not_gt ((P.queries n).mem_prev_same.mp h).1
    simp only [if_neg hsr,if_neg hlt.ne,if_neg hno]

/-- An embedding commutes with the algebra of class rows. -/
def embedLinear (n : C → ℕ) (c : C) : (Fin (n c) → ℝ) →ₗ[ℝ] Vec (Coord n) where
  toFun := embed n c
  map_add' := by
    intro a b
    apply WithLp.ofLp_injective 2
    funext i
    by_cases h : i.1 = c <;> simp [embed,h,WithLp.ofLp_add,Pi.add_apply]
  map_smul' := by
    intro a b
    apply WithLp.ofLp_injective 2
    funext i
    by_cases h : i.1 = c <;> simp [embed,h,WithLp.ofLp_smul,Pi.smul_apply]

theorem innovation_as_class (n : C → ℕ) (x : P.Sample n) (r : Fin P.T) (c : C)
    (hr : P.spec.outputClass r = c) :
    embed n c (fun i => P.gaussianRow n x c i r) = P.G n x r := by
  apply WithLp.ofLp_injective 2
  funext i
  rcases i with ⟨d,j⟩
  by_cases h : d = c
  · subst d
    simp [embed,gaussianRow]
  · rw [P.innovation_supported n x r ⟨d,j⟩ (by simpa only [hr] using h)]
    simp [embed,h]

/-- Pairwise empirical Gram error follows from the two normalized input errors. -/
theorem inner_transfer {I : Type} [Fintype I]
    (x y a b : Vec I) (δ L n : ℝ) (hn : 0 < n) (hδ : 0 ≤ δ)
    (hx : ‖x-a‖/Real.sqrt n ≤ δ) (hy : ‖y-b‖/Real.sqrt n ≤ δ)
    (ha : ‖a‖/Real.sqrt n ≤ L) (hb : ‖b‖/Real.sqrt n ≤ L) :
    |⟪x,y⟫_ℝ/n-⟪a,b⟫_ℝ/n| ≤ δ*(2*L+δ) := by
  let d := Real.sqrt n
  have hd : 0 < d := Real.sqrt_pos.2 hn
  have hs : d^2 = n := Real.sq_sqrt hn.le
  have hyy : ‖y‖/d ≤ L+δ := by
    have hh : ‖y‖ ≤ ‖b‖+‖y-b‖ := by
      have heq : (y-b)+b=y := sub_add_cancel _ _
      have hh := norm_add_le (y-b) b
      rw [heq] at hh
      exact hh.trans_eq (add_comm _ _)
    exact (div_le_div_of_nonneg_right hh hd.le).trans (by rw [add_div]; exact add_le_add hb hy)
  have herr : ⟪x,y⟫_ℝ-⟪a,b⟫_ℝ = ⟪x-a,y⟫_ℝ + ⟪a,y-b⟫_ℝ := by
    rw [inner_sub_left,inner_sub_right]
    ring
  have hL : 0 ≤ L := (div_nonneg (norm_nonneg _) hd.le).trans ha
  rw [← sub_div,herr,abs_div,abs_of_pos hn]
  calc
    _ ≤ (|⟪x-a,y⟫_ℝ| +|⟪a,y-b⟫_ℝ|)/n :=
      div_le_div_of_nonneg_right (abs_add_le _ _) hn.le
    _ ≤ (‖x-a‖*‖y‖+‖a‖*‖y-b‖)/n :=
      div_le_div_of_nonneg_right (add_le_add (abs_real_inner_le_norm _ _) (abs_real_inner_le_norm _ _)) hn.le
    _ = (‖x-a‖/d)*(‖y‖/d)+(‖a‖/d)*(‖y-b‖/d) := by
      rw [add_div,← hs,pow_two,div_mul_div_comm,div_mul_div_comm]
    _ ≤ δ*(L+δ)+L*δ :=
      add_le_add (mul_le_mul hx hyy (by positivity) hδ) (mul_le_mul ha hy (by positivity) hL)
    _ = _ := by ring

end TensorEngine.VardimReal.BetaStar.Program
