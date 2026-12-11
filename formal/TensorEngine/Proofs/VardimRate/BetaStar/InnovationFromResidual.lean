-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.InnovationInputs
import TensorEngine.Proofs.VardimRate.BetaStar.ObservedAction

open Finset
open scoped Matrix InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Queries

variable {M I : Type} [DecidableEq M] [Fintype I] [DecidableEq I] (Q : Queries M)

/-- The two relative orientation classes are exactly the two absolute history filters. -/
theorem prev_eq_orientedHistory (t : ℕ) (b : Bool) :
    Q.prev t b = Q.orientedHistory (Q.key t) (if b then !(Q.tr t) else Q.tr t) t := by
  cases b
  · ext s
    rw [Q.mem_prev_same]
    simp only [Bool.false_eq_true,if_false,orientedHistory,mem_filter,mem_range]
  · ext s
    rw [Q.mem_prev_reverse]
    simp only [if_true,orientedHistory,mem_filter,mem_range]
    cases ht : Q.tr t <;> cases hs : Q.tr s <;> simp [ht,hs]

/-- Matrix multiplication implements composition of the Euclidean matrix actions. -/
theorem mv_comp (A B : Matrix I I ℝ) (v : Vec I) : mv (A*B) v = mv A (mv B v) := by
  unfold mv
  rw [WithLp.ofLp_toLp,Matrix.mulVec_mulVec]

theorem mv_complement (A : Matrix I I ℝ) (v : Vec I) : mv (1-A) v = v-mv A v := by
  apply WithLp.ofLp_injective 2
  simp only [mv,WithLp.ofLp_toLp,Matrix.sub_mulVec,Matrix.one_mulVec,WithLp.ofLp_sub]

/-- The current direction is fixed by the complement of the earlier same-orientation projection. -/
theorem unit_mem_complement (h : ℕ → Vec I) (t : ℕ) :
    mv (1-Q.orientedProjector h (Q.key t) (Q.tr t) t) (Q.unit h t) = Q.unit h t := by
  have hSame : Q.prev t false = Q.orientedHistory (Q.key t) (Q.tr t) t := by
    simpa only [Bool.false_eq_true,if_false] using Q.prev_eq_orientedHistory t false
  rw [mv_complement,Q.orientedProjector_mulVec,← hSame]
  have hz : project (Q.prev t false) (Q.unit h) (Q.unit h t) = 0 := by
    exact sum_eq_zero fun s hs => by rw [Q.unit_inner_zero h t s hs,zero_smul]
  rw [hz,sub_zero]

/-- Remove the observed matrix part before reading the current innovation. -/
theorem innovation_residual_eq (A : M → Matrix I I ℝ) (h ξ : ℕ → Vec I) (t : ℕ) :
    Q.innovation A h ξ t = if Q.unit h t = 0 then ξ t else
      Real.sqrt (Q.width (Q.key t)) •
        mv (Q.orient (fun m => Q.residual h t m (A m)) t) (Q.unit h t) +
          project (Q.prev t true) (Q.unit h) (ξ t) := by
  let m := Q.key t
  let d := Real.sqrt (Q.width m)
  let U := Q.orientedProjector h m false t
  let V := Q.orientedProjector h m true t
  let pre := Q.orientedProjector h m (Q.tr t) t
  let opp := Q.orientedProjector h m (!(Q.tr t)) t
  have hh : mv (Q.orient (fun m => Q.residual h t m (A m)) t) (Q.unit h t) =
      mv (1-opp) (mv (Q.orient A t) (Q.unit h t)) := by
    have hres : Q.residual h t m (A m) = (1-V)*A m*(1-U) := rfl
    have hor : Q.orient (fun m => Q.residual h t m (A m)) t =
        (1-opp)*Q.orient A t*(1-pre) := by
      have hU := ((Q.orientedProjector_spec h m false t).1)
      have hV := ((Q.orientedProjector_spec h m true t).1)
      cases ht : Q.tr t
      · simp only [orient,ht,if_false,Bool.false_eq_true,Bool.not_false,pre,opp,m,hres,U,V]
      · simp only [orient,ht,if_true,Bool.not_true,pre,opp,m,hres,Matrix.transpose_mul,
          Matrix.transpose_sub,Matrix.transpose_one,hU,hV,Matrix.mul_assoc,U,V]
    rw [hor,mv_comp,mv_comp,Q.unit_mem_complement]
  unfold innovation
  split
  · rfl
  · have hOpp : Q.prev t true = Q.orientedHistory m (!(Q.tr t)) t := by
      simpa only [if_true,m] using Q.prev_eq_orientedHistory t true
    rw [hh,mv_complement,Q.orientedProjector_mulVec,← hOpp]
    simp only [if_true,smul_sub]
    have hc (v : Vec I) : project (Q.prev t true) (Q.unit h) (d • v) =
        d • project (Q.prev t true) (Q.unit h) v := by
      unfold project
      simp only [real_inner_smul_right,smul_sum,smul_smul]
    rw [hc]

/-- The residual depends only on earlier input vectors. -/
theorem residual_congr_inputs (h h' : ℕ → Vec I) (t : ℕ) (m : M) (A : Matrix I I ℝ)
    (he : ∀ j < t, h j = h' j) :
    Q.residual h t m A = Q.residual h' t m A := by
  unfold residual
  dsimp only
  have H (S : Finset ℕ) (hS : ∀ j ∈ S, j < t) :
      (∑ j ∈ S, Matrix.of (fun i l => (Q.unit h j).ofLp i*(Q.unit h j).ofLp l)) =
        ∑ j ∈ S, Matrix.of (fun i l => (Q.unit h' j).ofLp i*(Q.unit h' j).ofLp l) := by
    refine sum_congr rfl fun j hj => ?_
    rw [Q.unit_congr h h' (fun r hr => he r (hr.trans_lt (hS j hj)))]
  rw [H _ (fun j hj => mem_range.mp (mem_filter.mp hj).1),
    H _ (fun j hj => mem_range.mp (mem_filter.mp hj).1)]

end TensorEngine.VardimReal.BetaStar.Queries
