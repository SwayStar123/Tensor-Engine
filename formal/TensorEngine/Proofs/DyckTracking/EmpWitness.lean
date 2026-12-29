/- A discarded copy is actually sampled. Its value enters a discontinuous
   test, and the stopped event is nonempty at arbitrarily large widths. -/
import TensorEngine.Proofs.DyckTracking.EmpTail
import TensorEngine.Proofs.DyckTracking.PathWitness

open MeasureTheory ProbabilityTheory Finset Real Matrix
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking.Empirical

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward GenX AllRoots PathJet

local notation "V" => repeatUsage
local notation "γ" => gaussianReal 0 1

variable {i : Region V 7 1}

private lemma nil_prev (n : PosProfile Bool) : prev V n 0 = ∅ :=
  eq_empty_of_forall_notMem fun _ hj => Nat.not_lt_zero _ (mem_keep_lt hj).1

private lemma nil_opp (n : PosProfile Bool) {k : ℕ} (hk : k < 2) : basisAt V n k = ∅ := by
  refine eq_empty_of_forall_notMem fun t ht => ?_
  have h := repeatUsage.mem_partners.mp (basis_subset ht)
  obtain ⟨hl, he⟩ := h
  interval_cases k
  · omega
  interval_cases t
  exact absurd he (by decide)

private lemma first_pivot (n : PosProfile Bool) : pivot V n 0 = 1 := by
  have he (u : Row 0) : resStar repeatUsage.skeleton.mat repeatUsage.skeleton.tr
      (moving V n).σ (frz V n) (lawAt V n 0) u = 1 := by
    rw [resStar_eq_sum subset_rfl, show repeatUsage.skeleton.keep (moving V n) 0 _ = ∅ from nil_prev n,
      insert_empty_eq, sum_singleton, show resVec V n 0 0 = 1 by simp [resVec], one_mul, inpAt_eq le_rfl]
    rfl
  change (∫ u, resStar repeatUsage.skeleton.mat repeatUsage.skeleton.tr
    (moving V n).σ (frz V n) (lawAt V n 0) u ^ 2 ∂lawAt V n 0) = 1
  have : IsProbabilityMeasure (lawAt V n 0) := by
    rw [lawAt_eq_limLaw, limLaw]
    infer_instance
  simp [he]

private lemma one_prev (n : PosProfile Bool) : prev V n 1 = {0} := by
  ext j
  rw [prev, mem_keep_iff_positive repeat_free.borel (repeat_free.growth n) (by decide : 1 < 7), mem_singleton]
  refine ⟨fun h => by omega, ?_⟩
  rintro rfl
  exact ⟨by decide, rfl, one_pos.trans_eq (first_pivot n).symm⟩

private lemma zeroGram {k : ℕ} (x : Sample V 7 1 k) : ip (inputCols x 0) (inputCols x 0) = 1 := by
  rw [inputCols_eq x (Nat.zero_le k), block_ip (x.i.val.property _) (le_outerWidth _ _)]
  exact (winAvg_congr _ (h := fun _ => 1) (fun _ _ => one_pow _)).trans
    (winAvg_const (x.i.val.property _) (le_outerWidth _ _) _)

private lemma zeroSigma (x : Sample V 7 1 0) : sigma x = 1 := by
  rw [sigma, gsNrm, gsRes_fresh _ _ (by intros; omega), zeroGram, sqrt_one]

private lemma second_center (x : Sample V 7 1 1) :
    sigma x = 0 ∧ center x = fun u => u 0 := by
  have hx : inputCols x 1 = inputCols x 0 := by
    rw [inputCols_eq x le_rfl, inputCols_eq x (Nat.zero_le 1)]
    rfl
  have hu : IsUnit (gramOn (inputCols x) {0}).det := by
    rw [det_unique]
    change IsUnit (ip (inputCols x 0) (inputCols x 0))
    rw [zeroGram]
    exact isUnit_one
  have hc : cReg (inputCols x) {0} 1 0 = 1 := by
    have he := sum_mul_solveMat hu (fun t => ip (inputCols x t) (inputCols x 1)) (mem_singleton_self _)
    change ∑ j ∈ ({0} : Finset ℕ), ip (inputCols x 0) (inputCols x j) * cReg (inputCols x) {0} 1 j =
      ip (inputCols x 0) (inputCols x 1) at he
    rwa [sum_singleton, hx, zeroGram, one_mul] at he
  constructor
  · apply sq_eq_zero_iff.mp
    have he := gsNrm_sq_eq_qF (cls repeatUsage.skeleton.mat repeatUsage.skeleton.tr) (inputCols x)
      (k := 1) (SX := {0}) (fun j hj => by obtain rfl := mem_singleton.mp hj; exact ⟨by decide, rfl⟩)
      (fun j hj _ => by
        obtain rfl : j = 0 := by omega
        exact ⟨fun _ => 1, by simp⟩) hu
    change sigma x ^ 2 = _ at he
    rw [he, qF]
    change ip (inputCols x 1) (inputCols x 1) -
      ∑ j ∈ range 1, cReg (inputCols x) {0} 1 j * ip (inputCols x j) (inputCols x 1) = 0
    rw [sum_range_one, hc, hx, one_mul, sub_self]
  · funext u
    rw [center, one_prev, nil_opp _ (by decide : 1 < 2), sum_empty, add_zero, sum_singleton, hc, one_mul]
    rfl

end TensorEngine.DyckTracking.Empirical
