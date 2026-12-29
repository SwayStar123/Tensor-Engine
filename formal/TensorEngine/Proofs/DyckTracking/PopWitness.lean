/- A threshold reads a discarded copy. The actual retained coefficient is
   strictly positive although its own tree set contributes nothing. -/
import TensorEngine.Proofs.DyckTracking.PopRegion
import TensorEngine.Proofs.DyckTracking.PathWitness

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix

noncomputable section

namespace TensorEngine.DyckTracking.AllRoots

open BorelFeedback (Row)
open BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward PathJet

local notation "V" => repeatUsage

private lemma first_partners : repeatUsage.partners 1 = ∅ := by
  refine eq_empty_of_forall_notMem fun t ht => ?_
  have h := (repeatUsage.mem_partners.mp ht).1
  interval_cases t
  exact absurd (repeatUsage.mem_partners.mp ht).2 (by decide)

private lemma next_partners : repeatUsage.partners 2 = {0, 1} := by
  ext j
  rw [repeatUsage.mem_partners]
  by_cases hj : j < 2
  · unfold Usage.Opp
    interval_cases j <;> decide
  · simp [Usage.Opp, hj, show j ≠ 0 by omega, show j ≠ 1 by omega]

private lemma no_tree (n : PosProfile Bool) : repeatUsage.refocusSum n 2 0 = 0 := by
  rw [Usage.refocusSum, ← refocusing_path_sum V (repeatUsage.mem_partners.mp (by simp [next_partners])) n,
    show repeatUsage.reads 2 = {1} from rfl, sum_singleton, repeatUsage.pathWeight_rec, first_partners]
  simp

private lemma first_inputs (n : PosProfile Bool) (x : Row 7) :
    xAt V n 7 0 x = 1 ∧ xAt V n 7 1 x = 1 := by
  change inpAt V n 7 0 _ = 1 ∧ inpAt V n 7 1 _ = 1
  rw [inpAt_eq (by decide : 0 ≤ 7), inpAt_eq (by decide : 1 ≤ 7)]
  exact ⟨rfl, rfl⟩

private lemma cross_pos (n : PosProfile Bool) :
    0 < ∫ ξ, hatAt V n 7 1 ξ * xAt V n 7 2 ξ ∂stdPi 7 := by
  let H := hatAt V n 7 1
  have hh : Continuous H := continuous_finsetSum _ fun i _ => continuous_const.mul (continuous_apply i)
  have hi : Integrable H (stdPi 7) := integrable_finsetSum _ fun i _ =>
    ((memLp_coord i).integrable one_le_two).const_mul _
  have hx : ∀ᵐ ξ ∂stdPi 7, H ξ * xAt V n 7 2 ξ = max (H ξ) 0 := by
    have hn : Normal V n 7 1 0 := fun t ht => by simp [first_partners] at ht
    filter_upwards [hn.row_ae repeat_free (by decide)] with ξ hξ
    simp only [first_partners, sum_empty, add_zero] at hξ
    change H ξ * inpAt V n 7 2 (rowAt V n 7 ξ) = _
    rw [inpAt_eq (by decide : 2 ≤ 7)]
    change H ξ * (if 0 < rowAt V n 7 ξ ⟨1, by decide⟩ then 1 else 0) = max (H ξ) 0
    rw [hξ]
    by_cases h : 0 < H ξ
    · exact (congrArg (H ξ * ·) (ite_eq_left h)).trans ((mul_one _).trans (max_eq_left h.le).symm)
    · exact (congrArg (H ξ * ·) (ite_eq_right h)).trans ((mul_zero _).trans (max_eq_right (not_lt.mp h)).symm)
  rw [integral_congr_ae hx]
  have hv : H (hatMat V n 7 1) = 1 := by
    change (hatMat V n 7 * (hatMat V n 7)ᵀ) 1 1 = 1
    rw [hatCov_eq repeat_free le_rfl rfl]
    change (∫ x, xAt V n 7 1 x * xAt V n 7 1 x ∂stdPi 7) = _
    simp [fun x => (first_inputs n x).2]
  have := Programs.isOpenPosMeasure_stdPi 7
  have hs : IsOpen {x | 0 < H x} := isOpen_lt continuous_const hh
  refine (integral_pos_iff_support_of_nonneg (fun _ => le_max_right _ _) (hi.sup (integrable_const 0))).mpr ?_
  refine (hs.measure_pos (stdPi 7) ⟨_, one_pos.trans_eq hv.symm⟩).trans_le
    (measure_mono ?_)
  exact fun x hx => (lt_max_of_lt_left (show 0 < H x from hx)).ne'

lemma repeat_link (n : PosProfile Bool) (hn : Normal V n 7 2 (retainedLink V n 7 2)) :
    0 < retainedLink V n 7 2 0 := by
  have hz : retainedLink V n 7 2 1 = 0 := by
    apply solveMat_of_not_mem
    rw [basisAt, mem_keep_iff_positive repeat_free.borel (repeat_free.growth n) (by decide : 2 < 7)]
    exact fun h => h.2.2.ne' (repeat_zero n)
  have he := hn 1 (by simp [next_partners])
  rw [next_partners, sum_pair (by decide : (0:ℕ) ≠ 1), hz, zero_mul, add_zero] at he
  simp only [fun x => (first_inputs n x).1, fun x => (first_inputs n x).2, integral_const,
    probReal_univ, one_smul, mul_one] at he
  rw [he]
  exact mul_pos (repeatUsage.edgeRatio_pos _ _) (cross_pos n)

/-- At every positive profile the discarded read produces a nonzero retained
coefficient. The contribution at that retained root alone is zero. -/
theorem borel_witness : FreeReusable V 7 ∧ ¬ Continuous (gate₀ V 2) ∧ repeatUsage.reads 2 = {1} ∧
    (∀ w : ℕ, (⟨fun _ => w + 1, fun _ => Nat.succ_pos w⟩ : PosProfile Bool) ∈ DyckRegion V 7 1) ∧
    ∀ n : PosProfile Bool, pivot V n 1 = 0 ∧ repeatUsage.refocusSum n 2 0 = 0 ∧
      0 < retainedLink V n 7 2 0 := by
  refine ⟨repeat_free, repeat_discontinuous, rfl, fun w =>
    const_mem_dyckRegion V le_rfl (w + 1) (Nat.succ_pos w), fun n => ?_⟩
  have hn : n ∈ DyckRegion V 7 (refocusMass V 7 n : ℝ) := by
    intro k hk t T
    exact WithTop.coe_le_coe.mpr ((single_le_sum (f := fun S : Refocusing V k t => S.monomial V n)
      (fun S _ => (S.monomial_pos V n).le) (mem_univ T)).trans (refocusSum_le_mass hk T.root.1))
  obtain ⟨_, _, hb⟩ := reuse_borel_region repeat_free (refocusMass V 7 n)
  exact ⟨repeat_zero n, no_tree n, repeat_link n (hb n hn 2 (by decide)).1⟩

end TensorEngine.DyckTracking.AllRoots
