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

private lemma no_projection {k : ℕ} (x : Sample V 7 1 k) (hk : k < 2) : restrictP x = 0 := by
  ext i j
  unfold restrictP padded
  rw [nil_opp _ hk]
  simp [projU, Matrix.mul_apply]

private lemma empty_gram {k : ℕ} (x : Sample V 7 1 k) :
    IsUnit (gramOn (inputCols x) ∅).det := by
  rw [Matrix.det_isEmpty]
  exact isUnit_one

private lemma first_basis (x : Sample V 7 1 0) : Basis x := by
  refine ⟨by intros; omega, by intros; omega, ?_, ?_⟩
  · rw [nil_prev]
    exact empty_gram x
  · rw [nil_opp _ (by decide : 0 < 2)]
    exact empty_gram x

private lemma next_basis (x : Sample V 7 1 1) : Basis x := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro j hj _
    have he : j = 0 := by omega
    subst j
    rw [one_prev]
    exact ⟨fun _ => 1, by simp⟩
  · intro j hj he
    have e : j = 0 := by omega
    subst j
    exact absurd he (by decide)
  · rw [one_prev, det_unique]
    change IsUnit (ip (inputCols x 0) (inputCols x 0))
    rw [zeroGram]
    exact isUnit_one
  · rw [nil_opp _ (by decide : 1 < 2)]
    exact empty_gram x

private lemma first_center (x : Sample V 7 1 0) (u : Row 0) : center x u = 0 := by
  rw [center, nil_prev, nil_opp _ (by decide : 0 < 2), sum_empty, sum_empty, add_zero]

private lemma first_row (x : Sample V 7 1 1) (j : Fin (width x.i true)) :
    rows x (Fin.castLE (le_outerWidth _ true) j) 0 =
      x.e (Fin.castLE (le_outerWidth _ true) j) 0 := by
  have he := (first_basis x.prev).active (lastCol x.e) j
  dsimp only at he
  have hi : rows (push x.prev (lastCol x.e)) (Fin.castLE (le_outerWidth x.i.val.val true) j) =
      rows x (Fin.castLE (le_outerWidth _ true) j) :=
    congrArg (fun E => repeatUsage.skeleton.resampled .input x.i.val E (Fin.castLE (le_outerWidth _ true) j))
      (funext fun t => Fin.snoc_init_self (α := fun _ => ℝ) (x.e t))
  erw [hi, first_center, zeroSigma, no_projection _ (by decide : 0 < 2), sub_zero, one_mulVec,
    one_mul, zero_add (M := ℝ)] at he
  exact congrFun he 0

private lemma next_row (x : Sample V 7 1 2) (j : Fin (width x.i true)) :
    rows x (Fin.castLE (le_outerWidth _ true) j) 1 =
      x.e (Fin.castLE (le_outerWidth _ true) j) 0 := by
  have he := (next_basis x.prev).active (lastCol x.e) j
  dsimp only at he
  have hi : rows (push x.prev (lastCol x.e)) (Fin.castLE (le_outerWidth x.i.val.val true) j) =
      rows x (Fin.castLE (le_outerWidth _ true) j) :=
    congrArg (fun E => repeatUsage.skeleton.resampled .input x.i.val E (Fin.castLE (le_outerWidth _ true) j))
      (funext fun t => Fin.snoc_init_self (α := fun _ => ℝ) (x.e t))
  erw [hi, (second_center _).1, (second_center _).2, zero_mul, add_zero] at he
  exact (congrFun he 1).trans (first_row x.prev j)

lemma repeat_checks (x : Sample V 7 1 2) (r : ℕ) (hx : ∀ j, |x.e j 0| ≤ 1) :
    Checks r 1 1 (3^r) x := by
  let y := x.prev
  let z := y.prev
  have h0 := first_basis z
  have h1 := next_basis y
  refine ⟨⟨trivial, h0.same_det, h0.opp_det, fun _ => ?_, ?_, ?_⟩,
    h1.same_det, h1.opp_det, fun h => absurd (repeat_zero _) h, ?_, ?_⟩
  · refine ⟨by simp [zeroSigma], fun j => ?_, fun j => ?_⟩
    · simp [sameCoeff, cReg, nil_prev, solveOn, solveMat]
    · simp [crossCoeff, dReg, nil_opp _ (by decide : 0 < 2), solveOn, solveMat]
  · intro j
    rw [no_projection _ (by decide : 0 < 2), Matrix.zero_apply]
    positivity
  · refine (sum_le_sum (g := fun _ => (3:ℝ)^r) fun j _ => ?_).trans_eq (by simp)
    rw [sizeAt, first_center, zeroSigma, Subsingleton.elim (focus z j) 0, norm_zero]
    gcongr
    norm_num
  · intro j
    rw [no_projection _ (by decide : 1 < 2), Matrix.zero_apply]
    positivity
  · refine (sum_le_sum (g := fun _ => (3:ℝ)^r) fun j _ => ?_).trans_eq (by simp)
    have hnorm : ‖focus y j‖ ≤ 1 := by
      refine (norm_window_mask_le _ _).trans ((pi_norm_le_iff_of_nonneg zero_le_one).mpr fun t => ?_)
      have ht : t = 0 := Subsingleton.elim _ _
      erw [ht, first_row y j]
      exact hx _
    have hcoord : |focus y j 0| ≤ 1 := (norm_le_pi_norm _ _).trans hnorm
    rw [sizeAt, (second_center _).1, (second_center _).2, abs_zero]
    refine pow_le_pow_left₀ (by positivity) ?_ _
    linarith

end TensorEngine.DyckTracking.Empirical
