/- A discarded copy is actually sampled. Its value enters a discontinuous
   test, and the stopped event is nonempty at arbitrarily large widths. -/
import TensorEngine.Proofs.DyckTracking.EmpTail
import TensorEngine.Proofs.DyckTracking.PopWitness
import TensorEngine.Proofs.DyckTracking.RelativeRegion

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
  rw [sigma, gsNrm, gsRes_fresh _ _ (fun j hj => absurd hj (Nat.not_lt_zero _)), zeroGram, sqrt_one]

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
      (k := 1) (SX := {0}) (fun j hj => by
        obtain rfl := mem_singleton.mp hj
        exact ⟨by decide, rfl⟩)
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
  refine ⟨fun j hj => absurd hj (Nat.not_lt_zero _), fun j hj => absurd hj (Nat.not_lt_zero _), ?_, ?_⟩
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

private lemma restore_row {k : ℕ} (x : Sample V 7 1 (k+1)) (j : Fin (Width x.i.val)) :
    rows (push x.prev (lastCol x.e)) j = rows x j :=
  congrArg (fun E => repeatUsage.skeleton.resampled .input x.i.val E j)
    (eq_of_heq (Sample.mk.inj (push_prev x)).2)

private lemma first_row (x : Sample V 7 1 1) (j : Fin (width x.i true)) :
    rows x (Fin.castLE (le_outerWidth _ true) j) 0 =
      x.e (Fin.castLE (le_outerWidth _ true) j) 0 := by
  have he := (first_basis x.prev).active (lastCol x.e) j
  dsimp only at he
  erw [restore_row x, first_center, zeroSigma, no_projection _ (by decide : 0 < 2), sub_zero, one_mulVec,
    one_mul, zero_add (M := ℝ)] at he
  exact congrFun he 0

lemma next_row (x : Sample V 7 1 2) (j : Fin (width x.i true)) :
    rows x (Fin.castLE (le_outerWidth _ true) j) 1 =
      x.e (Fin.castLE (le_outerWidth _ true) j) 0 := by
  have he := (next_basis x.prev).active (lastCol x.e) j
  dsimp only at he
  erw [restore_row x, (second_center _).1, (second_center _).2, zero_mul, add_zero] at he
  exact (congrFun he 1).trans (first_row x.prev j)

/-- The first diagnostic has size 2. At the second step the only random
input to the diagnostic is the first column of standard normals. -/
lemma checks_of_moment (x : Sample V 7 1 2) (r : ℕ) {H : ℝ} (hH : 2^r ≤ H)
    (hm : ∑ j : Fin (width x.i true), (1 + 2 * |x.e (Fin.castLE (le_outerWidth _ true) j) 0|)^r ≤
      width x.i true * H) :
    Checks r 1 1 H x := by
  have hn : 0 ≤ H := le_trans (by positivity) hH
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
  · refine (sum_le_sum (g := fun _ => H) fun j _ => ?_).trans_eq (by simp)
    rw [sizeAt, first_center, zeroSigma, Subsingleton.elim (focus z j) 0, norm_zero]
    norm_num
    exact hH
  · intro j
    rw [no_projection _ (by decide : 1 < 2), Matrix.zero_apply]
    positivity
  · refine le_trans (sum_le_sum fun j _ => ?_) hm
    let a := x.e (Fin.castLE (le_outerWidth _ true) j) 0
    have hnorm : ‖focus y j‖ ≤ |a| := by
      refine (norm_window_mask_le _ _).trans ((pi_norm_le_iff_of_nonneg (abs_nonneg _)).mpr fun t => ?_)
      have ht : t = 0 := Subsingleton.elim _ _
      erw [ht, first_row y j]
      exact le_rfl
    have hcoord : |focus y j 0| ≤ |a| := (norm_le_pi_norm _ _).trans hnorm
    rw [sizeAt, (second_center _).1, (second_center _).2, abs_zero]
    refine pow_le_pow_left₀ (by positivity) ?_ _
    change 1 + ‖focus y j‖ + |focus y j 0| + 0 ≤ 1 + 2 * |a|
    linarith

lemma repeat_checks (x : Sample V 7 1 2) (r : ℕ) (hx : ∀ j, |x.e j 0| ≤ 1) :
    Checks r 1 1 (3^r) x := by
  refine checks_of_moment x r (pow_le_pow_left₀ (by norm_num) (by norm_num) r) ?_
  refine (sum_le_sum (g := fun _ => (3:ℝ)^r) fun j _ => ?_).trans_eq (by simp)
  exact pow_le_pow_left₀ (by positivity) (by linarith [hx (Fin.castLE (le_outerWidth _ true) j)]) _

def threshold (u : Row 2) : ℝ := if 0 < u 1 then 1 else 0

lemma threshold_test : Measurable threshold ∧ PolyBounded threshold ∧ Reads V true threshold ∧
    ¬ Continuous threshold := by
  refine ⟨Measurable.ite (measurableSet_lt measurable_const (measurable_pi_apply _))
    measurable_const measurable_const, ⟨1, 0, fun u => ?_⟩, fun u v h => ?_, repeat_discontinuous⟩
  · unfold threshold
    split <;> simp
  · unfold threshold
    rw [h 1 rfl]

lemma frozen_eq (x : Sample V 7 1 2) :
    frozen x threshold = ∫ y : ℝ, (if 0 < y then (1:ℝ) else 0) ∂γ := by
  rw [frozen, frozen, frozen]
  unfold kernel
  simp only [first_center, zeroSigma, (second_center x.prev).1, (second_center x.prev).2,
    zero_mul, add_zero, one_mul, zero_add, integral_const, probReal_univ, one_smul]
  rfl

private lemma frozen_pos (x : Sample V 7 1 2) : 0 < frozen x threshold := by
  rw [frozen_eq]
  have hi : Integrable (fun y : ℝ => if 0 < y then (1:ℝ) else 0) γ :=
    (integrable_const 1).indicator (measurableSet_Ioi (a := 0))
  have hg : (γ).IsOpenPosMeasure :=
    ⟨fun S ho hn hz => ho.measure_ne_zero volume hn (gaussianReal_absolutelyContinuous' 0 one_ne_zero hz)⟩
  refine (integral_pos_iff_support_of_nonneg (fun _ => by split <;> simp) hi).mpr ?_
  simpa [Function.support] using! isOpen_Ioi.measure_pos γ (show (Set.Ioi (0:ℝ)).Nonempty from Set.nonempty_Ioi)

/-- The nonzero fluctuation event intersects the checked region in positive
measure for every width and every moment order. -/
theorem frozen_witness (i : Region V 7 1) (r : ℕ) :
    0 < seedLaw i 2 {e | let x : Sample V 7 1 2 := ⟨i,e⟩
      Checks r 1 1 (3^r) x ∧ emp x true threshold = 0 ∧ 0 < frozen x threshold} := by
  let S := {e : StageSeed i 2 | ∀ j, e j 0 ∈ Set.Ioo (-1:ℝ) 0}
  have ho : IsOpen S := by
    unfold S
    rw [Set.ofPred_forall]
    exact isOpen_iInter_of_finite fun j => isOpen_Ioo.preimage (by fun_prop)
  have hn : S.Nonempty := ⟨fun _ _ => -1/2, fun _ => by norm_num⟩
  have hpi : (stdPi 2).IsOpenPosMeasure := Programs.isOpenPosMeasure_stdPi 2
  have hseed : (seedLaw i 2).IsOpenPosMeasure := by
    change (Measure.pi (fun _ : Fin (Width i.val) => stdPi 2)).IsOpenPosMeasure
    exact Measure.pi.isOpenPosMeasure _
  refine (ho.measure_pos (seedLaw i 2) hn).trans_le (measure_mono ?_)
  intro e he
  let x : Sample V 7 1 2 := ⟨i,e⟩
  refine ⟨repeat_checks x r (fun j => abs_le.mpr ⟨(he j).1.le, (he j).2.le.trans zero_le_one⟩), ?_, frozen_pos x⟩
  change emp x true threshold = 0
  rw [emp, winAvg_eq (le_outerWidth _ _)]
  refine Eq.trans (congrArg (_ * ·) (sum_eq_zero fun j _ => ?_)) (mul_zero _)
  unfold threshold
  erw [next_row x j]
  exact ite_eq_right (not_lt.mpr (he _).2.le)

private def dilate (W : Row 2 ≃L[ℝ] Row 2) (c : ℝ) (hc : 0 < c) : Row 2 ≃L[ℝ] Row 2 where
  toFun x := c • W x
  invFun x := c⁻¹ • W.symm x
  left_inv x := by simp [inv_smul_smul₀ hc.ne']
  right_inv x := by simp [smul_inv_smul₀ hc.ne']
  map_add' x y := by simp [smul_add]
  map_smul' t x := by simp [smul_comm c t]
  continuous_toFun := by fun_prop
  continuous_invFun := by fun_prop

private lemma dilate_close (W : Row 2 ≃L[ℝ] Row 2) :
    ∃ c : ℝ, ∃ hc : 0 < c, 1 < c ∧
      ∀ v x, |covForm (dilate W c hc) v x - covForm W v x| ≤ 1 * ‖v‖ * ‖x‖ := by
  let L (j : Fin 2) := ∑ t, |W (Pi.single j 1) t|
  let A := ∑ j, L j * L j
  have ha : 0 ≤ A := sum_nonneg fun _ _ => mul_self_nonneg _
  have hb (v x) : |covForm W v x| ≤ A * ‖v‖ * ‖x‖ := by
    have ht (w : Row 2) (j) : |transposeAct W w j| ≤ L j * ‖w‖ := by
      rw [transposeAct, dotProduct_comm]
      exact CameronMartin.abs_dot_le le_rfl w
    unfold covForm dotProduct A
    rw [sum_mul, sum_mul]
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => ?_)
    rw [abs_mul]
    exact (mul_le_mul (ht v j) (ht x j) (abs_nonneg _) ((abs_nonneg _).trans (ht v j))).trans_eq (by ring)
  let c := √(1 + (1 + A)⁻¹)
  have hc : 0 < c := by
    unfold c
    positivity
  have he : c^2 = 1 + (1 + A)⁻¹ := sq_sqrt (by positivity)
  have he' : 1 < c := by nlinarith [inv_pos.mpr (show 0 < 1 + A by positivity)]
  refine ⟨c, hc, he', fun v x => ?_⟩
  have ht (w) : transposeAct (dilate W c hc) w = c • transposeAct W w := by
    ext j
    change w ⬝ᵥ (c • W (Pi.single j 1)) = c • (w ⬝ᵥ W (Pi.single j 1))
    rw [dotProduct_smul]
  have hcov : covForm (dilate W c hc) v x - covForm W v x = (1 + A)⁻¹ * covForm W v x := by
    unfold covForm
    rw [ht, ht, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, ← sq, he]
    ring
  rw [hcov, abs_mul, abs_of_pos (by positivity : 0 < (1+A)⁻¹)]
  refine (mul_le_mul_of_nonneg_left (hb v x) (by positivity)).trans ?_
  rw [← mul_assoc, ← mul_assoc]
  exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right
    ((inv_mul_le_iff₀ (by positivity)).mpr (by linarith)) (norm_nonneg _)) (norm_nonneg _)

private lemma one_envelope (W : Row 2 ≃L[ℝ] Row 2) :
    ∃ A : ℝ, Envelope (fun _ : Unit => W) A := by
  let a := W.toContinuousLinearMap
  let b := W.symm.toContinuousLinearMap
  let A := max (max ‖a‖ ‖b‖) (max (jac W) (jac W)⁻¹)
  have h1 : ‖a‖ ≤ A := (le_max_left _ _).trans (le_max_left _ _)
  have h2 : ‖b‖ ≤ A := (le_max_right _ _).trans (le_max_left _ _)
  have h3 : jac W ≤ A := (le_max_left _ _).trans (le_max_right _ _)
  have h4 : (jac W)⁻¹ ≤ A := (le_max_right _ _).trans (le_max_right _ _)
  exact ⟨A, (jac_pos _).trans_le h3, fun _ x => (a.le_opNorm x).trans
    (mul_le_mul_of_nonneg_right h1 (norm_nonneg _)), fun _ x => (b.le_opNorm x).trans
      (mul_le_mul_of_nonneg_right h2 (norm_nonneg _)), fun _ =>
        ⟨(inv_anti₀ (inv_pos.mpr (jac_pos _)) h4).trans_eq (inv_inv _), h3⟩⟩

private lemma no_pulls (a : Entries 2) (n : PosProfile Bool) (x : Row 2) :
    pulls V (AllRoots.project V n 2) a x = 0 := by
  ext j
  have he : repeatUsage.partners j = ∅ := by
    fin_cases j
    · exact eq_empty_of_forall_notMem fun _ ht => Nat.not_lt_zero _ (repeatUsage.mem_partners.mp ht).1
    · exact first_partners
  simp [pulls, induced, he]

private lemma dilation_predict (W : Row 2 ≃L[ℝ] Row 2) (c : ℝ) (hc : 0 < c)
    (a : Entries 2) (n : PosProfile Bool) (x : Row 2) :
    predicted V (AllRoots.project V n 2) (dilate W c hc) a x =
      predicted V (AllRoots.project V n 2) W a x := by
  simp only [predicted, forward, no_pulls, add_zero]
  rw [show dilate W c hc x = c • W x from rfl, map_smul]
  let u := AllRoots.project V n 2 (W x)
  change (if 0 < c * u 1 then (1:ℝ) else 0) = if 0 < u 1 then 1 else 0
  simp only [mul_pos_iff_of_pos_left hc]

/-- At the threshold on the discarded copy, a nonzero covariance change
produces a strictly negative score change in a supported direction. -/
theorem relative_witness (i : Region V 7 (1:ℝ)) :
    ∃ (A : ℝ) (_ : 0 < A) (t : Trial V 7 2 1 A (liftEquiv repeat_free (by decide)))
      (d : Row 2), t.i = i ∧ AllRoots.project V i.val 2 d = d ∧
        ∀ a : Entries 2, AllRoots.Fits V i.val a → t.gap a d < 0 := by
  let W := liftEquiv repeat_free (by decide : 2 ≤ 7) i.val
  obtain ⟨c, hc, hc1, hcov⟩ := dilate_close W
  obtain ⟨A, hA⟩ := one_envelope (dilate W c hc)
  let t : Trial V 7 2 1 A (liftEquiv repeat_free (by decide)) :=
    ⟨i, dilate W c hc, 0, 1, ⟨one_pos, le_rfl⟩, hA, hcov,
      ae_of_all _ (fun x => by rw [no_pulls, map_zero]), fun j r => by
        have h0 : entry (0 : Entries 2) j r = 0 := by simp [entry]
        rw [h0, abs_zero]
        exact mul_nonneg hA.pos.le (linkBudget_nn _ _ _ _)⟩
  let v : Row 2 := hatMat V i.val 2 1
  have hd : dummy V i.val 2 v = 0 := by
    ext j
    fin_cases j
    · simp [dummy, first_pivot]
    · have he : v 1 ^ 2 = pivot V i.val 1 :=
        cholAt_diag_sq repeat_free (by decide : 2 ≤ 7) (by decide : 1 < 2)
      have hv := sq_eq_zero_iff.mp (he.trans (repeat_zero _))
      simpa only [dummy, repeat_zero, ite_true, Pi.zero_apply] using! hv
  refine ⟨A, hA.pos, t, W v, rfl, ?_, fun a ha => ?_⟩
  · unfold W
    rw [project_lift, lift_apply, hd, add_zero]
  let μ := ∫ ξ, xAt V i.val 2 2 ξ * (v ⬝ᵥ ξ) ∂stdPi 2
  have hμ : 0 < μ := by
    have hh := cross_pos i.val
    rw [integral_hat_xAt repeat_free (by decide : 2 ≤ 7) le_rfl (by decide : 2 < 7)
      (by decide : 1 < 2) le_rfl] at hh
    exact hh.trans_eq (integral_congr_ae (ae_of_all _ fun ξ => mul_comm _ _))
  change responseAt V (AllRoots.project V i.val 2) (dilate W c hc) (a + (1:ℝ) • 0) (W v) -
    (∫ x, xAt V i.val 2 2 x * (W.symm (W v) ⬝ᵥ x) ∂stdPi 2) < 0
  rw [smul_zero, add_zero, W.symm_apply_apply, sub_neg]
  refine lt_of_eq_of_lt (b := c⁻¹ * μ) ?_ (mul_lt_of_lt_one_left hμ (inv_lt_one_of_one_lt₀ hc1))
  unfold μ responseAt
  rw [← integral_const_mul]
  refine integral_congr_ae ?_
  filter_upwards [ha.predict repeat_free (by decide) i.val] with x hx
  change predicted V (AllRoots.project V i.val 2) (dilate W c hc) a x * ((c⁻¹ • W.symm (W v)) ⬝ᵥ x) = _
  rw [dilation_predict, W.symm_apply_apply, smul_dotProduct, smul_eq_mul, mul_left_comm, hx]

end TensorEngine.DyckTracking.Empirical
