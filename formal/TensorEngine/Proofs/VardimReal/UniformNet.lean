import TensorEngine.Proofs.VardimReal.Event

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} (S : Spec C) (N : C → ℕ)

/-- The operator norm of the fused matrix A_w = factor * matrix. -/
def matrixNorm (W : WIdx S N → ℝ) (w : Fin S.M) : ℝ :=
  factor S N w * ‖Comp3.rectCLM (matrix S W w)‖

/-- The largest fused operator norm V (zero when there are no matrices). -/
def opNormMax (W : WIdx S N → ℝ) : ℝ :=
  ((univ.sup fun w : Fin S.M => (matrixNorm S N W w).toNNReal : NNReal) : ℝ)

/-- `opNormMax` is nonnegative. -/
theorem opNormMax_nonneg (W : WIdx S N → ℝ) : 0 ≤ opNormMax S N W :=
  NNReal.coe_nonneg _

/-- For `K ≥ 0`, `opNormMax ≤ K` iff every fused matrix norm is at most `K`. -/
theorem opNormMax_le_iff {W : WIdx S N → ℝ} {K : ℝ} (hK : 0 ≤ K) :
    opNormMax S N W ≤ K ↔ ∀ w, matrixNorm S N W w ≤ K := by
  unfold opNormMax
  rw [← Real.le_toNNReal_iff_coe_le hK, Finset.sup_le_iff]
  exact forall_congr' fun w => by
    simp [Real.toNNReal_le_toNNReal_iff hK]

/-- The evaluator's `linearE` is the scaled rectangular linear map. -/
theorem linearE_eq_smul {a b : ℕ} (α : ℝ) (A : Fin a → Fin b → ℝ) (v : Vec b) :
    linearE α A v = α • Comp3.rectCLM A v := by
  ext i
  simp [linearE_apply, Comp3.rectCLM_apply, mul_comm]

/-- The shipped operator event is the sublevel set of `opNormMax`. -/
theorem mem_operatorEvent_iff {W : WIdx S N → ℝ} {K : ℝ} (hK : 0 ≤ K) :
    W ∈ operatorEvent S N K ↔ opNormMax S N W ≤ K := by
  rw [opNormMax_le_iff S N hK]
  refine forall_congr' fun w => ?_
  have hf : 0 ≤ factor S N w := one_div_nonneg.2 (Real.sqrt_nonneg _)
  have he : ∀ v, ‖linearE (factor S N w) (matrix S W w) v‖ =
      factor S N w * ‖Comp3.rectCLM (matrix S W w) v‖ := by
    intro v
    rw [linearE_eq_smul, norm_smul, Real.norm_of_nonneg hf]
  simp only [he, matrixNorm]
  rcases hf.eq_or_lt with h0 | hpos
  · simp only [← h0, zero_mul]
    exact ⟨fun _ => hK, fun _ v => by positivity⟩
  · rw [← le_div_iff₀' hpos, ContinuousLinearMap.opNorm_le_iff (div_nonneg hK hf)]
    refine forall_congr' fun v => ?_
    rw [div_mul_eq_mul_div, le_div_iff₀ hpos, mul_comm]

/-- `opNormMax` is measurable. -/
theorem measurable_opNormMax : Measurable (opNormMax S N) := by
  refine measurable_of_Iic fun K => ?_
  rcases lt_or_ge K 0 with hK | hK
  · convert MeasurableSet.empty
    exact Set.eq_empty_of_forall_notMem fun W hW =>
      (not_le_of_gt (hK.trans_le (opNormMax_nonneg S N W))) hW
  · convert measurableSet_operatorEvent S N K using 1
    ext W
    exact (mem_operatorEvent_iff S N hK).symm

/-- Complement of the operator event is the strict tail of `opNormMax`. -/
theorem compl_operatorEvent_eq {K : ℝ} (hK : 0 ≤ K) :
    (operatorEvent S N K)ᶜ = {W | K < opNormMax S N W} := by
  ext W
  simp [mem_operatorEvent_iff S N hK]

/-- The uniform cut-off K_*. -/
def Kstar (R J : ℝ) : ℝ := Real.sqrt (48 * R + 8 * Real.log (4 * J) + 16)

/-- Net tail of one normalised matrix; the one-sided argument gives constant 1, not 2. -/
theorem matrixNorm_tail (w : Fin S.M) (hb : 0 < N (S.source w)) {t : ℝ} (ht : 0 < t) :
    law S N {W | t < matrixNorm S N W w} ≤ ENNReal.ofReal (Real.exp
      (((N (S.target w) : ℝ) + N (S.source w)) * Real.log 9 - N (S.source w) * t ^ 2 / 8)) := by
  let : MeasureSpace (WIdx S N → ℝ) := ⟨law S N⟩
  let : IsProbabilityMeasure (volume : Measure (WIdx S N → ℝ)) := law_isProbabilityMeasure S N
  have hind : iIndepFun (fun q : Fin (N (S.target w)) × Fin (N (S.source w)) =>
      fun W : WIdx S N → ℝ => W ⟨w, q⟩) (law S N) := by
    apply (iIndepFun_pi (X := fun _ => id) (μ := fun _ : WIdx S N => gaussianReal 0 1)
      (fun _ => aemeasurable_id)).precomp
    intro q r he
    exact eq_of_heq (Sigma.mk.inj he).2
  have hlaw : ∀ i j, HasLaw (fun W : WIdx S N → ℝ => W ⟨w, i, j⟩) (gaussianReal 0 1) (law S N) :=
    fun i j => ⟨(measurable_pi_apply _).aemeasurable,
      (measurePreserving_eval (fun _ : WIdx S N => gaussianReal 0 1) ⟨w, i, j⟩).map_eq⟩
  obtain ⟨Np, hNp1, hcovp, hcardp⟩ :=
    Programs.Stab.exists_net (n := N (S.target w)) (by norm_num : (0 : ℝ) < 1 / 4)
  obtain ⟨Nm, hNm1, hcovm, hcardm⟩ :=
    Programs.Stab.exists_net (n := N (S.source w)) (by norm_num : (0 : ℝ) < 1 / 4)
  set b : ℝ := ((N (S.source w) : ℕ) : ℝ) with hbdef
  have hb' : 0 < Real.sqrt b := Real.sqrt_pos.2 (by
    rw [hbdef]
    exact_mod_cast hb)
  set s : ℝ := t * Real.sqrt b / 2 with hs
  have hs0 : 0 ≤ s := by positivity
  have hsub : {W | t < matrixNorm S N W w} ⊆
      ⋃ q ∈ Np ×ˢ Nm, {W : WIdx S N → ℝ | s ≤ ∑ i, ∑ j, q.1 i * W ⟨w, i, j⟩ * q.2 j} := by
    intro W hW
    by_contra hcon
    simp only [Set.mem_iUnion, not_exists, Set.mem_ofPred_eq, not_le] at hcon
    have h := Comp3.rect_opNorm_of_net (matrix S W w) (ε := 1 / 4) (t := s) (by norm_num) (by norm_num) hs0
      Np hNp1 hcovp Nm hcovm (fun u hu v hv => (hcon (u, v) (mem_product.2 ⟨hu, hv⟩)).le)
    have hT : ‖Comp3.rectCLM (matrix S W w)‖ ≤ t * Real.sqrt b := by
      apply ContinuousLinearMap.opNorm_le_bound _ (by positivity)
      intro v
      apply (sq_le_sq₀ (norm_nonneg _) (by positivity)).1
      have hv := h v
      have hst : s / (1 - 2 * (1 / 4)) = t * Real.sqrt b := by
        rw [hs]
        ring
      rw [hst] at hv
      have hTv : ‖Comp3.rectCLM (matrix S W w) v‖ ^ 2 =
          ∑ i, (∑ j, matrix S W w i j * v j) ^ 2 := by
        rw [EuclideanSpace.real_norm_sq_eq]
        rfl
      rw [mul_pow, hTv, EuclideanSpace.real_norm_sq_eq]
      exact hv
    have : matrixNorm S N W w ≤ t := by
      unfold matrixNorm factor
      rw [← hbdef, one_div, inv_mul_le_iff₀ hb']
      exact hT.trans (le_of_eq (mul_comm _ _))
    exact not_lt_of_ge this hW
  have hnorm : ∀ {k : ℕ} (x : EuclideanSpace ℝ (Fin k)), ‖x‖ ≤ 1 → ∑ i, x i ^ 2 ≤ 1 := by
    intro k x hx
    rw [← EuclideanSpace.real_norm_sq_eq]
    have h0 := norm_nonneg x
    nlinarith
  have h9 : (1 + 2 / (1 / 4 : ℝ)) = 9 := by norm_num
  rw [h9] at hcardp hcardm
  have hexp : Real.exp (-(s ^ 2) / 2) = Real.exp (-(b * t ^ 2 / 8)) := by
    congr 1
    rw [hs, div_pow, mul_pow, Real.sq_sqrt (by positivity)]
    ring
  calc law S N {W | t < matrixNorm S N W w}
      ≤ law S N (⋃ q ∈ Np ×ˢ Nm, {W : WIdx S N → ℝ | s ≤ ∑ i, ∑ j, q.1 i * W ⟨w, i, j⟩ * q.2 j}) :=
        measure_mono hsub
    _ ≤ ∑ q ∈ Np ×ˢ Nm, law S N {W : WIdx S N → ℝ | s ≤ ∑ i, ∑ j, q.1 i * W ⟨w, i, j⟩ * q.2 j} :=
        measure_biUnion_finset_le _ _
    _ ≤ ∑ q ∈ Np ×ˢ Nm, ENNReal.ofReal (Real.exp (-(b * t ^ 2 / 8))) := by
        refine sum_le_sum fun q hq => ?_
        obtain ⟨hq1, hq2⟩ := mem_product.1 hq
        rw [← hexp]
        exact Comp3.rect_bilinear_tail (fun i j (W : WIdx S N → ℝ) => W ⟨w, i, j⟩) hind hlaw
          (fun i => q.1 i) (fun j => q.2 j)
          (by
            have := mul_le_mul (hnorm _ (hNp1 _ hq1)) (hnorm _ (hNm1 _ hq2))
              (sum_nonneg fun _ _ => sq_nonneg _) zero_le_one
            linarith) hs0
    _ = ENNReal.ofReal ((Np.card : ℝ) * Nm.card * Real.exp (-(b * t ^ 2 / 8))) := by
        rw [sum_const, card_product, nsmul_eq_mul, ENNReal.ofReal_mul (by positivity),
          ENNReal.ofReal_mul (by positivity)]
        simp only [ENNReal.ofReal_natCast, Nat.cast_mul]
    _ ≤ _ := by
        refine ENNReal.ofReal_le_ofReal ?_
        have h := mul_le_mul hcardp hcardm (Nat.cast_nonneg _) (by positivity)
        have h9' : (9 : ℝ) ^ N (S.target w) * 9 ^ N (S.source w) =
            Real.exp (((N (S.target w) : ℝ) + b) * Real.log 9) := by
          have hc : ((N (S.target w) : ℝ) + b) = ((N (S.target w) + N (S.source w) : ℕ) : ℝ) := by
            rw [hbdef]
            push_cast
            ring
          rw [hc, mul_comm, Real.exp_nat_mul, Real.exp_log (by norm_num), pow_add]
          ring
        rw [h9'] at h
        rw [sub_eq_add_neg, Real.exp_add, ← neg_div]
        exact mul_le_mul_of_nonneg_right h (Real.exp_pos _).le

/-- Profile hypotheses of `opNormMax_tail`: every class has size between ν and Rν. -/
structure Balanced (R ν : ℝ) : Prop where
  one_le : 1 ≤ ν
  R_one_le : 1 ≤ R
  lower : ∀ c, ν ≤ N c
  upper : ∀ c, (N c : ℝ) ≤ R * ν

/-- Every class has positive size. -/
theorem Balanced.pos {C : Type} {N : C → ℕ} {R ν : ℝ} (hB : Balanced N R ν) (c : C) : 0 < N c := by
  exact_mod_cast (show (0 : ℝ) < N c by linarith [hB.one_le, hB.lower c])

/-- Equal class sizes `n ≥ 1` are balanced with ratio 1. -/
theorem Balanced.const {C : Type} {n : ℕ} (hn : 1 ≤ n) : Balanced (fun _ : C => n) 1 n :=
  ⟨by exact_mod_cast hn, le_rfl, fun _ => le_rfl, fun _ => (one_mul _).ge⟩

/-- `log 9 < 3`, the net-cardinality constant of `matrixNorm_tail` against `e³`. -/
theorem log_nine_lt_three : Real.log 9 < 3 := by
  rw [Real.log_lt_iff_lt_exp (by norm_num), show (3 : ℝ) = 3 / 2 + 3 / 2 by norm_num, Real.exp_add]
  have := Real.quadratic_le_exp_of_nonneg (show (0 : ℝ) ≤ 3 / 2 by norm_num)
  nlinarith

/-- `K_*` is nonnegative. -/
theorem Kstar_nonneg (R J : ℝ) : 0 ≤ Kstar R J := Real.sqrt_nonneg _

/-- Tail of V = `opNormMax` beyond sqrt(48R), for J at least the number of matrices.
Needs t ≥ 0, which p7c leaves implicit. -/
theorem opNormMax_tail {R ν J : ℝ} (hB : Balanced N R ν) (hJ : (S.M : ℝ) ≤ J) {t : ℝ}
    (ht0 : 0 ≤ t) (ht : 48 * R ≤ t ^ 2) :
    law S N {W | t < opNormMax S N W} ≤
      ENNReal.ofReal (2 * J * Real.exp (-(ν * (t ^ 2 / 8 - 6 * R)))) := by
  have hR := hB.R_one_le
  have hν := hB.one_le
  have ht' : 0 < t ∨ t = 0 := ht0.lt_or_eq.imp id Eq.symm
  have hper : ∀ w : Fin S.M, law S N {W | t < matrixNorm S N W w} ≤
      ENNReal.ofReal (Real.exp (-(ν * (t ^ 2 / 8 - 6 * R)))) := by
    intro w
    have hb : ν ≤ N (S.source w) := hB.lower _
    have ha : (N (S.target w) : ℝ) ≤ R * ν := hB.upper _
    have hb0 : 0 < N (S.source w) := by
      have : (0 : ℝ) < N (S.source w) := by linarith
      exact_mod_cast this
    have htpos : 0 < t := by
      rcases ht' with h | h
      · exact h
      · subst h
        nlinarith
    refine (matrixNorm_tail S N w hb0 htpos).trans (ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 ?_))
    have hsum : (N (S.target w) : ℝ) + N (S.source w) ≤ 2 * R * N (S.source w) := by nlinarith
    have hl := log_nine_lt_three
    have h1 : ((N (S.target w) : ℝ) + N (S.source w)) * Real.log 9 ≤ 2 * R * N (S.source w) * 3 :=
      (mul_le_mul_of_nonneg_right hsum (Real.log_nonneg (by norm_num))).trans
        (mul_le_mul_of_nonneg_left hl.le (by positivity))
    have h2 : 0 ≤ (N (S.source w) - ν) * (t ^ 2 / 8 - 6 * R) := by nlinarith
    nlinarith
  have hsub : {W | t < opNormMax S N W} ⊆ ⋃ w, {W | t < matrixNorm S N W w} := by
    intro W hW
    by_contra hn
    simp only [Set.mem_iUnion, not_exists, Set.mem_ofPred_eq, not_lt] at hn hW
    exact not_le_of_gt hW ((opNormMax_le_iff S N ht0).2 hn)
  calc law S N {W | t < opNormMax S N W}
      ≤ law S N (⋃ w, {W | t < matrixNorm S N W w}) := measure_mono hsub
    _ ≤ ∑ w : Fin S.M, law S N {W | t < matrixNorm S N W w} := measure_iUnion_fintype_le _ _
    _ ≤ ∑ _w : Fin S.M, ENNReal.ofReal (Real.exp (-(ν * (t ^ 2 / 8 - 6 * R)))) := sum_le_sum fun w _ => hper w
    _ = ENNReal.ofReal (S.M * Real.exp (-(ν * (t ^ 2 / 8 - 6 * R)))) := by
        rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, ENNReal.ofReal_mul (Nat.cast_nonneg _),
          ENNReal.ofReal_natCast]
    _ ≤ _ := by
        refine ENNReal.ofReal_le_ofReal ?_
        have := Real.exp_pos (-(ν * (t ^ 2 / 8 - 6 * R)))
        have hJ0 : 0 ≤ J := (Nat.cast_nonneg _).trans hJ
        nlinarith

/-- Beyond K_* the tail is sub-Gaussian with the extra factor of
    `opNormMax_tail_Kstar_zero`. -/
theorem opNormMax_tail_Kstar {R ν J : ℝ} (hB : Balanced N R ν) (hJ : (S.M : ℝ) ≤ J) (hJ1 : 1 ≤ J)
    {s : ℝ} (hs : 0 ≤ s) :
    law S N {W | Kstar R J + s < opNormMax S N W} ≤
      ENNReal.ofReal (1 / 2 * Real.exp (-(2 * ν)) * Real.exp (-(ν * s ^ 2 / 8))) := by
  have hR := hB.R_one_le
  have hν := hB.one_le
  set L := Real.log (4 * J) with hL
  have hL0 : 0 ≤ L := Real.log_nonneg (by linarith)
  have hK2 : Kstar R J ^ 2 = 48 * R + 8 * L + 16 := by
    unfold Kstar
    rw [Real.sq_sqrt (by linarith)]
  have hK0 := Kstar_nonneg R J
  have ht2 : Kstar R J ^ 2 + s ^ 2 ≤ (Kstar R J + s) ^ 2 := by nlinarith
  refine (opNormMax_tail S N hB hJ (by positivity) (by nlinarith)).trans
    (ENNReal.ofReal_le_ofReal ?_)
  have h1 : -(ν * ((Kstar R J + s) ^ 2 / 8 - 6 * R)) ≤ -(ν * L) + -(2 * ν) + -(ν * s ^ 2 / 8) := by
    nlinarith
  have h2 : Real.exp (-(ν * L)) ≤ (4 * J)⁻¹ := by
    rw [← Real.exp_log (show 0 < 4 * J by linarith), ← Real.exp_neg, ← hL]
    exact Real.exp_le_exp.2 (by nlinarith)
  have h3 : Real.exp (-(ν * L) + -(2 * ν) + -(ν * s ^ 2 / 8)) =
      Real.exp (-(ν * L)) * Real.exp (-(2 * ν)) * Real.exp (-(ν * s ^ 2 / 8)) := by
    rw [Real.exp_add, Real.exp_add]
  have hJ0 : 0 < 4 * J := by linarith
  calc 2 * J * Real.exp (-(ν * ((Kstar R J + s) ^ 2 / 8 - 6 * R)))
      ≤ 2 * J * Real.exp (-(ν * L) + -(2 * ν) + -(ν * s ^ 2 / 8)) :=
        mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 h1) (by linarith)
    _ ≤ 2 * J * ((4 * J)⁻¹ * Real.exp (-(2 * ν)) * Real.exp (-(ν * s ^ 2 / 8))) := by
        rw [h3]
        gcongr
    _ = _ := by
        field_simp
        ring

/-- P(V > K_*) <= (1/2) e^{-2 nu}. -/
theorem opNormMax_tail_Kstar_zero {R ν J : ℝ} (hB : Balanced N R ν) (hJ : (S.M : ℝ) ≤ J) (hJ1 : 1 ≤ J) :
    law S N {W | Kstar R J < opNormMax S N W} ≤ ENNReal.ofReal (1 / 2 * Real.exp (-(2 * ν))) := by
  simpa using opNormMax_tail_Kstar S N hB hJ hJ1 le_rfl

/-- The same tail as the complement of the shipped operator event at K_*. -/
theorem operatorEvent_compl_Kstar {R ν J : ℝ} (hB : Balanced N R ν) (hJ : (S.M : ℝ) ≤ J) (hJ1 : 1 ≤ J) :
    law S N (operatorEvent S N (Kstar R J))ᶜ ≤ ENNReal.ofReal (1 / 2 * Real.exp (-(2 * ν))) := by
  rw [compl_operatorEvent_eq S N (Kstar_nonneg R J)]
  exact opNormMax_tail_Kstar_zero S N hB hJ hJ1

/-- The tail of Y = (V - K_*)_+: P(Y > s) <= e^{-s^2/8}. -/
theorem opNormMax_excess_tail {R ν J : ℝ} (hB : Balanced N R ν) (hJ : (S.M : ℝ) ≤ J) (hJ1 : 1 ≤ J)
    {s : ℝ} (hs : 0 ≤ s) :
    law S N {W | Kstar R J + s < opNormMax S N W} ≤ ENNReal.ofReal (Real.exp (-(s ^ 2 / 8))) := by
  refine (opNormMax_tail_Kstar S N hB hJ hJ1 hs).trans (ENNReal.ofReal_le_ofReal ?_)
  have hν := hB.one_le
  have h1 : Real.exp (-(2 * ν)) ≤ 1 := Real.exp_le_one_iff.2 (by linarith)
  have h2 : Real.exp (-(ν * s ^ 2 / 8)) ≤ Real.exp (-(s ^ 2 / 8)) :=
    Real.exp_le_exp.2 (by nlinarith [sq_nonneg s])
  have := Real.exp_pos (-(ν * s ^ 2 / 8))
  have := Real.exp_pos (-(2 * ν))
  nlinarith

#print axioms measurable_opNormMax
#print axioms mem_operatorEvent_iff
#print axioms matrixNorm_tail
#print axioms Balanced.const
#print axioms opNormMax_tail
#print axioms opNormMax_tail_Kstar_zero
#print axioms operatorEvent_compl_Kstar
#print axioms opNormMax_excess_tail

end TensorEngine.VardimReal
