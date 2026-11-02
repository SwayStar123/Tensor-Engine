/- The initialization event `GoodInit 36` has probability at least 1/2 at all large widths: the operator norm by
   `opNormBoundC_eight`, the readout and backprop fourth moments by Markov, with E m4 v = 3 and E m4 b ≤ 9 (given
   (U, W), b is linear in v with column norms at most those of W/√n). -/
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.LearningRateTransfer.Expansion.Defs
import TensorEngine.Proofs.Programs.Stability.OpNorm
import TensorEngine.Proofs.Programs.K4
import TensorEngine.Proofs.Limits.Gaussian

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.LearningRateTransfer.Expansion

open Programs Programs.GenX Programs.Stab

/-- E (Σ_k v_k c_k)⁴ a = 3 (Σ_k c_k²)² a for iid N(0, 1) entries v. -/
lemma lintegral_lin_four {ι : Type*} [Fintype ι] (c : ι → ℝ) {a : ℝ} (ha : 0 ≤ a) :
    ∫⁻ v, ENNReal.ofReal ((∑ k, v k * c k) ^ 4 * a) ∂(Measure.pi fun _ : ι => gaussianReal 0 1)
      = ENNReal.ofReal (3 * (∑ k, c k ^ 2) ^ 2 * a) := by
  rw [← lintegral_map (f := fun x : ℝ => ENNReal.ofReal (x ^ 4 * a)) (by fun_prop) (by fun_prop),
    map_sum_gaussian, ← ofReal_integral_eq_lintegral_ofReal, integral_mul_const,
    Limits.integral_pow_four_gaussianReal, Real.coe_toNNReal _ (by positivity)]
  · exact ((Limits.integrable_abs_pow_gaussian 4 _).congr (ae_of_all _ fun x => by
      simp [Even.pow_abs (by decide : Even 4)])).mul_const a
  · exact ae_of_all _ fun x => by positivity

/-- E v_j⁴ a = 3a for a coordinate of iid N(0, 1) entries. -/
lemma lintegral_coord_four {ι : Type*} [Fintype ι] [DecidableEq ι] (j : ι) {a : ℝ} (ha : 0 ≤ a) :
    ∫⁻ v, ENNReal.ofReal (v j ^ 4 * a) ∂(Measure.pi fun _ : ι => gaussianReal 0 1) = ENNReal.ofReal (3 * a) := by
  simpa [Finset.sum_ite_eq'] using lintegral_lin_four (fun k => if k = j then (1 : ℝ) else 0) ha

lemma measurable_m4 (n : ℕ) : Measurable fun x : Fin n → ℝ => m4 x :=
  (Finset.measurable_sum _ fun i _ => (measurable_pi_apply i).pow_const 4).div_const _

lemma ofReal_m4 {n : ℕ} (x : Fin n → ℝ) : ENNReal.ofReal (m4 x) = ∑ j, ENNReal.ofReal (x j ^ 4 * (1 / n)) := by
  rw [m4, div_eq_mul_one_div, Finset.sum_mul, ENNReal.ofReal_sum_of_nonneg fun j _ => by positivity]

/-- E m4 v = 3 under the standard Gaussian vector. -/
lemma lintegral_m4_stdPi {n : ℕ} (hn : 0 < n) : ∫⁻ v, ENNReal.ofReal (m4 v) ∂stdPi n = ENNReal.ofReal 3 := by
  simp_rw [ofReal_m4]
  rw [lintegral_finsetSum _ fun j _ => by fun_prop]
  simp_rw [stdPi, lintegral_coord_four _ (by positivity : (0 : ℝ) ≤ 1 / n)]
  rw [← ENNReal.ofReal_sum_of_nonneg fun j _ => by positivity, sum_const, card_univ, Fintype.card_fin,
    nsmul_eq_mul]
  congr 1
  field_simp

/-- The backprop coefficients: b_j = Σ_i v_i c_ij with c_ij = W_ij (1 − tanh² h2_i)/√n. -/
def bpCoef {n : ℕ} (U : Fin n → Fin 2 → ℝ) (W : Fin n → Fin n → ℝ) (i j : Fin n) : ℝ :=
  W i j * (1 - Real.tanh (netH2 Real.tanh W U ![1, 0] i) ^ 2) / Real.sqrt n

lemma initBackprop_eq {n : ℕ} (θ : Params n)
    (j : Fin n) :
    initBackprop θ j = ∑ i, θ.2.2 i * bpCoef θ.1 θ.2.1 i j := by
  simp only [initBackprop, netDx1, netDelta2, Ops.linearT, Ops.dot_eq, bpCoef, sum_mul]
  exact sum_congr rfl fun i _ => by ring

/-- 3 (Σ_i c_ij²)² / n ≤ (3/n²) Σ_i W_ij⁴, since |1 − tanh²| ≤ 1 and by Cauchy–Schwarz. -/
lemma bpCoef_bound {n : ℕ} (U : Fin n → Fin 2 → ℝ) (W : Fin n → Fin n → ℝ) (j : Fin n) :
    3 * (∑ i, bpCoef U W i j ^ 2) ^ 2 * (1 / n) ≤ ∑ i, W i j ^ 4 * (3 / n ^ 2) := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hc : ∀ i, bpCoef U W i j ^ 2 ≤ W i j ^ 2 / n := fun i => by
    have h1 := Real.tanh_sq_lt_one (netH2 Real.tanh W U ![1, 0] i)
    have h0 := sq_nonneg (Real.tanh (netH2 Real.tanh W U ![1, 0] i))
    have hd : (1 - Real.tanh (netH2 Real.tanh W U ![1, 0] i) ^ 2) ^ 2 ≤ 1 := by nlinarith
    rw [bpCoef, div_pow, Real.sq_sqrt hn'.le, mul_pow]
    exact div_le_div_of_nonneg_right (mul_le_of_le_one_right (sq_nonneg _) hd) hn'.le
  have hs : (∑ i, bpCoef U W i j ^ 2) ^ 2 ≤ (∑ i, W i j ^ 2 / n) ^ 2 :=
    pow_le_pow_left₀ (sum_nonneg fun i _ => sq_nonneg _) (sum_le_sum fun i _ => hc i) 2
  have hcs := sq_sum_le_card_mul_sum_sq (s := univ) (f := fun i => W i j ^ 2 / n)
  rw [card_univ, Fintype.card_fin] at hcs
  calc 3 * (∑ i, bpCoef U W i j ^ 2) ^ 2 * (1 / n) ≤ 3 * (n * ∑ i, (W i j ^ 2 / n) ^ 2) * (1 / n) := by
        gcongr
        exact hs.trans hcs
    _ = ∑ i, W i j ^ 4 * (3 / n ^ 2) := by
        rw [mul_sum, mul_sum, sum_mul]
        refine sum_congr rfl fun i _ => ?_
        field_simp

lemma measurable_m4_initBackprop (n : ℕ) :
    Measurable fun θ : Params n =>
      m4 (initBackprop θ) := by
  have ht : Continuous Real.tanh := by
    rw [show Real.tanh = fun x => Real.sinh x / Real.cosh x from funext Real.tanh_eq_sinh_div_cosh]
    exact Real.continuous_sinh.div Real.continuous_cosh fun x => (Real.cosh_pos x).ne'
  have hc : Continuous fun θ : Params n =>
      m4 (initBackprop θ) := by
    simp only [m4, initBackprop_eq, bpCoef, netH2, netH1, Ops.linear, Ops.dot_eq]
    fun_prop
  exact hc.measurable

/-- E m4 b ≤ 9 under the network law. -/
lemma lintegral_m4_initBackprop {n : ℕ} (hn : 0 < n) :
    ∫⁻ θ, ENNReal.ofReal (m4 (initBackprop θ)) ∂netLawD 2 n ≤ ENNReal.ofReal 9 := by
  have hF : Measurable fun θ : Params n =>
      ENNReal.ofReal (m4 (initBackprop θ)) := ENNReal.measurable_ofReal.comp (measurable_m4_initBackprop n)
  rw [netLawD, lintegral_prod _ hF.aemeasurable]
  calc _ ≤ ∫⁻ _, ENNReal.ofReal 9 ∂Limits.weightLaw n 2 := lintegral_mono fun U => ?_
    _ = _ := by simp
  rw [lintegral_prod (fun p => ENNReal.ofReal (m4 (initBackprop (U, p))))
    (hF.comp measurable_prodMk_left).aemeasurable]
  calc _ ≤ ∫⁻ W, ∑ j, ∑ i, ENNReal.ofReal (W i j ^ 4 * (3 / n ^ 2)) ∂Limits.weightLaw n n :=
        lintegral_mono fun W => ?_
    _ = ENNReal.ofReal 9 := ?_
  · simp only [ofReal_m4, initBackprop_eq]
    rw [lintegral_finsetSum _ fun j _ => by fun_prop]
    gcongr with j
    rw [stdPi, lintegral_lin_four _ (by positivity), ← ENNReal.ofReal_sum_of_nonneg fun i _ => by positivity]
    exact ENNReal.ofReal_le_ofReal (bpCoef_bound U W j)
  · have he : ∀ i j : Fin n, ∫⁻ W, ENNReal.ofReal (W i j ^ 4 * (3 / n ^ 2)) ∂Limits.weightLaw n n
        = ENNReal.ofReal (3 * (3 / n ^ 2)) := fun i j => by
      have h := (measurePreserving_eval (fun _ : Fin n => stdPi n) i).lintegral_comp
        (f := fun w : Fin n → ℝ => ENNReal.ofReal (w j ^ 4 * (3 / n ^ 2))) (by fun_prop)
      exact h.trans (lintegral_coord_four j (by positivity))
    have hs : ∀ j : Fin n, ∫⁻ W, ∑ i, ENNReal.ofReal (W i j ^ 4 * (3 / n ^ 2)) ∂Limits.weightLaw n n
        = ∑ i : Fin n, ENNReal.ofReal (3 * (3 / n ^ 2)) := fun j => by
      rw [lintegral_finsetSum _ fun i _ => by fun_prop]
      exact sum_congr rfl fun i _ => he i j
    rw [lintegral_finsetSum _ fun j _ => by fun_prop]
    simp_rw [hs]
    simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity)]
    congr 1
    field_simp
    ring

lemma isClosed_opNormLe (n : ℕ) (C : ℝ) :
    IsClosed {W : Fin n → Fin n → ℝ | OpNormLe (fun i j => W i j / Real.sqrt n) C} := by
  simp only [OpNormLe, Set.ofPred_forall]
  exact isClosed_iInter fun v => isClosed_le (by fun_prop) (by fun_prop)

/-- The W-marginal of the network law. -/
lemma netLawD_W (n : ℕ) (S : Set (Fin n → Fin n → ℝ)) :
    netLawD 2 n {θ | θ.2.1 ∈ S} = Limits.weightLaw n n S := by
  have h : {θ : Params n | θ.2.1 ∈ S}
      = Set.univ ×ˢ (S ×ˢ Set.univ) := by
    ext θ
    simp
  rw [h, netLawD, Measure.prod_prod, Measure.prod_prod]
  simp

/-- The v-marginal of the network law. -/
lemma netLawD_v (n : ℕ) (S : Set (Fin n → ℝ)) : netLawD 2 n {θ | θ.2.2 ∈ S} = stdPi n S := by
  have h : {θ : Params n | θ.2.2 ∈ S}
      = Set.univ ×ˢ (Set.univ ×ˢ S) := by
    ext θ
    simp
  rw [h, netLawD, Measure.prod_prod, Measure.prod_prod]
  simp

/-- P(‖W/√n‖ > 8) → 0 under the network law. -/
lemma netLawD_opNorm_bad :
    Tendsto (fun n => netLawD 2 n {θ | ¬ OpNormLe (fun i j => θ.2.1 i j / Real.sqrt n) 8}) atTop (𝓝 0) := by
  refine (opNormBoundC_eight 1 0).congr fun n =>
    ((netLawD_W n {W | ¬ OpNormLe (fun i j => W i j / Real.sqrt n) 8}).trans ?_).symm
  rw [← matsLaw_map_blk n (0 : Fin 1),
    Measure.map_apply (s := {W | ¬ OpNormLe (fun i j => W i j / Real.sqrt n) 8}) (measurable_blk 0)
      (isClosed_opNormLe n 8).isOpen_compl.measurableSet]
  rfl

/-- Markov: P(X > c) ≤ E X / c for X ≥ 0 measurable. -/
lemma meas_gt_le {α : Type*} [MeasurableSpace α] {μ : Measure α} {X : α → ℝ} (hX : Measurable X) {c b : ℝ}
    (hc : 0 < c) (hb : ∫⁻ x, ENNReal.ofReal (X x) ∂μ ≤ ENNReal.ofReal b) :
    μ {x | ¬ X x ≤ c} ≤ ENNReal.ofReal (b / c) := by
  have h := mul_meas_ge_le_lintegral₀ (μ := μ) (ENNReal.measurable_ofReal.comp hX).aemeasurable (ENNReal.ofReal c)
  rw [ENNReal.ofReal_div_of_pos hc, ENNReal.le_div_iff_mul_le (Or.inl (ENNReal.ofReal_pos.2 hc).ne')
    (Or.inl ENNReal.ofReal_ne_top), mul_comm]
  refine le_trans ?_ (h.trans hb)
  gcongr
  intro hx
  exact ENNReal.ofReal_le_ofReal (lt_of_not_ge hx).le

/-- The initialization event `GoodInit 36` fails with probability at most 1/2 at all large widths. -/
theorem goodInit_eventually : ∀ᶠ n in atTop, netLawD 2 n {θ | ¬ GoodInit 36 θ} ≤ 1 / 2 := by
  filter_upwards [ENNReal.tendsto_nhds_zero.1 netLawD_opNorm_bad (ENNReal.ofReal (1 / 16))
    (ENNReal.ofReal_pos.2 (by norm_num)), eventually_gt_atTop 0] with n hop hn
  have hv : netLawD 2 n {θ | ¬ m4 θ.2.2 ≤ 16} ≤ ENNReal.ofReal (3 / 16) := by
    rw [show {θ : Params n | ¬ m4 θ.2.2 ≤ 16}
      = {θ | θ.2.2 ∈ {v | ¬ m4 v ≤ 16}} from rfl, netLawD_v]
    exact meas_gt_le (measurable_m4 n) (by norm_num) (lintegral_m4_stdPi hn).le
  have hb : netLawD 2 n {θ | ¬ m4 (initBackprop θ) ≤ 36} ≤ ENNReal.ofReal (9 / 36) :=
    meas_gt_le (measurable_m4_initBackprop n) (by norm_num) (lintegral_m4_initBackprop hn)
  calc netLawD 2 n {θ | ¬ GoodInit 36 θ}
      ≤ netLawD 2 n ({θ | ¬ OpNormLe (fun i j => θ.2.1 i j / Real.sqrt n) 8} ∪ {θ | ¬ m4 θ.2.2 ≤ 16}
          ∪ {θ | ¬ m4 (initBackprop θ) ≤ 36}) := by
        refine measure_mono fun θ h => ?_
        simp only [GoodInit, not_and_or] at h
        rcases h with h | h | h
        · exact Or.inl (Or.inl h)
        · exact Or.inl (Or.inr h)
        · exact Or.inr h
    _ ≤ ENNReal.ofReal (1 / 16) + ENNReal.ofReal (3 / 16) + ENNReal.ofReal (9 / 36) :=
        (measure_union_le _ _).trans (add_le_add ((measure_union_le _ _).trans (add_le_add hop hv)) hb)
    _ = 1 / 2 := by
        rw [← ENNReal.ofReal_add (by norm_num) (by norm_num), ← ENNReal.ofReal_add (by norm_num) (by norm_num),
          show (1 / 16 + 3 / 16 + 9 / 36 : ℝ) = 1 / 2 by norm_num, ENNReal.ofReal_div_of_pos two_pos,
          ENNReal.ofReal_one, ENNReal.ofReal_ofNat]

/-- `GoodInit 36` has probability at least 1/2 at all large widths. -/
theorem goodInit_half : ∀ᶠ n in atTop, (1 / 2 : ENNReal) ≤ netLawD 2 n {θ | GoodInit 36 θ} := by
  filter_upwards [goodInit_eventually] with n hn
  have h : (1 : ENNReal) ≤ netLawD 2 n {θ | GoodInit 36 θ} + 1 / 2 := by
    calc (1 : ENNReal) = netLawD 2 n Set.univ := measure_univ.symm
      _ ≤ _ := (measure_mono fun θ _ => em (GoodInit 36 θ)).trans ((measure_union_le _ _).trans (add_le_add le_rfl hn))
  rw [one_div] at h ⊢
  rw [← ENNReal.one_sub_inv_two]
  exact tsub_le_iff_right.mpr h

end TensorEngine.LearningRateTransfer.Expansion

#print axioms TensorEngine.LearningRateTransfer.Expansion.lintegral_m4_initBackprop
#print axioms TensorEngine.LearningRateTransfer.Expansion.goodInit_eventually
#print axioms TensorEngine.LearningRateTransfer.Expansion.goodInit_half
