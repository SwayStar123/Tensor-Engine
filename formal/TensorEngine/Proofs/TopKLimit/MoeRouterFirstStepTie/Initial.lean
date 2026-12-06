import TensorEngine.Proofs.TopKLimit.Defs
import TensorEngine.Proofs.TopKLimit.MoeRouterFirstStepTie.Gaussian

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.TopKLimit.FirstStepTie

open Programs

instance (N n : ℕ) : IsProbabilityMeasure (moeLaw N n) := by
  unfold moeLaw
  infer_instance

abbrev Mat (n : ℕ) := Fin n → Fin n → ℝ
abbrev Input (n : ℕ) := Fin n → Fin 2 → ℝ

def expertSliceLaw (n : ℕ) : Measure (Input n × Mat n × Mat n × (Fin n → ℝ)) :=
  (Limits.weightLaw n 2).prod
    ((Limits.weightLaw n n).prod ((Limits.weightLaw n n).prod (Programs.stdPi n)))

instance (n : ℕ) : IsProbabilityMeasure (expertSliceLaw n) := by
  unfold expertSliceLaw
  infer_instance

theorem expert_proj_preserving {N n : ℕ} (e : Fin N) :
    MeasurePreserving (fun θ : MoeW N n => (wU θ, wW θ e, wW2 θ e, wv θ))
      (moeLaw N n) (expertSliceLaw n) := by
  unfold moeLaw expertSliceLaw
  exact (MeasurePreserving.id (Limits.weightLaw n 2)).prod <| ((
    (measurePreserving_eval (fun _ : Fin N => Limits.weightLaw n n) e).prod
      ((measurePreserving_eval (fun _ : Fin N => Limits.weightLaw n n) e).prod
        (MeasurePreserving.id (Programs.stdPi n)))).comp measurePreserving_snd)

theorem router_proj_preserving (N n : ℕ) :
    MeasurePreserving (fun θ : MoeW N n => (wU θ, wQ θ)) (moeLaw N n)
      ((Limits.weightLaw n 2).prod (Limits.weightLaw N n)) := by
  unfold moeLaw
  exact (MeasurePreserving.id (Limits.weightLaw n 2)).prod measurePreserving_fst

@[fun_prop] theorem measurable_wU {N n : ℕ} : Measurable (@wU N n) := measurable_fst
@[fun_prop] theorem measurable_wQ {N n : ℕ} : Measurable (@wQ N n) := measurable_fst.comp measurable_snd
@[fun_prop] theorem measurable_wW {N n : ℕ} : Measurable (@wW N n) :=
  measurable_fst.comp (measurable_snd.comp measurable_snd)
@[fun_prop] theorem measurable_wW2 {N n : ℕ} : Measurable (@wW2 N n) :=
  measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))
@[fun_prop] theorem measurable_wv {N n : ℕ} : Measurable (@wv N n) :=
  measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))

/-- The two Lipschitz activations cost only affine changes to energy bounds. -/
theorem energy_act_le {n : ℕ} {act : ℝ → ℝ} {L : NNReal} (hL : LipschitzWith L act)
    (v : Fin n → ℝ) :
    energy (fun i => act (v i)) ≤ 2 * act 0 ^ 2 + 2 * (L : ℝ) ^ 2 * energy v := by
  by_cases hn : n = 0
  · subst n
    simp [energy]
    positivity
  have hnR : (0 : ℝ) < n := by exact_mod_cast Nat.pos_of_ne_zero hn
  have hpt (z : ℝ) : act z ^ 2 ≤ 2 * act 0 ^ 2 + 2 * (L : ℝ) ^ 2 * z ^ 2 := by
    have hh := hL.dist_le_mul z 0
    simp only [Real.dist_eq, sub_zero] at hh
    have hb : (act z - act 0) ^ 2 ≤ ((L : ℝ) * |z|) ^ 2 := by
      rw [← sq_abs (act z - act 0)]
      exact pow_le_pow_left₀ (abs_nonneg _) hh 2
    rw [mul_pow, sq_abs] at hb
    nlinarith [sq_nonneg (act z - 2 * act 0)]
  unfold energy
  apply (div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => hpt (v i)) hnR.le).trans_eq
  simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, ← Finset.mul_sum]
  field_simp

theorem lintegral_energy_act {α : Type*} [MeasurableSpace α] {μ : Measure α}
    [IsProbabilityMeasure μ] {n : ℕ} {act : ℝ → ℝ} {L : NNReal} (hL : LipschitzWith L act)
    {v : α → Fin n → ℝ} (hv : Measurable v) {C : ℝ} (hC : 0 ≤ C)
    (h : (∫⁻ x, ENNReal.ofReal (energy (v x)) ∂μ) ≤ ENNReal.ofReal C) :
    (∫⁻ x, ENNReal.ofReal (energy (fun i => act (v x i))) ∂μ) ≤
      ENNReal.ofReal (2 * act 0 ^ 2 + 2 * (L : ℝ) ^ 2 * C) := by
  have h₀ : 0 ≤ 2 * act 0 ^ 2 := by positivity
  have h₁ : 0 ≤ 2 * (L : ℝ) ^ 2 := by positivity
  refine (lintegral_mono fun x => ENNReal.ofReal_le_ofReal (energy_act_le hL (v x))).trans ?_
  simp_rw [ENNReal.ofReal_add h₀ (mul_nonneg h₁ (energy_nonneg _)), ENNReal.ofReal_mul h₁]
  rw [lintegral_add_left (by fun_prop), lintegral_const, measure_univ, mul_one,
    lintegral_const_mul _ (by fun_prop), ENNReal.ofReal_add h₀ (mul_nonneg h₁ hC),
    ENNReal.ofReal_mul h₁]
  gcongr

theorem input_linear_energy_le {n : ℕ} (x : Fin 2 → ℝ) :
    (∫⁻ U, ENNReal.ofReal (energy (Ops.linear 1 U x)) ∂Limits.weightLaw n 2) ≤
      ENNReal.ofReal (∑ l, x l ^ 2) := by
  have hm : Measurable (fun U : Input n => Ops.linear 1 U x) := by fun_prop
  rw [lintegral_energy hm]
  simp_rw [matrix_row_lintegral_sq, one_pow, one_mul]
  by_cases hn : n = 0
  · subst n
    simp
  have hnE : (n : ℝ≥0∞) ≠ 0 := by exact_mod_cast hn
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [mul_comm, ENNReal.mul_div_cancel_right hnE (by simp)]

def inputBound (act : ℝ → ℝ) (L : NNReal) (x : Fin 2 → ℝ) :=
  2 * act 0 ^ 2 + 2 * (L : ℝ) ^ 2 * ∑ l, x l ^ 2

theorem input_energy_bound {n : ℕ} {act : ℝ → ℝ} {L : NNReal} (hL : LipschitzWith L act)
    (x : Fin 2 → ℝ) :
    (∫⁻ U, ENNReal.ofReal (energy (fun i => act (Ops.linear 1 U x i))) ∂Limits.weightLaw n 2) ≤
      ENNReal.ofReal (inputBound act L x) :=
  lintegral_energy_act hL (measurable_linear 1 measurable_id measurable_const)
    (Finset.sum_nonneg fun _ _ => sq_nonneg _) (input_linear_energy_le x)

theorem initial_logit_small {N : ℕ} {act : ℝ → ℝ} {L : NNReal} (hL : LipschitzWith L act)
    (x : Fin 2 → ℝ) (e : Fin N) :
    Programs.CvP (moeLaw N) (fun n θ => moeLogit act (1 / (n : ℝ)) θ x e) 0 := by
  have ha := hL.continuous.measurable
  have hm (n : ℕ) : Measurable (fun U : Input n => fun i => act (Ops.linear 1 U x i)) := by fun_prop
  have hlog (n : ℕ) (θ : MoeW N n) :
      moeLogit act (1 / (n : ℝ)) θ x e =
        Ops.linear (1 / (n : ℝ)) (wQ θ) (fun i => act (Ops.linear 1 (wU θ) x i)) e := by
    simp only [moeLogit, moeH, moeH1, Ops.linear_apply, mul_comm (1 / (n : ℝ))]
  apply small_of_sqMoment (C := inputBound act L x)
  · intro n
    simp_rw [hlog]
    fun_prop
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  simp_rw [hlog]
  rw [(router_proj_preserving N n).lintegral_comp (f :=
    fun p => ENNReal.ofReal ((Ops.linear (1 / (n : ℝ)) p.2
      (fun i => act (Ops.linear 1 p.1 x i)) e) ^ 2)) (by fun_prop),
    lintegral_router_square (hm n) e hn]
  rw [ENNReal.ofReal_div_of_pos (by exact_mod_cast hn : (0 : ℝ) < n), ENNReal.ofReal_natCast]
  gcongr
  exact input_energy_bound hL x

theorem input_tight {N : ℕ} {act : ℝ → ℝ} {L : NNReal} (hL : LipschitzWith L act)
    (x : Fin 2 → ℝ) :
    Tight (moeLaw N) (fun n θ => energy (moeH act θ x)) := by
  have ha := hL.continuous.measurable
  apply tight_of_moment (C := inputBound act L x)
  · intro n
    unfold moeH moeH1
    fun_prop
  refine Eventually.of_forall fun n => ?_
  change (∫⁻ θ, ENNReal.ofReal (energy (fun i => act (Ops.linear 1 (wU θ) x i)))
    ∂moeLaw N n) ≤ _
  have hp : MeasurePreserving (@wU N n) (moeLaw N n) (Limits.weightLaw n 2) := by
    unfold moeLaw
    exact measurePreserving_fst
  rw [hp.lintegral_comp (f := fun U => ENNReal.ofReal (energy (fun i => act (Ops.linear 1 U x i))))
    (by fun_prop)]
  exact input_energy_bound hL x

def readout {N n : ℕ} (act : ℝ → ℝ) (θ : MoeW N n) (x : Fin 2 → ℝ) (e : Fin N) :=
  (1 / (n : ℝ)) * ∑ i, wv θ i * moeU act θ x e i

theorem readout_small {N : ℕ} {act : ℝ → ℝ} {L : NNReal} (hL : LipschitzWith L act)
    (x : Fin 2 → ℝ) (e : Fin N) : Programs.CvP (moeLaw N) (fun _ θ => readout act θ x e) 0 := by
  let C := inputBound act L x
  let D := 2 * act 0 ^ 2 + 2 * (L : ℝ) ^ 2 * C
  have hC : 0 ≤ C := by dsimp [C, inputBound]; positivity
  have ha := hL.continuous.measurable
  apply small_of_sqMoment (C := D)
  · intro n
    unfold readout moeU moeH2 moeH moeH1
    fun_prop
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  let h : Input n → Fin n → ℝ := fun U i => act (Ops.linear 1 U x i)
  let a : Input n → Mat n → Fin n → ℝ := fun U W i => act (Ops.linear (1 / Real.sqrt n) W (h U) i)
  let z : Input n → Mat n → Mat n → Fin n → ℝ := fun U W V =>
    Ops.linear (1 / Real.sqrt n) V (a U W)
  change (∫⁻ θ, ENNReal.ofReal (((1 / (n : ℝ)) *
    ∑ i, wv θ i * z (wU θ) (wW θ e) (wW2 θ e) i) ^ 2) ∂moeLaw N n) ≤ _
  rw [(expert_proj_preserving (n := n) e).lintegral_comp (f :=
    fun p => ENNReal.ofReal (((1 / (n : ℝ)) *
      ∑ i, p.2.2.2 i * z p.1 p.2.1 p.2.2.1 i) ^ 2)) (by dsimp [z, a, h]; fun_prop)]
  unfold expertSliceLaw
  rw [lintegral_prod _ (by dsimp [z, a, h]; fun_prop)]
  have hm (U : Input n) :
      Measurable (fun p : Mat n × Mat n × (Fin n → ℝ) =>
        ENNReal.ofReal (((1 / (n : ℝ)) * ∑ i, p.2.2 i * z U p.1 p.2.1 i) ^ 2)) := by
    dsimp [z, a, h]; fun_prop
  have hm' (U : Input n) (W : Mat n) :
      Measurable (fun p : Mat n × (Fin n → ℝ) =>
        ENNReal.ofReal (((1 / (n : ℝ)) * ∑ i, p.2 i * z U W p.1 i) ^ 2)) := by
    dsimp [z, a, h]; fun_prop
  simp_rw [lintegral_prod _ (hm _).aemeasurable, lintegral_prod _ (hm' _ _).aemeasurable, row_lintegral_sq]
  have he (U W V) : (1 / (n : ℝ)) ^ 2 * ∑ i, z U W V i ^ 2 =
      energy (z U W V) * (n : ℝ)⁻¹ := by unfold energy; ring
  have hv (U : Input n) (W : Mat n) :
      Measurable (fun V : Mat n => ENNReal.ofReal (energy (z U W V))) := by
    dsimp [z, a, h]; fun_prop
  have haW (U : Input n) : Measurable (fun W => ENNReal.ofReal (energy (a U W))) := by
    dsimp [a, h]; fun_prop
  have haUW : Measurable (fun p : Input n × Mat n => ENNReal.ofReal (energy (a p.1 p.2))) := by
    dsimp [a, h]; fun_prop
  simp_rw [he, ENNReal.ofReal_mul (energy_nonneg _), ENNReal.ofReal_inv_of_pos hnR, ENNReal.ofReal_natCast,
    lintegral_mul_const _ (hv _ _)]
  have heV (U : Input n) (W : Mat n) :
      (∫⁻ V, ENNReal.ofReal (energy (z U W V)) ∂Limits.weightLaw n n) =
        ENNReal.ofReal (energy (a U W)) := matrix_energy _
  simp_rw [heV, lintegral_mul_const _ (haW _)]
  have hmUW : Measurable (fun U : Input n =>
      ∫⁻ W, ENNReal.ofReal (energy (a U W)) ∂Limits.weightLaw n n) := haUW.lintegral_prod_right'
  rw [lintegral_mul_const _ hmUW, ENNReal.ofReal_div_of_pos hnR, ENNReal.ofReal_natCast, div_eq_mul_inv]
  gcongr
  rw [← lintegral_prod _ haUW.aemeasurable]
  have hh : Measurable h := by dsimp [h]; fun_prop
  apply lintegral_energy_act hL (measurable_linear _ measurable_snd (hh.comp measurable_fst)) hC
  simp only [Function.comp_apply]
  rw [lintegral_linear_energy hh]
  exact input_energy_bound hL x

end TensorEngine.TopKLimit.FirstStepTie
