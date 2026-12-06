import TensorEngine.Proofs.TopKLimit.MoeRouterFirstStepTie.Initial
import TensorEngine.Proofs.TopKLimit.MoeRouterFirstStepTie.Energy

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.TopKLimit.FirstStepTie

/-- Backpropagation at a single member, with its scalar loss/gate coefficient removed. -/
def backward {N n : ℕ} (act dact : ℝ → ℝ) (θ : MoeW N n) (x : Fin 2 → ℝ) (e : Fin N) :
    Fin n → ℝ :=
  Ops.linearT (1 / Real.sqrt n) (wW θ e) fun i =>
    Ops.linearT (1 / Real.sqrt n) (wW2 θ e) (wv θ) i * dact (moeH2 act θ x e i)

@[fun_prop] theorem measurable_linearT {α : Type*} [MeasurableSpace α] {m d : ℕ}
    (k : ℝ) {W : α → Fin m → Fin d → ℝ} {a : α → Fin m → ℝ}
    (hW : Measurable W) (ha : Measurable a) : Measurable (fun x => Ops.linearT k (W x) (a x)) := by
  refine measurable_pi_lambda fun i => ?_
  simp only [Ops.linearT_apply]
  fun_prop

theorem backward_dot {N n : ℕ} (act dact : ℝ → ℝ) (θ : MoeW N n)
    (x : Fin 2 → ℝ) (e : Fin N) (j : Fin n) :
    backward act dact θ x e j =
      (1 / Real.sqrt n) * ∑ i, wv θ i * Ops.linear (1 / Real.sqrt n) (wW2 θ e)
        (fun l => dact (moeH2 act θ x e l) * wW θ e l j) i := by
  simp only [backward, Ops.linearT_apply, Ops.linear_apply]
  simp only [Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

/-- The expected energy of a standard Gaussian column is one at positive width. -/
theorem column_energy {n : ℕ} (j : Fin n) :
    (∫⁻ W, ENNReal.ofReal (energy (fun i => W i j)) ∂Limits.weightLaw n n) = 1 := by
  have hn : n ≠ 0 := Nat.ne_of_gt (Nat.zero_lt_of_lt j.isLt)
  have hnE : (n : ℝ≥0∞) ≠ 0 := by exact_mod_cast hn
  rw [lintegral_energy (by fun_prop)]
  have he (i : Fin n) :
      (∫⁻ W, ENNReal.ofReal (W i j ^ 2) ∂Limits.weightLaw n n) = 1 := by
    change (∫⁻ W : Mat n, ENNReal.ofReal (((fun w : Fin n → ℝ => w j) (W i)) ^ 2)
      ∂Limits.weightLaw n n) = _
    rw [← lintegral_map (f := fun w : Fin n → ℝ => ENNReal.ofReal (w j ^ 2))
      (by fun_prop) (measurable_pi_apply i), Limits.weightLaw, (measurePreserving_eval _ i).map_eq,
      ← lintegral_map (f := fun z : ℝ => ENNReal.ofReal (z ^ 2)) (by fun_prop) (measurable_pi_apply j),
      (measurePreserving_eval _ j).map_eq, gaussian_lintegral_sq]
    norm_num
  simp_rw [he]
  simp [ENNReal.div_self, hnE]

theorem backward_squared_bound {N n : ℕ} {act dact : ℝ → ℝ} (ha : Measurable act)
    (hd : Measurable dact) {C : ℝ} (hC : ∀ t, |dact t| ≤ C)
    (x : Fin 2 → ℝ) (e : Fin N) (j : Fin n) :
    (∫⁻ θ, ENNReal.ofReal (backward act dact θ x e j ^ 2) ∂moeLaw N n) ≤ ENNReal.ofReal (C ^ 2) := by
  let a : Input n → Mat n → Fin n → ℝ := fun U W l =>
    dact (Ops.linear (1 / Real.sqrt n) W (fun i => act (Ops.linear 1 U x i)) l) * W l j
  let z : Input n → Mat n → Mat n → Fin n → ℝ :=
    fun U W V => Ops.linear (1 / Real.sqrt n) V (a U W)
  simp_rw [backward_dot]
  change (∫⁻ θ, ENNReal.ofReal (((1 / Real.sqrt n) *
    ∑ i, wv θ i * z (wU θ) (wW θ e) (wW2 θ e) i) ^ 2) ∂moeLaw N n) ≤ _
  rw [(expert_proj_preserving (n := n) e).lintegral_comp (f :=
    fun p => ENNReal.ofReal (((1 / Real.sqrt n) *
      ∑ i, p.2.2.2 i * z p.1 p.2.1 p.2.2.1 i) ^ 2)) (by dsimp [z, a]; fun_prop)]
  unfold expertLaw
  rw [lintegral_prod _ (by dsimp [z, a]; fun_prop)]
  have hm (U : Input n) :
      Measurable (fun p : Mat n × Mat n × (Fin n → ℝ) =>
        ENNReal.ofReal (((1 / Real.sqrt n) * ∑ i, p.2.2 i * z U p.1 p.2.1 i) ^ 2)) := by
    dsimp [z, a]; fun_prop
  have hm' (U : Input n) (W : Mat n) :
      Measurable (fun p : Mat n × (Fin n → ℝ) =>
        ENNReal.ofReal (((1 / Real.sqrt n) * ∑ i, p.2 i * z U W p.1 i) ^ 2)) := by
    dsimp [z, a]; fun_prop
  simp_rw [lintegral_prod _ (hm _).aemeasurable, lintegral_prod _ (hm' _ _).aemeasurable, row_lintegral_sq]
  have hscale (v : Fin n → ℝ) : (1 / Real.sqrt n) ^ 2 * ∑ i, v i ^ 2 = energy v := by
    simp [energy, div_pow, Real.sq_sqrt (Nat.cast_nonneg n), div_eq_inv_mul]
  simp_rw [hscale, z, matrix_energy]
  calc
    _ ≤ ∫⁻ U : Input n, ∫⁻ W : Mat n, ENNReal.ofReal (C ^ 2 * energy (fun i => W i j))
        ∂Limits.weightLaw n n ∂Limits.weightLaw n 2 := by
      apply lintegral_mono fun U => lintegral_mono fun W => ENNReal.ofReal_le_ofReal ?_
      unfold energy
      rw [← mul_div_assoc, Finset.mul_sum]
      apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
      apply Finset.sum_le_sum
      intro i _
      dsimp [a]
      rw [mul_pow]
      apply mul_le_mul_of_nonneg_right _ (sq_nonneg _)
      rw [← sq_abs (dact _)]
      exact pow_le_pow_left₀ (abs_nonneg _) (hC _) 2
    _ = _ := by
      have hcol : Measurable (fun W : Mat n => ENNReal.ofReal (energy (fun i => W i j))) := by fun_prop
      simp_rw [ENNReal.ofReal_mul (sq_nonneg C), lintegral_const_mul _ hcol, column_energy,
        mul_one, lintegral_const, measure_univ] <;> simp

theorem backward_tight {N : ℕ} {act dact : ℝ → ℝ} (ha : Measurable act)
    (hd : Measurable dact) {C : ℝ} (hC : ∀ t, |dact t| ≤ C) (x : Fin 2 → ℝ) (e : Fin N) :
    Tight (moeLaw N) (fun n θ => rms (backward act dact θ x e)) := by
  have hm (n : ℕ) : Measurable (fun θ : MoeW N n => backward act dact θ x e) := by
    unfold backward moeH2 moeH moeH1
    fun_prop
  apply tight_rms
  apply tight_of_moment (C := C ^ 2) (fun n => measurable_energy.comp (hm n))
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  have hne : (n : ℝ≥0∞) ≠ 0 := by exact_mod_cast hn.ne'
  simp only [Function.comp_apply, abs_of_nonneg (energy_nonneg _)]
  rw [lintegral_energy (hm n)]
  refine (ENNReal.div_le_div_right (Finset.sum_le_sum
    fun j _ => backward_squared_bound ha hd hC x e j) _).trans_eq ?_
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [mul_comm, ENNReal.mul_div_cancel_right hne (by simp)]

end TensorEngine.TopKLimit.FirstStepTie
