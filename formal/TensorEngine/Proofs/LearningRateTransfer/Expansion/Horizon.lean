/- Every horizon t ≤ T: the tanh limit output is L_t(η) = tηyK + O(|η|^{3/2}) (the finite-width expansion on
   `GoodInit 36` carried to the limit), so L_t'(0) = tyK, and for t ≥ 1 the limit and executed argmins on [0, b] stay
   above the explicit radius `horizonRadius y b t`. -/
import TensorEngine.Proofs.LearningRateTransfer.Expansion.Events
import TensorEngine.Proofs.LearningRateTransfer.Expansion.Limit
import TensorEngine.Proofs.LearningRateTransfer.Expansion.Taylor
import TensorEngine.Proofs.LearningRateTransfer.Instance.NonCollapse

open MeasureTheory Set Filter Topology
open TensorEngine.Programs TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.LearningRateTransfer.Expansion

open Instance (K K_bounds OutputWindow)

/-- `|L_t(η) − tηyK| ≤ firstOrderC y 36 t |η|^{3/2} + 20 t (ηy)²` for `|η| ≤ etaOne y t`, at every horizon. -/
theorem limit_taylor_every_horizon (y : ℝ) {T t : ℕ} (ht : t ≤ T) {η : ℝ} (hη : |η| ≤ etaOne y t) :
    |limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t η - t * η * y * K| ≤
      firstOrderC y 36 t * |η| * Real.sqrt |η| + 20 * t * (η * y) ^ 2 := by
  have h := limit_le_of_frequently_good (sgd_limit_netLaw_tanh y η ht) (sgd_limit_netLaw_tanh y η (le_refl 0))
    (sgd_limit_netLaw_tanh y η (le_refl 1)) (fun n => {θ | GoodInit 36 θ}) ⟨1 / 2, by norm_num, goodInit_half⟩ t
    _ fun n θ hθ => sgd_first_order_explicit y (by norm_num) t θ hθ hη
  rw [tanh_limitingOutput_zero, sub_zero, sub_zero] at h
  obtain ⟨a1, a2⟩ := abs_le.mp h
  obtain ⟨b1, b2⟩ := abs_le.mp (Instance.one_step_limit_taylor y η)
  have ht0 : (0 : ℝ) ≤ t := Nat.cast_nonneg t
  rw [abs_le]
  constructor <;> nlinarith [mul_le_mul_of_nonneg_left b1 ht0, mul_le_mul_of_nonneg_left b2 ht0]

/-- The limit output after `t ≤ T` steps has slope `t y K` in the learning rate at zero. -/
theorem limit_hasDerivAt_every_horizon (y : ℝ) {T t : ℕ} (ht : t ≤ T) :
    HasDerivAt (limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t) (t * y * K) 0 := by
  have hr := rad_pos y
  have he : 0 < etaOne y t := by
    unfold etaOne
    positivity
  have hc : Continuous fun η : ℝ => firstOrderC y 36 t * Real.sqrt |η| + 20 * t * y ^ 2 * |η| := by fun_prop
  refine Instance.hasDerivAt_zero_of_remainder (hc.tendsto' 0 0 (by simp)) ?_
  filter_upwards [Metric.ball_mem_nhds (0 : ℝ) he] with η hη
  rw [Metric.mem_ball, dist_zero_right, Real.norm_eq_abs] at hη
  rw [show η * (t * y * K) = t * η * y * K by ring]
  convert limit_taylor_every_horizon y ht hη.le using 1
  rw [mul_pow, ← sq_abs η]
  ring

/-- The window scale at horizon `t`: `min(b, etaOne y t, 1/(120|y|), (t|y| / (6 firstOrderC y 36 t))²)`. -/
def horizonScale (y b : ℝ) (t : ℕ) : ℝ :=
  min b (min (etaOne y t) (min (1 / (120 * |y|)) ((t * |y| / (6 * firstOrderC y 36 t)) ^ 2)))

/-- Explicit non-collapse radius at horizon `t` for target `y` and search window `[0, b]`. -/
def horizonRadius (y b : ℝ) (t : ℕ) : ℝ := horizonScale y b t / 16

/-- At horizon `t ≥ 1`, `L_t/y ∈ [tη/3, 4tη/3]` on `[0, horizonScale y b t]`. -/
theorem horizon_window {y b : ℝ} (hy : y ≠ 0) (hb : 0 < b) {T t : ℕ} (ht : t ≤ T) (h1 : 1 ≤ t) :
    OutputWindow y t (horizonScale y b t) T t := by
  have hy' : 0 < |y| := abs_pos.mpr hy
  have hr := rad_pos y
  have htR : (1 : ℝ) ≤ t := by exact_mod_cast h1
  have htp : (0 : ℝ) < t := by linarith
  have hC : 0 < firstOrderC y 36 t := by
    have : 0 < Real.sqrt (rad y * t) := Real.sqrt_pos.mpr (by positivity)
    unfold firstOrderC expC
    positivity
  have he : 0 < etaOne y t := by
    unfold etaOne
    positivity
  have hE : horizonScale y b t ≤ etaOne y t := (min_le_right _ _).trans (min_le_left _ _)
  have h120 : horizonScale y b t ≤ 1 / (120 * |y|) :=
    (min_le_right _ _).trans ((min_le_right _ _).trans (min_le_left _ _))
  have hsq : horizonScale y b t ≤ (t * |y| / (6 * firstOrderC y 36 t)) ^ 2 :=
    (min_le_right _ _).trans ((min_le_right _ _).trans (min_le_right _ _))
  have htE : t * etaOne y t ≤ 1 / 2 := by
    have : 81 ≤ rad y := by
      unfold rad
      linarith [abs_nonneg y]
    rw [etaOne, mul_one_div, div_le_iff₀ (by positivity)]
    nlinarith
  have hpos : 0 < horizonScale y b t := by
    unfold horizonScale
    positivity
  refine ⟨htp, hpos, (mul_le_mul_of_nonneg_left hE htp.le).trans htE,
    fun η ⟨hη, hηη⟩ => ?_⟩
  have hT := limit_taylor_every_horizon y ht (η := η) ((abs_of_nonneg hη).trans_le (hηη.trans hE))
  rw [abs_of_nonneg hη] at hT
  have hs : Real.sqrt η ≤ t * |y| / (6 * firstOrderC y 36 t) :=
    (Real.sqrt_le_sqrt (hηη.trans hsq)).trans_eq (Real.sqrt_sq (by positivity))
  have e1 : firstOrderC y 36 t * η * Real.sqrt η ≤ t * η * |y| / 6 :=
    calc firstOrderC y 36 t * η * Real.sqrt η ≤ firstOrderC y 36 t * η * (t * |y| / (6 * firstOrderC y 36 t)) := by
          gcongr
      _ = t * η * |y| / 6 := by
          field_simp
  have hηy : η * |y| ≤ 1 / 120 := by
    have := hηη.trans h120
    rw [le_div_iff₀ (by positivity)] at this
    linarith
  have e2 : 20 * t * (η * y) ^ 2 ≤ t * η * |y| / 6 := by
    rw [mul_pow, ← sq_abs y]
    nlinarith [mul_le_mul_of_nonneg_left hηy (by positivity : (0 : ℝ) ≤ 20 * t * η * |y|)]
  have hd : |limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t η / y - t * η * K| ≤
      t * η / 3 := by
    rw [show limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t η / y - t * η * K =
      (limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t η - t * η * y * K) / y by
        field_simp, abs_div, div_le_iff₀ hy']
    linarith
  obtain ⟨hK1, hK2⟩ := K_bounds
  obtain ⟨d1, d2⟩ := abs_le.mp hd
  have htη : 0 ≤ t * η := by positivity
  constructor <;> nlinarith [mul_le_mul_of_nonneg_left hK1 htη, mul_le_mul_of_nonneg_left hK2 htη]

/-- The radius is positive. -/
theorem horizonRadius_pos {y b : ℝ} (hy : y ≠ 0) (hb : 0 < b) {t : ℕ} (h1 : 1 ≤ t) : 0 < horizonRadius y b t :=
  div_pos (horizon_window hy hb le_rfl h1).2.1 (by norm_num)

/-- Loss gap: no learning rate in `[0, horizonRadius y b t]` is within `y² t η₀ / 12` of the loss at
`η₀ = horizonScale y b t ∈ (0, b]`. -/
theorem horizon_loss_gap {y b : ℝ} (hy : y ≠ 0) (hb : 0 < b) {T t : ℕ} (ht : t ≤ T) (h1 : 1 ≤ t) :
    ∀ η ∈ Icc 0 (horizonRadius y b t),
      limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t y (horizonScale y b t) +
        y ^ 2 * (t * horizonScale y b t) / 12 ≤
      limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t y η :=
  Instance.window_loss_gap hy (horizon_window hy hb ht h1)

/-- Every argmin of the horizon-`t` limit loss on `[0, b]` lies above `horizonRadius y b t`. -/
theorem horizon_argmin_noncollapse {y b : ℝ} (hy : y ≠ 0) (hb : 0 < b) {T t : ℕ} (ht : t ≤ T) (h1 : 1 ≤ t) :
    argminSet (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t y) 0 b ⊆
      Ioc (horizonRadius y b t) b :=
  Instance.window_argmin_noncollapse hy (horizon_window hy hb ht h1) (min_le_left _ _)

/-- Executed horizon-`t` optima on `[0, b]` lie above `horizonRadius y b t` with probability tending to one. -/
theorem horizon_executed_noncollapse {y b : ℝ} (hy : y ≠ 0) (hb : 0 < b) {T t : ℕ} (ht : t ≤ T) (h1 : 1 ≤ t)
    (eta : ∀ n, (Idx (tK T + 1) n → ℝ) → ℝ)
    (harg : ∀ n Ws, IsArgminOn (executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2)
      (fun f => f - y) T t y n Ws) 0 b (eta n Ws)) :
    Tendsto (fun n => matsLaw (tK T + 1) n {Ws | eta n Ws ≤ horizonRadius y b t}) atTop (𝓝 0) :=
  Instance.window_executed_noncollapse hy (horizon_window hy hb ht h1) (min_le_left _ _) ht eta harg

end TensorEngine.LearningRateTransfer.Expansion

#print axioms TensorEngine.LearningRateTransfer.Expansion.limit_taylor_every_horizon
#print axioms TensorEngine.LearningRateTransfer.Expansion.limit_hasDerivAt_every_horizon
#print axioms TensorEngine.LearningRateTransfer.Expansion.horizon_loss_gap
#print axioms TensorEngine.LearningRateTransfer.Expansion.horizon_argmin_noncollapse
#print axioms TensorEngine.LearningRateTransfer.Expansion.horizon_executed_noncollapse
