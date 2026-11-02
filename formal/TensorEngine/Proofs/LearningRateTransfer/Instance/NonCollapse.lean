/- Argmin non-collapse from an output window (loss gap, limit and executed optima), and its one-step instance: the
   limit's slope at η = 0 and an explicit radius. -/
import TensorEngine.Proofs.LearningRateTransfer.Instance.Transfer

open MeasureTheory Set Filter Topology Metric
open TensorEngine.Programs TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

/-- Quadratic Taylor bound for the one-step limit output at zero. -/
theorem one_step_limit_taylor (y η : ℝ) :
    |limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 η - η * y * K| ≤
      20 * (η * y) ^ 2 := by
  rw [limitingOutput_one_step, F_factor]
  have h := A_lipschitz (η * y) 0 (by norm_num)
  rw [A_zero, sub_zero] at h
  calc |η * y * A (η * y) - η * y * K| = |η * y| * |A (η * y) - K| := by rw [← mul_sub, abs_mul]
    _ ≤ |η * y| * (20 * |η * y|) := by gcongr
    _ = 20 * (η * y) ^ 2 := by rw [← sq_abs (η * y)]; ring

/-- A function with `|f η − η a| ≤ |η| g η` near zero, `g → 0`, has derivative `a` at zero. -/
theorem hasDerivAt_zero_of_remainder {f g : ℝ → ℝ} {a : ℝ} (hg : Tendsto g (𝓝 0) (𝓝 0))
    (hb : ∀ᶠ η in 𝓝 0, |f η - η * a| ≤ |η| * g η) : HasDerivAt f a 0 := by
  have h0 : f 0 = 0 := by simpa using hb.self_of_nhds
  rw [hasDerivAt_iff_isLittleO_nhds_zero, Asymptotics.isLittleO_iff]
  intro c hc
  filter_upwards [hb, hg.eventually (ge_mem_nhds hc)] with η h1 h2
  rw [zero_add, h0, sub_zero, smul_eq_mul, Real.norm_eq_abs, Real.norm_eq_abs, mul_comm c]
  exact h1.trans (mul_le_mul_of_nonneg_left h2 (abs_nonneg η))

/-- The one-step limit output has slope `y * K` in the learning rate at zero, `K` the one-step tangent coefficient. -/
theorem one_step_limit_hasDerivAt (y : ℝ) :
    HasDerivAt (limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1)
      (y * K) 0 := by
  refine hasDerivAt_zero_of_remainder (g := fun η => 20 * y ^ 2 * |η|)
    ((continuous_const.mul continuous_abs).tendsto' 0 0 (by simp)) (Eventually.of_forall fun η => ?_)
  have h := one_step_limit_taylor y η
  rw [← mul_assoc]
  convert h using 1
  rw [mul_pow, ← sq_abs η]
  ring

/-- On `[0, η₀]` the tanh limit output at horizon `(T, t)` satisfies `L/y ∈ [sη/3, 4sη/3]`, with `s η₀ ≤ 1/2`. -/
def OutputWindow (y s η₀ : ℝ) (T t : ℕ) : Prop :=
  0 < s ∧ 0 < η₀ ∧ s * η₀ ≤ 1 / 2 ∧ ∀ η ∈ Icc 0 η₀,
    s * η / 3 ≤ limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t η / y ∧
    limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t η / y ≤ 4 * s * η / 3

section Window

variable {y s η₀ b : ℝ} {T t : ℕ}

/-- Loss gap: in a window, no learning rate in `[0, η₀/16]` is within `y² s η₀ / 12` of the loss at `η₀`. -/
theorem window_loss_gap (hy : y ≠ 0) (hw : OutputWindow y s η₀ T t) :
    ∀ η ∈ Icc 0 (η₀ / 16),
      limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t y η₀ +
        y ^ 2 * (s * η₀) / 12 ≤
      limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t y η := by
  obtain ⟨hs, hpos, h2, hw⟩ := hw
  intro η ⟨hη0, hηc⟩
  obtain ⟨b1, b2⟩ := hw η ⟨hη0, by linarith⟩
  obtain ⟨a1, a2⟩ := hw η₀ ⟨hpos.le, le_rfl⟩
  have key : ∀ x, limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t y x =
      y ^ 2 * (limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t x / y - 1) ^ 2 / 2 := by
    intro x
    unfold limitingSquaredLoss
    field_simp
  rw [key, key]
  set a := limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t η / y
  set g := limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t η₀ / y
  have hsη : s * η ≤ s * η₀ / 16 := by nlinarith
  have hdiff : s * η₀ / 6 ≤ (a - 1) ^ 2 - (g - 1) ^ 2 := by
    have : (a - 1) ^ 2 - (g - 1) ^ 2 = (g - a) * (2 - a - g) := by ring
    rw [this]
    nlinarith
  nlinarith [mul_le_mul_of_nonneg_left hdiff (sq_nonneg y)]

/-- In a window with `η₀ ≤ b`, every argmin of the limit loss on `[0, b]` lies above `η₀ / 16`. -/
theorem window_argmin_noncollapse (hy : y ≠ 0) (hw : OutputWindow y s η₀ T t) (hb : η₀ ≤ b) :
    argminSet (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t y) 0 b ⊆
      Ioc (η₀ / 16) b := by
  intro x ⟨⟨hx0, hxb⟩, hmin⟩
  refine ⟨?_, hxb⟩
  by_contra hle
  have h1 := window_loss_gap hy hw x ⟨hx0, not_lt.mp hle⟩
  have h2 := hmin η₀ ⟨hw.2.1.le, hb⟩
  have : 0 < y ^ 2 * (s * η₀) := by
    have := hw.1
    have := hw.2.1
    positivity
  linarith

/-- In a window with `η₀ ≤ b`, executed optima on `[0, b]` lie above `η₀ / 16` with probability tending to one. -/
theorem window_executed_noncollapse (hy : y ≠ 0) (hw : OutputWindow y s η₀ T t) (hb : η₀ ≤ b) (ht : t ≤ T)
    (eta : ∀ n, (Idx (tK T + 1) n → ℝ) → ℝ)
    (harg : ∀ n Ws, IsArgminOn (executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2)
      (fun f => f - y) T t y n Ws) 0 b (eta n Ws)) :
    Tendsto (fun n => matsLaw (tK T + 1) n {Ws | eta n Ws ≤ η₀ / 16}) atTop (𝓝 0) := by
  have hpos := hw.2.1
  have hε : 0 < y ^ 2 * (s * η₀) / 24 := by
    have := hw.1
    have : 0 < |y| := abs_pos.mpr hy
    positivity
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
    (tanh_uniform_squared_loss y 0 b ht _ hε) (fun _ => zero_le)
    (fun n => measure_mono fun Ws hle => ?_)
  by_contra hno
  simp only [mem_ofPred_eq, not_exists, not_and, not_le] at hno
  obtain ⟨⟨h0, _⟩, hm⟩ := harg n Ws
  have h1 := window_loss_gap hy hw _ ⟨h0, hle⟩
  have h2 := hm η₀ ⟨hpos.le, hb⟩
  have h3 := hno _ ⟨h0, (harg n Ws).1.2⟩
  have h4 := hno η₀ ⟨hpos.le, hb⟩
  rw [abs_lt] at h3 h4
  linarith [h3.1, h3.2, h4.1, h4.2]

end Window

/-- Explicit non-collapse radius for target `y` and search window `[0, b]`. -/
def nonCollapseRadius (y b : ℝ) : ℝ := min b (min (1 / (60 * |y|)) (1 / 2)) / 16

/-- One step: `A ∈ [1/3, 4/3]` on `|ηy| ≤ 1/60`, so `F(ηy)/y = η·A(ηy)` is in a window up to
`min(b, 1/(60|y|), 1/2)`. -/
theorem one_step_window {y b : ℝ} (hy : y ≠ 0) (hb : 0 < b) :
    OutputWindow y 1 (min b (min (1 / (60 * |y|)) (1 / 2))) 1 1 := by
  have hy' : 0 < |y| := abs_pos.mpr hy
  have h60 : min b (min (1 / (60 * |y|)) (1 / 2)) ≤ 1 / (60 * |y|) := (min_le_right _ _).trans (min_le_left _ _)
  have h2 : min b (min (1 / (60 * |y|)) (1 / 2)) ≤ 1 / 2 := (min_le_right _ _).trans (min_le_right _ _)
  refine ⟨one_pos, by positivity, by linarith, fun η ⟨hη, hηη⟩ => ?_⟩
  rw [limitingOutput_one_step, F_factor, show η * y * A (η * y) / y = η * A (η * y) by field_simp]
  have hs : |η * y| ≤ 1 / 60 := by
    rw [abs_mul, abs_of_nonneg hη]
    calc η * |y| ≤ 1 / (60 * |y|) * |y| := mul_le_mul_of_nonneg_right (hηη.trans h60) hy'.le
      _ = 1 / 60 := by field_simp
  have h := A_lipschitz (η * y) 0 (by norm_num)
  rw [A_zero, sub_zero] at h
  obtain ⟨hK1, hK2⟩ := K_bounds
  have := abs_le.mp (h.trans (by linarith : 20 * |η * y| ≤ 1 / 3))
  constructor <;> nlinarith [this.1, this.2]

/-- The radius is positive. -/
theorem nonCollapseRadius_pos {y b : ℝ} (hy : y ≠ 0) (hb : 0 < b) : 0 < nonCollapseRadius y b :=
  div_pos (one_step_window hy hb).2.1 (by norm_num)

/-- Non-collapse: every argmin of the one-step limit loss on `[0, b]` lies above `nonCollapseRadius y b`. -/
theorem one_step_argmin_noncollapse {y b : ℝ} (hy : y ≠ 0) (hb : 0 < b) :
    argminSet (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 y) 0 b ⊆
      Ioc (nonCollapseRadius y b) b :=
  window_argmin_noncollapse hy (one_step_window hy hb) (min_le_left _ _)

/-- Executed one-step optima on `[0, b]` lie above `nonCollapseRadius y b` with probability tending to one. -/
theorem one_step_executed_noncollapse {y b : ℝ} (hy : y ≠ 0) (hb : 0 < b)
    (eta : ∀ n, (Idx (tK 1 + 1) n → ℝ) → ℝ)
    (harg : ∀ n Ws, IsArgminOn (executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2)
      (fun f => f - y) 1 1 y n Ws) 0 b (eta n Ws)) :
    Tendsto (fun n => matsLaw (tK 1 + 1) n {Ws | eta n Ws ≤ nonCollapseRadius y b}) atTop (𝓝 0) :=
  window_executed_noncollapse hy (one_step_window hy hb) (min_le_left _ _) le_rfl eta harg

/-- At small `y > 0` the one-step limit output crosses `y` between learning rates `1/2` and `2`. -/
theorem one_step_sign_change {y : ℝ} (hy : 0 < y) (hy' : y < 1 / 240) :
    (limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 (1 / 2) - y) *
      (limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 2 - y) < 0 := by
  obtain ⟨hK1, hK2⟩ := K_bounds
  have h1 := abs_le.mp (one_step_limit_taylor y (1 / 2))
  have h2 := abs_le.mp (one_step_limit_taylor y 2)
  have e1 : 0 < y / 2 - 5 * y ^ 2 := by nlinarith
  have e2 : 0 < y / 3 - 80 * y ^ 2 := by nlinarith
  have a1 : limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 (1 / 2) - y < 0 := by
    nlinarith [h1.2]
  have a2 : 0 < limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 2 - y := by
    nlinarith [h2.1]
  exact mul_neg_of_neg_of_pos a1 a2

/-- Small targets have a zero-loss learning rate in `[0, 2]`, so every argmin on `[0, b]` solves `x * A (x * y) = 1`. -/
private theorem argmin_solves {y b x : ℝ} (hy : 0 < |y|) (hy' : |y| < 1 / 240) (hb : 2 ≤ b)
    (hx : x ∈ argminSet (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2)
      (fun f => f - y) 1 1 y) 0 b) :
    0 ≤ x ∧ x ≤ b ∧ x * A (x * y) = 1 := by
  obtain ⟨⟨hx0, hxb⟩, hmin⟩ := hx
  have hA : ∀ s, |A s - K| ≤ 20 * |s| := fun s => by
    simpa [A_zero] using A_lipschitz s 0 (by norm_num)
  have hy0 : y ≠ 0 := abs_pos.mp hy
  have hAc : ContinuousOn A (Icc (-(1 / 8)) (1 / 8)) :=
    (LipschitzOnWith.of_dist_le_mul (K := 20) fun s _ t ht => by
      simpa [Real.dist_eq, abs_sub_comm] using A_lipschitz s t (abs_le.mpr ⟨ht.1, ht.2⟩)).continuousOn
  have hg : ContinuousOn (fun η => η * A (η * y)) (Icc 0 2) := by
    refine continuousOn_id.mul (hAc.comp (continuousOn_id.mul continuousOn_const) fun η hη => ?_)
    have : |η * y| ≤ 1 / 8 := by
      rw [abs_mul, abs_of_nonneg hη.1]
      nlinarith [hη.2, abs_nonneg y]
    exact abs_le.mp this
  have hout : ∀ η, limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 η / y =
      η * A (η * y) := fun η => by
    rw [limitingOutput_one_step, F_factor]
    field_simp
  obtain ⟨hK1, hK2⟩ := K_bounds
  have h2 : 1 ≤ 2 * A (2 * y) := by
    have := (abs_le.mp (hA (2 * y))).1
    rw [abs_mul, abs_two] at this
    nlinarith
  obtain ⟨η₁, hη₁, he⟩ := intermediate_value_Icc (by norm_num : (0 : ℝ) ≤ 2) hg
    (show (1 : ℝ) ∈ Icc _ _ from ⟨by simp, by simpa [hout] using h2⟩)
  have hl := hmin η₁ ⟨hη₁.1, hη₁.2.trans hb⟩
  have h1 : limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 η₁ = y := by
    rw [← div_eq_one_iff_eq hy0, hout]
    exact he
  have hz : limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 y η₁ = 0 := by
    simp [limitingSquaredLoss, h1]
  have hnn : 0 ≤ limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 y x := by
    exact div_nonneg (sq_nonneg _) zero_le_two
  have hx1 : limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 y x = 0 :=
    le_antisymm (hl.trans hz.le) hnn
  refine ⟨hx0, hxb, ?_⟩
  have hsq : (limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 x - y) ^ 2 = 0 := by
    unfold limitingSquaredLoss at hx1
    linarith
  have : limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 x = y :=
    sub_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp hsq)
  rw [← hout, this, div_self hy0]

/-- For `0 < |y| < 1/240` and `2 ≤ b`, every argmin on `[0, b]` is at least `1 / (K + 40 |y|)`. -/
theorem one_step_argmin_near_inverse_K_lower {y b : ℝ} (hy : 0 < |y|) (hy' : |y| < 1 / 240) (hb : 2 ≤ b) :
    argminSet (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 y) 0 b ⊆
      Ici (1 / (K + 40 * |y|)) := by
  intro x hx
  obtain ⟨hx0, hxb, hxA⟩ := argmin_solves hy hy' hb hx
  obtain ⟨hK1, hK2⟩ := K_bounds
  have hA : |A (x * y) - K| ≤ 20 * |x * y| := by
    simpa [A_zero] using A_lipschitz (x * y) 0 (by norm_num)
  rw [abs_mul, abs_of_nonneg hx0] at hA
  have hup := (abs_le.mp hA).2
  rw [mem_Ici, div_le_iff₀ (by positivity)]
  by_cases h2 : x ≤ 2
  · nlinarith [mul_le_mul_of_nonneg_left hup hx0, mul_nonneg hx0 hy.le]
  · nlinarith

/-- For `0 < |y| < 1/240` and `2 ≤ b ≤ 3`, every argmin on `[0, b]` lies in `[1 / (K + 40 |y|), 1 / (K - 60 |y|)]`,
so the optimum is `1 / K` up to a factor `1 ± O(|y|)`. -/
theorem one_step_argmin_near_inverse_K {y b : ℝ} (hy : 0 < |y|) (hy' : |y| < 1 / 240) (hb : 2 ≤ b)
    (hb3 : b ≤ 3) :
    argminSet (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 y) 0 b ⊆
      Icc (1 / (K + 40 * |y|)) (1 / (K - 60 * |y|)) := by
  intro x hx
  refine ⟨one_step_argmin_near_inverse_K_lower hy hy' hb hx, ?_⟩
  obtain ⟨hx0, hxb, hxA⟩ := argmin_solves hy hy' hb hx
  obtain ⟨hK1, hK2⟩ := K_bounds
  have hA : |A (x * y) - K| ≤ 20 * |x * y| := by
    simpa [A_zero] using A_lipschitz (x * y) 0 (by norm_num)
  rw [abs_mul, abs_of_nonneg hx0] at hA
  have hlo := (abs_le.mp hA).1
  have hpos : 0 < K - 60 * |y| := by linarith
  rw [le_div_iff₀ hpos]
  nlinarith [mul_le_mul_of_nonneg_left hlo hx0, mul_nonneg hx0 hy.le, mul_nonneg (sub_nonneg.mpr (hxb.trans hb3)) hy.le,
    mul_nonneg hx0 (mul_nonneg hx0 hy.le)]

end TensorEngine.LearningRateTransfer.Instance

#print axioms TensorEngine.LearningRateTransfer.Instance.one_step_limit_hasDerivAt
#print axioms TensorEngine.LearningRateTransfer.Instance.window_executed_noncollapse
#print axioms TensorEngine.LearningRateTransfer.Instance.one_step_argmin_noncollapse
#print axioms TensorEngine.LearningRateTransfer.Instance.one_step_executed_noncollapse
#print axioms TensorEngine.LearningRateTransfer.Instance.one_step_sign_change
#print axioms TensorEngine.LearningRateTransfer.Instance.one_step_argmin_near_inverse_K_lower
#print axioms TensorEngine.LearningRateTransfer.Instance.one_step_argmin_near_inverse_K
