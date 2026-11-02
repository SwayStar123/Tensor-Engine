/- Compact-uniform learning-rate transfer for the executed fixed-T nonlinear GenX network. -/
import TensorEngine.Proofs.LearningRateTransfer.FiniteWidth
import TensorEngine.Proofs.LearningRateTransfer.TrainEquicontinuity
import TensorEngine.Proofs.LearningRateTransfer.Uniform
import TensorEngine.Proofs.LearningRateTransfer.UniformEquicontinuity
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlpLimit

open MeasureTheory Set Filter Topology

noncomputable section

namespace TensorEngine.LearningRateTransfer

open Programs Programs.GenX

section General

variable {act dact dl : ℝ → ℝ} {κ : ℝ} {T t : ℕ}
    (hκ : 0 ≤ κ)
    (ha : ∀ x z, |act x - act z| ≤ κ * |x - z|)
    (hd : ∀ x z, |dact x - dact z| ≤ κ * |x - z|)
    (hl : ∀ x z, |dl x - dl z| ≤ κ * |x - z|)
    (hab : ∀ x, |act x| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ)
    (hl0 : |dl 0| ≤ κ) (ht : t ≤ T)

include hκ ha hd hl hab hdb hl0 ht

/-- The actual output has a global stochastic modulus on every compact interval.
    All simultaneous moment and tail bounds are discharged from Gaussian initialization. -/
theorem executed_probEquicont (a b : ℝ) :
    ProbEquicont (Icc a b) (executedOutput act dact dl T t) := by
  have hbound : ∀ η ∈ Icc a b, |η| ≤ max |a| |b| := by
    intro η hη
    apply abs_le.mpr
    constructor
    · linarith [neg_abs_le a, le_max_left |a| |b|, hη.1]
    · exact hη.2.trans ((le_abs_self b).trans (le_max_right _ _))
  exact probEquicont_of_msEquicont_const
    ((TrainEquicont.tState_regular isCompact_Icc hκ
      ((abs_nonneg a).trans (le_max_left _ _)) ha hd hl hab hdb hl0 hbound t ht).out)

/-- Uniform convergence on any compact learning-rate interval for every fixed
    number of executed updates. There is no pivot, uniform-error, or modulus premise. -/
theorem executed_uniform_output (a b : ℝ) :
    ∀ ε > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ∃ η ∈ Icc a b,
      ε ≤ |executedOutput act dact dl T t n Ws η - limitingOutput act dact dl T t η|})
      atTop (𝓝 0) := by
  exact uniform_of_probEquicont
    (fun _ _ => tExec_out_limit_free ⟨κ, hκ, ha⟩ ⟨κ, hκ, hd⟩ hdb ⟨κ, hκ, hl⟩ ht)
    isCompact_Icc (executed_probEquicont hκ ha hd hl hab hdb hl0 ht a b)

/-- Continuity of the deterministic TP limit is derived from executed-network bounds. -/
theorem limitingOutput_continuousOn (a b : ℝ) :
    ContinuousOn (limitingOutput act dact dl T t) (Icc a b) := by
  exact limit_continuousOn_of_probEquicont
    (fun _ _ => tExec_out_limit_free ⟨κ, hκ, ha⟩ ⟨κ, hκ, hd⟩ hdb ⟨κ, hκ, hl⟩ ht)
    (executed_probEquicont hκ ha hd hl hab hdb hl0 ht a b)

end General

/-- Squared evaluation loss after the specified executed updates. -/
def executedSquaredLoss (act dact dl : ℝ → ℝ) (T t : ℕ) (y : ℝ) (n : ℕ)
    (Ws : Idx (tK T + 1) n → ℝ) (η : ℝ) : ℝ :=
  (executedOutput act dact dl T t n Ws η - y) ^ 2 / 2

def limitingSquaredLoss (act dact dl : ℝ → ℝ) (T t : ℕ) (y η : ℝ) : ℝ :=
  (limitingOutput act dact dl T t η - y) ^ 2 / 2

section Squared

variable {act dact dl : ℝ → ℝ} {κ : ℝ} {T t : ℕ}
    (hκ : 0 ≤ κ)
    (ha : ∀ x z, |act x - act z| ≤ κ * |x - z|)
    (hd : ∀ x z, |dact x - dact z| ≤ κ * |x - z|)
    (hl : ∀ x z, |dl x - dl z| ≤ κ * |x - z|)
    (hab : ∀ x, |act x| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ)
    (hl0 : |dl 0| ≤ κ) (ht : t ≤ T)

include hκ ha hd hl hab hdb hl0 ht

/-- Uniform convergence of the executed squared loss, including squared-loss SGD
    when dl f = f - y and dact is the activation derivative. -/
theorem executed_uniform_squared_loss (y a b : ℝ) :
    ∀ ε > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ∃ η ∈ Icc a b,
      ε ≤ |executedSquaredLoss act dact dl T t y n Ws η - limitingSquaredLoss act dact dl T t y η|})
      atTop (𝓝 0) := by
  have hc := limitingOutput_continuousOn hκ ha hd hl hab hdb hl0 ht a b
  have hu := executed_uniform_output hκ ha hd hl hab hdb hl0 ht a b
  obtain ⟨B, hB⟩ := (isCompact_Icc.image_of_continuousOn
    (hc.sub continuousOn_const).abs).bddAbove
  have hbound : ∀ η ∈ Icc a b, |limitingOutput act dact dl T t η - y| ≤ max 0 B := by
    intro η hη
    exact (hB (mem_image_of_mem _ hη)).trans (le_max_right _ _)
  have hs := uniform_square_loss_of_uniform (matsLaw (tK T + 1))
    (executedOutput act dact dl T t) (limitingOutput act dact dl T t)
    (Icc a b) y (max 0 B) (le_max_left _ _) hbound hu
  intro ε hε
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (hs (2 * ε) (by positivity))
    (fun _ => zero_le) (fun n => measure_mono ?_)
  rintro Ws ⟨η, hη, hbad⟩
  refine ⟨η, hη, ?_⟩
  simp only [executedSquaredLoss, limitingSquaredLoss, ← sub_div, abs_div, abs_two] at hbad
  linarith

/-- Every selected compact minimizer converges to the unique minimizer of the
    limiting loss. The outer-probability conclusion also covers measurable selectors. -/
theorem executed_squared_argmin_transfer (y a b ηStar : ℝ)
    (eta : ∀ n, (Idx (tK T + 1) n → ℝ) → ℝ)
    (hmin : IsArgminOn (limitingSquaredLoss act dact dl T t y) a b ηStar)
    (huniq : ∀ η ∈ Icc a b, limitingSquaredLoss act dact dl T t y η =
      limitingSquaredLoss act dact dl T t y ηStar → η = ηStar)
    (harg : ∀ n Ws, IsArgminOn (executedSquaredLoss act dact dl T t y n Ws) a b (eta n Ws)) :
    ∀ δ > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | δ ≤ |eta n Ws - ηStar|})
      atTop (𝓝 0) := by
  have hc := limitingOutput_continuousOn hκ ha hd hl hab hdb hl0 ht a b
  have hcl : ContinuousOn (limitingSquaredLoss act dact dl T t y) (Icc a b) :=
    ((hc.sub continuousOn_const).pow 2).div_const 2
  exact argmin_converges_of_uniform (matsLaw (tK T + 1))
    (executedSquaredLoss act dact dl T t y) (limitingSquaredLoss act dact dl T t y)
    a b ηStar eta hcl hmin huniq harg
    (executed_uniform_squared_loss hκ ha hd hl hab hdb hl0 ht y a b)

end Squared

lemma abs_dtanh_le_one (x : ℝ) : |1 - Real.tanh x ^ 2| ≤ 1 := by
  rw [abs_of_nonneg (sub_nonneg.mpr (tanh_sq_le_one x))]
  linarith [sq_nonneg (Real.tanh x)]

lemma lip_sub_const (y : ℝ) : Lip fun f : ℝ => f - y := ⟨1, zero_le_one, fun x z => by simp⟩

private lemma tanh_regular (y : ℝ) : ∃ κ : ℝ, 0 ≤ κ ∧
    (∀ x z, |Real.tanh x - Real.tanh z| ≤ κ * |x - z|) ∧
    (∀ x z, |(1 - Real.tanh x ^ 2) - (1 - Real.tanh z ^ 2)| ≤ κ * |x - z|) ∧
    (∀ x z : ℝ, |(x - y) - (z - y)| ≤ κ * |x - z|) ∧
    (∀ x, |Real.tanh x| ≤ κ) ∧ (∀ x, |1 - Real.tanh x ^ 2| ≤ κ) ∧ |(0 : ℝ) - y| ≤ κ := by
  obtain ⟨Ka, hKa, ha⟩ := lip_tanh
  obtain ⟨Kd, _, hd⟩ := lip_dtanh
  let κ := max Ka (max Kd (max 1 |y|))
  have h1 : 1 ≤ κ := (le_max_left 1 |y|).trans ((le_max_right _ _).trans (le_max_right _ _))
  have haκ : Ka ≤ κ := le_max_left _ _
  have hdκ : Kd ≤ κ := (le_max_left _ _).trans (le_max_right _ _)
  refine ⟨κ, hKa.trans haκ, fun x z => (ha x z).trans (mul_le_mul_of_nonneg_right haκ (abs_nonneg _)),
    fun x z => (hd x z).trans (mul_le_mul_of_nonneg_right hdκ (abs_nonneg _)), ?_,
    fun x => (Real.abs_tanh_lt_one x).le.trans h1, fun x => (abs_dtanh_le_one x).trans h1, ?_⟩
  · intro x z
    simp only [sub_sub_sub_cancel_right]
    simpa using mul_le_mul_of_nonneg_right h1 (abs_nonneg (x - z))
  · simpa only [zero_sub, abs_neg] using
      (le_max_right 1 |y|).trans ((le_max_right Kd _).trans (le_max_right Ka _))

/-- Fully instantiated Gaussian tanh network, with its actual derivative and
    squared-loss SGD, for arbitrary fixed T. No regularity hypothesis remains. -/
theorem tanh_uniform_squared_loss (y a b : ℝ) {T t : ℕ} (ht : t ≤ T) :
    ∀ ε > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ∃ η ∈ Icc a b,
      ε ≤ |executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2)
        (fun f => f - y) T t y n Ws η -
        limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t y η|})
      atTop (𝓝 0) := by
  obtain ⟨κ, hκ, ha, hd, hl, hab, hdb, hl0⟩ := tanh_regular y
  exact executed_uniform_squared_loss hκ ha hd hl hab hdb hl0 ht y a b

/-- Fixed-T learning-rate transfer for the executed Gaussian tanh SGD network,
    conditional only on uniqueness and the chosen compact argmins. Instantiated by
    `tanh_one_step_lr_transfer` (`Instance/Transfer.lean`). -/
theorem tanh_argmin_transfer (y a b ηStar : ℝ) {T t : ℕ} (ht : t ≤ T)
    (eta : ∀ n, (Idx (tK T + 1) n → ℝ) → ℝ)
    (hmin : IsArgminOn (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2)
      (fun f => f - y) T t y) a b ηStar)
    (huniq : ∀ η ∈ Icc a b, limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2)
      (fun f => f - y) T t y η = limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2)
      (fun f => f - y) T t y ηStar → η = ηStar)
    (harg : ∀ n Ws, IsArgminOn (executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2)
      (fun f => f - y) T t y n Ws) a b (eta n Ws)) :
    ∀ δ > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | δ ≤ |eta n Ws - ηStar|})
      atTop (𝓝 0) := by
  obtain ⟨κ, hκ, ha, hd, hl, hab, hdb, hl0⟩ := tanh_regular y
  exact executed_squared_argmin_transfer hκ ha hd hl hab hdb hl0 ht y a b ηStar eta hmin huniq harg

/-- The tanh limit loss is continuous on every compact interval. -/
theorem tanh_limitingSquaredLoss_continuousOn (y a b : ℝ) {T t : ℕ} (ht : t ≤ T) :
    ContinuousOn (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t y)
      (Icc a b) := by
  obtain ⟨κ, hκ, ha, hd, hl, hab, hdb, hl0⟩ := tanh_regular y
  exact (((limitingOutput_continuousOn hκ ha hd hl hab hdb hl0 ht a b).sub
    continuousOn_const).pow 2).div_const 2

/-- The tanh limit loss attains its minimum on every compact interval. -/
theorem tanh_argminSet_nonempty (y : ℝ) {a b : ℝ} (hab : a ≤ b) {T t : ℕ} (ht : t ≤ T) :
    (argminSet (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t y)
      a b).Nonempty := by
  obtain ⟨x, hx, hxm⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr hab)
    (tanh_limitingSquaredLoss_continuousOn y a b ht)
  exact ⟨x, hx, fun z hz => hxm hz⟩

/-- The executed tanh network has a compact argmin selector at every width. -/
theorem tanh_executed_argmin_exists (y : ℝ) {a b : ℝ} (hab : a ≤ b) (T t : ℕ) :
    ∃ eta : ∀ n, (Idx (tK T + 1) n → ℝ) → ℝ, ∀ n Ws,
      IsArgminOn (executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y)
        T t y n Ws) a b (eta n Ws) := by
  have h : ∀ n Ws, ∃ η, IsArgminOn (executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2)
      (fun f => f - y) T t y n Ws) a b η := fun n Ws => by
    obtain ⟨η, hη, hm⟩ := tExec_exists_argmin lip_tanh lip_dtanh (lip_sub_const y) T Ws t
      (loss := fun f => (f - y) ^ 2 / 2) (by fun_prop) hab
    exact ⟨η, hη, hm⟩
  exact ⟨fun n Ws => (h n Ws).choose, fun n Ws => (h n Ws).choose_spec⟩

/-- Without uniqueness, every selected compact argmin of the executed tanh network
    approaches the set of minimizers of the limiting loss. -/
theorem tanh_argmin_set_transfer (y a b : ℝ) {T t : ℕ} (ht : t ≤ T)
    (eta : ∀ n, (Idx (tK T + 1) n → ℝ) → ℝ)
    (harg : ∀ n Ws, IsArgminOn (executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2)
      (fun f => f - y) T t y n Ws) a b (eta n Ws)) :
    ∀ δ > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | δ ≤ Metric.infDist (eta n Ws)
      (argminSet (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2)
        (fun f => f - y) T t y) a b)}) atTop (𝓝 0) := by
  exact argmin_set_converges_of_uniform (matsLaw (tK T + 1)) _ _ a b eta
    (tanh_limitingSquaredLoss_continuousOn y a b ht) harg
    (tanh_uniform_squared_loss y a b ht)

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.executed_uniform_output
#print axioms TensorEngine.LearningRateTransfer.executed_uniform_squared_loss
#print axioms TensorEngine.LearningRateTransfer.executed_squared_argmin_transfer
#print axioms TensorEngine.LearningRateTransfer.tanh_uniform_squared_loss
#print axioms TensorEngine.LearningRateTransfer.tanh_argmin_transfer
#print axioms TensorEngine.LearningRateTransfer.tanh_argminSet_nonempty
#print axioms TensorEngine.LearningRateTransfer.tanh_executed_argmin_exists
#print axioms TensorEngine.LearningRateTransfer.tanh_argmin_set_transfer
