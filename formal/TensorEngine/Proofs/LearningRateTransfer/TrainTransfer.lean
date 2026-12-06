/- Compact-uniform learning-rate transfer for the executed fixed-T nonlinear GenX network. -/
import TensorEngine.Proofs.LearningRateTransfer.FilterEquicontinuity
import TensorEngine.Proofs.LearningRateTransfer.RandomLrTrain
import TensorEngine.Proofs.LearningRateTransfer.Uniform
import TensorEngine.Proofs.LearningRateTransfer.UniformEquicontinuity
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlpLimit

open MeasureTheory Set Filter Topology

noncomputable section

namespace TensorEngine.LearningRateTransfer

open Programs Programs.GenX

private theorem uniform_half_square {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) (F : ∀ n, Ω n → ℝ → ℝ) (f : ℝ → ℝ) {I : Set ℝ}
    (hI : IsCompact I) (hc : ContinuousOn f I) (y : ℝ)
    (hu : ∀ ε > 0, Tendsto (fun n => μ n {Ws | ∃ η ∈ I, ε ≤ |F n Ws η - f η|}) atTop (𝓝 0)) :
    ∀ ε > 0, Tendsto (fun n => μ n {Ws | ∃ η ∈ I,
      ε ≤ |(F n Ws η - y) ^ 2 / 2 - (f η - y) ^ 2 / 2|}) atTop (𝓝 0) := by
  obtain ⟨B, hB⟩ := (hI.image_of_continuousOn (hc.sub continuousOn_const).abs).bddAbove
  have hb (η : ℝ) (hη : η ∈ I) : |f η - y| ≤ max 0 B :=
    (hB (mem_image_of_mem _ hη)).trans (le_max_right _ _)
  have hs := uniform_square_loss_of_uniform μ F f I y (max 0 B) (le_max_left _ _) hb hu
  intro ε hε
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (hs (2 * ε) (by positivity))
    (fun _ => zero_le) (fun n => measure_mono ?_)
  rintro Ws ⟨η, hη, hbad⟩
  refine ⟨η, hη, ?_⟩
  simp only [← sub_div, abs_div, abs_two] at hbad
  linarith

section FilterTransfer

variable {act dact dl : ℝ → ℝ} {B : ℝ} {T t : ℕ} {I : Set ℝ}
    (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl) (ht : t ≤ T)
    (U W V : ℝ → LinearFilter)

include ha hd hB hl ht in
/-- Fixed-horizon coefficient families with a common stochastic modulus transfer uniformly on compact sets. -/
theorem filter_uniform_output_of_modulus (hI : IsCompact I)
    (hmod : ProbEquicont I (filterOutput act dact dl T t U W V)) :
    ∀ ε > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ∃ η ∈ I,
      ε ≤ |filterOutput act dact dl T t U W V n Ws η - filterLimit act dact dl T t U W V η|})
      atTop (𝓝 0) :=
  uniform_of_probEquicont (fun η _ => filterState_out_limit_free ha hd hB hl (U η) (W η) (V η) ht) hI hmod

include ha hd hB hl ht in
/-- A common stochastic modulus also gives continuity of the limiting output. -/
theorem filterLimit_continuousOn (hmod : ProbEquicont I (filterOutput act dact dl T t U W V)) :
    ContinuousOn (filterLimit act dact dl T t U W V) I :=
  limit_continuousOn_of_probEquicont
    (fun η _ => filterState_out_limit_free ha hd hB hl (U η) (W η) (V η) ht) hmod

end FilterTransfer

section FilterModulus

variable {act dact dl : ℝ → ℝ} {κ : ℝ} {T t : ℕ} {I : Set ℝ}
    (hκ : 0 ≤ κ)
    (ha : ∀ x z, |act x - act z| ≤ κ * |x - z|)
    (hd : ∀ x z, |dact x - dact z| ≤ κ * |x - z|)
    (hl : ∀ x z, |dl x - dl z| ≤ κ * |x - z|)
    (hab : ∀ x, |act x| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ)
    (ht : t ≤ T) (U W V : ℝ → LinearFilter)
    (hU : ∀ η, LinearFilter.ContinuousAt U η) (hW : ∀ η, LinearFilter.ContinuousAt W η)
    (hV : ∀ η, LinearFilter.ContinuousAt V η)

include hκ ha hd hl hab hdb ht hU hW hV

/-- Continuity of the filter coefficients suffices for a compact stochastic modulus. -/
theorem filter_probEquicont (hI : IsCompact I) :
    ProbEquicont I (filterOutput act dact dl T t U W V) :=
  probEquicont_of_msEquicont_const
    ((FilterEquicont.regular U W V hI hκ ha hd hl hab hdb hU hW hV t ht).out.equicont)

/-- Uniform output convergence for continuous families of linear history maps. -/
theorem filter_uniform_output (hI : IsCompact I) :
    ∀ ε > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ∃ η ∈ I,
      ε ≤ |filterOutput act dact dl T t U W V n Ws η - filterLimit act dact dl T t U W V η|})
      atTop (𝓝 0) :=
  filter_uniform_output_of_modulus ⟨κ, hκ, ha⟩ ⟨κ, hκ, hd⟩ hdb ⟨κ, hκ, hl⟩ ht U W V hI
    (filter_probEquicont hκ ha hd hl hab hdb ht U W V hU hW hV hI)

/-- Compact squared-loss argmins approach the limit argmin set for any continuous filter family. -/
theorem filter_squared_argmin_set_transfer (y a b : ℝ)
    (eta : ∀ n, (Idx (tK T + 1) n → ℝ) → ℝ)
    (harg : ∀ n Ws, IsArgminOn
      (fun η => (filterOutput act dact dl T t U W V n Ws η - y) ^ 2 / 2) a b (eta n Ws)) :
    ∀ δ > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | δ ≤ Metric.infDist (eta n Ws)
      (argminSet (fun η => (filterLimit act dact dl T t U W V η - y) ^ 2 / 2) a b)})
      atTop (𝓝 0) := by
  have hc := filterLimit_continuousOn ⟨κ, hκ, ha⟩ ⟨κ, hκ, hd⟩ hdb ⟨κ, hκ, hl⟩ ht U W V
    (filter_probEquicont hκ ha hd hl hab hdb ht U W V hU hW hV (isCompact_Icc (a := a) (b := b)))
  have hu := filter_uniform_output hκ ha hd hl hab hdb ht U W V hU hW hV (isCompact_Icc (a := a) (b := b))
  exact argmin_set_converges_of_uniform (matsLaw (tK T + 1)) _ _ a b eta
    (((hc.sub continuousOn_const).pow 2).div_const 2) harg
    (uniform_half_square (matsLaw (tK T + 1)) _ _ isCompact_Icc hc y hu)

end FilterModulus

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
  simpa only [filterOutput_sgd ht] using filter_probEquicont hκ ha hd hl hab hdb ht
    LinearFilter.sgd LinearFilter.sgd LinearFilter.sgd LinearFilter.sgd_continuousAt LinearFilter.sgd_continuousAt LinearFilter.sgd_continuousAt
    (isCompact_Icc (a := a) (b := b))

/-- Uniform convergence on any compact learning-rate interval for every fixed
    number of executed updates. There is no pivot, uniform-error, or modulus premise. -/
theorem executed_uniform_output (a b : ℝ) :
    ∀ ε > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ∃ η ∈ Icc a b,
      ε ≤ |executedOutput act dact dl T t n Ws η - limitingOutput act dact dl T t η|})
      atTop (𝓝 0) := by
  simpa only [filterOutput_sgd ht, filterLimit_sgd] using filter_uniform_output hκ ha hd hl hab hdb ht
    LinearFilter.sgd LinearFilter.sgd LinearFilter.sgd LinearFilter.sgd_continuousAt LinearFilter.sgd_continuousAt LinearFilter.sgd_continuousAt
    (isCompact_Icc (a := a) (b := b))

/-- Continuity of the deterministic TP limit is derived from executed-network bounds. -/
theorem limitingOutput_continuousOn (a b : ℝ) :
    ContinuousOn (limitingOutput act dact dl T t) (Icc a b) := by
  have hm := executed_probEquicont hκ ha hd hl hab hdb hl0 ht a b
  rw [← filterOutput_sgd ht] at hm
  simpa only [filterLimit_sgd] using filterLimit_continuousOn ⟨κ, hκ, ha⟩ ⟨κ, hκ, hd⟩ hdb ⟨κ, hκ, hl⟩ ht
    LinearFilter.sgd LinearFilter.sgd LinearFilter.sgd hm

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

/-- The limit loss is continuous on every compact learning-rate interval. -/
theorem limitingSquaredLoss_continuousOn (y a b : ℝ) :
    ContinuousOn (limitingSquaredLoss act dact dl T t y) (Icc a b) :=
  (((limitingOutput_continuousOn hκ ha hd hl hab hdb hl0 ht a b).sub
    continuousOn_const).pow 2).div_const 2

/-- Uniform convergence of the executed squared loss, including squared-loss SGD
    when dl f = f - y and dact is the activation derivative. -/
theorem executed_uniform_squared_loss (y a b : ℝ) :
    ∀ ε > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ∃ η ∈ Icc a b,
      ε ≤ |executedSquaredLoss act dact dl T t y n Ws η - limitingSquaredLoss act dact dl T t y η|})
      atTop (𝓝 0) := by
  exact uniform_half_square (matsLaw (tK T + 1)) _ _ isCompact_Icc
    (limitingOutput_continuousOn hκ ha hd hl hab hdb hl0 ht a b) y
    (executed_uniform_output hκ ha hd hl hab hdb hl0 ht a b)

/-- Every selected compact minimizer converges to the unique minimizer of the
    limiting loss. The outer-probability conclusion also covers measurable selectors. -/
theorem executed_squared_argmin_transfer (y a b ηStar : ℝ)
    (eta : ∀ n, (Idx (tK T + 1) n → ℝ) → ℝ)
    (hmin : IsArgminOn (limitingSquaredLoss act dact dl T t y) a b ηStar)
    (huniq : ∀ η ∈ Icc a b, limitingSquaredLoss act dact dl T t y η =
      limitingSquaredLoss act dact dl T t y ηStar → η = ηStar)
    (harg : ∀ n Ws, IsArgminOn (executedSquaredLoss act dact dl T t y n Ws) a b (eta n Ws)) :
    ∀ δ > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | δ ≤ |eta n Ws - ηStar|})
      atTop (𝓝 0) :=
  argmin_converges_of_uniform (matsLaw (tK T + 1))
    (executedSquaredLoss act dact dl T t y) (limitingSquaredLoss act dact dl T t y)
    a b ηStar eta (limitingSquaredLoss_continuousOn hκ ha hd hl hab hdb hl0 ht y a b) hmin huniq harg
    (executed_uniform_squared_loss hκ ha hd hl hab hdb hl0 ht y a b)

/-- Without uniqueness, executed minimizers approach the limit argmin set. -/
theorem executed_squared_argmin_set_transfer (y a b : ℝ)
    (eta : ∀ n, (Idx (tK T + 1) n → ℝ) → ℝ)
    (harg : ∀ n Ws, IsArgminOn (executedSquaredLoss act dact dl T t y n Ws) a b (eta n Ws)) :
    ∀ δ > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | δ ≤ Metric.infDist (eta n Ws)
      (argminSet (limitingSquaredLoss act dact dl T t y) a b)}) atTop (𝓝 0) := by
  unfold executedSquaredLoss at harg
  unfold limitingSquaredLoss
  have h := filter_squared_argmin_set_transfer hκ ha hd hl hab hdb ht
    LinearFilter.sgd LinearFilter.sgd LinearFilter.sgd LinearFilter.sgd_continuousAt LinearFilter.sgd_continuousAt LinearFilter.sgd_continuousAt
    y a b eta (by simpa only [filterOutput_sgd ht] using harg)
  simpa only [filterLimit_sgd] using h

end Squared

/-- Choose a common constant for the compact-uniform estimates. -/
lemma exists_uniform_constants {act dact dl : ℝ → ℝ}
    (ha : Lip act) (hd : Lip dact) (hl : Lip dl)
    (hab : ∃ A, ∀ x, |act x| ≤ A) (hdb : ∃ B, ∀ x, |dact x| ≤ B) :
    ∃ κ : ℝ, 0 ≤ κ ∧
      (∀ x z, |act x - act z| ≤ κ * |x - z|) ∧
      (∀ x z, |dact x - dact z| ≤ κ * |x - z|) ∧
      (∀ x z, |dl x - dl z| ≤ κ * |x - z|) ∧
      (∀ x, |act x| ≤ κ) ∧ (∀ x, |dact x| ≤ κ) ∧ |dl 0| ≤ κ := by
  obtain ⟨Ka, hKa, ha⟩ := ha
  obtain ⟨Kd, -, hd⟩ := hd
  obtain ⟨Kl, -, hl⟩ := hl
  obtain ⟨A, hab⟩ := hab
  obtain ⟨B, hdb⟩ := hdb
  let κ := max Ka (max Kd (max Kl (max A (max B |dl 0|))))
  have hak : Ka ≤ κ := by simp [κ]
  have hdk : Kd ≤ κ := by simp [κ, le_max_iff]
  have hlk : Kl ≤ κ := by simp [κ, le_max_iff]
  have weaken (K : ℝ) (hK : K ≤ κ) (f : ℝ → ℝ)
      (hf : ∀ x z, |f x - f z| ≤ K * |x - z|) (x z : ℝ) :
      |f x - f z| ≤ κ * |x - z| :=
    (hf x z).trans (mul_le_mul_of_nonneg_right hK (abs_nonneg _))
  exact ⟨κ, hKa.trans hak, weaken Ka hak act ha, weaken Kd hdk dact hd, weaken Kl hlk dl hl,
    fun x => (hab x).trans (by simp [κ, le_max_iff]),
    fun x => (hdb x).trans (by simp [κ, le_max_iff]), by simp [κ, le_max_iff]⟩

/-- The compact-uniform theorem applies to heavy ball with decoupled weight decay. -/
theorem heavyBall_uniform_output {act dact dl : ℝ → ℝ} {T t : ℕ} (ht : t ≤ T)
    (ha : Lip act) (hd : Lip dact) (hl : Lip dl)
    (hab : ∃ A, ∀ x, |act x| ≤ A) (hdb : ∃ B, ∀ x, |dact x| ≤ B)
    (β wd : ℝ) {I : Set ℝ} (hI : IsCompact I) :
    let L := fun η => LinearFilter.heavyBall η β wd
    ∀ ε > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ∃ η ∈ I,
      ε ≤ |filterOutput act dact dl T t L L L n Ws η - filterLimit act dact dl T t L L L η|})
      atTop (𝓝 0) := by
  obtain ⟨κ, hκ, ha', hd', hl', hab', hdb', _⟩ := exists_uniform_constants ha hd hl hab hdb
  exact filter_uniform_output hκ ha' hd' hl' hab' hdb' ht _ _ _
    (LinearFilter.heavyBall_continuousAt β wd) (LinearFilter.heavyBall_continuousAt β wd)
    (LinearFilter.heavyBall_continuousAt β wd) hI

/-- Common regularity constant for the tanh instance. -/
lemma tanh_regular (y : ℝ) : ∃ κ : ℝ, 0 ≤ κ ∧
    (∀ x z, |Real.tanh x - Real.tanh z| ≤ κ * |x - z|) ∧
    (∀ x z, |(1 - Real.tanh x ^ 2) - (1 - Real.tanh z ^ 2)| ≤ κ * |x - z|) ∧
    (∀ x z : ℝ, |(x - y) - (z - y)| ≤ κ * |x - z|) ∧
    (∀ x, |Real.tanh x| ≤ κ) ∧ (∀ x, |1 - Real.tanh x ^ 2| ≤ κ) ∧ |(0 : ℝ) - y| ≤ κ :=
  exists_uniform_constants lip_tanh lip_dtanh (lip_sub y)
    ⟨1, fun x => (Real.abs_tanh_lt_one x).le⟩ ⟨1, abs_dtanh_le_one⟩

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

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.executed_uniform_output
#print axioms TensorEngine.LearningRateTransfer.executed_uniform_squared_loss
#print axioms TensorEngine.LearningRateTransfer.executed_squared_argmin_transfer
#print axioms TensorEngine.LearningRateTransfer.executed_squared_argmin_set_transfer
#print axioms TensorEngine.LearningRateTransfer.tanh_uniform_squared_loss
#print axioms TensorEngine.LearningRateTransfer.tanh_argmin_transfer

#print axioms TensorEngine.LearningRateTransfer.filter_squared_argmin_set_transfer
#print axioms TensorEngine.LearningRateTransfer.heavyBall_uniform_output
