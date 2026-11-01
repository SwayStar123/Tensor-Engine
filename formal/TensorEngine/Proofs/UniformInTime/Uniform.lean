import TensorEngine.Proofs.UniformInTime.Event
import TensorEngine.Proofs.UniformInTime.OrderOneEvent
import TensorEngine.Proofs.UniformInTime.OrderOneGlobal

/-! The engine's high-probability initialization event reduces uniform execution to its fixed-time limit. -/

open MeasureTheory ProbabilityTheory Filter TensorEngine.Programs TensorEngine.Programs.GenX
open scoped Topology BigOperators Matrix.Norms.L2Operator

namespace TensorEngine.UniformInTime.Tanh

noncomputable section

/-- The five initialization components hold simultaneously with probability tending to one. -/
theorem event_bad_tendsto :
    Tendsto (fun n => weightsLaw n {w | ¬ Event (coordinates w)}) atTop (𝓝 0) := by
  have hb (n : ℕ) : weightsLaw n {w | ¬ Event (coordinates w)} ≤
      weightsLaw n {w | ¬ ‖A (coordinates w)‖ ≤ 8} +
      weightsLaw n {w | ¬ norm₄ (a (coordinates w)) ≤ 2} +
      weightsLaw n {w | ¬ norm₄ (b (coordinates w)) ≤ 16} +
      weightsLaw n {w | ¬ (2 ^ 14 : ℝ)⁻¹ ≤ norm₂ (z (coordinates w)) ^ 2} +
      weightsLaw n {w | ¬ |out (coordinates w)| ≤ (2 ^ 79 : ℝ)⁻¹} := by
    let E₁ : Set (Weights n) := {w | ¬ ‖A (coordinates w)‖ ≤ 8}
    let E₂ : Set (Weights n) := {w | ¬ norm₄ (a (coordinates w)) ≤ 2}
    let E₃ : Set (Weights n) := {w | ¬ norm₄ (b (coordinates w)) ≤ 16}
    let E₄ : Set (Weights n) := {w | ¬ (2 ^ 14 : ℝ)⁻¹ ≤ norm₂ (z (coordinates w)) ^ 2}
    let E₅ : Set (Weights n) := {w | ¬ |out (coordinates w)| ≤ (2 ^ 79 : ℝ)⁻¹}
    have hsub : {w | ¬ Event (coordinates w)} ⊆ (((E₁ ∪ E₂) ∪ E₃) ∪ E₄) ∪ E₅ := by
      intro w hw
      by_contra hh
      simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_not, E₁, E₂, E₃, E₄, E₅] at hh
      exact hw ⟨hh.1.1.1.1, hh.1.1.1.2, hh.1.1.2, hh.1.2, hh.2⟩
    calc
      _ ≤ weightsLaw n ((((E₁ ∪ E₂) ∪ E₃) ∪ E₄) ∪ E₅) := measure_mono hsub
      _ ≤ weightsLaw n (((E₁ ∪ E₂) ∪ E₃) ∪ E₄) + weightsLaw n E₅ := measure_union_le _ _
      _ ≤ (weightsLaw n ((E₁ ∪ E₂) ∪ E₃) + weightsLaw n E₄) + weightsLaw n E₅ :=
        add_le_add (measure_union_le _ _) le_rfl
      _ ≤ ((weightsLaw n (E₁ ∪ E₂) + weightsLaw n E₃) + weightsLaw n E₄) + weightsLaw n E₅ :=
        add_le_add (add_le_add (measure_union_le _ _) le_rfl) le_rfl
      _ ≤ _ := add_le_add (add_le_add (add_le_add (measure_union_le _ _) le_rfl) le_rfl) le_rfl
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
    (by simpa using (((operator_bad_tendsto.add readout_bad_tendsto).add backward_bad_tendsto).add
      feature_bad_tendsto).add (output_bad_tendsto (by positivity))) (fun _ => zero_le) hb

/-- For 0 < η ≤ 1/784, |y| ≤ 2⁻⁷⁹, fixed-time limits give executed output uniform-in-time convergence in probability. -/
theorem uniform_in_time_of_fixed_time (η y : ℝ)
    (hη : 0 < η) (hstep : η ≤ 1 / 784) (hy : |y| ≤ (2 ^ 79 : ℝ)⁻¹)
    (hfix : ∀ t : ℕ, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (tK t + 1) n {Ws | ε ≤
      |netOut Real.tanh (tState Real.tanh D (fun f => f - y) η t Ws t).2.1
        (tState Real.tanh D (fun f => f - y) η t Ws t).1
        (tState Real.tanh D (fun f => f - y) η t Ws t).2.2 ![1, 0]
      - ∫ ξ, tPsi Real.tanh D (fun f => f - y) η t (outIdx t t)
          (fun c : Fin (outIdx t t) => pg
            (thetaStarG (tMat t) (tTr t) (fun _ => 1) (tPhi Real.tanh D (fun f => f - y) η t)
              (tPsi Real.tanh D (fun f => f - y) η t) (tK t) (outIdx t t)) 4 c c)
          (zG (tMat t) (tTr t) (fun _ => 1) (tPhi Real.tanh D (fun f => f - y) η t)
            (outIdx t t) (thetaStarG (tMat t) (tTr t) (fun _ => 1)
              (tPhi Real.tanh D (fun f => f - y) η t)
              (tPsi Real.tanh D (fun f => f - y) η t) (tK t) (outIdx t t)) ξ)
          ∂(stdPi (outIdx t t))|}) atTop (𝓝 0)) :
    ∀ ε > 0, Tendsto (fun n => weightsLaw n {w | ∃ t, ε ≤
      |netOut Real.tanh (run η y w t).W (run η y w t).U (run η y w t).v input -
        fixedLimit η y t|}) atTop (𝓝 0) := by
  have hq : 0 ≤ 1 - η * kernel ∧ 1 - η * kernel < 1 := by
    norm_num [kernel] at *
    constructor <;> linarith
  have hE : Tendsto (fun n => weightsLaw n {w | 0 < n ∧ Event (coordinates w)}ᶜ) atTop (𝓝 0) := by
    apply event_bad_tendsto.congr'
    filter_upwards [eventually_gt_atTop 0] with n hn
    congr 1
    ext w
    simp [hn]
  exact all_time_from_fixed_time weightsLaw
    (fun t _n w => netOut Real.tanh (run η y w t).W (run η y w t).U (run η y w t).v input)
    (fixedLimit η y) (fun n => {w | 0 < n ∧ Event (coordinates w)}) y (2 ^ 78 : ℝ)⁻¹
    (1 - η * kernel) hq (fun t => fixed_time_transport η y t (hfix t)) hE
    (fun _n w hw => (deterministic_residual hw.1 w hw.2 η y hη hstep hy).2)

set_option exponentiation.threshold 2048 in
/-- For 0 < η ≤ 2⁻⁹⁶⁰ and |y| ≤ 1, fixed-time limits imply uniform-in-time convergence in probability. -/
theorem uniform_in_time_order_one_of_fixed_time (η y : ℝ)
    (hη : 0 < η) (hstep : η ≤ (2 ^ 960 : ℝ)⁻¹) (hy : |y| ≤ 1)
    (hfix : ∀ t : ℕ, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (tK t + 1) n {Ws | ε ≤
      |netOut Real.tanh (tState Real.tanh D (fun f => f - y) η t Ws t).2.1
        (tState Real.tanh D (fun f => f - y) η t Ws t).1
        (tState Real.tanh D (fun f => f - y) η t Ws t).2.2 ![1, 0]
      - ∫ ξ, tPsi Real.tanh D (fun f => f - y) η t (outIdx t t)
          (fun c : Fin (outIdx t t) => pg
            (thetaStarG (tMat t) (tTr t) (fun _ => 1) (tPhi Real.tanh D (fun f => f - y) η t)
              (tPsi Real.tanh D (fun f => f - y) η t) (tK t) (outIdx t t)) 4 c c)
          (zG (tMat t) (tTr t) (fun _ => 1) (tPhi Real.tanh D (fun f => f - y) η t)
            (outIdx t t) (thetaStarG (tMat t) (tTr t) (fun _ => 1)
              (tPhi Real.tanh D (fun f => f - y) η t)
              (tPsi Real.tanh D (fun f => f - y) η t) (tK t) (outIdx t t)) ξ)
          ∂(stdPi (outIdx t t))|}) atTop (𝓝 0)) :
    ∀ ε > 0, Tendsto (fun n => weightsLaw n {w | ∃ t, ε ≤
      |netOut Real.tanh (run η y w t).W (run η y w t).U (run η y w t).v input -
        fixedLimit η y t|}) atTop (𝓝 0) := by
  let q : ℝ := 1 - η * (15 / 16) * (2 ^ 103 : ℝ)⁻¹
  have hq : 0 ≤ q ∧ q < 1 := by
    dsimp [q]
    norm_num at hstep ⊢
    constructor <;> linarith
  have hE : Tendsto (fun n => weightsLaw n {w | 0 < n ∧ OrderOneEvent (coordinates w)}ᶜ)
      atTop (𝓝 0) := by
    apply order_one_event_bad_tendsto.congr'
    filter_upwards [eventually_gt_atTop 0] with n hn
    congr 1
    ext w
    simp [hn]
  apply all_time_from_fixed_time weightsLaw
    (fun t _n w => netOut Real.tanh (run η y w t).W (run η y w t).U (run η y w t).v input)
    (fixedLimit η y) (fun n => {w | 0 < n ∧ OrderOneEvent (coordinates w)}) y 2 q hq
    (fun t => fixed_time_transport η y t (hfix t)) hE
  intro n w hw t
  have hc := (order_one_deterministic hw.1 η y w hη hstep hy hw.2 t).2.2.2.2.2
  have hb : |out (coordinates w) - y| ≤ 2 :=
    ((abs_sub _ _).trans (add_le_add hw.2.output hy)).trans (by norm_num)
  have ht := hc.trans (mul_le_mul_of_nonneg_right hb (pow_nonneg hq.1 t))
  simpa only [(forward_coordinates hw.1 (run η y w t)).2.2.2.2] using ht

/-- The uniform limit transports to the executed state at any initialization horizon. -/
theorem uniform_in_time_tState_of_fixed_time (η y : ℝ)
    (hη : 0 < η) (hstep : η ≤ 1 / 784) (hy : |y| ≤ (2 ^ 79 : ℝ)⁻¹)
    (hfix : ∀ t : ℕ, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (tK t + 1) n {Ws | ε ≤
      |netOut Real.tanh (tState Real.tanh D (fun f => f - y) η t Ws t).2.1
        (tState Real.tanh D (fun f => f - y) η t Ws t).1
        (tState Real.tanh D (fun f => f - y) η t Ws t).2.2 ![1, 0]
      - ∫ ξ, tPsi Real.tanh D (fun f => f - y) η t (outIdx t t)
          (fun c : Fin (outIdx t t) => pg
            (thetaStarG (tMat t) (tTr t) (fun _ => 1) (tPhi Real.tanh D (fun f => f - y) η t)
              (tPsi Real.tanh D (fun f => f - y) η t) (tK t) (outIdx t t)) 4 c c)
          (zG (tMat t) (tTr t) (fun _ => 1) (tPhi Real.tanh D (fun f => f - y) η t)
            (outIdx t t) (thetaStarG (tMat t) (tTr t) (fun _ => 1)
              (tPhi Real.tanh D (fun f => f - y) η t)
              (tPsi Real.tanh D (fun f => f - y) η t) (tK t) (outIdx t t)) ξ)
          ∂(stdPi (outIdx t t))|}) atTop (𝓝 0)) (T : ℕ) :
    ∀ ε > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ∃ t, ε ≤
      |netOut Real.tanh (tState Real.tanh D (fun f => f - y) η T Ws t).2.1
        (tState Real.tanh D (fun f => f - y) η T Ws t).1
        (tState Real.tanh D (fun f => f - y) η T Ws t).2.2 input - fixedLimit η y t|})
      atTop (𝓝 0) := by
  intro ε hε
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
    (uniform_in_time_of_fixed_time η y hη hstep hy hfix ε hε) (fun _ => zero_le)
  intro n
  have hh := (measurePreserving_init T n).measure_preimage_le
    {w | ∃ t, ε ≤ |netOut Real.tanh (run η y w t).W (run η y w t).U
      (run η y w t).v input - fixedLimit η y t|}
  simpa only [Set.preimage_ofPred_eq, tState_eq_run] using hh

end

end TensorEngine.UniformInTime.Tanh

#print axioms TensorEngine.UniformInTime.Tanh.event_bad_tendsto
#print axioms TensorEngine.UniformInTime.Tanh.uniform_in_time_of_fixed_time

#print axioms TensorEngine.UniformInTime.Tanh.uniform_in_time_tState_of_fixed_time

#print axioms TensorEngine.UniformInTime.Tanh.uniform_in_time_order_one_of_fixed_time
