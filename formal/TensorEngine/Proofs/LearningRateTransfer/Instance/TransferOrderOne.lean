/- Unconditional one-step learning-rate transfer at the order-one target 1, on the window [1/4, 5] that contains the
   frozen-kernel optimum 1/K (the certified window of `Window/`). -/
import TensorEngine.Proofs.LearningRateTransfer.Instance.RateOrderOne
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Assemble
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Check.Gates

open MeasureTheory Set Filter Topology
open TensorEngine.Programs TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

/-- The certified window at target 1. -/
theorem order_one_window_cert : OrderOneWindow (1 / 4) 3 5 (1 / 20) (1 / 1024) :=
  Window.order_one_window Window.Check.node_bounds Window.Check.numeric_gates

/-- One-step learning-rate transfer at target 1: the limit output hits 1 at some η* ∈ (3, 5), misses it by at least
    |η − η*|/1024 on [3, 5] and stays ≤ 19/20 on [1/4, 3], hence η* is its unique root on [1/4, 5]; the output
    vanishes at η = 0 with slope K, so the frozen-kernel optimum 1/K ∈ [1, 3/2] is (at T = 1) also the root of its
    linearisation, and η* − 1/K > 3/2; a measurable argmin selector of the executed post-step loss on [1/4, 5]
    exists, and every such selector converges to η* in probability as the width grows, with |η̂ − η*| =
    O_P(n^(−1/3)) for one non-explicit constant, uniformly over selectors (an upper bound from a net argument). -/
theorem tanh_one_step_lr_transfer_order_one :
    ∃ ηStar ∈ Ioo (3 : ℝ) 5,
      limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 ηStar = 1 ∧
      (∀ η ∈ Icc (3 : ℝ) 5, (1 / 1024 : ℝ) * |η - ηStar| ≤
        |limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 η - 1|) ∧
      (∀ η ∈ Icc (1 / 4 : ℝ) 3,
        limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 η ≤ 19 / 20) ∧
      (∀ η ∈ Icc (1 / 4 : ℝ) 5,
        limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 η = 1 → η = ηStar) ∧
      (limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 0 = 0 ∧
        HasDerivAt (fun η => limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 η) K 0 ∧
        1 / K ∈ Icc (1 : ℝ) (3 / 2) ∧ 3 / 2 < ηStar - 1 / K) ∧
      (∃ eta : ∀ n, (Idx (tK 1 + 1) n → ℝ) → ℝ, (∀ n, Measurable (eta n)) ∧ ∀ n Ws,
        IsArgminOn (executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2)
          (fun f => f - 1) 1 1 1 n Ws) (1 / 4) 5 (eta n Ws)) ∧
      (∀ eta : ∀ n, (Idx (tK 1 + 1) n → ℝ) → ℝ,
        (∀ n Ws, IsArgminOn (executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2)
          (fun f => f - 1) 1 1 1 n Ws) (1 / 4) 5 (eta n Ws)) →
        ∀ δ > 0, Tendsto (fun n => matsLaw (tK 1 + 1) n {Ws | δ ≤ |eta n Ws - ηStar|}) atTop (𝓝 0)) ∧
      ∃ C : ℝ, ∀ eta : ∀ n, (Idx (tK 1 + 1) n → ℝ) → ℝ,
        (∀ n Ws, IsArgminOn (executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2)
          (fun f => f - 1) 1 1 1 n Ws) (1 / 4) 5 (eta n Ws)) →
        ∀ t > 0, limsup (fun n => matsLaw (tK 1 + 1) n
          {Ws | t ≤ (n : ℝ) ^ ((1 : ℝ) / 3) * |eta n Ws - ηStar|}) atTop ≤ ENNReal.ofReal (C / t ^ 3) := by
  obtain ⟨ηStar, hStar, hroot, hsep, -, -, huniq, -, -, hker, hsel⟩ :=
    order_one_window_root_selector order_one_window_cert
  have hcoarse (η : ℝ) (hη : η ∈ Icc (1 / 4 : ℝ) 3) : programOutput 1 η ≤ 19 / 20 := by
    have h := order_one_window_cert.coarse η hη
    rw [programOutput_eq_F, mul_one]
    linarith
  have hzero : programOutput 1 0 = 0 := by rw [programOutput_eq_F, zero_mul, F_factor, zero_mul]
  obtain ⟨huniq_loss_min, huniq_loss⟩ := unique_root_squared_loss (f := programOutput 1) (a := 1 / 4) (b := 5)
    ⟨by linarith [hStar.1], hStar.2.le⟩ hroot huniq
  obtain ⟨η₁, hη₁, hroot₁, -, hrate⟩ := tanh_one_step_order_one_argmin_rate order_one_window_cert
  obtain rfl : η₁ = ηStar := huniq η₁ ⟨by linarith [hη₁.1], hη₁.2.le⟩ hroot₁
  exact ⟨η₁, hStar, hroot, hsep, hcoarse, huniq,
    ⟨hzero, hker.1, kernel_rate_bounds, by linarith [hStar.1, kernel_rate_bounds.2]⟩, hsel,
    fun eta harg => tanh_argmin_transfer (T := 1) (t := 1) 1 (1 / 4) 5 η₁ le_rfl eta huniq_loss_min huniq_loss harg,
    hrate⟩

end TensorEngine.LearningRateTransfer.Instance
