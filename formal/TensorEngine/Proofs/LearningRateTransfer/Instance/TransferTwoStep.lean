/- Two-step order-one displacement (target 1, window [1/4, 5]): from the two-step certificate's numeric bounds on the
   closed law f2 (`limitingOutput_two_step`), the two-step limit loss has a zero-loss optimum ρ ∈ (7/5, 7/4) other than
   the one-step root η*, and its optimal set and every executed argmin selector avoid the window J ∋ 1/K (width
   ≈ 5·10⁻⁴: the optimal set is only shown to lie 1/15000 from 1/K; the order-one displacement is ρ's). -/
import TensorEngine.Proofs.LearningRateTransfer.Expansion.Persist
import TensorEngine.Proofs.LearningRateTransfer.Instance.IdentifyTwo.Output
import TensorEngine.Proofs.LearningRateTransfer.Instance.TransferOrderOne

open MeasureTheory Set Filter Topology
open TensorEngine.Programs TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

/-- The certificate's outputs on K, the pivots F, omega and the closed two-step law f2, with
    J = [1250/979, 10000/7829]. Not checked in Lean: `tools/order_one_cert/two_step.py` encloses its Python transcription
    of these definitions (tanh, d replaced by #90's erf mixture within its proved tolerance) in exact dyadic arithmetic;
    the Lean checker is open (docs/todo.md). The K bounds put 1/K at least 1/15000 inside J. -/
def TwoStepBounds : Prop :=
  117435000 / 149992171 < K ∧ K < 14685000 / 18750979 ∧
    (∀ η ∈ ({7 / 5, 7 / 4} : Set ℝ) ∪ Icc (1250 / 979) (10000 / 7829), F η < 1 ∧ 0 < omega η) ∧
    f2 (7 / 5) < 1 ∧ 1 < f2 (7 / 4) ∧ ∀ η ∈ Icc (1250 / 979 : ℝ) (10000 / 7829), f2 η < 49 / 50

/-- A root of the limit output at step s stays one at every later step of every horizon. -/
lemma limitingOutput_root_from {s : ℕ} {η : ℝ}
    (h : limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) s s η = 1) {T t : ℕ}
    (hs : s ≤ t) (ht : t ≤ T) :
    limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T t η = 1 := by
  induction t, hs using Nat.le_induction with
  | base => rwa [← CvP.unique (Expansion.sgd_limit_netLaw_tanh 1 η (T := s) le_rfl)
      (Expansion.sgd_limit_netLaw_tanh 1 η ht)]
  | succ t _ ih => exact Expansion.limitingOutput_persists 1 η ht (ih (Nat.le_of_succ_le ht))

/-- A root of the limit output on the window is a zero-loss minimiser there. -/
lemma mem_argminSet_of_root {T t : ℕ} {η : ℝ} (hη : η ∈ Icc (1 / 4 : ℝ) 5)
    (h : limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T t η = 1) :
    η ∈ argminSet (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T t 1) (1 / 4) 5 :=
  ⟨hη, fun z _ => by
    unfold limitingSquaredLoss
    rw [h, sub_self, zero_pow two_ne_zero, zero_div]
    positivity⟩

/-- Given `TwoStepBounds`: 1/K ∈ J, the two-step limit output has a root ρ ∈ (7/5, 7/4) with ρ − 1/K > 3/25, other
    than the one-step root η* ∈ (3, 5); the two-step limit loss exceeds 1/5000 on J, so its optimal set S₂ misses J
    and lies at distance ≥ 1/15000 from 1/K, and every executed two-step argmin selector lies in J with outer
    probability → 0. At every horizon T ≥ 2, ρ and η* are zero-loss optima of the T-step limit loss. -/
theorem tanh_two_step_order_one_displacement_of_bounds (h : TwoStepBounds) :
    (7829 / 10 ^ 4 < K ∧ K < 7832 / 10 ^ 4) ∧
    ∃ ηStar ∈ Ioo (3 : ℝ) 5, ∃ ρ ∈ Ioo (7 / 5 : ℝ) (7 / 4),
      limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 ηStar = 1 ∧
      limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 2 2 ρ = 1 ∧
      3 / 25 < ρ - 1 / K ∧ ρ ≠ ηStar ∧
      1 / K ∈ Icc (1250 / 979 : ℝ) (10000 / 7829) ∧
      (∀ η ∈ Icc (1250 / 979 : ℝ) (10000 / 7829),
        1 / 5000 < limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 2 2 1 η) ∧
      (∀ η ∈ argminSet (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 2 2 1)
          (1 / 4) 5, η ∉ Icc (1250 / 979 : ℝ) (10000 / 7829) ∧ 1 / 15000 ≤ |η - 1 / K|) ∧
      (∀ eta : ∀ n, (Idx (tK 2 + 1) n → ℝ) → ℝ,
        (∀ n Ws, IsArgminOn (executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1)
          2 2 1 n Ws) (1 / 4) 5 (eta n Ws)) →
        Tendsto (fun n => matsLaw (tK 2 + 1) n {Ws | eta n Ws ∈ Icc (1250 / 979 : ℝ) (10000 / 7829)})
          atTop (𝓝 0)) ∧
      ∀ T : ℕ, 2 ≤ T →
        limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T ρ = 1 ∧
        limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T ηStar = 1 ∧
        ρ ∈ argminSet (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 1)
          (1 / 4) 5 ∧
        ηStar ∈ argminSet (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 1)
          (1 / 4) 5 := by
  obtain ⟨hKlo, hKhi, hpiv, hlo, hhi, hJ⟩ := h
  obtain ⟨ηStar, hStar, hroot, -⟩ := tanh_one_step_lr_transfer_order_one
  have hK0 : 0 < K := by linarith
  have hinvlo : 1250 / 979 + 1 / 15000 < 1 / K := by
    rw [lt_div_iff₀ hK0]
    linarith
  have hinvhi : 1 / K < 10000 / 7829 - 1 / 15000 := by
    rw [div_lt_iff₀ hK0]
    linarith
  have hout (η : ℝ) (hη : η ∈ ({7 / 5, 7 / 4} : Set ℝ) ∪ Icc (1250 / 979) (10000 / 7829)) :
      limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 2 2 η = f2 η :=
    limitingOutput_two_step (hpiv η hη).1.ne (hpiv η hη).2
  obtain ⟨κ, hκ, ha, hd, hl, hab, hdb, hl0⟩ := tanh_regular 1
  have hivt : (1 : ℝ) ∈ Ioo (limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 2 2 (7 / 5))
      (limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 2 2 (7 / 4)) := by
    rw [hout _ (Or.inl (by simp)), hout _ (Or.inl (by simp))]
    exact ⟨hlo, hhi⟩
  obtain ⟨ρ, hρ, hρroot⟩ := intermediate_value_Ioo (by norm_num)
    (limitingOutput_continuousOn hκ ha hd hl hab hdb hl0 (le_refl 2) (7 / 5) (7 / 4)) hivt
  have hρI : ρ ∈ Icc (1 / 4 : ℝ) 5 := ⟨by linarith [hρ.1], by linarith [hρ.2]⟩
  have hloss (η : ℝ) (hη : η ∈ Icc (1250 / 979 : ℝ) (10000 / 7829)) :
      1 / 5000 < limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 2 2 1 η := by
    rw [limitingSquaredLoss, hout η (Or.inr hη)]
    nlinarith [hJ η hη, sq_nonneg (49 / 50 - f2 η)]
  have hρzero : limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 2 2 1 ρ = 0 := by
    rw [limitingSquaredLoss, hρroot]
    norm_num
  have hS (η : ℝ) (hη : η ∈ argminSet
      (limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 2 2 1) (1 / 4) 5) :
      η ∉ Icc (1250 / 979 : ℝ) (10000 / 7829) := fun hJη => by
    linarith [hη.2 ρ hρI, hloss η hJη]
  refine ⟨⟨by linarith, by linarith⟩, ηStar, hStar, ρ, hρ, hroot, hρroot, by linarith [hρ.1],
    fun he => by linarith [hρ.2, hStar.1, he], ⟨by linarith, by linarith⟩, hloss,
    fun η hη => ⟨hS η hη, ?_⟩, fun eta harg => ?_, fun T hT => ?_⟩
  · by_contra hd
    rw [not_le, abs_lt] at hd
    exact hS η hη ⟨by linarith [hd.1], by linarith [hd.2]⟩
  · refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
      (tanh_uniform_squared_loss 1 (1 / 4) 5 (le_refl 2) (1 / 10000) (by norm_num)) (fun _ => zero_le)
      (fun n => measure_mono fun Ws hWs => ?_)
    by_contra hno
    simp only [mem_ofPred_eq, not_exists, not_and, not_le] at hno
    have he := abs_lt.mp (hno _ (harg n Ws).1)
    have hr := abs_lt.mp (hno ρ hρI)
    linarith [(harg n Ws).2 ρ hρI, hloss _ hWs, hρzero]
  · have hρT := limitingOutput_root_from hρroot hT le_rfl
    have hStarT := Expansion.limitingOutput_root_every_step 1 ηStar hroot (t := T) (by omega) le_rfl
    exact ⟨hρT, hStarT, mem_argminSet_of_root hρI hρT,
      mem_argminSet_of_root ⟨by linarith [hStar.1], hStar.2.le⟩ hStarT⟩

end TensorEngine.LearningRateTransfer.Instance

#print axioms TensorEngine.LearningRateTransfer.Instance.tanh_two_step_order_one_displacement_of_bounds
