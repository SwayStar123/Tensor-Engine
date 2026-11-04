/- The linear op's change (`DeltaHyp.linear`) from the actions of its parts. The weight is W = W0 + G (the init part
   and the grown part, the sum of the past steps) with step ΔW in the shared channel; the model's channel
   decomposition of the change of y = k W x is
     shared: k ΔW x + k ΔW dx_S + k G dx_S,   local: k W0 dx_L + k G dx_L + k W0 dx_S,
     prop: k W0 dx_P + k W0 dx_PG,   prop_grown: k G dx_P + k G dx_PG
   (a random W0 rotates a shared change into the local channel; on the propagated changes the init part's action is
   prop and the grown part's prop_grown, as `actingRoutes`; ΔW dx_L and ΔW dx_P are second order). Given the
   bounds on the parts' actions (the step's update action and the grown part's action with the update gain Gq, the
   init part's propagation gain P), the channel bounds follow (ms of a sum of three ≤ 3 × the sum). The propagation
   action is derived from claims.LINEAR_INIT_FORWARD when the change is independent of W0's rows (independent
   propagation, P = fan_in: `propAction_of_claim`); the update and grown actions are hypotheses here (the update
   structure's claim). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleCheck.Link3Basic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]

/-- ms(a + b + c) ≤ 3 (ms a + ms b + ms c). -/
theorem ms_add3_le (n : ℕ) (a b c : Fin n → ℝ) :
    Ops.meanSquare n (fun i => a i + b i + c i)
      ≤ 3 * (Ops.meanSquare n a + Ops.meanSquare n b + Ops.meanSquare n c) := by
  simp only [Ops.meanSquare_eq]
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg _
  rw [← add_div, ← add_div, mul_div_assoc']
  apply div_le_div_of_nonneg_right _ hn
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib, Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  nlinarith [sq_nonneg (a i - b i), sq_nonneg (b i - c i), sq_nonneg (a i - c i)]

/-- The expected form of `ms_add3_le`. -/
theorem EQ_add3_le {m : ℝ → ℕ} (a b c : ∀ N, Ω N → Fin (m N) → ℝ) (ha : MsInt Ω m a) (hb : MsInt Ω m b)
    (hc : MsInt Ω m c) (N : ℝ) :
    EQ Ω m (fun N ω i => a N ω i + b N ω i + c N ω i) N ≤ 3 * (EQ Ω m a N + EQ Ω m b N + EQ Ω m c N) := by
  unfold EQ
  have i2 : Integrable (fun ω => Ops.meanSquare (m N) (a N ω) + Ops.meanSquare (m N) (b N ω)) := (ha N).add (hb N)
  have i3 : Integrable (fun ω => Ops.meanSquare (m N) (a N ω) + Ops.meanSquare (m N) (b N ω)
      + Ops.meanSquare (m N) (c N ω)) := i2.add (hc N)
  have := E_le (fun _ => Ops.meanSquare_nonneg _ _) (i3.const_mul 3)
    (fun ω => ms_add3_le (m N) (a N ω) (b N ω) (c N ω))
  rw [integral_const_mul, integral_add i2 (hc N), integral_add (ha N) (hb N)] at this
  exact this

/-- The executed linear map applied at a draw, as a random vector. -/
noncomputable def linRV (m nn : ℝ → ℕ) (kf : ℝ → ℝ) (W : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℝ)
    (V : ∀ N, Ω N → Fin (nn N) → ℝ) : ∀ N, Ω N → Fin (m N) → ℝ :=
  fun N ω => Ops.linear (kf N) (W N ω) (V N ω)

/-- The model's channel decomposition of the linear op's change (see the file header). -/
noncomputable def linearChange (m nn : ℝ → ℕ) (kf : ℝ → ℝ) (W0 G ΔW : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℝ)
    (X : ∀ N, Ω N → Fin (nn N) → ℝ) (DX : Fin 4 → ∀ N, Ω N → Fin (nn N) → ℝ) :
    Fin 4 → ∀ N, Ω N → Fin (m N) → ℝ
  | 0 => fun N ω i => linRV m nn kf ΔW X N ω i + linRV m nn kf ΔW (DX 0) N ω i + linRV m nn kf G (DX 0) N ω i
  | 1 => fun N ω i => linRV m nn kf W0 (DX 1) N ω i + linRV m nn kf G (DX 1) N ω i + linRV m nn kf W0 (DX 0) N ω i
  | 2 => fun N ω i => linRV m nn kf W0 (DX 2) N ω i + linRV m nn kf W0 (DX 3) N ω i + 0
  | 3 => fun N ω i => linRV m nn kf G (DX 2) N ω i + linRV m nn kf G (DX 3) N ω i + 0

/-- The four channel bounds of the linear op's change from its parts' actions (the content of
    `deltaHyp_linear_of_actions`, without the model's side conditions). -/
theorem linearChange_bounds (m nn : ℝ → ℕ) (kf : ℝ → ℝ) (W0 G ΔW : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℝ)
    (X : ∀ N, Ω N → Fin (nn N) → ℝ) (DX : Fin 4 → ∀ N, Ω N → Fin (nn N) → ℝ) (qmu qG s2 P Gq : ℝ → ℝ)
    (h0 : Nonneg qmu ∧ Nonneg qG ∧ Nonneg s2 ∧ Nonneg Gq ∧ Nonneg P)
    (iUA : MsInt Ω m (linRV m nn kf ΔW X)) (iUA2 : MsInt Ω m (linRV m nn kf ΔW (DX 0)))
    (iGA : ∀ c, MsInt Ω m (linRV m nn kf G (DX c))) (iPA : ∀ c, MsInt Ω m (linRV m nn kf W0 (DX c)))
    (Ka : ℝ) (hKa : 0 ≤ Ka)
    (hUA : ∀ N : ℝ, 1 ≤ N → EQ Ω m (linRV m nn kf ΔW X) N ≤ Ka * (Gq N * (kf N ^ 2 * qmu N * EQ Ω nn X N)))
    (hUA2 : ∀ N : ℝ, 1 ≤ N →
      EQ Ω m (linRV m nn kf ΔW (DX 0)) N ≤ Ka * (Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX 0) N)))
    (hGA : ∀ c (N : ℝ), 1 ≤ N →
      EQ Ω m (linRV m nn kf G (DX c)) N ≤ Ka * (Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX c) N)))
    (hPA : ∀ c (N : ℝ), 1 ≤ N →
      EQ Ω m (linRV m nn kf W0 (DX c)) N ≤ Ka * (kf N ^ 2 * s2 N * P N * EQ Ω nn (DX c) N)) :
    (∀ N : ℝ, 1 ≤ N → EQ Ω m (linearChange m nn kf W0 G ΔW X DX 0) N
      ≤ 6 * Ka * (Gq N * (kf N ^ 2 * qmu N * EQ Ω nn X N) + Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX 0) N))) ∧
    (∀ N : ℝ, 1 ≤ N → EQ Ω m (linearChange m nn kf W0 G ΔW X DX 1) N
      ≤ 6 * Ka * (kf N ^ 2 * s2 N * P N * EQ Ω nn (DX 1) N + Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX 1) N)
          + kf N ^ 2 * s2 N * P N * EQ Ω nn (DX 0) N)) ∧
    (∀ N : ℝ, 1 ≤ N → EQ Ω m (linearChange m nn kf W0 G ΔW X DX 2) N
      ≤ 6 * Ka * (kf N ^ 2 * s2 N * P N * (EQ Ω nn (DX 2) N + EQ Ω nn (DX 3) N))) ∧
    (∀ N : ℝ, 1 ≤ N → EQ Ω m (linearChange m nn kf W0 G ΔW X DX 3) N
      ≤ 6 * Ka * (Gq N * (kf N ^ 2 * qG N * (EQ Ω nn (DX 2) N + EQ Ω nn (DX 3) N)))) := by
  obtain ⟨nmu, nG, ns2, nGq, nP⟩ := h0
  have i0 : MsInt Ω m (fun _ _ _ => (0 : ℝ)) := fun N => by simp [Ops.meanSquare_eq]
  have hz : ∀ N, EQ Ω m (fun _ _ _ => (0 : ℝ)) N = 0 := fun N => by unfold EQ; simp [Ops.meanSquare_eq]
  refine ⟨fun N hN => ?_, fun N hN => ?_, fun N hN => ?_, fun N hN => ?_⟩
  · have h := EQ_add3_le _ _ _ iUA iUA2 (iGA 0) N
    have a1 := hUA N hN
    have a2 := hUA2 N hN
    have a3 := hGA 0 N hN
    have p1 : 0 ≤ Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX 0) N) :=
      mul_nonneg (nGq N hN) (mul_nonneg (mul_nonneg (sq_nonneg _) (nG N hN)) (EQ_nonneg nn (DX 0) N hN))
    calc EQ Ω m (linearChange m nn kf W0 G ΔW X DX 0) N
        ≤ 3 * (EQ Ω m (linRV m nn kf ΔW X) N + EQ Ω m (linRV m nn kf ΔW (DX 0)) N
          + EQ Ω m (linRV m nn kf G (DX 0)) N) := h
      _ ≤ 6 * Ka * (Gq N * (kf N ^ 2 * qmu N * EQ Ω nn X N) + Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX 0) N)) := by
          have p0 : 0 ≤ Gq N * (kf N ^ 2 * qmu N * EQ Ω nn X N) :=
            mul_nonneg (nGq N hN) (mul_nonneg (mul_nonneg (sq_nonneg _) (nmu N hN)) (EQ_nonneg nn X N hN))
          nlinarith [mul_nonneg hKa p1, mul_nonneg hKa p0]
  · have h := EQ_add3_le _ _ _ (iPA 1) (iGA 1) (iPA 0) N
    have a1 := hPA 1 N hN
    have a2 := hGA 1 N hN
    have a3 := hPA 0 N hN
    calc EQ Ω m (linearChange m nn kf W0 G ΔW X DX 1) N
        ≤ 3 * (EQ Ω m (linRV m nn kf W0 (DX 1)) N + EQ Ω m (linRV m nn kf G (DX 1)) N
          + EQ Ω m (linRV m nn kf W0 (DX 0)) N) := h
      _ ≤ 6 * Ka * (kf N ^ 2 * s2 N * P N * EQ Ω nn (DX 1) N + Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX 1) N)
          + kf N ^ 2 * s2 N * P N * EQ Ω nn (DX 0) N) := by
          have q1 : 0 ≤ kf N ^ 2 * s2 N * P N * EQ Ω nn (DX 1) N :=
            mul_nonneg (mul_nonneg (mul_nonneg (sq_nonneg _) (ns2 N hN)) (nP N hN)) (EQ_nonneg _ _ N hN)
          have q2 : 0 ≤ Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX 1) N) :=
            mul_nonneg (nGq N hN) (mul_nonneg (mul_nonneg (sq_nonneg _) (nG N hN)) (EQ_nonneg _ _ N hN))
          have q3 : 0 ≤ kf N ^ 2 * s2 N * P N * EQ Ω nn (DX 0) N :=
            mul_nonneg (mul_nonneg (mul_nonneg (sq_nonneg _) (ns2 N hN)) (nP N hN)) (EQ_nonneg _ _ N hN)
          nlinarith [mul_nonneg hKa q1, mul_nonneg hKa q2, mul_nonneg hKa q3]
  · have h := EQ_add3_le _ _ _ (iPA 2) (iPA 3) i0 N
    have a1 := hPA 2 N hN
    have a2 := hPA 3 N hN
    rw [hz] at h
    have q1 : 0 ≤ kf N ^ 2 * s2 N * P N * EQ Ω nn (DX 2) N :=
      mul_nonneg (mul_nonneg (mul_nonneg (sq_nonneg _) (ns2 N hN)) (nP N hN)) (EQ_nonneg _ _ N hN)
    have q2 : 0 ≤ kf N ^ 2 * s2 N * P N * EQ Ω nn (DX 3) N :=
      mul_nonneg (mul_nonneg (mul_nonneg (sq_nonneg _) (ns2 N hN)) (nP N hN)) (EQ_nonneg _ _ N hN)
    change EQ Ω m (fun N ω i => linRV m nn kf W0 (DX 2) N ω i + linRV m nn kf W0 (DX 3) N ω i + 0) N ≤ _
    nlinarith [mul_nonneg hKa q1, mul_nonneg hKa q2]
  · have h := EQ_add3_le _ _ _ (iGA 2) (iGA 3) i0 N
    have a1 := hGA 2 N hN
    have a2 := hGA 3 N hN
    rw [hz] at h
    have q1 : 0 ≤ Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX 2) N) :=
      mul_nonneg (nGq N hN) (mul_nonneg (mul_nonneg (sq_nonneg _) (nG N hN)) (EQ_nonneg _ _ N hN))
    have q2 : 0 ≤ Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX 3) N) :=
      mul_nonneg (nGq N hN) (mul_nonneg (mul_nonneg (sq_nonneg _) (nG N hN)) (EQ_nonneg _ _ N hN))
    change EQ Ω m (fun N ω i => linRV m nn kf G (DX 2) N ω i + linRV m nn kf G (DX 3) N ω i + 0) N ≤ _
    nlinarith [mul_nonneg hKa q1, mul_nonneg hKa q2]

end TensorEngine.Rules
