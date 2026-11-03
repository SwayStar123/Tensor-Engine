/- `AttendClaims` (Proofs/RuleCheck/ConcreteAttn.lean) for a REAL attention row with random weights, from claims
   (round 4). One query row: the weights P (a random probability row over the T = c N^keys keys), the values V (T rows
   of d features), the changes of both per channel, the output Z_j = Σ_k P_k V_kj (`Ops.attend`) and its change per
   channel, the exact product rule (P + dP)(V + dV) - P V.

   Semantics (Link3's): a tensor's quantity is its expected mean square; for the value matrix the quantity is the
   expected average over the keys of the per-key mean squares (`EQK`, = `avgMs`).

   Derived (nothing fitted):
   * forward (claims.ATTEND_MEAN_PLUS_NOISE with random weights independent of the values, `attend_second_moment`):
     E ms Z ≤ qm + qv E Σ P² ≤ K (n² qw qm + n qw qv), qm the values' common part ρ⁺ (cross products), qv their second
     moment. Hypotheses (the engine's value-independence assumption, NOT a worst case: coherent values give Θ(qv)):
     P independent of V, V_k ∈ L² with a key-independent second moment, E[V_kj V_k'j] ≤ ρ_j for k ≠ k'.
   * change per channel: the three terms dP·V, P·dV, dP·dV, each bounded for EVERY draw by Cauchy–Schwarz
     (`attend_ms_le`: ms ≤ T² ms(a) avgMs(b), the engine's aligned gain G = T²), then the expectation of the product of
     the two random mean squares by `ProdBound` (independence, or one of them concentrated). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleBundles.Attend
import TensorEngine.Proofs.RuleCheck.Link5Basic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Bundles

open Exp

variable {A : Finset String} {r : String → ℝ}

section Defs

variable (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)]

/-- A value matrix's quantity: the expected average over the keys of the per-key mean squares. -/
noncomputable def EQK (T d : ℝ → ℕ) (V : ∀ N, Ω N → Fin (T N) → Fin (d N) → ℝ) : ℝ → ℝ :=
  fun N => ∫ ω, avgMs (V N ω)

theorem EQK_nonneg (T d : ℝ → ℕ) (V : ∀ N, Ω N → Fin (T N) → Fin (d N) → ℝ) : Nonneg (EQK Ω T d V) :=
  fun N _ => integral_nonneg fun ω => avgMs_nonneg _

/-- A real attention row: the weights P, the values V, their changes per channel. -/
structure AttendData (T d : ℝ → ℕ) where
  P : ∀ N, Ω N → Fin (T N) → ℝ
  V : ∀ N, Ω N → Fin (T N) → Fin (d N) → ℝ
  DP : Fin 4 → ∀ N, Ω N → Fin (T N) → ℝ
  DV : Fin 4 → ∀ N, Ω N → Fin (T N) → Fin (d N) → ℝ

variable {Ω} {T d : ℝ → ℕ}

/-- The output row: Z_j = Σ_k P_k V_kj. -/
noncomputable def AttendData.out (D : AttendData Ω T d) : ∀ N, Ω N → Fin (d N) → ℝ :=
  fun N ω j => Ops.attend (D.P N ω) fun k => D.V N ω k j

/-- Its change in channel c: the executed attention at the moved inputs minus at the base point. -/
noncomputable def AttendData.chg (D : AttendData Ω T d) : Fin 4 → ∀ N, Ω N → Fin (d N) → ℝ :=
  fun c N ω j => Ops.attend (fun k => D.P N ω k + D.DP c N ω k) (fun k => D.V N ω k j + D.DV c N ω k j)
    - Ops.attend (D.P N ω) fun k => D.V N ω k j

/-- The weights' quantities. -/
noncomputable def AttendData.qP (D : AttendData Ω T d) : ChangeQ := CQ Ω T D.P D.DP

/-- The values' quantities (`EQK`). -/
noncomputable def AttendData.qV (D : AttendData Ω T d) : ChangeQ :=
  (EQK Ω T d D.V, EQK Ω T d (D.DV 0), EQK Ω T d (D.DV 1), EQK Ω T d (D.DV 2), EQK Ω T d (D.DV 3))

/-- The output row's quantities. -/
noncomputable def AttendData.qZ (D : AttendData Ω T d) : ChangeQ := CQ Ω d D.out D.chg

theorem AttendData.chq_qV (D : AttendData Ω T d) (c : Fin 4) : chq D.qV c = EQK Ω T d (D.DV c) := by
  match c with
  | 0 => rfl
  | 1 => rfl
  | 2 => rfl
  | 3 => rfl

end Defs

/-! ### pointwise lemmas -/

theorem attend_change {T : ℕ} (p dp v dv : Fin T → ℝ) :
    Ops.attend (fun k => p k + dp k) (fun k => v k + dv k) - Ops.attend p v
      = Ops.attend dp v + Ops.attend p dv + Ops.attend dp dv := by
  simp only [Ops.attend, Ops.sumFin_eq_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun k _ => by ring

theorem ms_add3_le {d : ℕ} (x y z : Fin d → ℝ) :
    Ops.meanSquare d (fun j => x j + y j + z j) ≤ 3 * (Ops.meanSquare d x + Ops.meanSquare d y + Ops.meanSquare d z) := by
  simp only [Ops.meanSquare_eq]
  have e : 3 * ((∑ j, x j ^ 2) / d + (∑ j, y j ^ 2) / d + (∑ j, z j ^ 2) / d)
      = 3 * (∑ j, x j ^ 2 + ∑ j, y j ^ 2 + ∑ j, z j ^ 2) / d := by ring
  rw [e]
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg _)
  have : ∀ j, (x j + y j + z j) ^ 2 ≤ 3 * (x j ^ 2 + y j ^ 2 + z j ^ 2) := fun j => by
    nlinarith [sq_nonneg (x j - y j), sq_nonneg (y j - z j), sq_nonneg (x j - z j)]
  calc ∑ j, (x j + y j + z j) ^ 2 ≤ ∑ j, 3 * (x j ^ 2 + y j ^ 2 + z j ^ 2) := Finset.sum_le_sum fun j _ => this j
    _ = 3 * (∑ j, x j ^ 2 + ∑ j, y j ^ 2 + ∑ j, z j ^ 2) := by
        rw [← Finset.mul_sum, Finset.sum_add_distrib, Finset.sum_add_distrib]

end TensorEngine.Rules.Bundles
