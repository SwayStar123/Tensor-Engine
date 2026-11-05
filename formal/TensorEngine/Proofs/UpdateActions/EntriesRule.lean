/- The part of `Proofs/UpdateActions/Entries.lean` with the results about the rule model's records and helpers. -/
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleCheck.PerOp4
import TensorEngine.Proofs.UpdateActions.Entries

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Actions

open Exp Claims

variable {A : Finset String} {r : String → ℝ}
variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-! ### The engine's gains cover the worst case -/

/-- **The aligned gains** (`updateGains … "aligned" …`, the update gain fan_in): Gq = n² has the scale of the gains,
    for a fan-in n of order at most N^fi (`SizeUpper`: n ≤ c N^fi; sizes are integers, never exact powers). -/
theorem upperSum_sq_aligned {fi fo pos : Exp} {rk : Option RankSetting} {gs : List Exp} {nn : ℝ → ℕ}
    (hug : updateGains fi fo "aligned" pos rk = pure gs) (hn : SizeUpper A r nn fi) :
    UpperSum A r (fun N => (nn N : ℝ) ^ 2) gs := by
  obtain ⟨cn, hcn, hn⟩ := hn
  exact updateGains_aligned_sound fi fo pos rk gs {} {} (run_of_pure hug {}) _ (fun N => N ^ val A r fi)
    (fun N _ => rfl) (cn ^ 2) fun N hN =>
      (pow_le_pow_left₀ (Nat.cast_nonneg _) (hn N hN) 2).trans (le_of_eq (by ring))

/-- **The sign gains cover the worst case when the positions are bounded**: with P = N^positions at most Cp (e.g.
    one position, or `val positions ≤ 0`), n² ≤ Cp (n²/P + n) up to a constant, so the engine's "sign" gains
    (`updateGains … "sign" …`: n²/P + n) are at least the worst-case aligned gain n². With growing positions
    they are smaller and the worst case does not give them (`SignCoherence`). -/
theorem upperSum_sq_sign {fi fo pos : Exp} {rk : Option RankSetting} {gs : List Exp} {nn : ℝ → ℕ} (hr : ∀ a, 0 ≤ r a)
    (hug : updateGains fi fo "sign" pos rk = pure gs) (hn : SizeUpper A r nn fi) {P : ℝ → ℝ}
    (hP : ∀ N : ℝ, 1 ≤ N → P N = N ^ val A r pos) {Cp : ℝ} (hCp : ∀ N : ℝ, 1 ≤ N → P N ≤ Cp) :
    UpperSum A r (fun N => (nn N : ℝ) ^ 2) gs := by
  obtain ⟨cn, hcn, hn⟩ := hn
  refine updateGains_sign_sound hr fi fo pos rk gs {} {} (run_of_pure hug {}) _ (fun N => N ^ val A r fi) P
    (fun N _ => rfl) hP (cn ^ 2 * Cp) fun N hN => ?_
  have hP0 : 0 < P N := by rw [hP N hN]; exact Real.rpow_pos_of_pos (by linarith) _
  have hn0 : 0 ≤ N ^ val A r fi := Real.rpow_nonneg (by linarith) _
  refine le_trans (pow_le_pow_left₀ (Nat.cast_nonneg _) (hn N hN) 2) ?_
  have h1 : (N ^ val A r fi) ^ 2 ≤ Cp * ((N ^ val A r fi) ^ 2 / P N) := by
    have e : (N ^ val A r fi) ^ 2 = P N * ((N ^ val A r fi) ^ 2 / P N) := by field_simp
    calc (N ^ val A r fi) ^ 2 = P N * ((N ^ val A r fi) ^ 2 / P N) := e
      _ ≤ Cp * ((N ^ val A r fi) ^ 2 / P N) :=
          mul_le_mul_of_nonneg_right (hCp N hN) (div_nonneg (sq_nonneg _) hP0.le)
  have hCp0 : 0 ≤ Cp := hP0.le.trans (hCp N hN)
  have h2 : 0 ≤ N ^ val A r fi := hn0
  calc (cn * N ^ val A r fi) ^ 2 = cn ^ 2 * (N ^ val A r fi) ^ 2 := by ring
    _ ≤ cn ^ 2 * (Cp * ((N ^ val A r fi) ^ 2 / P N)) := mul_le_mul_of_nonneg_left h1 (sq_nonneg _)
    _ ≤ cn ^ 2 * Cp * ((N ^ val A r fi) ^ 2 / P N + N ^ val A r fi) := by
        have : 0 ≤ cn ^ 2 * Cp * N ^ val A r fi := mul_nonneg (mul_nonneg (sq_nonneg _) hCp0) h2
        nlinarith

end TensorEngine.Rules.Actions
