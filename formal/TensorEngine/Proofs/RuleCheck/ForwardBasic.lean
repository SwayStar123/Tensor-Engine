/- The part of `Proofs/RuleCheck/Forward.lean` with the lemmas that use neither the proven claims nor the rule model. -/
import TensorEngine.Proofs.RuleCheck.Scale

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

/-- Nonnegative for N ≥ 1 (a second moment). -/
def Nonneg (q : ℝ → ℝ) : Prop := ∀ N : ℝ, 1 ≤ N → 0 ≤ q N

theorem run_bind_ok {α β : Type} (m : RuleM α) (f : α → RuleM β) (s : Effects) (ts : β) (s' : Effects)
    (h : (m >>= f).run s = .ok (ts, s')) : ∃ a s1, (f a).run s1 = .ok (ts, s') := by
  rw [StateT.run_bind] at h
  cases hm : m.run s with
  | error e => rw [hm] at h; cases h
  | ok v => rw [hm] at h; exact ⟨v.1, v.2, h⟩

theorem count_nonneg {n : ℝ → ℝ} {e : Exp} (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r e) : Nonneg n :=
  fun N hN => by rw [hn N hN]; exact Real.rpow_nonneg (by linarith) _

theorem sq_rpow_half {n : ℝ} (hn : 0 ≤ n) : (n ^ 2) ^ ((1 : ℝ) / 2) = n := by
  rw [← Real.rpow_natCast, ← Real.rpow_mul hn]; norm_num

/-- The output scale of a one-input op that does not change the mean square (beyond a constant factor): the rule's
    term is the input's exponent. Used for rope, stream, expand, reshape, the homogeneous activations. -/
theorem upper_of_single {qx qy : ℝ → ℝ} {x : Exp} (hx : Upper A r qx x) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * qx N) (h0 : Nonneg qx) : Upper A r qy x := by
  obtain ⟨C, hC0, hC⟩ := upper_nonneg_const hx
  refine ⟨max K 0 * C, fun N hN => ?_⟩
  calc qy N ≤ K * qx N := hid N hN
    _ ≤ max K 0 * qx N := mul_le_mul_of_nonneg_right (le_max_left _ _) (h0 N hN)
    _ ≤ max K 0 * (C * N ^ (2 * val A r x)) := mul_le_mul_of_nonneg_left (hC N hN) (le_max_right _ _)
    _ = _ := by ring

end TensorEngine.Rules
