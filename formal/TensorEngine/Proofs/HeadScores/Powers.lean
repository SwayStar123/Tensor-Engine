/- The log-power bookkeeping of P43's unconditional bound (`claims/head_scores.py`). -/
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

namespace TensorEngine.HeadScores

/-- Degrees c_{t+1} = 5 c_t (the pair difference), v_{t+1} = c_t (values), k_{t+1} = k_t + c_t + v_t (queries / keys)
    from c_0 = v_0 = k_0 = 1 solve to 2 k_{t+1} = 3 (5^t + 1). -/
theorem power_recursion (c v k : ℕ → ℕ) (hc0 : c 0 = 1) (hv0 : v 0 = 1) (hk0 : k 0 = 1)
    (hc : ∀ t, c (t + 1) = 5 * c t) (hv : ∀ t, v (t + 1) = c t) (hk : ∀ t, k (t + 1) = k t + c t + v t) :
    ∀ t, 2 * k (t + 1) = 3 * (5 ^ t + 1) := by
  have hc' : ∀ t, c t = 5 ^ t := fun t => by
    induction t with
    | zero => exact hc0
    | succ t ih => rw [hc, ih, pow_succ, mul_comm]
  intro t
  induction t with
  | zero =>
    rw [hk, hk0, hc0, hv0]
    norm_num
  | succ t ih =>
    rw [hk (t + 1), hv, hc', hc', pow_succ]
    omega

/-- The sequences exist (the hypotheses are satisfiable) and give k = 3, 9, 39, 189 at t = 1..4. -/
theorem power_witness : ∃ c v k : ℕ → ℕ, c 0 = 1 ∧ v 0 = 1 ∧ k 0 = 1 ∧ (∀ t, c (t + 1) = 5 * c t) ∧
    (∀ t, v (t + 1) = c t) ∧ (∀ t, k (t + 1) = k t + c t + v t) ∧
    k 1 = 3 ∧ k 2 = 9 ∧ k 3 = 39 ∧ k 4 = 189 := by
  let c : ℕ → ℕ := fun t => 5 ^ t
  let v : ℕ → ℕ := fun t => if t = 0 then 1 else 5 ^ (t - 1)
  let k : ℕ → ℕ := fun t => if t = 0 then 1 else 3 * (5 ^ (t - 1) + 1) / 2
  refine ⟨c, v, k, rfl, rfl, rfl, fun t => by simp [c, pow_succ, mul_comm], fun t => by simp [v, c],
    fun t => ?_, by decide, by decide, by decide, by decide⟩
  rcases t with _ | t
  · decide
  · simp only [k, c, v, Nat.add_sub_cancel, Nat.succ_ne_zero, ↓reduceIte, pow_succ]
    omega
