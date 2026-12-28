/- The executed delta-rule scan's state (`Ops.deltaRuleScan`) as a recursion, and the deterministic identities of one
   erasing step behind `DeltaRule.predict`'s ψ and the current-key read (`delta_rule_self_read`). -/
import TensorEngine.OpsReal.Recurrence
import TensorEngine.Proofs.Recurrence.Identities

open Finset

namespace TensorEngine.DeltaMemory

open TensorEngine.Ops

/-- The scan's state after its first `s` positions from `init`: `deltaRuleScan`'s `stateAt t` is `s = t + 1` from 0. -/
def deltaRuleState {T dk dv : ℕ} (erase : Bool) (k : Fin T → Fin dk → ℝ) (v : Fin T → Fin dv → ℝ)
    (decay : Fin T → Fin dk → ℝ) (beta : Fin T → ℝ) (init : Fin dk → Fin dv → ℝ) (s : ℕ) :
    Fin dk → Fin dv → ℝ :=
  ((List.finRange T).take s).foldl (fun state p => deltaRuleStep erase (k p) (v p) (decay p) (beta p) state) init

/-- The executed scan reads `q t` against `deltaRuleState` after `t + 1` positions from the zero state. -/
theorem deltaRuleScan_eq_state {T dk dv : ℕ} (erase : Bool) (q k : Fin T → Fin dk → ℝ) (v : Fin T → Fin dv → ℝ)
    (decay : Fin T → Fin dk → ℝ) (beta : Fin T → ℝ) (t : Fin T) (j : Fin dv) :
    deltaRuleScan erase q k v decay beta t j =
      ∑ i, q t i * deltaRuleState erase k v decay beta (fun _ _ => 0) (t.val + 1) i j := by
  simp [deltaRuleScan, deltaRuleState, sumFin_eq_sum]

@[simp] theorem deltaRuleState_zero {T dk dv : ℕ} (erase : Bool) (k : Fin T → Fin dk → ℝ) (v : Fin T → Fin dv → ℝ)
    (decay : Fin T → Fin dk → ℝ) (beta : Fin T → ℝ) (init : Fin dk → Fin dv → ℝ) :
    deltaRuleState erase k v decay beta init 0 = init := by
  simp [deltaRuleState]

/-- One more position applies the executed step at position `s`. -/
theorem deltaRuleState_succ {T dk dv : ℕ} (erase : Bool) (k : Fin T → Fin dk → ℝ) (v : Fin T → Fin dv → ℝ)
    (decay : Fin T → Fin dk → ℝ) (beta : Fin T → ℝ) (init : Fin dk → Fin dv → ℝ) {s : ℕ} (hs : s < T) :
    deltaRuleState erase k v decay beta init (s + 1) =
      deltaRuleStep erase (k ⟨s, hs⟩) (v ⟨s, hs⟩) (decay ⟨s, hs⟩) (beta ⟨s, hs⟩)
        (deltaRuleState erase k v decay beta init s) := by
  simp [deltaRuleState, List.take_add_one, List.foldl_append, hs]

/-- `deltaRuleState_succ` at a position `p`. -/
theorem deltaRuleState_succ_fin {T dk dv : ℕ} (erase : Bool) (k : Fin T → Fin dk → ℝ) (v : Fin T → Fin dv → ℝ)
    (decay : Fin T → Fin dk → ℝ) (beta : Fin T → ℝ) (init : Fin dk → Fin dv → ℝ) (p : Fin T) :
    deltaRuleState erase k v decay beta init (p.val + 1) =
      deltaRuleStep erase (k p) (v p) (decay p) (beta p) (deltaRuleState erase k v decay beta init p.val) :=
  deltaRuleState_succ erase k v decay beta init p.isLt

/-- The executed step with the erasure switch as a number `e = if erase then 1 else 0` (the claims' form). -/
lemma deltaRuleStep_apply_e {n m : ℕ} (erase : Bool) (k : Fin n → ℝ) (v : Fin m → ℝ) (decay : Fin n → ℝ) (β : ℝ)
    (S : Fin n → Fin m → ℝ) (i : Fin n) (j : Fin m) :
    deltaRuleStep erase k v decay β S i j =
      decay i * S i j - (if erase then 1 else 0) * β * k i * ∑ l, k l * (decay l * S l j) + β * k i * v j := by
  rw [deltaRuleStep_apply]
  cases erase <;> simp

/-- An erasing step with key `r u`, channel decay `decay`, beta `b`, entrywise. -/
lemma erase_step_apply {n m : ℕ} (r b : ℝ) (u : Fin n → ℝ) (v : Fin m → ℝ) (decay : Fin n → ℝ)
    (S : Fin n → Fin m → ℝ) (i : Fin n) (j : Fin m) :
    deltaRuleStep true (r • u) v decay b S i j =
      decay i * S i j + u i * (-(b * r ^ 2) * ∑ c, u c * (decay c * S c j) + b * r * v j) := by
  rw [deltaRuleStep_apply]
  simp only [↓reduceIte, Pi.smul_apply, smul_eq_mul]
  have h : ∑ c, r * u c * (decay c * S c j) = r * ∑ c, u c * (decay c * S c j) := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun c _ => by ring
  rw [h]
  ring

/-- The executed erasing step's column energy (`delta_rule_contraction` with a unit key direction): with
    `‖u‖ = 1`, `y = decay ⊙ S[:, j]`, `w = uᵀ y`, `‖S'[:, j]‖² = ‖y‖² − r² b(2 − b r²) w² + 2r b(1 − b r²) w v_j +
    r² b² v_j²`. -/
theorem erase_step_col_sq {n m : ℕ} (r b : ℝ) (u : Fin n → ℝ) (hu : ∑ i, u i ^ 2 = 1) (v : Fin m → ℝ)
    (decay : Fin n → ℝ) (S : Fin n → Fin m → ℝ) (j : Fin m) :
    ∑ i, (deltaRuleStep true (r • u) v decay b S i j) ^ 2 =
      ∑ i, (decay i * S i j) ^ 2 - r ^ 2 * (b * (2 - b * r ^ 2)) * (∑ i, u i * (decay i * S i j)) ^ 2
        + 2 * r * (b * (1 - b * r ^ 2)) * (∑ i, u i * (decay i * S i j)) * v j + r ^ 2 * b ^ 2 * v j ^ 2 := by
  set w := ∑ i, u i * (decay i * S i j)
  -- the erased part's energy is `delta_rule_contraction`'s identity at e = 1 with the key r u
  have hk : ∑ i, (r • u) i ^ 2 = r ^ 2 := by
    simp only [Pi.smul_apply, smul_eq_mul, mul_pow, ← Finset.mul_sum, hu, mul_one]
  have hw : ∑ l, (r • u) l * (decay l * S l j) = r * w := by
    simp only [w, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun l _ => by ring
  have hc := (delta_rule_contraction_identity_holds n 1 b 0 decay (r • u) (fun i => S i j)).1
  simp only [hk, hw] at hc
  set A := fun i => decay i * S i j - 1 * b * (r • u) i * (r * w)
  have hA : ∑ i, u i * A i = w * (1 - b * r ^ 2) := by
    have h : ∀ i, u i * A i = u i * (decay i * S i j) - b * r ^ 2 * w * u i ^ 2 := fun i => by
      simp only [A, Pi.smul_apply, smul_eq_mul]
      ring
    simp only [h, Finset.sum_sub_distrib, ← Finset.mul_sum, hu]
    ring
  -- the write adds b r v_j u_i to the erased column
  have hsplit : ∑ i, (deltaRuleStep true (r • u) v decay b S i j) ^ 2
      = ∑ i, A i ^ 2 + 2 * (b * r * v j) * ∑ i, u i * A i + (b * r * v j) ^ 2 * ∑ i, u i ^ 2 := by
    simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by
      rw [erase_step_apply]
      simp only [A, w, Pi.smul_apply, smul_eq_mul]
      ring
  rw [hsplit, hc, hA, hu]
  ring

/-- Current-key read, the claim `delta_rule_self_read` on the executed step: reading it with its own key gives
    `kᵀ S' = (1 − e θ) kᵀ (D S) + θ v`, `θ = β ‖k‖²`, `e = if erase then 1 else 0`, for any channel decay `D`. -/
theorem step_self_read {n m : ℕ} (erase : Bool) (k : Fin n → ℝ) (v : Fin m → ℝ) (decay : Fin n → ℝ) (β : ℝ)
    (S : Fin n → Fin m → ℝ) (j : Fin m) :
    ∑ i, k i * deltaRuleStep erase k v decay β S i j =
      (1 - (if erase then 1 else 0) * β * ∑ i, k i ^ 2) * ∑ i, k i * (decay i * S i j)
        + β * (∑ i, k i ^ 2) * v j := by
  simp only [deltaRuleStep_apply_e]
  exact (delta_rule_self_read_identity_holds n m _ β decay k v S j).1

/-- The current-key read on the executed scan: with `q = k` and erasure, the read at `t` is
    `(1 − θ_t) k_tᵀ D_t S_{t−1} + θ_t v_t`. -/
theorem deltaRuleScan_self_read {T n m : ℕ} (k : Fin T → Fin n → ℝ) (v : Fin T → Fin m → ℝ)
    (decay : Fin T → Fin n → ℝ) (beta : Fin T → ℝ) (t : Fin T) (j : Fin m) :
    deltaRuleScan true k k v decay beta t j =
      (1 - beta t * ∑ i, k t i ^ 2) *
          ∑ i, k t i * (decay t i * deltaRuleState true k v decay beta (fun _ _ => 0) t.val i j)
        + beta t * (∑ i, k t i ^ 2) * v t j := by
  rw [deltaRuleScan_eq_state, deltaRuleState_succ_fin, step_self_read]
  simp

/-- The current-key read's corollary: at `θ_t = β_t ‖k_t‖² = 1` the current-key read returns the current value
    exactly. -/
theorem deltaRuleScan_self_read_eq_value {T n m : ℕ} (k : Fin T → Fin n → ℝ) (v : Fin T → Fin m → ℝ)
    (decay : Fin T → Fin n → ℝ) (beta : Fin T → ℝ) (t : Fin T) (h : beta t * ∑ i, k t i ^ 2 = 1) (j : Fin m) :
    deltaRuleScan true k k v decay beta t j = v t j := by
  rw [deltaRuleScan_self_read, h]
  ring

/-- Unit keys `e₀, e₁` at positions 0, 1. -/
def unitKeys : Fin 2 → Fin 2 → ℝ := fun t i => if t = i then 1 else 0

/-- Witness for the current-key read: a 2-step scan with keys `e₀, e₁`, beta 1, values 3 and 5: the current-key read is
    5 while the state also holds the first write. -/
theorem deltaRuleScan_self_read_witness :
    deltaRuleScan (dv := 1) true unitKeys unitKeys (fun t _ => if t = 0 then 3 else 5) (fun _ _ => 1)
        (fun _ => 1) 1 0 = 5 ∧
      deltaRuleState (dv := 1) true unitKeys (fun t _ => if t = 0 then 3 else 5) (fun _ _ => 1) (fun _ => 1)
        (fun _ _ => 0) 2 0 0 = 3 := by
  constructor
  · refine (deltaRuleScan_self_read_eq_value _ _ _ _ 1 ?_ 0).trans ?_ <;> simp [unitKeys]
  · rw [deltaRuleState_succ (s := 1) _ _ _ _ _ _ (by norm_num), deltaRuleState_succ (s := 0) _ _ _ _ _ _ (by norm_num)]
    simp [deltaRuleStep_apply, unitKeys]

/-- No erasure, no decay: the state after all `T` positions is the weighted sum of writes `Σ_p β_p k_p v_pᵀ`. -/
theorem deltaRuleState_noErase {T n m : ℕ} (k : Fin T → Fin n → ℝ) (v : Fin T → Fin m → ℝ) (beta : Fin T → ℝ)
    {s : ℕ} (hs : s ≤ T) (i : Fin n) (j : Fin m) :
    deltaRuleState false k v (fun _ _ => 1) beta (fun _ _ => 0) s i j =
      ∑ p, if p.val < s then beta p * k p i * v p j else 0 := by
  induction s with
  | zero => simp
  | succ s ih =>
    rw [deltaRuleState_succ _ _ _ _ _ _ hs, deltaRuleStep_apply, ih (by omega)]
    simp only [Bool.false_eq_true, ↓reduceIte, one_mul]
    have h : ∀ p : Fin T, (if p.val < s + 1 then beta p * k p i * v p j else 0) =
        (if p.val < s then beta p * k p i * v p j else 0) +
          if p = ⟨s, hs⟩ then beta p * k p i * v p j else 0 := by
      intro p
      by_cases h1 : p.val < s
      · have : p ≠ ⟨s, hs⟩ := fun e => by simp [e] at h1
        simp [h1, this, Nat.lt_succ_of_lt h1]
      · by_cases h2 : p = ⟨s, hs⟩
        · subst h2
          simp
        · have : ¬ p.val < s + 1 := fun h3 => h2 (Fin.ext (show p.val = s by omega))
          simp [h1, h2, this]
    rw [Finset.sum_congr rfl fun p _ => h p, Finset.sum_add_distrib, Finset.sum_ite_eq']
    simp [mul_assoc]

end TensorEngine.DeltaMemory
