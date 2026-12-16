/- Integrating the coordinates of a prefix from the last down: one backward chain for any oscillation predicate whose
one-step lemma moves the row weights by the transition weights, the weights unrolling to the read-path budget. -/
import TensorEngine.Proofs.DyckTracking.Control
import TensorEngine.Proofs.DyckTracking.Paths

open Finset

noncomputable section

namespace TensorEngine.DyckTracking

variable {ι Ω : Type} {T : ℕ → Type} {O : ∀ j, ℝ → ℕ → (Ω → ℕ → ℝ) → T j → Prop}
  {R : ι → ∀ j, T j → T (j + 1) → Prop} {ρ : ι → ℝ} {bw : ι → ℕ → ℕ → ℝ} {k : ℕ}

variable (O R ρ bw) in
/-- One backward step from the level `j + 1` to `j`: an oscillation maps to an oscillation with amplitude times a
polynomial constant, the weights grow by the transition weights, and the two tests are related by `R`. -/
def ChainStep (j : ℕ) : Prop :=
  ∀ q : ℕ, ∃ (q' : ℕ) (c : ι → ℝ), Ctl ρ c ∧ ∀ (i : ι) (A : ℝ) (w : Ω → ℕ → ℝ) (F : T (j + 1)),
    O (j + 1) A q w F → ∃ (w' : Ω → ℕ → ℝ) (F' : T j), O j (A * c i) q' w' F' ∧
      (∀ a l, w' a l ≤ w a l + bw i j l * w a j) ∧ R i j F' F

variable (O R ρ bw k) in
/-- Every level of the chain from an oscillation at the level `k` is an oscillation with amplitude polynomial in the
size, and the weights are bounded by the read-path budget. -/
def LevelChain [∀ j, Inhabited (T j)] : Prop :=
  ∀ q : ℕ, ∃ (B : ℝ) (c : ℕ) (r : ℕ → ℕ), 0 ≤ B ∧ ∀ (i : ι) (A : ℝ) (w : Ω → ℕ → ℝ) (F : T k),
    O k A q w F → ∃ (G : ∀ j, T j) (v : ℕ → Ω → ℕ → ℝ), G k = F ∧
      (∀ j ≤ k, O j (A * B * ρ i ^ c) (r j) (v j) (G j)) ∧
      (∀ j ≤ k, ∀ a, ∀ t < j, v j a t ≤ wbudget (bw i) k t (w a)) ∧ ∀ j < k, R i j (G j) (G (j + 1))

theorem levelChain [∀ j, Inhabited (T j)]
    (hrelax : ∀ j A A' q w (F : T j), O j A q w F → A ≤ A' → O j A' q w F)
    (hnn : ∀ j A q w (F : T j), O j A q w F → 0 ≤ A ∧ ∀ a l, 0 ≤ w a l)
    (h1 : ∀ i, 1 ≤ ρ i) (hb : ∀ i, ∀ j < k, ∀ l, 0 ≤ bw i j l) (hs : ∀ j < k, ChainStep O R ρ bw j) :
    LevelChain O R ρ bw k := by
  induction k with
  | zero =>
    refine fun q => ⟨1, 0, fun _ => q, zero_le_one, fun i A w F hF => ?_⟩
    refine ⟨Function.update (fun _ => default) 0 F, fun _ => w, Function.update_self _ _ _, fun j hj => ?_,
      fun j hj a t ht => ?_, fun j hj => (Nat.not_lt_zero _ hj).elim⟩
    · obtain rfl : j = 0 := Nat.le_zero.mp hj
      rw [Function.update_self]
      simpa using hF
    · exact (Nat.not_lt_zero _ (ht.trans_le hj)).elim
  | succ k ih =>
    intro q
    obtain ⟨q', c, ⟨C₀, e₀, hC₀, hcc⟩, hstep⟩ := hs k (Nat.lt_succ_self k) q
    have hbk : ∀ i, ∀ j < k, ∀ l, 0 ≤ bw i j l := fun i j hj => hb i j (hj.trans (Nat.lt_succ_self k))
    have hsk : ∀ j < k, ChainStep O R ρ bw j := fun j hj => hs j (hj.trans (Nat.lt_succ_self k))
    obtain ⟨B, e, r, hB, hq⟩ := ih hbk hsk q'
    refine ⟨1 + C₀ * B, e₀ + e, fun j => if j = k + 1 then q else r j, by positivity, fun i A w F hF => ?_⟩
    obtain ⟨w', F', hF', hw', hval⟩ := hstep i A w F hF
    obtain ⟨G, v, hGk, hG, hv, hrel⟩ := hq i _ _ _ hF'
    obtain ⟨hA, hw0⟩ := hnn _ _ _ _ _ hF
    have hρ : 0 < ρ i := zero_lt_one.trans_le (h1 i)
    have hρe : 1 ≤ ρ i ^ (e₀ + e) := one_le_pow₀ (h1 i)
    have hCB : 0 ≤ C₀ * B := mul_nonneg hC₀ hB
    refine ⟨Function.update G (k + 1) F, Function.update v (k + 1) w, Function.update_self _ _ _, fun j hj => ?_,
      fun j hj a t ht => ?_, fun j hj => ?_⟩
    · rcases hj.lt_or_eq with hj | rfl
      · rw [Function.update_of_ne hj.ne, Function.update_of_ne hj.ne]
        beta_reduce
        rw [ite_eq_right_iff.2 fun e => absurd e hj.ne]
        refine hrelax _ _ _ _ _ _ (hG j (Nat.le_of_lt_succ hj)) ?_
        have hci : c i ≤ C₀ * ρ i ^ e₀ := (le_abs_self _).trans (hcc i)
        calc A * c i * B * ρ i ^ e ≤ A * (C₀ * ρ i ^ e₀) * B * ρ i ^ e := by gcongr
          _ = A * (C₀ * B) * ρ i ^ (e₀ + e) := by ring
          _ ≤ A * (1 + C₀ * B) * ρ i ^ (e₀ + e) := by
            gcongr
            linarith
      · rw [Function.update_self, Function.update_self]
        beta_reduce
        rw [ite_eq_left_iff.2 fun e => absurd rfl e]
        refine hrelax _ _ _ _ _ _ hF ?_
        calc A = A * 1 * 1 := by ring
          _ ≤ A * (1 + C₀ * B) * ρ i ^ (e₀ + e) := by
            gcongr
            linarith
    · rcases hj.lt_or_eq with hj | rfl
      · rw [Function.update_of_ne hj.ne]
        refine (hv j (Nat.le_of_lt_succ hj) a t ht).trans ?_
        rw [← wbudget_step (ht.trans_le (Nat.le_of_lt_succ hj)) (w a)]
        exact wbudget_mono (hbk i) fun l => hw' a l
      · rw [Function.update_self]
        exact le_wbudget (hb i) ht (hw0 a)
    · rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
      · rw [Function.update_of_ne (by omega : j ≠ k + 1), Function.update_of_ne (by omega : j + 1 ≠ k + 1)]
        exact hrel j hj
      · rw [Function.update_of_ne (by omega : j ≠ j + 1), Function.update_self, hGk]
        exact hval

end TensorEngine.DyckTracking
