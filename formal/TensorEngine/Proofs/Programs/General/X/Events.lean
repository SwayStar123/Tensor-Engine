import TensorEngine.Proofs.Programs.General.X.MlpNet

noncomputable section

namespace TensorEngine.Programs.GenX

/-- Solve an event recurrence whose event at each slot reads only earlier slots. -/
def events {P E : Type*} [Zero E] (ev : P → (ℕ → E) → ℕ → E) (p : P) (k : ℕ) : E :=
  ev p (fun b => if _h : b < k then events ev p b else 0) k
termination_by k
decreasing_by exact _h

theorem events_unfold {P E : Type*} [Zero E] (ev : P → (ℕ → E) → ℕ → E) (p : P) (k : ℕ) :
    events ev p k = ev p (fun b => if b < k then events ev p b else 0) k := by
  rw [events]
  simp only [dite_eq_ite]

/-- Event equality propagates along the causal read relation. -/
theorem events_congr {P E : Type*} [Zero E] {ev : P → (ℕ → E) → ℕ → E} {p q : P}
    {R : ℕ → Prop} (mono : ∀ {i k}, i < k → R k → R i)
    (causal : ∀ k (z z' : ℕ → E), R k → (∀ b < k, z b = z' b) → ev p z k = ev q z' k)
    (k : ℕ) (h : R k) : events ev p k = events ev q k := by
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    rw [events_unfold ev p, events_unfold ev q]
    exact causal k _ _ h fun b hb => by simp only [hb, ite_true, ih b hb (mono hb h)]

/-- A causal event may be evaluated with the full event array. -/
theorem events_eq {P E : Type*} [Zero E] {ev : P → (ℕ → E) → ℕ → E} {p : P} (k : ℕ)
    (causal : ∀ z z' : ℕ → E, (∀ b < k, z b = z' b) → ev p z k = ev p z' k) :
    events ev p k = ev p (events ev p) k := by
  rw [events_unfold]
  exact causal _ _ fun b hb => ite_eq_left hb

/-- The input map uses the G-vars and events of its current stage. -/
def eventInput (ev : {n : ℕ} → (Fin n → ℕ → ℝ) → (Fin n → ℕ → ℝ) → ℕ → Fin n → ℝ)
    (phi : ℕ → (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : InMap :=
  fun {_} k G j => phi k (eg (G j))
    (fun e => events (fun A z => ev A (fun i b => z b i)) (fun i => eg (G i)) e j)

section Columns

variable {m n K : ℕ} (mat : ℕ → Fin m) (tr : ℕ → Bool) (Ws : Idx m n → ℝ)
  (ev : {n : ℕ} → (Fin n → ℕ → ℝ) → (Fin n → ℕ → ℝ) → ℕ → Fin n → ℝ)
  (phi : ℕ → (ℕ → ℝ) → (ℕ → ℝ) → ℝ)

local notation "X" => eventInput ev phi
local notation "A" => fun i => eg (gvarsT mat tr X n K Ws i)
local notation "Z" => fun i e => events (fun a z => ev a (fun l b => z b l)) A e i

/-- A causal program input is unchanged by passing from the stage array to the full array. -/
theorem xin_eventInput {k : ℕ} (hk : k ≤ K) (j : Fin n)
    (causal : ∀ (a a' : Fin n → ℕ → ℝ), (∀ i b, b < k → a i b = a' i b) →
      phi k (a j) (fun e => events (fun a z => ev a (fun l b => z b l)) a e j) =
      phi k (a' j) (fun e => events (fun a z => ev a (fun l b => z b l)) a' e j)) :
    xin X (gvarsT mat tr X n k Ws) k j = phi k (A j) (Z j) := by
  have hres := gvarsT_restrict mat tr X Ws hk
  unfold xin
  simp only [le_refl, ↓reduceDIte]
  apply causal
  intro i b hb
  rw [← hres]
  simp only [eg, hb, lt_of_lt_of_le hb hk, ↓reduceDIte]
  rfl

/-- The executed column is the matrix use on its full-array input. -/
theorem eventInput_col {k : ℕ} (hk : k < K)
    (input : ∀ j, xin X (gvarsT mat tr X n k Ws) k j = phi k (A j) (Z j))
    (i : Fin n) :
    A i k = (if tr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (mat k)) (fun j => phi k (A j) (Z j))
      else Ops.linear (1 / Real.sqrt n) (blk Ws (mat k)) (fun j => phi k (A j) (Z j))) i := by
  simp only [eg, hk, ↓reduceDIte]
  rw [gvarsT_col mat tr X Ws hk i, funext input]

end Columns

end TensorEngine.Programs.GenX
