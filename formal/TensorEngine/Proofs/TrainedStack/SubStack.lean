/- A residual stack of SUBLAYERS (attention or MLP alike) under a stated Lipschitz hypothesis. The stack theorems of
   `TrainedDeep` read the block only through four pointwise bounds along the realised trajectory: the block's output
   (`F`), its shared and local channel changes (`U0`, `U1`), and the Lipschitz bound of its prop channel in the stream's
   change (`Λ`: ms db_P <= Λ ms s). This file states the depth recursion for ARBITRARY sublayers with exactly those bounds,
   so a stack whose blocks are [attention, MLP] pairs (or any other sublayers) is controlled as soon as each sublayer
   supplies them; the MLP sublayer's bounds are proved (`PNNet.blk_at`), the attention sublayer's are a HYPOTHESIS here.
   The Lipschitz hypothesis may hold only on a ball ms s <= S0 (softmax is locally Lipschitz in the scores): the
   Gronwall bound closes the ball by induction (`gronwall_ball`), which is the honest form of "attention is Lipschitz
   once the stream's change is bounded". -/
import Mathlib.Algebra.Field.GeomSum
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedDeep.Stream

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules

/-- Discrete Gronwall on a ball: if a_j <= A0 + β Σ_{l<j} a_l whenever a_l <= S0 for all l < j, and the Gronwall bound
    A0 (1 + β)^J is at most S0, then a_j <= A0 (1 + β)^j for all j <= J (and so a_j <= S0). -/
theorem gronwall_ball {a : ℕ → ℝ} {A0 β S0 : ℝ} (hA0 : 0 ≤ A0) (hβ : 0 ≤ β) (J : ℕ)
    (hS : A0 * (1 + β) ^ J ≤ S0) (h : ∀ j ≤ J, (∀ l < j, a l ≤ S0) → a j ≤ A0 + β * ∑ l ∈ range j, a l) :
    ∀ j ≤ J, a j ≤ A0 * (1 + β) ^ j := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    intro hj
    have hle : ∀ l < j, a l ≤ A0 * (1 + β) ^ l := fun l hl => ih l hl (by omega)
    have hS' : ∀ l < j, a l ≤ S0 := fun l hl =>
      (hle l hl).trans ((mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (by linarith) (by omega : l ≤ J)) hA0).trans hS)
    have hsum : β * ∑ l ∈ range j, a l ≤ β * ∑ l ∈ range j, A0 * (1 + β) ^ l :=
      mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun l hl => hle l (Finset.mem_range.1 hl)) hβ
    have hgeom : β * ∑ l ∈ range j, A0 * (1 + β) ^ l = A0 * ((1 + β) ^ j - 1) := by
      rw [← Finset.mul_sum]
      have := geom_sum_mul (1 + β) j
      rw [add_sub_cancel_left] at this
      calc β * (A0 * ∑ l ∈ range j, (1 + β) ^ l) = A0 * ((∑ l ∈ range j, (1 + β) ^ l) * β) := by ring
        _ = _ := by rw [this]
    calc a j ≤ A0 + β * ∑ l ∈ range j, a l := h j hj hS'
      _ ≤ A0 + A0 * ((1 + β) ^ j - 1) := by linarith
      _ = A0 * (1 + β) ^ j := by ring

/-! ### the sublayer stack -/

/-- A sublayer: its output and the three channels of its change, as functions of the stream and of the stream's change
    (carried in the prop channel). -/
structure Sub (n : ℕ) where
  b : (Fin n → ℝ) → Fin n → ℝ
  db : (Fin n → ℝ) → (Fin n → ℝ) → Fin 3 → Fin n → ℝ

variable {n : ℕ}

/-- The stream x_l and its change s_l before sublayer l: x_(l+1) = x_l + k b_l(x_l), s_(l+1) = s_l + k Σ_c db_l,c(x_l, s_l). -/
noncomputable def substate (S : ℕ → Sub n) (k : ℝ) (x0 s0 : Fin n → ℝ) : ℕ → (Fin n → ℝ) × (Fin n → ℝ)
  | 0 => (x0, s0)
  | l + 1 =>
    let p := substate S k x0 s0 l
    (fun i => p.1 i + k * (S l).b p.1 i,
     fun i => p.2 i + k * ((S l).db p.1 p.2 0 i + (S l).db p.1 p.2 1 i + (S l).db p.1 p.2 2 i))

noncomputable def subx (S : ℕ → Sub n) (k : ℝ) (x0 s0 : Fin n → ℝ) (l : ℕ) : Fin n → ℝ := (substate S k x0 s0 l).1
noncomputable def subs (S : ℕ → Sub n) (k : ℝ) (x0 s0 : Fin n → ℝ) (l : ℕ) : Fin n → ℝ := (substate S k x0 s0 l).2

section
variable (S : ℕ → Sub n) (k : ℝ) (x0 s0 : Fin n → ℝ)

theorem subx_succ (l : ℕ) :
    subx S k x0 s0 (l + 1) = fun i => subx S k x0 s0 l i + k * (S l).b (subx S k x0 s0 l) i := rfl

theorem subs_succ (l : ℕ) :
    subs S k x0 s0 (l + 1) = fun i => subs S k x0 s0 l i + k * ((S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 0 i
      + (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 1 i + (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2 i) := rfl

theorem subx_eq (j : ℕ) :
    subx S k x0 s0 j = fun i => x0 i + k * ∑ l ∈ range j, (S l).b (subx S k x0 s0 l) i := by
  induction j with
  | zero => funext i; simp [subx, substate]
  | succ j ih =>
    rw [subx_succ]; funext i
    show subx S k x0 s0 j i + k * (S j).b (subx S k x0 s0 j) i = _
    rw [congrFun ih i, Finset.sum_range_succ]; ring

theorem subs_eq (j : ℕ) :
    subs S k x0 s0 j = fun i => s0 i + (k * ∑ l ∈ range j, (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 0 i
      + k * ∑ l ∈ range j, (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 1 i
      + k * ∑ l ∈ range j, (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2 i) := by
  induction j with
  | zero => funext i; simp [subs, substate]
  | succ j ih =>
    rw [subs_succ]; funext i
    show subs S k x0 s0 j i + k * ((S j).db (subx S k x0 s0 j) (subs S k x0 s0 j) 0 i
      + (S j).db (subx S k x0 s0 j) (subs S k x0 s0 j) 1 i + (S j).db (subx S k x0 s0 j) (subs S k x0 s0 j) 2 i) = _
    rw [congrFun ih i]; simp only [Finset.sum_range_succ]; ring

end

/-- The four pointwise bounds of sublayer l along the realised trajectory: output F, shared U0, local U1, prop Lipschitz Λ. -/
def SubOK (S : ℕ → Sub n) (k : ℝ) (x0 s0 : Fin n → ℝ) (F U0 U1 Λ : ℝ) (l : ℕ) : Prop :=
  ms n ((S l).b (subx S k x0 s0 l)) ≤ F ∧ ms n ((S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 0) ≤ U0 ∧
    ms n ((S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 1) ≤ U1 ∧
    ms n ((S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2) ≤ Λ * ms n (subs S k x0 s0 l)

/-- **The stream's change through L arbitrary sublayers, on a ball.** If every sublayer l < L satisfies its four bounds
    whenever the stream's changes before it are all at most S0 (the Lipschitz hypothesis on the ball), and the Gronwall
    bound (4 ms s_0 + 4 k² L² (U0 + U1)) (1 + 4 k² L Λ)^L is at most S0, then for every j <= L
    ms s_j <= (4 ms s_0 + 4 k² L² (U0 + U1)) (1 + 4 k² L Λ)^j. No orthogonality: coherent depth sums. -/
theorem substack_ss_bound (S : ℕ → Sub n) (k : ℝ) (x0 s0 : Fin n → ℝ) {F U0 U1 Λ S0 : ℝ} (L : ℕ)
    (hU0 : 0 ≤ U0) (hU1 : 0 ≤ U1) (hΛ : 0 ≤ Λ)
    (hS : (4 * ms n s0 + 4 * (k ^ 2 * ((L : ℝ) ^ 2 * (U0 + U1)))) * (1 + 4 * k ^ 2 * L * Λ) ^ L ≤ S0)
    (hOK : ∀ l < L, (∀ l' ≤ l, ms n (subs S k x0 s0 l') ≤ S0) → SubOK S k x0 s0 F U0 U1 Λ l) :
    ∀ j ≤ L, ms n (subs S k x0 s0 j) ≤
      (4 * ms n s0 + 4 * (k ^ 2 * ((L : ℝ) ^ 2 * (U0 + U1)))) * (1 + 4 * k ^ 2 * L * Λ) ^ j := by
  have hk := sq_nonneg k
  have hL0 : (0 : ℝ) ≤ L := Nat.cast_nonneg _
  have hA0 : 0 ≤ 4 * ms n s0 + 4 * (k ^ 2 * ((L : ℝ) ^ 2 * (U0 + U1))) := by
    have := ms_nonneg n s0; positivity
  refine gronwall_ball (a := fun j => ms n (subs S k x0 s0 j)) hA0 (by positivity) L hS (fun j hj hball => ?_)
  -- the bounds of the sublayers l < j: needs ms s_l' <= S0 for l' <= l < j
  have hb : ∀ l ∈ range j, l < L := fun l hl => by have := Finset.mem_range.1 hl; omega
  have hOKj : ∀ l ∈ range j, SubOK S k x0 s0 F U0 U1 Λ l := fun l hl =>
    hOK l (hb l hl) (fun l' hl' => hball l' (by have := Finset.mem_range.1 hl; omega))
  have hjL : (j : ℝ) ≤ L := by exact_mod_cast hj
  have hj0 : (0 : ℝ) ≤ j := Nat.cast_nonneg _
  have hjj : (j : ℝ) * j ≤ L ^ 2 := by nlinarith
  have hS0 : ms n (fun i => ∑ l ∈ range j, (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 0 i) ≤ (L : ℝ) ^ 2 * U0 := by
    have h1 := ms_sum_range_le n j (fun l => (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 0)
    have h2 : ∑ l ∈ range j, ms n ((S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 0) ≤ j * U0 := by
      calc _ ≤ ∑ _l ∈ range j, U0 := Finset.sum_le_sum fun l hl => (hOKj l hl).2.1
        _ = _ := by simp
    calc _ ≤ (j : ℝ) * (j * U0) := h1.trans (mul_le_mul_of_nonneg_left h2 hj0)
      _ ≤ (L : ℝ) ^ 2 * U0 := by nlinarith
  have hS1 : ms n (fun i => ∑ l ∈ range j, (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 1 i) ≤ (L : ℝ) ^ 2 * U1 := by
    have h1 := ms_sum_range_le n j (fun l => (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 1)
    have h2 : ∑ l ∈ range j, ms n ((S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 1) ≤ j * U1 := by
      calc _ ≤ ∑ _l ∈ range j, U1 := Finset.sum_le_sum fun l hl => (hOKj l hl).2.2.1
        _ = _ := by simp
    calc _ ≤ (j : ℝ) * (j * U1) := h1.trans (mul_le_mul_of_nonneg_left h2 hj0)
      _ ≤ (L : ℝ) ^ 2 * U1 := by nlinarith
  have hSP : ms n (fun i => ∑ l ∈ range j, (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2 i)
      ≤ L * Λ * ∑ l ∈ range j, ms n (subs S k x0 s0 l) := by
    have h1 := ms_sum_range_le n j (fun l => (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2)
    have h2 : ∑ l ∈ range j, ms n ((S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2)
        ≤ Λ * ∑ l ∈ range j, ms n (subs S k x0 s0 l) := by
      rw [Finset.mul_sum]
      exact Finset.sum_le_sum fun l hl => (hOKj l hl).2.2.2
    have h3 : 0 ≤ ∑ l ∈ range j, ms n ((S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2) :=
      Finset.sum_nonneg fun l _ => ms_nonneg _ _
    calc _ ≤ (j : ℝ) * ∑ l ∈ range j, ms n ((S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2) := h1
      _ ≤ (L : ℝ) * ∑ l ∈ range j, ms n ((S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2) :=
          mul_le_mul_of_nonneg_right hjL h3
      _ ≤ (L : ℝ) * (Λ * ∑ l ∈ range j, ms n (subs S k x0 s0 l)) := mul_le_mul_of_nonneg_left h2 hL0
      _ = _ := by ring
  -- the split of s_j
  have hsplit : ms n (subs S k x0 s0 j) ≤ 4 * ms n s0
      + 4 * (k ^ 2 * ms n (fun i => ∑ l ∈ range j, (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 0 i))
      + 4 * (k ^ 2 * ms n (fun i => ∑ l ∈ range j, (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 1 i))
      + 4 * (k ^ 2 * ms n (fun i => ∑ l ∈ range j, (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2 i)) := by
    rw [subs_eq S k x0 s0 j]
    have h := ms_add4 n s0 (fun i => k * ∑ l ∈ range j, (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 0 i)
      (fun i => k * ∑ l ∈ range j, (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 1 i)
      (fun i => k * ∑ l ∈ range j, (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2 i)
    rw [ms_smul, ms_smul, ms_smul] at h
    have e : (fun i => s0 i + (k * ∑ l ∈ range j, (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 0 i
        + k * ∑ l ∈ range j, (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 1 i
        + k * ∑ l ∈ range j, (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2 i))
        = fun i => s0 i + k * ∑ l ∈ range j, (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 0 i
        + k * ∑ l ∈ range j, (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 1 i
        + k * ∑ l ∈ range j, (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2 i := by
      funext i; ring
    rw [e]; exact h
  have e1 := mul_le_mul_of_nonneg_left hS0 hk
  have e2 := mul_le_mul_of_nonneg_left hS1 hk
  have e3 := mul_le_mul_of_nonneg_left hSP hk
  show ms n (subs S k x0 s0 j) ≤ _ + _ * ∑ l ∈ range j, ms n (subs S k x0 s0 l)
  nlinarith

/-- The base-point stream through L sublayers whose outputs have ms <= F (given the changes' ball): ms x_j <= 2 ms x_0 + 2 k² L² F. -/
theorem substack_xs_bound (S : ℕ → Sub n) (k : ℝ) (x0 s0 : Fin n → ℝ) {F U0 U1 Λ : ℝ} (L : ℕ) (hF : 0 ≤ F)
    (hOK : ∀ l < L, SubOK S k x0 s0 F U0 U1 Λ l) {j : ℕ} (hj : j ≤ L) :
    ms n (subx S k x0 s0 j) ≤ 2 * ms n x0 + 2 * (k ^ 2 * ((L : ℝ) ^ 2 * F)) := by
  rw [subx_eq S k x0 s0 j]
  have h1 := ms_add2 n x0 (fun i => k * ∑ l ∈ range j, (S l).b (subx S k x0 s0 l) i)
  rw [ms_smul] at h1
  have h2 := ms_sum_range_le n j (fun l => (S l).b (subx S k x0 s0 l))
  have h3 : ∑ l ∈ range j, ms n ((S l).b (subx S k x0 s0 l)) ≤ j * F := by
    calc _ ≤ ∑ _l ∈ range j, F := Finset.sum_le_sum fun l hl =>
          (hOK l (by have := Finset.mem_range.1 hl; omega)).1
      _ = j * F := by simp
  have hjL : (j : ℝ) ≤ L := by exact_mod_cast hj
  have hj0 : (0 : ℝ) ≤ j := Nat.cast_nonneg _
  have h4 : (j : ℝ) * (j * F) ≤ (L : ℝ) ^ 2 * F := by
    have : (j : ℝ) * j ≤ L ^ 2 := by nlinarith
    nlinarith
  have hk := sq_nonneg k
  have h5 : ms n (fun i => ∑ l ∈ range j, (S l).b (subx S k x0 s0 l) i) ≤ (L : ℝ) ^ 2 * F :=
    h2.trans ((mul_le_mul_of_nonneg_left h3 hj0).trans h4)
  nlinarith [mul_le_mul_of_nonneg_left h5 hk]

/-- **Uniform in the depth**: if k² L² Λ <= c1 and k² L² (U0 + U1) <= c2 (alpha = 1: k = O(1/L) and O(1) constants), then
    ms s_j <= (4 ms s_0 + 4 c2) exp(4 c1) for every j <= L, provided that bound is at most S0 (the ball). -/
theorem substack_ss_uniform (S : ℕ → Sub n) (k : ℝ) (x0 s0 : Fin n → ℝ) {F U0 U1 Λ S0 c1 c2 : ℝ} (L : ℕ) (hL : 0 < L)
    (hU0 : 0 ≤ U0) (hU1 : 0 ≤ U1) (hΛ : 0 ≤ Λ) (hc1 : k ^ 2 * (L : ℝ) ^ 2 * Λ ≤ c1)
    (hc2 : k ^ 2 * (L : ℝ) ^ 2 * (U0 + U1) ≤ c2) (hS : (4 * ms n s0 + 4 * c2) * Real.exp (4 * c1) ≤ S0)
    (hOK : ∀ l < L, (∀ l' ≤ l, ms n (subs S k x0 s0 l') ≤ S0) → SubOK S k x0 s0 F U0 U1 Λ l) :
    ∀ j ≤ L, ms n (subs S k x0 s0 j) ≤ (4 * ms n s0 + 4 * c2) * Real.exp (4 * c1) := by
  have hLR : (0 : ℝ) < L := by exact_mod_cast hL
  have hk := sq_nonneg k
  have hms := ms_nonneg n s0
  set A0 := 4 * ms n s0 + 4 * (k ^ 2 * ((L : ℝ) ^ 2 * (U0 + U1))) with hA0
  have hc2n : 0 ≤ c2 := le_trans (by positivity) hc2
  have hA0le : A0 ≤ 4 * ms n s0 + 4 * c2 := by rw [hA0]; nlinarith
  have hA0n : 0 ≤ A0 := by rw [hA0]; positivity
  set β := 4 * k ^ 2 * L * Λ with hβ
  have hβn : 0 ≤ β := by rw [hβ]; positivity
  have hpow : ∀ j ≤ L, (1 + β) ^ j ≤ Real.exp (4 * c1) := fun j hj => by
    have h1 : (1 + β) ^ j ≤ (1 + β) ^ L := pow_le_pow_right₀ (by linarith) hj
    have h2 : β = (4 * (k ^ 2 * (L : ℝ) ^ 2 * Λ)) / L := by rw [hβ]; field_simp
    have h3 := one_add_pow_le_exp (c := 4 * (k ^ 2 * (L : ℝ) ^ 2 * Λ)) (L := (L : ℝ)) (by positivity) hLR
      (le_refl (L : ℝ))
    rw [← h2] at h3
    exact h1.trans (h3.trans (Real.exp_le_exp.2 (by linarith)))
  have hbound : A0 * (1 + β) ^ L ≤ S0 :=
    (mul_le_mul hA0le (hpow L le_rfl) (pow_nonneg (by linarith) L) (by positivity)).trans hS
  intro j hj
  have := substack_ss_bound S k x0 s0 (F := F) (Λ := Λ) (S0 := S0) L hU0 hU1 hΛ hbound hOK j hj
  exact this.trans (mul_le_mul hA0le (hpow j hj) (pow_nonneg (by linarith) j) (by positivity))

end TensorEngine.Rules.TrainedDeep
