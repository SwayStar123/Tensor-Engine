/- A residual stack of SUBLAYERS (attention or MLP alike) on a SEQUENCE stream. The stream is T token vectors, measured by
   `mxs`, the largest token mean square (the prefix maximum at the last position: causal attention moves output i by its
   inputs at every j <= i, so a bound in the token's own movement or in the token average is not T-uniform). The stack
   theorems read a sublayer only through four pointwise bounds along the realised trajectory: its output (`F`), its shared
   and local channel changes (`U0`, `U1`), and the Lipschitz bound of its prop channel in the stream's change
   (`Λ`: mxs db_P <= Λ mxs s). The attention and MLP sublayers' bounds are proved globally (`AttnSub.lean`,
   `MlpSub.lean`; the exact pair stack in `PairStack.lean`). The hypothesis may hold only on a ball mxs s <= S0: the Gronwall bound closes the ball
   by induction (`gronwall_ball`). -/
import Mathlib.Algebra.Field.GeomSum
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedDeep.Basic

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

/-! ### the sequence norm -/

/-- The largest token mean square of a sequence (0 for T = 0). -/
noncomputable def mxs (T n : ℕ) (X : Fin T → Fin n → ℝ) : ℝ := ⨆ i, ms n (X i)

section Mxs
variable {T n : ℕ}

theorem mxs_nonneg (X : Fin T → Fin n → ℝ) : 0 ≤ mxs T n X := Real.iSup_nonneg fun i => ms_nonneg n (X i)

theorem ms_le_mxs (X : Fin T → Fin n → ℝ) (i : Fin T) : ms n (X i) ≤ mxs T n X :=
  le_ciSup (f := fun i => ms n (X i)) (Finite.bddAbove_range _) i

theorem mxs_le {X : Fin T → Fin n → ℝ} {a : ℝ} (h : ∀ i, ms n (X i) ≤ a) (ha : 0 ≤ a) : mxs T n X ≤ a :=
  Real.iSup_le h ha

/-- The coherent depth sum, per token and so for `mxs`: mxs(Σ_{l<j} v_l) ≤ j Σ_{l<j} mxs v_l. -/
theorem mxs_sum_range_le (j : ℕ) (v : ℕ → Fin T → Fin n → ℝ) :
    mxs T n (fun i a => ∑ l ∈ range j, v l i a) ≤ j * ∑ l ∈ range j, mxs T n (v l) := by
  refine mxs_le (fun i => ?_) (mul_nonneg (Nat.cast_nonneg _) (Finset.sum_nonneg fun l _ => mxs_nonneg _))
  exact (ms_sum_range_le n j (fun l => v l i)).trans
    (mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun l _ => ms_le_mxs (v l) i) (Nat.cast_nonneg _))

theorem mxs_smul {k : ℝ} (X : Fin T → Fin n → ℝ) : mxs T n (fun i a => k * X i a) = k ^ 2 * mxs T n X := by
  simp only [mxs]
  rw [Real.mul_iSup_of_nonneg (sq_nonneg k)]
  exact iSup_congr fun i => ms_smul n k (X i)

theorem mxs_split2 (x y : Fin T → Fin n → ℝ) (k : ℝ) :
    mxs T n (fun i a => x i a + k * y i a) ≤ 2 * mxs T n x + 2 * (k ^ 2 * mxs T n y) := by
  refine mxs_le (fun i => ?_) (by have := mxs_nonneg x; have := mxs_nonneg y; positivity)
  have h := ms_add2 n (x i) (fun a => k * y i a)
  rw [ms_smul] at h
  have := ms_le_mxs x i
  have := mul_le_mul_of_nonneg_left (ms_le_mxs y i) (sq_nonneg k)
  linarith

theorem mxs_split4 (s x y z : Fin T → Fin n → ℝ) (k : ℝ) :
    mxs T n (fun i a => s i a + k * x i a + k * y i a + k * z i a)
      ≤ 4 * mxs T n s + 4 * (k ^ 2 * mxs T n x) + 4 * (k ^ 2 * mxs T n y) + 4 * (k ^ 2 * mxs T n z) := by
  refine mxs_le (fun i => ?_)
    (by have := mxs_nonneg s; have := mxs_nonneg x; have := mxs_nonneg y; have := mxs_nonneg z; positivity)
  have h := ms_add4 n (s i) (fun a => k * x i a) (fun a => k * y i a) (fun a => k * z i a)
  rw [ms_smul, ms_smul, ms_smul] at h
  have := ms_le_mxs s i
  have := mul_le_mul_of_nonneg_left (ms_le_mxs x i) (sq_nonneg k)
  have := mul_le_mul_of_nonneg_left (ms_le_mxs y i) (sq_nonneg k)
  have := mul_le_mul_of_nonneg_left (ms_le_mxs z i) (sq_nonneg k)
  linarith

end Mxs

/-! ### the sublayer stack -/

/-- A sublayer on T tokens of width n: its output and the three channels of its change, as functions of the stream and of
    the stream's change (carried in the prop channel). -/
structure Sub (T n : ℕ) where
  b : (Fin T → Fin n → ℝ) → Fin T → Fin n → ℝ
  db : (Fin T → Fin n → ℝ) → (Fin T → Fin n → ℝ) → Fin 3 → Fin T → Fin n → ℝ

variable {T n : ℕ}

/-- The stream x_l and its change s_l before sublayer l: x_(l+1) = x_l + k b_l(x_l), s_(l+1) = s_l + k Σ_c db_l,c(x_l, s_l). -/
noncomputable def substate (S : ℕ → Sub T n) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ) :
    ℕ → (Fin T → Fin n → ℝ) × (Fin T → Fin n → ℝ)
  | 0 => (x0, s0)
  | l + 1 =>
    let p := substate S k x0 s0 l
    (fun i a => p.1 i a + k * (S l).b p.1 i a,
     fun i a => p.2 i a + k * ((S l).db p.1 p.2 0 i a + (S l).db p.1 p.2 1 i a + (S l).db p.1 p.2 2 i a))

noncomputable def subx (S : ℕ → Sub T n) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ) (l : ℕ) : Fin T → Fin n → ℝ :=
  (substate S k x0 s0 l).1
noncomputable def subs (S : ℕ → Sub T n) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ) (l : ℕ) : Fin T → Fin n → ℝ :=
  (substate S k x0 s0 l).2

section
variable (S : ℕ → Sub T n) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ)

theorem subx_succ (l : ℕ) :
    subx S k x0 s0 (l + 1) = fun i a => subx S k x0 s0 l i a + k * (S l).b (subx S k x0 s0 l) i a := rfl

theorem subs_succ (l : ℕ) :
    subs S k x0 s0 (l + 1) = fun i a => subs S k x0 s0 l i a + k * ((S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 0 i a
      + (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 1 i a + (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2 i a) := rfl

/-- The channel-c sum of the sublayers before j along the trajectory. -/
noncomputable def subsum (j : ℕ) (c : Fin 3) : Fin T → Fin n → ℝ :=
  fun i a => ∑ l ∈ range j, (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) c i a

theorem subx_eq (j : ℕ) :
    subx S k x0 s0 j = fun i a => x0 i a + k * ∑ l ∈ range j, (S l).b (subx S k x0 s0 l) i a := by
  induction j with
  | zero => funext i a; simp [subx, substate]
  | succ j ih =>
    rw [subx_succ]; funext i a
    show subx S k x0 s0 j i a + k * (S j).b (subx S k x0 s0 j) i a = _
    rw [congrFun (congrFun ih i) a, Finset.sum_range_succ]; ring

theorem subs_eq (j : ℕ) :
    subs S k x0 s0 j = fun i a => s0 i a + k * subsum S k x0 s0 j 0 i a + k * subsum S k x0 s0 j 1 i a
      + k * subsum S k x0 s0 j 2 i a := by
  induction j with
  | zero => funext i a; simp [subs, substate, subsum]
  | succ j ih =>
    rw [subs_succ]; funext i a
    show subs S k x0 s0 j i a + k * ((S j).db (subx S k x0 s0 j) (subs S k x0 s0 j) 0 i a
      + (S j).db (subx S k x0 s0 j) (subs S k x0 s0 j) 1 i a + (S j).db (subx S k x0 s0 j) (subs S k x0 s0 j) 2 i a) = _
    rw [congrFun (congrFun ih i) a]; simp only [subsum, Finset.sum_range_succ]; ring

/-- Sublayer l's base map on the moved input: b_l(x_l + s_l) − b_l(x_l). -/
noncomputable def initProp (l : ℕ) : Fin T → Fin n → ℝ := fun i a =>
  (S l).b (fun j c => subx S k x0 s0 l j c + subs S k x0 s0 l j c) i a - (S l).b (subx S k x0 s0 l) i a

/-- The rest of sublayer l's prop channel: its change minus γ times the base map's (γ = 1 without decay; a decay that
    scales the sublayer's output by γ leaves the rest small). -/
noncomputable def remProp (γ : ℝ) (l : ℕ) : Fin T → Fin n → ℝ := fun i a =>
  (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2 i a - γ * initProp S k x0 s0 l i a

end

/-- The four pointwise bounds of sublayer l along the realised trajectory: output F, shared U0, local U1, prop Lipschitz Λ. -/
def SubOK (S : ℕ → Sub T n) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ) (F U0 U1 Λ : ℝ) (l : ℕ) : Prop :=
  mxs T n ((S l).b (subx S k x0 s0 l)) ≤ F ∧ mxs T n ((S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 0) ≤ U0 ∧
    mxs T n ((S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 1) ≤ U1 ∧
    mxs T n ((S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2) ≤ Λ * mxs T n (subs S k x0 s0 l)

/-- The channel-c depth sum of constant-bounded channels: mxs(Σ_{l<j} db_l,c) ≤ L² U when j ≤ L and every mxs db_l,c ≤ U. -/
theorem mxs_subsum_le (S : ℕ → Sub T n) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ) {U : ℝ} {j L : ℕ} (hj : j ≤ L) (hU : 0 ≤ U)
    (c : Fin 3) (h : ∀ l < j, mxs T n ((S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) c) ≤ U) :
    mxs T n (subsum S k x0 s0 j c) ≤ (L : ℝ) ^ 2 * U := by
  have hjL : (j : ℝ) ≤ L := by exact_mod_cast hj
  have hj0 : (0 : ℝ) ≤ j := Nat.cast_nonneg _
  have h2 : ∑ l ∈ range j, mxs T n ((S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) c) ≤ j * U := by
    calc _ ≤ ∑ _l ∈ range j, U := Finset.sum_le_sum fun l hl => h l (Finset.mem_range.1 hl)
      _ = _ := by simp
  calc _ ≤ (j : ℝ) * (j * U) :=
        (mxs_sum_range_le j (fun l => (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) c)).trans
          (mul_le_mul_of_nonneg_left h2 hj0)
    _ ≤ (L : ℝ) ^ 2 * U := by nlinarith [mul_le_mul hjL hjL hj0 (by linarith : (0 : ℝ) ≤ L)]

/-- **The stream's change through L arbitrary sublayers, on a ball.** If every sublayer l < L satisfies its four bounds
    whenever the stream's changes before it are all at most S0 (the Lipschitz hypothesis on the ball), and the Gronwall
    bound (4 mxs s_0 + 4 k² L² (U0 + U1)) (1 + 4 k² L Λ)^L is at most S0, then for every j <= L
    mxs s_j <= (4 mxs s_0 + 4 k² L² (U0 + U1)) (1 + 4 k² L Λ)^j. No orthogonality: coherent depth sums. -/
theorem substack_ss_bound (S : ℕ → Sub T n) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ) {F U0 U1 Λ S0 : ℝ} (L : ℕ)
    (hU0 : 0 ≤ U0) (hU1 : 0 ≤ U1) (hΛ : 0 ≤ Λ)
    (hS : (4 * mxs T n s0 + 4 * (k ^ 2 * ((L : ℝ) ^ 2 * (U0 + U1)))) * (1 + 4 * k ^ 2 * L * Λ) ^ L ≤ S0)
    (hOK : ∀ l < L, (∀ l' ≤ l, mxs T n (subs S k x0 s0 l') ≤ S0) → SubOK S k x0 s0 F U0 U1 Λ l) :
    ∀ j ≤ L, mxs T n (subs S k x0 s0 j) ≤
      (4 * mxs T n s0 + 4 * (k ^ 2 * ((L : ℝ) ^ 2 * (U0 + U1)))) * (1 + 4 * k ^ 2 * L * Λ) ^ j := by
  have hk := sq_nonneg k
  have hL0 : (0 : ℝ) ≤ L := Nat.cast_nonneg _
  have hA0 : 0 ≤ 4 * mxs T n s0 + 4 * (k ^ 2 * ((L : ℝ) ^ 2 * (U0 + U1))) := by
    have := mxs_nonneg s0; positivity
  refine gronwall_ball (a := fun j => mxs T n (subs S k x0 s0 j)) hA0 (by positivity) L hS (fun j hj hball => ?_)
  have hOKj : ∀ l < j, SubOK S k x0 s0 F U0 U1 Λ l := fun l hl =>
    hOK l (by omega) (fun l' hl' => hball l' (by omega))
  have hjL : (j : ℝ) ≤ L := by exact_mod_cast hj
  have hS0 := mxs_subsum_le S k x0 s0 hj hU0 0 fun l hl => (hOKj l hl).2.1
  have hS1 := mxs_subsum_le S k x0 s0 hj hU1 1 fun l hl => (hOKj l hl).2.2.1
  have hSP : mxs T n (subsum S k x0 s0 j 2) ≤ L * Λ * ∑ l ∈ range j, mxs T n (subs S k x0 s0 l) := by
    have h2 : ∑ l ∈ range j, mxs T n ((S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2)
        ≤ Λ * ∑ l ∈ range j, mxs T n (subs S k x0 s0 l) := by
      rw [Finset.mul_sum]
      exact Finset.sum_le_sum fun l hl => (hOKj l (Finset.mem_range.1 hl)).2.2.2
    have h3 : 0 ≤ ∑ l ∈ range j, mxs T n ((S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2) :=
      Finset.sum_nonneg fun l _ => mxs_nonneg _
    calc _ ≤ (j : ℝ) * ∑ l ∈ range j, mxs T n ((S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2) :=
          mxs_sum_range_le j _
      _ ≤ (L : ℝ) * ∑ l ∈ range j, mxs T n ((S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2) :=
          mul_le_mul_of_nonneg_right hjL h3
      _ ≤ (L : ℝ) * (Λ * ∑ l ∈ range j, mxs T n (subs S k x0 s0 l)) := mul_le_mul_of_nonneg_left h2 hL0
      _ = _ := by ring
  have hsplit := mxs_split4 s0 (subsum S k x0 s0 j 0) (subsum S k x0 s0 j 1) (subsum S k x0 s0 j 2) k
  rw [← subs_eq] at hsplit
  have e1 := mul_le_mul_of_nonneg_left hS0 hk
  have e2 := mul_le_mul_of_nonneg_left hS1 hk
  have e3 := mul_le_mul_of_nonneg_left hSP hk
  show mxs T n (subs S k x0 s0 j) ≤ _ + _ * ∑ l ∈ range j, mxs T n (subs S k x0 s0 l)
  nlinarith

/-- The base-point stream through L sublayers whose outputs have mxs <= F: mxs x_j <= 2 mxs x_0 + 2 k² L² F. -/
theorem substack_xs_bound (S : ℕ → Sub T n) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ) {F U0 U1 Λ : ℝ} (L : ℕ) (hF : 0 ≤ F)
    (hOK : ∀ l < L, SubOK S k x0 s0 F U0 U1 Λ l) {j : ℕ} (hj : j ≤ L) :
    mxs T n (subx S k x0 s0 j) ≤ 2 * mxs T n x0 + 2 * (k ^ 2 * ((L : ℝ) ^ 2 * F)) := by
  rw [subx_eq S k x0 s0 j]
  have h1 := mxs_split2 x0 (fun i a => ∑ l ∈ range j, (S l).b (subx S k x0 s0 l) i a) k
  have h2 := mxs_sum_range_le j (fun l => (S l).b (subx S k x0 s0 l))
  have h3 : ∑ l ∈ range j, mxs T n ((S l).b (subx S k x0 s0 l)) ≤ j * F := by
    calc _ ≤ ∑ _l ∈ range j, F := Finset.sum_le_sum fun l hl =>
          (hOK l (by have := Finset.mem_range.1 hl; omega)).1
      _ = j * F := by simp
  have hjL : (j : ℝ) ≤ L := by exact_mod_cast hj
  have hj0 : (0 : ℝ) ≤ j := Nat.cast_nonneg _
  have h4 : (j : ℝ) * (j * F) ≤ (L : ℝ) ^ 2 * F := by
    nlinarith [mul_le_mul hjL hjL hj0 (by linarith : (0 : ℝ) ≤ L)]
  have h5 := h2.trans ((mul_le_mul_of_nonneg_left h3 hj0).trans h4)
  nlinarith [mul_le_mul_of_nonneg_left h5 (sq_nonneg k)]

/-- **Uniform in the depth**: if k² L² Λ <= c1 and k² L² (U0 + U1) <= c2 (alpha = 1: k = O(1/L) and O(1) constants), then
    mxs s_j <= (4 mxs s_0 + 4 c2) exp(4 c1) for every j <= L, provided that bound is at most S0 (the ball). -/
theorem substack_ss_uniform (S : ℕ → Sub T n) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ) {F U0 U1 Λ S0 c1 c2 : ℝ} (L : ℕ)
    (hL : 0 < L) (hU0 : 0 ≤ U0) (hU1 : 0 ≤ U1) (hΛ : 0 ≤ Λ) (hc1 : k ^ 2 * (L : ℝ) ^ 2 * Λ ≤ c1)
    (hc2 : k ^ 2 * (L : ℝ) ^ 2 * (U0 + U1) ≤ c2) (hS : (4 * mxs T n s0 + 4 * c2) * Real.exp (4 * c1) ≤ S0)
    (hOK : ∀ l < L, (∀ l' ≤ l, mxs T n (subs S k x0 s0 l') ≤ S0) → SubOK S k x0 s0 F U0 U1 Λ l) :
    ∀ j ≤ L, mxs T n (subs S k x0 s0 j) ≤ (4 * mxs T n s0 + 4 * c2) * Real.exp (4 * c1) := by
  have hLR : (0 : ℝ) < L := by exact_mod_cast hL
  have hk := sq_nonneg k
  have hms := mxs_nonneg s0
  set A0 := 4 * mxs T n s0 + 4 * (k ^ 2 * ((L : ℝ) ^ 2 * (U0 + U1))) with hA0
  have hc2n : 0 ≤ c2 := le_trans (by positivity) hc2
  have hA0le : A0 ≤ 4 * mxs T n s0 + 4 * c2 := by rw [hA0]; nlinarith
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
