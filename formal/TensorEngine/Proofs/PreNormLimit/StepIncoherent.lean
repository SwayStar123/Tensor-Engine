/- One SGD step of the pre-norm network at depth exponents α ∈ [1/2, 1]: WHAT THE DEPTH-UNIFORM BOUND NEEDS.

   `oneStep_uniform` bounds the stream's change by exp(8 S A K) with S = |c| L: the per-block gain 1 + 8|c|AK is the
   worst case of the init matrix's operator norm, and it compounds coherently over the L blocks, so the bound is
   uniform in the depth only at α = 1 (S = c0). The growth is an artefact of reading the propagated changes
   P_l = W_l (z¹_l − z⁰_l)/√n of different blocks as aligned. Here the stream's change is split EXACTLY as
       Δ_j = Δ_0 + c Σ_{l<j} P_l + Σ_{l<j} own_l      (`delta_eq`),
   the blocks' own updates own_l = −c (η_W c ⟨z⁰_l, z¹_l⟩_n) δ_(l+1) (bounded by the backward signals and the norm's
   boundedness, exactly as before) and the propagated changes, whose depth sum is read through ONE number, the
   incoherence factor κ_L of the propagated changes:
       ‖Σ_{l<j} P_l‖² ≤ κ_L Σ_{l<j} ‖P_l‖²      (1 ≤ κ_L ≤ L: orthogonal ... coherent).
   Then (`oneStep_incoherent`) ‖Δ_L‖² ≤ 2 (|η_u| D + L κ_own)² exp(128 κ_L c² L A² K²), D a bound of the backward signals:
   the change is bounded in the depth iff κ_L c² L = O(1). κ_L = L always holds (Cauchy–Schwarz, `inc_trivial`) and
   c² L² = c0² at α = 1: NO hypothesis at α = 1. At the engine's ray c = c0 L^-α, η_W = η0 L^(2α-1) the condition is
   κ_L ≤ κ0 L^(2α-1) (`oneStep_incoherent_ray`): κ0 = O(1) at α = 1/2 (propagated changes of different blocks
   orthogonal up to a constant), interpolating to the free κ_L ≤ L at α = 1. Not derived here: the incoherence of a
   given network (a hypothesis on the trained network, as HDEPTH in `prenorm_adam_trained_alpha_half`), and the
   backward bound D uniform in L (worst case: exp(8 S B_d K)). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.Field.GeomSum
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.PreNormLimit.OneStep
import TensorEngine.Proofs.PreNormLimit.DepthTheta
import TensorEngine.Proofs.ResidualLimit.Witness

open Finset

noncomputable section

namespace TensorEngine.Programs.PreNorm

open TensorEngine.Programs
open TensorEngine.Programs.ResNet (nrm nrm_nonneg nrm_sq nrm_smul abs_avg_le nrm_add_le nrm_le_mul nrm_sub_le
  nrm_linear_le Bounds nrm_act_le nrm_act_sub_le ms_nonneg' pow_le_exp_mul)

/-! ### a sum-form discrete Gronwall inequality -/

/-- If b_j ≤ A0 + β Σ_{l<j} b_l for every j ≤ J (β ≥ 0), then b_j ≤ A0 (1 + β)^j for j ≤ J. -/
lemma gronwall_sum' {a : ℕ → ℝ} {A0 β : ℝ} (hβ : 0 ≤ β) (J : ℕ)
    (h : ∀ j ≤ J, a j ≤ A0 + β * ∑ l ∈ range j, a l) : ∀ j ≤ J, a j ≤ A0 * (1 + β) ^ j := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    intro hj
    have hsum : β * ∑ l ∈ range j, a l ≤ β * ∑ l ∈ range j, A0 * (1 + β) ^ l :=
      mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun l hl => ih l (Finset.mem_range.1 hl)
        (by have := Finset.mem_range.1 hl; omega)) hβ
    have hgeom : β * ∑ l ∈ range j, A0 * (1 + β) ^ l = A0 * ((1 + β) ^ j - 1) := by
      rw [← Finset.mul_sum]
      have := geom_sum_mul (1 + β) j
      rw [add_sub_cancel_left] at this
      calc β * (A0 * ∑ l ∈ range j, (1 + β) ^ l) = A0 * ((∑ l ∈ range j, (1 + β) ^ l) * β) := by ring
        _ = _ := by rw [this]
    calc a j ≤ A0 + β * ∑ l ∈ range j, a l := h j hj
      _ ≤ A0 + A0 * ((1 + β) ^ j - 1) := by linarith
      _ = A0 * (1 + β) ^ j := by ring

/-! ### root mean squares of sums -/

section NrmSum

variable {n : ℕ}

lemma nrm_zero : nrm (fun _ : Fin n => (0 : ℝ)) = 0 := by
  simp [nrm, Stab.ms]

/-- ‖Σ_{l<j} f_l‖ ≤ Σ_{l<j} ‖f_l‖. -/
lemma nrm_sum_le (f : ℕ → Fin n → ℝ) (j : ℕ) :
    nrm (fun i => ∑ l ∈ range j, f l i) ≤ ∑ l ∈ range j, nrm (f l) := by
  induction j with
  | zero => simp [nrm_zero]
  | succ j ih =>
    have e : (fun i => ∑ l ∈ range (j + 1), f l i) = fun i => (∑ l ∈ range j, f l i) + f j i :=
      funext fun i => Finset.sum_range_succ _ _
    rw [e, Finset.sum_range_succ]
    exact (nrm_add_le _ _).trans (add_le_add ih le_rfl)

/-- **The coherent depth sum** (Cauchy–Schwarz): ‖Σ_{l<j} f_l‖² ≤ j Σ_{l<j} ‖f_l‖². -/
lemma inc_trivial (f : ℕ → Fin n → ℝ) (j : ℕ) :
    nrm (fun i => ∑ l ∈ range j, f l i) ^ 2 ≤ j * ∑ l ∈ range j, nrm (f l) ^ 2 := by
  have h1 := nrm_sum_le f j
  have h2 : (∑ l ∈ range j, nrm (f l)) ^ 2 ≤ (range j).card * ∑ l ∈ range j, nrm (f l) ^ 2 :=
    sq_sum_le_card_mul_sum_sq
  have h3 := pow_le_pow_left₀ (nrm_nonneg _) h1 2
  simpa using h3.trans h2

end NrmSum

/-! ### the exact split of one step -/

section Split

variable {act dact dl : ℝ → ℝ} {ε γ c ηu ηW ηv : ℝ} {L : ℕ} {n : ℕ} {A Bd Bl : ℝ}
variable (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ)

/-- The stepped weights. -/
local notation "ST" => netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)

/-- The propagated part of block l: W_l (z¹_l − z⁰_l)/√n, z the branch inputs at the stepped and the base stream. -/
def propBlk (act dact dl : ℝ → ℝ) (ε γ c ηu ηW ηv : ℝ) (L : ℕ) {n : ℕ} (W : ℕ → Fin n → Fin n → ℝ)
    (u v : Fin n → ℝ) (l : ℕ) : Fin n → ℝ :=
  Ops.linear (1 / Real.sqrt n) (W l)
    (fun j => act (nz ε γ (netX act ε γ c (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).2.1
        (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).1 l) j) - act (nz ε γ (netX act ε γ c W u l) j))

/-- The own update of block l: −c (η_W c ⟨z⁰_l, z¹_l⟩_n) δ_(l+1). -/
def ownBlk (act dact dl : ℝ → ℝ) (ε γ c ηu ηW ηv : ℝ) (L : ℕ) {n : ℕ} (W : ℕ → Fin n → Fin n → ℝ)
    (u v : Fin n → ℝ) (l : ℕ) : Fin n → ℝ := fun i =>
  -c * (ηW * c * ((∑ j, act (nz ε γ (netX act ε γ c W u l) j)
      * act (nz ε γ (netX act ε γ c (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).2.1
          (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).1 l) j)) / n))
    * netDk act dact dl ε γ c L W u v (L - (l + 1)) i

/-- The stream's change after j blocks. -/
def dlt (act dact dl : ℝ → ℝ) (ε γ c ηu ηW ηv : ℝ) (L : ℕ) {n : ℕ} (W : ℕ → Fin n → Fin n → ℝ)
    (u v : Fin n → ℝ) (j : ℕ) : Fin n → ℝ := fun i =>
  netX act ε γ c (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).2.1
    (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).1 j i - netX act ε γ c W u j i

/-- One block: Δ_(l+1) = Δ_l + c P_l + own_l. -/
lemma dlt_succ (l : ℕ) (i : Fin n) :
    dlt act dact dl ε γ c ηu ηW ηv L W u v (l + 1) i
      = dlt act dact dl ε γ c ηu ηW ηv L W u v l i + c * propBlk act dact dl ε γ c ηu ηW ηv L W u v l i
        + ownBlk act dact dl ε γ c ηu ηW ηv L W u v l i := by
  have h := stream_diff (act := act) (dact := dact) (dl := dl) (ε := ε) (γ := γ) (c := c) (ηu := ηu) (ηW := ηW)
    (ηv := ηv) (L := L) W u v (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)) rfl l i
  simp only [dlt, propBlk, ownBlk]
  rw [h]
  ring

/-- **The exact split**: Δ_j = Δ_0 + c Σ_{l<j} P_l + Σ_{l<j} own_l. -/
lemma delta_eq (j : ℕ) (i : Fin n) :
    dlt act dact dl ε γ c ηu ηW ηv L W u v j i
      = dlt act dact dl ε γ c ηu ηW ηv L W u v 0 i
        + c * ∑ l ∈ range j, propBlk act dact dl ε γ c ηu ηW ηv L W u v l i
        + ∑ l ∈ range j, ownBlk act dact dl ε γ c ηu ηW ηv L W u v l i := by
  induction j with
  | zero => simp
  | succ j ih =>
    rw [dlt_succ W u v j i, ih, Finset.sum_range_succ, Finset.sum_range_succ]
    ring

end Split

/-! ### the bound -/

section Bound

variable {act dact dl : ℝ → ℝ} {ε γ c ηu ηW ηv : ℝ} {L : ℕ} {n : ℕ} {A Bd Bl : ℝ}
variable (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ)

/-- **One SGD step, given the incoherence factor κ of the propagated changes and a bound D of the backward signals.**
    ε > 0, K = 2|γ|/√ε, blocks with ‖W_l/√n‖ ≤ 8, nrm δ_k ≤ D for k ≤ L and
    ‖Σ_{l<j} P_l‖² ≤ κ Σ_{l<j} ‖P_l‖² for j ≤ L:
    ‖x_L¹ − x_L⁰‖² ≤ 2 (|η_u| D + L κ_own)² exp(L · 128 c² κ A² K²), κ_own = |c| (|η_W||c|) A² γ² D. -/
theorem oneStep_incoherent (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl)
    (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8) {D κ : ℝ} (hκ : 0 ≤ κ)
    (hD : ∀ k, k ≤ L → nrm (netDk act dact dl ε γ c L W u v k) ≤ D)
    (hinc : ∀ j, j ≤ L →
      nrm (fun i => ∑ l ∈ range j, propBlk act dact dl ε γ c ηu ηW ηv L W u v l i) ^ 2
        ≤ κ * ∑ l ∈ range j, nrm (propBlk act dact dl ε γ c ηu ηW ηv L W u v l) ^ 2) :
    nrm (dlt act dact dl ε γ c ηu ηW ηv L W u v L) ^ 2
      ≤ 2 * (|ηu| * D + L * (|c| * (|ηW| * |c|) * (A * A * γ ^ 2) * D)) ^ 2
        * Real.exp (L * (128 * c ^ 2 * κ * A ^ 2 * (2 * |γ| / Real.sqrt ε) ^ 2)) := by
  have hA := hb.hA
  have hD0 : 0 ≤ D := (nrm_nonneg _).trans (hD 0 (Nat.zero_le _))
  set K := 2 * |γ| / Real.sqrt ε with hKdef
  have hK : 0 ≤ K := by positivity
  set κo := |c| * (|ηW| * |c|) * (A * A * γ ^ 2) * D with hκo
  have hκo0 : 0 ≤ κo := by positivity
  set Dl := fun j => dlt act dact dl ε γ c ηu ηW ηv L W u v j with hDl
  set P := propBlk act dact dl ε γ c ηu ηW ηv L W u v with hP
  set O := ownBlk act dact dl ε γ c ηu ηW ηv L W u v with hO
  set a : ℕ → ℝ := fun j => nrm (Dl j) with ha
  -- the initial change
  have ha0 : a 0 ≤ |ηu| * D := by
    have e : Dl 0 = fun i => (-ηu) * netDk act dact dl ε γ c L W u v L i := by
      funext i
      simp only [hDl, dlt]
      show (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).1 i - u i = _
      rw [step_u]
      ring
    show nrm (Dl 0) ≤ _
    rw [e, nrm_smul, abs_neg]
    exact mul_le_mul_of_nonneg_left (hD L le_rfl) (abs_nonneg _)
  -- each block's own update and propagated part
  have hown : ∀ l, l < L → nrm (O l) ≤ κo := by
    intro l hl
    set x0 := netX act ε γ c W u l with hx0
    set x1 := netX act ε γ c (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).2.1
      (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).1 l with hx1
    set ip := (∑ j, act (nz ε γ x0 j) * act (nz ε γ x1 j)) / n with hip
    have hz0n : nrm (fun j => act (nz ε γ x0 j)) ≤ A * |γ| := nrm_branch_le hε hb x0
    have hz1n : nrm (fun j => act (nz ε γ x1 j)) ≤ A * |γ| := nrm_branch_le hε hb x1
    have hip1 : |ip| ≤ nrm (fun j => act (nz ε γ x0 j)) * nrm (fun j => act (nz ε γ x1 j)) :=
      abs_avg_le (fun j => act (nz ε γ x0 j)) (fun j => act (nz ε γ x1 j))
    have hip2 : |ip| ≤ A * A * γ ^ 2 := by
      have h6 : (A * |γ|) * (A * |γ|) = A * A * γ ^ 2 := by
        have := abs_mul_abs_self γ
        calc (A * |γ|) * (A * |γ|) = A * A * (|γ| * |γ|) := by ring
          _ = A * A * γ ^ 2 := by rw [this]; ring
      rw [← h6]
      exact hip1.trans (mul_le_mul hz0n hz1n (nrm_nonneg _) (by positivity))
    have e : O l = fun i => (-c * (ηW * c * ip)) * netDk act dact dl ε γ c L W u v (L - (l + 1)) i := rfl
    rw [e, nrm_smul]
    have hcoef : |-c * (ηW * c * ip)| = |c| * (|ηW| * |c|) * |ip| := by
      rw [abs_mul, abs_mul, abs_mul, abs_neg]
      ring
    rw [hcoef]
    have hc0 : 0 ≤ |c| * (|ηW| * |c|) := by positivity
    calc |c| * (|ηW| * |c|) * |ip| * nrm (netDk act dact dl ε γ c L W u v (L - (l + 1)))
        ≤ |c| * (|ηW| * |c|) * (A * A * γ ^ 2) * D :=
          mul_le_mul (mul_le_mul_of_nonneg_left hip2 hc0) (hD _ (by omega)) (nrm_nonneg _)
            (mul_nonneg hc0 (by positivity))
      _ = κo := rfl
  have hprop : ∀ l, l < L → nrm (P l) ≤ 8 * (A * (K * a l)) := by
    intro l hl
    set x0 := netX act ε γ c W u l with hx0
    set x1 := netX act ε γ c (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).2.1
      (netStep act dact dl ε γ c L ηu ηW ηv (u, W, v)).1 l with hx1
    have h3 := nrm_linear_le (hW l hl) (fun j => act (nz ε γ x1 j) - act (nz ε γ x0 j))
    have h4 : nrm (fun j => act (nz ε γ x1 j) - act (nz ε γ x0 j))
        ≤ A * nrm (fun i => nz ε γ x1 i - nz ε γ x0 i) := nrm_act_sub_le hb (nz ε γ x1) (nz ε γ x0)
    have h5 : nrm (fun i => nz ε γ x1 i - nz ε γ x0 i) ≤ K * nrm (fun i => x1 i - x0 i) :=
      nrm_nz_sub_le hε γ x1 x0
    exact h3.trans (mul_le_mul_of_nonneg_left (h4.trans (mul_le_mul_of_nonneg_left h5 hA)) (by norm_num))
  -- the bound on a_j through the exact split
  have hsplit : ∀ j, j ≤ L → a j ≤ (|ηu| * D + L * κo) + |c| * nrm (fun i => ∑ l ∈ range j, P l i) := by
    intro j hj
    have e : Dl j = fun i => (Dl 0 i + c * ∑ l ∈ range j, P l i) + ∑ l ∈ range j, O l i := funext fun i =>
      delta_eq W u v j i
    have h1 := nrm_add_le (fun i => Dl 0 i + c * ∑ l ∈ range j, P l i) (fun i => ∑ l ∈ range j, O l i)
    have h2 := nrm_add_le (Dl 0) (fun i => c * ∑ l ∈ range j, P l i)
    rw [nrm_smul] at h2
    have h3 : nrm (fun i => ∑ l ∈ range j, O l i) ≤ L * κo := by
      refine (nrm_sum_le O j).trans ?_
      calc ∑ l ∈ range j, nrm (O l) ≤ ∑ _l ∈ range j, κo :=
            Finset.sum_le_sum fun l hl => hown l (by have := Finset.mem_range.1 hl; omega)
        _ = j * κo := by simp
        _ ≤ L * κo := by
            have : (j : ℝ) ≤ L := by exact_mod_cast hj
            exact mul_le_mul_of_nonneg_right this hκo0
    show nrm (Dl j) ≤ _
    rw [e]
    calc nrm (fun i => (Dl 0 i + c * ∑ l ∈ range j, P l i) + ∑ l ∈ range j, O l i)
        ≤ nrm (fun i => Dl 0 i + c * ∑ l ∈ range j, P l i) + nrm (fun i => ∑ l ∈ range j, O l i) := h1
      _ ≤ (nrm (Dl 0) + |c| * nrm (fun i => ∑ l ∈ range j, P l i)) + L * κo := add_le_add h2 h3
      _ ≤ (|ηu| * D + L * κo) + |c| * nrm (fun i => ∑ l ∈ range j, P l i) := by
          have : nrm (Dl 0) ≤ |ηu| * D := ha0
          linarith
  -- the squared recursion
  set A0 := 2 * (|ηu| * D + L * κo) ^ 2 with hA0
  set β := 128 * c ^ 2 * κ * A ^ 2 * K ^ 2 with hβ
  have hβ0 : 0 ≤ β := by positivity
  have hrec : ∀ j, j ≤ L → a j ^ 2 ≤ A0 + β * ∑ l ∈ range j, a l ^ 2 := by
    intro j hj
    have h1 := hsplit j hj
    have hnn : 0 ≤ a j := nrm_nonneg _
    set T0 := |ηu| * D + L * κo with hT0
    set s := nrm (fun i => ∑ l ∈ range j, P l i) with hs
    have hsq : a j ^ 2 ≤ 2 * T0 ^ 2 + 2 * (c ^ 2 * s ^ 2) := by
      have h2 : a j ^ 2 ≤ (T0 + |c| * s) ^ 2 := pow_le_pow_left₀ hnn h1 2
      have h3 : (T0 + |c| * s) ^ 2 ≤ 2 * T0 ^ 2 + 2 * (|c| * s) ^ 2 := by nlinarith [sq_nonneg (T0 - |c| * s)]
      have h4 : (|c| * s) ^ 2 = c ^ 2 * s ^ 2 := by rw [mul_pow, sq_abs]
      linarith
    have hs2 : s ^ 2 ≤ κ * ∑ l ∈ range j, nrm (P l) ^ 2 := hinc j hj
    have hP2 : ∑ l ∈ range j, nrm (P l) ^ 2 ≤ 64 * A ^ 2 * K ^ 2 * ∑ l ∈ range j, a l ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun l hl => ?_
      have hl' : l < L := by have := Finset.mem_range.1 hl; omega
      have := hprop l hl'
      have h0 := nrm_nonneg (P l)
      calc nrm (P l) ^ 2 ≤ (8 * (A * (K * a l))) ^ 2 := pow_le_pow_left₀ h0 this 2
        _ = 64 * A ^ 2 * K ^ 2 * a l ^ 2 := by ring
    have hc2 : 0 ≤ c ^ 2 := sq_nonneg c
    calc a j ^ 2 ≤ 2 * T0 ^ 2 + 2 * (c ^ 2 * s ^ 2) := hsq
      _ ≤ 2 * T0 ^ 2 + 2 * (c ^ 2 * (κ * (64 * A ^ 2 * K ^ 2 * ∑ l ∈ range j, a l ^ 2))) := by
          have := mul_le_mul_of_nonneg_left (hs2.trans (mul_le_mul_of_nonneg_left hP2 hκ)) hc2
          linarith
      _ = A0 + β * ∑ l ∈ range j, a l ^ 2 := by rw [hA0, hβ]; ring
  have hg := gronwall_sum' (a := fun j => a j ^ 2) hβ0 L hrec L le_rfl
  have hL : ((1 + β) ^ L) ≤ Real.exp (L * β) := pow_le_exp_mul hβ0 L
  have hA00 : 0 ≤ A0 := by positivity
  show a L ^ 2 ≤ _
  calc a L ^ 2 ≤ A0 * (1 + β) ^ L := hg
    _ ≤ A0 * Real.exp (L * β) := mul_le_mul_of_nonneg_left hL hA00
    _ = _ := by rw [hA0, hβ, hKdef]

/-- The engine's ray c = c0 L^-α, η_W = η0 L^(2α-1), η_u = η0 (c0, η0 ≥ 0, L ≥ 1, any real α): if the incoherence factor is
    at most κ0 L^(2α-1) the bound is independent of the depth:
    ‖x_L¹ − x_L⁰‖² ≤ 2 D² (η0 + c0² η0 A² γ²)² exp(128 κ0 c0² A² K²). At α = 1 the hypothesis κ ≤ κ0 L is `inc_trivial`
    with κ0 = 1; at α = 1/2 it is κ ≤ κ0 (the propagated changes of different blocks orthogonal up to a constant). -/
theorem oneStep_incoherent_ray (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl)
    (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8) {D κ κ0 c0 η0 α : ℝ}
    (hκ : 0 ≤ κ) (hc0 : 0 ≤ c0) (hη0 : 0 ≤ η0) (hL : 1 ≤ L)
    (hc : c = c0 * (L : ℝ) ^ (-α)) (hηW : ηW = η0 * (L : ℝ) ^ (2 * α - 1)) (hηu : ηu = η0)
    (hκL : κ ≤ κ0 * (L : ℝ) ^ (2 * α - 1))
    (hD : ∀ k, k ≤ L → nrm (netDk act dact dl ε γ c L W u v k) ≤ D)
    (hinc : ∀ j, j ≤ L →
      nrm (fun i => ∑ l ∈ range j, propBlk act dact dl ε γ c ηu ηW ηv L W u v l i) ^ 2
        ≤ κ * ∑ l ∈ range j, nrm (propBlk act dact dl ε γ c ηu ηW ηv L W u v l) ^ 2) :
    nrm (dlt act dact dl ε γ c ηu ηW ηv L W u v L) ^ 2
      ≤ 2 * (η0 * D + c0 ^ 2 * η0 * (A * A * γ ^ 2) * D) ^ 2
        * Real.exp (128 * (κ0 * c0 ^ 2) * A ^ 2 * (2 * |γ| / Real.sqrt ε) ^ 2) := by
  have h := oneStep_incoherent W u v hε hb hW hκ hD hinc
  refine h.trans ?_
  have hLpos : (0 : ℝ) < L := by exact_mod_cast hL
  have hθ : |c| * (|ηW| * |c|) * L = c0 ^ 2 * η0 := by
    rw [hc, hηW]
    exact Programs.ResNet.engine_ray_theta c0 η0 α hc0 hη0 hL
  have hLκo : (L : ℝ) * (|c| * (|ηW| * |c|) * (A * A * γ ^ 2) * D) = c0 ^ 2 * η0 * (A * A * γ ^ 2) * D := by
    rw [← hθ]; ring
  have hc2L : c ^ 2 * L = c0 ^ 2 * (L : ℝ) ^ (1 - 2 * α) := by
    rw [hc, mul_pow, ← len_sq_eq hL α]
    ring
  have h2 : κ * (c0 ^ 2 * (L : ℝ) ^ (1 - 2 * α)) ≤ κ0 * c0 ^ 2 := by
    calc κ * (c0 ^ 2 * (L : ℝ) ^ (1 - 2 * α))
        ≤ (κ0 * (L : ℝ) ^ (2 * α - 1)) * (c0 ^ 2 * (L : ℝ) ^ (1 - 2 * α)) :=
          mul_le_mul_of_nonneg_right hκL (by positivity)
      _ = κ0 * c0 ^ 2 * ((L : ℝ) ^ (2 * α - 1) * (L : ℝ) ^ (1 - 2 * α)) := by ring
      _ = κ0 * c0 ^ 2 := by
          rw [← Real.rpow_add hLpos]
          simp
  have hexp : (L : ℝ) * (128 * c ^ 2 * κ * A ^ 2 * (2 * |γ| / Real.sqrt ε) ^ 2)
      ≤ 128 * (κ0 * c0 ^ 2) * A ^ 2 * (2 * |γ| / Real.sqrt ε) ^ 2 := by
    have e : (L : ℝ) * (128 * c ^ 2 * κ * A ^ 2 * (2 * |γ| / Real.sqrt ε) ^ 2)
        = 128 * (κ * (c ^ 2 * L)) * A ^ 2 * (2 * |γ| / Real.sqrt ε) ^ 2 := by ring
    rw [e, hc2L]
    have hAK : 0 ≤ A ^ 2 * (2 * |γ| / Real.sqrt ε) ^ 2 := by positivity
    nlinarith [mul_le_mul_of_nonneg_right h2 hAK]
  rw [hηu, abs_of_nonneg hη0, hLκo]
  gcongr


/-- κ = L always holds (the coherent reading): the hypothesis of `oneStep_incoherent` is satisfiable for every network. -/
theorem hinc_trivial (j : ℕ) (hj : j ≤ L) :
    nrm (fun i => ∑ l ∈ range j, propBlk act dact dl ε γ c ηu ηW ηv L W u v l i) ^ 2
      ≤ (L : ℝ) * ∑ l ∈ range j, nrm (propBlk act dact dl ε γ c ηu ηW ηv L W u v l) ^ 2 := by
  refine (inc_trivial (propBlk act dact dl ε γ c ηu ηW ηv L W u v) j).trans ?_
  have hjL : (j : ℝ) ≤ L := by exact_mod_cast hj
  exact mul_le_mul_of_nonneg_right hjL (Finset.sum_nonneg fun l _ => sq_nonneg _)

/-- **α = 1 (c = c0 L^-1, η_W = η0 L): no hypothesis on the propagated changes** beyond the backward bound D:
    κ = L is `hinc_trivial` and κ0 = 1 in `oneStep_incoherent_ray`. -/
theorem oneStep_incoherent_alpha1 (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl)
    (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8) {D c0 η0 : ℝ}
    (hc0 : 0 ≤ c0) (hη0 : 0 ≤ η0) (hL : 1 ≤ L)
    (hc : c = c0 * (L : ℝ) ^ (-(1 : ℝ))) (hηW : ηW = η0 * (L : ℝ) ^ (2 * (1 : ℝ) - 1)) (hηu : ηu = η0)
    (hD : ∀ k, k ≤ L → nrm (netDk act dact dl ε γ c L W u v k) ≤ D) :
    nrm (dlt act dact dl ε γ c ηu ηW ηv L W u v L) ^ 2
      ≤ 2 * (η0 * D + c0 ^ 2 * η0 * (A * A * γ ^ 2) * D) ^ 2
        * Real.exp (128 * (1 * c0 ^ 2) * A ^ 2 * (2 * |γ| / Real.sqrt ε) ^ 2) := by
  refine oneStep_incoherent_ray W u v hε hb hW (κ := (L : ℝ)) (κ0 := 1) (α := 1) (Nat.cast_nonneg L) hc0 hη0 hL
    hc hηW hηu ?_ hD (fun j hj => hinc_trivial W u v j hj)
  norm_num

end Bound

end TensorEngine.Programs.PreNorm
