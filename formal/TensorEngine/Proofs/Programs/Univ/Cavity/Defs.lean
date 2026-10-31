/- Cavity coordinate moments (task 41, C1), definitions and deterministic building blocks. The cavity matrices are the
   matrices with row γ and column γ zeroed (`cav`); the k-th G-var is `gv`, the input of instruction k is `xv`, and
   the effective matrix of instruction k (the transpose for a transposed use) is `eff`, so that
   g^k_α = σ_k Σ_β eff α β x^k_β. Here: how `cav` acts on `eff`, that an operator-norm bound passes to the cavity
   (zeroing a row and column is a compression), row / column norms of a bounded matrix, and the two Lipschitz
   estimates for the inputs of an instruction. -/
import TensorEngine.Proofs.Programs.Univ.OpNorm
import TensorEngine.Proofs.Programs.Univ.Backprop.Adjoint
import TensorEngine.Proofs.Programs.Stability.Transfer

open Finset

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M n : ℕ}

/-- The entries in row γ or column γ of a matrix. -/
def Border (γ : Fin n) (e : Idx M n) : Prop := e.2.1 = γ ∨ e.2.2 = γ

instance (γ : Fin n) : DecidablePred (Border (M := M) γ) := fun _ => inferInstanceAs (Decidable (_ ∨ _))

/-- The cavity matrices: row γ and column γ of every matrix set to 0. -/
def cav (γ : Fin n) (W : Idx M n → ℝ) : Idx M n → ℝ := fun e => if Border γ e then 0 else W e

section Program

variable (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- The matrix of instruction s as it acts: g^s_α = σ_s Σ_β eff α β x^s_β. -/
def eff (s : ℕ) (W : Idx M n → ℝ) (α β : Fin n) : ℝ := W (entryT mat tr s α β) / Real.sqrt n

/-- The input x^s_β = φ_s(g^0_β, ..., g^(s-1)_β) of instruction s. -/
def xv (s : ℕ) (W : Idx M n → ℝ) (β : Fin n) : ℝ := φ s (gvarsT mat tr σ φ n s W β)

/-- The s-th G-var of row α. -/
def gv (s : ℕ) (W : Idx M n → ℝ) (α : Fin n) : ℝ :=
  σ s / Real.sqrt n * ∑ β, W (entryT mat tr s α β) * xv mat tr σ φ s W β

variable {mat tr σ φ}

lemma gvarsT_apply {K : ℕ} (s : Fin K) (W : Idx M n → ℝ) (α : Fin n) :
    gvarsT mat tr σ φ n K W α s = gv mat tr σ φ s W α :=
  gvarsT_coord s W α

lemma gv_eq_eff (s : ℕ) (W : Idx M n → ℝ) (α : Fin n) :
    gv mat tr σ φ s W α = σ s * ∑ β, eff mat tr s W α β * xv mat tr σ φ s W β := by
  simp only [gv, eff, div_mul_eq_mul_div, mul_sum]
  refine sum_congr rfl fun β _ => ?_
  ring

lemma border_entryT (s : ℕ) (γ α β : Fin n) :
    Border γ (entryT mat tr s α β) ↔ α = γ ∨ β = γ := by
  unfold entryT Border
  split_ifs <;> simp [or_comm]

lemma eff_cav (s : ℕ) (γ : Fin n) (W : Idx M n → ℝ) (α β : Fin n) :
    eff mat tr s (cav γ W) α β = if α = γ ∨ β = γ then 0 else eff mat tr s W α β := by
  unfold eff cav
  simp only [border_entryT]
  split_ifs <;> simp

/-! ### Operator-norm bounds -/

lemma opNormLe_mono {A : Fin n → Fin n → ℝ} {C C' : ℝ} (h : Stab.OpNormLe A C) (hC : 0 ≤ C) (hCC' : C ≤ C') :
    Stab.OpNormLe A C' := fun v =>
  (h v).trans (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hC hCC' 2) (sum_nonneg fun _ _ => sq_nonneg _))

/-- A bound on every block of the family bounds the effective matrix of every instruction. -/
lemma opNormLe_eff {W : Idx M n → ℝ} {C : ℝ}
    (h : ∀ m, Stab.OpNormLe (fun i j => blk W m i j / Real.sqrt n) C) (s : ℕ) :
    Stab.OpNormLe (eff mat tr s W) C := by
  by_cases hs : tr s
  · have : eff mat tr s W = fun α β => blk W (mat s) β α / Real.sqrt n := by
      funext α β
      simp [eff, entryT, hs, blk]
    rw [this]
    exact Stab.opNormLe_transpose (h (mat s))
  · have : eff mat tr s W = fun α β => blk W (mat s) α β / Real.sqrt n := by
      funext α β
      simp [eff, entryT, hs, blk]
    rw [this]
    exact h (mat s)

/-- Zeroing row γ and column γ of a matrix keeps an operator-norm bound. -/
lemma opNormLe_compress {A : Fin n → Fin n → ℝ} {C : ℝ} (γ : Fin n) (h : Stab.OpNormLe A C) :
    Stab.OpNormLe (fun α β => if α = γ ∨ β = γ then 0 else A α β) C := by
  intro v
  set v' : Fin n → ℝ := fun j => if j = γ then 0 else v j with hv'
  have hrow : ∀ i, (∑ j, (if i = γ ∨ j = γ then 0 else A i j) * v j) ^ 2 ≤ (∑ j, A i j * v' j) ^ 2 := by
    intro i
    by_cases hi : i = γ
    · simp [hi, sq_nonneg]
    · refine le_of_eq (congrArg (· ^ 2) (sum_congr rfl fun j _ => ?_))
      by_cases hj : j = γ <;> simp [hi, hj, hv']
  have hv : ∑ j, v' j ^ 2 ≤ ∑ j, v j ^ 2 :=
    sum_le_sum fun j _ => by
      by_cases hj : j = γ <;> simp [hv', hj, sq_nonneg]
  calc ∑ i, (∑ j, (if i = γ ∨ j = γ then 0 else A i j) * v j) ^ 2 ≤ ∑ i, (∑ j, A i j * v' j) ^ 2 :=
        sum_le_sum fun i _ => hrow i
    _ ≤ C ^ 2 * ∑ j, v' j ^ 2 := h v'
    _ ≤ C ^ 2 * ∑ j, v j ^ 2 := mul_le_mul_of_nonneg_left hv (sq_nonneg C)

/-- Every effective matrix of the cavity family obeys the bound of the family. -/
lemma opNormLe_eff_cav {W : Idx M n → ℝ} {C : ℝ} (γ : Fin n) (h : ∀ s, Stab.OpNormLe (eff mat tr s W) C)
    (s : ℕ) : Stab.OpNormLe (eff mat tr s (cav γ W)) C := by
  rw [show eff mat tr s (cav γ W) = _ from funext fun α => funext fun β => eff_cav s γ W α β]
  exact opNormLe_compress γ (h s)

lemma sum_sq_col_le {A : Fin n → Fin n → ℝ} {C : ℝ} (h : Stab.OpNormLe A C) (γ : Fin n) :
    ∑ α, A α γ ^ 2 ≤ C ^ 2 := by
  have := h (Pi.single γ 1)
  simpa [Pi.single_apply] using this

lemma sum_sq_row_le {A : Fin n → Fin n → ℝ} {C : ℝ} (h : Stab.OpNormLe A C) (γ : Fin n) :
    ∑ β, A γ β ^ 2 ≤ C ^ 2 :=
  sum_sq_col_le (A := fun i j => A j i) (Stab.opNormLe_transpose h) γ

/-- A matrix-vector product with an operator-norm bound, summed squares. -/
lemma sum_sq_mulVec_le {A : Fin n → Fin n → ℝ} {C : ℝ} (h : Stab.OpNormLe A C) (c : ℝ) (v : Fin n → ℝ) :
    ∑ α, (c * ∑ β, A α β * v β) ^ 2 ≤ c ^ 2 * C ^ 2 * ∑ β, v β ^ 2 := by
  simp only [mul_pow, ← mul_sum]
  rw [mul_assoc]
  exact mul_le_mul_of_nonneg_left (h v) (sq_nonneg c)

/-! ### Lipschitz estimates for the inputs -/

variable {k : ℕ} {L : ℝ}

/-- The input x^k_β moves by at most L times the sup norm of the change of the earlier G-vars. -/
lemma sq_xv_sub_le (hL : ∀ u v, |φ k u - φ k v| ≤ L * ‖u - v‖) (W W' : Idx M n → ℝ) (β : Fin n) :
    (xv mat tr σ φ k W β - xv mat tr σ φ k W' β) ^ 2
      ≤ L ^ 2 * ∑ s ∈ range k, (gv mat tr σ φ s W β - gv mat tr σ φ s W' β) ^ 2 := by
  have h1 := hL (gvarsT mat tr σ φ n k W β) (gvarsT mat tr σ φ n k W' β)
  have h2 := Stab.norm_sq_le_sum_sq (gvarsT mat tr σ φ n k W β - gvarsT mat tr σ φ n k W' β)
  simp only [Pi.sub_apply, gvarsT_apply] at h2
  rw [Fin.sum_univ_eq_sum_range (fun s => (gv mat tr σ φ s W β - gv mat tr σ φ s W' β) ^ 2) k] at h2
  calc _ = |xv mat tr σ φ k W β - xv mat tr σ φ k W' β| ^ 2 := (sq_abs _).symm
    _ ≤ (L * ‖gvarsT mat tr σ φ n k W β - gvarsT mat tr σ φ n k W' β‖) ^ 2 :=
        pow_le_pow_left₀ (abs_nonneg _) h1 2
    _ = L ^ 2 * ‖gvarsT mat tr σ φ n k W β - gvarsT mat tr σ φ n k W' β‖ ^ 2 := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_left h2 (sq_nonneg L)

/-- The input x^k_β is at most φ_k(0) plus L times the sup norm of the earlier G-vars. -/
lemma sq_xv_le (hL : ∀ u v, |φ k u - φ k v| ≤ L * ‖u - v‖) (W : Idx M n → ℝ) (β : Fin n) :
    xv mat tr σ φ k W β ^ 2
      ≤ 2 * φ k 0 ^ 2 + 2 * L ^ 2 * ∑ s ∈ range k, gv mat tr σ φ s W β ^ 2 := by
  have h1 := hL (gvarsT mat tr σ φ n k W β) 0
  have h2 := Stab.norm_sq_le_sum_sq (gvarsT mat tr σ φ n k W β)
  simp only [gvarsT_apply] at h2
  rw [Fin.sum_univ_eq_sum_range (fun s => gv mat tr σ φ s W β ^ 2) k] at h2
  rw [sub_zero] at h1
  have h3 : |xv mat tr σ φ k W β| ≤ |φ k 0| + |L * ‖gvarsT mat tr σ φ n k W β‖| := by
    have := abs_sub_abs_le_abs_sub (xv mat tr σ φ k W β) (φ k 0)
    have h4 : |xv mat tr σ φ k W β - φ k 0| ≤ |L * ‖gvarsT mat tr σ φ n k W β‖| :=
      h1.trans (le_abs_self _)
    unfold xv at *
    linarith
  calc _ = |xv mat tr σ φ k W β| ^ 2 := (sq_abs _).symm
    _ ≤ (|φ k 0| + |L * ‖gvarsT mat tr σ φ n k W β‖|) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) h3 2
    _ ≤ 2 * |φ k 0| ^ 2 + 2 * |L * ‖gvarsT mat tr σ φ n k W β‖| ^ 2 := by nlinarith [sq_nonneg (|φ k 0| - |L * ‖gvarsT mat tr σ φ n k W β‖|)]
    _ = 2 * φ k 0 ^ 2 + 2 * L ^ 2 * ‖gvarsT mat tr σ φ n k W β‖ ^ 2 := by
        rw [sq_abs, sq_abs, mul_pow]
        ring
    _ ≤ _ := by gcongr

end Program

end TensorEngine.Programs.Univ
