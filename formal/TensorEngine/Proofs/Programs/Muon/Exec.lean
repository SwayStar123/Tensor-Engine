/- The Muon program (`Defs.lean`) IS T executed training steps: Muon (`Ops.orthogonalise`, Nesterov momentum) on
   the hidden matrix W, μP SGD on U and v. Induction on the steps with the invariant `muInv`: the first layer is
   h1_t, the readout v_t, the momentum buffer is Σ_(s<t) μ^(t−1−s) G_s, and W_t acts as
   W_0 − λ√n Σ_(w<t) A_w (R_w/n) B_wᵀ (`orthogonalise_core`). Every width n ≥ 1, every weight value. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Muon.Rows

open Finset Matrix

noncomputable section

namespace TensorEngine.Programs.GenX.Muon

/-! ### A core-form matrix A R Bᵀ applied to a vector -/

lemma apply_core {n K : ℕ} (A B : Fin n → Fin K → ℝ) (R : Matrix (Fin K) (Fin K) ℝ) (x : Fin n → ℝ)
    (i : Fin n) :
    ∑ j, (Matrix.of A * R * (Matrix.of B)ᵀ) i j * x j = ∑ s, (∑ r, R s r * ∑ j, B j r * x j) * A i s := by
  have h : (Matrix.of A * R * (Matrix.of B)ᵀ).mulVec x
      = (Matrix.of A).mulVec (R.mulVec ((Matrix.of B)ᵀ.mulVec x)) := by
    rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec]
  have hi := congrFun h i
  simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply, Matrix.of_apply] at hi
  rw [hi]
  exact Finset.sum_congr rfl fun s _ => by ring

lemma apply_coreT {n K : ℕ} (A B : Fin n → Fin K → ℝ) (R : Matrix (Fin K) (Fin K) ℝ) (y : Fin n → ℝ)
    (j : Fin n) :
    ∑ l, y l * (Matrix.of A * R * (Matrix.of B)ᵀ) l j = ∑ r, (∑ s, R s r * ∑ l, A l s * y l) * B j r := by
  have h : Matrix.vecMul y (Matrix.of A * R * (Matrix.of B)ᵀ)
      = Matrix.vecMul (Matrix.vecMul (Matrix.vecMul y (Matrix.of A)) R) (Matrix.of B)ᵀ := by
    rw [Matrix.vecMul_vecMul, Matrix.vecMul_vecMul, Matrix.mul_assoc]
  have hj := congrFun h j
  simp only [Matrix.vecMul, dotProduct, Matrix.transpose_apply, Matrix.of_apply] at hj
  rw [hj]
  refine Finset.sum_congr rfl fun r _ => ?_
  congr 1
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [Finset.sum_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun l _ => by ring

/-! ### The executed steps -/

section Exec

variable (T : ℕ) (μ : ℝ) (ks : ℕ) (act dact dl : ℝ → ℝ) (η lam ε0 : ℝ) {n : ℕ} (Ws : Idx (tK T + 1) n → ℝ)

/-- Row i of the program (executed normalisation). -/
local notation "RW" => muRw T μ ks (nzExec ε0) act dact dl η lam Ws
/-- The program's moments. -/
local notation "MO" => muMo T μ ks (nzExec ε0) act dact dl η lam Ws
/-- x_s = act(h1_s) at row j. -/
local notation "XX " s:max j:max => act (h1M T μ ks (nzExec ε0) act dact η lam (RW j) MO s)
/-- δh2_s at row i. -/
local notation "DD " s:max i:max => d2M T μ ks (nzExec ε0) act dact dl η lam (RW i) MO s
/-- The core R_w. -/
local notation "CC" => core T μ ks (nzExec ε0) MO
/-- The executed state after t steps. -/
local notation "ST" => muState T μ ks act dact dl η lam Ws ε0

/-- The invariant after t executed steps. -/
def muInv (t : ℕ) : Prop :=
  (∀ i, netH1 (ST t).1 ![1, 0] i = h1M T μ ks (nzExec ε0) act dact η lam (RW i) MO t) ∧
  (∀ i, (ST t).2.2.1 i = vM T μ ks (nzExec ε0) act dact dl η lam (RW i) MO t) ∧
  (∀ i j, (ST t).2.2.2 i j
      = ∑ s : Fin t, μ ^ (t - 1 - s) * (1 / (n : ℝ) * DD s i * XX s j * (1 / Real.sqrt n))) ∧
  (∀ (x : Fin n → ℝ) i, (∑ j, (ST t).2.1 i j * x j) * (1 / Real.sqrt n)
      = (∑ j, blk Ws 0 i j * x j) * (1 / Real.sqrt n)
        - lam * ∑ w : Fin t, ∑ s : Fin (w + 1),
            (∑ r : Fin (w + 1), CC w s r * ((∑ j, XX r j * x j) / n)) * DD s i) ∧
  (∀ (y : Fin n → ℝ) j, (∑ l, y l * (ST t).2.1 l j) * (1 / Real.sqrt n)
      = (∑ l, y l * blk Ws 0 l j) * (1 / Real.sqrt n)
        - lam * ∑ w : Fin t, ∑ r : Fin (w + 1),
            (∑ s : Fin (w + 1), CC w s r * ((∑ l, DD s l * y l) / n)) * XX r j)

lemma muInv_zero : muInv T μ ks act dact dl η lam ε0 Ws 0 := by
  refine ⟨fun i => ?_, fun i => by simp [muState, vM], fun i j => by simp [muState], fun x i => by simp [muState],
    fun y j => by simp [muState]⟩
  rw [netH1_apply, h1M_zero]
  simp [muState, Fin.sum_univ_two]

variable {T μ ks act dact dl η lam ε0 Ws}

lemma muInv_h2 {t : ℕ} (htT : t ≤ T) (hI : muInv T μ ks act dact dl η lam ε0 Ws t) (i : Fin n) :
    netH2 act (ST t).2.1 (ST t).1 ![1, 0] i = h2M T μ ks (nzExec ε0) act dact dl η lam (RW i) MO t := by
  obtain ⟨h1, -, -, h4, -⟩ := hI
  rw [netH2_apply]
  simp_rw [h1]
  rw [h4, h2M_eq, ← muG_fIdx T μ ks (nzExec ε0) act dact dl η lam Ws htT i]
  congr 2
  refine Finset.sum_congr rfl fun w _ => Finset.sum_congr rfl fun s _ => ?_
  congr 1
  refine Finset.sum_congr rfl fun r _ => ?_
  have hw := w.isLt
  have hr := r.isLt
  rw [muMo_p T μ ks (nzExec ε0) act dact dl η lam Ws (by omega) (by omega) htT]

lemma muInv_out {t : ℕ} (htT : t ≤ T) (hI : muInv T μ ks act dact dl η lam ε0 Ws t) :
    netOut act (ST t).2.1 (ST t).1 (ST t).2.2.1 ![1, 0] = MO (outIdx T t) := by
  rw [netOut_apply, muMo_out T μ ks (nzExec ε0) act dact dl η lam Ws htT, mul_one_div]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [hI.2.1 i, muInv_h2 htT hI i]

lemma muInv_delta2 {t : ℕ} (htT : t ≤ T) (hI : muInv T μ ks act dact dl η lam ε0 Ws t) (i : Fin n) :
    netDelta2 act dact dl (ST t).2.1 (ST t).1 (ST t).2.2.1 ![1, 0] i = DD t i := by
  show _ = d2M T μ ks (nzExec ε0) act dact dl η lam (RW i) MO t
  unfold netDelta2 d2M
  rw [muInv_out htT hI, hI.2.1 i, muInv_h2 htT hI i]

lemma muInv_dx1 {t : ℕ} (htT : t < T) (hI : muInv T μ ks act dact dl η lam ε0 Ws t) (i : Fin n) :
    netDx1 act dact dl (ST t).2.1 (ST t).1 (ST t).2.2.1 ![1, 0] i
      = RW i (bIdx T t) - lam * ∑ w : Fin t, ∑ r : Fin (w + 1),
          (∑ s : Fin (w + 1), CC w s r * MO (qIdx T s t)) * XX r i := by
  rw [netDx1_apply]
  simp_rw [muInv_delta2 htT.le hI]
  rw [hI.2.2.2.2, muG_bIdx T μ ks (nzExec ε0) act dact dl η lam Ws htT i]
  congr 2
  refine Finset.sum_congr rfl fun w _ => Finset.sum_congr rfl fun r _ => ?_
  congr 1
  refine Finset.sum_congr rfl fun s _ => ?_
  have hw := w.isLt
  have hs := s.isLt
  rw [muMo_q T μ ks (nzExec ε0) act dact dl η lam Ws (by omega) (by omega) htT.le]

lemma muInv_gradW {t : ℕ} (htT : t ≤ T) (hI : muInv T μ ks act dact dl η lam ε0 Ws t) (i j : Fin n) :
    netGradW act dact dl (ST t).2.1 (ST t).1 (ST t).2.2.1 ![1, 0] i j
      = 1 / (n : ℝ) * DD t i * XX t j * (1 / Real.sqrt n) := by
  unfold netGradW
  rw [muInv_delta2 htT hI i, hI.1 j]

/-- The Nesterov input of step t is A diag(c) Bᵀ/(n√n) with A = [δ_0..δ_t], B = [x_0..x_t]. -/
lemma muInv_nest {t : ℕ} (htT : t ≤ T) (hI : muInv T μ ks act dact dl η lam ε0 Ws t) :
    (fun i j => netGradW act dact dl (ST t).2.1 (ST t).1 (ST t).2.2.1 ![1, 0] i j
        + μ * (μ * (ST t).2.2.2 i j + netGradW act dact dl (ST t).2.1 (ST t).1 (ST t).2.2.1 ![1, 0] i j))
      = Matrix.of.symm ((1 / (n * Real.sqrt n)) • (Matrix.of (fun i (s : Fin (t + 1)) => DD s i) * nest μ t
          * (Matrix.of (fun j (r : Fin (t + 1)) => XX r j))ᵀ)) := by
  funext i j
  rw [muInv_gradW htT hI, hI.2.2.1 i j]
  show _ = (1 / (n * Real.sqrt n)) * (Matrix.of (fun i (s : Fin (t + 1)) => DD s i) * nest μ t
    * (Matrix.of (fun j (r : Fin (t + 1)) => XX r j))ᵀ) i j
  rw [Matrix.mul_apply]
  simp only [Matrix.mul_diagonal, nest, Matrix.of_apply, Matrix.transpose_apply]
  rw [Fin.sum_univ_castSucc]
  simp only [Fin.val_castSucc, Fin.val_last]
  rw [if_pos trivial]
  have hs : ∀ s : Fin t, DD s i * (if (s : ℕ) = t then 1 + μ else μ ^ (t - s + 1)) * XX s j
      = DD s i * (μ * μ * μ ^ (t - 1 - s)) * XX s j := by
    intro s
    have := s.isLt
    rw [if_neg (by omega), show t - s + 1 = (t - 1 - s) + 2 by omega, pow_add]
    ring
  rw [Finset.sum_congr rfl fun s _ => hs s]
  have key : μ * (μ * ∑ s : Fin t, μ ^ (t - 1 - s) * (1 / (n : ℝ) * DD s i * XX s j * (1 / Real.sqrt n)))
      = 1 / (n * Real.sqrt n) * ∑ s : Fin t, DD s i * (μ * μ * μ ^ (t - 1 - s)) * XX s j := by
    rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun s _ => ?_
    field_simp
  linear_combination key

/-- **Muon's executed direction at step t is A (R_t/n) Bᵀ** (`orthogonalise_core`, the Gram matrices being the
    program's moments). -/
lemma muInv_dir {t : ℕ} (htT : t < T) (hI : muInv T μ ks act dact dl η lam ε0 Ws t) (hn : 0 < n) :
    Matrix.of (Ops.orthogonalise ks (ε0 / Real.sqrt n)
        (fun i j => netGradW act dact dl (ST t).2.1 (ST t).1 (ST t).2.2.1 ![1, 0] i j
          + μ * (μ * (ST t).2.2.2 i j + netGradW act dact dl (ST t).2.1 (ST t).1 (ST t).2.2.1 ![1, 0] i j)))
      = Matrix.of (fun i (s : Fin (t + 1)) => DD s i) * ((1 / (n : ℝ)) • CC t)
          * (Matrix.of (fun j (r : Fin (t + 1)) => XX r j))ᵀ := by
  rw [muInv_nest htT.le hI, orthogonalise_core hn]
  congr 3
  unfold core
  have hd : gramN (Matrix.of (fun i (s : Fin (t + 1)) => DD s i)) (Matrix.of (fun i (s : Fin (t + 1)) => DD s i))
      = gd T MO t := by
    ext s r
    simp only [gramN, gd, Matrix.smul_apply, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply,
      smul_eq_mul]
    have hs := s.isLt
    have hr := r.isLt
    rcases le_total (s : ℕ) r with h | h
    · rw [min_eq_left h, max_eq_right h, muMo_q T μ ks (nzExec ε0) act dact dl η lam Ws h (by omega) (by omega)]
      ring
    · rw [min_eq_right h, max_eq_left h, muMo_q T μ ks (nzExec ε0) act dact dl η lam Ws h (by omega) (by omega)]
      rw [one_div_mul_eq_div]
      congr 1
      exact Finset.sum_congr rfl fun i _ => mul_comm _ _
  have hx : gramN (Matrix.of (fun j (r : Fin (t + 1)) => XX r j)) (Matrix.of (fun j (r : Fin (t + 1)) => XX r j))
      = gx T MO t := by
    ext s r
    simp only [gramN, gx, Matrix.smul_apply, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply,
      smul_eq_mul]
    have hs := s.isLt
    have hr := r.isLt
    rcases le_total (s : ℕ) r with h | h
    · rw [min_eq_left h, max_eq_right h, muMo_p T μ ks (nzExec ε0) act dact dl η lam Ws h (by omega) (by omega)]
      ring
    · rw [min_eq_right h, max_eq_left h, muMo_p T μ ks (nzExec ε0) act dact dl η lam Ws h (by omega) (by omega)]
      rw [one_div_mul_eq_div]
      congr 1
      exact Finset.sum_congr rfl fun i _ => mul_comm _ _
  rw [hd, hx]

/-- One executed step preserves the invariant. -/
theorem muInv_succ {t : ℕ} (htT : t < T) (hI : muInv T μ ks act dact dl η lam ε0 Ws t) :
    muInv T μ ks act dact dl η lam ε0 Ws (t + 1) := by
  refine ⟨fun i => ?_, fun i => ?_, fun i j => ?_, fun x i => ?_, fun y j => ?_⟩
  · have hn := n_ne_zero_of i
    show netH1 (netStepU act dact dl η (ST t).2.1 (ST t).1 (ST t).2.2.1 ![1, 0]) ![1, 0] i = _
    have h0 : netH1 (ST t).1 ![1, 0] i = (ST t).1 i 0 := by simp [netH1_apply, Fin.sum_univ_two]
    rw [h1M_succ, ← hI.1 i, ← muInv_dx1 htT hI i]
    simp only [netH1_apply, netStepU, netGradU, Fin.sum_univ_two]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one]
    rw [← h0]
    field_simp
    ring
  · have hn := n_ne_zero_of i
    show netStepV act dl η (ST t).2.1 (ST t).1 (ST t).2.2.1 ![1, 0] i = _
    unfold netStepV netGradV
    rw [hI.2.1 i, muInv_out htT.le hI, muInv_h2 htT.le hI i]
    unfold vM
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last]
    field_simp
    ring
  · show μ * (ST t).2.2.2 i j + netGradW act dact dl (ST t).2.1 (ST t).1 (ST t).2.2.1 ![1, 0] i j = _
    rw [hI.2.2.1 i j, muInv_gradW htT.le hI i j, Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last, show t + 1 - 1 - t = 0 by omega, pow_zero, one_mul]
    rw [Finset.mul_sum]
    congr 1
    refine Finset.sum_congr rfl fun s _ => ?_
    have := s.isLt
    rw [show t + 1 - 1 - s = (t - 1 - s) + 1 by omega, pow_succ]
    ring
  · have hn0 : 0 < n := Fin.pos i
    have hsq : Real.sqrt n * (1 / Real.sqrt n) = 1 := by
      have : Real.sqrt n ≠ 0 := (Real.sqrt_pos.mpr (by exact_mod_cast hn0)).ne'
      field_simp
    have hdir := muInv_dir htT hI hn0
    set O := Ops.orthogonalise ks (ε0 / Real.sqrt n)
        (fun i j => netGradW act dact dl (ST t).2.1 (ST t).1 (ST t).2.2.1 ![1, 0] i j
          + μ * (μ * (ST t).2.2.2 i j + netGradW act dact dl (ST t).2.1 (ST t).1 (ST t).2.2.1 ![1, 0] i j))
      with hOdef
    have hO : ∑ j, O i j * x j
        = ∑ s : Fin (t + 1), (∑ r : Fin (t + 1), CC t s r * ((∑ j, XX r j * x j) / n)) * DD s i := by
      have h1 : ∀ i j, O i j = (Matrix.of (fun i (s : Fin (t + 1)) => DD s i) * ((1 / (n : ℝ)) • CC t)
          * (Matrix.of (fun j (r : Fin (t + 1)) => XX r j))ᵀ) i j := fun i j => by
        rw [← hdir]; rfl
      simp_rw [h1]
      rw [apply_core]
      refine Finset.sum_congr rfl fun s _ => ?_
      congr 1
      refine Finset.sum_congr rfl fun r _ => ?_
      simp only [Matrix.smul_apply, smul_eq_mul]
      ring
    show (∑ j, (muonStep μ ks lam ε0 (ST t).2.1
        (netGradW act dact dl (ST t).2.1 (ST t).1 (ST t).2.2.1 ![1, 0]) (ST t).2.2.2).1 i j * x j)
          * (1 / Real.sqrt n) = _
    have hsplit : (∑ j, (muonStep μ ks lam ε0 (ST t).2.1
        (netGradW act dact dl (ST t).2.1 (ST t).1 (ST t).2.2.1 ![1, 0]) (ST t).2.2.2).1 i j * x j)
        = (∑ j, (ST t).2.1 i j * x j) - lam * Real.sqrt n * ∑ j, O i j * x j := by
      unfold muonStep
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun j _ => by rw [← hOdef]; ring
    have hw : (∑ w : Fin (t + 1), ∑ s : Fin (w + 1),
          (∑ r : Fin (w + 1), CC w s r * ((∑ j, XX r j * x j) / n)) * DD s i)
        = (∑ w : Fin t, ∑ s : Fin (w + 1), (∑ r : Fin (w + 1), CC w s r * ((∑ j, XX r j * x j) / n)) * DD s i)
          + ∑ s : Fin (t + 1), (∑ r : Fin (t + 1), CC t s r * ((∑ j, XX r j * x j) / n)) * DD s i := by
      rw [Fin.sum_univ_castSucc]
      rfl
    rw [hsplit, hw]
    linear_combination hI.2.2.2.1 x i - lam * (∑ j, O i j * x j) * hsq - lam * hO
  · have hn0 : 0 < n := Fin.pos j
    have hsq : Real.sqrt n * (1 / Real.sqrt n) = 1 := by
      have : Real.sqrt n ≠ 0 := (Real.sqrt_pos.mpr (by exact_mod_cast hn0)).ne'
      field_simp
    have hdir := muInv_dir htT hI hn0
    set O := Ops.orthogonalise ks (ε0 / Real.sqrt n)
        (fun i j => netGradW act dact dl (ST t).2.1 (ST t).1 (ST t).2.2.1 ![1, 0] i j
          + μ * (μ * (ST t).2.2.2 i j + netGradW act dact dl (ST t).2.1 (ST t).1 (ST t).2.2.1 ![1, 0] i j))
      with hOdef
    have hO : ∑ l, y l * O l j
        = ∑ r : Fin (t + 1), (∑ s : Fin (t + 1), CC t s r * ((∑ l, DD s l * y l) / n)) * XX r j := by
      have h1 : ∀ i j, O i j = (Matrix.of (fun i (s : Fin (t + 1)) => DD s i) * ((1 / (n : ℝ)) • CC t)
          * (Matrix.of (fun j (r : Fin (t + 1)) => XX r j))ᵀ) i j := fun i j => by
        rw [← hdir]; rfl
      simp_rw [h1]
      rw [apply_coreT]
      refine Finset.sum_congr rfl fun r _ => ?_
      congr 1
      refine Finset.sum_congr rfl fun s _ => ?_
      simp only [Matrix.smul_apply, smul_eq_mul]
      ring
    show (∑ l, y l * (muonStep μ ks lam ε0 (ST t).2.1
        (netGradW act dact dl (ST t).2.1 (ST t).1 (ST t).2.2.1 ![1, 0]) (ST t).2.2.2).1 l j)
          * (1 / Real.sqrt n) = _
    have hsplit : (∑ l, y l * (muonStep μ ks lam ε0 (ST t).2.1
        (netGradW act dact dl (ST t).2.1 (ST t).1 (ST t).2.2.1 ![1, 0]) (ST t).2.2.2).1 l j)
        = (∑ l, y l * (ST t).2.1 l j) - lam * Real.sqrt n * ∑ l, y l * O l j := by
      unfold muonStep
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun l _ => by rw [← hOdef]; ring
    have hw : (∑ w : Fin (t + 1), ∑ r : Fin (w + 1),
          (∑ s : Fin (w + 1), CC w s r * ((∑ l, DD s l * y l) / n)) * XX r j)
        = (∑ w : Fin t, ∑ r : Fin (w + 1), (∑ s : Fin (w + 1), CC w s r * ((∑ l, DD s l * y l) / n)) * XX r j)
          + ∑ r : Fin (t + 1), (∑ s : Fin (t + 1), CC t s r * ((∑ l, DD s l * y l) / n)) * XX r j := by
      rw [Fin.sum_univ_castSucc]
      rfl
    rw [hsplit, hw]
    linear_combination hI.2.2.2.2 y j - lam * (∑ l, y l * O l j) * hsq - lam * hO

theorem muInv_all : ∀ t ≤ T, muInv T μ ks act dact dl η lam ε0 Ws t
  | 0, _ => muInv_zero T μ ks act dact dl η lam ε0 Ws
  | t + 1, h => muInv_succ (Nat.lt_of_succ_le h) (muInv_all t (Nat.le_of_succ_le h))

/-- **The Muon program is T executed training steps**: after t ≤ T steps (Muon on W, μP SGD on U and v) the executed
    network's output on the training input is the program moment f_t, its first and second layers are h1_t and
    h2_t, its readout weights are v_t. -/
theorem muState_out {t : ℕ} (htT : t ≤ T) :
    netOut act (ST t).2.1 (ST t).1 (ST t).2.2.1 ![1, 0] = MO (outIdx T t) ∧
    (∀ i, netH1 (ST t).1 ![1, 0] i = h1M T μ ks (nzExec ε0) act dact η lam (RW i) MO t) ∧
    (∀ i, netH2 act (ST t).2.1 (ST t).1 ![1, 0] i = h2M T μ ks (nzExec ε0) act dact dl η lam (RW i) MO t) ∧
    (∀ i, (ST t).2.2.1 i = vM T μ ks (nzExec ε0) act dact dl η lam (RW i) MO t) := by
  have hI := muInv_all (T := T) (μ := μ) (ks := ks) (act := act) (dact := dact) (dl := dl) (η := η) (lam := lam)
    (ε0 := ε0) (Ws := Ws) t htT
  exact ⟨muInv_out htT hI, hI.1, muInv_h2 htT hI, hI.2.1⟩

end Exec

end TensorEngine.Programs.GenX.Muon
