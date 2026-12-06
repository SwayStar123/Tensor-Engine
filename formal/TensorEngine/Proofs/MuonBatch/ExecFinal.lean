/- The batch Muon program IS T executed training steps (end of `Exec.lean`, `ExecStep.lean`): the direction of the
   executed Muon step is A (R_t/n) Bᵀ (`orthogonalise_core`, K = (t + 1) B columns, the Gram matrices being the
   program's moments), the invariant `muInv` is preserved by every step, and after t ≤ T steps the executed network
   on every training input is the program (`muState_out`). -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.MuonBatch.ExecStep
import TensorEngine.Proofs.Programs.Muon.Exec

set_option linter.deprecated false

open Finset Matrix

noncomputable section

open TensorEngine.BatchLimit (meanGradW meanGradV batchMean)

namespace TensorEngine.Programs.GenX.MuonBatch

open TensorEngine.Programs.GenX.Muon (muonStep nzExec orthogonalise_core apply_core apply_coreT gramN)

section Final

variable (C : Cfg) (μ : ℝ) (ks : ℕ) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam ε0 : ℝ) {n : ℕ}
  (Ws : Idx (C.lay.tK + 1) n → ℝ)

local notation "RW" => muRw C μ ks (nzExec ε0) act dact dl η lam Ws
local notation "MO" => muMo C μ ks (nzExec ε0) act dact dl η lam Ws
local notation "XX " s:max j:max => act (h1B C μ ks (nzExec ε0) act dact η lam (RW j) MO s)
local notation "DD " s:max i:max => d2B C μ ks (nzExec ε0) act dact dl η lam (RW i) MO s
local notation "CC" => coreB C μ ks (nzExec ε0) MO
local notation "ST" => muState C μ ks act dact dl η lam Ws ε0

variable {C μ ks act dact dl η lam ε0 Ws}

/-- **The executed direction at step t is A (R_t/n) Bᵀ.** -/
lemma muInv_dir (hB : 0 < C.B) {t : ℕ} (htT : t < C.T) (hI : muInv C μ ks act dact dl η lam ε0 Ws t)
    (hn : 0 < n) :
    Matrix.of (Ops.orthogonalise ks (ε0 / Real.sqrt n)
        (fun i j => meanGradW act dact C.B C.x dl (ST t).2.1 (ST t).1 (ST t).2.2.1 i j
          + μ * (μ * (ST t).2.2.2 i j + meanGradW act dact C.B C.x dl (ST t).2.1 (ST t).1 (ST t).2.2.1 i j)))
      = Matrix.of (fun i (s : Fin ((t + 1) * C.B)) => DD s i) * ((1 / (n : ℝ)) • CC t)
          * (Matrix.of (fun j (r : Fin ((t + 1) * C.B)) => XX r j))ᵀ := by
  rw [muInv_nest hB htT hI, orthogonalise_core hn]
  congr 3
  unfold coreB
  have hN : (t + 1) * C.B ≤ C.lay.S := Nat.mul_le_mul_right _ htT
  have hSnb : C.lay.S ≤ C.lay.nb := S_le_nb C
  have hd : gramN (Matrix.of (fun i (s : Fin ((t + 1) * C.B)) => DD s i))
      (Matrix.of (fun i (s : Fin ((t + 1) * C.B)) => DD s i)) = gdB C MO ((t + 1) * C.B) := by
    ext s r
    simp only [gramN, gdB, Matrix.smul_apply, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply,
      smul_eq_mul]
    have hs := s.isLt
    have hr := r.isLt
    rcases le_total (s : ℕ) r with h | h
    · rw [min_eq_left h, max_eq_right h,
        muMo_q C μ ks (nzExec ε0) act dact dl η lam Ws h (by omega) (by omega)]
      ring
    · rw [min_eq_right h, max_eq_left h,
        muMo_q C μ ks (nzExec ε0) act dact dl η lam Ws h (by omega) (by omega)]
      rw [one_div_mul_eq_div]
      congr 1
      exact Finset.sum_congr rfl fun i _ => mul_comm _ _
  have hx : gramN (Matrix.of (fun j (r : Fin ((t + 1) * C.B)) => XX r j))
      (Matrix.of (fun j (r : Fin ((t + 1) * C.B)) => XX r j)) = gxB C MO ((t + 1) * C.B) := by
    ext s r
    simp only [gramN, gxB, Matrix.smul_apply, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply,
      smul_eq_mul]
    have hs := s.isLt
    have hr := r.isLt
    rcases le_total (s : ℕ) r with h | h
    · rw [min_eq_left h, max_eq_right h,
        muMo_p C μ ks (nzExec ε0) act dact dl η lam Ws h (by omega) (by omega)]
      ring
    · rw [min_eq_right h, max_eq_left h,
        muMo_p C μ ks (nzExec ε0) act dact dl η lam Ws h (by omega) (by omega)]
      rw [one_div_mul_eq_div]
      congr 1
      exact Finset.sum_congr rfl fun i _ => mul_comm _ _
  rw [hd, hx]

/-- One executed step preserves the invariant. -/
theorem muInv_succ (hB : 0 < C.B) {t : ℕ} (htT : t < C.T) (hI : muInv C μ ks act dact dl η lam ε0 Ws t) :
    muInv C μ ks act dact dl η lam ε0 Ws (t + 1) := by
  refine ⟨fun b hb i => ?_, fun i => ?_, fun i j => ?_, fun x i => ?_, fun y j => ?_⟩
  · have hn := nz_of i
    show BatchLimit.netH1 (bStepU C act dact dl η (ST t).2.1 (ST t).1 (ST t).2.2.1) (C.x b) i = _
    rw [BatchLimit.netH1_stepU, h1B_col_succ C μ ks (nzExec ε0) act dact η lam _ _ t hb, ← hI.1 b hb i,
      div_eq_mul_one_div η (C.B : ℝ)]
    congr 2
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [muInv_dx1 htT hI a.isLt i, hI.1 a a.isLt i]
    unfold Cfg.ker
    ring
  · have hn := nz_of i
    show bStepV C act dl η (ST t).2.1 (ST t).1 (ST t).2.2.1 i = _
    unfold bStepV meanGradV batchMean
    rw [vB_blocks C μ ks (nzExec ε0) act dact dl η lam _ _ t, ← hI.2.1 i]
    have hs : ∀ b : Fin C.B, BatchLimit.netGradV act (dl b) (ST t).2.1 (ST t).1 (ST t).2.2.1 (C.x b) i
        = dl b (MO (C.lay.outIdx (t * C.B + b))) * (1 / (n : ℝ))
          * act (h2B C μ ks (nzExec ε0) act dact dl η lam (RW i) MO (t * C.B + b)) := by
      intro b
      unfold BatchLimit.netGradV
      rw [muInv_out htT.le hI b.isLt, muInv_h2 htT.le hI b.isLt i]
    simp only [hs]
    congr 1
    simp only [Finset.mul_sum]
    refine Finset.sum_congr rfl fun b _ => ?_
    field_simp
  · show μ * (ST t).2.2.2 i j + meanGradW act dact C.B C.x dl (ST t).2.1 (ST t).1 (ST t).2.2.1 i j = _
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
    have hdir := muInv_dir hB htT hI hn0
    set O := Ops.orthogonalise ks (ε0 / Real.sqrt n)
        (fun i j => meanGradW act dact C.B C.x dl (ST t).2.1 (ST t).1 (ST t).2.2.1 i j
          + μ * (μ * (ST t).2.2.2 i j + meanGradW act dact C.B C.x dl (ST t).2.1 (ST t).1 (ST t).2.2.1 i j))
      with hOdef
    have hO : ∑ j, O i j * x j
        = ∑ s : Fin ((t + 1) * C.B), (∑ r : Fin ((t + 1) * C.B), CC t s r * ((∑ j, XX r j * x j) / n)) * DD s i := by
      have h1 : ∀ i j, O i j = (Matrix.of (fun i (s : Fin ((t + 1) * C.B)) => DD s i) * ((1 / (n : ℝ)) • CC t)
          * (Matrix.of (fun j (r : Fin ((t + 1) * C.B)) => XX r j))ᵀ) i j := fun i j => by
        rw [← hdir]; rfl
      simp_rw [h1]
      rw [apply_core]
      refine Finset.sum_congr rfl fun s _ => ?_
      congr 1
      refine Finset.sum_congr rfl fun r _ => ?_
      simp only [Matrix.smul_apply, smul_eq_mul]
      ring
    show (∑ j, (muonStep μ ks lam ε0 (ST t).2.1
        (meanGradW act dact C.B C.x dl (ST t).2.1 (ST t).1 (ST t).2.2.1) (ST t).2.2.2).1 i j * x j)
          * (1 / Real.sqrt n) = _
    have hsplit : (∑ j, (muonStep μ ks lam ε0 (ST t).2.1
        (meanGradW act dact C.B C.x dl (ST t).2.1 (ST t).1 (ST t).2.2.1) (ST t).2.2.2).1 i j * x j)
        = (∑ j, (ST t).2.1 i j * x j) - lam * Real.sqrt n * ∑ j, O i j * x j := by
      unfold muonStep
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun j _ => by rw [← hOdef]; ring
    have hw : (∑ w : Fin (t + 1), ∑ s : Fin ((w + 1) * C.B),
          (∑ r : Fin ((w + 1) * C.B), CC w s r * ((∑ j, XX r j * x j) / n)) * DD s i)
        = (∑ w : Fin t, ∑ s : Fin ((w + 1) * C.B),
            (∑ r : Fin ((w + 1) * C.B), CC w s r * ((∑ j, XX r j * x j) / n)) * DD s i)
          + ∑ s : Fin ((t + 1) * C.B),
            (∑ r : Fin ((t + 1) * C.B), CC t s r * ((∑ j, XX r j * x j) / n)) * DD s i := by
      rw [Fin.sum_univ_castSucc]
      rfl
    rw [hsplit, hw]
    linear_combination hI.2.2.2.1 x i - lam * (∑ j, O i j * x j) * hsq - lam * hO
  · have hn0 : 0 < n := Fin.pos j
    have hsq : Real.sqrt n * (1 / Real.sqrt n) = 1 := by
      have : Real.sqrt n ≠ 0 := (Real.sqrt_pos.mpr (by exact_mod_cast hn0)).ne'
      field_simp
    have hdir := muInv_dir hB htT hI hn0
    set O := Ops.orthogonalise ks (ε0 / Real.sqrt n)
        (fun i j => meanGradW act dact C.B C.x dl (ST t).2.1 (ST t).1 (ST t).2.2.1 i j
          + μ * (μ * (ST t).2.2.2 i j + meanGradW act dact C.B C.x dl (ST t).2.1 (ST t).1 (ST t).2.2.1 i j))
      with hOdef
    have hO : ∑ l, y l * O l j
        = ∑ r : Fin ((t + 1) * C.B), (∑ s : Fin ((t + 1) * C.B), CC t s r * ((∑ l, DD s l * y l) / n)) * XX r j := by
      have h1 : ∀ i j, O i j = (Matrix.of (fun i (s : Fin ((t + 1) * C.B)) => DD s i) * ((1 / (n : ℝ)) • CC t)
          * (Matrix.of (fun j (r : Fin ((t + 1) * C.B)) => XX r j))ᵀ) i j := fun i j => by
        rw [← hdir]; rfl
      simp_rw [h1]
      rw [apply_coreT]
      refine Finset.sum_congr rfl fun r _ => ?_
      congr 1
      refine Finset.sum_congr rfl fun s _ => ?_
      simp only [Matrix.smul_apply, smul_eq_mul]
      ring
    show (∑ l, y l * (muonStep μ ks lam ε0 (ST t).2.1
        (meanGradW act dact C.B C.x dl (ST t).2.1 (ST t).1 (ST t).2.2.1) (ST t).2.2.2).1 l j)
          * (1 / Real.sqrt n) = _
    have hsplit : (∑ l, y l * (muonStep μ ks lam ε0 (ST t).2.1
        (meanGradW act dact C.B C.x dl (ST t).2.1 (ST t).1 (ST t).2.2.1) (ST t).2.2.2).1 l j)
        = (∑ l, y l * (ST t).2.1 l j) - lam * Real.sqrt n * ∑ l, y l * O l j := by
      unfold muonStep
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun l _ => by rw [← hOdef]; ring
    have hw : (∑ w : Fin (t + 1), ∑ r : Fin ((w + 1) * C.B),
          (∑ s : Fin ((w + 1) * C.B), CC w s r * ((∑ l, DD s l * y l) / n)) * XX r j)
        = (∑ w : Fin t, ∑ r : Fin ((w + 1) * C.B),
            (∑ s : Fin ((w + 1) * C.B), CC w s r * ((∑ l, DD s l * y l) / n)) * XX r j)
          + ∑ r : Fin ((t + 1) * C.B),
            (∑ s : Fin ((t + 1) * C.B), CC t s r * ((∑ l, DD s l * y l) / n)) * XX r j := by
      rw [Fin.sum_univ_castSucc]
      rfl
    rw [hsplit, hw]
    linear_combination hI.2.2.2.2 y j - lam * (∑ l, y l * O l j) * hsq - lam * hO

theorem muInv_all (hB : 0 < C.B) : ∀ t ≤ C.T, muInv C μ ks act dact dl η lam ε0 Ws t
  | 0, _ => muInv_zero C μ ks act dact dl η lam ε0 Ws
  | t + 1, h => muInv_succ hB (Nat.lt_of_succ_le h) (muInv_all hB t (Nat.le_of_succ_le h))

/-- **The batch Muon program is T executed training steps**: after t ≤ T steps (Muon on W, μP SGD on U and v, all on
    the gradient of the batch-mean loss) the executed network's output on every training input x_b is the program
    moment f_(tB + b), its first and second layers are h1_(tB + b) and h2_(tB + b), its readout weights are
    v_t. -/
theorem muState_out (hB : 0 < C.B) {t : ℕ} (htT : t ≤ C.T) {b : ℕ} (hb : b < C.B) :
    BatchLimit.netOut act (ST t).2.1 (ST t).1 (ST t).2.2.1 (C.x b) = MO (C.lay.outIdx (t * C.B + b)) ∧
    (∀ i, BatchLimit.netH1 (ST t).1 (C.x b) i
      = h1B C μ ks (nzExec ε0) act dact η lam (RW i) MO (t * C.B + b)) ∧
    (∀ i, BatchLimit.netH2 act (ST t).2.1 (ST t).1 (C.x b) i
      = h2B C μ ks (nzExec ε0) act dact dl η lam (RW i) MO (t * C.B + b)) ∧
    (∀ i, (ST t).2.2.1 i = vB C μ ks (nzExec ε0) act dact dl η lam (RW i) MO (t * C.B)) := by
  have hI := muInv_all (C := C) (μ := μ) (ks := ks) (act := act) (dact := dact) (dl := dl) (η := η) (lam := lam)
    (ε0 := ε0) (Ws := Ws) hB t htT
  exact ⟨muInv_out htT hI hb, hI.1 b hb, fun i => muInv_h2 htT hI hb i, hI.2.1⟩

end Final

end TensorEngine.Programs.GenX.MuonBatch
