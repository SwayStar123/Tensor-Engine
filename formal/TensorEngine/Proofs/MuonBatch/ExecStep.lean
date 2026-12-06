/- One executed Muon step on a batch (continuation of `Exec.lean`): the Nesterov input is A diag(c) Bᵀ/(n√n) over the
   columns of all steps ≤ t, so Muon's direction is A (R_t/n) Bᵀ (`orthogonalise_core`, K = (t + 1) B columns), and
   the invariant `muInv` is preserved; after t ≤ T steps the executed network is the program (`muState_out`). -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.MuonBatch.Exec

set_option linter.deprecated false

open Finset Matrix

noncomputable section

open TensorEngine.BatchLimit (meanGradW)

namespace TensorEngine.Programs.GenX.MuonBatch

open TensorEngine.Programs.GenX.Muon (muonStep nzExec orthogonalise_core gramN)

section Step

variable (C : Cfg) (μ : ℝ) (ks : ℕ) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam ε0 : ℝ) {n : ℕ}
  (Ws : Idx (C.lay.tK + 1) n → ℝ)

local notation "RW" => muRw C μ ks (nzExec ε0) act dact dl η lam Ws
local notation "MO" => muMo C μ ks (nzExec ε0) act dact dl η lam Ws
local notation "XX " s:max j:max => act (h1B C μ ks (nzExec ε0) act dact η lam (RW j) MO s)
local notation "DD " s:max i:max => d2B C μ ks (nzExec ε0) act dact dl η lam (RW i) MO s
local notation "CC" => coreB C μ ks (nzExec ε0) MO
local notation "ST" => muState C μ ks act dact dl η lam Ws ε0

variable {C μ ks act dact dl η lam ε0 Ws}

/-- The Nesterov input of step t is A diag(c) Bᵀ/(n√n) with A = [δ_0 ..], B = [x_0 ..] over the first (t + 1) B
    columns. -/
lemma muInv_nest (hB : 0 < C.B) {t : ℕ} (htT : t < C.T) (hI : muInv C μ ks act dact dl η lam ε0 Ws t) :
    (fun i j => meanGradW act dact C.B C.x dl (ST t).2.1 (ST t).1 (ST t).2.2.1 i j
        + μ * (μ * (ST t).2.2.2 i j + meanGradW act dact C.B C.x dl (ST t).2.1 (ST t).1 (ST t).2.2.1 i j))
      = Matrix.of.symm ((1 / (n * Real.sqrt n)) • (Matrix.of (fun i (s : Fin ((t + 1) * C.B)) => DD s i)
          * nestB C μ t ((t + 1) * C.B) * (Matrix.of (fun j (r : Fin ((t + 1) * C.B)) => XX r j))ᵀ)) := by
  funext i j
  rw [muInv_gradW htT.le hI i j, hI.2.2.1 i j]
  show _ = (1 / (n * Real.sqrt n)) * (Matrix.of (fun i (s : Fin ((t + 1) * C.B)) => DD s i)
    * nestB C μ t ((t + 1) * C.B) * (Matrix.of (fun j (r : Fin ((t + 1) * C.B)) => XX r j))ᵀ) i j
  rw [Matrix.mul_apply]
  simp only [Matrix.mul_diagonal, nestB, Matrix.of_apply, Matrix.transpose_apply]
  have hn := nz_of i
  have hs : Real.sqrt n ≠ 0 := (Real.sqrt_pos.mpr (by exact_mod_cast Fin.pos i)).ne'
  have hBr : (C.B : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hB.ne'
  set g : ℕ → ℝ := fun s => DD s i * (1 / (C.B : ℝ) * (if s / C.B = t then 1 + μ else μ ^ (t - s / C.B + 1)))
    * XX s j with hg
  have hsum := sum_fin_succ_blocks g C.B t
  simp only [hg] at hsum
  rw [hsum]
  set bl : ℕ → ℝ := fun s => ∑ a : Fin C.B, DD (s * C.B + a) i * XX (s * C.B + a) j with hbl
  have h1 : ∀ s : ℕ, 1 / (C.B : ℝ) * ∑ a : Fin C.B, 1 / (n : ℝ) * DD (s * C.B + a) i * XX (s * C.B + a) j
      * (1 / Real.sqrt n) = 1 / (C.B * n * Real.sqrt n) * bl s := by
    intro s
    simp only [hbl]
    rw [Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun a _ => ?_
    field_simp
  have h2 : ∀ (c : ℝ) (s : ℕ), ∑ a : Fin C.B, DD (s * C.B + a) i * c * XX (s * C.B + a) j = c * bl s := by
    intro c s
    simp only [hbl]
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun a _ => by ring
  have hw : ∀ w : Fin t, ∑ a : Fin C.B, DD (w * C.B + a) i
        * (1 / (C.B : ℝ) * (if (w * C.B + a) / C.B = t then 1 + μ else μ ^ (t - (w * C.B + a) / C.B + 1)))
        * XX (w * C.B + a) j = (1 / (C.B : ℝ) * μ ^ (t - w + 1)) * bl w := by
    intro w
    rw [← h2]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [col_div a.isLt, if_neg (ne_of_lt w.isLt)]
  have hl : ∑ a : Fin C.B, DD (t * C.B + a) i
        * (1 / (C.B : ℝ) * (if (t * C.B + a) / C.B = t then 1 + μ else μ ^ (t - (t * C.B + a) / C.B + 1)))
        * XX (t * C.B + a) j = (1 / (C.B : ℝ) * (1 + μ)) * bl t := by
    rw [← h2]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [col_div a.isLt, if_pos rfl]
  simp only [hw, hl, h1]
  have hM : μ * (μ * ∑ s : Fin t, μ ^ (t - 1 - s) * (1 / (C.B * n * Real.sqrt n) * bl s))
      = 1 / (n * Real.sqrt n) * ∑ w : Fin t, (1 / (C.B : ℝ) * μ ^ (t - w + 1)) * bl w := by
    simp only [Finset.mul_sum]
    refine Finset.sum_congr rfl fun w _ => ?_
    have hp : μ ^ (t - (w : ℕ) + 1) = μ ^ (t - 1 - (w : ℕ)) * μ * μ := by
      have := w.isLt
      rw [show t - (w : ℕ) + 1 = (t - 1 - (w : ℕ)) + 2 by omega, pow_add]
      ring
    rw [hp]
    field_simp
  rw [mul_add (1 / ((n : ℝ) * Real.sqrt n)), ← hM]
  field_simp
  ring

end Step

end TensorEngine.Programs.GenX.MuonBatch
