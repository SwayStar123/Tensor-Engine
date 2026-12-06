/- Reconstruct Muon's recursive momentum buffer from the coherent gradient history. -/
import TensorEngine.Proofs.MuonBatch.SpanForm
import TensorEngine.Proofs.MuonBatch.Run

open Finset

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open SpanBatch
open Muon (muonStep nzExec)
open TensorEngine.BatchLimit (meanGradW batchMean)

variable (C : Cfg) (μ : ℝ) (ks : ℕ) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam ε0 : ℝ) {n : ℕ}
  (Ws : Idx (C.lay.tK + 1) n → ℝ)

local notation "ST" => state C (fun _ => 1) (muCore C μ ks (nzExec ε0)) act dact dl η lam Ws
  (muonMat C.B μ ks lam ε0)
local notation "MT" => muState C μ ks act dact dl η lam Ws ε0

private def gradScale (B n : ℕ) : ℝ := (1 / (B : ℝ)) * (1 / (n * Real.sqrt n))

private lemma physical_grad (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) (i j : Fin n) :
    meanGradW act dact C.B C.x dl W U v i j = gradScale C.B n * gradient C act dact dl W U v i j := by
  simp only [meanGradW, batchMean, gradient, gradScale, BatchLimit.netGradW, Finset.mul_sum]
  exact Finset.sum_congr rfl fun b _ => by simp only [one_div, mul_inv]; ring

/-- History and recursive-buffer executions agree on all network weights. -/
theorem muState_eq_span (t : ℕ) :
    (MT t).1 = (ST t).1 ∧ (MT t).2.1 = (ST t).2.1 ∧ (MT t).2.2.1 = (ST t).2.2.1 ∧
    ∀ i j, (MT t).2.2.2 i j = gradScale C.B n * ∑ s : Fin t, μ ^ (t - 1 - s.val) * (ST t).2.2.2 s i j := by
  induction t with
  | zero => simp [muState, state]
  | succ t ih =>
    obtain ⟨hU, hW, hv, hM⟩ := ih
    let G := fun s => if s = t then gradient C act dact dl (ST t).2.1 (ST t).1 (ST t).2.2.1 else (ST t).2.2.2 s
    let g := gradient C act dact dl (ST t).2.1 (ST t).1 (ST t).2.2.1
    have hg : G t = g := by simp [G, g]
    have hG (s : Fin t) : G s = (ST t).2.2.2 s := if_neg s.isLt.ne
    refine ⟨?_, ?_, ?_, ?_⟩
    · simp only [muState, state, hU, hW, hv]
    · funext i j
      simp only [muState, state, muonStep, hU, hW, hv, muonMat]
      congr 3
      funext i j
      change meanGradW act dact C.B C.x dl (ST t).2.1 (ST t).1 (ST t).2.2.1 i j
        + μ * (μ * (MT t).2.2.2 i j + meanGradW act dact C.B C.x dl (ST t).2.1 (ST t).1 (ST t).2.2.1 i j)
        = (1 / (n * Real.sqrt n)) * ∑ s : Fin (t + 1), nestCoeff C.B μ t s * G s i j
      rw [physical_grad, hM, Fin.sum_univ_castSucc]
      simp only [nestCoeff, Fin.val_last, Fin.val_castSucc, if_true, hg]
      have hsum : (∑ s : Fin t, (1 / (C.B : ℝ)) * (if s.castSucc = Fin.last t then 1 + μ else
          μ ^ (t - s.val + 1)) * G s i j) =
          (1 / (C.B : ℝ)) * (μ * μ) * ∑ s : Fin t, μ ^ (t - 1 - s.val) * (ST t).2.2.2 s i j := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun s _ => ?_
        have hne : s.castSucc ≠ Fin.last t := fun h => s.isLt.ne (congrArg Fin.val h)
        have hpow : t - s.val + 1 = t - 1 - s.val + 2 := by have := s.isLt; omega
        rw [if_neg hne, hG s, hpow, pow_add]
        ring
      rw [hsum]
      unfold gradScale g
      ring
    · simp only [muState, state, hU, hW, hv]
    · intro i j
      simp only [muState, state, muonStep, hU, hW, hv]
      change μ * (MT t).2.2.2 i j + meanGradW act dact C.B C.x dl (ST t).2.1 (ST t).1 (ST t).2.2.1 i j
        = gradScale C.B n * ∑ s : Fin (t + 1), μ ^ (t + 1 - 1 - s.val) * G s i j
      rw [hM, physical_grad, Fin.sum_univ_castSucc]
      simp only [Nat.add_sub_cancel, Fin.val_castSucc, Fin.val_last, Nat.sub_self, pow_zero, one_mul, hg]
      have hs : (∑ s : Fin t, μ ^ (t - s.val) * G s i j) =
          μ * ∑ s : Fin t, μ ^ (t - 1 - s.val) * (ST t).2.2.2 s i j := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun s _ => ?_
        have hpow : t - s.val = t - 1 - s.val + 1 := by have := s.isLt; omega
        rw [hG s, hpow, pow_succ]
        ring
      rw [hs]
      unfold g
      ring

variable {C μ ks act dact dl η lam ε0 Ws}

/-- **The batch Muon program is T executed training steps**: after t ≤ T steps (Muon on W, μP SGD on U and v, all on
    the gradient of the batch-mean loss) the executed network's output on every training input x_b is the program
    moment f_(tB + b), its first and second layers are h1_(tB + b) and h2_(tB + b), its readout weights are
    v_t. -/
theorem muState_out {t : ℕ} (htT : t ≤ C.T) {b : ℕ} (hb : b < C.B) :
    BatchLimit.netOut act (MT t).2.1 (MT t).1 (MT t).2.2.1 (C.x b) = muMo C μ ks (nzExec ε0) act dact dl η lam Ws (C.lay.outIdx (t * C.B + b)) ∧
    (∀ i, BatchLimit.netH1 (MT t).1 (C.x b) i
      = h1B C μ ks (nzExec ε0) act dact η lam (muRw C μ ks (nzExec ε0) act dact dl η lam Ws i) (muMo C μ ks (nzExec ε0) act dact dl η lam Ws) (t * C.B + b)) ∧
    (∀ i, BatchLimit.netH2 act (MT t).2.1 (MT t).1 (C.x b) i
      = h2B C μ ks (nzExec ε0) act dact dl η lam (muRw C μ ks (nzExec ε0) act dact dl η lam Ws i) (muMo C μ ks (nzExec ε0) act dact dl η lam Ws) (t * C.B + b)) ∧
    (∀ i, (MT t).2.2.1 i = vB C μ ks (nzExec ε0) act dact dl η lam (muRw C μ ks (nzExec ε0) act dact dl η lam Ws i) (muMo C μ ks (nzExec ε0) act dact dl η lam Ws) (t * C.B)) := by
  obtain ⟨hU, hW, hv, -⟩ := muState_eq_span C μ ks act dact dl η lam ε0 Ws t
  rw [hU, hW, hv]
  exact state_out (core_causal C μ ks (nzExec ε0)) muon_readsSpan htT hb

end TensorEngine.Programs.GenX.MuonBatch
