/- Repeated inputs, batch Muon: the m-fold repetition of every sample of a batch with a nonsingular Gram matrix has the
   same infinite-width limit of the executed output, although its own Gram matrix is singular (`muon_batch_limit` does not
   apply to it). A witness family on the whole ray of batch sizes. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.MuonBatch.Dedup
import TensorEngine.Proofs.MuonBatch.FinalLimit

set_option linter.deprecated false

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open TensorEngine.Programs.GenX.Muon (nzExec)

section Limit

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {act dact dl : ℝ → ℝ} {η lam ε0 : ℝ}
  (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (hε : 0 ≤ ε0) (hB : 0 < C.B)
  (hK : (Matrix.of fun a b : Fin C.B => C.ker a b).det ≠ 0) (hη : η ≠ 0) (hinj : Function.Injective act)
  (hdact : ∀ x, dact x ≠ 0) (hdact2 : ∃ y1 y2, dact y1 ≠ dact y2) (hdl : ∀ f, dl f ≠ 0)
  (hbd : ∃ B, ∀ x, |act x| ≤ B) (hμ : μ ≠ -1) {m : ℕ} (hm : 0 < m)
include ha hd hl hε hB hK hη hinj hdact hdact2 hdl hbd hμ hm

/-- **Repeating every sample m times leaves the batch Muon limit unchanged.** The executed output of the repeated batch
    (m B samples, input Gram matrix singular for m ≥ 2) on the input of sample b after t ≤ T steps converges in
    probability to the limit moment of the distinct batch at the class b / m. -/
theorem muon_rep_output_limit {t b : ℕ} (ht : t ≤ C.T) (hb : b < m * C.B) (ε : ℝ) (hε' : 0 < ε) :
    Tendsto (fun n => Programs.matsLaw ((repCfg m C).lay.tK + 1) n
      {Ws | ε ≤ |nOut act (muState (repCfg m C) μ ks act dact dl η lam Ws ε0 t).2.1
          (muState (repCfg m C) μ ks act dact dl η lam Ws ε0 t).1
          (muState (repCfg m C) μ ks act dact dl η lam Ws ε0 t).2.2.1 ((repCfg m C).x b)
        - muMomStar C μ ks (nzExec ε0) act dact dl η lam (C.lay.outIdx (t * C.B + b / m))|}) atTop (𝓝 0) := by
  have hb' : b / m < C.B := (Nat.div_lt_iff_lt_mul hm).2 (by rw [mul_comm]; exact hb)
  have h := (muon_exec_limit_full (ks := ks) (lam := lam) (ε0 := ε0) ha hd hl hε hB hK hη hinj hdact hdact2 hdl hbd hμ).2.2.2
    t ht (b / m) hb'
  exact output_rep_limit hm C μ ks act dact dl η lam ε0 t b _ (fun ε hε => h ε hε) ε hε'

end Limit

/-- A batch with two samples of the same input has a singular Gram matrix. -/
theorem gram_singular_of_eq (D : Cfg) {a b : ℕ} (hab : a ≠ b) (ha : a < D.B) (hb : b < D.B) (hx : D.x a = D.x b) :
    (Matrix.of fun i j : Fin D.B => D.ker i j).det = 0 := by
  refine Matrix.det_zero_of_row_eq (i := ⟨a, ha⟩) (j := ⟨b, hb⟩) (fun h => hab (by simpa using congrArg Fin.val h)) ?_
  funext j
  simp only [Matrix.of_apply, Cfg.ker, hx]

/-- A repeated batch (m ≥ 2) has a singular input Gram matrix: samples 0 and 1 are the same input. -/
theorem rep_gram_singular {m : ℕ} (hm : 2 ≤ m) (C : Cfg) (hB : 0 < C.B) :
    (Matrix.of fun a b : Fin (repCfg m C).B => (repCfg m C).ker a b).det = 0 := by
  have h2 : 2 ≤ (repCfg m C).B := le_trans hm (Nat.le_mul_of_pos_right m hB)
  refine gram_singular_of_eq (repCfg m C) (a := 0) (b := 1) (by omega) (by omega) (by omega) ?_
  show (fun k => C.x (0 / m) k) = fun k => C.x (1 / m) k
  rw [Nat.zero_div, Nat.div_eq_of_lt (by omega)]

end TensorEngine.Programs.GenX.MuonBatch
