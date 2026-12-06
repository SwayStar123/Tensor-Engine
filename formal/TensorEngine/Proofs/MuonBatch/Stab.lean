import TensorEngine.Proofs.MuonBatch.SpanForm

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open SpanBatch

open Muon (nzExec)

/-- Muon's core is continuous wherever its normalization is continuous. -/
lemma core_cont {C : Cfg} {μ : ℝ} {ks : ℕ} {ε0 : ℝ} {k W : ℕ} {m0 : Fin k → ℝ}
    (hnz : ∀ w < W, ContinuousAt (nzExec ε0) (tauB C μ (eg m0) w)) :
    ∀ w < W, ∀ i j, ContinuousAt (fun m : Fin k → ℝ => coreB C μ ks (nzExec ε0) (eg m) w i j) m0 := by
  intro w hw i j
  have hc := muonMat_spanForm_continuousAt C.B μ ks (-1) ε0
    (g := SpanBatch.readGram C (eg m0) w) (by rw [muonTau_at_moments]; exact hnz w hw)
    (finProdFinEquiv.symm i) (finProdFinEquiv.symm j)
  have h := hc.comp (SpanBatch.continuous_readGram (k := k) C w).continuousAt
  simpa only [Function.comp_def, coeff_at_moments, neg_neg, one_mul, Equiv.apply_symm_apply] using h

end TensorEngine.Programs.GenX.MuonBatch
