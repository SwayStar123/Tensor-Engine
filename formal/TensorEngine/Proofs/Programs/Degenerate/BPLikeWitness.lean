/- Two `BPLike` programs outside FwdThenBwd with pseudo-Lipschitz tanh nonlinearities, so `netsor_bplike_master_as`
   applies to both: W used forward, transposed, then forward again on a function of the transposed output (its last
   forward input is even in, not independent of, v); and W used transposed on v, then forward on tanh h with h
   independent of v (BP-like in TP2's literal reading, `wit2Mat`). -/
import TensorEngine.Proofs.Programs.Degenerate.BPLike
import TensorEngine.Proofs.Programs.General.X.MlpTanh

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

theorem bplike_witness : BPLike witMat witTr witPhi witRd 5 := by
  intro k hk
  refine ⟨fun h => ?_, fun u => ?_⟩
  · interval_cases k <;> simp_all [witMat, witTr, witRd]
  · interval_cases k <;> simp [witPhi, witTr, eg_flipB, oddG, witMat, witRd, pm]

theorem not_fwdThenBwd_witness : ¬ FwdThenBwd witMat witTr 5 := fun h => by
  simpa [witTr] using (h 3 4 (by norm_num) (by norm_num) (by simp [witMat])).2

lemma plx_eg {k : ℕ} (j : ℕ) : GenX.Plx fun u : Fin k → ℝ => eg u j :=
  LocPL.of_pl (L := 1) (p := 0) fun u v => by simpa using eg_lip j u v

theorem pl_witPhi (k : ℕ) : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (witPhi k) L p := by
  refine GenX.Plx.pl ?_
  unfold witPhi
  split_ifs
  · exact (plx_eg 0).comp GenX.lip_tanh
  · exact ((plx_eg 1).comp GenX.lip_dtanh).mul (plx_eg 2)
  · exact ((plx_eg 0).comp GenX.lip_tanh).add ((plx_eg 3).mul (plx_eg 3))
  · exact GenX.plx_const 1

theorem bplike_witness2 : BPLike wit2Mat wit2Tr wit2Phi witRd 4 := by
  intro k hk
  refine ⟨fun h => ?_, fun u => ?_⟩
  · interval_cases k <;> simp_all [wit2Mat, wit2Tr, witRd]
  · interval_cases k <;> simp [wit2Phi, wit2Tr, eg_flipB, oddG, wit2Mat, witRd, pm]

theorem not_fwdThenBwd_witness2 : ¬ FwdThenBwd wit2Mat wit2Tr 4 := fun h => by
  simpa [wit2Tr] using (h 1 3 (by norm_num) (by norm_num) (by simp [wit2Mat])).1

theorem pl_wit2Phi (k : ℕ) : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (wit2Phi k) L p := by
  refine GenX.Plx.pl ?_
  unfold wit2Phi
  split_ifs
  · exact plx_eg 0
  · exact (plx_eg 2).comp GenX.lip_tanh
  · exact GenX.plx_const 1

end TensorEngine.Programs
