/- A `BPLike` program (its last forward input is even in, not independent of, v) outside FwdThenBwd (W is used forward, transposed, then forward again on a function of the
   transposed output), with pseudo-Lipschitz tanh nonlinearities: `netsor_bplike_master_as` applies to it. -/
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

end TensorEngine.Programs
