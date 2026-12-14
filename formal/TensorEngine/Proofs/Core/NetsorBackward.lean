/- The master theorem at an op's init backward-call row (`Core/NetsorBackward.lean`'s `bwdLimitOps`). -/
import TensorEngine.Proofs.Core.NetsorPivots
import TensorEngine.Proofs.Core.NetsorReadout
import TensorEngine.Proofs.Core.NetsorGate
import TensorEngine.Proofs.Core.NetsorLimit
import TensorEngine.Core.NetsorBackward

open MeasureTheory
noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Programs.GenX TensorEngine.Programs.GenX.NonSmooth
  TensorEngine.Programs.GenX.ParamControlled

variable {p : Prog} {μ : Model}

/-- A backward G-var is the first use of its matrix in its direction: no earlier stage shares its class. -/
theorem Prog.bwd_first (hU : p.unshared = true) (hG : p.Good) {j : ℕ} (hj : p.forward ≤ j) (hjl : j < p.instrs.length) :
    ∀ t < p.gStage μ.dOut j, cls (p.denote μ).mat (p.denote μ).tr t ≠
      cls (p.denote μ).mat (p.denote μ).tr (p.gStage μ.dOut j) := by
  intro t ht hcl
  obtain ⟨hm, htr⟩ := (cls_eq_iff _ _).1 hcl
  have hgs : p.gStage μ.dOut j = p.vectors μ + μ.dOut + j := by
    simp only [Prog.gStage, Prog.vectors, if_neg (not_lt.2 hj)]
  have hv : p.vectors μ = p.vecs.length + μ.dOut := rfl
  have hfl := Prog.unshared_forward hU
  have hKl : (p.denote μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut := p.tape_length μ.dOut hfl
  obtain ⟨hl, hst, hmat⟩ := Prog.bwd_stage (μ := μ) hU (a := p.gStage μ.dOut j)
    (by simp only [hgs, Prog.vectors]; omega) (by rw [hKl, hgs]; simp only [Prog.vectors]; omega)
  have hj' : p.gStage μ.dOut j - p.vectors μ - μ.dOut = j := by
    rw [hgs]
    omega
  simp only [hj'] at hl hst hmat
  obtain ⟨m0, sc0, e0, hi0, hm0, -⟩ := hG.instr j hjl
  have hins : p.instrs[j] = Instr.mk m0 true sc0 e0 := by
    have := List.getElem?_eq_getElem hjl
    rw [hi0] at this
    simpa [decide_eq_true hj] using this.symm
  have htrs : (p.denote μ).tr (p.gStage μ.dOut j) = true := by
    simp only [Prog.denote, Tape.denote, hst, hins]
  have hlt : p.instrs[j].mat < p.mats.length := Prog.unshared_mat hU j hjl
  by_cases htv : t < p.vectors μ
  · have := (Prog.vec_stage (μ := μ) htv).2.2
    rw [hm] at this
    omega
  by_cases htf : t < p.vectors μ + p.forward
  · obtain ⟨k, rfl⟩ : ∃ k, t = p.vectors μ + k := ⟨t - p.vectors μ, by omega⟩
    obtain ⟨hl', hst', -⟩ := Prog.fwd_stage (μ := μ) hU (show k < p.forward by omega)
    obtain ⟨m1, sc1, e1, hi1, -, -⟩ := hG.instr k hl'
    have hins1 : p.instrs[k] = Instr.mk m1 false sc1 e1 := by
      have := List.getElem?_eq_getElem hl'
      rw [hi1] at this
      simpa [show ¬ p.forward ≤ k by omega] using this.symm
    have : (p.denote μ).tr (p.vectors μ + k) = false := by
      simp only [Prog.denote, Tape.denote, hst', hins1]
    rw [this, htrs] at htr
    exact Bool.false_ne_true htr
  by_cases htm : t < p.vectors μ + p.forward + μ.dOut
  · have hmom := Prog.mom_stage_eq (μ := μ) hfl (a := t) (by omega) htm
    have : ((p.denote μ).mat t : ℕ) = p.mats.length + p.vectors μ := by
      simp only [Prog.denote, Tape.denote, hmom, Option.map_some, Option.getD_some, Stage.mat]
      exact Nat.mod_eq_of_lt (by
        have hm : p.matrices μ = p.mats.length + (p.vecs.length + μ.dOut) + 1 := rfl
        show p.mats.length + p.vectors μ < p.matrices μ
        omega)
    have h' := congrArg Fin.val hm
    rw [this, hmat] at h'
    omega
  · obtain ⟨hl', -, hmat'⟩ := Prog.bwd_stage (μ := μ) hU (a := t) (by omega) (by omega)
    have h' := congrArg Fin.val hm
    rw [hmat', hmat] at h'
    have := Prog.unshared_sep hU hl' hl (by omega) h'
    omega

end TensorEngine.Core.Netsor
