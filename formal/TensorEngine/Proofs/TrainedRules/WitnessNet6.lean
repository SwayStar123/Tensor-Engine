/- Non-vacuity witness, part 7: the base-point hypotheses `Mlp2TBase` of the witness network, the Adam form of its
   (trivial) training, and the instance of `mlp2_relu_adam_trained_natural`. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedRules.WitnessNet4
import TensorEngine.Proofs.TrainedRules.WitnessNet5

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained.Witness

open Exp TensorEngine.Rules

theorem z3_eq (N : ℝ) (ω : Om N) (j : Fin (n3 N)) : net.z3 N ω j = net.y3 N ω j := by
  simp [Mlp2Net.z3, Mlp2Net.biasOut, Ops.biasAdd, net]

theorem sdq_upper (q : ℝ) (e : Exp) (hq : val A r e = q) : Upper A r (fun N : ℝ => (N ^ (q : ℝ)) ^ 2) e := by
  refine ⟨1, fun N hN => ?_⟩
  show (N ^ (q : ℝ)) ^ 2 ≤ 1 * N ^ (2 * val A r e)
  rw [← Real.rpow_natCast, ← Real.rpow_mul (by linarith), hq, one_mul]
  norm_num [mul_comm]

theorem tn_dh1_memLp (c : Fin 3) (N : ℝ) (j : Fin (n1 N)) : MemLp (fun ω : Om N => Tn.dh1 c N ω j) 2 :=
  memLp_of_zero N _ (fun ω => (tn_zero N ω c).2.2.1) j

theorem tn_dh2_memLp (c : Fin 3) (N : ℝ) (j : Fin (n2 N)) : MemLp (fun ω : Om N => Tn.dh2 c N ω j) 2 :=
  memLp_of_zero N _ (fun ω => (tn_zero N ω c).2.2.2.2.2.1) j

theorem witness_tbase : Mlp2TBase Tn A r := by
  have hm1 : ∀ N, 0 < n1 N := fun N => Nat.succ_pos _
  have hm3 : ∀ N, 0 < n3 N := fun N => Nat.one_pos
  have hd0 : ∀ N, 0 < d0 N := fun N => Nat.one_pos
  have th2 : ThetaSize A r n2 (Mlp2.width 1) := theta_n1
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · refine ⟨1, fun N hN => ?_⟩
    show ∫ ω : Om N, Ops.meanSquare (d0 N) (fun _ => (1 : ℝ)) ≤ 1 * N ^ (2 * val A r Exp.one)
    simp [Ops.meanSquare_eq, d0]
  · refine tbase_of_gauss Tn.L1 Z1 (fun N i j ω => rfl) indep_Z1 hasLaw_Z1 hm1 hd0 theta_d0 theta_n1
      (fun N j => memLp_const _) (fun c N j => memLp_of_zero N _ (fun ω => rfl) j)
      (fun N i => indepFun_const_right (fun ω j => Tn.L1.W0 N i j ω) (fun _ : Fin (d0 N) => (1 : ℝ))) ?_ ?_
    · exact ⟨1, fun N hN => by simp [val_one, Tn, mlp2Trunc, trLayer, net, lay1]⟩
    · exact ⟨1, fun N hN => by simp [val_one, Tn, mlp2Trunc, trLayer, net, lay1]⟩
  · refine tbase_of_gauss Tn.L2 Z2 (fun N i j ω => rfl) indep_Z2 hasLaw_Z2 hm1 hm1 theta_n1 theta_n1
      (fun N j => memLp_h1 N j) (fun c N j => tn_dh1_memLp c N j) (fun N i => hind2 N i) ?_ ?_
    · exact sdq_upper (-(1 / 2)) _ (by rw [val_width]; norm_num)
    · exact ⟨1, fun N hN => by simp [val_one, Tn, mlp2Trunc, trLayer, net, lay2]⟩
  · refine tbase_of_gauss Tn.L3 Z3 (fun N i j ω => rfl) indep_Z3 hasLaw_Z3 hm3 hm1 th2 theta_n3
      (fun N j => memLp_h2 N j) (fun c N j => tn_dh2_memLp c N j) (fun N i => hind3 N i) ?_ ?_
    · exact sdq_upper (-1) _ (by rw [val_width]; norm_num)
    · exact ⟨1, fun N hN => by simp [val_one, Tn, mlp2Trunc, trLayer, net, lay3]⟩
  · exact ⟨0, fun N hN => by
      show EQ Om n1 (fun _ _ _ => (0 : ℝ)) N ≤ _
      rw [EQ_zero]; simp⟩
  · exact ⟨0, fun N hN => by
      show EQ Om n2 (fun _ _ _ => (0 : ℝ)) N ≤ _
      rw [EQ_zero]; simp⟩
  · exact ⟨0, fun N hN => by
      show EQ Om n3 (fun _ _ _ => (0 : ℝ)) N ≤ _
      rw [EQ_zero]; simp⟩
  · have : Tn.ΔB1 = fun _ _ _ => 0 := funext fun N => funext fun ω => (tn_vanish N ω).2.2.1
    rw [this]
    exact ⟨0, fun N hN => by rw [EQ_zero]; simp⟩
  · have : Tn.ΔB2 = fun _ _ _ => 0 := funext fun N => funext fun ω => (tn_vanish N ω).2.2.2.2.2
    rw [this]
    exact ⟨0, fun N hN => by rw [EQ_zero]; simp⟩
  · have : Tn.ΔB3 = fun _ _ _ => 0 := funext fun N => funext fun ω => by
      funext i; simp [Tn, mlp2Trunc, net]
    rw [this]
    exact ⟨0, fun N hN => by rw [EQ_zero]; simp⟩
  · refine ⟨msInt_zero n1, msInt_zero n2, msInt_zero n3, ?_, ?_, ?_⟩
    · exact msInt_of_zero n1 _ fun N ω => (tn_vanish N ω).2.2.1
    · exact msInt_of_zero n2 _ fun N ω => (tn_vanish N ω).2.2.2.2.2
    · exact msInt_of_zero n3 _ fun N ω => by funext i; simp [Tn, mlp2Trunc, net]
  · refine ⟨msInt_of_memLp n1 _ fun N j => memLp_y1 N j, msInt_of_memLp n1 _ fun N j => ?_,
      msInt_of_memLp n2 _ fun N j => memLp_y2 N j, msInt_of_memLp n2 _ fun N j => ?_,
      msInt_of_memLp n3 _ fun N j => memLp_y3 N j⟩
    · have : (fun ω : Om N => Tn.z1 N ω j) = fun ω => net.y1 N ω j := funext fun ω => z1_eq N ω j
      rw [this]; exact memLp_y1 N j
    · have : (fun ω : Om N => Tn.z2 N ω j) = fun ω => net.y2 N ω j := funext fun ω => z2_eq N ω j
      rw [this]; exact memLp_y2 N j
  · exact ⟨fun c => msInt_of_zero n1 _ fun N ω => (tn_zero N ω c).1, fun c => msInt_of_zero n1 _ fun N ω =>
      (tn_zero N ω c).2.1, fun c => msInt_of_zero n2 _ fun N ω => (tn_zero N ω c).2.2.2.1, fun c =>
      msInt_of_zero n2 _ fun N ω => (tn_zero N ω c).2.2.2.2.1, fun c =>
      msInt_of_zero n3 _ fun N ω => (tn_zero N ω c).2.2.2.2.2.2.1⟩
  · refine ⟨msInt_of_memLp n1 _ fun N j => memLp_h1 N j, msInt_of_memLp n2 _ fun N j => memLp_h2 N j,
      msInt_of_memLp n3 _ fun N j => ?_, fun c => msInt_of_zero n1 _ fun N ω => (tn_zero N ω c).2.2.1,
      fun c => msInt_of_zero n2 _ fun N ω => (tn_zero N ω c).2.2.2.2.2.1,
      fun c => msInt_of_zero n3 _ fun N ω => (tn_zero N ω c).2.2.2.2.2.2.2⟩
    have : (fun ω : Om N => Tn.z3 N ω j) = fun ω => net.y3 N ω j := funext fun ω => z3_eq N ω j
    rw [this]; exact memLp_y3 N j

end TensorEngine.Rules.Trained.Witness
