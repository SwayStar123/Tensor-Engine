/- Non-vacuity witness with a NONZERO training history, part 2: the base-point hypotheses `Mlp2TBase` of the
   truncation of the witness network with ANY bounded measurable history (any grown parts and steps G_l, ΔW_l with
   the history hypotheses of History.lean). `Mlp2TBase` is independent of the optimizer and of the learning rates:
   forward claims at the base point (= the init, biases 0: unchanged from the trivial-history witness), sizes, scales,
   and the integrability of every change, which `mlp2Chg_of_history` derives from the boundedness and measurability of
   the steps. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedRules.HistoryMlp2
import TensorEngine.Proofs.TrainedRules.NaturalThmBasic
import TensorEngine.Proofs.TrainedRules.WitnessHist1
import TensorEngine.Proofs.TrainedRules.WitnessNet6

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained.Witness

open Exp TensorEngine.Rules

/-- The witness network with the given grown parts and steps (everything else as `net`). -/
noncomputable def withHist (G1 Δ1 : ∀ N, Om N → Fin (n1 N) → Fin (d0 N) → ℝ)
    (G2 Δ2 : ∀ N, Om N → Fin (n2 N) → Fin (n1 N) → ℝ) (G3 Δ3 : ∀ N, Om N → Fin (n3 N) → Fin (n2 N) → ℝ) :
    Mlp2Net Om d0 n1 n2 n3 :=
  { net with
    L1 := { lay1 with G := G1, ΔW := Δ1 }
    L2 := { lay2 with G := G2, ΔW := Δ2 }
    L3 := { lay3 with G := G3, ΔW := Δ3 } }

theorem measurableSet_event (N : ℝ) : MeasurableSet (Mlp2Event Z1 Z2 Z3 N) :=
  measurableSet_mlp2Event Z1 Z2 Z3 measurable_Z1 measurable_Z2 measurable_Z3 N

theorem w0m1 : ∀ N i j, AEStronglyMeasurable (fun ω : Om N => lay1.W0 N i j ω) volume := fun N i j =>
  (measurable_W0_1 N i j).aestronglyMeasurable
theorem w0m2 : ∀ N i j, AEStronglyMeasurable (fun ω : Om N => lay2.W0 N i j ω) volume := fun N i j =>
  (measurable_W0_2 N i j).aestronglyMeasurable
theorem w0m3 : ∀ N i j, AEStronglyMeasurable (fun ω : Om N => lay3.W0 N i j ω) volume := fun N i j =>
  (measurable_W0_3 N i j).aestronglyMeasurable

theorem hop_net : Mlp2Hop net (Mlp2Event Z1 Z2 Z3) := mlp2Hop_of_gauss net Z1 Z2 Z3 net_isGauss

/-- The init matrices are entrywise bounded on the operator-norm event. -/
theorem w0b1 : ∀ N, ∃ B, ∀ ω ∈ Mlp2Event Z1 Z2 Z3 N, ∀ i j, |lay1.W0 N i j ω| ≤ B :=
  History.W0b_of_opBound lay1 (fun N => 64 * lay1.sd N ^ 2) fun N ω hω => hop_net.1 N ω hω
theorem w0b2 : ∀ N, ∃ B, ∀ ω ∈ Mlp2Event Z1 Z2 Z3 N, ∀ i j, |lay2.W0 N i j ω| ≤ B :=
  History.W0b_of_opBound lay2 (fun N => 64 * lay2.sd N ^ 2) fun N ω hω => hop_net.2.1 N ω hω
theorem w0b3 : ∀ N, ∃ B, ∀ ω ∈ Mlp2Event Z1 Z2 Z3 N, ∀ i j, |lay3.W0 N i j ω| ≤ B :=
  History.W0b_of_opBound lay3 (fun N => 64 * lay3.sd N ^ 2) fun N ω hω => hop_net.2.2 N ω hω

/-- **The base-point hypotheses hold for the truncation of the witness network with any history satisfying the
    history hypotheses** (measurable, entrywise bounded grown parts and steps). -/
theorem tbase_of_hist (G1 Δ1 : ∀ N, Om N → Fin (n1 N) → Fin (d0 N) → ℝ)
    (G2 Δ2 : ∀ N, Om N → Fin (n2 N) → Fin (n1 N) → ℝ) (G3 Δ3 : ∀ N, Om N → Fin (n3 N) → Fin (n2 N) → ℝ)
    (h1 : History.HistLayer { lay1 with G := G1, ΔW := Δ1 } (Mlp2Event Z1 Z2 Z3))
    (h2 : History.HistLayer { lay2 with G := G2, ΔW := Δ2 } (Mlp2Event Z1 Z2 Z3))
    (h3 : History.HistLayer { lay3 with G := G3, ΔW := Δ3 } (Mlp2Event Z1 Z2 Z3)) :
    Mlp2TBase (mlp2Trunc (Mlp2Event Z1 Z2 Z3) (withHist G1 Δ1 G2 Δ2 G3 Δ3)) A r := by
  set M := withHist G1 Δ1 G2 Δ2 G3 Δ3 with hM
  set Th := mlp2Trunc (Mlp2Event Z1 Z2 Z3) M with hTh
  have hE := measurableSet_event
  have hvan : ∀ N ω, ω ∉ Mlp2Event Z1 Z2 Z3 N → Mlp2Vanish Th N ω := fun N ω hω =>
    mlp2Trunc_vanish _ M N ω hω
  have hΔB1 : Th.ΔB1 = fun _ _ _ => 0 := by
    funext N ω i; by_cases hω : ω ∈ Mlp2Event Z1 Z2 Z3 N <;> simp [hTh, hM, mlp2Trunc, withHist, net, hω]
  have hΔB2 : Th.ΔB2 = fun _ _ _ => 0 := by
    funext N ω i; by_cases hω : ω ∈ Mlp2Event Z1 Z2 Z3 N <;> simp [hTh, hM, mlp2Trunc, withHist, net, hω]
  have hΔB3 : Th.ΔB3 = fun _ _ _ => 0 := by
    funext N ω i; by_cases hω : ω ∈ Mlp2Event Z1 Z2 Z3 N <;> simp [hTh, hM, mlp2Trunc, withHist, net, hω]
  have hchg : History.Mlp2Chg Th := by
    refine History.mlp2Chg_of_history Th (E := Mlp2Event Z1 Z2 Z3) (h1.trunc hE) (h2.trunc hE) (h3.trunc hE)
      hvan (fun N j => memLp_const _) (fun N j => memLp_h1 N j) (fun N j => memLp_h2 N j) (fun N i => ?_)
      (fun N i => ?_) (fun N i => ?_) (fun N i => ?_) (fun N i => ?_)
    · have : (fun ω : Om N => Th.z1 N ω i) = fun ω => net.y1 N ω i := funext fun ω => z1_eq N ω i
      rw [this]; exact (measurable_y1 N i).aestronglyMeasurable
    · have : (fun ω : Om N => Th.z2 N ω i) = fun ω => net.y2 N ω i := funext fun ω => z2_eq N ω i
      rw [this]; exact (measurable_y2 N i).aestronglyMeasurable
    · rw [hΔB1]; exact MemLp.zero
    · rw [hΔB2]; exact MemLp.zero
    · rw [hΔB3]; exact MemLp.zero
  have hm1 : ∀ N, 0 < n1 N := fun N => Nat.succ_pos _
  have hm3 : ∀ N, 0 < n3 N := fun N => Nat.one_pos
  have hd0 : ∀ N, 0 < d0 N := fun N => Nat.one_pos
  have th2 : ThetaSize A r n2 (Mlp2.width 1) := theta_n1
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · refine ⟨1, fun N hN => ?_⟩
    show ∫ ω : Om N, Ops.meanSquare (d0 N) (fun _ => (1 : ℝ)) ≤ 1 * N ^ (2 * val A r Exp.one)
    simp [Ops.meanSquare_eq, d0]
  · refine tbase_of_gauss Th.L1 Z1 (fun N i j ω => rfl) indep_Z1 hasLaw_Z1 hm1 hd0 theta_d0 theta_n1
      (fun N j => memLp_const _) (fun c N j => memLp_of_zero N _ (fun ω => rfl) j)
      (fun N i => indepFun_const_right (fun ω j => Th.L1.W0 N i j ω) (fun _ : Fin (d0 N) => (1 : ℝ))) ?_ ?_
    · exact ⟨1, fun N hN => by simp [val_one, Th, M, mlp2Trunc, trLayer, withHist, net, lay1]⟩
    · exact ⟨1, fun N hN => by simp [val_one, Th, M, mlp2Trunc, trLayer, withHist, net, lay1]⟩
  · refine tbase_of_gauss Th.L2 Z2 (fun N i j ω => rfl) indep_Z2 hasLaw_Z2 hm1 hm1 theta_n1 theta_n1
      (fun N j => memLp_h1 N j) (fun c N j => hchg.dh1 c N j) (fun N i => hind2 N i) ?_ ?_
    · exact sdq_upper (-(1 / 2)) _ (by rw [val_width]; norm_num)
    · exact ⟨1, fun N hN => by simp [val_one, Th, M, mlp2Trunc, trLayer, withHist, net, lay2]⟩
  · refine tbase_of_gauss Th.L3 Z3 (fun N i j ω => rfl) indep_Z3 hasLaw_Z3 hm3 hm1 th2 theta_n3
      (fun N j => memLp_h2 N j) (fun c N j => hchg.dh2 c N j) (fun N i => hind3 N i) ?_ ?_
    · exact sdq_upper (-1) _ (by rw [val_width]; norm_num)
    · exact ⟨1, fun N hN => by simp [val_one, Th, M, mlp2Trunc, trLayer, withHist, net, lay3]⟩
  · exact ⟨0, fun N hN => by
      show EQ Om n1 (fun _ _ _ => (0 : ℝ)) N ≤ _
      rw [EQ_zero]; simp⟩
  · exact ⟨0, fun N hN => by
      show EQ Om n2 (fun _ _ _ => (0 : ℝ)) N ≤ _
      rw [EQ_zero]; simp⟩
  · exact ⟨0, fun N hN => by
      show EQ Om n3 (fun _ _ _ => (0 : ℝ)) N ≤ _
      rw [EQ_zero]; simp⟩
  · rw [hΔB1]
    exact ⟨0, fun N hN => by rw [EQ_zero]; simp⟩
  · rw [hΔB2]
    exact ⟨0, fun N hN => by rw [EQ_zero]; simp⟩
  · rw [hΔB3]
    exact ⟨0, fun N hN => by rw [EQ_zero]; simp⟩
  · refine ⟨msInt_zero n1, msInt_zero n2, msInt_zero n3, ?_, ?_, ?_⟩
    · rw [hΔB1]; exact msInt_zero n1
    · rw [hΔB2]; exact msInt_zero n2
    · rw [hΔB3]; exact msInt_zero n3
  · refine ⟨msInt_of_memLp n1 _ fun N j => memLp_y1 N j, msInt_of_memLp n1 _ fun N j => ?_,
      msInt_of_memLp n2 _ fun N j => memLp_y2 N j, msInt_of_memLp n2 _ fun N j => ?_,
      msInt_of_memLp n3 _ fun N j => memLp_y3 N j⟩
    · have : (fun ω : Om N => Th.z1 N ω j) = fun ω => net.y1 N ω j := funext fun ω => z1_eq N ω j
      rw [this]; exact memLp_y1 N j
    · have : (fun ω : Om N => Th.z2 N ω j) = fun ω => net.y2 N ω j := funext fun ω => z2_eq N ω j
      rw [this]; exact memLp_y2 N j
  · exact ⟨fun c => msInt_of_memLp n1 _ fun N j => hchg.dy1 c N j,
      fun c => msInt_of_memLp n1 _ fun N j => hchg.dz1 c N j,
      fun c => msInt_of_memLp n2 _ fun N j => hchg.dy2 c N j,
      fun c => msInt_of_memLp n2 _ fun N j => hchg.dz2 c N j,
      fun c => msInt_of_memLp n3 _ fun N j => hchg.dy3 c N j⟩
  · refine ⟨msInt_of_memLp n1 _ fun N j => memLp_h1 N j, msInt_of_memLp n2 _ fun N j => memLp_h2 N j,
      msInt_of_memLp n3 _ fun N j => ?_, fun c => msInt_of_memLp n1 _ fun N j => hchg.dh1 c N j,
      fun c => msInt_of_memLp n2 _ fun N j => hchg.dh2 c N j,
      fun c => msInt_of_memLp n3 _ fun N j => hchg.dz3 c N j⟩
    have : (fun ω : Om N => Th.z3 N ω j) = fun ω => net.y3 N ω j := funext fun ω => z3_eq N ω j
    rw [this]; exact memLp_y3 N j

end TensorEngine.Rules.Trained.Witness
