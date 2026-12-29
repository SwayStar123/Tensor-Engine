import TensorEngine.Proofs.VardimReal.UniformNet
import TensorEngine.Proofs.VardimReal.TailMoments

open MeasureTheory

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} (S : Spec C) (N : C → ℕ)

/-- The shipped operator norm's moments: `‖c + V‖_{L^{2a}} ≤ c + K_* + 2√(2a)`, `V = opNormMax`. -/
theorem eLpNorm_add_opNormMax_le {R ν J : ℝ} (hB : Balanced N R ν) (hJ : (S.M : ℝ) ≤ J)
    (hJ1 : 1 ≤ J) {a : ℕ} (ha : 1 ≤ a) {c : ℝ} (hc : 0 ≤ c) :
    eLpNorm (fun W => c + opNormMax S N W) (2 * a : ℕ) (law S N) ≤
      ENNReal.ofReal (c + Kstar R J + 2 * Real.sqrt (2 * a)) := by
  have := law_isProbabilityMeasure S N
  exact eLpNorm_add_const_le (measurable_opNormMax S N) (opNormMax_nonneg S N) (Kstar_nonneg R J)
    (fun _ hs => opNormMax_excess_tail S N hB hJ hJ1 hs) a ha hc

/-- The shared operator event at `K_*` has positive mass, since its failure bound
    (`opNormMax_tail_Kstar_zero`) is below one. -/
theorem operatorEvent_Kstar_pos {R ν J : ℝ} (hB : Balanced N R ν) (hJ : (S.M : ℝ) ≤ J)
    (hJ1 : 1 ≤ J) : 0 < law S N (operatorEvent S N (Kstar R J)) := by
  have := law_isProbabilityMeasure S N
  by_contra h
  have h0 : law S N (operatorEvent S N (Kstar R J)) = 0 := nonpos_iff_eq_zero.1 (not_lt.1 h)
  have hc := prob_compl_eq_one_sub (μ := law S N) (measurableSet_operatorEvent S N (Kstar R J))
  rw [h0, tsub_zero] at hc
  have h1 := operatorEvent_compl_Kstar S N hB hJ hJ1
  rw [hc, ENNReal.one_le_ofReal] at h1
  have hexp : Real.exp (-(2 * ν)) ≤ 1 := Real.exp_le_one_iff.2 (by linarith [hB.one_le])
  have := Real.exp_pos (-(2 * ν))
  linarith

#print axioms eLpNorm_add_opNormMax_le
#print axioms operatorEvent_Kstar_pos

end TensorEngine.VardimReal
