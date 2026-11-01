/- Executed duration transfer and its missing weak-force premise, in the constant-feature subfamily. -/
import TensorEngine.Proofs.LongTraining.ConstantExec
import TensorEngine.Proofs.LongTraining.ContractProbability
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.SpecificLimits.Basic

open Filter Finset

noncomputable section

namespace TensorEngine.LongTraining

open Programs.GenX

/-- Without shrinking the force, the square-root duration schedule has unbounded drift. -/
theorem duration_unscaled_force (η : ℝ) (T : ℕ) {n : ℕ} (hn : 0 < n)
    (Ws : Programs.Idx (tK T + 1) n → ℝ) :
    constantOut 1 (fun _ => 0) (fun _ => -1) (η / Real.sqrt T) T Ws T -
      constantOut 1 (fun _ => 0) (fun _ => -1) (η / Real.sqrt T) T Ws 0 = η * Real.sqrt T := by
  rw [constantOut_constant_loss 1 (-1) (fun _ => 0) (η / Real.sqrt T) T hn Ws T]
  by_cases hT : T = 0
  · simp [hT]
  have hs : Real.sqrt (T : ℝ) ≠ 0 := Real.sqrt_ne_zero'.2 (by exact_mod_cast Nat.pos_of_ne_zero hT)
  have hsq := Real.sq_sqrt (by positivity : (0 : ℝ) ≤ T)
  field_simp
  rw [hsq]
  ring

/-- The engine's additional weak-force scaling restores the order-one displacement `η` exactly. -/
theorem duration_weak_force (η : ℝ) {T n : ℕ} (hT : 0 < T) (hn : 0 < n)
    (Ws : Programs.Idx (tK T + 1) n → ℝ) :
    constantOut 1 (fun _ => 0) (fun _ => -(1 / Real.sqrt T)) (η / Real.sqrt T) T Ws T -
      constantOut 1 (fun _ => 0) (fun _ => -(1 / Real.sqrt T)) (η / Real.sqrt T) T Ws 0 = η := by
  rw [constantOut_constant_loss 1 (-(1 / Real.sqrt T)) (fun _ => 0) (η / Real.sqrt T) T hn Ws T]
  have hs : Real.sqrt (T : ℝ) ≠ 0 := Real.sqrt_ne_zero'.2 (by exact_mod_cast hT)
  have hsq := Real.sq_sqrt (by positivity : (0 : ℝ) ≤ T)
  field_simp
  rw [hsq]
  ring

/-- Divergence occurs on every coupled initialization sample along every growing duration ray. -/
theorem duration_unscaled_force_diverges {η : ℝ} (hη : 0 < η) {N T : ℕ → ℕ}
    (hN : ∀ k, 0 < N k) (hT : Tendsto T atTop atTop)
    (Ws : (k : ℕ) → Programs.Idx (tK (T k) + 1) (N k) → ℝ) :
    Tendsto (fun k =>
      constantOut 1 (fun _ => 0) (fun _ => -1) (η / Real.sqrt (T k)) (T k) (Ws k) (T k) -
      constantOut 1 (fun _ => 0) (fun _ => -1) (η / Real.sqrt (T k)) (T k) (Ws k) 0)
      atTop atTop := by
  simp_rw [duration_unscaled_force η (T _) (hN _) (Ws _)]
  exact (Real.tendsto_sqrt_atTop.comp (tendsto_natCast_atTop_atTop.comp hT)).const_mul_atTop hη

/-- At Gaussian initialization the weak-force duration transfer has an explicit width tail,
    uniformly over every positive training duration. -/
theorem duration_weak_force_gaussian_tail (η : ℝ) {T n : ℕ} (hT : 0 < T) (hn : 0 < n)
    {ε : ℝ} (hε : 0 < ε) :
    Programs.matsLaw (tK T + 1) n
      {Ws | ε ≤ |constantOut 1 (fun _ => 0) (fun _ => -(1 / Real.sqrt T))
        (η / Real.sqrt T) T Ws T - η|} ≤ ENNReal.ofReal (1 / ((n : ℝ) * ε ^ 2)) := by
  have he : ∀ Ws : Programs.Idx (tK T + 1) n → ℝ,
      constantOut 1 (fun _ => 0) (fun _ => -(1 / Real.sqrt T)) (η / Real.sqrt T) T Ws T - η =
        initOutput (fun _ => 0) (fun _ => -(1 / Real.sqrt T)) (η / Real.sqrt T) T Ws := by
    intro Ws
    have h := duration_weak_force η hT hn Ws
    change _ - _ = η at h
    change _ = constantOut 1 (fun _ => 0) (fun _ => -(1 / Real.sqrt T)) (η / Real.sqrt T) T Ws 0
    linarith
  simp_rw [he]
  exact initOutput_tail (fun _ => 0) (fun _ => -(1 / Real.sqrt T)) (η / Real.sqrt T) T hn hε

/-- The deterministic endpoint `η` at every growing width, with no upper bound on duration. -/
theorem duration_weak_force_gaussian_joint (η : ℝ) {N T : ℕ → ℕ}
    (hN : ∀ k, 0 < N k) (hT : ∀ k, 0 < T k) (hNlim : Tendsto N atTop atTop)
    {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun k => Programs.matsLaw (tK (T k) + 1) (N k)
      {Ws | ε ≤ |constantOut 1 (fun _ => 0) (fun _ => -(1 / Real.sqrt (T k)))
        (η / Real.sqrt (T k)) (T k) Ws (T k) - η|}) atTop (nhds 0) := by
  have hc : Tendsto (fun k => (N k : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop.comp hNlim
  have hd : Tendsto (fun k => (N k : ℝ) * ε ^ 2) atTop atTop :=
    hc.atTop_mul_const (sq_pos_of_pos hε)
  have hr : Tendsto (fun k => 1 / ((N k : ℝ) * ε ^ 2)) atTop (nhds 0) := by
    simpa only [one_div, Function.comp_def] using tendsto_inv_atTop_zero.comp hd
  have he : Tendsto (fun k => ENNReal.ofReal (1 / ((N k : ℝ) * ε ^ 2))) atTop (nhds 0) := by
    simpa only [ENNReal.ofReal_zero, Function.comp_def] using (ENNReal.continuous_ofReal.tendsto 0).comp hr
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds he
    (fun _ => bot_le) (fun k => duration_weak_force_gaussian_tail η (hT k) (hN k) hε)

#print axioms duration_unscaled_force_diverges
#print axioms duration_weak_force
#print axioms duration_weak_force_gaussian_tail
#print axioms duration_weak_force_gaussian_joint

end TensorEngine.LongTraining
