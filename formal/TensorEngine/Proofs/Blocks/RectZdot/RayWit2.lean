/- The goal-3 witness on any class sizes (`class_ray_witness`): the dimension-class program `rayP` (W forward on 1, then
   transposed on its output) at sizes n_c(N) / N → ρ_c. The weights `CIdx rayP n` are the entries of the single matrix U,
   vector 0 is the hidden layer U 1/√n_1 and vector 1 is Uᵀ v0/√n_1, so the class-1 mean is the adjoint identity of
   `rect_ray_witness` with the identity activation; its limit is ρ_0/ρ_1 · E[ξ²]. -/
import TensorEngine.Proofs.Blocks.RectZdot.RayWit
import TensorEngine.Proofs.Blocks.RectZdot.Ray
import TensorEngine.Proofs.Blocks.Iid
import TensorEngine.Proofs.ElementwiseBasic

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs

/-- The matrix of `rayP` at class sizes n. -/
def rayU (n : Fin rayP.C → ℕ) (W : CIdx rayP n → ℝ) : Fin (n 0) → Fin (n 1) → ℝ :=
  fun p q => W ⟨rayP.mat 0, p, q⟩

lemma measurable_rayU (n : Fin rayP.C → ℕ) : Measurable (rayU n) :=
  measurable_pi_iff.2 fun _ => measurable_pi_iff.2 fun _ => measurable_pi_apply _

/-- The matrix entries of the executed `rayP` are iid N(0, 1). -/
lemma cLaw_rayU (n : Fin rayP.C → ℕ) : (cLaw rayP n).map (rayU n) = Limits.weightLaw (n 0) (n 1) := by
  have hinj : Function.Injective (fun x : Fin (n 0) × Fin (n 1) => (⟨rayP.mat 0, x.1, x.2⟩ : CIdx rayP n)) := by
    rintro ⟨p, q⟩ ⟨p', q'⟩ h
    simp only [Sigma.mk.inj_iff, heq_eq_eq, true_and] at h
    exact h
  have h1 := pi_map_comp_inj _ hinj
  have hflat : Measurable (fun (W : CIdx rayP n → ℝ) (x : Fin (n 0) × Fin (n 1)) => W ⟨rayP.mat 0, x.1, x.2⟩) :=
    measurable_pi_iff.2 fun x => measurable_pi_apply _
  have hcurry : Measurable (fun (x : Fin (n 0) × Fin (n 1) → ℝ) (p : Fin (n 0)) (q : Fin (n 1)) => x (p, q)) :=
    measurable_pi_iff.2 fun p => measurable_pi_iff.2 fun q => measurable_pi_apply _
  have e : rayU n = (fun (x : Fin (n 0) × Fin (n 1) → ℝ) (p : Fin (n 0)) (q : Fin (n 1)) => x (p, q)) ∘
      (fun (W : CIdx rayP n → ℝ) (x : Fin (n 0) × Fin (n 1)) => W ⟨rayP.mat 0, x.1, x.2⟩) := rfl
  rw [e, ← Measure.map_map hcurry hflat]
  have h2 : (cLaw rayP n).map (fun (W : CIdx rayP n → ℝ) (x : Fin (n 0) × Fin (n 1)) => W ⟨rayP.mat 0, x.1, x.2⟩)
      = stdG (Fin (n 0) × Fin (n 1)) := h1
  rw [h2, stdG_nested]

/-- Vector 0 of `rayP` is the hidden layer U 1/√n_1 (zero beyond its n_0 coordinates). -/
lemma rayP_vec0 (n : Fin rayP.C → ℕ) (W : CIdx rayP n → ℝ) (i : Fin (n 0)) :
    cvars rayP n W 2 0 i = Ops.linear (1 / Real.sqrt (n 1)) (rayU n W) (fun _ => 1) i := by
  simp [cvars, Fin.snoc, cNext, cInp, rayP, rayU]
  split_ifs with h
  · rfl
  · exact absurd i.isLt h

/-- Vector 1 of `rayP` is Uᵀ v0/√n_1. -/
lemma rayP_vec1 (n : Fin rayP.C → ℕ) (W : CIdx rayP n → ℝ) (j : Fin (n 1)) :
    cvars rayP n W 2 1 j = Ops.linearT (1 / Real.sqrt (n 1)) (rayU n W)
      (fun i => id (Ops.linear (1 / Real.sqrt (n 1)) (rayU n W) (fun _ => 1) i)) j := by
  simp [cvars, Fin.snoc, cNext, cInp, rayP, rayU, CSpec.outC, CSpec.inC]
  split_ifs with h
  · rfl
  · exact absurd j.isLt h

/-- The class-1 mean of vector 1 is the mean of Uᵀ v0/√n_1. -/
lemma rayP_avg (n : Fin rayP.C → ℕ) (W : CIdx rayP n → ℝ) :
    cAvg rayP n W 2 1 (fun r => r 1) = (∑ j, Ops.linearT (1 / Real.sqrt (n 1)) (rayU n W)
      (fun i => id (Ops.linear (1 / Real.sqrt (n 1)) (rayU n W) (fun _ => 1) i)) j) / n 1 := by
  unfold cAvg
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  have hc : rayP.outC ((1 : Fin 2) : ℕ) = (1 : Fin rayP.C) := rfl
  simp only [hc, ite_true]
  exact rayP_vec1 n W j

/-- **The goal-3 witness on any sizes** (`rayP`: W forward on 1, then transposed on its output). Exactly, the class-1
    mean of vector 1 is (n_0 / n_1) times the class-0 mean square of vector 0; for class sizes n_c(N) / N → ρ_c > 0 it
    converges in probability to ρ_0 / ρ_1. Its unbounded nonlinearity puts it outside `class_ray_transfer_real`. -/
theorem class_ray_witness (n : ℕ → Fin rayP.C → ℕ) (ρ : Fin rayP.C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (hn : ∀ c, Tendsto (fun N => (n N c : ℝ) / N) atTop (𝓝 (ρ c))) :
    (∀ N (W : CIdx rayP (n N) → ℝ), cAvg rayP (n N) W 2 1 (fun r => r 1)
      = (n N 0 : ℝ) / n N 1 * ((∑ i : Fin (n N 0), cvars rayP (n N) W 2 0 i ^ 2) / n N 0)) ∧
    ∀ ε : ℝ, 0 < ε → Tendsto (fun N => cLaw rayP (n N)
      {W | ε ≤ |cAvg rayP (n N) W 2 1 (fun r => r 1) - ρ 0 / ρ 1|}) atTop (𝓝 0) := by
  have hI : Tendsto (fun N => n N 1) atTop atTop := by
    rw [← tendsto_natCast_atTop_iff (R := ℝ)]
    have h1 : Tendsto (fun N => ((n N 1 : ℝ) / N) * (N : ℝ)) atTop atTop :=
      Tendsto.pos_mul_atTop (hρ 1) (hn 1) tendsto_natCast_atTop_atTop
    refine h1.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with N hN
    have : (N : ℝ) ≠ 0 := by exact_mod_cast hN.ne'
    field_simp
  have hr : Tendsto (fun N => (n N 0 : ℝ) / n N 1) atTop (𝓝 (ρ 0 / ρ 1)) := by
    refine ((hn 0).div (hn 1) (hρ 1).ne').congr' ?_
    filter_upwards [eventually_gt_atTop 0] with N hN
    have : (N : ℝ) ≠ 0 := by exact_mod_cast hN.ne'
    simp only [Pi.div_apply]
    field_simp
  obtain ⟨hex, hlim⟩ := rect_ray_witness (fun N => n N 0) (fun N => n N 1) (ρ 0 / ρ 1)
    (div_pos (hρ 0) (hρ 1)) hI hr id 1 zero_le_one fun x y => by simp
  have hint : ∫ x, id x * x ∂(gaussianReal 0 1) = 1 := by
    have := TensorEngine.integral_sq_gaussianReal_zero 1
    simpa [sq] using this
  refine ⟨fun N W => ?_, fun ε hε => ?_⟩
  · rw [rayP_avg, hex N (rayU (n N) W)]
    congr 2
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [rayP_vec0, sq]
    rfl
  · refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (hlim ε hε)
      (Eventually.of_forall fun N => zero_le) (Eventually.of_forall fun N => ?_)
    simp only [hint, mul_one]
    have hsub : {W : CIdx rayP (n N) → ℝ | ε ≤ |cAvg rayP (n N) W 2 1 (fun r => r 1) - ρ 0 / ρ 1|}
        ⊆ rayU (n N) ⁻¹' {U | ε ≤ |(∑ j, Ops.linearT (1 / Real.sqrt (n N 1)) U
          (fun i => id (Ops.linear (1 / Real.sqrt (n N 1)) U (fun _ => 1) i)) j) / n N 1 - ρ 0 / ρ 1|} := by
      intro W hW
      simpa [rayP_avg] using hW
    calc cLaw rayP (n N) _ ≤ cLaw rayP (n N) (rayU (n N) ⁻¹' _) := measure_mono hsub
      _ ≤ ((cLaw rayP (n N)).map (rayU (n N))) _ := Measure.le_map_apply (measurable_rayU _).aemeasurable _
      _ = _ := by rw [cLaw_rayU]

end TensorEngine.Blocks
