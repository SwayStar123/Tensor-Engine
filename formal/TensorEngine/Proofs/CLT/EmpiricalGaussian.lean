import TensorEngine.Proofs.Blocks.GaussRows
import TensorEngine.Proofs.CLT.EmpiricalDelta
import TensorEngine.Proofs.CLT.GaussianMatrix
import TensorEngine.Proofs.CLT.IidVector
import TensorEngine.Proofs.CLT.VectorDelta

/-! Gaussian limit of a same-sample influence expansion. -/
open MeasureTheory ProbabilityTheory Filter Topology
noncomputable section
open scoped MatrixOrder Matrix.Norms.L2Operator

namespace TensorEngine.CLT.Empirical
open Programs

/-- The iid vector CLT in Pi coordinates with a square Gaussian factor. -/
lemma iid_gauss {d j : ℕ} (u : Vec d → Vec j) (hm : Measurable u)
    (h₂ : MemLp u 2 (stdPi d)) (h₀ : (∫ z, u z ∂stdPi d) = 0) :
    ∃ R : Matrix (Fin j) (Fin j) ℝ,
      TendstoInDistribution (fun (n : ℕ) E => Real.sqrt n • avg u E) atTop
        (R.mulVec) (rowLaw d) (stdG (Fin j)) := by
  let ψ : Fin j → Vec d → ℝ := fun i z => u z i
  have hmψ (i : Fin j) : Measurable (ψ i) := (measurable_pi_apply i).comp hm
  have h₂ψ (i : Fin j) : MemLp (ψ i) 2 (stdPi d) :=
    h₂.continuousLinearMap_comp (ContinuousLinearMap.proj (R := ℝ) i)
  have h₀ψ (i : Fin j) : (∫ z, ψ i z ∂stdPi d) = 0 := by
    change (∫ z, (ContinuousLinearMap.proj (R := ℝ) i) (u z) ∂stdPi d) = 0
    rw [ContinuousLinearMap.integral_comp_comm _ (h₂.integrable one_le_two), h₀, map_zero]
  let C := CLT.testCov (stdPi d) ψ
  let R := CFC.sqrt C
  have hC : C.PosSemidef := CLT.testCov_posSemidef (stdPi d) h₂ψ
  have hR : R * R.transpose = C := CLT.sqrt_mul_transpose hC
  have hmap : (multivariateGaussian 0 C).map (WithLp.ofLp (p := 2)) =
      (stdG (Fin j)).map (R.mulVec) := by
    rw [← hR, ← Blocks.stdG_map_matrix_toLp R, Measure.map_map (by fun_prop) (by fun_prop)]
    rfl
  have h := (CLT.iid_joint_clt (stdPi d) hmψ h₂ψ).continuous_comp
    (g := WithLp.ofLp (p := 2)) (by fun_prop)
  have hfl : (fun n (E : Rows d n) => WithLp.ofLp (CLT.jointFluctuation (stdPi d) ψ n E)) =
      (fun (n : ℕ) (E : Rows d n) => Real.sqrt n • avg u E) := by
    funext n E i
    change CLT.fluctuation (stdPi d) (ψ i) n E = (Real.sqrt n • avg u E) i
    rw [CLT.fluctuation_eq_sqrt_mean, h₀ψ, sub_zero]
    simp only [avg, ψ, Pi.smul_apply, smul_eq_mul, Finset.sum_apply, div_eq_mul_inv]
    ring
  refine ⟨R, ?_⟩
  rw [← hfl]
  have hh : TendstoInDistribution
      (fun n (E : Rows d n) => (WithLp.ofLp (p := 2) (CLT.jointFluctuation (stdPi d) ψ n E) : Vec j))
      atTop (WithLp.ofLp (p := 2)) (rowLaw d) (multivariateGaussian 0 C) := h
  refine ⟨hh.forall_aemeasurable, by fun_prop, ?_⟩
  simpa only [hmap] using hh.tendsto

/-- A measurable approximation with vanishing norm error has the same limit in law. -/
lemma converges_of_norm_error {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {P : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (P n)]
    {Ξ : Type*} [MeasurableSpace Ξ] {ν : Measure Ξ} [IsProbabilityMeasure ν]
    {j : ℕ} {X Y : ∀ n, Ω n → Vec j} {Z : Ξ → Vec j}
    (hx : TendstoInDistribution X atTop Z P ν) (hy : ∀ n, Measurable (Y n))
    (he : CvP P (fun n w => ‖Y n w - X n w‖) 0) :
    TendstoInDistribution Y atTop Z P ν := by
  let E (n : ℕ) (w : Ω n) := Y n w - X n w
  have hm (n : ℕ) : AEMeasurable (E n) (P n) :=
    (hy n).aemeasurable.sub (hx.forall_aemeasurable n)
  let E' (n : ℕ) := (hm n).mk (E n)
  have he' : CLT.CvPDist P E' 0 := by
    intro ε hε
    refine (he ε hε).congr' (Eventually.of_forall fun n => ?_)
    apply measure_congr
    filter_upwards [(hm n).ae_eq_mk] with w hw
    change E n w = E' n w at hw
    change (ε ≤ |‖E n w‖ - 0|) = (ε ≤ dist (E' n w) 0)
    rw [← hw, dist_zero_right, sub_zero, abs_norm]
  have hs := CLT.varying_continuous_comp_prodMk_cvpDist (g := fun z : Vec j × Vec j => z.2 + z.1)
    hx (fun n => (hm n).measurable_mk) he' (by fun_prop)
  refine (by simpa only [zero_add] using hs : TendstoInDistribution
    (fun n w => E' n w + X n w) atTop Z P ν).congr (fun n => ?_) EventuallyEq.rfl
  filter_upwards [(hm n).ae_eq_mk] with w hw
  change E n w = E' n w at hw
  rw [← hw]
  exact sub_add_cancel _ _

/-- Replace the iid fluctuation by its same-array approximation. -/
lemma iid_slutsky {d j : ℕ} {u : Vec d → Vec j} {X : ∀ n, Rows d n → Vec j} {x : Vec j}
    {R : Matrix (Fin j) (Fin j) ℝ} (hm : ∀ n, Measurable (X n))
    (he : CvP (rowLaw d) (fun n E => Real.sqrt n * ‖X n E - x - avg u E‖) 0)
    (hu : TendstoInDistribution (fun (n : ℕ) E => Real.sqrt n • avg u E) atTop
      (R.mulVec) (rowLaw d) (stdG (Fin j))) :
    TendstoInDistribution (fun (n : ℕ) E => Real.sqrt n • (X n E - x)) atTop
      (R.mulVec) (rowLaw d) (stdG (Fin j)) := by
  let U : ∀ n, Rows d n → Vec j := fun (n : ℕ) E => Real.sqrt n • avg u E
  let Y : ∀ n, Rows d n → Vec j := fun (n : ℕ) E => Real.sqrt n • (X n E - x)
  refine converges_of_norm_error (Y := Y) (X := U) hu
    (fun n => ((hm n).sub_const x).const_smul (Real.sqrt n)) ?_
  simpa only [Y, U, ← smul_sub, norm_smul, Real.norm_eq_abs,
    abs_of_nonneg (Real.sqrt_nonneg _)] using he

/-- A single vector CLT for the joint influence expansion. -/
theorem linearized_clt {d j : ℕ} {X : ∀ n, Rows d n → Vec j} {x : Vec j}
    (hx : Linearized d X x) :
    ∃ R : Matrix (Fin j) (Fin j) ℝ,
      TendstoInDistribution (fun (n : ℕ) E => Real.sqrt n • (X n E - x)) atTop
      (R.mulVec) (rowLaw d) (stdG (Fin j)) := by
  obtain ⟨u, hm, hum, h₂, h₀, he⟩ := hx
  obtain ⟨R, hu⟩ := iid_gauss u hum h₂ h₀
  exact ⟨R, iid_slutsky hm he hu⟩

end TensorEngine.CLT.Empirical
