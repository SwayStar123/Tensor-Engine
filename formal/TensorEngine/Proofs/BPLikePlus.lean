import TensorEngine.Generated.BPLikePlus
import TensorEngine.Proofs.Programs.BPLikePlus.SquareMaster

namespace TensorEngine

open scoped MatrixOrder

theorem netsor_bplike_plus_master_as_identity_holds : netsor_bplike_plus_master_as_identity := by
  intro M d mat tr σ φ ψ μ S K ro hS hμ hro hφ hψ hBP
  exact ProgramsAS.netsor_bplike_plus_master_as mat tr σ φ ψ μ S K ro hS hμ hro hφ hψ hBP

open MeasureTheory ProbabilityTheory

private lemma ivRow_coord_secondMoment {d : ℕ} (m : Fin d → ℝ)
    {C : Matrix (Fin d) (Fin d) ℝ} (hC : C.PosSemidef) (i : Fin d) :
    (∫ u, u i ^ 2 ∂(Programs.IV.ivRow m C)) = C i i + m i ^ 2 := by
  let G := multivariateGaussian (WithLp.toLp 2 m) C
  have hmem : MemLp (fun z : EuclideanSpace ℝ (Fin d) => z i) 2 G :=
    IsGaussian.memLp_dual G (EuclideanSpace.proj i) 2 (by norm_num)
  -- Project the Gaussian mean before recovering the raw moment from the variance.
  have hmean : (∫ z : EuclideanSpace ℝ (Fin d), z i ∂G) = m i := by
    change (∫ z, (EuclideanSpace.proj (𝕜 := ℝ) i) z ∂G) = _
    rw [ContinuousLinearMap.integral_comp_id_comm IsGaussian.integrable_id,
      integral_id_multivariateGaussian]
    -- Projecting the bundled mean evaluates the original function at i.
    rfl
  have hv := (variance_eq_sub hmem).symm.trans
    (variance_eval_multivariateGaussian (μ := WithLp.toLp 2 m) hC i)
  change (∫ z, z i ^ 2 ∂G) - (∫ z, z i ∂G) ^ 2 = C i i at hv
  rw [hmean] at hv
  -- The row law is the same Gaussian expressed in ordinary function coordinates.
  calc
    _ = ∫ z, z i ^ 2 ∂G := integral_map_equiv (μ := G)
      (MeasurableEquiv.toLp 2 (Fin d → ℝ)).symm (fun u => u i ^ 2)
    _ = _ := sub_eq_iff_eq_add.mp hv

private lemma ivRow_sq_mul_sq_of_cov_zero {d : ℕ} (m : Fin d → ℝ)
    {C : Matrix (Fin d) (Fin d) ℝ} (hC : C.PosSemidef) (i j : Fin d) (hij : C i j = 0) :
    (∫ u, u i ^ 2 * u j ^ 2 ∂(Programs.IV.ivRow m C)) =
      (∫ u, u i ^ 2 ∂(Programs.IV.ivRow m C)) * (∫ u, u j ^ 2 ∂(Programs.IV.ivRow m C)) := by
  let G := multivariateGaussian (WithLp.toLp 2 m) C
  -- The pair is a linear image of the full Gaussian, even for singular C.
  have hpair : HasGaussianLaw (fun z : EuclideanSpace ℝ (Fin d) => (z i, z j)) G :=
    (IsGaussian.hasGaussianLaw_id (μ := G)).map_fun
      ((EuclideanSpace.proj i).prod (EuclideanSpace.proj j))
  have hind : IndepFun (fun z : EuclideanSpace ℝ (Fin d) => z i) (fun z => z j) G :=
    hpair.indepFun_of_covariance_eq_zero ((covariance_eval_multivariateGaussian
      (μ := WithLp.toLp 2 m) hC i j).trans hij)
  -- Pull each integral back to the Gaussian and factor the two squared projections.
  have he : MeasurableEmbedding (WithLp.ofLp : EuclideanSpace ℝ (Fin d) → (Fin d → ℝ)) :=
    (MeasurableEquiv.toLp 2 (Fin d → ℝ)).symm.measurableEmbedding
  simp only [Programs.IV.ivRow, he.integral_map]
  exact hind.integral_fun_comp_mul_comp (f := fun x : ℝ => x ^ 2) (g := fun x : ℝ => x ^ 2)
    (EuclideanSpace.proj (𝕜 := ℝ) i).measurable.aemeasurable
    (EuclideanSpace.proj (𝕜 := ℝ) j).measurable.aemeasurable
    (measurable_id.pow_const 2).aestronglyMeasurable (measurable_id.pow_const 2).aestronglyMeasurable

open Programs.IV.SquareWitness in
theorem netsor_bplike_plus_witness_identity_holds : netsor_bplike_plus_witness_identity := by
  let mat : ℕ → Fin 1 := fun _ => 0
  let σ : ℕ → ℝ := fun _ => 1
  let S : Matrix (Fin 2) (Fin 2) ℝ := 1
  let α := Programs.IV.momLimV mat tr σ φ ψ μ (CFC.sqrt S) 2
  have hμ (i : Fin 2) : ro i = true → μ i = 0 := by fin_cases i <;> simp [μ, ro]
  have hro (i j : Fin 2) : ro i ≠ ro j → S i j = 0 := by
    fin_cases i <;> fin_cases j <;> simp [S, ro, Matrix.one_apply]
  obtain ⟨hφ, hψ⟩ := regular
  have hBP := Programs.IV.bplikeFeedback_of_signed mat tr σ φ ψ μ S ro (fun _ => false) 2 signed
  -- The witness uses the moment rates, so its discarded coupling clause can use universe zero.
  obtain ⟨K, hK, hreg, _, _, hm, _⟩ := ProgramsAS.netsor_bplike_plus_master_as.{0}
    mat tr σ φ ψ μ S 2 ro Matrix.PosSemidef.one hμ hro hφ hψ hBP
  obtain ⟨hθ, hforward, hback, henergy⟩ :
      α 0 = 2 ∧ K 2 2 = 2 ∧ K 3 3 = 18 ∧ α 2 = 18 := by
    let m : Fin 4 → ℝ := Fin.append μ (0 : Fin 2 → ℝ)
    let P := Programs.IV.ivRow m K
    have hinput (i : Fin 2) : K (Fin.castAdd 2 i) (Fin.castAdd 2 i) = 1 := by
      simpa only [S, Matrix.one_apply_eq] using hK.inputs i i
    have hmul (t : Fin 2) : K (Fin.natAdd 2 t) (Fin.natAdd 2 t) =
        ∫ u, (Programs.IV.populationInput σ φ 2 α t u) ^ 2 ∂P := by
      have ht := hK.matmuls t t
      rw [if_pos ⟨rfl, rfl⟩] at ht
      simpa only [sq] using ht
    -- Register zero and the forward diagonal both read the uncentered second moment of x.
    have hx : (∫ u, u 0 ^ 2 ∂P) = 2 := by
      calc
        _ = K 0 0 + (1 : ℝ) ^ 2 := ivRow_coord_secondMoment m hK.psd 0
        _ = 2 := by norm_num [show K 0 0 = 1 from hinput 0]
    have hθ : α 0 = 2 := (hreg 0 (by decide)).trans hx
    have hforward : K 2 2 = 2 := by
      calc
        K 2 2 = ∫ u, (1 * u 0) ^ 2 ∂P := hmul 0
        _ = 2 := by simpa only [one_mul] using hx
    -- The readout and the forward output have zero mixed covariance and zero means.
    have hvg : (∫ u, u 1 ^ 2 * u 2 ^ 2 ∂P) = 2 := by
      calc
        _ = (∫ u, u 1 ^ 2 ∂P) * (∫ u, u 2 ^ 2 ∂P) :=
          ivRow_sq_mul_sq_of_cov_zero m hK.psd 1 2 (hK.mixed 1 0)
        _ = (K 1 1 + (0 : ℝ) ^ 2) * (K 2 2 + (0 : ℝ) ^ 2) := congrArg₂ (· * ·)
          (ivRow_coord_secondMoment m hK.psd 1) (ivRow_coord_secondMoment m hK.psd 2)
        _ = 2 := by norm_num [show K 1 1 = 1 from hinput 1, hforward]
    -- The frozen feedback contributes (1 + θ)² to the transpose diagonal.
    have hback : K 3 3 = 18 := by
      calc
        K 3 3 = ∫ u, (1 * ((1 + α 0) * u 1 * u 2)) ^ 2 ∂P := hmul 1
        _ = ∫ u, 9 * (u 1 ^ 2 * u 2 ^ 2) ∂P := by
          apply integral_congr_ae
          refine Filter.Eventually.of_forall fun u => ?_
          rw [hθ]
          ring
        _ = 18 := by
          rw [integral_const_mul, hvg]
          norm_num
    -- The terminal register reads the square of the centered transpose output.
    refine ⟨hθ, hforward, hback, ?_⟩
    calc
      α 2 = ∫ u, u 3 ^ 2 ∂P := hreg 2 le_rfl
      _ = K 3 3 + (0 : ℝ) ^ 2 := ivRow_coord_secondMoment m hK.psd 3
      _ = 18 := by norm_num [hback]
  refine ⟨hφ, hψ, hBP, ?_, ⟨K, hK, hforward, hback⟩, hθ, henergy, ?_, ?_⟩
  · norm_num [φ]
  · simpa only [← hθ] using hm 0 (by decide)
  · simpa only [← henergy] using hm 2 le_rfl

end TensorEngine
