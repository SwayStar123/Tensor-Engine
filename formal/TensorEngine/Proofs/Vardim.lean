/- Checked CDC-network claims: commensurate rays, and real ratios with and without pseudo-Lipschitz moment feedback. -/
import TensorEngine.Generated.Vardim
import TensorEngine.Proofs.Blocks.CDCExpansionCorrection
import TensorEngine.Proofs.Blocks.CDCMomentWitnessFinite
import TensorEngine.Proofs.Blocks.CDCMomentWitnessLimit
import TensorEngine.Proofs.Blocks.UniversalWitness
import TensorEngine.Proofs.Programs.BPLikePlus.VarDimMaster

namespace TensorEngine

theorem rectangular_master_univ_identity_holds : rectangular_master_univ_identity :=
  fun S => Blocks.block_master_univ S

theorem rectangular_relu_backprop_identity_holds : rectangular_relu_backprop_identity :=
  fun d hd => ⟨Blocks.CDC.Backprop.master_forward_executed d hd, Blocks.CDC.Backprop.master_executed d hd⟩

theorem rectangular_transpose_limit_identity_holds : rectangular_transpose_limit_identity :=
  ⟨Blocks.RectangularTranspose.mse, Blocks.RectangularTranspose.mean_tendsto⟩

theorem rectangular_univ_witness_identity_holds : rectangular_univ_witness_identity :=
  Blocks.block_univ_rademacher_witness

theorem stacked_relu_backprop_identity_holds : stacked_relu_backprop_identity :=
  fun d hd => ⟨Blocks.CDC.Backprop.Stacked.master_forward_executed d hd,
    Blocks.CDC.Backprop.Stacked.master_executed d hd⟩

theorem cdc_class_master_identity_holds : cdc_class_master_identity :=
  fun S hφ hψ => Blocks.CDC.classRows_master_stable (Blocks.CDC.blockPL_of_jointPL hφ hψ)

theorem cdc_channel_factorization_identity_holds : cdc_channel_factorization_identity :=
  fun S hφ hψ => Blocks.CDC.classLimit_factorization_all_stable (Blocks.CDC.blockPL_of_jointPL hφ hψ)

theorem cdc_expansion_witness_identity_holds : cdc_expansion_witness_identity :=
  fun d hd => ⟨Blocks.CDC.expansion_canonicalDot d hd, Blocks.CDC.expansion_canonical_master d hd⟩

theorem cdc_class_universality_identity_holds : cdc_class_universality_identity :=
  fun S => Blocks.CDC.netsor_master_vardim_commensurate_univ S

theorem cdc_master_commensurate_identity_holds : cdc_master_commensurate_identity :=
  fun S => Blocks.CDC.netsor_master_vardim_commensurate S

theorem cdc_plus_master_commensurate_identity_holds : cdc_plus_master_commensurate_identity :=
  fun S => Blocks.CDC.netsor_plus_master_vardim_commensurate S

theorem cdc_moment_feedback_witness_identity_holds : cdc_moment_feedback_witness_identity :=
  ⟨Blocks.CDC.MomentWitness.not_momentFree, Blocks.CDC.MomentWitness.rankStable,
    Blocks.CDC.MomentWitness.empirical_moment_not_ae_constant,
    Blocks.CDC.MomentWitness.final_input_not_ae_fixed_scale,
    Blocks.CDC.MomentWitness.plus_master_energy⟩

theorem cdc_silu_universality_witness_identity_holds : cdc_silu_universality_witness_identity :=
  ⟨Blocks.CDC.silu_not_affine, Blocks.CDC.rademacher_ne_gaussian,
    Blocks.CDC.siluExpansion_rademacher_master⟩

theorem cdc_zdot_identification_identity_holds : cdc_zdot_identification_identity := by
  intro C _ D S hφ hψ hMF K k
  exact ⟨fun ξ => Blocks.CDC.blockZ_eq_canonicalRow S
    (Blocks.CDC.blockPL_of_jointPL hφ hψ) (Blocks.CDC.momentFree_blocks hMF) K ξ k,
    fun {_} hi hic => Blocks.CDC.canonicalDot_normal S
      (Blocks.CDC.blockPL_of_jointPL hφ hψ) (Blocks.CDC.momentFree_blocks hMF) k hi hic⟩

theorem cdc_plus_zdot_identification_identity_holds : cdc_plus_zdot_identification_identity := by
  intro C _ S ρ T L p P hρ hT
  exact VardimReal.cdc_plus_zdot_identification S ρ P hρ hT

theorem cdc_plus_zdot_derivative_identity_holds : cdc_plus_zdot_derivative_identity := by
  intro C _ S ρ T L p P hρ k hd
  exact VardimReal.cdc_plus_zdot_derivative S ρ P hρ k hd

theorem cdc_iid_law_identity_holds : cdc_iid_law_identity :=
  fun S hφ hψ => Blocks.CDC.classZ_iid_stable (Blocks.CDC.blockPL_of_jointPL hφ hψ)

theorem cdc_gaussian_kernel_identity_holds : cdc_gaussian_kernel_identity :=
  fun S hφ hψ hMF K => ⟨Blocks.CDC.hasGaussianLaw_blockHat S K,
    Blocks.CDC.integral_blockHat S, Blocks.CDC.blockHat_kernel_canonical S
      (Blocks.CDC.blockPL_of_jointPL hφ hψ) (Blocks.CDC.momentFree_blocks hMF)⟩

theorem cdc_channel_witness_identity_holds : cdc_channel_witness_identity :=
  ⟨Blocks.CDC.fourFactor_nonconstant, Blocks.CDC.fourExpansion_factorization,
    Blocks.CDC.constantUse_forward_variance, Blocks.CDC.constantUse_transpose_variance⟩

theorem cdc_master_real_ratios_identity_holds : cdc_master_real_ratios_identity :=
  fun S => VardimReal.netsor_master_vardim_real_deg1_test S

theorem cdc_plus_master_real_ratios_identity_holds : cdc_plus_master_real_ratios_identity :=
  ⟨fun S _ _ _ P ρ hρ c ψ _ _ hψ n hn => VardimReal.netsor_plus_master_vardim_real_feedback_pl S P ρ hρ c ψ hψ n hn,
    fun _ _ _ J => J.toPL⟩

theorem cdc_plus_real_ratio_witness_identity_holds : cdc_plus_real_ratio_witness_identity :=
  ⟨⟨_, VardimReal.feedbackSpec_feedback 3⟩, VardimReal.feedbackSpec_not_degree_two,
    VardimReal.feedbackSpec_reads_moment, fun ρ hρ n hn => VardimReal.moment_feedback_real_ratio_instance ρ hρ n hn,
    VardimReal.moment_feedback_ratio_sensitive⟩

theorem cdc_bplike_plus_master_real_ratios_identity_holds : cdc_bplike_plus_master_real_ratios_identity := by
  intro C _ _ S D T E ρ L p P hT hρ rd hBP n w hw hn
  exact VardimReal.cdc_bplike_plus_master_real_ratios E ρ P hT hρ rd hBP n w hw hn

open MeasureTheory ProbabilityTheory in
private lemma gaussian_coord_second_moment {d : ℕ} (m : EuclideanSpace ℝ (Fin d))
    {K : Matrix (Fin d) (Fin d) ℝ} (hK : K.PosSemidef) (i : Fin d) :
    (∫ z, z i ^ 2 ∂(multivariateGaussian m K)) = K i i + m i ^ 2 := by
  have hL : MemLp (fun z : EuclideanSpace ℝ (Fin d) => z i) 2 (multivariateGaussian m K) :=
    IsGaussian.memLp_dual _ (EuclideanSpace.proj i) 2 (by norm_num)
  -- Project the Gaussian mean before expanding the diagonal covariance.
  have hm : (∫ z, z i ∂(multivariateGaussian m K)) = m i := by
    change (∫ z, (EuclideanSpace.proj (𝕜 := ℝ) i) z ∂(multivariateGaussian m K)) = _
    rw [(EuclideanSpace.proj (𝕜 := ℝ) i).integral_comp_id_comm
      (IsGaussian.integrable_id (μ := multivariateGaussian m K)), integral_id_multivariateGaussian]
  have h := (covariance_eq_sub hL hL).symm.trans (covariance_eval_multivariateGaussian (μ := m) hK i i)
  simpa only [pow_two, hm] using sub_eq_iff_eq_add.mp h

open Filter Topology MeasureTheory ProbabilityTheory VardimReal VardimReal.VarDimWitness in
theorem cdc_bplike_plus_witness_identity_holds : cdc_bplike_plus_witness_identity := by
  obtain ⟨⟨L, p, P⟩, hT⟩ := regular
  have hBP : seeds.BPLike rd := by
    refine seeds.bplike_of_signed rd (fun _ => false) ?_ ?_ ?_ signed
    · intro c i
      fin_cases c <;> simp [seeds, spec, rd]
    · intro c i j h
      obtain rfl : (i : Fin 1) = j := Subsingleton.elim _ _
      exact (h rfl).elim
    · intro k hk hd
      interval_cases k <;> decide
  have hpop (r : ℝ) (hr : 0 < r) :
      let ρ : Fin 2 → ℝ := ![1, r]
      seeds.Covariance ρ ∧ seeds.encoded.alpha ρ 2 = 2 ∧ seeds.rowCov ρ 1 2 2 = 2 ∧
        seeds.rowCov ρ 0 3 3 = 18 * r ∧ seeds.encoded.alpha ρ 4 = 18 * r := by
    let ρ : Fin 2 → ℝ := ![1, r]
    have hρ (c : Fin 2) : 0 < ρ c := by
      fin_cases c
      · exact zero_lt_one
      · exact hr
    -- Rounded widths realize both ratios in the population clauses of the master theorem.
    obtain ⟨hc, hm, _⟩ := cdc_bplike_plus_master_real_ratios seeds ρ P hT hρ rd hBP
      (fun m c => ⌊ρ c * m⌋₊) id tendsto_id
      (fun c => (tendsto_nat_floor_mul_div_atTop (hρ c).le).comp tendsto_natCast_atTop_atTop)
    let γ (c : Fin 2) := multivariateGaussian (WithLp.toLp 2 (seeds.rowMean c)) (seeds.rowCov ρ c)
    -- The native row law drops the Euclidean norm wrapper from this same Gaussian.
    have hread (c : Fin 2) (f : (Fin 4 → ℝ) → ℝ) (hf : Measurable f) :
        (∫ u, f u ∂(seeds.rowLaw ρ c)) = ∫ z, f z.ofLp ∂(γ c) :=
      integral_map (μ := γ c) (WithLp.measurable_ofLp 2 (Fin 4 → ℝ)).aemeasurable hf.aestronglyMeasurable
    have hsq (c : Fin 2) (i : Fin 4) :
        (∫ z, z i ^ 2 ∂(γ c)) = seeds.rowCov ρ c i i + seeds.rowMean c i ^ 2 :=
      gaussian_coord_second_moment (WithLp.toLp 2 (seeds.rowMean c)) (hc.psd c) i
    have hrowSq (c : Fin 2) (i : Fin 4) :
        (∫ u, u i ^ 2 ∂(seeds.rowLaw ρ c)) = seeds.rowCov ρ c i i + seeds.rowMean c i ^ 2 :=
      (hread c (fun u => u i ^ 2) (by fun_prop)).trans (hsq c i)
    have hxMean : seeds.rowMean 0 0 = 1 := hc.mean_inputs 0 0 0
    have hxVar : seeds.rowCov ρ 0 0 0 = 1 := (hc.inputs 0 0 0).trans (Matrix.one_apply_eq (0 : Fin 1))
    have hx : (∫ u, u 0 ^ 2 ∂(seeds.rowLaw ρ 0)) = 2 := by
      norm_num only [hrowSq 0 0, hxMean, hxVar]
    -- Both register 2 and the forward variance use the uncentered second moment of x.
    have hθ : seeds.encoded.alpha ρ 2 = 2 := (hm 2 (by decide)).trans hx
    have hfwd : seeds.rowCov ρ 1 2 2 = 2 := by
      rw [hc.matmuls 1 2 2 (by decide) (by decide),
        if_pos (show spec.outputClass 2 = 1 ∧ spec.sameClass 2 2 from ⟨rfl, rfl, rfl⟩)]
      change (1 / 1 : ℝ) * (∫ u, (1 * u 0) * (1 * u 0) ∂(seeds.rowLaw ρ 0)) = 2
      simpa only [div_one, one_mul, pow_two] using hx
    have hvMean : seeds.rowMean 1 1 = 0 := hc.mean_inputs 1 1 0
    have hvVar : seeds.rowCov ρ 1 1 1 = 1 := (hc.inputs 1 0 0).trans (Matrix.one_apply_eq (0 : Fin 1))
    have hmixed : seeds.rowCov ρ 1 1 2 = 0 := hc.mixed 1 0 2 (by decide)
    -- The two class-1 coordinates form a Gaussian pair with zero covariance.
    have hpair : HasGaussianLaw (fun z : EuclideanSpace ℝ (Fin 4) => (z 1, z 2)) (γ 1) :=
      IsGaussian.hasGaussianLaw_id.map_fun
        ((EuclideanSpace.proj (𝕜 := ℝ) (1 : Fin 4)).prod (EuclideanSpace.proj (2 : Fin 4)))
    have hind := hpair.indepFun_of_covariance_eq_zero
      ((covariance_eval_multivariateGaussian (μ := WithLp.toLp 2 (seeds.rowMean 1))
        (hc.psd 1) 1 2).trans hmixed)
    have hindSq : IndepFun (fun z : EuclideanSpace ℝ (Fin 4) => z 1 ^ 2) (fun z => z 2 ^ 2) (γ 1) :=
      hind.comp (φ := fun x : ℝ => x ^ 2) (ψ := fun x : ℝ => x ^ 2) (by fun_prop) (by fun_prop)
    have hprod : (∫ u, u 1 ^ 2 * u 2 ^ 2 ∂(seeds.rowLaw ρ 1)) = 2 := by
      rw [hread 1 (fun u => u 1 ^ 2 * u 2 ^ 2) (by fun_prop)]
      change (∫ z, z 1 ^ 2 * z 2 ^ 2 ∂(γ 1)) = 2
      rw [hindSq.integral_fun_mul_eq_mul_integral (by fun_prop) (by fun_prop)]
      norm_num only [hsq 1 1, hsq 1 2, hvVar, hvMean, hfwd, hc.mean_outputs 1 2 (by decide)]
    -- The transpose reads (1 + θ) v g₀ in class 1 and retains W's original fan-in.
    have hback : seeds.rowCov ρ 0 3 3 = 18 * r := by
      rw [hc.matmuls 0 3 3 (by decide) (by decide),
        if_pos (show spec.outputClass 3 = 0 ∧ spec.sameClass 3 3 from ⟨rfl, rfl, rfl⟩)]
      let a := seeds.encoded.alpha ρ 2
      change (r / 1) * (∫ u, (1 * ((1 + a) * u 1 * u 2)) * (1 * ((1 + a) * u 1 * u 2))
        ∂(seeds.rowLaw ρ 1)) = 18 * r
      have hfactor (x y : ℝ) : ((1 + a) * x * y) * ((1 + a) * x * y) = 9 * (x ^ 2 * y ^ 2) := by
        rw [show a = 2 from hθ]
        ring
      simp only [div_one, one_mul, hfactor, integral_const_mul, hprod]
      ring
    refine ⟨hc, hθ, hfwd, hback, (hm 4 le_rfl).trans ?_⟩
    -- The terminal register is the second moment of the centered transpose output.
    change (∫ u, u 3 ^ 2 ∂(seeds.rowLaw ρ 0)) = 18 * r
    simp only [hrowSq 0 3, hc.mean_outputs 0 3 (by decide), hback, zero_pow (by decide : 2 ≠ 0), add_zero]
  let n (m : ℕ) (c : Fin 2) := if c = 0 then m else 2 * m
  let ρ : Fin 2 → ℝ := ![1, 2]
  have hn (c : Fin 2) : Tendsto (fun m : ℕ => (n m c : ℝ) / m) atTop (𝓝 (ρ c)) := by
    apply tendsto_const_nhds.congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with m hm
    have hne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
    fin_cases c <;> simp [n, ρ, hne, mul_div_assoc]
  have hρ (c : Fin 2) : 0 < ρ c := by fin_cases c <;> norm_num [ρ]
  obtain ⟨_, _, _, _, hm⟩ := cdc_bplike_plus_master_real_ratios seeds ρ P hT hρ rd hBP n id tendsto_id hn
  obtain ⟨_, hθ, _, _, henergy⟩ := hpop 2 (by norm_num)
  refine ⟨⟨L, p, P⟩, hT, hBP, ?_, hpop, ?_, ?_⟩
  · norm_num [ClassSeeds.body, spec]
  · simpa only [ρ, hθ] using hm 2 (by decide)
  · simpa only [ρ, henergy, show (18 : ℝ) * 2 = 36 by norm_num] using hm 4 le_rfl

end TensorEngine
