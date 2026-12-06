/- Checked CDC-network claims for commensurate, real-ratio and varying profiles. -/
import TensorEngine.Generated.Vardim
import TensorEngine.Proofs.Blocks.CDCExpansionCorrection
import TensorEngine.Proofs.Blocks.CDCMomentWitnessFinite
import TensorEngine.Proofs.Blocks.CDCMomentWitnessLimit
import TensorEngine.Proofs.Blocks.UniversalWitness
import TensorEngine.Proofs.CLT.GaussianMoments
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

-- These identities quantify over the full theorem signatures, including implicit parameters and instances.
theorem vardim_forward_rate_identity_holds : vardim_forward_rate_identity :=
  @VardimReal.vardim_forward_rate

theorem vardim_complete_of_summable_identity_holds : vardim_complete_of_summable_identity :=
  @VardimReal.vardim_complete_of_summable

theorem vardim_as_of_summable_identity_holds : vardim_as_of_summable_identity :=
  @VardimReal.vardim_as_of_summable

theorem vardim_as_balanced_profiles_identity_holds : vardim_as_balanced_profiles_identity :=
  @VardimReal.vardim_as_balanced_profiles

theorem vardim_gaussian_forward_rate_identity_holds : vardim_gaussian_forward_rate_identity :=
  @VardimReal.GaussianInputs.forward_rate

theorem vardim_gaussian_as_of_summable_identity_holds : vardim_gaussian_as_of_summable_identity :=
  @VardimReal.GaussianInputs.as_of_summable

theorem vardim_balanced_rate_identity_holds : vardim_balanced_rate_identity :=
  @VardimReal.vardim_balanced_rate

theorem vardim_balanced_complete_identity_holds : vardim_balanced_complete_identity :=
  @VardimReal.vardim_balanced_complete

theorem vardim_balanced_as_of_summable_identity_holds : vardim_balanced_as_of_summable_identity :=
  @VardimReal.vardim_balanced_as_of_summable

theorem vardim_feedback_balanced_rate_identity_holds : vardim_feedback_balanced_rate_identity :=
  @VardimReal.vardim_feedback_balanced_rate

theorem vardim_feedback_as_of_summable_identity_holds : vardim_feedback_as_of_summable_identity :=
  @VardimReal.vardim_feedback_as_of_summable

theorem vardim_feedback_as_balanced_profiles_identity_holds : vardim_feedback_as_balanced_profiles_identity :=
  @VardimReal.vardim_feedback_as_balanced_profiles

theorem vardim_feedback_as_of_ratio_identity_holds : vardim_feedback_as_of_ratio_identity :=
  @VardimReal.vardim_feedback_as_of_ratio

theorem vardim_feedback_balanced_witness_identity_holds : vardim_feedback_balanced_witness_identity :=
  @VardimReal.feedbackSpec_alternating_as

/-- The one- and two-layer native input experiments both use TP1's width product. -/
theorem vardim_slow_min_not_as_identity_holds : vardim_slow_min_not_as_identity :=
  VardimRate.vardim_slow_min_not_as

theorem vardim_unbalanced_transpose_not_prob_identity_holds : vardim_unbalanced_transpose_not_prob_identity :=
  VardimRate.vardim_unbalanced_transpose_not_prob

theorem localize_moment_feedback_identity_holds : localize_moment_feedback_identity := by
  intro C _ _ S T ρ r L p ν n P hρ hν hn
  exact VardimReal.localize_moment_feedback P hρ hν hn

theorem local_feedback_master_real_ratios_identity_holds : local_feedback_master_real_ratios_identity := by
  intro C _ _ S T ρ r L p ν n P hρ hν hn
  exact VardimReal.local_feedback_master_real_ratios P hρ hν hn

theorem rms_norm_layer_norm_real_ratios_identity_holds : rms_norm_layer_norm_real_ratios_identity := by
  intro ρ hρ n ν hν hn
  exact VardimReal.rmsNorm_layerNorm_real_ratios ρ hρ hν hn

theorem uniform_tight_empirical_abs_power_identity_holds : uniform_tight_empirical_abs_power_identity := by
  intro C _ _ _ S T R hR hlocal k hk q hq δ hδ
  exact VardimReal.uniform_tight_empiricalAbsPower S hR hlocal hk hq hδ

theorem cdc_bplike_plus_master_real_ratios_identity_holds : cdc_bplike_plus_master_real_ratios_identity := by
  intro C _ _ S D T E ρ L p P hT hρ rd hBP n w hw hn
  exact VardimReal.cdc_bplike_plus_master_real_ratios E ρ P hT hρ rd hBP n w hw hn

open Filter Topology MeasureTheory ProbabilityTheory VardimReal VardimReal.VarDimWitness in
theorem cdc_bplike_plus_witness_identity_holds : cdc_bplike_plus_witness_identity := by
  obtain ⟨⟨L, p, P⟩, hT⟩ := regular
  have hBP : seeds.BPLike rd := by
    refine seeds.bplike_of_signed rd (fun _ => false) ?_ ?_ ?_ signed
    · intro c i
      -- The slot is the class index, so only class 1 carries a readout.
      change rd (spec.mat c.val) = true → (if c = 0 then (1 : ℝ) else 0) = 0
      fin_cases c
      · intro h
        change false = true at h
        cases h
      · exact fun _ => rfl
    · intro c i j h
      -- Both coordinates in a class have the same readout label.
      change rd (spec.mat c.val) ≠ rd (spec.mat c.val) at h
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
      CLT.gaussian_coord_second_moment (WithLp.toLp 2 (seeds.rowMean c)) (hc.psd c) i
    have hrowSq (c : Fin 2) (i : Fin 4) :
        (∫ u, u i ^ 2 ∂(seeds.rowLaw ρ c)) = seeds.rowCov ρ c i i + seeds.rowMean c i ^ 2 :=
      (hread c (fun u => u i ^ 2) (by fun_prop)).trans (hsq c i)
    -- Each class has one seed, placed at its class index in the four-slot row.
    let s : Fin 1 := 0
    have hseedVar (c : Fin 2) :
        seeds.rowCov ρ c (Fin.castLE seeds.prefix_le c) (Fin.castLE seeds.prefix_le c) = 1 := calc
      _ = (1 : Matrix (Fin 1) (Fin 1) ℝ) s s := hc.inputs c s s
      _ = 1 := Matrix.one_apply_eq s
    have hxMean : seeds.rowMean 0 0 = 1 := hc.mean_inputs 0 0 s
    have hxVar : seeds.rowCov ρ 0 0 0 = 1 := hseedVar 0
    have hx : (∫ u, u 0 ^ 2 ∂(seeds.rowLaw ρ 0)) = 2 := by
      norm_num only [hrowSq 0 0, hxMean, hxVar]
    -- Both register 2 and the forward variance use the uncentered second moment of x.
    have hθ : seeds.encoded.alpha ρ 2 = 2 := (hm 2 (by decide)).trans hx
    -- On the output-class diagonal the covariance recursion integrates a squared input.
    have hdiag (i : Fin 4) (hi : 2 ≤ i.val) :
        seeds.rowCov ρ (spec.outputClass i) i i = spec.hatScale ρ i *
          ∫ u, (spec.σ i * spec.φ i (fun b => seeds.encoded.alpha ρ b)
            (fun t => u (Fin.castLE i.isLt.le t))) ^ 2 ∂(seeds.rowLaw ρ (spec.inputClass i)) := by
      have hclass : spec.outputClass i = spec.outputClass i ∧ spec.sameClass i i := ⟨rfl, rfl, rfl⟩
      simpa only [pow_two] using (hc.matmuls (spec.outputClass i) i i hi hi).trans (ite_eq_left hclass)
    have hfwd : seeds.rowCov ρ 1 2 2 = 2 := calc
      _ = (1 / 1 : ℝ) * (∫ u, (1 * u 0) ^ 2 ∂(seeds.rowLaw ρ 0)) := hdiag 2 (by decide)
      _ = 2 := by simpa only [div_one, one_mul] using hx
    have hvMean : seeds.rowMean 1 1 = 0 := hc.mean_inputs 1 1 s
    have hvVar : seeds.rowCov ρ 1 1 1 = 1 := hseedVar 1
    have hmixed : seeds.rowCov ρ 1 1 2 = 0 := hc.mixed 1 s 2 (by decide)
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
      have hfactor (x y : ℝ) :
          ((1 + seeds.encoded.alpha ρ 2) * x * y) ^ 2 = 9 * (x ^ 2 * y ^ 2) := by
        rw [hθ]
        ring
      calc
        _ = (r / 1) * (∫ u, (1 * ((1 + seeds.encoded.alpha ρ 2) * u 1 * u 2)) ^ 2
            ∂(seeds.rowLaw ρ 1)) := hdiag 3 (by decide)
        _ = r * (9 * 2) := by simp only [div_one, one_mul, hfactor, integral_const_mul, hprod]
        _ = 18 * r := by ring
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
