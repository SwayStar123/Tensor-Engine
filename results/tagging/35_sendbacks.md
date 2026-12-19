# Hypothesis send-backs: batches 35 and 36

Batch 35: 59 tagged, 276 referred. Batch 36: 132 tagged, 230 referred. No shipped reads in either batch per the brief.
These are untagged binders, not necessarily missing engine assumptions. Namespaces and long formulas are abbreviated; × counts repetitions within a theorem.
Some binders appear only when Lean unfolds a shared conclusion. They are listed here rather than changing the underlying definitions.

## Batch 35: NonSmooth

Theorem | Hypothesis | Why
---|---|---
`nonsmooth_no_atom_identity_holds` | `∀ (ξ : Fin k → ℝ), ∃ a b, a ≠ 0 ∧ ∀ (x : ℝ), Function.update ξ j x ∈ S → a * x + b = 0`; `∀ (ξ : Fin k → ℝ), ∃ a b, a ≠ 0 ∧ ∀ (x : ℝ), κ (Function.update ξ j x) = a * x + b` | No declared affine-section condition with nonzero slope for S or κ.
`nonsmooth_no_atom_identity_holds` | `pg θ 0 ↑j ↑j ≠ 0` | A nonzero limit pivot is not guaranteed.
`nonsmooth_no_atom_identity_holds` | `j : Fin k` ×2 | Index data, not a proof binder.
`netsor_piecewise_master_theorem_identity_holds` | `PWF eφ`; `PWF eψ`; `f.WF` | Expression nodes require pseudo-Lipschitz maps, not just valid syntax.
`netsor_piecewise_master_theorem_identity_holds` | `RankStableG mat tr σ (pwFun eφ) (pwFun eψ) K` | Empirical pivot or rank stability does not follow from the program shape.
`netsor_piecewise_master_theorem_identity_holds` | `KinksOK mat tr σ eφ eψ K` | No premise rules out limit mass on a kink.
`netsor_piecewise_master_theorem_identity_holds` | `NoKinkAtom f under the limit row law` | The test may have a limit atom at a kink.
`netsor_piecewise_master_theorem_identity_holds` | `PseudoLipschitz f L p` | Generic Lipschitz or growth control is not guaranteed by execution.
`netsor_piecewise_rank_stable_identity_holds` | `PWF eφ`; `PWF eψ` | Expression nodes require pseudo-Lipschitz maps, not just valid syntax.
`netsor_piecewise_rank_stable_identity_holds` | `KinksOK mat tr σ eφ eψ K` | No premise rules out limit mass on a kink.
`netsor_piecewise_rank_stable_identity_holds` | `DegMomentFree mat tr σ (pwFun eφ) (pwFun eψ) K` | Degenerate uses and earlier same-class uses need not ignore feedback.
`netsor_piecewise_rank_stable_identity_holds` | `u < j` ×2; `j < K`; `mat u = mat j`; `a < 4`; `b ≤ 4`; `u < 4`; `s < u`; `cls aeMat (fun x => false) s = cls aeMat (fun x => false) u`; `j < 4`; `aeMat u = aeMat j` | Only exposed by unfolding a conclusion; would require editing a shared definition.
`netsor_piecewise_rank_stable_identity_holds` | `cholRec … u u = 0`; `cholRec … u u = 0 (aeMat)` ×2 | Zero-pivot case exposed by unfolding a rank or moment-free conclusion.
`netsor_piecewise_master_frozen_identity_holds` | `PWF eφ`; `PWF eψ` | Expression nodes require pseudo-Lipschitz maps, not just valid syntax.
`netsor_piecewise_master_frozen_identity_holds` | `KinksOK mat tr σ eφ eψ K` | No premise rules out limit mass on a kink.
`netsor_piecewise_master_frozen_identity_holds` | `∀ k < K, StabAlong …`; `∀ b ≤ K, AvgStabAlong …` | Stability along frozen rows is an extra feedback hypothesis.
`netsor_piecewise_master_frozen_identity_holds` | `PseudoLipschitz f L 1` | Generic Lipschitz or growth control is not guaranteed by execution.
`netsor_gia_diagonal_limit_identity_holds` | `∀ (a b : ℕ), a < K → b < K → cls mat tr a = cls mat tr b → a = b` | A matrix and direction can be reused; no uniqueness check is declared.
`netsor_gia_diagonal_limit_identity_holds` | `∀ k < K, ∀ t in opposite class, E[ξₜ σₖ φₖ] = 0` | Opposite-use Gaussian cross moments need not vanish.
`netsor_relu_mlp_init_identity_holds` | `s0 ≠ 0`; `σw ≠ 0` | Nondegeneracy excludes zero input or weight scales.
`netsor_relu_mlp_init_identity_holds` | `u < j`; `j < mlpK D`; `mlpMat D u = mlpMat D j`; `a < mlpK D`; `b ≤ mlpK D` | Only exposed by unfolding a conclusion; would require editing a shared definition.
`netsor_relu_mlp_init_identity_holds` | `f.WF` | Expression nodes require pseudo-Lipschitz maps, not just valid syntax.
`netsor_relu_mlp_init_identity_holds` | `NoKinkAtom f under the limit row law` | The test may have a limit atom at a kink.
`netsor_relu_mlp_t_steps_identity_holds` | `Lip dl`; `PseudoLipschitz f L p` | Generic Lipschitz or growth control is not guaranteed by execution.
`netsor_relu_mlp_t_steps_identity_holds` | `∀ (f : ℝ), dl f ≠ 0` | The loss derivative may vanish.
`netsor_relu_mlp_t_steps_identity_holds` | `η ≠ 0` | A nonzero learning rate is not mandatory.
`netsor_relu_mlp_t_steps_identity_holds` | `u < j`; `j < tK T`; `tMat T u = tMat T j`; `a < tK T`; `b ≤ tK T` | Only exposed by unfolding a conclusion; would require editing a shared definition.
`netsor_param_controlled_master_identity_holds` | `ClassA mat tr σ φ ψ K` | Measurability alone does not give a.e. continuity and polynomial growth; see fields below.
`netsor_param_controlled_master_identity_holds` | `RankStableG mat tr σ φ ψ K` | Empirical pivot or rank stability does not follow from the program shape.
`netsor_param_controlled_master_identity_holds` | `RegAt f (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K))` | Generic test regularity and growth are not supplied by execution.
`netsor_param_controlled_master_identity_holds` | `f m₀ = 0`; `ContinuousAt f m₀`; `∀ (u : Fin a → ℝ), \|φbar u\| ≤ C * (1 + ‖u‖) ^ p`; `∀ᶠ (m : Fin a → ℝ) in nhds m₀, ∀ (u : Fin a → ℝ), \|φ m u - φ m₀ u\| ≤ f m * φbar u`; `ContinuousAt (φ m₀) u₀` | Vanishing modulus, continuity and local polynomial control are substantive analytic conditions.
`netsor_param_controlled_master_identity_holds` | `PWF eφ`; `PWF eψ` | Expression nodes require pseudo-Lipschitz maps, not just valid syntax.
`netsor_param_controlled_master_identity_holds` | `KinksOK mat tr σ eφ eψ K` | No premise rules out limit mass on a kink.
`netsor_param_controlled_master_identity_holds` | `a < K`; `b ≤ K` | Only exposed by unfolding a conclusion; would require editing a shared definition.
`netsor_param_controlled_master_identity_holds` | `mat : ℕ → Fin M` | Matrix-index data has a potentially empty codomain; cannot tag a bundle@- binder.
`netsor_pc_master_identity_holds` | `RateIdeal I s` | Closure, nullity and inverse-power coverage are extra hypotheses on an arbitrary rate predicate.
`netsor_pc_master_identity_holds` | `ClassALoc p` | Measurability alone does not give a.e. continuity and polynomial growth; see fields below.
`netsor_pc_master_identity_holds` | `p.pivots I k` | No declared pivot stability for the reused prefix.
`netsor_pc_master_identity_holds` | `ε > 0` ×2 | Tolerance exposed by unfolding a shared convergence or tightness predicate, not in the claim string.
`netsor_pc_master_identity_holds` | `LocalRegAt f (fun b => p.mstar ↑b) (p.row k)` | Generic test regularity and growth are not supplied by execution.
`netsor_pc_master_identity_holds` | `I : (ℕ → ENNReal) → Prop` | Rate predicate data used throughout, not a renamable proof.
`netsor_pc_uniform_stage_off_rank_identity_holds` | `ExtLocal e` | Measurability alone does not give a.e. continuity and polynomial growth; see fields below.
`netsor_pc_global_stage_prob_identity_holds` | `p.Global` ×2 | Measurability alone does not give a.e. continuity and polynomial growth; see fields below.
`netsor_pc_global_stage_prob_identity_holds` | `k ≤ p.K` | Stage bound exposed by unfolding GlobalStage, not the explicit prefix bound.
`netsor_pc_global_stage_prob_identity_holds` | `p.pivots ProbRate k` ×2 | No declared pivot stability for the reused prefix.
`netsor_pc_global_stage_prob_identity_holds` | `b ≤ k`; `k = p.K` | Only exposed by unfolding a conclusion; would require editing a shared definition.
`netsor_pc_global_stage_prob_identity_holds` | `ε > 0` ×4 | Tolerance exposed by unfolding a shared convergence or tightness predicate, not in the claim string.
`netsor_pc_global_stage_prob_identity_holds` | `Measurable f` | Binder exposed by a shared conclusion definition; not local to the claim string.
`netsor_pc_global_stage_prob_identity_holds` | `RegAt f (p.row k)` | Generic test regularity and growth are not supplied by execution.
`netsor_pc_global_stage_prob_identity_holds` | `p.GlobalTest f` | Global polynomial and continuity assumptions on the test, exposed by GlobalStage.
`netsor_pc_global_stage_rate_identity_holds` | `RateIdeal I s` | Closure, nullity and inverse-power coverage are extra hypotheses on an arbitrary rate predicate.
`netsor_pc_global_stage_rate_identity_holds` | `p.Global` ×2 | Measurability alone does not give a.e. continuity and polynomial growth; see fields below.
`netsor_pc_global_stage_rate_identity_holds` | `k ≤ p.K` | Stage bound exposed by unfolding GlobalStage, not the explicit prefix bound.
`netsor_pc_global_stage_rate_identity_holds` | `p.pivots I k` ×2 | No declared pivot stability for the reused prefix.
`netsor_pc_global_stage_rate_identity_holds` | `b ≤ k`; `k = p.K` | Only exposed by unfolding a conclusion; would require editing a shared definition.
`netsor_pc_global_stage_rate_identity_holds` | `ε > 0` ×4 | Tolerance exposed by unfolding a shared convergence or tightness predicate, not in the claim string.
`netsor_pc_global_stage_rate_identity_holds` | `Measurable f` | Binder exposed by a shared conclusion definition; not local to the claim string.
`netsor_pc_global_stage_rate_identity_holds` | `RegAt f (p.row k)` | Generic test regularity and growth are not supplied by execution.
`netsor_pc_global_stage_rate_identity_holds` | `p.GlobalTest f` | Global polynomial and continuity assumptions on the test, exposed by GlobalStage.
`netsor_pc_global_stage_rate_identity_holds` | `I : (ℕ → ENNReal) → Prop` | Rate predicate data used throughout, not a renamable proof.
`netsor_pc_local_master_prob_identity_holds` | `ClassALoc p` | Measurability alone does not give a.e. continuity and polynomial growth; see fields below.
`netsor_pc_local_master_prob_identity_holds` | `RankStableG p.mat p.tr p.σ p.φ p.ψ p.K` | Empirical pivot or rank stability does not follow from the program shape.
`netsor_pc_local_master_prob_identity_holds` | `b ≤ p.K` | Only exposed by unfolding a conclusion; would require editing a shared definition.
`netsor_pc_local_master_prob_identity_holds` | `ε > 0` ×2 | Tolerance exposed by unfolding a shared convergence or tightness predicate, not in the claim string.
`netsor_pc_local_master_prob_identity_holds` | `p.LocalTest f` | Generic test regularity and growth are not supplied by execution.
`netsor_pc_local_master_rate_identity_holds` | `RateIdeal I s` | Closure, nullity and inverse-power coverage are extra hypotheses on an arbitrary rate predicate.
`netsor_pc_local_master_rate_identity_holds` | `ClassALoc p` | Measurability alone does not give a.e. continuity and polynomial growth; see fields below.
`netsor_pc_local_master_rate_identity_holds` | `p.rank I` | Empirical pivot or rank stability does not follow from the program shape.
`netsor_pc_local_master_rate_identity_holds` | `b ≤ p.K` | Only exposed by unfolding a conclusion; would require editing a shared definition.
`netsor_pc_local_master_rate_identity_holds` | `ε > 0` ×2 | Tolerance exposed by unfolding a shared convergence or tightness predicate, not in the claim string.
`netsor_pc_local_master_rate_identity_holds` | `p.LocalTest f` | Generic test regularity and growth are not supplied by execution.
`netsor_pc_local_master_rate_identity_holds` | `I : (ℕ → ENNReal) → Prop` | Rate predicate data used throughout, not a renamable proof.
`netsor_pc_clamp_preservation_identity_holds` | `RateIdeal I s` | Closure, nullity and inverse-power coverage are extra hypotheses on an arbitrary rate predicate.
`netsor_pc_clamp_preservation_identity_holds` | `ClassALoc p` | Measurability alone does not give a.e. continuity and polynomial growth; see fields below.
`netsor_pc_clamp_preservation_identity_holds` | `p.rank I` | Empirical pivot or rank stability does not follow from the program shape.
`netsor_pc_clamp_preservation_identity_holds` | `I : (ℕ → ENNReal) → Prop` | Rate predicate data used throughout, not a renamable proof.
`netsor_pc_frozen_star_bridge_identity_holds` | `q ≠ 4` | Slot exclusion exposed by unfolding RelP, not local to the claim string.
`netsor_pc_zg_eq_zrow_ae_identity_holds` | `Measurable.TestClass p.mat p.tr p.σ p.frozen 1 T`; `∀ (a : ℕ), T a (p.frozen a)` | Closure of the test class and membership of the frozen functions are not automatic.
`netsor_pc_limlaw_frozen_eq_map_zg_identity_holds` | `Measurable.TestClass p.mat p.tr p.σ p.frozen 1 T`; `∀ (a : ℕ), T a (p.frozen a)` | Closure of the test class and membership of the frozen functions are not automatic.
`netsor_pc_uniform_off_rank_identity_holds` | `ExtLocal e` | Measurability alone does not give a.e. continuity and polynomial growth; see fields below.
`netsor_pc_uniform_off_rank_identity_holds` | `e.LocalTest f` | Generic test regularity and growth are not supplied by execution.
`netsor_pc_independent_off_rank_identity_holds` | `ExtLocal e` | Measurability alone does not give a.e. continuity and polynomial growth; see fields below.
`netsor_pc_independent_off_rank_identity_holds` | `∀ (n : ℕ), IndepFun (Θ n) (W.weights n) P` | The external parameter may depend on the weights.
`netsor_pc_independent_off_rank_identity_holds` | `e.LocalTest f` | Generic test regularity and growth are not supplied by execution.
`netsor_pc_independent_off_rank_identity_holds` | `W : Coupling M Ω P` | Used weight data: measurable is regularity; marginal requires the Gaussian matrix law at every width.
`netsor_pc_external_test_transfer_identity_holds` | `RateIdeal I s` | Closure, nullity and inverse-power coverage are extra hypotheses on an arbitrary rate predicate.
`netsor_pc_external_test_transfer_identity_holds` | `∀ (q : ℕ), Integrable (fun ξ => (1 + ‖d.limit ξ‖) ^ q) (stdPi k)` | All-order moments of the Gaussian-limit function are not guaranteed by finite execution.
`netsor_pc_external_test_transfer_identity_holds` | `(ParamControl ∧ Measurable ∧ RegAt) ∨ LocalRegAt` | Requires parameter control and test regularity, or local regularity.
`netsor_pc_external_test_transfer_identity_holds` | `∀ h measurable and regular, CvI of d.read h`; `∀ h measurable and regular, ConvergesAS of d.read h` | Needs convergence for all regular row tests, not just measurability.
`netsor_pc_external_test_transfer_identity_holds` | `ParamCvI I P d.Θ d.center`; `ConvergesAS P d.Θ d.center` | Convergence of the parameter is not automatic.
`netsor_pc_external_test_transfer_identity_holds` | `ε > 0` | Tolerance exposed by unfolding a shared convergence or tightness predicate, not in the claim string.
`netsor_pc_external_test_transfer_identity_holds` | `I : (ℕ → ENNReal) → Prop` | Rate predicate data used throughout, not a renamable proof.
`netsor_pc_external_test_transfer_identity_holds` | `d : TestData Ω k l` | TestData.measurableLimit is regularity bundled with data used by the readout.
`netsor_pc_internal_independent_rate_identity_holds` | `ExtLocal e` | Measurability alone does not give a.e. continuity and polynomial growth; see fields below.
`netsor_pc_internal_independent_rate_identity_holds` | `RateIdeal I s` | Closure, nullity and inverse-power coverage are extra hypotheses on an arbitrary rate predicate.
`netsor_pc_internal_independent_rate_identity_holds` | `∀ (n : ℕ), IndepFun (Θ n) (W.weights n) P` | The external parameter may depend on the weights.
`netsor_pc_internal_independent_rate_identity_holds` | `ParamCvI I P Θ e.center` | Convergence of the parameter is not automatic.
`netsor_pc_internal_independent_rate_identity_holds` | `I fun n => P {ω \| W.weights n ω ∈ e.badRank (Θ n ω) e.K n}` | No rate bound on the rank-failure events is declared.
`netsor_pc_internal_independent_rate_identity_holds` | `b ≤ e.K` | Only exposed by unfolding a conclusion; would require editing a shared definition.
`netsor_pc_internal_independent_rate_identity_holds` | `ε > 0` ×2 | Tolerance exposed by unfolding a shared convergence or tightness predicate, not in the claim string.
`netsor_pc_internal_independent_rate_identity_holds` | `e.LocalTest f` | Generic test regularity and growth are not supplied by execution.
`netsor_pc_internal_independent_rate_identity_holds` | `W : Coupling M Ω P` | Used weight data: measurable is regularity; marginal requires the Gaussian matrix law at every width.
`netsor_pc_internal_independent_rate_identity_holds` | `I : (ℕ → ENNReal) → Prop` | Rate predicate data used throughout, not a renamable proof.
`netsor_pc_internal_moments_rate_identity_holds` | `ExtLocal e` | Measurability alone does not give a.e. continuity and polynomial growth; see fields below.
`netsor_pc_internal_moments_rate_identity_holds` | `RateIdeal I s` | Closure, nullity and inverse-power coverage are extra hypotheses on an arbitrary rate predicate.
`netsor_pc_internal_moments_rate_identity_holds` | `∀ a ≤ e.K, ContinuousAt (H a) m* ∧ H a m* = e.center` | Moment feedback must be continuous and map each limiting moment vector to the given center.
`netsor_pc_internal_moments_rate_identity_holds` | `(e.internalize H).rank I` | Rank stability after internalization is not automatic.
`netsor_pc_internal_moments_rate_identity_holds` | `b ≤ (e.internalize H).K` | Only exposed by unfolding a conclusion; would require editing a shared definition.
`netsor_pc_internal_moments_rate_identity_holds` | `ε > 0` ×2 | Tolerance exposed by unfolding a shared convergence or tightness predicate, not in the claim string.
`netsor_pc_internal_moments_rate_identity_holds` | `(e.internalize H).LocalTest f` | Generic test regularity and growth are not supplied by execution.
`netsor_pc_internal_moments_rate_identity_holds` | `I : (ℕ → ENNReal) → Prop` | Rate predicate data used throughout, not a renamable proof.
`netsor_pc_rankstablei_of_degmomentfree_a_identity_holds` | `RateIdeal I s` | Closure, nullity and inverse-power coverage are extra hypotheses on an arbitrary rate predicate.
`netsor_pc_rankstablei_of_degmomentfree_a_identity_holds` | `ClassALoc p` | Measurability alone does not give a.e. continuity and polynomial growth; see fields below.
`netsor_pc_rankstablei_of_degmomentfree_a_identity_holds` | `DegMomentFree p.mat p.tr p.σ p.φ p.ψ p.K` | Degenerate uses and earlier same-class uses need not ignore feedback.
`netsor_pc_rankstablei_of_degmomentfree_a_identity_holds` | `u < j`; `j < p.K`; `p.mat u = p.mat j` | Only exposed by unfolding a conclusion; would require editing a shared definition.
`netsor_pc_rankstablei_of_degmomentfree_a_identity_holds` | `cholRec … u u = 0` | Zero-pivot case exposed by unfolding a rank or moment-free conclusion.
`netsor_pc_rankstablei_of_degmomentfree_a_identity_holds` | `I : (ℕ → ENNReal) → Prop` | Rate predicate data used throughout, not a renamable proof.
`netsor_pc_internal_independent_as_identity_holds` | `ExtLocal e` | Measurability alone does not give a.e. continuity and polynomial growth; see fields below.
`netsor_pc_internal_independent_as_identity_holds` | `∀ (n : ℕ), IndepFun (Θ n) (W.weights n) P` | The external parameter may depend on the weights.
`netsor_pc_internal_independent_as_identity_holds` | `ConvergesAS P Θ e.center` | Convergence of the parameter is not automatic.
`netsor_pc_internal_independent_as_identity_holds` | `EventualRank e W Θ` | Empirical pivot or rank stability does not follow from the program shape.
`netsor_pc_internal_independent_as_identity_holds` | `b ≤ e.K` | Only exposed by unfolding a conclusion; would require editing a shared definition.
`netsor_pc_internal_independent_as_identity_holds` | `e.LocalTest f` | Generic test regularity and growth are not supplied by execution.
`netsor_pc_internal_independent_as_identity_holds` | `W : Coupling M Ω P` | Used weight data: measurable is regularity; marginal requires the Gaussian matrix law at every width.
`netsor_pc_external_readout_as_identity_holds` | `ClassALoc p` | Measurability alone does not give a.e. continuity and polynomial growth; see fields below.
`netsor_pc_external_readout_as_identity_holds` | `ConvergesAS P Θ θ₀` | Convergence of the parameter is not automatic.
`netsor_pc_external_readout_as_identity_holds` | `EventualRank (p.withReadoutParam 0) W fun x x_1 => 0` | Empirical pivot or rank stability does not follow from the program shape.
`netsor_pc_external_readout_as_identity_holds` | `b ≤ (p.withReadoutParam θ₀).K` | Only exposed by unfolding a conclusion; would require editing a shared definition.
`netsor_pc_external_readout_as_identity_holds` | `(p.withReadoutParam θ₀).LocalTest f` | Generic test regularity and growth are not supplied by execution.
`netsor_pc_external_readout_as_identity_holds` | `W : Coupling M Ω P` | Used weight data: measurable is regularity; marginal requires the Gaussian matrix law at every width.
`netsor_pc_pivot_zero_of_ranks_a_identity_holds` | `ClassALoc p` | Measurability alone does not give a.e. continuity and polynomial growth; see fields below.
`netsor_pc_pivot_zero_of_ranks_a_identity_holds` | `p.pivotStar u = 0` | Requires zero limit pivot, not just a choice of instruction.
`netsor_pc_pivot_zero_of_ranks_a_identity_holds` | `rank equality including u`; `rank equality on earlier uses` | Empirical input rank need not match limit Gram rank.
`netsor_pc_yang_probability_identity_holds` | `ClassALoc p` | Measurability alone does not give a.e. continuity and polynomial growth; see fields below.
`netsor_pc_yang_probability_identity_holds` | `ProgramsAS.YangRankStable p.mat p.tr p.σ p.φ p.ψ P W.weights p.K` | Almost-sure rank agreement (or the conditional alternative) requires its own hypothesis.
`netsor_pc_yang_probability_identity_holds` | `u < j`; `j < p.K`; `p.mat u = p.mat j`; `b ≤ p.K` | Only exposed by unfolding a conclusion; would require editing a shared definition.
`netsor_pc_yang_probability_identity_holds` | `cholRec … u u = 0` | Zero-pivot case exposed by unfolding a rank or moment-free conclusion.
`netsor_pc_yang_probability_identity_holds` | `ε > 0` ×2 | Tolerance exposed by unfolding a shared convergence or tightness predicate, not in the claim string.
`netsor_pc_yang_probability_identity_holds` | `p.LocalTest f` | Generic test regularity and growth are not supplied by execution.
`netsor_pc_yang_probability_identity_holds` | `W : Coupling M Ω P` | Used weight data: measurable is regularity; marginal requires the Gaussian matrix law at every width.
`netsor_pc_yang_product_modes_identity_holds` | `ClassALoc p` | Measurability alone does not give a.e. continuity and polynomial growth; see fields below.
`netsor_pc_yang_product_modes_identity_holds` | `YangRankStable … ∨ YangRankStableCond …` | Requires a.s. or conditional rank stability on the product law.
`netsor_pc_yang_product_modes_identity_holds` | `u < j`; `j < p.K`; `p.mat u = p.mat j`; `b ≤ p.K` ×2 | Only exposed by unfolding a conclusion; would require editing a shared definition.
`netsor_pc_yang_product_modes_identity_holds` | `cholRec … u u = 0` | Zero-pivot case exposed by unfolding a rank or moment-free conclusion.
`netsor_pc_yang_product_modes_identity_holds` | `ε > 0` ×2 | Tolerance exposed by unfolding a shared convergence or tightness predicate, not in the claim string.
`netsor_pc_yang_product_modes_identity_holds` | `p.LocalTest f` ×2 | Generic test regularity and growth are not supplied by execution.
`netsor_pc_goodbad_split_mixed_identity_holds` | `q = 1 ∨ q = 2` | Restriction to first or second powers, not an unrestricted growth theorem.
`netsor_pc_goodbad_split_mixed_identity_holds` | `Admissible S q f m₀ z` | Local regularity and the specified growth restrictions are not automatic.
`netsor_pc_goodbad_split_mixed_identity_holds` | `FrozenReadout μ F z` | Convergence of frozen row averages is an extra hypothesis.
`netsor_pc_goodbad_split_mixed_identity_holds` | `∀ (s : ℕ), Integrable (fun ξ => (1 + ‖z ξ‖) ^ s) (stdPi k)` | All-order moments of the Gaussian-limit function are not guaranteed by finite execution.
`netsor_pc_goodbad_split_mixed_identity_holds` | `ParamClose μ m m₀`; `RowsClose μ G F` | Convergence of parameters or closeness of executed and frozen rows is not automatic.
`netsor_pc_goodbad_split_mixed_identity_holds` | `MaskedMomBdd μ S G` | Tightness of the specified moments does not follow from finite-width integrability.
`netsor_pc_goodbad_split_mixed_identity_holds` | `ε > 0` | Tolerance exposed by unfolding a shared convergence or tightness predicate, not in the claim string.
`netsor_pc_mombdd_characterization_identity_holds` | `ClassALoc p` | Measurability alone does not give a.e. continuity and polynomial growth; see fields below.
`netsor_pc_mombdd_characterization_identity_holds` | `NoRank.ZdotMom p.mat p.tr (fun {n} => xM p.σ p.φ p.ψ) p.K` | Tightness of the specified moments does not follow from finite-width integrability.
`netsor_pc_mombdd_characterization_identity_holds` | `0 < δ` | Tolerance exposed by unfolding a shared convergence or tightness predicate, not in the claim string.
`netsor_pc_mombdd_characterization_identity_holds` | `δ : ENNReal` | Extended-real data from an unfolded tightness definition, not a local proof binder.
`netsor_pc_opposite_master_identity_holds` | `ClassALoc p` | Measurability alone does not give a.e. continuity and polynomial growth; see fields below.
`netsor_pc_opposite_master_identity_holds` | `NoRank.RankStableOpp p.mat p.tr p.σ p.φ p.ψ p.K` | Empirical pivot stability on opposite uses is a substantive condition.
`netsor_pc_opposite_master_identity_holds` | `0 < δ`; `ε > 0` ×2 | Tolerance exposed by unfolding a shared convergence or tightness predicate, not in the claim string.
`netsor_pc_opposite_master_identity_holds` | `b ≤ p.K` | Only exposed by unfolding a conclusion; would require editing a shared definition.
`netsor_pc_opposite_master_identity_holds` | `p.LocalTest f` | Generic test regularity and growth are not supplied by execution.
`netsor_pc_opposite_master_identity_holds` | `δ : ENNReal` | Extended-real data from an unfolded tightness definition, not a local proof binder.
`netsor_pc_mixed_master_identity_holds` | `ClassALoc p` | Measurability alone does not give a.e. continuity and polynomial growth; see fields below.
`netsor_pc_mixed_master_identity_holds` | `OppCondition p S` | Opposite uses require both pivot stability and pure growth on the selected coordinates.
`netsor_pc_mixed_master_identity_holds` | `∀ a < p.K, Admissible S 2 (p.φ a) (fun b => p.mstar ↑b) (p.row a)`; `∀ b ≤ p.K, Admissible S 1 (p.ψ b) (fun c => p.mstar ↑c) (p.row b)`; `Admissible S 1 f (fun b => p.mstar ↑b) (p.row p.K)` | Local regularity and the specified growth restrictions are not automatic.
`netsor_pc_mixed_master_identity_holds` | `b ≤ p.K`; `↑j ∈ S` | Only exposed by unfolding a conclusion; would require editing a shared definition.
`netsor_pc_mixed_master_identity_holds` | `ε > 0` ×3; `0 < δ` | Tolerance exposed by unfolding a shared convergence or tightness predicate, not in the claim string.
`netsor_pc_mixed_master_identity_holds` | `δ : ENNReal` | Extended-real data from an unfolded tightness definition, not a local proof binder.
`netsor_pc_linquad_master_identity_holds` | `ExtLocal e` | Measurability alone does not give a.e. continuity and polynomial growth; see fields below.
`netsor_pc_linquad_master_identity_holds` | `ParamCvI ProbRate P Θ e.center` | Convergence of the parameter is not automatic.
`netsor_pc_linquad_master_identity_holds` | `∀ a < e.K, DegreeAtMost 1 (e.φ a) (fun b => e.limit.mstar ↑b, e.center)`; `∀ b ≤ e.K, DegreeAtMost 2 (e.ψ b) (fun c => e.limit.mstar ↑c, e.center)`; `DegreeAtMost 2 f (fun b => e.limit.mstar ↑b, e.center)` | Local regularity and the specified growth restrictions are not automatic.
`netsor_pc_linquad_master_identity_holds` | `b ≤ e.K`; `↑j ∈ ∅` | Only exposed by unfolding a conclusion; would require editing a shared definition.
`netsor_pc_linquad_master_identity_holds` | `ε > 0` ×3; `0 < δ` | Tolerance exposed by unfolding a shared convergence or tightness predicate, not in the claim string.
`netsor_pc_linquad_master_identity_holds` | `e.LocalTest f` | Generic test regularity and growth are not supplied by execution.
`netsor_pc_linquad_master_identity_holds` | `W : Coupling M Ω P` | Used weight data: measurable is regularity; marginal requires the Gaussian matrix law at every width.
`netsor_pc_linquad_master_identity_holds` | `δ : ENNReal` | Extended-real data from an unfolded tightness definition, not a local proof binder.
`netsor_pc_driven_mixed_master_identity_holds` | `ExtLocal e` | Measurability alone does not give a.e. continuity and polynomial growth; see fields below.
`netsor_pc_driven_mixed_master_identity_holds` | `ParamCvI ProbRate P Θ e.center` | Convergence of the parameter is not automatic.
`netsor_pc_driven_mixed_master_identity_holds` | `DrivenOpp e W Θ S` | Opposite uses require both pivot stability and pure growth on the selected coordinates.
`netsor_pc_driven_mixed_master_identity_holds` | `PrefixFree e S` | Selected prefixes need not be independent of the external parameter.
`netsor_pc_driven_mixed_master_identity_holds` | `∀ a < e.K, Admissible S 2 (e.φ a) (fun b => e.limit.mstar ↑b, e.center) (e.limit.row a)`; `∀ b ≤ e.K, Admissible S 1 (e.ψ b) (fun c => e.limit.mstar ↑c, e.center) (e.limit.row b)`; `Admissible S 1 f (fun b => e.limit.mstar ↑b, e.center) (e.limit.row e.K)` | Local regularity and the specified growth restrictions are not automatic.
`netsor_pc_driven_mixed_master_identity_holds` | `b ≤ e.K`; `↑j ∈ S` | Only exposed by unfolding a conclusion; would require editing a shared definition.
`netsor_pc_driven_mixed_master_identity_holds` | `ε > 0` ×3; `0 < δ` | Tolerance exposed by unfolding a shared convergence or tightness predicate, not in the claim string.
`netsor_pc_driven_mixed_master_identity_holds` | `W : Coupling M Ω P` | Used weight data: measurable is regularity; marginal requires the Gaussian matrix law at every width.
`netsor_pc_driven_mixed_master_identity_holds` | `δ : ENNReal` | Extended-real data from an unfolded tightness definition, not a local proof binder.

## Batch 36: NormLimit

Theorem | Hypothesis | Why
---|---|---
`norm_mlp_t_steps_limit_identity_holds` | `Lip act`; `Lip dact`; `Lip dl`; `Lip s`; `PseudoLipschitz f L 1` | Generic Lipschitz or growth control is not guaranteed by execution.
`norm_mlp_t_steps_limit_identity_holds` | `∃ B, ∀ x, \|dact x\| ≤ B` | No global bound on an arbitrary activation derivative.
`norm_mlp_gradient_is_derivative_identity_holds` | `∀ (x : ℝ), HasDerivAt act (dact x) x`; `∀ (f : ℝ), HasDerivAt ℓ (dl f) f` | Global differentiability with these derivatives is not automatic at kinks.
`norm_mlp_gradient_is_derivative_identity_holds` | `0 < Ops.meanSquare n (netAN act U x) + ε` | The norm denominator can vanish for zero input with zero epsilon.
`norm_mlp_init_scale_identity_holds` | `Lip act` | Generic Lipschitz or growth control is not guaranteed by execution.
`norm_mlp_executed_limits_identity_holds` | `Lip act`; `Lip dact`; `Lip dl` | Generic Lipschitz or growth control is not guaranteed by execution.
`norm_mlp_executed_limits_identity_holds` | `∃ B, ∀ x, \|dact x\| ≤ B` | No global bound on an arbitrary activation derivative.
`norm_mlp_executed_limits_identity_holds` | `0 < ε` | Norm epsilon may be zero.
`norm_mlp_init_eps0_identity_holds` | `Lip act`; `Lip dact`; `Lip dl` | Generic Lipschitz or growth control is not guaranteed by execution.
`norm_mlp_init_eps0_identity_holds` | `∃ B, ∀ x, \|dact x\| ≤ B` | No global bound on an arbitrary activation derivative.
`norm_mlp_init_eps0_identity_holds` | `∃ x, act x ≠ 0` | The activation must not vanish identically.
`norm_mlp_init_backward_attained_identity_holds` | `Lip act` ×2; `Lip dact` ×2; `Lip dl` ×2 | Generic Lipschitz or growth control is not guaranteed by execution.
`norm_mlp_init_backward_attained_identity_holds` | `∃ B, ∀ x, \|dact x\| ≤ B` ×2 | No global bound on an arbitrary activation derivative.
`norm_mlp_init_backward_attained_identity_holds` | `0 < ε` | Norm epsilon may be zero.
`norm_mlp_init_backward_attained_identity_holds` | `ε > 0` | Tolerance exposed by unfolding a shared convergence or tightness predicate, not in the claim string.
`norm_mlp_init_backward_attained_identity_holds` | `∃ x, act x ≠ 0` | The activation must not vanish identically.
`norm_mlp_tanh_logistic_identity_holds` | `0 < ε` ×3 | Norm epsilon may be zero.
`norm_mlp_tanh_logistic_identity_holds` | `ε > 0` | Tolerance exposed by unfolding a shared convergence or tightness predicate, not in the claim string.

## Batch 36: NormAdam

Theorem | Hypothesis | Why
---|---|---
`norm_mlp_adam_outer_consistent_identity_holds` | `RegA c.adam` | Mixed analytic and optimizer hypotheses; see fields below.
`norm_mlp_adam_outer_consistent_identity_holds` | `∃ B, ∀ x, \|dact x\| ≤ B` | No global bound on an arbitrary activation derivative.
`norm_mlp_adam_outer_consistent_identity_holds` | `0 < c.εNorm` | Norm epsilon may be zero.
`norm_mlp_adam_outer_consistent_identity_holds` | `e.LipWF` | Lipschitz control at every expression node is not automatic.
`norm_mlp_adam_pw_limit_identity_holds` | `RegA c.adam` | Mixed analytic and optimizer hypotheses; see fields below.
`norm_mlp_adam_pw_limit_identity_holds` | `∃ B, ∀ x, \|dact x\| ≤ B` | No global bound on an arbitrary activation derivative.
`norm_mlp_adam_pw_limit_identity_holds` | `e.LipWF` | Lipschitz control at every expression node is not automatic.
`norm_mlp_adam_pw_limit_identity_holds` | `0 < c.εNorm` | Norm epsilon may be zero.
`norm_mlp_adam_pw_limit_identity_holds` | `KinkFree c T e …` | Null mass at kinks is not automatic, including for clipped limits.
`norm_mlp_adam_pw_limit_identity_holds` | `PseudoLipschitz f L 1` | Generic Lipschitz or growth control is not guaranteed by execution.
`norm_mlp_adam_t_steps_limit_identity_holds` | `RegA c.adam` | Mixed analytic and optimizer hypotheses; see fields below.
`norm_mlp_adam_t_steps_limit_identity_holds` | `∃ B, ∀ x, \|dact x\| ≤ B` | No global bound on an arbitrary activation derivative.
`norm_mlp_adam_t_steps_limit_identity_holds` | `Lip c.dact`; `PseudoLipschitz f L 1` | Generic Lipschitz or growth control is not guaranteed by execution.
`norm_mlp_adam_t_steps_limit_identity_holds` | `0 < c.εNorm` | Norm epsilon may be zero.
`norm_mlp_adam_pivots_identity_holds` | `Reg c.adam` | Mixed analytic and optimizer hypotheses; see fields below.
`norm_mlp_adam_pivots_identity_holds` | `0 < c.εNorm` | Norm epsilon may be zero.
`norm_mlp_adam_pivots_identity_holds` | `c.η ≠ 0` | A nonzero learning rate is not mandatory.
`norm_mlp_adam_pivots_identity_holds` | `c.γ ≠ 0` | The initial gain may be zero.
`norm_mlp_adam_pivots_identity_holds` | `Function.Injective c.act` | Not every activation is one-to-one.
`norm_mlp_adam_pivots_identity_holds` | `∀ (x : ℝ), c.dact x ≠ 0` | The derivative need not be everywhere nonzero.
`norm_mlp_adam_pivots_identity_holds` | `∃ y1 y2, c.dact y1 ≠ c.dact y2` | The derivative need not be nonconstant.
`norm_mlp_adam_pivots_identity_holds` | `dl nonzero for t < T` | Loss gradients may vanish at limit outputs.
`norm_mlp_adam_pivots_identity_holds` | `t ≤ T`; `t < T` | Only exposed by unfolding a conclusion; would require editing a shared definition.
`norm_mlp_adam_tanh_logistic_identity_holds` | `0 < β₂` | Strict β₂ positivity excludes the allowed zero-beta pair.
`norm_mlp_adam_tanh_logistic_identity_holds` | `0 < εA` | Optimizer validation permits zero epsilon.
`norm_mlp_adam_sigmoid_logistic_identity_holds` | `0 < β₂` | Strict β₂ positivity excludes the allowed zero-beta pair.
`norm_mlp_adam_sigmoid_logistic_identity_holds` | `0 < εA` | Optimizer validation permits zero epsilon.
`norm_mlp_adam_pw_eps0_limit_identity_holds` | `RegA c.adam` | Mixed analytic and optimizer hypotheses; see fields below.
`norm_mlp_adam_pw_eps0_limit_identity_holds` | `∃ B, ∀ x, \|dact x\| ≤ B` | No global bound on an arbitrary activation derivative.
`norm_mlp_adam_pw_eps0_limit_identity_holds` | `e.LipWF` | Lipschitz control at every expression node is not automatic.
`norm_mlp_adam_pw_eps0_limit_identity_holds` | `∃ y₀ m, 0 < m ∧ \|act\| ≥ m on one half-line` | No activation floor on a half-line is declared.
`norm_mlp_adam_pw_eps0_limit_identity_holds` | `∃ δ₁ > 0, ∀ 0 < δ ≤ δ₁, KinkFree (clip c δ) T e …` | Null mass at kinks is not automatic, including for clipped limits.
`norm_mlp_adam_eps0_limit_identity_holds` | `RegA c.adam` | Mixed analytic and optimizer hypotheses; see fields below.
`norm_mlp_adam_eps0_limit_identity_holds` | `∃ B, ∀ x, \|dact x\| ≤ B` | No global bound on an arbitrary activation derivative.
`norm_mlp_adam_eps0_limit_identity_holds` | `Lip c.dact` | Generic Lipschitz or growth control is not guaranteed by execution.
`norm_mlp_adam_eps0_limit_identity_holds` | `∃ y₀ m, 0 < m ∧ \|act\| ≥ m on one half-line` | No activation floor on a half-line is declared.
`norm_mlp_adam_tanh_eps0_identity_holds` | `0 < β₂` | Strict β₂ positivity excludes the allowed zero-beta pair.
`norm_mlp_adam_tanh_eps0_identity_holds` | `0 < εA` | Optimizer validation permits zero epsilon.
`norm_mlp_adam_relu_null_top_identity_holds` | `RegA p` | Mixed analytic and optimizer hypotheses; see fields below.
`norm_mlp_adam_relu_null_top_identity_holds` | `dl nonzero for t < T` | Loss gradients may vanish at limit outputs.
`norm_mlp_adam_relu_null_top_identity_holds` | `p.η ≠ 0 ∨ p.ηG ≠ 0` | A nonzero learning rate is not mandatory.
`norm_mlp_adam_relu_null_top_identity_holds` | `p.γ ≠ 0` | The initial gain may be zero.
`norm_mlp_adam_relu_null_top_identity_holds` | `r < T`; `t ≤ T` | Only exposed by unfolding a conclusion; would require editing a shared definition.
`norm_mlp_adam_relu_limit_identity_holds` | `Lip c.dl`; `PseudoLipschitz f L 1` | Generic Lipschitz or growth control is not guaranteed by execution.
`norm_mlp_adam_relu_limit_identity_holds` | `dl nonzero for t < T` | Loss gradients may vanish at limit outputs.
`norm_mlp_adam_relu_limit_identity_holds` | `c.η ≠ 0 ∨ c.ηG ≠ 0` | A nonzero learning rate is not mandatory.
`norm_mlp_adam_relu_limit_identity_holds` | `c.γ ≠ 0` | The initial gain may be zero.
`norm_mlp_adam_relu_limit_identity_holds` | `0 < c.β₂` | Strict β₂ positivity excludes the allowed zero-beta pair.
`norm_mlp_adam_relu_limit_identity_holds` | `0 < c.εAdam` | Optimizer validation permits zero epsilon.
`norm_mlp_adam_relu_limit_identity_holds` | `0 < c.εNorm` | Norm epsilon may be zero.
`norm_mlp_adam_relu_eps0_limit_identity_holds` | `Lip c.dl` | Generic Lipschitz or growth control is not guaranteed by execution.
`norm_mlp_adam_relu_eps0_limit_identity_holds` | `∀ sufficiently small positive δ, ∀ t < T, dl (clipped limit output) ≠ 0` | Loss gradients may vanish at the clipped limit outputs.
`norm_mlp_adam_relu_eps0_limit_identity_holds` | `c.η ≠ 0 ∨ c.ηG ≠ 0` | A nonzero learning rate is not mandatory.
`norm_mlp_adam_relu_eps0_limit_identity_holds` | `c.γ ≠ 0` | The initial gain may be zero.
`norm_mlp_adam_relu_eps0_limit_identity_holds` | `0 < c.β₂` | Strict β₂ positivity excludes the allowed zero-beta pair.
`norm_mlp_adam_relu_eps0_limit_identity_holds` | `0 < c.εAdam` | Optimizer validation permits zero epsilon.

## Batch 36: AdamPositions

Theorem | Hypothesis | Why
---|---|---
`positions_stein_identity_holds` | `StdNoise Z` | StdNoise.indep and .law require independent N(0,1) coordinates, stronger than joint Gaussianity alone.
`positions_stein_identity_holds` | `∑ l, a l * a l ≠ 0` | Nonzero gradient variance is not guaranteed in the presence of cancellation.
`positions_stein_identity_holds` | `∀ (x : ℝ), \|s x\| ≤ 1` | No bound by one for the generic response function is declared.
`positions_sign_action_identity_holds` | `∀ (j : Fin n), StdNoise (Z j)` | StdNoise.indep and .law: no declared premise for independent N(0,1) coordinates.
`positions_sign_action_identity_holds` | `iIndepFun (fun j ω l => Z j l ω) volume` | Independence across coordinate vectors is an additional law.
`positions_sign_action_identity_holds` | `posVar A g ≠ 0` | Nonzero gradient variance is not guaranteed in the presence of cancellation.
`positions_step_bound_identity_holds` | `∀ (j : Fin n), StdNoise (Z j)` | StdNoise.indep and .law: no declared premise for independent N(0,1) coordinates.
`positions_step_bound_identity_holds` | `iIndepFun (fun j ω l => Z j l ω) volume` | Independence across coordinate vectors is an additional law.
`positions_step_bound_identity_holds` | `posVar A g ≠ 0` | Nonzero gradient variance is not guaranteed in the presence of cancellation.
`positions_step_bound_identity_holds` | `∀ (x : ℝ), \|s x\| ≤ 1` | No bound by one for the generic response function is declared.
`positions_step_bound_identity_holds` | `0 < ε` | Adam also accepts zero epsilon.
`positions_step_bound_identity_holds` | `ε < √(2 / Real.pi) * √(posVar A g)` | Sign of the coherent response needs an epsilon-to-noise comparison.
`positions_step_bound_identity_holds` | `q : Fin K` | Index data, not a proof binder.
`positions_linear_step_identity_holds` | `∀ (j : Fin n), StdNoise (Z j)` | StdNoise.indep and .law: no declared premise for independent N(0,1) coordinates.
`positions_linear_step_identity_holds` | `iIndepFun (fun j ω l => Z j l ω) volume` | Independence across coordinate vectors is an additional law.
`positions_linear_step_identity_holds` | `ε ≠ 0` | Epsilon may be zero.
`positions_effective_identity_holds` | `c ≠ 0` | A nonzero common signal is needed to form the ratio.
`positions_effective_identity_holds` | `0 ≤ ρ`; `ρ ≤ 1` ×2; `0 < ρ` | No declared correlation range or check for this scalar parameter.
`positions_effective_identity_holds` | `2 ≤ n` | A traced dimension can be one.
`positions_effective_identity_holds` | `0 ≤ S`; `0 ≤ c` | No sign check on this free coefficient in the two-sided comparison.
`positions_effective_identity_holds` | `q : Fin K` ×2 | Index data, not a proof binder.

## Batch 36: PostFilter

Theorem | Hypothesis | Why
---|---|---
`post_filter_moments_identity_holds` | `0 ≤ μ`; `μ < 1` | Geometric-tail summability does not force nonnegative momentum, and at μ = 1 the tail vanishes.
`post_filter_joint_clock_algebra_identity_holds` | `0 ≤ κ`; `κ ≤ 1` | No declared interval for the clock exponent.
`post_filter_response_exponent_algebra_identity_holds` | `2 * m - g = 1` | An assumed relation between two response exponents, not a definition of either.
`post_filter_sign_response_identity_holds` | `0 < s` | Positive noise scale excludes a degenerate law.
`post_filter_muon_zero_mean_identity_holds` | `0 < eps` | Optimizer validation permits zero epsilon.
`post_filter_muon_zero_mean_identity_holds` | `Measure.map (fun g => -g) μ = μ` | Symmetry in law is not implied by normalization of the measure.
`post_filter_muon_descent_mean_identity_holds` | `0 < eps` | Optimizer validation permits zero epsilon.
`post_filter_muon_descent_mean_identity_holds` | `v ≠ 0` | Requires a nondegenerate Gaussian; no variance floor is stated.
`post_filter_muon_descent_mean_identity_holds` | `v : NNReal` | Nonnegative variance bundled in data used by the law.
`post_filter_muon_susceptibility_trace_identity_holds` | `0 < eps` | Optimizer validation permits zero epsilon.
`post_filter_muon_susceptibility_trace_identity_holds` | `v ≠ 0` | Requires a nondegenerate Gaussian; no variance floor is stated.
`post_filter_muon_susceptibility_trace_identity_holds` | `v : NNReal` | Nonnegative variance bundled in data used by the law.

## Batch 36: TrainedDeep

Theorem | Hypothesis | Why
---|---|---
`prenorm_adam_trained_alpha_one_identity_holds` | `∀ (a : String), 0 ≤ r a` | No bound on all coordinates of an arbitrary ray is declared.
`prenorm_adam_trained_alpha_one_identity_holds` | `PNBase0 M Lb A r …` | Combines size, scale, history, input and readout assumptions; see fields below.
`prenorm_adam_trained_alpha_one_identity_holds` | `iIndepFun (Ze entries)`; `iIndepFun (Za entries)`; `iIndepFun (Zb entries)`; `iIndepFun (Zo entries)` | Within-matrix entry independence is not history independence.
`prenorm_adam_trained_alpha_one_identity_holds` | `HasLaw (Ze entries) N(0,1)`; `HasLaw (Za entries) N(0,1)`; `HasLaw (Zb entries) N(0,1)`; `HasLaw (Zo entries) N(0,1)` | Standard Gaussian marginals are not declared.
`prenorm_adam_trained_alpha_one_identity_holds` | `A : Finset String` | Axis-set data used in the body, not a proof binder.
`prenorm_adam_trained_alpha_one_identity_holds` | `r : String → ℝ` | Rate function used in the body, not a proof binder.
`prenorm_adam_trained_alpha_half_identity_holds` | `∀ (a : String), 0 ≤ r a` | No bound on all coordinates of an arbitrary ray is declared.
`prenorm_adam_trained_alpha_half_identity_holds` | `PNBase0 M Lb A r …` | Combines size, scale, history, input and readout assumptions; see fields below.
`prenorm_adam_trained_alpha_half_identity_holds` | `PNHalf0 M Lb …` | Depth coherence alone does not give event-truncated orthogonality or the full depth bound.
`prenorm_adam_trained_alpha_half_identity_holds` | `iIndepFun (Ze entries)`; `iIndepFun (Za entries)`; `iIndepFun (Zb entries)`; `iIndepFun (Zo entries)` | Within-matrix entry independence is not history independence.
`prenorm_adam_trained_alpha_half_identity_holds` | `HasLaw (Ze entries) N(0,1)`; `HasLaw (Za entries) N(0,1)`; `HasLaw (Zb entries) N(0,1)`; `HasLaw (Zo entries) N(0,1)` | Standard Gaussian marginals are not declared.
`prenorm_adam_trained_alpha_half_identity_holds` | `A : Finset String` | Axis-set data used in the body, not a proof binder.
`prenorm_adam_trained_alpha_half_identity_holds` | `r : String → ℝ` | Rate function used in the body, not a proof binder.
`prenorm_stream_uniform_alpha_one_identity_holds` | `∀ (a : String), 0 ≤ r a` | No bound on all coordinates of an arbitrary ray is declared.
`prenorm_stream_uniform_alpha_one_identity_holds` | `PNBase0 M Lb A r …` | Combines size, scale, history, input and readout assumptions; see fields below.
`prenorm_stream_uniform_alpha_one_identity_holds` | `iIndepFun (Ze entries)`; `iIndepFun (Za entries)`; `iIndepFun (Zb entries)`; `iIndepFun (Zo entries)` | Within-matrix entry independence is not history independence.
`prenorm_stream_uniform_alpha_one_identity_holds` | `HasLaw (Ze entries) N(0,1)`; `HasLaw (Za entries) N(0,1)`; `HasLaw (Zb entries) N(0,1)`; `HasLaw (Zo entries) N(0,1)` | Standard Gaussian marginals are not declared.
`prenorm_stream_uniform_alpha_one_identity_holds` | `A : Finset String` | Axis-set data used in the body, not a proof binder.
`prenorm_stream_uniform_alpha_one_identity_holds` | `r : String → ℝ` | Rate function used in the body, not a proof binder.
`prenorm_stream_uniform_alpha_half_identity_holds` | `∀ (a : String), 0 ≤ r a` | No bound on all coordinates of an arbitrary ray is declared.
`prenorm_stream_uniform_alpha_half_identity_holds` | `PNBase0 M Lb A r …` | Combines size, scale, history, input and readout assumptions; see fields below.
`prenorm_stream_uniform_alpha_half_identity_holds` | `PNHalf0 M Lb …` | Depth coherence alone does not give event-truncated orthogonality or the full depth bound.
`prenorm_stream_uniform_alpha_half_identity_holds` | `iIndepFun (Ze entries)`; `iIndepFun (Za entries)`; `iIndepFun (Zb entries)`; `iIndepFun (Zo entries)` | Within-matrix entry independence is not history independence.
`prenorm_stream_uniform_alpha_half_identity_holds` | `HasLaw (Ze entries) N(0,1)`; `HasLaw (Za entries) N(0,1)`; `HasLaw (Zb entries) N(0,1)`; `HasLaw (Zo entries) N(0,1)` | Standard Gaussian marginals are not declared.
`prenorm_stream_uniform_alpha_half_identity_holds` | `A : Finset String` | Axis-set data used in the body, not a proof binder.
`prenorm_stream_uniform_alpha_half_identity_holds` | `r : String → ℝ` | Rate function used in the body, not a proof binder.
`prenorm_trained_nonvacuous_identity_holds` | `l < Witness.Lb N` ×4 | Block index exposed by unfolding PNIsGauss, outside the claim string.
`prenorm_trained_nonvacuous_history_identity_holds` | `0 < b2` | Strict β₂ positivity excludes the allowed zero-beta pair.
`prenorm_trained_nonvacuous_history_identity_holds` | `l < Witness.Lb N` ×2 | Block index exposed by unfolding PNIsGauss, outside the claim string.
`prenorm_trained_nonvacuous_history_identity_holds` | `c ≠ 0` | Nonzero gradient amplitude is needed for the nonzero-step or asymmetry witness, not required of training.
`prenorm_hdepth_from_symmetry_identity_holds` | `BSym M E N l`; `∀ l < L, BSym M E N l` | A measure-preserving sign flip fixing other variables and the event requires more than history independence.
`prenorm_hdepth_from_symmetry_identity_holds` | `0 < M.eps` ×2 | Norm validation permits zero epsilon.
`prenorm_hdepth_from_symmetry_identity_holds` | `0 ≤ Bw` | Free uniform bound; neither its sign nor the event-wide estimate is supplied by symmetry.
`prenorm_hdepth_from_symmetry_identity_holds` | `∀ ω ∈ E N, ∀ l < L, ms (dbW N ω l) ≤ Bw` | A common bound over the event and all blocks is substantive, not finite indexing.
`prenorm_hdepth_from_symmetry_identity_holds` | `PNHalfS M Lb E` | Requires block sign symmetries in addition to measurability.
`prenorm_hdepth_from_symmetry_identity_holds` | `∃ Cx, ∀ N ω, ms (X₀ N ω) ≤ Cx` | A uniform input second-moment bound across widths and draws is not automatic.
`prenorm_hdepth_from_symmetry_identity_holds` | `Gs M Lb E …` | Layer gains and their bounds along the ray are not supplied by symmetry.
`prenorm_adam_trained_alpha_half_sym_identity_holds` | `∀ (a : String), 0 ≤ r a` | No bound on all coordinates of an arbitrary ray is declared.
`prenorm_adam_trained_alpha_half_sym_identity_holds` | `PNBase0 M Lb A r …` | Combines size, scale, history, input and readout assumptions; see fields below.
`prenorm_adam_trained_alpha_half_sym_identity_holds` | `∀ (N : ℝ), ∀ l < Lb N, BSym M (PNEvent Lb Ze Za Zb Zo) N l` | A measure-preserving sign flip fixing other variables and the event requires more than history independence.
`prenorm_adam_trained_alpha_half_sym_identity_holds` | `iIndepFun (Ze entries)`; `iIndepFun (Za entries)`; `iIndepFun (Zb entries)`; `iIndepFun (Zo entries)` | Within-matrix entry independence is not history independence.
`prenorm_adam_trained_alpha_half_sym_identity_holds` | `HasLaw (Ze entries) N(0,1)`; `HasLaw (Za entries) N(0,1)`; `HasLaw (Zb entries) N(0,1)`; `HasLaw (Zo entries) N(0,1)` | Standard Gaussian marginals are not declared.
`prenorm_adam_trained_alpha_half_sym_identity_holds` | `A : Finset String` | Axis-set data used in the body, not a proof binder.
`prenorm_adam_trained_alpha_half_sym_identity_holds` | `r : String → ℝ` | Rate function used in the body, not a proof binder.
`prenorm_trained_nonvacuous_history_half_identity_holds` | `0 < b2` | Strict β₂ positivity excludes the allowed zero-beta pair.
`prenorm_trained_nonvacuous_history_half_identity_holds` | `l < Witness.Lb N` ×2 | Block index exposed by unfolding PNIsGauss, outside the claim string.
`prenorm_trained_nonvacuous_history_half_identity_holds` | `c ≠ 0` | Nonzero gradient amplitude is needed for the nonzero-step or asymmetry witness, not required of training.
`prenorm_adam_trained_alpha_half_gauss_identity_holds` | `∀ (a : String), 0 ≤ r a` | No bound on all coordinates of an arbitrary ray is declared.
`prenorm_adam_trained_alpha_half_gauss_identity_holds` | `PNBase0 M Lb A r …` | Combines size, scale, history, input and readout assumptions; see fields below.
`prenorm_adam_trained_alpha_half_gauss_identity_holds` | `PNJointInitLaw M Lb Ze Za Zb Zo` | Joint iid Gaussian init independent of the input is a law, not just scaled draws.
`prenorm_adam_trained_alpha_half_gauss_identity_holds` | `A : Finset String` | Axis-set data used in the body, not a proof binder.
`prenorm_adam_trained_alpha_half_gauss_identity_holds` | `r : String → ℝ` | Rate function used in the body, not a proof binder.
`prenorm_trained_nonvacuous_history_half_gauss_identity_holds` | `0 < b2` | Strict β₂ positivity excludes the allowed zero-beta pair.
`prenorm_trained_nonvacuous_history_half_gauss_identity_holds` | `l < Witness.Lb N` ×2 | Block index exposed by unfolding PNIsGauss, outside the claim string.
`prenorm_trained_nonvacuous_history_half_gauss_identity_holds` | `c ≠ 0` ×2 | Nonzero gradient amplitude is needed for the nonzero-step or asymmetry witness, not required of training.
`prenorm_trained_nonvacuous_history_half_gauss_identity_holds` | `Witness.gDraw N ω ≠ 0` | The draw must be nonzero pointwise; a Gaussian law alone would give only almost surely.

## Bundled conditions

- **NonSmooth:** `ClassALoc` requires tail measurability and local input and moment regularity (`input`, `moment`); `ExtLocal` requires `measPhi`, `measPsi`, `inputs`, `moments`. `LocalRegAt` combines measurability, a.e. continuity at the limit and a local polynomial envelope. `RateIdeal` extends `zero`, `mono`, `add` with `null` and `inv_pow`. `Coupling.marginal` and `TestData.measurableLimit` constrain the data as indicated above.
- **NormAdam:** `AdamMlp.RegA` combines Lipschitz `act` and `dl` with `β₂pos`, `β₂lt`, `εpos`. Only the upper beta bound is covered by the optimizer check. `Reg` also needs Lipschitz `dact` and bounds `actB`, `dactB`. `NormAdamExec.RegA` uses `εAdam` and additionally requires Lipschitz `scale` and `scalePos`.
- **TrainedDeep:** `PNBase0` combines `pos`, size laws `hd0/hn/hm/hd3/hL`, block equalities `blkA/blkB`, multiplier and scale bounds `kE/kA/kB/kO/sE/sA/sB/sO/kres`, `heps`, `hX`, `adam` (history, strict β₂ positivity and learning-rate envelopes), and readout assumptions `hWo2/horthO/hsdO/hindO/hfm`. Positive counts, measurability and finite second moments alone do not give those scale and law conditions.
- `PNHalf0` combines `meas`, `horth`, `hdepth`; `PNHalfS` combines `meas`, `hEm`, `sym`. `BSymAt` needs `mp/ev/x0/fe/fa/fb/flip`: a measure-preserving flip preserving the event, input and other specified layers. History independence alone does not give that symmetry. `Gs` needs event-wise gains `ge/gb/go`, signs `nE/nA/nB/nO` and uniform bounds `uE/uA/uB/uO`.
