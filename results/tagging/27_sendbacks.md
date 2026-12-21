# Hypothesis send-backs: batches 27 and 28

No shipped rule reads these claims; neither side declares premises. The mathematical hypotheses below may be explicit in prose. Counts include repeats (×). Names omit `TensorEngine.`. Shared definitions are not claim-local edit sites.

## Batch 27 (162 hypotheses)

| Theorem | Hypothesis | Why |
|---|---|---|
| `vardim_hybrid_box_identity_holds` | `∀ r ∈ BorelFeedback.VarDim.ratioBox R, BorelFeedback.VarDim.HybridHyp P (P.balanced r) K c f` | Requires scalar regularity, causal measurable reconstruction at zero pivots, no reuse of dead matrices and integrand/test envelope control. |
| `vardim_hybrid_box_identity_holds` | `ε > 0` ×3 | Tolerance in an unfolded rate or convergence definition, not a claim-local binder. |
| `vardim_hybrid_box_identity_holds` | `∀ (j : ℕ), n j ∈ BorelFeedback.VarDim.widthBox R` ×3 | The whole schedule must stay in the specified width-ratio box. |
| `vardim_hybrid_box_identity_holds` | `∃ s, Summable fun j => (↑(VardimReal.minDim ↑(n j)))⁻¹ ^ s` ×3 | Inverse-power summability is an extra growth condition on the width schedule. |
| `vardim_hybrid_box_identity_holds` | `BorelFeedback.VarDim.DrawCoupling μ n W` ×3 | Specifies the marginal law of each draw; measurability alone does not give that law. |
| `vardim_hybrid_box_identity_holds` | `∀ᵐ (ω : Ω) ∂μ, ∀ᶠ (j : ℕ) in Filter.atTop, W j ω ∈ (fun j => BorelFeedback.VarDim.allDraws M (n j)) j` | Event condition inside the shared schedule result; vacuous for allDraws here. |
| `vardim_hybrid_box_identity_holds` | `BorelFeedback.VarDim.TestBounded f`; `P.globalPoly K`; `BorelFeedback.VarDim.GlobalPoly f` | Boundedness or a specified growth envelope is not guaranteed for arbitrary gates, moments or tests. |
| `vardim_hybrid_box_identity_holds` | `1 ≤ r` ×2; `↑i < ↑(id j) c` ×2 | Moment order or active row inside MarginalModes; no claim-local binder. |
| `vardim_hybrid_box_identity_holds` | `∀ (j : VardimReal.Forward.PosProfile C), A j ≤ MeasurableSpace.pi` ×2; `MeasureTheory.IsProbabilityMeasure μ` ×2; `∀ (j : ℕ), A j ≤ m` ×2 | Probability-space or sub-sigma-algebra condition inside the mode definitions. |
| `vardim_hybrid_box_identity_holds` | `P : BorelFeedback.VarDim.Program C M L` | Used program bundle. ordered requires monotone scalar times (inherited in VarDim); not a law of arbitrary schedules. |
| `vardim_hybrid_box_identity_holds` | `n : ℕ → VardimReal.Forward.PosProfile C` ×3; `n : VardimReal.Forward.PosProfile C`; `j : VardimReal.Forward.PosProfile C` ×2 | Used profile data in an unfolded predicate; PosProfile requires every class width positive. |
| `vardim_hybrid_box_identity_holds` | `W : (j : ℕ) → Ω → BorelFeedback.VarDim.Draw M (n j)` ×3 | Used coupled draws in unfolded predicates; Draw has a profile-dependent finite index domain. |
| `vardim_hybrid_box_identity_holds` | `π : (b : C) → Equiv.Perm (Fin (↑n b))` | Used class permutations (bundle@-) in ClassExchangeable; inverse laws are bundled. |
| `vardim_hybrid_box_identity_holds` | `A : (j : VardimReal.Forward.PosProfile C) → MeasurableSpace (BorelFeedback.VarDim.Draw M (id j))` ×2 | Used sigma-algebra family over restricted profiles (bundle@-) in MarginalModes. |
| `vardim_hybrid_box_identity_holds` | `c : C` | Class index unused in some conjuncts; bundle@- and used elsewhere in the statement. |
| `vardim_hybrid_local_identity_holds` | `∀ (b : C), 0 < ρ b` | Strictly positive limiting ratios exclude vanishing relative widths. |
| `vardim_hybrid_local_identity_holds` | `BorelFeedback.VarDim.HybridHyp P (P.balanced ρ) K c f` | Requires scalar regularity, causal measurable reconstruction at zero pivots, no reuse of dead matrices and integrand/test envelope control. |
| `vardim_hybrid_local_identity_holds` | `ε > 0` ×4 | Tolerance in an unfolded rate or convergence definition, not a claim-local binder. |
| `vardim_hybrid_local_identity_holds` | `BorelFeedback.VarDim.RatioSchedule n w ρ` ×2 | Requires a positive base and convergence of the class-width ratios. |
| `vardim_hybrid_local_identity_holds` | `Filter.Tendsto w Filter.atTop Filter.atTop` | Divergence of the scaling schedule is not automatic. |
| `vardim_hybrid_local_identity_holds` | `Filter.Tendsto (fun j => (Programs.matsLaw M (BorelFeedback.VarDim.Width (n j))) (BorelFeedback.VarDim.allDraws M (n j))ᶜ) Filter.atTop (nhds 0)`; `∀ᵐ (ω : Ω) ∂μ, ∀ᶠ (j : ℕ) in Filter.atTop, W j ω ∈ (fun j => BorelFeedback.VarDim.allDraws M (n j)) j`; `∀ (s : ℕ), ∃ B, B ≠ ⊤ ∧ ∀ᶠ (j : ℕ) in Filter.atTop, (Programs.matsLaw M (BorelFeedback.VarDim.Width (n j))) (BorelFeedback.VarDim.allDraws M (n j))ᶜ ≤ B / ENNReal.ofReal (w j) ^ s` | Event condition inside the shared schedule result; vacuous for allDraws here. |
| `vardim_hybrid_local_identity_holds` | `∃ s, Summable fun j => (w j)⁻¹ ^ s` | Inverse-power summability is an extra growth condition on the width schedule. |
| `vardim_hybrid_local_identity_holds` | `BorelFeedback.VarDim.DrawCoupling μ n W` | Specifies the marginal law of each draw; measurability alone does not give that law. |
| `vardim_hybrid_local_identity_holds` | `P : BorelFeedback.VarDim.Program C M L` | Used program bundle. ordered requires monotone scalar times (inherited in VarDim); not a law of arbitrary schedules. |
| `vardim_hybrid_local_identity_holds` | `n : ℕ → VardimReal.Forward.PosProfile C` ×2 | Used profile data in an unfolded predicate; PosProfile requires every class width positive. |
| `vardim_hybrid_local_identity_holds` | `W : (j : ℕ) → Ω → BorelFeedback.VarDim.Draw M (n j)` | Used coupled draws in unfolded predicates; Draw has a profile-dependent finite index domain. |
| `vardim_initial_scalars_identity_holds` | `BorelFeedback.VarDim.InitialScalars P η η₀ F` | Requires fixed time-zero overrides and convergence to the limiting seed values. |
| `vardim_initial_scalars_identity_holds` | `BorelFeedback.VarDim.ActiveLimits P v p F K` | Requires positive class-consistent scales and the Gram and cross-weight limits. |
| `vardim_initial_scalars_identity_holds` | `BorelFeedback.VarDim.ExactHyp (P.seeded η₀) p K c f ∨ BorelFeedback.VarDim.HybridHyp (P.seeded η₀) p K c f` | Requires exact or hybrid admission at the limiting seeds: scalar regularity, reconstruction and envelope control. |
| `vardim_initial_scalars_identity_holds` | `P : BorelFeedback.VarDim.Program C M L` | Used program bundle. ordered requires monotone scalar times (inherited in VarDim); not a law of arbitrary schedules. |
| `vardim_initial_scalars_identity_holds` | `η : VardimReal.Forward.PosProfile C → Fin L → Option ℝ`; `F : Filter (VardimReal.Forward.PosProfile C)` | Used filter or seed family over positive profiles (bundle@-); the domain requires positive widths. |
| `vardim_null_ratio_invariance_identity_holds` | `∀ (k : ℕ), Programs.Measurable.PolyBounded (φ k)` | Boundedness or a specified growth envelope is not guaranteed for arbitrary gates, moments or tests. |
| `vardim_null_ratio_invariance_identity_holds` | `∀ (w : Fin (2 * M)), σ w ≠ 0`; `∀ (w : Fin (2 * M)), τ w ≠ 0` | An arbitrary scale need not be positive or nonzero. |
| `vardim_rank_box_identity_holds` | `a ∈ BorelFeedback.VarDim.ratioBox R` | Restricts the reference ratio to the normalized box. |
| `vardim_rank_box_identity_holds` | `BorelFeedback.VarDim.ConstantZeros P K R` | A constant zero-pivot pattern over the box is a rank assumption. |
| `vardim_rank_box_identity_holds` | `∀ r ∈ BorelFeedback.VarDim.ratioBox R, BorelFeedback.VarDim.RestrictedHyp P (P.balanced r) K` | Requires scalar regularity and zero-coordinate oscillation bounds on the integrands. |
| `vardim_rank_box_identity_holds` | `∀ r ∈ BorelFeedback.VarDim.ratioBox R, P.zeroOsc (P.balanced r) (P.classTest c f)` | The class test need not obey the zero-coordinate oscillation bound. |
| `vardim_rank_box_identity_holds` | `k < K`; `k ≤ K` | Index inside an unfolded continuity or forward predicate; no local binder. |
| `vardim_rank_box_identity_holds` | `ε > 0` ×3 | Tolerance in an unfolded rate or convergence definition, not a claim-local binder. |
| `vardim_rank_box_identity_holds` | `∀ (j : ℕ), n j ∈ BorelFeedback.VarDim.widthBox R` ×2 | The whole schedule must stay in the specified width-ratio box. |
| `vardim_rank_box_identity_holds` | `∃ s, Summable fun j => (↑(VardimReal.minDim ↑(n j)))⁻¹ ^ s` | Inverse-power summability is an extra growth condition on the width schedule. |
| `vardim_rank_box_identity_holds` | `BorelFeedback.VarDim.DrawCoupling μ n W` | Specifies the marginal law of each draw; measurability alone does not give that law. |
| `vardim_rank_box_identity_holds` | `∀ᵐ (ω : Ω) ∂μ, ∀ᶠ (j : ℕ) in Filter.atTop, W j ω ∈ (fun j => (fun n => P.rankEvent (P.balanced a) BorelFeedback.VarDim.Convention.source n K) (n j)) j` | Requires eventual almost-sure occurrence of the rank event. |
| `vardim_rank_box_identity_holds` | `BorelFeedback.VarDim.Rate (Filter.principal (BorelFeedback.VarDim.widthBox R)) fun n => (Programs.matsLaw M (BorelFeedback.VarDim.Width n)) ((fun n => P.rankEvent (P.balanced a) BorelFeedback.VarDim.Convention.source n K) n)ᶜ` | Requires all-order decay of the rank-event failure probability. |
| `vardim_rank_box_identity_holds` | `Filter.Tendsto (fun j => VardimReal.minDim ↑(n j)) Filter.atTop Filter.atTop` | Divergence of the scaling schedule is not automatic. |
| `vardim_rank_box_identity_holds` | `Filter.Tendsto (fun j => (Programs.matsLaw M (BorelFeedback.VarDim.Width (n j))) ((fun n => P.rankEvent (P.balanced a) BorelFeedback.VarDim.Convention.source n K) (n j))ᶜ) Filter.atTop (nhds 0)` | Requires vanishing failure mass for the rank event. |
| `vardim_rank_box_identity_holds` | `P : BorelFeedback.VarDim.Program C M L` | Used program bundle. ordered requires monotone scalar times (inherited in VarDim); not a law of arbitrary schedules. |
| `vardim_rank_box_identity_holds` | `n : ℕ → VardimReal.Forward.PosProfile C` ×2 | Used profile data in an unfolded predicate; PosProfile requires every class width positive. |
| `vardim_rank_box_identity_holds` | `W : (j : ℕ) → Ω → BorelFeedback.VarDim.Draw M (n j)` | Used coupled draws in unfolded predicates; Draw has a profile-dependent finite index domain. |
| `vardim_rank_box_identity_holds` | `c : C` | Class index unused in some conjuncts; bundle@- and used elsewhere in the statement. |
| `vardim_rank_local_identity_holds` | `∀ (b : C), 0 < ρ b` | Strictly positive limiting ratios exclude vanishing relative widths. |
| `vardim_rank_local_identity_holds` | `BorelFeedback.VarDim.RestrictedHyp P (P.balanced ρ) K` | Requires scalar regularity and zero-coordinate oscillation bounds on the integrands. |
| `vardim_rank_local_identity_holds` | `P.zeroOsc (P.balanced ρ) (P.classTest c f)` | The class test need not obey the zero-coordinate oscillation bound. |
| `vardim_rank_local_identity_holds` | `ε > 0` ×4 | Tolerance in an unfolded rate or convergence definition, not a claim-local binder. |
| `vardim_rank_local_identity_holds` | `BorelFeedback.VarDim.RatioSchedule n w ρ` ×2 | Requires a positive base and convergence of the class-width ratios. |
| `vardim_rank_local_identity_holds` | `Filter.Tendsto w Filter.atTop Filter.atTop` | Divergence of the scaling schedule is not automatic. |
| `vardim_rank_local_identity_holds` | `Filter.Tendsto (fun j => (Programs.matsLaw M (BorelFeedback.VarDim.Width (n j))) ((fun n => P.rankEvent (P.balanced ρ) BorelFeedback.VarDim.Convention.source n K) (n j))ᶜ) Filter.atTop (nhds 0)` | Requires vanishing failure mass for the rank event. |
| `vardim_rank_local_identity_holds` | `∃ s, Summable fun j => (w j)⁻¹ ^ s` | Inverse-power summability is an extra growth condition on the width schedule. |
| `vardim_rank_local_identity_holds` | `BorelFeedback.VarDim.DrawCoupling μ n W` | Specifies the marginal law of each draw; measurability alone does not give that law. |
| `vardim_rank_local_identity_holds` | `∀ᵐ (ω : Ω) ∂μ, ∀ᶠ (j : ℕ) in Filter.atTop, W j ω ∈ (fun j => (fun n => P.rankEvent (P.balanced ρ) BorelFeedback.VarDim.Convention.source n K) (n j)) j` | Requires eventual almost-sure occurrence of the rank event. |
| `vardim_rank_local_identity_holds` | `∀ (s : ℕ), ∃ B, B ≠ ⊤ ∧ ∀ᶠ (j : ℕ) in Filter.atTop, (Programs.matsLaw M (BorelFeedback.VarDim.Width (n j))) ((fun n => P.rankEvent (P.balanced ρ) BorelFeedback.VarDim.Convention.source n K) (n j))ᶜ ≤ B / ENNReal.ofReal (w j) ^ s` | Requires all-order decay of the rank-event failure probability. |
| `vardim_rank_local_identity_holds` | `P : BorelFeedback.VarDim.Program C M L` | Used program bundle. ordered requires monotone scalar times (inherited in VarDim); not a law of arbitrary schedules. |
| `vardim_rank_local_identity_holds` | `n : ℕ → VardimReal.Forward.PosProfile C` ×2 | Used profile data in an unfolded predicate; PosProfile requires every class width positive. |
| `vardim_rank_local_identity_holds` | `W : (j : ℕ) → Ω → BorelFeedback.VarDim.Draw M (n j)` | Used coupled draws in unfolded predicates; Draw has a profile-dependent finite index domain. |
| `vardim_rankfree_box_identity_holds` | `∀ r ∈ BorelFeedback.VarDim.ratioBox R, BorelFeedback.VarDim.RankFreeHyp P (P.balanced r) K c f` | Requires scalar regularity and linear gate / quadratic moment and test growth with oscillation control. |
| `vardim_rankfree_box_identity_holds` | `ε > 0` | Tolerance in an unfolded rate or convergence definition, not a claim-local binder. |
| `vardim_rankfree_box_identity_holds` | `∀ (j : ℕ), n j ∈ BorelFeedback.VarDim.widthBox R` | The whole schedule must stay in the specified width-ratio box. |
| `vardim_rankfree_box_identity_holds` | `∃ s, Summable fun j => (↑(VardimReal.minDim ↑(n j)))⁻¹ ^ s` | Inverse-power summability is an extra growth condition on the width schedule. |
| `vardim_rankfree_box_identity_holds` | `BorelFeedback.VarDim.DrawCoupling μ n W` | Specifies the marginal law of each draw; measurability alone does not give that law. |
| `vardim_rankfree_box_identity_holds` | `∀ᵐ (ω : Ω) ∂μ, ∀ᶠ (j : ℕ) in Filter.atTop, W j ω ∈ (fun j => BorelFeedback.VarDim.allDraws M (n j)) j` | Event condition inside the shared schedule result; vacuous for allDraws here. |
| `vardim_rankfree_box_identity_holds` | `P : BorelFeedback.VarDim.Program C M L` | Used program bundle. ordered requires monotone scalar times (inherited in VarDim); not a law of arbitrary schedules. |
| `vardim_rankfree_box_identity_holds` | `n : ℕ → VardimReal.Forward.PosProfile C` | Used profile data in an unfolded predicate; PosProfile requires every class width positive. |
| `vardim_rankfree_box_identity_holds` | `W : (j : ℕ) → Ω → BorelFeedback.VarDim.Draw M (n j)` | Used coupled draws in unfolded predicates; Draw has a profile-dependent finite index domain. |
| `vardim_rankfree_box_identity_holds` | `c : C` | Class index unused in some conjuncts; bundle@- and used elsewhere in the statement. |
| `borel_feedback_exec_iff_identity_holds` | `BorelFeedback.Standing P K` | Requires polynomial input growth, scalar timing, continuity of scalar maps and regular moment integrands. |
| `borel_feedback_exec_iff_identity_holds` | `P : BorelFeedback.Program M L` | Used program bundle. ordered requires monotone scalar times (inherited in VarDim); not a law of arbitrary schedules. |
| `borel_feedback_support_identity_holds` | `BorelFeedback.ConstantHyp P K` | Requires Standing, H1 integrands and local exact reconstruction at zero pivots. |
| `borel_feedback_support_identity_holds` | `BorelFeedback.SupportHyp P K E` | Requires Standing, H1, support-restricted exactness and measurable causal support containing the centre with a failure rate. |
| `borel_feedback_support_identity_holds` | `BorelFeedback.H1 (P.pop K).law (P.pop K).θ F` | A test need not satisfy the local envelope condition. |
| `borel_feedback_support_identity_holds` | `ε > 0` ×4 | Tolerance in an unfolded rate or convergence definition, not a claim-local binder. |
| `borel_feedback_support_identity_holds` | `BorelFeedback.Coupled μ W` ×2 | Specifies the marginal law of each draw; measurability alone does not give that law. |
| `borel_feedback_support_identity_holds` | `Programs.Measurable.PolyBounded g` | Boundedness or a specified growth envelope is not guaranteed for arbitrary gates, moments or tests. |
| `borel_feedback_support_identity_holds` | `P : BorelFeedback.Program M L` ×2 | Used program bundle. ordered requires monotone scalar times (inherited in VarDim); not a law of arbitrary schedules. |
| `c2_character_support_identity_holds` | `Core.Support.check prog a b = Except.ok true` ×2 | Core.Support.check decides this, but there is no dedicated Python engine reader to name for hf_; the raw protocol also returns false. |
| `c2_character_support_identity_holds` | `∀ (k : ℕ) (hk : k < prog.length), I.Parity k prog[k]`; `∀ (ω : Ω) (k : ℕ) (hk : k < prog.length), (I ω).Parity k prog[k]` | A map need not have the parity advertised by its instruction. |
| `c2_character_support_identity_holds` | `∀ (A : Finset ℕ), MeasureTheory.MeasurePreserving (⇑(φ A)) μ μ` | The initial law must be invariant under flips. |
| `c2_character_support_identity_holds` | `∀ A ⊆ Finset.range N, ∀ (ω : Ω), I ((φ A) ω) = (I ω).flip prog (Core.Support.flipSet A)` | Requires equivariance of the sampled interpretation under each flip. |
| `c2_character_support_identity_holds` | `MeasureTheory.Integrable (fun ω => (pair ((Core.Support.values (I ω) 1 prog).getD a 0)) ((Core.Support.values (I ω) 1 prog).getD b 0)) μ` | Integrability under an arbitrary measure is not guaranteed by execution. |
| `c2_character_support_identity_holds` | `I : Core.Support.Interp R`; `I : Ω → Core.Support.Interp R` | Used interpretation. No direct Prop fields; bil bundles additivity and zero preservation in each argument. |
| `c2_character_support_identity_holds` | `pair : R →+ R →+ P`; `pair : R →+ R →+ E` | Used bilinear pairing (bundle@-); both additive homomorphisms preserve zero and addition. |
| `c2_character_support_identity_holds` | `φ : Finset ℕ → Ω ≃ᵐ Ω` | Used measurable equivalences; inverse laws and measurability in both directions are bundled. |
| `cdc_bplike_plus_master_as_identity_holds` | `VardimReal.FeedbackPLProgram E.body T L p` | Requires joint regularity bounds on gates and moments with nonnegative constant. |
| `cdc_bplike_plus_master_as_identity_holds` | `E.body.MomentPL T` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `cdc_bplike_plus_master_as_identity_holds` | `∀ (c : C), 0 < ρ c` | Strictly positive limiting ratios exclude vanishing relative widths. |
| `cdc_bplike_plus_master_as_identity_holds` | `E.BPLike rd` | Requires centered flipped seeds, zero cross-covariance, forward-only readouts and executed flip parity. |
| `cdc_bplike_plus_master_as_identity_holds` | `∀ (c : C), Filter.Tendsto (fun m => ↑(n m c) / ↑m) Filter.atTop (nhds (ρ c))` | The class or aspect ratios must have the stated limits. |
| `cdc_bplike_plus_master_as_identity_holds` | `E : VardimReal.ClassSeeds S D T` | Used seed bundle: prefix_le, source_eq, target_eq, forward, distinct, reserved enforce fresh square seed slots; psd restricts the covariance. |
| `cdc_plus_initial_master_as_identity_holds` | `VardimReal.FeedbackPLProgram E.body T L p` | Requires joint regularity bounds on gates and moments with nonnegative constant. |
| `cdc_plus_initial_master_as_identity_holds` | `E.body.MomentPL T` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `cdc_plus_initial_master_as_identity_holds` | `∀ (c : C), 0 < ρ c` | Strictly positive limiting ratios exclude vanishing relative widths. |
| `cdc_plus_initial_master_as_identity_holds` | `∀ (c : C), Filter.Tendsto (fun m => ↑(n m c) / ↑m) Filter.atTop (nhds (ρ c))` | The class or aspect ratios must have the stated limits. |
| `cdc_plus_initial_master_as_identity_holds` | `E : VardimReal.ClassSeeds S D T` | Used seed bundle: prefix_le, source_eq, target_eq, forward, distinct, reserved enforce fresh square seed slots; psd restricts the covariance. |
| `netsor_bplike_plus_master_as_identity_holds` | `S.PosSemidef` | The supplied covariance must be positive semidefinite. |
| `netsor_bplike_plus_master_as_identity_holds` | `∀ (i : Fin d), ro i = true → μ i = 0`; `∀ (i j : Fin d), ro i ≠ ro j → S i j = 0` | Requires centering or vanishing cross-covariance under the designated flips. |
| `netsor_bplike_plus_master_as_identity_holds` | `Programs.IV.JointPLV φ`; `Programs.IV.JointPLV ψ` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `netsor_bplike_plus_master_as_identity_holds` | `Programs.IV.BPLikeFeedback mat tr σ φ ψ μ S ro K` | Flip parity of the executed inputs is an extra symmetry condition. |

## Batch 28 (251 hypotheses)

| Theorem | Hypothesis | Why |
|---|---|---|
| `cdc_bplike_plus_master_real_ratios_identity_holds` | `VardimReal.FeedbackPLProgram E.body T L p` | Requires joint regularity bounds on gates and moments with nonnegative constant. |
| `cdc_bplike_plus_master_real_ratios_identity_holds` | `E.body.MomentPL T` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `cdc_bplike_plus_master_real_ratios_identity_holds` | `∀ (c : C), 0 < ρ c` | Strictly positive limiting ratios exclude vanishing relative widths. |
| `cdc_bplike_plus_master_real_ratios_identity_holds` | `E.BPLike rd` | Requires centered flipped seeds, zero cross-covariance, forward-only readouts and executed flip parity. |
| `cdc_bplike_plus_master_real_ratios_identity_holds` | `Filter.Tendsto w Filter.atTop Filter.atTop` | Divergence of the scaling schedule is not automatic. |
| `cdc_bplike_plus_master_real_ratios_identity_holds` | `∀ (c : C), Filter.Tendsto (fun m => ↑(n m c) / ↑(w m)) Filter.atTop (nhds (ρ c))` | The class or aspect ratios must have the stated limits. |
| `cdc_bplike_plus_master_real_ratios_identity_holds` | `E : VardimReal.ClassSeeds S D T` | Used seed bundle: prefix_le, source_eq, target_eq, forward, distinct, reserved enforce fresh square seed slots; psd restricts the covariance. |
| `cdc_channel_factorization_identity_holds` | `Programs.GenX.JointPL S.φ`; `Programs.GenX.JointPL S.ψ`; `∀ (a : Fin (S.size c)), Blocks.PLx (f a)` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `cdc_channel_factorization_identity_holds` | `Programs.GenX.RankStableG (Blocks.eMat S.blocks) (Blocks.eTr S.blocks) (Blocks.eσ S.blocks) (Blocks.eφ S.blocks) (Blocks.eψ S.blocks) (K * (D * D))` | Zero population pivots at reused matrices must have zero empirical pivots with probability tending to one. |
| `cdc_channel_factorization_identity_holds` | `S : Blocks.CDC.Spec C D` | Used CDC spec. hD and size_pos are positive dimensions; size_le requires every class to fit in D. |
| `cdc_channel_factorization_identity_holds` | `f : Fin (S.size c) → (Fin K → ℝ) → ℝ` | Used channel test family with a dependent finite domain (bundle@-). |
| `cdc_class_master_identity_holds` | `Programs.GenX.JointPL S.φ`; `Programs.GenX.JointPL S.ψ`; `Blocks.PLx f` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `cdc_class_master_identity_holds` | `Programs.GenX.RankStableG (Blocks.eMat S.blocks) (Blocks.eTr S.blocks) (Blocks.eσ S.blocks) (Blocks.eφ S.blocks) (Blocks.eψ S.blocks) (K * (D * D))` | Zero population pivots at reused matrices must have zero empirical pivots with probability tending to one. |
| `cdc_class_master_identity_holds` | `ε > 0` | Tolerance in an unfolded rate or convergence definition, not a claim-local binder. |
| `cdc_class_master_identity_holds` | `S : Blocks.CDC.Spec C D` | Used CDC spec. hD and size_pos are positive dimensions; size_le requires every class to fit in D. |
| `cdc_class_universality_identity_holds` | `Programs.Univ.Std μ` | Requires a probability law with mean zero and second moment one. |
| `cdc_class_universality_identity_holds` | `∀ (q : ℕ), MeasureTheory.Integrable (fun x => ∣x∣ ^ q) μ` | Integrability under an arbitrary measure is not guaranteed by execution. |
| `cdc_class_universality_identity_holds` | `Programs.GenX.JointPL S.φ`; `Programs.GenX.JointPL S.ψ`; `Blocks.PLx f` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `cdc_class_universality_identity_holds` | `Programs.GenX.MomentFree S.φ` | Gates must ignore the moment inputs; general feedback programs need not. |
| `cdc_class_universality_identity_holds` | `∀ (k : ℕ), Programs.Univ.PolySmooth fun u => S.φ k 0 u` | Generic gates need not have the indicated derivatives or smoothness. |
| `cdc_class_universality_identity_holds` | `ε > 0` | Tolerance in an unfolded rate or convergence definition, not a claim-local binder. |
| `cdc_class_universality_identity_holds` | `S : Blocks.CDC.Spec C D` | Used CDC spec. hD and size_pos are positive dimensions; size_le requires every class to fit in D. |
| `cdc_expansion_witness_identity_holds` | `ε > 0` | Tolerance in an unfolded rate or convergence definition, not a claim-local binder. |
| `cdc_gaussian_kernel_identity_holds` | `Programs.GenX.JointPL S.φ`; `Programs.GenX.JointPL S.ψ` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `cdc_gaussian_kernel_identity_holds` | `Programs.GenX.MomentFree S.φ` | Gates must ignore the moment inputs; general feedback programs need not. |
| `cdc_gaussian_kernel_identity_holds` | `S : Blocks.CDC.Spec C D` | Used CDC spec. hD and size_pos are positive dimensions; size_le requires every class to fit in D. |
| `cdc_iid_law_identity_holds` | `Programs.GenX.JointPL S.φ`; `Programs.GenX.JointPL S.ψ` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `cdc_iid_law_identity_holds` | `Programs.GenX.RankStableG (Blocks.eMat S.blocks) (Blocks.eTr S.blocks) (Blocks.eσ S.blocks) (Blocks.eφ S.blocks) (Blocks.eψ S.blocks) (K * (D * D))` | Zero population pivots at reused matrices must have zero empirical pivots with probability tending to one. |
| `cdc_iid_law_identity_holds` | `S : Blocks.CDC.Spec C D` | Used CDC spec. hD and size_pos are positive dimensions; size_le requires every class to fit in D. |
| `cdc_master_commensurate_identity_holds` | `Programs.GenX.JointPL S.φ`; `Programs.GenX.JointPL S.ψ`; `Blocks.PLx f` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `cdc_master_commensurate_identity_holds` | `Programs.GenX.MomentFree S.φ` | Gates must ignore the moment inputs; general feedback programs need not. |
| `cdc_master_commensurate_identity_holds` | `ε > 0` | Tolerance in an unfolded rate or convergence definition, not a claim-local binder. |
| `cdc_master_commensurate_identity_holds` | `S : Blocks.CDC.Spec C D` | Used CDC spec. hD and size_pos are positive dimensions; size_le requires every class to fit in D. |
| `cdc_master_real_ratios_identity_holds` | `∀ (c : C), 0 < ρ c` | Strictly positive limiting ratios exclude vanishing relative widths. |
| `cdc_master_real_ratios_identity_holds` | `VardimReal.LipschitzProgram S T L` | Requires moment-free inputs, nonnegative constant and global gate regularity. |
| `cdc_master_real_ratios_identity_holds` | `Limits.PseudoLipschitz ψ Lψ 1` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `cdc_master_real_ratios_identity_holds` | `∀ (c : C), Filter.Tendsto (fun m => ↑(n m c) / ↑m) Filter.atTop (nhds (ρ c))` | The class or aspect ratios must have the stated limits. |
| `cdc_master_real_ratios_identity_holds` | `ε > 0` | Tolerance in an unfolded rate or convergence definition, not a claim-local binder. |
| `cdc_plus_master_commensurate_identity_holds` | `Programs.GenX.JointPL S.φ`; `Programs.GenX.JointPL S.ψ`; `Blocks.PLx f` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `cdc_plus_master_commensurate_identity_holds` | `Programs.GenX.RankStableG (Blocks.eMat S.blocks) (Blocks.eTr S.blocks) (Blocks.eσ S.blocks) (Blocks.eφ S.blocks) (Blocks.eψ S.blocks) (K * (D * D))` | Zero population pivots at reused matrices must have zero empirical pivots with probability tending to one. |
| `cdc_plus_master_commensurate_identity_holds` | `ε > 0` | Tolerance in an unfolded rate or convergence definition, not a claim-local binder. |
| `cdc_plus_master_commensurate_identity_holds` | `S : Blocks.CDC.Spec C D` | Used CDC spec. hD and size_pos are positive dimensions; size_le requires every class to fit in D. |
| `cdc_plus_master_real_ratios_identity_holds` | `VardimReal.FeedbackPLProgram S T L p`; `VardimReal.FeedbackProgram S T L` | Requires joint regularity bounds on gates and moments with nonnegative constant. |
| `cdc_plus_master_real_ratios_identity_holds` | `∀ (c : C), 0 < ρ c` | Strictly positive limiting ratios exclude vanishing relative widths. |
| `cdc_plus_master_real_ratios_identity_holds` | `Limits.PseudoLipschitz ψ Lψ pψ` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `cdc_plus_master_real_ratios_identity_holds` | `∀ (c : C), Filter.Tendsto (fun m => ↑(n m c) / ↑m) Filter.atTop (nhds (ρ c))` | The class or aspect ratios must have the stated limits. |
| `cdc_plus_master_real_ratios_identity_holds` | `ε > 0` ×2 | Tolerance in an unfolded rate or convergence definition, not a claim-local binder. |
| `cdc_plus_master_real_ratios_identity_holds` | `c : C` | Class index unused in some conjuncts; bundle@- and used elsewhere in the statement. |
| `cdc_plus_real_ratio_witness_identity_holds` | `∀ (c : Bool), 0 < ρ c` | Strictly positive limiting ratios exclude vanishing relative widths. |
| `cdc_plus_real_ratio_witness_identity_holds` | `∀ (c : Bool), Filter.Tendsto (fun m => ↑(n m c) / ↑m) Filter.atTop (nhds (ρ c))` | The class or aspect ratios must have the stated limits. |
| `cdc_plus_real_ratio_witness_identity_holds` | `ε > 0` ×2 | Tolerance in an unfolded rate or convergence definition, not a claim-local binder. |
| `cdc_plus_zdot_derivative_identity_holds` | `VardimReal.FeedbackPLProgram S T L p` | Requires joint regularity bounds on gates and moments with nonnegative constant. |
| `cdc_plus_zdot_derivative_identity_holds` | `∀ (c : C), 0 < ρ c` | Strictly positive limiting ratios exclude vanishing relative widths. |
| `cdc_plus_zdot_derivative_identity_holds` | `∀ j ≤ ↑k, Differentiable ℝ fun u => S.σ j * S.φ j (fun b => S.alpha ρ ↑b) u` | Generic gates need not have the indicated derivatives or smoothness. |
| `cdc_plus_zdot_identification_identity_holds` | `VardimReal.FeedbackPLProgram S T L p` | Requires joint regularity bounds on gates and moments with nonnegative constant. |
| `cdc_plus_zdot_identification_identity_holds` | `∀ (c : C), 0 < ρ c` | Strictly positive limiting ratios exclude vanishing relative widths. |
| `cdc_plus_zdot_identification_identity_holds` | `S.MomentPL T` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `cdc_silu_universality_witness_identity_holds` | `ε > 0` | Tolerance in an unfolded rate or convergence definition, not a claim-local binder. |
| `cdc_zdot_identification_identity_holds` | `Programs.GenX.JointPL S.φ`; `Programs.GenX.JointPL S.ψ` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `cdc_zdot_identification_identity_holds` | `Programs.GenX.MomentFree S.φ` | Gates must ignore the moment inputs; general feedback programs need not. |
| `cdc_zdot_identification_identity_holds` | `S : Blocks.CDC.Spec C D` | Used CDC spec. hD and size_pos are positive dimensions; size_le requires every class to fit in D. |
| `local_feedback_master_real_ratios_identity_holds` | `VardimReal.LocalFeedbackPLProgram S T (S.alpha ρ) r L p` | Requires local joint pseudo-Lipschitz bounds on gates and moments on a positive-radius box. |
| `local_feedback_master_real_ratios_identity_holds` | `∀ (c : C), 0 < ρ c` | Strictly positive limiting ratios exclude vanishing relative widths. |
| `local_feedback_master_real_ratios_identity_holds` | `Filter.Tendsto ν Filter.atTop Filter.atTop` | Divergence of the scaling schedule is not automatic. |
| `local_feedback_master_real_ratios_identity_holds` | `∀ (c : C), Filter.Tendsto (fun m => ↑(n m c) / ↑(ν m)) Filter.atTop (nhds (ρ c))` | The class or aspect ratios must have the stated limits. |
| `localize_moment_feedback_identity_holds` | `VardimReal.LocalFeedbackPLProgram S T (S.alpha ρ) r L p` | Requires local joint pseudo-Lipschitz bounds on gates and moments on a positive-radius box. |
| `localize_moment_feedback_identity_holds` | `∀ (c : C), 0 < ρ c` | Strictly positive limiting ratios exclude vanishing relative widths. |
| `localize_moment_feedback_identity_holds` | `Filter.Tendsto ν Filter.atTop Filter.atTop` | Divergence of the scaling schedule is not automatic. |
| `localize_moment_feedback_identity_holds` | `∀ (c : C), Filter.Tendsto (fun m => ↑(n m c) / ↑(ν m)) Filter.atTop (nhds (ρ c))` | The class or aspect ratios must have the stated limits. |
| `rectangular_master_univ_identity_holds` | `Programs.Univ.Std μ` | Requires a probability law with mean zero and second moment one. |
| `rectangular_master_univ_identity_holds` | `∀ (q : ℕ), MeasureTheory.Integrable (fun x => ∣x∣ ^ q) μ` | Integrability under an arbitrary measure is not guaranteed by execution. |
| `rectangular_master_univ_identity_holds` | `Blocks.BlockPL S`; `∃ L p, Limits.PseudoLipschitz (Blocks.blockFlat f) L p` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `rectangular_master_univ_identity_holds` | `Blocks.BlockMomentFree S` | Gates must ignore the moment inputs; general feedback programs need not. |
| `rectangular_master_univ_identity_holds` | `Blocks.BlockPolySmooth S` | Generic gates need not have the indicated derivatives or smoothness. |
| `rectangular_master_univ_identity_holds` | `S : Blocks.Spec D` | Used block spec. hD is dimension positivity; hO and hI require fit in D; lab_inj excludes aliasing of active blocks. |
| `rectangular_relu_backprop_identity_holds` | `ε > 0` ×2 | Tolerance in an unfolded rate or convergence definition, not a claim-local binder. |
| `rectangular_transpose_limit_identity_holds` | `Filter.Tendsto m Filter.atTop Filter.atTop` | Divergence of the scaling schedule is not automatic. |
| `rectangular_transpose_limit_identity_holds` | `Filter.Tendsto (fun k => ↑(n k) / ↑(m k)) Filter.atTop (nhds ρ)` | The class or aspect ratios must have the stated limits. |
| `rms_norm_layer_norm_real_ratios_identity_holds` | `∀ (c : Bool), 0 < ρ c` | Strictly positive limiting ratios exclude vanishing relative widths. |
| `rms_norm_layer_norm_real_ratios_identity_holds` | `Filter.Tendsto ν Filter.atTop Filter.atTop` | Divergence of the scaling schedule is not automatic. |
| `rms_norm_layer_norm_real_ratios_identity_holds` | `∀ (c : Bool), Filter.Tendsto (fun m => ↑(n m c) / ↑(ν m)) Filter.atTop (nhds (ρ c))` | The class or aspect ratios must have the stated limits. |
| `rms_norm_layer_norm_real_ratios_identity_holds` | `ε > 0` ×2 | Tolerance in an unfolded rate or convergence definition, not a claim-local binder. |
| `stacked_relu_backprop_identity_holds` | `ε > 0` ×2 | Tolerance in an unfolded rate or convergence definition, not a claim-local binder. |
| `uniform_tight_empirical_abs_power_identity_holds` | `∀ (ρ : C → ℝ), (∀ (c : C), 1 ≤ ρ c ∧ ρ c ≤ R) → (∃ c, ρ c = 1) → ∃ r L p, VardimReal.LocalFeedbackPLProgram S T (S.alpha ρ) r L p` | Requires local joint pseudo-Lipschitz bounds on gates and moments on a positive-radius box. |
| `uniform_tight_empirical_abs_power_identity_holds` | `δ : ENNReal` | Used extended nonnegative real threshold, not a proof binder. |
| `vardim_as_balanced_profiles_identity_holds` | `VardimReal.PLProgram S T L p` | Requires moment-free inputs, nonnegative constant and global gate regularity. |
| `vardim_as_balanced_profiles_identity_holds` | `S.Forward T` | Excludes transposed uses, allowed in the general program. |
| `vardim_as_balanced_profiles_identity_holds` | `Limits.PseudoLipschitz ψ Lψ pψ` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `vardim_as_balanced_profiles_identity_holds` | `∀ (n : { n // VardimReal.Balanced n R ↑(VardimReal.minDim n) }), MeasureTheory.Measure.map (W n) μ = VardimReal.law S ↑n` | Specifies the marginal law of each draw; measurability alone does not give that law. |
| `vardim_as_balanced_profiles_identity_holds` | `W : (n : { n // VardimReal.Balanced n R ↑(VardimReal.minDim n) }) → Ω → VardimReal.WIdx S ↑n → ℝ` | Used draws with dependent finite coordinate or restricted profile domains (bundle@-). |
| `vardim_as_of_summable_identity_holds` | `VardimReal.PLProgram S T L p` | Requires moment-free inputs, nonnegative constant and global gate regularity. |
| `vardim_as_of_summable_identity_holds` | `S.Forward T` | Excludes transposed uses, allowed in the general program. |
| `vardim_as_of_summable_identity_holds` | `Limits.PseudoLipschitz ψ Lψ pψ` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `vardim_as_of_summable_identity_holds` | `∑' (m : ℕ), (↑(VardimReal.minDim (n m)))⁻¹ ^ s ≠ ⊤` | Inverse-power summability is an extra growth condition on the width schedule. |
| `vardim_as_of_summable_identity_holds` | `∀ (m : ℕ), MeasureTheory.Measure.map (W m) μ = VardimReal.law S (n m)` | Specifies the marginal law of each draw; measurability alone does not give that law. |
| `vardim_as_of_summable_identity_holds` | `W : (m : ℕ) → Ω → VardimReal.WIdx S (n m) → ℝ` | Used draws with dependent finite coordinate or restricted profile domains (bundle@-). |
| `vardim_balanced_as_of_summable_identity_holds` | `VardimReal.PLProgram S T L p` | Requires moment-free inputs, nonnegative constant and global gate regularity. |
| `vardim_balanced_as_of_summable_identity_holds` | `Limits.PseudoLipschitz ψ Lψ pψ` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `vardim_balanced_as_of_summable_identity_holds` | `∀ (m : ℕ), VardimReal.Balanced (n m) R ↑(VardimReal.minDim (n m))` | The whole schedule must stay in the specified width-ratio box. |
| `vardim_balanced_as_of_summable_identity_holds` | `∑' (m : ℕ), (↑(VardimReal.minDim (n m)))⁻¹ ^ s ≠ ⊤` | Inverse-power summability is an extra growth condition on the width schedule. |
| `vardim_balanced_as_of_summable_identity_holds` | `∀ (m : ℕ), MeasureTheory.Measure.map (W m) μ = VardimReal.law S (n m)` | Specifies the marginal law of each draw; measurability alone does not give that law. |
| `vardim_balanced_as_of_summable_identity_holds` | `W : (m : ℕ) → Ω → VardimReal.WIdx S (n m) → ℝ` | Used draws with dependent finite coordinate or restricted profile domains (bundle@-). |
| `vardim_balanced_complete_identity_holds` | `VardimReal.PLProgram S T L p` | Requires moment-free inputs, nonnegative constant and global gate regularity. |
| `vardim_balanced_complete_identity_holds` | `Limits.PseudoLipschitz ψ Lψ pψ` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `vardim_balanced_complete_identity_holds` | `∀ (m : ℕ), VardimReal.Balanced (n m) R ↑(VardimReal.minDim (n m))` | The whole schedule must stay in the specified width-ratio box. |
| `vardim_balanced_complete_identity_holds` | `∑' (m : ℕ), (↑(VardimReal.minDim (n m)))⁻¹ ^ s ≠ ⊤` | Inverse-power summability is an extra growth condition on the width schedule. |
| `vardim_balanced_rate_identity_holds` | `VardimReal.PLProgram S T L p` | Requires moment-free inputs, nonnegative constant and global gate regularity. |
| `vardim_balanced_rate_identity_holds` | `Limits.PseudoLipschitz ψ Lψ pψ` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `vardim_borel_as_of_summable_identity_holds` | `∀ k < T, ∀ (μ μ' u : Fin k → ℝ), S.φ k μ u = S.φ k μ' u` ×2 | Gates must ignore the moment inputs; general feedback programs need not. |
| `vardim_borel_as_of_summable_identity_holds` | `S.Forward T` ×2 | Excludes transposed uses, allowed in the general program. |
| `vardim_borel_as_of_summable_identity_holds` | `∀ k < T, Programs.Measurable.PolyBounded fun u => S.σ k * S.φ k 0 u`; `Programs.Measurable.PolyBounded ψ`; `∀ k < T, Programs.Measurable.Controlled fun u => S.σ k * S.φ k 0 u`; `Programs.Measurable.Controlled ψ` | Boundedness or a specified growth envelope is not guaranteed for arbitrary gates, moments or tests. |
| `vardim_borel_as_of_summable_identity_holds` | `∑' (m : ℕ), (↑(VardimReal.minDim (n m)))⁻¹ ^ s ≠ ⊤` ×2 | Inverse-power summability is an extra growth condition on the width schedule. |
| `vardim_borel_as_of_summable_identity_holds` | `∀ (m : ℕ), MeasureTheory.Measure.map (W m) μ = VardimReal.law S (n m)` ×2 | Specifies the marginal law of each draw; measurability alone does not give that law. |
| `vardim_borel_as_of_summable_identity_holds` | `W : (m : ℕ) → Ω → VardimReal.WIdx S (n m) → ℝ` ×2 | Used draws with dependent finite coordinate or restricted profile domains (bundle@-). |
| `vardim_borel_balanced_as_of_summable_identity_holds` | `∀ k < T, ∀ (μ μ' u : Fin k → ℝ), S.φ k μ u = S.φ k μ' u` | Gates must ignore the moment inputs; general feedback programs need not. |
| `vardim_borel_balanced_as_of_summable_identity_holds` | `∀ k < T, Programs.Measurable.PolyBounded fun u => S.σ k * S.φ k 0 u`; `Programs.Measurable.PolyBounded ψ` | Boundedness or a specified growth envelope is not guaranteed for arbitrary gates, moments or tests. |
| `vardim_borel_balanced_as_of_summable_identity_holds` | `∀ (m : ℕ), VardimReal.Balanced (n m) R ↑(VardimReal.minDim (n m))` | The whole schedule must stay in the specified width-ratio box. |
| `vardim_borel_balanced_as_of_summable_identity_holds` | `∑' (m : ℕ), (↑(VardimReal.minDim (n m)))⁻¹ ^ s ≠ ⊤` | Inverse-power summability is an extra growth condition on the width schedule. |
| `vardim_borel_balanced_as_of_summable_identity_holds` | `∀ (m : ℕ), MeasureTheory.Measure.map (W m) μ = VardimReal.law S (n m)` | Specifies the marginal law of each draw; measurability alone does not give that law. |
| `vardim_borel_balanced_as_of_summable_identity_holds` | `W : (m : ℕ) → Ω → VardimReal.WIdx S (n m) → ℝ` | Used draws with dependent finite coordinate or restricted profile domains (bundle@-). |
| `vardim_borel_balanced_rate_identity_holds` | `∀ k < T, ∀ (μ μ' u : Fin k → ℝ), S.φ k μ u = S.φ k μ' u` | Gates must ignore the moment inputs; general feedback programs need not. |
| `vardim_borel_balanced_rate_identity_holds` | `∀ k < T, Programs.Measurable.PolyBounded fun u => S.σ k * S.φ k 0 u`; `Programs.Measurable.PolyBounded ψ` | Boundedness or a specified growth envelope is not guaranteed for arbitrary gates, moments or tests. |
| `vardim_borel_forward_rate_identity_holds` | `∀ k < T, ∀ (μ μ' u : Fin k → ℝ), S.φ k μ u = S.φ k μ' u` ×2 | Gates must ignore the moment inputs; general feedback programs need not. |
| `vardim_borel_forward_rate_identity_holds` | `S.Forward T` ×2 | Excludes transposed uses, allowed in the general program. |
| `vardim_borel_forward_rate_identity_holds` | `∀ k < T, Programs.Measurable.PolyBounded fun u => S.σ k * S.φ k 0 u`; `Programs.Measurable.PolyBounded ψ`; `∀ k < T, Programs.Measurable.Controlled fun u => S.σ k * S.φ k 0 u`; `Programs.Measurable.Controlled ψ` | Boundedness or a specified growth envelope is not guaranteed for arbitrary gates, moments or tests. |
| `vardim_borel_gaussian_as_of_summable_identity_holds` | `S.Forward T` ×2 | Excludes transposed uses, allowed in the general program. |
| `vardim_borel_gaussian_as_of_summable_identity_holds` | `∀ k < T, Programs.Measurable.PolyBounded fun u => S.σ k * φ k u`; `Programs.Measurable.PolyBounded ψ`; `∀ k < T, Programs.Measurable.Controlled fun u => S.σ k * φ k u`; `Programs.Measurable.Controlled ψ` | Boundedness or a specified growth envelope is not guaranteed for arbitrary gates, moments or tests. |
| `vardim_borel_gaussian_as_of_summable_identity_holds` | `∑' (m : ℕ), (↑(VardimReal.minDim (n m)))⁻¹ ^ s ≠ ⊤` ×2 | Inverse-power summability is an extra growth condition on the width schedule. |
| `vardim_borel_gaussian_as_of_summable_identity_holds` | `∀ (m : ℕ), MeasureTheory.Measure.map (q m) μ = I.inputLaw S (n m)` ×2 | Specifies the marginal law of each draw; measurability alone does not give that law. |
| `vardim_borel_gaussian_as_of_summable_identity_holds` | `q : (m : ℕ) → Ω → I.Rows (n m) × (VardimReal.WIdx S (n m) → ℝ)` ×2 | Used draws with dependent finite coordinate or restricted profile domains (bundle@-). |
| `vardim_borel_gaussian_forward_rate_identity_holds` | `S.Forward T` ×2 | Excludes transposed uses, allowed in the general program. |
| `vardim_borel_gaussian_forward_rate_identity_holds` | `∀ k < T, Programs.Measurable.PolyBounded fun u => S.σ k * φ k u`; `∀ k < T, Programs.Measurable.Controlled fun u => S.σ k * φ k u` | Boundedness or a specified growth envelope is not guaranteed for arbitrary gates, moments or tests. |
| `vardim_borel_gaussian_witness_identity_holds` | `k < 1` | Index inside an unfolded continuity or forward predicate; no local binder. |
| `vardim_borel_gaussian_witness_identity_holds` | `∀ (m : ℕ), MeasureTheory.Measure.map (q m) μ = VardimRate.gaussStepInputs.inputLaw VardimRate.gaussStepSpec ((fun m c => if c = true then (m + 1) ^ 2 else m + 1) m)` | Specifies the marginal law of each draw; measurability alone does not give that law. |
| `vardim_borel_gaussian_witness_identity_holds` | `q : (m : ℕ) → Ω → VardimRate.gaussStepInputs.Rows ((fun m c => if c = true then (m + 1) ^ 2 else m + 1) m) × (VardimReal.WIdx VardimRate.gaussStepSpec ((fun m c => if c = true then (m + 1) ^ 2 else m + 1) m) → ℝ)` | Used draws with dependent finite coordinate or restricted profile domains (bundle@-). |
| `vardim_borel_local_rate_identity_holds` | `∀ k < T, ∀ (μ μ' u : Fin k → ℝ), S.φ k μ u = S.φ k μ' u` | Gates must ignore the moment inputs; general feedback programs need not. |
| `vardim_borel_local_rate_identity_holds` | `∀ k < T, Programs.Measurable.PolyBounded fun u => S.σ k * S.φ k 0 u`; `Programs.Measurable.PolyBounded ψ` | Boundedness or a specified growth envelope is not guaranteed for arbitrary gates, moments or tests. |
| `vardim_borel_local_rate_identity_holds` | `∀ (b : C), 0 < ρ b` | Strictly positive limiting ratios exclude vanishing relative widths. |
| `vardim_borel_ratio_tendsto_identity_holds` | `∀ k < T, ∀ (μ μ' u : Fin k → ℝ), S.φ k μ u = S.φ k μ' u` | Gates must ignore the moment inputs; general feedback programs need not. |
| `vardim_borel_ratio_tendsto_identity_holds` | `∀ k < T, Programs.Measurable.PolyBounded fun u => S.σ k * S.φ k 0 u`; `Programs.Measurable.PolyBounded ψ` | Boundedness or a specified growth envelope is not guaranteed for arbitrary gates, moments or tests. |
| `vardim_borel_ratio_tendsto_identity_holds` | `∀ (b : C), 0 < ρ b` | Strictly positive limiting ratios exclude vanishing relative widths. |
| `vardim_borel_ratio_tendsto_identity_holds` | `∀ (b : C), Filter.Tendsto (fun m => ↑(n m b) / w m) Filter.atTop (nhds (ρ b))` | The class or aspect ratios must have the stated limits. |
| `vardim_borel_ratio_tendsto_identity_holds` | `Filter.Tendsto w Filter.atTop Filter.atTop` | Divergence of the scaling schedule is not automatic. |
| `vardim_borel_ratio_tendsto_identity_holds` | `ε > 0` | Tolerance in an unfolded rate or convergence definition, not a claim-local binder. |
| `vardim_borel_ratio_tendsto_identity_holds` | `∑' (m : ℕ), (ENNReal.ofReal (w m))⁻¹ ^ s ≠ ⊤` | Inverse-power summability is an extra growth condition on the width schedule. |
| `vardim_borel_ratio_tendsto_identity_holds` | `∀ (m : ℕ), MeasureTheory.Measure.map (W m) μ = VardimReal.law S (n m)` | Specifies the marginal law of each draw; measurability alone does not give that law. |
| `vardim_borel_ratio_tendsto_identity_holds` | `W : (m : ℕ) → Ω → VardimReal.WIdx S (n m) → ℝ` | Used draws with dependent finite coordinate or restricted profile domains (bundle@-). |
| `vardim_borel_reallimit_continuous_identity_holds` | `∀ k < T, ∀ (μ μ' u : Fin k → ℝ), S.φ k μ u = S.φ k μ' u` | Gates must ignore the moment inputs; general feedback programs need not. |
| `vardim_borel_reallimit_continuous_identity_holds` | `∀ k < T, Programs.Measurable.PolyBounded fun u => S.σ k * S.φ k 0 u`; `Programs.Measurable.PolyBounded ψ` | Boundedness or a specified growth envelope is not guaranteed for arbitrary gates, moments or tests. |
| `vardim_borel_step_witness_identity_holds` | `k < 2` | Index inside an unfolded continuity or forward predicate; no local binder. |
| `vardim_borel_step_witness_identity_holds` | `∀ (m : ℕ), MeasureTheory.Measure.map (W m) μ = VardimReal.law VardimRate.stepSpec ((fun m c => if c = true then (m + 1) ^ 2 else m + 1) m)` | Specifies the marginal law of each draw; measurability alone does not give that law. |
| `vardim_borel_step_witness_identity_holds` | `W : (m : ℕ) → Ω → VardimReal.WIdx VardimRate.stepSpec ((fun m c => if c = true then (m + 1) ^ 2 else m + 1) m) → ℝ` | Used draws with dependent finite coordinate or restricted profile domains (bundle@-). |
| `vardim_borel_witness_identity_holds` | `∀ (b : Bool), 0 < ρ b` | Strictly positive limiting ratios exclude vanishing relative widths. |
| `vardim_companion_identify_identity_holds` | `∀ (m : Fin M), 0 < σ m` | An arbitrary scale need not be positive or nonzero. |
| `vardim_companion_identify_identity_holds` | `P.scalarRegular (BorelFeedback.VarDim.sourceScales P σ) K ∧ P.integrands (fun k g => Measurable g ∧ Programs.Measurable.PolyBounded fun u => g (u, (P.pop (BorelFeedback.VarDim.sourceScales P σ) k).θ)) K` | Scalar continuity and polynomial growth of the frozen integrands are not automatic. |
| `vardim_companion_identify_identity_holds` | `P : BorelFeedback.VarDim.Program C M L` | Used program bundle. ordered requires monotone scalar times (inherited in VarDim); not a law of arbitrary schedules. |
| `vardim_complete_of_summable_identity_holds` | `VardimReal.PLProgram S T L p` | Requires moment-free inputs, nonnegative constant and global gate regularity. |
| `vardim_complete_of_summable_identity_holds` | `S.Forward T` | Excludes transposed uses, allowed in the general program. |
| `vardim_complete_of_summable_identity_holds` | `Limits.PseudoLipschitz ψ Lψ pψ` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `vardim_complete_of_summable_identity_holds` | `∑' (m : ℕ), (↑(VardimReal.minDim (n m)))⁻¹ ^ s ≠ ⊤` | Inverse-power summability is an extra growth condition on the width schedule. |
| `vardim_controlled_as_poly_profiles_identity_holds` | `∀ k < T, ∀ (μ μ' u : Fin k → ℝ), S.φ k μ u = S.φ k μ' u` | Gates must ignore the moment inputs; general feedback programs need not. |
| `vardim_controlled_as_poly_profiles_identity_holds` | `S.Forward T` | Excludes transposed uses, allowed in the general program. |
| `vardim_controlled_as_poly_profiles_identity_holds` | `∀ k < T, Programs.Measurable.Controlled fun u => S.σ k * S.φ k 0 u`; `Programs.Measurable.Controlled ψ` | Boundedness or a specified growth envelope is not guaranteed for arbitrary gates, moments or tests. |
| `vardim_controlled_as_poly_profiles_identity_holds` | `∀ (n : { n // 0 < VardimReal.minDim n ∧ ∀ (b : C), n b ≤ VardimReal.minDim n ^ D }), MeasureTheory.Measure.map (W n) μ = VardimReal.law S ↑n` | Specifies the marginal law of each draw; measurability alone does not give that law. |
| `vardim_controlled_as_poly_profiles_identity_holds` | `W : (n : { n // 0 < VardimReal.minDim n ∧ ∀ (b : C), n b ≤ VardimReal.minDim n ^ D }) → Ω → VardimReal.WIdx S ↑n → ℝ` | Used draws with dependent finite coordinate or restricted profile domains (bundle@-). |
| `vardim_counterexample_6b_identity_holds` | `2 < q` | The spike counterexample requires a strictly superquadratic exponent. |
| `vardim_feedback_as_balanced_profiles_identity_holds` | `VardimReal.FeedbackPLProgram S T L p` | Requires joint regularity bounds on gates and moments with nonnegative constant. |
| `vardim_feedback_as_balanced_profiles_identity_holds` | `Limits.PseudoLipschitz f Lf pf` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `vardim_feedback_as_balanced_profiles_identity_holds` | `∀ (n : { n // VardimReal.Balanced n R ↑(VardimReal.minDim n) }), MeasureTheory.Measure.map (W n) μ = VardimReal.law S ↑n` | Specifies the marginal law of each draw; measurability alone does not give that law. |
| `vardim_feedback_as_balanced_profiles_identity_holds` | `W : (n : { n // VardimReal.Balanced n R ↑(VardimReal.minDim n) }) → Ω → VardimReal.WIdx S ↑n → ℝ` | Used draws with dependent finite coordinate or restricted profile domains (bundle@-). |
| `vardim_feedback_as_of_ratio_identity_holds` | `VardimReal.FeedbackPLProgram S T L p` | Requires joint regularity bounds on gates and moments with nonnegative constant. |
| `vardim_feedback_as_of_ratio_identity_holds` | `Limits.PseudoLipschitz f Lf pf` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `vardim_feedback_as_of_ratio_identity_holds` | `∀ (c : C), 0 < ρ c` | Strictly positive limiting ratios exclude vanishing relative widths. |
| `vardim_feedback_as_of_ratio_identity_holds` | `∀ (c : C), Filter.Tendsto (fun m => ↑(n m c) / w m) Filter.atTop (nhds (ρ c))` | The class or aspect ratios must have the stated limits. |
| `vardim_feedback_as_of_ratio_identity_holds` | `∑' (m : ℕ), (ENNReal.ofReal (w m))⁻¹ ^ s ≠ ⊤` | Inverse-power summability is an extra growth condition on the width schedule. |
| `vardim_feedback_as_of_ratio_identity_holds` | `∀ (m : ℕ), MeasureTheory.Measure.map (W m) μ = VardimReal.law S (n m)` | Specifies the marginal law of each draw; measurability alone does not give that law. |
| `vardim_feedback_as_of_ratio_identity_holds` | `W : (m : ℕ) → Ω → VardimReal.WIdx S (n m) → ℝ` | Used draws with dependent finite coordinate or restricted profile domains (bundle@-). |
| `vardim_feedback_as_of_summable_identity_holds` | `VardimReal.FeedbackPLProgram S T L p` | Requires joint regularity bounds on gates and moments with nonnegative constant. |
| `vardim_feedback_as_of_summable_identity_holds` | `Limits.PseudoLipschitz f Lf pf` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `vardim_feedback_as_of_summable_identity_holds` | `∀ (m : ℕ), VardimReal.Balanced (n m) R ↑(VardimReal.minDim (n m))` | The whole schedule must stay in the specified width-ratio box. |
| `vardim_feedback_as_of_summable_identity_holds` | `∑' (m : ℕ), (↑(VardimReal.minDim (n m)))⁻¹ ^ s ≠ ⊤` | Inverse-power summability is an extra growth condition on the width schedule. |
| `vardim_feedback_as_of_summable_identity_holds` | `∀ (m : ℕ), MeasureTheory.Measure.map (W m) μ = VardimReal.law S (n m)` | Specifies the marginal law of each draw; measurability alone does not give that law. |
| `vardim_feedback_as_of_summable_identity_holds` | `W : (m : ℕ) → Ω → VardimReal.WIdx S (n m) → ℝ` | Used draws with dependent finite coordinate or restricted profile domains (bundle@-). |
| `vardim_feedback_balanced_rate_identity_holds` | `VardimReal.FeedbackPLProgram S T L p` | Requires joint regularity bounds on gates and moments with nonnegative constant. |
| `vardim_feedback_balanced_rate_identity_holds` | `Limits.PseudoLipschitz f Lf pf` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `vardim_feedback_balanced_witness_identity_holds` | `∀ (m : ℕ), MeasureTheory.Measure.map (W m) μ = VardimReal.law VardimReal.feedbackSpec (VardimReal.altWidths m)` | Specifies the marginal law of each draw; measurability alone does not give that law. |
| `vardim_feedback_balanced_witness_identity_holds` | `W : (m : ℕ) → Ω → VardimReal.WIdx VardimReal.feedbackSpec (VardimReal.altWidths m) → ℝ` | Used draws with dependent finite coordinate or restricted profile domains (bundle@-). |
| `vardim_feedback_forward_rate_identity_holds` | `VardimReal.FeedbackPLProgram S T L p` | Requires joint regularity bounds on gates and moments with nonnegative constant. |
| `vardim_feedback_forward_rate_identity_holds` | `S.Forward T` | Excludes transposed uses, allowed in the general program. |
| `vardim_feedback_forward_rate_identity_holds` | `Limits.PseudoLipschitz f Lf pf` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `vardim_feedback_forward_rate_identity_holds` | `∀ (b : C), 0 < ρ b` | Strictly positive limiting ratios exclude vanishing relative widths. |
| `vardim_feedback_initial_as_balanced_profiles_identity_holds` | `VardimReal.FeedbackPLProgram E.body T L p` | Requires joint regularity bounds on gates and moments with nonnegative constant. |
| `vardim_feedback_initial_as_balanced_profiles_identity_holds` | `VardimReal.JointRowPL f` | Pseudo-Lipschitz control is not guaranteed for arbitrary gates, moments or observables. |
| `vardim_feedback_initial_as_balanced_profiles_identity_holds` | `∀ (n : { n // VardimReal.Balanced n R ↑(VardimReal.minDim n) }), MeasureTheory.Measure.map (q n) Pr = E.sampleLaw ↑n` | Specifies the marginal law of each draw; measurability alone does not give that law. |
| `vardim_feedback_initial_as_balanced_profiles_identity_holds` | `E : VardimReal.ClassSeeds S D T` | Used seed bundle: prefix_le, source_eq, target_eq, forward, distinct, reserved enforce fresh square seed slots; psd restricts the covariance. |
| `vardim_feedback_initial_as_balanced_profiles_identity_holds` | `q : (n : { n // VardimReal.Balanced n R ↑(VardimReal.minDim n) }) → Ω → E.Sample ↑n` | Used seed and weight draws; Sample indexes weights outside the reserved prefix. |
| `vardim_feedback_initial_as_of_ratio_identity_holds` | `VardimReal.FeedbackPLProgram E.body T L p` | Requires joint regularity bounds on gates and moments with nonnegative constant. |
| `vardim_feedback_initial_as_of_ratio_identity_holds` | `∀ (c : C), 0 < ρ c` | Strictly positive limiting ratios exclude vanishing relative widths. |
| `vardim_feedback_initial_as_of_ratio_identity_holds` | `∀ (c : C), Filter.Tendsto (fun m => ↑(n m c) / w m) Filter.atTop (nhds (ρ c))` | The class or aspect ratios must have the stated limits. |
| `vardim_feedback_initial_as_of_ratio_identity_holds` | `∑' (m : ℕ), (ENNReal.ofReal (w m))⁻¹ ^ s ≠ ⊤` | Inverse-power summability is an extra growth condition on the width schedule. |
| `vardim_feedback_initial_as_of_ratio_identity_holds` | `∀ (m : ℕ), MeasureTheory.Measure.map (q m) Pr = E.sampleLaw (n m)` | Specifies the marginal law of each draw; measurability alone does not give that law. |
| `vardim_feedback_initial_as_of_ratio_identity_holds` | `E : VardimReal.ClassSeeds S D T` | Used seed bundle: prefix_le, source_eq, target_eq, forward, distinct, reserved enforce fresh square seed slots; psd restricts the covariance. |
| `vardim_feedback_initial_as_of_ratio_identity_holds` | `q : (m : ℕ) → Ω → E.Sample (n m)` | Used seed and weight draws; Sample indexes weights outside the reserved prefix. |
