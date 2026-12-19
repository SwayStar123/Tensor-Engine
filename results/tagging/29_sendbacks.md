# Batches 29 and 30 — untagged hypotheses

Batch 29: 172 of 254 remain. Batch 30: 243 of 329 remain. None are in shipped-read claims in the brief.
In particular, Gaussian seed laws do not certify numerical thresholds or reach bounds; the sequential claims
do not list the single-look premises. The width, regularity and attainment conditions below are not automatic.

Each row is one remaining ledger count, including binders exposed only by unfolding definitions. Names omit the common `TensorEngine.` namespace. Repetitions are distinct occurrences.

## 29 · Vardim

Theorem | Hypothesis | Why
--- | --- | ---
`vardim_feedback_initial_as_of_summable_identity_holds` | `TensorEngine.VardimReal.FeedbackPLProgram E.body T L p` | Joint feedback regularity (L_nonneg, input_pl, moment_pl) not guaranteed.
`vardim_feedback_initial_as_of_summable_identity_holds` | `∀ (m : ℕ), TensorEngine.VardimReal.Balanced (n m) R ↑(TensorEngine.VardimReal.minDim (n m))` | No declared profile bounds (one_le, R_one_le, lower, upper); widths can grow at different rates.
`vardim_feedback_initial_as_of_summable_identity_holds` | `∑' (m : ℕ), (↑(TensorEngine.VardimReal.minDim (n m)))⁻¹ ^ s ≠ ⊤` | Summability of inverse minimum widths limits the schedule.
`vardim_feedback_initial_as_of_summable_identity_holds` | `∀ (m : ℕ), MeasureTheory.Measure.map (q m) Pr = E.sampleLaw (n m)` | The specified marginal law is not a declared premise.
`vardim_feedback_initial_as_of_summable_identity_holds` | `bundle · E : TensorEngine.VardimReal.ClassSeeds S D T` | Used seed bundle: prefix_le, source_eq, target_eq, forward, distinct, reserved, psd.
`vardim_feedback_initial_as_of_summable_identity_holds` | `bundle · q : (m : ℕ) → Ω → E.Sample (n m)` | Used sample family; Weight excludes all reserved matrices via its subtype.
`vardim_feedback_initial_balanced_rate_identity_holds` | `TensorEngine.VardimReal.FeedbackPLProgram E.body T L p` | Joint feedback regularity (L_nonneg, input_pl, moment_pl) not guaranteed.
`vardim_feedback_initial_balanced_rate_identity_holds` | `TensorEngine.VardimReal.JointRowPL f` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`vardim_feedback_initial_balanced_rate_identity_holds` | `bundle · E : TensorEngine.VardimReal.ClassSeeds S D T` | Used seed bundle: prefix_le, source_eq, target_eq, forward, distinct, reserved, psd.
`vardim_feedback_initial_bplike_law_identity_holds` | `TensorEngine.VardimReal.FeedbackPLProgram E.body T L p` | Joint feedback regularity (L_nonneg, input_pl, moment_pl) not guaranteed.
`vardim_feedback_initial_bplike_law_identity_holds` | `∀ (c : C), 0 < ρ c` | Strictly positive width ratios exclude vanishing classes; no premise states this.
`vardim_feedback_initial_bplike_law_identity_holds` | `E.BPLike rd` | Parity, centering and covariance restrictions lack a premise.
`vardim_feedback_initial_bplike_law_identity_holds` | `TensorEngine.VardimReal.JointRowPL f` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`vardim_feedback_initial_bplike_law_identity_holds` | `bundle · E : TensorEngine.VardimReal.ClassSeeds S D T` | Used seed bundle: prefix_le, source_eq, target_eq, forward, distinct, reserved, psd.
`vardim_forward_rate_identity_holds` | `P : TensorEngine.VardimReal.PLProgram S T L p` | Moment-free PL hypothesis (L_nonneg, momentFree, pl) not guaranteed.
`vardim_forward_rate_identity_holds` | `hf : S.Forward T` | Forbids transpose instructions; no forward-only check or premise here.
`vardim_forward_rate_identity_holds` | `hψ : TensorEngine.Limits.PseudoLipschitz ψ Lψ pψ` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`vardim_gaussian_as_of_summable_identity_holds` | `hf : S.Forward T` | Forbids transpose instructions; no forward-only check or premise here.
`vardim_gaussian_as_of_summable_identity_holds` | `hφ : ∀ k < T, ∃ L p, TensorEngine.Limits.PseudoLipschitz (fun u => S.σ k * φ k u) L p` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`vardim_gaussian_as_of_summable_identity_holds` | `hψ : TensorEngine.Limits.PseudoLipschitz ψ Lψ pψ` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`vardim_gaussian_as_of_summable_identity_holds` | `hs : ∑' (m : ℕ), (↑(TensorEngine.VardimReal.minDim (n m)))⁻¹ ^ s ≠ ⊤` | Summability of inverse minimum widths limits the schedule.
`vardim_gaussian_as_of_summable_identity_holds` | `hlaw : ∀ (m : ℕ), MeasureTheory.Measure.map (q m) μ = I.inputLaw S (n m)` | The specified marginal law is not a declared premise.
`vardim_gaussian_as_of_summable_identity_holds` | `bundle@- · q : (m : ℕ) → Ω → I.Rows (n m) × (TensorEngine.VardimReal.WIdx S (n m) → ℝ)` | Used data binder (bundle@-) over restricted indices; no separate proof binder.
`vardim_gaussian_forward_rate_identity_holds` | `hf : S.Forward T` | Forbids transpose instructions; no forward-only check or premise here.
`vardim_gaussian_forward_rate_identity_holds` | `hφ : ∀ k < T, ∃ L p, TensorEngine.Limits.PseudoLipschitz (fun u => S.σ k * φ k u) L p` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`vardim_gaussian_forward_rate_identity_holds` | `hψ : TensorEngine.Limits.PseudoLipschitz ψ Lψ pψ` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`vardim_gaussian_shared_innovations_as_identity_holds` | `hf : S.Forward T` | Forbids transpose instructions; no forward-only check or premise here.
`vardim_gaussian_shared_innovations_as_identity_holds` | `hφ : ∀ k < T, ∃ L p, TensorEngine.Limits.PseudoLipschitz (fun u => S.σ k * φ k u) L p` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`vardim_gaussian_shared_innovations_as_identity_holds` | `∃ Lψ pψ, TensorEngine.Limits.PseudoLipschitz ψ Lψ pψ` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`vardim_shared_feedback_as_identity_holds` | `P : TensorEngine.VardimReal.FeedbackPLProgram S T L p` | Joint feedback regularity (L_nonneg, input_pl, moment_pl) not guaranteed.
`vardim_shared_feedback_as_identity_holds` | `hf : S.Forward T` | Forbids transpose instructions; no forward-only check or premise here.
`vardim_shared_feedback_as_identity_holds` | `bundle@- · W : TensorEngine.VardimReal.WIdx S n → ℝ` | Used data binder (bundle@-) over restricted indices; no separate proof binder.
`vardim_shared_feedback_witness_identity_holds` | `k < 3` | Index bound inside the unfolded Forward predicate, not a local binder.
`vardim_shared_innovations_as_identity_holds` | `P : TensorEngine.VardimReal.Forward.MeasProgram S T` | Bundles momentFree with measurable; execution alone does not ensure the former.
`vardim_shared_innovations_as_identity_holds` | `hf : S.Forward T` | Forbids transpose instructions; no forward-only check or premise here.
`vardim_shared_innovations_as_identity_holds` | `hφ : ∀ k < T, TensorEngine.Programs.Measurable.Controlled fun u => S.σ k * S.φ k 0 u` | Growth control is not guaranteed for arbitrary executed maps.
`vardim_shared_innovations_as_identity_holds` | `hφc : ∀ k < T, ∀ᵐ (ξ : Fin k → ℝ) ∂TensorEngine.Programs.stdPi k, ContinuousAt (fun u => S.rowInput u k) (TensorEngine.Programs.mv (TensorEngine.VardimReal.Forward.refFactor S T k) ξ)` | Continuity on almost every limiting row is not guaranteed for discontinuous maps.
`vardim_shared_innovations_rate_identity_holds` | `P : TensorEngine.VardimReal.Forward.MeasProgram S T` | Bundles momentFree with measurable; execution alone does not ensure the former.
`vardim_shared_innovations_rate_identity_holds` | `hf : S.Forward T` | Forbids transpose instructions; no forward-only check or premise here.
`vardim_shared_innovations_rate_identity_holds` | `hφ : ∀ k < T, TensorEngine.Programs.Measurable.Controlled fun u => S.σ k * S.φ k 0 u` | Growth control is not guaranteed for arbitrary executed maps.
`vardim_shared_innovations_rate_identity_holds` | `hφc : ∀ k < T, ∀ᵐ (ξ : Fin k → ℝ) ∂TensorEngine.Programs.stdPi k, ContinuousAt (fun u => S.rowInput u k) (TensorEngine.Programs.mv (TensorEngine.VardimReal.Forward.refFactor S T k) ξ)` | Continuity on almost every limiting row is not guaranteed for discontinuous maps.
`vardim_shared_innovations_rate_identity_holds` | `hψ : TensorEngine.Programs.Measurable.Controlled ψ` | Growth control is not guaranteed for arbitrary executed maps.
`vardim_shared_innovations_rate_identity_holds` | `hψc : ∀ᵐ (ξ : Fin T → ℝ) ∂TensorEngine.Programs.stdPi T, ContinuousAt ψ fun t => if S.outputClass ↑t = c then TensorEngine.Programs.mv (TensorEngine.VardimReal.Forward.refFactor S T T) ξ t else 0` | Continuity on almost every limiting row is not guaranteed for discontinuous maps.
`vardim_shared_step_witness_identity_holds` | `k < 2` | Index bound inside the unfolded Forward predicate, not a local binder.
`vardim_slow_min_not_as_identity_holds` | `k < 2` | Index bound inside the unfolded Forward predicate, not a local binder.
`vardim_slow_min_not_as_identity_holds` | `∀ (c : Bool), 0 < ρ c` | Strictly positive width ratios exclude vanishing classes; no premise states this.
`vardim_stein_direct_necessity_identity_holds` | `∀ (i : Fin j), ↑i ∈ U.reads j → u i = v i` | Internal to ChainAdmissible; no binder here to rename.
`vardim_stein_direct_necessity_identity_holds` | `k < k✝ + 1` | Internal to ChainAdmissible; no binder here to rename.
`vardim_stein_direct_necessity_identity_holds` | `k < k✝ + 1` | Internal to ChainAdmissible; no binder here to rename.
`vardim_stein_direct_necessity_identity_holds` | `(TensorEngine.BorelFeedback.VarDim.chainProgram U [r, k✝]).pivot ((TensorEngine.BorelFeedback.VarDim.chainProgram U [r, k✝]).edgeScales g) k = 0` | Internal to ChainAdmissible; no binder here to rename.
`vardim_stein_direct_necessity_identity_holds` | `Filter.Tendsto (fun j => ↑(↑(n j) (U.skeleton.inputClass k)) / ↑(↑(n j) (U.skeleton.outputClass k))) Filter.atTop Filter.atTop` | Divergence of the ratio, minimum width or monomial requires a schedule hypothesis.
`vardim_stein_direct_necessity_identity_holds` | `Filter.Tendsto (fun j => TensorEngine.VardimReal.minDim ↑(n j)) Filter.atTop Filter.atTop` | Divergence of the ratio, minimum width or monomial requires a schedule hypothesis.
`vardim_stein_direct_necessity_identity_holds` | `StrictMono left` | Subsequence restriction inside CosOscillates, not a local binder.
`vardim_stein_direct_necessity_identity_holds` | `StrictMono right` | Subsequence restriction inside CosOscillates, not a local binder.
`vardim_stein_direct_necessity_identity_holds` | `bundle · U : TensorEngine.BorelFeedback.VarDim.Usage C M 0` | Used usage graph: causal (order and class agreement), skeleton.ordered.
`vardim_stein_direct_necessity_identity_holds` | `bundle · n : TensorEngine.VardimReal.Forward.PosProfile C` | Used profile data; subtype carries positive width in each class.
`vardim_stein_direct_necessity_identity_holds` | `bundle · n : ℕ → TensorEngine.VardimReal.Forward.PosProfile C` | Used profile data; subtype carries positive width in each class.
`vardim_stein_monomial_necessity_identity_holds` | `∀ (i : Fin j), ↑i ∈ U.reads j → u i = v i` | Internal to ChainAdmissible; no binder here to rename.
`vardim_stein_monomial_necessity_identity_holds` | `k < k✝ + 1` | Internal to ChainAdmissible; no binder here to rename.
`vardim_stein_monomial_necessity_identity_holds` | `k < k✝ + 1` | Internal to ChainAdmissible; no binder here to rename.
`vardim_stein_monomial_necessity_identity_holds` | `(TensorEngine.BorelFeedback.VarDim.chainProgram U (TensorEngine.BorelFeedback.VarDim.Refocusing.chain U T)).pivot ((TensorEngine.BorelFeedback.VarDim.chainProgram U (TensorEngine.BorelFeedback.VarDim.Refocusing.chain U T)).edgeScales g) k = 0` | Internal to ChainAdmissible; no binder here to rename.
`vardim_stein_monomial_necessity_identity_holds` | `Filter.Tendsto (fun j => TensorEngine.BorelFeedback.VarDim.Refocusing.monomial U T (n j)) Filter.atTop Filter.atTop` | Divergence of the ratio, minimum width or monomial requires a schedule hypothesis.
`vardim_stein_monomial_necessity_identity_holds` | `0 < TensorEngine.BorelFeedback.VarDim.Refocusing.exponent U T a` | Requires a positive net exponent; the tree need not have one for this class.
`vardim_stein_monomial_necessity_identity_holds` | `0 < TensorEngine.BorelFeedback.VarDim.Refocusing.exponent U T a` | Requires a positive net exponent; the tree need not have one for this class.
`vardim_stein_monomial_necessity_identity_holds` | `bundle · U : TensorEngine.BorelFeedback.VarDim.Usage C M 0` | Used usage graph: causal (order and class agreement), skeleton.ordered.
`vardim_stein_monomial_necessity_identity_holds` | `bundle · T : TensorEngine.BorelFeedback.VarDim.Refocusing U k r` | Used tree: root requires an opposite use; derive carries leaf/node read and opposite-use proofs.
`vardim_stein_monomial_necessity_identity_holds` | `bundle · n : TensorEngine.VardimReal.Forward.PosProfile C` | Used profile data; subtype carries positive width in each class.
`vardim_stein_monomial_necessity_identity_holds` | `bundle · n : TensorEngine.VardimReal.Forward.PosProfile C` | Used profile data; subtype carries positive width in each class.
`vardim_stein_monomial_necessity_identity_holds` | `bundle · n : ℕ → TensorEngine.VardimReal.Forward.PosProfile C` | Used profile data; subtype carries positive width in each class.
`vardim_stein_monomial_necessity_identity_holds` | `bundle@- · b : C` | Dependent index (bundle@-); no separate proof binder.
`vardim_transpose_refocus_identity_holds` | `ProbabilityTheory.IndepFun v Y P` | No premise for row independence from Y.
`vardim_transpose_refocus_identity_holds` | `MeasureTheory.Measure.map (fun ω => -v ω) P = MeasureTheory.Measure.map v P` | No premise for sign symmetry of the row law.
`vardim_transpose_refocus_identity_holds` | `16 ≤ N` | The mass estimate requires width at least 16, not just a positive traced width.
`vardim_transpose_spike_degree_identity_holds` | `dh 0 = 0` | Initial degree and recursive degree bounds constrain the supplied sequences.
`vardim_transpose_spike_degree_identity_holds` | `∀ (t : ℕ), 1 ≤ t → dg t ≤ max 1 ((refocus t).sup fun r => dh (r - 1))` | Initial degree and recursive degree bounds constrain the supplied sequences.
`vardim_transpose_spike_degree_identity_holds` | `∀ (t : ℕ), 1 ≤ t → dh t ≤ (p + 1) * (reads t).sup dg` | Initial degree and recursive degree bounds constrain the supplied sequences.

## 29 · GateLevel

Theorem | Hypothesis | Why
--- | --- | ---
`certified_rejection_level_identity_holds` | `q ≤ thr` | Threshold coverage is a separate numerical guarantee, not a seed law.
`certified_rejection_level_identity_holds` | `0 < v` | Positive amplitude scale is separate from the seed law.
`certified_rejection_level_identity_holds` | `θ ∈ PointedCone.hull ℝ G` | Null membership constrains the true mean, not implied by the seed law.
`certified_rejection_level_identity_holds` | `bundle@- · amp : Fin d` | Dependent index (bundle@-); no separate proof binder.
`decay_contrast_null_identity_holds` | `0 ≤ f1` | Sign of mean, end ratio or move factor is not the Gaussian seed assumption.
`decay_contrast_null_identity_holds` | `0 ≤ ρ` | Sign of mean, end ratio or move factor is not the Gaussian seed assumption.
`decay_contrast_null_identity_holds` | `0 ≤ κ` | Sign of mean, end ratio or move factor is not the Gaussian seed assumption.
`decay_contrast_null_identity_holds` | `0 ≤ τ` | One-sided decay null restricts the means or move, not supplied by Gaussian seeds.
`decay_contrast_null_identity_holds` | `τ ≤ κ` | One-sided decay null restricts the means or move, not supplied by Gaussian seeds.
`decay_contrast_null_identity_holds` | `fW ≤ ρ * f1` | One-sided decay null restricts the means or move, not supplied by Gaussian seeds.
`decay_contrast_null_identity_holds` | `ρ * κ ≤ c` | Outward rounding of the computed contrast is not a Gaussian law.
`decay_contrast_null_identity_holds` | `κ ≤ τ` | One-sided decay null restricts the means or move, not supplied by Gaussian seeds.
`decay_contrast_null_identity_holds` | `ρ * f1 ≤ fW` | One-sided decay null restricts the means or move, not supplied by Gaussian seeds.
`decay_contrast_null_identity_holds` | `c ≤ ρ * κ` | Outward rounding of the computed contrast is not a Gaussian law.
`drift_level_identity_holds` | `0 < {k \| a k ≠ 0}.card` | Requires at least one active contrast weight.
`drift_level_identity_holds` | `∀ (ω : Ω) (k : Fin W), min (a k * t ω k) (a k * s ω k) ≤ a k * reach ω k` | Coverage of the computed reach or joint bound is separate from the seed distribution.
`drift_level_identity_holds` | `∀ (ω : Ω), (∀ (k : Fin W), a k * mstar k ≤ a k * reach ω k) → ω ∉ J → ∑ k, a k * mstar k ≤ bound ω` | Coverage of the computed reach or joint bound is separate from the seed distribution.
`exact_law_level_identity_holds` | `q ≤ thr` | Threshold coverage is a separate numerical guarantee, not a seed law.
`polar_shift_identity_holds` | `∀ g ∈ G, c ⬝ᵥ g ≤ s * g last` | A valid polar shift requires a bound over every generator.
`projected_form_identity_holds` | `Sinv.IsSymm` | Symmetry of the supplied matrix is not checked by a declared fact.
`projected_form_identity_holds` | `∀ (v : Fin d → ℝ), 0 ≤ v ⬝ᵥ Sinv.mulVec v` | Invertibility or quadratic-form sign is not guaranteed by the stated premises.
`projected_form_identity_holds` | `0 < μ ⬝ᵥ Sinv.mulVec μ` | Invertibility or quadratic-form sign is not guaranteed by the stated premises.
`sequential_drift_level_identity_holds` | `0 < {k \| a k ≠ 0}.card` | Requires at least one active contrast weight.
`sequential_drift_level_identity_holds` | `∀ k < looks, ∀ (ω : Ω) (i : Fin W), min (a i * t k ω i) (a i * s k ω i) ≤ a i * reach k ω i` | Coverage of the computed reach or joint bound is separate from the seed distribution.
`sequential_drift_level_identity_holds` | `∀ k < looks, ∀ (ω : Ω), (∀ (i : Fin W), a i * mstar i ≤ a i * reach k ω i) → ω ∉ J k → ∑ i, a i * mstar i ≤ bound k ω` | Coverage of the computed reach or joint bound is separate from the seed distribution.
`sequential_drift_level_identity_holds` | `∀ k < looks, ∀ (i : Fin W), a i ≠ 0 → MeasureTheory.volume {ω \| a i * t k ω i < a i * mstar i} ≤ ENNReal.ofReal ((3 / 500 / 2 ^ (k + 1) + 3 / 125 / 2 ^ (k + 1)) / ↑{k \| a k ≠ 0}.card)` | Per-look error law has no declared premise on this claim.
`sequential_drift_level_identity_holds` | `∀ k < looks, ∀ (i : Fin W), a i ≠ 0 → MeasureTheory.volume {ω \| a i * s k ω i < a i * mstar i} ≤ ENNReal.ofReal (1 / 200 / 2 ^ (k + 1) / ↑{k \| a k ≠ 0}.card)` | Per-look error law has no declared premise on this claim.
`sequential_drift_level_identity_holds` | `∀ k < looks, MeasureTheory.volume (J k) ≤ ENNReal.ofReal (3 / 200 / 2 ^ (k + 1))` | Per-look error law has no declared premise on this claim.
`sequential_exact_level_identity_holds` | `0 ≤ α` | Nonnegative spending budget; no declared premise or engine check.
`sequential_exact_level_identity_holds` | `∀ k < looks, q k ≤ thr k` | Threshold coverage is a separate numerical guarantee, not a seed law.
`sequential_exact_level_identity_holds` | `∀ k < looks, MeasureTheory.volume {ω \| q k < n k * z k ω ⬝ᵥ (Sinv k ω).mulVec (z k ω)} ≤ ENNReal.ofReal (α / 2 ^ (k + 1))` | Per-look error law has no declared premise on this claim.
`sequential_rejection_level_identity_holds` | `0 ≤ α` | Nonnegative spending budget; no declared premise or engine check.
`sequential_rejection_level_identity_holds` | `0 < v` | Positive amplitude scale is separate from the seed law.
`sequential_rejection_level_identity_holds` | `θ ∈ PointedCone.hull ℝ G` | Null membership constrains the true mean, not implied by the seed law.
`sequential_rejection_level_identity_holds` | `∀ k < looks, 2 ≤ n k ∧ q k ≤ thr k` | Threshold coverage is a separate numerical guarantee, not a seed law.
`sequential_rejection_level_identity_holds` | `bundle@- · amp : Fin d` | Dependent index (bundle@-); no separate proof binder.
`sign_reach_level_identity_holds` | `∀ (j : Fin (g + 1)) (ω : Ω), ↑(count j ω) ≤ ∑ i, (A j i).indicator (fun x => 1) ω` | The count must not exceed the number of latent positives.
`sign_reach_level_identity_holds` | `∀ (j : Fin (g + 1)), (∑ r ∈ Finset.Icc (kk j) n, ↑(n.choose r)) / 2 ^ n ≤ ℓ j` | The selected threshold needs a certified binomial tail bound.
`sign_tail_domination_identity_holds` | `∀ (ω : Ω), ↑(count ω) ≤ ∑ i, (A i).indicator (fun x => 1) ω` | The count must not exceed the number of latent positives.
`spent_level_identity_holds` | `0 ≤ α` | Nonnegative spending budget; no declared premise or engine check.
`spent_level_identity_holds` | `∀ k < looks, MeasureTheory.volume (E k) ≤ ENNReal.ofReal (α / 2 ^ (k + 1))` | Per-look error law has no declared premise on this claim.
`two_cone_level_identity_holds` | `0 ≤ n` | The statistic uses a nonnegative real multiplier; no sample-count equality or check.
`two_cone_level_identity_holds` | `q ≤ thr` | Threshold coverage is a separate numerical guarantee, not a seed law.
`two_cone_level_identity_holds` | `μ ∈ K` | Null membership constrains the true mean, not implied by the seed law.
`two_cone_level_identity_holds` | `∀ (ω : Ω), (S ω).IsSymm` | Symmetry of the supplied matrix is not checked by a declared fact.
`two_cone_level_identity_holds` | `∀ (ω : Ω), (Sinv ω).IsSymm` | Symmetry of the supplied matrix is not checked by a declared fact.
`two_cone_level_identity_holds` | `∀ (ω : Ω) (v : Fin d → ℝ), 0 ≤ v ⬝ᵥ (Sinv ω).mulVec v` | Invertibility or quadratic-form sign is not guaranteed by the stated premises.
`two_cone_level_identity_holds` | `∀ (ω : Ω), S ω * Sinv ω = 1` | Invertibility or quadratic-form sign is not guaranteed by the stated premises.

## 29 · VardimZdot

Theorem | Hypothesis | Why
--- | --- | ---
`class_zdot_identification_identity_holds` | `TensorEngine.VardimReal.FeedbackPLProgram E.body T L p` | Joint feedback regularity (L_nonneg, input_pl, moment_pl) not guaranteed.
`class_zdot_identification_identity_holds` | `E.body.MomentPL T` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`class_zdot_identification_identity_holds` | `∀ (c : C), 0 < ρ c` | Strictly positive width ratios exclude vanishing classes; no premise states this.
`class_zdot_identification_identity_holds` | `bundle · E : TensorEngine.VardimReal.ClassSeeds S D T` | Used seed bundle: prefix_le, source_eq, target_eq, forward, distinct, reserved, psd.
`local_feedback_zdot_identification_identity_holds` | `TensorEngine.VardimReal.LocalFeedbackPLProgram S T (S.alpha ρ) r L p` | Local radius and joint PL bounds (radius_pos, L_nonneg, input, moment) not guaranteed.
`local_feedback_zdot_identification_identity_holds` | `TensorEngine.VardimReal.JointPLOnMomentBox (S.ψ T) (S.alpha ρ) r L p` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`local_feedback_zdot_identification_identity_holds` | `∀ (c : C), 0 < ρ c` | Strictly positive width ratios exclude vanishing classes; no premise states this.

## 29 · VardimUniform

Theorem | Hypothesis | Why
--- | --- | ---
`complement_moment_bound_identity_holds` | `∀ (ω : Ω), 0 ≤ V ω` | Sign restriction on the variable or estimate parameter; no declared premise or deciding function.
`complement_moment_bound_identity_holds` | `∀ (ω : Ω), 0 ≤ e ω` | Sign restriction on the variable or estimate parameter; no declared premise or deciding function.
`complement_moment_bound_identity_holds` | `ProbabilityTheory.IndepFun V e P` | Independence of envelope and input energy has no declared law.
`complement_moment_bound_identity_holds` | `0 ≤ R` | Sign restriction on the variable or estimate parameter; no declared premise or deciding function.
`complement_moment_bound_identity_holds` | `0 ≤ ν` | Sign restriction on the variable or estimate parameter; no declared premise or deciding function.
`complement_moment_bound_identity_holds` | `1 ≤ d` | Polynomial degree must be positive; not a traced count.
`complement_moment_bound_identity_holds` | `0 ≤ Ecoef` | Sign restriction on the variable or estimate parameter; no declared premise or deciding function.
`complement_moment_bound_identity_holds` | `0 ≤ Ip` | Sign restriction on the variable or estimate parameter; no declared premise or deciding function.
`complement_moment_bound_identity_holds` | `0 ≤ Op` | Sign restriction on the variable or estimate parameter; no declared premise or deciding function.
`complement_moment_bound_identity_holds` | `P {ω \| K < V ω} ≤ ENNReal.ofReal (1 / 2 * Real.exp (-(2 * ν)))` | Gaussian tail estimate is a distributional hypothesis.
`complement_moment_bound_identity_holds` | `∀ (ω : Ω), \|h ω\| ≤ √(R * ν) * Ecoef * (1 + V ω) ^ d * e ω` | The observable needs an additional pointwise bound.
`complement_moment_bound_identity_holds` | `MeasureTheory.eLpNorm (fun ω => 1 + V ω) (↑(2 * (d * (2 * a)))) P ≤ ENNReal.ofReal Op` | A quantitative moment bound is stronger than finite float integrability.
`complement_moment_bound_identity_holds` | `MeasureTheory.eLpNorm e (↑(2 * a)) P ≤ ENNReal.ofReal Ip` | A quantitative moment bound is stronger than finite float integrability.
`complement_moment_opnorm_identity_holds` | `∀ (ω : Ω), 0 ≤ e ω` | Sign restriction on the variable or estimate parameter; no declared premise or deciding function.
`complement_moment_opnorm_identity_holds` | `TensorEngine.VardimReal.Balanced N R ν` | No declared profile bounds (one_le, R_one_le, lower, upper); widths can grow at different rates.
`complement_moment_opnorm_identity_holds` | `1 ≤ d` | Polynomial degree must be positive; not a traced count.
`complement_moment_opnorm_identity_holds` | `0 ≤ Ecoef` | Sign restriction on the variable or estimate parameter; no declared premise or deciding function.
`complement_moment_opnorm_identity_holds` | `0 ≤ Ip` | Sign restriction on the variable or estimate parameter; no declared premise or deciding function.
`complement_moment_opnorm_identity_holds` | `∀ (p : (TensorEngine.VardimReal.WIdx S N → ℝ) × Ω), \|h p\| ≤ √(R * ν) * Ecoef * (1 + TensorEngine.VardimReal.opNormMax S N p.1) ^ d * e p.2` | The observable needs an additional pointwise bound.
`complement_moment_opnorm_identity_holds` | `MeasureTheory.eLpNorm e (↑(2 * a)) μ ≤ ENNReal.ofReal Ip` | A quantitative moment bound is stronger than finite float integrability.
`complement_moment_opnorm_identity_holds` | `bundle@- · h : (TensorEngine.VardimReal.WIdx S N → ℝ) × Ω → ℝ` | Used data binder (bundle@-) over restricted indices; no separate proof binder.
`energy_polynomial_growth_identity_holds` | `∀ (k : ℕ), 0 ≤ b k` | Nonnegative coefficients or evaluation point restrict the algebraic inequality.
`energy_polynomial_growth_identity_holds` | `∀ (k : ℕ), 0 ≤ ℓ k` | Nonnegative coefficients or evaluation point restrict the algebraic inequality.
`energy_polynomial_growth_identity_holds` | `0 ≤ t` | Nonnegative coefficients or evaluation point restrict the algebraic inequality.
`gaussian_tail_moments_identity_holds` | `∀ (ω : Ω), 0 ≤ V ω` | Sign restriction on the variable or estimate parameter; no declared premise or deciding function.
`gaussian_tail_moments_identity_holds` | `0 ≤ K` | Sign restriction on the variable or estimate parameter; no declared premise or deciding function.
`gaussian_tail_moments_identity_holds` | `∀ (s : ℝ), 0 ≤ s → P {ω \| K + s < V ω} ≤ ENNReal.ofReal (Real.exp (-(s ^ 2 / 8)))` | Gaussian tail estimate is a distributional hypothesis.
`gaussian_tail_moments_identity_holds` | `0 ≤ c` | Sign restriction on the variable or estimate parameter; no declared premise or deciding function.
`gram_mean_moment_identity_holds` | `0 ≤ K` | Sign restriction on the variable or estimate parameter; no declared premise or deciding function.
`gram_mean_moment_identity_holds` | `2 ≤ p` | Requires p at least two, not merely a norm order.
`gram_mean_moment_identity_holds` | `0 ≤ I` | Sign restriction on the variable or estimate parameter; no declared premise or deciding function.
`gram_mean_moment_identity_holds` | `∀ (j : Fin (N (S.source w))), MeasureTheory.eLpNorm (fun ω => X ω 0 ↑j) (ENNReal.ofReal p) μ ≤ ENNReal.ofReal I` | A quantitative moment bound is stronger than finite float integrability.
`gram_swap_bound_identity_holds` | `0 ≤ K` | Sign restriction on the variable or estimate parameter; no declared premise or deciding function.
`gram_swap_bound_identity_holds` | `TensorEngine.VardimReal.LipschitzProgram S T L` | L_nonneg, momentFree and lipschitz are not general program invariants.
`operator_norm_moments_identity_holds` | `TensorEngine.VardimReal.Balanced N R ν` | No declared profile bounds (one_le, R_one_le, lower, upper); widths can grow at different rates.
`operator_norm_moments_identity_holds` | `0 ≤ c` | Sign restriction on the variable or estimate parameter; no declared premise or deciding function.
`operator_norm_tail_kstar_identity_holds` | `TensorEngine.VardimReal.Balanced N R ν` | No declared profile bounds (one_le, R_one_le, lower, upper); widths can grow at different rates.
`swap_mean_bound_identity_holds` | `TensorEngine.VardimReal.Equivariant S cls c h` | Permutation equivariance is not automatic.
`swap_mean_bound_identity_holds` | `TensorEngine.VardimReal.XiLipschitz S cls c K H h` | The required Lipschitz bound in the input is not automatic.
`swap_mean_bound_identity_holds` | `∀ (ξ : Fin a → ℕ → ℝ) (i : ℕ), ∃ B, ∀ W ∈ TensorEngine.VardimReal.operatorEvent S N K, \|h W ξ i\| ≤ B` | The observable needs an additional pointwise bound.
`swap_mean_bound_identity_holds` | `bundle@- · h : (TensorEngine.VardimReal.WIdx S N → ℝ) → (Fin a → ℕ → ℝ) → ℕ → ℝ` | Used data binder (bundle@-) over restricted indices; no separate proof binder.

## 30 · Outer

Theorem | Hypothesis | Why
--- | --- | ---
`frozen_g10_identity_holds` | `TensorEngine.Programs.OuterNG.SmoothPrefix P.encoded K` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`frozen_g10_identity_holds` | `bundle · E : TensorEngine.Programs.OuterNG.EntryLaws M` | Used laws: std (prob, int, mean, var) and moments (InClass: prob, mean, var_le, mom).
`frozen_g10_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V d` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`gaussian_empirical_ae_identity_holds` | `∀ (n : ℕ), MeasureTheory.MeasurePreserving (X n) μ (TensorEngine.Programs.OuterAS.primitiveLaw M V n)` | The specified marginal law is not a declared premise.
`gaussian_empirical_ae_identity_holds` | `∀ᵐ (ω : S) ∂μ, Filter.Tendsto (fun n => θ n ω) Filter.atTop (nhds c₀)` | Convergence of the supplied scalars is not guaranteed.
`gaussian_empirical_ae_identity_holds` | `bundle · H : TensorEngine.Programs.OuterNG.ScalarHistory M V d r` | Used history; each avg stores a PrimitiveProgram with ScalarKernels.regular (joint PL).
`gaussian_empirical_ae_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V r` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`gaussian_empirical_complete_identity_holds` | `∀ (n : ℕ), MeasureTheory.MeasurePreserving (X n) (μ n) (TensorEngine.Programs.OuterAS.primitiveLaw M V n)` | The specified marginal law is not a declared premise.
`gaussian_empirical_complete_identity_holds` | `∀ (a : Fin d), TensorEngine.Rate.CvI TensorEngine.Rate.SummableRate μ (fun n ω => θ n ω a) (c₀ a)` | Convergence of the supplied scalars is not guaranteed.
`gaussian_empirical_complete_identity_holds` | `0 < ε` | Binder inside an unfolded predicate, not in this claim string.
`gaussian_empirical_complete_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V d` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`gaussian_empirical_probability_identity_holds` | `∀ (n : ℕ), MeasureTheory.MeasurePreserving (X n) (μ n) (TensorEngine.Programs.OuterAS.primitiveLaw M V n)` | The specified marginal law is not a declared premise.
`gaussian_empirical_probability_identity_holds` | `∀ (a : Fin d), TensorEngine.Programs.CvP μ (fun n ω => θ n ω a) (c₀ a)` | Convergence of the supplied scalars is not guaranteed.
`gaussian_empirical_probability_identity_holds` | `0 < ε` | Binder inside an unfolded predicate, not in this claim string.
`gaussian_empirical_probability_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V d` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`nexort_ae_every_coupling_identity_holds` | `∀ (n : ℕ), MeasureTheory.MeasurePreserving (X n) (μ n) (TensorEngine.Programs.OuterAS.primitiveLaw M V n)` | The specified marginal law is not a declared premise.
`nexort_ae_every_coupling_identity_holds` | `∀ (a : Fin d), TensorEngine.Rate.CvI TensorEngine.Rate.SummableRate μ (fun n ω => θ n ω a) (c₀ a)` | Convergence of the supplied scalars is not guaranteed.
`nexort_ae_every_coupling_identity_holds` | `∀ (n : ℕ), MeasureTheory.MeasurePreserving (U n) ν (μ n)` | The specified marginal law is not a declared premise.
`nexort_ae_every_coupling_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V d` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`nexort_ae_identity_holds` | `∀ (n : ℕ), MeasureTheory.MeasurePreserving (X n) μ (TensorEngine.Programs.OuterAS.primitiveLaw M V n)` | The specified marginal law is not a declared premise.
`nexort_ae_identity_holds` | `∀ᵐ (ω : S) ∂μ, Filter.Tendsto (fun n => θ n ω) Filter.atTop (nhds c₀)` | Convergence of the supplied scalars is not guaranteed.
`nexort_ae_identity_holds` | `bundle · H : TensorEngine.Programs.OuterNG.ScalarHistory M V d r` | Used history; each avg stores a PrimitiveProgram with ScalarKernels.regular (joint PL).
`nexort_ae_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V r` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`nexort_complete_identity_holds` | `TensorEngine.Limits.PseudoLipschitz f L p` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`nexort_complete_identity_holds` | `∀ (n : ℕ), MeasureTheory.MeasurePreserving (X n) (μ n) (TensorEngine.Programs.OuterAS.primitiveLaw M V n)` | The specified marginal law is not a declared premise.
`nexort_complete_identity_holds` | `∀ (i : Fin d), TensorEngine.Rate.CvI TensorEngine.Rate.SummableRate μ (fun n ω => θ n ω i) (c₀ i)` | Convergence of the supplied scalars is not guaranteed.
`nexort_complete_identity_holds` | `ε > 0` | Binder inside an unfolded predicate, not in this claim string.
`nexort_complete_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V d` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`nexort_deterministic_identity_holds` | `TensorEngine.Limits.PseudoLipschitz f L p` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`nexort_deterministic_identity_holds` | `Filter.Tendsto s Filter.atTop (nhds c₀)` | Convergence of the supplied scalars is not guaranteed.
`nexort_deterministic_identity_holds` | `ε > 0` | Binder inside an unfolded predicate, not in this claim string.
`nexort_deterministic_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.ScalarProgram M d` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`nexort_feedback_rate_as_identity_holds` | `∀ (n : ℕ), MeasureTheory.MeasurePreserving (X n) μ (TensorEngine.Programs.OuterAS.primitiveLaw M V n)` | The specified marginal law is not a declared premise.
`nexort_feedback_rate_as_identity_holds` | `TensorEngine.Programs.OuterRate.ASRootRate μ fun n ω => ‖θ n ω - c₀‖` | The initial scalar error rate is not established by execution.
`nexort_feedback_rate_as_identity_holds` | `TensorEngine.Limits.PseudoLipschitz f L p` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`nexort_feedback_rate_as_identity_holds` | `bundle · H : TensorEngine.Programs.OuterNG.ScalarHistory M V d r` | Used history; each avg stores a PrimitiveProgram with ScalarKernels.regular (joint PL).
`nexort_feedback_rate_as_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V r` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`nexort_in_probability_identity_holds` | `TensorEngine.Limits.PseudoLipschitz f L p` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`nexort_in_probability_identity_holds` | `∀ (n : ℕ), MeasureTheory.MeasurePreserving (X n) (μ n) (TensorEngine.Programs.OuterAS.primitiveLaw M V n)` | The specified marginal law is not a declared premise.
`nexort_in_probability_identity_holds` | `∀ (i : Fin d), TensorEngine.Programs.CvP μ (fun n ω => θ n ω i) (c₀ i)` | Convergence of the supplied scalars is not guaranteed.
`nexort_in_probability_identity_holds` | `ε > 0` | Binder inside an unfolded predicate, not in this claim string.
`nexort_in_probability_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V d` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`nexort_ket_clauses_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V d` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`nexort_ket_law_identity_holds` | `P.HatClauses μ zh H` | Undeclared hat, hat_mean, hat_cov laws.
`nexort_ket_law_identity_holds` | `TensorEngine.Limits.PseudoLipschitz Φ L p` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`nexort_ket_law_identity_holds` | `Differentiable ℝ Φ` | Differentiability is not automatic for generic kernels.
`nexort_ket_law_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V d` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`nexort_language_identity_holds` | `h' : 2 * c + 1 < K'` | The proof indexes a Fin value in the body; not a binder-only edit.
`nexort_language_identity_holds` | `h'' : c < K''` | The proof indexes a Fin value in the body; not a binder-only edit.
`nexort_language_identity_holds` | `h : 2 * c < K'` | The proof indexes a Fin value in the body; not a binder-only edit.
`nexort_master_identity_holds` | `TensorEngine.Programs.Outer.KernPL r ψ` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`nexort_master_identity_holds` | `0 < δ` | Binder inside an unfolded predicate, not in this claim string.
`nexort_master_identity_holds` | `0 < ε` | Binder inside an unfolded predicate, not in this claim string.
`nexort_master_identity_holds` | `0 < ε` | Binder inside an unfolded predicate, not in this claim string.
`nexort_master_identity_holds` | `TensorEngine.Limits.PseudoLipschitz f L p` | Binder inside an unfolded predicate, not in this claim string.
`nexort_master_identity_holds` | `0 < ε` | Binder inside an unfolded predicate, not in this claim string.
`nexort_master_identity_holds` | `bundle · δ : ENNReal` | Binder inside an unfolded predicate, not in this claim string.
`nexort_master_theorem_identity_holds` | `∀ᵐ (ω : S) ∂μ, Filter.Tendsto (fun n => θ n ω) Filter.atTop (nhds c₀)` | Convergence of the supplied scalars is not guaranteed.
`nexort_master_theorem_identity_holds` | `hN : N.PL` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`nexort_master_theorem_identity_holds` | `hN : N.PL` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`nexort_master_theorem_identity_holds` | `∀ (n : ℕ), MeasureTheory.MeasurePreserving (X n) μ (TensorEngine.Programs.OuterAS.primitiveLaw M V n)` | The specified marginal law is not a declared premise.
`nexort_master_theorem_identity_holds` | `TensorEngine.Programs.OuterRate.ASRootRate μ fun n ω => ‖θ n ω - c₀‖` | The initial scalar error rate is not established by execution.
`nexort_master_theorem_identity_holds` | `hS : N.Smooth` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`nexort_master_theorem_identity_holds` | `∀ (n : ℕ), MeasureTheory.MeasurePreserving (X n) μ (TensorEngine.Programs.OuterNG.drawLaw E V n)` | The specified marginal law is not a declared premise.
`nexort_master_theorem_identity_holds` | `TensorEngine.Programs.OuterRate.ASRootRate μ fun n ω => ‖θ n ω - c₀‖` | The initial scalar error rate is not established by execution.
`nexort_master_theorem_identity_holds` | `TensorEngine.Programs.OuterNG.ScalarMoments (fun x => μ) θ` | Uniform scalar moments are not guaranteed across widths.
`nexort_master_theorem_identity_holds` | `bundle · E : TensorEngine.Programs.OuterNG.EntryLaws M` | Used laws: std (prob, int, mean, var) and moments (InClass: prob, mean, var_le, mom).
`nexort_pl_wasserstein_identity_holds` | `hN : N.PL` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`nexort_pl_wasserstein_identity_holds` | `∀ (n : ℕ), MeasureTheory.MeasurePreserving (X n) μ (TensorEngine.Programs.OuterAS.primitiveLaw M V n)` | The specified marginal law is not a declared premise.
`nexort_pl_wasserstein_identity_holds` | `TensorEngine.Programs.OuterNG.LpRootRate μ fun n ω => ‖θ n ω - c₀‖` | The initial scalar error rate is not established by execution.
`nexort_pl_wasserstein_identity_holds` | `1 ≤ p` | Binder inside an unfolded predicate, not in this claim string.
`nexort_pl_wasserstein_identity_holds` | `0 < ε` | Binder inside an unfolded predicate, not in this claim string.
`nexort_scalar_partials_identity_holds` | `TensorEngine.Programs.OuterNG.Nexort.SmoothFam N` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`nexort_scalar_partials_random_identity_holds` | `TensorEngine.Programs.OuterNG.Nexort.SmoothFam N` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`nexort_scalar_rate_as_identity_holds` | `∀ (n : ℕ), MeasureTheory.Measure.map Prod.fst (MeasureTheory.Measure.map (X n) ρ) = TensorEngine.Programs.OuterAS.primitiveLaw M V n` | The specified marginal law is not a declared premise.
`nexort_scalar_rate_as_identity_holds` | `TensorEngine.Programs.OuterRate.ASRootRate ρ fun n ω => ‖(X n ω).2‖` | The initial scalar error rate is not established by execution.
`nexort_scalar_rate_as_identity_holds` | `TensorEngine.Limits.PLn f L p` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`nexort_scalar_rate_as_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V d` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`nexort_scalar_rate_identity_holds` | `∀ (n : ℕ), MeasureTheory.Measure.map Prod.fst (μ n) = TensorEngine.Programs.OuterAS.primitiveLaw M V n` | The specified marginal law is not a declared premise.
`nexort_scalar_rate_identity_holds` | `TensorEngine.Programs.OuterRate.RootRate I μ fun x x_1 => ‖x_1.2‖` | The initial scalar error rate is not established by execution.
`nexort_scalar_rate_identity_holds` | `TensorEngine.Limits.PLn f L p` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`nexort_scalar_rate_identity_holds` | `0 < ε` | Binder inside an unfolded predicate, not in this claim string.
`nexort_scalar_rate_identity_holds` | `0 < δ` | Binder inside an unfolded predicate, not in this claim string.
`nexort_scalar_rate_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V d` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`nexort_scalar_rate_identity_holds` | `bundle · I : TensorEngine.Programs.OuterRate.TailIdeal` | Used ideal; ideal requires zero, mono, add, null and inv_pow.
`nexort_scalar_rate_witness_identity_holds` | `0 < ε` | Binder inside an unfolded predicate, not in this claim string.
`nexort_scalar_rate_witness_identity_holds` | `0 < δ` | Binder inside an unfolded predicate, not in this claim string.
`nexort_scalar_wasserstein_identity_holds` | `hS : N.Smooth` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`nexort_scalar_wasserstein_identity_holds` | `∀ (n : ℕ), MeasureTheory.MeasurePreserving (X n) μ (TensorEngine.Programs.OuterNG.drawLaw E V n)` | The specified marginal law is not a declared premise.
`nexort_scalar_wasserstein_identity_holds` | `TensorEngine.Programs.OuterNG.LpRootRate μ fun n ω => ‖θ n ω - c₀‖` | The initial scalar error rate is not established by execution.
`nexort_scalar_wasserstein_identity_holds` | `1 ≤ p` | Binder inside an unfolded predicate, not in this claim string.
`nexort_scalar_wasserstein_identity_holds` | `0 < ε` | Binder inside an unfolded predicate, not in this claim string.
`nexort_scalar_wasserstein_identity_holds` | `bundle · E : TensorEngine.Programs.OuterNG.EntryLaws M` | Used laws: std (prob, int, mean, var) and moments (InClass: prob, mean, var_le, mom).
`nexort_tight_moments_identity_holds` | `∀ (n : ℕ), MeasureTheory.MeasurePreserving (W n) (μ n) (TensorEngine.Programs.matsLaw M n)` | The specified marginal law is not a declared premise.
`nexort_tight_moments_identity_holds` | `TensorEngine.Programs.Tight μ fun n ω => ‖θ n ω‖` | Uniform tightness is not a declared premise.
`nexort_tight_moments_identity_holds` | `0 < δ` | Binder inside an unfolded predicate, not in this claim string.
`nexort_tight_moments_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.ScalarProgram M d` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`nexort_tight_moments_identity_holds` | `bundle · δ : ENNReal` | Binder inside an unfolded predicate, not in this claim string.
`nexort_vector_partials_identity_holds` | `TensorEngine.Programs.OuterNG.Nexort.SmoothFam N` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`nexort_vector_partials_identity_holds` | `TensorEngine.Programs.Univ.PolySmoothFam ψ` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`nexort_vector_partials_random_identity_holds` | `TensorEngine.Programs.OuterNG.Nexort.SmoothFam N` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`nexort_vector_partials_random_identity_holds` | `TensorEngine.Programs.Univ.PolySmoothFam ψ` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`nexort_vector_rate_as_identity_holds` | `∀ (n : ℕ), MeasureTheory.Measure.map Prod.fst (MeasureTheory.Measure.map (X n) ρ) = TensorEngine.Programs.OuterAS.primitiveLaw M V n` | The specified marginal law is not a declared premise.
`nexort_vector_rate_as_identity_holds` | `TensorEngine.Programs.OuterRate.ASRootRate ρ fun n ω => ‖(X n ω).2‖` | The initial scalar error rate is not established by execution.
`nexort_vector_rate_as_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V d` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`nexort_vector_rate_identity_holds` | `∀ (n : ℕ), MeasureTheory.Measure.map Prod.fst (μ n) = TensorEngine.Programs.OuterAS.primitiveLaw M V n` | The specified marginal law is not a declared premise.
`nexort_vector_rate_identity_holds` | `TensorEngine.Programs.OuterRate.RootRate I μ fun x x_1 => ‖x_1.2‖` | The initial scalar error rate is not established by execution.
`nexort_vector_rate_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V d` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`nexort_vector_rate_identity_holds` | `bundle · I : TensorEngine.Programs.OuterRate.TailIdeal` | Used ideal; ideal requires zero, mono, add, null and inv_pow.
`nexort_vector_wasserstein_identity_holds` | `hN : N.PL` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`nexort_vector_wasserstein_identity_holds` | `∀ (n : ℕ), MeasureTheory.MeasurePreserving (X n) μ (TensorEngine.Programs.OuterAS.primitiveLaw M V n)` | The specified marginal law is not a declared premise.
`nexort_vector_wasserstein_identity_holds` | `TensorEngine.Programs.OuterNG.LpRootRate μ fun n ω => ‖θ n ω - c₀‖` | The initial scalar error rate is not established by execution.
`nexort_vector_wasserstein_identity_holds` | `(N.prog hN).KetClauses v ρ zh Z H` | Undeclared hat, hat_mean, hat_cov laws plus dot and outer constraints.
`nexort_vector_wasserstein_nongaussian_general_identity_holds` | `hS : N.Smooth` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`nexort_vector_wasserstein_nongaussian_general_identity_holds` | `∀ (n : ℕ), MeasureTheory.MeasurePreserving (X n) μ (TensorEngine.Programs.OuterNG.drawLaw E V n)` | The specified marginal law is not a declared premise.
`nexort_vector_wasserstein_nongaussian_general_identity_holds` | `TensorEngine.Programs.OuterNG.LpRootRate μ fun n ω => ‖θ n ω - c₀‖` | The initial scalar error rate is not established by execution.
`nexort_vector_wasserstein_nongaussian_general_identity_holds` | `(N.prog ⋯).KetClauses v ρ zh Z H` | Undeclared hat, hat_mean, hat_cov laws plus dot and outer constraints.
`nexort_vector_wasserstein_nongaussian_general_identity_holds` | `bundle · E : TensorEngine.Programs.OuterNG.EntryLaws M` | Used laws: std (prob, int, mean, var) and moments (InClass: prob, mean, var_le, mom).
`nexort_vector_wasserstein_nongaussian_general_witness_identity_holds` | `h : TensorEngine.Programs.OuterNG.tanhBackprop.PL` | PL proof used by the witness program projections; not a binder-only edit.
`nexort_vector_wasserstein_nongaussian_general_witness_identity_holds` | `∀ (k : Fin 5), u k ≠ 0 → ∃ s, (TensorEngine.Programs.OuterNG.tanhBackprop.prog h).step ↑k = TensorEngine.Programs.OuterAS.PrimitiveStep.matMul w t s` | Internal to NonDegenerateKets; no binder in the claim string.
`nexort_vector_wasserstein_nongaussian_general_witness_identity_holds` | `∫ (ξ : Fin 5 → ℝ), (∑ k, u k * (TensorEngine.Programs.OuterNG.tanhBackprop.prog h).encoded.ketIn (TensorEngine.Programs.OuterNG.ScalarHistory.limit 1 (TensorEngine.Programs.OuterNG.tanhBackprop.hist h)) ξ k) ^ 2 ∂TensorEngine.Programs.stdPi 5 = 0` | Internal to NonDegenerateKets; no binder in the claim string.
`nexort_vector_wasserstein_nongaussian_general_witness_identity_holds` | `h : TensorEngine.Programs.OuterNG.tanhBackprop.PL` | PL proof used by the witness program projections; not a binder-only edit.
`nexort_wasserstein_witness_identity_holds` | `k < 1` | Binder inside an unfolded predicate, not in this claim string.
`nexort_witness_identity_holds` | `TensorEngine.Limits.PseudoLipschitz f L p` | Binder inside an unfolded predicate, not in this claim string.
`nexort_witness_identity_holds` | `0 < ε` | Binder inside an unfolded predicate, not in this claim string.
`nondegenerate_rows_nongaussian_identity_holds` | `TensorEngine.Programs.OuterNG.SmoothPrefix P.encoded K` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`nondegenerate_rows_nongaussian_identity_holds` | `TensorEngine.Programs.OuterNG.NonDegenerateKets P K c` | Nondegeneracy of the ket inputs is not automatic.
`nondegenerate_rows_nongaussian_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V d` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`nondegenerate_rows_nongaussian_identity_holds` | `bundle · E : TensorEngine.Programs.OuterNG.EntryLaws M` | Used laws: std (prob, int, mean, var) and moments (InClass: prob, mean, var_le, mom).
`nongaussian_empirical_ae_identity_holds` | `H.Smooth` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`nongaussian_empirical_ae_identity_holds` | `TensorEngine.Programs.OuterNG.SmoothPrefix P.encoded K` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`nongaussian_empirical_ae_identity_holds` | `∀ (n : ℕ), MeasureTheory.MeasurePreserving (X n) μ (TensorEngine.Programs.OuterNG.drawLaw E V n)` | The specified marginal law is not a declared premise.
`nongaussian_empirical_ae_identity_holds` | `∀ᵐ (ω : S) ∂μ, Filter.Tendsto (fun n => θ n ω) Filter.atTop (nhds c₀)` | Convergence of the supplied scalars is not guaranteed.
`nongaussian_empirical_ae_identity_holds` | `bundle · H : TensorEngine.Programs.OuterNG.ScalarHistory M V d r` | Used history; each avg stores a PrimitiveProgram with ScalarKernels.regular (joint PL).
`nongaussian_empirical_ae_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V r` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`nongaussian_empirical_ae_identity_holds` | `bundle · E : TensorEngine.Programs.OuterNG.EntryLaws M` | Used laws: std (prob, int, mean, var) and moments (InClass: prob, mean, var_le, mom).
`nongaussian_empirical_complete_identity_holds` | `TensorEngine.Programs.OuterNG.SmoothPrefix P.encoded K` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`nongaussian_empirical_complete_identity_holds` | `∀ (n : ℕ), MeasureTheory.MeasurePreserving (X n) (μ n) (TensorEngine.Programs.OuterNG.drawLaw E V n)` | The specified marginal law is not a declared premise.
`nongaussian_empirical_complete_identity_holds` | `∀ (a : Fin d), TensorEngine.Rate.CvI TensorEngine.Rate.SummableRate μ (fun n ω => θ n ω a) (c₀ a)` | Convergence of the supplied scalars is not guaranteed.
`nongaussian_empirical_complete_identity_holds` | `0 < ε` | Binder inside an unfolded predicate, not in this claim string.
`nongaussian_empirical_complete_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V d` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`nongaussian_empirical_complete_identity_holds` | `bundle · E : TensorEngine.Programs.OuterNG.EntryLaws M` | Used laws: std (prob, int, mean, var) and moments (InClass: prob, mean, var_le, mom).
`nongaussian_empirical_probability_identity_holds` | `TensorEngine.Programs.OuterNG.SmoothPrefix P.encoded K` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`nongaussian_empirical_probability_identity_holds` | `∀ (n : ℕ), MeasureTheory.MeasurePreserving (X n) (μ n) (TensorEngine.Programs.OuterNG.drawLaw E V n)` | The specified marginal law is not a declared premise.
`nongaussian_empirical_probability_identity_holds` | `∀ (a : Fin d), TensorEngine.Programs.CvP μ (fun n ω => θ n ω a) (c₀ a)` | Convergence of the supplied scalars is not guaranteed.
`nongaussian_empirical_probability_identity_holds` | `0 < ε` | Binder inside an unfolded predicate, not in this claim string.
`nongaussian_empirical_probability_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V d` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`nongaussian_empirical_probability_identity_holds` | `bundle · E : TensorEngine.Programs.OuterNG.EntryLaws M` | Used laws: std (prob, int, mean, var) and moments (InClass: prob, mean, var_le, mom).
`nongaussian_master_identity_holds` | `H.Smooth` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`nongaussian_master_identity_holds` | `TensorEngine.Programs.OuterNG.SmoothPrefix P.encoded K` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`nongaussian_master_identity_holds` | `TensorEngine.Programs.Univ.PolySmooth f` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`nongaussian_master_identity_holds` | `∀ (n : ℕ), MeasureTheory.MeasurePreserving (X n) μ (TensorEngine.Programs.OuterNG.drawLaw E V n)` | The specified marginal law is not a declared premise.
`nongaussian_master_identity_holds` | `∀ᵐ (ω : S) ∂μ, Filter.Tendsto (fun n => θ n ω) Filter.atTop (nhds c₀)` | Convergence of the supplied scalars is not guaranteed.
`nongaussian_master_identity_holds` | `bundle · H : TensorEngine.Programs.OuterNG.ScalarHistory M V d r` | Used history; each avg stores a PrimitiveProgram with ScalarKernels.regular (joint PL).
`nongaussian_master_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V r` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`nongaussian_master_identity_holds` | `bundle · E : TensorEngine.Programs.OuterNG.EntryLaws M` | Used laws: std (prob, int, mean, var) and moments (InClass: prob, mean, var_le, mom).
`nongaussian_scalar_complete_identity_holds` | `TensorEngine.Programs.OuterNG.SmoothPrefix P.encoded K` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`nongaussian_scalar_complete_identity_holds` | `TensorEngine.Programs.Univ.PolySmooth f` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`nongaussian_scalar_complete_identity_holds` | `∀ (n : ℕ), MeasureTheory.MeasurePreserving (X n) (μ n) (TensorEngine.Programs.OuterNG.drawLaw E V n)` | The specified marginal law is not a declared premise.
`nongaussian_scalar_complete_identity_holds` | `∀ (a : Fin d), TensorEngine.Rate.CvI TensorEngine.Rate.SummableRate μ (fun n ω => θ n ω a) (c₀ a)` | Convergence of the supplied scalars is not guaranteed.
`nongaussian_scalar_complete_identity_holds` | `ε > 0` | Binder inside an unfolded predicate, not in this claim string.
`nongaussian_scalar_complete_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V d` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`nongaussian_scalar_complete_identity_holds` | `bundle · E : TensorEngine.Programs.OuterNG.EntryLaws M` | Used laws: std (prob, int, mean, var) and moments (InClass: prob, mean, var_le, mom).
`nongaussian_scalar_in_probability_identity_holds` | `TensorEngine.Programs.OuterNG.SmoothPrefix P.encoded K` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`nongaussian_scalar_in_probability_identity_holds` | `TensorEngine.Programs.Univ.PolySmooth f` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`nongaussian_scalar_in_probability_identity_holds` | `∀ (n : ℕ), MeasureTheory.MeasurePreserving (X n) (μ n) (TensorEngine.Programs.OuterNG.drawLaw E V n)` | The specified marginal law is not a declared premise.
`nongaussian_scalar_in_probability_identity_holds` | `∀ (a : Fin d), TensorEngine.Programs.CvP μ (fun n ω => θ n ω a) (c₀ a)` | Convergence of the supplied scalars is not guaranteed.
`nongaussian_scalar_in_probability_identity_holds` | `ε > 0` | Binder inside an unfolded predicate, not in this claim string.
`nongaussian_scalar_in_probability_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V d` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`nongaussian_scalar_in_probability_identity_holds` | `bundle · E : TensorEngine.Programs.OuterNG.EntryLaws M` | Used laws: std (prob, int, mean, var) and moments (InClass: prob, mean, var_le, mom).
`nongaussian_scalar_rate_identity_holds` | `TensorEngine.Programs.OuterNG.SmoothPrefix P.encoded K` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`nongaussian_scalar_rate_identity_holds` | `TensorEngine.Programs.Univ.PolySmooth f` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`nongaussian_scalar_rate_identity_holds` | `∀ (n : ℕ), MeasureTheory.MeasurePreserving (X n) (μ n) (TensorEngine.Programs.OuterNG.drawLaw E V n)` | The specified marginal law is not a declared premise.
`nongaussian_scalar_rate_identity_holds` | `TensorEngine.Programs.OuterRate.RootRate TensorEngine.Programs.OuterRate.TailIdeal.summable μ fun n ω => ‖θ n ω - c₀‖` | The initial scalar error rate is not established by execution.
`nongaussian_scalar_rate_identity_holds` | `0 < ε` | Binder inside an unfolded predicate, not in this claim string.
`nongaussian_scalar_rate_identity_holds` | `0 < δ` | Binder inside an unfolded predicate, not in this claim string.
`nongaussian_scalar_rate_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V d` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`nongaussian_scalar_rate_identity_holds` | `bundle · E : TensorEngine.Programs.OuterNG.EntryLaws M` | Used laws: std (prob, int, mean, var) and moments (InClass: prob, mean, var_le, mom).
`transcript_theorem_b_identity_holds` | `TensorEngine.Programs.OuterNG.SmoothPrefix P.encoded K` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`transcript_theorem_b_identity_holds` | `TensorEngine.Programs.OuterNG.NonDegenerateKets P K c` | Nondegeneracy of the ket inputs is not automatic.
`transcript_theorem_b_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V d` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`transcript_theorem_b_identity_holds` | `bundle · E : TensorEngine.Programs.OuterNG.EntryLaws M` | Used laws: std (prob, int, mean, var) and moments (InClass: prob, mean, var_le, mom).
`transcript_theorem_t_cond_identity_holds` | `TensorEngine.Programs.OuterNG.SmoothPrefix P.encoded K` | Polynomial smoothness is not guaranteed for arbitrary programs or tests.
`transcript_theorem_t_cond_identity_holds` | `TensorEngine.Programs.OuterNG.NonDegenerateKets P K c` | Nondegeneracy of the ket inputs is not automatic.
`transcript_theorem_t_cond_identity_holds` | `bundle · P : TensorEngine.Programs.OuterAS.PrimitiveProgram M V d` | Used program; inherited ScalarKernels.regular assumes joint pseudo-Lipschitz kernels.
`transcript_theorem_t_cond_identity_holds` | `bundle · E : TensorEngine.Programs.OuterNG.EntryLaws M` | Used laws: std (prob, int, mean, var) and moments (InClass: prob, mean, var_le, mom).

## 30 · ProgramsModes

Theorem | Hypothesis | Why
--- | --- | ---
`conditional_tails_bounded_identity_holds` | `∀ (n : ℕ), ∀ᵐ (a : A n) ∂μ n, \|X n a\| ≤ K` | Uniform a.s. envelope across widths is stronger than pointwise finiteness.
`netsor_general_modes_identity_holds` | `hφ : ∀ (k : ℕ), ∃ L p, TensorEngine.Limits.PseudoLipschitz (φ k) L p` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`netsor_initial_vectors_modes_identity_holds` | `hφ : TensorEngine.Programs.IV.JointPLV φ` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`netsor_initial_vectors_modes_identity_holds` | `hψ : TensorEngine.Programs.IV.JointPLV ψ` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`netsor_measurable_modes_identity_holds` | `hφm : ∀ (k : ℕ), Measurable (φ k)` | The proof is used in measurableRowModel; renaming it requires editing the body.
`netsor_measurable_modes_identity_holds` | `hφ : ∀ (k : ℕ), TensorEngine.Programs.Measurable.PolyBounded (φ k)` | Growth control is not guaranteed for arbitrary executed maps.
`netsor_plus_modes_identity_holds` | `hφ : TensorEngine.Programs.GenX.JointPL φ` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`netsor_plus_modes_identity_holds` | `hψ : TensorEngine.Programs.GenX.JointPL ψ` | Pseudo-Lipschitz regularity is not automatic for generic kernels or tests.
`vardim_modes_identity_holds` | `P : TensorEngine.VardimReal.FeedbackPLProgram S T L p` | Joint feedback regularity (L_nonneg, input_pl, moment_pl) not guaranteed.
`vardim_modes_identity_holds` | `hρ : ∀ (a : C), 0 < ρ a` | Strictly positive width ratios exclude vanishing classes; no premise states this.
`vardim_modes_identity_holds` | `hn : ∀ (a : C), Filter.Tendsto (fun m => ↑(n m a) / ↑m) Filter.atTop (nhds (ρ a))` | No premise establishes this limit.
`vardim_modes_reindex_identity_holds` | `P : TensorEngine.VardimReal.FeedbackPLProgram S T L p` | Joint feedback regularity (L_nonneg, input_pl, moment_pl) not guaranteed.
`vardim_modes_reindex_identity_holds` | `hρ : ∀ (a : C), 0 < ρ a` | Strictly positive width ratios exclude vanishing classes; no premise states this.
`vardim_modes_reindex_identity_holds` | `hn : ∀ (a : C), Filter.Tendsto (fun m => ↑(n m a) / ↑m) Filter.atTop (nhds (ρ a))` | No premise establishes this limit.
`vardim_modes_reindex_identity_holds` | `hs : Filter.Tendsto s Filter.atTop Filter.atTop` | No premise establishes this limit.
`vardim_moment_free_modes_identity_holds` | `hρ : ∀ (a : C), 0 < ρ a` | Strictly positive width ratios exclude vanishing classes; no premise states this.
`vardim_moment_free_modes_identity_holds` | `hn : ∀ (a : C), Filter.Tendsto (fun m => ↑(n m a) / ↑m) Filter.atTop (nhds (ρ a))` | No premise establishes this limit.
`vardim_moment_free_modes_identity_holds` | `Q : TensorEngine.VardimReal.PLProgram S T L p` | Moment-free PL hypothesis (L_nonneg, momentFree, pl) not guaranteed.
`vardim_moment_free_modes_reindex_identity_holds` | `hρ : ∀ (a : C), 0 < ρ a` | Strictly positive width ratios exclude vanishing classes; no premise states this.
`vardim_moment_free_modes_reindex_identity_holds` | `hn : ∀ (a : C), Filter.Tendsto (fun m => ↑(n m a) / ↑m) Filter.atTop (nhds (ρ a))` | No premise establishes this limit.
`vardim_moment_free_modes_reindex_identity_holds` | `Q : TensorEngine.VardimReal.PLProgram S T L p` | Moment-free PL hypothesis (L_nonneg, momentFree, pl) not guaranteed.
`vardim_moment_free_modes_reindex_identity_holds` | `hs : Filter.Tendsto s Filter.atTop Filter.atTop` | No premise establishes this limit.

## 30 · StepShare

Theorem | Hypothesis | Why
--- | --- | ---
`damped_entry_share_identity_holds` | `∀ (k : Fin n), 0 ≤ w k` | Sign restriction on weights, reference magnitude or threshold factors is not declared.
`damped_entry_share_identity_holds` | `0 < r` | Sign restriction on weights, reference magnitude or threshold factors is not declared.
`damped_entry_share_identity_holds` | `0 < c` | Sign restriction on weights, reference magnitude or threshold factors is not declared.
`damped_entry_share_identity_holds` | `0 ≤ d` | Sign restriction on weights, reference magnitude or threshold factors is not declared.
`damped_entry_share_identity_holds` | `ε ≤ d * r` | Validation excludes negative damping but does not bound it relative to r.
`damped_entry_share_identity_holds` | `η ≤ ∑ k with c * r ≤ \|g k\|, w k` | Mass above threshold is an attainment assumption, not declared here.
`damping_floor_limit_identity_holds` | `∀ (n : ℕ), 0 < c n` | No declared lower bound on the reference scale or limit.
`damping_floor_limit_identity_holds` | `0 ≤ s` | No declared lower bound on the reference scale or limit.
`damping_floor_limit_identity_holds` | `0 < ε` | Validation permits zero damping and cannot justify strict positivity.
`damping_floor_limit_identity_holds` | `Filter.Tendsto (fun n => F n / c n) Filter.atTop (nhds s)` | The relative Frobenius scale need not converge.
`damping_floor_limit_identity_holds` | `0 < s` | No declared lower bound on the reference scale or limit.
`damping_floor_limit_identity_holds` | `0 < ε` | Validation permits zero damping and cannot justify strict positivity.
`entry_attainment_criterion_identity_holds` | `0 < ((∑ i, Matrix.vecMulVec (U i) (U i)) * ∑ j, X j ^ 2 • Matrix.vecMulVec (V j) (V j)).trace` | Positive weighted trace is an attainment assumption; the claim declares none.
`rank_fraction_spread_identity_holds` | `0 < ∑ k, lam k` | Positive total or bounded spectral spread is not automatic.
`rank_fraction_spread_identity_holds` | `∀ (k : Fin P), lam k ≤ (K * ∑ l, lam l) / ↑P` | Positive total or bounded spectral spread is not automatic.
`rank_fraction_spread_identity_holds` | `0 < δ` | Threshold, spread constant or example size restriction has no premise or deciding function.
`rank_fraction_spread_identity_holds` | `δ < 1` | Threshold, spread constant or example size restriction has no premise or deciding function.
`rank_fraction_spread_identity_holds` | `0 < δ` | Threshold, spread constant or example size restriction has no premise or deciding function.
`rank_fraction_spread_identity_holds` | `0 ≤ K` | Threshold, spread constant or example size restriction has no premise or deciding function.
`rank_fraction_spread_identity_holds` | `2 ≤ P` | Threshold, spread constant or example size restriction has no premise or deciding function.
`rank_fraction_spread_identity_holds` | `0 < δ` | Threshold, spread constant or example size restriction has no premise or deciding function.
`rank_fraction_spread_identity_holds` | `δ < 1` | Threshold, spread constant or example size restriction has no premise or deciding function.
`rank_fraction_spread_identity_holds` | `1 < δ ^ 2 * ↑P ^ 2` | Threshold, spread constant or example size restriction has no premise or deciding function.
`rank_fraction_spread_identity_holds` | `bundle@- · _k : Fin P` | Dependent index (bundle@-); no separate proof binder.
`rank_window_identity_holds` | `0 ≤ δ` | Sign or rank-window bound on the threshold is not a checked fact.
`rank_window_identity_holds` | `0 < r` | Positive rank does not follow from positive matrix dimensions.
`rank_window_identity_holds` | `v0 ≤ √(∑ l, s l ^ 2) / (√(∑ l, s l ^ 2) + ε)` | A nonnegative damping floor or its attainment is not declared.
`rank_window_identity_holds` | `↑r * δ ^ 2 ≤ v0 ^ 2` | Sign or rank-window bound on the threshold is not a checked fact.
`rank_window_identity_holds` | `0 ≤ v0` | A nonnegative damping floor or its attainment is not declared.
`rank_window_identity_holds` | `∀ (k : Fin r), 0 < s k` | Strict positivity excludes zero singular directions.
`rank_window_identity_holds` | `0 ≤ δ` | Sign or rank-window bound on the threshold is not a checked fact.
`rank_window_identity_holds` | `0 ≤ v0` | A nonnegative damping floor or its attainment is not declared.
`rank_window_identity_holds` | `∀ (k l : Fin r), s k ^ 2 ≤ K * s l ^ 2` | Pairwise spectral conditioning is not automatic.
`rank_window_identity_holds` | `v0 ≤ √(∑ l, s l ^ 2) / (√(∑ l, s l ^ 2) + ε)` | A nonnegative damping floor or its attainment is not declared.
`rank_window_identity_holds` | `↑r * K * δ ^ 2 ≤ v0 ^ 2` | Sign or rank-window bound on the threshold is not a checked fact.
