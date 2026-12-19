# Batches 19–20: untagged hypotheses

Repeated binders within one theorem are counted with ×. Long formulas are abbreviated. A referral flags a tagging limit, not necessarily a missing engine assumption.

## Batch 19: 19 tagged, 14 left

Theorem | Hypothesis | Why
---|---|---
`gaussian_conditioning_one_sided_identity_holds` | `v : NNReal` | NNReal bundles nonnegativity; variance data used in the law, not a renamable proof.
`gaussian_conditioning_two_sided_identity_holds` | `v : NNReal` | NNReal bundles nonnegativity; variance data used in the law, not a renamable proof.
`gaussian_conditioning_projections_identity_holds` | `v : NNReal` | NNReal bundles nonnegativity; variance data used in the law, not a renamable proof.
`gaussian_conditioning_rank_one_identity_holds` | `v : NNReal` | NNReal bundles nonnegativity; variance data used in the law, not a renamable proof.
`adaptive_gaussian_identity_holds` | `0 < b` | Positive Gaussian noise scale excludes degenerate draws; no declared scale premise.
`adaptive_gaussian_identity_holds` | `q : Queries A X` | Used query data; requires measurable_coeff.
`adaptive_matrix_gaussian_identity_holds` | `0 < b` | Positive Gaussian noise scale excludes degenerate draws; no declared scale premise.
`adaptive_matrix_gaussian_identity_holds` | `q : MatrixQueries M N X` | Used query data; requires measurable_forward, measurable_rightInput and measurable_leftInput.
`aligned_readout_exponent_identity_holds` | `1 / 2 < a`; `a < 1 / 2` ×2 | Range of the update exponent in a comparison case, not implied by alignment.
`aligned_readout_exponent_identity_holds` | `hc : 0 < c`; `hMc : ∀ᵐ (ω : Ω) ∂μ, c ≤ ∣M ω∣` | Divergence uses a uniform positive a.s. floor on the limit magnitude; a nonzero limit need not have this gap.
`aligned_readout_exponent_identity_holds` | `ε > 0` | Tolerance binder exposed by unfolding BoundedInProb in the Gaussian witness; not in the claim string.

## Batch 20: 150 tagged, 224 left

Theorem | Hypothesis | Why
---|---|---
`prenorm_muon_trained_alpha_one_identity_holds` | `∀ (a : String), 0 ≤ r a` | All ray coordinates nonnegative; not a declared premise or verified check on this arbitrary ray.
`prenorm_muon_trained_alpha_one_identity_holds` | `PNCore0 M Lb A r (PreNorm.depth (-1))` | Mixed stack hypotheses, including input and readout assumptions; see fields below.
`prenorm_muon_trained_alpha_one_identity_holds` | `PNMuon M A r 0` | Muon history includes four scale-sensitive flat-gain bounds, not just the update equations.
`prenorm_muon_trained_alpha_one_identity_holds` | `iIndepFun (Ze entries)`; `iIndepFun (Za entries)`; `iIndepFun (Zb entries)`; `iIndepFun (Zo entries)` | Within-matrix entry independence is not history independence; no corresponding premise.
`prenorm_muon_trained_alpha_one_identity_holds` | `HasLaw (Ze entries) (gaussianReal 0 1)`; `HasLaw (Za entries) (gaussianReal 0 1)`; `HasLaw (Zb entries) (gaussianReal 0 1)`; `HasLaw (Zo entries) (gaussianReal 0 1)` | Standard Gaussian entry law is not declared.
`prenorm_muon_trained_alpha_one_identity_holds` | `A : Finset String` | Axis set used in the body (bundle@-), not a proof binder.
`prenorm_muon_trained_alpha_one_identity_holds` | `r : String → ℝ` | Ray function used in the body (bundle@-); its sign is a separate hypothesis.
`prenorm_muon_trained_alpha_half_identity_holds` | `∀ (a : String), 0 ≤ r a` | All ray coordinates nonnegative; not a declared premise or verified check on this arbitrary ray.
`prenorm_muon_trained_alpha_half_identity_holds` | `PNCore0 M Lb A r (PreNorm.depth (-1 / 2))` | Mixed stack hypotheses, including input and readout assumptions; see fields below.
`prenorm_muon_trained_alpha_half_identity_holds` | `PNMuon M A r (2 * Exp.val A r (PreNorm.depth (-1 / 2)))` | Muon history includes four scale-sensitive flat-gain bounds, not just the update equations.
`prenorm_muon_trained_alpha_half_identity_holds` | `PNHalf0 M Lb (PNEvent Lb Ze Za Zb Zo)` | Measurability and HDEPTH bundled with HORTH; the depth policy does not state HORTH.
`prenorm_muon_trained_alpha_half_identity_holds` | `iIndepFun (Ze entries)`; `iIndepFun (Za entries)`; `iIndepFun (Zb entries)`; `iIndepFun (Zo entries)` | Within-matrix entry independence is not history independence; no corresponding premise.
`prenorm_muon_trained_alpha_half_identity_holds` | `HasLaw (Ze entries) (gaussianReal 0 1)`; `HasLaw (Za entries) (gaussianReal 0 1)`; `HasLaw (Zb entries) (gaussianReal 0 1)`; `HasLaw (Zo entries) (gaussianReal 0 1)` | Standard Gaussian entry law is not declared.
`prenorm_muon_trained_alpha_half_identity_holds` | `A : Finset String` | Axis set used in the body (bundle@-), not a proof binder.
`prenorm_muon_trained_alpha_half_identity_holds` | `r : String → ℝ` | Ray function used in the body (bundle@-); its sign is a separate hypothesis.
`prenorm_muon_trained_alpha_half_sym_identity_holds` | `∀ (a : String), 0 ≤ r a` | All ray coordinates nonnegative; not a declared premise or verified check on this arbitrary ray.
`prenorm_muon_trained_alpha_half_sym_identity_holds` | `PNCore0 M Lb A r (PreNorm.depth (-1 / 2))` | Mixed stack hypotheses, including input and readout assumptions; see fields below.
`prenorm_muon_trained_alpha_half_sym_identity_holds` | `PNMuon M A r (2 * Exp.val A r (PreNorm.depth (-1 / 2)))` | Muon history includes four scale-sensitive flat-gain bounds, not just the update equations.
`prenorm_muon_trained_alpha_half_sym_identity_holds` | `∀ N l < Lb N, BSym M (PNEvent …) N l` | Draw-independent histories do not by themselves give the measure-, event- and input-preserving sign symmetry (fields below).
`prenorm_muon_trained_alpha_half_sym_identity_holds` | `iIndepFun (Ze entries)`; `iIndepFun (Za entries)`; `iIndepFun (Zb entries)`; `iIndepFun (Zo entries)` | Within-matrix entry independence is not history independence; no corresponding premise.
`prenorm_muon_trained_alpha_half_sym_identity_holds` | `HasLaw (Ze entries) (gaussianReal 0 1)`; `HasLaw (Za entries) (gaussianReal 0 1)`; `HasLaw (Zb entries) (gaussianReal 0 1)`; `HasLaw (Zo entries) (gaussianReal 0 1)` | Standard Gaussian entry law is not declared.
`prenorm_muon_trained_alpha_half_sym_identity_holds` | `A : Finset String` | Axis set used in the body (bundle@-), not a proof binder.
`prenorm_muon_trained_alpha_half_sym_identity_holds` | `r : String → ℝ` | Ray function used in the body (bundle@-); its sign is a separate hypothesis.
`prenorm_muon_trained_nonvacuous_identity_holds` | `l < Witness.Lb N` ×4 | Layer index exposed only by unfolding PNIsGauss in a conclusion; would require editing the shared definition.
`prenorm_muon_trained_nonvacuous_identity_holds` | `c ≠ 0` | Nonzero learning-rate coefficient is required for the nonzero-step witness, not enforced.
`prenorm_gain_adam_trained_alpha_one_identity_holds` | `∀ (a : String), 0 ≤ r a` | All ray coordinates nonnegative; not a declared premise or verified check on this arbitrary ray.
`prenorm_gain_adam_trained_alpha_one_identity_holds` | `PNBase0 M Lb A r (PreNorm.width (-1)) (PreNorm.depth (-1))` | Mixed stack hypotheses, including input and readout assumptions; see fields below.
`prenorm_gain_adam_trained_alpha_one_identity_holds` | `PNGainAdam gb gf 0` | Adam gain histories require beta ranges and squared learning-rate bounds on block and final gains.
`prenorm_gain_adam_trained_alpha_one_identity_holds` | `iIndepFun (Ze entries)`; `iIndepFun (Za entries)`; `iIndepFun (Zb entries)`; `iIndepFun (Zo entries)` | Within-matrix entry independence is not history independence; no corresponding premise.
`prenorm_gain_adam_trained_alpha_one_identity_holds` | `HasLaw (Ze entries) (gaussianReal 0 1)`; `HasLaw (Za entries) (gaussianReal 0 1)`; `HasLaw (Zb entries) (gaussianReal 0 1)`; `HasLaw (Zo entries) (gaussianReal 0 1)` | Standard Gaussian entry law is not declared.
`prenorm_gain_adam_trained_alpha_one_identity_holds` | `A : Finset String` | Axis set used in the body (bundle@-), not a proof binder.
`prenorm_gain_adam_trained_alpha_one_identity_holds` | `r : String → ℝ` | Ray function used in the body (bundle@-); its sign is a separate hypothesis.
`prenorm_gain_adam_trained_alpha_half_identity_holds` | `∀ (a : String), 0 ≤ r a` | All ray coordinates nonnegative; not a declared premise or verified check on this arbitrary ray.
`prenorm_gain_adam_trained_alpha_half_identity_holds` | `PNBase0 M Lb A r muHalf (PreNorm.depth (-1 / 2))` | Mixed stack hypotheses, including input and readout assumptions; see fields below.
`prenorm_gain_adam_trained_alpha_half_identity_holds` | `PNGainAdam gb gf (2 * Exp.val A r (PreNorm.depth (-1 / 2)))` | Adam gain histories require beta ranges and squared learning-rate bounds on block and final gains.
`prenorm_gain_adam_trained_alpha_half_identity_holds` | `PNHalfG0 M Lb (PNEvent Lb Ze Za Zb Zo) gb gf` | Measurability and HDEPTH bundled with HORTH; the depth policy does not state HORTH.
`prenorm_gain_adam_trained_alpha_half_identity_holds` | `iIndepFun (Ze entries)`; `iIndepFun (Za entries)`; `iIndepFun (Zb entries)`; `iIndepFun (Zo entries)` | Within-matrix entry independence is not history independence; no corresponding premise.
`prenorm_gain_adam_trained_alpha_half_identity_holds` | `HasLaw (Ze entries) (gaussianReal 0 1)`; `HasLaw (Za entries) (gaussianReal 0 1)`; `HasLaw (Zb entries) (gaussianReal 0 1)`; `HasLaw (Zo entries) (gaussianReal 0 1)` | Standard Gaussian entry law is not declared.
`prenorm_gain_adam_trained_alpha_half_identity_holds` | `A : Finset String` | Axis set used in the body (bundle@-), not a proof binder.
`prenorm_gain_adam_trained_alpha_half_identity_holds` | `r : String → ℝ` | Ray function used in the body (bundle@-); its sign is a separate hypothesis.
`prenorm_gain_adam_trained_alpha_half_sym_identity_holds` | `∀ (a : String), 0 ≤ r a` | All ray coordinates nonnegative; not a declared premise or verified check on this arbitrary ray.
`prenorm_gain_adam_trained_alpha_half_sym_identity_holds` | `PNBase0 M Lb A r muHalf (PreNorm.depth (-1 / 2))` | Mixed stack hypotheses, including input and readout assumptions; see fields below.
`prenorm_gain_adam_trained_alpha_half_sym_identity_holds` | `PNGainAdam gb gf (2 * Exp.val A r (PreNorm.depth (-1 / 2)))` | Adam gain histories require beta ranges and squared learning-rate bounds on block and final gains.
`prenorm_gain_adam_trained_alpha_half_sym_identity_holds` | `∀ N l < Lb N, ∃ τ, BSymAt … τ ∧ ∀ j, GainFix (gb j) N τ` | Draw-independent histories do not by themselves give the measure-, event- and input-preserving sign symmetry (fields below).
`prenorm_gain_adam_trained_alpha_half_sym_identity_holds` | `iIndepFun (Ze entries)`; `iIndepFun (Za entries)`; `iIndepFun (Zb entries)`; `iIndepFun (Zo entries)` | Within-matrix entry independence is not history independence; no corresponding premise.
`prenorm_gain_adam_trained_alpha_half_sym_identity_holds` | `HasLaw (Ze entries) (gaussianReal 0 1)`; `HasLaw (Za entries) (gaussianReal 0 1)`; `HasLaw (Zb entries) (gaussianReal 0 1)`; `HasLaw (Zo entries) (gaussianReal 0 1)` | Standard Gaussian entry law is not declared.
`prenorm_gain_adam_trained_alpha_half_sym_identity_holds` | `A : Finset String` | Axis set used in the body (bundle@-), not a proof binder.
`prenorm_gain_adam_trained_alpha_half_sym_identity_holds` | `r : String → ℝ` | Ray function used in the body (bundle@-); its sign is a separate hypothesis.
`prenorm_gain_muon_trained_identity_holds` | `∀ (a : String), 0 ≤ r a` ×3 | All ray coordinates nonnegative; not a declared premise or verified check on this arbitrary ray.
`prenorm_gain_muon_trained_identity_holds` | `PNCore0 M Lb A r (PreNorm.depth (-1))`; `PNCore0 M Lb A r (PreNorm.depth (-1 / 2))` ×2 | Mixed stack hypotheses, including input and readout assumptions; see fields below.
`prenorm_gain_muon_trained_identity_holds` | `PNMuon M A r 0`; `PNMuon M A r (2 * Exp.val A r (PreNorm.depth (-1 / 2)))` ×2 | Muon history includes four scale-sensitive flat-gain bounds, not just the update equations.
`prenorm_gain_muon_trained_identity_holds` | `PNGainAdam gb gf 0`; `PNGainAdam gb gf (2 * Exp.val A r (PreNorm.depth (-1 / 2)))` ×2 | Adam gain histories require beta ranges and squared learning-rate bounds on block and final gains.
`prenorm_gain_muon_trained_identity_holds` | `iIndepFun (Ze entries)` ×3; `iIndepFun (Za entries)` ×3; `iIndepFun (Zb entries)` ×3; `iIndepFun (Zo entries)` ×3 | Within-matrix entry independence is not history independence; no corresponding premise.
`prenorm_gain_muon_trained_identity_holds` | `HasLaw (Ze entries) (gaussianReal 0 1)` ×3; `HasLaw (Za entries) (gaussianReal 0 1)` ×3; `HasLaw (Zb entries) (gaussianReal 0 1)` ×3; `HasLaw (Zo entries) (gaussianReal 0 1)` ×3 | Standard Gaussian entry law is not declared.
`prenorm_gain_muon_trained_identity_holds` | `PNHalfG0 M Lb (PNEvent Lb Ze Za Zb Zo) gb gf` | Measurability and HDEPTH bundled with HORTH; the depth policy does not state HORTH.
`prenorm_gain_muon_trained_identity_holds` | `∀ N l < Lb N, ∃ τ, BSymAt … τ ∧ ∀ j, GainFix (gb j) N τ` | Draw-independent histories do not by themselves give the measure-, event- and input-preserving sign symmetry (fields below).
`prenorm_gain_muon_trained_identity_holds` | `A : Finset String` ×3 | Axis set used in the body (bundle@-), not a proof binder.
`prenorm_gain_muon_trained_identity_holds` | `r : String → ℝ` ×3 | Ray function used in the body (bundle@-); its sign is a separate hypothesis.
`prenorm_gain_trained_nonvacuous_identity_holds` | `b1 ^ 2 < b2` | Stricter than the general beta checks: the memoryless case b1 = b2 = 0 violates it.
`prenorm_gain_trained_nonvacuous_identity_holds` | `c ≠ 0` | Nonzero learning-rate coefficient is required for the nonzero-step witness, not enforced.
`prenorm_hdepth_trained_nonvacuous_identity_holds` | `b1 ^ 2 < b2` | Stricter than the general beta checks: the memoryless case b1 = b2 = 0 violates it.
`prenorm_hdepth_trained_nonvacuous_identity_holds` | `l < Witness.Lb N` ×4 | Layer index exposed only by unfolding PNIsGauss in a conclusion; would require editing the shared definition.
`prenorm_hdepth_trained_nonvacuous_identity_holds` | `c ≠ 0` | Nonzero learning-rate coefficient is required for the nonzero-step witness, not enforced.
`prenorm_stream_init_part_one_identity_holds` | `∀ (a : String), 0 ≤ r a` ×2 | All ray coordinates nonnegative; not a declared premise or verified check on this arbitrary ray.
`prenorm_stream_init_part_one_identity_holds` | `PNBase0 M Lb A r (PreNorm.width (-1)) (PreNorm.depth (-1))`; `PNCore0 M Lb A r (PreNorm.depth (-1))` | Mixed stack hypotheses, including input and readout assumptions; see fields below.
`prenorm_stream_init_part_one_identity_holds` | `∀ N l < Lb N, BSym M (PNEvent …) N l` ×2 | Draw-independent histories do not by themselves give the measure-, event- and input-preserving sign symmetry (fields below).
`prenorm_stream_init_part_one_identity_holds` | `iIndepFun (Ze entries)` ×2; `iIndepFun (Za entries)` ×2; `iIndepFun (Zb entries)` ×2; `iIndepFun (Zo entries)` ×2 | Within-matrix entry independence is not history independence; no corresponding premise.
`prenorm_stream_init_part_one_identity_holds` | `HasLaw (Ze entries) (gaussianReal 0 1)` ×2; `HasLaw (Za entries) (gaussianReal 0 1)` ×2; `HasLaw (Zb entries) (gaussianReal 0 1)` ×2; `HasLaw (Zo entries) (gaussianReal 0 1)` ×2 | Standard Gaussian entry law is not declared.
`prenorm_stream_init_part_one_identity_holds` | `PNMuon M A r 0` | Muon history includes four scale-sensitive flat-gain bounds, not just the update equations.
`prenorm_stream_init_part_one_identity_holds` | `0 < b2` | Stricter than the general beta checks: the memoryless case b1 = b2 = 0 violates it.
`prenorm_stream_init_part_one_identity_holds` | `A : Finset String` ×2 | Axis set used in the body (bundle@-), not a proof binder.
`prenorm_stream_init_part_one_identity_holds` | `r : String → ℝ` ×2 | Ray function used in the body (bundle@-); its sign is a separate hypothesis.
`substack_stream_bound_identity_holds` | `(4 * mxs T n s0 + 4 * c2) * Real.exp (4 * c1) ≤ S0` | The Gronwall estimate must stay inside the region of validity of SubOK, not merely name a radius.
`substack_stream_bound_identity_holds` | `∀ l < L, (prior changes ≤ S0) → SubOK … l`; `∀ l < L, SubOK … l` | Generic sublayers need pointwise output, shared, local and propagation bounds; no declared premise.
`attention_ops_global_identity_holds` | `0 < eps` | Strictly positive epsilon; the engine’s nonnegative check permits zero.
`attention_score_features_identity_holds` | `0 < eps` | Strictly positive epsilon; the engine’s nonnegative check permits zero.
`attention_score_features_identity_holds` | `e : Fin n ≃ Fin H × Fin D` | Head reshape equivalence (left_inv and right_inv); data used in the body.
`attention_sublayer_bounds_identity_holds` | `AttnEnv c θ θ' K` | Combines strict norm epsilon and functional conditions with envelopes; see fields below.
`attention_sublayer_bounds_identity_holds` | `e : Fin n ≃ Fin H × Fin D` | Head reshape equivalence (left_inv and right_inv); data used in the body.
`mlp_sublayer_bounds_identity_holds` | `MlpEnv c φ θ θ' K` | Combines strict norm epsilon and functional conditions with envelopes; see fields below.
`prenorm_transformer_trained_alpha_one_identity_holds` | `∀ (a : String), 0 ≤ r a` | All ray coordinates nonnegative; not a declared premise or verified check on this arbitrary ray.
`prenorm_transformer_trained_alpha_one_identity_holds` | `PTAdamW Mt Lb A r (PreNorm.width (-1)) (PreNorm.depth (-1)) 0` | Combines scale and AdamW restrictions, epsilon positivity and activation regularity; see fields below.
`prenorm_transformer_trained_alpha_one_identity_holds` | `PTLaw Lb Z` | Entry independence and standard Gaussian laws for embedding and all six block matrices are undeclared.
`prenorm_transformer_trained_alpha_one_identity_holds` | `A : Finset String` | Axis set used in the body (bundle@-), not a proof binder.
`prenorm_transformer_trained_alpha_one_identity_holds` | `r : String → ℝ` | Ray function used in the body (bundle@-); its sign is a separate hypothesis.
`prenorm_transformer_trained_alpha_one_identity_holds` | `Mt : PNTf Ω d0 n m H D` | PNTf data used in the body; no direct Prop fields, but inherited PNAttn.e requires a width-to-head bijection at every N (left_inv, right_inv).
`prenorm_transformer_hypotheses_satisfiable_identity_holds` | `b1 ^ 2 < b2` | Stricter than the general beta checks: the memoryless case b1 = b2 = 0 violates it.
`prenorm_transformer_hypotheses_satisfiable_identity_holds` | `0 < ε`; `∀ (e : ℝ), qk = some e → 0 < e` | Strictly positive epsilon; the engine’s nonnegative check permits zero.
`prenorm_transformer_hypotheses_satisfiable_identity_holds` | `ActOK φ Lφ` | Generic activation growth and Lipschitz restrictions, not checked for every activation.
`prenorm_transformer_hypotheses_satisfiable_identity_holds` | `c ≠ 0` | Nonzero learning-rate coefficient is required for the nonzero-step witness, not enforced.
`prenorm_transformer_hypotheses_satisfiable_identity_holds` | `0 ≤ c * w`; `c * w ≤ 2` | Restriction on the learning-rate times decay coefficient, not generally enforced.
`prenorm_transformer_hypotheses_satisfiable_identity_holds` | `i : Fin (TfWitness.nW H N)`; `j : Fin (TfWitness.nW H N)` | Index used for the weight step but not the gain step; bundle@- requires an inhabited width.
`prenorm_transformer_hypotheses_satisfiable_identity_holds` | `o : Fin (TfWitness.Dh N)` | Index used for the gain step but not the weight step; bundle@- requires an inhabited head dimension.
`substack_nonvacuous_identity_holds` | `0 < eps` | Strictly positive epsilon; the engine’s nonnegative check permits zero.
`prenorm_transformer_alpha_half_reduction_identity_holds` | `∀ j ≤ L, k² (mxs own₀ + mxs own₁) ≤ c2` | Own-channel sums need a bound at every prefix; no premise on the reduction claim.
`prenorm_transformer_alpha_half_reduction_identity_holds` | `Prefix (init-map changes) L K0` | Init-map prefix incoherence is not declared for the reduction.
`prenorm_transformer_alpha_half_reduction_identity_holds` | `∀ l < L, mxs remProp ≤ R * mxs streamChange` | Residual propagated change needs a uniform relative bound.
`prenorm_transformer_alpha_half_reduction_identity_holds` | `Mt : PNTf Ω d0 n m H D` | PNTf data used in the body; no direct Prop fields, but inherited PNAttn.e requires a width-to-head bijection at every N (left_inv, right_inv).
`alpha_half_certificate_depth_identity_holds` | `0 < β`; `β ≤ ∑ l ∈ Finset.range L, fro T n (u l)` | The certificate needs a positive trace lower bound, excluding a zero signal.
`alpha_half_certificate_depth_identity_holds` | `∀ (y : ℕ → ℝ), (fro T n fun i a => ∑ l ∈ Finset.range L, y l * u l i a) ≤ K / ↑L * ∑ l ∈ Finset.range L, y l ^ 2` | The spectral Gram certificate is a substantive bound on all weighted sums.
`alpha_half_prefix_from_cross_identity_holds` | `0 ≤ b` | Nonnegative sign restriction on the signed drift bound, not a norm definition.
`alpha_half_prefix_from_cross_identity_holds` | `∀ j < L, ∀ i, ms (k * v j i) ≤ a/L * mxs (subs … j)` | Per-block relative change bound is not declared.
`alpha_half_prefix_from_cross_identity_holds` | `∀ J ≤ L, ∀ i, ∑ crossN ≤ b/L * ∑ √(mxs s) √(ms prefix)` | Cumulative cross-term control is a separate drift assumption.
`alpha_half_prefix_from_cross_identity_holds` | `j ≤ L` | Layer index only exposed by unfolding Prefix; changing a shared definition is out of scope.
`prenorm_transformer_alpha_half_sym_prefix_identity_holds` | `∀ l < J, MeasureTheory.MeasurePreserving (⇑(τ l)) MeasureTheory.volume MeasureTheory.volume` | The transformations must preserve the draw law; measurability is insufficient.
`prenorm_transformer_alpha_half_sym_prefix_identity_holds` | `∀ l < J, ∀ (ω : Ω N), (τ l) ω ∈ E ↔ ω ∈ E` | The truncation event must also be invariant under all the flips.
`prenorm_transformer_alpha_half_sym_prefix_identity_holds` | `∀ l < J, Mt.TfSym N (⇑(τ l)) l` | Specific sign symmetry required (emb, attn, mlp, flipA, flipM), not guaranteed for trained parameters.
`prenorm_transformer_alpha_half_sym_prefix_identity_holds` | `∀ l < J, ∀ ω ∈ E, ms (kQ … l) ≤ a/L * mxs streamChange` | Pointwise relative bound on each init-map contribution on E is not declared.
`prenorm_transformer_alpha_half_sym_prefix_identity_holds` | `Mt : PNTf Ω d0 n m H D` | PNTf data used in the body; no direct Prop fields, but inherited PNAttn.e requires a width-to-head bijection at every N (left_inv, right_inv).
`prenorm_transformer_alpha_half_sym_prefix_identity_holds` | `τ : ℕ → Ω N ≃ᵐ Ω N` | Measurable equivalence data used in the integrals’ hypotheses; inverse and measurability proofs in both directions.
`prenorm_transformer_alpha_half_trained_identity_holds` | `∀ (a : String), 0 ≤ r a` | All ray coordinates nonnegative; not a declared premise or verified check on this arbitrary ray.
`prenorm_transformer_alpha_half_trained_identity_holds` | `PTAdamW Mt Lb A r mu kexp uG` | Combines scale and AdamW restrictions, epsilon positivity and activation regularity; see fields below.
`prenorm_transformer_alpha_half_trained_identity_holds` | `PTHop Mt Lb E` | Requires simultaneous init operator bounds on E for attention, embedding and MLP, not the declared channel bounds.
`prenorm_transformer_alpha_half_trained_identity_holds` | `A : Finset String` | Axis set used in the body (bundle@-), not a proof binder.
`prenorm_transformer_alpha_half_trained_identity_holds` | `r : String → ℝ` | Ray function used in the body (bundle@-); its sign is a separate hypothesis.
`prenorm_transformer_alpha_half_trained_identity_holds` | `Mt : PNTf Ω d0 n m H D` | PNTf data used in the body; no direct Prop fields, but inherited PNAttn.e requires a width-to-head bijection at every N (left_inv, right_inv).
`prenorm_transformer_alpha_half_trained_identity_holds` | `mu : Exp`; `kexp : Exp` | Exponent data in PTAdamW; Exp is a list of (String, Rat), no project Prop fields.
`prenorm_transformer_alpha_half_conditional_bound_identity_holds` | `b1 ^ 2 < b2` | Stricter than the general beta checks: the memoryless case b1 = b2 = 0 violates it.
`prenorm_transformer_alpha_half_conditional_bound_identity_holds` | `0 < ε`; `∀ (e : ℝ), qk = some e → 0 < e` | Strictly positive epsilon; the engine’s nonnegative check permits zero.
`prenorm_transformer_alpha_half_conditional_bound_identity_holds` | `0 ≤ c * w`; `c * w ≤ 2` | Restriction on the learning-rate times decay coefficient, not generally enforced.
`prenorm_transformer_alpha_half_conditional_bound_identity_holds` | `ActOK φ Lφ` | Generic activation growth and Lipschitz restrictions, not checked for every activation.

## Bundled conditions

- `PNCore0` / `PNBase0`: size laws (`hd0, hn, hm, hd3, hL`), common block scales (`blkA, blkB`), multiplier and init envelopes (`kE, kA, kB, kO, sE, sA, sB, sO, kres`), positive norm epsilon (`heps`), uniform input bound (`hX`), readout off-diagonal orthogonality (`horthO`), second moment (`hsdO`) and row/feature independence (`hindO`). `PNBase0.adam` adds history and learning-rate constraints. Size positivity (`pos`), finite second moments (`hWo2`) and measurability (`hfm`) are regularity, not the reason for referral.
- `PNHalf0` / `PNHalfG0`: `horth` is initial stream/branch orthogonality; `hdepth` is the prefix bound (on the absorbed network for gains). The latter alone may match the depth policy where stated. `meas`, `gbm`, `gfm` are regularity.
- `BSymAt`: `mp, ev, x0, fe, fa, fb, flip` require a law-preserving flip leaving the event, inputs and other matrices fixed, and preserving steps and grown parts. Gain versions require `GainFix` too.
- `AttnEnv`: `eps`, feature bounds `fq, fq', fk, fk', δfq, δfk`, and gain/operator envelopes `g, g', δg, q', k, k', v, v', o, o', δq, δk, δv, δo`. `MlpEnv`: `eps, act` and envelopes `g, g', δg, a, a', b, b', δa, δb`.
- `PTAdamW`: `attn, mlp` impose size, block uniformity, multiplier, init and AdamW history/schedule bounds (including QK epsilon where enabled); `hL, kres, heps, act` impose depth scaling, residual scale, positive epsilon and activation bounds. `pos` is count regularity.
