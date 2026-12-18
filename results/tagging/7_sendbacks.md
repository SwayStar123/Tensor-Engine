# Hypothesis send-backs: batches 7 and 8

The tables list all 277 remaining batch hypotheses across 52 theorems. Related hypotheses are grouped; counts refer to the Lean dump, not
conjuncts inside an input. An absent mapping is not a finding that a rule is false. Several results are
conditional lemmas or witnesses, not unconditional engine reads.

## Review first

- `propagation_split_scaling_holds`: `ς ≤ 0` is used to absorb the built CLT term. The documented share range is
  not a check: `Propagation.__post_init__` deduplicates entries and `rules.propagation_gain` uses the supplied share.
  A local probe with fan-in n, fan-out 1 and default share n returned gain n² without refusal.
- `depthmix_uniform_weights_identity_holds`: `DepthRead` uses the uniform exponent for a random query too.
  Bounded logits motivate that exponent but do not imply a zero query. For `depthmix_spread_weights_identity_holds`,
  `FORWARD` and `logit_read` constrain exponents, not pointwise bounds on every logit or change.
- `sum_of_mean_plus_noise_identity_holds`: exact centering, equal second moments and pairwise zero products are
  stronger than a generic CLT scale. Check `rules.init_gain`, `tp.claim_bridge.sum_power` and `DepthRead`.
- `residual_depth_bound_identity_holds`: conditional centering given earlier blocks covers the mean and cross
  terms; the moment band and the exponent cases are separate. The claim text calls the band a Θ reading;
  the Lean input still bounds *each* branch above and below.

## Bundles

- `Blocks.Spec`: `hD` (positive ambient dimension), `hO` and `hI` (block sizes fit), `lab_inj` (distinct active
  blocks have distinct labels). Separate `LabInj` covers **all** labels, not just active ones.
- `AttendReal`: substantive premises are `hag`, `hT` (gain and size), `hind`, `hdiag`, `hoff`, `hcommon`
  (independence and second moments), `p1/p2/p3` (product bounds); `hdpos`, `hP0/hP1`, `hPm`, `hV2` concern
  dimensions, probability rows and regularity.
- `ResidualReal`: `hL`, `hk2` (scales), `horthX/horthB` (orthogonality), `hDnn/hDups/hDsum` (depth-sum bounds);
  `hX2/hB2/hDX2/hDB2` are integrability.
- `Mlp2TBase` and `Mlp2TClaims`: `hx`, `hB1–3`, `hΔB1–3` (input and bias scales), `hL1–3` (layer size
  `hn/hmN`, weight moments `horth/hsd`, row/input independence `hind`, scales `hs/hk2`; `TClaims` also
  requires `actions`). `Mlp2TClaims.hvan` requires vanishing off the event. Remaining fields are positive
  dimensions and integrability. A premise naming base-point independence alone cannot cover the conjunction.
- `Rules.Exp` abbreviates a list of string/rational pairs, not a proof structure. Axis names, exponents, optional
  shares and continuous linear maps are data used in the body; a bundle flag alone does not imply a missing premise.

## Batch 7

Theorem | Hypothesis | Why
---|---|---
trained_opnorm_gain_identity_holds | OpBound | Substantive spectral bound, not a definition.
trained_gaussian_event_identity_holds | iIndepFun, HasLaw | No iid standard Gaussian law declared.
propagation_split_identity_holds | iIndepFun, HasLaw | SPLIT_DRAW_LAW names iid Gaussian as the proved case but assumes the tail and CLT behavior also for uniform/orthogonal draws, not iid Gaussianity everywhere.
propagation_split_scaling_holds | ς ≤ 0 | No share range check; see above.
propagation_split_nonvacuous_identity_holds | k ≠ 0 | Zero multiplier breaks the dependence witness.
propagation_zdot_identity_holds | S, BlockPL, LabInj, two bRes replacement invariances | Used Spec (above); generic functions need not be pseudo-Lipschitz, labels globally injective or innovations insensitive to opposite uses.
trained_propagation_gain_identity_holds | fi, fo, pg, s, t, x twice | Used exponent, optional share and axis data.
trained_conditioning_identity_holds | nonnegative f, truncated expectation ≤ B, δ < 1, complement mass ≤ δ, f = g on E, nonnegative g, B > 0, expectation of g ≤ B | Unstated sign, agreement and moment/tail conditions on generic functions and bounds.
trained_in_probability_identity_holds | A, r, e; agreement on E; Upper | Used axis/ray/exponent data; agreement and expectation bounds are not automatic.
trained_output_in_probability_identity_holds | A, r; Mlp2Agree on E; ChangeR at all indices | Used axis/ray data; agreement and tensor-change bounds not declared.
rule_model_mlp2_trained_identity_holds | A, r; r ≥ 0, Mlp2Hop, Mlp2TClaims | Used data; no ray sign, operator event or full layer premises (above).
rule_model_mlp2_trained_gaussian_identity_holds | A, r; r ≥ 0, iIndepFun and HasLaw for each of Z1–3, Mlp2TClaims | Used data; base-point independence does not cover ray sign, iid Gaussian law or the whole bundle.
rule_model_mlp2_adam_trained_identity_holds | A, r; r ≥ 0, Mlp2Hop, Mlp2TBase, Mlp2Vanish off E, Mlp2Adam | Used data; ray sign, operator event, layer, truncation and Adam history/step budgets not declared.
rule_model_mlp2_muon_trained_identity_holds | A, r; r ≥ 0, Mlp2Hop, Mlp2TBase, Mlp2Vanish off E, Mlp2Muon | Used data; ray sign, operator event, layer, truncation and Muon history/step budgets not declared.
rule_model_mlp2_adam_trained_gaussian_identity_holds | A, r; r ≥ 0, iIndepFun and HasLaw for each of Z1–3, Mlp2Adam, Mlp2TBase | Used data; no ray sign, iid Gaussian law, Adam history/step budgets or full layer premises.
rule_model_mlp2_muon_trained_gaussian_identity_holds | A, r; r ≥ 0, iIndepFun and HasLaw for each of Z1–3, Mlp2Muon, Mlp2TBase | Used data; no ray sign, iid Gaussian law, Muon history/step budgets or full layer premises.
trained_nonvacuous_history_identity_holds | b1² < b2, c ≠ 0 | Strict inequality excludes b1 = b2 = 0; nonzero step coefficient not guaranteed.
trained_nonvacuous_history_muon_identity_holds | c ≠ 0 | Nonzero step coefficient not guaranteed.
mlp_gaussian_process_limit_identity_holds | continuity and polynomial growth of φ, ψ; σ ≠ 0, positive input mean square, nonzero φ | Generic functions and nondegeneracy not guaranteed.
mlp_gaussian_process_limit_scaling_holds | σe + κ = −f/2 | Special GP exponent choice.
netsor_master_theorem_identity_holds | pseudo-Lipschitz φ and ψ | Not generic execution regularity.
attend_random_weights_identity_holds | P independent of v, common second moment, weighted off-diagonal and pairwise bounds | No such joint law or moment bounds declared.
attend_linear_values_identity_holds | orthogonal W entries, common second moment, equal token norms, P independent of W | No such law or token geometry declared.
attend_spread_product_identity_holds | score spread, causal coverage T ≤ c(q+1), Y ≥ 0 | Scores and query position unrestricted; generic Y need not be nonnegative.
attend_claims_real_identity_holds | A, r, keys, eff, ag, R | Used axis/exponent data and AttendReal (above).
attend_claims_spread_identity_holds | A, r, keys, eff, ag, q; ag = keys, SizeTheta, score spread, causal coverage, W orthogonality and common variance, equal token norms, s independent of W, gramMass bound, both ProdBounds | Axis/exponent data and bundle@- query index q; GIA alone does not establish gain, geometry, forward law or product bounds.
residual_depth_sums_identity_holds | off-diagonal expected cross terms zero or ≤ c | Neither orthogonality nor the cross bound is automatic.
forced_response_exact_identity_holds | A | Used continuous linear map family.
forced_response_near_identity_identity_holds | A | Used continuous linear map family.
forced_response_near_identity_scaling_holds | A | Used continuous linear map family.
residual_branch_orthogonal_identity_holds | W independent of (a,w), mean-zero W | Unstated joint law.
residual_stack_forward_real_identity_holds | start/branch and branch/branch orthogonality | No zero cross moments declared.
residual_claims_real_identity_holds | A, r, k, d, ods, R | Used axis/exponent data and ResidualReal (above).
residual_claims_last_matrix_identity_holds | A, r, k; SizeTheta, Upper, mean-zero W, W independent of (X,w) and (earlier B,w) | Used data; GIA concerns changes, not forward laws or scales.

## Batch 8

Theorem | Hypothesis | Why
---|---|---
mlp_init_forward_identity_holds | i : Fin p; independent entries per row, zero means and common second moments at both layers; W1 marginal symmetry; W2 independent of W1 | The output index is a used bundle@- binder; no such initialization law declared.
mlp_init_backward_identity_holds | W1 row independence, second moments, symmetry and a.s. nonzero preactivations; W2 entry independence, zero means and second moments; W2 independent of W1 | Gradient independence does not establish these forward laws.
residual_depth_bound_identity_holds | second-moment band, α ≥ 1/2, α < 1/2, c·slo ≠ 0 | Branch scale, exponent regimes and nondegeneracy are distinct from centering.
residual_stream_filtration_identity_holds | independent layers and row entries, zero means and common second moments; α ≥ 1/2, eps = 0, a.s. nonzero stream | No law, depth regime or exact normalization premise.
deep_mlp_init_identity_holds | activation growth bound, layer and row independence, zero means, common second moments, flip identity, symmetry | Neither generic activation nor weight law guaranteed.
residual_mlp_stream_identity_holds | growth bound, block independence, U/V independence, row independence, zero means and common second moments for U and V, α ≥ 1/2, flip identity, U symmetry, eps = 0, a.s. nonzero stream, α < 1/2, nonzero product | Unstated activation and draw laws, normalization, regimes and nondegeneracy.
residual_attention_stream_identity_holds | independent blocks, QK/V and QKV/O independence, row independence, zero means and common second moments for V and O, α ≥ 1/2 | No such forward law or depth regime declared.
sum_of_mean_plus_noise_identity_holds | pairwise zero products in expectation, zero means, common second moments | See above.
depthmix_uniform_weights_identity_holds | w = 0 | Random query path too; see above.
depthmix_spread_weights_identity_holds | M ≥ 0, pointwise bounds on a and b | No pointwise bound or sign premise; see above.
grown_block_jacobian_identity_holds | W1,U1,W2,U2,D,D0; bounds on D and D0, M ≥ 0, Lipschitz gate change, input change ≤ s | Used maps; no generic gate or change budgets.
grown_step_certificate_identity_holds | W1,U1,W2,U2,D,D0 in both conjuncts; signs of β,M,R, bounds on D,W1,W2,κ, both scaled updates and gate change; full and split Jacobian bounds | Used maps; sufficient budgets not checked by the engine.
grown_depth_certificate_identity_holds | W1,U1,W2,U2,D,D0,A; K ≥ 0, uniform gate and block budgets | Used maps; no uniform bound over all depths declared.
stochastic_rounding_variance_identity_holds | exactly uniform CDF on [0,1] | Executed torch.rand is discrete.
attained_damping_floor_identity_holds | c > 0, positive Frobenius norm, c·eps ≤ norm | No declared attainment or positive share; a zero gradient is possible.
momentum_ledger_identity_holds | P | Used linear projection; linearity is bundled.
depth_cone_identity_holds | w ≥ 0 | Positive spectral interval does not specify nonnegative scalar weights.
tied_coherence_identity_holds | G ≠ 0 | An executed gradient can vanish.

## Verification

Ledger 12,097 → 11,900. No statement or proof changes beyond binder names; named measure-theory
binders spell out the same default `volume` as the existing `equicorrelated_sum` example.

Batch | hp | hd | hr | hf | Tagged | Remaining
---|---:|---:|---:|---:|---:|---:
7 | 8 | 59 | 52 | 4 | 123 | 157
8 | 7 | 22 | 38 | 7 | 74 | 120

New keys:
- `hd_`: `attention_row`, `conditioning_event`, `depth_multiplier`, `forced_response`, `grid_point`,
  `grown_block_map`, `history_step`, `instruction_index`, `last_matrix`, `layer_step`, `layer_zero`,
  `markov_threshold`, `opposite_use`, `position_constant`, `probability_tolerance`, `propagation_result`,
  `response_index`, `response_space`, `scale_base`, `scaled_draws`, `share_case`, `significand_bits`,
  `truncation_event`, `unit_rms_update`, `value_index`, `value_projection`
- `hr_`: `integrable`, `measurable`, `sqrt_width`
- `hf_`: `adam_beta_range`, `norm_eps_nonnegative`, `optimizer_eps_nonnegative`

Lean: `Build completed successfully (7497 jobs).` Included `PrimCheck.Parse` for the dump, not built by
`TensorEngine TwoStepCert` alone. All 202 axiom reports in the nine areas match the baseline (Limits and
DepthMix reprinted against the baseline oleans because the cached build omitted those messages).
`check_hypotheses`: OK. A second claims write changed nothing.

```text
lean skips: 0
--memory-budget: collected units without a memory row (counted at the largest rows) = 0
======================= 475 passed in 883.67s (0:14:43) ========================
```
