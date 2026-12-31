# Formalization checklist

What each area verifies in the engine, and through which bridge (claims → rule, rule model, ops, one-sided, conditional, TP, named, cited, research), is
in the generated [`formalization_map.md`](formalization_map.md) (its headlines are the only current figures). This file
says what is proved; the map says what the proofs are for.

Goal: what the engine implements is what is formally verified. Mechanism:
- `tensor_engine/claims/` is the single source, one module per area (sums, linear, norm, attention,
  elementwise, updates, calculus, schedules, solver, composition, steps, gaussian, limits, programs, stability,
  nonsmooth, adam_limit, muon_limit, rates, rulecheck, positivity, act_lower, pairing, coefficients, dropout; round 4:
  batch_limit, adam_batch, muon_batch, adam_relu, norm_limit, residual_limit, attention_limit, stable_degree,
  training_noatom, rates_pair, erf_bridge; round 5: trained_deep, trained_attention, prenorm_limit, attention_heads; round 6 (cloud wave 1): new areas
  AdamPositions and TrainedStack, new claims in PreNormLimit, TrainedDeep, TrainedAttention, AttentionLimit, AdamBatch, MuonBatch,
  Coefficients; wave 2 (T8-T12, 2026-10-04/05): new areas Blocks and StepConstants, new claims in TrainedRules (the propagation
  split) and a reworked Solver uniqueness certificate;
  registry in `claims/__init__.py`);
- the rules compute from it;
- the Lean statements are generated from it (`python -m tensor_engine.claims --write` writes
  `formal/TensorEngine/Generated/<Area>.lean`, `Axioms/<Area>.lean` and the root `TensorEngine.lean`);
- proofs live in `formal/TensorEngine/Proofs/<Area>.lean` (shared lemmas: `Proofs/Common.lean`); area ops
  in `formal/TensorEngine/Ops/<Area>.lean` (bridged to ℝ in `OpsReal/<Area>.lean`, evaluated by the
  `primcheck_<area>` exe, `formal/PrimCheck/<Area>.lean`);
- the import checker derives project imports from declaration dependencies, named simp/unfold arguments and theorems
  named by axiom prints; declaration-free modules require none (`python tools/lean_imports.py --write` after moving
  declarations). It also reports a direct Mathlib import when removing it preserves access to
  every external constant used by the module's declarations (report only, never rewritten). A change therefore
  rebuilds only its users (`python tools/lean_import_graph.py --changed <module>`). A
  proof file that would mix lemmas of different dependence is split: `<File>Basic` (no proven claim, no rule model),
  `<File>Claims` (proven claims), `<File>Rule` (the rule model's records and helpers), `<File>Model` (evaluates
  `forwardPrim`, `delta` or `backward`), combined as `RuleClaims` / `ModelClaims`, or by rule (`PerOp6Delta`). An
  axiom-check module reaches the modules holding the theorems it prints. Mathlib imports are focused (no umbrellas).
  A by-name comparison against `76f4e068` found zero statement-type changes modulo proof irrelevance; 26 raw terms
  differed only in the proof chosen for the proposition-valued instance `ContinuousSMul ℝ ℝ`;
- `tests/test_claims.py` fails on a stale generated file, a claim without a proof, or a proof depending on any axiom
  other than propext / Classical.choice / Quot.sound (so also `sorryAx` and `Lean.ofReduceBool` from `native_decide`;
  per area: `pytest tests/test_claims.py -k <Area>`). The scan is one batched `lake build` of every
  `TensorEngine.Axioms.*` module; `test_lake_build_everything` also fails on a `declaration uses 'sorry'` warning, and a
  reachability test fails on any `.lean` file under `formal/TensorEngine` that no lake root imports (otherwise it is
  never built or scanned).

An item is checked off only when **all** of the following hold:
1. the claim is in `tensor_engine/claims/<area>.py`;
2. the rule that uses it computes from it (no literal of its own);
3. it is proved in Lean without `sorry`;
4. where an op is involved, the statement is about the executable Lean definition that a
   differential test compares with `torch_ops.py`;
5. each theorem hypothesis carries a tag (`hp_`, `hd_`, `hr_`, `hf_`) or a shrink-only `tools/hypothesis_ledger.txt` entry;
   a conjunct serving one side is wrapped in `Serves.upper` / `Serves.lower`, and an `hp_` premise must be stated at some read of each side it guards.

Levels, after a sidechat's estimate; the first three level-2 claims took an agent ~20 minutes:
- **L1:** exponent algebra / solver.
- **L2:** each primitive as an exact finite-size moment identity under stated hypotheses. The sweet
  spot.
- **L3:** composition through a network under stated independence hypotheses. These fail in real
  training (gradients reuse W^T); that is where the engine's alignment assumptions live.
- **L4:** the Tensor Programs Master Theorem (limits). Partial (round 3): see the L4 sections.

`Degree.Row.read_sound` identifies absolute power-mean ratios and their additive floors on the real
Defn DAG with ordinary labelled broadcasts. `Degree.Row.bound_sound` transports declared RMS sides to exact
threshold ratios by Jensen. The joint row moments and oblique pullback attainment remain stated.

## Credit order (O6)

The uncredited claims the emitted coefficients read most (`Rule.verification`; `python -m
tools.formalization_map --credit-order --update docs/formalization.md`): a claim's share of a model's coefficients that
read it, averaged over the derivation-grid graphs (their goldens) and over the release models, the release models
weighted 3:1. Every coefficient is charged with every claim its derivation reads (no narrowing is proved), so a share is
the fraction of the models whose derivation reads the claim. Credit them in this order, each tied to the shipped rule.

<!-- BEGIN CREDIT ORDER (python -m tools.formalization_map --credit-order --update FILE) -->

| # | claim | bridge | release share | grid share |
|---:|---|---|---:|---:|
| 1 | `linear_backward_random` | conditional | 1.00 | 1.00 |
| 2 | `linear_init_forward` | conditional | 1.00 | 1.00 |
| 3 | `weight_decay_equilibrium` | conditional | 1.00 | 0.97 |
| 4 | `propagation_split` | conditional | 1.00 | 0.94 |
| 5 | `linear_lookup_rows` | one-sided | 1.00 | 0.92 |
| 6 | `act_backward` | one-sided | 1.00 | 0.88 |
| 7 | `act_lipschitz` | conditional | 1.00 | 0.88 |
| 8 | `equicorrelated_sum` | conditional | 1.00 | 0.80 |
| 9 | `rms_norm_backward` | one-sided | 1.00 | 0.76 |
| 10 | `adam_damping` | undeclared | 1.00 | 0.75 |
| 11 | `adam_step_bound` | conditional | 1.00 | 0.75 |
| 12 | `act_bounded_forward` | one-sided | 1.00 | 0.72 |
| 13 | `gain_param_gradient` | conditional | 1.00 | 0.72 |
| 14 | `mul_delta` | conditional | 1.00 | 0.68 |
| 15 | `sign_update_coherence` | conditional | 1.00 | 0.61 |
| 16 | `attend_backward_probs` | conditional | 1.00 | 0.60 |
| 17 | `attend_backward_values` | conditional | 1.00 | 0.60 |
| 18 | `attend_mean_plus_noise` | conditional | 1.00 | 0.60 |
| 19 | `contract_backward_keys` | conditional | 1.00 | 0.60 |
| 20 | `contract_backward_queries` | conditional | 1.00 | 0.60 |
| 21 | `contract_init_forward` | conditional | 1.00 | 0.60 |
| 22 | `reshape_backward_scatter` | conditional | 1.00 | 0.60 |
| 23 | `broadcast_backward_sum` | conditional | 1.00 | 0.20 |
| 24 | `mul_backward` | conditional | 1.00 | 0.20 |
| 25 | `softmax_derivative` | conditional | 0.80 | 0.60 |
| 26 | `softmax_uniform_init` | conditional | 0.80 | 0.60 |
| 27 | `sde_filtered_noise` | undeclared | 1.00 | 0.00 |
| 28 | `sde_fixed_integrated_covariance` | conditional | 1.00 | 0.00 |
| 29 | `sde_fixed_mean_response` | conditional | 1.00 | 0.00 |
| 30 | `sde_moment_candidate` | undeclared | 1.00 | 0.00 |

Release models, coefficients per level (Adam; conformance-failed from the listed misses only):

- **llama dense**: 0 proved, 0 derived, 273 stated, 0 conformance-failed, 0 undetermined
- **llama gdn**: 0 proved, 0 derived, 420 stated, 0 conformance-failed, 0 undetermined
- **llama kda**: 0 proved, 0 derived, 441 stated, 0 conformance-failed, 0 undetermined
- **deepseek_v41**: 0 proved, 0 derived, 0 stated, 565 conformance-failed, 0 undetermined
- **kimi_k3**: 0 proved, 0 derived, 415 stated, 0 conformance-failed, 0 undetermined

<!-- END CREDIT ORDER -->

## Lookup-led averages in derivation certificates

`Proofs/Core/LedClosure`, `LedScale`, `LedGram`, `LedGaussian`, `StepCoef` and `StepClear`: solve-wide lead gate,
row-scale induction, per-position variance shares and a fresh Gaussian value moment lower bound. Open:
`RowLaws` for executed graphs, physical power realization, empirical normalized Gram error and syntactic
support of replayed forms; [hypotheses and scope](research/derivation_certificates.md#proved-proofscore).

## Infrastructure
- [x] Closed scalar substitutions (`Core/Closed.literals_sound`): each published slot is a positive rational over ℝ, even with opaque slots undefined. Their floating execution is the stated premise `CLOSED_ARITHMETIC`.
- [x] Ordered prefixes use `Term.Canonical.equivalent_sound` for the real value and VJP of each evaluable step
  result on common state and sample inputs, with cotangents on its labels. It does not prove a loop transformation
  or floating-point kernel equivalence; execution keeps the ordered recurrence.
- [x] Single-source claims, generated statements, freshness / sorry test (`test_claims.py`)
- [x] Negative control: changing a coefficient breaks the proof
- [x] Primitives as pure torch functions (`torch_ops.py`, bit-identical to the executor)
- [x] Executable Lean definitions (`Ops.lean`: linear, linearT, linearWeightVjp, rmsnorm, contract, causal softmax, attend, rope) + bridge lemmas to ℝ (`OpsReal.lean`)
- [x] Ops for act (relu/tanh/sigmoid/silu/exact gelu), bias, gain, scale, mul, residual, normalized residual, lerp, offset, concat, expand, reshape (`Ops/Elementwise.lean`, differential test ≤ 1.1e-15)
- [x] Float erf for the exact GELU (`Ops.floatErf`, `Ops/Gelu.lean`: Maclaurin series for |t| < 1, Laplace's continued
  fraction for erfc on 1 ≤ |t| < 6, ±1 beyond): numeric only, within ~2e-16 of torch forward and backward on a dense
  grid (`test_lean_differential_elementwise.py`). Over ℝ gelu is x Φ(x), Φ = `cdf (gaussianReal 0 1)`
  (`act_gelu_exact`). Round 4 (`claims/erf_bridge.py`): the algorithm is written once generically and equals
  `Ops.floatErf` at Float by `rfl`; the same code over ℝ (`realErf`: 40 series terms, continued-fraction depth 300,
  thresholds 1 and 6) is within 5e-17 of erf for every x (1e-40 on [0, 1), 1e-18 on [1, 6), the tail beyond 6), and the
  GELU and its VJP with it within (|x|/2)·5e-17 of xΦ(x) and Φ + xφ (`erf_bridge_*`). Float rounding itself is not
  proved (as for every op): the float64 emulation measures ≤ 2.9 ulp on [−7, 7]
- [x] Differential test Lean (Float) vs `torch_ops` (`primcheck`, `test_lean_differential.py`; max |diff| 2.9e-16;
  shared helpers `tests/lean_runner.py`, per-area `tests/test_lean_differential_<area>.py`)
- [x] Split claims per area (`claims/<area>.py`, `formal/TensorEngine/{Generated,Proofs,Axioms,Ops,OpsReal}/<Area>.lean`,
  `formal/PrimCheck/<Area>.lean`, per-area tests) so several agents can work in parallel; behaviour unchanged
  (derivation dump over 14 graphs x 5 optimizers x 4 assumption sets x 2 gauges x 3 training scales
  byte-identical)

## L2 — sums (behind every rule)
- [x] Sum of mean + independent noise: E[(Σ(m+ξ_j))²] = K²m² + Ks² (`sum_gains`, `init_gain`)
- [x] Weaken independence to pairwise uncorrelated (round 2): `sum_of_mean_plus_noise`, `linear_init_forward` (random x;
  W's row uncorrelated, independent of x), `linear_backward_random`, `attend_mean_plus_noise`, `contract_init_forward`,
  contract / attend backward; elementwise `add_forward`, `lerp_forward` (only ∫XY = 0), `broadcast_backward_sum`,
  `gain_param_gradient`, `residual_forward` (pairwise orthogonal, per-term second moments; equal-moment and round-1
  independent forms kept as corollaries `*_independent` / `*_of_indep` / `*_equal_moments`). `mul_forward` keeps
  independence (X, Y uncorrelated is not enough: E[(XY)²] needs X², Y² uncorrelated; tested)
- [x] Diluted / fractional sums: `equicorrelated_sum` (unit terms, pairwise correlation c: E[(Σ)²] = K + K(K−1)c, within
  a factor 2 of K + K²c); routes `rules.sum_gains` / `_effective_count`. Justifies the reading max(k − k_eff/2, k/2) for
  any K_eff ≥ 1; which c a sum has (diluted by P_eff, fraction β) stays the rule's assumption

## L2 — forward rules (`rules.forward`)
- [x] linear, random init: E[(ΣW_j x_j)²] = s²Σx_j²
- [x] linear, zero init (grown part): `linear_zero_init_grown` (the grown weight Σ dW_s acts as the sum of the update
  actions, exactly; for an aligned history = one aligned update); routes `rules.forward` (linear, zero init). Round 3,
  momentum-free (or first-step) rank-one steps dW_s = u_s v_sᵀ (sign / Adam / Muon on a batch-1 gradient): exact
  ‖Wx‖² = Σ c_s c_t ⟨u_s, u_t⟩; aligned history attains T× one step, incoherent √T×, a random history in between;
  a fixed input direction makes the grown weight exactly one update of the same structure. Assumed: that the
  accumulated sum acts like one update when the input direction varies (the alignment assumption), and anything
  about momentum / EMA steps (not rank one) or batch > 1 beyond linearity
- [x] bias / add / offset: E[(X+Y)²] = E X² + E Y² (independent, one mean zero); (x+y)² ≤ 2(x²+y²) for deltas (`add_forward`, `add_bound`)
- [x] Scalar regions: `Chart.Jet.slope_sound` certifies the derivative of `z g(z)` from the Euler derivative of
  a continuous cofactor, including quotients with a removable kink such as `z / (1 + |z|)`. Unit moments and
  distributional transfer remain separate checks and assumptions (`CHART_LAW`).
- [x] act — relu: E[relu(z)²] = v/2 exactly (`act_relu_forward`; `constants.act_rms` reads it); tanh / silu / sigmoid /
  gelu: bounds and brackets. `act_lipschitz` / `act_backward`: one constant and conjunct per activation the rule routes
  to them, over its executed op / VJP (identity, relu, relu6, hardsigmoid, hardswish, tanh, gelu, gelu_tanh, silu,
  sigmoid, sin, bounded_decay); `act_bounded_forward` also covers relu6 and hardswish (upper bound only; hardswish
  two-sided for R ≤ 3); `bounded_decay_forward` the executed capped gate.
  `act_softplus_lipschitz`: the executed softplus, with a straddling-fraction floor (rare threshold straddles).
  `act_sqrt_backward_lower`: on positive inputs, gradient mass on bounded entries gives a matching lower bound.
  `Premises.singleSupport_sound` checks the dense arithmetic domain for stated reduction floors, not the floor itself.
  Exact gelu (round 3): x Φ(x) with Φ' = φ, VJP = Φ + xφ, −1/4 ≤ gelu' ≤ 5/4
  (`act_gelu_exact`); in `act_bounded_forward`, `act_lipschitz`, `act_backward(_adjoint)`, `act_kernel_pos`
- [x] norm (RMSNorm): mean(out²) = g² · ms/(ms+ε) ≤ g² (uniform gain; `rms_norm_output`)
- [x] norm with a non-uniform gain: mean(out²) = (Σ g_i² w_i)·ms/(ms+ε), w_i = x_i²/Σx² convex weights
  (`rms_norm_output_nonuniform`; the rule's "gain scale" reading is exact for a uniform gain, otherwise an
  upper bound by the largest entry)
- [x] l2 norm: Σ out² = g² S/(S+ε) ≤ g², entries |g| D^-1/2 (`l2_norm_output`, `Ops.l2normGain`; routes
  `primitives.norm.L2_SHIFT`)
- [x] gain / scale / reshape / expand: exact mean-square identities (`gain_forward`, `reshape_forward`, `expand_forward`)
- [x] add: sum of two (independent / aligned) tensors
- [x] mul (SwiGLU): E[(xy)²] = E[x²]E[y²] for independent x, y
- [x] rope: norm preservation and linearity (`rope_rotation`)
- [x] contract (scores): E[S²] = factor² d s_a² s_b² for independent mean-zero coordinates
  (`contract_init_forward`); self-contraction: E[S_qq] = factor d s² (`contract_self_diagonal`; the rule's `a is b`
  branch reads the row's largest entry, not its RMS). Round 3: with kurtosis κ, E[S_qq²] = factor²(d²s⁴ + d(κ−1)s⁴), so the
  diagonal is two-sided (relative spread √((κ−1)/d)); |S_qk| ≤ √(S_qq S_kk), so the reading bounds every entry up to the
  row-norm ratio (exact after qk-norm)
- [x] softmax: constant scores give exactly 1/(q+1) on the q+1 unmasked keys, 0 ≤ p ≤ 1 for any scores
  (`softmax_uniform_init`; row sums to 1: `causalSoftmaxRow_sum`); forward and delta read it
  `Core.Term.RowSlope.same_sound`: equal certified logit slopes modulo row constants give equal TermEval values
  and VJPs over ℝ on a nonempty axis; `fixed_sound` gives a constant and zero VJP for fixed roots, including
  the simplex sum (`simplex`).
- [x] spread attention (P42, `SpreadAttention`): repeated keys with equal in-class scores and every class >= delta K give
  P_max <= 1/(delta K), K_eff >= delta K (sharp; `softmax_repeated_key_spread`, special case of SPREAD_ATTENTION); weights
  in [a/K, b/K] give a/K |v - mean v| <= |J v| <= b/K |v - mean v|, so the two-sided derivative needs noncancellation
  (necessary and sufficient; constant and two-type counterexamples: `softmax_derivative_noncancellation`)
- [x] head scores (P43, `HeadScores`, `head_softmax_extremes`): causal weights P_k = P_j e^(s_k - s_j), so a row of score
  range R has smallest weight <= e^-R; a tied group's 1/|G| is attained as its score -> infinity (tied keys: SpreadAttention)
- [x] head shares (`head_share_sup`): per-head shares <= beta of q, k, v and their changes give `HeadSup beta`
- [x] attend: E[(Σp v)²] = (Σp)²m² + (Σp²)s² for independent values (`attend_mean_plus_noise`)
- [ ] Instantiate the conditional score and viewed-value laws on executed graphs. `blocksWitness_sound`
  checks the ordinary dot-product term and retained post-transform moments; `pair_rms` proves both sides
  given those moments. `rotated_projection` supplies isotropy for uniform gain, not the uniform lower bound.
  `ValueRows.view_sound` and `column_sound` prove the index and one-hot actions; `lead_sound` proves
  the graph path. Still needed: concentration of the lookup and mixed entries in `value_lower`.
- [ ] Connect the additive carry and fixed-id checks to the network Gram law (trusted).
  `Overlap.carried_sound` proves the path; `gradOf_stream_bound` checks the depth bound under local upper laws.
  `stream_gram_lower` and `id_gram_lower` are conditional inequalities. First missing: joint row flips for projected writes.
- [x] residual: stack E[out²] = x0² + L a² s² for independent branches at init (`residual_forward`)
- [x] normalized residual (nGPT): output RMS 1 (deterministic, eps stated)
- [x] lerp, offset, concat, expand (HDiT ops)
- [x] concat as the exact size-weighted mean square, ms(cat) = Σ size_i ms_i / Σ size_i: per part scale_i +
  (size_i − total)/2, two-sided up to the number of parts (`concat_forward`, the concat rule set for forward and
  delta; round 2: was the max over the parts, which over-estimates a small part at a large scale). Backward: each
  part gets its slice of g, read as g (`reshape_forward`'s slice; g's entries alike over the parts, as at init), and in
  training also g + x_i − x_cat (a downstream grown weight's part of g ∝ cat(xs); stated `INPUT_PROPORTIONAL_UPDATE`:
  a column-normalised consumer leaves the slices alike, findings 2026-10-29); total = the largest part's size
- [x] gain / lerp deltas: the exact product identities with the second-order terms (`gain_delta`: [σ+dx, μ+x, grown+dx];
  `lerp_delta`: + grown+db, grown+da, with a proved 7-term mean-square bound; round 2: the rules had only the
  first-order terms). Changes the learned logit scale's step from n^1/2 to 1 in `deep_transformer(logit_scale=True)`
  (pre-norm and normalized stream): its input (μP logits) is n^-1/2 at init but changes by Θ(1)

## L2 — backward rules (`rules.backward`)
- Scalar charts (`Chart.profile_sound`): the real reverse tape agrees with forward selection everywhere
  (pointwise max/min split ties equally), and with the derivative off a countable set of transverse ties.
  The torch boundary is differential-tested; moment and secant transfer still require `CHART_LAW`.
- [x] linear: `Ops.linearT` is the adjoint / VJP of `Ops.linear` (`linear_backward_adjoint`, HasDerivAt);
  E[(Wᵀg)_j²] = k² s² Σ g_i² for W independent of g (`linear_backward_random`, gradient-independence
  stated as an assumption); grown aligned part (a xᵀ)ᵀ g = x (a·g) (`linear_backward_aligned`; flat / sign
  / independent structures still go through `update_gains`)
- [x] Tall Gaussian transpose (`tall_backward_scale`): for fan-out a ≤ ρ b, b = fan-in, ρ < 1, all signals at once
  have CLT mean-square scale up to fixed factors outside probability 3 exp(−b). `Spectral.reading_sound` on growing
  fan-in rays requires a limiting gap, not necessarily a tall base: a strictly smaller output power suffices.
  Each nonshrinking extent must have its declared leading size. No per-coordinate coefficient or square-limit band.
- [x] Per-token step-zero transpose in a checked explicit suffix: `Token.signal_local` factors the
  partial derivative of a sum of per-token losses through one product row. `Spectral.Site.band` uses
  the finite monomial envelope; `Site.limit` allows rounded leading sizes and polynomial counts.
- [ ] Instantiate the suffix law on arbitrary traced reverse programs. First missing: equivalence of
  their pullbacks to these partial derivatives (including custom gradients). No training law follows.
- [x] norm backward (rms and l2): `Ops.rmsnormVjp` / `l2normVjp` are the VJP (HasDerivAt); exact
  mean(dx²) = mean(u²)/(ms+ε) − T²(2 − ms/(ms+ε))/(n²(ms+ε)²), T = Σ u x, so ≤ mean(u²)/(ms+ε) with
  equality iff T = 0 (`rms_norm_backward`, `l2_norm_backward`); the rule reads the bound (over-estimates a
  radial gradient; in exponent only when a consumer reads the output's magnitude, findings 2026-10-29)
- [x] norm backward (centred; differential-tested for LayerNorm): `Ops.layernormVjp` = centre ∘ rmsnormVjp(·, centre x)
  is the VJP (`layer_norm_backward_adjoint`); exact mean(dx²), ≤ mean(u²)/R², a constant u gives dx = 0, and
  ≥ (1 − c) mean(u²)/R² when u's share in span{1, centre x} is ≤ c (`layer_norm_backward`); at init
  E ms(dx) = (1 − (1 + r(2 − r))/n) s²/R² (`layer_norm_backward_lower_init`)
- [x] contract backward: `Ops.contractBackA/B` (VJP, `contract_vjp`): da_q = Σ_k dS_qk b_k over the keys,
  db_k over the queries; E[da²] = factor²((Σ dS μ)² + (Σ dS²) s²) ≤ … (Cauchy–Schwarz; coherent T², independent
  T) (`contract_backward_keys`, `contract_backward_queries`); readings are upper bounds attained when aligned
- [x] softmax backward: `Ops.causalSoftmaxBackRow` is the VJP and (symmetric Jacobian) the JVP; rows sum to 0;
  at constant scores dS = (dP − mean dP)/(q+1), Σ dS² ≤ Σ dP²/K² (`softmax_derivative`). Round 3, any scores:
  Σ dS² = Σ P_k²(v_k − D)² exactly, ≤ ¼ Σ v²; worst-case gain Θ(p_max(1 − p_max)) (upper bound and attaining v);
  random v: gain² ~ 1/(K K_eff). So the rule's −keys reading holds for spread rows (p_max = O(1/K)) and saturated rows,
  but under-estimates by up to (1 − μ) keys when p_max = K^−μ, 0 ≤ μ < 1: it assumes spread attention (engine finding 1);
  through attend the W_q / W_k lrs still hold (findings 2026-10-29)
- [x] attend backward: `Ops.attendBackV/P` (VJP, `attend_vjp`), mean-plus-noise second moments with
  Cauchy–Schwarz bounds (`attend_backward_values`, `attend_backward_probs`)
- [x] mul / gain / residual / expand backward

## L2 — update response (`rules.update_gains`, the optimizer calculus)
- [x] aligned update action: (a xᵀ) x = a ‖x‖² (deterministic)
- [x] independent update: E[(D x)_i²] = k² s² Σ E x_j² (`independent_update_action`)
- [x] sign (Adam) update coherence: Stein's lemma proved (`sign_stein_identity`); exact second moment, exponent reading up to constants (`sign_update_coherence`); coherent
  part ~ P_eff^-1/2 (findings: "Theory of Adam's update coherence"). Round 3, beyond step 1: for a gradient direction
  fixed across steps the executed Adam step is ρ_t sign(G) (ε = 0), so the identity holds with ρ_t² (ρ = 1 for a
  constant scale). Not covered: directions changing between steps (that this acts like a larger P_eff is a hypothesis)
- [x] Round 6 (T3), the sign / Adam update at K > 1 positions (`claims/adam_positions.py`, `Proofs/AdamPositions/`), in a Gaussian
  leave-one-out model (the K uses' inputs at one coordinate are <A_k, Z_j> with iid Gaussian Z_j; the row's backward signals
  sum into G_j): Stein's identity for linear functionals of standard Gaussians (`positions_stein`); the exact second moment of
  the action, the per-coordinate coherence (the hypothesis of `sign_row_action` met with equality, P = (π/2) P_eff), and the
  mean-square error of the coordinate average (`positions_sign_action`); any bounded step, with the sign the maximally
  coherent one (`positions_step_bound`, Adam with damping eps); the unbounded epsilon-dominant linearisation G/eps has
  exact fourth-moment action and mean-square laws with the same P_eff dilution (`positions_linear_step`); P_eff = S_qq w / γ² as a functional of the covariance and
  the backward signals: ≥ 1 by Cauchy-Schwarz, K for independent equal uses, K/(1+(K-1)ρ) ≤ 1/ρ for equally correlated uses,
  the π-factor size certificate of the gain (`positions_effective`); witness on the product Gaussian space
  (`positions_witness`: the headline identity for two independent uses, n(n-1)/π + n, for every n). What this says: the
  engine's law holds exactly in the Gaussian leave-one-out model. P_eff is defined in the model as S_qq w / γ², so the
  agreement is close to definitional; the P_eff of a trained network is not addressed. Not covered: directions changing
  between steps, non-Gaussian inputs, or trained networks beyond the TP step (engine finding 6 narrows to this).
- [x] flat / orthogonal (Muon): ‖Qx‖² = ‖x‖² − ‖x − QᵀQx‖² (rows orthonormal), the maximum gain on the row space (`flat_update_action`)
- [x] calculus entries (`tensor_engine/calculus.py` computes them from `claims/calculus.py`; statements are about
  the mathematical transforms, with numeric checks against the executed `torch_optim` code in
  `tests/test_claims_calculus.py`):
  - [x] Identity: SGD momentum buffer is the exact geometric sum, degree 1 in the gradient (`sgd_momentum`)
  - [x] Elementwise: executed Adam step |m̂|/(√v̂+ε) ≤ a gradient-independent constant, degree 0 (`adam_step_bound`;
    round 3: uniform in t for β1² < β2, ≈ 31.8 at (0.9, 0.999); a constant gradient gives g/(|g|+ε) exactly; one-sign
    gradients with bounded magnitude ratio make it two-sided. Zero-mean sign-flipping gradients not covered); sign
    entries ±1, scale-invariant (`sign_step`)
  - [x] Orthogonal: ‖U diag σ Vᵀ‖_F² = Σσ², = r s² when flat (`spectral_entry_scale`: −max/2 or −(fi+fo)/2). Round 3,
    how far the executed Newton–Schulz realises s = 1: orbit bounds min(3.21^k t, 0.68) ≤ p^k(t) ≤ min(3.4445^k t, 1.21)
    (constants read from `newton_schulz_band`), explicit step count for a band, and Frobenius bounds on the executed
    output. Normalisation alone gives no t_min: the fixed 5 steps cover a flat spectrum up to r = 500² = 250000
    (proved), and give −rank/2 instead of 0 as r → ∞ (engine finding 2)
  - [x] Kronecker rank one: cfc f(GGᵀ) G cfc h(GᵀG) = f(λ) h(λ) G, λ = ‖G‖_F², incl. the damped root
    (`kronecker_rank_one`); full rank via the spectral power on the range (`kronecker_singular_map`,
    `gram_eigenvalue`, `flat_singular_value`)
  - [x] Rotated rank one: two-sided SOAP on a rank-one G gives the unit rank-one (a/|a|)(b/|b|)ᵀ
    (`rotated_rank_one`). Round 3, what `spread` measures: in any orthogonal bases SOAP's first step has
    ‖S‖_F² = #{nonzero rotated entries} (ε = 0; a soft count for ε > 0): r in paired singular bases of a rank-r G, up to
    r² for a flat spectrum (`eigh` mixes a repeated eigenspace), and the two sides separate exactly for a rank-one G in
    any bases; one-sided SOAP on rank one: (a/|a|) sign(b)ᵀ. The measured (0.75, 0.2) with EMA statistics is not fixed
    by this theory and stays a structural input (engine finding 5)
  - [x] Grafted: ‖(‖A‖/‖B‖) B‖_F = ‖A‖_F (`graft_norm`; spectral = Frobenius needs low stable rank, assumed)
- [x] calculus eps: Adam / Adafactor (`adam_damping`, degree 1 / 2, + executed `Ops.adamUpdate` scaling), Muon
  (`orthogonal_damping`), Shampoo (`kronecker_damping`), grafted; SOAP (round 2: `rotated_damping`, two-sided and
  one-sided on a rank-one G, step 1; matches the executed `torch_optim` SOAP; routes `calculus.Rotated.eps`; the
  spread reduction is an assumption)
- [x] Newton–Schulz: the executed `orthogonalise` maps singular values exactly by the quintic (`newton_schulz_spectral`); after ≥ 5 steps they lie in [0.68, 1.21] for t ≥ 1/500, below the linear crossover 3.4445^-5 ≈ 0.00206 (`newton_schulz_band`, with growth ≥ (321/100)^k t below the band) — NOT unit; differential test ≤ 4.5e-15 (or: a bound on the singular
  values after 5 steps) — ties `orthogonalise` to the Orthogonal transform

## L2 — first-step coefficients (wave 2, T11: `claims/step_constants.py`, `Primitive.first_step`, `Transform.first_step`, `step_constants.py`)
New area `StepConstants` (`Proofs/StepConstants.lean`, `Proofs/StepConstants/{Gain,Expect,Chi,ChiMean,Coherent,Softmax,Wishart}.lean`, `Generated` /
`Axioms/StepConstants.lean`); 9 claims, axioms propext / Classical.choice / Quot.sound only. The engine's `step_constants` functions read them.
- [x] Gaussian atoms: E abs S = sqrt(2/pi) sqrt v, E S^2 = v, E S sign S, sign^2 = 1 a.s. (`step_gaussian_atoms`; `sign_mean` reads it)
- [x] Exact first-order gain and step size of SGD / sign / Muon for a rank-one gradient, over the executed `Ops.orthogonalise` (`step_first_order_gain`); p^5(1) in [0.69643, 0.69644] by exact rational arithmetic
- [x] Expected gains of Gaussian backward signals: E abs G_ij, E G_ij^2, E ||G||_1, E ||G||_F^2 (`step_gain_gaussian`; `expected_l1` reads it)
- [x] The sign step's function-space law from the Jacobian side, exact mean and second moment (`step_function_space_sign`; `sign_function_space` reads it)
- [x] The coherent function-space second moment of a step summed over K uses: second moment given the loss gradient, at least the independent part, per-term bound, the Jacobian-gradient covariance (`step_function_space_coherent`, `Coherent.lean`: `coherent_second_moment`, `coherent_second_moment_ge`, `coherent_term_le`, `jacobian_gradient_covariance`; `shared_factor` reads it)
- [x] The exact norm mean E ||x|| = |sigma| sqrt 2 Gamma((K+1)/2)/Gamma(K/2) for K >= 1 iid N(0, sigma^2) (`step_norm_mean`, `StepConstants.norm_mean_exact`, `ChiMean.lean`: product density, Mathlib's polar integration), with the Jensen upper and fourth-moment lower bounds as conjuncts; `chi_mean` is exact for integer K
- [x] Softmax backward second moment on the executed `Ops.causalSoftmaxBackRow` (`softmax_backward_second_moment`; `Softmax.claims` names it)
- [x] The readout's anisotropy (`readout_coherence`, `Wishart.lean`: `isserlis_four`, `quad_second`, `bilinear_second`, `wishart_moments`): E tr(W^T A W) = n tr A and E tr((W^T A W)^2) = n (n + 1) tr(A^2) + n tr(A)^2 for a Gaussian W and fixed symmetric A; `wishart_inv_width` and `logit_moment` read it
- [ ] The scalar quintic divided-difference identities (distinct and repeated-positive) are proved. The matrix
  Daleckii--Krein derivative, normalisation and zero cases, composition proof, and Stein bridge remain open.
- [ ] The population part of the loss gradient (`_loss_stat`, `population_gradient`): derived, measured, not in Lean
- [ ] The Gamma-matched root for heavy-tailed entries, the scale-mixture kurtosis rule, Muon's spectrum for K > 1 uses, the cross-use factors (`pair_correlation`, `action_ratio`, the block algebra of `use_kernels`, `ParamStep.coupling`): derived and validated, not proved
- [ ] First-step rules and claims for the 11 excluded primitive kinds and the 4 excluded transform cases (todo P0.7.6; reasons in `first_step_excluded`)
- [ ] The invariance sweep (`Primitive.invariance`, `onset.invariant_params`): the softmax shift invariance is tested against autograd; a Lean statement (a loss invariant to a key shift has gradient 0 there) is not written
Statement review (what each says; what it does not):
- `step_gaussian_atoms`: closed forms of Gaussian integrals only; real gradient entries are heavy-tailed (E abs / sqrt(E sq) < sqrt(2/pi)), so the sign constant over-estimates there and the engine corrects through the Gamma-matched roots, which are NOT part of the claim.
- `step_first_order_gain`: the executed ops for a rank-one gradient (ONE use). A weight used at K positions has a gradient of rank up to K: not covered (Muon's response for K > 1 reads a Gaussian-ensemble spectrum, unproved; `RankCap` brackets the step size). It is the first-order LOSS decrease, not "the function-space step" (reworded).
- `step_gain_gaussian`: the engine's model of a summed gradient with backward signals independent over positions (fails for repeated tokens, attention averaging, backward correlation: `effective_uses` = tr(Gamma S) replaces K outside the claim) and Gaussian given the forward (fails after step 1).
- `step_function_space_sign`: iid Gaussian Jacobian entries; in a real network the Jacobian is correlated across uses, so this is a lower bound, completed by `step_function_space_coherent`.
- `step_function_space_coherent`: the T3 Gaussian positions model with the stated cross-use covariance; it fails when the engine's S, Gamma, M, share (computed from the primitives' rules, not proved) are not the true cross-use covariance, for steps that are not sign steps (spectral steps use `ParamStep.coupling`), and past step 1.
- `step_norm_mean`: iid Gaussian inputs (fails for gelu outputs and heavy tails); the upgrade from the bracket to the exact value is the only change in strength.
- `softmax_backward_second_moment`: P deterministic, dP pairwise uncorrelated with equal variance (true at init when values are independent, false once trained values correlate).
- `readout_coherence`: Gaussian, independent entries, A fixed; true in the TP init, false after training (W and A correlate). The engine uses the ratio of the two expectations, not the expectation of the ratio (exact as dimensions grow, not at d 64: a stated approximation), and composes maps as independent.
- `RankCap`: a bracket of +-40% on the op, not a point estimate.
- `step_constants` itself is tests, not a theorem: validated against `measure_first_step` and the TP limit.

## Learning-rate transfer (`Proofs/LearningRateTransfer*`)
- [x] **Proved in Lean:** `tanh_uniform_squared_loss` gives compact-uniform convergence in probability
  for the executed Gaussian-initialized tanh MLP after every fixed number of squared-loss SGD steps.
  `tanh_argmin_transfer` transfers every compact argmin under a unique limiting minimizer; it is
  instantiated by `tanh_one_step_lr_transfer` (below).
  `executed_uniform_output` also covers bounded Lipschitz activations and bounded Lipschitz derivative
  functions, with a Lipschitz output-loss derivative. `TrainEquicont.tState_regular` proves a global
  stochastic modulus from the actual recursion: fixed-rate backward square-tail integrability upgrades
  to compact-uniform integrability after each step's mean-square equicontinuity proof. No pivot,
  random modulus, or uniform-error hypothesis remains in these network-level theorems.
- [x] **Proved in Lean (claim `tanh_one_step_lr_transfer`, `LearningRateTransfer/Instance/`):** unconditional
  one-step lr transfer for the executed Gaussian tanh MLP at target 1/512 on [1/2, 2]. The repo's T = 1 limit equals
  the closed law F(ηy) (transpose correction included), which has a unique root η* ∈ (1/2, 2) with |F − y| ≥ (y/2)|η − η*|,
  hence quadratic loss growth; a measurable argmin selector exists and every selector → η* in probability.
  `test_learning_rate_transfer_instance.py` checks the engine's μP rules execute this network (not a Lean theorem
  about `derive_for`). Open (`docs/research/lr_transfer_instance.md`): the rate at y = 1/512 (proved at y = 1
  below, O_P(n^(−1/3))).
- [x] **Proved in Lean (claim `tanh_one_step_lr_transfer_order_one`, `Instance/Window/`):** the same transfer at the
  order-one target 1 on [1/4, 5], which contains the frozen-kernel optimum 1/K ∈ [1, 3/2] (at T = 1 also the root of the
  linearisation): a unique root η* ∈ (3, 5), |F − 1| ≥ |η − η*|/1024 on [3, 5], F ≤ 19/20 on [1/4, 3], η* − 1/K > 3/2,
  and every argmin selector is O_P(n^(−1/3)) from η* (`RateOrderOne`: pointwise n^(−1/2) tails on an η-net plus the
  on-event η-Lipschitz bound). Route (p4b): a pointwise monotonicity criterion F′ ≥ 𝒩F/(J(1 + 2e + 2J²)) from
  Gaussian-smoothing inequalities (`Window/Kernel`, `Criterion`), one-dimensional integrands via an erf mixture with a
  1/1024 ledger (`Mixture`, `Ledger`), and an exact dyadic interval/2-jet quadrature certificate checked by `decide
  +kernel` (`Check/`, `Cert/`, generated by `tools/order_one_cert/generate.py`; 983 cells, 720 chunk theorems, ~2.5 min
  parallel build of `Cert/`). The window starts at 1/4 (p5c's every-horizon window; the rate's pivots degenerate at η =
  0, where σ = 0). Open: uniqueness and convergence on [0, 5] (|F| ≤ 3s on [0, 1/4] would give it without new cells);
  the n^(−1/2) rate (it would follow from a width-independent second η-derivative bound of the executed output on
  `initialGood`); p4b §7's family y ∈ [1/2, 1] (needs its (F/s)′ < 0 criterion and a certificate on [3/4, 4]).
- [x] **Proved in Lean (claim `tanh_lr_transfer_order_one_every_horizon`, `Instance/TransferEveryHorizon.lean`):**
  at target 1 on [1/4, 5], S_1 = {η*}, and for every horizon T ≥ 1 η* stays a root at every step t ≥ 1
  (`Expansion/Persist.lean`: a global state bound propagated over t steps on `GoodInit` gives |r_{t+1}| ≤ C_t|r_t| at
  every width, carried to the limit), so η* is a zero-loss minimiser of the T-step limit loss; every argmin selector
  of the executed loss converges to the limit argmin set S_T ∋ η*; the frozen-kernel loss (1 − ηK)^{2T}/2 has the
  unique minimiser 1/K (`FrozenKernel.lean`), so S_T ≠ {1/K}. At T = 2 see the next item (proved there: ρ, η* ∈ S₂ and
  J ∩ S₂ = ∅); open: any further localisation of S₂, and of S_T for T > 2 beyond ρ, η* ∈ S_T.
- [x] **Proved in Lean (claim `tanh_two_step_order_one_displacement`, `Proofs/LrTransferTwoStepCert.lean`, built by the
  non-default TwoStepCert library):** the two-step limit is the closed law f₂ (`limitingOutput_two_step`, every row of
  the 23-instruction program, `IdentifyTwo/`; pivots F ≠ 1, ω > 0); P5e's reductions (34), (35) (`TwoStep/Reduce.lean`).
  From the bounds: ρ ∈ (7/5, 7/4) a root with ρ − 1/K > 3/25, ρ ≠ η*; L₂ > 1/5000 on J ∋ 1/K, so S₂ ∩ J = ∅ and
  dist(1/K, S₂) ≥ 1/15000; executed argmins lie in J with outer probability → 0; ρ, η* zero-loss optima at every T ≥ 2.
  The bounds `TwoStepBounds` are checked in Lean (`TwoStep/Check/Final.lean`: `two_step_bounds`, sound fourth-order
  quadrature over the data `tools/order_one_cert/two_step_cert.py` writes to `TwoStep/Cert/`).
- [x] **Proved in Lean:** the one-step output has an explicit width-independent learning-rate Lipschitz bound
  on an initialization event whose probability tends to one (operator norm ≤ 8, readout mean square ≤ 2;
  `executed_lipschitz_of_initialGood`). `tanh_executed_random_lr_limit` covers arbitrary T and sample-dependent η_n
  converging in probability to a deterministic η₀, without independence or pivot assumptions; this does not imply
  compact-uniform convergence.
- [x] **Proved in Lean:** Gaussian hidden weights with zero readout (`mlpG`, one step, not the T-step `tState`
  network) reduce the executed first-step loss to (η qₙ − 1)²/2:
  `ZeroReadout.gaussianLoss_uniform_limit`, `gaussian_any_argmin_limit`, and `limitMoment_pos` prove uniform
  loss convergence and every global argmin → 1/q > 0. At a zero readout both hidden gradients vanish, so the
  hidden learning rates do not enter this first step (a step-1 fact, not a statement about later steps).
  `gaussianLoss_uniform_rate` proves root-n uniform loss tails; `gaussian_any_argmin_rate`
  and `gaussian_compact_argmin_rate` prove root-n argmin tails (compact intervals must contain 1/q).
  Constants are derived but not practical width certificates.
  The shipped engine supports this initialization and emits exponents (+1, 0, −1);
  `test_learning_rate_transfer_zero_readout.py` checks that bridge, not a Lean theorem about `derive_for`.
- [x] **Proved in Lean:** on the Gaussian linear SP witness after one step training all three groups (target −1, interval [0,2]),
  `SP.gaussian_sp_argmin_selection_contrast` proves the smallest measurable minimizer →P 0 while the largest does
  not →P 0 (`IsLeast` / `IsGreatest` of the minimizer set) (it is ≥ 1/100 with probability ≥ about 0.02). `gaussianMinArgmin_reciprocal_bound`
  gives P(minimizer > 1/n) → 0. The coefficient bounds behind both need n ≥ 10⁶ (`coefficient_bounds`).
  Collapse to zero therefore depends on the selection, against Hayou's `thm:std-noHP` (every argmin →P 0) with its
  footnote's trainable-endpoint extension (read as the common SP η on W_0 and V)
  (findings 2026-11-02 "SP's one-step argmin collapse depends on the selection").
- [x] **Proved in Lean (claims `sp_tanh_min_argmin_rate`, `sp_tanh_no_uniform_transfer`, `LearningRateTransfer/SPTanh/`):**
  the executed Gaussian SP tanh MLP (GenX net at raw rates η/n, η, ηn = lr η on u, A, v; any target, any T ≥ 1,
  loss minimised over [0, η̄]). For n ≥ 2/(Kη̄), K = χ + qβ, the measurable smallest minimiser has
  P(|nη̂_min − 1/K| > δ) ≤ D_T(y)/(n min(Kδ, ½)²) with explicit `rateConst`; so not every measurable selector
  converges to one η* > 0. Not proved: anything about other selectors (p6's order-one random branch and (1.2));
  D_T(y) ∝ (|y|+1)²; D_1(0) ≈ 3.2e5 (nontrivial from n ≈ 1.3e6 when Kδ ≥ ½), D_3(0) ≈ 1.4e8 (n ≈ 5.5e8); D_T grows
  like T²·4^T. The engine tie is `test_learning_rate_transfer_sp_tanh.py` (the engine's W_in / W_h1 init, SP's W_out
  init and shared lr), not a Lean theorem about `derive_for`.
- [ ] **Open, original Gaussian rate:** first missing lemma is a root-n quantitative bound for the
  **centered** learning-rate sensitivity or increments of executed output minus its limit, with uniform
  pivot control or rates through degenerate pivots. A common raw Lipschitz bound plus pointwise Chebyshev
  tails and an ε-net yields ε⁻³/n, not a root-n uniform error. The qualitative stochastic modulus supplies
  no shrinking-ε rate. Adam and growing T also remain open; first extend the executed recursion's
  continuity/tail bounds to the optimizer state, or control these bounds uniformly in T, respectively.
- [ ] **Open, original Gaussian exponent necessity:** first prove the limiting response after slowing a single
  group. At a zero readout the hidden gradients vanish at step 1, so the first-step loss cannot detect the hidden
  learning rates; this says nothing about later steps or the nonzero-Gaussian readout. Task 53's engine tie (a changed
  exponent sends η_n to 0 or ∞) is not done.

## L2 — input capture (`claims/capture.py`, `capture.py`; `Proofs/Capture.lean`)
- [x] Rule A (`capture_frame`): for every g, eps ≥ 0 and step count, the executed `Ops.orthogonalise` has
  (17/25)² ‖g u‖²/(‖g‖_F + eps)² ≤ ‖U u‖² ≤ (121/100)² ‖u‖², hence Σ_j ‖U x_j‖² ≥ (17/25)² γ ‖g‖_F²/(‖g‖_F + eps)²
  when every row has Σ_j (g_i · x_j)² ≥ γ ‖g_i‖²
- [x] Descent (`capture_descent`): ⟨g, U⟩ ≥ (17/25) ‖g‖_F²/(‖g‖_F + eps) for the executed op
- [x] Key null (`key_position_null`): `Ops.causalSoftmax` and the unmasked `Ops.softmaxRow` are invariant under
  row-constant score shifts (the engine's KEYS invariance per mask); the textbook softmax VJP sums to zero over keys
  and a key projection's gradient then annihilates position-constant input directions
- [x] Momentum ledger (`momentum_ledger`) and weighted Kantorovich (`depth_cone`)
- Statement review (what each says; what it does not): `capture_frame` and `capture_descent` are about the executed op.
  The key null's VJP parts take the textbook VJP as given (it is not derived from the executed op's derivative).
  `momentum_ledger` is about an abstract normed space and projection, for any taps-plus-geometric-tails filter from a
  zero state (its closed-form constant is sum_k k |h_k| when the tails share a sign past the taps, an upper bound
  otherwise), plus a first-step term e_T G_0 (MARS's uncorrected step: e's closed form); the leak premise, the
  unit-DC-gain normalisation and F are the engine's stated premise, and with eps > 0 the executed and stated
  normalisations differ. `depth_cone` is a pure inequality; connecting the executed update to the
  residual tangent, its sign and support, and its PSD-kernel conditioning remain stated. Rule B's centred-gradient
  identity and bound are also stated, not derived. The engine prints the frame and descent constants in its
  certificates; no coefficient depends on them. Open: these witnesses and a population frame gap from the graph.

## L2 — schedules (`sde.py`)
- [x] sde exponents: 8 `sde_*` claims (steps, gradient noise, moment candidate, transform and horizon response,
  fixed-filter mean response, integrated covariance and matching); `sde.schedule` computes from all but
  `sde_gradient_noise`, which is cited
- [x] gradient noise scale (2026-10-04, PR #3; `Proofs/SchedulesNoise.lean`): `gradient_noise_scale_identity_holds` (one
  minibatch SGD step on a quadratic: the exact expected change, the unique minimiser ε* = ε_max/(1 + B_noise/B) and its
  minimum, the steps / examples hyperbola with its limits) and `gradient_noise_scale_scaling_holds` (the denominator
  within a factor 2 of max(1, B_noise/B)). SGD on a local quadratic only; Adam's metric-weighted B_noise is not claimed.
  `sde.regime` / `TrainingScale.measured` read it
- [x] weight decay equilibrium (2026-10-04, PR #3; `Proofs/SchedulesWd.lean`): `weight_decay_equilibrium_identity_holds` (the
  exact norm recursion of coupled decay with orthogonal constant-norm updates, its limit, the decay that places the
  equilibrium at a given radius with its two-sided bound, the sphere lr-rescaling identity, and the correlated-step
  limit derived from the vector recurrence plus the geometric-correlation closed form) and `weight_decay_equilibrium_scaling_holds`. Part (a)
  assumes per-step ⟨W, u⟩ = 0 and constant |u|; part (d) exposes momentum's lag correlations and the long-run
  `U sqrt(K)` step size. `Optimizer.weight_decay` reads it. `weight_decay_equilibrium_nonvacuous` (2026-12-07):
  part (a)'s premises (`SchedWd.PartAPremises`, shared with `part_a`) hold off the equilibrium; part (a) only
- [x] decay coherence (P46, 2026-11-10; `Proofs/Decay.lean`): `decay_tangent_momentum` (scale invariance gives tangent
  gradients; one-pole linear momentum at fixed beta in [0, 1) with |m_t|^2 -> U^2, or its expectation, has
  K = (1+a beta)/(1-a beta), proved per use as `DECAY_EQUILIBRIUM_TANGENT`; exact witness in ℂ),
  `decay_coherence_certificate` (energy balance, c_eff from K, K's attained bounds, the biased-sign numeric witness),
  `decay_radius_branches` (radius with a radial share, target-decay roots, the - root negative),
  `decay_adam_tangent_orbit` (exact stationary-buffer positive-eps Adam orbit on a scale-invariant loss, its H and b
  exist: tangency does not protect Adam), `decay_box` (|W_t - a^t W_0| <= eta U (1 - a^t)/(1 - a), attained; the horizon edge and the
  exact-retention fixed-point crossover inverted for the size ratio r; read by `decay_reading`)
- Round 6 candidates (T7; none done in Lean; `Rotated(decay=...)` computes its spread from `gradient_spectrum.spread_exponent`, which is not a
  claim, so `tests/test_claims*.py` are unaffected):
  - [ ] majorisation of the overlaps (exact, finite size; easy): for an orthogonal O and any λ, Σ_i (Σ_j O_ij² λ_j)² ≤ Σ_j λ_j² (Jensen per row
    plus doubly stochastic columns); the theorem behind "a sample eigenbasis never has a smaller PR";
  - [ ] quadratic-form moments (exact): E[(zᵀAz)²] = (tr A)² + 2 tr A² for z ~ N(0, I), and E (tr A)² = t1² + 2 t2 / P, E tr A² = t1² / P +
    (1 + 1/P) t2 for A = X Xᵀ / P (likely derivable from the existing Gaussian-moment claims);
  - [ ] the exponent rule spread = clip(2 (1 − a), 0, 1): power sums Σ_{i ≤ n} i^-a and Σ i^-2a as `Rules.SizeTheta` bounds on a growing ray
    (a < 1 / 1/2 cases; non-vacuity witness with a = 5/8);
  - [ ] Adam's early second moment: N_00 = 1 (a sign), the Laplace identity E[m_i m_k e^{-s v_i - s' v_k}] = Π (1 + 2 l_j)^(-1/2) Σ a_ij a_kj /
    (1 + 2 l_j) (a Gaussian-integral lemma), and the second-order closed form (Wick identities E g_a g_b (g_j² − 1) = 2 δ_ab δ_aj,
    E g_a² (g_j² − 1)(g_l² − 1) = 2 δ_jl + 8 δ_aj δ_al);
  - not formalizable as exact statements: the deterministic equivalent (a limit in n, N → ∞ at fixed ratio) and the Gaussian assumption on gradients.

## L2 — Adam's batch / duration rule from Gaussian innovations (`claims/adam_sde.py`, `claims/post_filter.py`; task 47)
One coordinate of the shipped Adam step, frozen parameter, iid Gaussian innovations; the theorem and its paper proofs are in
`docs/research/adam_sde_theorem.md`. `Elementwise.response_claims` names 15 of the 22 AdamSde claims and the three
AdamSdeLimit ones (rule bridge, read by `sde.schedule`: the tie, centring, scale invariance, susceptibility and its
bounds, linear response with its β-free forms, integrated covariance, cross covariance, Var M_K ≥ K, and the three
e-free claims `adam_sde_limit_classes` consumes). Not read: the denominator moments / window and EMA ρ (research), EMA Λ
(context only: the engine's window is β2 > 0), and the two general-rows e-free lemmas (consumed through their EMA
forms). No rule changes.
- [x] AdamSde, 22 claims: scale invariance of the law in (f/s, ε/s) (`adam_sde_scale_invariance`); zero offset at every
  batch size for independent sign-symmetric laws, not nec. identical (`_centring`); the steps' cross covariance
  (`_cross_covariance`); R'(0) = J (`_susceptibility`); |R(r) − Jr| ≤ (1 + 2Λ)r²/e² (`_linear_response`); J's Jensen /
  1/e / concentration / e-free bounds (`_susceptibility_bounds`); the denominator's exact second and fourth moments
  (`_denominator_second_moment`, `_fourth_moment`) and the union bound over a window (`_denominator_window`, sufficient
  only); Var S_K two-sided bounds and the e-dependent identification with Var M_K (`_integrated_covariance`); Var M_K ≥
  K (`_var_m_lower`); ρ_t² of the EMA rows (`_ema_rho`); Λ_t bounded iff β1² < β2 (`_ema_lambda`); the tie of the
  frozen-parameter model to `Ops.adamUpdate` for constant betas (`_executed_tie`); E[1/V^p] ≤ 1/Π_{j<p}((m − 2p +
  2j)c_*), the χ²_m moment, from m > 2p weights ≥ c_*, any shift (`_neg_moment`), uniform for the shipped rows at
  t ≥ 2p + 1 with K_p = ((2p+1)e^{1/β_min}/β_min^{2p})^p/Π_{i<p}(2i+1) (`_ema_neg_moment`); the Λ-free |R(r) − Jr| ≤ max((1 + 2√(2K))/e², 3/e)r² given E[1/V(s)] ≤ K on |s| ≤ 1
  (`_linear_response_uniform`); for the shipped rows at t ≥ 3, K = 3exp(1/β_min)/β_min², uniform in t, K and β1
  (`_ema_linear_response`); the engine reads these, so its derivation gate is β2 > 0. AdEMAMix's remainder is β-free the
  same way (`adam_sde_mixture_linear_response`, all steps with the 1/e² remainder; e-free J at t ≥ 2 and remainder at
  t ≥ 6, `adam_sde_mixture_efree`, and diffusion, `adam_sde_mixture_covariance_efree`). e-free (read through `adam_sde_limit_classes`): J ≤ √(3K₁),
  |R(r) − Jr| ≤ (K₁ + 2√(2K₃))r² on |r| ≤ 1 (`_linear_response_efree`; shipped rows, t ≥ 7:
  `_ema_linear_response_efree`) and S(0) ∈ L², √Var S(0) ≤ (3K₂)^{1/4}√(Σ W²) + early term (`_integrated_covariance_efree`; shipped
  rows: ≤ (3K₂)^{1/4}√(6K) + 8/β_min^{3/2}, `_ema_integrated_covariance_efree`).
- [x] AdamSdeLimit (`claims/adam_sde_limit.py`), part E on the executed step (K `Ops.adamUpdate` steps at a frozen
  parameter, iid N(0, 1) innovations, weak force r = φ/√K, eps = e s co-scaled with the noise): K ≤ Var M_K ≤ 6K for
  every β1 (`adam_sde_limit_column_sums`); for any β1(K) ∈ [0, 1), β2(K) ≥ β_min > 0 (fixed, hybrid and slow clocks
  alike), every φ ≥ 0, e > 0 and K ≥ φ², explicit bounds φ√K/(√3+e) − O(1) ≤ E S_K ≤ √(3K₁)φ√K + O(1),
  √Var S_K ≥ √K/(√3+e) − √6Bφ − 12√Λ, Var S_K ≤ C(φ)K + O(1), all free of e, and Var S_K ≥ K/(√3+e)² at φ = 0 for every
  K, so drift / diffusion of η_K S_K are Θ(1) iff η_K ∝ K^(-1/2) (`_classes`; D4 lower by fibrewise Stein on the line
  derivative's ξ_k-slope, `AdamSdeLimit/Coord.lean`, `Step.lean`, `Efree.lean`); retention (1 − λ_K)^K in (0, 1) iff
  λ_K ∝ 1/K (`_decay`). Θ only (no limit constants); at β_min = 0.999, φ = 1, e → 0 the lower bounds turn positive at
  K ≈ 2.4·10⁴ (drift) and 1.4·10⁷ (diffusion, growing like (φK₃)²; table in the theorem note's D4); ε ∝ s is only the "if" direction (`adam_sde_scale_invariance`), strict dependence on e is paper-only. The
  β-clock exponents (the frozen model is indifferent to the clocks) and the moving-parameter limit are not claimed.
- [x] PostFilter Muon, M1 on `Ops.orthogonalise` (`post_filter_muon_odd`, `_scale`, `_zero_mean`): oddness, scale
  covariance with ε co-scaled, zero mean under a negation-invariant law; the descent step in expectation E⟨G, Φ(G)⟩ ≥
  (17/25) E[‖G‖²/(‖G‖+ε)] > 0 (`_descent_mean`); and, for iid N(0, v) entries, the per-entry derivative of τ ↦ E Φ(G +
  τE_ij)_ij at 0 equals E[G_ij Φ(G)_ij]/v, so tr J = E⟨G, Φ(G)⟩/v > 0 (`_susceptibility_trace`).
- Open (paper proofs only; the missing lemmas):
  - the sharp (1−β2)·log N regime: Bernstein tails for weighted χ² (C5) and the block converse (C6);
  - D3: the Var M_K asymptotics (K + (π²/6 + o(1))/(1−β1); v(κ) for the slow class) and Var M asymptotics beyond Θ(K);
  - the moving-parameter SDE limit and the β-clock exponents; non-Gaussian innovations;
  - Muon: J = jI by Schur for O(m)×O(n) (Theorem I), the Gaussian heat equation in Σ for near-isotropic J (Theorem P),
    Mehler / Hermite chaos for Γ (positive integrated covariance); the 2×2 counterexample stays a rigorous mpmath
    interval enclosure (`experiments/muon_susceptibility.py cert`), not Lean;
  - Adafactor: the claims restated for a general scale-covariant ψ (its factored second moment and ε on g² are outside
    the entrywise form); Adam-mini: a remainder free of the block width (a block's response to its entry's own mean
    shifts part of V);
  - Lemma N's sharper constants (Lean has the block form for every p, `adam_sde_neg_moment`), the e-free O(ρ) / O(ρ²)
    forms and C^∞ of R (unused).
## L2 — frontier primitives (2026-10-03, branch `frontier-arch`; areas Routing, StreamMix, Recurrence, Compression, DepthMix, UpdateNorms)

Every claim the new primitives and transforms read is proved, with no sorry; the axioms are only the standard
three. By area:
- **Routing:** normalised top-k weights; the second moment of a weighted sum of uncorrelated selected members; the
  sparse-RMS and sparse aligned sums (Cauchy-Schwarz over the support); the softplus / sqrt(softplus) router scores;
  the routed selection count's mean, variance and max bounds (`routed_effective_positions`, 2026-10-24; its coherence
  step is stated); the weights' change split along the output gradient (Pythagoras) and its two parts' moments under
  the router's own descent on i.i.d. Gaussian values (`route_weights_split`, 2026-11-04, Isserlis): raw values
  (u = 0) with per-member rates, (Σc)² + 2Σc² along and (D − 1)Σc² off; values centred at their mean under uniform
  weights, (k − 1)² + 2(k − 1) and (k − 1)(D − 1) (the selected-mean centering's two factors); their ratio to a member's term within [1/3, 2] of k²/D + k. Stated:
  the descent (`router's own descent`), its upper-bound reading for updates summed over positions (`summed router
  update`); not formalised: the rotation to a basis whose first vector is ĝ.
- **StreamMix:** coherent / orthogonal weighted sums and their VJPs. Sinkhorn: unit column sums (eps = 0), entries in
  [0, 1], cross-ratio bounds, one ε step's derivative along any positive curve (relative form, chains over steps);
  the executed eps-final map (`sinkhorn_executed`, 2026-10-14): `Ops.sinkhorn` itself is positive with column sums at
  most 1 - eps / (n (1 + n eps) + eps), the last step's entry floor from the iteration-uniform invariant, the
  resulting defect band, and the final column-sum map's eps-scaled derivative and Lipschitz bound.
  Column-substochastic transport (max over streams forward, sum over streams backward, products); the streams'
  deviation from copies contracts by 1 - n delta - eta_lo with forcing (eta_hi - eta_lo) |mean|
  (`hyper_stream_deviation`); a change splits into its action on the deviation and its column sums times the mean
  (`fixed_sum_annihilation`). Spectral view (`spectral_view.md` §1 lists the theorems): S1, S2′(a), and S2's round with
  its executed ε = 0 floors. Open: S2 composed over rounds at ε = 0.
- **SinkhornSensitivity** (p19, on `Ops.sinkhorn`, 0 < ε < 1, |Z| ≤ H, real arithmetic): S3 |D log M_K| ≤ 2 + 8/δ;
  the column value |c_K − (1 − ε)| ≤ ε D/(h+ε) q^(K−2); (H_osc); S5b |D c_K[E]| ≤ ε C₁ (1 − δ(ε, H+1)/2)^(K−1) for
  |E| ≤ 1 (ℓ1 over the logits), C₁ n-free and K-free (ε ≤ ½: `sinkC1Bar`). The rate is at H + 1 and C₁ is loose
  (Taylor route, not p19's fixed point). The copy rule reads it (claims.SINKHORN_COLUMN_SENSITIVITY).
- **Recurrence:** the scan's exact unrolling; the erasure's contraction (0 <= e beta, e beta |k|^2 <= 2); the state
  bound; the readout's moment; the VJPs in q, v, k, beta, decay; short-conv window moments; the bounded-decay gate.
  Lean covers the uncapped real core; Python tests cover the executed cap.
- **Compression:** block softmax weights and derivative; the convex mean plus noise; the sink normalisation; key
  restriction and visible counts.
- **DepthMix:** uniform weights at a zero query; the spread of weights.
- **UpdateNorms:** the RMS of a full-rank orthogonal matrix; the Sinkhorn-balanced update's unit rows, diagonal
  form and rank-one sign; QK-Clip's exact bound.

Since done (`docs/done.md`):
- executable `Ops` with Lean-vs-torch differentials for the delta-rule scan, Sinkhorn projection and hyper-residual
  mixing ("P0.8.1 frontier executable ops", 2026-10-11), and for pool and depth_read (`Ops/ConvexRead.lean`,
  `tests/test_lean_differential_attention.py`, task 72); route has no executable `Ops` yet;
- rule-model constructors for the new kinds ("P0.8.1 (2026-10-10/11)", "P0.8.1 partial (2026-10-08)"); their soundness
  proofs remain open (todo P0.8.1);
- every primitive's Tensor Programs limit (T12, "Tensor Programs limits for every primitive").

## CHAIN contraction certificates (P505–P507; `Proofs/Dobrushin.lean`, `Core/Dobrushin.lean`)
- **Dobrushin** (proved): rows summing to 1 contract oscillation by δ(P) = 1 − min pairwise overlap, the least such
  constant (`dobrushin`, `delta_le_overlap_iff`, `delta_optimal`); entry floor α/|J| ⇒ δ ≤ 1 − α; `stochastic_chain`
  feeds `chain_bound` with ρ_t = δ(A_t). Floor decider `Core.Dobrushin.check` / `checkExp` with `check_sound`,
  `chain_memory` (a `gap` factor of `Core.Memory`) and `sinkhorn_floor` (executed Sinkhorn at ε = 0, any K). Open: a
  core query and an engine reader (the decider is outside `Core.Api`).
- **Near-identity mixers** (proved, `HyperDepth/NearIdentity.lean`): `near_identity_budget` (Σ q_t ≤ c ⇒ e^c × marginal);
  `hyper_stack_budget` / `_near_identity` on `Ops.hyperUpdate`; `hyper_stack_lr` (r ≤ −1 − a − s ⇒ budget n H K) and
  `hyper_stack_lr_sharp` (sign-like steps grow n H K L^(a+r+s+1)). Not read: replacing hyper_residual's
  "constrain it with g.sinkhorn" refusal needs a mixer-lr desideratum row and a feedback premise for state-dependent
  mixers (first missing lemma: a producer rule bounding a learned mixer's stream Lipschitz cost).
- **Sinkhorn** (proved): `potDeriv_osc` and `potDeriv_second_uniform` now run through `Chain.dobrushin` and
  `contractive_invariant` (SINKHORN_COLUMN_SENSITIVITY re-credited, statement unchanged);
  `SinkhornSensitivity/EnergyChain.lean` gives the K- and n-uniform Frobenius gain e^B e^(4H)/n of `Ops.sinkhorn`
  (`sinkhorn_chain_jvp`, `_vjp`, `_delta`), now cited by SINKHORN_STEP_DERIVATIVE's prose. Open: register it as a claim
  the primitive's delta/backward read (it cannot fold into the one-step identity: import cycle). Leakage is a mass bound
  δ cannot give (identical rows have δ = 0): `sinkhorn_stack_response` is its depth chain; SINKHORN_STACK_SUP's proof
  can migrate onto it.

## L1 — solver

Broadcast gradient replay (`Proofs/Core/Broadcast.lean`): under `meanFree`, the rule evaluator gives the independent
term at every resolved relative mean at most 1 or absent (`meanFree_every`), including the untaken choice at init
(`agreeingReads_subst` under `Env.Fixed`).

- [x] Stream fixed points (`Fixpoint`): at one ray, with slopes >= 0, `_holds`' piece test is the pre-fixed
  inequality, the least pre-fixed candidate is the least fixed point of the floored max-min-affine map, a pre-fixed
  candidate has a least one and none means no pre-fixed point (`_least_candidate`, `Diverges`), and `_least`'s fast-path
  `lower` is the least pre-fixed point; Bekić's principle for two blocks on a complete lattice, and its pre-fixed bound
  from pre-fixed stage bounds (`least_fixed_point`, `bounded`). Not covered: the cell arrangement, continuity and
  envelope, the parameter-0 divergence argument, `substituted`, the n-variable order, and the instantiation at the
  exponents' lattice.
- [x] Desiderata pruning: generated certificates replay every indexed rewrite against separately supplied generated
  base rows; Lean checks exact prefix equality and derives semantic equivalence from each accepted replay.
- [x] Per derivation, emit an LP certificate (primal solution + dual multipliers) and check it in
  Lean with rational arithmetic: every constraint satisfied, objective optimal (maximality)
- [x] Envelope extraction: a piece set reproduces every sampled ray (`lp_certificate`, `envelope_certificate`; since
  2026-12-13 run by the core's `solver` request for every derivation)
- [x] Uniqueness (2026-10-03, `uniqueness_certificate`, `Solver.uniqueOk`; since 2026-12-13 run by the core's `solver` request for every derivation):
  per solve, each objective either at its maximum with only the pins fixed (a dual step) or
  competing (a witness point: any order maximising it first ends above x*; unbounded ones with a recession ray); the
  reported sigma / mu / alpha bounded on the lexicographic optimal face; if no objective competes, every priority
  order with the certified pivots fixed has x* as its lexicographic maximum with the same values. Not covered: the
  alternatives' optimality for their orders (verified in Python only) and their effects (`evaluate`). Findings:
  docs/findings.md (2026-10-03, uniqueness)
- [x] Certificate files, as emitted since the maintenance pass (L1): each witness and ray is its own `def`
  (`u<k>_w<j>`, `u<k>_r<j>`) with a sparse point `dense n [(i, v), ...]`; `checks` is derived from `unique_checks`
  (`all_check_of_unique rfl unique_checks`: `uniqueOk` includes `check u.lp`, so each certificate is checked once);
  the per-file `rejects_*` re-checks are gone and the negative controls live once, on a two-variable toy, in
  `Proofs/Solver/Check.lean` (`Controls`: `rejects_raised`, `rejects_lowered`, `rejects_self_witness`,
  `rejects_lex_dual`). Python still rejects the same controls for every derivation when it renders a file. The
  `maxHeartbeats 0` pragmas are no longer needed. Statements (`lex_max`, `sampled_envelopes_match`, `unique`,
  `*_identity_holds`) are unchanged. The per-model files are deleted (2026-12-13): the core checks each derivation's data.

- [x] Wave 2 (T8, 2026-10-04): uniqueness over the rows PLUS the stated desiderata (`Uniqueness` with `lex`, `Solver.uniqueOk`,
  `Uniqueness.Sound`). The feasible set S is the union an enforced solve makes (the rows and, for each desideratum, a disjunction of
  alternatives): `lexMaxS_of_lexOk` (x* is the lexicographic maximum over S in the engine's order, by one proof tree per objective,
  with case-split proofs where the union branches; replaces the per-step dual multipliers, which survive only for solves the rows
  alone certify, `Certificate.branched`), `pivots_first` (any order listing the pivots first in the engine's relative order and then
  every objective in any order has x* as its lexicographic maximum over S and no other values), `lexMaxS_order_free` (pivots fixed),
  the orbit lemmas (`orbitFrom_eval`, `orbit_sum_le`, ...: x* plus nonnegative multiples of all the gauge directions together stays
  in S, keeps the pins and the loss's tensors and the slack of every exact row), `bndOk_sound`, `uniqueOk_sound`, and per derivation
  the core's `solver` request over S (`Core.SolverData.answer_sound`, every derivation's solves, replacing the per-model
  `lex_max` / `.sampled_envelopes_match` / `.unique`;
  `PrenormTanhHalfSgd` is an enforced solve with imposed alpha = 1/2 under SGD, `AttentionUnitScoresAdam` a failed
  enforcement whose search tree has infeasible leaves); `envelope_certificate_identity_holds` restated over
  `Uniqueness`. Controls (`Proofs/Solver/Check.lean`): `branched` (accepted; `check` rejects it) with `rejects_branched_missing_case`,
  `rejects_branched_without_the_split`, `rejects_wrong_lex_fixing`, `rejects_missing_lex`, `rejects_non_maximum`.
  What this says: x* is the lexicographic maximum over S (S relaxes the exact desiderata through auxiliary variables but contains the
  exact set; a witness is a point of S and `Tradeoff.exact` says whether it is exact); the certificates contain 0 choices
  and 58 one-sided gauge directions. Statement review: the headline theorems bound the engine's LP (captured rows), not
  the executed network; the symmetry of a gauge direction is an LP symmetry up to `Frozen` rows, and that it is a symmetry of the
  derivation's tensors is checked by `solve.evaluate` in Python (`uniqueness.symmetry_problems`); Lean proves relational
  forward homogeneity only for the shipped `stream`, `depth_stack`, and `stop_gradient` rules; the corresponding
  conjunct is a one-sided cone (moving the pivots down only), not a quotient claim; the all-orders implication is false for a
  three-objective polyhedron (`test_an_orders_lexicographic_maximum_can_be_off_the_certified_gauge_cone`), while each
  shipped derivation still needs a certified Pareto frontier;
  the case-split proof is exercised by a synthetic union and Lean's control, since no real enforced solve branched; the fixed-point
  iteration over `known` scales is not covered.
- Still open: the per-shipped-derivation all-orders claim; forward homogeneity for the other rule-model primitives and delta and
  backward homogeneity for every primitive; a real branched enforcement; that S still contains the exact set once an enforced
  solve holds bound variables at their terms (`solve._term_splits`): unproved, and true only at the fixed point's divisor
  scales where a split rests on a `Frozen` term (the conflict text then says so). Todo P0.7.5 follow-ups.
- [x] Previous-solve fixed point (task 117, 2026-11-10; statement and gaps: claim `fixed_point_certificate`):
  `lower_feasible`, `contains_sound` (`Proofs/Solver/FixedPoint.lean`); the core's `solver` request checks each
  certified derivation's fixed point (`Core.SolverData.answer_sound`).

## Rule fixes from the Tensor Programs limit (round 2)
- [x] Init coherence under weight reuse: `Assumptions.init_coherent` defaults to `provenance.init_coherence` (derived
  from the graph); a coherent linear use reads `linear_init_coherent` (x_j = c W_ij + z_j: E[y] = k c n s², exact second
  moment; reading σ + fan_in + x + factor), a coherent contract reads `contract_self_diagonal` (extended: E[a_c b_c] = ρ
  gives E[S] = factor d ρ, E[S²] ≥ its square). Tied head at init n^-1/2 → 1; unit-scaled tied / shared-QK no longer
  blow up. Assumed: the own-row component is a Θ(1) fraction of the input
- [x] Muon's rank: `Orthogonal(rank=R)` caps the update rank at min(R, fan_in, fan_out) (`flat_update_action`, any-rank
  identity proved); default R ≥ every fan (unchanged)

## Rule-level verification (`claims/rulecheck.py`, `formal/TensorEngine/Rules/`)
Both real engine bugs so far were rules.py applying a correct fact wrongly; the claims layer cannot catch that.
- [x] Executable Lean model of the rules (`Rules/Model.lean` and the modules it names: forward, delta in all four
  change channels with requirements and emits, backward, param_activation and their helpers, every kind; claims'
  coefficients generated from the Python claims by `tensor_engine/rulelang/lean.py`, one module per claim), evaluated
  by the `rulecheck` exe
- [x] One source for 46 of 46 kinds in the Lean model (P0.8.2): their rules are rule-language data
  (`tensor_engine/rulelang`, `Primitive.rule_set`) generated into `Rules/Gen.lean` (`python -m tensor_engine.rulelang
  --write`) and run by
  `Rules/Lang.lean`'s `eval`; `Proofs/RuleCheck/GenRules.lean` evaluates their named parts for the per-op proofs.
  The evaluator, vocabulary and shared gains remain two implementations (Python / Lean), tied by the differential test.
  The sweep takes solve's copy deviations and the producers' fixed sums (per input, along an op's copy axis) as
  input; Lean does not derive them.
  The symbolic affine branch of `Saturate` (`_LPContext.minimum`), including its LP rows and disjunction, is Python-only
  and is not covered by `LangSound`; likewise `Flag("factor_unknown")` (the factor is an LP variable: dropout's
  requirement that a derived ratio is O(1)), which is never true in the Mono-only Lean model. Python's `Saturate` is
  the context's piecewise minimum (an Envelope for unordered monomials), Lean's the ordered choice: equal on ordered
  inputs, an upper bound otherwise. A negative `Scale` of a multi-term argument raises in Python only.
- [x] Differential test (`tests/test_rulecheck_differential_*.py`): the model equals rules.py exactly on every rule call of
  the behaviour-dump derivations plus randomly shifted copies; it catches both historical
  bugs (attention backward's sum over keys, sigmoid) and a swapped contract backward when re-introduced (incl. a
  rank-capped Muon and `solve._delta_terms`). rules.py and the model must change together
- [x] Soundness (upper bounds along rays; 124 theorems): generic `exponent_sound`, `_present`, `_prune`, `sum_gains`,
  `update_gains` per structure; per-op theorems about the model for every forward kind, delta in all channels and
  structures (incl. normalized residual, softmax), backward (incl. linear at init / non-aligned, normalized residual,
  shape ops), param_activation; `hid` discharged from the proven claim identities for linear init / coherent, rms norm,
  relu, gain, add, mul, residual stack. Graph theorems fed by the per-op theorems: forward
  (`rule_model_forward_graph_from_claims`, via an inductive of per-op hypotheses), backward (reverse order, ops reading a
  tensor in several slots), change channels (`change_graph_sound`; linear's emitted local term). The model's
  `deltaChannels` equals `solve._delta_terms` (differential test)
- [x] **Four change channels (P0.7.4 depth coherence, P0.8.4 (A)).** The Lean model has the engine's PROP and
  PROP_GROWN as separate channels: `acting` / `actingClaim` route a map's init and grown parts (`actingRoutes`),
  `require` carries its bound, `deltaChannels` runs the four channels
  and `Sweep.lean` carries both stream values; prop_grown is read aligned over depth, so residual's grown-map response
  (`GROWN_RESPONSE`, its near-identity requirement) is generated and checked. The differential test compares every
  query exactly in all four channels. The trained stacks (`TrainedDeep`, `TrainedStack`) read the stream's whole
  change through the grown maps (none in prop), so the engine's depth^-1/2 prop value of the stream is met trivially
  there; `prenorm_stream_init_part_one` bounds that init-map part and the norms' change it causes at alpha = 1 (Adam,
  Muon), only for histories that do not depend on the blocks' last init matrices (not gradient training).
- [ ] **Routed linear uses' change channels.** A matrix use under a route (`support_over` set) splits its change into
  coherent ("shared") and own ("local") parts (`primitives.linear.SPLIT_DELTA`), and `Route` sums the members' own
  changes in "local". Open: the real channel model has no coherent / own split (`linearChange`'s shared channel holds
  the whole ΔW x, its local channel W0 on the shared change), so the per-channel `hid` of `delta_linear_sound` /
  `deltaChannels_linear_sound` has no real quantity to discharge it. It needs a layer with ΔW = ΔWc + ΔWo, a
  coherent / own action claim per part and the built / CLT split of the shared change's propagation. Covered: a routed
  linear pretrained weight's grown part (`grownDelta_linear`: all-channel terms equal the plain use's up to `prune`),
  conditional on its action bound `hid` (aligned witness: `GrownWitness.routedGrownDelta`, the head's op marked routed,
  no route executed; a sign-update one, with own terms emitted, is open). `delta_linear_run`, `delta_linear_eq`, `delta_linear_sound` cover routed uses in
  prop / prop_grown (`Unsplit`). Excluded by `Plain` (`op.supportOver = none`):
  `delta_linear_shared_aligned_sound`, `deltaChannels_linear_sound`, `deltaHyp_linear_sound`, `DeltaHyp.linear`,
  `deltaHyp_linear_of_actions`, `nodeHyp_linearInit`, `nodeHyp_linear_real`, `nodeHyp_linear_trained`,
  `nodeHyp_linear_split`. Grouped ops (routed MoE experts) have no grown theorem (`withEmits_delta_ke`).
  AbsInt's step obligations `Pre.linearStepUpdate` / `Pre.linearStepOuter` require `supportOver = none`; the routed
  one is open (`tools/absint_queue.py` `linear_step_routed`).
- [x] The whole evaluation: `Rules/Sweep.lean` models `solve._propagate` and the plain stream iteration (cap a parameter;
  solve solves the least fixed point instead, covered only by `sweep_fixed_point_sound`);
  the differential test compares every derivation's whole propagation (forward + four channels, final streams,
  convergence, sweep count) with solve's plain iteration (`SOLVE_AFTER` raised, the solve refused), all equal. Proved: sweeps only grow the streams;
  a converged iteration is a fixed point; with the streams computed (not assumed) every value bounds the real quantities
  given per-op hypotheses (`rule_model_evaluate_sound`); per-channel delta bridges for every op except norm;
  the rms-norm delta bridge via lower-bound propagation (per-op attainment for linear init, zero-init bias, relu, rms
  norm, stream, residual, gain, add; `evaluate_sound_lower`). Exponents are kernel-computable (structural sort, proved
  equal to the old one), so concrete corollaries state the engine's actual derived exponents as upper bounds with every
  model side condition discharged by computation and only the per-op claims about the real network as hypotheses:
  `mlp2_relu_adam_bounds` (2-layer relu MLP + Adam), `attn_plain_adam_bounds` (attention block + Adam),
  `deep_adam_bounds` (the dump's `deep` transformer + Adam: residual stream at its computed fixed point, QK-norm,
  GELU MLP, depth^-1 branches; all 22 tensors). Delta bridges for every norm (rms / l2, with or without gain); concat
  totals and the flat update's rank derived
- [x] Round 3, more concrete networks: Muon MLP, plain and rank-capped (`mlp2_relu_muon_bounds`,
  `mlp2_relu_muon_rank_bounds`, `mlpMuon_net_bounds`); nGPT's normalised stream with sphere weights
  (`ngpt_sphere_bounds`; the head's stream bound from per-block hypotheses by a discrete Gronwall induction,
  `gronwall_discrete`, `streamClaims_of_blocks`, `ngpt_sphere_bounds_blocks`, which assume the head's and the input's
  prop change zero, so they do not apply to the engine's nGPT prop value `depth^-1/2`); a concatenation feeding a norm
  with lower bounds carried through it (`cat_norm_adam_bounds`, `evaluate_sound_lowerC`)
- [x] Round 3, the model's stream iteration: converges iff an iterate within the cap is a fixed point (`evaluateStreams_converges_iff`);
  stabilises within 2K(|V| + 1) + 1 sweeps when the values stay in a finite set (`iterFrom_reaches_fixed`); no
  structural cap below 80 exists (`slowStream_sweeps_40_80`: same-structure graphs need 40 and 80 sweeps). The cap is a parameter: a converged run is unchanged by a larger cap
  (`evaluateStreams_fuel_mono`, `evaluate_sound_cap`); the differential test passes `solve.MAX_STREAM_ITERATIONS`. Runs past a violated require_le: sound upstream of every violation
  (`evaluate_lax_sound_upto`), not a bound downstream in general (`residual_violated_not_bound`)
- [x] Round 3, per-op hypotheses derived from the proven claims (Link3-9, LinkNorm, LinkActions, LinkContract,
  LinkNode, LinkMlp2, LinkBundles: forward, delta, backward and lower for the executed ops): `rule_model_mlp2_real`, a
  2-layer relu MLP + Adam with every per-op claim discharged except the update and grown parts' actions
  (`LinLayer.Claims.actions`, assumed). Quantities at a hybrid base point (linear layers at W0, zero-initialised biases at
  their grown value). Left as hypotheses: the claims' own (each row of W0 with orthogonal entries, independent of the
  layer's input and of each channel's change: gradient independence (GIA), which FAILS for a network trained by
  backpropagation, so this is the GIA network, not the trained one), L² entries and integrability
- [x] CORRECTION (round 4; docs/findings.md 2026-10-03): round 3 stated integer sizes n : ℝ → ℕ by an EXACT real power
  law (n N : ℝ) = c·N^e for all real N ≥ 1, which is unsatisfiable for e ≠ 0 (`exact_size_law_unsat`), so
  `rule_model_mlp2_real` and every Link-derived per-op hypothesis with a growing size were vacuous on the rays that
  matter. Fixed: integer sizes are `SizeTheta` (c1 N^e ≤ n(N) ≤ c2 N^e, `Proofs/RuleCheck/Sizes.lean`); the abstract
  per-op theorems keep the real power N^e (satisfiable) and the Link files absorb the ratio n/N^e in the direction each
  claim needs (upper where a count multiplies, lower where it divides). Non-vacuity: `rule_model_mlp2_real_nonvacuous`
  (Rademacher MLP, hidden widths ⌈N⌉+1, the engine's Adam scales; zero training history, so GIA and the actions are met
  only trivially; the init-row independence, the Θ sizes and the scales non-trivially). The round-2 abstract corollaries
  (`mlp2_relu_adam_bounds`, `attn_plain_adam_bounds`, `deep_adam_bounds`, ...) were not affected (real sizes); only their
  instantiation for real networks was. Standing rule since: every theorem whose hypotheses mention growing sizes has a
  Lean witness on a growing ray
- [x] Round 4, the update and grown-part actions from the optimizers' claims, worst case, any input however it depends
  on the weights (`claims/update_actions.py`): `ActionsField` = `LinLayer.Claims.actions`, concluded by
  `actions_of_adam` / `_adam_cs` / `_adam_const` / `_lion` / `_muon` / `_sgd` / `_sign_coherent`; the executed
  `Ops.orthogonalise` has operator norm ≤ 1.21 for every input (`muon_operator_norm`); Adam's direction bound
  (`step_bound` (h), sup 1 uniform in t for β1 = β2); the sign gain n²/P + n under a coherence hypothesis
  (`sign_row_action`, `sign_gaussian_model`); `update_gains_cover`. Witnesses (one real Adam / Newton–Schulz step, sizes
  ⌈N⌉) on a growing ray. Not covered: weight decay, retraction, per-group lr rescaling, duration-scaled betas; SGD needs
  an a.s. gradient-scale bound; sign coherence for positions > 1 is a hypothesis (engine finding 6; round 6 meets it with equality in a Gaussian positions model, L2 update response)
- [x] Round 4, the TRAINED network without gradient independence (`claims/trained_rules.py`): an init matrix's action on
  ANY vector (however it depends on W0) is bounded by its operator norm, ms(kWu) ≤ k²C(n + n²/m)ms(u)
  (`trained_opnorm_gain`), which is the engine's 'spectral' propagation reading, an upper bound for every shape unless
  delta_propagation = 'independent' (`trained_propagation_gain`); Gaussian W0 has that norm except with probability
  ≤ (9e^−8)^(n+m) (`trained_gaussian_event`); conditioning and in-probability transfer (`trained_conditioning`,
  `trained_in_probability`). `rule_model_mlp2_trained(_gaussian)`, `rule_model_mlp2_adam_trained(_gaussian)`,
  `rule_model_mlp2_muon_trained(_gaussian)`: the Lean model's evaluation of the 2-layer relu MLP
  (`EvaluatesTo 1 Mlp2.ops Mlp2.vals`, the exponents stated; checked equal to the engine's by the differential test,
  and to the strict run by `Mlp2.evaluate_eq`) bounds E[1_E ms] of every tensor
  and channel change (not the unconditional E[ms]; in probability for the network,
  `trained_output_in_probability`), for ANY training history whose steps are Adam's executed directions (or Muon's
  orthogonalise) of ARBITRARY gradients (worst case; deterministic η, ε > 0), with no GIA and no assumed actions. Scope:
  the MODEL's channel decomposition at the hybrid base point (layers at W0, grown biases), not the executed activations
  (it drops ΔW·dx_L, ΔW·dx_P, G·x). Remaining hypotheses (`Mlp2TBase`): the forward claims at the base point incl. its
  row independence (needed: a grown-bias base point breaks it at the readout, engine finding 7), sizes (Θ), scales, L²
  entries, integrability. Witness: widths ⌈N⌉+1, Gaussian init, zero history (`trained_nonvacuous`). Not covered:
  rank-capped Muon, attention and graphs beyond the MLP, a nonzero-history witness (round 6, T3: `RankCap` bounds the
  executed direction's own Frobenius norm / entry scale for any rank cap, the missing per-step fact; it does not by itself close
  the trained-network bound with a rank-capped Muon, not attempted)
- [x] Round 4, the bundles (`claims/rule_bundles.py`): `AttendClaims` and `ResidualClaims` derived for a real attention
  row / residual stack (`attend_claims_real`, `residual_claims_real`, worst-case `attend_coherent_bound`, value
  independence as a token-Gram condition `attend_linear_values`, depth sums coherent L² / orthogonal L
  `residual_depth_sums`), restated concrete theorem `deep_adam_bounds_derived(_orth)` (`attn_plain_adam_bounds` keeps
  `AttendOverlapClaims` as a hypothesis: its q, k, v share one input, so P is not independent of V).
  Still assumed: probabilities independent of values (init), product bounds of GIA type, branch and propagated-change
  orthogonality (engine finding 8), a representative query row. Sizes are `SizeTheta` counts (T keys, L blocks; the
  ratio L/N^d absorbed into the multiplier). Witnesses on growing rays (Rademacher coins, zero history, so the
  independence / orthogonality hypotheses of trained networks are not shown): `atWitness_claims` (T = ⌈N⌉+1 keys),
  `rsWitness_claims` (L = ⌈N⌉+1 blocks), `attn_witness_bounds` (every hypothesis of `attn_plain_adam_bounds` on
  {width, seq}), `deep_witness_bounds` (`deep_adam_bounds_derived(_orth)` on {width, depth}). Weak by design: only the
  key count and the block count grow (value / stream width 1), the deep witness has one key, the other tensors are
  zero-change scalar quantities, attention weights deterministic, ρ = 0, depth sums zero: they show joint satisfiability
  and exponent consistency, not that trained networks meet the independence / orthogonality hypotheses.
  Composed (task 31): `attend_claims_spread` (spread causal softmax discharges p2; linear values of fixed tokens;
  witness `asWitness_claims`: dV on the most peaked draw `asStar`, dP = 0 in one channel, `asWitness_p2_gt` refutes
  the independent K = 1) and `residual_claims_last_matrix` (a last random matrix gives `Deep.ods`' orthogonality;
  witness `rlWitness_claims`: blocks read the residual stream, `rl_stream` / `rl_dstream`; its hypotheses hold at a
  Gaussian init for changes not built through W_l). Still assumed: p1 / p3, fixed tokens, pointwise bounded scores, the
  prop independence (fails under backpropagation)
- [x] Round 4, dropout in the rule model (`Rules/Model.lean`: forward, delta incl. the noise channel, backward; the
  differential test covers it, 61,575 queries equal); per-op soundness and links from the proven dropout claims
  (`PerOpDropout`, `LinkDropout`), a growing-ray witness (`WitnessDropout`); ATTAINS entries for dropout. Found engine
  finding 13 (dropout backward)
- [x] Round 5, a NONZERO training history (`trained_nonvacuous_history`, `trained_nonvacuous_history_muon`): every
  hypothesis of `rule_model_mlp2_adam_trained_gaussian` (resp. Muon) holds for round 4's Gaussian witness network trained by
  t ≥ 1 executed Adam steps (any 0 ≤ β1, β1² < β2 < 1, ε ≥ 0; lr c at W_in, c/N at W_h1, W_out) resp. plain Muon steps (lr c√N,
  c, c/√N) on the closed-form backprop gradient of ℓ(f) = Σ z3 at init (checked against torch autograd in pytest, not in
  Lean); the steps genuinely depend on the init: for c ≠ 0 the earlier layers' (0,0) steps are nonzero at a draw of the event
  and exactly zero when the readout's init Z3 is zeroed (`StepsNonzero`). Generic, MLP-independent lemmas for other
  witnesses: `Proofs/TrainedRules/History.lean`, `HistoryStep.lean` (`memLp_chg`, `HistLayer`, `adamStep`, `muonStep`,
  `measurable_adamDir`, `abs_orthogonalise_le`). Not shown: the gradient is frozen (re-evaluation at updated weights is not
  modelled, although the theorem allows any gradient sequence), one loss and one input, biases untrained (a grown-bias base
  point breaks the forward claims), Muon's W_h1 gradient is rank 1 (the hypothesis is satisfied, not tight)
- [x] Round 5, the residual's prop-channel reading as the stated policy `rules.depth_coherence`: untied PROP sums read
  "independent"; the structural tied selector (Python `Assumptions.depth_tied`, Lean `depthTied`, protocol key "dt")
  selects "aligned" for a residual output whose blocks share every weight. At α = 1 the readings give the same rules;
  at α = ½ the direct checks `prop_delta_half_independent` and `prop_delta_half_aligned` give respectively a unit
  propagated change and a depth^½ change (`test_prop_coherence_separates_alpha_one_from_alpha_half`). Complete(d)P's
  α = ½ therefore rests on orthogonality across untied blocks; CompleteP's α = 1 does not (engine finding 14)
- [x] Round 5, column lookups with a growing one-hot dim (`linear_lookup`, area Linear; engine finding 15): for a one-hot
  input x = e_J, `Ops.linear k W x = k W_(·J)`, a rank-one update a xᵀ acts with gain exactly 1 and sign(a xᵀ) is
  column-sparse, so every action on a lookup input reads ONE term; the rules read a lookup's fan-in as N^0
  (`LINEAR_LOOKUP.value("fan_in")`, `primitives/linear.read_fans`; Lean model `OpInfo.selects`, `lookupFanIn`;
  differential test incl. `lookup_growing` / `lookup_tied`)
- [x] A lookup row's gradient share (`linear_lookup_rows`, area Linear, `Proofs/LinearRows.lean`): under the executed
  weight VJP of the mean loss over U uses, row t is k Σ_{uses holding t} g_u / U, so ms(row) ≤ (c_t/U)² k² max ms(g_u);
  counts sum to U, a read row's share is in [1/U, 1], injective ids give ≤ 1/U. `rulelang.vocabulary.read_share` reads it;
  `param_activation_lookup_sound` derives the lookup case of `param_activation_linear_sound`'s `hid` from it, leaving
  only the id law assumed (any law at a fixed V, UNIFORM_GROWTH where V grows). The certificate checker decides the
  share on one axis from the bound counts (`Core/Lookup.readShare`: contracted ids, uses, positions): `readShare_sound`
  shows it is the largest read row's share up to constants, both sides; distinct position ids need no more uses than
  ids or positions, and shared ids whose share falls rest on UNIFORM_GROWTH, reported on every row reading it
- [x] Round 5, the TRAINED pre-norm residual stack without GIA, depth growing (`claims/trained_deep.py`; graph
  `Rules/PreNormStack.lean`: dense x → W_e → stream → [RMS norm → W_a → relu → W_b] over L = N^depth blocks, multiplier
  depth^−α → RMS norm → W_out, Adam, α = 1 derived and α = ½ imposed; `prenorm_stack_adam` / `prenorm_stack_half_adam` in the
  differential test):
  - `prenorm_prop_alpha` (kernel): executable parity for the stated conditional `rules.depth_coherence` policy. The
    structural `depthTied` selector chooses the tied reading; `prop_delta_half_independent` proves that the untied
    square-root sum is cancelled by the depth^−½ multiplier, while `prop_delta_half_aligned` proves that the tied
    coherent sum leaves depth^½. The full α = ½ evaluation is consequently rejected; this does not derive either
    coherence law. External, unverified support for the full untied propagated channel at one step is recorded in
    `docs/research/hdepth_one_step.md`; multistep and joint width-depth limits remain open;
  - `prenorm_adam_trained_alpha_one` (`prenorm_trained_one(_natural)`): for ANY history of executed Adam directions of
    arbitrary gradients, Gaussian init, every tensor and channel change (the representative block = average over the L
    blocks) truncated to the operator-norm event of all 2L + 2 matrices has the engine's exponents, with NO orthogonality
    hypothesis (pointwise coherent Gronwall bound a_j ≤ A0 exp(4 k² L² G), uniform because k² L² = O(1)); P(E^c) ≤
    (9e^−8)^(d0+n) + 2L (9e^−8)^(n+m) + (9e^−8)^(n+d3) (→ 0 for L polynomial in width). Remaining hypotheses: Θ sizes (L a
    `SizeTheta` count), scales, ε > 0, a bounded input, and the base-point forward claim at the READOUT only (its rows
    independent of the final norm's output at init); every other forward value is bounded on the event;
  - `prenorm_adam_trained_alpha_half`: the same at α = ½ plus `PNHalf0`: HORTH, an init-level forward orthogonality
    E[1_E ⟨x_l, b_l⟩] = 0, and HDEPTH, the one hypothesis on the trained network: E[1_E ms(Σ_(l<j) dB_(l,P))] ≤
    κ Σ_(l<j) E[1_E ms dB_(l,P)] for the blocks' prop changes, through their init maps (what
    `assumptions.DEPTH_COHERENCE` states; the prop_grown changes are summed coherently); not implied by the rest
    (without it the Gronwall factor is exp(O(L)));
  - `prenorm_stream_uniform_alpha_one` / `_alpha_half`: `ChangeR` at the evaluation's `stream` / `res` entries of the
    max over blocks l ≤ L of E[1_E ms x_l] and E[1_E ms s_l] (`qStream`, dominating both tensors' quantities): O(1),
    an upper bound only;
  - witnesses on a ray where width AND depth grow (n = m = L = ⌈N⌉ + 1, ε = 1): both α (HORTH by a measure-preserving sign
    flip of each block's second matrix; HDEPTH with both sides 0) with zero history, and α = 1 with a nonzero
    (frozen-gradient, init-independent) Adam history (`prenorm_trained_nonvacuous`, `_history`).
  - Numerics: propagated-change cross terms across blocks ≈ 0 for independent blocks, ≈ L − 1 for tied blocks. Scope: the
    model's channel decomposition at the base point (not the executed activations); constants carry 1/ε. Not covered:
    norms with a gain, attention in the stack, Muon, α = ½ with a nonzero history, HDEPTH derived from structure (round 6, T1: gains, Muon, a
    sublayer stack and α = ½ under a sign symmetry, below; HDEPTH for gradient-based histories is still a hypothesis)
- [x] Round 5, the TRAINED attention block without GIA (`claims/trained_attention.py`; `Attn.ops` = attn_plain, heads
  growing at fixed head_dim, and `AttnHd.ops` (`Rules/AttnHeadDim.lean`, `attn_head_dim_adam` in the differential test),
  head_dim growing at a bounded number of heads; tokens → embed (trained column lookup) → ln → W_q, W_k, W_v → scores →
  causal softmax → attend → merge → W_o → res → ln_f → unembed, Adam):
  - device: every per-op bound is DETERMINISTIC on the operator-norm event (`Det`, `NormDet`, `Local*`: init matrices only
    through their operator norms, Adam's steps through bounded entries, softmax rows in the simplex, norm outputs ≤ γ²), so
    round 4's GIA product hypotheses p1–p3 of `AttendReal` are gone; downstream quantities (W_o, res, ln_f, unembed) are
    truncated expectations E[1_E ms] of the real changes;
  - `rule_model_attn_hd_adam_trained` (`attnHd_adam_trained`) and its natural form (executed Adam directions of arbitrary
    gradients, Gaussian init sd·Z, P(op-norm event^c) ≤ Σ over the six matrices of (9e^−8)^(m+n),
    `trained_attention_gaussian_event`): the engine's exponents bound every tensor and change; hypotheses: Θ sizes and the
    engine's scales, the norms' inputs bounded below on the event (`LowEv`: its probability is a hypothesis), the query row
    attends all keys, three base-point (init) forward claims (scores CLT `fS`, common part plus score-value covariance
    `fZ`, logits CLT `fU`), integrability, H ≤ β;
  - `rule_model_attn_plain_adam_trained` (+ natural): the same with heads growing, where the per-head share condition
    `HeadSup` and score bounds |S| ≤ M0, |dS| ≤ M1 are HYPOTHESES: the operator-norm event does not imply them for growing H
    (`trained_attention_heads_finding`, `heads_concentration`: a matrix with one nonzero row puts all of W dx in one head, H
    times the average share). At Gaussian init these hold with N-independent constants only with probability → 0 (score
    maxima over H·T heads and keys grow like ln(HT), sums of products of Gaussians: P43), so this variant is close to
    vacuous as stated. Numerically (shipped Adam, widths 32–4096, 8–512 heads) the max/mean head share grows only
    logarithmically and no exponent is violated. A proof-technique limit, not an engine bug; whether the softmax rule
    survives an adversarial one-head concentration is open;
  - consistent with finding 9: upper bounds only, no attainment asserted, no hypothesis implies nonzero step-1 scores;
  - the trained embedding is covered for a fixed vocabulary (V = Θ(1)); `fZ`'s common part (q_v / T) needs distinct tokens:
    with Θ(1) vocabulary and T → ∞, ms(Z) is Θ(ms v), not ms v / T (`test_repeated_tokens_break_value_independence`),
    so no seq-growing witness;
  - witness (`trained_attention_nonvacuous`): width ray, V = 1, H = 1, D = ⌈N⌉, T = 2, a one-point space, nonzero Adam
    history of the embedding and gains; WEAK: not Gaussian, attention / output / unembedding weights zero
  - Not covered: a Gaussian witness with nonzero attention weights (needs the Gaussian moments of fS / fZ / fU), the
    probability of `LowEv`, seq growing, Muon, attention inside the depth stack (round 6: the Gaussian witness and `LowEv`'s probability, T2;
    attention inside the depth stack: fixed heads, α = 1 since P0.2, `attention_sublayer_bounds`)
- Open: graphs beyond the MLP without GIA (attention, residual, norms: their change channels need no independence, their
  forward values at a grown base point do; round 5 covers the pre-norm MLP stack and an attention block, above); nGPT's Σ c_l = O(1) and the embedding path's
  change lower bound (checked separately / assumed, not engine checks)
- [x] Round 6 (T5), rule-model drift in the pretrained forward rule: closed by T14 E (`Rules.forward`'s grown-part delta,
  its soundness, the branch-coverage gate). Todo P0.8.5.
- [ ] Round 6 (T5), pinned multipliers / per-parameter structures: `derive`'s overrides (`pinned_factors`, the structures and rank caps taken from
  the pretraining derivation) are solver-level (Python only). Send the pinned LP sequences (`claims/solver_certificates.py`, to the core's `solver` request) for the adapter
  stack with the residual multiplier frozen.
- Findings acted on (round 2, dump unchanged): norm delta no longer takes a componentwise min of power laws (it
  under-estimates on rays where both axes grow; now the saturated bound unless ordered); lerp backward to the start is
  max(g, g + σ) (was g); dead `gradient_sum_gain` removed

## Nondegeneracy (lower bounds; `claims/positivity.py`, `pairing.py`, `coefficients.py`; `tensor_engine/nondegeneracy.py`)
- [x] At init: per-primitive lower bounds with local side conditions (`positivity.py`: generic non-cancellation for
  nonnegatively correlated sums and strict dominance; softmax Σp² ≥ 1/K for any scores; attend noise; rms / l2 norm
  output (eps ≤ ms); lerp, offset, self-contraction, GLU product, norm and softmax backward at init; Gaussian
  kurtosis) and the ATTAINS table classifying every returned term of every rule (by role) as exact / lower / upper_only
  (192 entries: 52 / 31 / 109, gelu forward and backward now lower; completeness-tested)
- [x] In training, step 1: descent pairing ⟨G, T(G)⟩ > 0 for every executed transform on unconstrained parameters
  (SGD, sign / Lion, Adam step 1, Newton–Schulz Muon (≥ 0.68‖G‖_* in its band), Shampoo with clamped roots, SOAP step 1,
  grafting); momentum at step ≥ 2 provably need not pair; on a sphere (retraction) a step descends iff ⟨P_T G, u⟩ > 0:
  SGD does, sign / Adam / Lion / Muon steps can ascend (proved counterexample) (`pairing.py`)
- [x] Activations (`act_lower.py`): Gaussian lower bounds (1/4)min(v,1) ≤ E tanh², v/4 ≤ E silu² ≤ v/2, E relu'² = 1/2,
  E tanh'² ≥ 1/√(1+4v), E σ'² ≥ 1/(16√(1+v)), E silu'² ≥ 1/8, v/4 ≤ E gelu² ≤ v/2 and 1/4 ≤ E gelu'² ≤ 13/16 at every v
  (`act_gelu_lower`, `act_gelu_backward_lower`), E|silu| = E|gelu| = E|z|/2 (`act_abs_mean`); moment-only (any L⁴ law)
  forms; GP kernel stays > 0 for any non-zero activation; kernel-checkable rational brackets of nine Gaussian moments
  (atoms for the certificates); rational brackets of Φ over any box (`normal_cdf_brackets`, ~1e-12 for |q| ≤ 4), read by
  the certificates' `Atom.cdf` since round 4
- [x] Onset ("Θ(1) from step k") by structural zeros, and witness paths from the LP duals (`nondegeneracy.py`); an
  exact zero-init saddle (e.g. two consecutive zero matrices with zero biases) is now rejected by `derive`
- [x] Coefficient certificates (`coefficients.py`, emitter `coefficient_certificates.py`): a Lean checker for exact
  rational interval arithmetic over expression trees (sqrt, π and Gaussian-moment atoms) with a soundness theorem
  (check = true → the box is nonempty and every value lies in its bound, which excludes 0); kernel-checked instances
  for 68 limiting coefficients, nonzero over a box of O(1) constants, onset step 1: MLPs with relu / tanh / silu /
  sigmoid / gelu (8 of 9 targets each; SGD exact, Adam lower bounds at step 1, Muon matrices exact given the Newton–Schulz
  gain in its band) and deep transformer + Adam (12 of 29; its GELU MLP now certified). Validated on CPU (never an input). Lean proves the formula
  is nonzero over the box; that it is the network's limiting coefficient is composed in Python from the per-op claims
  under named assumptions (gp_limit, gradient_independence, value_independence, vanishing_logits or
  exchangeable_logits, elementary_sup_bounds). Not certified (stated reasons): gradients summed over several uses / through
  norm backward, fixed-dim norms (qk-norm over head_dim), assumption-bound rows (depth alignment, requirements),
  steps ≥ 2
- [x] Round 4, the readout rows (`coefficients.py`: `atom_cdf_enclosure`, `atom_arctan_enclosure`,
  `relu_shift_tail_lower`, `gaussian_regression`, `adam_step_lower`, `adam_step_half`; `Proofs/Coefficients/Readout.lean`):
  checker atoms Φ (via `normal_cdf_brackets`) and arctan with proved brackets, soundness extended; certified 68 → 74 of
  92 (the readout init through a relu layer, and through tanh / sigmoid under Adam / Muon; the deep transformer's
  unembedding). New named assumptions, listed in each generated certificate: init_independence,
  readout_mean_lower_bound, relu_shift_lower_bound, monotone_shift_taylor, orthant_probability,
  readout_term_noncancellation (the certified term is the source-only bias / gain change through W_out(0), not the
  total change of its input; non-cancellation is not certified). Adam readout bounds valid but loose (1e-9 vs 1e-4
  measured). Not certified: silu / gelu readouts (non-monotone), 16 deep-transformer targets (summed gradients 11, norm
  backward 3, qk-norm 2) (round 6 certifies most of these, below)
- [x] Round 6 (T4), the remaining coefficients (`coefficient_certificates.py`, `Proofs/Coefficients/FixedNorm.lean`,
  `SmoothShift.lean`, claims `fixed_norm_output_lower`, `smooth_shift_lower`): 74 → **83 of 92** coefficients have kernel-checked
  interval certificates under stated readings. The kernel checks interval arithmetic of Python-built expression trees, not that
  the number is the network's limiting coefficient, and some lower enclosures are tiny (e.g. `mu[W_o]` ≥ 2.9e-25).
  - **Proved in Lean (new):** `fixed_norm_output_lower` (E[ms/(ms+ε)] ≥ (1−δ)(1 − √(2dt/(πv))) when one of d coordinates is
    N(0,v); uses `gaussianReal_Icc_le`: a centred Gaussian puts mass ≤ 2a/√(2πv) on [−a, a]); `smooth_shift_lower` (Taylor with
    Lipschitz derivative, `taylor_second_order`; the pointwise SGD / Adam bias-shift inequalities `sgd_shift_lower`,
    `adam_shift_lower`); both with axiom scan = propext, Classical.choice, Quot.sound only.
  - **Interval certificates (arithmetic) for:** the deep transformer's `sigma[q_norm]`, `sigma[k_norm]`, `mu[ln_mlp]`, `mu[W_up]`,
    `mu[W_down]`, `mu[W_o]`, `alpha[scores]`; the silu / SGD and gelu / Adam readouts (box: base lr ≤ 1/4).
  - **Readings of the new rows:** `ShiftExp` proves the smooth and monotone shift bounds and the executed activations’
    derivative-Lipschitz constants. Of the readings added for the round-6 rows, `qk_independence` and the listed
    width/depth limit steps remain unproved. `qk_independence` is cited as the hypotheses of `contract_init_forward`, which assumes unconditional
    independence of the query and key rows and so fails for the self score (same token): to be reconciled (todo P0.3).
  - **Not certified (9):** the 7 behind attention backward (and sums over positions), `alpha[res_attn]`, `alpha[res_mlp]`
    (depth-alignment assumption).
  - New checker features: `boxes_override` / `BOX_OVERRIDES` (a certificate may narrow a constant's box, here the base lr);
    `_combine_uses`; requirement-row coefficients.
- [x] Round 6 (T4), quadrature (`constants.py`): composite Gauss–Legendre with a stated error bound, validated against mpmath and
  QUADPACK (python tests only; no Lean claim: the Lean side uses rational brackets, `act_gaussian_brackets`, which these constants
  now satisfy at every variance up to 10⁶).
- [x] Task 25 (2026-10-30), coefficient certificates 105/121. Proved: `adam_first_step_pairing` (‖G‖₁² form),
  `fresh_weight_conditioning(_sum)`, `attention_value_weight_gradient`, `attention_average_energy`, `gain_sgd_step`,
  `normalized_residual_forward_lower`. Groundwork no certificate reads: `attention_query_backward_energy`, `_upper`,
  `attention_query_backward_abs` (W_q; e^{-2B} softmax floor).

## L3 — composition (research; hypotheses stated)
- [x] Two-layer MLP at init (`mlp_init_forward`, `mlp_init_backward`). Assumed: x fixed; entries within each row of
  W1 independent, L², variance s1², symmetric marginals; W2 entries independent (all (i, j) for the backward), mean 0,
  variance s2²; W2 ⟂ W1 as matrices; backward also dy fixed (gradient independence, broken in training) and h_j ≠ 0
  a.s. Proved: W2's row ⟂ relu(W1 x) (IndepFun.comp); E[relu²] = E[h²]/2 from symmetry alone; masked W1 entries ⟂
  Wᵀdy; E[W1_jl² 1[h_j > 0]] = s1²/2 (the per-op CLT lemma does not apply at layer 1: the column is not independent
  of the mask); exact second moments. Non-vacuous: `mlp_init_{forward,backward}_gaussian` discharge every hypothesis
  on an explicit Gaussian product space. The engine's derived exponents for `mlp(1..3)` equal the composed reading
- [x] Any depth (round 3, `deep_mlp_init`): any widths, x fixed, mutually independent weight matrices, rows with
  independent L² mean-zero entries, act measurable with act² ≤ C z². Proved: W_{l+1} ⟂ h_l by a filtration argument
  (the interior-layer conditioning), the exact one-layer step and a product bound for every layer; for a flip-class act
  (act(z)² + act(−z)² = c z²: relu, leaky relu, abs) with symmetric entries the exact closed form, no Gaussianity.
  Gaussian instance discharges every hypothesis. tanh / silu get only the upper bound
- [x] Residual stack at init (`residual_depth_bound`, `residual_stream_filtration`): independent branches give
  E[out²] = x0² + L^(1−2α)c²s² exactly, bounded uniformly in L for α ≥ ½ and exceeding every bound for α < ½ (about
  the stack); routes the residual constraint of `rules.forward`. Pre-norm stream with a single-linear branch
  (W_l mutually independent): W_l ⟂ x_l proved by a filtration argument, exact one-step recursion for E ms, upper bound
  E ms(x_L) ≤ ms(x0) + c²k²s²nγ² for α ≥ ½ (equality for eps = 0); Gaussian instance on Measure.infinitePi
  (`residual_stream_filtration_gaussian`)
- [x] Real branches (round 3), pre-norm, at init, as executed: a two-layer MLP branch (`residual_mlp_stream`: blocks
  independent over l, U ⟂ V, act² ≤ C z²; branch uncorrelated with the stream, exact one-step recursion, depth-uniform
  bound for α ≥ ½; exact for a flip-class act with symmetric U, eps = 0 and an a.s. nonzero stream, which is proved for
  the Gaussian init with x0 ≠ 0; divergence for α < ½) and one causal attention head (`residual_attention_stream`: no hypothesis
  on the laws of WQ, WK, so any scores; exact per-token recursion and |ζ_t|² ≤ nγ² give the depth-uniform bound for
  α ≥ ½; upper bound only, no divergence claim since uniform attention can shrink it ~1/(t+1)). Gaussian instances for
  both. Not covered: several heads, gated MLP branches, blocks correlated by training
- [x] One SGD step on a two-layer linear net (`claims/steps.py`): exact one-step output change and rank-one VJPs
  (`sgd_step_two_layer`, HasDerivAt; vs torch autograd); after one step W2 and layer 1's output are provably NOT
  independent, E[W2_ij h'_j] = −η1k1²k2|x|²s²dy_i, and the mean of W2 h' grows like fan_in (`sgd_step_correlation`);
  W acting on dx = Wᵀdy: E z = k²ms²dy, Σ E z² = k⁴m((m+p−2)s⁴+μ4)|dy|² (any iid L⁴ law) vs k⁴s⁴mp|dy|² for an
  independent input (`transpose_reuse_action`, `transpose_reuse_mean`): routes `rules.propagation_gain` ('spectral':
  attained by dx = Wᵀdy; 'independent': `linear_init_forward`); Adam's first step on a rank-one gradient is
  sign(a)sign(b)ᵀ (`sign_rank_one_action`, validation only)
- [x] Round 3, the spectral reading for every input change: for Gaussian W of any shape, |Wu|² ≤ 64(m + p)|u|² for
  every u except with probability (9e^−8)^(m+p), so ms(z)/ms(dx) ≤ 64k²(m²/p + m) for any dx however it depends on W:
  exactly the rule's max(fi − fo/2, fi/2), tight with `transpose_reuse_action` (`transpose_reuse_spectral`; high
  probability, not expectation); any L⁴ law, in expectation, loose by min(fi, fo)/4 (`transpose_reuse_upper`, under
  two stated assumptions); a mixed change Wᵀv + e splits exactly by the backprop-correlated share ρ (spectral attained
  iff ρ is bounded below, independent iff ρ m/p = O(1); the readings differ only when fi > fo) (`transpose_reuse_mixed`,
  v fixed). Open: the exact-step identities are for a linear net, one step, one input, and dy independent of W; many
  steps of real networks are the L4 training theorems (MLP SGD, Adam, Muon, relu)
- [x] Normalised-stream transport steps (`claims/stream_transport.py`, area StreamTransport, research;
  `NORMALIZED_STREAM_TRANSPORT`, `docs/research/normalized_stream.md`; proofs in `Proofs/StreamTransport/`). `Doob`:
  Doob's Lᵖ maximal inequality, every real p > 1 (from Mathlib's weak `maximal_ineq` by the layer cake and Hölder), and
  its two-parameter form E sup_(l≤m≤L) g^p ≤ (p/(p−1))^(2p) E |Z|^p under forward/backward conditional-expectation
  domination. `IndepProduct`: that domination for g(l,m) = |λ|^-(m-l)‖A_(m-1)…A_l‖ with independent integrable A_j, E
  A_j = λ1, λ ≠ 0, in a second-countable Banach algebra with its Borel σ-algebra (e.g. finite-dimensional operators, or
  matrices with an operator norm and `borel`). `MovingFrame`: for isometric frames Q_j and A_j taking range Q_j into
  range Q_(j+1), ‖Ã_(m-1)…Ã_l‖ = ‖A_(m-1)…A_l Q_l‖ (= ‖A_(m-1)…A_l‖ when A_j vanishes off range Q_j); a random operator
  whose law is invariant under conjugation by line reflections has mean c1 (Schur without Haar measure); Doob for the
  transports given independent, identically distributed, reflection-invariant Ã_j. `FrameLaw`: a reframing Φ(s_j, W_j)
  driven by states s_(j+1) = τ(s_j, W_j) keeps i.i.d. inputs i.i.d. when each Φ(s, ·) keeps their law. `BlockFrame`: on
  an abstract O(n)-equivariant block model with an O(n)-invariant weight law (init-transport item 1), the Ã_j are i.i.d.
  (in the conclusion) and satisfy those hypotheses, so Doob holds for the block transports
  (`stream_transport_moving_frame`; J any map with the tangency property, not required to be F's derivative).
  `HouseholderBlock`: the hypotheses are jointly satisfiable, with 0 < λ < 1, by a nontrivial block (reflection in a
  Gaussian weight; it states the frame map at j = 0 is a.s. c(w_0)1 with c(w_0) < 1 and c(w_0) not a.s. constant
  (`not_ae_const_tangentScale`) and not a.s. any fixed operator, so every i.i.d. frame map has that law; `householder_block_transport`,
  `householder_block_nondegenerate`), equivariance proved there. Not covered: that the shipped block meets the model
  (equivariance is tested; R is extended to antipodal pairs and zero vectors, F to a zero pre-normalisation state; h_0
  fixed; stream ε = 0), the per-block moments (item 3) and anything trained.

## L4 — Master Theorem coverage (task 136)

Task 136's contract: each master theorem of TP I–VI, the Lean theorem that proves it or the nearest one, every
difference, and the gaps G1–G10 that close it. Quotes are from the papers' transcriptions (TeX anchors as given there; the
TeX was not in the checkout); "paraphrase" marks the rest. TP5 states no master theorem ("nothing is proved in this
paper"); TP6's rigorous results (Thm 4.1, Prop C.2 assuming its fixed point, Thm C.3, App. D) are depth limits of linear
networks, not master theorems. Corollaries (GP / NTK convergence, TP2b `thm:main`, TP3's semicircle, Marchenko–Pastur,
free independence, Jacobian spectra) and applications (below the gaps) are outside the contract. Pnn cites the refereed
gpt-6-pro answer to prompt Pnn (§, theorem and counterexample numbers are the answer's).

Lean's base programs (`Programs.GenX`): square n×n matrices N(0, 1)·σ_k/√n with σ per use (0 allowed), forward / transposed
uses in any order, and nonlinearities of earlier G-vars and (NETSOR⊤+) earlier moments. LinComb is represented by
encoding. `Programs.NoRank.Initial` adds Gaussian initial vectors and random initial scalars (G1).
∪_d TP4's pseudo-Lipschitz degree d = ∪_p
`Limits.PseudoLipschitz _ _ p`. Complete convergence gives a.s. convergence under every coupling (`as_coupling`).
With only a.s. initial scalar convergence, the result holds on the given space. The GenX limit is a PL map of a
standard Gaussian with Ż coefficients c*_tk = E[ξ_t res_k] (Stein form `netsor_moment_zdot_stein`; Yang's form `netsor_yang_zdot` needs nonzero
opposite-class pivots). It satisfies Yang's recursive definition of Z (TP4 Def 7.3 / Rem F.2) at every k, zero
pivots included (`netsor_zdot_identification`; Yang's θ̊ for PL ψ).

### Statements

- **TP1 NETSOR** (`thm:netsorMasterTheorem` [L:490]): "Fix any NETSOR program satisfying `assm:equalDimNoNonlin+` with
  all nonlinearities controlled. If g¹, …, g^M are all the G-vars (inputs included), then for any controlled
  ψ : ℝ^M → ℝ, as n → ∞, (1/n)Σ_α ψ(g¹_α, …, g^M_α) →a.s. E_{Z∼N(μ,Σ)} ψ(Z)". Proved for NETSOR⁻ (no LinComb,
  `thm:netsorminMasterTheorem` [L:3574]); NETSOR∘ [L:3706] by unwinding. Paraphrase: NETSOR⁺ [L:2464], NETSOR∘⁺ [L:3721]
  and self-parametrized [L:2650] add `assm:asRankStab`, parameter-controlled φ(−; Θ) with external Θ →a.s. Θ̊ and input
  C-vars. VarDim [L:3771] asserts a.s. convergence as the minimum dimension grows, without a ratio limit (see 9a#13).
- **TP2 NETSOR⊤** (`thm:netsorTMasterTheoremFormal` [F:201-214]): "Fix any BP-like NETSOR⊤ program satisfying
  `assm:equalDimSampling` and with all nonlinearities polynomially bounded. If g¹, …, g^M are all the G-vars in the
  entire program, including all input G-vars, then for any polynomially bounded ψ : ℝ^M → ℝ" the average →a.s.
  E_{Z∼N(μ,Σ)} ψ(Z) (`eqn:extendedMuSigma`: Wh and Wᵀh′ uncorrelated). BP-like [F:157-165]: transposed uses read H-vars
  odd in the readouts v (others fixed), forward uses read H-vars not depending on v, v zero-mean input G-vars
  independent of all other G-vars. Paraphrase: NETSOR⊤⁺ [F:270-294], simplified ⁺ [F:451-472] (tests on any vectors, parameter-controlled ψ;
  initial vectors and scalars), VarDim [F:520-541] (ratios → ρ ∈ (0, ∞)), VarDim⁺ [F:577-636].
- **TP3 NETSOR⊤** (`thm:NetsorTMasterTheorem` [N:186-200]): "Assume all nonlinearities φ used in Nonlin are polynomially
  bounded. Then for any fixed k and any polynomially bounded ψ : ℝ^k → ℝ, as n → ∞, (1/n)Σ_α ψ(h¹_α, …, h^k_α) →a.s.
  E ψ(Z^{h¹}, …, Z^{h^k}) … for any collection of vectors h¹, …, h^k in the program". Rank stability
  (`thm:rankstabilitymain` [PS:129-130]): "If Z^y = b₁Z^{y¹} + … + b_kZ^{y^k}, then almost surely, for large enough n,
  y = b₁y¹ + … + b_ky^k". Paraphrase: L¹ for bounded ψ and conditional means [X:11-32], multi-coordinate convergence
  in distribution [X:103-116], NETSOR⊤⁺ mean convergence [X:150-161]; NETSOR⊤⁺ with rank stability, PL φ and
  polynomially bounded ψ [A:73-86], or parameter-controlled φ, ψ with external Θ [A:144-159]; VarDim NETSOR⊤ [A:356-364]
  and ⁺ (PL [A:366-379], PC [A:383-399]).
- **TP3 without rank stability = TP4 Thm 7.4 = TP2b** (`thm:PLNetsorT+MasterTheoremNoRS` [A:215-227];
  `thm:PLNetsorT+MasterTheorem` [TP4:1536-1549], [T:1014-1027], both "c.f. Theorem E.15" of TP3; TP4's wording, TP3 and TP2b say "per `setup:netsortplus`"): "Fix a Tensor Program
  initialized per Setup 7.2 and adopt `assm:MasterTheoremSmoothness`. Then (1) for any fixed k and any pseudo-Lipschitz
  ψ : ℝ^k → ℝ, as n → ∞, (1/n)Σ_α ψ(h¹_α, …, h^k_α) →a.s. E ψ(Z^{h¹}, …, Z^{h^k}) for any vectors h¹..h^k in the program,
  Z^{h^i} as in Def 7.3; (2) any scalar θ in the program tends to θ̊ almost surely." Setup 7.2: Gaussian W, Gaussian
  initial vectors, initial scalars θ →a.s. θ̊. A3: parameter-only Moment φ continuous; every other φ "pseudo-Lipschitz
  in all arguments, inputs and parameters" (= `GenX.JointPL`).
- **TP4b NE⊗OR⊤** (Thm 2.6.10 [TP4b:1219-1239]): "Consider a NE⊗OR⊤ program under Setup 2.6.3 (Gaussian) or Setup
  2.6.4 (non-Gaussian). Then as n → ∞, its scalars satisfy c →a.s. c̊. In Setup 2.6.4 this convergence also holds in L^p
  for every p ∈ [1,∞). In either setup, if the initial scalars are all Õ(n^-1/2) then c − c̊ = Õ(n^-1/2) as well."
  OuterNonlin: y_α = n^-r Σ_{β₁..β_r} ψ(x_α; x_β₁; …; x_β_r; c), ψ PL (2.6.3); no rank hypothesis (Assumption 4.7.5's
  "WLOG full rank" is applied to the scalar-free integrated program). Def 1.2.5 [TP4b:433] defines Õ(n^-1/2) by
  n^(1/2−ε) times the error tending to zero a.s. for every ε > 0. The vector comparison to iid joint ket rows
  is Thm 4.7.2 for NETSOR⊤ and Lemma 4.8.2 for NE⊗OR⊤ (Rem 2.6.11 [TP4b:1241-1246]).

### Coverage

| Paper theorem | Lean (nearest) | Differences (Lean vs paper) | Paper errors | Status |
|---|---|---|---|---|
| TP1 NETSOR / NETSOR⁻ / ∘ | `netsor_general_master_as` (tr ≡ false), `netsor_reuse_limit_kernel` | stronger: O(n⁻²), any coupling, transposes, σ per use; Borel controlled φ, ψ of the G-vars, one orientation per matrix: `netsor_controlled_master_rate` (G5a, O(n⁻ˢ) for every s), with Gaussian input G-vars of any mean and the N(μ, Σ) limit (`netsor_controlled_gaussian_limit`); PL: `netsor_bplike_inputs` (transpose-free programs are BP-like with no readouts) | 9a#7: eqn:U's n^{2k−1} should be n^k, so the a.s. step as printed fails; corrected, the proof stands | COVERED: `netsor_controlled_gaussian_limit` (stronger as listed) |
| TP1 NETSOR⁺ / ∘⁺ / self-param. | `master_initial_ae`, `master_initial_vectors_ae` (forward only), `netsor_moment_master_rate`, `netsor_moment_master_stable_as` | Rank-free JointPL form with independent Gaussian initial vectors and matrices, random input C-vars and continuous parameter-only moments. Jointly PL reads of external Θ use extra scalar registers. General parameter control: `netsor_pc_yang_probability` (class 𝒜_loc, G5b). The `StableLipAt` route covers deterministic initial scalars (`netsor_initial_scalars`). Conditional `assm:asRankStab` ⇒ `RankStableI SummableRate` under the product coupling (`netsor_asrankstab_bridge` (2)). | 9a#12: [L:2464] and [L:2650] are false under `assm:asRankStab` (P70 §1) | FALSE as printed. Square Gaussian PL form covered (G1). |
| TP1 VarDim | `vardim_forward_rate`, `vardim_complete_of_summable`, `vardim_as_of_summable`, `vardim_as_balanced_profiles`, `vardim_feedback_as_balanced_profiles` (rank-free feedback, transposes), `GaussianInputs.forward_rate`, `GaussianInputs.as_of_summable`, `vardim_moment_free_modes`, `vardim_shared_innovations_as`, `vardim_shared_feedback_as`, `vardim_shared_feedback_witness`, `vardim_shared_step_witness`, `vardim_shared_innovations_rate`, `vardim_gaussian_shared_innovations_as`, `vardim_shared_vs_product`, `vardim_borel_forward_rate`, `vardim_borel_gaussian_forward_rate`, `vardim_borel_as_of_summable`, `vardim_controlled_as_poly_profiles`, `vardim_borel_gaussian_as_of_summable`, `vardim_borel_step_witness`, `vardim_borel_gaussian_witness` (Gaussian inputs, class 𝒫 only: a step gate on an input coordinate, a test discontinuous on the tie set of a singular two-coordinate class block, which carries all the limit mass; the centre is evaluated on the masked `limitRow`) | moment-free, forward-only, PL inputs and tests, Gaussian initial rows by R2; tails O((min n)⁻ˢ) at every order and all positive profiles; complete and a.s. under every coupling on summable schedules; a.s. over each balanced box with one draw per profile; a.s. on proportional schedules (G6); a.s. on the whole width lattice under P72's shared-innovation coupling, Borel 𝒞 gates continuous a.e. under the limit law, one null set for all such tests, exact program law at every profile, also for forward PL moment feedback to `classRowLimit T 1`; with the same Borel 𝒞 gates and tests, P*(∃ n, min n ≥ N, |dev| ≥ ε) ≤ K N⁻ˢ for every ε, s, no pivot condition (`vardim_shared_innovations_rate`) (P72's coupling; extension ours); Borel φ, ψ in TP1's controlled class or polynomially bounded: tail ≤ K (min n)⁻ˢ for every s on every positive profile, no ratio condition, limit TP1's N(0, Σ) (`integral_limLaw_eq_realLimit`), a.s. under every coupling on schedules with Σ (min n)⁻ˢ < ∞ for some s (also with Gaussian inputs) and, for 𝒞, uniformly over sub-lattices max n ≤ (min n)^D; with Gaussian inputs (Borel and PL) centred at TP1's explicit E ψ(Z^c), Z^c ~ N(μ^𝒞, Σ^𝒞) of [L:3806] (`limitRow`, `limitRow_cov`) | 9a#5 typo; 9a#11 proof omits rectangular bookkeeping; 9a#13: minimum-width growth alone gives a false a.s. statement on TP1’s own product space [L:4104] (`vardim_slow_min_not_as`, [L:3811]). The forward PL conclusion holds in probability, and a.s. under shared innovations for 𝒞 maps continuous a.e. under the limit law (P72's coupling; extension ours; product vs shared: `vardim_shared_vs_product`); some bounded Borel test ψ can fail even there (`vardim_borel_shared_lattice_failure`) | COVERED in corrected form: every-order tails for Borel 𝒫/𝒞 with Gaussian inputs at N(μ^𝒞, Σ^𝒞); the a.s. mode is false as printed (9a#13) |
| TP2 NETSOR⊤ (BP-like) | `netsor_bplike_master_as`, `netsor_bplike_inputs` | PL maps and tests, Gaussian inputs, TP2 covariance, per-use σ, even forward inputs. The moment-free ⁺ case allows executed parity (G2). | 9a#2 typo; 9a#21 (ambiguity): read semantically; literal oddness rejects backprop, syntactic independence admits a false covariance | COVERED up to 9a#21: Borel polynomially bounded φ, ψ with the N(μ, Σ) limit (`netsor_bplike_gaussian_limit`), BP-like as the parity form `IV.BPLikeV`, incomparable with defn:BPlike's text |
| TP2 NETSOR⊤⁺, simplified ⁺, VarDim(⁺) | `netsor_bplike_plus_master_as`, `cdc_bplike_plus_master_real_ratios`, `cdc_bplike_plus_master_as`; as TP1 NETSOR⁺; `vardim_feedback_as_of_summable`, `vardim_feedback_as_of_ratio` (rank-free jointly PL ⁺, a.s. under any coupling on balanced summable and ratio schedules); with Gaussian 𝒱 and external Θ `vardim_feedback_initial_as_of_summable`, `vardim_feedback_initial_as_of_ratio`, BP-like limit N(μ^c, Σ^c) by `vardim_feedback_initial_bplike_law` | BP-like: jointly PL feedback and tests, Gaussian inputs, rank-free; square: O(n⁻²), a.s. under any coupling; VarDim: probability and integral Lʳ at positive real ratios. Balanced, summable schedules give a.s. tracking (see TP3 VarDim). Borel 𝒫 VarDim with transposes, not only BP-like (`vardim_borel_balanced_rate`, `vardim_borel_ratio_tendsto`, see TP3 VarDim): the limit is TP3's Z, where Ż can be nonzero (`vardim_borel_witness`). `master_initial_vectors_ae` covers jointly PL tests with parameters at equal dimensions. TP2's conditional `assm:asRankStab` is bridged at equal dimensions; at VarDim the rank-free results make it unnecessary (G4) | typos; 9a#22: BP-like ⁺ part 1 [F:270-294] is false (P70 §1 plus an unused zero-mean independent readout), and the remark at [F:397] is wrong | part 1 FALSE as printed. Corrected PL VarDim⁺ form with Gaussian 𝒱 and external Θ: a.s. under every coupling on proportional (`cdc_bplike_plus_master_as`), balanced summable and ratio schedules (`vardim_feedback_initial_*`), also with random initial scalars θ_m → c₀ (`vardim_initial_scalars_*`); PARTIAL: G9. |
| TP3 NETSOR⊤ | `netsor_general_master_theorem`, `netsor_general_master_as` | stronger: any coupling, O(n⁻²); Borel polynomially bounded φ, ψ [N:186-200]: `netsor_measurable_master_rate` (G5a, P76 Thm A at O(n⁻ˢ) for every s), limit `limLaw` (population regression recursion), = Z for PL φ (`netsor_measurable_pl_limit`) and TP3's Z for Borel φ with Gaussian initial vectors 𝒱 of any mean and S ⪰ 0, ZInit included (`netsor_measurable_zdot_identification`, `netsor_measurable_master_tp3`); LinComb by encoding; Z = Yang's (`netsor_zdot_identification`) | 9a#20: ZDot is undefined for non-differentiable φ; eq:ExpectationPartialDer is the reading | COVERED (ZDot read as eq:ExpectationPartialDer, 9a#20) |
| TP3 modes | `netsor_general_modes`, `netsor_initial_vectors_modes`, `netsor_plus_modes`, `vardim_modes`, `vardim_moment_free_modes` (both with `_reindex` forms), `vardim_ratio_modes`, `vardim_ratio_modes_as`, `vardim_box_modes`, `every_coupling_equivalence`, `vardim_shared_adversarial_fields` | PL mean and conditional modes [X:11-32], [X:79-85], [X:148-161], exchangeability and iid limits for distinct rows [X:103-116]. The PL conditional L¹ and a.s. limits hold under any coupling. Allowing a sub-σ-algebra B_n at each width strengthens the fixed-field statement [X:24]. VarDim is classwise at positive real ratios, with a.s. on proportional schedules and conditional L¹ under arbitrary diverging reindexings. Borel polynomially bounded tests on square NETSOR⊤ with Borel polynomially bounded φ, limit `limLaw` (TP3's Z by G5a's identification): [X:80]'s conjecture, containing [X:50-71] with two-sided bounds (9a#11) (`netsor_measurable_modes`, discontinuous witness `netsor_measurable_modes_witness`). Beyond proportional schedules (rank-free PL feedback with transposes): every mode on ratio schedules with w_m → ∞, conditional a.s. when Σ w⁻ˢ < ∞ (`vardim_ratio_modes*`); uniformly over balanced boxes with the moving centre, conditional a.s. with one draw per profile (`vardim_box_modes`). Without summability the a.s. conditional mode fails, for two-atom fields even under shared innovations (`vardim_shared_adversarial_fields`, width ⌊log(k+3)⌋); a.s. under every coupling is complete convergence (`every_coupling_equivalence`). Two-use width region (g = A1/√b, y = Aᵀh(g)/√a, Borel polynomially bounded tests, stated on the shipped VarDim evaluator: `Program.average .input` vs `realLimit`, Convention II): every test tracks its moving centre at every polynomial rate iff in probability iff log(1+√(a/b)) = o(log min(a,b)) (`two_use_width_region`). Open: the parameter-controlled ⁺ class (G5); moment-free and Gaussian-𝒱 ratio/box row models are not stated (their a.s. averages are, `vardim_balanced_*`, `vardim_feedback_initial_*`, `vardim_initial_scalars_*`) | 9a#11: one-sided bounds admit −x¹⁰⁰ | PARTIAL: G5 |
| TP3 rank stability | `netsor_rank_stability_general`, `netsor_rank_stability(_rate)`, `netsor_measurable_rank_stability`, `netsor_measurable_gram_rank_stability` | stronger: exact at every n, NETSOR⊤⁺ under `DegMomentFree` (every executed row is a limit row); TP1/TP2 zero stability too (f ≥ 0 PL, averages → 0 in prob.); Borel polynomially bounded φ, any transposes: zero stability with C independent of f and `lemma:rankStability` (1) as ker K_n = ker K* (P446 Thm 2.1); ⁺ with moment-reading H-vars: `borel_feedback_rank_stability`, when zero pivots are exact near the limit scalars; Yang's Z by `netsor_zdot_identification` | — | COVERED for NETSOR⊤ (Borel φ); ⁺: G5 |
| TP3 NETSOR⊤⁺ PL | `master_initial_ae`, `master_initial_vectors_ae`, `netsor_moment_master_theorem`, `netsor_moment_master_rate` | The corrected PL-test form follows from the rank-free result below. Yang's rank stability implies `RankStableG` under any coupling and `RankStableI SummableRate` under the product coupling (`netsor_asrankstab_bridge` (1)). | 9a#16: part (1) [A:73-86] is false with polynomially bounded ψ (P70 §1: PL φ 1, x, 1+θ, rank stable, bounded test 𝟏{x ≠ y}) | part (1) FALSE as printed. Corrected square Gaussian PL form covered. |
| TP3 NETSOR⊤⁺ PC | `netsor_moment_master_stable` (`MsStab` / `AvgStab`), `netsor_moment_master_stable_as` (`StableLipAt`, a.s.): no rank hyp., degree 1; `netsor_piecewise_master_theorem` (`RankStableG`, in prob., kinks without atoms) | Jointly PL external parameters can use initial scalar registers (`master_initial_ae`), at every degree without a rank hypothesis. General parameter control: `netsor_pc_yang_probability` (class 𝒜_loc, G5b). | 9a#3 "Fix a NETSOR⊤ program"; 9a#16: [A:144-159] is false under `assm:asRankStab` (P70 §1) | FALSE as printed. Lean covers PL and stable subclasses. |
| TP3 NoRS = TP4 7.4 = TP2b | `master_initial_ae`, `master_initial_vectors_ae`, `master_initial_in_probability`, `master_initial_complete` | Rank-free at every PL degree. Square Gaussian matrices and independent iid Gaussian initial vector rows (singular covariance allowed). Random scalars may depend on both. A3(1) continuous parameter-only moments, all moments and finite vector tests through the terminal moment. The mode follows the scalar hypothesis: a.s. on the given space, in probability, or complete. Lean proves convergence to the IV recursion `Program.limit`, which is Def 7.3's Z and θ̊ (ZInit, ZHat, ZDot as Rem F.2 and eqn:Zdot, ZMoment, ZNonlin⁺: `master_initial_identification`). Setup 7.2 omits 𝒱's independence of 𝒲 (tp4 9a#20, `master_initial_dependent_witness`). `netsor_moment_master_complete` gives O(n⁻²) for JointPL without initial data. | TP3 proof gaps (tp3 9a#12, #13, #15). Complete convergence from only a.s. scalar convergence is false (P70 §4). | COVERED with independent Gaussian matrix/vector draws, the limit being Def 7.3's (G1); eqn:Zdot needs a differentiable PL unwinding (Rem F.2's normal equations otherwise). |
| TP3 VarDim NETSOR⊤ / ⁺ | `vardim_feedback_balanced_rate`, `vardim_feedback_forward_rate` (forward: ratio-free centre), `vardim_feedback_as_of_summable`, `vardim_feedback_as_balanced_profiles`, `vardim_feedback_as_of_ratio`; with Gaussian 𝒱 `vardim_feedback_initial_balanced_rate`, `vardim_feedback_initial_as_of_summable`, `vardim_feedback_initial_as_balanced_profiles`, `vardim_feedback_initial_as_of_ratio`; moment-free cases `vardim_balanced_rate`, `vardim_balanced_complete`, `vardim_balanced_as_of_summable`<br>Borel 𝒫 with transposes `vardim_borel_local_rate`, `vardim_borel_balanced_rate`, `vardim_borel_balanced_as_of_summable`, `vardim_borel_ratio_tendsto`, `vardim_borel_reallimit_continuous`, `vardim_borel_witness`<br>`netsor_master_vardim_real_pl`, `cdc_zdot_identification` (moment-free), `cdc_plus_zdot_identification`, `cdc_plus_zdot_derivative`, `local_feedback_zdot_identification`, `class_zdot_identification`<br>`cdc_plus_initial_master_as` (PL ⁺ [A:366-379], a.s. on proportional schedules)<br>random initial scalars with Gaussian 𝒱 `vardim_initial_scalars_balanced_rate`, `vardim_initial_scalars_as_of_summable`, `vardim_initial_scalars_in_probability`, `vardim_initial_scalars_as`<br>`cdc_plus_master_real_ratios`, `local_feedback_master_real_ratios`, `cdc_plus_master_commensurate` (`RankStableG`)<br>`vardim_moment_free_modes`, `vardim_modes` (a.s. on positive proportional schedules, rank-free feedback) | PL with rank-free moment feedback and constant initial vectors gives every-order tails to the moving limit in a balanced box, complete and a.s. tracking under every coupling on summable schedules, one draw per profile, and a.s. convergence on ratio schedules with summable w⁻ˢ. At positive limiting ratios, every PL degree converges without rank stability. The moment-free and global joint PL cases give convergence in probability and Lʳ. Local joint PL gives convergence in probability, including ε-free norms with positive limiting denominators. Yang's Z with computed moments [A:321], including the expected-partial formula for differentiable frozen row maps (G3); ZDot read as `rem:ExpectationPartialDerVarDim` [A:346-352] (tp3 9a#20). PL ⁺ with Gaussian 𝒱 and external Θ_m → Θ₀: a.s. under every coupling on proportional schedules; Ż for local feedback (ε-free norms) and for 𝒱 (seed Ż = 0). Random initial scalars θ_m → c₀ (no measurability) together with Gaussian 𝒱, encoded as moment registers: a rate uniform over registers near c₀ in a balanced box, a.s. (moments b < T, external Θ) on balanced summable and ratio schedules, and in probability on balanced schedules without summability. Gaussian 𝒱 with feedback gives the same four forms (`vardim_feedback_initial_*`; Θ on summable and ratio schedules; the limit is TP3's Z when the body is `MomentPL`). `vardim_initial_scalars_as` and `_as_of_summable` add a.s. convergence of the moments b < T; `vardim_feedback_initial_*` has no moment-convergence clause, and neither family has a terminal read b = T. Non-PL moment-free VarDim is proved (`vardim_borel_*`, tails of every order), with transposes on balanced boxes around the moving centre TP3's Z at the profile's ratios, in probability on ratio schedules [A:356-364] and a.s. given Σ w⁻ˢ < ∞; non-PL VarDim with feedback (G5) remains open. With constant initial vectors the sharp a.s. criteria on ratio schedules cover PL with feedback (`vardim_beta_star_stretched_iff`), moment-free Borel polynomial growth and forward control (`vardim_borel_*_schedule_iff`) (under the product coupling the slow-schedule form fails, tp1 9a#13); with transposes no coupling helps: at (N, N²) the average is exactly N(0, 1) (CE 21), so the unbalanced statement is false in probability under every coupling. | 9a#3, 9a#12b (variance /n vs /m) | PARTIAL: G5, G9 (a.s. without summability: Gaussian 𝒱, non-PL feedback) |
| TP4b NE⊗OR⊤ scalars (Thm 2.6.10) | `nexort_master_theorem` (Def 2.6.1 syntax), `nexort_ket_law`, `nexort_ket_clauses` (Def 2.6.5); `nexort_ae`, `nexort_feedback_rate_as`, `nongaussian_master` (scalar feedback). Per readout: `nexort_in_probability`, `nexort_complete`, `nexort_ae_every_coupling`, `nexort_deterministic`, `nexort_tight_moments`, `nexort_scalar_rate_as`, `nexort_scalar_rate`, `nongaussian_scalar_in_probability`, `nongaussian_scalar_complete`, `nongaussian_scalar_rate`; Rem 2.6.11: `nexort_scalar_wasserstein`, `nexort_pl_wasserstein`, `nexort_vector_wasserstein`, `nexort_vector_wasserstein_nongaussian_general` (witness `nexort_vector_wasserstein_nongaussian_general_witness`), `nexort_wasserstein_witness`; Lemmas 4.9.2–3: `nexort_vector_partials`, `nexort_scalar_partials`, `nexort_scalar_partials_random`, `nexort_vector_partials_random` | Avg appends an executed coordinate average to the scalar tuple read by later kernels. Gaussian jointly PL prefixes give a.s. convergence and the conditional a.s. root rate on the given space. In Setup 2.6.4 the polynomially smooth prefixes give the same two conclusions without moment hypotheses, and every finite real L^p for p ≥ 1 when the initial scalars have uniform moments, which propagate through Avg. `PrimitiveProgram` also asks for a PL certificate, redundant on smooth executed lines. For Setup 2.6.4, the vector rate holds in Lean for every polynomially smooth program, with no staging assumption (`nexort_vector_wasserstein_nongaussian_general`); the witness reuses a matrix in both orientations. TP4b does not prove this extension. | 9a#7 undefined scalar arity, 9a#27 partial vs total derivative, 9a#30 Rem 2.6.11's W rate fails under the a.s. Õ, 9a#31 non-Gaussian vector rate unproved in TP4b | Thm 2.6.10's conclusions (a.s. and Õ(n^-1/2) in both setups, L^p in Setup 2.6.4) with fixed-program scalar feedback and random initial scalars on the given space (any c₀, any coupling). `nexort_master_theorem` states them for Def 2.6.1's syntax (initial scalars → any c₀; the Gaussian rate and L^p ask for a.e.-measurable initial scalars), and its limit is the c̊ of any kets satisfying Def 2.6.5's clauses on any probability space: the clauses fix the kets' joint law and every Avg (`nexort_ket_law`, `KetLimit`, `ketLimit_iff`). Dot is read as Rem 2.6.6's normal equations; eqn:dotket's E ∂ coefficients solve them under a differentiable PL unwinding (`stein_isGaussian`). Lemmas 4.9.2–3 hold with Avg feedback for fixed initial scalars and, integrated, for initial scalars independent of the draw (`_random`), uniformly over programs of one structure whose nonlinearities share one profile (Def J.1 coverage: the claim text). |
| TP4b vector comparison (Thm 4.7.2, Lemma 4.8.2) | `nexort_vector_rate_as`, `nexort_vector_rate`, `gaussian_empirical_*`, `nongaussian_empirical_*` | Gaussian normalized Frobenius error to iid joint ket rows inherits the input root rate, a.s. on an extension preserving the sample or completely under complete-rate inputs. With external scalars, both setups give population empirical W_q convergence in probability and completely for each fixed finite real q ≥ 1. The given-space a.s. form allows Avg feedback and works on one event for all such q | — | Gaussian vector comparison and both empirical extensions covered |

### Gaps, in dependency order

**L** = Lean engineering on existing machinery; **H** = hard: a gpt-6-pro prompt in the PR that opens it.
- **G1 convergence covered for TP4 A3 with independent Gaussian matrix/vector draws.** `master_initial_ae` and
  `master_initial_vectors_ae` give a.s. limits on the given space for each moment and each fixed PL vector test,
  including reads of the terminal moment (P68 R2, P73 E1). JointPL kernels allow initial scalars or external Θ to
  depend on both matrices and initial vectors. Continuous parameter-only moments enter as additional scalar
  parameters (P67 R2a). `master_initial_in_probability` and `master_initial_complete` transfer the corresponding
  scalar convergence. P70 §4 rules out complete convergence from a.s. scalar convergence alone. Lean proves
  convergence to the IV recursion `Program.limit`, identified with TP4 Def 7.3 by `master_initial_identification`;
  `master_initial_dependent_witness` shows the independence of 𝒱 from 𝒲 is needed. Dependent matrix/vector initialization and general parameter
  control lie outside this coverage (G5b for parameter control).
  - `netsor_initial_vectors` retains the O(n⁻²) deviation rate for JointPL programs with Gaussian initial vectors.
  - `netsor_moment_random_scalars` proves `MomBdd` for tight scalars. Its convergence clause overlaps G1 at d = 0, with a GenX limit and no Lean bridge.
  - `netsor_initial_scalars` gives arbitrary rate-ideal bounds under `StableLipAt` with deterministic initial scalars.
  - `nexort_ae` (G10) is the jointly PL given-space conclusion in NE⊗OR⊤.
  - VarDim: `vardim_initial_scalars_*` give, under every coupling of the Gaussian seed, with Gaussian initial vectors
    and initial scalars θ_m → c₀ (no measurability) as moment registers, a rate uniform over registers near c₀ in a
    balanced box, a.s. class averages, moments (`b < T`) and external Θ_m → Θ₀ on balanced summable and ratio
    schedules, and in probability without summability; jointly PL φ and tests, limit frozen at c₀ (Ż by
    `class_zdot_identification`), witnesses `VarDimWitness.random_scalars`, `_alternating`. Without initial scalars:
    `vardim_feedback_initial_*` (the `ClassSeeds` encoding, witness `vardim_feedback_initial_witness`).
- **G2 (L)** `netsor_bplike_master_as` gives vanishing Ż and TP2 covariance, including zero pivots.
  The moment-free ⁺ case covers executed parity. `netsor_bplike_inputs` retains the bound in every rate ideal
  for parity certified on the user's maps. `netsor_bplike_witness` goes beyond FwdThenBwd. For Borel maps,
  `netsor_bplike_gaussian_limit` gives the Gaussian limit (G5a).
- **G3 (L)** `netsor_zdot_identification` identifies square Ż through zero pivots. In the real-ratio limit of
  `cdc_plus_master_real_ratios`, `cdc_plus_zdot_identification` gives TP3's [A:321] hat law and normal equations
  with a.s. uniqueness at singular Grams. `cdc_plus_zdot_derivative` gives [A:346] for differentiable frozen maps.
  External scalars and non-PL feedback are outside this scope. `local_feedback_zdot_identification` extends [A:321]
  to local feedback with ε-free norms, and `class_zdot_identification` to Gaussian initial vectors (seed Ż = 0,
  seed block independent of the program hats).
- **G2⁺ (L)** The TP2 ⁺ results above assume executed parity with recomputed moments and give recursive Gaussian
  covariances and scalar limits. Witnesses `netsor_bplike_plus_witness` and `cdc_bplike_plus_witness`
  use a shared W and Wᵀ with transpose variance 18 at square widths and 36 at ratio 2. Initial scalars and external
  parameters: `cdc_bplike_plus_master_as` / `cdc_plus_initial_master_as` / `vardim_initial_scalars_as` give a.s.
  under every coupling on proportional schedules (n_c/m → ρ_c > 0), Gaussian 𝒱, PL ψ, external Θ_m → Θ₀ and
  initial scalars θ_m → c₀ a.s.; `vardim_feedback_initial_*` and `vardim_initial_scalars_*` extend both cases to
  balanced summable and ratio schedules.
- **G4 (L), closed for square programs** `netsor_rank_stability_general`: every executed row is a limit row
  (`DegMomentFree`), so rank and zero stability hold exactly at every n for continuous y, y^i of the G-var row
  (Borel y: TP3 rank stability row; moment-reading H-vars of ⁺ programs: G5). `netsor_asrankstab_bridge`:
  TP3's `assm:asRankStab` ⇒ `RankStableG` (any coupling), ⇒ `RankStableI SummableRate` (product coupling: the
  zero-pivot events are independent, second Borel–Cantelli); TP1/TP2's conditional form ⇒ `RankStableI SummableRate`
  (product coupling, induction over the uses). The VarDim bridge (TP1/TP2's form to `cdc_plus_master_commensurate`'s
  `RankStableG`) is not needed: `cdc_plus_master_real_ratios` and `vardim_modes` prove the conclusions rank-free at
  positive real ratios, commensurate profiles included (both with constant initial vectors, as
  `cdc_plus_master_commensurate`). Witness beyond `DegMomentFree` and `NonDegenerateG`:
  `netsor_asrankstab_witness` (a zero-pivot use reading a random moment, used again; both forms hold exactly). It has
  P70 §1's structure (an input c_n 𝟏 with random c_n = 1 + m², m = avg (g⁰)²), so only its PL-test conclusion is
  true; P70's refutation for the test 𝟏{x ≠ y} is checked by hand (audit) but not formalised.
- **G5 (H)** Nonlinearity classes beyond PL; the piecewise theorem covers kinks without atoms.
  - **Borel φ with moment feedback, any transposes (square).** Under the standing Borel and frozen-growth
    conditions, including scalar maps continuous at their population inputs, `borel_feedback_master` gives
    O(n⁻ˢ) for every s and a.s. convergence under every coupling. It assumes exact relations at zero pivots
    near the limiting scalars and H1 for inputs, moments and tests **after reconstruction**. With constant
    coefficients and full-row H1 this includes every polynomially bounded Borel test that reads no scalar
    (`borel_feedback_constant`). Also `borel_feedback_prefix_rank` (on the rank event), `borel_feedback_rank_stability`,
    `borel_feedback_modes`, `borel_feedback_identification` (the limit); counterexamples C1, C1b, C1c, C3 in
    `Proofs/BorelFeedback/`. The square master, modes and rank results specialize the one-class VarDim program.
    Necessity (P478, `Proofs/ZeroPivot/`): `borel_feedback_exec_iff` gives every full-row (H1) test at rate iff
    executed zero-pivot inputs equal the limit-coefficient combination of the retained inputs off an O(n⁻ˢ) event,
    positive-pivot functions concentrate and the scalars converge. No program-level iff exists
    (`zero_pivot_no_program_iff`: same matrices, inputs and scalar laws, opposite outcomes). Exactness is needed only
    on a set the scalars leave at a fast rate (`borel_feedback_support`, strictly beyond `borel_feedback_constant`).
    On paper only: the program-level iff on determining (e.g. analytic) classes and its first-failing-pivot converse
    (P478); counterexamples C2a, C2b, C4, C6, C7. Open: an informative program-level necessary condition outside
    determining classes. The width region with transposes: VarDim "Obstructions" below.
  - **VarDim Borel feedback, any transposes** (`Proofs/BorelFeedback/VarDim/`). Write m for the minimum width.
    Tails below are O(m⁻ˢ) for every s at fixed positive tolerance, jointly for the class average and scalars
    unless restricted to another event. Balanced widths lie in [m, Rm]. Source normalization uses the matrix's
    source width even at a transpose; input normalization uses the current input width.
    - **Null sets and rank (§2.3).** For fixed polynomially bounded Borel gates, `vardim_null_ratio_invariance`
      preserves null sets, retained sets, zero pivots and their coefficients across nonzero orientation scales
      and arbitrary cross factors. For moment-free programs `vardim_borel_rank_box` transfers null-set avoidance
      and linear relations and identifies the empirical Gram kernel and rank of fixed Borel features with all-order
      failure bounds on balanced widths. The reference is the equal-width almost-sure kernel; no feature moments.
    - **Local and uniform limits (§§3.1–3.2).** With source normalization, `vardim_feedback_local` assumes exact
      reconstruction at zero pivots, regular scalars and H1 after composition at one positive ratio. It gives local
      tails at that fixed population, inverse-base-width tails on ratio schedules, convergence in probability as
      the base grows and a.s. under every coupling if some inverse power is summable. Under admission throughout
      the closed ratio box, `vardim_feedback_box` gives continuous centres, uniform tails at the actual ratios,
      a.s. tracking on schedules with a summable inverse power of m and class exchangeability.
      `vardim_hybrid_local` and `vardim_hybrid_box` allow dead zero pivots whose matrices are never reused later:
      polynomial oscillation envelopes control the free coordinates and scalar perturbations, with exact
      reconstruction for the other zeros. `vardim_class_factor` factors the positive-coordinate law over classes,
      localizes masked reconstruction and integrates envelope sections over the complementary factor.
    - **Modes.** The two box theorems and `vardim_feedback_ratio_modes` (exact, fixed limiting ratio) give
      convergence of every finite absolute error moment of order ≥ 1, active-row means and conditional L¹ on
      the draws for bounded tests or globally polynomial programs and tests. Conditional a.s. tracking on
      couplings is guaranteed if some inverse power is summable. Global program growth alone gives envelope
      moments in every class. The fixed-ratio theorem also gives joint weak convergence of distinct rows and setwise row
      convergence under ConstantHyp.
    - **Feedback rank.** At one reference, `vardim_exact_rank` assumes exact reconstruction with no dead slots,
      regular scalars, reconstructed oscillation bounds and active scale limits. Each orientation's prefix input
      rank equals its positive-pivot count with all-order failure bounds. Local relations hold simultaneously on
      active rows when valid for all nearby scalars off one reduced-law null set. For admissible features, Borel
      lifts continuous at the centre, forming a kernel basis there and satisfying those local relations, give
      the empirical Gram rank and the kernel span at the empirical scalars, even for varying coefficients.
      With regular scalars, full-row H1 and constant local zero-pivot identities throughout the balanced box,
      `vardim_feedback_rank_box` gives rigidity, null-set, relation and Gram stability. The lifted kernel result
      needs H1 features, constant nullity and measurable lifts independent and continuous at the centres that
      annihilate the features simultaneously on a common scalar tube off one null set.
      `vardim_rank_local` and `vardim_rank_box` assume RestrictedHyp and zero-coordinate oscillation control
      of the test. They bound deviations intersected with the reference rank event, not conditional probabilities.
      The box also needs a constant zero pattern. Vanishing complement mass gives convergence in probability as
      the base or minimum width diverges; all-order complement bounds give unrestricted tails. With pointwise
      RestrictedHyp, `vardim_dominating_rank_rigidity` forces the zero pattern for measurable events locally
      dominated by reference rank events and with positive lower mass on each floor schedule.
    - **Controlled.** `vardim_controlled_forward` assumes forward uses only, regular scalars (Borel maps continuous
      at their population inputs), exact zero-pivot reconstruction and controlled subquadratic exponential
      envelopes after composition. The unit-scale population is centred Gaussian, with tails over all profiles
      and a.s. tracking with one draw per profile on polynomial lattices (each width ≤ mᴰ for fixed D ≥ 1).
    - **Directed widths.** For input normalization, bound input/output ratios on Stein edges (an earlier opposite
      use). `vardim_directed_moment_free` gives rigidity and rank stability for polynomially bounded Borel gates.
      `vardim_directed_feedback` gives local exact, hybrid and rank-restricted tails. Exact or hybrid admission
      throughout the closed image of square-root edge ratios gives continuous moving centres and uniform tails.
      Tracking holds in probability as m → ∞, a.s. on schedules with Σ mⱼ⁻ˢ < ∞ for some s, and uniformly a.s.
      with one draw per profile on each polynomial lattice. Bounded continuous product tests and bounded-test
      marginal modes hold on the box. Polynomial upgrades require global growth and a polynomial lattice.
      Each supplied reordering needs admission on its own closed image, equality of the specified class/test
      average on every draw and equality of the scalar vector up to permutation. For a finite family the centres
      agree on overlaps. ConstantHyp throughout the closed image gives rigidity. Regular scalars, exact
      reconstruction and controlled envelopes with one orientation per matrix give the centred Gaussian form.
    - **Initial values and source normalization.** `vardim_initial_scalars` allows convergent overrides of fixed
      time-zero slots under active scale limits and exact or hybrid admission at the reference.
      `vardim_companion_identify` identifies diagonally rescaled prefix laws and scalars at positive transpose
      scales for regular scalar maps and Borel integrands polynomially bounded at the population parameters.
      `vardim_convention_i_directed` assumes companion admission on the closed transpose-scale image, yielding
      continuous boundary centres, directed tails and a.s. polynomial-lattice tracking.
    - **Obstructions.** `vardim_stein_direct_necessity` and `vardim_stein_monomial_necessity` give moment-free
      failures of tightness, not of moving-centre tracking. The cosine comparison assumes the phase subsequences.
      `vardim_counterexample_6a`, `vardim_counterexample_6b` and `vardim_counterexample_76` respectively isolate
      moving rank events, growth above quadratic and scalar feedback missed by vector reads.
      `dyck_refocusing_path_sum`: closing ratio times the path weights of the reads of a return is its refocusing
      trees' monomial sum, for arbitrary reuse.
      `dyck_primitive_block`: a primitive balanced block on a read path is a refocusing tree with its matched pairs'
      monomial.
      `dyck_structural_pivot`: eliminating a structural zero pivot maps every refocusing tree of the eliminated usage
      to one of the original with the same monomial, gives `g^u = Σ c_a g^a`, and leaves the run unchanged off `u`.
      `vardim_stein_inner_variance`: cutting before closure gives a 2M²/n variance floor if the root is unused inside.
      `vardim_stein_downstream_converse`: polynomial gain in downstream width: the admissible chain's power test
      misses every deterministic centre at tolerance ½.
      `vardim_stein_moving_centre_converse`: the same for polynomial gain in closing width.
      `vardim_stein_inner_converse`: the same for any inner width if the root matrix is unused inside;
      `vardim_stein_inner_witness` is a growing cut where it holds and the closing-width hypothesis fails for all δ > 0.
      Each converse also misses every centre by √floor/2 with probability ≥ (3/4)²/9^d at every profile, gain-free.
      `vardim_borel_tower` proves failure past the iterated-log margin at the gate evaluation width.
      `vardim_borel_slice` exhibits the failure on widths (m, m·3(⌊log₂ m⌋+1)): M_T² ≍ log ν, so polynomial gates track
      (by P479 Corollary (i), paper only) yet the Borel window after a two-use slice fails with probability ≥ c.
      `vardim_tower_window` gives the recursive window criterion using e²p caps and a last-hit bound of 1/2.
      `vardim_shifted_variance` bounds shifted polynomial variance by its top Hermite term.
      `vardim_polynomial_pivot_floor` gives a uniform floor for nonzero polynomial gates on simple graphs (no zero
      pivots, which Lemma 2(2′)(a) allows).
      With matrix reuse, `reuse_polynomial_floor` instead gives an inverse-polynomial floor in the Dyck radius
      for pivots and retained Gram blocks (moment-free row polynomials, positive pivots at one profile).
      `square_floor_witness` applies it to the fourth gate z₁² with the two inputs 1 and z₁ retained.
      `vardim_borel_pivot_floor`: P479 Lemma 2(2′)(b), conditional: on a simple graph whose gates before K are all
      live Borel gates (no zero pivots, which (b) allows), if every Stein coefficient is
      ≤ (2Λ·max(1, earlier 1/π))^a then every pivot is positive with 1/π ≤ a height-K tower in Λ. Lemma 2(1)'s Stein
      bound is assumed, not proved; Λ is free, not 1 + max_T M_T, so 1/π_n ≤ T_K(Λ_n) is not established.
      The Lean constant c in `vardim_borel_tower` comes from crude ½ caps; the paper gives P(bad) → 1.
      `dyck_source_obstruction`: the main theorem with `.input` replaced by `.source` is false: one transpose has an
      exactly N(0,1) average.
      `dyck_region_unbounded_witness` (Example Y, P449d2 CE 7.7): a return in D_1 whose own Stein ratio is unbounded.
    - **Dyck-region tracking (P479 Theorem 1).**
      `dyck_projected_exponential`: two-sided sub-Gaussian tails for bounded Borel projected row tests.
      `dyck_projected_variance`: the Mehler bound with constant 2 for square-integrable tests, any rank.
      `dyck_projected_cube` (P479 Lemma 3): uniform fluctuations on a cube with absolutely continuous sections.
      `dyck_projected_floor`: every order at the class-specific CLT floor, without a width ratio bound.
      `dyck_population` (P479 Lemma 2, P483): per-profile moment, pivot and return-coefficient bounds polynomial in
      the size bound ρ, with the cross moment and conditional-expectation oscillation of a first use under the
      read-path budget.
      `dyck_rate_uniform` (P485 Theorem 3', from `fb_rate_core`): constants fixed by the program, class, family with
      its radius and θ-jet envelope (not by the observables); rate `ν^-κ (size/r)^cc` for the average and the scalars at every
      profile of the family with `(size/r)^c₀ ≤ √ν/C₀`. `dyck_rate_subpoly`: every-order tracking when `size/r` is
      `ν^o(1)`. Both, with `fb_rate_core`, take `JetBoxes` with a shared inactivity and jet radius per profile
      (`r i`), not `LocalJets`.
      `dyck_feedback_rate` (P484 Theorem 3 on the Dyck region, each gate inactive or active, maps locally bounded and
      continuous at their centres (`MapsCont`, via `fb_rate_cont`; no rate on the modulus, the tolerances are chosen
      backwards), gates and moments local θ-jets (`LocalJets`: `PolyJet S` on a neighbourhood `S` of the compact centres
      of steps k..K, i.e. regular mixed-derivative jets in θ (each coordinate differentiated at most once, absolutely
      continuous slices) with polynomial envelopes on every closed ball of radius at most one inside `S`;
      `LocalJets.jetBoxes` turns it into uniform-radius `JetBoxes`): a profile-dependent test under one θ-jet envelope
      on a neighbourhood of the final centres, chosen after the tolerance; `exp_usage_witness` has a gate `u₀ e^{-θ}`
      on the moment `E u₀²` that is no global `PolyJet` (`exp_gate_not_polyJet`) and satisfies it, on nonempty regions;
      `sqrt_usage_witness` feeds the same mean square to `Φ(x) = √|x - c| + 1{x ≥ 2}`, continuous at the population
      input 1 but not at 2. The transpose gate reads `u₀ · rmsScale(Φ(x))`; its output average tracks the Stein ratio
      times `rmsScale(Φ(1))` jointly with both scalars, even at c = 1 (`dyck_cont_map_witness`).
      `dich_usage_witness` has a gate `max(u₀ - θ, 0)` on the same moment (value 1 at every profile): `Active` holds,
      and on regions of radius at least one no neighbourhood of the centre has a.e.-constant zero set, so no local form
      of `dich_of_zero_iff` applies; no claim cites it.
      Theorem 1 below is its L = 0 case. Population bounds need only `MapsCtl`: scalar maps preserve polynomial
      bounds in ρ (automatic for bounded ρ by local boundedness). The quantitative rates additionally need
      `MapsLipAt`, polynomially bounded slopes from each population input within radius r. `PolyMaps` implies
      both; `sqrt_usage_witness` has `MapsCtl` for every shift and, on positive-radius nonempty families,
      `MapsLipAt` exactly for c ≠ 1, despite the jump at 2.
      `dyck_dichotomy` (S10): under `Admissible`, `LocalJets` and `Dich`, inactive steps have zero pivot and active
      ones a uniform pivot floor on the region (finite radius), with a bounded size and one inactivity radius
      at most one.
      `vardim_dyck_moment_free_rate`: the in-probability rate of P479 Theorem 1 (Convention II); the
      sample-coefficient clause is not formalised.
      `dyck_schedule_as`: almost sure tracking of the moving centre under every coupling, on schedules whose inverse
      minimum width is summable at some order (Theorem 1's coupling clause).
      `dyck_reuse_zero` (moment-free, Convention II): for pseudo-Lipschitz gates, arbitrary reuse and
      zero pivots, a solution on all earlier opposite uses is bounded pairwise by the original tree
      sums times a polynomial in one plus their total mass. On each finite Dyck region the retained
      Yang coefficients are bounded by a constant times the sum over all roots.
      `dyck_reuse_zero_witness`: a read zero pivot with both retained members read; a later edge ratio
      diverges within the unit region.
      `dyck_path_jets`: for moment-free polynomial-growth Borel gates, the Gaussian next-input integral
      on a compatible causal support has all directional derivatives. A nonzero mixed source response
      requires a syntactic path, counting repeated labels at zero (`usage_face`: all labels on Taylor
      faces). `dyck_path_jets_witness`: threshold behind a discarded copy, first derivative zero and
      second positive. `PathJet.usage_refocus` is a bound on a supplied-table integral, not a
      moving-centre coefficient theorem. Fix the Gaussian weight, projection, compatible tables,
      opposite source direction and radius D₀ > 0. Require both `‖p‖ ≤ D₀` (including the source
      coordinate) and `|p.2 l| ≤ D₀ * U.refocusSum n j r` for every active pair (`B l j r ≠ 0`).
      The edge ratio times the absolute source derivative is bounded by the all-root tree sum
      times a constant depending on D₀ and the fixed data, not on the width profile.
      `dyck_reuse_borel` (moment-free, Convention II): for polynomial-growth Borel gates respecting
      the declared reads, with arbitrary reuse and zero pivots, on each finite Dyck region there are
      pairwise tree bounds before reduction. The actual retained Yang coefficients satisfy the
      normal equations, give the moving row almost surely and obey the all-root bound. A fixed
      reconstruction from the pivot relations and weighted elimination give compatible tables
      and both parameter bounds above. Constants may depend on the region radius.
      `reuse_borel_floors` gives one floor for positive pivots and retained Gram blocks at every
      prefix length through K, including the block after the last instruction.
      `reuse_borel_regression` bounds same-orientation regressions from above in absolute sum.
      `dyck_reuse_borel_witness`: at every positive profile, a threshold reading a discarded copy
      gives a positive retained link whose own tree sum vanishes. All equal-width profiles lie in
      the unit region. No scalar feedback or general lower bound on individual coefficients.
      `dyck_reuse_relative`: at the actual population solution, vary the completed Gaussian
      covariance by δ in bilinear norm (uniformly bounded factors, inverses and Jacobians) and the
      compatible shift table by δ times a bounded multiple of the pair tree sum plus output-class
      floor. One linear representative of the response change works on the whole support. Its
      coefficients cost O(δ) times the incoming weights plus the input-class floor; after closing
      a return this is the pair tree sum plus output-class floor. No alignment of factors is needed.
      `relative_witness` gives a strictly negative response change on a threshold reading a discarded
      copy, for a dilation of the completed Gaussian at any profile in the unit region.
      `dyck_frozen_tracking` (moment-free Borel reuse, arbitrary zero pivots) bounds the **joint**
      resampling probability of passing `Empirical.Checks` and missing the fully frozen recursion by
      at least η times the class floor. It is O(min-width⁻ˢ) at every order, not a conditional
      guarantee or a general bound on check failure. Checks cover retained Gram invertibility,
      live regressions and scales, maximum leverage and a finite empirical moment. `ranked_support`
      requires leverages ≤ 1/2 and positive fitted scale at live steps; `checks_ae` recovers the
      discarded relations almost surely. `fitted_tail` allows a fitted test on the whole cube.
      Still needed: identify the empirical score pairing on the retained basis with the fitted
      shift and its frozen expectation with the perturbed Gaussian response, then close the
      high-probability induction on diagnostics and shift errors.
      `dyck_frozen_threshold` (two sampled steps of `repeatUsage`, true-class width n): the
      discarded copy gives a threshold average with frozen and population means 1/2. For every
      profile in the unit region, the **unconditional** two-sided tail at η is ≤ 2 exp(−nη²)
      and the mean-square error is ≤ 1/(2n). These direct projected estimates avoid the generic
      cube constant: `dim 7 = 105` already contributes a factor **2⁴²⁰** at s = 1.
      For each order r set μᵣ = E(1 + 2|Z|)ʳ for standard Gaussian Z. With Hᵣ = max(3ʳ, 2μᵣ)
      the checks pass with probability ≥ 1/2 and fail with probability Oᵣ(1/n).
      The separate `frozen_witness` with cutoff 3ʳ proves only positive probability of a checked
      nonzero fluctuation at each width, not a uniform lower bound.
    - **Width region (P479, paper).** For moment-free Borel programs ∪_R {max_T M_T ≤ R} is exactly the region of
      uniform every-order tracking with tight centres, under arbitrary reuse with structural zero pivots; tracking
      beyond it is iff log(1+M_T) = o(log ν) for polynomial gates and lies between iterated logarithms for Borel gates.
      Lean: the two-use slice `two_use_width_region` (iff log(1+γ) = o(log ν), every order ⇔ in probability).
  - **Rank-free feedback (square).** For maps with integrated joint oscillation (H-cont),
    `linear_rank_free_rate`: inputs of at most linear growth, moments and tests of at most quadratic growth, O(n⁻ˢ) for
    every s without a rank hypothesis. Every degree holds iff the total opposite-class correction has bounded moments (`all_degree_reduction`); sufficient: gates jointly Lipschitz near the
    limit (`local_joint_lip_rate`), or jointly PL given the global tail premise (`local_joint_pl_rate`). Mixed growth
    with a pivot or direction condition at opposite uses (`mixed_growth_rate`) and exact opposite relations
    (`exact_opposite_rate`) cover the selected columns and their admissible tests. Higher degrees fail in general:
    gates of linear growth can have diverging fourth moments (`spike_diverges`), and one more quadratic gate breaks a
    bounded test (`extra_bounded_test_fails`). For VarDim (§4.2), `vardim_rankfree_box` gives continuous
    moving centres, uniform tails and a.s. tracking on inverse-power summable schedules under source normalization
    on a balanced box. `vardim_directed_rankfree` gives continuity and tails under input normalization with bounds
    on **all** used edges. Both need regular scalars and integrated joint oscillation with linear gates and
    quadratic moments and test on the entire corresponding closed ratio image.
  - **G5a** Borel moment-free classes, discontinuous included: proved in Lean. `netsor_measurable_master_rate`:
    TP3 [N:186-200]'s hypotheses (Borel polynomially bounded φ, ψ, any transposes), O(n⁻ˢ) for every s,
    a.s. under every coupling. `netsor_controlled_master_rate`: TP1's controlled class, one orientation per matrix,
    tests of the G-vars. Limits: the Lean limit is `limLaw` (population regression recursion); it is Z for PL φ
    (`netsor_measurable_pl_limit`), for Borel φ it is TP1's / TP2's N(μ, Σ) with Gaussian input G-vars on one-orientation and BP-like programs
    (`netsor_controlled_gaussian_limit`, `netsor_bplike_gaussian_limit`) and TP3's Z with any transposes and Gaussian 𝒱
    (`netsor_measurable_zdot_identification`, ZDot read as eq:ExpectationPartialDer, tp3 9a#20); C not explicit;
    𝒱 is encoded as G-vars of fresh matrices on the input 1 and read back through v = μ + √S ξ
    (`TPCor/BorelZInit`). Witnesses evaluate the limit (live Stein
    term; q_* > 0). Controlled tests with transposes are refuted as an extension; a uniform L⁴
    row envelope suffices instead.
    VarDim forward: `vardim_borel_forward_rate` and `vardim_borel_gaussian_forward_rate` run the same induction on a
    padded per-class design (`Design`, same-class seeds only), tail K (min n)⁻ˢ for every s on every positive
    profile, for 𝒫 and TP1's controlled class; the limit is TP1's N(0, Σ) (`integral_limLaw_eq_realLimit`), with
    Gaussian inputs TP1's N(μ^𝒞, Σ^𝒞) of [L:3806] (`GaussianInputs.limitRow`, `limitRow_cov`; also the PL centre).
    Witness `vardim_borel_step_witness` (step gate at widths (m+1, (m+1)²), limit 1 − Φ(√2)).
    VarDim with transposes: the Borel limit is `realLimit` at every ρ > 0 (TP3's Z_VarDim, non-Gaussian with
    transposes), so `vardim_borel_local_rate` tails are uniform near ρ; compactness of the box's normalised ratios
    gives `vardim_borel_balanced_rate` (moving centre) and `vardim_borel_balanced_as_of_summable`;
    `vardim_borel_ratio_tendsto` (CvP as w → ∞, a.s. if Σ w⁻ˢ < ∞), `vardim_borel_reallimit_continuous`. Witness
    `vardim_borel_witness` (g¹ = Aᵀ1{A1 > 0}, limit (ρ_true/ρ_false)/√(2π)).
  - **G5b** Parameter-controlled ⁺ theorems: settled, refuted (P70 §1). TP1 [L:2464], [L:2650], TP3 [A:144-159],
    TP3 [A:73-86] part (1) with polynomially bounded ψ, and TP2 [F:270-294] part 1 are false under rank stability
    (tp1 9a#12, tp2 9a#22, tp3 9a#16). Corrected (P447): `netsor_param_controlled_master` proves the theorem
    under `RankStableG` for class 𝒜 (Borel, jointly polynomially bounded, continuous at the
    limit a.e.); parameter control plus a.e. continuity of the frozen map gives the continuity, and piecewise
    programs without kink atoms are in 𝒜. Growth is needed only near the limit moments (𝒜_loc:
    `netsor_pc_local_master_prob`, `netsor_pc_local_master_rate`). If each zero-pivot input and all earlier
    inputs in its class ignore moments, rank failures belong to every polynomial rate ideal
    (`netsor_pc_rankstablei_of_degmomentfree_a`). Yang's rank stability gives convergence in probability
    under any coupling (`netsor_pc_yang_probability`), complete and a.s. convergence under the product
    coupling (`netsor_pc_yang_product_modes`). External parameters: `netsor_pc_internal_independent_rate`,
    `netsor_pc_internal_independent_as` (independent), `netsor_pc_external_readout_as` (dependent, readout only).
    Without rank stability: linear inputs with quadratic moments and tests (`netsor_pc_linquad_master`), and mixed growth
    (`netsor_pc_driven_mixed_master`) when each opposite use before a selected column grows only in selected columns and
    has a nonzero limit pivot or an empirical pivot that vanishes with probability → 1. It cannot be dropped in general
    (P447b Counterexample 3.2; as a square feedback program `spike_diverges`, `extra_bounded_test_fails`).
- **G6 (L), PL modes proved.** `netsor_general_modes` gives exchangeability, convergence in every finite Lʳ
  (r ≥ 1), uniform single-row means and iid limits for distinct rows of square moment-free NETSOR⊤. For every PL
  test, conditional averages converge in L¹ and a.s. under any coupling. TP3 [X:24] allows any fixed sub-σ-algebra.
  Lean strengthens this to a sequence B_n. That is exact: a.s. under every coupling and B_n iff Σ L¹ tails < ∞
  (`conditional_tails`, P449d Thm 8.1; bounded: iff complete, `conditional_tails_bounded`).
  `netsor_initial_vectors_modes` and `netsor_plus_modes` give the same modes with Gaussian inputs and/or jointly PL moment feedback, without rank hypotheses. `vardim_modes` (feedback)
  and `vardim_moment_free_modes` apply classwise on positive proportional schedules. Their `_reindex` forms retain
  the mean and distribution modes, including conditional L¹. Borel tests (`RowModel` takes the test class): `netsor_measurable_modes` gives the same modes, limit
  `limLaw`, for every Borel polynomially bounded test with Borel polynomially bounded φ, TP3's conjecture [X:80]. Its
  row moments come from P76 Theorem A at every rate n⁻ˢ and an op-norm envelope, not sub-Weibull tails [X:83-85].
  Beyond proportional schedules, `vardim_feedback_*`, `vardim_feedback_initial_*` (Gaussian initial vectors) and
  `vardim_initial_scalars_*` (random initial scalars) give a.s. class averages on balanced summable and ratio schedules
  (G9). `vardim_ratio_modes`, `vardim_ratio_modes_as` and `vardim_box_modes` give the other modes there (G9).
  Open: parameter-controlled instructions (G5).
- **G7 DONE** `netsor_moment_master_joint_pl`: `MomBdd` for every JointPL program, no rank hypothesis
  (`netsor_moment_mom_bdd_jointPL`), so every degree and every moment in probability. `ClipMom.momBdd_of_clippable`
  applies Markov to the P71 expectation bounds from `ClipMom.profile_moment_tables`. This gives `Outer.momBdd_xO`
  for the interleaved program at horizon `2*K`. By `Outer.gvarsT_embed`, projecting to columns `2*b+1` recovers
  the original rows and can only decrease their norm. For tight initial scalars, `netsor_moment_random_scalars`
  uses the same tables uniformly over bounded cubes of fixed scalars. Initial-data readout limits with A3(1):
  `master_initial_in_probability` (G1).
- **G8 DONE** `netsor_moment_master_complete`: O(n⁻²) bad events and a.s. under every coupling, every PL test, every
  jointly PL (moments, row) test and every moment, no rank hypothesis. Route: P68: deterministic execution stability
  (`execErr_le`, P68 (9) with repair R1), Gaussian distance moments E d_A^(2k) ≤ (k + √2)^(2k) for γ(A) ≥ ½ (from the
  repo's Poincaré; P68's constant 4^k (k!)² not needed), a typical set from `MomBdd` and the in-probability limits
  (`cvI_of_typical`). The fixed-threshold proof gives O(n⁻ˢ) for every s (`master_complete_of_momBdd`).
  With random scalars, `master_initial_ae` and `master_initial_complete` give the a.s. and
  complete forms under the corresponding scalar hypotheses (G1); `nexort_ae` (G10) is the NE⊗OR⊤ given-space theorem.
- **G9 (Lean partial) VarDim.**
  - **G9a / F2 (P71).** `cdc_plus_master_real_ratios` gives rank-free convergence in prob. and Lʳ for global joint PL
    via `executed_frozen_gap`, with a degree-3 moment map in `cdc_plus_real_ratio_witness`.
    `localize_moment_feedback` projects scalar reads and preserves execution off a vanishing exit event.
    `local_feedback_master_real_ratios` gives PL tests and scalar limits in prob. with tight empirical powers at a
    fixed ratio. `rmsNorm_layerNorm_real_ratios` witnesses ε-free norms at positive limiting denominators.
    `uniform_tight_empiricalAbsPower` gives uniform tightness when local PL holds at every normalized ratio in the
    balanced box. `normalizationSpec_uniform_tight` instantiates the result for both ε-free norms, with 0/0 = 0
    for LayerNorm at class-false width one. P71 Props 15–16 refute uniform tightness from one ratio and general Lʳ convergence under local PL.
    `uniform_moments_feedback` uses `ClipMom.profile_moment_tables` on balanced profiles; truncation uses
    `ClipMom.mean_square_col_gap`. ClipMom proves P71 Lemma 8 once (`ProfileRun.Executes.mean_square_gap_le` on
    `GapRec`); `mean_square_col_gap` and, bias-free with the exact `clipErr`,
    `prefix_clipping_error_from_predecessor_moments` (`ClipMom/FeedbackGap`) are its instances, and so is NETSOR⊤⁺'s
    `OuterAS` clipping via `Outer.clippable_xO` at width-indexed kernels (`KernPLU`).
    `cdc_bplike_plus_master_real_ratios` adds BP-like Gaussian initial rows and classwise Gaussian limits at real
    ratios in probability and integral Lʳ (G2⁺). `cdc_plus_initial_master_as` / `cdc_bplike_plus_master_as` make both
    a.s. on proportional schedules with Gaussian initial vectors, rate O(m⁻²) in probability.
  - **G9b (P72).** For moment-free PL, `vardim_forward_rate` gives every-order tails on all positive profiles.
    `vardim_complete_of_summable` and `vardim_as_of_summable` cover summable schedules, and
    `vardim_as_balanced_profiles` covers one draw per profile in a balanced box (forward case of Prop 19).
    `GaussianInputs.forward_rate` and `GaussianInputs.as_of_summable` cover Gaussian initial rows (R2).
    With transposes, `vardim_balanced_rate`, `vardim_balanced_complete` and `vardim_balanced_as_of_summable` track the
    moving expectation in a balanced box (R1). TP1 [L:3811] is false as an a.s. statement under the product
    coupling of [L:4104] (stated there for equal dimensions), even with one draw per strictly increasing tested width (`vardim_slow_min_not_as`).
    Under P72's shared-innovation coupling (extension to a.e.-continuous Borel 𝒞 ours) `vardim_shared_innovations_as`
    is a.s. on the whole width lattice, rank-free (witness `vardim_shared_step_witness`: discontinuous gate and test).
    `vardim_shared_innovations_rate` gives a K N⁻ˢ maximal deviation for the same Borel class, pivot-free: the
    innovation prefixes are typical along the rate filter (`TypicalAlong`).
    `vardim_gaussian_shared_innovations_as` adds Gaussian initial rows; `vardim_shared_vs_product` fails a.s. under
    the product coupling; `vardim_unbalanced_transpose_not_prob` shows why TP3 [A:311] needs ratio control (CE 21).
  - **Sharp stretched rates (P444 §4 items 4–5).** Forward moment-free PL: tail K exp(−a(ε) (min n)^β), β =
    min(1, 2/(pψ+1)) at one MatMul, min(1, 1/(p+1), 2/(pψ+1)) from two; a.s. for the class under every coupling ⇔
    Σ exp(−a w^β) < ∞ ∀ a > 0 (`vardim_forward_stretched_*`; W1, W2). Degree-0 Lipschitz with transposes: β = 1
    (`vardim_lipschitz_*`, Maurey–Pisier). Any transposes, reuse and moment feedback,
    D ≥ 1 MatMuls, jointly PL(p) gates and moments: β* = min(1, (p+1)^(−⌊D/2⌋), 2/((p_out+1)(p+1)^⌊(D−1)/2⌋)) uniformly on balanced boxes (`vardim_beta_star_rate`), attained by
    the class (`vardim_beta_star_sharp`), with the a.s. schedule iff (`vardim_beta_star_stretched_iff`). p_out is
    the test degree q, or max(q, p) when a moment the test depends on reads the last MatMul. Not covered: a's
    ε-dependence.
  - **Moment-free Borel rates (constant seeds).** Polynomial growth gives stretched tails on balanced boxes
    (`vardim_borel_stretched_balanced`), with common constants for 0 < t ≤ 1 (`vardim_borel_two_scale`),
    and on all positive profiles forward (`vardim_borel_stretched_forward`);
    integer labels give matching lower witnesses. Forward control gives log-power tails
    (`vardim_borel_controlled_log_rate`); with transposes even an integrable limit readout can fail a.s.
    (`vardim_controlled_transpose_finite_as_failure`). For polynomial growth with transposes allowed, or controlled
    growth forward only, one draw per profile suffices on positive ratio schedules (`vardim_borel_distinct_ratio_as`);
    fresh independent draws per occurrence have class-wide criteria (`vardim_borel_*_schedule_iff`).
  - **Rank-free a.s. feedback.** Proportional schedules (`classAverage_complete`, `vardim_modes`: complete, the w = m
    case of `feedback_ratio_tail`, so P72 Thm 15's pivot hypothesis is not needed there); balanced boxes at every order,
    summable schedules, one draw per profile and ratio schedules with summable w⁻ˢ (`vardim_feedback_*`; the moment-free
    `vardim_balanced_*` are their `dropMoments` case); with Gaussian initial vectors and external Θ through the
    `ClassSeeds` encoding (`vardim_feedback_initial_*`). For forward programs the moving centre is constant: the limit
    scalars and class-row limit are ratio-free (`vardim_feedback_forward_rate`; our derivation: `realLimit_eq_one`
    for the frozen program, induction over the moments).
  - **Borel 𝒫 with transposes** (G5a): balanced-box tails, a.s. on summable schedules, ratio schedules and
    continuity of ρ ↦ ℓ_ρ (`vardim_borel_*`).
  - **Polynomial-ratio sub-lattices.** `vardim_controlled_as_poly_profiles`: Borel 𝒞 forward programs, one draw
    per profile with max n ≤ (min n)^D under any coupling, a.s. uniformly in the minimum width
    (`profile_sum_of_pow_bound` counts the profiles; P72 Prop 19's box count is its e = 1 case).
  - **Shared innovations with moment feedback** (P72's coupling, extension ours): `vardim_shared_feedback_as` (forward,
    PL, constant initial vectors, no initial scalars; witness `vardim_shared_feedback_witness`). Not covered: Borel
    feedback, and transposes, which have no row-shared coupling (`vardim_unbalanced_transpose_not_prob`). The
    whole-lattice statement fails for some bounded Borel test with a Lipschitz gate (`vardim_borel_shared_lattice_failure`).
  - **G6.** `vardim_modes` and `vardim_moment_free_modes` give a.s. for PL programs on positive proportional
    schedules, including rank-free feedback. The `_reindex` forms cover mean and distribution modes.
  - **Modes beyond proportional schedules** (refereed P444 T1(c), T2). Ratio and box modes come from (G1)
    `vardim_feedback_balanced_rate` and (UM) `uniform_moments_feedback`, conditional a.s. from
    `condMean_deviation_le_sqrt_tail`; `vardim_modes(_reindex)` are the w = m, s(m) cases. The counterexample refutes
    `RowModel.Modes` by second Borel–Cantelli on the product coupling, and uses B's typewriter on shared innovations.
- **G10 (NE⊗OR⊤ readouts and empirical laws).** `nexort_ae`, `nexort_feedback_rate_as` and `nongaussian_master`
  thread every earlier Avg through the scalar arguments of later vector kernels on the same draw.
  `nexort_master_theorem` states Thm 2.6.10 for Def 2.6.1's syntax (`Nexort`, run by `Nexort.exec` and compiled to
  a `ScalarHistory` by `compile_exec`). `nexort_ket_clauses`: Lean's ket (`Outer.ket`) satisfies Def 2.6.5's Hat,
  Dot, Init and OuterNonlin clauses [TP4b:1097-1130], Dot as Rem 2.6.6's normal equations, with a differentiable PL
  unwinding for order-0 differentiable kernels; Avg defines c̊. `nexort_ket_law`: on any probability space the
  clauses fix the kets' joint law and every Avg (induction over lines), and eqn:dotket's coefficients solve the
  normal equations under a differentiable PL unwinding (Dot is read as the normal equations; eqn:dotket systems
  without such an unwinding are not covered); `nexort_master_theorem` converges to the c̊ of any such kets
  (`KetLimit`). Both setups give a.s. convergence and the conditional a.s. root rate on the supplied space; the Gaussian rate recentres `nexort_scalar_rate_as` at each Avg's limit. Setup
  2.6.4 adds every finite real L^p for p ≥ 1 under uniform initial moments. The Rademacher witness feeds
  back Avg(1 + g²) → 2 into a reuse of its matrix and changes the limit from s² to 9s². `gaussian_feedback_rate_witness` runs the same program on
  Gaussian matrices and gets the a.s. root rate around 9s².
  A scalar copy with an a.s. input root rate can fail complete convergence (`nexort_as_init_not_complete`) and
  diverge after independent recoupling (`nexort_copy_product_diverges`). `nexort_scalar_rate_witness` rules out
  faster complete orders. With external scalars, the empirical law converges to the population ket in W_q in
  probability or completely for each fixed finite q ≥ 1; the given-space a.s. form allows feedback and holds on
  one event for all such q. `complete_order_iff_subpower_envelope` characterizes the subpower allowance (the
  lemma `logCopy_scaled_moments` records that Õ admits log factors). Three Gaussian input columns give a
  ¼n^(-1/3) empirical W₂ floor.
  Rem 2.6.11’s W_q rate holds under an initial root rate in every finite Lᵖ:
  scalars of polynomially smooth programs (`nexort_scalar_wasserstein`) and PL
  programs (`nexort_pl_wasserstein`), and vectors against iid joint-ket rows
  on Setup 2.6.3 (`nexort_vector_wasserstein`) and unrestricted Setup 2.6.4
  (`nexort_vector_wasserstein_nongaussian_general`). G10 is closed: marked
  transcript transport (`transcript_theorem_b`), disintegration (`transcript_theorem_t_cond`),
  replay and reduction (`frozen_g10`); see
  [the proof map](research/g10_nongaussian_vector_rate.md).
  The literal a.s.-only reading fails even for a Gaussian copy
  (`nexort_wasserstein_witness`, tp4b 9a#30). Lemmas 4.9.2–3 hold with Avg
  feedback and fixed scalars, uniformly over program families
  (`nexort_vector_partials`, `nexort_scalar_partials`, `_random`); a supplied
  scalar reading an entry breaks Lemma 4.9.3 (tp4b 9a#27).

### Applications (not in the contract)

- **GP (TP1 [L:518–545,3763–3786,3873]).** The `tp_cor` claims give joint Gaussian output laws with
  the full, possibly singular covariance for forward NETSOR programs. Square widths allow Borel
  controlled gates and features, with a.s. conditional covariance on any coupling. Rectangular PL
  programs give the joint law for any diverging minimum width, including positive real-ratio schedules.
  Their a.s. covariance result requires a summable inverse power of the minimum width (tp1 §9a#13).
- **NTK at initialization (TP2 [M:247–272,345–365,651–660], [F:520–541]).** On a fixed finite input
  set, the executed biased MLP discharges the coordinate certificate of `network_ntk_at_init`, including the
  trained embedding and readout, and `mlp_trace_kernel` identifies its contraction with the explicit recursion
  of `mlp_ntk_at_init`. The second-layer bias witness distinguishes 16 from the printed 196 (tp2 §9a#23).
  At positive real ratios `ntk_at_real_ratios` gives the rectangular limit in probability for jointly PL
  signals. TP2 prints almost-sure convergence for polynomially bounded nonlinearities [F:522,539]: the
  a.s. form needs a summable rate (tp1 §9a#13) the class-seeded BP-like master lacks (open), and polynomially
  bounded tests fail with Moments (tp2 §9a#22). A transposed use keeps its matrix's fan-in [F:514–515], so a
  scaled adjoint read through a non-square transpose carries a width ratio. `rectangular_transpose_ntk`
  discharges the certificate for a two-layer network through the transpose of a rectangular matrix with a
  Gaussian readout; its NTK tends to 111 at every positive ratio. Other architectures need their own
  finite-width derivative certificate.
- **TP2b training [T:593–602].** The sufficient-regularity form assumes `Network.Regular` (everywhere
  differentiable gates with jointly PL values and first partials) and C¹ losses. ReLU and weak-derivative
  gates remain open. The §9a#13 obstruction uses a Moment. Fix a finite set containing every training and
  test input. For this set, `ntk_training_dynamics` constructs a coupling carrying the initial GP,
  `training_on_coupling` applies to a given coupling with jointly convergent initial outputs, and
  `ntk_trajectory_in_distribution` gives the joint finite-horizon law. On TP1's independent-width
  product [L:4104], positive limiting GP variance rules out almost-sure output convergence at initialization
  (tp2b §9a#7). `regular_matrix_network` instantiates all of this on an embedding, a trained matrix and the
  feature 1 + z²: it is regular with G = E(1+Z²)² = 6 and Θ ≥ 6 (the exact Θ is not computed).

TP3 matrix laws (`claims/tp_rmt.py`, `Proofs/TPCor/RMT/`). `semicircle_trace_moments`, `semicircle_esd`,
`marchenkoPastur_trace_moments` and `marchenkoPastur_esd` use Gaussian trace probes and programs.
Gaussian word expansion and concentration give `gaussian_diagonal_free` for arbitrary uniformly bounded random
diagonals in one algebra, and `gaussian_deterministic_free` for one uniformly operator-bounded deterministic family.
Both freeness results concern square weights; `netsor_asymptotically_free` states the first for program diagonals as in
TP3's thm:FreeIndependencePrinciple. `bodyGram_trace_moments`, `mlp_body_gate_spectra` and
`mlp_body_derivative_esd` use executed gate moments and the noncrossing moment formula for squared gates. The formula's
identification with the free multiplicative convolution is not formalised (checked only at instances: `freeWishart_unit_mp`, moments 3 and 12).
Each weak ESD limit holds on a single probability-one event for all compactly supported continuous tests.
TP3 §9a (docs/papers/tp3.md) records three errors in these applications. They are the row-trace normalisation typo (7), the missing gate square (9), and freeness of separate diagonal collections (17).
Each counterexample claim is stated on independent widths (`RectDraw.canonical`, `MLPDraw.canonical`, the product
of the width laws), so it exhibits a failing draw; the Lean theorems hold for every coupling.

TP4 Thm 6.1 / 6.4 (μP SGD, one and two hidden layers): PARTIAL (`training_multistep_mup_limit`,
`netsor_mlp_t_steps_free(_as)`; relu through `netsor_relu_mlp_t_steps` and the piecewise route): one fixed training
input, test inputs at t = 1 only, φ, φ′ Lipschitz. TP4 Cor 6.2 / Thm D.1, Thm 6.3: instances of the general theorems,
no program stated.

TP4 classification on the executed bias-free SGD MLP is partial (any fixed positive depth and input dimension).
A starred constant is a nondecreasing function of the width-n initial logits on a finite input panel
[MP:20–22, 32–46, 384–409]. Thm 3.3 holds as printed (`stable_iff`): stable iff pseudostable, including the
Gaussian initialization face, where a reparametrization sharing every input and hidden matrix (readout scaled by n at
init, equal increments) couples a linear-loss step to the strict face and the tight initial panel rules out the
resulting divergence. Sufficiency holds for every smooth nonzero activation. On the full pseudostable region Lean
characterizes the kernel regime, starred last-layer feature learning (Thm 3.6, Cor 3.9), width-uniform movement per
layer and maximal matrix actions. At positive rate, finite logit panels converge in distribution to tangent-kernel
descent and the one-step residuals vanish in probability. NTP has a nonzero kernel. For SP the kernel is
nonzero at c = 1 and zero at c > 1. Almost-sure fixing and the almost-sure triviality converse on the
Gaussian face remain open. Activation-specific witnesses use tanh or sufficiently small-σ GELU, with the
threshold allowed to depend on the fixed network parameters.

The μP, NTP, UP and SP exponent tests and their quotient geometry include the critical face (TP4 §9a items
1 and 17–19). In `claims/tp4_class_cert.py`, the shipped `Solver.MlpSgd` certificate's matrix-gradient rules
agree with the generated rules at the optimum and at a feasible point with readout slack (δ = 1). The readout
initialization exponent is a solver objective. Initializing and iterating `shipStep` at the certificate’s
σ, μ and gradient exponents gives the μP trajectory for its three bias-free matrices.

TP4b MLP applications (`claims/tp4b_dich.py`):

- **NT (§5.1).** `jacobian_ket` gives a.s. convergence of each PL-tested frozen layer sum to its tangent-law
  integral. `nt_memoryful` gives the joint weak logit limit for full-history entrywise Q, including stationary
  current-gradient updates. `nt_transport` gives the a.s. limit on a coupling with convergent initial logits.
- **Abcd stability (§2.8, §5.4).** The registered `init_scales`, `init_gradient_scales`, `stable_faithful` and
  `fixes_before_active` concern the executed Gaussian MLP. `uniform_unique` classifies the corrected uniform
  exponent family modulo shifts. TP4b §9a records the quantifier and product-coupling qualifications and the
  resonant slope counterexample. `nontrivial_iff` is the executed Thm 2.8.15. For Thm 2.8.19, `feature_iff_zero`
  gives (1) and the fixing items of (2), `learns_iff_prefix_zero` gives (3), `positive_operator` gives "r > 0
  implies the operator regime" and `feature_output_limit` the first sentence of (4); its "the converse is not true"
  is not formalised. "Operator only if r > 0" is proved off resonance and on the resonant example only.
  `nonresonant_dichotomy` is Cor. 2.8.20 off resonance, with the corrected large-rate power of §9a-26
  (`inactive_layer_power`). `resonant_slopes_can_agree` refutes the printed resonant slope step but has no
  operator; the general resonant case is unproved (`resonant_exclusion_reduction` isolates it).
  `mup_feature_learning` and `ntp_operator` are the paper's canonical examples.
- **Decay and clipping (§2.10).** For positive layer thresholds, `clipped_mu_limit` gives deterministic a.s.
  logit limits. `mu_bar_energy` identifies the raw update energy in the gain, and the clipped weight equation
  holds against executed product probes. `clipped_nt_limit` gives a joint weak limit around the time-dependent
  decay-only GP, and `clipped_nt_transport` gives the coupled a.s. form. All three use common retention and
  admit zero updates. For pure Frobenius normalization, `mu_limit_of_pos`, `nt_limit_of_regular` and
  `nt_transport_of_regular` require positive limiting divisors. `clip_multiplier_limit` concerns the RMS-threshold
  multiplier on one frozen entrywise NT tensor with fixed errors.
- These TP4b claims certify no shipped rule (`used_by` none): they verify the paper, not engine coefficients.

TP4b μ-limits (`claims/tp4b_mu.py`): Gaussian μP converges to its compiled program's ket at any depth
(`mlp_mu_limit`, `architecture_mu_limit`); one hidden layer is identified with Thm 2.5.2 (`shallow_mu_limit`), also
for ε-free Adam under a first-gradient hypothesis (`adam_eps0_shallow_predictions`). Open: identification with the
deep and general recursions (Thms 2.7.1, 2.7.3, 2.9.25, 2.9.30); an ε = 0 limit with a matrix beyond T = 1. The
unconditional ε = 0 extension is false (`adam_eps0_two_step_counterexample`).
See TP4b §9a (docs/papers/tp4b.md) for the positivity, scalar update and damping corrections.

## L4 — infinite-width limits (`claims/limits.py`, `claims/gaussian.py`)
- [x] One layer exactly at finite width: Gaussian law of h, E ms(h) = σ²ms(a), Var = 2(σ²ms(a))²/m
  (`mlp_layer_concentration`)
- [x] MLP at init, single fixed input, Gaussian weights, no biases, one σ: ms(h^l) → q_l and (1/n)Σψ(h^l_i) →
  E ψ(√q_l Z) in probability as n → ∞, for continuous polynomially bounded φ, ψ (`mlp_gaussian_process_limit`;
  diagonal kernel only; rates: see L4 — rates); exponent reading = `linear_init_forward` iterated (GP init keeps Θ(1))
- [x] Conditioned input projections (`compile_sound`, `compile_realized`): the fixed subgraph evaluates
  on the original terms. Given consistent layouts, fixed nonzero feature norms and independent Gaussian
  draws, the normalized projections are jointly standard (`Feature.joint`); the pass model realizes the
  original table entries (`Projection.entry`), including literal-size lookups. Completing the projections
  with the orthogonal Gaussian coordinates gives the tape's full iid law (`Projection.pack_law`).
  `limitOps_atInputs` gives positive limiting mean square of the marked original forward term at
  the solved point. Layout alignment is trusted. The cut requires unit factor bases and given zero
  pins for its variable exponents, so its values are fixed across pin-respecting LP comparisons.
  No training or width-row claim for the fixed subgraph.
- [x] `Netsor.compile_width` guards the bound label, loop and count data on the solve ray. In the representative
  tape's forward and VJP environments, rate-one labels have extent n and rate-zero labels have unchanged extent
  (`compile_ext`). These are still one-example, one-position equations, not full fixed-batch reductions.
  `compile_positionLocal` requires a proved singleton for any batch or position label summed by a
  reduction, contraction or broadcast VJP into a tensor. `compile_domains` also requires the retained
  batch and position labels to have matching physical domains across tensor operands.
- [x] Compiled init programs with scalar feedback. `Prog.support_sound` certifies positive pivots and excludes
  ReLU atoms at frozen moments; tied leading ranks retain a dependence bound (`Support.Holds.add_bounded`).
  `limitOps_sound` gives a positive limit at init. At a forward premise replacement the declared matrix is
  independent of its input at every LP point, even after a sum or floored norm (`withLimit_forward`,
  `FreshRow.gaussian`). Pointwise product gains in `limitOps_gauge` and `limitOps_modelAt` require a homogeneous chain.
  `gradNode_route_sound` covers op-output cotangents; the report mask agrees with `routeGrad` (`routedGrad_eq`).
  Only the matched suffix to the loss needs the rule tie (`RuleGraph.extend`, `Tie.live`).
  The tie reads all generated backward ports and requires one contributing slot (`ruleGrad_linear`).
  A residual join with two live inputs stops the walk, preserving the marks between the join and the loss.
  Besides direct seeds, plain init rows allow VJPs at Gaussian sums without homogeneity (`Prog.Env.cot_cv`).
  Backward lifts and training still exclude feedback. Construction and replay
  preserve first-match lookup (`Draft.emit_eq`, `Intern.verify_eq`); shared folds, stage summaries and compact
  gauge counts agree with the tree semantics (`Expr.fold_eq_indexed`, `Stages.scan_eq`, `Prog.multiplicities_eq`).
- [x] Repeated init blocks: loop sizes and the schedule are trusted certificate data. At fixed counts,
  `Netsor.Stream.mark_eq` identifies each marked **forward** occurrence with a Gaussian tape projection
  for arbitrary values at the stream ports. `mark_gauge` transfers the fresh matrix law, and exact product
  scaling on homogeneous chains. `mark_sound` gives positive limiting mean square. No claim for the carry
  itself, stream gradients, backward lifts or training.
- [x] Internal Gaussian contractions at moment scale with a declared fixed fan-out:
  `analyse_eq` and `synthesise_eq` give the empirical moments and their transpose. `compile_sound`
  includes the finite coordinates and all their readers' VJPs (`BandSound`). For a fresh centred
  Gaussian row independent of an operand of nondegenerate order-one RMS, the moment has limit
  **exactly zero**. Its finite value is an n⁻¹ᐟ² fluctuation. The gate itself is not certified, nor
  is a CLT proved: downstream marks still require the gauge, support and no-kink checks.
- [x] NETSOR master theorem, restricted: no transposes, every (square n×n) matrix used once, one input,
  pseudo-Lipschitz nonlinearities of all earlier G-vars, Gaussian weights; limit = product of independent N(0, v_k),
  v_k = σ_k² E φ_k(Z)² (`netsor_master_theorem`)
- [x] Stage 1: Gaussian conditioning as reusable lemmas (`claims/gaussian.py`, exact at finite n, distributional
  form, no regular conditional probabilities): one-sided (W = (WX)G⁻¹Xᵀ + W P_X^⊥, the two pieces independent, joint
  law of (WX, W) = that of (WX, mean + independent projected copy)), two-sided with transposes (Yang's E[W | WX, WᵀY]
  and the doubly projected copy P_Y^⊥ W̃ P_X^⊥), projection form (no rank condition), rank-one with its marginal law;
  observations stated with `Ops.linear` / `Ops.linearT`; Gaussian entries assumed (essential)
- [x] Stage 2: NETSOR with matrix reuse, no transposes (`claims/programs.py`): exact resampling at every width n of
  the joint law of all G-vars by an iid Gaussian array with Gram–Schmidt coefficients (`netsor_resample_law`; any
  number of uses per matrix, inputs may depend on the matrix's own earlier outputs); master theorem in probability
  for pseudo-Lipschitz φ, ψ with no nondegeneracy hypothesis: repeated inputs, x and −x, zero inputs and
  linear dependences are included, a zero pivot read as 0⁻¹ = 0
  (`netsor_reuse_master_theorem`, via the general theorem); the limit covariance is Yang's kernel ([same matrix] E x̃^a x̃^b), incl.
  the cross-input kernel of an MLP on two inputs (`netsor_reuse_limit_kernel`). Gaussian, square n×n matrices, no
  rate; fixed-fan-in inputs are encodable as initial G-vars (fresh matrices, constant φ); 1/√n readouts not covered
- [x] Stage 3, minimal class (`FwdThenBwd`: every matrix used at most once forward, then at most once transposed:
  one forward + one backward pass at init): exact resampling at every n, a transposed use is g = b̂ x̃^s + â e (b̂ x̃^s
  = Yang's Ż term) (`netsor_transpose_resample_law`); limit in probability Z_t = b*_t x̃^s(Z) + a*_t ξ_t, in general not
  jointly Gaussian, with no nondegeneracy hypothesis (a zero forward input gives b* = 0)
  (`netsor_transpose_master_theorem`); gradient independence (GIA: independent
  Gaussians) holds when every b* = 0 (proved: e.g. backward seeded by a fresh zero-mean readout), and fails otherwise
  (converse not formalized; numeric: loss ½‖h‖², b* = σ). Single input only (a batch uses each matrix twice forward)
- [x] Stein's lemma (univariate, any v ≥ 0; standard Gaussian vector) and Yang's Ż formula for the FwdThenBwd class:
  b*_t = E[∂x̃^t/∂Ẑ_s] (total derivative; differentiable pseudo-Lipschitz φ, so relu excluded); GIA at t iff that
  expectation vanishes; = 0 for a backward signal not depending on the forward output, = σ_t for loss ½‖h‖²
  (`gaussian_stein`, `netsor_transpose_zdot`)
- [x] The used-once theorem (`Limits.netsor_master`) is a corollary of the reuse theorem (law equality of
  the nested and flat presentations; limStage diagonal = √progVar) (`netsor_used_once_from_reuse`)
- [x] Stage 3, general NETSOR⊤ part I: exact resampling at every width for any forward and transposed uses in any order
  (only measurable φ) by `GenX.resampleGen_law` at `rowX` (`netsor_general_resample_law`); the no-transpose and
  FwdThenBwd laws follow by pointwise identification of the resampled programs
- [x] Stage 3, general NETSOR⊤ part II: master theorem in probability for any forward / transposed uses in any order
  (`netsor_general_master_theorem`), exact row-map identity at every n, limit = a pseudo-Lipschitz map of a standard
  Gaussian with Ż coefficients c*_tk = E[ξ_t res_k(Z)] (in general not jointly Gaussian; a nonzero c* alone does not make it non-Gaussian, P39), with no nondegeneracy
  hypothesis: the moment-free case of NETSOR⊤+, which is rank stable;
  stage 2 is a special case (tr ≡ false) and the FwdThenBwd limit agrees, both as pointwise identities of the limit row
  maps, zero pivots included (`netsor_general_special_cases`);
  satisfiability witnesses incl. a formal GIA failure (`netsor_hypotheses_satisfiable`). The Stein form of c* for
  several correlated uses is not formalized
- [x] NETSOR⊤+ (Moment instructions: scalar averages as coefficients of later instructions): master theorem for
  averages and every moment (`netsor_moment_master_theorem`; φ, ψ jointly pseudo-Lipschitz, so no division by a
  moment without ε; under `RankStableG`, round 3: every use with a ZERO limit pivot has a zero empirical pivot with
  probability → 1, implied by `NonDegenerateG`). `netsor_rank_stability`: rank stability holds whenever the zero-pivot
  uses and the earlier uses of their classes do not read moments (then the relation is exact at every width), so for
  all general NETSOR⊤ (`GenX.rankStableG_of_momentFree`); for any continuous vectors and zero stability,
  `netsor_rank_stability_general`; from Yang's `assm:asRankStab`, `netsor_asrankstab_bridge`. The Adam limits use
  this through the frozen ideal program (inputs read the limit moments m*, `GenX.phiFrozen`): moment-free, so its master theorem needs no rank hypothesis
  (`GenX.good_frozen_of_jointPL`), with the moment program's limit rows (`GenX.thetaStar_frozen`; shared rows
  `Degenerate/FrozenRows.lean`); the executed-vs-frozen closeness is one theorem for programs whose inputs read
  outer events (`GenX.rows_close`, `Degenerate/FrozenClose.lean`; `frozen_close` for moment-only inputs, as Muon's).
  `netsor_moment_master_stable` drops the rank hypothesis: φ mean-square stable (`MsStab`:
  Lipschitz, sums, Lipschitz compositions, moment-continuous coefficients, products with a bounded stable factor), ψ
  with stable averages; conclusions for degree-1 test functions and every moment, via the frozen-moment program and
  `program_stability`. Products of two unbounded G-vars, degree > 1 tests and rank-unstable uses: next bullet. First-of-class pivots are nonzero iff the limit input is not a.e. 0 (`netsor_first_use_pivot`);
  Stein form c*_tk = E[∂res_k/∂ξ_t] for any number of correlated uses (`netsor_moment_zdot_stein`; the rewriting into
  Yang's Σ_j x̃^j E[∂/∂Ẑ_j] is numeric only)
- [x] One μP SGD step of an MLP with an n×n hidden matrix (forward, Wᵀ, forward again after the update): the program's
  limit and moments in probability with `NonDegenerateG` proved (`netsor_mlp_sgd_step_limit`; act, act', ℓ' Lipschitz,
  so relu excluded; ∃ y, act' y ≠ 0 and ℓ'(0) ≠ 0; the Ż term at the second forward use is nonzero); the program IS the
  executed SGD step on `Ops.linear` / `Ops.linearT` (gradients by HasDerivAt; `netsor_mlp_sgd_step_executed`); tanh with
  the logistic (or squared, y ≠ 0) loss satisfies every hypothesis and the executed output after the step converges
  (`netsor_mlp_tanh_logistic`; network-form law: `netsor_mlp_t_steps_network_law`)
- [x] Later-use pivots: Gram–Schmidt in L², a use depending on a later Gaussian coordinate has a nonzero pivot
  (`netsor_later_use_pivot`); T μP SGD steps of the deep MLP (U, W and v trained; act Lipschitz, bounded, injective):
  nondegeneracy proved, every output f_0..f_T converges (`netsor_mlp_t_steps`); the T-step program is T executed SGD
  steps by induction, so the executed outputs converge (`netsor_mlp_t_steps_executed`; network-form law:
  `netsor_mlp_t_steps_network_law`)
- [x] Round 3, the MLP programs without round 2's pivot hypotheses (`netsor_mlp_sgd_step_limit_free`,
  `netsor_mlp_t_steps_free`, `netsor_mlp_t_steps_executed_free`): act, act', ℓ' Lipschitz and act' bounded (new) only;
  not assumed: act injective / bounded, act' never 0 / not constant, ℓ' never 0 (or ℓ'(0) ≠ 0), η ≠ 0. Degree-1 test
  averages and every moment converge; the executed output after t ≤ T steps converges (a moment, so the degree-1
  restriction does not apply to it). Discharged in Lean for tanh (gelu / silu satisfy it, not formalized)
- [x] Yang form of the Ż coefficients for any number of correlated uses: dual directions, back substitution,
  Σ_t c*_tk dir_t = Σ_j a_j x̃^j(Z) pointwise, a_j = E[∂res_k/∂Ẑ_j] (`netsor_yang_zdot`)
- [x] Lean's limit satisfies Yang's definition of Z (TP4 Def 7.3 / Rem F.2) at every NETSOR⊤+ program (θ̊ as Yang's for PL ψ), zero pivots
  included: Ẑ covariance and independence, adjunction E[x̃^t Ż_k] = E[Ẑ_t x̃^k], every solution of C a = b (so
  C⁺b), every unwinding's E[∂Φ], an unwinding exists for differentiable φ (`netsor_zdot_identification`;
  Gram-Schmidt across a class, `Programs.gs_bilin0_cross`)
- [x] Task 40, NETSOR⊤+ without rank stability (`claims/no_rank.py`, `Proofs/Programs/NoRank/`): for jointly
  pseudo-Lipschitz φ, ψ (products g·g′ included) every degree converges iff the executed G-vars have bounded moments of
  every order (`MomBdd`), and then every moment and every average over G-vars and inputs converges
  (`netsor_moment_master_moments`; frozen comparison with tails). Exact split g^k = Σ L_ks a_s + Σ_t ⟨a_t, x̃^k⟩_n q_t
  at every width, so `ZdotMom` (bounded moments of the Ż terms) gives `MomBdd` (`netsor_moment_master_zdot`). Both hold
  under `RankStableOpp`: rank stability only at uses that a later use of the opposite orientation reads; so for every
  program using each matrix in one orientation and every rank-stable one (`netsor_moment_master_rank_opp`). Witness: a
  program with a transposed first use (nonzero Ż) whose empirical pivot is nonzero a.s. while its limit pivot is 0 (`¬
  RankStableG`, `netsor_moment_rank_unstable_witness`). MsStab route at every degree under `MomBdd`
  (`netsor_moment_stable_all_degrees`). A moment factor c(m)·ω of one input moves past its matrix use exactly
  (`netsor_moment_factor_rewrite`); with it one μP SGD step holds at every degree with act, act', ℓ' Lipschitz only,
  ℓ'(f*) = 0 included (`netsor_mlp_sgd_step_all_degrees`)
- [x] Almost-sure convergence (`claims/programs_as.py`, `Proofs/ProgramsAS/`; rate ideals in `Proofs/Programs/Rate/`):
  for pseudo-Lipschitz maps and tests, fixed-threshold tails are O(n⁻ˢ) at every order for general NETSOR⊤
  (`netsor_general_master_fast`). For NETSOR⊤+, `netsor_pc_master` accepts any polynomial rate ideal under
  pivot control at the corresponding stage (`Programs/Resampling/Pivots`). In particular, `netsorGenM_master_fast`
  gives all orders for jointly pseudo-Lipschitz maps under `PivotsOKI FastRate`. For jointly PL programs
  the rank-free theorem `master_complete_of_momBdd` holds in every `RateIdeal I s`;
  `netsor_moment_master_complete` states its O(n⁻²) specialization.
  Order 2 gives a.s. convergence under every coupling of widths (`netsor_general_master_as`).
  Summability is equivalent to a.s. convergence under Yang's product coupling (`as_coupling`).
  NETSOR⊤+ under rank stability in the same rate ideal
  (`netsor_moment_master_rate`, `netsor_rank_stability_rate`); NETSOR⊤+ with no rank hypothesis for `StableLipAt`
  nonlinearities, degree-1 tests (`netsor_moment_master_stable_as`, frozen-program comparison;
  `rank_stability_witness`); MLP SGD step / T steps incl. the `_free` forms, executed networks from iid N(0, 1) weights
  (`netLawD 2`), block programs (`netsor_mlp_*`, `block_master_rate`).
- [ ] Open: `ZdotMom` when a zero-limit-pivot use with a nonzero empirical pivot, or a later use of its class, is read
  by a later opposite use (todo item 4); TailUI (parked; L4 — stability below) for degree ≥ 2 tests of Adam's h2_t without pivots (round 4,
  `stable_degree`); the initial-weight law in network form is done for every MLP program (`*_network_law`); only B = 1
  ReLU SGD transfers the output alone (`netsor_relu_mlp_t_steps_network_law`; batch ReLU SGD and Muon (`muon_batch_trained_averages`)
  state trained averages too); a.s. convergence of the frozen-route limits and of NETSOR⊤+ under in-probability rank stability only
  (todo P0.4); non-Gaussian weights outside the cases of L4 — universality below (rectangular matrices, relu SGD, ...).
- [x] Stage 4 (training), one-hidden-layer network, fixed input dimension d (`claims/programs.py` training_*): exact
  finite-n steps on the executed ops; one μP SGD step: output and feature change converge in probability to the TP4
  limit (Gaussian (Z^h, Z^h̄) with the input Gram, Z^v independent; also for any Gaussian law with that mean and
  covariance), ms(h̄' − h̄) → (ηχ̊⟨ξ,ξ̄⟩/d)² E φ'(Z^h)² > 0 when ∫ φ'² > 0 (feature learning; φ Lipschitz, relu
  included) (`training_step_mup_limit`); under NTK scaling the feature change vanishes (continuous ℓ', e.g. squared loss)
  (`training_step_ntk_contrast`); T SGD steps by the envelope LLN (`Rate.lln_envelope`): χ_t → χ̊_t, output and feature change converge
  to the TP4 recursion (φ, φ' Lipschitz, so relu excluded from step 2) (`training_multistep_mup_limit`); Adam's first
  step (the shipped formula, ε > 0) in μP, including a positive self-input feature-change limit under positive
  derivative support and its ReLU/GELU/SiLU corollaries (`training_adam_step_limit`,
  `training_adam_feature_positivity`); a fixed batch of B inputs over T SGD steps
  (`training_batch_sgd_limit`) and T Adam steps (the shipped `calculus.Elementwise.execute` with EMA moments and bias correction,
  `training_adam_multistep_limit`), relu included by a.e. continuity (`LocReg.jump`) under a no-atom hypothesis at the kink
  (proved at step 0, assumed later), all from one row-program theorem (`rowProg_limit`). The engine's μP SGD / Adam
  rules are these networks in another gauge (tests). No-atom beyond step 0: round 4 (`training_noatom`, below).
  Every later Adam step, `B = 1`, any `d`: the row moves on a positive-measure set iff the gradient history allows it
  (`adam_moving_event_iff`) and the executed run's per-step movement has a positive limit iff the same holds for θ*
  (`*_adam_feature_moves`, `Training/AdamMove*.lean`; β₂ > 0 for linear tails; ReLU also needs bounded ℓ' and η/ε below
  the `lipSeq` threshold; relu6 / hardsigmoid on the limit row only), and cumulatively iff some earlier gradient
  is nonzero (`adam_cumulative_moving_event_iff`); bounded activations (`adam_moving_event_iff_slow`; cumulatively with an
  exponential tail, `adam_cumulative_moving_event_iff_exp`); clamped activations cumulatively
  (`adam_cumulative_moving_event_iff_flat`, `_flat_left` for ReLU at any β₂; the per-step iff fails,
  `relu6_adam_moving_event_counterexample`, and for ReLU at β₂ = 0 < β₁,
  `relu_adam_moving_event_counterexample_beta2_zero`); the executed Adam limit holds for `0 ≤ β₂ < 1` (`LocReg.ratio` needs
  no moment cone); `B > 1` open. Adam / Muon / relu on an n×n hidden matrix over T steps: the sections below

## L4 — universality beyond Gaussian init (`claims/universality.py`)
Entries i.i.d. from a standardised law μ (mean 0, variance 1; the init rule fixes the variance); only the n×n hidden
matrices are drawn from μ, input maps, readouts and biases keep the Gaussian law. Limit = the Gaussian init's, in
probability, no rate. Source: `docs/papers/nongaussian_tp.md` (Golikov–Yang).
- [x] General NETSOR⊤ (any transposes and reuse) for PolySmooth φ (Lean: tanh, SiLU; GELU on paper; not relu), entries with
  every moment (`netsor_general_master_univ`) or sub-Gaussian (`_subg`; bounded laws: uniform, Rademacher): every
  pseudo-Lipschitz test function of every degree. Route: Golikov–Yang J.3 moment bounds + entry Lindeberg swap, the
  Gaussian theorem as a black box for the limit, then mollification
- [x] Mixed laws: only the matrices in a set S are μ, the rest Gaussian (`master_univ_mix`); same exclusions
- [x] Lipschitz φ incl. relu, leaky relu, hard tanh, sub-Gaussian entries, tests of every degree
  (`netsor_general_master_univ_lip`; Lean `netsor_general_master_univ_lip_deg`). Route: mollification to a PolySmooth
  anchor with law-parametric stability (degree 1, operator norm), then a cavity coordinate-moment bound
  (`moment_gvarsT`) + WeakTailUI for the degree upgrade
- [x] Operator norm of sub-Gaussian matrices: ‖W/√n‖ ≤ 8√c except with probability ≤ (81e^−8)^n, independent entries, any
  laws (`operator_norm_subgaussian`); the constant is the 1/4-net's, not sharp
- [x] Layered programs (init forward pass: no transposes, φ_k reads only G-vars of earlier matrices) for any
  pseudo-Lipschitz φ (relu, relu² included), tests of every degree, entries with every moment finite, no sub-Gaussian
  tail (`netsor_layered_univ`). Route: conditional rows + Lindeberg; instructions are reordered by matrix
  (`Layered/Reorder.lean`). Says nothing once a transpose appears
- [x] Haar-orthogonal layered programs (`netsor_layered_haar`): square matrices √n·O, any pseudo-Lipschitz φ (relu²
  included), tests of every degree; the Gaussian init's limit. Route: Gram–Schmidt coupling of Gaussian and Haar,
  matrix by matrix. The law's facts (orthogonal, left and right invariant, operator norm ≤ 1 at every n):
  `haar_orthogonal_init`
- [x] Transposed Haar witness (`haar_transposed_witness`): g⁰ = W1/√n, g¹ = Wᵀg⁰/√n has ms(g¹) = 1 exactly under Haar,
  → 2 under Gaussian; one program, one test, not a classification of which programs differ
- [x] Entry-law witnesses (`entry_laws_standardised`): the uniform law on [−√3, √3], Rademacher and truncated Gaussians
  are standardised and sub-Gaussian (any bounded mean-0 law after scaling); `netsor_tanh_uniform`: a tanh program with
  transposes under uniform entries has the limit; two-matrix tanh and relu programs have positive limits
  σ₁² E tanh(σ₀ξ)², σ₁²σ₀²/2 (`netsor_tanh_two_matrix_witness`, `netsor_relu_two_matrix_witness`)
- [x] Training: T μP SGD steps of the MLP, executed output, hidden matrices in S i.i.d. sub-Gaussian
  (`netsor_mlp_t_steps_executed_univ`; act, act', ℓ' Lipschitz, act' bounded, act and act' PolySmooth, so not relu), in
  the network's own law (`netsor_mlp_t_steps_network_law_univ`, `netLawMu`), tanh with the logistic loss under uniform
  init (`netsor_mlp_tanh_logistic_univ`). Route: the frozen layer and `Stab` are law-parametric; the network law by
  splitting off the hidden block (`NetLaw/Mix.lean`, `tendsto_of_map_eq` with a source law). Embedding and readout stay
  Gaussian. At t = 0 the limit is 0; a nonzero limit after training is not proved
- [ ] Open: pseudo-Lipschitz non-smooth φ of degree > 0 (relu²) outside layered programs (with transposes or
  non-layered reuse); first missing lemma: uniform single-coordinate moments of such programs under non-Gaussian
  entries (the cavity bound `moment_gvarsT` for degree > 0: ‖φ(a) − φ(b)‖₂ then needs ‖a‖∞ = O(1), which the
  cavity induction does not give); with it, mollification + `Haar.msToZero_rowwise_pl` would close the degree-1 step
- [x] Rectangular iid class (a), fixed integer class sizes: `Blocks.block_master_univ` and
  `Blocks.CDC.classRows_master_univ`; moment-free, smooth polynomial-growth scalar maps, standardized entries with
  every absolute moment finite, pseudo-Lipschitz tests of every degree. See the VarDim scope below.
- [ ] Open: arbitrary asymptotic dimension ratios and rectangular Haar; first missing lemmas below.
- [ ] Open: Lipschitz φ under finite moments instead of sub-Gaussian; first missing lemma: ‖W/√n‖ = O(1) in probability
  under finite fourth moments (Bai–Yin / Latała; not in Mathlib)
- [ ] Open: relu SGD / backprop; first missing lemma: the rowwise closeness for relu' (a step function), a no-atom
  (kink) argument under non-Gaussian entries, as `KinksOK` in the Gaussian piecewise theorem
- [ ] Open: Adam, Muon, norm and attention training under non-Gaussian init: each family's frozen route needs its
  law-parametric pass (the layer is ready)
- [ ] Open: a nonzero trained-output limit (open for the Gaussian theorems too)
- [ ] Open: Haar with transposes (a different limit; free probability)
- [ ] Not universal: vector-like parameters (fan not growing: embeddings, first layer, readout, biases); their entry law
  changes the limit (Golikov–Yang Principle 2; `init_law.vector_like`, `stated`)

## L4 — stability (`claims/stability.py`)
- [x] Gaussian operator norm: an n×n iid N(0, 1) matrix has ‖W/√n‖ ≤ 8 except with probability ≤ (81e^−8)^n at every n
  (ε-net + Chernoff; no hypothesis; the sharp constant is ≈ 2, measured) (`gaussian_matrix_operator_norm`); rectangular
  form in `transpose_reuse_spectral`
- [x] Program stability: two NETSOR⊤ programs on the same matrices with abstract input maps (deterministic given n and
  the earlier G-vars; no regularity assumed): if close earlier G-vars give close inputs (mean square, in probability),
  all G-vars are close; degree-1 pseudo-Lipschitz averages transfer when the first program's mean squared row norm is
  bounded in probability (`program_stability`); quantitative form with factor 64 (`program_stability_quantitative`);
  sufficient conditions: rowwise Lipschitz inputs, a bounded Lipschitz factor times a coordinate under empirical uniform
  integrability, which the master theorem supplies by cutoffs (`program_stability_inputs`). Infrastructure
  (`Proofs/Programs/Outer/*`): a uniform conditional LLN for outer nonlinearities (1/n)Σ_j Q(R_i, R_j) → F(R_i)
  (degree-1 hypothesis), row bounds, elementwise-form regularity. Open: inputs neither rowwise Lipschitz nor of the
  product form, case by case
- [x] Round 4, degree p tests (`claims/stable_degree.py`). Convention: `PseudoLipschitz f L p` grows like ‖u‖^(p+1), so
  ms(h), inner products and ms(h_t − h_0) are degree 1 (round 3 covered them); the gap was cubic and higher tests.
  Given degree 1, degree-p convergence ⇔ empirical uniform integrability of the executed rows' (p+1)-th powers
  (`TailUI (p+1)`; `degree_transfer`, `degree_upgrade` with the converse, so the hypothesis cannot be dropped); TailUI
  is automatic for p ≤ 1 and, for rank-stable programs, at every order (`stable_master_degree`); `mlp_t_steps_degree`;
  Adam: `adam_net_avg_degree` (⇔ TailUI); every degree under Reg for h1_t, act(h1_t), v_t, δh2_t and h2_0 with no
  pivot hypothesis (`adam_init_gvars_tailui` for the first G-vars), and for h2_t (t ≥ 1) under nonzero transposed
  pivots, including the whole class of `adam_transposed_pivots` (`adam_net_avg_all_degrees`, network law
  `adam_net_avg_all_degrees_network_law`). Muon already covered every degree. Open: pivot-free h2_t (mean-square closeness
  to the frozen program does not transfer TailUI); Reg bounds act, so relu / SiLU / GELU are outside regardless and the
  open part is a bounded act that is non-injective or has act' zeros. `tailui_algebra` proves closure under uniformly
  bounded random scalars, fixed-threshold scalars with vanishing exceptional probability and fixed finite sums; the
  loss-scalar premise is `adam_loss_scalar_bound`. The missing lemma is `adam_fwd_gvar_mom` (proposed name, not a
  declaration): the 2r-th empirical moment of the forward G-var W_0 x1_t/√n bounded in probability with no bound on
  the inverse pivots of the transposed uses (a finite-width Stein / CLT-rate bound).

## L4 — non-smooth activations (relu; `claims/nonsmooth.py`)
- [x] No atoms by Fubini over one Gaussian coordinate: a G-var with a nonzero limit pivot is affine in its own ξ_j, so
  its limit law has no atom (`nonsmooth_no_atom`)
- [x] Piecewise master theorem: NETSOR⊤+ with piecewise pseudo-Lipschitz expressions (unit steps 1[κ > 0], relu' as in
  torch, steps nested in preactivations as in training), under `RankStableG` and `KinksOK` (no atom of each kink
  argument under the stage's limit law); averages (also of piecewise tests with no atom at their kinks) and moments
  converge. An instance of `ParamControlled.master` via `classA_of_pw`, without smoothing relu' or using an
  operator-norm bound (`netsor_piecewise_master_theorem`). Task 12: a moment-free piecewise program with
  `KinksOK` is rank stable, no `NonDegenerateG` needed (`netsor_piecewise_rank_stable`: a zero-limit-pivot input is
  an a.e. combination of the earlier ones, exact at finite width with probability tending to one), so the frozen route applies
  (`netsor_piecewise_master_frozen`, degree-1 averages and moments). Witness: inputs 1[g0 > 0], 1[g0 ≥ 0] of one
  matrix, equal off {g0 = 0}, zero pivot, `NonDegenerateG` false (`rankStableG_pw_ae`). GIA programs have a diagonal limit (`netsor_gia_diagonal_limit`)
- [x] Deep relu MLP at init, forward and backward, every hypothesis discharged (s0, σw ≠ 0): kernels s0²(σw²/2)^l and
  (σw²/2)^(j+1), fraction of active units → ½ (`netsor_relu_mlp_init`)
- [x] T μP SGD steps with relu (`netsor_relu_mlp_t_steps`): hypotheses only ℓ' Lipschitz and never 0, η ≠ 0;
  `NonDegenerateG`, the last forward pivot and `KinksOK` are proved (pivots by positive-measure residuals, Fubini;
  kinks by induction from h1_0 = ξ_0); averages, moments and the executed output after t ≤ T steps converge
- [x] Round 4, no atom beyond step 0 in the fixed-fan-in training theorems (`claims/training_noatom.py`): for a two-slope
  activation (relu; torch's value 0 at the kink) the per-row batch-SGD step is, on each activation pattern, the linear
  map I − ηK_w (pieces indexed by subsets of the batch), injective iff η²|w_S|² ≠ 1, so null sets pull back to null
  sets and P(pre-activation = 0) = 0 at every step under `NonDeg` (`training_sgd_piecewise_linear`,
  `training_noatom_sgd`). `training_batch_sgd_relu_limit`: `training_batch_sgd_limit` for relu with the no-atom
  hypothesis discharged (ℓ' continuous, ξ_b ≠ 0, `NonDeg` on the LIMIT gradients θ*); `_bounded` replaces it by
  |ℓ'| ≤ M, η²M²γ²Σξ² < Bd (logistic loss with small η; not formalized for logistic; squared loss not covered);
  `_horizon`. Adam only in a small-η/ε regime a_T < 1 (sufficient, not sharp: fails at η = 0.5, ε = 0.3, T = 3)
  (`training_adam_relu_limit_horizon`). `NonDeg` cannot be dropped for arbitrary θ (atom of mass 3/8,
  `training_noatom_sgd_sharp`; that a continuous loss produces it is Monte Carlo only)
- [x] Round 4, Adam with relu on the n×n MLP (`claims/adam_relu.py`): consistent limit outer functions without
  boundedness of act (`adam_relu_outer_pair`); no atom of h2* at 0 (nonzero pivots) for ℓ'
  Lipschitz and nonzero at the limit outputs (implied by never 0), η ≠ 0, 0 ≤ β1 < 1, 0 < β2 < 1, ε > 0
  (`adam_relu_null_h2`); executed outputs and degree-1
  averages converge (`adam_relu_t_steps_limit_momentum`, `adam_relu_logistic`). New infrastructure: kink-aware closeness, since
  folded into the act-generic limit `adam_mlp_pw_limit` (no pivot hypothesis, act' any Lipschitz piecewise expression). Caveat: the Lean run uses hand-coded
  gradients and relu'(0) = 0 (torch's convention); the link to autograd at the kink is a numerical test
- [x] Round 5, Adam with relu WITH MOMENTUM (`claims/adam_relu.py`): the h1* no-atom hypothesis is proved for every 0 ≤
  β1 < 1 (`adam_relu_null_h1`), so `adam_relu_t_steps_limit_momentum` holds with only ℓ' Lipschitz and nonzero at the
  limit outputs, η ≠ 0, 0 ≤ β1 < 1, 0 < β2 < 1, ε > 0, and `adam_relu_logistic` with the logistic loss for any β1 (the
  shipped (0.9, 0.999) included); `adam_relu_squared` is the squared loss with a nonzero target at T = 1 (f*_0 = 0, so
  ℓ'(f*_0) = −y ≠ 0; for T ≥ 2 the later outputs would have to avoid y). Proof (now the batch relu limit,
  `AdamBatch/ReluNull.lean`, at B = 1): with r the last active step ≤ s, the first-layer gradient history is FROZEN after r
  (g_<r, d1_r, 0, ..., 0), so h1_(s+1) = h1_r − η Σ_(k∈[r,s]) (Adam step of the frozen history); moving only the fresh
  coordinate ξ_(bI r) of the transposed use at step r makes d1_r affine with the (nonzero) round-4 pivot; the frozen EMA
  moments have a closed form, each summand is real-analytic in the newest entry (√ written as exp(log/2), ε outside the
  root) and the values at a = ±1 differ, so the zero set is codiscrete, hence null (V = 0: strictly increasing); Fubini
  and a finite union. Numerically (limit row map, β1 = 0.9): 4-9% of inactive rows still move each step, the case the β1
  = 0 proof could not cover. Network law: `adam_relu_t_steps_network_law`; batches: disjoint supports (L4 — Adam on n×n
  matrices, below); ε = 0 at a degenerate gradient: a witness without a limit (`adam_eps0_degenerate_no_limit`, below).
  Not covered: β1 = 1, ε = 0 for relu (`adam_eps0_one_step_limit` needs act to vanish only on a null set), the link to
  autograd at the kink
- [x] The iid-Gaussian network initial-weight law and convergence transport for finite-step SGD

## L4 — Adam on n×n matrices (TP IVb; `claims/adam_limit.py`)
- [x] The shipped Adam update of a gradient history is bounded and globally Lipschitz in it (0 < β2 < 1, ε > 0; no
  condition on β1) (`adam_map_bounded_lipschitz`)
- [x] Executed shipped Adam (`EngineOptimizer` free path) on round 2's MLP (U, W n×n, v), μP lr / ε, batch 1, T steps,
  is exactly a GenX program whose events are the finite-n outer averages over the entrywise update history
  (`adam_mlp_t_steps_executed`); the limit outer functions are Lipschitz and consistent (`adam_outer_consistent`)
- [x] Limit (`adam_mlp_t_steps_limit`): act, act', ℓ' Lipschitz, act' bounded (act need not be), 0 < β2 < 1, ε > 0; no pivot or
  rank hypothesis (frozen ideal program); the executed output and every degree-1 average of the network's trained
  quantities (h1, act(h1), h2, v, δh2) converge; tanh + logistic for every η, β1 (`adam_mlp_tanh_logistic`). Structure:
  the transposed pivots are nonzero (δh2*_t L²-independent) for η ≠ 0, act injective, act' never 0 and not constant,
  ℓ' nonzero at the limit outputs, 0 ≤ β1 < 1 (`adam_transposed_pivots`). ε = 0: the first step is exactly the sign update
  (`adam_eps0_sign_step`). A single witness at a degenerate limit gradient has no limit
  (`adam_eps0_degenerate_no_limit`, `adam_eps0_network_law`: tanh, ℓ' = id with target 0, T = 1, no limit while every
  ε > 0 gives 0; at each width the test average is continuous as ε → 0⁺, so there the two limits do not commute; ℓ' ≡ 0
  converges). At T = 1 the limit exists when ℓ'(0) ≠ 0 and act, act' vanish only on null sets (the sign update is a
  piecewise program with three moments, `netsorPW_master_frozen`; `adam_eps0_one_step_limit`, network law included)
- [x] Round 4, batch B > 1 (`claims/adam_batch.py`): x ↦ ⟨v, act(W act(U x)/√n)⟩/n with U : n×d, batch-mean loss:
  gradients (`adam_batch_gradient`), consistent limit outer functions of
  the batch-mean gradient history, and the limit of outputs and degree-1 trained averages for EVERY batch under
  `AdamBatch.Reg` alone (`adam_batch_limit`, frozen ideal program): repeated, dependent, zero and antipodal inputs and
  cancelling classes included. Pivot structure of the moment-reading ideal program (not needed for the limit):
  forward pivots ⇒ transposed pivots (`adam_batch_pivots`); every pivot nonzero for diagonal inputs
  (`adam_batch_diag_pivots`), a nonsingular Gram (`adam_batch_gram_pivots`), and any rank, B > d allowed, when act'
  separates the inputs (a zero forward pivot forces a ridge relation act'(⟨u,x_b⟩)x_b = Σ β_i act'(⟨u,x_i⟩)x_i near
  every point; `adam_batch_sep_pivots`), which tanh' does for nonzero inputs pairwise distinct up to sign
  (`adam_batch_tanh_dependent`, witness x_b = b + 1 ∈ ℝ¹). Linear dependence alone does not zero a pivot; zero and
  antipodal inputs do. Signed Dedup (`Programs.Agg` with s_b ∈ {1, −1, 0}, odd act, even act'): zero inputs and
  antipodal inputs with consistent signed labels train exactly like a weighted distinct batch (Adam outputs and
  averages, Muon and SGD outputs); a class whose signed labels cancel has a zero transposed pivot in the given class
  order, and every signed expanded batch converges (`adam_batch_cancel_pivot_zero`); non-cancelling inconsistent
  classes have nonzero pivots when the aggregated ℓ' avoids 0 at the limit outputs (witnessed for every T at small η).
  Not covered: U_t as a selectable quantity
- [x] Round 6 (T3), repeated inputs (`adam_batch_dedup`): a batch with repeated inputs trains exactly like the batch of
  distinct inputs with aggregated loss derivatives (gradients, runs, outputs; every width), and the limit transfers; the
  five selectable quantities agree coordinatewise (`adam_batch_dedup_quantities`). Unequal multiplicities: exact
  weighted run identity (`adam_batch_tanh_weighted`) and the expanded batch's trained averages in terms of the weighted
  distinct batch (`adam_batch_tanh_weighted_limit`; δh2 compared after dividing by the class weight).
- [x] Round 4, relu with Adam: `claims/adam_relu.py` (L4 — non-smooth activations, above)
- [ ] Relu batch Adam (`adam_batch_relu_*`), partial (disjoint supports only): `adam_batch_relu_limit` keeps the no-atom hypothesis `NullTop`;
  `adam_batch_relu_null_top` discharges it for nonzero inputs with pairwise disjoint supports (a proof device, forces
  B ≤ d; witness `adam_batch_relu_witness`, one-hot), giving `adam_batch_relu_limit_disjoint` and the network laws
  (`adam_batch_relu_network_law`, `adam_batch_relu_limit_network_law` for the `NullTop`-conditional form). ℓ' ≠ 0 is
  needed only at the limit outputs. Not covered: `NullTop` for overlapping, repeated or cancelling batches (the device
  fails; counter-direction x_b = (1, 1), w ∝ (1, −1)), including T = 1 for any nonzero inputs (missing
  `adam_batch_null_h2_one`, proposed: no atom of h2*_(1,b) when the readout coordinate enters nonlinearly)
- [x] iid-network-law corollary (`adam_mlp_t_steps_network_law`, `adam_batch_network_law`; shared transport `netLaw_tendsto_cols` / `tendsto_of_map_eq`, `NetLaw/Transport.lean`)
- At ε = 0, one hidden layer admits all finite T under the first-gradient condition above. For two hidden
  layers a general all-T criterion for convergence remains open. Feature movement is checked numerically.

## L4 — Muon (`claims/muon_limit.py`)
- [x] Newton–Schulz on A C Bᵀ stays A R Bᵀ with R computed from the Gram moments only (`muon_orthogonalise_core`)
- [x] Executed Muon (free path, momentum, Nesterov) on W, μP SGD on U, v, batch 1, T steps = a NETSOR⊤+ program
  (`muon_mlp_t_steps_executed`)
- [x] Limit (`muon_mlp_t_steps_limit`, task 12): act, act', ℓ' Lipschitz, act' bounded, ε0 > 0 or τ*_w > 0; no pivot
  condition (frozen route: Muon's core is continuous in the moments, `Muon/Cont.lean`, so the program is mean-square
  stable at the limit moments). Trained averages of h1, h2, v (`muon_mlp_trained_averages`). The pivot route stays as
  `muon_mlp_t_steps_pivots` (round 2's act conditions, η ≠ 0, μ ≠ −1: τ*_w > 0, every-degree averages). ε0 = 0 without
  τ*_w > 0 can fail: a one-step witness (act = id, squared loss, target 0) has no limit and the limit program does not
  determine the executed limit (`muon_eps0_one_step`, `muon_eps0_degenerate_no_limit`, `muon_tau_alternative_needed`,
  `muon_eps0_degenerate_undetermined`); the boundary is not characterised (τ*_w > 0 sufficient, not necessary). Matches the
  engine's Muon μP exponents (lr and ε width-independent in the multiplier-free gauge). Caveat: the band [0.68, 1.21]
  needs each normalised singular value ≥ 1/500; at step 1 of the test configuration the second is 0.0084, and
  aligned gradients or longer horizons can leave a direction below the band (engine finding 2)
- [x] Round 4, batch B ≥ 1 (`claims/muon_batch.py`): executed Muon (Nesterov) on W, μP SGD on U, v, batch-mean gradient,
  every width (`muon_batch_executed`; `muon_orthogonalise_core` with (w+1)B columns), gradients (`muon_batch_gradient`);
  limit for any inputs (rank, B > d, repeats) under the hypotheses of `muon_mlp_t_steps_limit` (`muon_batch_limit`,
  task 12, frozen route), trained averages (`muon_batch_trained_averages`); the pivot route under `FwdCond`
  (nonsingular Gram or ridge separation) stays as `muon_batch_pivots`; witness for every B, T (`muon_batch_witness`);
  zero and antipodal inputs with consistent signed labels in closed form: `muon_batch_tanh_weighted`. Newton–Schulz
  band caveat as above
- [x] Round 6 (T3), repeated inputs (`muon_batch_repeated`): the m-fold repeated batch has the executed state of the distinct batch
  (every width) and inherits the output limit; its Gram matrix is singular for m ≥ 2 (witnessed for every batch size). Takes `FwdCond`
  (nonsingular Gram or ridge separation). Unequal multiplicities: `muon_batch_tanh_weighted` (output; MuonBatch takes per-sample ℓ'_b).
- [x] Round 6 (T3), rank-capped Muon (`RankCap`, `Proofs/MuonBatch/RankCap.lean`): rank g ≤ R implies ‖orthogonalise g‖_F² ≤ (121/100)² R
  for every shape / step count / eps ≥ 0; after ≥ 5 steps the band lower bound (17/25)² #{normalised singular values ≥ 1/500} (`newton_schulz_band`); exact trace
  identity Σ_j φ^k(d_j). Closes "rank-capped Muon" for the finite-size action / entry scale; the Tensor Programs regime is
  `muon_batch_limit`'s (w+1)B columns.
- [x] iid-network-law corollaries, outputs and trained averages (`muon_mlp_t_steps_network_law`, `muon_batch_network_law`)

## L4 — rates (`claims/rates.py`)
- [x] MLP at init, one fixed input, Lipschitz φ (relu, tanh, gelu, ...), Gaussian weights, no biases:
  E(ms(h^l) − q)² ≤ C_l(n)/n and the same for Lipschitz test averages, L¹ forms O(n^−1/2); explicit recursion, C_l
  decreasing in n; loose (geometric in depth, measured slack 2x to 2000x) (`mlp_init_rate`)
- [x] Two inputs through the same weights: cross kernel and pair test functions at O(1/n), for φ bounded and Lipschitz
  (a proof convenience: excludes relu / gelu / silu), n ≥ 2, non-degenerate limit kernels (`mlp_pair_rate`)
- [x] Round 4 (`claims/rates_pair.py`): K ≥ 1 inputs through the same weights, φ only Lipschitz (relu, gelu, silu): the
  layer-input Gram, every pre-activation Gram entry and every ℓ¹-Lipschitz K-input test function at O(1/n) (mean square;
  L¹ forms), given lower bounds lam_k > 0 on the limit kernels (`mlp_kernel_rate`); the pair case in round 3's language
  without boundedness or n ≥ 2 (`mlp_pair_rate_unbounded`); one μP SGD step of the fixed-fan-in network, L¹ rate
  n^−1/2, ℓ' bounded Lipschitz (`mlp_training_step_rate`). Constants explicit and loose (up to ~1e11; training bound
  ~2e5–3.4e5 × the measured error). Lean non-vacuity witness linear (φ = id); relu / gelu / silu nondegeneracy numerical
  (arc-cosine argument stated)
- [x] Task 46 (`claims/rates_general.py`, `Proofs/RatesGeneral/`): the non-asymptotic NETSOR⊤+ master theorem
  (`netsor_master_rate`): for every `GenX` program with `PhiReg` nonlinearities, reused-use limit pivots ≥ lam, last-use
  pivots 0 or ≥ lam (`PivotOK`) and limit parameters ≤ Θ: P(|executed avg − limit| ≥ t) ≤ A/(n t²) + B/n for test
  averages and moments, A, B a closed-form recursion (`rTest`, `rMom`; Chebyshev, so 1/δ). Also `netsor_limit_param_bound`,
  the T-step MLP output (`netsor_mlp_t_steps_rate`, act' bounded), two witnesses (`netsor_master_rate_witness`,
  `netsor_mlp_t_steps_rate_witness`), `rate_to_width`, `mse_window`. Constants astronomical: ~1e14 (one instruction),
  ~1e115 (witness), 10^(6.4e7) (T = 1 training witness): the content is the n^−1/2 exponent, not a width
- [x] Task 46 round 2 (`claims/rates.py`, `Proofs/Rates/`): usable constants by coupling the executed program to the
  limit-scale one on the same Gaussian columns (RMS scale, linear recursion, no pivots): `used_once_init_rate` (every
  matrix used once), `residual_init_rate` and `residual_init_window` (the executed residual MLP with its n×d0
  embedding, window included), `mlp_init_rate_homogeneous` (exact recursion; homogeneity only), `first_layer_rate`,
  window / embedding / measurability lemmas. The general constant explodes in the parameter-perturbation term of the
  rate LLN (the integrand's Lipschitz constant compounds through products: ×10^25, 10^47, 10^68 per stage)
- [x] `min_width` reports the least width over the proved certificates a program meets (`mlp_init_rate`,
  `mlp_init_rate_homogeneous`, `first_layer_rate`, `residual_init_window`); relu chain 15/52/89/127, residual MLP
  (branch L^-½) relu 624 (L = 4), 874 (L = 12) at F = 2, δ = 0.25; training coefficients `Undetermined`
- Open: pre-norm residual (inverse-moment bound), attention at init (shared matrices across positions need a pivot
  coupling; softmax reads width moments); log(1/δ) (Mathlib has no sub-exponential Bernstein); degenerate reused pivots
  with a rate; relu training rate (`KinksOK` alone gives n^-1/4: findings 2026-11-01; a margin condition restores
  n^-1/2); a training-coefficient width (exact limit moments of the engine's training program)

## L4 — long training (task 57, #80; `claims/uniform_in_time.py`, `Proofs/UniformInTime/`)
- [x] `uniform_in_time` / `uniform_in_time_order_one`: the executed μP two-hidden-layer tanh net (single input, squared
  loss, SGD at fixed η, Gaussian init) converges to the repo's fixed-time limit (`tExec_out_limit_free`) uniformly over
  all t, in probability; small targets (η ≤ 1/784, |y| ≤ 2⁻⁷⁹) and order-one targets (|y| ≤ 1, η ≤ 2⁻⁹⁶⁰). The
  init event's bound is vacuous below n ≈ 2⁶⁴ (order-one) and n ≈ 2¹⁵⁸ (small target).
- [x] `feature_learning`: for η|y| ≤ 1/98304 (both basins), y ≠ 0, one step moves the
  first hidden activations by ‖x₁ − x₀‖ₙ² ≥ c η²y² with probability → 1, c ≥ 2⁻³⁸ width-independent (non-lazy SGD).
- [x] `adam_uniform_in_time` (gpt-6-pro p8, `Proofs/UniformInTime/Adam/`): the same net under the executed Adam, iid
  init, |y| ≤ Y, 0 < η ≤ η₀(ε, β₁, Y): uniform-in-time limit; `deterministic` gives |f_t − y| ≤ |f₀ − y| λ^t on an
  event needing |f₀| ≤ 2⁻³⁵ε/(ε+Y+1) (`event_bad_le` < 1 only for n ≳ 2⁷³ at ε = Y = 1); η₀ ≈ 2⁻⁵³¹³ at ε = Y = 1, β₁ = 0.9. Qualitative
  (factors and the gap to a practical version: `docs/research/uniform_in_time.md` §9).
- [ ] Several inputs, all-time rates (`docs/research/uniform_in_time.md` §7–8); lr scaled with duration collapses
  (§6), so this backs the horizon reading at fixed lr only, not `sde`'s duration factors.

## L4 — fluctuations (Task 55, `claims/clt.py`)
- Proved in Lean: first layer, iid rows (`CLT.netsor_first_layer_joint_clt`, joint pseudo-Lipschitz tests at fixed inputs);
  actual homogeneous MLP energy CLT at every fixed depth (`CLT.homogeneous_energy_clt`).
  Its covariance recursion is `V_(l+1) = (σ² m)² V_l + σ⁴ κ P_l²`, with `m = E φ(G)²`, `κ = Var(φ(G)²)`.
  The nonlinear He–ReLU witness has unit limiting energy and fluctuation variance `5l` at every fixed depth `l`.
- Proved in Lean as the k = 1 case of the Gram theorems below (`GramSingle.lean`): the hidden energy
  `√n(ms(post_l) − P_l) ⇒ N(0, V_l)`, `V_(l+1) = Var φ(Y_l)² + d_(φ²)² V_l` (`CLT.layered_energy_clt`), finite
  pseudo-Lipschitz test families (`CLT.layered_finite_pseudoLipschitz_clt`) and energy jointly with the next statistic
  (`CLT.layered_joint_energy_statistic_clt`; l = 1: `CLT.two_layer_joint_statistic_clt`). Validated against the
  executed `GraphModel` (2+tanh and linear, depths 1–3, cross covariance `dV_l`; the zero-covariance and no-`d²V`
  controls fail).
- Proved in Lean: multi-input Gram fluctuations of layered programs (k vectors per layer, one fresh Gaussian matrix
  per layer, continuous polynomial-growth layer maps φ_(l,a) of the k preactivation coordinates). With
  `K_(l+1) = E φ_l(U)φ_l(U)ᵀ`, `U ~ N(0, σ²K_l)`: `√n(Gram_l − K_l) ⇒ N(0, V_l)`, `V_(l+1) = C_l + J_l V_l J_lᵀ`
  (`CLT.layered_gram_clt`), and jointly with tests ψ_t of the layer-(l+1) rows the covariance is
  `[[V_l, V_l Jᵀ], [J V_l, C + J V_l Jᵀ]]` (`CLT.layered_gram_statistic_joint_clt`). `J` is the covariance gradient
  `∂E ψ(N(0,S))/∂S_ab = ½ Cov(ψ(X), (S⁻¹X)_a (S⁻¹X)_b)`, proved for measurable polynomial-growth ψ at positive
  definite S from the density (`CLT.gaussMean_hasGradientAt`, `CLT.multivariateGaussian_eq_withDensity`). Needs σ ≠ 0
  and `K_0..K_l` positive definite; for the MLP (`CLT.mlp_gram_statistic_joint_clt`) this is discharged by linearly
  independent inputs and a nonconstant φ. Singular kernels (more inputs than d0, collinear or repeated inputs, σ = 0)
  are covered for C² layer maps and tests with polynomially bounded derivatives: the slope is then ½ E ∂_a∂_bψ
  (heat equation along the PSD cone, `CLT.gaussMean_hasGradientWithinAt_smooth`; it equals the covariance form at
  positive definite S), giving `CLT.layered_gram_statistic_joint_clt_smooth` / `CLT.mlp_gram_statistic_joint_clt_smooth`
  with no kernel or σ hypothesis. Witnesses: the linear MLP on two orthonormal inputs has off-diagonal Gram variance 2
  at depth 2, 1 of it propagated (`CLT.linear_mlp_gram_clt_witness`); on two identical inputs (singular kernels) 4,
  2 of it propagated (`CLT.duplicated_mlp_gram_clt_witness`). The single-input stack above is the k = 1 case
  (`GramSingle.lean`). Validated against the executed `GraphModel` (2+tanh, l = 1, 2; independent, collinear and
  repeated inputs, the last two with the Hessian slope): Gram entries, a propagation-dominated test (the fresh-only
  control fails) and the cross covariance `V Jᵀ` (zero control fails).
- Proved in Lean: history statistics. For used-once NETSOR programs whose instruction m multiplies a fresh matrix by
  φ_m of all previous G-vars (`Limits.gvars`; residual stacks), pseudo-Lipschitz φ_m and tests and positive limit
  variances, test averages converge jointly with covariance `netsorCov_(m+1)(ψ, χ) = E Cov(ψ, χ | G_<m+1) +
  netsorCov_m(Lψ, Lχ)`, Lψ the conditional mean plus its variance slope times σ_m² φ_m² (`CLT.netsor_clt`). The fresh
  part uses a conditional Lyapunov CLT for independent, non-identically distributed summands jointly with the past
  (`CLT.conditional_lyapunov_clt`). Witness: a linear program with history term 2 on fresh 2
  (`CLT.linear_netsor_clt_witness`). Validated against the executed two-block tanh residual stack (`cos(t h_2)`:
  history term 2/3 of the variance; the fresh-only and zero-covariance controls fail).
- Proved in Lean: fresh scalar/vector readouts of executed `GenX` programs (`CLT.network_joint_readout_clt_free`,
  `CLT.network_layer_clt_free`), including hidden reuse/transposes, singular kernels, and all moment-free programs;
  moment-dependent inputs require `RankStableG`. Covariance is `1[o=p] E[F_a(Z) F_b(Z)]` from `thetaStarG`/`zG`.
  `CLT.native_mlp_readout_clt` gives two-hidden-layer `netOut` under its native Gaussian law (proved initializer
  pushforward), with explicit Gaussian moment recursion and a positive-variance shifted-tanh witness.
  A correlated joint witness has covariance `[[1,1],[1,2]]`.
  No conclusion's convergence is assumed.
- Proved in Lean: Lipschitz fresh-readout approximation (`CLT.mlp_readout_test_bound`), squared error
  `≤ L_H² postConst(...,1,l+1)/(n P_(l+1))` for `P_(l+1)>0`; concrete linear witness `≤ 2 L_H²/n`.
  This is not a Kolmogorov/Berry–Esseen bound. Reusable finite-product joint CLT and polynomial delta method added.
- Engine bridge (numerical evidence): contraction/covariance tests and claim-quadrature comparison with the seed-averaged
  shifted-tanh Gram. The engine's sampled fluctuation is conditionally Gaussian with empirical Gram; Monte Carlo error
  vanishes as particle count V grows (linear witness excess kurtosis `6/V`).
- **Open:** `sgd_fluctuation_expansion` (one μP SGD step, keeping shared-weight correlations);
  `resampling_fluctuation_expansion` (reused / transposed weights, Ż); `conditional_be_step` (Berry–Esseen for the
  propagated innovations).

## L4 — round 4: Tensor Program instances beyond the MLP
All width-only limits (n → ∞ at fixed depth, positions, steps), Gaussian init, the executed ops; the initial-weight law in
network form is restated for every MLP instance, batch programs included (`*_network_law`, `netLawD`).
- [x] SGD with a batch B > 1 on the n×n MLP (`claims/batch_limit.py`): batch-mean gradient (`batch_mlp_gradient`),
  exact executed program with evaluation inputs that do not affect training (`batch_mlp_t_steps_executed`), limit with no
  pivot / rank / nondegeneracy hypothesis (act, act', ℓ' Lipschitz, act' bounded; `batch_mlp_t_steps_free`,
  `batch_mlp_t_steps_executed_free`, `batch_mlp_trained_averages`), tanh + logistic with no hypothesis, any batch incl.
  repeated inputs and B > d (`batch_mlp_tanh_logistic`). Unequal multiplicities converge to the weighted distinct batch's limit (`batch_mlp_tanh_weighted`). relu (`batch_relu_mlp_t_steps`, task 12)
  assumes only `KinksOK` (no pivot condition: repeated inputs included; degree-1 tests; every degree under
  `NonDegenerateG`) and gives trained averages (`batch_relu_trained_averages`). KinksOK is proved under nonzero inputs and
  FwdFresh / BwdFresh, sufficient pivot-like conditions on the limit Cholesky factor (`batch_relu_kinks_ok`,
  `batch_relu_mlp_t_steps_fresh`, `batch_relu_trained_averages_fresh`, `batch_relu_network_law_fresh`), and at T = 1 iff
  every input is nonzero (`batch_relu_kinks_ok_one_step`, `_one_step` limits and network law); a zero input with T ≥ 1
  breaks the syntactic hypothesis. Witnesses: B = 1 at every T, B = 2 at T = 1 and B = 2 with orthogonal inputs at T = 2,
  where freshness is new (`wit2Cfg`, `batch_relu_fresh_witness`). Open: non-orthogonal B ≥ 2 with T ≥ 2 (first gap
  `zG_update_later`, proposed), and T ≥ 2 without freshness (cancelling histories). Tests check the limit kink mass
  shrinks like δ at a generic and a repeated batch. The step is torch's relu'(0) = 0
- [x] RMSNorm / L2 norm (`claims/norm_limit.py`): pre-norm MLP x ↦ ⟨v, act(W x1/√n)⟩/n, x1 = γ a/sqrt(ms(a) + ε)
  (executed `Ops.rmsnormGain`, fixed scalar γ), T μP SGD steps: exact executed program and gradients through the norm
  (`norm_mlp_t_steps_executed`, `norm_mlp_gradient_is_derivative`), limit with no pivots (`norm_mlp_t_steps_limit`);
  for ε > 0, ms(x1) → γ²μ*/(μ*+ε) (the engine's `rms_norm_output`, exact in the limit) and
  ms(dA) → υ*/(μ*+ε) − τ*²(μ*+2ε)/(μ*+ε)³ ≤ υ*/(μ*+ε) (`rms_norm_backward`'s bound, equality iff τ* = 0)
  (`norm_mlp_executed_limits`); ε = 0 at init (`norm_mlp_init_eps0`); L2 norm = RMS norm/√n with eps nε̄, pointwise
  equal networks (`norm_l2_gauge`; the training transfer follows step by step, not a Lean theorem); tanh + logistic
  witness; iid network law for the output and the five norm statistics μ*, ms(x1), υ*, τ*, D* (`norm_mlp_t_steps_network_law`;
  tanh output `norm_mlp_tanh_network_law`). At init the radial term vanishes, τ*_0 = 0, so ms(dA_0) → υ*_0/(μ*_0 + ε): `rms_norm_backward`'s bound is
  attained exactly in the limit (also for ε = 0) (`norm_mlp_init_backward_attained`; numerically ~8% slack after a
  step). Not covered: ε = 0 for t ≥ 1, trained gain, relu
- [x] NormAdam (`claims/norm_adam.py`, `Proofs/NormAdam/`): the same network with a trained RMSNorm gain (init γ, Adam
  lr η_G, eps ε/n: the engine's gain rule), all trained by shipped μP Adam, is an `AdamNet.Net`
  (`NormAdam/Net*.lean`), its executed run the net's at every width (`AsNet.toIR_run`; gradients are the
  derivatives, `norm_mlp_gradient_is_derivative` at gain g); consistent outer functions; output and degree-1
  averages (incl. the gain) converge with no pivot hypothesis (frozen ideal program); tanh + logistic for every
  η, β1, γ, η_G (`norm_mlp_adam_tanh_logistic`). Structure: every use of W the run reads (`bI T`, the step-T
  backward, is unread) has a nonzero pivot for γ ≠ 0, any η_G, act injective (`norm_mlp_adam_pivots`; act need
  not have a zero: sigmoid witness `norm_mlp_adam_sigmoid_logistic`). iid network
  law: `norm_mlp_adam_t_steps_network_law`; executed-run test, rejecting the frozen-gain program.
  ε_norm = 0 (the executed network at eps 0): through clipped programs equal to it where every μ_t ≥ δ, a δ-uniform
  moment floor and P(some μ_t < δ) → 0 (`norm_mlp_adam_eps0_limit`, tanh witness, network law); act bounded away from 0
  on a half-line is a proof device for that floor. Relu (trained or gain-only gain, η ≠ 0 or η_G ≠ 0, ε_norm ≥ 0, ℓ'
  nonzero at the limit outputs): the no-atom hypothesis is proved for every program scale
  (`norm_mlp_adam_relu_null_top`), so `norm_mlp_adam_relu_limit`,
  `norm_mlp_adam_relu_eps0_limit` and their network laws hold. Not covered: batch > 1
- [x] Residual stream (`claims/residual_limit.py`; branch c·W_l act(x_l)/√n, NO normalisation in the branch: pre-norm
  not covered): limit recursion q_(l+1) = q_l + c²σw² E act(√q_l Z)² (`residual_init_limit`); with c = c0 L^−α bounded
  in L for α ≥ ½, divergent for α < ½ (`residual_init_depth`); T SGD steps exact and convergent with no pivots
  (`residual_t_steps_executed`, `residual_sgd_gradients`, `residual_t_steps_limit`); one SGD step moves the stream by an
  explicit bound with |c|L ≤ S, c²|η_W|L ≤ Θ on the operator-norm event (failure ≤ L(81e^−8)^n, so depth-uniform for
  width ≳ 0.28 ln L) (`residual_step_depth_uniform`); at α = 1 (c = c0/L, η_W = η0 L) the change is ≤ K independent of
  L and n (`residual_step_alpha1_uniform`). Not proved: uniformity for α ∈ [½, 1) (needs incoherent propagated changes),
  pre-norm, T > 1 uniform in L
- [x] Causal softmax attention over S positions (`claims/attention_limit.py`; one head, head_dim = n, W_Q, W_K, W_V,
  W_O n×n, embedding FROZEN, μP SGD = the engine's rules in another gauge, scores multiplier 1/n): exact executed program
  (`attention_t_steps_executed`), executed backward = gradient through softmax (`attention_backward_is_gradient`),
  every degree-1 average and moment converges with no rank / pivot hypothesis, incl. scores, attention weights, outputs
  and dP after T steps (`attention_limit`, `attention_t_steps_limit`); at init the scores → 0 and attention is uniform
  1/(p+1) (`attention_init_uniform`). Numeric: the limit scores are still 0 after one SGD step and nonzero after two
  (dP_0 is a contraction of independent Gaussians), so W_Q / W_K reach the engine's maximal-update envelope one step
  late (step 1 and 2 proved for any tokens: `attention_step2_tokens`). Adam: outputs, scores, attention weights and
  attendBackP converge for every S, d, T, tokens and loss with Lipschitz ℓ' under `AsNet.Reg` alone
  (`attention_adam_limit`, T2 below); the step-1 output has the sign of −η⟨x_0, k_0⟩
  (`attention_adam_step1_output_sign`). Not covered: S → ∞
  (the −keys reading assumes spread attention); several heads with a trained embedding at step 2: `heads_step2_tokens`

## L4 — round 5: pre-norm blocks, several heads, a trained embedding
Width-only limits as in round 4 (Gaussian initialization and executed ops; no iid-network-law corollaries here).
- [x] Pre-norm residual stream (`claims/prenorm_limit.py`; x_(l+1) = x_l + c W_l act(`Ops.rmsnormGain` γ,ε (x_l))/√n,
  readout ⟨v, x_L⟩/n, fixed scalar γ, c = c0 L^−α; μP unit gauge with η_W = η0 L^(2α−1), which is the engine's table for this
  graph, `test_engine_rules`):
  - init: q_(l+1) = q_l + c² E act(γ √(q_l/(q_l+ε)) Z)², sandwiched between linear functions of l (ε ≥ 0); bounded uniformly
    in L iff α ≥ ½, divergent for α < ½; for ε = 0 exactly q_l = s0² + l c² γ² E act(Z)² (`prenorm_init_depth`): the pre-norm
    stream grows ADDITIVELY in depth (the norm caps the branch input), not geometrically as without a norm; the executed
    stream is the program's vector and its averages converge to N(0, q_l) (ε > 0, act Lipschitz incl. relu,
    `prenorm_init_limit`);
  - T SGD steps: exact executed program and gradients through the executed norm (`prenorm_t_steps_executed`,
    `prenorm_sgd_gradients`), limit with no pivot / rank hypothesis (act, act', ℓ' Lipschitz, act' bounded, ε > 0;
    `prenorm_t_steps_limit`); ms(norm output) = γ² M/(M+ε) exactly at every width;
  - one SGD step moves the stream by a bound independent of L, n and ε on the operator-norm event (failure ≤ L(81e^−8)^n)
    for α = 1 (c = c0/L, η_W = η0 L), with the norm's Jacobian bounded by 2|γ|/ρ for ANY lower bound ρ on the BASE stream's
    RMS (the stepped stream needs none): hypothesis form, embedding form ρ + 8 c0 A|γ| ≤ nrm(u), and the base-scale event has
    probability → 1 at fixed L (`prenorm_step_depth_uniform_scaled`, `prenorm_step_alpha1_uniform_scaled`; measured change
    ~0.30 vs bound ~6.8 at every depth, ε = 1e-12). The ε-worst-case versions (`prenorm_step_depth_uniform`,
    `prenorm_step_alpha1_uniform`, K = 2|γ|/√ε) are formally valid but numerically useless at the engine's ε.
  - Not covered: α ∈ [½, 1) uniformity (the spectral bound grows like exp(c0 L^(1−α)); needs the propagated-change
    orthogonality of engine finding 8 and a typical rather than worst-case norm Jacobian), ε = 0 in training, trained gain,
    final norm, Adam / Muon, depth growing with width (no statement lets L grow, so no SizeTheta witness is needed) (round 6, T1: the
    α ∈ [½, 1) one-step bound conditional on κ and D, and ε = 0 under HPOS, below)
- [x] Several heads and a trained one-hot embedding (`claims/attention_heads.py`; H heads of head_dim n, per-head
  W_Q, W_K, W_V, W_O, causal softmax, scores 1/n, embedding E (n × d) TRAINED with lr η n, μP SGD, S, d, H, T fixed):
  the engine's merge + output linear is the sum of per-head projections (`heads_merge_projection`); exact executed
  program (`heads_t_steps_executed`), backward = gradient incl. the embedding's (`heads_backward_is_gradient`), limit of
  every degree-1 average and moment with no rank / pivot / input hypothesis (repeated tokens, d > S included;
  `heads_limit`, `heads_t_steps_limit`), uniform attention at init (`heads_init_uniform`); for one-hot inputs the layer is a
  column lookup, columns of unseen tokens do not move (`heads_onehot_embedding`; the engine identifies the layer by its
  input geometry: `param_geometry` ℓ1, fixed fan-in, init 1, lr ∝ width under μP SGD). Heads couple only through the shared
  embedding, the sum entering the readout and the shared backward signal
- [x] Engine finding 9 as a theorem for steps 0/1 (`heads_first_step_attention`): in the limit dP_0 = 0 (so W_Q / W_K
  get no Θ(1) first update), the scores after ONE step are 0 for every head and the attention after one step is exactly
  uniform. Proof via the frozen program (`Fz.momStar_cvp_frozen`, a generic lemma: a limit moment is the limit of the frozen
  forms' product average) and two sign flips (v_0's fresh block; W_Q → −W_Q). Nonzero step-2 scores: proved at witnesses
  (`heads_step2_limit`, `heads_step2_tokens`); elsewhere numerical (|score_2| ≈ 1.0 vs |score_1| ≈ 0.01)
- [x] Step 2 with H heads and a trained one-hot embedding (`heads_step2_limit`, task 12; `Proofs/AttentionHeads/{Step2H,
  GramH0..4,Step2Limit}.lean`): distinct tokens, T = 2, squared loss, any target; limit f₁ = −4Hη M c₀, dP₁ = −4η c₁ g,
  ⟨H₁,H₂⟩ = Γ ≠ δ, score₂ = −η(ΓdS₁ + dS₁Γᵀ + 2ΓdS₁Γᵀ) in every head; the executed scores and Gram converge; for S = 2,
  y = e₀, score₂(1,0) = 2Hη³(60H²η³ − 15Hη² − 4), nonzero at η = ½ for every H ≥ 1 (and zero at one η > 0). Generic
  zero-pivot toolkit for limit Gram tables (`AttentionLimit/{Classes,LinForm,Recon}.lean`: `Z_gauss`,
  `lin_gauss_cls_eq`), exact row-map oracle `_limit_exact` (tests/tp_helpers.py). Any token matrix x with token Gram G
  (`heads_step2_tokens`; `heads_step2_limit` is G = δ); repeated-token witness 32H(H²+3)/81. Not covered: T > 2, Adam, a finite-width rate
- Not covered: S → ∞, H → ∞, Adam attention beyond the cases of `attention_adam_limit`, steps > 2 for the scores, a Float differential of the heads network (round 6, T2: Adam's
  first-update calculus and the algebra of the step-2 closed form, `attention_adam_first_step`, `attention_step2_closed_form`, below; neither
  is a statement about the limit `attnMomStar` or Adam inside the attention program)
  (validated by a Python mirror against torch autograd to 1e-9)

## L4 — round 7 (cloud task T14, 2026-10-04): strengthening round 6
- [x] `attention_step2_limit_general` (task 12): every S, d = S orthonormal tokens, T = 2, squared loss, any target, no pivot
  hypothesis (zero pivots allowed: `Gm.lin_gauss_cls_eq`, `AttentionLimit/{Classes,LinForm,Recon}.lean`). The limit
  Gram table, `attnMomStar` of f₁, dP₁ and score₂ equal `Step2G`'s closed forms; the executed step-2 score converges in
  probability; witness score₂(2,1) = 1/12 for every S ≥ 3. Files: `Proofs/AttentionLimit/{Pos,RowEval,Step2Forms,Classes,LinForm,Recon,Gram,
  Gram2,Gram3,Chain,Step2Limit}.lean`, plus `Proofs/Programs/General/X/MCalc.lean`. `attention_step2_limit` (S = 2) is a
  corollary; any token matrix with token Gram G: `attention_step2_tokens` (score₂ = −2η G dS₁ G; repeated-token witness
  1/3 vs −1/3), of which `attention_step2_limit_general` is G = δ. Not covered: T > 2, Adam, a finite-width rate (several heads with a trained embedding: `heads_step2_limit`).
- [x] General-S step-2 polynomial calculus (`attention_step2_general_closed_form`, `Step2G.lean`): hand-derived candidate score,
  nonzero factor condition, specialization to S = 2, and the S = 2 polynomial witness embedded at every S ≥ 2 (positions ≥ 2 not exercised). The
  numbering's general `fo`/`bo` same/opposite-before families are symbolic (`Pos.lean`); the identification with
  `attnMomStar` is `attention_step2_limit_general`.
- [x] Gaussian attention witness for all T, H ≥ 2 (`Proofs/TrainedAttention/{GaussZ,GaussRes,GaussHalf}.lean`, with
  the Gauss* files generalised); `probBound_le_half` / `ev_prob_half`.
- [x] `contract_init_forward` conditional on the input (`Proofs/AttnCond/{Contract,Rope,Gaussian,Norm}.lean`). The
  old form is kept as `contract_init_forward_unconditional`.
  - [ ] Rule-model link for the conditional form.
- [x] `activation_derivative_sups` (`Proofs/Coefficients/ActSups.lean`). `elementary_sup_bounds` retired; the
  certificate normal form is tightened, with nested roots guarded.
  - [ ] The 9 open coefficients.
  - [x] `monotone_shift_taylor` / `smooth_shift_taylor` (`ShiftExp`: product-Gaussian bounds and positive witnesses).
- [x] Rule model, pretrained forward:
  - `FwdHyp.prim/grown`, `forwardNode_localSound`, `Proofs/RuleCheck/{RequiresMono,GrownBridge,WitnessGrown}.lean`;
  - `lowerOK` excludes pretrained weights;
  - the branch-level coverage gate (`tests/branch_coverage.py`).
  - [x] `GrownDelta` for the normalized residual step (grown step times the unchanged stream/branch over the shared
    depth sum) and concat (parameter-independent, hence zero).

## L4 — task 44 (2026-10-31): an L-layer pre-norm transformer under Adam (`claims/adam_net.py`, `transformer_adam.py`)
Width-only limits (L, H, S, d, O, T fixed; head_dim = d_ff = n), Gaussian init, executed ops, shipped bias-corrected Adam
(ε > 0, ε_norm > 0) at the engine's exponents (`tests/test_claims_transformer_adam.py` pins the table and ties the Lean
gauge to `EngineOptimizer`; the Lean backward and gauge are checked there only through a Python transcription, not the
Lean itself, which is noncomputable over ℝ).
- [x] Generic IR (`Proofs/AdamNet/`): row expressions, matrix / vector parameters, executed run = GenX program
  (`Net.exec_eq`); moments, degree-1 averages and own updates converge (`Net.mom_limit`, `avg_limit`, `own_limit`,
  `vown_limit`); continuity in the lr scale (`Net.ownDir_cont`; `ownStar_div_tendsto`: own-update ms over η² tends to
  the direction integral) and positivity at small lr (`exists_ownStar_pos_of_dir`); zero lr is static
  (`momR_mStar_static`); step-1 alignment (`integral_ownVec_sq_pos`); parity (`mStar_odd`, `own_ms_zero`); step-0
  support / independence (`reR0_indep`, a lemma: no claim).
- Proved in Lean (lemmas, no credit change): `AdamNet.Net.poly_avg_limit` on executed WF, Poly nets
  (fixed horizon, positive Adam ε, PL products) gives all PL degrees in probability and every positive integer
  mean power, plus entry expectations. `Net.mul_backward_rule` bounds both generated readings on
  ray-rescaled rows; attainment iff the factors are nonzero at a common limit point. `SwiGLU.trained_both`
  attains both with unit input and unit output cotangent, not a trained residual stream.
- Proved in Lean (lemmas, no credit change): `Net.gauge_transport` conjugates the stored AdamW state
  to `runW` under `Powers.Fits`; `Net.decodeW_exec`, `avg_limitW` and `raw_mul_backward_rule` extend the
  PL result to deterministic per-step/group rates and decay. `mom_limitW`, `own_limitW` and `vown_avgW`
  cover moments and own updates. `SwiGLU.scheduled` witnesses positive trained energy.
- Proved in Lean (no credit change): `Core.AdamCompile` binds fixed-batch scheduled AdamW to WF, Poly nets.
  `graph_participates` gives loss paths for all parameter sites. `Plan.train_eq`, `raw_eq`, `Realizes.decoded`
  simulate tiled rows and both histories. `Realizes.raw_vjp` identifies the valued product edges;
  `Closed.floor_readings` gives the same powers for every positive width-independent runtime RMS floor
  (bound literals stay exact). `bindSite_lookup` requires plain scatter-add. `checkFloorPolicy_sound` gives
  RMS policy agreement on the recorded probes, not beyond. `Gate.edge_limit` and `edge_bounds` need joint support for positivity.
- Proved in Lean: `AdamNet.Batch.run_eq`, `decodeW_exec`, `vgrad_limit` and `raw_mul_backward_rule`
  reduce changing deterministic windows to a single scheduled program with shared weights and EMA histories.
  `compileOrder_panels` checks the same site bindings on each panel. The data reader remains external.
- Proved in Lean: `Plan.checked_joint` and `Stream.checked_joint` discharge simultaneous support
  with nonzero, possibly signed and unequal projection scales. Order requires fewer tokens per panel than classes;
  a class absent initially may be targeted later. `AdamCredit.Indexed.valued` gives positive limiting
  energy of both executed product pullbacks. `credit_sound`, `verdict_sound` and `derive_sound` cover
  closed plans, checked storage powers and both sweeps' sent readings. Neither GIA nor external
  autograd equivalence follows.
- Proved in Lean: `AdamCredit.NonzeroFactors.used` excludes zero-valued factor leaves from trained
  order credit, not unused slots. `Pinned.use` binds each bank's use coefficient to the
  normalized group scale times the traced literal (`adUse`), both nonzero. In `Pinned.linear` the
  forward, transpose and weight pullback use this same product. Even ordinary step verdicts
  require a unique nonzero literal on every parameter use (`Cert.step_uses`).
  `Pinned.storage` ties scheduled lr, eps and decay to
  the digest-bound powers even for refused coefficients. Stored Adam ε scales as n^(-1-h-a);
  the RMS floor δ stays width-independent.
- Proved in Lean: `AdamLink` checks local SSA constructor rules. `Link.Match.sound`
  and `Bound.decoded` identify compiled values and VJPs on GenX at every positive runtime floor, using
  real extensions for closed powers and masks. `Plan.dense_forward`, `dense_transpose`, `dense_step`
  gather rectangular tiles. `compileBound` reads the traced score multiplier `adFactor`.
  `Stream.Seal.linked_at` checks the same closure for all panels; `Stream.Seal.decoded` identifies
  the bound local kernels along the changing trajectory.
- [ ] Prove the normalized outer sums for the executed external trainer.
- [x] The transformer (`Proofs/Transformer/`): end-goal Props in `Statement.lean`; G1
  `transformer_adam_limit` (existential; the constants are the IR's frozen-ideal TP limit by
  `transformer_adam_limit_program`): the upper side for the init, lr, residual and score factors, with ε > 0 a
  hypothesis of the route (ε → 0 can fail), not a verified side; G2
  `transformer_adam_feature_learning` (lower side for every group but W_Q / W_K, γ_A when H ≥ 1, at the witness:
  orthonormal tokens, gelu / tanh, a loss with Lipschitz ℓ', ℓ'(0) ≠ 0 somewhere (squared, logistic, softmax CE); below a non-constructive η₀ depending
  on T and the config);
  G3 `transformer_adam_qk_step1_law` (a width limit at fixed ε₀: heuristically binds only for n ≳ (C/ε₀)², astronomical at the
  default ε₀). All at fixed L: no depth exponent is verified.
  - [ ] W_Q / W_K at t ≥ 2; a fixed lr; heads ∝ n; d_ff ≠ n; depth exponents
    (task 45 covers only the pre-norm MLP stack).

## L4 — round 6 (cloud wave 1, PR #2, 2026-10-03): depth α on both sides, the attention witness, limits with fixed-dimension fluctuations
Lean: only propext / Classical.choice / Quot.sound, no sorry, no native_decide; claims regenerated. T3's and T4's items are in the sections they
extend (L2 update response, Adam batch, Muon batch, Nondegeneracy).

T1 (pre-norm relu-MLP stack, `tests/models.py: prenorm_mlp_stack`):
- [x] Area `PreNormLimit`, 3 new claims (`Proofs/PreNormLimit/{DepthTheta,Eps0,StepIncoherent}.lean`; edited `ExecInv`, `ExecLimit`, `InitLimit`
  with `ScalePos`):
  - `prenorm_init_depth_theta`: the stream's mean-square increment is Θ(L^(1-2α)) with explicit constants (relu, ε = 0: exactly
    (c0² γ² / 2) L^(1-2α)); α = ½ depth-independent; α > ½: q_L → s0². A statement about the n → ∞ recursion at each L, not a double limit;
  - `prenorm_t_steps_eps0`: the executed ε = 0 stream obeys the training limit on the event that every norm moment stays above δ > 0 (hypothesis
    HPOS), discharged only at t = 0, so there is no nonzero-lr Lean instance;
  - `prenorm_depth_incoherence`: one SGD step, an exact decomposition Δ_j = Δ_0 + c Σ_l P_l + Σ_l own_l plus a depth-uniform bound conditional on the
    incoherence hypothesis INC_κ (α = 1 needs none, by Cauchy-Schwarz) and on a backward bound D (a hypothesis at α = 1 too); the constant
    exp(128 κ0 c0² A² 4γ²/ε) is numerically void at the default ε = 1e-12; ray corollary.
- [x] Area `TrainedDeep`, 3 new claims (`Proofs/TrainedDeep/{Sym,ThmHalfSym,Witness6}.lean`):
  - `prenorm_hdepth_from_symmetry`: HORTH, exact orthogonality `E_ms_Sw` and `PNHalf` itself (HDEPTH, κ = 1, `pnHalf_of_sym`) under `BSym`, a measure-preserving
    flip that negates W0_B,l and fixes the event, the input and every step and grown part. HDEPTH / HORTH hold for weight-independent histories; every
    gradient-based history violates the symmetry at step 1, so for gradient-based training HDEPTH remains a hypothesis (measured κ ≈ 1.0-1.5);
  - `prenorm_adam_trained_alpha_half_sym`: the α = ½ trained theorem with HDEPTH / HORTH replaced by `PNMeas` and `BSym`;
  - `prenorm_trained_nonvacuous_history_half`: a nonzero deterministic Adam history (frozen gradient 1); the only nonzero witness of the `*_half_sym`
    theorems;
  - HDEPTH is additive (`PNHDepth`, P137 §5): k² E[1_E ms Σ_(l<j) db_l,P] ≤ κ k² Σ E[1_E ms db_l,P] + R, R ≥ 0, R = O(1); ratio witnesses
    via `PNHDepth.of_ratio`. `hdepth_of_flow` (`Proofs/TrainedDeep/{Sewing,Flow}.lean`, P137 (5), (8)) gives it with κ = 0 for ANY history
    with the α = ½ gains (`Gs`), reduced to the init maps' dyadic Hölder bound (7) (`InitHolder`) with a constant K of bounded twelfth
    moment (`PNInitHolder`); `prenorm_trained_half_flow` is the α = ½ trained theorem under it;
  - `prenorm_adam_trained_alpha_half_gauss` (`Proofs/TrainedDeep/{GaussShift,BallHolder,InitLaw,InitStep,InitHolderGauss,HorthGauss}.lean`):
    `PNInitHolder` from the blocks' joint iid Gaussian law (`pnInitHolder_of_blockLaw`, ε > 0, k² L, m/n, n (kf sd)² = O(1))
    and HORTH from the flip of each block's last init matrix on the joint init law (`horth_of_gauss`), so the α = ½
    trained theorem and HDEPTH (`PNHDepth`, κ = 0) hold for ANY Adam history, assuming only `PNBase0`, the joint
    Gaussian init law independent of the input (`PNJointInitLaw`) and measurability; exponents only (constant: see the claim).
    `prenorm_trained_nonvacuous_history_half_gauss` (`Witness7.lean`): a draw-dependent frozen-gradient history with no
    block's sign symmetry (`drawNet_not_bsym`);
- [x] New area `TrainedStack` (22 claims; `Proofs/TrainedStack/{Muon,CoreC,Witness,Gain,GainThm,WitnessGain,SubStack,SubWitness,PairStack,AttnOps,AttnSub,AttnQK,MlpSub,AttnNet,TfNet,TfGauss,TfWitness,HalfStack,HalfSym,HalfTf,HalfWitness}.lean`):
  - Muon: `muon_step_opbound`, `prenorm_muon_trained_alpha_one` (any matrices d), `prenorm_muon_trained_alpha_half_sym`,
    `prenorm_muon_trained_nonvacuous` (a nonzero frozen-gradient Muon history, `Witness.lean` `Hist.muon`); `gs_of_muon` supplies `Gs` from a Muon history;
  - learned norm gains, absorbed into the reading layer (`PNNet.absorb`): `prenorm_gain_adam_trained_alpha_one`,
    `prenorm_gain_adam_trained_alpha_half_sym`, `prenorm_gain_muon_trained` (a MIXED statement: Muon matrices + Adam
    gains), `prenorm_gain_trained_nonvacuous` (the Muon matrices of the mixed statement have the nonzero `Hist.muon` history). The
    statement bounds the ABSORBED model's own channels by the exponents of the gain-free table; the engine's gain
    graph's table dominates it entrywise (tested), strictly where the absorbed channel is 0 (ln / ln_f shared, W_a / act
    / W_out local), so it is an upper bound for the absorbed network, not for the gain network's own channels (todo
    P0.8.4);
  - the sublayer stack: `substack_stream_bound`, `substack_nonvacuous`. The depth recursion for arbitrary sublayers on T tokens (`Sub` / `substate`,
    norm the largest token mean square) from four pointwise bounds (output F, shared U0, local U1, prop-Lipschitz Λ);
  - the transformer: `attention_ops_global` (RMSNorm 1/√ε-Lipschitz, causal softmax ½-oscillation ℓ1), `attention_score_features` (identity
    and QK-norm), `attention_sublayer_bounds` (the shipped-op sublayer's four bounds, global, fixed head count, Λ in the prefix norm, exact
    telescope), `mlp_sublayer_bounds` (relu, gelu), `prenorm_transformer_trained_alpha_one` (the EXECUTED network: Gaussian init, AdamW, the
    engine's α = 1 scales for `deep_transformer(scale_heads=False)`; the trained stream within O(1) of the init stream, uniformly in width,
    depth and length, with constants exponential in the Lipschitz constants; envelopes from the operator-norm event, the decay
    product and Adam's bounded entries), `prenorm_transformer_hypotheses_satisfiable` (any gradients; no positive
    stream-displacement conclusion).
  - α = ½ (`HalfStack.lean`, `HalfSym.lean`, `HalfTf.lean`, `HalfWitness.lean`): `prenorm_transformer_alpha_half_trained`
    (AdamW: displacement from the prop channel's prefix bound and the own sums, both hypotheses),
    `prenorm_transformer_alpha_half_conditional_bound` (`TfWitness.netHalf`, branch multiplier N^-1/2; the displacement
    conclusion remains conditional on the own sums and prefix bound), `prenorm_transformer_alpha_half_reduction`
    (prefix bound from the init maps and remainders),
    `alpha_half_prefix_from_cross` (prefix bound from a Lipschitz and a cumulative cross bound; width-first),
    `prenorm_transformer_alpha_half_sym_prefix` (sign-symmetric histories: the init maps' cross terms vanish in
    expectation at a token), `alpha_half_certificate_depth` (λ_max(B) ≤ K/L forces L ≤ K T n / tr B).
- Still hypotheses or assumptions: HDEPTH for gradient-based histories; HPOS for t ≥ 1; the readout's forward claim (`hindO`, true at init, false for a
  readout trained through its own init weights); the model's channel decomposition, not the executed activations (second-order terms not bounded); the
  Muon learning-rate scales are the engine's (hypothesis `PNMuon` flat gains; checked numerically against the engine, not in Lean). Not done: attention
  with growing heads, the α = ½ transformer's prefix bound for gradient histories and its own sums, the transformer under Muon, mixed optimizers beyond Muon matrices + Adam gains, a nonzero
  Muon witness, the full-limit-object Θ(L^e) at training step 1.
- Checklist tick "Depth α on both sides": forward (done), one step (done, conditional on κ and D), trained α = 1 (done, Adam / Muon / gains), trained α = ½ (done
  for weight-independent histories, open for gradient-based ones), ε = 0 training (under HPOS), the trained transformer (fixed heads, α = 1;
  α = ½ given the prop channel's prefix bound and the own sums).
- Verification: a full `lake build` completes with no error; every theorem's axiom list is [propext, Classical.choice, Quot.sound].

T2 (attention):
- [x] The Gaussian attention witness (`claims/trained_attention.py`: `trained_attention_gaussian_witness`, `_chi_lower`, `_glin`, `_lower_event`;
  `Proofs/TrainedAttention/Gauss*.lean`, namespace `Rules.TrainedAttn.Gw`): V = H = T = 2, D = ⌈N⌉ + 1, six independent Gaussian arrays at the engine's
  scales, nonzero Adam history on every matrix and gain; every hypothesis of `rule_model_attn_hd_adam_trained_natural` proved (`Scales`, `Struct`, `AdamNet`,
  `GaussInit`, measurability, `BaseOnly` with the scores' / logits' CLT bounds from `glin`, `fZ` by Jensen with T = 2). The event's probability
  `P(E^c) ≤ 6 (9 e^-8)^d + 2 (e^(1/4)/√2)^d + 2^20 (V + d)/N²` → 0 is proved but vacuous at realistic widths (below ½ only for N of order 2^24). The round-5
  witness stays. Not covered: H or T growing, the 1/T value independence, a trajectory history, a tight constant.
- [x] Step-2 scores of the μP attention limit: the closed form (`attention_step2_closed_form`, `Step2.lean`) is tied to `attnMomStar`
  by `attention_step2_limit` / `attention_step2_limit_general`.
- [x] Adam's first update on a zero-limit gradient (`attention_adam_first_step`, `Proofs/AttentionLimit/AdamFirst.lean`): `adamDir b1 b2 eps g 1 = g_0/(|g_0| + eps)`,
  the sign regime (scale invariance, coherent gain sum |b_j| of a rank-one gradient) and the eps regime (≤ |g_0|/eps).
  Under `0 ≤ β₁ < 1`, `0 < β₂ < 1`, and supplied positive epsilon, `attention_adam_rank_s_outer`,
  `attention_adam_matrix_invariant`, `attention_adam_run_executed`, and `attention_adam_weights_rank_s` prove the
  finite-width matrix-action, recurrence, complete-history, and rank-S weight identities. The associated rank-S map is
  bounded and Lipschitz for positive epsilon. The attention network is an `AdamNet.Net` (`AttentionAdam/NetDefs.lean`);
  its executed run is the net's (`AsNet.toIR_run`). Consistent outer functions (`attention_adam_outer_consistent`) and
  the limit of outputs, scores, attention weights and attendBackP for every S, d, T, tokens (dependent included) and
  loss with Lipschitz ℓ' under `AsNet.Reg` only, embedding untrained (`attention_adam_limit`): the generic AdamNet
  limit compares the executed program with the frozen ideal program (inputs read the limit moments), moment-free and so with no rank hypothesis. The moment-reading ideal
  program is not rank stable: its step-1 W_O pivots of two positions are never both nonzero, in any order
  (`attention_adam_step1_pivot_vanishes`). Sign law: η⟨x_0, k_0⟩ f*_10 < 0, witnessed at every S
  (`attention_adam_step1_output_sign`). Row averages of every executed field, Q/K/V/A/Y/v and n·backward signals
  (`attention_adam_avg_limit`), and both under the iid network law (`attention_adam_network_law`, `attnLawD`).
  Caveats: ε > 0; degree-1 tests and moments.

T5 (LoRA and pretrained graphs; the two rule-level items are under Rule-level verification, above):
- [ ] Fixed-rank LoRA (`LoraOnset`): the assumed-gradient two-step recurrence, its onset steps and the Gaussian squared-norm pushforward are proved; the rest is in `docs/todo.md` (P0.4).

## L4 — task 54: two-matrix identity residual blocks (`claims/block_depth_two.py`)
- Initialization decorrelation (`gauss_corr_mean`, `gauss_corr_sq`) gives E[corr]=0 and
  E[corr²]=ms(u)ms(v)(1+c²)^(L−1)/n for every residual coefficient. Under c²L≤c₀² it is O(1/n);
  learning-rate prefactors remain explicit. T = 1 does not select α. `firstBlock_lazy_joint_ray` and
  `linear_loss_first_block_lazy` give vanishing first-block initialization `def:lazy` ratios for every α∈[½,1]
  at engine rates under their bounded-χ and joint-ray hypotheses. Nonvanishing χ is required only with
  probability →1. Thus `def:lazy` at initialization fails for every engine α, not just α=1.
- Proved in Lean: `secondSGD_depth_scale_separation` compares the SAME Gaussian n=L⁴ model, unit data, linear loss,
  c₀=2⁻³⁶ and base learning rate 2³⁶. After two actual coordinate-gradient steps, gap/|true global first-order
  term| →0 in probability at α=½ (|denominator| ≥2⁻¹⁴c₀²η₀ w.h.p., `half_secondSGD_linear_quartic_ray`),
  and lies in [1/13107200, 2²⁴/3] w.h.p. at α=1 (|denominator| ≥(3/2⁷)c₀²η₀); no finite-depth rate.
  The α=½ absolute-gap theorem also covers general bounded-slope differentiable losses and joint rays
  (`half_secondSGD_probability_joint`); trained bounds follow from initialization, without fresh independence.
- At α=1, `one_secondSGD_local_gaussian_nonvanishing` proves every block pair's actual local derivative nonzero and
  Taylor ratio≥1/204800 with probability →1 on n=L² at the same constants. These are asymptotic existence results
  with conservative small residual/large learning-rate bases and width bounds, not practical finite-size guarantees.
- `gauss_sgd_corr_mean`, for fixed linear loss χz and a=ηc, gives the actual learned mean as
  −2aχ ms(u)ms(v)(1+c²)^(L−1) plus the expected three changed-prefix/adjoint correction terms.
  `gauss_sgd_corr_mean_negative_quartic_ray` bounds the recomputed mean by −1/128 uniformly over layers
  eventually on n=L⁴; its magnitude is eventually ≤6401. Explicit polynomial moments and Gaussian
  tails control rare large matrices. No posttraining independence or integrability rate is assumed.
- `gaussian_firstBlock_relative_witness`: n=L=1024, c₀=1/128, base rate1, linear loss and unit data; with ≥99%
  probability, the first-block-only |derivative|≥2⁻³⁰ and |remainder|<10% of it. Other blocks stay fixed. The old
  absolute 0.1 bounds are not relative-error witnesses. `actualSGD_eq_trained` and GenX bridges identify execution;
  the blockwise comparator retains cross-block interactions, unlike the global Taylor expansion.
- Open: broader α=1 base constants/losses and efficient finite-width bounds; the sharp α=½ learned-mean rate;
  T≥3, trained Θ stability, nonlinear activation remainders, and uniform loss-surface/optimum control for transfer.
  Initialization energy stability remains an expectation statement. Attribution: `docs/papers/completep.md` §§5–6;
  `docs/papers/tp6.md` §5.4 is an informal block-depth argument.

## L4 — task 45 (2026-10-31): the joint width–depth ray (`claims/depth_ray.py`; `Proofs/DepthRay/*.lean`)
End goal: for the pre-norm stack under SGD and Adam at the engine's exponents, n, L → ∞ jointly, the T-step trajectory
has a limit, each block's update moves the stream by Θ(1/L) and the depth sum is Θ(1), at α = 1 and ½. Each item is
finite-width and uniform in n and L unless it says otherwise. The α = 1 trained items certify exponents only: their
constants are exponential in the Lipschitz constants (in 1/ε for AdamW) and not numerically useful.
- [x] Engine tie: `depth_ray_sgd_exponents` (residual L^-α, hidden SGD lr L^(2α-1), tested against `derive_for`).
- [x] α = 1, SGD, T steps, executed single-matrix stack with coupled decay: stream displacement and output O(1), each
  block's own update O(1/L) at its output and at x_L, depth sum O(1) (`prenorm_sgd_t_steps_alpha_one_rho`: the
  norm's divisor ≥ ρ along training under an explicit lr + decay threshold, ≈ 5·10⁻¹¹/T at R̄ = 5). The
  hypothesis Σ_l‖W_l/√n‖ ≤ R̄L (R̄ = 5 or more) holds with probability independent of L (`avg_opnorm_event`): no n–L
  relation.
- [x] α = 1, Adam: the executed two-matrix `prenorm_mlp_stack` under AdamW: displacement O(1), each block's own update
  O(1/L) (measured at the init stream; its increment of the displacement is the trained-stream quantity), depth
  sum O(1) (`prenorm_mlp_trained_alpha_one`, scales read from `Rules.PreNorm.ops`); constants per family of
  histories; power-law rays (n, L powers of one parameter) with failure probability L·2(9e^-8)^(n+m), small when
  log L = o(n).
- [x] α = 1, step 1, lower bounds: Θ(1/L) per block and an aligned Θ(1) depth sum given the backward alignment θ
  (`prenorm_one_step_lower_alpha_one`); θ is discharged only for c₀R̄B_d|γ|/ρ < log 2 (`_small`).
- [x] α = 1, limit at init: x_l⁰ → u uniformly in l on every ray, L → ∞ suffices (`netX_init_limit_ray`; the engine's
  `prop` entry L^-1/2 at trajectory level).
- [x] α = 1, the one-step trained limit: the backward leave-one-out bound in L², (C/L)² uniformly in n
  (`backward_leave_one_out`); one SGD step of the executed stack is within O(L^-1/2) in RMS of its zero-init-branch
  network, an exact Euler scheme (1−ω)u + β_l v, uniformly in n (`trained_limit_one_step_alpha_one`); the scheme
  tracks its ODE at C/L and its coefficient obeys a width LLN at 1/√n (`zero_branch_ode_alpha_one`). On the event that
  every block has ‖W_k/√n‖ ≤ R; single input; ε > 0; exponents only (constants double-exponential in |γ|/√ε and R).
  The joint limit: at Gaussian init the one-step output converges in probability to (1 − ω)(β*(1) − η_v ℓ'(0)), β* the
  limit ODE's solution, along every ray with L·qⁿ → 0, i.e. log L = O(n) (n = L, n = L²; not fixed n)
  (`trained_limit_joint_ray_alpha_one`; the event fails with probability ≤ L·qⁿ, q < 1 from operator-norm level 4.27);
  for act = id the limit strictly depends on the hidden-block lr (`trained_limit_joint_ray_nondegenerate`). T ≥ 2: open.
- [x] α = ½, init: ms(x_l) → q(l/L), q' = c₀²q/(2(q+ε)), for the engine's two-matrix relu block with a bound
  independent of L, so n, L → ∞ in any order (`two_matrix_joint_ray`; mean square, square blocks; resolving the
  ODE's excursion c₀²/2 to δ = 0.1 needs n ≈ 10⁵); the stream keeps its embedding scale on every ray
  (`stream_min_ms`).
- [x] α = ½, init backward: the executed `netDk` is O(1) uniformly in depth on rays with log L = O(n)
  (`init_backward_alpha_half`: Gaussian MGF, Fubini over causal blocks, a ½-net); discharges the BACK hypothesis
  of `oneStep_incoherent` at init.
- [x] The depth-coherence policy as a predicate: `PrefixSlack` (additive slack, α-uniform); under it the stream is
  bounded (`substack_slack`), ReLU remainders enter additively (`prefix_split_add`), and at α = 1 it gives the
  engine's `prop` entry L^-1/2 (`prefix_slack_one`). Its martingale routes: `prefix_l2` (L²), `prefix_max_slack`
  (Doob).
- [x] α = ½, one step, linear blocks: the prop channel's prefix sums obey the L² prefix bound with constant
  e^(3c₀²)c₀²(5 + 3c₀²)/L, uniform in n and L (`prefix_linear_one_step_alpha_half`: one input, first order in the rates,
  Gaussian readout; proof by a matrix recursion for the prefix sum, isotropy and sign-flip orthogonality).
- [ ] α = ½, gradient histories in general: `PrefixSlack` for nonlinear blocks, several inputs, T ≥ 2 and finite
  rates (the one-step independence structure breaks at T ≥ 2); the trained weighted-insertion lemma. No counterexample
  (findings 2026-10-31).
- [x] Normalised (nGPT) streams, α = 1: transport linear in the base lr λ, C·λ on the final stream and O(λ/L) per
  block at the init stream, embedding frozen (`ngpt_mlp_transport`), under a small-lr condition and a branch lower
  bound at the init states; the latter holds at a Gaussian init with probability ≥ 1 − L(2e^(−n/8) + (81e^(−8))^n)
  (`ngpt_mlp_transport_init`; square blocks, the rectangular case needs a rectangular operator-norm tail).
  Exponents only: C ≈ 2·10³ at the init constants, so the small-lr condition admits only tiny λ. α = ½: open
  (projected init products, a coherent perturbation budget).


## Rules and limits — wave 2, T9 (2026-10-04): the propagation split, tied residuals, copy sums (`claims/trained_rules.py`, `Rules/`)
Lean: only propext / Classical.choice / Quot.sound; `lake build` of the T9 branch completed with no `sorry`.
- [x] The propagation split (`propagation_split`, `Proofs/TrainedRules/Split.lean`, `SplitWitness.lean`; the rest in `Proofs/TrainedRules/` and `Proofs/RuleCheck/`): finite width, any p x m Gaussian Z, a change b + e with b ANY dependence on Z and e independent of Z:
  E[1_E ms(k Z (b + e))] <= 128 k^2 (m + m^2/p) E ms(b) + 2 k^2 m E ms(e) on the operator-norm event E, whose probability is >= 1 - (9 e^-8)^(m+p). `propagation_split_scaling`: within the constant 130 of the max of the coherent and CLT terms (share <= 0).
  `propagation_split_nonvacuous`: a witness b = k Z^T 1, e Gaussian, both nonzero, Z not independent of b. `trained_propagation_gain`: the model's `propagationGain fi fo s` >= fi/2, >= fi - fo/2 + t when s = some t, >= fi/2 + t for t <= 0 (checked by `Propagation`), = fi/2 for no share.
  The node theorem `nodeHyp_linear_split` (`nodeHyp_linear_trained` with the split in place of the operator-norm bound on the whole change; share 0, B = dx, Ee = 0 is that theorem), `EQ_linRV_split_le`, `upper_split_gain`. The rule model's `propagationGain` takes the share; the differential test covers it (`pr` / `prd` keys, a share grid on `propagation_gain` queries, `weak_shares` and `init_grads` assumption sets, `two_heads` on the graph grid; 216 grid queries).
- [x] Z-dot structure (`propagation_zdot`, `Blocks/RectZdot/Coef.lean`, `Gain.lean`): the fixed-ratio limit case of `propagation_split`'s coherent term. For any block program, the innovation's built part is its class-filtered projection on the opposite uses' Gaussians; ms_out(Z-dot of the innovation) <= kappa^2 n_in (n_in / n_out) ms_in(built part) (attained by `rect_zdot_witness`, `rect_zdot_witness_tr`); zero for a residual independent of those Gaussians (GIA). Read by no rule: at a fixed ratio the coherent term never exceeds the CLT term.
- [x] The lower side and node instances (`SplitTight.lean`, `SplitNode.lean`, `SplitNodeB.lean`): `propagation_split_tight` (the gain is attained by b = k W^T v: E sum z^2 >= k^2 s^2 ((m + p - 1) E|b|^2 + p E|e|^2), from `transpose_reuse_mixed` and s^4 <= mu4);
  `node_split_has_instances` (`nodeHyp_linear_split` on a concrete layer at the share N^-1/2: fan-in ceil(N) + 1, fan-out 1, Gaussian row of W0, nonzero independent input change truncated to the operator-norm event, B = 0, zero own update);
  `node_split_has_instances_built` (the same layer with the input change the truncation of B + Ee, B_j = N^-1/2 Z_j built through W0^T and nonzero, Ee independent Gaussians, `hshare` with qs = 2 N^-1).
- [x] Untied residual writes at init (`Proofs/Core/DepthFlips.lean`): `DepthTie.decide_flips` derives the residual
  claims' `Flips` on the unrolled block from the core decision, the scheduled graph and valued terms, and single-copy
  sign symmetry with buffers and other data fixed. This does not decide the trained change channels.
- [x] Tied residuals and copy sums (`Proofs/RuleCheck/ForwardTied.lean`, `Lower.lean`): the rule model's `depthTied`, `copyCommon`, `copyCommonAt` (the generated `copyCommon` flag), the `residualTied` constructors of `FwdHyp` / `LowHyp`, `chHow` over the op; `forward_residual_tied_sound` (with the requirements the rule records,
  E[out^2] <= K (x0^2 + L^2 k^2 s^2) has the stream's scale: the coherent worst case, Cauchy-Schwarz K = 2 for ANY branch correlation), `forward_residual_tied_lower`, `backward_expand_sound` (the picked term by `copyCommonAt`); the differential test's `dt` / `cc` keys (graphs `deep_tied`, `deep_tied_modern`, `copy_sum_trainable`, `copy_sum_frozen`, with a wiring-bug test for each).
- Not covered: the share's derivation (`provenance.derive_propagation`, an engine computation whose injected sweep is not in the Lean sweep model); the built part of a TRAINED network's change (its size enters as the hypothesis `hshare`);
  a node instance with a nontrivial training history of the layer's own update; Gaussian entries (the operator-norm tail); the tie derivation and `copy_common` (engine computations; the model reads the resolved assumptions `depthTied` / `copyCommon`); the tied weight's gradient gain `solve._tied_gradient_gains` (a parameter-gradient rule outside the rule model);
  the delta of a tied residual is covered per op and per channel (`chHow`), not a tied instance of the whole-graph theorems.
Statement review (what each says; tied to the shipped code by; what it does not say):
- `propagation_split`: the finite-width bound for any b in L^2 and e in L^2 independent of Z on `OpEv Z`, plus the probability of its complement; tied to `Ops.linear` and `Ops.meanSquare`, its exponent terms are what `rules.propagation_gain` reads (`PROPAGATION_SPLIT.exponent`, checked by `test_claims_trained_rules`). Does not say: the size of b (a hypothesis), that a trained network's change splits this way, non-Gaussian entries.
- `propagation_split_scaling` is a fixed-N statement within 130 of the two terms, share <= 0; `propagation_split_nonvacuous` gives a real space (`SIdx`, iid Gaussian coordinates) but not a witness at a share < 0 inside a network (that is the node instances).
- `propagation_split_tight`: v is fixed and independent of W (the gradient-independence approximation of `transpose_reuse_mixed`), not a trained network's built part; s^4 <= mu4 holds for any law.
- `node_split_has_instances(_built)`: the hypotheses of `nodeHyp_linear_split` are met by a concrete layer; both have a trivial history of the layer's own update, and the built part is the canonical one (N^-1/2 of the row of W0), with the instance's constant qs = 2 N^-1 rather than the model's share exactly (the theorem needs only qs <= C N^-1).
- `forward_residual_tied_sound`: the identity E[out^2] <= K(...) is a hypothesis (Cauchy-Schwarz gives it); that the layers' inputs are near-identical is not claimed (that is why the aligned reading is chosen and stated).
- `trained_propagation_gain`: about the model's `propagationGain` (differentially tested against `rules.propagation_gain`); it does not say which share s is right for a use.

## Averaged value changes (2026-10-30, `Proofs/RuleCheck/Delta3.lean`)
- [x] `averagedProductDelta_sound` / `delta_attend_sound`: the rule is sound for any list of weight changes (pool's
  `moved.map some` included; the pool op itself has no per-op delta theorem) when the averaged values' change is
  bounded at one of the value-change gains (the β reading: a hypothesis, stated as `VALUE_CHANGE_COHERENCE`, not
  proved). The alignment's reading is the special case (`valueChangeGains_dominates`), used by the concrete
  attention proofs.

## L4 — wave 2, T10 (2026-10-04/05): the master theorem with dimension classes and per-head blocks (`claims/blocks.py`; `Proofs/Blocks.lean`, `Proofs/Blocks/*.lean`)
New area `Blocks` (44 claims with task 33; `Generated` / `Axioms/Blocks.lean`; tests `tests/test_claims_blocks.py`); axioms propext / Classical.choice / Quot.sound only. A block program has width m and a fixed natural block size per vector; matrices are dense (m dO) x (m dI); nonlinearities act per block. Thus its class rays have exact fixed rational ratios; dimension-class programs at sizes d_c m + o(m) (Lipschitz φ), and at real ratios for bounded Lipschitz φ and f, transfer to it (`RectZdot/Ray*.lean`, below).
- [x] Block programs and the exact embedding into the square NETSOR-transpose-plus program (`block_embedding_exact`, `Blocks/Defs.lean`, `Embed.lean`).
- Proved in Lean (lemmas, no credit change): `AdamTile.Rect.run_eq`, `exec_eq` tile dense fixed-ratio uses,
  transposes and weight VJPs into AdamNet with identical Adam states; `seed_law` gives joint iid initialization.
  `flat_limit` gives the trained product mean-square limit for WF, Poly programs. Open: check the traced
  rows and gradient factors against this IR, including the trainer's schedule and decay.
- [x] Exact resampling law, master theorem, moments, moment-free master theorem (`block_resample_law`, `block_master_theorem`, `block_moments`, `block_master_free`; `PL.lean`, `Meas.lean`, `Law.lean`, `Block.lean`).
- [x] Square case as the block-size-1 corollary (`block_square_case`, `Square.lean`); Stein form (`block_zdot_stein`); the ratio-correct Z-dot witness, expansion d (`block_zdot_ratio`, `Witness.lean`).
- [x] Class-level Z-dot: exact adjoint identity for any block program and equality of its two block-limit expressions; for the special `dI = 1`, `dO = d` activation-expansion family, the closed form d E[act'] and tie to `transpose_reuse_mean` (`block_class_zdot`, `block_class_zdot_expansion`; `ClassZdot.lean`, `ClassExp.lean`). The general closed form is `block_rect_zdot` (below).
- [x] (task 33) The rectangular-class Z-dot (`block_rect_zdot`, `block_rect_zdot_witness`, `propagation_zdot`; `Blocks/RectZdot/*.lean`): the block coefficient is the class-filtered Gaussian projection coefficient (`rect_zdot_coef`); under class pivots, the class-normalised Gram-Schmidt recursion (`rect_zdot_class`, `rect_class_gs`); rho-weighted Bessel, gain, GIA. Four witnesses: constant input, channel profile (1, 2), two opposite uses, a transposed use.
- [x] (task 33) Class sizes (`block_ray_witness`, `block_ray_transfer`; `RectZdot/Ray*.lean`): class programs (`CSpec`) at sizes d_c m + o(m) with Lipschitz φ converge to the block limit (`class_ray_transfer`); at real ratios for bounded Lipschitz φ and f (`class_ray_transfer_real`; no witness with nonzero L inside its hypotheses yet, todo P0.7.2 item 4). Witnesses, limit rho_O / rho_I, for any sizes with n_O/n_I → ρ ∈ (0, ∞) (proportional growth, irrational ρ included); rays where fans grow at different rates are not covered (`rect_ray_witness`, `class_ray_witness`, `class_ray_witness_block`).
- [x] Per-head attention (MHA, GQA), its backward pass, MoE experts as block programs (`block_attention_heads`, `block_attention_backward`, `block_moe_experts`; `PLx.lean`, `Attention.lean`, `Heads.lean`, `Backward.lean`, `Moe.lean`); the nondegenerate attention witness (`block_attention_witness`, `Iid.lean`, `AttnWitness.lean`).
- [x] Multi-query attention: conditional LLN, random limit, no deterministic limit (`block_mqa_conditional_limit`, `CondLLN.lean`, `FixedKV.lean`); MQA with G key heads (`block_mqa_key_groups`, `MqaG.lean`); GQA witnesses for any group size (`block_gqa_witness`, `block_gqa_groups`, `GqaWit.lean`, `GqaG.lean`).
- [x] Trained fixed-head_dim limit: statistics that read moments (`block_master_stat`, `Stat.lean`), the moment-free training base program, the state recursion, the nondegenerate witness (`block_train_limit`, `block_train_witness`; `Train.lean`, `TrainWit.lean`); executed-run equality (`block_train_exec`, `TrainExec.lean`), gradient correctness of the executed SGD steps (`block_train_grad`, `HeadGrad.lean`, `TrainGrad.lean`), one step with every parameter trained (`block_train_all_one`, `TrainAll.lean`, `TrainAllExec.lean`), witness with computed limit loss gradient and moving attention weights (`TrainWit2.lean`).
- [x] Random-stream attention: S = 2 (`block_random_stream`, `RandStream.lean`); any S, any (also singular) kernel, values (`block_random_stream_general`, `block_random_kernel`; `GaussRows.lean`, `CondGauss.lean`, `RandGen.lean`); the output projection with Levy continuity of Gaussians (`block_random_out`, `RandOut.lean`).
- [x] MoE softmax gates over a fixed number of experts per block and moment-normalised gates (`block_moe_group_softmax`, `block_moe_normalised_gate`; `MoeGroup.lean`).
- [x] Piecewise block nonlinearities and top-k MoE: the piecewise master theorem lifted through the block embedding with a block-level no-atom hypothesis (`block_master_piecewise`, `PwBlock.lean`); single-use programs (rank stable, diagonal limit row map, no ties; `block_single_use`, `SingleUse.lean`); top-k selection and gates as piecewise expressions (`block_topk_gates`, `TopK.lean`); the top-k MoE layer with every hypothesis discharged and its witness (`block_moe_topk`, `block_moe_topk_witness`, `MoeTopK.lean`); the shared router (`block_moe_shared_router`, `MoeShared.lean`); the growing-expert witness (`block_moe_expert_witness`, `MoeWit.lean`); piecewise statistics with moment-dependent kinks (`block_master_stat_piecewise`, `StatPw.lean`).
- [x] One SGD step of the top-k MoE layer: block-local limit with the step-1 no-tie lemma proved (`block_moe_train_step`, `TopKExpr.lean`, `MoeTrain.lean`, `MoeTrainTie.lean`), executed-run equality and executed limits (`block_moe_train_exec`, `MoeTrainExec.lean`), gradient correctness at tie-free weights and almost surely (`block_moe_train_grad`, `MoeTrainGrad.lean`, `MoeTrainAE.lean`).
- [ ] Next (todo P0.7.2): T >= 2 steps with a trained stream / readout (rank stability of the training program, or a hypercontractive L^p bound for W delta), MoE training beyond one step and a trained MoE witness, top-k over a growing number of experts, a class-level recursion for general block nonlinearities (scalar CDC case below), unbounded random-stream statistics, class programs at real ratios with unbounded nonlinearities.
Statement review (executed = the dense network run with `Ops.linear` / `Ops.linearT` / `Ops.contract` / `Ops.causalSoftmax` / ..., Gaussian weights at init; embedded = the square program of `Programs.GenX`):
- Identities (`block_embedding_exact`, `block_train_exec`, `block_train_grad`, `block_class_zdot`, `block_moe_train_exec`): hold at every width and weight value; they are not limit statements. `block_train_exec`: the executed network is a frozen-stream, readout r = 1, SGD lr eta n run on Q, K, V, O (muP gauge). `block_moe_train_exec` is the step with the selection held fixed in the backward, as torch's autograd; `block_moe_train_grad` is a directional (Gateaux) derivative at tie-free weights with act differentiable at the pre-activations, almost surely, at the initial weights only.
- Limit statements (`block_master_theorem`, `block_master_free`, `block_moments`, `block_attention_heads`, `block_attention_backward`, `block_train_limit`, `block_train_all_one`, the random-stream and MoE theorems): convergence in probability for Gaussian weights, no rate (the block master theorem and moments also a.s. with bad events in any rate ideal: `block_master_rate`). Hypotheses that can fail: BlockPL (division by a moment, top-k and discontinuities need the piecewise route); rank stability of the embedded program with moments (vacuous without zero pivots, implied without moment-dependent inputs); `block_master_free` needs inputs that do not read moments; the limit is defined through the embedded row map, not a class-level recursion; the init theorems say nothing about the weights after training. `block_train_all_one` needs distinct tokens and exactly one step; `block_train_limit` freezes the stream and readout.
- Witnesses (`block_zdot_ratio`, `block_attention_witness`, `block_mqa_conditional_limit`, `block_gqa_*`, `block_train_witness`, `block_moe_*_witness`): the Z-dot witness has a nonzero limit d with Chebyshev bound 2d/(eps^2 m), nontrivial from m ~ 2d/eps^2; the attention witnesses use deterministic orthogonal inputs and two positions (the stream is not random there), tau != 0 (exactly 0 at tau = 0), and rows exactly iid at every m; the MQA witness shows the limit is random (continuous conditional limit, 0 at K = 0, positive at K_0 = e_0); the trained witness has probe points with explicit nonzero values; the top-k witness shows a strict (0, 1) frequency, the exact value k/N is numerical only; no Lean witness exists for the all-trained program, for the trained MoE statistics (f1's limit is 0.17 numerically) or for the shared router's d -> infinity regime.
- Prose limits: `block_attention_backward` has no separate computation that its own Z-dot contribution is nonzero (nondegeneracy by the general theorem plus Monte Carlo: the gradient energy's spread shrinks like 1/sqrt(m), 0.79 -> 0.086 for m = 8 -> 512); `block_moe_experts` and `block_moe_group_softmax` have Monte Carlo evidence only for a nonzero limit; `block_moe_train_step` needs an activation with a Lebesgue-null zero set; GQA witnesses read the key matrix as a submatrix of a square W_K and cover two-head statistics; MQA is bounded statistics and contiguous equal groups, with the spread Var(h)/G tested not proved; `block_random_*` are bounded statistics with `K_o` a master-theorem moment, not a closed form; test functions of two different block positions are not block statistics.

### Packed feature coordinates in the verified core

`Core/NetsorTermCompile` requires one total row width B·m. The digit table checks positive declared
radices by exact division, the remaining growing bases, and the same feature indices on every
wire. Distinct undeclared widths or unresolved fixed digits refuse. A common symbolic growing
base may stand for m. `compile_layout` constructs simultaneous layouts for the accepted program
at every m > 0 and proves its forward rows, readout and summed input VJPs. This uses the trusted
valued terms, dimensions and init laws, one example and one position. Only emitted certificates
for compiled matrix programs request the Gaussian premise; the plain derivation does not. This
is the square master theorem, not a result for unequal widths or within-block reductions.

### VarDim (task 56; `claims/vardim.py`)
- **Proved in Lean:** `Blocks.CDC.netsor_master_vardim_commensurate` for scalar `JointPL` maps and moment-free inputs:
  the actual dense class averages converge in probability to test expectations under `canonicalClassRow`. `blockZ_eq_canonicalRow`
  identifies the embedded law's Gaussian-plus-adjoint-regression representation. The correction lies in the earlier
  opposite-input span and satisfies `E[X_i dot_k] = (inD/outD) E[hat_i X_k]` for source-normalized inputs;
  proportional Grams prove compatibility at zero pivots, and the correction function is unique. This is TP3's
  covariance/Gram–Schmidt characterization; an independent recursive evaluator and an explicit Moore–Penrose API
  are not constructed. `_univ` gives the same law for class (a), with scalar `PolySmooth` and every entry moment finite.
  `netsor_plus_master_vardim_commensurate` allows moment feedback under the original embedded rank-stability
  condition: `blockZ_frozen` transports the characterization through the program's own computed limit moments.
  `limitMoment_eq_classLimit` proves their scalar expectation recurrence. `netsor_master_square_of_vardim` and
  `netsor_plus_master_square_of_vardim` derive the unit-size CDC case; covariance and regression factors become 1.
- **Proved in Lean:** coordinatewise `Blocks.CDC.Spec`, dimensions `m * size(c)` with fixed positive natural sizes;
  exact dense execution and class permutation symmetry. `classRows_master_stable` gives every pseudo-Lipschitz
  class average under scalar `JointPL` and embedded rank stability; `classRows_master` discharges rank stability for
  moment-free inputs. `classZ_iid_stable` is a literal product-law identity; `classLimit_factorization_all_stable`
  covers product tests of every degree. The four squared forward channels have mean 1, second moment 3 and product
  expectation 1 (`fourFactor_nonconstant`, `fourExpansion_factorization`).
- **Proved in Lean:** `hasGaussianLaw_blockHat` and `integral_blockHat` give centered jointly Gaussian hats.
  For moment-free `JointPL` programs, `blockHat_kernel_canonical` gives their input Gram `E[XY]` under the same `canonicalClassRow` law as the master,
  with forward factor 1 and transpose factor `size(target)/size(source)`, including singular Grams and arbitrary reuse.
  Scalar input tests include instruction scales. TP3 §2.7 keeps entry variance `σ²/m` for the original matrix and its transpose;
  with transposed fan-in `n`, this is `σ_transpose²/n` where `σ_transpose² = (n/m)σ²`.
- **Proved in Lean:** `Backprop.master_forward_executed` and `Backprop.master_executed` specialize the new CDC master
  to the `m → d*m → m` ReLU MLP, then reuse the down matrix transposed on the output cotangent 1. Forward energy
  tends to 1/2 and the cotangent at the ReLU output has energy 1/d. At d=4 the stored up/down ratios are 4 and 1/4;
  original fan-in normalization gives backward energy 1/4. `Backprop.Stacked` transfers both limits to m broadcast
  heads of fixed positive head dimension by exact execution identities. The derivative of loss=sum(output) with
  respect to the ReLU output is proved; this is the down-projection backward pass at initialization.
- **Proved in Lean:** `expansion_canonicalDot` computes the nonzero correction `Ż=d·X=d`; centered hats and the new
  master give output mean d (`expansion_canonical_master`). `MomentWitness` uses actual empirical mean-square μ in
  `(1+μ)*u`, proves non-`MomentFree` input and original rank stability from distinct single-use matrices, and proves
  feedback already at width one cannot be replaced by a fixed scalar. Its NETSOR+ output energy tends to 4 (`plus_master_energy`).
  `siluExpansion_rademacher_master` uses shipped `Ops.silu`, proved nonlinear and `PolySmooth`, in a forward–SiLU–transpose
  program; the new universality master gives mean d/2 under Rademacher entries. All witness hypotheses are discharged.
- **Proved in Lean:** `RectangularTranspose.mean_tendsto` covers arbitrary positive dimension sequences with
  `m → ∞`, `n/m → ρ`, even `ρ = 0`, for the two-use network `WᵀW1/m`; its mean tends to ρ with centered MSE `2n/m²`.
- **Numerical evidence:** `tests/test_claims_vardim.py` uses `Graph → derive_for → parameterize → GraphModel/LimitModel`,
  checking emitted fan-in exponents, `GrownMatrix.gauss.rho`, dense/stacked forward energy 1/2 and actual tape/autograd
  cotangent energy 1/d. It also checks shipped SiLU on the Rademacher witness.
  These Python comparisons are not a Lean proof of the TP calculator. Initialization only; no trained-limit claim.
- **Proved in Lean:** `VardimReal.netsor_master_vardim_real_deg1_test` (claim `cdc_master_real_ratios`): for an engine
  program (`VardimReal.execute`, no external inputs) whose first T inputs ignore the moments, with σφ(0,·) ℓ¹-Lipschitz
  and ψ pseudo-Lipschitz of degree 1 (sup norm; e.g. the energy x², `_energy`, and x_j x_l, `_cross`), every width
  sequence with `n_c(m)/m → ρ_c > 0` has its class average of ψ converge in probability to E ψ(Z_ρ) (`Spec.realLimit`,
  the real-ratio recursion of `RealRecursion`: hat covariance t_B E[XX'], correction γ_B⁻¹C⁺b). Route:
  `real_ratio_limit_exists` (limit of the commensurate limits at rational profiles, via `VardimReal.Bridge`; the
  pad/crop coupling bounds the degree-1 test by deterministic energies on the operator event, and exchangeable deletion
  gives E[error·1_G] = O(√δ)); `RealBridge` (each commensurate limit is the recursion at its profile s_j/D_j, no rank
  condition); `VardimPL.LawStability` (ρ ↦ E ψ(Z_ρ) continuous for pseudo-Lipschitz programs and tests, singular
  covariances included: rows L²-continuous under dominated couplings, `L2Tendsto.comp_pl` for the test); shared layers
  `RealRecursionLaw`, `RealRecursionStep`, `RealRowLip`.
- **Proved in Lean:** `VardimReal.netsor_plus_master_vardim_real_feedback_pl` (claim `cdc_plus_master_real_ratios`,
  `VardimPL/PlusMaster`; P71 Thm 1): causal scalar moments with jointly pseudo-Lipschitz feedback of any degree
  (`FeedbackPLProgram`), PL tests of any degree, prob. and every Lʳ, no rank hypothesis. The executed program and the
  program frozen at α (`Spec.freeze`, `Spec.alpha`) agree asymptotically (`executed_frozen_gap_tendsto`, P71 Prop 12):
  transfer bound `rowGap_sq_le` (Lemma 11) against budgets tight by Prop 9, operator norm for matrices, Cauchy–Schwarz
  for higher orders. The ℓ¹ class `FeedbackProgram` is in it (`FeedbackProgram.toPL`), with its members (1+μ)u,
  RMSNorm/LayerNorm with ε > 0, u², (u-μ)², Σu². Witness `moment_feedback_real_ratio_instance` (`feedbackSpec`, moment
  map Σu⁴ of degree 3 and no lower, `feedbackSpec_not_degree_two`; every positive ratio): μ_1 → 3 tanh⁴ 1, energy of
  Z_2 → 9 (ρ_true/ρ_false) tanh⁸ 1, fourth moment in Lʳ; (√2, 1) and (1, 1) differ (`moment_feedback_ratio_sensitive`).
- **Proved in Lean:** `VardimReal.netsor_master_vardim_real_pl` (claim `netsor_master_vardim_real_pl`, with
  `vardim_pl_law_stability`, `truncation_l1`, `pl_master_witnesses`, on `uniform_moments_pl`): moment-free programs with
  pseudo-Lipschitz φ of any degree (SiLU(a)b, GELU(a)b, W-transpose reuse) and pseudo-Lipschitz tests of any degree,
  real ratios, in probability and every Lʳ (r ∈ ℕ≥1), continuity in ρ. Route: clip at K (ℓ¹-Lipschitz, degree-1 test),
  L¹ error Ctr/K from the uniform moments and `ClipMom.FeedbackCase.mean_gap`, then law stability and ε/3.
  Eventually bounded 2r-th moments give Lʳ convergence (p7c (9.8)). Witnesses `swiglu_real_pl_instance`,
  `geglu_real_pl_instance` at (√2, 1).
- **Proved in Lean:** ε-free RMSNorm / LayerNorm in probability under local PL at a fixed ratio (see G9).
- **Initial arrays:** `GaussianInputs.forward_rate` and `GaussianInputs.as_of_summable` cover moment-free forward
  programs with Gaussian initial rows. Initial arrays with feedback or transposes remain open.
- **Open:** forward layered Stiefel programs need a rectangular Gaussian–Stiefel coupling; transpose reuse needs a
  separate limiting law (the square Haar/Gaussian counterexample already applies). Growing/shrinking aspect ratios
  need uniform-in-ratio moment bounds; the two-use theorem and broadcast stack above are individual instances.

## Tensor Programs limit calculator (wave 2, T12)
TP sum and Frobenius exponents read `SUM_OF_MEAN_PLUS_NOISE`; Gaussian fan-in reads
`MLP_GAUSSIAN_PROCESS_LIMIT`. Consumer perturbation tests and remaining unbridged rules are listed beside the bridge.
Primitive values remain numerical checks (`tests/test_tp_primitives.py`, `test_tp_parity.py`). Statements still worth proving:
- the top-k limit (lexicographic order of the score series);
- the odd / even backward sum (`Tape._summed`: base x mean for an even order, sqrt(n) x rms for an odd one; the LLN case is `BROADCAST_BACKWARD_SUM`);
- the self-normalised bound behind `nulltest.threshold` (P(|sum| >= t sqrt(sum of squares)) <= 2 exp(-t^2/2) for symmetric independent terms; the epoch spending: levels alpha / 2^(k+1) sum to alpha);
- the SGD peak rule (a gradient-linear step is bounded by the largest gradient over the run; the init-scale gradient of a normaliser's input exceeds the trained one by the ratio of the activation scales);
- class A's first-block fact is a finite identity: for identical copies x_s = x and a mix feeding a norm (g . y = 0 for y = mix / |mix|), (sum_s A_s) <g, x> = 0, and a doubly-stochastic mixing of identical streams does not depend on the mixing; the engine derives it structurally (`onset.block_null`, `Primitive.invariance`), so it could join the `mix` / `hyper_residual` claims;
- the attention-probability dropout rule composes `DROPOUT_NOISE`, the attend's sum over keys and `SPREAD_ATTENTION`; its exact finite-size identity (variance rho^2 sum_k p_k^2 |v_k|^2) is a one-line claim for `claims/elementwise.py`;
- `Gain.run` aligned by dim (`primitives/gain.aligned`): `Ops.gainMul` states x_i * w_i elementwise, which the aligned layout realises; `primcheck` could include a leading-dim gain case.

## The sign step's arcsine law and the routed count (`claims/sign_laws.py`, `claims/routed_count.py`; P78, P117)
Cited, read by none (research areas):
- [x] `sign_product_arcsine`: E[sign X sign Y] = (2/pi) arcsin rho and P(X > 0, Y > 0) = 1/4 + arcsin(rho) / (2 pi),
  the map `calculus.Elementwise.correlation_map` returns for an undamped sign step.
- [x] `routed_count_bounds`: k sum |a_e|^2 - |sum a_e|^2 = sum_(e<f) |a_e - a_f|^2, so the routed count
  1 + (k - 1) rho lies in [0, k], equal to k iff the members' terms agree a.s. (`route.PRODUCT`'s upper bound; P117 T1).
- [x] `reflection_odd_cross_zero`: a law-preserving map that flips one member's term and keeps another's zeroes their
  cross moment (the frozen-stream rho -> 0 of `ALIGNED_ROUTED_PRODUCT`; P78 (19), P85 (9.1)).

## Engine soundness (task 43; `formal/TensorEngine/Soundness/`, claims `soundness`)
The engine's claim is general: `derive()` returns the maximal-update parametrization. Its pointwise reading ("exactly the
exponents with every tensor Θ(1) and every update moving its output Θ(1)") is false: x* has O(1)-but-not-Θ(1) tensors
(μP's readout output f₀ ~ n^-1/2, attention scores), and stable maximal points off the gauge orbit exist (σ_in < 0 under
Adam; numerically, any readout init ≤ n^-1 gives the same limit after step 1). What holds is lexicographic
(`Statement.lean`, `EndGoal`): x* is executed-maximal and the lexicographic maximum, in the engine's order
(`solve._objective_order`), of the executed feasible set (every probe O_P(1) as n → ∞ under a product Gaussian init,
plus the stated desiderata).
- Proved, every depth (`stage1_all : Stage1`, `soundness_stage1`): bias-free MLP, one input, one step of normalised
  SGD (μ is the update size) or Adam's first step with ε = ε₀ rms(g); `Hyp`: strictly increasing C¹ φ, odd or
  one-signed, φ and φ' Lipschitz, φ' zero set null; ℓ C¹, ℓ'(0) ≠ 0, ℓ' zero set null; satisfiable (`hyp_arctan`,
  `hyp_softplus`, `soundness_hyp_witness`).
  `order`, `xstar`, `gradExp` are tied to `derive_for` and `_objective_order` by `tests/test_claims_soundness.py`.
- Init facts, exact for every k (`deepInit_all`, `backpropInit_all`, `backpropDeloc_all`, `nonDeg_all`;
  `soundness_init_facts`); `Stage1At k` follows from `Coherence k`, `OutChange k`, `ChangeLower k` (`stage1At_of_step`).
- Shipped lr (`shipped_xstar`, `soundness_shipped_xstar`): under the engine's lr and ε, at x* every probe is O_P(1)
  and every local action Θ_P(1), every depth. The lexicographic claim does not transfer: at k = 1, tanh,
  σ_in = 0, input lr exponent λ_in = 2 > 1, σ_out = -2 all probes are O(1) and the net is not lazy (numerical,
  not in Lean).
- Route: Gaussian conditioning (rank one for the transposed use, iterated rank two for a hidden matrix's three uses:
  `GaussLayer*`, `LawK`), row LLNs with random parameters and a random step function (`RowsLln`, `Rates*`, `LlnK*`), and
  the layer sign induction ρ_m = E[a a']/E[a²] > 0 by pairing (`SignsK*`, `PairSign`).
- Statement review: three drafts were false and fixed before proving: non-odd monotone φ (the readout's coherent term
  vanishes at one constant, findings 2026-10-31; non-odd monotone φ holds for generic constants only), a fat Cantor zero
  set of φ' (`derivNull`), probes on raw weight entries (removed).
- Open (todo P0.4): more than one step, batches, the shipped lr in the lexicographic part; relu, gelu / silu
  (numerically true at k ≤ 2, findings 2026-11-01); residual depth α, other
  optimizers, other graph classes (`EndGoal` is a schema).

## Composition theorem: an abstract interpreter (task 70; `formal/TensorEngine/AbsInt/`, claims `absint`)
A tensor's abstract value is a certificate (`Cert`: the engine's exponent, explicit constants `lo`/`hi`, a width
threshold, the stated assumptions it rests on) or UNKNOWN with its reason; a node's transfer is its generated rule
(`forwardNode`; at step t `changeNode`) plus a constant map. Concretisation (`Conc`): given the stated assumptions, beyond
the threshold the executed tensor's mean square is integrable and its expectation lies within the certificate (nothing
is stated below the threshold; an expectation only: a lower bound does not imply non-collapse in probability).
- Generic, one induction over the graph: init (`absint_init_sound`, `absint_of_kinds`; exponents `propagate`'s) and
  t steps (`absint_step_sound`, `absint_step_of_kinds`): the update declares its moments (exponent tied to the node's
  μ) and the cross terms of tensors' changes; each node declares the change order its changed inputs need.
  `absint_step_sweep`: the exponents are the engine's sweep for graphs with no stream-role op.
- Stated assumptions: a node's names are its primitive's `assumes` (`AbsInt/Stated.lean`, generated); a
  precondition may read them (`asm`), e.g. `position_reduce_orthogonal` gets orthogonality only from
  INDEPENDENT_POSITIONS.
- Law and sources components (task 71; `Cert.law`, `Cert.deps`, `Facts`, `AbsInt/Law.lean`): a certificate also
  carries an optional entry fourth moment m4 (E (1/d) Σ x_j⁴ ≤ M N^(4ξ), the quantity an order-4 change certificate
  bounds) and Gaussian-scale-mixture ratio gmix (entries ∫ N(0, v) dρ(v), E_ρ v² ≤ T N^(2ξ) E_ρ v: a fresh Gaussian
  linear map's output, conditionally N(0, s² ‖x‖²)), entry measurability, and its sources (the named draws it is a
  function of). gmix is the smallest law that discharges act (tanh's lower constant 1/(1 + 3T)); a fresh Gaussian
  map's mixing ratio is its input's m4 over lo, so m4 is what every kind carries: act lip² M, add (M_a^¼ + M_b^¼)⁴
  (Minkowski in L⁴, any dependence), scale, reshape, and the aligned step reads it (its change constants are UNKNOWN
  without one).
- Own draws (`FOp.src`) come from a table generated from the primitives (`AbsInt/Draws.lean`): a parameter with a
  random init part is a draw named by it; a non-parameter draw (dropout's mask, `noise_channel`) is refused (sources
  untracked from there on). A node's own draws must be fresh against its inputs' sources, else UNKNOWN; `Sources`
  makes disjoint source sets independent. `depsRun` (the sources of the ops alone, `absint_deps_run`) is checked on
  every derivation-grid graph against the engine's lineage (`tests/test_absint_deps.py`; of the nine draw kinds the
  grid exercises linear, bias and lerp): every lineage source is in the Lean sources but for zero-init writers,
  which the engine names by the updates they build. The lineage is a correlation record, not measurability (a linear
  output's lineage is its weight and its input's norm), so it cannot generate the sources; it bounds them from
  below.
- Obligations (`KindSound`, `StepKindSound`): 50 stated in Lean (generated from `claims/obligations.py`, notation
  its `CONVENTIONS`), all proved, 46 local (`act_range`, exp under an a.s. input range, is not); 64 open in prose
  (`tools/absint_queue.py`), none local; every one names the fact no certificate carries (`FACTS`); `FACT_PHRASES`
  checks only that the labels agree with the hypotheses' wording, not that a conclusion follows. Task 72 proved the 35
  local queue entries (or corrected them): bias (random / zero init), orthogonal add, offset, lerp (random or
  deterministic weight), concat, depth_push, gain, batched grouped, shortconv (`Ops.shortConv`), norm (eps dominated),
  softmax at fixed keys (rows carried in the certificate's law, `Law.rows`), the convex reads attend (rows read from
  that law) / pool / depth_read (executed `Ops.attendMap` / `Ops.pool` / `Ops.depthRead`, differential-tested against
  torch; upper only), sinkhorn (lo 1/(4n²) from column sums), expand, rope, keymask (upper, a fixed visible set), zero,
  zero-init linear, spatial_transform, act on gelu_tanh / hardswish / sin / relu6 (`ActMoments`) and on the fns nonzero
  at 0 (`act_offset`), mul and contract (upper, `√(M_a M_b)`); at step t expand, zero, rope, keymask, spatial_transform,
  concat (n parts; concat carries the parts' m4 / gmix), gain, lerp, shortconv (upper, order 2 from order-4 moments),
  each built on its kind's init precondition with one exec shared by both; the linear step obligations cover a use not
  under a route. A node may name a fact its inputs lack (`Node.missingFact`, the init analog of `StepNode.missing`):
  UNKNOWN, e.g. mul and contract without an effective m4. Corrections (findings 2026-11-05 "Task 72"): `act_offset`
  holds beyond N0_x, not N0 = 1; a lookup is `linear_fresh_gaussian` with a fixed one-hot size (a growing vocabulary
  breaks it); keymask is upper only; concat_step's rule scaling is exact only at k = 2 or full-size parts; mul /
  contract are unsound without the m4 gate; causal softmax over growing keys has ms ≥ H_T/T², a log above the rule's
  T⁻², so no certificate of polynomial scale holds (the exponent is right).
- Witnesses: `absint_witness` (7 nodes: Gaussian linear → relu, plus a quarter copy → a two-sided add → scale → a
  second Gaussian linear on the random sum → tanh; every node's precondition its kind's local one, tanh's lower
  constant 1/11258 from W_h2's propagated gmix 1875/4; nonzero exponents); on the engine's example graphs the whole
  `Mlp2` (zero-init biases), the whole `CatNorm` (concat, norm), `Attn`'s first five ops (norm two-sided) and the
  parallel block's first fourteen (`Rules/ExamplesParallel.lean`: rope, expand, SwiGLU's mul, a gain; no pre-norm,
  whose output has no m4 for mul) (`absint_witness_mlp2`, `_catnorm`, `_attn_prefix`, `_parallel`);
  `absint_step_witness_aligned` (δ x0ᵀ on the all-ones input, Θ(1)), `absint_step_witness_hidden` (the same on a random relu input given as a graph input, m4 3/2, a source
  disjoint from the weights'), `absint_step_witness_chain` (the change through a scale node), `absint_step_witness`
  (independent update), all two-sided; `absint_reduce_witness`; each obligation has its own witness.
  The open queue: `python tools/absint_queue.py <file>`.
- Open (todo P0.2): the other obligations; keymask is proved but in no Lean example graph (its scores are a contract
  on distinct q, k: `contract_gaussian_moment`, a joint law of overlapping operands); keymask → softmax does not
  compose (ragged visible rows vs `softmaxFixed`'s K per row; the visible-only exec is not torch's tensor); a norm carries no law, so mul after a pre-norm is UNKNOWN; softmax over growing
  keys (upper side `as_bound`; causal: a log factor); position independence (positions are implicit in the IR);
  modelling non-parameter draws as sources; a change certificate carries no law or sources; an aligned update over
  inputs that differ from x0 (lower bound); a changed input through a live linear op; order lowering;
  variant-dependent `stated` overrides; a node's UNKNOWN (`missingFact`, `orderGap`) is Lean-side only: the
  Python engine still reports an exponent there; certificates drop the assumptions their precondition discharges
  (`Node.discharged`); depth_stack's and depth_push's step rules are the uniformly-read share, not
  the executed change.

## Engine findings (wave 2)
Recorded in `docs/findings.md`; each traceable to the claim or test that found it.
19. (T9, updates finding 7) The default 'spectral' reading was the share-0 case of a derived quantity: a readout is the loss's only consumer of its input, so the whole change of its input is built through its own transpose; tied heads, shared QK and GQA's K / V derive the same share 0 (they are the largest consumers of what they read). `delta_propagation` is gone
   (`propagation_split`, `trained_propagation_gain`, the differential test's `pr` keys). The shares' constants are not predicted (b ~ 1e-3 .. 1e-2).
20. (T9, updates findings 8 and 14) Graph structure derives the tied selector; `rules.depth_coherence` supplies the stated whole-channel policy. Measured: the tied stream is coherent at branch L^-1 (response and forward sum flat, tied gradient L^0.90) and between the readings at
   L^-1/2 (gradient L^0.38 .. 0.71): the near-identical-inputs reading is stated (`Derivation.stated`: depth-tied blocks), not derived (`forward_residual_tied_sound`).
21. (T9) A sum over copies (`expand`) is coherent only where a common part is built (a trainable weight on or after the copies' consumers); the first drafts' claim that the training-scale reading overstates the shared gradient by r^1/2 is corrected (`backward_expand_sound`, `copyCommonAt`). The Tensor Programs limit's apparent contradiction on GQA was a limit bug, fixed in T12.
22. (T8) The solver's priority order was standing in for two desiderata (hidden tensors Theta(1) where a saturating op reads them; blocks not lazy). They are constraints now (`lexMaxS_of_lexOk`); alpha = 1 follows from non-laziness given the stated depth alignment (coherent own updates), alpha = 1/2 given incoherent ones. An upper bound that is not attained cannot support a desideratum: `Claim.unattained` marks `SINKHORN_STEP_DERIVATIVE`.
23. (T10) At fixed head_dim with a fixed number of key-value heads (MQA, GQA with a fixed group count) the init-time head average has no deterministic limit (`mqa_no_deterministic_limit`, `block_mqa_key_groups`): validation of head-averaged statistics there fluctuates by Theta(1) across seeds. The unit-scaling attention constants (`attend_moments`) do not assume uniform attention; they are off by O(1/head_dim) at fixed head_dim.

## Engine findings (round 3)
Recorded in `docs/findings.md`; listed here so each is traceable to the claim that found it.
1. The softmax backward / delta reading (−keys) assumes spread attention (K_eff ~ K); it under-estimates for
   intermediate p_max (`softmax_derivative`; findings 2026-10-02, now a stated assumption of the primitive); the score
   lrs hold (findings 2026-10-29).
2. Orthogonal assumes unit singular values; the fixed 5 Newton–Schulz steps give −rank/2 as r → ∞ (irrelevant up to
   250000 proved; spectral decay is the practical gap) (`spectral_entry_scale`, `muon_mlp_t_steps_limit`).
3. With `solve.MAX_STREAM_ITERATIONS` = 20, contrived slowly converging streams are misreported (graphs of one
   structure need 40 and 80 sweeps, `slowStream_sweeps_40_80`); the Lean cap is a parameter, raising solve's to 200 is
   planned.
5\. SOAP's spread: theory for paired / fresh bases and the flat-spectrum count r² (`rotated_rank_one`); the measured
   (0.75, 0.2) stays a structural input.

## Engine findings (round 4)
Recorded in `docs/findings.md` where they concern the engine; each traceable to the claim that found it.
6. Adam's 'sign' update gain on graphs whose positions grow (e.g. the dump's `deep_modern_tied_pos` with Adam) is not the
   worst case: it needs `sign_coherent_actions`' coherence hypothesis, not derived for a backprop-trained network
   (`adam_actions`, `sign_row_action`). On graphs with positions = 1 the worst case gives it.
7. The default 'spectral' propagation reading is exactly the operator-norm bound and necessary: the opt-in
   delta_propagation = 'independent' under-estimates layers with fan_in > fan_out (readouts, LM heads) in trained
   networks, ms(W0_out Δh2)/(sd² n ms(Δh2)) ~ N^1.04 measured after real Adam steps (`trained_propagation_gain`). And a
   forward value at the round-3 hybrid base point with GROWN biases is not the init value at the readout (ms ≈ 0.2 flat in
   width vs the engine's −½): a mismatch of that convention, not a rule bug (forward exponents are init values; the O(1)
   readout output is a change the engine tracks); the trained theorems keep the base point's independence as a hypothesis.
8. The residual propagation channel is read as independent over blocks (L), which needs the blocks' propagated changes to
   be orthogonal: true for independently initialised blocks (measured coherence ≈ 1/L), not for tied blocks (prop factor
   ≈ 0.65 L, ~5× at L = 8). By hand arithmetic (not Lean) this leaves exponents unchanged at α = 1 and changes them at
   α = ½ (`residual_depth_sums`, `residual_claims_real`). Depth-uniformity of one SGD step is proved only at α = 1
   (`residual_step_alpha1_uniform`); for α ∈ [½, 1) it rests on that incoherence.
9. Attention learning is delayed one step in the μP limit: dP_0 is a contraction of independent Gaussians, so the limit
   scores are 0 after one SGD step and nonzero after two; W_Q / W_K reach the maximal-update envelope at step 2, W_V / W_O
   at step 1 (numeric, torch n = 128..2048; `attention_t_steps_limit`). Not a rule bug (envelopes are upper bounds under
   alignment); alignment is time-dependent.
10. `adam_step_bound`'s constant grows like 2/√(1−β) under the duration scaling (β1, β2 → 1 together) although the true
   sup is 1 (`step_bound`); for β1 ≠ β2 the exact sup is √K(β1, β2), κ^-½ over a clock with κ ≤ 1
   (`adam_clock_bound`).
11. With imposed α < 1 and free init, a branch with a trained weight upstream of its stream-writer (a two-matrix MLP
   branch, with or without a norm) gets an init factor L^(α−1) on the writer (effective branch scale L^−1 for every α);
   a single-matrix branch gets none (its W is lazy). Explained, not a bug (docs/findings.md 2026-09-30, tests/test_depth.py).
12. Statement bug, fixed: the round-3 rule-level size convention was unsatisfiable on growing rays (see the correction
   under Rule-level verification).
13. ENGINE BUG, fixed in round 4 (found by the Lean rule model's dropout case): `Dropout.backward` returned the two terms
   of DROPOUT_FORWARD ([g, g + ratio]) for a one-input op, and `solve._backward` zips inputs with the returned list, so
   the g + ratio term was dropped: the input-gradient exponent was under-reported whenever the dropout ratio grows (a
   constant rate, ratio exponent 0, was unaffected; no dump graph has a growing ratio). Now one mono-max term, as linear
   does; the Lean model and `backward_dropout_sound` take the max; regression test added.

## Engine findings (round 5)
14. UNSTATED ASSUMPTION, made explicit: the residual's "prop" channel (a stream change carried through each block's
   Jacobian) was hard-coded as a random sum over the L blocks. It became `Assumptions.prop_depth_alignment` (default
   "independent", so every derivation and the dump are unchanged). Since 2026-10-12 graph structure derives only the
   tied/untied selector; `rules.depth_coherence` applies the stated coherence policy. External, unverified width-first
   work supports its full untied-PROP reading at one step, including grown weights in the constant, but does not derive
   the policy for multistep or joint limits. Under the worst case "aligned" (true for any trained
   stack) the rules are unchanged at α = 1 and there is no stable parameterization at α = ½ (the stream's change would have
   to satisfy S ≥ √L S): α = ½ needs the blocks' propagated changes to be orthogonal (independently initialised blocks; not
   provable for a trained stack without an assumption; tied blocks violate it), α = 1 does not.
15. ENGINE BUG, fixed (only when a one-hot input dim GROWS, e.g. a vocabulary scaled with width): graph inputs were read as
   dense O(1)-entry vectors, so an embedding's fan-in V entered the forward (σ + V/2) and every update gain (V), giving init
   n^−1/2 and lr n^−1 (Adam) for a growing vocabulary; measured embed forward slope −0.52 and change slopes −1.0 (SGD,
   Adam), −0.5 (Muon) against the engine's 0. A lookup reads one column, so its fan-in is read as N^0 for every action
   (`linear_lookup`); a growing-vocab embedding now derives exactly the fixed-vocab rules, measured within 0.04
   (tests/test_lookup_growth.py). Fixed vocabularies (every dumped graph) are unchanged. The role comes from the input's
   encoding (graph structure), not a name. Not covered: per-matrix sphere retraction of a growing lookup matrix, repeated
   tokens within a step, per-column data exposure in the batch/duration rules; a growing tied READOUT (softmax CE over V
   classes gives per-logit gradients ~V^−1/2, the engine assumes O(1)) is a separate, pre-existing loss-gradient question.
16. Pre-norm (`prenorm_init_depth`): the stream grows ADDITIVELY in depth at init (q_l = s0² + l c² γ² E act(Z)² for ε = 0),
   consistent with `rms_norm_output`; the one-step depth bounds need the base stream's RMS bounded below (the norm's
   Jacobian is 2|γ|/ρ); with the worst case ρ = √ε they are vacuous at the engine's ε = 1e-12. Not a rule bug.
17. Finding 9 is now a theorem for steps 0/1 (`heads_first_step_attention`): in the μP limit dP_0 = 0, the scores after one
   step are 0 for every head and the attention after one step is exactly uniform; nonzero scores at step 2 remain numerical.
18. Attention, trained (round 5): the operator-norm event does not control per-head concentration when the number of heads
   grows (`heads_concentration`), so the heads-growing trained theorem keeps the per-head share and score bounds as
   hypotheses (unlikely at Gaussian init with width-independent constants; measured head-share growth only logarithmic, no
   exponent violation). The engine's value-independence reading (`value_independence` = 1) needs distinct tokens: repeated
   tokens (Θ(1) vocabulary, T → ∞) make the attention output Θ(ms v) instead of ms v / T (an assumption already exposed as
   `value_independence`; now measured).


PR #4 review scope corrections (2026-10-06): depth-tied TP execution is tested numerically (`test_depth_tied_stack_finite_width_converges_to_limit`: a three-layer shared-weight stack, SGD, width ratio 32, three seeds, one-step feature/logit changes within 10% of the limit), but first-step constants reject joint depth ties. Fading-width dropout has no supported TP series limit. The null-test exponential bound covers independent symmetric null terms only; Stein-zero integrands require additional theory. Probe-assisted step constants are validation diagnostics; unprobed group constants are the theory path. Desiderata certificates do not establish priority or minimum-violation optimization.

## Open work by todo item

Detail relocated from `docs/todo.md`. Where a section above already states an open item at the same grain, it is only
cited here.

### P0.2 Rule-level verification (formalization lead, workstream E)

Done parts (rounds 1-6, wave 2 T9) are in `docs/done.md` and the sections above. Open:

- **Per-head concentration for growing heads.** The fourth-moment / union bound is proved and linked to the engine's
  `headSq`; open is a fourth-moment or stronger tail bound for the executed trained changes, and integration with the
  exact-exponent `Upper` theorem. The explicit `H=k^4`, threshold `k^3 B` corollary has failure at most `k^-2`. Parked
  2026-10-10 after two model-generated proof attempts: an H-uniform bound for iid Gaussian rows is easy, but no executed
  growing-head witness exists. Missing: a growing-H attention witness whose per-head projection is proved equal to the bounded row
  (init and registered history). Related, "Round 5, the TRAINED attention block": whether the softmax rule survives an
  adversarial one-head concentration.
- **The Gaussian attention witness** (T14 B: done for any T ≥ 2, H ≥ 2, event mass ≥ 1/2 from N ≈ 270, with H-free K_Z;
  conditional network-output checks done, `docs/done.md`). Open: exponential tails for the residual / score terms; a
  draw-dependent Adam history; T growing with N (a growing vocabulary); non-uniform attention proved, not only
  measured.
- **Attention step 2** (T = 2, any tokens, any target; `attention_step2_tokens`, `heads_step2_tokens`): open T > 2,
  Adam, and a finite-width rate (the O(1/n) bias is measured); already in "L4 — round 7" and "L4 — round 4" ("Not
  covered").
- **Link the conditional `contract_init_forward` (T14 C) into the Lean rule model**: its contract link still takes the
  unconditional form, so it cannot be instantiated for the self score ("L4 — round 7", "Rule-model link for the
  conditional form").
- **Rule model (T14 E):** lower bounds for pretrained weights (`lowerOK` excludes them); a witness with a trained,
  non-aligned grown part.
- **Trained-stack leftovers** (HDEPTH for gradient-based histories, attention with growing heads or at α = ½, mixed
  optimizers; the finite-horizon Adam restriction is done): todo P0.7.4. HDEPTH's right side is not shown nonzero on
  any witness (needs a positive-probability Gaussian argument).
- **Lean audit leftovers (task 58):**
  - the desiderata read `Claim.unattained` only; ATTAINS `upper_only` rows whose reason names no emitted assumption
    (the `_TIES` rows of add / bias / lerp / mul) still count as attained. General fix: `_attained_change` /
    `unattained_gradients` consult ATTAINS and require each upper-only reason to cite an emitted `Stated`;
  - unproved, stated: Muon's matrix Daleckii–Krein step (also "L2 — first-step coefficients") and `readout_coherence`'s
    concentration (`first-step coherence ratios`); the executed fixed-eps L2 norm's training (only its ε = 0 init is
    proved); the O(1) step of a running second moment with b2 moving and b1 != b2 (`moving-beta step bound`; `adam_clock_bound`
    proves it at `schedule(betas=, eps=)` with 0 ≤ b1 < b2 < 1 on one clock and eps > 0);
    product change moments, both directions, for every product (`product change moments`);
  - `act_lipschitz`'s quantitative constants used by `OpBound` are the declared, grid-checked ones (Lean proves finite
    constants ≥ them).
- **Pinned-override certificates:** extend beyond the adapter residual / init: certify the per-parameter structures of
  a pretrained derivation on the adapter stack and a case where an override changes a rule (see "Round 6 (T5), pinned
  multipliers / per-parameter structures").
- **Composition theorem** (tasks 70-72, "Composition theorem: an abstract interpreter", whose "Open (todo P0.2)" list
  holds the short form of the items below): 64 open obligations in prose (`python tools/absint_queue.py <file>`), none
  local; each needs a fact no certificate carries (`FACTS`). Next: `contract_gaussian_moment` (scores of distinct q, k:
  a joint law); then keymask → softmax, which does not compose yet: the shipped window / blocks masks give ragged
  visible rows (blocks: empty rows, NaN in torch) while `softmaxFixed` needs K per row, and keymask's visible-only exec
  is not torch's tensor (masked zeros kept, attend reads all keys), so it needs a softmax over ragged rows or a keymask
  model keeping the zeros; only an unmasked or built-in-causal softmax feeds attend today. Further:
  - a norm law (m4) unlocks mul after a pre-norm;
  - a growing one-hot lookup (an index-input certificate);
  - causal softmax over growing keys (a log factor, findings 2026-11-05 "Task 72");
  - **position independence.** Positions are implicit in the IR (`graph.py`), so neither the lineage nor the sources
    can name one. Design: per-position-iid graph inputs declared (INDEPENDENT_POSITIONS becomes an input property);
    lineage pieces gain a position region (own: position p reads p; attend, pool, position_reduce, shortconv,
    delta_rule spread over positions), one rule per primitive (≈40); sources become (name, position) pairs with shared
    weights in every position's set, so positions are independent only conditionally on the weights:
    position_reduce's orthogonality then needs conditional independence given the weights' σ-algebra and a centred
    conditional mean (a conditional gmix), a new `Sources` form and a re-proved reduce obligation;
  - dropout masks as sources (named by the op's output; needs a node index in `FOp`);
  - the step queue's gmix needs for entrywise products are met by m4 now, but its change certificates carry no law;
  - an aligned update over inputs x_s ≠ x0: a lower bound needs a non-cancellation hypothesis on Σ_s δ_s⟨x_s, x0⟩
    that does not assume the conclusion;
  - a live linear op on a changed input (`linear_step_sum`);
  - order lowering (Lyapunov) so a higher-order input change certificate is not UNKNOWN;
  - `Node.stated` is the primitive's `assumes`, not its variant-dependent `stated` override (overrides on linear,
    norm, attend, residual, …; sound, less faithful);
  - depth_stack / depth_push step rules certify the read share, not the executed change.
- Coverage of new primitives: todo P0.8.

### P0.3 Nondegeneracy through primitives (workstream F)

- **Init positivity.** The survey (`python tools/positivity_init_survey.py --no-frontier --models
  deep_normalized_alpha_half,deep_normalized_logit`) has 0 blocked rows (`normalized_residual_forward_lower`, stated
  `init stream/branch orthogonality`). Open:
  - a finite-width cross-moment bound; a floored divisor's lower side per op from the declared init law (`floor_attained`, stated today);
  - structural conditions for a nonzero attention common component and equal second moments of each concat-gradient
    slice (no surveyed init row needs them); concat backward slices in nondegeneracy reports;
  - the frontier survey (112 min; run before task 25 landed, rerun) failed only on MoE router reads (deepseek_v4,
    deepseek_v41, kimi_k3, kimi_k3_residual under muon / dual / hyperp / moonlight: ray experts = 1);
  - retain the proved upper-bound-only lerp decomposition term.
- **Training:** analyticity plus engine-generated interval certificates checked in Lean for "Θ(1) from step k".
- **Coefficient certificates:** 105 of 121 certified (`docs/done.md`, task 25); the kernel checks interval arithmetic of
  Python-built trees, not that the number is the network's coefficient (also "Round 6 (T4)"). Lower ends below 1e-20
  are reported, not hidden (a test pins the list): `mu[W_v]`, `mu[W_o]` of both transformers (ms(x̄) >= ms(x)/K at
  K = 2^16, squared under SGD) and `mu[W_up]`, `mu[W_down]`, `mu[ln_mlp]` of the SGD one (η and the widths at
  opposite ends), each within 13x of the sampled minimum. `mu[W_v]` is Θ(1) at some visible key, not at a given one.
  Open, in both transformers:
  - `mu[W_q]`: groundwork only (`attention_query_backward_*`: no certificate reads it); its softmax floor e^{-2B} is
    ~1e14 loose at d = 64; next is an exp atom and score-tail control (softmax mass uniform in d and K), then box
    keys >= 2, head_dim >= 3;
  - `mu[W_k]`: angle spread E‖P⊥_{k_j} q̂‖², a Σ_j dS_j² lower bound, a rank-K first-step bound, E|G|;
  - `mu[q_norm]`, `mu[k_norm]`: fixed-dimensional norm backward (behind the probabilities' gradient);
  - `mu[ln_attn]`, `mu[embed]`: quantitative branch cancellation of a p_j u gradient and a three-branch sum
    (one-key centred-softmax rows are exactly zero, excluded);
  - `alpha[res_attn]`, `alpha[res_mlp]`: bind through the stream-change row (stated grown-map attainment, todo
    P0.7.4);
  - **averaged-input reading** (`Primitive.averaging`, answered by attend over a softmax row on a prefix of keys): move
    the pre-existing forward `softmax` / `attend` readings out of the certificate builder into their primitives;
    `_averaged_input` takes one shared `theta("keys")` box variable for every averaging op (a second answerer with its
    own key count needs its own variable); `pool` stays unanswered (its weights are one softmax per channel over a
    block, and no Lean claim covers its blocks or backward; a pool answerer needs a convex-weight energy claim over an
    arbitrary probability vector and a per-channel gradient claim); the energy reading (`attention_average_energy`,
    m ≤ ‖y_j‖² at every visible key) fails for `add_zero_attn`'s zero value (m = 0): not live while concat's backward
    stops the certificate, but the hook must narrow it before concat passes `averaged` through;
  - the optimizer-response probe (parked 2026-10-10; `adam_feature_learning.md`, unverified): a conditional
    second-moment claim under an explicit nondegenerate residual hypothesis, then changing inputs, multiple queries;
  - the Adam readout brackets (`sigma[...]`) use g ψ(g) >= |g| - eps (`adam_step_lower`); Jensen's
    E[g²/(|g|+eps)] >= (E|g|)²/(E|g|+eps) would remove their side conditions;
  - **certify the exact-GELU Adam readout for all base lr:** `A(a,ρ) = -E[z (F(s - a F'(s)z/(|F'(s)z|+ρ)) - F(s))] > 0`
    for `a > 0`, `ρ ≥ 0` (ρ in z-units), `s ∼ N(0,σ²)`, `z ∼ N(0,1)` independent, `σ² > 0` from the certificate. The
    SGD reflection proof and the external 1/16 bracket do not give it (findings 2026-10-15 "A symmetric Adam shift
    does not by itself give the readout coefficient"). Missing lemma (conjectured, GELU and SiLU): a reflected
    comparison of s and −s (f(−s) = 1 − f(s)) with radii a|f|r/(|f|r+ρ), a|1−f|r/(|1−f|r+ρ) for ρ > 0, and with signs
    sign(f), sign(1−f) at ρ = 0. The certificate remains conditional on `η ≤ 1/4`;
  - random-delta / product-law reduction and its small-ball expectation bound (parked after round 7: the Fubini proof
    needs additional assumptions);
  - Paley–Zygmund probability / moment bound, including θ = 0, and a witness;
  - **certify the silu / gelu readouts for ALL base lr** (the Taylor derivation stops at η ≤ 1/4). SGD target: prove
    B(c) = E[F'(s)F'(s − cF'(s)u)] ≥ 1/16 for all c > 0 on the full product measure (pairing s with −s; pointwise
    reflection / half-line / 5/4 facts and the zero-variance case are known, the conditional-average step is the gap),
    with error-controlled quadrature past c = 10⁴. See `adam_feature_learning.md` (unverified analytic bracket). The
    Adam target is a different integral (findings 2026-10-10); state and prove it separately. Two model-generated
    proof rounds (2026-10-08/10) did not reach either;
  - discharge the assumptions introduced specifically by readout composition: `init_independence`,
    `readout_mean_lower_bound`, and `readout_term_noncancellation`; the shift claims themselves are now cited.

### P0.4 Tensor Programs Master Theorem, staged (workstream D)

For square Gaussian programs, `GenX.resampleGen_joint` gives the finite-width law. One induction
(`uniform_stage_off_rank`) controls every prefix away from rank failures. `ParamControlled.master`
combines local class 𝒜 regularity with pivot control in a rate ideal: joint PL and piecewise maps with
atom-free kinks, nondegenerate or rank-stable, in probability, with summable tails or at any polynomial order.
Summable tails give almost-sure convergence. Moment-free inputs are rank stable; row-wise NETSOR⊤,
forward-only reuse, one forward/backward pair per matrix and fresh matrices follow by specialization.

- **Almost-sure convergence** (`claims/programs_as.py`). The rank-free fixed-tolerance bounds for
  pseudo-Lipschitz tests are O(n⁻ˢ) for every s in NETSOR⊤ and jointly PL NETSOR⊤+
  (frozen comparison and execution stability, `master_complete_of_momBdd`).
  Local class 𝒜 gives complete convergence under summable pivot failures, including piecewise programs
  with no kink atoms. Open: rank-free a.s. limits for the other frozen-route and piecewise applications
  (Adam, Muon, batch, NormAdam, attention, the fixed-fan-in `training_*`) and a rank-free block analogue.
- **Engine soundness** (task 43, `Soundness/`; "Engine soundness", whose "Open (todo P0.4)" holds the short form).
  Proved at every depth (`stage1_all`) for strictly increasing C¹ φ, odd or one-signed, one step, plus the shipped-lr
  facts at x* (`shipped_xstar`). Open:
  (i) more than one step, batches, the shipped lr in the lexicographic part (it does not transfer, findings
  2026-11-01), the shipped step's desiderata at x* (needs the gradient-RMS ratio to converge in probability);
  (ii) activations: relu (kink: needs a no-atom route), gelu / silu (non-monotone: new integral sign proofs);
  monotone φ taking both signs without being odd is false at one constant;
  (iii) residual depth α, other optimizers, other graph classes (`EndGoal` is a schema);
  (iv) `keeps_sign` is False for one-sided / blocked SOAP (u·sign(v)ᵀ on paper, but no executed step to check it
  against).
- **Claim statement length.** About 200 other claim `statement`s are over 1500 characters (`claims/*.py`, e.g.
  norm_limit, prenorm_limit, residual_limit, trained_*, attention_*, muon_batch), mostly proof sketches the Lean module
  docs already carry: trim them as #51's Adam / Muon / batch claims were (scope, hypotheses, engine tie, one "not
  covered" line).
- **Adam limits** need no pivot or rank hypothesis (frozen ideal program; ε > 0, degree-1 tests and moments): MLP,
  batch (any inputs, cancelling classes included), NormAdam (ε_norm ≥ 0; ε_norm = 0 needs |act| ≥ m > 0 on a
  half-line, `norm_mlp_adam_eps0_limit`) and attention (every S, d, T, loss with Lipschitz ℓ', row averages;
  `attention_adam_limit`, `attention_adam_avg_limit`). Open: degree ≥ 2 tests of h2_t without pivots (TailUI, below).
- **Muon limits** need no pivot or input condition either, given ε0 > 0 or τ*_w > 0 (at ε0 = 0 only under `*_pivots`;
  frozen route; act, act', ℓ' Lipschitz, act' bounded), batch and B = 1, trained averages included. ε0 = 0 without
  τ*_w > 0 can fail: a single one-step witness (act = id, squared loss, target 0) has no limit
  (`muon_eps0_degenerate_no_limit`, network law `muon_eps0_network_law`, `muon_tau_alternative_needed`), and there the
  limit program does not determine the executed limit (`muon_eps0_degenerate_undetermined`). The boundary is not
  characterised: τ*_w > 0 is sufficient, not necessary (ℓ' ≡ 0 converges). (Stated in "L4 — Muon".)
- **Adam ε → 0.** ε > 0 cannot be dropped in general (one witness: tanh, squared loss with target 0, T = 1; no limit at
  ε = 0 though every ε > 0 gives 0; `adam_eps0_degenerate_no_limit`, `adam_eps0_network_law`; ℓ' ≡ 0 converges). Done:
  at T = 1 and ε = 0 the limit exists when ℓ'(0) ≠ 0 and act, act' vanish only on null sets (the sign update is a
  piecewise program, `netsorPW_master_frozen`; network law in the same claim, `adam_eps0_one_step_limit`).
  One hidden layer has an all-finite-T prediction limit under the first-gradient hypothesis above. At T ≥ 2
  a general two-hidden-layer criterion remains open. One missing step is an a.e. version of `Outer.outer_lln` /
  `InProb.close_outer` for the bounded 0-homogeneous Q = m̂/√v̂ (|ΔQ| ≤ C‖Δ‖/min‖a⊙b‖) with (ρ⊗ρ){a⊙b = 0} = 0.
- **Batch pivots**, now structural facts only: nonzero for sign-distinct tanh inputs (`adam_batch_tanh_dependent`),
  zero for a cancelling class (`adam_batch_cancel_pivot_zero`), nonzero for a non-cancelling inconsistent class when
  the aggregated ℓ' avoids 0 at every f*_(t,u) (witnessed for every T at small η). Open: that avoidance in general.
- **ReLU batches** (no pivot condition: `batch_relu_mlp_t_steps`, piecewise frozen route). `KinksOK` is discharged
  under nonzero inputs plus FwdFresh and BwdFresh, pivot-like conditions on the limit Cholesky factor, sufficient only
  (`batch_relu_kinks_ok`, `batch_relu_mlp_t_steps_fresh`, `batch_relu_network_law_fresh`); at T = 1 it holds iff every
  input is nonzero (`batch_relu_kinks_ok_one_step`, `_one_step` limits and network law). Freshness is witnessed for
  B = 1 at every T, B = 2 at T = 1 (not needed there) and B = 2 orthogonal inputs at T = 2 (`wit2Cfg`,
  `batch_relu_fresh_witness`: the first witness where the `_fresh` limits are new). Open (the short form is in "L4 —
  round 4"):
  (i) non-orthogonal B ≥ 2, T ≥ 2 witness, first gap `zG_update_later` (proposed name): moving ξ_j shifts a later
  same-class G-var z_i by L_ij λ_j L_jj Δ when no direction between j and i reads ξ_j; a two-coordinate direction that
  moves z_(b1) against z_(b0) so h1_2 stays fixed needs it (cholL(f3, f3) ≠ 0);
  (ii) freshness-free T ≥ 2, missing `relu_batch_rows_pl` (proposed): ξ ↦ h1F(eg(zE a ξ))(eg(mst a)) s and h2F are
  continuous, positively 1-homogeneous and piecewise linear on a finite polyhedral fan (moments and ℓ'(m*) are
  constants), and `relu_batch_rows_not_flat` (proposed): no linear piece of h1_s or h2_s vanishes on a nonempty open
  cone. The second is the gap: freshness fails when a step cancels (observed, not proved) (a repeated input with ±labels,
  or ℓ'_b(f*_(t,b)) = 0), and nothing in the repo excludes an exact cancellation on a cone.
- **Adam + ReLU:** the instance act' = step(var 0) of the act-generic limits (MLP, batch, NormAdam; frozen piecewise
  route, no pivots; act unbounded, act' any bounded Lipschitz piecewise expression without atoms, `KinkFree`). Done:
  one input (`adam_relu_t_steps_limit_momentum`); batch Adam under pairwise disjoint nonzero input supports, a proof
  device (`adam_batch_relu_limit_disjoint`, `NullTop` by relu pivots, one-hot witness), other batches conditional on
  `NullTop` (`adam_batch_relu_limit`, `adam_batch_relu_limit_network_law`); NormAdam with a trained or a gain-only
  (η = 0, η_G ≠ 0) net for ε_norm ≥ 0 (`norm_mlp_adam_relu_*`); network laws. The devices need ℓ' ≠ 0 only at the limit
  outputs, so the squared loss with a nonzero target meets them at T = 1 (`adam_relu_squared`; f*_0 = 0); for T ≥ 2
  later outputs would have to avoid the target. Open (short form in "L4 — Adam on n×n matrices"): dropping ℓ' ≠ 0
  (first gap: the forward pivot of fI t when ℓ'(f*_(t-1)) = 0); `NullTop` for overlapping supports (the disjointness
  device fails, counter-direction x_b = (1, 1), w ∝ (1, −1)); batch Adam at T = 1 for any nonzero inputs, missing
  `adam_batch_null_h2_one` (proposed): P(h2*_(1,b) = 0) = 0. Unlike SGD's private `null_h2_one`, the readout
  coordinate enters nonlinearly, h2*_(1,b) = ℓ_b + ξ_d GD_b − η ∫ adS₁(ξ_d κ_b) y_b dρ, so it needs Adam-layout ports
  of `zdot_step0` / `zE_fwd_ind` / `zdot_bwd` and `outer_halfline_analytic` (proposed: x ↦ ∫ adS₁(xκ) y dρ is
  real-analytic on each open half-line and → 0 at 0). T ≥ 2 additionally needs no atom of h2*_(t,b), where ξ_d enters
  through v_(t-1) = ξ_d − η Σ adS(…); no lemma identified.
- **Fixed-rank LoRA onset** (`LoraOnset`; "Round 6 (T5)" holds the short form; the two-step recurrence, onset steps and
  Gaussian squared-norm pushforward are done, `docs/done.md` "P0.4 fixed-rank LoRA onset, partial"): derive the
  displayed fixed-gradient recurrence from a scalar loss; identify the squared-norm pushforward with a named scaled
  chi-square law; connect its moments and a nondegenerate Gaussian witness to the recurrence; prove executed two-step
  Adam adapter updates and noncancellation; expose the engine's generic output-change decomposition and check its
  cross-term for nonzero update exponents; extend fixed upstream gradients to changing-loss histories and the adapter
  stack; formalize engine step-dataflow and transient propagation; the representative-stream mismatch remains under
  todo P0.5.24.
- **NETSOR⊤+ without rank stability** (task 40, `claims/no_rank.py`): for jointly PL programs every degree ⇔ `MomBdd`
  (G-vars and inputs), and `ZdotMom` ⇒ `MomBdd`; both proved under `RankStableOpp` (every program using each matrix in
  one orientation, every rank-stable one) and for one μP SGD step (`netsor_mlp_sgd_step_all_degrees`). Open:
  (a) the first missing lemma, conjectured, not shown necessary (Ż terms could cancel): JointPL φ ψ →
  `NoRank.ZdotMom mat tr (xM σ φ ψ) K` (`NoRank/Zdot.lean`), i.e. bounded moments of every Ż term ⟨a_t, x̃^k⟩_n q_t
  (a_t the executed answer of use t, q_t its unit direction, k a later use of the opposite class). Outside
  `RankStableOpp` it fails term-wise when t, or an earlier use of t's class, has a zero limit pivot and a nonzero
  empirical one: q_t can be spiky (tent of width |m − m*|; T ≥ 2 SGD steps with ℓ'(f*) = 0 are the training instance),
  while √n |⟨a_t, x̃^k⟩_n| stays O(1) in numerics (findings 2026-10-31). Sufficient, both proposed: (M1)
  |⟨a_t, x̃^k⟩_n| ≤ B_n (π_t + n^(−1/2)) with B_n tight (π_t the empirical pivot) and (M2) bounded moments of π_t q_t.
  TP3's NoRS proof has the same gap (findings 2026-10-31). (b) The mean-square stable route (`MsStab`, not jointly PL)
  gets every degree only from `MomBdd`, proved there only with one orientation per matrix; with transposes it reduces
  to `ZdotMom` as well (input mean squares are bounded with no orientation hypothesis, `bddInProb_ms_xin_stable`, so
  `momBdd_of_zdotMom` and `stable_master_all_degrees` compose); open even for rank-stable programs, since
  `RankStableOpp` ⇒ `ZdotMom` uses joint PL. (a) is the "Open: `ZdotMom`" bullet of "L4 — infinite-width limits".
- **TailUI (parked 2026-10-22)** for degree ≥ 2 tests of Adam's h2_t ("L4 — stability" holds the same statement).
  Done: δh2_t and every non-h2 quantity at every degree under `Reg`; h2_t (t ≥ 1) under nonzero transposed pivots, and
  for the whole class of `adam_transposed_pivots` (`adam_net_avg_all_degrees` (3), tanh witness (4), network law
  `adam_net_avg_all_degrees_network_law`). `Reg` bounds act, so relu, SiLU and GELU are outside regardless; the pivot
  route covers injective act with act' ≠ 0 (tanh, logistic, erf). Open: h2_t pivot-free, which only adds bounded
  non-injective act or act' with zeros. Missing lemma `adam_fwd_gvar_mom` (proposed name, not a declaration): the 2r-th
  empirical moment of the forward G-var W_0 x1_t/√n is bounded in probability without bounding the inverse empirical
  pivots of the transposed uses, a finite-width Stein / CLT-rate bound (mean-square closeness to the frozen program
  transfers no higher moment).
- **NormAdam** (`norm_mlp_adam_*`; trained gain, ε_norm = 0 and relu done): ε_norm = 0 needs act bounded away from 0 on
  a half-line (a proof device for a δ-uniform moment floor). Open: batch > 1 ("L4 — round 4", "Not covered"). First
  missing piece is the program, not a lemma: `NormAdamBatch.Cfg` (proposed; per-example moments μ_(t,b), τ_(t,b); the
  gain's and W's batch-mean Adam outer terms in the `AdamBatch.pairP` form) and its executed identity (the analogue of
  AdamBatch's `run_toIR`). For relu with a trained gain the shared gain g_t moves with every example's backward
  coordinate, so earlier same-step forward inputs move along every candidate coordinate; missing is a no-atom argument
  for h2*_(t,b) that avoids a fresh Cholesky coordinate (cf. the ξ_d-section argument under Adam + ReLU above).
- **Unify the Adam program forks onto `AdamNet`** (task 44's generic IR, the target; `AdamBatch`, `AttentionAdam` and
  `NormAdam` ported to the net; `Programs/Adam`'s limit claims and limit outer functions routed through `AdamBatch` at
  B = d = 1 (`Adam/Limit`, `Adam/NetBridge`, `AdamNet/Horizon`); its Pivots / Exec / Eps0 chain stays, read by claims
  outside the limits); still forked: the relu/pivot layer (the stage / slope / row lemmas are shared,
  `GenX/PivotRow`) of AdamBatch, NormAdam and `Programs/Adam` (`Programs/Adam`'s RowPW `KinksBelow`, while AdamBatch's
  and NormAdam's rows are the net's `pw0_reR`; `kinkFree_step_iff` / `NullTop`; `piv_all`), and the `InProb` `SCl`
  against the `CvP` algebra. Pre-existing forks; the relu work added `RowPW` to each.
- **Universality beyond Gaussian init** (done: "L4 — universality"). Open, each with its first missing lemma there:
  relu² outside layered programs; arbitrary rectangular ratios and Stiefel; Lipschitz φ under finite moments; relu SGD;
  Adam, Muon, norm and attention training; a nonzero trained-output limit; Haar with transposes (free probability).
  Vector-like parameters are not universal (limits change), so never provable. Already in "L4 — universality".
- **Finite-width rates** (task 46; "L4 — rates"). Usable proved widths exist for chains and residual MLPs at init.
  Open: pre-norm residual (missing: an inverse-moment bound E 1/ms(h) for the normalised stream); attention at init
  (positions share matrices: a Cholesky coupling with pivots, and softmax reads width moments); log(1/δ) (missing: a
  sub-exponential Bernstein bound in Mathlib); relu training rate (missing: a margin form of `KinksOK`,
  E[1{|κ*| ≤ s}·w] ≤ c s, and the margin-aware rate LLN; ~3k lines, constants still astronomical); a rate at a zero
  pivot of a reused use (missing: a moment bound on 1/L̂ there); a training-coefficient width (missing: exact limit
  moments of the engine's training program; `tp/` is Monte Carlo); the general theorem stays exponent-only (its
  Lipschitz constants compound through products per instruction); a model with an op `predicted_rms` refuses
  (`GraphModel.unpredicted`, e.g. a matrix tied across depth) certifies nothing, even upstream of it (refuse only the
  unpredicted ops among a program's steps: needs a partial prediction); `Scale.netsor` gives `Combine((factor,))` also
  for a fixed table (`buffer`, `table_value`, e.g. a 0/1 mask), reading an entrywise table product as a scalar
  multiple.
- **Depth, dimension classes, per-head blocks:** ε = 0 and α ∈ [½, 1) depth-uniformity for pre-norm are done under
  stated conditions, remainders under todo P0.7.4; dimension classes and per-head blocks are done by cloud wave 2 (T10),
  remainders under todo P0.7.2.
- **Task 56 (VarDim, `claims/vardim.py`)**, proved parts in "VarDim (task 56)" (fixed natural CDC sizes, rank-stable
  class averages, literal iid channel law, every-degree smooth iid universality, scalar Gaussian / adjoint-regression
  representation incl. rank-stable Gaussian NETSOR+, executed rectangular ReLU MLP / broadcast-stack forward and
  transpose-cotangent limits, genuine moment feedback, nonlinear SiLU universality, real ratios `n_c(m)/m → ρ_c > 0`
  with limit E ψ(Z_ρ) for Lipschitz programs and degree-1 pseudo-Lipschitz tests (energy x²), pseudo-Lipschitz moment
  feedback by freezing `cdc_master_real_ratios`, `cdc_plus_master_real_ratios`, and pseudo-Lipschitz programs of any
  degree `netsor_master_vardim_real_pl`). G9 covers moment-free forward Gaussian initial rows and local feedback
  in probability. Open: initial arrays with feedback or transposes, Lʳ for real r under global feedback, the
  rectangular Gaussian–Stiefel coupling for layered programs, a law for Stiefel transpose reuse, and uniform
  moment bounds at growing or shrinking ratios.

### P0.7 Next formalization rounds: general gaps (external review, 2026-10-03)

Started from a dispute about GQA-μP's rules; each gap affects the whole engine, GQA is one test case. Each item lands
with an engine change where it changes a rule, plus a differential test, so the proofs check the shipped code.
**Pre-register:** record the engine's current prediction before the proof exists; a rule an item changes is then a dated
finding, not a quiet patch.

### P0.7.1 Derive the propagation reading instead of choosing it

Derived 2026-10-04 (T9, `docs/done.md` "T9, the propagation reading derived"; formalization.md "Rules and limits -- wave 2,
T9"). Open:
- the share derivation and `copy_common` are engine computations, not Lean theorems (the injected sweep is not in the
  Lean sweep model);
- GQA's copy sum: T12's limit agrees with the derived reading at the init scale (51 rows, 0 bad), but the training-scale
  coherent sum over the query heads is not reached within 3 steps, so `copy_common` (a permissive structural rule, with a
  stated entry) is unconfirmed there: refine it (which consumers build a common part) or derive the common part's size;
- the tied blocks' near-identical-inputs assumption and the partial coherence of the tied gradient at branch L^-1/2
  (measured L^0.38-0.71 against the coherent L);
- broadcast parameter sums combine per-use axis-sensitive structural zeros or stated, user-overridable mean exponents
  with noise before shared uses are aggregated; open: derive nonzero means from explicit loss-gradient contracts
  (including cross-entropy) instead of stating them (a bias constant along a non-last keys axis is conservatively not
  seen as invariant);
- the share's constants (coherent coefficient b ~ 1e-3 .. 1e-2 in GQA's K / V and tied heads) are not predicted: only
  the exponent is derived (P0.7.6);
- rectangular Z-dot: `propagation_zdot` (fixed-ratio case of `propagation_split`'s coherent term, never above the CLT
  term) is read by no rule; fans growing at different rates rest on `propagation_split` (operator norm), which
  `rules.propagation_gain` reads; beyond exact ratios: P0.7.2 item 4;
- uniqueness of the share fixed point beyond the contraction class (consumers coupled through one tensor's total).

### P0.7.2 Rectangular weights and per-head blocks in the master theorem

Proved in Lean (lemmas, no credit change): `Proofs/LocalHead` compiles fixed-channel causal GQA with
Q/K RMS (ε > 0) and rotate-half RoPE, including the VJP, to AdamNet product rows. `trained_group`
gives joint PL statistics for such reads on WF, Poly Adam runs. `stream` and `readout` use explicit
per-channel moment instructions for gained RMS and CE. The per-site linker above checks the
fixed-panel ray; fidelity to the physical trace and trained joint support remain separate.

Done 2026-10-04/05 (T10, area `Blocks`, `docs/done.md` "T10"; formalization.md "L4 -- wave 2, T10" and "VarDim"; its
checklist line "Next (todo P0.7.2)" is the same list in short). Open:
1. T >= 2 steps with a trained stream / readout: done under Adam (ε > 0) for the square regime (head_dim = d_ff = n,
   H fixed; task 44, `docs/done.md`). Open: the block regime (fixed head_dim, heads ∝ n: rank stability of the training
   program, or a hypercontractive L^p bound, or equicontinuity of the frozen-program averages; first missing lemma: the
   finite-T block unrolling with its finite-pivot rank bound), SGD, GQA / MQA training, S -> infinity, a trained witness
   on the random stream. Task 44 leftovers: the lower bound at a fixed lr (proved only below η₀); W_Q / W_K at t >= 2
   (expected O(η²): needs the lr derivative of the limit, `AdamNet.lr_deriv` (to be written), and a dP_1 not constant
   across keys at a witness); G3 at practical widths (it binds only for n ≳ (C/ε₀)² by a heuristic estimate: a
   finite-width rate); d_ff ≠ n; degree > 1 tests; a per-position (not summed) lower bound;
2. MoE: T >= 2 steps, a trained stream / readout, Adam, sigmoid / unnormalised gates in training, a Lean witness for the
   trained statistics, top-k over a GROWING number of experts with a capacity fraction (the threshold is an empirical
   quantile: needs its convergence, then `block_master_stat_piecewise` applies), the exact selection frequency k/N
   (exchangeability), the shared router with d -> infinity, exp-softmax normalisers over a growing number of experts;
3. GQA / MQA: unbounded MQA statistics (truncation), MQA / GQA with the random stream, GQA with a rectangular key matrix
   as its own block program;
4. the rectangular Ż (task 33) beyond exact block ratios: its theorems hold for block programs (exact ratios
   d_a / d_b); class programs (`CSpec`) at sizes d_c m + o(m) transfer their averages to the block limit
   (`class_ray_transfer`: Lipschitz φ, no moments), at real ratios only for bounded Lipschitz φ and f
   (`class_ray_transfer_real`), and the class-level coefficient at irrational ratios is witnessed
   (`rect_ray_witness`, `class_ray_witness`), not proved in general. Missing, in order: the class recursion with real
   weights ρ and its identification with the limit of the rational block recursions (continuity of `cGram` / `cChol` /
   `cZdotC` in d / q); for unbounded φ, a bound uniform over the block sizes d / q on the energy a block program puts on
   a vanishing fraction of a class's coordinates (or within-class exchangeability of the executed program); class
   programs that read moments; a bounded nonzero witness of `class_ray_transfer_real`;
5. the random stream: unbounded statistics (uniform integrability), K_o as a closed-form Gaussian integral, joint
   q / k / v / y statistics;
6. conv channels and sequence length -> infinity as block programs.

Validation note: MQA models with few key-value heads have a RANDOM init-time limit (spread Var(h)/G for G key heads), so
coordinate checks of head-averaged attention statistics fluctuate by Theta(1) across seeds at any width. (Engine audit
done, no change: the unit-scaling attention constants do not assume uniform attention; they are off by O(1/head_dim) at
fixed head_dim.)

### P0.7.3 Weight reuse and Adam coherence

The gradient-side twin of P0.7.1. A reused weight's gradient sums over its uses: positions, repeated K/V heads, tied
embedding and head, shared QK, tied blocks, tokens routed to one expert; that sum's coherence sets the rules.
Done 2026-10-03 (T3, area `AdamPositions`, `docs/done.md` "T3, optimizer limits"): the sign / Adam first step at K
positions in a Gaussian model, with P_eff = S_qq w / γ² derived. P_eff is defined that way, so this is close to
definitional; the P_eff of a trained network is not addressed, and the hypothesis of `sign_coherent_actions` (engine
finding 6) stays an assumption for a backprop-trained network beyond the TP step. Open:
- derive forward and roles-swapped coherence laws from structural rules and explicit assumptions; the Gaussian block
  model is swap-symmetric, and graph provenance for its covariances is still absent;
- gradient directions that change between steps / EMA mixing acting as a larger P_eff (still a hypothesis);
- distinct-structure shared uses are diagnosed jointly but remain outside the population model;
- see `docs/research/moment_calculus.md` (unverified: reuse statistics, tied-readout self channel).

### P0.7.4 Limits along axes other than width

Every Lean limit is a width limit; round 6 (T1) added depth limits for the pre-norm stack. Template: width limit at a
fixed second axis k, then prove the limit object is Θ(k^e) with e the solver's exponent.
Done 2026-10-03 (T1, findings, `docs/done.md` "T1, depth α on both sides"): depth for α ∈ [½, 1) in the pre-norm
relu-MLP stack. α = 1 holds for Adam and Muon and with learned norm gains; α = ½ holds for weight-independent histories
(`BSym`), and for gradient-based training HDEPTH remains a hypothesis. P0.7.4 propagation routing split; evidence and
limitations: findings 2026-10-15. Open: the init-map certificate for gradient histories, the residual-to-role excitation
certificate for non-laziness (response-energy bound (45)), external Theorems 2--5 (separate branch), multistep training
(the joint ray: task 45 below).

**Joint width-depth ray (task 45; formalization.md "task 45", findings 2026-10-31).** Done: formalization.md "task 45" and
`docs/done.md` "Task 45". Open:
- the α = 1 trained limit beyond one step: T ≥ 2 (one step is done: `trained_limit_joint_ray_alpha_one`, on rays with
  log L = O(n)); the TP moment route gives no rate uniform in program length (the backward product doubles the moment
  order per stage), so it reduces to the L² route;
- backward alignment at c₀ = O(1) (the lower bounds' θ): neither filtration makes the backward increments martingale
  differences for a fixed readout; with a Gaussian readout the alignment is vᵀMv/n with E tr M/n = 1 exactly, so
  missing: the quadratic-form variance, a second-moment bound on tr(M_l)/n − 1, and a uniform-in-l tail (Hanson–Wright);
- α = ½ for gradient histories beyond the linear one-step case (`prefix_linear_one_step_alpha_half`): nonlinear blocks,
  several inputs, T ≥ 2, finite rates; the trained weighted-insertion lemma; α = ½ nGPT; the init double limit n, L → ∞
  (Euler-scheme ODE q' = c0² F(q)) for the single-matrix `Programs.PreNorm` recursion (not closed at finite n; the
  two-matrix relu block is done, `two_matrix_joint_ray`).

**Task 54, two-matrix identity blocks** (formalization.md "task 54"; `docs/done.md` "Task 54 round 4"). Statement of what
is proved, kept as the premise of the open part: T=1 first-block laziness is Gaussian decorrelation for every α∈[½,1]
under the bounded-χ/ray hypotheses, not an α-choice theorem; χ≠0 is required with probability →1. T=2 separation is
proved for matched Gaussian n=L⁴ data and fixed conservative base constants: gap/|true linear term| →0 at α=½
(|lin_½| ≥ 2⁻¹⁴c₀²η₀ w.h.p.) and =Θ(1) at α=1, both at one explicit point, no finite-depth rate; the α=½ absolute gap
→0 for all constants; the learned mean is negative Θ(1) at the matched (explicit) constants. Open: α=1 at base constants
c₀, η₀ = Θ(1) (needs probabilistic signal propagation), tanh blocks. A first-block relative witness replaces the
misleading absolute-threshold claim. First remaining gaps: quantitative signal/propagation bounds for broader α=1
constants/losses, sharp α=½ learned-pairing rate, T≥3 learned moments, trained positive response energy, activation
remainder, uniform loss/optimum control.

**Task 57, long training (#80, `Proofs/UniformInTime/`; formalization.md "long training").** Proved: small-target basin
(η ≤ 1/784, |y| ≤ 2⁻⁷⁹) and order-one targets (|y| ≤ 1, η ≤ 2⁻⁹⁶⁰) for the executed μP tanh net, reduced to the repo's
fixed-time limit with certified first-step feature motion (claims area `UniformInTime`); under Adam for |y| ≤ Y,
η ≤ η₀(ε, β₁, Y) ≈ 2⁻⁵³¹³ (ε = Y = 1, β₁ = 0.9; `adam_uniform_in_time`, p8). Open: several inputs, all-time rates
(`uniform_in_time.md` §8), Adam at a practical η₀ (gaps G1–G3, `uniform_in_time.md` §9). #67 follow-up: #75's
certificate-horizon sandwich (h ≤ H ≤ 4032768·h, H = Θ((log log n / log log log n)^¼); branch `cl-long-training`:
Pivot*, Budget*, HorizonInverse, QuantitativeHorizon, RatePrefix, RateHorizon), to land after #67 as "certificate
growth", not as a long-training result.

**Open from T1:**
- **HDEPTH for gradient histories beyond task 45's α = 1 T-step upper bounds and α = ½ linear one-step case**: extend the
  external width-first result to multiple steps, or construct a diverging witness. External, unverified
  (`docs/research/hdepth_one_step.md`): a depth-uniform, learning-rate-dependent bound for the width-limit analogue of the
  full propagated channel (grown weights included) after one SGD or first-step Adam step, and after two SGD steps for
  tanh (fixed finite nonnegative block-rate multipliers, positive embedding rate; linear, logistic or positive-ε
  normalised-probe loss) and after two actual-Adam steps on the ReLU stack (loss −y, zero or matched ε, no learned gains
  or weight decay); but initialisation-dependent losses give κ = Θ(L) after three SGD or Adam steps, so a theorem must
  restrict to fixed-data terminal losses and prove a drift budget. Also there (unverified): the ordinary-training section
  (a fixed-loss zero-init counterexample) and its 2026-10-16 section (the α = ½ prefix bound for a nonzero-init MLP at one
  input and one SGD step, and a counterexample to per-role lower bounds). The engine exposes whole-channel coherence as
  a stated policy rather than importing the external calculation as a derivation. Open: verification, transfer to the
  finite-width event-truncated statement (needs a depth-uniform Gram error with a loss-modulus term; a 1/n rate is
  false), three or more feature-learning steps, a depth-uniform bound for learned gains beyond one step (shipped pre/post
  channels regression-tested, findings 2026-10-13; the engine's α = ½ rules are the external one-step boundary rates,
  non-lazy through a coherent direct channel, `hdepth_one_step.md` fifth and sixth follow-ups), other losses under Adam,
  the joint ray L ≍ n beyond task 45's cases, and a Lean version.
- **The transformer stack:** done at α = 1 for fixed heads under Adam (`prenorm_transformer_trained_alpha_one`, an upper
  bound on the executed stream's displacement). Open: a growing head count at fixed head size (the value routes cost a
  factor H; external: Λ ≳ log n at Gaussian init, QK-norm insufficient, per-head value normalisation fixes it); α = ½
  (`prenorm_transformer_alpha_half_trained`: the AdamW-trained transformer from the prop channel's prefix bound and O(1)
  own-change depth sums, both still hypotheses): prove them for gradient histories. No depth-independent finite-width
  all-prefix constant exists on an unbounded depth sequence (external, unverified, `docs/research/attention_prefix_bound.md`);
  target the fixed-prefix expectation through the martingale-decoupling certificate (open step: a causal-proxy
  estimate); lemma in `hdepth_one_step.md` (unverified); a finite-horizon $K_\delta(L)$ bound is a separate possible
  target. Lean proves the conditional displacement reduction, two sufficient prefix reductions, the sign-symmetric
  init-map case, and the fixed-rank obstruction. Existing measurements are finite-range evidence only (findings
  2026-10-14); add a preregistered slope test with uncertainty and held-out depths. Cross-type conditions appear
  width-first; the sign-symmetric case is proved only for the init maps in expectation; the own sums need O(L^-½) steps,
  and under the engine's decay an init-forward bound; a positive executed stream-displacement witness for both plain and
  QK-normalised attention (the present witness proves only a conditional bound and nonzero parameter steps); a
  finite-size shipped-path uniformity regression (the former regression used a separate network implementation); Muon
  for the transformer's matrices; RoPE.
- **A nonzero Muon-history witness** (the Muon theorems' only witness is the zero history; one model-generated attempt
  2026-10-22 produced nothing): use the proved shipped rank-one formula/nonvanishing result to construct a deterministic
  non-gradient history satisfying `BSym` and `PNBase0`; a gradient history remains the separate HDEPTH question; mixed
  optimizers beyond Muon matrices + Adam gains; a model with a separate gain channel (P0.8.4).
- **HPOS for t ≥ 1 of `prenorm_t_steps_eps0`** (positivity of the limit norm moments along training): a stated
  hypothesis, discharged only at t = 0, so there is no nonzero-lr Lean instance.
- **External Theorem 4's new parts** (general φ, learned gain Γ, explicit F_T / U_T; unverified source). Parked
  2026-10-22 after two model-generated proof attempts: missing lemma = executed Adam history (`adamDir`, `adamCSMax`,
  rates, horizon) -> induced operator-norm movement bounds of rectangular A, B and the diagonal gain, with explicit dimension factors; then
  compose with the block bound and give a nonzero growing-depth witness.
- **Stream's init-map part (prop) at α = 1:** `prenorm_stream_init_part_one` bounds it by depth^-1/2 under the blocks'
  sign symmetry only (Adam, Muon; not the gain stacks). Open: a nondegenerate witness that the residual's depth^-1/2 is
  attained (independent last matrices), and a certificate for gradient histories.
- **Engine (P0.7.4 partial; init-map / grown-map routing done).** Open: derive the near-identity premise
  (`grown-map near identity`) from the residual transform; a two-amplitude recurrence (init maps' part feeding the grown
  maps' part) so `streamClaims_of_blocks` / `ngpt_sphere_bounds_blocks` cover a nonzero head / input prop part (they
  assume it zero; the engine's nGPT prop is depth^-1/2); derive `ngpt_sphere_bounds_blocks`' `hcheck_c` from the strict
  run's `GROWN_RESPONSE` require (it is re-decided there); hyper_residual now checks it (its nonexpansive-transport
  Gronwall bound is not formalised); depth_push has no check (`grown response unchecked`: a uniform mixture compounds
  as L^(a - 1)); the propagated-channel policy for gradient histories beyond one step;
  attainment of the coherent grown-map sum (momentum, decay, stale state) stays stated. The residual's near-identity
  row bounds the action by the incoming stream change, which the LP holds only as an upper bound: the row binds exactly
  in the evaluation pass, not in the LP. Validation only: the cross-layer coherence of grown-map propagation on a small
  trained pretrained-block or mHC replica. Cost: the fourth channel and one more stream-lowering round in `_solve`
  (runtime: item 12).
- Next cases: sequence length → ∞ (listed as uncovered), then groups, heads and experts.

### P0.7.5 Uniqueness and certification follow-ups

Done (`docs/done.md` "Cloud wave 2 ... T8, uniqueness part 2"; "Desiderata conflict at attention"): uniqueness part 2
and conditional delta-rule diagnostics; T8: both anomalies explained, the two desiderata are constraints, `derive`
reports undetermined objectives, and the engine-order maxima and one-sided gauge cones are certified for the 12 certified
derivations.

- **Desiderata priority / minimum-violation enforcement.** The reusable scan now preserves enforced axes and coupled
  fallback reasons and expands its explicit model-zoo manifest to include `multi_stream`, GQA, tied-depth, lookup,
  detached-head, frozen-copy and dropout variants; it also covers four checked frontend models and five geometry
  presets under SGD, Adam and Muon where applicable. Add the frontier replicas and extend the manifest to the
  remaining model configurations, shipped optimizers and frontend configurations before claiming repository-wide
  coverage. Then, if a real derivation needs priority, decide which desideratum wins and implement exact rational,
  post-checked violation levels with per-stage certificates (the 2026-10-11 attempt minimised LP relaxations only).
  Growing-head-dimension collapse is now an unenforced `attend` nondegeneracy read for fixed head count
  (`docs/done.md`; findings 2026-10-22). Open: select justified O(1) base learning-rate constants on held-out data;
  build and calibrate the `finite_trace` score-change test with disjoint null/alternative seeds; then classify every
  optimizer and determine later-step onset. Uncalibrated SGD step-4 slopes depend on the base constant (findings
  2026-10-22).
- **Lexicographic maximum in the gauge cone.** Determine whether every finite lexicographic maximum lies in the
  certified gauge cone for each shipped derivation; this needs a certified Pareto frontier (the general implication is
  false, `docs/done.md`).
- **Symmetry of the derivation's tensors in Lean.** `uniqueness.symmetry_problems` is Python. Partial: relational
  forward homogeneity for `stream`, `depth_stack`, and `stop_gradient`, with a generated shipped-rule inventory and
  runtime consistency check. Open: forward homogeneity for the remaining rule-model primitives; delta and backward
  homogeneity for every primitive (their shifts depend on parameters, factors, sizes, and channels).
- **A real derivation needing a case split.** Find one and certify it; the branched proof is exercised by a synthetic
  union and a Lean control, but the repository-wide scan remains incomplete as above.
- **Per-term claim attainment.** Needs, per claim term, a configuration-specific attainment argument (not a random
  witness: Sinkhorn's bounded-logit regime and null cotangents show a witness is not sufficient), terms ineligible for
  lower bounds unless witnessed (a 2026-10-12 attempt was reverted). It also needs structured provenance from each
  emitted rule term through desideratum construction, then eligibility from the matching
  `(op, direction, claim, term, role, configuration)` `ATTAINS` entry; terms without a matching configuration-specific
  lower bound must be upper-only. Claim-wide `Claim.unattained` exclusions remain, but are not per-term evidence; a
  2026-10-22 reporting-only attempt was removed because it changed no eligibility.
- **Pinned-SP dropout MLP choice.** There is still a choice between sigma[W_in] and mu[W_h1]. With prior pivots fixed,
  the relaxed LP finds mu[W_h1] unbounded and one exact, non-gauge witness: lowering sigma[W_in] by one also lowers its
  dropout noise and moves a loss read. Open: characterise the exact feasible set and justify a general desideratum
  that orders the choice.
- **Depth alignments.** Derive them from structure (they decide α = 1 against ½ given non-laziness): P0.7.4.

### P0.7.6 First-step constants from the limit

Step 1 done 2026-10-04/05 (T11, `docs/done.md` "T11"; formalization.md "L2 -- first-step coefficients"); the
function-space step per class is predicted to 0.89-1.18 of measured for Adam at widths 64-512. Open (the original
numbering starts at 2; item 1 is gone):
- (2) Muon / HyperP hidden class 0.70-0.91 at d 64-256 (cross-parameter coherence with the population correlation, for
  spectral steps whose divergence weights are not positive); W_v1 / W_o1 over-predicted 1.3-1.7 (Adam), W_k under
  0.7-0.85;
- (3) the population gradient's input-correlated part for every primitive (the derivative of its output energy; only
  lerp has it);
- (4) the covariance spectra of activations and backward signals from the graph (a probe-measured input today,
  `SpectralProbe`; P2.12; probe-conditioned spectra are validation inputs only);
- (5) first-step rules: single-part fixed masks read the visible-key matrix (top-left aligned), zero key / value / query
  positions the two-class, key-centred row law (`softmax.ScoreClasses`; findings 2026-10-29, 2026-10-31). Still
  rejecting, each needing its own law: joint masks; nonzero constant tokens shared across sequences (a random bias_k:
  position concat); heterogeneous nonzero key variances (softmax rows only); rows seeing zero and correlated keys (their
  common score part is a random offset against the zero keys; drawing it in the moment tables would be exact for
  equicorrelated keys); a causal mask with an always-visible appended slot (the frontend refuses rectangular mask
  semantics with appended positions); rows with no visible key ("blocks"); top-k (selector-covariance law); sinks (rows
  are the constant-slot law; `sink_softmax` excludes first steps for the joint per-key attention-mass moments of every
  shared-value and values-gradient term and the sink logit's own gradient law); queries off the loss length
  (`Attend.predict` takes the query count from it); soft-capped scores at unequal extents (no record of which queries
  see each key). A score tensor read by several softmaxes merges their gradients without row moments: dense operands
  take the stated independent rows (not the sum of the readers' `ScoreRows`), zero / unequal positions reject. Gaps
  inside the law: P0.10.3. Feature concat refuses parts of different mean squares (a law per feature); position
  concat of several signal parts needs their cross-part use correlation, which no `Stat` carries. Pool likewise still needs
  output position-count propagation (T -> T // ratio while `StepConstants.uses` remains batch * seq_len). Other
  exclusions are route, depth operations, hyper_residual, sinkhorn, delta_rule, tied/grouped parameters and four
  optimizer transforms, each with its missing joint law stated explicitly (formalization.md "L2 -- first-step
  coefficients": "11 excluded primitive kinds and the 4 excluded transform cases"; `first_step_excluded`).
  `step_constants` raises explicit unsupported errors for depth-tied first-step constants (compose the joint cross-layer
  gradient laws first) and for ops that publish prediction metadata with an output scale (softmax attention under the
  unit gauge: carry the executed output scales through them) (PR #4 review, 2026-10-06);
  - **First-step coverage gate (parked 2026-10-12 after rounds 8-9).** Missing: a variant inventory derived from the
    builders and transforms, asserted equal to the registry, every case run through `first_step`, one exact exclusion
    set, and mutation tests (deleted case, unlisted variant, `None` return, conditional raise).
- (7) Lean: the proved quintic divided difference supplies the executed quintic's repeated-positive scalar formula.
  Open: derive the matrix Daleckii-Krein derivative, its partial trace and normalisation chain rule (including fivefold
  composition and zero singular values); Stein's identity for those weights; the population gradient; the invariance
  sweep (`Primitive.invariance`, `onset.invariant_params`);
- (8) parameter init values the init statistics ignore (`bias` has its rule, 2026-10-31): a random (zero_init=False)
  pool positional bias, depth_read query or sink logit (`predict` reads them at zero), the normalised residual's step in
  `Residual.predict`'s rho, and `provenance`'s parity of a random bias (read as deterministic).

### P0.8 Close the gap between the engine and the formalization (2026-10-03 review)

The Lean rule model is generated from the engine's rule sets for 46 of the 46 kinds (P0.8.2; `docs/done.md` "Task 29").

### P0.8.1 Coverage gate

Gate done 2026-10-03 (`tests/test_rulecheck.py::test_every_kind_is_modelled`: every registered kind is modelled, every
activation modelled or in an explicit not-yet-modelled list; attribute-value serialization (per-kind witnesses on
collected queries and supplemental contexts) and executable protocol-consumption gates added, see `done.md`). Open:
- cross-owner attribute reads are not yet gated independently (a current-op witness can hide a same-name upstream
  dependency); attribute paths outside the tested contexts; upstream contraction-gap diagnostics remain explicitly
  outside the exponent protocol;
- ScoreClip remains explicitly outside the exponent model because its bounded post-step rescaling changes coefficients
  only;
- finish the grouped, shortconv and sink-softmax batch's forward, delta (including grouped emission), backward and sink
  parameter-gradient proofs, graph constructors and concrete Python claim links. Grouped (via linear) and shortconv have
  conditional parameter-gradient theorems, but no concrete claim-to-engine derivations. Routed grown-linear backward is
  modelled and differentially checked, but remains outside the dense soundness theorems.

### P0.8.2 One source for the rules

46 of 46 kinds generated (`done.md`; formalization.md "Rule-level verification"). Open:
- the vocabulary is a closed list mirrored by hand in Lean (`Env.var` / `attr` / `str` / `flag`), with one Var per
  attribute size (`block_size`, `kernel_size`, `rows_size`, `copy_axis_size`); generic attribute reads need `OpInfo` to
  carry an attribute map (a protocol change);
- graph-only diagnostics (`Primitive.issues`, e.g. delta_rule's memory next to a decay gate) are outside the rule
  language and Lean;
- `Under` regime logging (`Derivation.stated` / `param_stated`) is outside the Lean model;
- accumulations (`Primitive.sum_rule`, #41) are Python only: their lengths read the rule sets' expressions
  (`semantics.quantity`), their gains do not;
- the shared gains (`update_gains`, `sum_gains`, `propagation_gain`, `_prune`, `_effective_count`) and the evaluator
  itself remain two implementations (Python / Lean), tied by the differential test only;
- the solver's symbolic (`Affine`) pass is not modelled in Lean: the symbolic affine branch of `Saturate`
  (`_LPContext.minimum`), its auxiliary variable, LP rows and disjunction, and `Flag("factor_unknown")` (dropout's
  derived-ratio requirement, never true in Lean) are Python-only, tested there, and outside `LangSound`;
- soundness (`LangSound.lean`): executable `Saturate` is covered; `reads_sound` is instantiated for every activation
  (its claim's reading a hypothesis), identity rules and the linear op at init; the other ported rules are covered by per-op theorems (which run the
  generated rules) only where one exists (`grep '"<kind>"\|Gen.<kind>' formal/TensorEngine/Proofs`). Open, no per-op
  soundness theorem: `depth_read`, `pool`, `sink_softmax`, `depth_push`, `sinkhorn`, `route`, `delta_rule`,
  `hyper_residual`, and every kind ported after (`mix`, `feature_reduce`, `unfold`, `zero`, `feature_softmax`;
  `score_bias` runs bias's rule set, but the per-op theorems name kind "bias"). Multi-term claim arguments (update
  gains) are read only through a leaf; the leaves are the claims' real inequalities as hypotheses, derived from their
  Lean identities only where the Link*.lean bridges do it for `FwdHyp`.

### P0.8.3 Statement review in every formalization round

Lean checks proofs, not statements; rounds 3 and 5 shipped vacuous or near-vacuous headline statements. Before a round
lands, an adversarial reviewer answers for each headline theorem:
- what exactly it bounds (executed values or the model's decomposition; almost surely or on an event);
- which hypotheses could fail at Gaussian init;
- whether the witness is nondegenerate.

### P0.8.4 Formalization map follow-ups

The map is done 2026-10-04 (`docs/formalization_map.md`, `tools/formalization_map.py`; an integration train
regenerates it, ~20 min; `docs/done.md` "P0.8.4 formalization map"). (a), (b) done (`docs/done.md`). Open, from the map:
- the transformer theorems (`prenorm_transformer_trained_alpha_one`, `_alpha_half_trained`) are about `PNTf` (fixed H,
  head size ∝ width), not `Deep.ops` (heads ∝ width): missing ops lists, builtins and `evaluates` lemmas for
  `deep_transformer(scale_heads=False)` and a ChangeQ of the stream;
- the gain theorems (`prenorm_gain_*`) bound the absorbed network (gain folded into W_a, W_out); the gain network's own
  channels are unproved (needs a gain-norm op in `Rules/`);
- `DEPTH_COHERENCE` is proved only for the gain-free sign-symmetric stacks (`prenorm_stream_init_part_one`);
  `GROWN_MAP_ATTAINMENT` is unproved;
- the coefficient-certificate box (task 25) allows optimizer eps in [0, 1e-8], not the conformance runs' base_eps / T
  = 1e-4 / T.

### P0.8.5 Rule-model drift

Completed; see `done.md` ("P0.8.5 Rule-model drift").

## Open Lean refactors and tooling

The parametric LLN uses one envelope estimate (`Rate.lln_envelope`, `envelope_bad_subset`).
Separate arguments handle frozen comparisons, Borel kernels by restricted absolute continuity,
non-Gaussian entries and outer products. For square programs, only `OuterRate/Shadow` and
`RatesGeneral/ParamMain` also induct on empirical parameters, to track explicit error bounds.
For rectangular programs, `VardimRate/Forward` inducts on empirical Cholesky factors
(`sampleFactor_tendsto_of`).

### Lean helper duplicates (trains 7 and 9 audits)
- tanh: `hasDerivAt_tanh'` / `GenX.hasDerivAt_tanh` / `Univ.hasDerivAt_tanh` / `UniformInTime.Tanh.tanh_deriv`; private
  `Training.tanh_lip` (`AdamMoveLimit.lean`) vs `GenX.lip_tanh`; `continuous_tanh'` / `ActLower.continuous_tanh` /
  `Univ.continuous_tanh`; `GenX.tanh_sq_le_one` / `ActLower.tanh_sq_le_one` (Mathlib `Real.tanh_sq_lt_one`);
  `UniformInTime.D_interval`.
- Gaussian second moments: `Limits.gaussAvg_sq` is a one-line corollary of `GaussMoments.integral_sq_gaussianReal_zero`;
  still re-derived in `UniformInTime.gaussian_square_mean`, `AttnBall/Query/Assembly`, `Soundness/Blocks`; the half-line
  second moments (relu, abs, leaky) are `Core.Moment.{relu,abs,leaky}_second`, decided by the core.
- `Univ/Haar/Witness.isClosed_opNormLe` (per-block `DepthRay.isClosed_opNormLe`).
- Near-duplicates: `CDC.Spec` vs `VardimReal.Spec`, `CDC.Backprop.Stacked` vs `StackedMLP`.
One copy each where the import cost allows.

### TorchLean / FloatLib (later)
github.com/lean-dojo/TorchLean (MIT; arXiv 2602.22631) is a Lean 4 framework for neural networks: typed graph IR with
semantics, verified autograd, CROWN/IBP certificate checking. It depends on FloatLib (proved rounding semantics,
certified intervals). As of 2026-10-01 TorchLean is v0.1.0 with daily API churn. It pins Lean 4.34.0 / Mathlib v4.34.0
(ours: 4.34.1) and builds with warningAsError. It is documented for Windows/WSL; it is untested natively here.
Look into:
- FloatLib for certified interval evaluation in the nondegeneracy certificates (P0.3);
- TorchLean's bound-propagation soundness as the template for rule-level verification (P0.2);
- its layer specs to replace `formal/.../Ops*.lean` once its API settles (or vendor files).
Spike done 2026-10-04 (findings "Noise-scale claim ... (PR #3)", part E; done.md "TorchLean / FloatLib spike"):
**FloatLib builds** against Lean 4.34.1 / Mathlib v4.34.1 (4178 jobs, no warnings), so it can be added to
`formal/lakefile.toml` when P0.3 needs certified intervals. **TorchLean does not build natively on this Windows
machine** (its `dynlibs` C library needs a `cc` that Lake finds); it needs Linux / WSL: re-run the spike there with
`lake build NN`, which may also hit `warningAsError` deprecations on v4.34.1. First step stated: a scratch-directory
spike checking that FloatLib (then TorchLean) builds as a dependency of `formal/` on this machine.
