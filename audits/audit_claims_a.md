# Claim statement audit, claims modules a-l (2026-12-30)

origin/master `b7a039b1a9`, read-only. Nothing built, run or checked out; no proof bodies read. End-to-end effects
(what `Derivation.stated` / `Rule.verification` print) are inferred from code, not executed.

## Scope and counts

- 60 modules `tensor_engine/claims/[a-l]*.py`. Only 14 hold claims the engine computes from (`credit.BRIDGES`):
  attention (10), attention_scale (1), calculus (16), capture (2), chart (1), composition (1), compression (8),
  depthmix (2), dropout (2), elementwise (41), fixpoint_rules (2), grown_map (1), linear (8), lipschitz (3) = 98
  claims, 29 of them credited `rule`. Plus the 7 `credit.TOTAL` claims of these modules. The other modules
  (adam_*, attention_ball/heads/limit, batch_limit, blocks, clt, depth_ray, dyck_*, erf_bridge, filter_*, gate_level,
  gaussian, hyper_*, limits, lora_onset, lr_transfer, ...) are read by no rule and were not audited.
- Result: **no new false-PROVED from a Lean statement.** 1 new credit-accounting gap (N1), 6 new low-severity
  premise / wording gaps (N2-N7), 6 already-recorded defects still live on master (K1-K6).
- Trusted path: grep of `Proofs/{Elementwise,Calculus,Attention,Compression,AttentionScale,Linear,Dropout,Composition,
  Lipschitz}*.lean` and the ops they use for `sorry`, `axiom`, `native_decide`, `implemented_by`, `unsafe`, `opaque`,
  `partial def`: only header-comment hits. The `Axioms/<Area>.lean` files list the audited `_holds` theorems.
- Earlier audits cover much of this set: `results/audit/claim_statements.md` (12-25) and
  `results/fleet200/claims_audit_2.md` (master bbf02df). Items they record are under "Known" only.

## New findings

### N1. Activations without a forward claim are charged to no claim (credit accounting; medium; end-to-end UNCONFIRMED)
- `tensor_engine/activations.py:538,590,642`: `identity`, `gelu_tanh`, `sin` have `forward_claim=None` (comment at
  :588 "no forward claim (output ~ input), attained by claims.ACT_GELU_TANH_LOWER").
- `tensor_engine/defn/rules.py:239`: `value = _by_fn(table, lambda a: a.forward_claim, lambda c: x.value if c is None else claim(c, x=x.value), 0)`:
  the output exponent is the input's, with no claim read.
- `tensor_engine/verification.py` `verified`: a rule is charged as uncredited only per op kind,
  `{f"{op.kind} rules" for op in graph.ops if not of(op).claims}`. `act` declares claims, so a gelu_tanh / sin forward
  adds nothing to `uncredited`.
- Effect: the `[x]` reading of gelu_tanh (GPT-2, Gemma MLPs) and sin can sit under a PROVED coefficient with no Lean
  statement for it. The upper side (`|gelu_tanh z| <= |z|`, `|sin z| <= |z|`) is true but stated in no claim
  (`act_bounded_forward` has no geluTanh / sin conjunct); the lower side is `act_gelu_tanh_lower`, an ATTAINS entry
  that is never in `claims_read`.
- Fix: add the two conjuncts to `act_bounded_forward` and route both activations through it; and charge per read,
  not per kind (a rule branch that reads no claim counts as "<kind> rules").

### N2. `rotated_damping`: a declared SOAP spread changes the exponents and is stated nowhere (missing premise; low)
- Claim `claims/calculus.py:994-1018`: "The rule also passes the rotated fans scaled by (1 - spread) ... that
  reduction is an assumption, not covered"; only `conditional_on=(..., "the spread reduction")` (:996), which demotes
  credit and prints nothing.
- Reader `tensor_engine/calculus.py:3036-3040` (`_sides`): `rotated_out=b_out * (1 - s_left) if self.left else ONE`,
  read by `entry` and `eps`.
- `Rotated.assumes` (`calculus.py:2965-2975`): rank-one branch returns `RANK_ONE_GRADIENT`, `GAUSSIAN_GRADIENT` only
  for `decay`, then `DEGENERATE_EIGENBASIS, STABLE_EIGENBASES`. No `Stated` in `assumptions.py` mentions the spread.
- Case: `Rotated(rank="one", spread=(3/4, 1/5))`: lr and eps exponents depend on both numbers; the user's stated list
  names neither. `RANK_ONE_GRADIENT` is also stated beside a spread that models full-rank statistics.
- No false PROVED (claim `undeclared`, and the transform states other premises). Fix: a `Stated` naming the spread
  values when `_spreads != (0, 0)`.

### N3. `softmax_uniform_init`, `softmax_derivative`: Lean is about causal rows only; read for every mask (wording; low)
- `Generated/Attention.lean:164-173` (and the derivative's conjuncts): every conjunct is `Ops.causalSoftmaxRow q s k`
  with `k ≤ q`.
- Reader `primitives/softmax.py:134-140` reads both claims at `keys=VISIBLE` for every mask in `MASKS` and for
  key-restricted rows (window, blocks, top-k).
- `mask="none"` is the row q = T-1, so it is an instance. An arbitrary visible set is a relabelled causal row, but no
  statement says so; `keymask_restriction` gives the normaliser over V, not the `e^{±2M}/K` weight bounds.
- Both claims are `conditional`. Fix: state the two claims over a visible set V (causal = an initial segment).

### N4. `gain_param_gradient`: identity proved for deterministic x; the engine's x is random (wording; low)
- `claims/elementwise.py:1211-1244`, `Generated/Elementwise.lean:712-719`: `(x : Fin K → Fin n → ℝ)`, only `ξ` random.
- Reader `defn/rules.py:181-182` picks the CLT term under `UNCORRELATED_COPY_GRADIENTS`.
- With x random and dependent on ξ the CLT term needs `E[x_c x_c' ξ_c ξ_c'] = 0`, not `E[ξ_c ξ_c'] = 0`: K = 2, m = 0,
  ξ independent signs, x_c = ξ_c gives E = 4, the formula 2. The Stated's text ("copies' gradients ... pairwise
  uncorrelated") can be read as covering the products; the Lean hypothesis does not. `mul_backward` carries
  `conditional_on=(GRADIENT_INDEPENDENCE,)` for the same step; this claim does not.
- Claim is UPPER / conditional: no credit effect. Fix: add `conditional_on=(GRADIENT_INDEPENDENCE,)` or state the
  identity for `x_c ξ_c` uncorrelated.

### N5. `residual_depth_bound`: stream start is a constant `x0 : ℝ` (over-strong premise; low)
- `Generated/Composition.lean:74-87`: `(L : ℕ) (c α x0 slo shi : ℝ)`. The engine's stream start is random (an embedding
  output); the identity then also needs `E[x0 b_l] = 0`. `roles.mean_zero_writes` ("mean zero given the earlier
  blocks") implies it, but that link is not in Lean. Readers: `defn/fold.py` `summed_forward` (Residual, DepthPush).
- Conditional claim, no credit effect. Fix: `x0 : Ω → ℝ` in L² with `∫ x0 * b l = 0`.

### N6. `keymask_hidden_diagonal`: prose names an upper side that does not bound this exponent (wording)
- `claims/compression.py:242-243`: "Upper side: Cauchy-Schwarz (contract_self_diagonal)". Cauchy-Schwarz gives the
  diagonal's exponent `x`, not `x + overlap` (overlap < 0); Lean has `x + overlap` two-sided only for a lookup with
  distinct ids and mean-zero entries. Claim is LOWER / conditional. Fix the sentence. (Read by one worker; I did not
  re-read the Lean conjuncts.)

### N7. Stale `used_by` (wording)
- `claims/calculus.py:54-55` (`entry_frobenius`) and `:814` (`orthogonal_damping`) cite "calculus.Grafted.eps (the
  grafting damping normalises ||Q2(G)||_F)". `Grafted.execute` (`calculus.py:3342-3347`) has no eps (it raises on a
  zero direction norm) and `Grafted.eps` (:3322) is the min of its parts' eps. The generated Lean doc repeats it.

## Known and still live on master (not new; listed so they are not lost)

| # | claim | bridge | defect | recorded |
|---|---|---|---|---|
| K1 | `act_relu_forward` | rule | Lean is only `relu(c z) = c relu z`; exact reading with no premise; `relu(-exp h)` = 0. `credit.py:20` still `rule`, `positivity.py:875` still `exact` | claims_audit_2.md:30,63; HANDOFF.md:2357 |
| K2 | `contract_self_diagonal`, coherent branch | rule | ρ = Θ(sa sb) only in prose; distinct operands have only the lower side; `contract.py:129-131` states nothing. Addendum: the self branch's L² upper side needs the κ hypothesis of conjunct 3 (bounded fourth moment), which no `Stated` carries (E S_qq itself is exact) | claims_audit_2.md:34, G2.3 |
| K3 | `linear_lookup_rows` | one-sided | `Function.Injective ids` checked by nobody for position-index tables (`param_geometry.py:65`) | HANDOFF.md:2643,2664; fix on `cl-read-share-fix`, dropped from train 7 |
| K4 | `convex_mean_plus_noise` (pool) | conditional | uncorrelated mean-zero values unstated for pool | todo.md:330 |
| K5 | `kronecker_damping` | undeclared | todo.md:784; its recorded reason ("Shampoo never validates eps >= 0") is stale: `torch_optim.py:226` refuses eps < 0; λ = 0 still needs eps > 0 | todo.md:784 |
| K6 | `grouped_member_sum`, `broadcast_backward_sum`, mean-plus-noise family | conditional | constant common part `m : ℝ`; coherent term for identical random members forces Var t = 0 under the uncorrelated hypothesis, so it is outside the identity | audit/claim_statements.md F3, F4 |

Class-level, known: every `_scaling` Prop is exponent arithmetic that holds whatever the op is; it checks the
coefficients' transcription only (claims_audit_2.md "Worst 5" item 5).

## Verdicts

Hypothesis discharge in brief; "stated" = a `Stated` logged through regime / rests / the reader's `assumes`.

| claim | bridge | verdict |
|---|---|---|
| act_relu_forward | rule | known K1 |
| act_bounded_forward | rule | OK: declared UPPER; `∀ i, \|x i\| ≤ R` is needed only by the lower conjuncts, which the rule does not read (lower side = `act_*_lower`, stated) |
| act_sigmoid_forward, act_abs_forward, act_leaky_relu_forward | rule | OK: two-sided pointwise; slope in [0,1] enforced by the registry |
| act_backward | rule | OK: UPPER, all 14 defaulting activations have a conjunct |
| act_lipschitz | one-sided | OK |
| act_hardsigmoid_forward, act_exp_* (9), act_sqrt_* (3), act_relu_change, act_saturating_change | conditional | OK: range / sub-Gaussian / nonpositive / floor premises stated per op (`primitives/act.py` `range_premises`); independence via `ACT_GRADIENT_INDEPENDENCE` |
| mul_delta, add_bound, gain_delta | rule | OK: declared UPPER, no hypothesis; lower side is a separate stated non-cancellation |
| add_backward, residual_backward | rule | OK: derivative identities, no hypothesis |
| reshape_forward, concat_forward, expand_forward | rule | OK: bijection / 0 < K hold by builder checks |
| mul_forward, mul_backward, add_forward, gain_forward, gain_backward, broadcast_backward_sum, residual_forward, reshape_backward_scatter, select_backward_scatter | conditional | OK: each Lean hypothesis stated |
| gain_param_gradient | conditional | N4 |
| select_forward | conditional | known (`tools/formalization_map.py:498`) |
| entry_frobenius, orthogonal_damping | rule | OK (N7 wording) |
| max_norm_step, sgd_momentum, adam_damping, graft_norm | rule | OK: betas equal the Lean hypotheses and `check_betas` runs at `torch_optim.py:221`, `torch_bridge.py:162`; eps ≥ 0 at `torch_optim.py:226`; `B ≠ 0 ∨ A = 0` by the raise in `Grafted.execute` |
| spectral_entry_scale, dual_step, gram_eigenvalue, kronecker_singular_map, adam_step_bound, sign_step | conditional | OK |
| flat_singular_value, kronecker_rank_one | undeclared | OK |
| kronecker_damping | undeclared | known K5 |
| rotated_damping | undeclared | N2 |
| rope_rotation | rule | OK: odd dims refused at trace and execution; norm preservation per row is all the exponent needs |
| contract_self_diagonal | rule | known K2 |
| keymask_restriction | rule | OK: `V.Nonempty` on the conjuncts that need it; empty rows refused by `limit` / first-step (whether `TWO_VISIBLE_KEYS` reaches `stated` not traced) |
| attend_mean_plus_noise, contract_init_forward, contract_backward_keys, contract_backward_queries, attend_backward_values, attend_backward_probs | conditional | OK |
| softmax_uniform_init, softmax_derivative | conditional | N3 |
| block_softmax_weights, block_softmax_derivative, sink_softmax_normalisation, keymask_visible_counts, keymask_attending_counts, attention_score_scale_moment | conditional | OK |
| convex_mean_plus_noise | conditional | known K4 |
| keymask_hidden_diagonal | conditional | N6 |
| linear_lookup | rule | OK: deterministic column selection for `Pi.single J 1`; rule reads only the constant fan_in = 0; typicality of the row is not claimed |
| linear_lookup_rows | one-sided | known K3 |
| linear_init_forward, linear_init_coherent, linear_backward_random, linear_backward_aligned, linear_zero_init_grown | conditional | OK: expectation identities, independence / alignment stated |
| grouped_member_sum | conditional | known K6 |
| dropout_forward, dropout_noise | conditional | OK: builder refuses p ∉ [0,1) |
| residual_depth_bound | conditional | N5 |
| lipschitz_composition, lipschitz_growth_algebra, lipschitz_residual_product | one-sided / undeclared / conditional | OK |
| key_position_null | rule | OK: reads only the per-mask shift facts; a mask without a fact gets no invariance (`softmax.py:149-153`) |
| attained_damping_floor | undeclared | OK: mentioned, not read |
| chart_transfer | conditional | OK: Lean covers the value reading; delta and backward rest wholly on the stated `CHART_LAW` |
| normalized_update_operator, depthmix_uniform_weights, fixpoint_least_candidate, fixpoint_bekic | rule | OK per audit/claim_statements.md and claims_audit_2.md G2.1-2; not re-read |
| depthmix_spread_weights | one-sided | not re-read (claims_audit_2.md D2: label only) |
| TOTAL: mul_backward_adjoint, broadcast_backward_adjoint, linear_backward_adjoint, heads_merge_projection, erf_bridge_float_is_generic, block_train_grad, attention_single_key_zero | exact via TOTAL | harmless: no engine reader, real (non-junk) equations in the four I read; they appear in `Generated/Credit.lean` as `.exact` only |

## Not done
- Proof bodies; the 46 a-l modules no rule reads.
- Soundness of the Python deciders the premises lean on (`measurable.symmetric_input`, `entry_tail`, overlap and
  product-law deciders).
- `linear_init_coherent` read from a grouped contraction (`own_rows` considers only single-use `Linear`): whether a
  premise is stated there. Multi-axis `one_hot` inputs reading fan-in 1.
- Betas mutated after `add_param_group` are not re-checked at step time (seen, not traced).
