# Generality audit 2: detail

Per-finding detail behind `generality_audit.md` (ranks, efforts and closed items live there). Evidence names are tests
in `tests/test_generality_audit_<area>.py`.

## Q-1
- **narrow**: a pool shrinks positions by `compression`, but the hand offsets (`pool.py:259-277`) read an upstream
  parameter's per-use gradient at the loss's per-position size: gradient compression^-1 (executed ^0), eps / SGD lr
  follow.
- **replacement**: a per-tensor position count (the IR's per-position lineage); each use reads its own count.
- **covers**: compressors (CSA / HCA), token merging, strided or set pooling; fuzzer A2 (task 77); Q-2.
- **evidence**: `test_pool_upstream_gradient_does_not_shrink_with_the_block` (asserts the gradient exponent only).
- **files**: `primitives/pool.py`, IR lineage.
## P-2
- **narrow**: `delta_rule.py:312` defaults `memory=ONE` (fixed); with no decay and `erase=False` (unnormalised causal
  linear attention) S_t sums every s <= t, so the memory is the sequence. W_v loses seq^-1 (gets n^-1/2 not seq^-1
  n^-1/2).
- **replacement**: derive memory from decay / erase: none of either gives the graph's key count.
- **covers**: unnormalised causal linear attention, traced (`:526`, frontend never passes memory) and built.
- **evidence**: `test_undecayed_unerased_scan_memory_is_the_sequence`.
- **files**: `primitives/delta_rule.py`, `frontend.py`.
- **closed** (task 91): memory = min(seq, Θ(1) with a decay, dk with erasure), structural without a decay; a
  growing memory on an erasing scan is refused (fails conformance).
## O-2
- **narrow**: `rank="full"` (`calculus.py:1239`, `:1675` Orthogonal, `:1885/:1918` Kronecker, `:2064/:2102` Rotated,
  `dual.py:48`, `update_norms.py:289`) is never checked against `read_rank` (`:1463`) at declared base counts;
  `_rank_cap` (`:1565`) reads full as R >= every fan. Shampoo2 W_h1 (8 uses < width) gets lr n^-1/2 where 1 is right;
  Muon states nothing (fuzzer A1, task 77). Merges A2-1 (vocab < width input-set cap path).
- **replacement**: one rank source: where base counts exist check "full" against `read_rank`, refuse or resolve; graphs
  without base counts keep "full" as a stated assumption.
- **covers**: Shampoo / Shampoo2 / SOAP / Muon / Dual / Balanced / manifold steps on any traced model.
- **evidence**: `test_full_rank_premise_is_checked_against_the_base_counts` x2 (the vocab case asserts only the honoured
  flag; the n^-1/2 vs 1 values are the W_h1 case).
- **files**: `calculus.py`, `dual.py`, `update_norms.py`.
## Q-3
- **narrow**: `norm.py:158-160` passes SCALE for every `Reduction`, but BatchNorm / GroupNorm statistics span batch /
  positions (`couples_slots`, `:31`): a false EXACT_CANCELLATION in `Rule.assumes` (W_w listed cancelled); lr / eps
  unchanged.
- **replacement**: gate SCALE on `couples_slots`.
- **covers**: BatchNorm / GroupNorm (vision, audio) after any weighted read.
- **evidence**: `test_batch_statistics_are_not_per_position_scale_invariant`.
- **files**: `primitives/norm.py`.
## O-1a
- **fixed:** Each transform declares whether it executes a running second moment (`keeps_second_moment`; Grafted ORs
  its parts, wrappers forward it) and its stored statistics (`second_moment_statistics`), read by range and
  compounding independently of `second_moment_sized`: normalising Q / RMS(Q) changes neither the executed EMA nor its
  scale (spheres, LAMB keep their inner's rows, under `INSTANTANEOUS_SQUARE`). A `MomentStatistic` entry adds `terms`
  squares, `read` of them nonzero, summed or averaged, with eps inside each term where the damping sits there (power
  2): its root is max(g sqrt(read), sqrt(terms eps)) (over sqrt(terms) for a mean). A sparse lookup's Adafactor R
  sums 1 read square but vocab eps: with eps ~ g^2 its scale is n g^2, not g^2. Each statistic also carries its
  `support` (the share of entries a step's read columns feed; a lookup's C and per-entry v: read / vocab, the gradient
  row likewise) and its base `counts`: rows are the law on the support. Compounding reads flush and eps from the
  damping's place: only a fused undamped one-square update has a flush law (`flushed_fraction`). Blocks are undetermined:
  their squares and reduction round before the EMA gain (`intermediate-rounding`); eps on sqrt(v)
  compares eps with the flush gradient, eps inside v its root, and the executor adds it to v as its own rounded term,
  so an entry flushes only where eps flushes too (`onsets` intersects both conditions); the fraction helper refuses
  eps inside v (`damped-statistic`). The schedule's refusal reads
  `uncorrected_damped_moment` part by part.
- **refused (r5):** range keeps one stated entry law only for one undamped square per entry: a block's statistic
  (a rounded mean of squares) or eps inside v (a floor) has its exponent but no event rates
  (`Stored.law`). With distinct ids and fixed per-token derivatives, a lookup's read share grows like B, its active
  gradient entries fall like B^-1 and its active column statistics like B^-2. Occupancy and conditional laws in
  general are not derived, so its gradient and statistic rows leave batch open.
  Compounding reading its gradient is undetermined (`sde.sparse_batch_law`).
- **refused (coupled L2):** `Optimizer.second_moment_statistics_for` refuses `coupled-l2-statistic` in range and
  compounding: the executed input is g + lambda W, whose joint scale, support and entry law are not derived. A dense
  weight fills unread columns before the EMA; the data gradient's sparse declarations no longer describe its moments.
- **open**: input scale, entry law and clock of moments of other than the raw gradient's squares (post-moment Q(G)^2,
  Shampoo / SOAP Grams: undetermined rows and conditions, no format placement).
- **evidence**: `test_range_lists_the_executed_second_moment`, `test_declared_second_moment_is_the_executed_state`
  (`tests/test_generality_audit_calculus.py`); `test_factored_statistics_are_stored_as_the_sums_the_executor_keeps`,
  `test_a_damped_factored_moment_on_a_sparse_lookup_sums_eps_over_its_stored_fan`,
  `test_an_undamped_statistic_on_a_sparse_lookup_holds_its_law_on_its_read_columns` (`tests/test_precision_range.py`);
  `test_coupled_l2_moments_refuse_the_data_gradients_sparse_scale_and_support`,
  `test_coupled_l2_statistics_are_refused_for_every_partition_and_consumer` (`tests/test_precision_range.py`);
  `test_a_lookups_batch_law_on_its_read_columns_is_not_derived`,
  `test_an_undeclared_moment_law_has_no_format_placement`,
  `test_a_block_or_floored_statistic_has_no_square_law_window` (`tests/test_precision_range.py`);
  `test_a_damped_statistic_has_no_undamped_flush_fraction`, `test_eps_inside_v_flushes_only_with_it`,
  `test_a_fixed_block_flush_law_refuses_intermediate_rounding`,
  `test_a_fixed_block_mean_rounds_to_the_zero_gain_tie`
  (`tests/test_compounding_bias.py`).
- **files**: `calculus.py`, `relative.py`, `precision/range.py`, `compounding.py`.
## O-1b
- **fixed:** SDE reads `second_moment_sized`. A raw retraction takes the inner Q before retraction, so its second-
  moment clock and moving-beta step-bound assumption carry over. A normalised sphere fixes the step to lr times
  radius, and a tangent step uses the unit-ball LMO, so neither size is set by v; normalised Relative similarly
  divides out RMS(Q). The fixed-radius comment now distinguishes raw steps.
- **evidence**: `test_raw_sphere_adam_schedule_states_the_moving_beta_bound`.
- **files**: `sde.py`, `calculus.py`.
## O-3
- **fixed:** Orthogonal's `lag_response` is None unless its executed filter is fixed: slow memory runs the emitted
  beta1, not `momentum`, so rank-auto validity reports its unproved lag lift instead of using 0.95.
- **covers**: slow-memory Muon / Dual with `rank="auto"`.
- **evidence**: `test_slow_orthogonal_lag_response_is_not_the_fixed_momentum`.
- **files**: `calculus.py`.
## S-2
- **narrow**: when the atlas is not certified (`sampled-on-budget`, unrepresentable map) `_couplings`
  (`solve.py:3496-3591`) reads rays and finite differences; `coupled` stays in `Derivation.coupled`, never in
  `Rule.assumes` (the golden's MoE).
- **replacement**: one `Stated` from `Derivation.coupled` (or the per-axis product with `PRODUCT_KEPT`).
- **covers**: multi-axis rules whose atlas fails certification (MoE granularity x width, deep transformers).
- **evidence**: `test_a_sampled_coupled_rule_is_stated_on_its_rule`.
- **files**: `solve.py` (`derive`, `_held_stated`), `rules_data.py`.
## P-3a
- **narrow**: `attend.py:49` `_score_sizes` requires the softmax's producer to be `contracts_pairs`; one scale op
  (temperature, 1/sqrt(d), softcap) between drops `head-averaged scores`.
- **replacement**: read the contraction behind the scores by `base.pairwise_contractions`.
- **covers**: traced `q @ k.T * scale`, softcaps, ALiBi-style bias paths.
- **evidence**: `test_head_averaged_scores_stated_through_a_score_scale`.
- **files**: `primitives/attend.py`, `base.py`.
- **fixed**: `_score_sizes` reads `pairwise_contractions(scores)`. A factor between contraction and softmax is one Mono, the same for every head, so it cannot break uniformity along heads; the condition reads sizes only, and a per-head factor (`gain(dims=(heads,))`, softcap, ALiBi-like add) keeps its entries on one scale exponent, their spread across heads being what the statement assumes (test: per-head gain). The statement is stated if any contraction behind the scores needs it.
## Q-4 / P-1
- **narrow**: SCALE invariance is declared by hand (`base.py:784`; only norm / route do), not derived from `rescaling`
  (`linear.py:265`, `gain.py:72`, `act.py:141`, `expand.py:77`, `feature_reduce.py:129`). Zero-gradient parameters keep
  an lr and wd (fuzzer A6, task 77); no other coefficient changes. POSITION through affine position-wise ops is the same
  gap, untested.
- **replacement**: base default: SCALE passes to a slot free with degree != 0 in `rescaling` when the op keeps
  positions; primitives keep only what this does not derive (softmax KEYS, bias, key shift).
- **covers**: scalar gain / layer-scale / temperature before a norm, mHC reads through scale / rope / GLU / reshape.
- **evidence**: `test_degree_one_position_wise_ops_pass_scale` (invariance for linear, relu, gain, mean, expand; scale
  via `cancelled`; no test for mul); `test_scale_invariance_passes_through_a_fixed_multiplier`.
- **files**: `primitives/base.py`, `linear.py`, `gain.py`, `act.py`, `scale.py`, `norm.py`.
## P-3b
- **narrow**: `bias.py:118`: a per-head score bias behind a scale reads live, not key-constant (as P-3a).
- **replacement**: pair walk as P-3a.
- **evidence**: `test_per_head_score_bias_behind_a_scale_is_invariant`.
- **files**: `primitives/bias.py`.
- **fixed**: `Bias.invariance` takes `bool(pairwise_contractions(x))` as implicit keys (the P-3a walk).
## P-4
- **narrow**: route marks member share (`support_over`, k/N, `route.py:473-486`) but only `linear.py:384/397` reads it;
  a routed bias counts B gradient terms, not k/N. No emitted coefficient differs; only the precision accumulation report
  reads the count.
- **replacement**: `weight_gradient` in base reads `support_over`.
- **covers**: per-expert biases, gains, lerps (test: bias only).
- **evidence**: `test_routed_weight_gradient_counts_its_members_share` (bias, gain, lerp).
- **fixed**: `weight_gradient` multiplies in `support - support_over.size` and states `support_stated`; linear's copy is deleted.
- **files**: `primitives/bias.py`, `route.py`, `base.py`.
## Q-2
- **narrow**: `position_reduce.py:84-90`, `score_bias.py:42-43` refuse growing means / tables with upstream parameters
  (same missing count lineage as Q-1).
- **replacement**: Q-1's position count (mean over P: gradient g / P).
- **covers**: mean-pooled classifiers, T5 relative-position tables, global pool.
- **evidence**: `test_a_mean_pooled_readout_over_a_growing_sequence_derives` (raises ValueError today).
- **files**: `primitives/position_reduce.py`, `score_bias.py`.
## O-4
- **narrow**: normalise-after-filter is forced fixed by three mechanisms (`calculus.py:2863`, `relative.py:67`,
  `update_norms.py:99`), refusing slow LAMB ("incompatible memory classes slow, fixed"). Its expected B/D is unverified
  (p15).
- **replacement**: the memory class is the filter's clock, never the normaliser's.
- **covers**: LAMB / LARS slow betas, NorMuon-style `UnitRMS(by="actual")`, normalised spheres.
- **evidence**: `test_slow_lamb_is_derived_like_slow_lion`.
- **files**: `calculus.py`, `relative.py`, `update_norms.py`.
## O-1c
- **fixed:** Raw spheres inherit the inner second-moment-sized declaration. Their output grades, first/second clocks
  and memory class are unchanged, hence the same SDE equations give exactly the inner hybrid Adam lr and beta-gap
  exponents. The hybrid refusal tests the retained state (`keeps_second_moment`): a hybrid clock needs a running second
  moment to schedule, whatever sizes the step.
- **evidence**: `test_hybrid_adam_on_a_raw_sphere_is_scheduled_like_hybrid_adam`.
- **files**: `sde.py`.
## S-1
- **narrow**: `solve.py:3795` `MAX_STREAM_ITERATIONS = 200` (also `INTERIOR_SWEEPS`, probe caps `:4398-4400`,
  `crossover.py:138`); non-convergence is reported and falls back to the sound bound. Real models settle in 2 sweeps.
- **replacement**: solve the min-max fixed point by policy iteration.
- **evidence**: none; non-convergence is reported, only contrived scales (n^-29, n^-40) hit it.
- **files**: `solve.py`.
## Q-5
- **narrow**: `route.py:631-662` caps `ROUTED_POSITIONS` / `MEMBER_CHANGE` / `ROUTER_RANK` (0.3 / 0.4 / 0.3) and
  `hyper_residual.py:409` `COPY_DEFICIT_CAP` (0.4) are tripwires at held-out sizes, not bounds.
- **replacement**: shrinking-count `read_rank` with a floor of one term; a spectral share for the router (tasks 86, 37).
- **covers**: every MoE along experts / granularity; hyper-connection copy deficit; Muon / rank-reading steps.
- **evidence**: none (needs measurement; the caps are the evidence).
- **files**: `primitives/route.py`, `hyper_residual.py`.
## Q-10
- **narrow**: `sinkhorn.py:101`: `Graph.sinkhorn(..., eps=2.0)` builds although `BOUNDED_LOGITS` needs 4 exp(8H) eps <=
  1.
- **replacement**: refuse eps >= 1 at build (task 87).
- **evidence**: none (a one-line build check).
- **files**: `primitives/sinkhorn.py`.
## P-5
- **narrow**: `base.py:411` `averaging` has one implementer (`attend.py:72`); the softmax-weighted average is four claim
  families (SOFTMAX_*, feature, depth, sink).
- **replacement**: one averaging law over a declared axis (keys, features, depth).
- **files**: `primitives/base.py`, `attend.py`, `softmax.py`, `claims/`.
## A2-2
- **fixed:** `rank_one_lifts` compares total gain at rank one against the resolved transform: the step's entry per unit
  lr read through the optimizer's own lr (a chain's transform entry, a normalised sphere's radius, a raw sphere's inner
  entry), plus `update_gains`, along the requested axis, with P_eff the declared one. Only the rank-one control moves
  settings tied to the rank (`Transform.at_rank`); a reading pair that changes to or from sign is refused, and so is a
  lift where the resolved eps outgrows the quantity it damps at rank one while the step reads that quantity's size
  (`Expression.powers_of`). Each `Bound` names its parameters and lifts and states the rank reading's premise.
  The one-use premise is per parameter: its gradient-contributing uses per step (`bounds.executed_uses`: batch x sequence x
  broadcast copies, x the blocks a depth-tied parameter runs in; not growing along the axis) must be one; an unknown
  count refuses a nonzero lift (a tied W in 4 layers has executed first-gradient rank 4; even one base layer grows
  on a joint width/depth ray). Parameter-detached applications contribute no gradient terms. A use in overlapping
  stream blocks refuses with `overlapping-stream-blocks` where a rank premise is needed: block membership alone
  does not establish which stream's depth the executor repeats it over. Unchanged actions need no rank exemption.
  Coupled L2 refuses a nonzero lift: the weight can supply full-rank directions.
  Both measurement paths verify proposed lifts from recorded matrix inputs on every execution, refusing mismatched
  or uncountable uses. The lift reads the executed optimizer, which `validate.Executed.first_step` carries.
- **open**: executed unit-RMS / Adam checks at their declared P_eff and general Gaussian-spectrum coverage.
  Raw/unconstrained Shampoo2 is checked on coordinate singular directions, with exact finite-damping correction;
  its flat-spectrum premise remains stated (`docs/todo.md`).
- **evidence**: `tests/test_bounds_rank.py` (control derivations incl. spheres and linear Muon; executed action ratio;
  the damping-regime refusal with its exact finite-eps response; broadcast copies against a one-copy control; depth-tied uses;
  `test_raw_shampoo_lift_matches_a_diagonal_executed_action`,
  `test_only_gradient_contributing_applications_count_towards_rank`,
  `test_overlapping_stream_blocks_need_no_rank_premise_for_an_unchanged_action`,
  `test_coupled_l2_removes_the_grafts_rank_one_premise`,
  `test_measure_validates_executed_uses_of_a_supplied_derivation`,
  `test_module_measure_validates_each_parameters_executed_uses`,
  `test_overlapping_stream_blocks_refuse_a_lift_on_a_joint_width_depth_ray`),
  `tests/test_grades.py` (`test_a_step_reads_its_damped_quantity_at_its_power`).
- **files**: `bounds.py`, `calculus.py`, `assumptions.py`, `update_norms.py`, `validate.py`.
## F-1
- **narrow**: `validate.py:824` module conformance backprops the output sum (rank-one head gradient; measured 1 vs 4
  under CE), the graph path uses CE (`:401`). Documented in `_ModuleRecorder.loss`; = UD10. No verdict divergence shown.
- **replacement**: one declared objective for both paths that executes the loss seed: the linear loss −Σ t·y,
  t ~ N(μ, 1) (findings 2026-11-08 'Conformance's cross-entropy...'; CE and MSE do not); on `cl-audit-frontend-f1`.
- **evidence**: `test_module_conformance_loss_is_not_rank_one_across_rows`.
- **files**: `validate.py`, `frontend.py` (`loss_roles`), `assumptions.py`.
## F-3
- **narrow**: float `sub` raises "unsupported op sub" (`frontend.py:4528`); `x - mean` is misworded as a layout error.
- **replacement**: lower `sub(a, b, alpha)` in the builder (`_Builder.subtract`) as an addition of `-alpha * b`.
- **evidence**: `test_subtraction_traces_as_add_of_a_negation` (parametrised "sub").
- **files**: `frontend.py`.
- **closed**: task 100.
## F-4
- **narrow**: norms are matched as one text template (`frontend.py:1745, 1773, 1827-1890`); manual LayerNorm,
  `h/h.norm`, `.std` / `.var` spellings fail on whichever op comes first.
- **replacement**: match pure one-input subgraphs by value (float64 probes vs registry norms), stating the tolerance /
  eps assumption.
- **evidence**: none isolable: `test_hand_written_layer_norm_is_a_norm` fails at F-3 first (the sub-free spelling fails
  on keepdim broadcast).
- **files**: `frontend.py`, `activations.py`.
## F-5
- **narrow**: every `torch.nn` module is an fx leaf (`frontend.py:3893`); `nn.Softmax` refused, `F.softmax` traces.
- **replacement**: leaf only when `call_module` has a rule; trace through the rest (`is_leaf_module`).
- **evidence**: `test_softmax_module_traces_like_the_function`.
- **files**: `frontend.py` (`_symbolic_trace`, `call_module`).
- **closed**: task 100.
## F-6
- **narrow**: stacks found only by an integer in the parameter path (`_indexed_part`, `frontend.py:2418`); ModuleDict
  keys and root-level `layer0..N` refused.
- **replacement**: pair new parameter-owning children with a base child of equal `_block_graph` signature, by structure.
- **evidence**: `test_depth_stack_found_by_structure_not_by_numbered_names`.
- **files**: `frontend.py` (`repeated_blocks`, `_matches`).
- **closed**: task 100.
## F-7
- **narrow**: a module applied twice shares weights but a Linear bias or LayerNorm gain raises "duplicate parameter".
- **replacement**: `bias` / `norm` / `gain` take the shared-use declaration, or the frontend passes `shared=` for the
  same module object.
- **evidence**: `test_shared_biased_linear_traces`.
- **files**: `frontend.py:3858-3883, 4319`, `graph.py`.
- **closed**: task 100.
## F-8
- **narrow**: a size-1 feature axis does not broadcast (`multiply` `:5257`, `broadcast_dims` `:5355`, `expand` `:6107`):
  per-token gates, float masks, MQA expand (test: the gate only). Overlaps task 80.
- **replacement**: numpy broadcast: product has the other operand's dims; backward sums over copies (as `copies` does
  for positions).
- **evidence**: `test_per_token_scalar_gate_traces`.
- **files**: `frontend.py`, mul / expand primitives.
## F-9
- **narrow**: `repeat_kv` with n_kv == n_rep fails the graph-equals-model check (a refusal, not a wrong graph); `copies`
  / `expand_copies` (`:6107-6165`) read the copy axis from equal sizes.
- **replacement**: take the copy axis from the inserted size-1 axis (axis provenance).
- **evidence**: `test_repeat_kv_expand_with_equal_group_and_repeat_counts`.
- **files**: `frontend.py`.
- **closed**: task 100.
## F-12
- **narrow**: elementwise maps are recognised by registry name (`activations.py` `traced_*`, `frontend.py:4345-4390`);
  `_parameter_operation` (`:2158-2250`) already classifies unknown maps of a parameter numerically. Overlaps task 80.
- **replacement**: classify a data-path map by probe (elementwise, homogeneity degree, boundedness) with Gaussian
  constants from quadrature; exp-like growth stays refused. State the grid / tolerance.
- **evidence**: `test_homogeneous_elementwise_map_traces` (leaky_relu; asserts op kind only).
- **files**: `frontend.py`, `activations.py`.
## UD5
- **narrow**: `frontend.multiplier` along depth axes (mHC), stays in `frontier_primitives.md`; task 87.
- **evidence**: none sourced beyond that note.
## T-1
- **narrow**: `test_attention_mask_signals.py:546-568` `POWERLESS`, `_tested` skips them: 22 cells (kernel 3, rms 2,
  coherence 12, slot 5); the shipped check passes a deliberately wrong prediction there. The 5 slot cells are the gap.
- **replacement**: a paired / residual statistic whose null is the executed covariance.
- **evidence**: none; a named skip is honest.
- **files**: `tests/test_attention_mask_signals.py`.
## T-2
- **narrow**: ~144 slope asserts with hand tolerances (`test_rule_findings.py:104-877`, `test_copies.py:94-95,133-135`,
  `coord_check_axes.py:46`); none is a function of se, sizes or power.
- **replacement**: `slope_null` or `validate.gate` on `Check`s with the exponent read from the derivation.
- **evidence**: none; gates pass, calibration is missing.
- **files**: ~45 test files.
## T-4
- **narrow**: paper tables copied in `test_calculus.py:120-157`, `test_depth.py:14-31`,
  `test_references_completep.py:115`; they can drift from `references.py`.
- **replacement**: `references.py` holds the claim; tests import it and read `KNOWN_DISAGREEMENTS`.
- **files**: those tests, `tests/references.py`.
## T-5
- **narrow**: hand factors pinned by name (`test_hf_transfer.py:337-372` `EXPECTED_ROLES`,
  `tests/test_frontend.py:3437/3445`).
- **replacement**: expected factors from the derived `Rule`; names only select the parameter (`traced.engine_name`).
- **files**: those tests.
## T-6
- **narrow**: `experiments/release/arms.py:409` takes the write role from an lr sign (raises on an Envelope lr); `ROLES`
  restated in `advance.py:30` (and `sweep.py`, not rechecked).
- **replacement**: one structural role (output feeds a depth-scaled `residual` / `stream`; `roles.py`), tuple defined
  once.
- **files**: `experiments/release/{arms,advance,sweep}.py`.
## T-7
- **narrow**: uncalibrated gate constants (`hf_transfer.py:56` `RANGE_MAX, SLOPE_MAX`, `release/analyze.py:163-188`,
  `lora_onset.py:91`); a 3-seed range is a biased sd estimator.
- **replacement**: task 84's calibrated paired verdict.
- **evidence**: none; gates are tested on synthetic data (`test_hf_transfer.py:137-172`).
- **files**: those experiment modules.
## T-8
- **narrow**: hand lr / eps tables in `test_optimizer_state`, `test_calculus`, `test_p06_jupiter`,
  `test_damping_observation`.
- **replacement**: read from the claim / `solve.evaluate`, or label a regression pin with its source.
- **files**: those tests.
## P-6 / Q-9
- **narrow**: fixed-seed Monte Carlo with no stated error: `constants.py:320`, `softmax.py:273-283` (`SAMPLES = 20000`),
  `feature_softmax.py:197-209` `member_overlap`, keymask mask, `newton_schulz.py:47`.
- **replacement**: quadrature (e.g. 1/S = ∫ e^{-tS} dt over i.i.d. logits) or a stated error.
- **files**: those modules.
## P-7
- **narrow**: `delta_rule.py:505` `min(decay, 1.0)` caps silently; reading E[α^(2d)] as RMS^(2d) can be a Jensen lower
  bound, not the docstring's upper estimate (`:500-502`). A decay RMS > 1 needs an unbounded gate, which positivity
  refuses.
- **replacement**: refuse a decay without the bounded-decay certificate.
- **files**: `primitives/delta_rule.py`.
- **closed** (task 91) otherwise: the moments are exact for any decay law with E[α²]ψ ≤ 1 (erasure's ψ),
  stated lower readings for associated gates; a growing state is refused, an uncertified gate is not (finite T).
## P-8
- **narrow**: ~120 `Primitive` members, ~25 single-use; clusters (accumulations, `base.py:668` Gather, `:1210`
  `read_pairs`) describe one fact several ways.
- **replacement**: two descriptions per op: an index map, an algebraic description.
- **evidence**: override counts over `primitives.PRIMITIVES`.
- **files**: `primitives/base.py`.
## Q-6
- **narrow**: route restates mix's weighted-sum law (`route.py:56-163`); their invariances disagree.
- **replacement**: a selection op (top-k mask, exposure) composed with mix.
- **files**: `route.py`, `mix.py`, `claims/routing.py`.
## Q-7
- **narrow**: ShortConv restates the grouped conv's law (`shortconv.py:1-120`, own SHORTCONV_WINDOW claim).
- **replacement**: lower to `grouped_conv` (members = channels) with a causal layout.
- **files**: `primitives/shortconv.py`.
## Q-8
- **narrow**: nGPT residual is a flag (`NORMALIZED`, 42 uses, `residual.py:1-6` admits it should be norm o lerp).
- **replacement**: a stream-norm op composed with `lerp`.
- **files**: `residual.py`, `lerp.py`, `norm.py`, geometry stream.
## Q-11
- **narrow**: kind dispatch: `score_clip.py:99` (`producer.kind == "concat"`), `own_rows.py:93` (`Linear.kind`).
- **replacement**: a score-producer / operand-decomposition hook.
- **files**: `score_clip.py`, `own_rows.py`.
## O-5
- **narrow**: `StepForm` (`calculus.py:226-231`) enumerates SGD / Adam / Muon; claims, `probes.py:92` and
  `coefficient_certificates.py:1479-1600` key on it (AdEMAMix, Adam-mini, Adafactor fall outside).
- **replacement**: per-transform declarations (e.g. a `metric(state)` hook).
- **evidence**: none; a fixed probe also needs AdEMAMix's nested state.
- **files**: `calculus.py`, `probes.py`, `claims/coefficient_certificates.py`.
## O-6
- **narrow**: manifold / constraint / ball kinds dispatched by string in six modules (`torch_optim.py:41, 113, 142-145`,
  `tangent.py:43`, ...).
- **replacement**: `Constraint.retract`, `.normal`, `.lipschitz` on the class.
- **files**: `torch_optim.py`, `tangent.py`, `calculus.py`.
## O-7
- **fixed:** Removed identical SignOrthogonal.execute, torch_precond re-exports and test-only KINDS / chain_direction,
  and Chain.normalises_gradient. Repository callers now use the transform registry, Transform.execute, the entry rule
  or newton_schulz directly; no aliases remain. `TransformGroups` moved into `torch_optim.py`, its only user.
- **files**: `update_norms.py`, `torch_precond.py` (removed), `torch_optim.py`, `calculus.py`.
## S-3
- **narrow**: verdicts / provenance carried as strings and regex-parsed back (`solve.py:2433, 2497, 2506`,
  `_held_stated`, `sde.py:393`). Nothing misattributed today.
- **replacement**: one record type, e.g. `Unchecked(kind, owners, axes, reason)`; base for S-2.
- **files**: `solve.py`, `sde.py`.
## S-6
- **narrow**: the gauge is encoded twice (`Gauge`, `GraphModel(unit=...)` `torch_model.py:102-109`, `base.py:1105`).
- **replacement**: a `Gauge` method splitting the base gain like `multiplier` splits the exponent.
- **files**: `torch_model.py`, `parameterization.py`, `primitives/base.py`.
## A2-4
- **narrow**: an `activation_alignment` override contradicting the derived coherence (`provenance.py:798-815`
  `change_coherence`) is not reported; rules read the global value. Only the unreported contradiction remains.
- **replacement**: state or refuse the contradicting ops, with a structural exemption criterion (not a module list).
- **evidence**: none (no well-defined report form).
- **files**: `assumptions.py`, `provenance.py`, `solve.py`.
## A2-5
- **narrow**: desiderata are stated when applicable, not when binding (`solve.py:2728-2731`; `Derivation.enforced` stays
  empty); `non-lazy tensors` on 118/118 runs, binding in about 2 of 50.
- **replacement**: record per desideratum whether the final solve differs from the upstream-first one.
- **files**: `solve.py`, `desiderata.py`.
## A2-7
- **narrow**: row provenance is still recorded by patching: `nondegeneracy.py:215-220` (`rules.forward` / `delta`,
  `solve._build`, `_LPContext.le`, in one `ExitStack`) and `solver_certificates.py:61-62` (`solve._solve_axis` /
  `_solve`), plus the row regexes. The attribution (`attainment.Symbolic`) uses hooks: `claims.core.attributing`,
  `rules.gain_helper` / `constant_read`, `exponents.maxes_reported`.
- **replacement**: the LP context records (claim, term, channel, stated) per row on emission.
- **files**: `solve.py` (`_LPContext`, `_Channels.emit`), `nondegeneracy.py`, `claims/solver_certificates.py`.
## F-10
- **narrow**: `h + buffer` (growing table) is accepted (`add_loaded_table`, `sampling_drift`), `h * buffer` is refused
  (`multiply`, ~`:5290`); an assumption call, the refusal is loud.
- **replacement**: apply the add path's assumption and drift check to the product, stated.
- **evidence**: `test_growing_buffer_product_follows_the_added_table_rule`.
- **files**: `frontend.py`.
## F-11
- **narrow**: raw `AttributeError` for a tuple-output module (`frontend.py:3686`, e.g. `nn.GRU`) and for float `arange`
  used as data (`:5320 / :4767`).
- **replacement**: dispatch before reading shapes; ids cast to float refused by name as a `FrontendError`.
- **evidence**: `test_unsupported_tuple_module_is_a_frontend_error`,
  `test_position_numbers_as_data_is_refused_with_a_frontend_error`.
- **files**: `frontend.py`.
- **closed**: task 100.
## F-13
- **narrow**: layout capability is a hand op list (`frontend.py:3068-3135`); encoding strings compared in six places
  (`capture.py:203`, `frontend.py:3193, 3200, 4643, 4816, 5689`); dead `ROPE_BASE` fallbacks (`:2059, :3059`).
- **replacement**: each op declares its layouts; one encoding constant; delete the fallbacks.
- **files**: `frontend.py`, `capture.py`.
## F-14
- **narrow**: `SMALL_SIZES`, `POWER_MARGIN` (`validate.py:113, 328`) are stated, not derived or null-calibrated.
- **replacement**: fold into task 84.
- **files**: `validate.py`.
## T-3
- **narrow**: `test_primitive_case` (`test_conformance.py:1063-1075`) is positive only; 22 kinds have a case, 20 are
  covered through shared graphs (`WITHOUT_OWN_CASE` `:1160`). A partial probe found no blind detection for several.
- **replacement**: one parametrised test shifting each primitive's `forward` / `delta` / `backward` by n^±1/2, requiring
  `validate.fired` or an engine refusal.
- **evidence**: probe (not committed): forward shift fires for zero, dropout, pool, unfold only.
- **files**: `tests/test_conformance.py`.
## T-9
- **narrow**: `importorskip` silently skips corpus checks (`test_dropout.py:401-415`, `test_frontend.py:4912, 5786`,
  `test_frontend_moe.py:176, 193`); timm / torchvision / transformers are in `tests/requirements-corpus.txt` only.
- **replacement**: a `corpus` marker that fails when its requirements are absent while selected.
- **files**: those tests, `tests/requirements-corpus.txt`.
## T-10
- **narrow**: budgets measured on the data they gate (`test_rule_findings.py:468` `_NORM_SLOPE_SD`,
  `test_gain_lr.py:137`, `step_constants_cases.py:655, 735`).
- **replacement**: report the model error as an engine-stated approximation with its theory source; test against it.
- **files**: those tests.
