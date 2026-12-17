## 1. Family table

| Order | Family | Entries removed | D | T | Q | Relative effort | Entries / effort | Parallel work |
|---:|---|---:|---:|---:|---:|---|---:|---|
| 1 | A — Scalar programs and execution metadata | 25 | 20 | 3 | 2 | 1 | 25.0 | M, F, K |
| 2 | B — Slot algebra and sign symmetries | 49 | 35 | 4 | 10 | 3 | 16.3 | L, F, P |
| 3 | M — Parameter contractions and counts | 44 | 37 | 2 | 5 | 3 | 14.7 | A, S, K |
| 4 | I — Initialisation and projection laws | 39 | 30 | 6 | 3 | 3 | 13.0 | K, F |
| 5 | S — Scalar bounds and activation facts | 26 | 26 | 0 | 0 | 2 | 13.0 | M, L, F |
| 6 | L — Coordinate transport and physical layouts | 47 | 42 | 3 | 2 | 4 | 11.8 | B, S, P |
| 7 | R — Normalisers and their statistics | 34 | 27 | 2 | 5 | 3 | 11.3 | L, A |
| 8 | F — Stream folds and writes | 27 | 10 | 17 | 0 | 3 | 9.0 | A, B, M, S |
| 9 | K — Pairwise reads and hidden entries | 34 | 28 | 1 | 5 | 4 | 8.5 | M, I, Y |
| 10 | Y — Copy symmetry and centred adjoints | 34 | 21 | 0 | 13 | 4 | 8.5 | K, P |
| 11 | N — Init moments, row floors and stochastic lineage | 32 | 30 | 0 | 2 | 4 | 8.0 | P |
| 12 | P — Claim premises and their discharge | 30 | 8 | 21 | 1 | 4 | 7.5 | B, L, Y, N |
| 13 | H — Finite alternating normalisation | 10 | 0 | 10 | 0 | 4 | 2.5 | All except Y during integration |
| | **Derivation and consolidation subtotal** | **431** | **314** | **69** | **48** | | | |
| 14 | C — New calculus required | **6** | | | | Research | | |
| | **Total** | **437** | **314** | **69** | **48** | | | |

**Recommended first train — A, B, M, I and S, removing 183 entries (42%).** Start A and M independently. B and S can develop their separate analyses concurrently, then integrate the scalar interfaces once. I can start with the existing `Projection` methods while M establishes the shared parameter description.

The effort units estimate implementation and proof scope, not elapsed days. Parallel assignments refer to disjoint derivation functions and override bodies. Give one integrator ownership of `base.py` imports, shared class declarations, `primitive_hooks.json`, and generator output. Two workers deleting adjacent methods from the same primitive should leave those deletions to the integrator.

### Accounting and scope

At `9034377684`, the requested allowlist slice contains **143 hook names and 437 entries**. Two names, `count_dims` and `elementwise`, have zero entries. Counts include inherited overrides, as specified by `tests/test_primitive_hooks.py:27–53`.

There is an existing discrepancy. `certificates` has three allowlisted entries, while `primitives/attend.py:84` and `primitives/mix.py:219` also override it. Those two methods belong in P but receive no additional countdown credit. This is a likely existing O38 failure.

Fourteen hooks have work split across families where necessary. In particular, the table below assigns individual kinds of `copy_backward`, `lineage` and `vanishing_order` separately. No entry is counted twice.

D means the information is already present in the term, existing graph facts, or an existing calculus. It includes implementing a missing general reader of those facts. T means a specific missing declaration must accompany the term or its rule transfer. Q means consolidate the operation into another reader or remove the public primitive hook, retaining any necessary validation. C means the existing analyses cannot establish the claimed result.

This is a static source audit. I changed nothing and ran no tests, builds, derivations or Lean commands. The verification below is proposed work, not a report of passing results.

## 2. Implementation notes

### Shared landing rules

Every family should delete the corresponding declarations and allowlist entries in the same change. Where the old declaration is a class constant, change its consumers to ask about the actual op. Where consumers need information before an op exists, use an annotation-only declaration checked against the resulting term, following `Primitive.surface`.

In particular:

- Use `defn.memo.term_for`, `@fact` for intrinsic term facts and `@dependent` for graph-sensitive facts. Do not cache a result dependent on a refreshed attribute as an intrinsic fact.
- Delete the capability mixins once their readers accept a generic optional result. `BaseValue`, `InitRows`, `FloorRows`, `RowMultiple`, `ConditionalMean` and `KeepsStreamMoment` currently make inheritance part of the semantics.
- Keep the verified decision procedure in `formal/TensorEngine/Core`, with its proof under `formal/TensorEngine/Proofs/Core`. Python should encode the term, supply external evidence and consume the result. An unavailable core must give the conservative answer.
- Use the existing rule vocabulary and claim identities. Do not add a per-kind proof or a second rule model. Do not set `RuleSet.source` on an unported hand-written rule set.
- Coordinate with the owners of the excluded hooks by consuming their results. None of the counts below depends on deleting an excluded hook.

**Common verification for every family:** `tests/test_primitive_hooks.py`, `test_defn.py`, `test_defn_rules.py`, `test_primitives.py`, `test_soundness.py`, `test_code_check.py`, `test_claim_readers.py`, `test_derivation_certificate.py`, `test_behaviour_dump.py`, `test_behaviour_dump_execution.py` and the combined landing suite.

For a behaviour-preserving migration, keep every `tests/golden/derivation/*` shard, `tests/golden/execution.txt`, `tests/golden/execution_rules.json` and `tests/golden/propagation_preregistered.json` byte-identical. Check generated claims, rule language, solver and coefficient certificates, rulecheck claims and credit on the combined head. A discovered correctness change deserves its own explained diff. Never regenerate the execution golden in a worker sandbox.

In the following notes, file names without a prefix are relative to `tensor_engine/`. Test names are relative to `tests/`.

### A — Scalar programs and execution metadata · 25

**Hooks:** `jet` 5, `scalar_function` 5, `scalar_multiplier` 1, `forward_value` 1, `output_factor` 8, `added_table` 1, `recorded` 1, `noise_channel` 1, `dropped` 1, `numeric_args` 1, `elementwise` 0.

**Derivation.** Extend `defn.structure.scalar` and `jet` into one scalar-program reader. Recognise same-coordinate inputs, arithmetic, stopped values, scalar literals, scalar factors and registered activations. Return the breakpoints, exact-series evaluator, possible scalar multiplier and uniform-value evaluator from that one program.

An exact jet may use `Fac` only when its exponent is fixed at zero and its executed coefficient is known. A zero coefficient is a separate exact case. A scalar `Const` needs its executed floating value converted exactly. A table is not a scalar, including a broadcast table with a nontrivial source.

Derive `output_factor` by peeling multiplicative nodes from the output and proving that the same `Fac` multiplies the entire output once. Accept the nested factor in route and the extra reciprocal-count factor in feature reduction. Reject a factor inside a branch, interpolation or draw law.

Carry three missing facts in the execution declarations:

- Offset's external table identifier, alongside its `Const` or `Buf`.
- Dropout's draw channel or sharing convention, available before instantiation to `claims.obligations.draws`.
- Sinkhorn's numeric argument and default on its `Surface`.

Move `dropped` into the frontend's dropout binding. Replace `recorded` with the fixed-leaf reader.

**Files:** `defn/{structure,scalar,pointwise,mask,surface}.py`, `primitives/{base,add,mul,offset,scale,stop_gradient,dropout,sinkhorn}.py`, `frontend.py`, `claims/obligations.py`, `rescaling.py`, and the remaining factor-bearing primitive classes.

**Verification:** `test_entrywise_cones.py`, `test_scalar_domain.py`, `test_scalar_temperature.py`, `test_scale.py`, `test_first_step_lerp_offset.py`, `test_dropout.py`, `test_frontend.py`, `test_numeric_constants.py`, `test_defn_reads.py`. Prove the scalar value/pullback and factor decomposition in `Core/ScalarTerm`, `ScalarAffine` or `Structure`, reusing `ScalarJet` where applicable.

**Risks:** `Add.defn` currently calls `self.jet` to execute torch addition. Break that dependency first. The exact-series `jets.Jet` and the zero/change `defn.scalar.Jet` are different objects. A draw's noise ratio is not an output multiplier.

### B — Slot algebra and sign symmetries · 49

**Hooks:** `linear_inputs` 8, `odd_slots` 8, `flip_sum` 10, `flip_parity` 3, `adds_param` 2, `multiplicative_inputs` 6, `parameter_multiplied_inputs` 1, `bilinear_score` 1, `coherence_sign` 5, `sign_equivariant` 1, `exchangeable_inputs` 4.

**Derivation.** Extend the existing `_degree` traversal to return facts about every slot in one pass over the DAG:

1. Track independent, additive-linear, nonlinear and unknown dependence, plus parity under each input/parameter flip.
2. Addition preserves a common parity. Products and contractions multiply parities. A square removes the sign. Sum/mean and zero-filled linear moves preserve it. A nonzero fill breaks it. Max, selection and value-dependent gates need their own rule.
3. Track which other leaves vary the coefficient of a linear input. Use value-label coverage and the contracted axes to orient weighted sums. Symmetric products give both directions. Symmetric scores give neither.
4. Recognise an input plus an input-independent parameter image for `adds_param`. A gathered parameter addition qualifies. A data-dependent projection does not.
5. Project the existing `measurable.summed`/`odd_in` answer and slice-carry conditions from this result. Delete `flip_sum` as an independent flag.

`exchangeable_inputs` needs a **permitted output relabelling** for concatenation and score transposition. Addition and multiplication have the identity relabelling. The rule must check the count and wiring conditions of the relabelling.

**Files:** `defn/{structure,diff,contractions,pointwise}.py`, `primitives/{base,dependence}.py`, the listed override classes, `measurable.py`, `certificate.py`, `roles.py`, `seeded.py`, `graph.py`, `provenance.py`.

**Verification:** `test_sign_flip.py`, `test_sign_response.py`, `test_measurable*.py`, `test_seeded.py`, `test_readout_coherence.py`, `test_roles.py`, `test_role_gates.py`, `test_exchange.py`, `test_coherence.py`. `Core/Structure`, `Parity`, `Slices` and `Cert` must establish the slot facts used by `odd`, `addends`, `joint` and carry fields. In particular, prove the joint flip statement separately from oddness in one slot.

**Risks:** Slot linearity differs from joint affinity. Parameter maps can change raw-parameter linearity. A selector can change a value's contribution without transmitting a derivative through the selector. Identical tensor inputs must remain aliased. `flip_sum` also controls independence/slicing, so deleting its parity use alone saves nothing.

### M — Parameter contractions and counts · 44

**Hooks:** `param_roles` 10, `param_transposed` 2, `gradient_support` 6, `gradient_outer_product` 1, `propagation_fan_out` 2, `propagation_fans` 2, `gradient_positions` 3, `reads_rows` 1, `first_step_rows` 2, `keeps_span` 2, `refreshed_positions` 1, `base_counts` 3, `update_fan_in` 1, `positions_law` 1, `coherence_count_dims` 1, `count_dims` 0, `weight_norm` 1, `base_gain` 4, `base_factor` 1.

**Derivation.** Build one description of the parameter use from `Param.slots`, labelled primal and adjoint contractions, and the executed view.

- Classify an axis by how its coefficient acts. Contracted against values gives `in`, an independent output index gives `out`, and a shared read/write index gives `diag`. An additive table lookup is an output image even if the implementation contracts against a selector. A pooling logit bias has an output slot and diagonal channels.
- Derive transpose from the stored side that contracts. Distinguish storage orientation from the execution view.
- Read supports from the parameter adjoint. Whole direct application permits `full`. A one-hot, untransposed read permits `columns`. Refuse unproved coverage of crops, transformed storage, routing and windows.
- Compute the three fan views separately: init, propagation and update. A grouped broadcast includes active members in propagation fan-out. A one-hot lookup has effective fan-in one. Depth-read's gradient over sources and query update over features have different fan-ins.
- Use `bases.label_count`, effective use counts, `matrix.window` and `linear.span_rank` to derive finite counts, rank caps and P_eff refreshes. The existing depth-read `effective_positions.mixture` is the finite-use law.
- `base_gain` is the certified reciprocal square root of the relevant executed fan, except lookup. Contract needs an explicit convention saying its fused factor includes inverse-square-root base normalisation. Delta-rule needs its effective coherence horizon separately from its executed span.

Move the convolution patch extraction to the structural window/validation reader. Merge `propagation_fan_out` and `update_fan_in` into named projections of the count record.

**Files:** `defn/{matrix,structure,diff,accumulate,bases,counts,contractions}.py`, `primitives/{base,linear,grouped,depth_read,shortconv,bias,score_bias,pool}.py`, other parameterised primitive overrides, `param_geometry.py`, `effective_positions.py`, `finite_width.py`, `validate.py`, `provenance.py`.

**Verification:** `test_param_geometry.py`, `test_bounds_rank.py`, `test_effective_positions.py`, `test_finite_width.py`, `test_crossovers.py`, `test_backward_scale.py`, `test_lookup_growth.py`, `test_fused_slices.py`, `test_first_step_alignment.py`, `test_tp_grouped.py`, `test_tp_transpose_reuse.py`, `test_propagation*.py`. Prove slot orientation, support and rank implications in `Core/Reads`, `Support`, `Rank`, `Lookup` and `Structure`. The fan computations used for certification must agree with the term's read extents.

**Risks:** The existing `structure.roles` is insufficient for additive and selected parameters. In particular, using its answer unchanged for score bias would count a selector contraction as fan-in. The current sliced-weight base-gain discrepancy is already documented in R10. Avoid a shape-only inference from equal dimensions.

### I — Initialisation and projection laws · 39

**Hooks:** `constant_param` 3, `init` 6, `channel_law` 6, `law` 5, `netsor` 8, `vanishing_order` 3 of 6, `overlap_carry` 8.

**Derivation.** Use a single init interpretation of the term. Start with leaf initialisation, freshness, reuse, lookup and parameter-view facts. Use them to classify identity at init, shift, Gaussian projection, fixed combination, activation image, normalisation and outside-domain.

The matrix part already exists in `defn/laws.py:202–263`. `Projection.limit`, `.channel` and `.order` closely match `MatrixUse`'s overrides. Wire those methods before adding more abstractions. The other `vanishing_order` entry here is a plain entry-preserving reshape.

Declare the default initialiser on the parameter use. Bias, score bias and sink logit use the zero-or-draw policy. Gain and norm use a constant default. Normalised residual has the inverse-base-depth default. Explicit traced distributions and pretrained values retain precedence. `constant_param` becomes a projection of this declaration.

Compile the supported `netsor` and `overlap` fragments from the same classification, preserving their separate theorem domains. A fresh Gaussian matrix's conditions are stricter than the conditions for a law transfer. Include an explicit unsupported reason whenever a fragment refuses.

**Files:** `defn/{laws,queries,netsor_row,structure,matrix}.py`, `init_law.py`, `netsor.py`, `overlap.py`, `channel_law.py`, `certificate.py`, `claims/obligations.py`, `primitives/{base,linear,bias,score_bias,gaussian_input}.py`, and the other affected kinds.

**Verification:** `test_init.py`, `test_init_law.py`, `test_frontend_init_law.py`, `test_channel_law_breakit.py`, `test_netsor.py`, `test_netsor_row.py`, `test_tp_norm_tail.py`, `test_vanish.py`, `test_tp_exact_zeros.py`, `test_claims_net_law.py`, `test_held_init_certificates.py`, `test_order_one_cert.py`. `Core/Overlap`, `Netsor`, `NetsorTerm`, `ScalarInit` and the certificate draw fields need sound compilation boundaries. Follow R10's eventual `Valued` compiler rather than extending the separate row language unnecessarily.

**Risks:** A zero shift may be an identity at init but not during training. A scalar factor and a table multiplier have different NETSOR domains. Preserve fresh-use, transpose, fixed-fan, zero, pretrained, tied and grouped restrictions. The current `laws.matrix` matcher needs a checked domain before general use.

### S — Scalar bounds and activation facts · 26

**Hooks:** `entry_ceiling` 5, `entry_floor` 6, `noncancelling` 2 of 3, `dead_entries` 4, `kinked` 1, `contraction_certificate` 1, `centred_mean` 1, `conditional_mean` 2, `variant` 2, `decided` 2.

**Derivation.** Extend the scalar program's result with strict/non-strict signs, lower-bound growth, flat pieces and possible derivative jumps. Read activation facts from the executed registry member. Read selection support from `Sel` and max from `Red`, including its eligibility mask.

For a positive floor through a sum of length \(n\) with multiplier \(c\), require a positive fixed lower coefficient and nonshrinking \(cn\). For a draw with zero in its support, retain nonnegativity only. For an unknown-sign parameter, use a certified `ParameterMap.sign` if present. A divisor must be proved valid.

Use reflection plus `centred_write` for conditional mean and the existing homogeneous-mean claim for centred mean. The activation regime and scan reducer name determine `variant`. Bind the fixed-scale and selection decisions through `Transfer.decided`, including the assumptions needed by routing.

**Files:** `defn/{scalar,structure,selection,scan,rules}.py`, `activations.py`, `kernel_regularity.py`, `claims/attainment.py`, `primitives/{base,act,scale,gain,add,dropout,feature_reduce,keymask,route,spatial_pool,softmax,offset}.py`.

**Verification:** `test_scalar_domain.py`, `test_activations.py`, `test_kernel_regularity.py`, `test_divisor_zeros.py`, `test_use_sum_noncancellation.py`, `test_nondegeneracy.py`, `test_routing.py`, `test_scan.py`, `test_onset_step_breakit.py`. Extend `Core/Scalar`, `ScalarTerm`, `ScalarInit`, `Divisor` and `Selection` with sign and flatness soundness. Keep exact and executed-dtype results separate.

**Risks:** `Fac` currently crosses the scalar wire as a generic leaf. Its sign and lower growth are missing from that encoding even though the op records them. `Red.first` is missing from ordinary term traversal. A one-signed producer does not imply a one-signed, nonzero product with an arbitrary table.

### L — Coordinate transport and physical layouts · 47

**Hooks:** `held_coordinates` 6, `value_preserving_inputs` 6, `exact_quantities` 3, `layout_map` 4, `output_layout` 5, `layout_preserving` 1 of 2, `tp_layout_transform` 3, `reduction_links` 1, `slice_local_along` 1, `coordinate_scale_input` 3, `derived_extents` 1, `validate_shape` 5, `joins_operands` 1, `lineage` 7 of 12.

**Derivation.** Interpret `Move` as a physical coordinate relation, with forward images, inverse images, multiplicity, extent equations, inserted entries and the ordered coordinates that remain intact. Compose `Bc`, `Drop`, `Radix`, `Aff`, `Gat`, `Mod` and `Cat`. Project different questions from this relation:

- Value preservation needs a source entry for each output entry.
- Exact gradient preservation needs the appropriate inverse multiplicity and an active pullback.
- Held coordinates require an exact coordinate map at the original positions.
- Layout propagation needs the verified output extents. `layout_map` needs the image of a supplied hypothetical layout.
- Coordinate-scale propagation requires an axis to remain unmixed, possibly through a homogeneous operation.

Use this relation for `lineage` on concat, expand, reshape, rope, spatial transform, zero and hyper-residual. Reuse `lineage.placed`, `.copied`, `.regrouped`, `.sliced`, `.paired`, `.spread` and `.merged`. Hyper-residual spreads the transported source cross-stream. A shape-only zero contributes no lineage.

Compile shape constraints from the same instructions: sum of concat extents, integral repeat, crop bounds, rotary half-pair divisibility and table bounds. Declare whether the TP lowering consumes a noncanonical layout for spatial pool, spatial transform and unfold.

**Files:** `defn/{layout,reads,movement,correspondence,term}.py`, `coordinates.py`, `lineage.py`, `physical_layout.py`, `graph.py`, `tp/program.py`, `primitives/{base,reshape,expand,concat,rope,spatial_transform,spatial_pool,unfold}.py`, and the other affected kinds.

**Verification:** `test_physical_layouts.py`, `test_spatial_pool_layout.py`, `test_defn_axes.py`, `test_defn_reads.py`, `test_lineage.py`, `test_lineage_coordinates.py`, `test_frontend_cases_layout.py`, `test_frontend_cases_split.py`, `test_frontend_gather.py`, `test_tp_primitives.py`, `test_fused_slices.py`. Prove relation composition and multiplicity in `Core/TermIndex`, `Reads`, `ReadsDemand`, `Slices` and `Carries`.

**Risks:** `Graph._op` calls `output_layout` before inserting the op into `graph.ops`. Avoid circular dependencies on completed graph state. A repeated batch label, an unplaced axis, a packed channel, and a position slice are distinct cases. Do not use physical shape equality as a proof of coordinate identity.

### R — Normalisers and their statistics · 34

**Hooks:** `eps_dominated` 1, `eps_moment` 2, `eps_statistic` 3, `exactly_scale_free` 1, `floor_rows` 2, `normalised_rms` 3, `projects_backward` 1, `renormalises_output` 1, `row_multiple` 2, `tangential_fraction` 1, `unit_l2_over` 1, `divisor_nonzero` 2, `flat_at` 3, `logits` 4, `normalises` 5 of 6, `order_preserving` 2.

**Derivation.** Walk the term for normalisation sites, including inside a fold step and below a mixture. Return the actual numerator, statistic, reduction groups, centred status, square/root floor, epsilon, live gain and normalised axes. Recognise exponentials over their shared sum, including masked rows and an additional sink term.

`normalise.parts`, `structure.projection`, `laws.radial`, `contractions.centred_source`, `reads.normalizers` and `scalar.divisor` provide the starting point. Derive projection, unit-length, row-multiple and floor consequences from the same normaliser description.

Depth-read and normalised residual need the **conservative scale bound of the composed numerator used by the epsilon claim**. Preserve their current lower-envelope readings and `UNIT` fallback until a stronger result is justified.

Evaluate the statistic subterm on recorded values for validation. Keep the float64 centring roundoff bound and the distinction between sum and mean. Put the tangential fraction in the normaliser validator. `exactly_scale_free` is already `floored(op) is False`.

For flatness, use the activation's dtype-specific derivative certificate or prove that the softmax support has one slot. A finite sink counts as another slot.

**Files:** `defn/{normalise,queries,laws,scalar,reads,run}.py`, `validate.py`, `lipschitz.py`, `primitives/{base,norm,residual,depth_read,pool,softmax,sink_softmax,feature_softmax,dropout,act}.py`.

**Verification:** `test_norm_eps_dominance.py`, `test_norm_exact_invariance.py`, `test_norm_init_certificate.py`, `test_centred_norm_backward.py`, `test_eps_sizes_breakit.py`, `test_eps_damped_onset.py`, `test_divisor_zeros.py`, `test_softmax_moments.py`, `test_feature_softmax.py`, `test_depth_read_moment.py`, `test_lipschitz.py`. Prove the structural results in `Core/Divisor`, `Scalar`, `ScalarInit`, `ScalarJet` and `Reads`. Measurement code remains at the torch boundary.

**Risks:** Finding an internal normalisation does not prove that the output is a normalised row. A floored output need not have unit length. A masked maximum, empty row and finite sink have different divisor behaviour. Do not simplify L2 statistics to RMS by dropping the entry count.

### F — Stream folds and writes · 27

**Hooks:** `capture_write_inputs` 3, `capture_write_law` 1, `capture_write_scale` 3, `stream_depth` 2, `stream_role` 6, `deferred_inputs` 1, `input_composition_depth` 1, `param_is_multiplier` 1, `parameter_scaled_inputs` 1, `param_stated` 1, `premise_reach` 1, `premise_scale_inputs` 1, `depth_share` 4, `state_projection` 1.

**Derivation.** Extend `defn.fold.write` to describe a fold as state, transport, new write, write coefficient, optional projection and depth. Use node identity to distinguish starts, updates and replacements.

| Fold form | Transport | New write |
|---|---|---|
| Stream start | Its own input | None |
| Depth stack start | Singleton stack | None |
| Ordinary residual | State | Factor × branch |
| Normalised residual | State before projection | Factor × step × (branch − state) |
| Hyper-residual | Mixing contraction | Factor × write weights × branch |
| Depth push | Previous stack | New entry |
| Stream map | Replacement | Difference from the old state, where derived |

Use this record for write scales, input roles, depth of composed mixing, objective deferral, stream multipliers and retained premises. Use the existing one-block and full-depth `depth_rules` readings for `DepthShare`.

Additional facts needed:

- All six stream kinds need a pre-binding stream role for frontend and claim enumeration, checked against the `Fold`.
- Depth push, hyper-residual and residual need the capture-law projection of the new write, distinguishing value operands from coefficients.
- The four updates need the claim describing how their writes sum or why that sum is unavailable.
- Normalised residual needs the imposed-scale operand and the transport-premise scope.
- Depth-read needs its existing `STATE_DIRECTION` claim attached to the recognised history mixture.

**Files:** `defn/{fold,contractions,rules,program}.py`, `primitives/{base,stream,stream_map,residual,hyper_residual,depth_push,depth_stack,depth_read,__init__}.py`, `capture.py`, `roles.py`, `graph.py`, `solve.py`, `frontend.py`, `claims/obligations.py`.

**Verification:** `test_depth.py`, `test_depthmix.py`, `test_depth_law.py`, `test_depth_tied.py`, `test_stream_map*.py`, `test_stream_fixed_point.py`, `test_stream_gradient_fixed_point.py`, `test_stream_sweeps.py`, `test_capture.py`, `test_imposed_scale.py`, `test_objectives.py`. Prove the structural state/write decomposition and scope in `Core/Structure` and the relevant certificate fields. The depth statements should instantiate existing depth claims.

**Risks:** `Fold.operands` contains the step only. The state is separately visited by `term.walk`. A stream-map carries input 1 while its state is input 0. Hyper-residual capture uses the branch's law and the coefficient's scale. A normalised residual cannot claim the unnormalised accumulated write energy.

### K — Pairwise reads and hidden entries · 34

**Hooks:** `hidden_after` 11, `key_consumed` 1, `key_inputs` 1, `pairwise_key_inputs` 1, `own_position` 1, `pair_inputs` 2, `pair_pullback_inputs` 1, `pair_restriction` 1, `visible_key_extent` 1, `visible_keys` 3, `contracts_pairs` 1, `convex_read` 2, `declared_regime_reads` 1, `spread_heads` 2, `averaging` 1, `stated` 4.

**Derivation.** Extend the existing `defn.keys.Keys` result with the pair-coordinate relation, potential diagonal, finite support cap, direct versus pullback-preserving pair inputs, per-hidden-value action and row-emptiness evidence.

Interpret zero and negative infinity separately. Preserve the distinction between `KEPT`, `NARROWED`, `RELEASED` and unknown. Compose the hidden action with the finite sign evidence from S. A sum of restricted zero weights requires a union, with a possible empty row under cancellation. A concatenation along keys combines support differently from a concatenation along queries.

Recognise score construction and weighted sums from the labelled `Ein`. Use `key_sum.over_keys`, `score_sizes` and the uncontracted feature labels for score regime diagnostics and head-spread premises. Attach the existing probability-row energy and value-gradient claims to the attend-shaped averaging transfer.

Replace the four special `stated` overrides with the common statement collection from the hidden-action and loaded-table facts. Retain all remainders and the existing premise ordering.

**Files:** `defn/{keys,reads,key_sum,scalar,contractions}.py`, `index_maps.py`, `primitives/{base,keymask,softmax,sink_softmax,attend,contract,concat,mix,reshape,add,offset,scale}.py`, `claims/coefficient_certificates.py`.

**Verification:** `test_keymask_diagonal.py`, `test_attention_block_grid.py`, `test_spread_attention*.py`, `test_score_row_law.py`, `test_defn.py`'s singleton-key case, `test_defn_reads.py`, `test_liveness_zeros.py`, `test_lean_differential_attention.py`, `test_coefficient_certificates.py`. Extend `Core/ScalarKeys`, `ScalarKeysApi`, `Reads`, `Selection` and the pair-related certificate facts. Prove support, diagonal and hidden-value claims under the actual mask semantics.

**Risks:** Negative infinity cannot be handled by the real-valued term evaluator alone. A reduction can keep a position axis while consuming a key axis. A position permutation can preserve the set of pairs while invalidating restriction pullback. Do not lose the current singleton-key cap, intersection checks or graph-build order.

### Y — Copy symmetry and centred adjoints · 34

**Hooks:** `carries_copies` 13, `copy_flow` 5 of 6, `copy_axes` 1, `repeats` 1, `equivariant_at` 2 of 3, `permutes` 3, `copy_backward` 9 of 12.

**Derivation.** For each output feature axis, determine whether its slices evaluate the same expression over corresponding operand slices. Track all linked inputs, independent draw indices, parameter indices, fixed tables, inserted entries and reductions. A fixed table may vary outside the axis. A grouped statistic may commute with a subgroup of permutations without commuting with every permutation.

Derive exact copies by substituting each known copy axis into that expression. `Bc` creates copies. `Bc` followed by `Radix` can create repeated groups. Joining identical parts can preserve copies. A scan loses its scanned feature axis. For hyper-residual, recognisably constant transport uses the existing defect result.

Delete `carries_copies`. Its only consumer is the default `copy_flow`, which should use this per-axis result.

For `copy_backward`, reuse `diff.adjoint`, `structure.centered`, `copies.jacobian` and `bilinear_centered`. Compute
\[
J^\mathsf{T}g_{\mathrm{centred}}+
\bigl(\delta J\bigr)^\mathsf{T}g.
\]
The nine cases are attend, contract, mul, feature reduce, lerp, ordinary/normalised residual, rope, softmax and sink softmax. A reduced sum's pullback is constant over its reduced copies. Lerp and sink softmax need parameter-relative variation.

**Files:** `defn/{reads,structure,diff,scalar}.py`, `copies.py`, `primitives/{base,__init__,expand,concat,bias,scan,hyper_residual,rope,lerp,residual,softmax,sink_softmax}.py` and the remaining flag owners.

**Verification:** `test_copies.py`, `test_copy_sum.py`, `test_copy_ties.py`, `test_streammix.py`, `test_first_step_mhc.py`, `test_first_step_lerp_offset.py`, `test_upper_attainment*.py`, `test_lean_differential_hyper_residual.py`. Prove copy preservation and permutation compatibility in `Core/Ties`, `Reads` and `Slices`. Use the term VJP soundness theorem for adjoint structure and prove any new centred-scale decision in the core.

**Risks:** Copy constancy, permutation equivariance and constant Jacobian are three different statements. A constant output can have a varying Jacobian. Keep the zero-initialised per-copy matrix refusal. `primitives/__init__.py:68–78` currently requires the public copy rule to live in the primitives package, so retain the generic entry point there while moving the derivation.

### N — Init moments, row floors and stochastic lineage · 32

**Hooks:** `base_value` 14, `init_rows` 7, `keeps_stream_moment` 2, `premised_retention` 2, `retains_along` 2, `lineage` 5 of 12.

**Derivation.** Introduce one init reading that transports the existing `Base` and `measurable.Rows` facts through the recognised term shapes and carries their evidence. Maintain exact, upper, lower, unit and premised results separately, together with centred axes, `mean_over`, and the dependencies of each bound.

- Activation and radial cases already exist in `queries.base_value`. Act and norm currently count because they inherit the mixin.
- Identity, stopped values, uniform nonzero scaling, exact coordinate bijections and equal repetition transport the appropriate components.
- A centred fresh write preserves a lower moment. An independent projection preserves the appropriate RMS and rewrites centred axes.
- A mixture with known conditional weight mean gives a lower bound over a known mean axis. Pool's current shared-fresh-projection lower bound remains conditional on its existing premises.
- Read stream retention from F's transport/write decomposition. Carry the mixing defect, retention function and spread axis as one optional result. `retains_along` is a projection of that result.

The other five lineage entries are bias, score bias, linear, grouped and norm. Use M's stored-axis map for draw sources, I's projection evidence and the existing provenance sweep for transpose reuse and norm-only coupling. Fixed-group centring and growing-group normalisation require different lineage operations.

**Files:** `defn/{queries,laws,bases,fold}.py`, `primitives/{base,stream,hyper_residual,residual,mix,pool,linear,bias,norm}.py`, other mixin owners, `lineage.py`, `measurable.py`, `provenance.py`.

**Verification:** `test_pool_base_value.py`, `test_pool_shared_gram.py`, `test_norm_init_certificate.py`, `test_depth_read_moment.py`, `test_held_init_certificates.py`, `test_measurable*.py`, `test_lineage*.py`, `test_provenance.py`, `test_eps_sizes_breakit.py`, `test_stream_fixed_point.py`. Prove new floor/retention decision rules against `Core/Moment`, `ScalarInit`, `Parity` and `Slices`. Reuse the existing stochastic claims for the numerical inequalities and state their premises.

**Risks:** A lower bound on the input moment alone cannot be pushed through an arbitrary concave normalisation as a lower bound. A tied projection need not be fresh. Keep the distinction between an input premise and a newly introduced premise in `base._bases`. Do not equate the numerical `predict` law with an exact certified base bound.

### P — Claim premises and their discharge · 30

**Hooks:** `capture_stated` 4 of 5, `certificates` 3, `change_coherence` 5, `eps_refused` 1, `first_step_reads_along` 2, `issues` 3, `post_solve_premises` 4, `unattained_inputs` 3, `upstream_stated` 5.

**Derivation.** Extend `defn.rules.Transfer` with structured premises belonging to a particular rule result. Each record identifies the existing claim, its operand bindings, when it is read, its evidence source, and whether failure is reported, refused or left as an upper bound.

Do not replace these hooks with a record of arbitrary per-kind callback functions. Instantiate a small set of shared checks over recognised contractions, selections, normalisations, copies, concatenations and folds.

The missing declarations are:

| Fact | Kinds |
|---|---|
| Joint capture-independence obligation and guard | delta_rule, mul, pool, route |
| Correlation axes actually consumed by the first-step formula | mix, hyper_residual |
| Diagnostic claim and failed-condition reporting scope | delta_rule, residual, route |
| Solved-scale premise and its supporting tensor/claim | depth_read, keymask, norm, residual |
| Which result of an upper-bound claim is used only one-sidedly | hyper_residual, mix, norm |
| Upstream premise subject and optimizer dependence | concat, mix, norm, route, stream_map |

Existing structural discharge can handle the matrix independent-use, contract product-law and selected-coordinate certificates. Include the two unallowlisted `certificates` overrides identified above. Derive change-coherence reports from contraction operands, trained flags and active propagation claims. Merge route's `eps_refused` into the selected-normaliser failure check.

**Files:** `defn/{rules,selection,scan,normalise,matrix,key_sum,fold}.py`, `measurable.py`, `capture.py`, `step_constants.py`, `bound_types.py`, `claims/attainment.py`, `solve.py`, `primitives/base.py` and the contributing primitive modules.

**Verification:** `test_assumption_reach.py`, `test_premise_lint.py`, `test_release_premises.py`, `test_stated_hypotheses.py`, `test_structural_premise_violations.py`, `test_upper_attainment*.py`, `test_capture.py`, `test_readout_coherence.py`, `test_rule_memo.py`, `test_coefficient_certificates.py`. Discharging an obligation or narrowing its reach requires proof in the relevant `Core/Cert`, `Attained`, `Coherence` or factual decision module. Pure message formatting needs no new theorem.

**Risks:** Preserve phase, direction, operand and failure polarity. Diagnostics used only for reporting can remain lightweight. A premise discharged for one gradient must not disappear from a different gradient. Existing `Transfer.decided` takes only `op`, whereas route's decisions also require assumptions.

### H — Finite alternating normalisation · 10

**Hooks:** Sinkhorn's `capture_stated`, `copy_backward`, `copy_flow`, `equivariant_at`, `fixed_sums`, `layout_preserving`, `mixing_bound`, `noncancelling`, `normalises`, `numeric_scales`.

**Derivation.** This is the one remaining kind needing a term. Represent a bounded iteration of row and column normalisations, with a shared DAG or bounded iteration instruction. Match the actual execution at `torch_ops.py:62–69`, including the initial addition of epsilon after the softmax.

The additional declaration is the finite alternating-normalisation contract, containing the two axes, iteration count and epsilon schedule, checked against the existing `SINKHORN_EXECUTED` and column-sensitivity claims. Expose exact column sums only for zero epsilon. Use the existing defect and retention bounds for positive epsilon. Read composed depth from F, rejecting conflicting requirements.

This family is classified T on the assumption that the existing claims remain the mathematical justification. A derivation of stronger iteration-uniform sensitivity or cancellation properties would be separate calculus work.

**Files:** `defn/{term,reads,scalar,run,normalise}.py`, `primitives/sinkhorn.py`, `copies.py`, `setup_plan.py`, `solve.py`, `formal/TensorEngine/Core/{Term,Reads,ScalarTerm}.lean`.

**Verification:** `test_lean_differential_sinkhorn.py`, `test_claims_sinkhorn_sensitivity.py`, `test_sinkhorn_first_step.py`, `test_numeric_constants.py`, `test_streammix.py`, `test_hdepth_adversary.py`, `test_copy_ties.py`. Prove the bounded iteration encoding and its structural summaries against the executed schedule. Ensure read analysis is linear in the shared DAG or bounded-step representation.

**Risks:** R10 records exponential read expansion for naïve unrolling. Also, a row-normalised matrix followed by a finite number of column steps is not generally doubly stochastic. Preserve the precise direction of the sum guarantee and the fixed versus growing matrix-size distinction.

### C — New calculus · 6

| Hook | Kinds | Entries | Missing result |
|---|---|---:|---|
| `copy_backward` | mix, hyper_residual | 2 | Centred coefficient-gradient calculus for contractions, including common/noise contributions, target axes and the scale-invariant quotient. |
| `vanishing_order` | delta_rule, shortconv, rope | 3 | Small-ball lower bounds for recurrent products and sums, shared random filters, and arbitrary coordinate subsets of rotations. |
| `radial_inputs` | delta_rule | 1 | Joint near-zero control of a recurrent value and its directional derivative, sufficient to justify inverse-moment integrability. |
| **Total** | | **6** | |

These are deliberately outside the 431-entry implementation estimate. The existing per-case formulas are useful conjectures or theorem instances. A term matcher alone would not establish them.

## 3. Full hook table

Reader paths are relative to `tensor_engine/`. `p/` abbreviates `primitives/`, `d/` abbreviates `defn/`, and `c/` abbreviates `claims/`. `B` means `primitives/base.py`. File extensions are `.py`. Comma-separated numbers are separate lines in the same file.

The reader column lists direct engine consumers, including internal primitive consumers, validation and soundness probes. It excludes unrelated attributes of the same name, such as `Derivation.stated`, `Tail.law`, `Geometry.gradient_support` and `DepthShare.init`. The generic inventory and override checks in `tests/test_primitive_hooks.py:27–60,141–147` apply throughout.

For split rows the class column gives counts in each class. The family column in the notes indicates where to implement the change.

| # | Hook | Entries | Class | Readers | Note |
|---:|---|---:|---|---|---|
| 1 | `added_table` | 1 | T | frontend:8395,8396 · soundness:1361 | A. Offset needs its external table name on the fixed leaf. |
| 2 | `adds_param` | 2 | D | affine_lineage:61 · certificate:199 · measurable:275 · B:2710 | B. Input plus parameter-only image, including gathered score bias. |
| 3 | `averaging` | 1 | T | c/coefficient_certificates:1251 | K. Attend needs the probability-row energy and conditional-law claim on its value slot. |
| 4 | `base_counts` | 3 | D | effective_positions:127 · finite_width:295,329 · solve:7745,9732,9754 · B:756 | M. Extend `bases.base_counts` with labelled fans, finite uses, routing share, cap and rank. |
| 5 | `base_factor` | 1 | T | torch_model:507 · tp/program:616 | M. Contract's convention includes \(1/\sqrt{\text{base contracted size}}\). |
| 6 | `base_gain` | 4 | D | rules_data:563 · torch_model:193 · B:2873 | M. Effective contraction fan. Lookup is one, shortconv uses taps, depth-read uses query features. |
| 7 | `base_value` | 14 | D | B:2339,2383,2386 | N. Extend `queries.base_value` with exact moves, projections, conditional means, writes and existing retention bounds. |
| 8 | `bilinear_score` | 1 | D | score_clip:183 · soundness:791,1001 · update_norms:844 | B. Two activation operands, independent query/key free labels, contracted feature suffix. |
| 9 | `capture_stated` | 5 | T | capture:189 | P4/H1. Joint-law premise on delta, product, pool and selection. Bounded logits on Sinkhorn. |
| 10 | `capture_write_inputs` | 3 | T | capture:186 · roles:315 | F. Declare write-law subjects for push, transported and normalised writes. |
| 11 | `capture_write_law` | 1 | T | capture:183 | F. Residual's normalised write reads the difference law before projection. |
| 12 | `capture_write_scale` | 3 | D | capture:202 · p/hyper_residual:322 · p/residual:272,330 | F. Scale the write subterm, including the learned step and coefficient factors. |
| 13 | `carries_copies` | 13 | Q | B:1607 | Y. Fold into the per-axis copy-preservation proof. The flag is used only by `copy_flow`. |
| 14 | `centred_mean` | 1 | D | roles:249 · p/act:257 | S. Executed homogeneous activation with nonzero even part and the existing mean claim. |
| 15 | `certificates` | 3 | D | measurable:403,413 · p/attend:86 · p/mix:222 | P. Bind measurable evidence to contraction premises. Two additional actual overrides are absent from JSON. |
| 16 | `change_coherence` | 5 | D | provenance:1382 | P. Read growing contraction, trained operands, matrix provenance and configured alignment. |
| 17 | `channel_law` | 6 | D | channel_law:141 | I. `Projection.channel`, known zero shift, identity and entry-preserving moves. |
| 18 | `coherence_count_dims` | 1 | T | provenance:1211 · rules:241,251 | M. Delta-rule needs the effective memory used by the moment reading separately from executed horizon. |
| 19 | `coherence_sign` | 5 | D | provenance:1682 | B. Registry monotonicity/oddness, additive shift, and matrix PSD action. Keep the own-update distinction. |
| 20 | `conditional_mean` | 2 | D | B:2805 | S. Activation reflection under a fresh symmetric write, or input mean plus scalar literal. |
| 21 | `constant_param` | 3 | Q | certificate:121 · init_law:52 · seeded:351 · soundness:1387,1388 · c/attainment:317 · c/obligations:807 · B:2816,2826,3044 · p/__init__:102 | I. Derive from the initialisation declaration. Preserve explicit traced-law precedence. |
| 22 | `contraction_certificate` | 1 | D | p/delta_rule:336 · soundness:1100,1115,1125–1127 | S. Executed scalar activation's existing float32 contraction claim. |
| 23 | `contracts_pairs` | 1 | D | index_maps:777 · soundness:1449 · B:1445,2954,3239,3279,3308,3346 · p/keymask:121,579 | K. `Ein` creates distinct query/key positions from two positional sources. |
| 24 | `convex_read` | 2 | D | p/keymask:85 | K. Extend `derived_keys.read` with value-weight contraction and key-axis concatenation. |
| 25 | `coordinate_scale_input` | 3 | D | score_clip:166 | L. Preserve independent coordinate scales through an unmixed homogeneous coordinate map. |
| 26 | `copy_axes` | 1 | D | absorption:82 · copies:75,93,109 · provenance:2158 · roles:655 · soundness:676,678 | Y. Broadcast-created axes, optionally grouped repetitions. |
| 27 | `copy_backward` | 12 | D9/T1/C2 | rules:701 · solve:10885 · c/attainment:703 · p/residual:220 · p/__init__:73–76 | Y9/H1/C2. Existing centred adjoints, Sinkhorn iteration, then mix and hyper coefficient-gradient calculus. |
| 28 | `copy_flow` | 6 | D5/T1 | copies:65 · onset:238 · soundness:710 · p/bias:193 · p/concat:153 · p/scan:58 | Y5/H1. Coordinate substitution plus shared-parameter and transport evidence. |
| 29 | `count_dims` | 0 | D | certificate:107 · rules:210,234 · d/accumulate:121 · B:1342,1352 · p/position_reduce:142 | M. Already term-derived. Remove the empty JSON entry. |
| 30 | `dead_entries` | 4 | D | kernel_regularity:62 · soundness:897 | S. Flat activation pieces, proper selections and competitive max reductions. |
| 31 | `decided` | 2 | D | solve:1785 | S. Known finite fixed scale and `selection.parts` plus the existing route decision checks. |
| 32 | `declared_regime_reads` | 1 | D | B:674 | K. `key_sum.score_sizes` and `grows_apart` already describe the diagnostic. |
| 33 | `deferred_inputs` | 1 | D | solve:2932 | F. Coefficient of a transported old state, outside the new write. |
| 34 | `depth_share` | 4 | T | linting:270 · solve:11151 · p/hyper_residual:350 · p/residual:68 | F. Declare the accumulation/transport theorem of push, hyper, residual and replacement writes. |
| 35 | `derived_extents` | 1 | D | liveness:527 · p/concat:326 | L. `Cat` imposes a sum-of-extents equation. |
| 36 | `divisor_nonzero` | 2 | D | B:1529,1693,1705 · p/feature_softmax:200 · p/norm:614 · p/pool:306,332 · p/route:568 · p/softmax:211 | R. Extend `scalar.divisor` to the actual visible slot set of softmax and pooling windows. |
| 37 | `dropped` | 1 | Q | frontend:6672,6799 · p/dropout:220 | A. Frontend construction helper. Move out of the primitive API. |
| 38 | `elementwise` | 0 | D | index_maps:196,199 · kernel_regularity:53 · param_geometry:507 · parts:590 · roles:267 · seeded:302 · soundness:185 · B:619,1397 | A. Already `pointwise.same_coordinates`. Remove empty JSON entry. |
| 39 | `entry_ceiling` | 5 | D | B:3145 | S. Propagate nonpositivity through scalar arithmetic, draw, signed map and positive reduction. |
| 40 | `entry_floor` | 6 | D | B:3131,3144 | S. `scalar.lower` plus sign and growth of executed multipliers and nonempty reductions. |
| 41 | `eps_dominated` | 1 | D | onset:289 · c/attainment:325 | R. Evaluate the normalised fold's pre-normalisation numerator under zero inputs. |
| 42 | `eps_moment` | 2 | T | parameterization:201 · solve:9552,9554,9561,10041 · soundness:1346 · validate:1988,2008,2069,5426 · B:1721,2404,2418,2465,2493 | R. Depth-read and residual need the chosen conservative numerator-scale envelope. |
| 43 | `eps_refused` | 1 | Q | p/route:415 | P. Inline the selected-denominator failure into the upstream premise check. |
| 44 | `eps_statistic` | 3 | Q | validate:1948,5360 | R. Validation-only execution of the recognised normalisation statistic, including roundoff. |
| 45 | `equivariant_at` | 3 | D2/T1 | copies:110 · B:1593,1607 | Y2/H1. Fixed-table axis constancy, plus the alternating normaliser. |
| 46 | `exact_quantities` | 3 | D | affine_lineage:71 · frontend:5494 · B:1215 | L. Separate forward, delta and transpose identities. Broadcasting changes the last one. |
| 47 | `exactly_scale_free` | 1 | Q | p/norm:519 | R. Exactly `floored(op) is False`. |
| 48 | `exchangeable_inputs` | 4 | T | graph:966 · soundness:852 | B. Declare admissible output relabellings. Add/mul need identity, concat a block permutation, contract a query/key transpose. |
| 49 | `first_step_reads_along` | 2 | T | step_constants:1800 | P. Mix and hyper-residual need the correlations actually consumed by their first-step formula. |
| 50 | `first_step_rows` | 2 | Q | validate:6356 | M. Move the window-patch observation to validation. The similarly named function used by sink softmax is unrelated. |
| 51 | `fixed_sums` | 1 | T | rulelang/vocabulary:161 · soundness:1136 | H. Executed last normalisation axis and zero-epsilon exact-sum claim. |
| 52 | `flat_at` | 3 | D | onset:623 · solve:6078 · soundness:1259,1271 | R. Certified constant-point derivative or singleton support in depth-read/pool. |
| 53 | `flip_parity` | 3 | D | measurable:200 · p/spatial_pool:250 · p/spatial_transform:180 | B. Sum parity unless projected, max-selected or shifted by a nonzero fill. |
| 54 | `flip_sum` | 10 | Q | measurable:233,248,326 · B:1740 | B. Replace the flag with the common-parity and joint-slice theorem. Preserve all three consumers. |
| 55 | `floor_rows` | 2 | D | B:2414 | R. Axes of the same statistic whose lower moment supports the epsilon claim. |
| 56 | `forward_value` | 1 | D | onset:189 | A. Extend `scalar.uniform` with literal addition, preserving exact and executed values. |
| 57 | `gradient_outer_product` | 1 | D | bounds:242 | M. `diff.adjoint` and `structure.outer_product`, with supported complete matrix sides. |
| 58 | `gradient_positions` | 3 | D | B:1963,1971 | M. Matrix `POSITIONS`, or the query update's declared effective-use count. |
| 59 | `gradient_support` | 6 | D | param_geometry:536 · seeded:272,282 · B:1094 · p/linear:569 | M. Parameter read coverage and adjoint support. Preserve lookup orientation and crop refusals. |
| 60 | `held_coordinates` | 6 | D | affine_lineage:73,77 · solve:4012 · p/delta_rule:277 · p/reshape:745 | L. Identity, ordered permutation or provable row-major regroup of the value-preserving slot. |
| 61 | `hidden_after` | 11 | D | index_maps:759,761 · soundness:1477 · B:1397,1493 · p/softmax:344 | K. Extend `ScalarKeys` with separate zero/negative-infinity transfer and actual multiplier signs. |
| 62 | `init` | 6 | T | torch_model:466 · tp/program:607 · B:2671 · p/bias:144 · p/sink_softmax:208 | I. Default init distribution and residual base-depth scaling on the parameter declaration. |
| 63 | `init_rows` | 7 | D | measurable:514 | N. Existing `Rows.summed`, `.fresh`, `.kept`, `weakest` and projection/slice evidence. |
| 64 | `input_composition_depth` | 1 | D | p/sinkhorn:169 | F. The transport matrix of a fold composes over the fold count. |
| 65 | `issues` | 3 | T | solve:8643 · soundness:1120 · B:910 | P. Conditional diagnostic records on recurrence, normalised-write and selection claims. |
| 66 | `jet` | 5 | D | affine_lineage:88,89 · entrywise_cones:110 · p/add:46 | A. Extend `structure.jet` to supported literals and fixed factors. Decouple Add's kernel first. |
| 67 | `joins_operands` | 1 | D | solve:10428 · B:1149 | L. A top-level disjoint `Cat` of the operands. |
| 68 | `keeps_span` | 2 | D | p/linear:87 | M. One shared affine feature map plus a possible single shift direction, with no prefix-varying coefficient. |
| 69 | `keeps_stream_moment` | 2 | D | p/hyper_residual:262 · p/residual:311 · p/stream:112,115 | N. Centred write plus preserved state/mean and transport evidence. |
| 70 | `key_consumed` | 1 | D | B:3314 | K. `Reads.key_consumed`, including an integer pick of a physical key axis. |
| 71 | `key_inputs` | 1 | D | B:1419,3314 · p/reshape:530,533 | K. Retained key label and physical position-selection map. |
| 72 | `kinked` | 1 | D | kernel_regularity:32 | S. Competitive max has a derivative jump. `soundness:919` probes scalar breakpoints indirectly. |
| 73 | `law` | 5 | D | provenance:705 · p/score_bias:101 · p/spatial_transform:144 | I. `Projection.limit`, random/zero shift and variance-uniform coordinate movement. |
| 74 | `layout_map` | 4 | D | lipschitz:309 · p/reshape:606 | L. Apply the labelled layout transformation to an externally supplied layout. |
| 75 | `layout_preserving` | 2 | Q1/T1 | B:580 | L1/H1. Scan's flag is bypassed when a term exists. Sinkhorn needs its iteration term. |
| 76 | `lineage` | 12 | D | provenance:708,713 · p/bias:104 · p/concat:307,311 · p/norm:536 | L7/N5. Coordinate images and placements, then draw sources, norm coupling and transpose reuse. |
| 77 | `linear_inputs` | 8 | D | copies:381 · provenance:1579,1583 · roles:242,413 · seeded:139,153,185 · soundness:750 · B:1733,2708,2731 · p/route:202 | B. Extend `_degree` for masks, fixed denominators, one-hot inputs and mapped parameters. |
| 78 | `logits` | 4 | D | validate:6079 · B:201 | R. Direct exponential normaliser input, propagated through an independent mask or value identity. |
| 79 | `mixing_bound` | 1 | T | p/hyper_residual:178,243 · p/mix:536 | H. Finite alternating-normaliser claim, axes, epsilon and composition depth. |
| 80 | `multiplicative_inputs` | 6 | D | absorption:92 · roles:963 · soundness:998 | B. Coefficient dependence of a linear value term, including selection and normalised weights. |
| 81 | `netsor` | 8 | D | netsor:76 · p/gaussian_input:16 | I. Compile supported identity, combination, activation and Gaussian-matrix nodes with theorem-domain guards. |
| 82 | `noise_channel` | 1 | T | index_maps:760 · measurable:196 · roles:116,149,193,443,467,581 · solve:2543 · soundness:1371 · c/obligations:805 · B:3046 · tp/program:934 | A. Draw-sharing metadata for dropout. Kind-level draw enumeration needs it before an op exists. |
| 83 | `noncancelling` | 3 | D2/T1 | soundness:1030 · p/hyper_residual:188 · p/scale:159 | S2/H1. Strict one-sign evidence, preserving nonzero scale and handling alternating normalisation. |
| 84 | `normalised_rms` | 3 | D | lipschitz:789 | R. Execute the identified numerator and grouped RMS, including centring and interpolation. |
| 85 | `normalises` | 6 | D5/T1 | soundness:1433 · B:2080 | R5/H1. Logit-source slots and normalisation count from the exp/sum site. |
| 86 | `numeric_args` | 1 | T | frontend:2928,4595,4641,5157 | A. Sinkhorn surface needs a numeric epsilon binding, positional index and default. |
| 87 | `numeric_scales` | 1 | T | setup_plan:94 · solve:7690 | H. Positive-epsilon retention schedule, inverse composed depth, with conflict refusal. |
| 88 | `odd_slots` | 8 | D | certificate:159 · effective_positions:180,187 · measurable:230,274 · provenance:2501 · soundness:801 · B:1740,2704,2707,2710,2779,2788 | B. Slot parity, including radial projections and active fold value. Exclude nonexistent slots. |
| 89 | `order_preserving` | 2 | D | rules:649 · soundness:1151 · p/route:197 | R. Strictly monotone unary image, or exp divided by a common positive denominator along the compared axis. |
| 90 | `output_factor` | 8 | D | frontend:8814 · rescaling:235,294,340 | A. Exactly one scalar `Fac` in the multiplicative output spine. |
| 91 | `output_layout` | 5 | D | graph:713 · p/unfold:63 | L. Extend `layout.output_layout` with physical views, packed projections, concatenation and fixed spatial transforms. |
| 92 | `overlap_carry` | 8 | D | overlap:41,105 | I. Compile P36 role, contracted axes and position map from init/read structure. Encoded through certificate:168. |
| 93 | `own_position` | 1 | Q | p/keymask:486,517,565 | K. Merge diagonal-inclusion predicate into the mask-support reader. |
| 94 | `pair_inputs` | 2 | D | B:1402,1414,3284 · p/mix:271 | K. Operand relations retaining pairs through `Cat` and weighted contraction. |
| 95 | `pair_pullback_inputs` | 1 | D | solve:1578 · B:2957,3242,3399 · p/keymask:582 · p/mix:276 | K. Require unchanged query and key maps before propagating a restriction backward. |
| 96 | `pair_restriction` | 1 | D | B:1490,3246 | K. Mask predicate, visible counts, matched own positions and diagonal evidence. |
| 97 | `pairwise_key_inputs` | 1 | D | B:3350 · p/reshape:533 | K. Canonical pair layout plus query pick or nonscalar key selection. |
| 98 | `param_is_multiplier` | 1 | D | solve:6517 | F. Parameter multiplying a branch difference inside a renormalised update. |
| 99 | `param_roles` | 10 | D | input_set:137 · param_geometry:149 · soundness:763,1020 · validate:6361 · B:1071 | M. Stored-slot incidence and algebraic role, distinguishing additive, selector and value contractions. |
| 100 | `param_stated` | 1 | T | solve:5098 | F. Normalised residual's transport claim applies to the repeated block's parameters. |
| 101 | `param_transposed` | 2 | D | backward_scale:87 · capture:381 · param_geometry:527 · provenance:1308,1790,1932 · roles:800 · seeded:256 · p/linear:267,565 | M. `structure.transposed` using the contracted stored side. |
| 102 | `parameter_multiplied_inputs` | 1 | D | absorption:84 · index_maps:197 · roles:966 · soundness:1017 | B. Derive the gated contribution after separating the carried stream from the interpolation write. |
| 103 | `parameter_scaled_inputs` | 1 | T | solve:2095 | F. Normalised residual's imposed-scale convention applies to the branch. Distinct from algebraic multiplication. |
| 104 | `permutes` | 3 | D | copies:143 · p/bias:201 · p/expand:37 · p/norm:475 | Y. Prove simultaneous permutation compatibility, excluding crops, grouped repeats and split normalisation groups. |
| 105 | `positions_law` | 1 | D | finite_width:415 | M. Recognise the depth-history mixture and use `effective_positions.mixture` at the finite build. |
| 106 | `post_solve_premises` | 4 | T | solve:4781 | P. Bind solved-scale checks to depth-read, key selection, norm and residual claim subjects. |
| 107 | `premise_reach` | 1 | D | solve:4852 | F. Feedback closure of a replacement fold reaches its block's final output. |
| 108 | `premise_scale_inputs` | 1 | D | solve:2340 | F. For a normalised copy write, request its initial state and current state. |
| 109 | `premised_retention` | 2 | D | p/hyper_residual:265 · p/stream:112,120 | N. Existing mixing retention function and checked write conditions. Residual inherits the empty result. |
| 110 | `projects_backward` | 1 | D | kernel_regularity:65 · soundness:941 | R. Recognise `structure.projection` inside the fold step. |
| 111 | `propagation_fan_out` | 2 | Q | p/linear:241 | M. Merge into the propagation fan record, preserving grouped broadcast multiplicity. |
| 112 | `propagation_fans` | 2 | D | provenance:1637,1675 · solve:6985 | M. Effective fan-in and gradient-side fan-out from the contraction's active labels. |
| 113 | `radial_inputs` | 1 | C | p/norm:1029 | C. Prove bounded directional derivatives relative to the recurrent output near zero. |
| 114 | `reads_rows` | 1 | D | tp/program:821 | M. Plain unbatched one-hot matrix read, a single complete lookup dimension and supported execution. |
| 115 | `recorded` | 1 | Q | p/offset:77 | A. Replace with `Const`/`Buf.recorded` extraction and explicit unknown. |
| 116 | `reduction_links` | 1 | D | rules:200 · p/feature_reduce:82 | L. Use each `Red.over` label's physical input slot and attribute origin. |
| 117 | `refreshed_positions` | 1 | D | B:2018 | M. Remove coherent prefix multiplicity, cap by proven span rank and preserve incomparable-count diagnostics. |
| 118 | `renormalises_output` | 1 | D | onset:1383 · roles:728 · c/attainment:324 · p/norm:563 | R. Output is the projected numerator of the fold, with the right squared-moment statistic. |
| 119 | `repeats` | 1 | D | provenance:2560 | Y. `Bc` followed by radix packing of source and copy axes. |
| 120 | `retains_along` | 2 | Q | p/stream:39 | N. Project the axis from structural retention eligibility. Residual inherits no eligible axis. |
| 121 | `row_multiple` | 2 | D | measurable:538 · p/norm:422 · p/scale:133,136 | R. Same nonzero factor for the entire requested row, with known gain and no centring. |
| 122 | `scalar_function` | 5 | D | affine_lineage:68 · entrywise_cones:52 · measurable:233 · onset:1364 · scalar_maps:59,90,111 · soundness:255,870,919 · B:1281,1370 · p/route:199 · p/scale:170,189 | A. Same-coordinate scalar program, no varying table, parameter or draw. Preserve breakpoints. |
| 123 | `scalar_multiplier` | 1 | D | affine_lineage:63 | A. Exact coefficient and fixed monomial of the one-input scalar program. |
| 124 | `sign_equivariant` | 1 | D | measurable:234,266 | B. Certified uncentred, unsplit sum-of-squares projection along the named axes. |
| 125 | `slice_local_along` | 1 | Q | p/reshape:656 | L. Incorporate trailing-product equality of a sliced regroup into the coordinate relation. |
| 126 | `spread_heads` | 2 | D | lipschitz:441,452 · p/attend:221 · p/contract:244 | K. Free head dimensions shared by the score or value-weight contraction. |
| 127 | `state_projection` | 1 | T | solve:11138 | F. Attach `STATE_DIRECTION` and the distinguished stack-state subject to the history mixture. |
| 128 | `stated` | 4 | Q | measurable:397,410 · provenance:1546,1560,1562 · solve:4021,4794,4893 · validate:5947,5985,6135 · p/concat:170 | K. Merge released-zero and loaded-table premises into common statement collection. Preserve `beside`. |
| 129 | `stream_depth` | 2 | D | bounds:179 · bound_types:265 · depth_law:165,166 · linting:278 · lipschitz:534 · param_geometry:489 · provenance:2194 · solve:705,9476,11243,11317 · torch_model:87 · validate:1836 · p/hyper_residual:176 · p/norm:142 · p/residual:258 · p/stream_map:73 | F. Read the start `Fold.count`. |
| 130 | `stream_role` | 6 | T | absorption:40,59,73 · affine_lineage:59 · bound_types:254 · copies:96,159,184 · depth_law:165 · effective_positions:175 · entrywise_cones:52 · frontend:4199,4240,5215,8800 · graph:558,567 · input_set:89,94,121 · linting:266 · onset:139,154 · provenance:603 · roles:66,235,312,400,670,706,734,735,743,760,823,844,872 · rules_data:302,304 · score_clip:60 · seeded:125 · separable:35 · solve:2587,5729,9475,10141,10152,10357,10363,10380,10445,10606,10641,10659 · validate:1237,4618 · c/attainment:356,358 · c/obligations:178 · B:508,2762,3048 · p/norm:133 · p/residual:93 · p/stream:22,36 · p/__init__:147 · tp/compare:782 · tp/program:621 | F. Pre-binding start/update declaration checked against fold identity. Stream and depth_stack start. Push, residual, hyper and stream_map update. |
| 131 | `tangential_fraction` | 1 | Q | validate:5929 | R. Norm validation statistic. Compute from the normaliser's grouped numerator and applied gain. |
| 132 | `tp_layout_transform` | 3 | T | tp/program:910 | L. Spatial pool, spatial transform and unfold need a declared physical-to-tape layout conversion. |
| 133 | `unattained_inputs` | 3 | T | bound_types:323 · c/attainment:258,268 · p/hyper_residual:292 · p/mix:367 · p/norm:430 | P. Declare claim-result polarity and operand use for the coefficient gradients and norm backward. |
| 134 | `unit_l2_over` | 1 | D | soundness:1070,1100,1115,1125–1127 · p/delta_rule:292 | R. Unit-gain, ungrouped L2 projection with its actual floor premise. |
| 135 | `update_fan_in` | 1 | Q | finite_width:246 · p/depth_read:249 | M. Named update fan on the same count description. Depth-read's query fan is its features. |
| 136 | `upstream_stated` | 5 | T | solve:4853 | P. Attach the concat, copy-invariance, norm-group, selection-boundary and stream-transport premise scopes. |
| 137 | `validate_shape` | 5 | D | torch_model:158 | L. Generate concrete extent constraints from slice, concat, repeat, rotation and index-table instructions. |
| 138 | `value_preserving_inputs` | 6 | D | affine_lineage:71 · roles:598,670,709 · seeded:185 · solve:4010 · soundness:1169 · c/obligations:177 · B:508,934 · p/residual:45 | L. Identity activation, stopped value, entry movement, start and replacement fold. Preserve pre-binding identity checks. |
| 139 | `vanishing_order` | 6 | D3/C3 | p/norm:1060 | I3/C3. Linear/grouped already have `Projection.order`. Plain reshape transports the order. Recurrence, filter and rotation need small-ball results. |
| 140 | `variant` | 2 | D | nondegeneracy:320 · c/attainment:103,779,780 · B:1146 | S. Registered activation plus active regime, or prefix reducer. Replace override discovery in claims. |
| 141 | `visible_key_extent` | 1 | D | B:3386 | K. Mask extent with proven singleton-row tightening, including grouped top-k. |
| 142 | `visible_keys` | 3 | D | p/add:97 · B:2990 | K. Union and emptiness for addition and concat, sink-softmax support. |
| 143 | `weight_norm` | 1 | D | lipschitz:706 · p/bias:267 | M. Apply the term's parameter crop before `use_norm`/`norm_value`. |
| | **Total** | **437** | **D314 / T69 / Q48 / C6** | | **143 hook names** |

### Reader qualifications

Several superficially plausible readers would give misleading conclusions:

- `soundness.py:919` reads `scalar_function`, not `kinked`. The actual `kinked` reader is `kernel_regularity.py:32`.
- `rules.py:666` reads `Dependence.logits`. It does not directly call `Primitive.logits`.
- `soundness.py:1041–1064` checks graph-level entry bounds. The direct dispatch to the primitive occurs in `base.py:3131,3144–3145`.
- `claims/obligations.py:177,805` and `claims/attainment.py:779–780` inspect identity or override availability. These are real consumers even though they do not operate on ordinary instantiated ops.
- `primitives/sink_softmax.py:183` calls the softmax module's `first_step_rows` function. It is unrelated to `Primitive.first_step_rows`.
- `frontend.py:6707` calls a frontend helper. Its primitive dispatch occurs at `frontend.py:8395–8396`.

I found no positive-count hook in this slice whose entire observable function can safely be discarded without looking at another consumer or replacing its evidence. The Q savings chiefly remove duplicate facts, capability flags and validation methods from the primitive API.

## 4. Suspected bugs

### High priority

**1. The O38 allowlist appears stale for two newly added certificate overrides.**

`tests/primitive_hooks.json:23` contains `contract`, `grouped` and `linear`. `primitives/attend.py:84–87` and `primitives/mix.py:219–224` define additional `certificates` methods. Both classes inherit a different implementation from `Primitive`.

The inventory in `tests/test_primitive_hooks.py:44–60` should report them as new overrides. The recent change `3b6e945265` is the relevant history to inspect. Convert both to the shared premise discharge in P before adding any allowance.

**2. `Scale.noncancelling` ignores the actual scale or table.**

`primitives/scale.py:156–159` simply forwards its producer's answer. `Scale.defn` at lines 69–93 permits multiplication or division by a table, and `Scale.scale` at lines 101–108 permits a zero base factor.

A strictly positive input multiplied by `[1, -1]` is no longer one-signed. Multiplication by zero is no longer nonvanishing. `primitives/hyper_residual.py:186–194` uses this answer to admit a model whose forward scale could otherwise be undetermined.

Require a certified, uniform, nonzero sign for the entire executed multiplier, with the necessary magnitude bound. Add both counterexamples to the soundness boundary cases.

**3. `Scale.netsor` drops coordinate-dependent multipliers.**

`primitives/scale.py:151–154` emits `Combine((ctx.factor(op),))` for every fixed factor. The term at lines 69–93 can also read a table, loaded buffer, shifted reciprocal square root or division. Those executions differ from a scalar combination.

The consumer at `netsor.py:76` needs a refusal for nonconstant tables, or a new supported instruction with a matching width theorem. The existing scalar-function guard at `scale.py:184–185` already distinguishes much of the required domain.

**4. Normalised residual's two parameter-input hooks conceal different meanings.**

The term at `primitives/residual.py:125–135` contains
\[
h=x+fw(b-x).
\]
Both inputs enter the parameter-dependent part. `parameter_multiplied_inputs` and `parameter_scaled_inputs` at lines 411–415 both return `(1,)`.

For the imposed-scale reader at `solve.py:2095`, branch-only may be intentional. For the algebraic modulation readers at `roles.py:966`, `index_maps.py:197` and `absorption.py:84`, the state coefficient also varies with \(w\).

Check a graph in which only the stream-side producer trains. Derive the two answers independently. A blind merge would encode the ambiguity permanently.

**5. Class-level default initialisation can disagree with the executed traced law.**

`gain`, `norm` and `residual` declare `constant_param = True`. Yet `base.py:2849–2855` draws a random tensor when `param.init_law == "normal"`. Conversely a normally random primitive can have a traced constant.

`base.py:2816,2826` and `primitives/__init__.py:102` account for explicit laws. `soundness.py:1387`, `seeded.py:351` and some claim enumeration paths read the flag directly.

Classify each reader as needing the default law or actual law. The actual-law consumers should share one resolved result.

**6. Matrix fan calculations can use storage extents instead of executed extents.**

`primitives/linear.py:185–208` binds potentially different dimensions for a parameter view. `summed_side` at lines 58–61, `base_gain` at 519–523 and `defn/laws.py:246–250` recover dimensions from the stored parameter.

The sliced-weight example in `docs/todo.md:81–83` makes the error concrete. Eight executed terms from a stored fan of sixteen give different unit-scaling constants. M must preserve both extents and establish which each claim uses.

### Structural and proof-boundary concerns

**7. The existing `structure.roles` default disagrees with several overrides.**

`defn/structure.py`'s `roles` returns all-diagonal when it finds no parameter contraction. That would classify an ordinary additive bias as diagonal, whereas `primitives/bias.py:67` correctly describes an output-only parameter.

For `score_bias`, the parameter is read through a selector contraction (`score_bias.py:41–53`). Its row is contracted away but is not a fan-in of activation coordinates. Pool's logit bias (`pool.py:268`) has yet another interpretation.

The common reader must classify the algebraic role of the coefficient, including the selector and additive path.

**8. `Norm.odd_slots` reports a parameter even for gainless norms.**

`primitives/norm.py:606–607` returns `(0, PARAM)` unconditionally. `Norm.defn` at lines 340–369 creates a `Param` only when a parameter exists.

`certificate.py:159` serialises the returned slots. Some other readers explicitly guard the parameter. Check the gainless certificate and ensure every reported slot corresponds to an actual leaf.

**9. The inherited matrix `linear_inputs` rule treats parameter maps differently from gain.**

`primitives/linear.py:276–277` returns parameter linearity regardless of `op.value_mapped`. `gain.py:109` withholds it for a value-changing parameter map. `graph.py:399–402` explicitly distinguishes such maps.

`seeded.py:139–155` uses the result to rule out second derivatives in pair factors. Determine whether matrix maps are independently excluded on every path into that reader. If reachable, an exponential or other nonlinear raw-parameter map invalidates the current assertion.

**10. `flip_sum` conflates several levels of symmetry.**

`primitives/dependence.py:104–107` gives every `Gather` the sum flag. `spatial_transform.py:178–180` overrides `flip_parity` when it inserts constants, but `measurable.py:233,248,326` still consults `flip_sum` independently.

A nonzero padded value does not change sign with the source. Even where the final parity is conservative, the slicing and joint-carry paths need their own check. This is a reason to derive the full flip result together.

**11. `exchangeable_inputs` assumes output relabellings are invisible downstream.**

`concat.py:247–249` accepts equal-shaped feature inputs. `contract.py:152–158` accepts symmetric position counts. `graph.py:966–979` then compares input wiring as an unordered collection. The soundness probe at `soundness.py:849–864` compares sorted output values.

Concatenating swapped blocks and transposing a score matrix preserve a multiset. Downstream slices, causal masks and fixed coordinate-dependent tables can distinguish them. Check whether the permutation is actually transported through every consumer before pruning an objective order.

**12. `capture_write_inputs` may omit dependencies of the returned write law.**

`depth_push.py:81–90` and `hyper_residual.py:314–326` classify full output laws using both the state and the new value. They override the write's input set, but inherit `Primitive.capture_write_law`, which calls the full output law (`base.py:876–878`).

`capture.py:183–189` combines that law with premises from the narrower write-input list. This may give a state-dependent law without the state's premises, or report the state law for a write with a different law.

Residual supplies an explicit write-law implementation. Construct cases with distinct leading scales and different input laws to check all three together.

**13. A broad `carries_copies` flag is unsafe as a replacement for per-axis evidence.**

The default at `base.py:1595–1615` uses axis links and one global flag. Scan must subtract its scanned feature axis (`scan.py:56–62`), sliced bias must remove indexed axes (`bias.py:192–198`), and expand has extra repetition rules.

This is evidence that the same flag is being asked about both identical forward values and structural equivariance. The latter is what `copies.py:143` needs to trust a permutation in `Core/Ties`. Keep separate per-axis decisions.

**14. `Red.first` is outside the ordinary operand walk.**

`defn/term.py:245–256,530–554` visits a reduction's argument but does not generally add its eligibility mask. `spatial_pool.py:136–181` supplies that mask for maxima.

A derived `dead_entries`, `kinked`, winner relation or pullback support reader that only walks ordinary operands could certify the wrong boundary behaviour. This is also recorded under O38. Establish whether the mask is a value dependency, derivative dependency or both, and encode it accordingly.

### Cases needing mathematical review

**15. `ShortConv.vanishing_order` simply returns its input's order.**

`primitives/shortconv.py:93–95` motivates this using the first position, where only the first tap acts. That does not establish a lower small-ball order uniformly over later positions and arbitrary coordinate subsets. Tap sharing and products of random quantities can introduce logarithmic corrections or dependence.

The result controls a genuine gradient refusal at `primitives/norm.py:1002–1042`. Keep it in C until its claimed domain is justified.

**16. `Rope.vanishing_order` transfers an arbitrary subset's order through a pair rotation.**

`primitives/rope.py:48` relies on preservation of norm across complete pairs, while the reader asks about arbitrary subsets. A projected component of a rotated pair can cancel even when the corresponding input component does not. The source comment acknowledges the split-pair qualification.

An orthogonal map preserves the full vector norm. The subset result needs a joint distributional assumption or a different theorem.

**17. Delta-rule's near-zero order and radial escape concern different events.**

`primitives/delta_rule.py:400–415` uses the first-position product to return order one and grants several directional exceptions using key/value dimensional thresholds. Later recurrent states include erasure, decay and sums of dependent terms.

A proof of the first-position hyperplane does not by itself establish the uniform lower-order or relative-derivative statement requested by the normaliser tail guard. Prove these together against the recurrence rather than carrying them into a generic `Rec` reader.

**18. Sinkhorn's normalisation and sensitivity require the exact finite schedule.**

`primitives/sinkhorn.py:202–230` distinguishes zero from positive epsilon, while `torch_ops.py:62–69` adds epsilon immediately after the initial row softmax and again in each subsequent denominator. The final operation normalises columns.

A generic reducer that recognises repeated normalisation without the initial shift, order, iteration count and epsilon placement could incorrectly discharge fixed sums, retention or copy-gradient claims. R10 also records the outstanding epsilon-statistic issue. Preserve the exact executed contract before removing those overrides.