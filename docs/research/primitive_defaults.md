# Primitive hook defaults: absence or unknown

Which consumers of a `Primitive` hook may read its base default as absence (sound for every op) and which must carry
it as unknown. Stage 1 of todo P0.14; the `soundness` oracle probes every row marked "probed".

| hook | default | consumers that may read absence | consumers that must carry unknown | status |
|---|---|---|---|---|
| index_map | top | `input_set`, `provenance`, `mean_shares` (via `position_map`) | `extents`, `reads`, `unproven_edges` | every primitive declares; probed |
| eps_dominated | an eps-adding op with a zero input | `onset` invariances (True drops them) | — | derived from `eps_moment`; norm, residual own |
| gradient_positions | `effective_positions`, else the graph's P_eff | — | `solve._use_counts`, `weight_gradient`, `bounds._lift` | `USE_EFFECTIVE_POSITIONS` stated where not derived |
| limit_fluctuation | None | — | `tp.program._carry_fluctuation` | refused on the tensor and its readers |
| multiplicative_inputs | () | `absorption` (fewer factors: fewer rescalings) | `roles` gates, writers, `_pure_factors` | probed both ways (unpaired linear part refuted) |
| parameter_multiplied_inputs | () | `absorption` | `roles` gates | probed both ways for entrywise parameters |
| noise_channel | None | — | `solve` noise sweep, `roles`, `measurable`, `tp.program` | default probed (determinism) |
| constant_param | zero or a constant parameter law | — | `certificate`, `primitives.differs_at_init`, `seeded` | derived from `base.parameter_law` (the term's `Param.start`, a traced law) |
| variant | None | `role_path` (a variant-free unary op is transparent) | `claims.attainment.role_prefix` | test: variant-specific `ATTAINS` rows only on kinds declaring a variant |
| normalises | None | — | `count_rate_stated` (KEY_COUNT_SCORE_RATE) | default probed (an undeclared distribution, or one less a sink's hidden mass: a shared divisor) |
| applies_matrix | False | — | `init_law._uncertified`, `provenance`, `seeded`, `solve` | derived from `param_roles` ("in" and "out"); probed (bilinear, one entry reaching several rows of its member; one-row members skipped) |
| param_transposed | False | readers guarded by `applies_matrix` | — | refused for a matrix use without its own rule; False otherwise |
| input_composition_depth | None | — | `sinkhorn.numeric_scales` (eps > 0) | open: whether a consumer's effect composes over depth depends on the stream blocks it sits in, not on the op |
| copy_axes | () | — | `copies`, `provenance.copy_sums`, `absorption` | default probed (an undeclared constant axis at a moved point) |
| pair_restriction | None | — | `base._reached` (pair counts) | open: probe held -inf / 0 pairs |
| contracts_pairs | False | — | `onset` (KEYS), `step_constants`, `solve`, `validate` | probed both ways (a gained pair axis) |
| flat_at | all False | — | `onset._live_gradients` | probed both ways (autograd at uniform inputs) |
| change_coherence | None | `provenance.change_coherence` (a report) | — | open: derive from `multiplicative_inputs` |
| capture_stated | () | — | `capture` premises (attend, mix, depth_read state none) | open: needs a gate-or-premise decision |
| unit_l2_over | None | — | `delta_rule` self-read issue | default probed (an undeclared unit norm) |
| numeric_scales | {} | every op reading only fixed attributes | — | keep: cross-size, not probeable |
| eps_moment | None | — | `solve` eps crossovers and uncertified lists | probed (output moves with the op's `eps` attribute): sinkhorn refuted, open |
| added_table | None | — | `frontend.added_table` (keeps-entries walk) | default probed (zero inputs give unequal entries) |
| keeps_writes | declared (no default) | — | `solve._history_reads`, `solve._block_reads` (stream starts) | required on every stream start |
| floored | None | `roles` (not a normaliser: refused) | `roles.map_refusal` | open: false for normalised residual, depth_read |
| divisor_nonzero | False (not proven) | every zero, constant and change rule | — | top; dividing ops own or are listed `NONVANISHING` |
| keeps_entries | its term's `scalar(...).keeps`; None (unknown) without one | `entry_tail`, `parts` (derive none) | `frontend.added_table` (refuses) | kinds without a term, and reshape, declare |
| gradient_order (per input) | its term's: 1, inf where the value does not read the input; None (undetermined) without one | — | `step_damping` (skips an inf edge) | kinds without a term bind `first_order`; pool's one-slot logits and bias None |
