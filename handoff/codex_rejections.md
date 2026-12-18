# Rejected hook families (review of 2026-12-17/18)

Each section names the exact head reviewed and its must-fix items: where, what is wrong, what would fix it. Paths are
relative to the repo root on that head. Re-merge current master before resubmitting: since these heads, master landed
families M, S, K and I (allowlist 860 at 41d97caf6f).

## codex-A: scalar programs and execution metadata

Head reviewed: `3b405fa877e2c8247b6ee9c226da5073f8d90634`. Review and re-review passed after the fixes below; the
branch was rejected at landing for item 1.

1. **`formal/TensorEngine/Core/ScalarMap.lean`: exponential decider.**
   - What's wrong: `node` decodes the instruction DAG into an `Expr` tree whose shared subterms are re-walked. `degree`
     (`:21-28`), `scalar` (`:30-36`) and `multiple` recurse over that tree. `degree` also evaluates `degree a` and
     `degree b` repeatedly in the `.add` / `.other` / `.stop` arms, so the cost is exponential in the DAG's depth.
   - Effect: on master's sinkhorn Defn term (20 unrolled iterations, 126 nodes) `scalar.map` never returns.
     `tests/test_claims.py::test_every_reader_of_a_regime_claim_states_the_regime` hangs, and so do the derivation
     paths through `Primitive.scalar_function` (`provenance._sweep`, `measurable._sliced`). All 4 test workers spun
     for over an hour.
   - Fix: compute `degree` / `scalar` / `multiple` once per node over the instruction array, a single left-to-right
     pass over `st` linear in the node count, as the other `Core/` modules do. Prove the soundness theorems against
     that pass. Add a test that a 20-iteration sinkhorn term's `scalar_function` returns promptly.
2. **The merge with master: `numeric_args`.**
   - What's wrong: master's `tensor_engine/defn/surface.py` `trace` reads `primitive.numeric_args`. A deletes
     `Primitive.numeric_args` in favour of `Surface.numeric` plus the module function `surface.numeric_args`, so the
     merged tree raises AttributeError.
   - Fix: use the resolution below.

### Merge resolution note (local `land-A`, merge commit 37c5a7fea0, not pushed)

`land-A` holds A plus these review fixes:
- **bcfb236cba:**
  - Without the core, `Primitive.kinked` counts any registered activation with breakpoints, and `onset._singular_kinks`
    uses it. Test: `tests/test_primitives.py::test_without_the_core_a_relu_stays_kinked`.
  - New test: `tests/test_scale.py::test_a_zero_coefficient_has_an_exact_zero_series_at_any_power`.
  - `Sinkhorn.traced` is deleted (derived).
  - `tests/test_entrywise_cones.py` and `experiments/demos/seed_designs.json` are restored to base.
  - Docstrings fixed: `noise_channel`, `added_table`, `claims/obligations.py`, and `ScalarMap.scalar_sound`, which is
    restated honestly.
  - A todo entry, "Family A's leftovers".
- **df8f6e0714:** the allowlist drops sinkhorn from `traced`, not from `trace`.
- **9627e8c67c:** `Surface("tensor_engine.torch_ops.sinkhorn", ...)` uses master's dotted form.

The two merges with master, resolved as follows. Redo them on the new master.
- **`primitives/base.py` `kinked`:** take master's `bounds.hazards(defn.out)[1]`. It is conservative without the core
  (`hazards` returns `(True, True)`), so it subsumes A's fallback, and A's test still passes. Keep A's
  `scalar_function = scalar_program(self, op).breakpoints`.
- **`formal/TensorEngine/Proofs/Core/Axioms.lean`:** keep both the `ScalarMap.*` and master's `Scalar.*` print lines.
  Keep `import TensorEngine.Proofs.Core.ScalarMap` alongside `ScalarBounds`.
- **`tests/plants/engine.py` `NOT_CHECKS`:** take A's text for `Primitive.added_table` (A derives it) and master's
  text for `Primitive.centred_mean`.
- **`tests/primitive_hooks.json`:** master's lists minus exactly A's own 26 removals (`added_table`, `dropped`,
  `forward_value`, `jet` ×5, `noise_channel`, `numeric_args`, `output_factor` ×8, `recorded`,
  `scalar_function` ×5, `scalar_multiplier`, `traced` sinkhorn). Drop `dropout: 2` from the `frontend.py` dispatch
  count.
- **`tensor_engine/primitives/sinkhorn.py`:** take master's surface and add A's field:
  `surface = Surface("tensor_engine.torch_ops.sinkhorn", tensors=("logits",), numeric=("eps",), axes=(("rows",
  "logits", -2), ("cols", "logits", -1)))`. Delete both `numeric_args` and the hand-written `trace`, and remove the
  duplicate `Surface` import.
- **`tensor_engine/defn/surface.py` `trace`:** use `if name in surface.numeric:` in place of
  `primitive.numeric_args`. The docstring says "``numeric``: arguments read through their law over the builds".
- **`tests/test_scale.py`:** take master's file, then append A's two tests
  (`test_exact_series_uses_the_executed_gain_and_refuses_a_table`,
  `test_a_zero_coefficient_has_an_exact_zero_series_at_any_power`).
- **`docs/todo.md`:** keep both families' leftovers entries.

Failures on the merged head before item 1 surfaced: all are also failures on master, except four `test_claims` Lean
tests and `test_core` axioms. Those came from unbuilt oleans and pass once the modules are built.

## codex-B: slot algebra and sign symmetries

Head reviewed: `5b07a86a391aa18ddf051c3d2ba0ed6e0f6d26d7`. The 7c92aaf50 quoted to me does not exist; the last
commit, a seed rekey, is excluded.

1. **`tensor_engine/defn/slots.py:51-53`: less conservative without the core.**
   - What's wrong: `read` returns an empty `Facts()` when `core.available()` is False, and also when `term_for` is
     None. The deleted overrides gave fixed answers: mul `((0,1),(1,0))`, attend/mix `((1,0))`, pool, keymask,
     hyper_residual, residual `(1,)`, contract `bilinear_score=True`.
   - Why it matters: an empty `multiplicative_inputs` is a claim, not the top. `absorption.py:92` then drops SCALE, and
     `roles.gates()` (`roles.py:963`) loses the gate tags. `bilinear_score` False makes `ScoreClip`
     (`score_clip.py:183`) clip nothing, silently.
   - Fix: without the core or the term, return the conservative answer for each fact (every input multiplicative, a
     bilinear score, no linear or odd slots), or refuse and state that the core was unavailable.
2. **`formal/TensorEngine/Core/Slots.lean` `report`: replies without theorems.**
   - What's wrong: it returns `adds`, `score`, `swap`, `plain`, `gates`, `pairs` and the `edges` bits (`carries`,
     `normalized`, `unitWeight`). No theorem in `Proofs/Core/Slots.lean` covers any of them, yet Python relies on them
     (`adds_param`, `exchangeable_inputs`, `bilinear_score`, `measurable.py:235` slices, gate roles).
   - Fix: prove each reply against the program semantics and register the theorems in `Core/Queries.lean` `proved`.
3. **`Proofs/Core/Slots.lean`: the projection is unproved.**
   - What's wrong: `individual_sound` and `joint_sound` assume `Run R active 0 (expression p e) f`, which is the
     projected `Expr`, not the per-node program (`project` in `Core/Slots.lean` ~80-105 has no proof).
     - `.red sum/mean`, `.co "neg"` and `.fold` project to `x`. Yet `Run .state` needs `v = s`.
     - A fold with step `y·b` applied twice gives `x·b²`, which is even in b, yet it is called linear.
     - `_ => .fixed` has no lemma.
   - Fix: a per-instruction semantic lemma relating `project` to the term evaluator (as `ScalarAffine.affinity_sound`
     does with `Laws v p`), or a narrower theorem statement plus matching Python refusals.
4. **Vacuous theorems.**
   - What's wrong: `keepsSign_sound` only unfolds the Bool definition. The matrix / monotone / one-signed evidence is
     supplied by Python (`slots.py:65-71`), so sign is still decided in Python. `slice_sound` takes its conclusion as
     its `locality` hypothesis, yet it is credited under `"slots"` (`Core/Queries.lean:59`).
   - Fix: prove sign coherence from the term, and drop `slice_sound` from the `slots` credit or prove it.
5. **`tensor_engine/defn/slots.py:89-131`: a new symmetry decider in Python.**
   - What's wrong: `exchange` and `permits` gate `Graph.automorphism` (`graph.py:976`). They read Contract's
     attributes (`op.attrs["keys"]`, `["queries"]`, `"position_count"`) for any op the core marks `score`, so a
     `Graph.define` op raises KeyError. They also import `primitives.concat.contracts_joined_axis`.
   - Fix: decide exchangeability in the core from the term's labels.
6. **`coherence_sign` is an unplanted check.**
   - What's wrong: it is now derived (it returns None, a pass, for MatrixUse, monotone activations and shifts), but it
     has no plant, and `tests/plants/engine.py:1119` still exempts it as "the conservative base default, constant".
   - Fix: add a fault plant and a clean case, and remove the exemption.
7. **`tests/test_measurable.py:193`: a deleted test.**
   - What's wrong: `test_odd_slots_and_flip_sums_hold_numerically` is deleted with no probe for joint flips or the new
     `even` class. `odd_in` turns an even slot into invariance (`measurable.py:378`).
   - Fix: keep or replace it with a numerical probe of joint and even slots.

Confirm on resubmission:
- nGPT residual `parameter_multiplied_inputs` changes from `(1,)` to `(0,1)`.
- `joint` replacing `flip_sum` is more permissive in `_sliced`.
- Derived hooks now raise on programs the core rejects.

## codex-L: coordinate transport and physical layouts

Head reviewed: `2524fdbfcc6eca7dcffc1a05364930f168ed7192`. The 0d795e132 quoted to me does not exist; the last
commit, a seed rekey, is excluded.

1. **`tensor_engine/defn/transport.py:36-37` and `primitives/base.py:898-903`: less conservative without the core.**
   - What's wrong: `image` returns None without the core, so `value_preserving_inputs` returns `()`. The deleted
     overrides were unconditional: stream_map `(1,)`, stream, depth_stack, stop_gradient, act.
   - Effects:
     - `roles.map_refusal` (`roles.py:670`) admits instead of refusing.
     - `roles.stream_maps` (`:709`) finds no maps, so `solve._own_budget` drops their depth.
     - `identity_at_init` and `residual._floored_end` change.
     - Nothing states that the core was unavailable.
   - Fix: a sound value-identity fallback without the core, or a refusal that states it.
2. **`tensor_engine/defn/images.py:140-201`: a new lineage decider in Python.**
   - What's wrong: `_movement` and `_moved` decide slot origins, repeat digits, cuts from `Aff`/`Gat` and regrouping
     in Python. Lineage underlies draw independence. They never consult the core for crops or picks.
   - The single-Radix branch (`:166-167`) regroups unconditionally. The deleted reshape rule required `y.size ==
     x.size` and matching base counts, otherwise it spread.
   - Fix: move the decision into the verified core with a soundness theorem, or keep the old conditions.
3. **`formal/TensorEngine/Proofs/Core/Transport.lean`: statements too weak.**
   - What's wrong:
     - `separate_sound` restates `parts = List.range n`, with no model of Cat for `joins_operands` (`solve.py:10429`).
     - `analyse_sound`'s `Path` carries `live` as a bare Bool and never models gradients, so `Image.exact()`
       returning `"grad"` / `"delta"` (`transport.py:36-39`) is unproved.
     - The encoder (`transport.py:55-72`) treats `Fold(step=x)` as a bijective, value-preserving view.
   - Fix: model Cat and the gradient, and prove the encoder's step classification. Refuse Fold unless proved.
4. **`tensor_engine/defn/extents.py:100-103`: unplanted dispatch.**
   - What's wrong: the shared shape check dispatches on term shape. The plants (`tests/plants/refusals_8.py:959-962`)
     cover rope, score_bias and concat through `validate`, but expand's `check_repeat` and bias's `param_slice` crop
     are planted only as bare helpers (`refusals_14.py:79`, `refusals_8.py:986`).
   - Fix: a fault and a clean plant for each, through `validate`.

## codex-P: claim premises and their discharge

Head reviewed: `2370e537a62b29232ff4fae416e3835b6c97eb61`; the last commit, a seed rekey, is excluded. The review
found no live unsoundness, and every derived answer equals or is more conservative than the override it replaces.

1. **Per-kind callbacks, which `handoff/hooks_plan.md:298` forbids.**
   - What's wrong: the new generic readers dispatch on term shape, then call kind-private helpers that read kind
     attributes:
     - `tensor_engine/defn/premises.py:42,59,63,66,84,89`: `residual._floored_end`,
       `norm.undeclared_fixed_extent`, `stream_map.TRANSPORT`, `concat.contracts_joined_axis`,
       `norm._centred_share_failure`, `residual._write_correlation_failure`.
     - `defn/contract_premises.py:100,121,132`: `linear.summed_side`, `mix._streamed` (reads
       `op.attrs["over"]`/`["targets"]`), `norm.backward_entries` (reads `["over"]`/`["norm_kind"]`).
     - `defn/scan.py:195-254`: `delta_rule` privates, attrs `slots`/`erase`/`memory`.
     - `defn/selection.py:133-194`: `route` privates, `keymask._selection_readers`, attr `keys`.
   - Effect: a new kind whose term is a two-input feature contraction raises `KeyError: 'targets'` in
     `first_step_reads_along`.
   - Fix: state each fact on the Transfer (structured premises, as the plan says) or read it from the term's labels.
2. **Fixed operand indices in the generic binders.**
   - What's wrong: `defn/contract_premises.py:113` checks `op.inputs[0]` instead of `p.left.index`. That is a latent
     unsound discharge of `VANISHING_Z_DOT` / `RANDOM_FORWARD_INDEPENDENCE` for a Param contraction whose activation
     is not input 0. `defn/premises.py` also uses `op.inputs[1]` as the branch and `op.inputs[1] is op.inputs[0]`.
   - Fix: take the operands from the matched term (`p.left` / `p.right`, `fold.write(out)` and the Fold's stream).
3. **`tools/code_check_allow.py:336`: a stale entry.**
   - What's wrong: the `constant-hook` site for `Primitive.capture_stated` remains, though it no longer returns `()`.
     `test_code_check` fails with a stale entry.
   - Fix: remove it.
4. **Stale references to deleted methods.**
   - Where:
     - `tensor_engine/claims/norm.py:83,157,240` (`Norm.unattained_inputs`; regenerate the claims afterwards)
     - `tensor_engine/assumptions.py:3155,3199`
     - `tensor_engine/primitives/delta_rule.py:155`
     - `tests/test_conformance.py:1753`, `tests/test_routing.py:1898`, `tests/test_recurrence.py:547`
     - `docs/research/normalized_stream.md:171`
   - Fix: repoint each to the derived reader.

Note: `attend.certificates` and `mix.certificates` were not stale JSON entries. They were unlisted overrides, and
deleting them is what fixes the hooks test.

## codex-R: normalisers

Head reviewed: `a5bde62d6b4319c4b8043cea283c67625ce6a1d7`.

1. **`tensor_engine/primitives/base.py:1770-1772` `eps_dominated`: less conservative.**
   - What's wrong: it requires `self.floored(op) is True`. For a Fold term (the normalised residual), `floored` is
     None whenever the core's floor is UNKNOWN (`laws.radial(Fold)` is None, `base.py:780-783`), so a zero stream reads
     as not eps-dominated. The deleted override returned `_normalized(op) and z[0]`.
   - Fix: test `is not False`, or make `floored`'s fallback use `normalise.projected`.
2. **`tensor_engine/defn/rows.py:89-102` `pooled_guard`: masks decided in Python.**
   - What's wrong: it bypasses `_guard`, and `Row.visible` is constant true (`rowSafe`, `Core/ScalarApi.lean`). So a
     term `sum_k(softmax(where(pred, s, -inf)) * v)` whose predicate can empty a row gets `divisor_nonzero` True, and
     its zero and change rules then make claims. Only input-level `MASKED` restrictions are consulted, and that
     decision is made in Python.
   - Fix: feed term and input masks to the core's guard, let `_guard` decide, and drop the constant `visible` bit.
3. **`formal/TensorEngine/Core/Queries.lean:113-114`: unregistered queries.**
   - What's wrong: `scalar.row` and `scalar.image` are dispatched but absent from `proved` (lines 39-70).
   - Fix: register `rowSlots_sound` / `cutRow_sound` / `flatImage_sound`.
4. **`Proofs/Core/ScalarRows.lean:62`: a vacuous theorem.**
   - What's wrong: `flatImage_sound` restates `flatImage`. The decision is still Python's
     `image.derivative_vanishes` (`rows.py:80`).
   - Fix: drop the query (keep Python's `all()`) or prove a real derivative fact.
5. **Missing tests.**
   - What's wrong: three of the four claimed fixes have no test that fails on b63e094ab9: singleton softmax flatness
     (`rows.flat_at`), the masked softmax divisor guard, and batch/position reductions no longer giving a
     trailing-feature `floor_rows` certificate.
   - Fix: add one test each.

Also justify or revert the expectation change at `tests/test_defn_axes.py:39`.

## codex-F: stream folds and writes

Head reviewed: `d40e07343ae3aaf98bf30493de34af739a166c1f`.

1. **`formal/TensorEngine/Proofs/Core/Fold.lean:9-38` and `Core/Fold.lean:35-63`: the Lean proves the decoder, not
   the semantics.**
   - What's wrong: `read_sound` and `decide_sound` only show that the reply matches a syntactic `Split` over
     `Fold.Expr`, which the unverified `expr` builds.
     - `expr` (`:57-61`) treats `.move … .pick 0` as transparent with no singleton-extent check. A pick of entry 0 on
       a non-singleton axis then reads as the whole input, including in the state check (`Core/Fold.lean:114`).
     - `radial` (`:24-31`) accepts any literal eps, negative included, and any axes.
     - `.mix` (`:52-54`) accepts any single shared summed label, e.g. a feature contraction of the state by an input
       weight, and then grants `deferred` and `input_composition_depth`.
   - Fix: prove the value decomposition against the term evaluator, with a singleton check on `pick` and the eps / axes
     / label conditions. Otherwise restate the claims as a syntactic split and refuse what it does not cover.
2. **`tests/test_capture.py:787-795`: the bug-12 fix is not covered.**
   - What's wrong: the test covers only a co-leading depth_push. Plan bug 12 asks for distinct leading scales and
     different input laws across depth_push, hyper_residual and residual.
   - Fix: add the dominated-scale case and hyper_residual, and show the test failing on b63e094ab9.
3. **`tensor_engine/defn/fold.py:52-55`: refused without the core, silently.**
   - What's wrong: `update` raises DerivationError whenever the core is unavailable, so every stream model refuses (it
     sits behind `param_is_multiplier`, `parameter_scaled_inputs`, `deferred_inputs`, `premise_reach`,
     `capture_write_*`, `depth_share`). `state_projection` (`:79`) returns None silently, changing depth_read.
   - Fix: derive the split conservatively for these fixed terms, or add a derivation-level test that states the
     refusal, like `test_core.py:470-510`.
4. **Kind-private logic in the generic `tensor_engine/defn/fold.py`.**
   - What's wrong:
     - `:73` imports `primitives.depth_read.STATE_DIRECTION`.
     - `copy_term` (`:61-70`) hard-wires `x, b = op.inputs`, and the base `premise_scale_inputs` (`base.py:1279`)
       calls it for any interpolate write.
     - `state_projection` (`:86`) hard-codes `.producer.inputs[0]`.
   - Fix: use `write.scaled` / `write.subjects` and the term's own inputs, and state the direction on the Transfer.

## codex-Y: copy symmetry

Head reviewed: `3ed288ffa8d3628055cfe7eb2511e6d7fafe0683`.

1. **`tensor_engine/defn/structure.py:509-515`: a dropped refusal.**
   - What's wrong: `centered` returns `whole` when `not any(sym.axes)` before it reaches `copies.check_weight`. The old
     default refused a zero-init per-copy matrix whenever `parameter_jacobian` held. So a linear `x(d) → y(n, d')` whose
     zero-init weight is indexed by copy axis `n` (`param_relative[n]` None) now derives silently.
   - Fix: run `check_weight` before the early return, and add a test through this path. The plant in
     `tests/plants/refusals_6.py` guards only `check_weight` itself.
2. **`tensor_engine/defn/copy.py:149-157` and `Proofs/Core/Copy.lean` `Law .transport`: an unpromised fact.**
   - What's wrong: the rule needs the fixed sum to be the same constant in every slice along the label.
     `Primitive.fixed_sums` (`base.py:1558`) promises only that it is input-independent. A masked normaliser with
     slice-dependent sums would yield a false copy claim.
   - Fix: tighten the `fixed_sums` contract to the same constant per slice (and check it), or send the value on the
     wire.
