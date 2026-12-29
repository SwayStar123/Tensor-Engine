# Netsor reach — combined measurement

Across 132 solves the only mark changes were **three new gradient marks** (`W_in,W_h1,W_h2` on `mlp3_tanh_nobias`, solve 0). No marks were lost, and no certified count changed. The default what-if stacks were identical. All nine headline proofs use only propext, Classical.choice and Quot.sound. Pytest: four failures, two already present in the base suite and two interactions between the new checks.

The leading width-type obstruction is a growing `uses` count (10 graphs), then a non-singleton position sum (5). DeepSeek Adam stops on an unknown rotary pair extent. Kimi Adam stops on growing router support for granularity and a growing group count for width and the joint ray.

|Cohort|Graphs|Solves|Forward/backward/gradient marks|Certified/total|
|---|---:|---:|---:|---:|
|Grid + llama-dense|27|112|2/0/4 → 2/0/7|103/2874 → 103/2874|
|Adam replicas|2|20|0/0/0 → 0/0/0|0/2650 → 0/2650|

Counts sum solve-local results, not distinct parameters across solves. Per the revised scope the following seven release pairs **were not measured on the combined branch**: `replica:deepseek_v41:muon`, `replica:deepseek_v41:dual`, `replica:deepseek_v41_headwise:deepseek_v41`, `replica:kimi_k3:muon`, `replica:kimi_k3:dual`, `replica:kimi_k3:hyperp`, `replica:kimi_k3:moonlight`.

## Integration and self-review

Measurement only, not a landing. Worktree `/home/user/wt/combined`; base `origin/cl-r3b-norms` = `16db8113a672eabc4f4b47c1e55399ce9db576bc`. Measured merge tree `ae97a385bf1296570a079aac4d327ee1247a5dfe`. Refetched during integration to incorporate the last axes merges before collecting the final runs. Each line is `origin/cl-netsor-reach-<name>`, its full SHA, then the combined first-parent merge. I checked the second parents against the fetched refs. The declaration scan checks names per file, not statement equivalence.

```text
axes    098d4ac93e0903fa2c066b351ca15240f68f3c6e 452c93a78
streams ed3a3dcd34c021ad5d87a72bdfae148a89004058 e2a34eb75
heads   78203be16b9e380474a4ee0afdc702310959cd81 fdbfb3fca
inputs  ea1ade63249a0c8f8318a73d0ac15004138b3229 a33694990
moments 3bf00caa5cce247f3fb347b8379ad2359dd7a879 ecaeff444
gauge   a73d198777769c07e14c072b588cfe9c40382712 191935c65
tie     f5d8c688d58e5c9c5b7921a9c5925796819ce1db ae97a385b
Added theorem/lemma names retained by file (text scan): 267/267
Touched path union 70, combined 70, symmetric difference []
Core and Proofs/Core module targets present: 33/33
Added lines matching sorry/admit/axiom/native_decide/sorryAx: 0
git diff --check origin/cl-r3b-norms ae97a385b: exit 0
Proofs/Core/Axioms output lines containing sorryAx: 0
```

### Conflicts, in merge order

Paths below abbreviate `formal/TensorEngine/Core/` as C, `formal/TensorEngine/Proofs/Core/` as P, and `tests/test_derivation_certificate.py` as T. This lists the conflicts of the final merges, not the superseded preliminary attempts.

* **axes, streams:** no textual conflicts.
* **heads:** C/NetsorTermCompile.lean — keep both packing and stream width-row checks, constant start validation and the one-iteration compiler. P/NetsorTermPasses.lean — state the structural size theorem with the new width-axis selector, independently of stream acceptance. T — retain stream cases and the checked-base feedback and packing cases. The new norm test for an undeclared different width replaces the earlier different-name rejection, as on heads.
* **inputs:** C/NetsorTermCompile.lean — check the full certificate, including streams, label bases and packing; cut the stationary DAG, compile and replay its conditioned body, retaining single-source selection, fixed-digit diagnostics, factor, order, pin and separation checks. C/NetsorTrain.lean — require both no streams and a trainable selected-column boundary. P/NetsorProg.lean — combine the successful-check facts in `compile_spec`. P/NetsorTermPasses.lean — split the body pass proof from the whole-network result and keep the layout and realization theorems. `tensor_engine/assumptions.py` — combine nonzero constants, zero masks, common-width and conditional nonzero-feature assumptions. T — retain packed-width tests and the input tests, with the shared refusal helper. `docs/formalization.md` — keep projections and representative-tape scope.
* **moments:** C/NetsorTermCompile.lean — keep physical products, per-dimension replay, and singleton-sum and domain checks. Pack co-occurring digits, then distinguish remaining fixed boundary coordinates from internal finite families. Share the prepared roles and indexed projection sources in both sweeps; use the block-aware tape finish and replay. P/NetsorProg.lean — include domain success and the block replay equality. P/NetsorTermSound.lean — retain actual input features and finite wires/columns in term and cotangent evaluation. P/NetsorTermFwd.lean and P/NetsorTermBwd.lean — use non-unit bundles and joined contractions for the row and finite cases; retain both table projection and moment/transpose identities. P/NetsorTermPasses.lean — compose port layout, finite VJPs, the input cut, packed relabelling and physical domains. T — retain both sets of boundary tests, moments' consolidated bias witness and the unit-packing test with the input branch's local-reduction guard. `docs/formalization.md` — retain both block and moment scope.
* **gauge:** C/NetsorLimit.lean — intersect fresh matrix marks with stream eligibility before the independence mask, keep operand ties, carry diagnostics, backward scale scan and stream gradient refusal. P/NetsorLimit.lean — obtain eligibility and the matrix slot without assuming exact homogeneity. P/NetsorTie.lean — keep both the table-law transfer and fresh operand/scale proof. P/Axioms.lean — union the print lists. T — keep the new fresh-square cases, all four norm/gain settings on the checked-base graph and the bias witness.
* **tie:** C/NetsorLimit.lean — pass plain-tape and chain-gauge flags to the new gradient table within the non-stream route, keep the forward and operand masks, and use the shared variable index. P/NetsorGrad.lean — retain the stream case split when extracting the local tie. P/NetsorLift.lean — use `varIndex_eq` for the integrated table. T — keep the input, fresh and suffix tests and the merged SGD witness. `tools/netsor_dag.lean` — retain both DAG probes; supply unit factor bases for the synthetic op lines. `docs/formalization.md` — combine the conditional gauge and suffix tie statements.

Cross-file adjustments in the merge commits: `tools/netsor_inputs.lean` uses the width axis and the raw fixed roles before internal ports are classified. P/NetsorProjection.lean uses finite-capable wires; P/NetsorInputs.lean proves stationarity through the packed role table. P/NetsorPack.lean and P/NetsorTermPasses.lean transfer width/unit roles across the cut, keeping the full graph's checked total and wire assignments. P/NetsorRowTie.lean gets the order of **all** readers from the pre-cut check. P/NetsorStream.lean reads conditioned inputs, using body membership and the actual row wire, not a placeholder for a fixed datum. The proof model's finite column returns zero outside its own block, so a shared projection cannot read another parameter's slot; `lookup_block` discharges this guard for every compiled read. The gauge and stream proofs use the body equations at the original gauge. No bypasses, new decision logic in Python, golden regeneration, master merge, or changes to the common scripts.

### What the theorems cover

All names below are in `TensorEngine.Core.Netsor`. No new limit criterion was introduced by the integration.

* `widthOnly_sound`: a successful structural check implies `FixedSizes` on the solve ray. `compile_sound`: a successful compile gives `CompileSound`, including evaluation of the closed fixed DAG, separation, the original readers, equal gauges and `WidthSound` on the remaining graph. Its width rows, finite ports, readout and summed VJPs are equations at positive width. `compile_realized` supplies the original table entries under live, aligned inputs. `compile_layout` constructs physical layouts at multiples of the checked common base. `compile_positionLocal` and `compile_domains` retain the one-example/position restrictions.
* The merge bridges: `axOf_packed` characterizes the unit and width roles before boundary classification. `compile_earlier` orders a producer before its reader. `compile_row_body` puts any op with a forward row in the body; `compile_row_wire` identifies that wire as a row, not a finite family. `compile_forward` evaluates that op's body term at the original program gauge.
* `limitOps_sound` and `gradLimitOps_sound` give positive limiting mean squares of marked forward rows and output cotangents, respectively, under the proved-model, nonzero-base and rate assumptions. `limitOps_gauge` gives the fresh producing matrix law at every draw scaling and a pointwise product gain **only** on a scaling chain. `withLimit_forward` requires the actual parameter, input and scale of the instruction at a replaced premise. An alias mark alone is not that replacement.
* `Stream.mark_sound` transfers positivity to each marked occurrence for arbitrary stream ports at fixed depths. `Stream.mark_gauge` projects the fresh law to occurrence-specific factors and retains the exact product result for the former homogeneous case. No carried-state or stream reverse-pass lift. `tie_sound` locates the loss and establishes the suffix tie and rule graph. `gradNode_route_sound` connects the actual routed premise to the corresponding gradient row, gauge form and positive limit.

## Verification

Environment: `. /home/user/venv/bin/activate; . ~/.elan/env; cd /home/user/wt/combined; export PYTHONPATH=$PWD LEAN_NUM_THREADS=4`. Heavy jobs used `H=/home/user/cr/heavy.sh`. Single-thread BLAS/OpenMP for combined test and measurement runs. Lake packages were copied into a private worktree cache, not hardlinked. A preliminary cache fetch reported `error: failed to copy artifact: permission denied (error code: 13)`; reran with R2 unset. Only the touched modules, Axioms, the probe dependency PrimCheck.Parse and transitive dependencies were built.

```sh
H=/home/user/cr/heavy.sh
$H lean env -u R2_ENDPOINT -u R2_SECRET_ACCESS_KEY -u R2_ACCESS_KEY_ID -u R2_BUCKET PYTHONPATH=$PWD LEAN_NUM_THREADS=4 python tools/lean_cache.py build TensorEngine.Core.Api TensorEngine.Core.CertData TensorEngine.Core.Dependence TensorEngine.Core.Lazy TensorEngine.Core.Netsor TensorEngine.Core.NetsorKeys TensorEngine.Core.NetsorLimit TensorEngine.Core.NetsorRowTie TensorEngine.Core.NetsorStream TensorEngine.Core.NetsorTermCompile TensorEngine.Core.NetsorTieContext TensorEngine.Core.NetsorTrain TensorEngine.Core.Pins TensorEngine.Core.Rank TensorEngine.Proofs.Core.Axioms TensorEngine.Proofs.Core.NetsorBackward TensorEngine.Proofs.Core.NetsorCompletion TensorEngine.Proofs.Core.NetsorGrad TensorEngine.Proofs.Core.NetsorInputs TensorEngine.Proofs.Core.NetsorLift TensorEngine.Proofs.Core.NetsorLimit TensorEngine.Proofs.Core.NetsorPack TensorEngine.Proofs.Core.NetsorProg TensorEngine.Proofs.Core.NetsorProjection TensorEngine.Proofs.Core.NetsorReg TensorEngine.Proofs.Core.NetsorRowTie TensorEngine.Proofs.Core.NetsorStream TensorEngine.Proofs.Core.NetsorTermBwd TensorEngine.Proofs.Core.NetsorTermFwd TensorEngine.Proofs.Core.NetsorTermPasses TensorEngine.Proofs.Core.NetsorTermSound TensorEngine.Proofs.Core.NetsorTie TensorEngine.Proofs.Core.Verdict PrimCheck.Parse
$H test env PYTHONPATH=$PWD LEAN_NUM_THREADS=4 python tools/build_core.py
(cd formal && $H lean lake env lean ../tools/netsor_dag.lean)
```

```text
Build completed successfully (3842 jobs).
==============================================================================
WARNING: the Lean cache upload failed: missing environment variables: R2_ENDPOINT, R2_BUCKET, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY; this build is not shared: other machines will rebuild it.
==============================================================================
lean cache: lake build succeeded; the fetch failed, 0 objects uploaded
==============================================================================
WARNING: the shared cache fetch failed: missing environment variables: R2_ENDPOINT, R2_BUCKET, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY; the modules it did not deliver are not cached locally.
==============================================================================
==============================================================================
WARNING: the Lean cache upload failed: missing environment variables: R2_ENDPOINT, R2_BUCKET, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY; this build is not shared: other machines will rebuild it.
==============================================================================
exit:0
/home/user/wt/combined/tensor_engine/_core/libtecore.so
Native exit:0
netsor_dag.lean: exit:0
```

After building, `(cd formal; $H lean lake env lean ../.gitcombined/axioms.lean)` on an import of `TensorEngine.Proofs.Core.Axioms`, opening `TensorEngine.Core.Netsor` and running `#print axioms` on each name below. Raw output:

```text
'TensorEngine.Core.Netsor.limitOps_sound' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Core.Netsor.limitOps_gauge' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Core.Netsor.gradLimitOps_sound' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Core.Netsor.gradNode_route_sound' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Core.Netsor.compile_sound' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Core.Netsor.widthOnly_sound' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Core.Netsor.Stream.mark_sound' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Core.Netsor.withLimit_forward' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Core.Netsor.tie_sound' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Core.Netsor.Stream.mark_gauge' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Core.Netsor.compile_layout' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Core.Netsor.compile_positionLocal' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Core.Netsor.compile_domains' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Core.Netsor.compile_realized' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Core.Netsor.limitOps_atInputs' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Core.Netsor.compile_earlier' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Core.Netsor.compile_row_body' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Core.Netsor.compile_row_wire' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Core.Netsor.compile_forward' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Core.Netsor.axOf_packed' depends on axioms: [propext, Classical.choice, Quot.sound]
```

### Tests

The changed Python test paths were T and the plant helper `tests/plants/certificate.py`; the other changed files under tests are heads' derivation data. Ran `$H test python -m pytest -n 4 -q tests/test_derivation_certificate.py tests/plants/certificate.py` in the combined worktree and in a private `git archive` of the base with the base's built library and its own PYTHONPATH. Probe dependencies were built first. No regenerated execution golden.

Combined:
```text
lean skips: 0
=========================== short test summary info ============================
FAILED tests/test_derivation_certificate.py::test_a_transformer_certifies_strictly_with_a_norms_exact_minimum_and_a_trained_witness
FAILED tests/test_derivation_certificate.py::test_a_fixed_input_projects_to_a_column_before_the_first_square_row[one_hot-None-True]
FAILED tests/test_derivation_certificate.py::test_a_projection_reads_one_whole_feature_row_in_both_passes[True]
FAILED tests/test_derivation_certificate.py::test_an_added_zero_init_parameter_passes_its_input_exact_scale[None]
4 failed, 197 passed in 66.68s (0:01:06)
```

Base:
```text
lean skips: 0
=========================== short test summary info ============================
FAILED tests/test_derivation_certificate.py::test_a_transformer_certifies_strictly_with_a_norms_exact_minimum_and_a_trained_witness
FAILED tests/test_derivation_certificate.py::test_an_added_zero_init_parameter_passes_its_input_exact_scale[None]
2 failed, 135 passed in 56.89s
```

The transformer missing-premise assertion and the zero-init parameter's non-lazy exact-divisor failure are the two known base failures. The other two cases **do not exist in the base suite**. I also copied T unchanged to the base archive as `tests/test_combined_cases.py` and ran those exact two node IDs with `$H test python -m pytest -n 4 -q`. Both fail earlier there:

```text
lean skips: 0
=========================== short test summary info ============================
FAILED tests/test_combined_cases.py::test_a_projection_reads_one_whole_feature_row_in_both_passes[True]
FAILED tests/test_combined_cases.py::test_a_fixed_input_projects_to_a_column_before_the_first_square_row[one_hot-None-True]
2 failed in 10.10s
```

* Fixed input, one-hot with preprocessing: base never gets the expected H forward mark. Combined gets H, but the test expects the old whole-chain gradient refusal; tie now marks Z, b and H on the surviving suffix.
* Packed projection, fixed digit first: base rejects the non-square projection. Combined passes the original forward and gradient checks, then refuses the edited gate term with its batch/position labels removed: `gate: unequal or unknown physical batch/position domains; no summed broadcast VJP`. This is moments' domain check. Neither conflicting expectation was relaxed for this measurement.

## Next bottleneck by graph

The ranking counts distinct graph names, not passes or per-op repeats. Width-type here includes width, inner, outer, granularity and rays made only of these, including unequal-rate diagnostics. These are candidates, not an assertion that the sizes meet the one-width law. Depth, positions, sequence, expert-count axes and any ray containing one are excluded only from this ranking. A graph may hit different laws on different solves. I group diagnostics by the law, ignoring op names, label numbers and numeric rates. For a compiled solve I show different pass outcomes separately and rank its first nonempty diagnostic in forward/backward/gradient order; this is not a compiler refusal.

|First obstruction|Graphs|Solves|Graphs and solve indices|
|---|---:|---:|---|
|Growing uses count|10|10|`transformer_heads_qk_glu` 0; `deep` 1; `deep_alpha_half` 1; `deep_modern_tied_pos` 2; `deep_normalized_logit` 1; `hdit` 2; `pretrained_deep` 1; `pretrained_ngpt` 1; `deep_normalized_alpha_half` 1; `attnres` 1|
|Non-singleton position sum|5|5|`transformer` 0; `deep_biases_posembed` 1; `attn_plain` 1; `attn_scaled` 1; `attn_norm_unit` 1|
|Growing router support|4|31|`moe` 1,5; `moe_unnormalized` 1,5; `moe_fixed_top` 1,5–29; `replica:kimi_k3:adam` 2|
|Undeclared finite fan-out|3|4|`hourglass` 0–1; `readout_stack` 2; `readout_stack_final_norm` 2|
|Non-singleton batch sum|3|3|`moe` 2; `moe_unnormalized` 2; `moe_fixed_top` 2|
|Term outside value semantics|2|4|`readout_stack` 1,5; `readout_stack_final_norm` 1,5|
|Unknown size|2|4|`llama-dense` 0; `replica:deepseek_v41:adam` 2–3,9|
|Growing group count|1|2|`replica:kimi_k3:adam` 3,9|
|Drawn readout bias|1|1|`mlp2_unitbias` 0|
|Free factor off the solved gauge|1|1|`post_norm` 1|
|No forward mark after compilation|1|1|`mlp3_tanh_nobias` 0|
|Undrawn init|1|1|`pretrained_mlp` 0|
|Unequated widths|1|1|`hourglass` 2|
|Unproved backward lift|1|1|`mlp2_relu` 0|

**First missing laws.** Growing `uses` needs a multiplicity-aware lift rather than treating reuse as fixed. For non-singleton batch or position sums the next lemma is an actual multi-example or multi-position forward and summed-VJP law. Growing router support needs a support-size law, and a growing group count needs a grouped-index law. Internal moments need a known finite cardinality; undeclared widths need a checked relation or a rectangular theorem. The GELU term needs a value/VJP interpretation, and a free factor needs a rule transporting its base away from the solved point. Unknown sizes need an exact binding. An undrawn start or a random readout bias requires a matching initial law. On the two compiled MLP solves a positive forward witness must survive masking to give a forward mark, and the backward lift still needs a theorem for a seed correlated with the readout when order-one logits are feasible. These are first stops only, not predictions of downstream gains.

First returned reasons on all 69 width-type solves (one string means all three agree; F/B/G otherwise):

```text
mlp2_relu	0	width	F: W_h1,b_h1; B: the backward row's lift across the LP's feasible set is unproved (its gain bound allows order-one logits, whose seed is correlated with the readout); G: W_in,b_in,W_h1,b_h1
mlp3_tanh_nobias	0	width	F: no op's init forward row is read through the master theorem; B: the backward row's lift across the LP's feasible set is unproved (its gain bound allows order-one logits, whose seed is correlated with the readout); G: W_in,W_h1,W_h2
mlp2_unitbias	0	width	b_out: a drawn readout bias
transformer	0	width	scores0: a sum over position label 1 without a proved singleton extent
transformer_heads_qk_glu	0	width	q_norm0 uses grows at rate 1, expected 0
deep	1	width	q_norm uses grows at rate 1, expected 0
deep_alpha_half	1	width	q_norm uses grows at rate 1, expected 0
deep_modern_tied_pos	2	width	q_norm uses grows at rate 1, expected 0
deep_normalized_logit	1	width	q_norm uses grows at rate 1, expected 0
deep_biases_posembed	1	width	scores: a sum over position label 1 without a proved singleton extent
attn_plain	1	width	scores: a sum over position label 1 without a proved singleton extent
attn_scaled	1	width	scores: a sum over position label 1 without a proved singleton extent
attn_norm_unit	1	width	scores: a sum over position label 1 without a proved singleton extent
hdit	2	width	skip uses grows at rate 1, expected 0
pretrained_mlp	0	width	W_h1: W_h1's init law undrawn is outside the program
pretrained_deep	1	width	q_norm uses grows at rate 1, expected 0
pretrained_ngpt	1	width	q_norm uses grows at rate 1, expected 0
deep_normalized_alpha_half	1	width	q_norm uses grows at rate 1, expected 0
moe	1	granularity	W_router support_over grows at rate 1, expected 0
moe	2	width	routed: a sum over batch label 0 without a proved singleton extent
moe	5	ray=granularity:1,width:1	W_router support_over grows at rate 1, expected 0
moe_unnormalized	1	granularity	W_router support_over grows at rate 1, expected 0
moe_unnormalized	2	width	routed: a sum over batch label 0 without a proved singleton extent
moe_unnormalized	5	ray=granularity:1,width:1	W_router support_over grows at rate 1, expected 0
moe_fixed_top	1	granularity	W_router support_over grows at rate 1, expected 0
moe_fixed_top	2	width	routed: a sum over batch label 0 without a proved singleton extent
moe_fixed_top	5	ray=granularity:1,width:1	W_router support_over grows at rate 1, expected 0
moe_fixed_top	6	ray=granularity:9/8,width:1	W_router support_over grows at rate 9/8, expected 0
moe_fixed_top	7	ray=granularity:7/8,width:1	W_router support_over grows at rate 7/8, expected 0
moe_fixed_top	8	ray=granularity:1,width:9/8	W_router support_over grows at rate 1, expected 0
moe_fixed_top	9	ray=granularity:1,width:7/8	W_router support_over grows at rate 1, expected 0
moe_fixed_top	10	ray=granularity:1,width:2	W_router support_over grows at rate 1, expected 0
moe_fixed_top	11	ray=granularity:9/8,width:2	W_router support_over grows at rate 9/8, expected 0
moe_fixed_top	12	ray=granularity:7/8,width:2	W_router support_over grows at rate 7/8, expected 0
moe_fixed_top	13	ray=granularity:1,width:17/8	W_router support_over grows at rate 1, expected 0
moe_fixed_top	14	ray=granularity:1,width:15/8	W_router support_over grows at rate 1, expected 0
moe_fixed_top	15	ray=granularity:1,width:4	W_router support_over grows at rate 1, expected 0
moe_fixed_top	16	ray=granularity:9/8,width:4	W_router support_over grows at rate 9/8, expected 0
moe_fixed_top	17	ray=granularity:7/8,width:4	W_router support_over grows at rate 7/8, expected 0
moe_fixed_top	18	ray=granularity:1,width:33/8	W_router support_over grows at rate 1, expected 0
moe_fixed_top	19	ray=granularity:1,width:31/8	W_router support_over grows at rate 1, expected 0
moe_fixed_top	20	ray=granularity:2,width:1	W_router support_over grows at rate 2, expected 0
moe_fixed_top	21	ray=granularity:17/8,width:1	W_router support_over grows at rate 17/8, expected 0
moe_fixed_top	22	ray=granularity:15/8,width:1	W_router support_over grows at rate 15/8, expected 0
moe_fixed_top	23	ray=granularity:2,width:9/8	W_router support_over grows at rate 2, expected 0
moe_fixed_top	24	ray=granularity:2,width:7/8	W_router support_over grows at rate 2, expected 0
moe_fixed_top	25	ray=granularity:4,width:1	W_router support_over grows at rate 4, expected 0
moe_fixed_top	26	ray=granularity:33/8,width:1	W_router support_over grows at rate 33/8, expected 0
moe_fixed_top	27	ray=granularity:31/8,width:1	W_router support_over grows at rate 31/8, expected 0
moe_fixed_top	28	ray=granularity:4,width:9/8	W_router support_over grows at rate 4, expected 0
moe_fixed_top	29	ray=granularity:4,width:7/8	W_router support_over grows at rate 4, expected 0
hourglass	0	inner	split: an internal moment needs a declared fixed fan-out
hourglass	1	outer	merge: an internal moment needs a declared fixed fan-out
hourglass	2	ray=inner:1,outer:1	undeclared width cannot be equated to a different dimension (b)
readout_stack	1	inner	gelu(mid.up): its term is outside the value semantics
readout_stack	2	outer	merge: an internal moment needs a declared fixed fan-out
readout_stack	5	ray=inner:1,outer:1	gelu(mid.up): its term is outside the value semantics
readout_stack_final_norm	1	inner	gelu(mid.up): its term is outside the value semantics
readout_stack_final_norm	2	outer	merge: an internal moment needs a declared fixed fan-out
readout_stack_final_norm	5	ray=inner:1,outer:1	gelu(mid.up): its term is outside the value semantics
attnres	1	width	q_norm0 uses grows at rate 1, expected 0
post_norm	1	width	res1: a free factor its base constant cannot carry off x*
llama-dense	0	width	rotary pair extent: unknown size
replica:deepseek_v41:adam	2	granularity	rotary pair extent: unknown size
replica:deepseek_v41:adam	3	width	rotary pair extent: unknown size
replica:deepseek_v41:adam	9	ray=granularity:1,width:1	rotary pair extent: unknown size
replica:kimi_k3:adam	2	granularity	blocks.0.layers.0.moe.router.weight support_over grows at rate 1, expected 0
replica:kimi_k3:adam	3	width	blocks.0.layers.0.mixer.wq group n4 grows at rate 1, expected 0
replica:kimi_k3:adam	9	ray=granularity:1,width:1	blocks.0.layers.0.mixer.wq group n4 grows at rate 1, expected 0
```


## Reach by graph, solve and pass

The comparison uses the supplied `/home/user/scratch/base.tsv` and only the two selected Adam graphs of `/home/user/scratch/base_replicas.tsv`. The latter contains an extra axis field. Matched graph, zero-based solve and pass keys exactly, checked every pass count against its names and the repeated certification counts against one another, and checked emitted axes against the replica baseline. No count is inferred from a refusal.

I ran the code of `/home/user/scratch/reach.py` via a worktree-local launcher. The supplied version hardcodes `ProcessPoolExecutor(6)`, so the launcher substitutes `ProcessPoolExecutor(int(os.environ["REACH_JOBS"]))` in memory and writes each emitted axis to a sidecar. The graph factories, seeding, derivations, checker, 160-character reason field and TSV result lines are unchanged. No source under scratch was edited. Grid order is `[*tests.derivation_grid.GRAPHS, "llama-dense"]`, explicitly passed to main. One invocation per replica after the grid. Commands from the combined worktree:

```sh
D=$PWD/.gitcombined
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
$H test env REACH_JOBS=2 PYTHONPATH=$PWD python $D/measure.py $D/grid.tsv
for pair in replica:deepseek_v41:adam replica:kimi_k3:adam; do
  $H test env REACH_JOBS=1 PYTHONPATH=$PWD python $D/measure.py $D/$pair.tsv $pair
done
```


```text
start grid Tue Dec 29 01:05:40 PM UTC 2026
336 /home/user/wt/combined/.gitcombined/grid.tsv
done grid Tue Dec 29 01:08:49 PM UTC 2026
start replica:deepseek_v41:adam Tue Dec 29 01:08:49 PM UTC 2026
30 /home/user/wt/combined/.gitcombined/replica:deepseek_v41:adam.tsv
done replica:deepseek_v41:adam Tue Dec 29 01:54:16 PM UTC 2026
start replica:kimi_k3:adam Tue Dec 29 01:54:16 PM UTC 2026
30 /home/user/wt/combined/.gitcombined/replica:kimi_k3:adam.tsv
done replica:kimi_k3:adam Tue Dec 29 02:00:11 PM UTC 2026
finished
exit:0
```


<details>
<summary>Local reach launcher used for this run</summary>

```python
import os, sys
from pathlib import Path
src=Path("/home/user/scratch/reach.py").read_text().replace('ProcessPoolExecutor(6)','ProcessPoolExecutor(int(os.environ["REACH_JOBS"]))')
src=src.replace('        cert = sum(', '''        with open(sys.argv[1]+".axes","a") as out_axes:
            axis=next(l[5:] for l in emitted[k].text.splitlines() if l.startswith('axis ')).replace(' ','=')
            print(name,k,axis,sep=chr(9),file=out_axes)
        cert = sum(''')
Path(sys.argv[1]+'.axes').write_text("")
if len(sys.argv)==2:
    from tests.derivation_grid import GRAPHS
    from tools.behaviour_dump import REPLICA_GOLDENS
    sys.argv.extend([*GRAPHS,"llama-dense"])
    Path(sys.argv[1]+'.pairs').write_text(''.join(f"replica:{m}:{o}\n" for m,o in REPLICA_GOLDENS))
exec(compile(src,"/home/user/scratch/reach.py","exec"))
```

</details>

Each pass shows base→combined mark counts with gained (+) and lost (−) names; no suffix means both differences are empty. Certification is counted once per solve, with the signed difference in certified count. These are the checker’s reported marks, not the unfiltered program candidates.

```text
graph	solve	axis	forward	backward	gradient	certified/total (Δ)
mlp2_relu	0	width	2→2	0→0	4→4	9/9→9/9 (+0)
mlp3_tanh_nobias	0	width	0→0	0→0	0→3 +W_in,W_h1,W_h2	8/8→8/8 (+0)
mlp2_unitbias	0	width	0→0	0→0	0→0	12/12→12/12 (+0)
transformer	0	width	0→0	0→0	0→0	40/40→40/40 (+0)
transformer_heads_qk_glu	0	width	0→0	0→0	0→0	0/52→0/52 (+0)
deep	0	depth	0→0	0→0	0→0	0/29→0/29 (+0)
deep	1	width	0→0	0→0	0→0	0/29→0/29 (+0)
deep	2	ray=depth:1,width:1	0→0	0→0	0→0	0/29→0/29 (+0)
deep_alpha_half	0	depth	0→0	0→0	0→0	0/27→0/27 (+0)
deep_alpha_half	1	width	0→0	0→0	0→0	0/27→0/27 (+0)
deep_alpha_half	2	ray=depth:1,width:1	0→0	0→0	0→0	0/27→0/27 (+0)
deep_modern_tied_pos	0	depth	0→0	0→0	0→0	0/30→0/30 (+0)
deep_modern_tied_pos	1	positions	0→0	0→0	0→0	0/30→0/30 (+0)
deep_modern_tied_pos	2	width	0→0	0→0	0→0	0/30→0/30 (+0)
deep_modern_tied_pos	3	ray=depth:1,positions:1	0→0	0→0	0→0	2/30→2/30 (+0)
deep_modern_tied_pos	4	ray=depth:1,width:1	0→0	0→0	0→0	0/30→0/30 (+0)
deep_modern_tied_pos	5	ray=positions:1,width:1	0→0	0→0	0→0	0/30→0/30 (+0)
deep_normalized_logit	0	depth	0→0	0→0	0→0	0/27→0/27 (+0)
deep_normalized_logit	1	width	0→0	0→0	0→0	0/27→0/27 (+0)
deep_normalized_logit	2	ray=depth:1,width:1	0→0	0→0	0→0	0/27→0/27 (+0)
deep_biases_posembed	0	depth	0→0	0→0	0→0	0/32→0/32 (+0)
deep_biases_posembed	1	width	0→0	0→0	0→0	0/32→0/32 (+0)
deep_biases_posembed	2	ray=depth:1,width:1	0→0	0→0	0→0	0/32→0/32 (+0)
attn_plain	0	seq	0→0	0→0	0→0	0/17→0/17 (+0)
attn_plain	1	width	0→0	0→0	0→0	11/17→11/17 (+0)
attn_plain	2	ray=seq:1,width:1	0→0	0→0	0→0	1/17→1/17 (+0)
attn_scaled	0	seq	0→0	0→0	0→0	0/18→0/18 (+0)
attn_scaled	1	width	0→0	0→0	0→0	0/18→0/18 (+0)
attn_scaled	2	ray=seq:1,width:1	0→0	0→0	0→0	0/18→0/18 (+0)
attn_norm_unit	0	seq	0→0	0→0	0→0	0/17→0/17 (+0)
attn_norm_unit	1	width	0→0	0→0	0→0	0/17→0/17 (+0)
attn_norm_unit	2	ray=seq:1,width:1	0→0	0→0	0→0	0/17→0/17 (+0)
hdit	0	depth_mid	0→0	0→0	0→0	0/94→0/94 (+0)
hdit	1	depth_outer	0→0	0→0	0→0	0/94→0/94 (+0)
hdit	2	width	0→0	0→0	0→0	0/94→0/94 (+0)
hdit	3	ray=depth_mid:1,depth_outer:1	0→0	0→0	0→0	0/94→0/94 (+0)
hdit	4	ray=depth_mid:1,width:1	0→0	0→0	0→0	4/94→4/94 (+0)
hdit	5	ray=depth_outer:1,width:1	0→0	0→0	0→0	2/94→2/94 (+0)
pretrained_mlp	0	width	0→0	0→0	0→0	0/8→0/8 (+0)
pretrained_deep	0	depth	0→0	0→0	0→0	0/17→0/17 (+0)
pretrained_deep	1	width	0→0	0→0	0→0	0/17→0/17 (+0)
pretrained_deep	2	ray=depth:1,width:1	0→0	0→0	0→0	0/17→0/17 (+0)
pretrained_ngpt	0	depth	0→0	0→0	0→0	0/15→0/15 (+0)
pretrained_ngpt	1	width	0→0	0→0	0→0	0/15→0/15 (+0)
pretrained_ngpt	2	ray=depth:1,width:1	0→0	0→0	0→0	0/15→0/15 (+0)
deep_normalized_alpha_half	0	depth	0→0	0→0	0→0	0/25→0/25 (+0)
deep_normalized_alpha_half	1	width	0→0	0→0	0→0	0/25→0/25 (+0)
deep_normalized_alpha_half	2	ray=depth:1,width:1	0→0	0→0	0→0	0/25→0/25 (+0)
moe	0	experts	0→0	0→0	0→0	0/20→0/20 (+0)
moe	1	granularity	0→0	0→0	0→0	0/20→0/20 (+0)
moe	2	width	0→0	0→0	0→0	0/20→0/20 (+0)
moe	3	ray=experts:1,granularity:1	0→0	0→0	0→0	0/20→0/20 (+0)
moe	4	ray=experts:1,width:1	0→0	0→0	0→0	0/20→0/20 (+0)
moe	5	ray=granularity:1,width:1	0→0	0→0	0→0	0/20→0/20 (+0)
moe_unnormalized	0	experts	0→0	0→0	0→0	0/20→0/20 (+0)
moe_unnormalized	1	granularity	0→0	0→0	0→0	0/20→0/20 (+0)
moe_unnormalized	2	width	0→0	0→0	0→0	0/20→0/20 (+0)
moe_unnormalized	3	ray=experts:1,granularity:1	0→0	0→0	0→0	0/20→0/20 (+0)
moe_unnormalized	4	ray=experts:1,width:1	0→0	0→0	0→0	0/20→0/20 (+0)
moe_unnormalized	5	ray=granularity:1,width:1	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	0	experts	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	1	granularity	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	2	width	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	3	ray=experts:1,granularity:1	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	4	ray=experts:1,width:1	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	5	ray=granularity:1,width:1	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	6	ray=granularity:9/8,width:1	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	7	ray=granularity:7/8,width:1	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	8	ray=granularity:1,width:9/8	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	9	ray=granularity:1,width:7/8	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	10	ray=granularity:1,width:2	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	11	ray=granularity:9/8,width:2	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	12	ray=granularity:7/8,width:2	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	13	ray=granularity:1,width:17/8	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	14	ray=granularity:1,width:15/8	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	15	ray=granularity:1,width:4	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	16	ray=granularity:9/8,width:4	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	17	ray=granularity:7/8,width:4	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	18	ray=granularity:1,width:33/8	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	19	ray=granularity:1,width:31/8	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	20	ray=granularity:2,width:1	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	21	ray=granularity:17/8,width:1	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	22	ray=granularity:15/8,width:1	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	23	ray=granularity:2,width:9/8	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	24	ray=granularity:2,width:7/8	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	25	ray=granularity:4,width:1	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	26	ray=granularity:33/8,width:1	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	27	ray=granularity:31/8,width:1	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	28	ray=granularity:4,width:9/8	0→0	0→0	0→0	0/20→0/20 (+0)
moe_fixed_top	29	ray=granularity:4,width:7/8	0→0	0→0	0→0	0/20→0/20 (+0)
hourglass	0	inner	0→0	0→0	0→0	12/12→12/12 (+0)
hourglass	1	outer	0→0	0→0	0→0	0/12→0/12 (+0)
hourglass	2	ray=inner:1,outer:1	0→0	0→0	0→0	0/12→0/12 (+0)
readout_stack	0	depth	0→0	0→0	0→0	0/14→0/14 (+0)
readout_stack	1	inner	0→0	0→0	0→0	0/14→0/14 (+0)
readout_stack	2	outer	0→0	0→0	0→0	0/14→0/14 (+0)
readout_stack	3	ray=depth:1,inner:1	0→0	0→0	0→0	0/14→0/14 (+0)
readout_stack	4	ray=depth:1,outer:1	0→0	0→0	0→0	0/14→0/14 (+0)
readout_stack	5	ray=inner:1,outer:1	0→0	0→0	0→0	1/14→1/14 (+0)
readout_stack_final_norm	0	depth	0→0	0→0	0→0	0/12→0/12 (+0)
readout_stack_final_norm	1	inner	0→0	0→0	0→0	0/12→0/12 (+0)
readout_stack_final_norm	2	outer	0→0	0→0	0→0	0/12→0/12 (+0)
readout_stack_final_norm	3	ray=depth:1,inner:1	0→0	0→0	0→0	0/12→0/12 (+0)
readout_stack_final_norm	4	ray=depth:1,outer:1	0→0	0→0	0→0	0/12→0/12 (+0)
readout_stack_final_norm	5	ray=inner:1,outer:1	0→0	0→0	0→0	1/12→1/12 (+0)
attnres	0	depth	0→0	0→0	0→0	0/53→0/53 (+0)
attnres	1	width	0→0	0→0	0→0	0/53→0/53 (+0)
attnres	2	ray=depth:1,width:1	0→0	0→0	0→0	0/53→0/53 (+0)
post_norm	0	depth	0→0	0→0	0→0	0/20→0/20 (+0)
post_norm	1	width	0→0	0→0	0→0	0/20→0/20 (+0)
post_norm	2	ray=depth:1,width:1	0→0	0→0	0→0	0/20→0/20 (+0)
llama-dense	0	width	0→0	0→0	0→0	0/78→0/78 (+0)
replica:deepseek_v41:adam	0	depth	0→0	0→0	0→0	0/150→0/150 (+0)
replica:deepseek_v41:adam	1	experts	0→0	0→0	0→0	0/150→0/150 (+0)
replica:deepseek_v41:adam	2	granularity	0→0	0→0	0→0	0/150→0/150 (+0)
replica:deepseek_v41:adam	3	width	0→0	0→0	0→0	0/150→0/150 (+0)
replica:deepseek_v41:adam	4	ray=depth:1,experts:1	0→0	0→0	0→0	0/150→0/150 (+0)
replica:deepseek_v41:adam	5	ray=depth:1,granularity:1	0→0	0→0	0→0	0/150→0/150 (+0)
replica:deepseek_v41:adam	6	ray=depth:1,width:1	0→0	0→0	0→0	0/150→0/150 (+0)
replica:deepseek_v41:adam	7	ray=experts:1,granularity:1	0→0	0→0	0→0	0/150→0/150 (+0)
replica:deepseek_v41:adam	8	ray=experts:1,width:1	0→0	0→0	0→0	0/150→0/150 (+0)
replica:deepseek_v41:adam	9	ray=granularity:1,width:1	0→0	0→0	0→0	0/150→0/150 (+0)
replica:kimi_k3:adam	0	depth	0→0	0→0	0→0	0/115→0/115 (+0)
replica:kimi_k3:adam	1	experts	0→0	0→0	0→0	0/115→0/115 (+0)
replica:kimi_k3:adam	2	granularity	0→0	0→0	0→0	0/115→0/115 (+0)
replica:kimi_k3:adam	3	width	0→0	0→0	0→0	0/115→0/115 (+0)
replica:kimi_k3:adam	4	ray=depth:1,experts:1	0→0	0→0	0→0	0/115→0/115 (+0)
replica:kimi_k3:adam	5	ray=depth:1,granularity:1	0→0	0→0	0→0	0/115→0/115 (+0)
replica:kimi_k3:adam	6	ray=depth:1,width:1	0→0	0→0	0→0	0/115→0/115 (+0)
replica:kimi_k3:adam	7	ray=experts:1,granularity:1	0→0	0→0	0→0	0/115→0/115 (+0)
replica:kimi_k3:adam	8	ray=experts:1,width:1	0→0	0→0	0→0	0/115→0/115 (+0)
replica:kimi_k3:adam	9	ray=granularity:1,width:1	0→0	0→0	0→0	0/115→0/115 (+0)
```


<details>
<summary>Raw grid + llama-dense TSV diff (zero lines of context)</summary>

```diff
--- base.tsv
+++ combined.tsv
@@ -4 +4 @@
-mlp3_tanh_nobias	0	forward	0		instruction 0: no homogeneous chain for the row's exact gauge	8/8
+mlp3_tanh_nobias	0	forward	0		no op's init forward row is read through the master theorem	8/8
@@ -6 +6 @@
-mlp3_tanh_nobias	0	gradient	0		no op with a matrix or vector parameter has a certified direct-seed cotangent	8/8
+mlp3_tanh_nobias	0	gradient	3	W_in,W_h1,W_h2		8/8
@@ -10,105 +10,105 @@
-transformer	0	forward	0		W_q0: W_q0 is not square	40/40
-transformer	0	backward	0		W_q0: W_q0 is not square	40/40
-transformer	0	gradient	0		W_q0: W_q0 is not square	40/40
-transformer_heads_qk_glu	0	forward	0		W_q0: W_q0 is not square	0/52
-transformer_heads_qk_glu	0	backward	0		W_q0: W_q0 is not square	0/52
-transformer_heads_qk_glu	0	gradient	0		W_q0: W_q0 is not square	0/52
-deep	0	forward	0		a repeated block (stream)	0/29
-deep	0	backward	0		a repeated block (stream)	0/29
-deep	0	gradient	0		a repeated block (stream)	0/29
-deep	1	forward	0		a repeated block (stream)	0/29
-deep	1	backward	0		a repeated block (stream)	0/29
-deep	1	gradient	0		a repeated block (stream)	0/29
-deep	2	forward	0		a repeated block (stream)	0/29
-deep	2	backward	0		a repeated block (stream)	0/29
-deep	2	gradient	0		a repeated block (stream)	0/29
-deep_alpha_half	0	forward	0		a repeated block (stream)	0/27
-deep_alpha_half	0	backward	0		a repeated block (stream)	0/27
-deep_alpha_half	0	gradient	0		a repeated block (stream)	0/27
-deep_alpha_half	1	forward	0		a repeated block (stream)	0/27
-deep_alpha_half	1	backward	0		a repeated block (stream)	0/27
-deep_alpha_half	1	gradient	0		a repeated block (stream)	0/27
-deep_alpha_half	2	forward	0		a repeated block (stream)	0/27
-deep_alpha_half	2	backward	0		a repeated block (stream)	0/27
-deep_alpha_half	2	gradient	0		a repeated block (stream)	0/27
-deep_modern_tied_pos	0	forward	0		a repeated block (stream)	0/30
-deep_modern_tied_pos	0	backward	0		a repeated block (stream)	0/30
-deep_modern_tied_pos	0	gradient	0		a repeated block (stream)	0/30
-deep_modern_tied_pos	1	forward	0		a repeated block (stream)	0/30
-deep_modern_tied_pos	1	backward	0		a repeated block (stream)	0/30
-deep_modern_tied_pos	1	gradient	0		a repeated block (stream)	0/30
-deep_modern_tied_pos	2	forward	0		a repeated block (stream)	0/30
-deep_modern_tied_pos	2	backward	0		a repeated block (stream)	0/30
-deep_modern_tied_pos	2	gradient	0		a repeated block (stream)	0/30
-deep_modern_tied_pos	3	forward	0		a repeated block (stream)	2/30
-deep_modern_tied_pos	3	backward	0		a repeated block (stream)	2/30
-deep_modern_tied_pos	3	gradient	0		a repeated block (stream)	2/30
-deep_modern_tied_pos	4	forward	0		a repeated block (stream)	0/30
-deep_modern_tied_pos	4	backward	0		a repeated block (stream)	0/30
-deep_modern_tied_pos	4	gradient	0		a repeated block (stream)	0/30
-deep_modern_tied_pos	5	forward	0		a repeated block (stream)	0/30
-deep_modern_tied_pos	5	backward	0		a repeated block (stream)	0/30
-deep_modern_tied_pos	5	gradient	0		a repeated block (stream)	0/30
-deep_normalized_logit	0	forward	0		a repeated block (stream)	0/27
-deep_normalized_logit	0	backward	0		a repeated block (stream)	0/27
-deep_normalized_logit	0	gradient	0		a repeated block (stream)	0/27
-deep_normalized_logit	1	forward	0		a repeated block (stream)	0/27
-deep_normalized_logit	1	backward	0		a repeated block (stream)	0/27
-deep_normalized_logit	1	gradient	0		a repeated block (stream)	0/27
-deep_normalized_logit	2	forward	0		a repeated block (stream)	0/27
-deep_normalized_logit	2	backward	0		a repeated block (stream)	0/27
-deep_normalized_logit	2	gradient	0		a repeated block (stream)	0/27
-deep_biases_posembed	0	forward	0		a repeated block (stream)	0/32
-deep_biases_posembed	0	backward	0		a repeated block (stream)	0/32
-deep_biases_posembed	0	gradient	0		a repeated block (stream)	0/32
-deep_biases_posembed	1	forward	0		a repeated block (stream)	0/32
-deep_biases_posembed	1	backward	0		a repeated block (stream)	0/32
-deep_biases_posembed	1	gradient	0		a repeated block (stream)	0/32
-deep_biases_posembed	2	forward	0		a repeated block (stream)	0/32
-deep_biases_posembed	2	backward	0		a repeated block (stream)	0/32
-deep_biases_posembed	2	gradient	0		a repeated block (stream)	0/32
-attn_plain	0	forward	0		no width label	0/17
-attn_plain	0	backward	0		no width label	0/17
-attn_plain	0	gradient	0		no width label	0/17
-attn_plain	1	forward	0		W_q: W_q is not square	11/17
-attn_plain	1	backward	0		W_q: W_q is not square	11/17
-attn_plain	1	gradient	0		W_q: W_q is not square	11/17
-attn_plain	2	forward	0		W_q: W_q is not square	1/17
-attn_plain	2	backward	0		W_q: W_q is not square	1/17
-attn_plain	2	gradient	0		W_q: W_q is not square	1/17
-attn_scaled	0	forward	0		no width label	0/18
-attn_scaled	0	backward	0		no width label	0/18
-attn_scaled	0	gradient	0		no width label	0/18
-attn_scaled	1	forward	0		W_q: W_q is not square	0/18
-attn_scaled	1	backward	0		W_q: W_q is not square	0/18
-attn_scaled	1	gradient	0		W_q: W_q is not square	0/18
-attn_scaled	2	forward	0		W_q: W_q is not square	0/18
-attn_scaled	2	backward	0		W_q: W_q is not square	0/18
-attn_scaled	2	gradient	0		W_q: W_q is not square	0/18
-attn_norm_unit	0	forward	0		no width label	0/17
-attn_norm_unit	0	backward	0		no width label	0/17
-attn_norm_unit	0	gradient	0		no width label	0/17
-attn_norm_unit	1	forward	0		W_q: W_q is not square	0/17
-attn_norm_unit	1	backward	0		W_q: W_q is not square	0/17
-attn_norm_unit	1	gradient	0		W_q: W_q is not square	0/17
-attn_norm_unit	2	forward	0		W_q: W_q is not square	0/17
-attn_norm_unit	2	backward	0		W_q: W_q is not square	0/17
-attn_norm_unit	2	gradient	0		W_q: W_q is not square	0/17
-hdit	0	forward	0		a repeated block (stream)	0/94
-hdit	0	backward	0		a repeated block (stream)	0/94
-hdit	0	gradient	0		a repeated block (stream)	0/94
-hdit	1	forward	0		a repeated block (stream)	0/94
-hdit	1	backward	0		a repeated block (stream)	0/94
-hdit	1	gradient	0		a repeated block (stream)	0/94
-hdit	2	forward	0		a repeated block (stream)	0/94
-hdit	2	backward	0		a repeated block (stream)	0/94
-hdit	2	gradient	0		a repeated block (stream)	0/94
-hdit	3	forward	0		a repeated block (stream)	0/94
-hdit	3	backward	0		a repeated block (stream)	0/94
-hdit	3	gradient	0		a repeated block (stream)	0/94
-hdit	4	forward	0		a repeated block (stream)	4/94
-hdit	4	backward	0		a repeated block (stream)	4/94
-hdit	4	gradient	0		a repeated block (stream)	4/94
-hdit	5	forward	0		a repeated block (stream)	2/94
-hdit	5	backward	0		a repeated block (stream)	2/94
-hdit	5	gradient	0		a repeated block (stream)	2/94
+transformer	0	forward	0		scores0: a sum over position label 1 without a proved singleton extent	40/40
+transformer	0	backward	0		scores0: a sum over position label 1 without a proved singleton extent	40/40
+transformer	0	gradient	0		scores0: a sum over position label 1 without a proved singleton extent	40/40
+transformer_heads_qk_glu	0	forward	0		q_norm0 uses grows at rate 1, expected 0	0/52
+transformer_heads_qk_glu	0	backward	0		q_norm0 uses grows at rate 1, expected 0	0/52
+transformer_heads_qk_glu	0	gradient	0		q_norm0 uses grows at rate 1, expected 0	0/52
+deep	0	forward	0		stream loop grows at rate 1, expected 0	0/29
+deep	0	backward	0		stream loop grows at rate 1, expected 0	0/29
+deep	0	gradient	0		stream loop grows at rate 1, expected 0	0/29
+deep	1	forward	0		q_norm uses grows at rate 1, expected 0	0/29
+deep	1	backward	0		q_norm uses grows at rate 1, expected 0	0/29
+deep	1	gradient	0		q_norm uses grows at rate 1, expected 0	0/29
+deep	2	forward	0		stream loop grows at rate 1, expected 0	0/29
+deep	2	backward	0		stream loop grows at rate 1, expected 0	0/29
+deep	2	gradient	0		stream loop grows at rate 1, expected 0	0/29
+deep_alpha_half	0	forward	0		stream loop grows at rate 1, expected 0	0/27
+deep_alpha_half	0	backward	0		stream loop grows at rate 1, expected 0	0/27
+deep_alpha_half	0	gradient	0		stream loop grows at rate 1, expected 0	0/27
+deep_alpha_half	1	forward	0		q_norm uses grows at rate 1, expected 0	0/27
+deep_alpha_half	1	backward	0		q_norm uses grows at rate 1, expected 0	0/27
+deep_alpha_half	1	gradient	0		q_norm uses grows at rate 1, expected 0	0/27
+deep_alpha_half	2	forward	0		stream loop grows at rate 1, expected 0	0/27
+deep_alpha_half	2	backward	0		stream loop grows at rate 1, expected 0	0/27
+deep_alpha_half	2	gradient	0		stream loop grows at rate 1, expected 0	0/27
+deep_modern_tied_pos	0	forward	0		stream loop grows at rate 1, expected 0	0/30
+deep_modern_tied_pos	0	backward	0		stream loop grows at rate 1, expected 0	0/30
+deep_modern_tied_pos	0	gradient	0		stream loop grows at rate 1, expected 0	0/30
+deep_modern_tied_pos	1	forward	0		effective positions grows at rate 1, expected 0	0/30
+deep_modern_tied_pos	1	backward	0		effective positions grows at rate 1, expected 0	0/30
+deep_modern_tied_pos	1	gradient	0		effective positions grows at rate 1, expected 0	0/30
+deep_modern_tied_pos	2	forward	0		q_norm uses grows at rate 1, expected 0	0/30
+deep_modern_tied_pos	2	backward	0		q_norm uses grows at rate 1, expected 0	0/30
+deep_modern_tied_pos	2	gradient	0		q_norm uses grows at rate 1, expected 0	0/30
+deep_modern_tied_pos	3	forward	0		stream loop grows at rate 1, expected 0	2/30
+deep_modern_tied_pos	3	backward	0		stream loop grows at rate 1, expected 0	2/30
+deep_modern_tied_pos	3	gradient	0		stream loop grows at rate 1, expected 0	2/30
+deep_modern_tied_pos	4	forward	0		stream loop grows at rate 1, expected 0	0/30
+deep_modern_tied_pos	4	backward	0		stream loop grows at rate 1, expected 0	0/30
+deep_modern_tied_pos	4	gradient	0		stream loop grows at rate 1, expected 0	0/30
+deep_modern_tied_pos	5	forward	0		effective positions grows at rate 1, expected 0	0/30
+deep_modern_tied_pos	5	backward	0		effective positions grows at rate 1, expected 0	0/30
+deep_modern_tied_pos	5	gradient	0		effective positions grows at rate 1, expected 0	0/30
+deep_normalized_logit	0	forward	0		stream loop grows at rate 1, expected 0	0/27
+deep_normalized_logit	0	backward	0		stream loop grows at rate 1, expected 0	0/27
+deep_normalized_logit	0	gradient	0		stream loop grows at rate 1, expected 0	0/27
+deep_normalized_logit	1	forward	0		q_norm uses grows at rate 1, expected 0	0/27
+deep_normalized_logit	1	backward	0		q_norm uses grows at rate 1, expected 0	0/27
+deep_normalized_logit	1	gradient	0		q_norm uses grows at rate 1, expected 0	0/27
+deep_normalized_logit	2	forward	0		stream loop grows at rate 1, expected 0	0/27
+deep_normalized_logit	2	backward	0		stream loop grows at rate 1, expected 0	0/27
+deep_normalized_logit	2	gradient	0		stream loop grows at rate 1, expected 0	0/27
+deep_biases_posembed	0	forward	0		stream loop grows at rate 1, expected 0	0/32
+deep_biases_posembed	0	backward	0		stream loop grows at rate 1, expected 0	0/32
+deep_biases_posembed	0	gradient	0		stream loop grows at rate 1, expected 0	0/32
+deep_biases_posembed	1	forward	0		scores: a sum over position label 1 without a proved singleton extent	0/32
+deep_biases_posembed	1	backward	0		scores: a sum over position label 1 without a proved singleton extent	0/32
+deep_biases_posembed	1	gradient	0		scores: a sum over position label 1 without a proved singleton extent	0/32
+deep_biases_posembed	2	forward	0		stream loop grows at rate 1, expected 0	0/32
+deep_biases_posembed	2	backward	0		stream loop grows at rate 1, expected 0	0/32
+deep_biases_posembed	2	gradient	0		stream loop grows at rate 1, expected 0	0/32
+attn_plain	0	forward	0		sequence grows at rate 1, expected 0	0/17
+attn_plain	0	backward	0		sequence grows at rate 1, expected 0	0/17
+attn_plain	0	gradient	0		sequence grows at rate 1, expected 0	0/17
+attn_plain	1	forward	0		scores: a sum over position label 1 without a proved singleton extent	11/17
+attn_plain	1	backward	0		scores: a sum over position label 1 without a proved singleton extent	11/17
+attn_plain	1	gradient	0		scores: a sum over position label 1 without a proved singleton extent	11/17
+attn_plain	2	forward	0		sequence grows at rate 1, expected 0	1/17
+attn_plain	2	backward	0		sequence grows at rate 1, expected 0	1/17
+attn_plain	2	gradient	0		sequence grows at rate 1, expected 0	1/17
+attn_scaled	0	forward	0		sequence grows at rate 1, expected 0	0/18
+attn_scaled	0	backward	0		sequence grows at rate 1, expected 0	0/18
+attn_scaled	0	gradient	0		sequence grows at rate 1, expected 0	0/18
+attn_scaled	1	forward	0		scores: a sum over position label 1 without a proved singleton extent	0/18
+attn_scaled	1	backward	0		scores: a sum over position label 1 without a proved singleton extent	0/18
+attn_scaled	1	gradient	0		scores: a sum over position label 1 without a proved singleton extent	0/18
+attn_scaled	2	forward	0		sequence grows at rate 1, expected 0	0/18
+attn_scaled	2	backward	0		sequence grows at rate 1, expected 0	0/18
+attn_scaled	2	gradient	0		sequence grows at rate 1, expected 0	0/18
+attn_norm_unit	0	forward	0		sequence grows at rate 1, expected 0	0/17
+attn_norm_unit	0	backward	0		sequence grows at rate 1, expected 0	0/17
+attn_norm_unit	0	gradient	0		sequence grows at rate 1, expected 0	0/17
+attn_norm_unit	1	forward	0		scores: a sum over position label 1 without a proved singleton extent	0/17
+attn_norm_unit	1	backward	0		scores: a sum over position label 1 without a proved singleton extent	0/17
+attn_norm_unit	1	gradient	0		scores: a sum over position label 1 without a proved singleton extent	0/17
+attn_norm_unit	2	forward	0		sequence grows at rate 1, expected 0	0/17
+attn_norm_unit	2	backward	0		sequence grows at rate 1, expected 0	0/17
+attn_norm_unit	2	gradient	0		sequence grows at rate 1, expected 0	0/17
+hdit	0	forward	0		mid loop grows at rate 1, expected 0	0/94
+hdit	0	backward	0		mid loop grows at rate 1, expected 0	0/94
+hdit	0	gradient	0		mid loop grows at rate 1, expected 0	0/94
+hdit	1	forward	0		enc loop grows at rate 1, expected 0	0/94
+hdit	1	backward	0		enc loop grows at rate 1, expected 0	0/94
+hdit	1	gradient	0		enc loop grows at rate 1, expected 0	0/94
+hdit	2	forward	0		skip uses grows at rate 1, expected 0	0/94
+hdit	2	backward	0		skip uses grows at rate 1, expected 0	0/94
+hdit	2	gradient	0		skip uses grows at rate 1, expected 0	0/94
+hdit	3	forward	0		enc loop grows at rate 1, expected 0	0/94
+hdit	3	backward	0		enc loop grows at rate 1, expected 0	0/94
+hdit	3	gradient	0		enc loop grows at rate 1, expected 0	0/94
+hdit	4	forward	0		mid loop grows at rate 1, expected 0	4/94
+hdit	4	backward	0		mid loop grows at rate 1, expected 0	4/94
+hdit	4	gradient	0		mid loop grows at rate 1, expected 0	4/94
+hdit	5	forward	0		enc loop grows at rate 1, expected 0	2/94
+hdit	5	backward	0		enc loop grows at rate 1, expected 0	2/94
+hdit	5	gradient	0		enc loop grows at rate 1, expected 0	2/94
@@ -118,219 +118,219 @@
-pretrained_deep	0	forward	0		a repeated block (stream)	0/17
-pretrained_deep	0	backward	0		a repeated block (stream)	0/17
-pretrained_deep	0	gradient	0		a repeated block (stream)	0/17
-pretrained_deep	1	forward	0		a repeated block (stream)	0/17
-pretrained_deep	1	backward	0		a repeated block (stream)	0/17
-pretrained_deep	1	gradient	0		a repeated block (stream)	0/17
-pretrained_deep	2	forward	0		a repeated block (stream)	0/17
-pretrained_deep	2	backward	0		a repeated block (stream)	0/17
-pretrained_deep	2	gradient	0		a repeated block (stream)	0/17
-pretrained_ngpt	0	forward	0		a repeated block (stream)	0/15
-pretrained_ngpt	0	backward	0		a repeated block (stream)	0/15
-pretrained_ngpt	0	gradient	0		a repeated block (stream)	0/15
-pretrained_ngpt	1	forward	0		a repeated block (stream)	0/15
-pretrained_ngpt	1	backward	0		a repeated block (stream)	0/15
-pretrained_ngpt	1	gradient	0		a repeated block (stream)	0/15
-pretrained_ngpt	2	forward	0		a repeated block (stream)	0/15
-pretrained_ngpt	2	backward	0		a repeated block (stream)	0/15
-pretrained_ngpt	2	gradient	0		a repeated block (stream)	0/15
-deep_normalized_alpha_half	0	forward	0		a repeated block (stream)	0/25
-deep_normalized_alpha_half	0	backward	0		a repeated block (stream)	0/25
-deep_normalized_alpha_half	0	gradient	0		a repeated block (stream)	0/25
-deep_normalized_alpha_half	1	forward	0		a repeated block (stream)	0/25
-deep_normalized_alpha_half	1	backward	0		a repeated block (stream)	0/25
-deep_normalized_alpha_half	1	gradient	0		a repeated block (stream)	0/25
-deep_normalized_alpha_half	2	forward	0		a repeated block (stream)	0/25
-deep_normalized_alpha_half	2	backward	0		a repeated block (stream)	0/25
-deep_normalized_alpha_half	2	gradient	0		a repeated block (stream)	0/25
-moe	0	forward	0		embed: embed is not an input layer	0/20
-moe	0	backward	0		embed: embed is not an input layer	0/20
-moe	0	gradient	0		embed: embed is not an input layer	0/20
-moe	1	forward	0		embed: embed is not an input layer	0/20
-moe	1	backward	0		embed: embed is not an input layer	0/20
-moe	1	gradient	0		embed: embed is not an input layer	0/20
-moe	2	forward	0		scores: an op after the readout	0/20
-moe	2	backward	0		scores: an op after the readout	0/20
-moe	2	gradient	0		scores: an op after the readout	0/20
-moe	3	forward	0		no width label	0/20
-moe	3	backward	0		no width label	0/20
-moe	3	gradient	0		no width label	0/20
-moe	4	forward	0		W_router: W_router is not square	0/20
-moe	4	backward	0		W_router: W_router is not square	0/20
-moe	4	gradient	0		W_router: W_router is not square	0/20
-moe	5	forward	0		W_router: W_router is not square	0/20
-moe	5	backward	0		W_router: W_router is not square	0/20
-moe	5	gradient	0		W_router: W_router is not square	0/20
-moe_unnormalized	0	forward	0		embed: embed is not an input layer	0/20
-moe_unnormalized	0	backward	0		embed: embed is not an input layer	0/20
-moe_unnormalized	0	gradient	0		embed: embed is not an input layer	0/20
-moe_unnormalized	1	forward	0		embed: embed is not an input layer	0/20
-moe_unnormalized	1	backward	0		embed: embed is not an input layer	0/20
-moe_unnormalized	1	gradient	0		embed: embed is not an input layer	0/20
-moe_unnormalized	2	forward	0		scores: an op after the readout	0/20
-moe_unnormalized	2	backward	0		scores: an op after the readout	0/20
-moe_unnormalized	2	gradient	0		scores: an op after the readout	0/20
-moe_unnormalized	3	forward	0		no width label	0/20
-moe_unnormalized	3	backward	0		no width label	0/20
-moe_unnormalized	3	gradient	0		no width label	0/20
-moe_unnormalized	4	forward	0		W_router: W_router is not square	0/20
-moe_unnormalized	4	backward	0		W_router: W_router is not square	0/20
-moe_unnormalized	4	gradient	0		W_router: W_router is not square	0/20
-moe_unnormalized	5	forward	0		W_router: W_router is not square	0/20
-moe_unnormalized	5	backward	0		W_router: W_router is not square	0/20
-moe_unnormalized	5	gradient	0		W_router: W_router is not square	0/20
-moe_fixed_top	0	forward	0		embed: embed is not an input layer	0/20
-moe_fixed_top	0	backward	0		embed: embed is not an input layer	0/20
-moe_fixed_top	0	gradient	0		embed: embed is not an input layer	0/20
-moe_fixed_top	1	forward	0		embed: embed is not an input layer	0/20
-moe_fixed_top	1	backward	0		embed: embed is not an input layer	0/20
-moe_fixed_top	1	gradient	0		embed: embed is not an input layer	0/20
-moe_fixed_top	2	forward	0		scores: an op after the readout	0/20
-moe_fixed_top	2	backward	0		scores: an op after the readout	0/20
-moe_fixed_top	2	gradient	0		scores: an op after the readout	0/20
-moe_fixed_top	3	forward	0		no width label	0/20
-moe_fixed_top	3	backward	0		no width label	0/20
-moe_fixed_top	3	gradient	0		no width label	0/20
-moe_fixed_top	4	forward	0		W_router: W_router is not square	0/20
-moe_fixed_top	4	backward	0		W_router: W_router is not square	0/20
-moe_fixed_top	4	gradient	0		W_router: W_router is not square	0/20
-moe_fixed_top	5	forward	0		W_router: W_router is not square	0/20
-moe_fixed_top	5	backward	0		W_router: W_router is not square	0/20
-moe_fixed_top	5	gradient	0		W_router: W_router is not square	0/20
-moe_fixed_top	6	forward	0		W_router: W_router is not square	0/20
-moe_fixed_top	6	backward	0		W_router: W_router is not square	0/20
-moe_fixed_top	6	gradient	0		W_router: W_router is not square	0/20
-moe_fixed_top	7	forward	0		W_router: W_router is not square	0/20
-moe_fixed_top	7	backward	0		W_router: W_router is not square	0/20
-moe_fixed_top	7	gradient	0		W_router: W_router is not square	0/20
-moe_fixed_top	8	forward	0		embed: embed is not square	0/20
-moe_fixed_top	8	backward	0		embed: embed is not square	0/20
-moe_fixed_top	8	gradient	0		embed: embed is not square	0/20
-moe_fixed_top	9	forward	0		embed: embed is not square	0/20
-moe_fixed_top	9	backward	0		embed: embed is not square	0/20
-moe_fixed_top	9	gradient	0		embed: embed is not square	0/20
-moe_fixed_top	10	forward	0		embed: embed is not square	0/20
-moe_fixed_top	10	backward	0		embed: embed is not square	0/20
-moe_fixed_top	10	gradient	0		embed: embed is not square	0/20
-moe_fixed_top	11	forward	0		no width label	0/20
-moe_fixed_top	11	backward	0		no width label	0/20
-moe_fixed_top	11	gradient	0		no width label	0/20
-moe_fixed_top	12	forward	0		no width label	0/20
-moe_fixed_top	12	backward	0		no width label	0/20
-moe_fixed_top	12	gradient	0		no width label	0/20
-moe_fixed_top	13	forward	0		embed: embed is not square	0/20
-moe_fixed_top	13	backward	0		embed: embed is not square	0/20
-moe_fixed_top	13	gradient	0		embed: embed is not square	0/20
-moe_fixed_top	14	forward	0		embed: embed is not square	0/20
-moe_fixed_top	14	backward	0		embed: embed is not square	0/20
-moe_fixed_top	14	gradient	0		embed: embed is not square	0/20
-moe_fixed_top	15	forward	0		embed: embed is not square	0/20
-moe_fixed_top	15	backward	0		embed: embed is not square	0/20
-moe_fixed_top	15	gradient	0		embed: embed is not square	0/20
-moe_fixed_top	16	forward	0		no width label	0/20
-moe_fixed_top	16	backward	0		no width label	0/20
-moe_fixed_top	16	gradient	0		no width label	0/20
-moe_fixed_top	17	forward	0		no width label	0/20
-moe_fixed_top	17	backward	0		no width label	0/20
-moe_fixed_top	17	gradient	0		no width label	0/20
-moe_fixed_top	18	forward	0		embed: embed is not square	0/20
-moe_fixed_top	18	backward	0		embed: embed is not square	0/20
-moe_fixed_top	18	gradient	0		embed: embed is not square	0/20
-moe_fixed_top	19	forward	0		embed: embed is not square	0/20
-moe_fixed_top	19	backward	0		embed: embed is not square	0/20
-moe_fixed_top	19	gradient	0		embed: embed is not square	0/20
-moe_fixed_top	20	forward	0		W_router: W_router is not square	0/20
-moe_fixed_top	20	backward	0		W_router: W_router is not square	0/20
-moe_fixed_top	20	gradient	0		W_router: W_router is not square	0/20
-moe_fixed_top	21	forward	0		W_router: W_router is not square	0/20
-moe_fixed_top	21	backward	0		W_router: W_router is not square	0/20
-moe_fixed_top	21	gradient	0		W_router: W_router is not square	0/20
-moe_fixed_top	22	forward	0		W_router: W_router is not square	0/20
-moe_fixed_top	22	backward	0		W_router: W_router is not square	0/20
-moe_fixed_top	22	gradient	0		W_router: W_router is not square	0/20
-moe_fixed_top	23	forward	0		no width label	0/20
-moe_fixed_top	23	backward	0		no width label	0/20
-moe_fixed_top	23	gradient	0		no width label	0/20
-moe_fixed_top	24	forward	0		no width label	0/20
-moe_fixed_top	24	backward	0		no width label	0/20
-moe_fixed_top	24	gradient	0		no width label	0/20
-moe_fixed_top	25	forward	0		W_router: W_router is not square	0/20
-moe_fixed_top	25	backward	0		W_router: W_router is not square	0/20
-moe_fixed_top	25	gradient	0		W_router: W_router is not square	0/20
-moe_fixed_top	26	forward	0		W_router: W_router is not square	0/20
-moe_fixed_top	26	backward	0		W_router: W_router is not square	0/20
-moe_fixed_top	26	gradient	0		W_router: W_router is not square	0/20
-moe_fixed_top	27	forward	0		W_router: W_router is not square	0/20
-moe_fixed_top	27	backward	0		W_router: W_router is not square	0/20
-moe_fixed_top	27	gradient	0		W_router: W_router is not square	0/20
-moe_fixed_top	28	forward	0		no width label	0/20
-moe_fixed_top	28	backward	0		no width label	0/20
-moe_fixed_top	28	gradient	0		no width label	0/20
-moe_fixed_top	29	forward	0		no width label	0/20
-moe_fixed_top	29	backward	0		no width label	0/20
-moe_fixed_top	29	gradient	0		no width label	0/20
-hourglass	0	forward	0		W_in: W_in is not an input layer	12/12
-hourglass	0	backward	0		W_in: W_in is not an input layer	12/12
-hourglass	0	gradient	0		W_in: W_in is not an input layer	12/12
-hourglass	1	forward	0		tanh(merge): an op after the readout	0/12
-hourglass	1	backward	0		tanh(merge): an op after the readout	0/12
-hourglass	1	gradient	0		tanh(merge): an op after the readout	0/12
-hourglass	2	forward	0		merge: merge is not square	0/12
-hourglass	2	backward	0		merge: merge is not square	0/12
-hourglass	2	gradient	0		merge: merge is not square	0/12
-readout_stack	0	forward	0		a repeated block (stream)	0/14
-readout_stack	0	backward	0		a repeated block (stream)	0/14
-readout_stack	0	gradient	0		a repeated block (stream)	0/14
-readout_stack	1	forward	0		a repeated block (stream)	0/14
-readout_stack	1	backward	0		a repeated block (stream)	0/14
-readout_stack	1	gradient	0		a repeated block (stream)	0/14
-readout_stack	2	forward	0		a repeated block (stream)	0/14
-readout_stack	2	backward	0		a repeated block (stream)	0/14
-readout_stack	2	gradient	0		a repeated block (stream)	0/14
-readout_stack	3	forward	0		a repeated block (stream)	0/14
-readout_stack	3	backward	0		a repeated block (stream)	0/14
-readout_stack	3	gradient	0		a repeated block (stream)	0/14
-readout_stack	4	forward	0		a repeated block (stream)	0/14
-readout_stack	4	backward	0		a repeated block (stream)	0/14
-readout_stack	4	gradient	0		a repeated block (stream)	0/14
-readout_stack	5	forward	0		a repeated block (stream)	1/14
-readout_stack	5	backward	0		a repeated block (stream)	1/14
-readout_stack	5	gradient	0		a repeated block (stream)	1/14
-readout_stack_final_norm	0	forward	0		a repeated block (stream)	0/12
-readout_stack_final_norm	0	backward	0		a repeated block (stream)	0/12
-readout_stack_final_norm	0	gradient	0		a repeated block (stream)	0/12
-readout_stack_final_norm	1	forward	0		a repeated block (stream)	0/12
-readout_stack_final_norm	1	backward	0		a repeated block (stream)	0/12
-readout_stack_final_norm	1	gradient	0		a repeated block (stream)	0/12
-readout_stack_final_norm	2	forward	0		a repeated block (stream)	0/12
-readout_stack_final_norm	2	backward	0		a repeated block (stream)	0/12
-readout_stack_final_norm	2	gradient	0		a repeated block (stream)	0/12
-readout_stack_final_norm	3	forward	0		a repeated block (stream)	0/12
-readout_stack_final_norm	3	backward	0		a repeated block (stream)	0/12
-readout_stack_final_norm	3	gradient	0		a repeated block (stream)	0/12
-readout_stack_final_norm	4	forward	0		a repeated block (stream)	0/12
-readout_stack_final_norm	4	backward	0		a repeated block (stream)	0/12
-readout_stack_final_norm	4	gradient	0		a repeated block (stream)	0/12
-readout_stack_final_norm	5	forward	0		a repeated block (stream)	1/12
-readout_stack_final_norm	5	backward	0		a repeated block (stream)	1/12
-readout_stack_final_norm	5	gradient	0		a repeated block (stream)	1/12
-attnres	0	forward	0		a repeated block (stream)	0/53
-attnres	0	backward	0		a repeated block (stream)	0/53
-attnres	0	gradient	0		a repeated block (stream)	0/53
-attnres	1	forward	0		a repeated block (stream)	0/53
-attnres	1	backward	0		a repeated block (stream)	0/53
-attnres	1	gradient	0		a repeated block (stream)	0/53
-attnres	2	forward	0		a repeated block (stream)	0/53
-attnres	2	backward	0		a repeated block (stream)	0/53
-attnres	2	gradient	0		a repeated block (stream)	0/53
-post_norm	0	forward	0		a repeated block (stream)	0/20
-post_norm	0	backward	0		a repeated block (stream)	0/20
-post_norm	0	gradient	0		a repeated block (stream)	0/20
-post_norm	1	forward	0		a repeated block (stream)	0/20
-post_norm	1	backward	0		a repeated block (stream)	0/20
-post_norm	1	gradient	0		a repeated block (stream)	0/20
-post_norm	2	forward	0		a repeated block (stream)	0/20
-post_norm	2	backward	0		a repeated block (stream)	0/20
-post_norm	2	gradient	0		a repeated block (stream)	0/20
-llama-dense	0	forward	0		tok.weight: input tok_ids is no compiled row	0/78
-llama-dense	0	backward	0		tok.weight: input tok_ids is no compiled row	0/78
-llama-dense	0	gradient	0		tok.weight: input tok_ids is no compiled row	0/78
+pretrained_deep	0	forward	0		stream loop grows at rate 1, expected 0	0/17
+pretrained_deep	0	backward	0		stream loop grows at rate 1, expected 0	0/17
+pretrained_deep	0	gradient	0		stream loop grows at rate 1, expected 0	0/17
+pretrained_deep	1	forward	0		q_norm uses grows at rate 1, expected 0	0/17
+pretrained_deep	1	backward	0		q_norm uses grows at rate 1, expected 0	0/17
+pretrained_deep	1	gradient	0		q_norm uses grows at rate 1, expected 0	0/17
+pretrained_deep	2	forward	0		stream loop grows at rate 1, expected 0	0/17
+pretrained_deep	2	backward	0		stream loop grows at rate 1, expected 0	0/17
+pretrained_deep	2	gradient	0		stream loop grows at rate 1, expected 0	0/17
+pretrained_ngpt	0	forward	0		stream loop grows at rate 1, expected 0	0/15
+pretrained_ngpt	0	backward	0		stream loop grows at rate 1, expected 0	0/15
+pretrained_ngpt	0	gradient	0		stream loop grows at rate 1, expected 0	0/15
+pretrained_ngpt	1	forward	0		q_norm uses grows at rate 1, expected 0	0/15
+pretrained_ngpt	1	backward	0		q_norm uses grows at rate 1, expected 0	0/15
+pretrained_ngpt	1	gradient	0		q_norm uses grows at rate 1, expected 0	0/15
+pretrained_ngpt	2	forward	0		stream loop grows at rate 1, expected 0	0/15
+pretrained_ngpt	2	backward	0		stream loop grows at rate 1, expected 0	0/15
+pretrained_ngpt	2	gradient	0		stream loop grows at rate 1, expected 0	0/15
+deep_normalized_alpha_half	0	forward	0		stream loop grows at rate 1, expected 0	0/25
+deep_normalized_alpha_half	0	backward	0		stream loop grows at rate 1, expected 0	0/25
+deep_normalized_alpha_half	0	gradient	0		stream loop grows at rate 1, expected 0	0/25
+deep_normalized_alpha_half	1	forward	0		q_norm uses grows at rate 1, expected 0	0/25
+deep_normalized_alpha_half	1	backward	0		q_norm uses grows at rate 1, expected 0	0/25
+deep_normalized_alpha_half	1	gradient	0		q_norm uses grows at rate 1, expected 0	0/25
+deep_normalized_alpha_half	2	forward	0		stream loop grows at rate 1, expected 0	0/25
+deep_normalized_alpha_half	2	backward	0		stream loop grows at rate 1, expected 0	0/25
+deep_normalized_alpha_half	2	gradient	0		stream loop grows at rate 1, expected 0	0/25
+moe	0	forward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe	0	backward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe	0	gradient	0		W_router support_over grows at rate 1, expected 0	0/20
+moe	1	forward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe	1	backward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe	1	gradient	0		W_router support_over grows at rate 1, expected 0	0/20
+moe	2	forward	0		routed: a sum over batch label 0 without a proved singleton extent	0/20
+moe	2	backward	0		routed: a sum over batch label 0 without a proved singleton extent	0/20
+moe	2	gradient	0		routed: a sum over batch label 0 without a proved singleton extent	0/20
+moe	3	forward	0		W_router support_over grows at rate 2, expected 0	0/20
+moe	3	backward	0		W_router support_over grows at rate 2, expected 0	0/20
+moe	3	gradient	0		W_router support_over grows at rate 2, expected 0	0/20
+moe	4	forward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe	4	backward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe	4	gradient	0		W_router support_over grows at rate 1, expected 0	0/20
+moe	5	forward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe	5	backward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe	5	gradient	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_unnormalized	0	forward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_unnormalized	0	backward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_unnormalized	0	gradient	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_unnormalized	1	forward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_unnormalized	1	backward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_unnormalized	1	gradient	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_unnormalized	2	forward	0		routed: a sum over batch label 0 without a proved singleton extent	0/20
+moe_unnormalized	2	backward	0		routed: a sum over batch label 0 without a proved singleton extent	0/20
+moe_unnormalized	2	gradient	0		routed: a sum over batch label 0 without a proved singleton extent	0/20
+moe_unnormalized	3	forward	0		W_router support_over grows at rate 2, expected 0	0/20
+moe_unnormalized	3	backward	0		W_router support_over grows at rate 2, expected 0	0/20
+moe_unnormalized	3	gradient	0		W_router support_over grows at rate 2, expected 0	0/20
+moe_unnormalized	4	forward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_unnormalized	4	backward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_unnormalized	4	gradient	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_unnormalized	5	forward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_unnormalized	5	backward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_unnormalized	5	gradient	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	0	forward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	0	backward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	0	gradient	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	1	forward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	1	backward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	1	gradient	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	2	forward	0		routed: a sum over batch label 0 without a proved singleton extent	0/20
+moe_fixed_top	2	backward	0		routed: a sum over batch label 0 without a proved singleton extent	0/20
+moe_fixed_top	2	gradient	0		routed: a sum over batch label 0 without a proved singleton extent	0/20
+moe_fixed_top	3	forward	0		W_router support_over grows at rate 2, expected 0	0/20
+moe_fixed_top	3	backward	0		W_router support_over grows at rate 2, expected 0	0/20
+moe_fixed_top	3	gradient	0		W_router support_over grows at rate 2, expected 0	0/20
+moe_fixed_top	4	forward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	4	backward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	4	gradient	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	5	forward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	5	backward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	5	gradient	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	6	forward	0		W_router support_over grows at rate 9/8, expected 0	0/20
+moe_fixed_top	6	backward	0		W_router support_over grows at rate 9/8, expected 0	0/20
+moe_fixed_top	6	gradient	0		W_router support_over grows at rate 9/8, expected 0	0/20
+moe_fixed_top	7	forward	0		W_router support_over grows at rate 7/8, expected 0	0/20
+moe_fixed_top	7	backward	0		W_router support_over grows at rate 7/8, expected 0	0/20
+moe_fixed_top	7	gradient	0		W_router support_over grows at rate 7/8, expected 0	0/20
+moe_fixed_top	8	forward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	8	backward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	8	gradient	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	9	forward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	9	backward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	9	gradient	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	10	forward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	10	backward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	10	gradient	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	11	forward	0		W_router support_over grows at rate 9/8, expected 0	0/20
+moe_fixed_top	11	backward	0		W_router support_over grows at rate 9/8, expected 0	0/20
+moe_fixed_top	11	gradient	0		W_router support_over grows at rate 9/8, expected 0	0/20
+moe_fixed_top	12	forward	0		W_router support_over grows at rate 7/8, expected 0	0/20
+moe_fixed_top	12	backward	0		W_router support_over grows at rate 7/8, expected 0	0/20
+moe_fixed_top	12	gradient	0		W_router support_over grows at rate 7/8, expected 0	0/20
+moe_fixed_top	13	forward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	13	backward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	13	gradient	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	14	forward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	14	backward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	14	gradient	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	15	forward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	15	backward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	15	gradient	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	16	forward	0		W_router support_over grows at rate 9/8, expected 0	0/20
+moe_fixed_top	16	backward	0		W_router support_over grows at rate 9/8, expected 0	0/20
+moe_fixed_top	16	gradient	0		W_router support_over grows at rate 9/8, expected 0	0/20
+moe_fixed_top	17	forward	0		W_router support_over grows at rate 7/8, expected 0	0/20
+moe_fixed_top	17	backward	0		W_router support_over grows at rate 7/8, expected 0	0/20
+moe_fixed_top	17	gradient	0		W_router support_over grows at rate 7/8, expected 0	0/20
+moe_fixed_top	18	forward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	18	backward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	18	gradient	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	19	forward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	19	backward	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	19	gradient	0		W_router support_over grows at rate 1, expected 0	0/20
+moe_fixed_top	20	forward	0		W_router support_over grows at rate 2, expected 0	0/20
+moe_fixed_top	20	backward	0		W_router support_over grows at rate 2, expected 0	0/20
+moe_fixed_top	20	gradient	0		W_router support_over grows at rate 2, expected 0	0/20
+moe_fixed_top	21	forward	0		W_router support_over grows at rate 17/8, expected 0	0/20
+moe_fixed_top	21	backward	0		W_router support_over grows at rate 17/8, expected 0	0/20
+moe_fixed_top	21	gradient	0		W_router support_over grows at rate 17/8, expected 0	0/20
+moe_fixed_top	22	forward	0		W_router support_over grows at rate 15/8, expected 0	0/20
+moe_fixed_top	22	backward	0		W_router support_over grows at rate 15/8, expected 0	0/20
+moe_fixed_top	22	gradient	0		W_router support_over grows at rate 15/8, expected 0	0/20
+moe_fixed_top	23	forward	0		W_router support_over grows at rate 2, expected 0	0/20
+moe_fixed_top	23	backward	0		W_router support_over grows at rate 2, expected 0	0/20
+moe_fixed_top	23	gradient	0		W_router support_over grows at rate 2, expected 0	0/20
+moe_fixed_top	24	forward	0		W_router support_over grows at rate 2, expected 0	0/20
+moe_fixed_top	24	backward	0		W_router support_over grows at rate 2, expected 0	0/20
+moe_fixed_top	24	gradient	0		W_router support_over grows at rate 2, expected 0	0/20
+moe_fixed_top	25	forward	0		W_router support_over grows at rate 4, expected 0	0/20
+moe_fixed_top	25	backward	0		W_router support_over grows at rate 4, expected 0	0/20
+moe_fixed_top	25	gradient	0		W_router support_over grows at rate 4, expected 0	0/20
+moe_fixed_top	26	forward	0		W_router support_over grows at rate 33/8, expected 0	0/20
+moe_fixed_top	26	backward	0		W_router support_over grows at rate 33/8, expected 0	0/20
+moe_fixed_top	26	gradient	0		W_router support_over grows at rate 33/8, expected 0	0/20
+moe_fixed_top	27	forward	0		W_router support_over grows at rate 31/8, expected 0	0/20
+moe_fixed_top	27	backward	0		W_router support_over grows at rate 31/8, expected 0	0/20
+moe_fixed_top	27	gradient	0		W_router support_over grows at rate 31/8, expected 0	0/20
+moe_fixed_top	28	forward	0		W_router support_over grows at rate 4, expected 0	0/20
+moe_fixed_top	28	backward	0		W_router support_over grows at rate 4, expected 0	0/20
+moe_fixed_top	28	gradient	0		W_router support_over grows at rate 4, expected 0	0/20
+moe_fixed_top	29	forward	0		W_router support_over grows at rate 4, expected 0	0/20
+moe_fixed_top	29	backward	0		W_router support_over grows at rate 4, expected 0	0/20
+moe_fixed_top	29	gradient	0		W_router support_over grows at rate 4, expected 0	0/20
+hourglass	0	forward	0		split: an internal moment needs a declared fixed fan-out	12/12
+hourglass	0	backward	0		split: an internal moment needs a declared fixed fan-out	12/12
+hourglass	0	gradient	0		split: an internal moment needs a declared fixed fan-out	12/12
+hourglass	1	forward	0		merge: an internal moment needs a declared fixed fan-out	0/12
+hourglass	1	backward	0		merge: an internal moment needs a declared fixed fan-out	0/12
+hourglass	1	gradient	0		merge: an internal moment needs a declared fixed fan-out	0/12
+hourglass	2	forward	0		undeclared width cannot be equated to a different dimension (b)	0/12
+hourglass	2	backward	0		undeclared width cannot be equated to a different dimension (b)	0/12
+hourglass	2	gradient	0		undeclared width cannot be equated to a different dimension (b)	0/12
+readout_stack	0	forward	0		mid loop grows at rate 1, expected 0	0/14
+readout_stack	0	backward	0		mid loop grows at rate 1, expected 0	0/14
+readout_stack	0	gradient	0		mid loop grows at rate 1, expected 0	0/14
+readout_stack	1	forward	0		gelu(mid.up): its term is outside the value semantics	0/14
+readout_stack	1	backward	0		gelu(mid.up): its term is outside the value semantics	0/14
+readout_stack	1	gradient	0		gelu(mid.up): its term is outside the value semantics	0/14
+readout_stack	2	forward	0		merge: an internal moment needs a declared fixed fan-out	0/14
+readout_stack	2	backward	0		merge: an internal moment needs a declared fixed fan-out	0/14
+readout_stack	2	gradient	0		merge: an internal moment needs a declared fixed fan-out	0/14
+readout_stack	3	forward	0		mid loop grows at rate 1, expected 0	0/14
+readout_stack	3	backward	0		mid loop grows at rate 1, expected 0	0/14
+readout_stack	3	gradient	0		mid loop grows at rate 1, expected 0	0/14
+readout_stack	4	forward	0		mid loop grows at rate 1, expected 0	0/14
+readout_stack	4	backward	0		mid loop grows at rate 1, expected 0	0/14
+readout_stack	4	gradient	0		mid loop grows at rate 1, expected 0	0/14
+readout_stack	5	forward	0		gelu(mid.up): its term is outside the value semantics	1/14
+readout_stack	5	backward	0		gelu(mid.up): its term is outside the value semantics	1/14
+readout_stack	5	gradient	0		gelu(mid.up): its term is outside the value semantics	1/14
+readout_stack_final_norm	0	forward	0		mid loop grows at rate 1, expected 0	0/12
+readout_stack_final_norm	0	backward	0		mid loop grows at rate 1, expected 0	0/12
+readout_stack_final_norm	0	gradient	0		mid loop grows at rate 1, expected 0	0/12
+readout_stack_final_norm	1	forward	0		gelu(mid.up): its term is outside the value semantics	0/12
+readout_stack_final_norm	1	backward	0		gelu(mid.up): its term is outside the value semantics	0/12
+readout_stack_final_norm	1	gradient	0		gelu(mid.up): its term is outside the value semantics	0/12
+readout_stack_final_norm	2	forward	0		merge: an internal moment needs a declared fixed fan-out	0/12
+readout_stack_final_norm	2	backward	0		merge: an internal moment needs a declared fixed fan-out	0/12
+readout_stack_final_norm	2	gradient	0		merge: an internal moment needs a declared fixed fan-out	0/12
+readout_stack_final_norm	3	forward	0		mid loop grows at rate 1, expected 0	0/12
+readout_stack_final_norm	3	backward	0		mid loop grows at rate 1, expected 0	0/12
+readout_stack_final_norm	3	gradient	0		mid loop grows at rate 1, expected 0	0/12
+readout_stack_final_norm	4	forward	0		mid loop grows at rate 1, expected 0	0/12
+readout_stack_final_norm	4	backward	0		mid loop grows at rate 1, expected 0	0/12
+readout_stack_final_norm	4	gradient	0		mid loop grows at rate 1, expected 0	0/12
+readout_stack_final_norm	5	forward	0		gelu(mid.up): its term is outside the value semantics	1/12
+readout_stack_final_norm	5	backward	0		gelu(mid.up): its term is outside the value semantics	1/12
+readout_stack_final_norm	5	gradient	0		gelu(mid.up): its term is outside the value semantics	1/12
+attnres	0	forward	0		stack loop grows at rate 1, expected 0	0/53
+attnres	0	backward	0		stack loop grows at rate 1, expected 0	0/53
+attnres	0	gradient	0		stack loop grows at rate 1, expected 0	0/53
+attnres	1	forward	0		q_norm0 uses grows at rate 1, expected 0	0/53
+attnres	1	backward	0		q_norm0 uses grows at rate 1, expected 0	0/53
+attnres	1	gradient	0		q_norm0 uses grows at rate 1, expected 0	0/53
+attnres	2	forward	0		stack loop grows at rate 1, expected 0	0/53
+attnres	2	backward	0		stack loop grows at rate 1, expected 0	0/53
+attnres	2	gradient	0		stack loop grows at rate 1, expected 0	0/53
+post_norm	0	forward	0		stream loop grows at rate 1, expected 0	0/20
+post_norm	0	backward	0		stream loop grows at rate 1, expected 0	0/20
+post_norm	0	gradient	0		stream loop grows at rate 1, expected 0	0/20
+post_norm	1	forward	0		res1: a free factor its base constant cannot carry off x*	0/20
+post_norm	1	backward	0		res1: a free factor its base constant cannot carry off x*	0/20
+post_norm	1	gradient	0		res1: a free factor its base constant cannot carry off x*	0/20
+post_norm	2	forward	0		stream loop grows at rate 1, expected 0	0/20
+post_norm	2	backward	0		stream loop grows at rate 1, expected 0	0/20
+post_norm	2	gradient	0		stream loop grows at rate 1, expected 0	0/20
+llama-dense	0	forward	0		rotary pair extent: unknown size	0/78
+llama-dense	0	backward	0		rotary pair extent: unknown size	0/78
+llama-dense	0	gradient	0		rotary pair extent: unknown size	0/78
```

</details>


<details>
<summary>Raw selected Adam replica TSV diff (axis inserted from sidecar)</summary>

```diff
--- base_replicas.tsv
+++ combined_replicas.tsv
@@ -1,60 +1,60 @@
-replica:deepseek_v41:adam	0	depth	forward	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	0	depth	backward	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	0	depth	gradient	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	1	experts	forward	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	1	experts	backward	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	1	experts	gradient	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	2	granularity	forward	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	2	granularity	backward	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	2	granularity	gradient	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	3	width	forward	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	3	width	backward	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	3	width	gradient	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	4	ray=depth:1,experts:1	forward	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	4	ray=depth:1,experts:1	backward	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	4	ray=depth:1,experts:1	gradient	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	5	ray=depth:1,granularity:1	forward	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	5	ray=depth:1,granularity:1	backward	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	5	ray=depth:1,granularity:1	gradient	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	6	ray=depth:1,width:1	forward	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	6	ray=depth:1,width:1	backward	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	6	ray=depth:1,width:1	gradient	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	7	ray=experts:1,granularity:1	forward	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	7	ray=experts:1,granularity:1	backward	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	7	ray=experts:1,granularity:1	gradient	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	8	ray=experts:1,width:1	forward	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	8	ray=experts:1,width:1	backward	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	8	ray=experts:1,width:1	gradient	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	9	ray=granularity:1,width:1	forward	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	9	ray=granularity:1,width:1	backward	0		a repeated block (stream)	0/150
-replica:deepseek_v41:adam	9	ray=granularity:1,width:1	gradient	0		a repeated block (stream)	0/150
-replica:kimi_k3:adam	0	depth	forward	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	0	depth	backward	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	0	depth	gradient	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	1	experts	forward	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	1	experts	backward	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	1	experts	gradient	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	2	granularity	forward	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	2	granularity	backward	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	2	granularity	gradient	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	3	width	forward	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	3	width	backward	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	3	width	gradient	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	4	ray=depth:1,experts:1	forward	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	4	ray=depth:1,experts:1	backward	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	4	ray=depth:1,experts:1	gradient	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	5	ray=depth:1,granularity:1	forward	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	5	ray=depth:1,granularity:1	backward	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	5	ray=depth:1,granularity:1	gradient	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	6	ray=depth:1,width:1	forward	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	6	ray=depth:1,width:1	backward	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	6	ray=depth:1,width:1	gradient	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	7	ray=experts:1,granularity:1	forward	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	7	ray=experts:1,granularity:1	backward	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	7	ray=experts:1,granularity:1	gradient	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	8	ray=experts:1,width:1	forward	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	8	ray=experts:1,width:1	backward	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	8	ray=experts:1,width:1	gradient	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	9	ray=granularity:1,width:1	forward	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	9	ray=granularity:1,width:1	backward	0		a repeated block (stream)	0/115
-replica:kimi_k3:adam	9	ray=granularity:1,width:1	gradient	0		a repeated block (stream)	0/115
+replica:deepseek_v41:adam	0	depth	forward	0		enc.stream loop grows at rate 1, expected 0	0/150
+replica:deepseek_v41:adam	0	depth	backward	0		enc.stream loop grows at rate 1, expected 0	0/150
+replica:deepseek_v41:adam	0	depth	gradient	0		enc.stream loop grows at rate 1, expected 0	0/150
+replica:deepseek_v41:adam	1	experts	forward	0		rotary pair extent: unknown size	0/150
+replica:deepseek_v41:adam	1	experts	backward	0		rotary pair extent: unknown size	0/150
+replica:deepseek_v41:adam	1	experts	gradient	0		rotary pair extent: unknown size	0/150
+replica:deepseek_v41:adam	2	granularity	forward	0		rotary pair extent: unknown size	0/150
+replica:deepseek_v41:adam	2	granularity	backward	0		rotary pair extent: unknown size	0/150
+replica:deepseek_v41:adam	2	granularity	gradient	0		rotary pair extent: unknown size	0/150
+replica:deepseek_v41:adam	3	width	forward	0		rotary pair extent: unknown size	0/150
+replica:deepseek_v41:adam	3	width	backward	0		rotary pair extent: unknown size	0/150
+replica:deepseek_v41:adam	3	width	gradient	0		rotary pair extent: unknown size	0/150
+replica:deepseek_v41:adam	4	ray=depth:1,experts:1	forward	0		enc.stream loop grows at rate 1, expected 0	0/150
+replica:deepseek_v41:adam	4	ray=depth:1,experts:1	backward	0		enc.stream loop grows at rate 1, expected 0	0/150
+replica:deepseek_v41:adam	4	ray=depth:1,experts:1	gradient	0		enc.stream loop grows at rate 1, expected 0	0/150
+replica:deepseek_v41:adam	5	ray=depth:1,granularity:1	forward	0		enc.stream loop grows at rate 1, expected 0	0/150
+replica:deepseek_v41:adam	5	ray=depth:1,granularity:1	backward	0		enc.stream loop grows at rate 1, expected 0	0/150
+replica:deepseek_v41:adam	5	ray=depth:1,granularity:1	gradient	0		enc.stream loop grows at rate 1, expected 0	0/150
+replica:deepseek_v41:adam	6	ray=depth:1,width:1	forward	0		enc.stream loop grows at rate 1, expected 0	0/150
+replica:deepseek_v41:adam	6	ray=depth:1,width:1	backward	0		enc.stream loop grows at rate 1, expected 0	0/150
+replica:deepseek_v41:adam	6	ray=depth:1,width:1	gradient	0		enc.stream loop grows at rate 1, expected 0	0/150
+replica:deepseek_v41:adam	7	ray=experts:1,granularity:1	forward	0		rotary pair extent: unknown size	0/150
+replica:deepseek_v41:adam	7	ray=experts:1,granularity:1	backward	0		rotary pair extent: unknown size	0/150
+replica:deepseek_v41:adam	7	ray=experts:1,granularity:1	gradient	0		rotary pair extent: unknown size	0/150
+replica:deepseek_v41:adam	8	ray=experts:1,width:1	forward	0		rotary pair extent: unknown size	0/150
+replica:deepseek_v41:adam	8	ray=experts:1,width:1	backward	0		rotary pair extent: unknown size	0/150
+replica:deepseek_v41:adam	8	ray=experts:1,width:1	gradient	0		rotary pair extent: unknown size	0/150
+replica:deepseek_v41:adam	9	ray=granularity:1,width:1	forward	0		rotary pair extent: unknown size	0/150
+replica:deepseek_v41:adam	9	ray=granularity:1,width:1	backward	0		rotary pair extent: unknown size	0/150
+replica:deepseek_v41:adam	9	ray=granularity:1,width:1	gradient	0		rotary pair extent: unknown size	0/150
+replica:kimi_k3:adam	0	depth	forward	0		depth_stack loop grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	0	depth	backward	0		depth_stack loop grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	0	depth	gradient	0		depth_stack loop grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	1	experts	forward	0		blocks.0.layers.0.moe.router.weight support_over grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	1	experts	backward	0		blocks.0.layers.0.moe.router.weight support_over grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	1	experts	gradient	0		blocks.0.layers.0.moe.router.weight support_over grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	2	granularity	forward	0		blocks.0.layers.0.moe.router.weight support_over grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	2	granularity	backward	0		blocks.0.layers.0.moe.router.weight support_over grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	2	granularity	gradient	0		blocks.0.layers.0.moe.router.weight support_over grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	3	width	forward	0		blocks.0.layers.0.mixer.wq group n4 grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	3	width	backward	0		blocks.0.layers.0.mixer.wq group n4 grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	3	width	gradient	0		blocks.0.layers.0.mixer.wq group n4 grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	4	ray=depth:1,experts:1	forward	0		depth_stack loop grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	4	ray=depth:1,experts:1	backward	0		depth_stack loop grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	4	ray=depth:1,experts:1	gradient	0		depth_stack loop grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	5	ray=depth:1,granularity:1	forward	0		depth_stack loop grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	5	ray=depth:1,granularity:1	backward	0		depth_stack loop grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	5	ray=depth:1,granularity:1	gradient	0		depth_stack loop grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	6	ray=depth:1,width:1	forward	0		depth_stack loop grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	6	ray=depth:1,width:1	backward	0		depth_stack loop grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	6	ray=depth:1,width:1	gradient	0		depth_stack loop grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	7	ray=experts:1,granularity:1	forward	0		blocks.0.layers.0.moe.router.weight support_over grows at rate 2, expected 0	0/115
+replica:kimi_k3:adam	7	ray=experts:1,granularity:1	backward	0		blocks.0.layers.0.moe.router.weight support_over grows at rate 2, expected 0	0/115
+replica:kimi_k3:adam	7	ray=experts:1,granularity:1	gradient	0		blocks.0.layers.0.moe.router.weight support_over grows at rate 2, expected 0	0/115
+replica:kimi_k3:adam	8	ray=experts:1,width:1	forward	0		blocks.0.layers.0.mixer.wq group n4 grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	8	ray=experts:1,width:1	backward	0		blocks.0.layers.0.mixer.wq group n4 grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	8	ray=experts:1,width:1	gradient	0		blocks.0.layers.0.mixer.wq group n4 grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	9	ray=granularity:1,width:1	forward	0		blocks.0.layers.0.mixer.wq group n4 grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	9	ray=granularity:1,width:1	backward	0		blocks.0.layers.0.mixer.wq group n4 grows at rate 1, expected 0	0/115
+replica:kimi_k3:adam	9	ray=granularity:1,width:1	gradient	0		blocks.0.layers.0.mixer.wq group n4 grows at rate 1, expected 0	0/115
```

</details>


## Certification stacks: before and after

Ran `$H test python -m tools.cert_whatif` in the same isolated base archive and in the combined worktree, each with its own PYTHONPATH and core. Both returned 0. The complete stdout is identical (including every per-coefficient stack), so it is quoted once for both. This tool's own default eight-model Adam population is different from the reach grid. Family acceptance is a what-if, not a strict verdict.

```text
emitted llama-dense
emitted mlp
emitted lookup_mlp
emitted prenorm_mlp_stack
emitted transformer
emitted gpt
emitted deep_transformer
emitted attention_block
coefficients 355, certified strictly 67
ending families:
   165  other
    58  unstated premise
     2  given input
reachable by accepting families: 130
    57  decided premise
     6  credit init_coherent=#averaged
credit targets: coefficients whose stack needs the claim's credit, certified with every family accepted, of which it is the only family; on stacks ending in a refused family
     6    6    3  init_coherent=#averaged
>= 1: stacks 0 families - (predict 67, jointly 67); pruned jointly 0 families -: 67
>= 10: stacks 0 families - (predict 67, jointly 67); pruned jointly 0 families -: 67
>= 50: stacks 0 families - (predict 67, jointly 67); pruned jointly 0 families -: 67
>= 130: stacks 2 families credit init_coherent=#averaged|decided premise (predict 130, jointly 130); pruned jointly 2 families credit init_coherent=#averaged|decided premise: 130
```


<details>
<summary>Full raw stdout, identical for base and combined</summary>

```text
emitted llama-dense
emitted mlp
emitted lookup_mlp
emitted prenorm_mlp_stack
emitted transformer
emitted gpt
emitted deep_transformer
emitted attention_block
coefficients 355, certified strictly 67
stacks (families accepted, then the family that ends it; - certified):
  attention_block.0 alpha[scores]: - -> given input
  attention_block.0 mu[W_k]: - -> unstated premise
  attention_block.0 mu[W_o]: credit init_coherent=#averaged -> unstated premise
  attention_block.0 mu[W_q]: - -> unstated premise
  attention_block.0 mu[W_v]: - -> unstated premise
  attention_block.0 mu[embed]: - -> unstated premise
  attention_block.0 mu[ln]: - -> unstated premise
  attention_block.0 mu[ln_f]: - -> unstated premise
  attention_block.0 mu[unembed]: - -> unstated premise
  attention_block.0 sigma[W_k]: - -> unstated premise
  attention_block.0 sigma[W_o]: credit init_coherent=#averaged -> unstated premise
  attention_block.0 sigma[W_q]: - -> unstated premise
  attention_block.0 sigma[W_v]: - -> unstated premise
  attention_block.0 sigma[embed]: - -> unstated premise
  attention_block.0 sigma[ln]: - -> unstated premise
  attention_block.0 sigma[ln_f]: - -> unstated premise
  attention_block.0 sigma[unembed]: - -> unstated premise
  attention_block.1 alpha[scores]: - -> -
  attention_block.1 mu[W_k]: - -> -
  attention_block.1 mu[W_o]: credit init_coherent=#averaged -> -
  attention_block.1 mu[W_q]: - -> -
  attention_block.1 mu[W_v]: - -> -
  attention_block.1 mu[embed]: - -> -
  attention_block.1 mu[ln]: - -> -
  attention_block.1 mu[ln_f]: credit init_coherent=#averaged -> -
  attention_block.1 mu[unembed]: credit init_coherent=#averaged -> -
  attention_block.1 sigma[W_k]: - -> -
  attention_block.1 sigma[W_o]: credit init_coherent=#averaged -> -
  attention_block.1 sigma[W_q]: - -> -
  attention_block.1 sigma[W_v]: - -> -
  attention_block.1 sigma[embed]: - -> -
  attention_block.1 sigma[ln]: - -> -
  attention_block.1 sigma[ln_f]: credit init_coherent=#averaged -> -
  attention_block.1 sigma[unembed]: credit init_coherent=#averaged -> -
  attention_block.2 alpha[scores]: - -> -
  attention_block.2 mu[W_k]: - -> unstated premise
  attention_block.2 mu[W_o]: - -> unstated premise
  attention_block.2 mu[W_q]: - -> unstated premise
  attention_block.2 mu[W_v]: - -> unstated premise
  attention_block.2 mu[embed]: - -> unstated premise
  attention_block.2 mu[ln]: - -> unstated premise
  attention_block.2 mu[ln_f]: - -> unstated premise
  attention_block.2 mu[unembed]: - -> unstated premise
  attention_block.2 sigma[W_k]: - -> unstated premise
  attention_block.2 sigma[W_o]: credit init_coherent=#averaged -> unstated premise
  attention_block.2 sigma[W_q]: - -> unstated premise
  attention_block.2 sigma[W_v]: - -> unstated premise
  attention_block.2 sigma[embed]: - -> unstated premise
  attention_block.2 sigma[ln]: - -> unstated premise
  attention_block.2 sigma[ln_f]: - -> unstated premise
  attention_block.2 sigma[unembed]: - -> unstated premise
  deep_transformer.0 alpha[res_attn]: depth|depth tying|update attained -> other
  deep_transformer.0 alpha[res_mlp]: depth|depth tying|update attained -> other
  deep_transformer.0 alpha[scores]: - -> given input
  deep_transformer.0 mu[W_down]: depth|depth tying|update attained -> other
  deep_transformer.0 mu[W_k]: depth|depth tying|update attained -> other
  deep_transformer.0 mu[W_o]: depth|depth tying|update attained -> other
  deep_transformer.0 mu[W_q]: depth|depth tying|update attained -> other
  deep_transformer.0 mu[W_up]: depth|depth tying|update attained -> other
  deep_transformer.0 mu[W_v]: depth|depth tying|update attained -> other
  deep_transformer.0 mu[embed]: depth|depth tying|update attained -> other
  deep_transformer.0 mu[k_norm]: depth|depth tying|update attained -> other
  deep_transformer.0 mu[ln_attn]: depth|depth tying|update attained -> other
  deep_transformer.0 mu[ln_f]: depth|depth tying|update attained -> other
  deep_transformer.0 mu[ln_mlp]: depth|depth tying|update attained -> other
  deep_transformer.0 mu[q_norm]: depth|depth tying|update attained -> other
  deep_transformer.0 mu[unembed]: depth|depth tying|update attained -> other
  deep_transformer.0 sigma[W_down]: depth|depth tying|update attained -> other
  deep_transformer.0 sigma[W_k]: depth|depth tying|update attained -> other
  deep_transformer.0 sigma[W_o]: depth|depth tying|update attained -> other
  deep_transformer.0 sigma[W_q]: depth|depth tying|update attained -> other
  deep_transformer.0 sigma[W_up]: depth|depth tying|update attained -> other
  deep_transformer.0 sigma[W_v]: depth|depth tying|update attained -> other
  deep_transformer.0 sigma[embed]: depth|depth tying|update attained -> other
  deep_transformer.0 sigma[k_norm]: depth|depth tying|update attained -> other
  deep_transformer.0 sigma[ln_attn]: depth|depth tying|update attained -> other
  deep_transformer.0 sigma[ln_f]: depth|depth tying|update attained -> other
  deep_transformer.0 sigma[ln_mlp]: depth|depth tying|update attained -> other
  deep_transformer.0 sigma[q_norm]: depth|depth tying|update attained -> other
  deep_transformer.0 sigma[unembed]: depth|depth tying|update attained -> other
  deep_transformer.1 alpha[res_attn]: depth|depth tying|update attained -> other
  deep_transformer.1 alpha[res_mlp]: depth|depth tying|update attained -> other
  deep_transformer.1 alpha[scores]: depth|update attained -> other
  deep_transformer.1 mu[W_down]: depth|update attained -> other
  deep_transformer.1 mu[W_k]: depth|update attained -> other
  deep_transformer.1 mu[W_o]: depth|update attained -> other
  deep_transformer.1 mu[W_q]: depth|update attained -> other
  deep_transformer.1 mu[W_up]: depth|update attained -> other
  deep_transformer.1 mu[W_v]: depth|update attained -> other
  deep_transformer.1 mu[embed]: depth|update attained -> other
  deep_transformer.1 mu[k_norm]: depth|update attained -> other
  deep_transformer.1 mu[ln_attn]: depth|update attained -> other
  deep_transformer.1 mu[ln_f]: depth|update attained -> other
  deep_transformer.1 mu[ln_mlp]: depth|update attained -> other
  deep_transformer.1 mu[q_norm]: depth|update attained -> other
  deep_transformer.1 mu[unembed]: depth|update attained -> other
  deep_transformer.1 sigma[W_down]: depth|update attained -> other
  deep_transformer.1 sigma[W_k]: depth|update attained -> other
  deep_transformer.1 sigma[W_o]: depth|update attained -> other
  deep_transformer.1 sigma[W_q]: depth|update attained -> other
  deep_transformer.1 sigma[W_up]: depth|update attained -> other
  deep_transformer.1 sigma[W_v]: depth|update attained -> other
  deep_transformer.1 sigma[embed]: depth|update attained -> other
  deep_transformer.1 sigma[k_norm]: depth|update attained -> other
  deep_transformer.1 sigma[ln_attn]: depth|update attained -> other
  deep_transformer.1 sigma[ln_f]: depth|update attained -> other
  deep_transformer.1 sigma[ln_mlp]: depth|update attained -> other
  deep_transformer.1 sigma[q_norm]: depth|update attained -> other
  deep_transformer.1 sigma[unembed]: depth|update attained -> other
  deep_transformer.2 alpha[res_attn]: depth|depth tying|update attained -> other
  deep_transformer.2 alpha[res_mlp]: depth|depth tying|update attained -> other
  deep_transformer.2 alpha[scores]: depth|update attained -> other
  deep_transformer.2 mu[W_down]: depth|depth tying|update attained -> other
  deep_transformer.2 mu[W_k]: depth|depth tying|update attained -> other
  deep_transformer.2 mu[W_o]: depth|depth tying|update attained -> other
  deep_transformer.2 mu[W_q]: depth|depth tying|update attained -> other
  deep_transformer.2 mu[W_up]: depth|depth tying|update attained -> other
  deep_transformer.2 mu[W_v]: depth|depth tying|update attained -> other
  deep_transformer.2 mu[embed]: depth|depth tying|update attained -> other
  deep_transformer.2 mu[k_norm]: depth|depth tying|update attained -> other
  deep_transformer.2 mu[ln_attn]: depth|depth tying|update attained -> other
  deep_transformer.2 mu[ln_f]: depth|depth tying|update attained -> other
  deep_transformer.2 mu[ln_mlp]: depth|depth tying|update attained -> other
  deep_transformer.2 mu[q_norm]: depth|depth tying|update attained -> other
  deep_transformer.2 mu[unembed]: depth|depth tying|update attained -> other
  deep_transformer.2 sigma[W_down]: depth|depth tying|update attained -> other
  deep_transformer.2 sigma[W_k]: depth|depth tying|update attained -> other
  deep_transformer.2 sigma[W_o]: depth|depth tying|update attained -> other
  deep_transformer.2 sigma[W_q]: depth|depth tying|update attained -> other
  deep_transformer.2 sigma[W_up]: depth|depth tying|update attained -> other
  deep_transformer.2 sigma[W_v]: depth|depth tying|update attained -> other
  deep_transformer.2 sigma[embed]: depth|depth tying|update attained -> other
  deep_transformer.2 sigma[k_norm]: depth|depth tying|update attained -> other
  deep_transformer.2 sigma[ln_attn]: depth|depth tying|update attained -> other
  deep_transformer.2 sigma[ln_f]: depth|depth tying|update attained -> other
  deep_transformer.2 sigma[ln_mlp]: depth|depth tying|update attained -> other
  deep_transformer.2 sigma[q_norm]: depth|depth tying|update attained -> other
  deep_transformer.2 sigma[unembed]: depth|depth tying|update attained -> other
  gpt.0 alpha[scores0]: decided premise -> -
  gpt.0 alpha[scores1]: decided premise -> -
  gpt.0 mu[W_down0]: decided premise -> -
  gpt.0 mu[W_down1]: decided premise -> -
  gpt.0 mu[W_k0]: decided premise -> -
  gpt.0 mu[W_k1]: decided premise -> -
  gpt.0 mu[W_o0]: decided premise -> -
  gpt.0 mu[W_o1]: decided premise -> -
  gpt.0 mu[W_q0]: decided premise -> -
  gpt.0 mu[W_q1]: decided premise -> -
  gpt.0 mu[W_up0]: decided premise -> -
  gpt.0 mu[W_up1]: decided premise -> -
  gpt.0 mu[W_v0]: decided premise -> -
  gpt.0 mu[W_v1]: decided premise -> -
  gpt.0 mu[b_down0]: decided premise -> -
  gpt.0 mu[b_down1]: decided premise -> -
  gpt.0 mu[b_o0]: decided premise -> -
  gpt.0 mu[b_o1]: decided premise -> -
  gpt.0 mu[b_q0]: decided premise -> -
  gpt.0 mu[b_q1]: decided premise -> -
  gpt.0 mu[b_up0]: decided premise -> -
  gpt.0 mu[b_up1]: decided premise -> -
  gpt.0 mu[b_v0]: decided premise -> -
  gpt.0 mu[b_v1]: decided premise -> -
  gpt.0 mu[head]: decided premise -> -
  gpt.0 mu[ln1_0]: decided premise -> -
  gpt.0 mu[ln1_1]: decided premise -> -
  gpt.0 mu[ln1_b0]: decided premise -> -
  gpt.0 mu[ln1_b1]: decided premise -> -
  gpt.0 mu[ln2_0]: decided premise -> -
  gpt.0 mu[ln2_1]: decided premise -> -
  gpt.0 mu[ln2_b0]: decided premise -> -
  gpt.0 mu[ln2_b1]: decided premise -> -
  gpt.0 mu[ln_f]: decided premise -> -
  gpt.0 mu[ln_f_b]: decided premise -> -
  gpt.0 mu[wpe]: decided premise -> -
  gpt.0 mu[wte]: decided premise -> -
  gpt.0 sigma[W_down0]: decided premise -> -
  gpt.0 sigma[W_down1]: decided premise -> -
  gpt.0 sigma[W_k0]: decided premise -> -
  gpt.0 sigma[W_k1]: decided premise -> -
  gpt.0 sigma[W_o0]: decided premise -> -
  gpt.0 sigma[W_o1]: decided premise -> -
  gpt.0 sigma[W_q0]: decided premise -> -
  gpt.0 sigma[W_q1]: decided premise -> -
  gpt.0 sigma[W_up0]: decided premise -> -
  gpt.0 sigma[W_up1]: decided premise -> -
  gpt.0 sigma[W_v0]: decided premise -> -
  gpt.0 sigma[W_v1]: decided premise -> -
  gpt.0 sigma[head]: decided premise -> -
  gpt.0 sigma[ln1_0]: decided premise -> -
  gpt.0 sigma[ln1_1]: decided premise -> -
  gpt.0 sigma[ln2_0]: decided premise -> -
  gpt.0 sigma[ln2_1]: decided premise -> -
  gpt.0 sigma[ln_f]: decided premise -> -
  gpt.0 sigma[wpe]: decided premise -> -
  gpt.0 sigma[wte]: decided premise -> -
  llama-dense.0 mu[blocks.0.attn_norm.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.0.mixer.wk.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.0.mixer.wo.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.0.mixer.wq.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.0.mixer.wv.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.0.mlp.w1.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.0.mlp.w2.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.0.mlp.w3.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.0.mlp_norm.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.1.attn_norm.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.1.mixer.wk.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.1.mixer.wo.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.1.mixer.wq.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.1.mixer.wv.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.1.mlp.w1.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.1.mlp.w2.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.1.mlp.w3.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.1.mlp_norm.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.2.attn_norm.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.2.mixer.wk.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.2.mixer.wo.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.2.mixer.wq.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.2.mixer.wv.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.2.mlp.w1.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.2.mlp.w2.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.2.mlp.w3.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.2.mlp_norm.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.3.attn_norm.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.3.mixer.wk.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.3.mixer.wo.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.3.mixer.wq.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.3.mixer.wv.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.3.mlp.w1.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.3.mlp.w2.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.3.mlp.w3.weight]: across overlap|update attained -> other
  llama-dense.0 mu[blocks.3.mlp_norm.weight]: across overlap|update attained -> other
  llama-dense.0 mu[norm.weight]: across overlap|update attained -> other
  llama-dense.0 mu[out.weight]: across overlap|update attained -> other
  llama-dense.0 mu[tok.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.0.attn_norm.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.0.mixer.wk.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.0.mixer.wo.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.0.mixer.wq.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.0.mixer.wv.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.0.mlp.w1.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.0.mlp.w2.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.0.mlp.w3.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.0.mlp_norm.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.1.attn_norm.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.1.mixer.wk.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.1.mixer.wo.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.1.mixer.wq.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.1.mixer.wv.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.1.mlp.w1.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.1.mlp.w2.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.1.mlp.w3.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.1.mlp_norm.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.2.attn_norm.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.2.mixer.wk.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.2.mixer.wo.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.2.mixer.wq.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.2.mixer.wv.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.2.mlp.w1.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.2.mlp.w2.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.2.mlp.w3.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.2.mlp_norm.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.3.attn_norm.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.3.mixer.wk.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.3.mixer.wo.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.3.mixer.wq.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.3.mixer.wv.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.3.mlp.w1.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.3.mlp.w2.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.3.mlp.w3.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[blocks.3.mlp_norm.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[norm.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[out.weight]: across overlap|update attained -> other
  llama-dense.0 sigma[tok.weight]: across overlap|update attained -> other
  lookup_mlp.0 mu[W_h]: - -> -
  lookup_mlp.0 mu[W_out]: - -> -
  lookup_mlp.0 mu[embed]: - -> -
  lookup_mlp.0 sigma[W_h]: - -> -
  lookup_mlp.0 sigma[W_out]: - -> -
  lookup_mlp.0 sigma[embed]: - -> -
  mlp.0 mu[W_h1]: - -> -
  mlp.0 mu[W_in]: - -> -
  mlp.0 mu[W_out]: - -> -
  mlp.0 mu[b_h1]: - -> -
  mlp.0 mu[b_in]: - -> -
  mlp.0 mu[b_out]: - -> -
  mlp.0 sigma[W_h1]: - -> -
  mlp.0 sigma[W_in]: - -> -
  mlp.0 sigma[W_out]: - -> -
  prenorm_mlp_stack.0 alpha[res]: depth|depth tying -> unstated premise
  prenorm_mlp_stack.0 mu[W_a]: depth|depth tying -> unstated premise
  prenorm_mlp_stack.0 mu[W_b]: depth|depth tying -> unstated premise
  prenorm_mlp_stack.0 mu[W_e]: depth|depth tying -> unstated premise
  prenorm_mlp_stack.0 mu[W_out]: depth|depth tying -> unstated premise
  prenorm_mlp_stack.0 sigma[W_a]: depth|depth tying -> unstated premise
  prenorm_mlp_stack.0 sigma[W_b]: depth|depth tying -> unstated premise
  prenorm_mlp_stack.0 sigma[W_e]: depth|depth tying -> unstated premise
  prenorm_mlp_stack.0 sigma[W_out]: depth|depth tying -> unstated premise
  prenorm_mlp_stack.1 alpha[res]: depth|depth tying -> unstated premise
  prenorm_mlp_stack.1 mu[W_a]: depth -> unstated premise
  prenorm_mlp_stack.1 mu[W_b]: depth -> unstated premise
  prenorm_mlp_stack.1 mu[W_e]: depth -> unstated premise
  prenorm_mlp_stack.1 mu[W_out]: depth -> unstated premise
  prenorm_mlp_stack.1 sigma[W_a]: depth -> unstated premise
  prenorm_mlp_stack.1 sigma[W_b]: depth -> unstated premise
  prenorm_mlp_stack.1 sigma[W_e]: depth -> unstated premise
  prenorm_mlp_stack.1 sigma[W_out]: - -> other
  prenorm_mlp_stack.2 alpha[res]: depth|depth tying -> unstated premise
  prenorm_mlp_stack.2 mu[W_a]: depth|depth tying -> unstated premise
  prenorm_mlp_stack.2 mu[W_b]: depth|depth tying -> unstated premise
  prenorm_mlp_stack.2 mu[W_e]: depth|depth tying -> unstated premise
  prenorm_mlp_stack.2 mu[W_out]: depth|depth tying -> unstated premise
  prenorm_mlp_stack.2 sigma[W_a]: depth|depth tying -> unstated premise
  prenorm_mlp_stack.2 sigma[W_b]: depth|depth tying -> unstated premise
  prenorm_mlp_stack.2 sigma[W_e]: depth|depth tying -> unstated premise
  prenorm_mlp_stack.2 sigma[W_out]: depth|depth tying -> unstated premise
  transformer.0 alpha[scores0]: - -> -
  transformer.0 alpha[scores1]: - -> -
  transformer.0 mu[W_down0]: - -> -
  transformer.0 mu[W_down1]: - -> -
  transformer.0 mu[W_k0]: - -> -
  transformer.0 mu[W_k1]: - -> -
  transformer.0 mu[W_o0]: - -> -
  transformer.0 mu[W_o1]: - -> -
  transformer.0 mu[W_q0]: - -> -
  transformer.0 mu[W_q1]: - -> -
  transformer.0 mu[W_up0]: - -> -
  transformer.0 mu[W_up1]: - -> -
  transformer.0 mu[W_v0]: - -> -
  transformer.0 mu[W_v1]: - -> -
  transformer.0 mu[embed]: - -> -
  transformer.0 mu[ln_attn0]: - -> -
  transformer.0 mu[ln_attn1]: - -> -
  transformer.0 mu[ln_f]: - -> -
  transformer.0 mu[ln_mlp0]: - -> -
  transformer.0 mu[ln_mlp1]: - -> -
  transformer.0 mu[unembed]: - -> -
  transformer.0 sigma[W_down0]: - -> -
  transformer.0 sigma[W_down1]: - -> -
  transformer.0 sigma[W_k0]: - -> -
  transformer.0 sigma[W_k1]: - -> -
  transformer.0 sigma[W_o0]: - -> -
  transformer.0 sigma[W_o1]: - -> -
  transformer.0 sigma[W_q0]: - -> -
  transformer.0 sigma[W_q1]: - -> -
  transformer.0 sigma[W_up0]: - -> -
  transformer.0 sigma[W_up1]: - -> -
  transformer.0 sigma[W_v0]: - -> -
  transformer.0 sigma[W_v1]: - -> -
  transformer.0 sigma[embed]: - -> -
  transformer.0 sigma[ln_attn0]: - -> -
  transformer.0 sigma[ln_attn1]: - -> -
  transformer.0 sigma[ln_f]: - -> -
  transformer.0 sigma[ln_mlp0]: - -> -
  transformer.0 sigma[ln_mlp1]: - -> -
  transformer.0 sigma[unembed]: - -> -
ending families:
   165  other
    58  unstated premise
     2  given input
reachable by accepting families: 130
    57  decided premise
     6  credit init_coherent=#averaged
credit targets: coefficients whose stack needs the claim's credit, certified with every family accepted, of which it is the only family; on stacks ending in a refused family
     6    6    3  init_coherent=#averaged
>= 1: stacks 0 families - (predict 67, jointly 67); pruned jointly 0 families -: 67
>= 10: stacks 0 families - (predict 67, jointly 67); pruned jointly 0 families -: 67
>= 50: stacks 0 families - (predict 67, jointly 67); pruned jointly 0 families -: 67
>= 130: stacks 2 families credit init_coherent=#averaged|decided premise (predict 130, jointly 130); pruned jointly 2 families credit init_coherent=#averaged|decided premise: 130
```

</details>
