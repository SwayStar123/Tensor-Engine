# Primitive hooks v2 — assignment by override, not by name

Static audit of `origin/master` **5c73f34dd8fd447370d81850595ce0a9d7444228**, 19 Dec 2026.
Freeze line numbers and counts there. No implementation, Lean build or test results are claimed.

**671 entries = 68 parked + 96 in B/L review + 114 lead list deletions + 12 lead source-only + 375 new implementation + 6 C research.**
The 15 work packets below own **381**, including C as two gated slices. On a strict JSON-only diff the
unassigned balance before those packets is **393**: the extra 12 are explicitly costed in Q if the lead drops them.
Do not start a parallel rewrite of a lead's generic reader. Even a reserved entry still counts on master until it lands.

Count one (hook, registered kind) in `tests/primitive_hooks.json:2` per resolved override, including inheritance
(`tests/test_primitive_hooks.py:27–54,141–147`), not methods, commits, the separate dispatch budget or helper calls.
89 keys = 61 nonempty + 28 empty. Compare sets against each branch's **own merge base** and inspect resolution,
not the difference of branch totals. For example, removing a method from `MatrixUse` may change both linear and
grouped. After each merge intersect the assignments with the live pairs, re-scan MROs, and transfer any uncovered
pairs explicitly. Do not merge old full allowlists or resurrect landed methods.

|Parallel start group|Implementation entries|Subtotal|
|---|---|---:|
|Movement|X index & locality 34, V feature carriage 24, E trace surfaces 22|80|
|Analysis|Z zeros/affinity/order 17, G accumulation & own gains 22, W Lipschitz 37|76|
|Sources|D dependence 22, O init parity 26, U capture 22|70|
|Symmetry & premises|R2 rescaling 16, Q invariance & copy actions 33, P2 premises 21|70|
|Statistics|T tails 15, M2 prediction & constants 21, J first step 43|79|
|C, gated separately|R2·C2 centred adjoints 2, T·C4 small-ball & radial 4|6|

## Open work checked

All refs below are under `origin/`; codes in the inventory mean **this branch at this commit**, not a claim that the
proof or the landing gate passed. A dash in the lead column means no open lead derivation of those overrides.
“Remaining” in a packet means **all listed kinds minus precisely the reserved sets below**.

Let **S** = act, add, attend, bias, delta_rule, dropout, gain, lerp, linear, mul, norm, offset, reshape, residual,
route, scale, stop_gradient, stream, stream_map, zero (20).

|Code|Open branch, tip and evidence|Reserve only these pairs|
|---|---|---|
|HA|`cl-h1-hooksA` **d8d86bea23**; deletes overrides in favour of existing defaults|10: axis_links add; backward_zero grouped/softmax; changes grouped/pool; forward_zero grouped; own_gains concat/depth_push/expand/unfold. Not unfold links, depth_stack or rope gains.|
|CA|`claude/tensor-engine-primitive-defns-ulb0hx` **65c5399be9** (99a88c28f8, 36c7afe4a2, d9e64e8155); integrated in `claude/h2-batch2` **b7f323211f**|carried S, 20. Read arcs, storage-role unknown and manifold refusal; don't equate the old “none safe here” with an identity.|
|DE|`claude/h2-dependence` **c870c8fd16** (8ee0e31bab); `claude/h2-batch` **1a77dfb4ef**, also batch2 above|dependence S **plus grouped and score_bias**, 22 on the merged terms, not just 20 on the original branch. The unnormalised position count fix is not a proof of independence.|
|IP|`claude/h2-parity` **ed8cec84d8** (21be2e181e, e9eca2f399), batch2 above|init_parity S less linear and delta_rule, 18. `claude/h2-recpar` **e06cdab83d** adds Flip/ExecutesRec work but no further Python switch. Batch2's 60 are CA+DE+IP, not another batch of 60.|
|CP|`claude/h2-capture` **52287495f2** (93a5ead23e, 255d2f915d, 87412dc2a7)|capture_law S, 20; capture_inputs add/attend/delta_rule/lerp/residual/route, 6. Python walk with ray fix, not verified credit. Do not restore capture_stated or pre-F write hooks.|
|RS|`claude/h2-rescaling` **0120cdafc8** (WIP)|rescaling S less offset and stop_gradient, 18. On that old tree grouped and score_bias lose inherited rules too but have no term to derive them; the list still charges them. R2 owns both.|
|NA|`claude/h2-invariance` **a5746b81d5** (unbuilt snapshot)|**Source only**: equivariant act/add/bias/gain/linear/mul/norm/offset/residual/scale/stream/stream_map (12 flags removed; Natural through equivariant_at; grouped and score_bias keep explicit flags). JSON unchanged. All 26 invariance overrides still shadow the new default. Integrate with landed Y, not over it.|
|ref|`claude/h2-axis-links-reference` **b6c7493f58** (bedfb7163a, 2407d774b7)|Not landing per `handoff-h2` **f9673b1a5b**, `handoff/h2.md`. Prototype covers add/reshape links, reshape locality and slice locality. HA and L take add and slice; X must still finish both reshape entries.|
|B|`codex-B` **bbe996d677** (21b909049d, b19562338f, a654d0161e)|49, not Claude. Review partitions B1 27 + B2 22 below.|
|L|`codex-L` **ffab8fa85d** (17560d9d96, b35044738f, 4d0cb8d009)|47, not Claude. Review partitions L1 25 + L2 22 below. `lnd3-BL` **95fc177de8** removes their union, 671 → 575. Do not dispatch either again.|

Other apparent coverage:

- `cl-h1-sumrule` **65fb7ce17e** (4261def637, 5668756356) already leaves exactly these 12.
  `cl-h1-normlip` (18320d92a1, 45fc1f74a4) already reduced the set, not another 29; `cl-h1-sinkhorn` **34f60b2f3d** adds no remaining deletion.
  `cl-h1-twins` **e4c7d96fee** (9041979a86) concerns certificate joint flips, not init parity.
  `claude/term-value-semantics-sms0kc` **2f5398004c** (b4b7c01dda) supplies an interface, not hook migrations.
- `claude/op-calculus-stage-2-uaxwws` **a7a5bb8a0f** (6bd5f15025, 3c03f84a4d, 1708882c18) supplies
  enclosures, nested integrals and consumers, **zero** of these override removals. Coordinate M2/J with that lead;
  neither an integrator nor an old pre-ratchet prototype (`pc/all` 1c641622d9) replaces the shipped hook.
  Similarly allocate X/Z/G/W with structural approval. These are assignments of gaps, not permission to fork their libraries.

## Inventory

Files are relative to `tensor_engine/`, suffix `.py`; B:line = `primitives/base.py`, p/ = `primitives/`,
d/ = `defn/`, c/ = `claims/`. Commas join lines of one file. Direct engine reads (including super/default calls,
identity tests, gates and soundness probes); arrows also show important downstream reads. Excludes unrelated
fields such as Step.constants, projection.limit, OpSymmetry.invariance and optimizer.first_step. The owner
column charges only the balance after lead codes. “–” means no lead override removal; ref is non-credit.
TP marks the three parked hooks only. The TP layout flag is in L; the inverse-moment guards are C.

|Hook|n|Direct readers|Lead / assignment|Defn route or disposition|
|---|---:|---|---|---|
|`adds_param`|2|affine_lineage:64; certificate:216; d/writes:84|– / B1 2|Prove input plus additive parameter (including indexed shift), not product with a zero-init factor.|
|`affine`|2|absorption:78; affine_lineage:71; copies:379; d/structure:258; entrywise_cones:104; B:648; provenance:2532,2591,2592,2593; roles:471,473; scalar_maps:109; seeded:185,302; soundness:821|– / Z 2|ScalarAffine through labelled tables, sums, gathers and fills, fixing parameters.|
|`axis_links`|4|d/contractions:140; d/stochastic:22,61; measurable:237; B:1265,3564; p/expand:52; p/linear:51,72,78; p/reshape:698,723; provenance:2179,2190,2581; roles:656; rulelang/vocabulary:160; solve:3997; soundness:790; tp/spaces:75|HA 1; ref / X 3|Group positional input/output, parameter and reduction slots by placed label/digit; refuse ambiguous packs.|
|`backward_zero`|2|onset:637; B:3324; p/route:775; roles:599; solve:11437; soundness:1236,1274|HA 2|Guarded jet: VJP vanishes identically in this port.|
|`bilinear_score`|1|score_clip:185; soundness:801,1011; update_norms:845|– / B1 1|Two feature factors contracted to distinct position labels; bind score axes.|
|`capture_inputs`|14|capture:188; B:919|CP 6 / U 8|Project the law proof's used ports, including scales deciding dominance.|
|`capture_law`|34|capture:185; d/premises:31; B:909|CP 20 / U 14|Fold support, means and noise over products, mixtures and leading sums.|
|`carried`|44|d/stochastic:100; effective_positions:190; parts:575; roles:35,581; soundness:954|CA 20 / V 24|Follow surviving feature arcs back to value inputs; contractions can start new spaces.|
|`changes`|4|onset:788; soundness:1407|HA 2 / Z 2|Two-endpoint difference under the same draw, moving buffers accounted for.|
|`coherence_sign`|5|provenance:1708|– / B1 5|Prove sign transport for actual reused products, shifts and monotone paths.|
|`constants`|2|liveness:245; soundness:1379|– / M2 2|Abstract execute Cat and parameter Ein/window on values and kinds per entry.|
|`coordinate_scale_input`|3|score_clip:166|– / L1 3|Transport the coordinate scale only along a certified compatible view.|
|`copy_backward`|2|c/attainment:716; p/__init__:76; rules:692; solve:10976; p/__init__:74 (guard)|– / R2·C 2|Centre the labelled contraction VJP in both weight and value spaces.|
|`dependence`|44|measurable:390; B:1398,1409; p/delta_rule:334; provenance:1017,1180; rules:657; torch_model:295|DE 22 / D 22|Record all meeting pairs, axes, shared sources, normalised counts and cross-position reads.|
|`derived_extents`|1|liveness:529; p/concat:260|– / L2 1|Cat output extent is the sum of the actual pieces.|
|`entry_tail`|15|B:2983,3169; p/reshape:671 → p/act:61|– / T 15|Compose uniform entry and whole-group bounds with conditional independence witnesses.|
|`equivariant`|19|B:1719 → B:1725; copies:110|NA 12 source / Q 7|Test joint slice action at actual axes, not a kind-wide capability.|
|`exact_quantities`|3|affine_lineage:74; frontend:5508; B:1294|– / L1 3|Separate pointwise equality, change transport and adjoint equality.|
|`exchangeable_inputs`|4|graph:980; soundness:862|– / B1 4|Term and read invariance under slot permutation with output/graph obligations.|
|`first_step`|24|p/feature_softmax:192; step_constants:2061|– / J 24|Propagate joint statistics and pull back the cotangent law on labelled ports.|
|`first_step_excluded`|13|B:2057,2058 → step_constants:2061|– / J 13|Report the first unmodelled term, statistic or adjoint domain, not an exclusion list.|
|`first_step_profile`|6|step_constants:2102|– / J 6|Transport squared-coordinate weights through that same adjoint.|
|`flip_parity`|3|measurable:210; p/spatial_pool:228; p/spatial_transform:174|– / B2 3|Simultaneous slot action through sums/products, separating even, odd and mixed.|
|`flip_sum`|10|measurable:243,258; B:1870|– / B2 10|Certify an additive decomposition with odd summands, including copies.|
|`forward_zero`|5|input_set:55; onset:235; B:1660; p/mul:42; roles:240; solve:2086,4756,10562; soundness:1217|HA 1 / Z 4|Guarded jet: output identically finite zero for stated zero pattern.|
|`gradient_order`|9|step_damping:124,135|– / Z 9|Value tangents and non-read proofs, not a default first derivative.|
|`held_coordinates`|6|affine_lineage:76,80; d/queries:363; d/scan:261; solve:4016|– / L1 6|Compose the exact entry-to-source map including permutations.|
|`index_map`|24|index_maps:245,324,654,877,902,941,1017,1026; measurable:288; B:1512,1527,1562,3012,3427,3443; p/keymask:469; p/mul:41; p/softmax:94; separable:19; solve:1571,1578,1614; soundness:266,289,338,373,375,376,444,500,1542|– / X 24|Compile read arcs, coordinate maps, conditional support, origins and row metadata.|
|`init_parity`|44|provenance:712|IP 18 / O 26|Source-key action at init, including recurrence, transpose history and contraction records.|
|`invariance`|26|d/selected_updates:166; B:1753,2577; provenance:1567|NA 0 / Q 26|Pull output transformations back through the term, tracking exact versus local.|
|`joins_operands`|1|B:1224; solve:10519|– / L2 1|Prove separate Cat images, not merely a multi-input node.|
|`keeps_entries`|1|d/queries:87,361; frontend:8409; parts:590; B:1280; p/reshape:682,685,752; soundness:1444; tp/tape:74,88|– / X 1|Certify total entry transport in the required order, not absence of a slice attribute.|
|`layout_map`|4|lipschitz:310; p/reshape:578|– / L2 4|Apply the index program to the supplied hypothetical layout.|
|`layout_preserving`|1|B:588|– / L2 1|Derive labelled input/output placement equality.|
|`limit`|44|tp/program:917; tp/reference:75|– / TP 44|Later compile the term and its scaling into a TP tape.|
|`limit_fluctuation`|12|tp/program:945|– / TP 12|Later propagate leading fluctuation via a deterministic linear coefficient.|
|`limit_masked`|12|tp/program:913|– / TP 12|Later prove the tape's extended-real mask transfer.|
|`lineage`|7|p/concat:241,245; provenance:718,723|– / L1 7|Map source digits through movement, widening on possible repetition.|
|`linear_inputs`|8|copies:381; d/selected_updates:137; d/writes:77; B:1863; provenance:1605,1609; roles:242,413; seeded:139,153,185; soundness:760|– / B1 8|Prove additivity and homogeneity in one raw slot with all others fixed.|
|`lipschitz`|29|lipschitz:417; B:2102|– / W 29|Compose magnitude, per-port and weight bounds in executed norms.|
|`lipschitz_layouts`|8|lipschitz:307,416|– / W 8|Prove axis coverage for each norm conversion or require trailing features.|
|`local_along`|6|measurable:276; p/reshape:675,679; p/route:751,789; soundness:656|–; ref / X 6|Coordinate-diagonal support, or off-coordinate variation only via a proved invariant.|
|`multiplicative_inputs`|6|absorption:92; roles:963; soundness:1008|– / B1 6|Witness actual live factor pairs and account for all possible gates.|
|`odd_slots`|8|d/writes:75; effective_positions:180,187; measurable:240; B:1870; provenance:2527; soundness:811|– / B2 8|Single-port negation action on the whole expression.|
|`output_layout`|5|graph:723; p/unfold:62|– / L2 5|Propagate actual axes through movement, projection and joining.|
|`own_gains`|14|own_rows:129; roles:246; solve:10221,10312; torch_model:419|HA 4 / G 10|Read own-row paths, distinguishing exponent, signed coefficient and mean.|
|`own_stated`|21|c/positivity:681; d/normalise:88; d/rules:148,459; B:698; p/contract:132,133; p/depth_push:95; p/depth_read:247; p/feature_reduce:58; p/feature_softmax:99; p/mix:191; p/pool:121; p/sinkhorn:94|– / P2 21|Bind claim rests at active transfer occurrences plus explicit execution premises.|
|`parameter_multiplied_inputs`|1|absorption:84; index_maps:197; roles:966; soundness:1027|– / B1 1|Prove which value ports are scaled by parameter factors, including interpolation.|
|`predict`|19|own_rows:74; p/norm:421; step_constants:2055,2056; torch_model:360,373|– / M2 19|Interpret the joint init law plus coordinate, Gram and row-note payloads.|
|`radial_inputs`|1|p/norm:798|– / T·C 1|Uniform relative variation on dangerous low-order events by recurrent slot.|
|`reduction_links`|1|p/feature_reduce:73; rules:200|– / L2 1|Bind each summed label to its actual physical or logical sources.|
|`rescaling`|34|bounds:181; copies:380; findings:42; graph:1024; onset:333; B:934,1756,1775,2578; p/spatial_transform:144; provenance:1568,2499,2526; rescaling:113,126,403; roles:381,468,601,725; score_clip:62; solve:6053,10096; soundness:838|RS 18 / R2 16|Solve positive degrees, constraints, pins and conditional floor erasure.|
|`sign_equivariant`|1|measurable:244,276|– / B2 1|Prove slice flips and joint permutations through even statistics.|
|`slice_local_along`|1|p/reshape:624|–; ref / L2 1|Use the actual crop/pick image, including rounded bounds.|
|`sum_rule`|12|B:1885 → precision/accumulation:58; sde:67|– / G 12|Enumerate primal and adjoint accumulations, per-use length, gain and premises.|
|`tp_layout_transform`|3|tp/program:910|– / L2 3|Validate the physical-to-tape axis conversion independently of limit evaluation.|
|`trace`|11|frontend:7233|– / E 11|Bind declared surface to builder, then check against the produced term.|
|`traced`|11|p/__init__:150; validate:3834|– / E 11|Resolve surface functions/aliases before FX; no term exists yet.|
|`validate_shape`|5|B:2089; torch_model:158|– / L2 5|Check the executed crop, repeat, pair and Cat extent constraints.|
|`value_preserving_inputs`|6|affine_lineage:74; c/obligations:177; d/fold:325; B:505,980; roles:598,670,709; seeded:185; solve:4014; soundness:1184|– / L1 6|Certify value identities separately from full-space bijections and VJP.|
|`vanishing_order`|3|p/norm:829|– / T·C 3|Small-ball control for arbitrary requested subsets at every position.|

### Empty keys (zero new work)

No remaining override for a lead to remove. A dash in readers means no primitive hook read, not an instruction to re-add the method.

|Hook|n|Direct readers|Lead / assignment|Defn route or disposition|
|---|---:|---|---|---|
|`averaging`|0|c/coefficient_certificates:1251|–|Normalised contraction, shared rows and pair count.|
|`base_value`|0|B:2475,2522|–|Init law, projection, shifted/radial moment and floor.|
|`capture_stated`|0|capture:191|–|Premises of capture and alternating transfers.|
|`channel_law`|0|channel_law:141|–|Channel law over value-preserving and scalar nodes (d/queries).|
|`constant_param`|0|certificate:120; p/__init__:98; seeded:351|–|Resolve stored initial law, not output uniformity.|
|`contracts_pairs`|0|index_maps:777; B:1556,3004,3306,3346,3375,3420; p/keymask:82,466; soundness:1516|–|Distinct query/key axes in paired contraction.|
|`convex_read`|0|d/selection:217|–|Bind weighted value and probability ports; check normalisation.|
|`declared_regime_reads`|0|B:677|–|Key-sum diagnostic for a paired weight slot.|
|`hidden_after`|0|index_maps:759,761; B:703,1505,1619; p/softmax:298; soundness:1544|–|Key support action on held zero or masked entries.|
|`init`|0|B:2807; torch_model:474; tp/program:607|–|Initialising Param leaf, use count and declared draw/start.|
|`init_rows`|0|measurable:499|–|Init row/floor evidence for the requested groups.|
|`keeps_stream_moment`|0|–|–|Retired; transport through fold/retention.|
|`key_consumed`|0|B:3381|–|Read axes reduced by the actual program.|
|`key_inputs`|0|B:3381,3424|–|Trace retained key labels and aligned pair inputs.|
|`law`|0|provenance:715|–|Init projection, scalar, gather and radial limit law.|
|`netsor`|0|netsor:76; p/gaussian_input:15|–|Compile supported width instructions; refuse otherwise.|
|`overlap_carry`|0|overlap:41,105|–|Follow shared contraction and movement paths.|
|`own_position`|0|p/keymask:373,404 (free function only)|–|Retired; shared mask diagonal reader B:3389.|
|`pair_inputs`|0|B:1516,1528,3351|–|Trace labels/broadcasts and pair-preserving actions.|
|`pair_pullback_inputs`|0|B:3007,3309,3466; p/keymask:469; solve:1579|–|Require the same physical pair in the adjoint.|
|`pair_restriction`|0|B:1607,3313; p/keymask:452|–|Recover mask extent, emptiness and given counts.|
|`pairwise_key_inputs`|0|–|–|Retired; use pair and key projections.|
|`premised_retention`|0|–|–|Retired; fold retention with stated premises.|
|`retains_along`|0|–|–|Retired; use init-moment/retention evidence.|
|`spread_heads`|0|lipschitz:440,451; p/attend:149; p/contract:202|–|Shared unsummed head labels on the paired factors.|
|`stated`|0|d/premises:65; measurable:324,338; provenance:1572,1586,1588; solve:4025,4798,4897; validate:5948,5986,6136|–|Compose own premises, held-key and table effects, then beside.|
|`visible_key_extent`|0|B:3453|–|Read supported key count from the row and mask.|
|`visible_keys`|0|B:3040|–|Propagate and join proved key restrictions.|

## Contract for every packet

These are **required postconditions**, not claims that current Lean proves them. Use the consumer column as
the checklist of call sites. Attach to review a field → theorem → hypotheses supplied → consumer → unknown
matrix, including any result used negatively (no other reads, zero vs absent, “only”, exactness, identity).
A field with no such theorem cannot be consumed. In particular:

1. One executable decision in `formal/TensorEngine/Core/` with proof under `Proofs/Core/`.
   For a well-formed encoded program, actual layout/extents and explicitly checked or stated premises, **query
   success implies the consumer fact about evaluation**. Use `Term` reads, `Term.eval` / `Term.vjp` on their
   admitted domains, or prove an extension/bridge for unsupported instructions. See `Core/TermEval.lean:1–23`:
   masked infinities, folds, recurrences, Cat, first-winner max etc. cannot inherit a theorem by evaluating a
   placeholder. Prove projections from the incoming DAG, including slot order and side conditions. A decoder
   equation, an arbitrary supplied “same”, or a theorem about a hand-picked projected tree is insufficient.
   Register each reply's guarantees in `Core/Queries.lean:43` (`proved`), dispatch, and print dependencies in
   `Proofs/Core/Axioms.lean`. Do not turn upper bounds into attainment or structural matches into probabilistic laws.
2. Python binds observations, serialises and renders; no second recogniser, sign/shape/independence verdict or
   kind-private fallback. Use `d/memo.term_for`, existing labels, slots, `Param`, claim identities and structured
   `Transfer` evidence. If information is missing, add general checked evidence, not a kind tag, an attr-name test,
   an assumed operand 0, or a relocated override. Pre-op surfaces are data. Do not mark a hand rule `RuleSet.source`.
   Test a renamed `Graph.define` term with permuted and aliased ports, no conventional attrs, through real consumers.
3. Topological arrays, one memoised transfer per node/edge and analysis state; reverse accumulate once per edge.
   Budget O(nodes + edges) for fixed-size facts; charge explicit bitsets, emitted pairs, coordinates, proof
   witnesses and bounded recurrence iterations separately. No DAG-to-tree reconstruction, ancestor rescans per
   node, repeated list indexing or pairwise path enumeration. Include masks, `Red.first`, `Param.differential`,
   nested slots, draws, moving buffers and the actual final instruction. Validate a deep shared diamond and
   20-iteration Sinkhorn, instrument visits/size, check cold and warm caches. Use `@fact` only for immutable
   properties, `@dependent` with the full graph/assumption token otherwise; gate caches on core availability.
4. Unknown is **per consumer**. Register `core.verified` fallback and test the public path with the library
   disabled before construction **and after** a successful build/read, plus a present core returning unknown.
   Compare on identical graphs against pinned master **with and without** the library: may sets widen, must
   sets shrink, no tighter bound, missed refusal, extra discharge, lost statement, invented exact zero or lost
   mandatory transfer. If top would hide a necessary role, premise or branch, refuse that read explicitly.
   Surface `core.UNAVAILABLE` once on affected derivations or name it in refusal; distinguish unsupported programs
   from absent core and protocol errors. Preserve existing fallback tests including `test_core.py:457,479,518,544,561`.
5. **Plants below are fault / clean pairs** at the shipped entry point. Register new Python checks in
   `tests/plants/hooks_<id>.py`, migrate existing keys rather than duplicate them, remove stale exemptions and
   cover each watched verdict and each raise/assert in its own frame (`tests/test_plants.py:1–13`). A proved core
   decision gets its proof instead; plant the codec/guard or differential boundary, not a second implementation.
   Suspicions below are probes, not established failures: reproduce on the base first, save the counterexample and
   explain a behaviour change separately. Do not replace working variants with unconditional refusals for credit.
6. **Verification V0 throughout.** Files below are relative to the engine; bare Lean names mean proposed Core
   modules plus proofs, not necessarily existing names. Test stems mean `tests/test_<stem>.py`. Build native
   (`python tools/build_core.py`) and changed Lean targets incl. proofs/Axioms via `python tools/lean_cache.py build`;
   check direct imports, fallback registry, release files and term-vs-torch value/VJP probes. Run targeted
   `python -m pytest` for the named stems plus primitive_hooks, primitive_isolation, defn, defn_rules, primitives,
   core, code_check, plants, soundness, claim_readers, derivation_certificate and affected conformance cases.
   Branch review needs raw summaries, failure comparison to base, adversarial statement review and code review.
   Integrator checks claims, rulelang, solver/coefficient certificates, rulecheck, credits, release models and
   behaviour dumps on the combined head. Explain and isolate every golden change; never regenerate execution
   goldens in Boat or edit the train-only formalization map. Only the train runs the full suite via
   `python tools/land.py`. Delete redundant tests only with their replacement guarantee.

## Packets

Each heading includes the budget, not the number of kinds. The files named here are **in addition** to the
packet-specific proof/test/plant files and common integration edits below. The hook list plus the inventory and
reserved sets is the exact deletion manifest; e.g. X removes 24 index maps, **not** reshape's other layout hooks.

### X · Index and locality — 34

- **Scope/files:** index_map 24, axis_links 3 (feature_reduce, reshape, unfold), local_along 6, keeps_entries 1.
  `d/read_image.py`, ReadImage; wire through `d/reads.py`, `index_maps.py`, `p/route.py`, `frontend.py`.
  Reuse L's axis image and reduction links; compile Pred/Red, masked/selected rows, Bc/Cat/Radix, taps,
  prefix/Rec and Eins into relations, not kind-specific maps.
- **Core:** for every demanded output set, actual possible input reads ⊆ may, must ⊆ guaranteed active reads
  under the returned conditions. Separate value from VJP (including detach). Prove each flag: retained origins,
  coverage and row multiplicity, pair alignment, key support including one/two/singleton, uniformity, centres and
  parameter indexing. For links, actual source digits coincide for every coordinate in each group; when a
  consumer uses absence, prove completeness or signal unplaced. Local implies same coordinate and bounded
  position spread; conditional locality proves all off-diagonal action factors through the named output
  invariance. Entry preservation must justify the frontend table walk and TP ordering, not just equal sizes.
- **No core:** all may, no must or precise origins; unknown rows/locality/entries (not False at frontend:8409).
  Raise UnlinkedAxes or refuse a consumer requiring complete placement, including copy sums.
- **Probe/plant:** unplaced unfold vs placed packed channels (`p/unfold:59`); sliced/reordered repeated dims vs
  true reorder; a partially zero gate vs a live one (`p/mul:37`: missing a zero proof must not make a read certain);
  singleton vs empty mask and grouped softmax off-axis. Exercise reads, routed counts and fixed-table tracing.
  **Verify:** defn_reads, defn_axes, unread_positions, routing, frontend_gather, spatial_pool_layout, measurable.

### V · Feature carriage — 24

- **Scope/files:** carried outside CA; `d/feature_arcs.py`, CarryImage extending Carried; `roles.py`,
  `effective_positions.py`, `parts.py`, `d/stochastic.py`. Use the CA read-arc interface; follow uncontracted
  feature digits, regroup and bounded window paths through actual value ports, separating coefficients.
- **Core:** for each returned port supply the surviving input-to-output feature-space map, with exact placement,
  fan injectivity or explicit repeats/cuts and stream-side identity where required. For a complete answer prove
  no other port carries such a space. A linked axis alone does not make an attention weight a carried value;
  carrying features does not prove a position identity, a nonzero derivative or independent draws.
- **No core:** undecided; spread uncertain lineage and give no exact retention. If a negative answer would end
  the search for a role, manifold constraint, P_eff or stream budget, refuse rather than returning an empty tuple.
- **Probe/plant:** overlap vs disjoint block pooling (`p/pool:209`), broadcast grouped weight vs value,
  nearest repeated channel vs bijective regroup, partial stack read vs exact value. Follow all the way to
  effective counts and stream/manifold validation; check a zero projection never invents graph-input lineage.
  **Verify:** roles, provenance, recurrence, stream_map, depth_read_moment, own_rows.

### Z · Zeros, affinity and value order — 17

- **Scope/files:** forward_zero 4 (position_reduce, rope, scan, spatial_transform), changes 2 (hyper_residual,
  shortconv), gradient_order 9, affine 2. `d/value_order.py`, ValueOrder using ScalarJet/ScalarAffine;
  `d/diff.py`, `step_damping.py`, `onset.py`. Compose powers, fixed predicates, affine fills and the two
  endpoints of stream writes, not just the primal tangent.
- **Core:** zero ⇒ every entry is finite zero; unchanged ⇒ equal outputs at both admissible endpoints for
  all allowed simultaneous changes. Discharge divisor, visibility and finite-factor guards at each endpoint.
  Affine ⇒ at fixed weights/draw the value is A x + b with input-independent A; separately prove any stronger
  parameter-only Jacobian use. Order 1 ⇒ a generically nonzero first variation in **value** for that slot;
  ∞ ⇒ independent of it. Prove noncancellation on the admitted stratum or retain the explicit genericity
  premise. Neither a syntactic tangent nor stop-gradient is a non-read.
- **No core:** no zero or affine certificate, may change, order unknown; if onset or the solver would infer
  positive activity from absence of a zero, report undetermined/refuse. Keep HA's backward-zero guard.
- **Probe/plant:** zero input with nonzero border fill vs zero pad; empty eligible max/NaN vs finite;
  product prefix with neutral 1 vs nonempty zero factor; repeated x−x vs x, selector-only vs ordinary tangent,
  size-one base vs truly singleton (`docs/todo.md:87,656`). Exercise actual damping and first-change rows.
  **Verify:** damping, eps_damped_onset, onset_step_breakit, liveness_zeros, seeded, defn_rows.

### G · Accumulations and own paths — 22

- **Scope/files:** sum_rule 12; own_gains 10 outside HA. `d/gain_sites.py`, GainSites; `d/accumulate.py`,
  `d/structure.py`, `own_rows.py`, `roles.py`, `solve.py`, `precision/accumulation.py`, `sde.py`.
  Enumerate reductions in the primal and reverse graph (including inner parameter sums); attach coherence,
  count, use and trained-scale premises per occurrence. Track leading paths from each own-row source.
- **Core:** every executed sum requiring accounting has a site/direction, correct member set and length law,
  per-use adjoint and gain justified under exactly the returned premises. Precision needs the gain of the
  partial-sum model; SDE needs the trained weight/lookup row's actual exposure and coherent axes, not a bound
  on total graph uses. Include padding, Pred buckets, route supports, copies, fold depth and recurrence memory.
  For solve prove the max-plus order (two-sided only with attainment); for torch_model/own_rows prove the
  signed leading coefficient at the executed factor and multiplicity. For roles prove the conditional mean
  separately; neither an exponent nor an expectation licenses a deterministic coefficient.
- **No core:** UndeclaredSums with reason, no exposure conversion; own unknown/inexact, no value or mean, refuse
  any required exponent or own-row prediction. Never report no sites or a zero path to mean unsupported.
- **Probe/plant:** lost query-gradient inner sum at `p/depth_read:216`; unequal bucket uses vs uniform, clipped
  taps vs full windows, repeated vs independent members at trained exposure; moving buffer/drop-path vs fixed,
  rotated vs identity own rows. Check both trained and init gradient modes and a path with a second changed
  leaf (`docs/todo.md:667–680`). **Verify:** precision_accumulation, defn_reads, sde_refutations, own_rows,
  readout_coherence, routing.

### W · Norm bounds — 37

- **Scope/files:** lipschitz 29, lipschitz_layouts 8. `d/norm_bounds.py`, NormBounds;
  `d/lipschitz.py`, `lipschitz.py`. Compose movement operator norms, counted Red/Ein, broadcast,
  softmax/normalisation and finite alternating schedules, then state induction for folds/Rec. Use executed
  layout, weight geometry and crop. Replace the method-identity shortcut at B:2102 **before** deleting overrides.
- **Core:** on the reported balls and stated floor/spread domain, output norm ≤ size, every alternate norm
  ≤ its `also`, and the difference ≤ Σ Lᵢ ‖Δxᵢ‖ in the declared input norms + Lw ‖Δw‖ in the measured use
  norm. Prove key count, RMS multiplicities, scale exponents and layout validity for **both** points and the
  difference, including a layout inferred from a hypothetical predecessor. Prove the bound actually returned,
  not just existence of a finite constant. A discontinuous selector needs a restricted domain or no bound.
- **No core:** explicitly unbounded `no_rule`, no inferred nontrailing layout or smaller attention constant;
  never reinterpret a failed layout as default trailing.
- **Probe/plant:** off-trailing packed window vs placed, sliced vs full weight, top-k tie vs all members,
  zero/positive eps and one vs many complete row/column rounds. Check non-square shapes where supported;
  probe the key-count power against the earlier n⁻¹ vs n⁻¹ᐟ² regression. Test both direct op_bound and certify
  (`docs/todo.md:643–662`). **Verify:** lipschitz, spatial_pool_layout, spread_attention, defn_rows,
  claims_sinkhorn_sensitivity and the existing Lipschitz harness.

### E · Trace surfaces — 22

- **Scope/files:** trace 11 + traced 11. `d/surface_bindings.py`, SurfaceMatch; `d/surface.py`,
  `p/__init__.py`, `frontend.py`, `validate.py`. Declare dotted functions, lazy optional aliases, formal
  argument/axis bindings, numeric laws, parameter views and effect type on Surface. Keep objective registration
  and training/no-op effects explicit: neither is recoverable from a tensor value alone.
- **Core:** given observations for all builds, success implies a unique typed binding of the call contract
  to term input, parameter, draw, buffer, literal and output slots, physical placement and use counts;
  constant/law conclusions must hold on the proposed scaling domain under stated build laws. No extrapolation
  from equal samples. Python resolves identifiers, gathers FX evidence and constructs the checked call;
  function-vs-term equivalence remains a differential boundary. Validate before mutating or roll back.
- **No core:** safe registry discovery only; refuse any unverified binding or effect by name. Do not lose an
  alias so FX silently inlines/skips a leaf. Preserve otherwise unaffected trace paths.
- **Probe/plant:** odd later rotary width vs all even, conflicting keyword/default vs stable binding, tied
  parameter view vs direct weight, training drop-path vs eval, objective vs ordinary mask, missing optional
  dependency and route buffer varying by build. Retry after failure to detect leftover params, losses or
  uses (`d/surface:97–104`). **Verify:** frontend, frontend_moe, frontend_third_build, frontend_cases_stacks,
  frontend_refusals, frontend_cases_misc, conformance.

### D · Dependence obligations — 22

- **Scope/files:** dependence outside DE. `d/meet_obligations.py`, MeetCoverage over Meets;
  `provenance.py`, `rules.py`, `measurable.py`, `torch_model.py`. Trace **every** product, sum and
  normalised mixture occurrence to source keys, repeated reads, feature/layer/position axes and logits.
  Bind probabilistic requirements at the consuming claim, not by classifying the root alone.
- **Core:** prove coverage of all mixed moments and along/layers/uncorrelated/across/means reads; `sum`
  weakens independence to zero cross moments only for a proved additive second-moment identity.
  `averaged`/weights/logits must identify that very reduction, its normalising axis, count and init regime.
  `given_input` requires the appropriate conditional law; `across_moment` requires actual Gram propagation.
  For each discharge prove conditional independence or the actual expectation identity, not failure to find
  an edge. Otherwise state it, or report correlation. Preserve memory count for delta_rule even without a
  normalised row; do not make dependence and B:1409 call each other.
- **No core:** all possible pairs and relevant axes, no exemptions or consumed-Gram claim, conservative
  coherence and explicit unmet premises. If the count/branch is required and unknown, refuse, not empty
  Dependence or a guessed average.
- **Probe/plant:** softmax along a different axis vs the summed axis, two selectors vs one, q=k alias vs
  independent sources, growing vs fixed averaging of shared-input vectors and a raw position sum with a
  nonzero mean. Probe whether `p/depth_read:282` can report no dependencies with a partial entry sharing a
  source. Check the correlated record, count and refused prediction. **Verify:** provenance, recurrence,
  contract, measurable_traps, depth_read_moment, first_step_shared_scores.

### O · Init flips and sweep records — 26

- **Scope/files:** init_parity outside IP. `d/init_actions.py`, InitActions using Flip/recpar;
  `provenance.py`, `d/stochastic.py`. Separate finite flips, limit own keys and ordered sweep effects.
  Substitute port actions into each instruction, retain state across every legal prefix, emit contraction,
  sum, fed/history/transpose and Z-dot records once per actual use (`p/linear:255`, `p/mix:343`, `p/depth_read:286`).
- **Core:** for each source and permitted simultaneous flip the reported odd/even/zero action holds on
  evaluation at init. Show the Rec invariant from the actual initial state and step. For Gaussian own-key
  resets prove the limit-law statement under its Gram/freshness hypotheses, not a finite sign identity.
  Prove the sweep transition covers reuse and each CLT/mean record refers to the correct growing axes and
  independent keys or stated premises. Parity alone is not independence or an attained sum.
- **No core:** mixed with all possible sources, unknown coherence/upper reading and no reset; keep required
  records or refuse the sweep. An empty map may assert a fixed or zero source, not unknown.
- **Probe/plant:** reused W then Wᵀ vs fresh, zero taps (`p/shortconv:149` returns the input parity) vs
  random taps, alternating product prefix vs sum, erased key vs retained in a recurrence. Reproduce the
  zero-map lineage control from N and inspect actual fed and contraction records. **Verify:** provenance,
  recurrence, copy_sum, op_order, readout_coherence, measurable_controls.

### U · Population capture — 22

- **Scope/files:** capture_law 14 and capture_inputs 8 outside CP. `d/capture_proof.py`, CaptureLaw;
  `capture.py`, `d/premises.py`. Consume CP's result schema with F's actual write subjects and H's schedule.
  One answer carries law, support of the proof, premises, scale and attainment for each read/write.
- **Core:** at every admissible scale ray, FRAME implies fixed finite dictionary support, MEAN a Θ(1)
  shared-energy fraction, DIFFUSE an O(1/n) fraction under the returned joint law. A sum may drop a port
  only if negligible for the **claimed statistic** on every ray or irrelevant by proof. Check ties, cancellation,
  unattained scales, missing factors and data-dependent weights. Varying omitted input laws must preserve the
  verdict; every used assumption and every required upstream law reaches the ledger.
- **No core:** UNKNOWN, all potentially used operands and their premises, no frame/descent credit; refuse
  required certificates. Never omit joint-capture statements merely because a factor is missing.
- **Probe/plant:** dominant vs co-leading writes of different laws in depth_push and hyper_residual; an axis
  face where strict dominance disappears; repeated vs fresh value/weight, partial history and balanced vs
  eps-defective normalisation. Test whether the unconditional MEAN with no
  input uses at `p/sinkhorn:71–75` survives a concentrated row law. Inspect the Muon statement, not just the tag. **Verify:** capture, read_capture,
  muon_rank, stream_map_premises, defn_premises.

### R2 · Scaling actions — 18 = 16 + C2

- **Scope/files:** rescaling outside RS; copy_backward mix/hyper_residual reserved for C below.
  `d/scale_actions.py`, ScaleAction extending Rescale; `rescaling.py`, `score_clip.py`, `graph.py`,
  `roles.py`. Propagate rational log forms on actual value slots; intersect additive/Cat ties, sum product
  degrees and prove recurrence stability. Include parameter ties, lookup domain and nonzero fills.
- **Core:** for every positive scaling satisfying the returned ties and premises, evaluation scales by the
  product of the slot powers. Prove per-slot free homogeneous consequences for clipping, scale-read elision
  and gauge projection. A pin is not a degree-zero invariance. A tie is not proof of an additive parameter
  summand (B:316–319); prove that stronger use independently. Keep approximate laws out of exact consumers.
- **No core:** pin all slots, no gauges or assumed homogeneous transport. Refuse required score clipping,
  parameter roles or symmetry reads if pinning would bypass enforcement. C2 has its own gate.
- **Probe/plant:** prefix sum vs prefix product, shift by a learned table vs multiplicative gate, equal Cat
  scaling vs unequal, positive padding vs zero fill, growing ties vs a true scalar degree. Check the exported
  gauge and clip site, not just forms. **Verify:** tied_head_gauge, lint_gauge, norm_exact_invariance,
  roles, contract, soundness; C2 adds the tests below.

### Q · Invariance and copy actions — 33 (45 if NA is returned)

- **Scope/files:** invariance 26; equivariant expand, feature_reduce, feature_softmax, grouped, hyper_residual,
  mix, score_bias (7). `d/operand_actions.py`, OperandAction; `d/copy.py`, `copies.py`, `onset.py`,
  `d/selected_updates.py`, `absorption.py`. Reconcile Natural with Y's support/permutes and use NA's
  Invariance idea on full terms. Do not remove the B:1719 gate just because a support list is empty.
- **Core:** if an operand action is returned at output action o, every admissible such change produces an
  o-change (or no change); prove the singleton-to-union rule, exact/local scope and premise propagation.
  ANY requires independence on the stated domain; LOCAL is only for infinitesimal use, never finite gauge
  equivalence. Treat arbitrary slot changes separately from changes constrained to a fixed-sum upstream image.
  Prove identical slices stay identical under the named substitutions for deviations; prove actual joint
  permutation commutation separately for ties, including stored axes, table values and independent draws.
- **No core:** only an already ignored output transfers unconditionally; no new invariant, copy or permutation
  claim. If unknown breaks an existing dead-gradient, copy refusal or liveness premise, refuse that decision.
- **Probe/plant:** permuted packed table vs constant table, padded convolution vs valid, selected top-1 tie vs
  strict gap, identical streams under exact column sums vs one varying sum (`p/hyper_residual:214`), zero-init
  per-copy matrix with no incoming copies. Check gradients and finite transformations separately.
  **Verify:** copies, copy_ties, norm_exact_invariance, liveness, routing, measurable_breakit.

### P2 · Premises at the use — 21

- **Scope/files:** own_stated 21, including assigned functions and inherited matrix declarations.
  `d/read_obligations.py`, ReadObligations; `d/rules.py`, `d/premises.py`, `c/positivity.py`,
  `measurable.py`. Walk actual forward/change/backward and parameter reads, nested Under/MaxOf/variants,
  diagnostic and training modes. Bind Claim.rests plus structured transfer/environment obligations (e.g.
  tested uses, selection, coupling, spread, regime, depth ties, joint moments and eps decay). Keep beside
  and held-key/table additions once. Replace calls back into Primitive.own_stated without recursion.
- **Core:** each active claim occurrence has every required hypothesis stated, entailed by returned premises,
  or semantically discharged for **all** its uses. Prove each suppression and each positive implication used
  for credit. Presence as a positive condition (`c/positivity:681`) needs a separate applicability proof;
  do not infer spread from an over-approximated list. Independence, zero cross moment and positive denominator
  need those conclusions on the executed program, not just premise IDs.
- **No core:** retain unresolved obligations and remove discharge/attainment credit; if the applicable variant
  is ambiguous or statements conflict, refuse. Never use an over-stated premise to unlock a lower bound.
- **Probe/plant:** grouped-position vs feature softmax, duplicated selector vs injective table, aliased vs
  disjoint contractions, a second nested adjoint read, training vs init, positive vs zero alternating eps.
  Try `d/rules:143–154` on a renamed activation with no fn attr. Check omitted premise and spurious
  credit through derivation and certificate replay. **Verify:** defn_premises,
  claims_premises, claims_positivity, claim_credit, claim_readers, coefficient_certificates, measurable.

### M2 · Init statistics and structural constants — 21

- **Scope/files:** predict 19 + constants concat/linear. `d/stat_program.py`, StatProgram;
  `d/laws.py`, `d/constants.py`, `torch_model.py`, `liveness.py`. Use the moments lead's enclosure
  interface. Interpret one labelled primal into (a) init laws including uneven coordinates, means, pair
  Gram/rho, mask, slice and stack notes and (b) per-entry known-value/kind facts under an arbitrary Step.
  Share movement, bucket and zero-fill geometry, not probabilistic conclusions. Replace the method identity
  dispatch at torch_model:360 with an explicit input-law contract before switching readers.
- **Core:** given the admitted joint input/draw law, the predicted second and cross moments correspond to the
  actual term (or lie in the certified enclosure under the reported approximation); prove denominator and
  correlation domains, incl. zero variance. For notes, certify the reconstructed row statistic, support and
  scale used downstream in both contexts. A quadrature guarantee needs a proof identifying the requested
  integral. Separately, Known at coordinate j implies *every* compatible completion produces that value;
  its kind predicate holds for all completions. A zero mean or zero-init estimate is not a constant.
- **No core:** explicit unsupported prediction/refusal including unit scaling if required; no assumed even
  input, fitted number or float twin. For liveness use None (all varying/ANY_KIND), never erase a demand.
- **Probe/plant:** repeated vs independent operands, uneven table into norm, pretrained vs fresh projection,
  padded vs interior convolution constants, disjoint vs repeated Cat source IDs. Check Sinkhorn's uniform
  `(1/rows,1)` at `p/sinkhorn:168` against positive eps/nonzero logit variance: determine whether the
  caller needs a leading limit or a finite RMS. Check the lag-averaging assumption at `p/rope:190`. Preserve explicit unsupported non-feature and prefix reads.
  **Verify:** constants, numeric_constants, depth_read_moment, score_row_law, liveness, liveness_zeros,
  sinkhorn_first_step, defn_rows.

### J · First-step adjoints — 43

- **Scope/files:** first_step 24, first_step_profile 6, first_step_excluded 13 (feature_softmax has two
  distinct entries). `d/stat_pullback.py`, StatPullback; `d/linear_step.py`, `step_constants.py`,
  `along.py`, `use_kernels.py`. Start against master's predict contract. Extend the finite linear/product
  compiler to labelled VJPs, profile transport, shared score, projection, radial and weighted statistics.
  Select on a capability proof for the actual term and requested statistic, including a reasoned negative
  result. A refusal-only override such as feature_reduce is not evidence that a new statistic exists.
- **Core:** for each supported use prove the actual cotangent transport and conditional second/cross moments
  underlying each input Stat and **summed** parameter GradientLaw. Prove each consumed population/noise,
  correlation, radial, atom, class/use count, abs mean and fourth-moment field under named premises, including
  inherited fields. CARRIES requires unchanged per-coordinate profile; MAPS requires the correct squared
  image, zero padding, repeated-contribution cross terms and physical order. Support status must require
  all data for that specific branch; never silently fall through to a simpler rule.
- **No core:** typed UnsupportedFirstStepError/FirstStepRefused at the first missing proof/statistic;
  no profile inheritance, fake zero or silent optimizer fallback. Keep all existing unsupported domains
  unless a positive theorem and conformance boundary replace them.
- **Probe/plant:** grouped vs feature softmax (`p/feature_softmax:190`), duplicate use vs independent column,
  sliced Cat cotangent vs full, rotated unequal profiles vs constant, rescaled output with notes vs plain,
  coherent member and zero-probability atom vs admissible. Inspect last-layer update and refusal reason.
  **Verify:** first_step_reading, first_step_population, first_step_shared_scores, first_step_concat_slice,
  first_step_norm_statistic, first_step_mhc, sinkhorn_first_step, claims_step_constants.

### T · Tail transport — 19 = 15 + C4

- **Scope/files:** entry_tail 15; vanishing_order 3 and radial_inputs 1 only through C. `d/tail_transport.py`,
  TailTransport; `p/act.py`, `assumptions.py`, B:3152 sweep. Use init law and source evidence, guarded
  activation growth/caps, movement images, fan and multiplier scales, and complete reduction groups.
- **Core:** uniformly in size and position prove the returned almost-sure bounded or ψ₂ bound at the
  declared scale; NORMALISED proves only the whole-group mean-square bound. For each along axis prove
  conditional independence **and** conditional bounds given the declared inputs, accounting for shared
  draws, broadcasting, aliases and tied/pretrained use. Track the dense-input premises actually used;
  no independence from symmetry and no small-ball conclusion from upper tails.
- **No core:** no tail, no along axes, retain data hypotheses; refuse any activation/range claim needing
  the missing proof. C4's inverse-moment reads fail closed separately.
- **Probe/plant:** projection with repeated fan or shared W vs fresh iid, partial normalised group vs whole,
  two Gaussian factors vs one bounded factor, buffer vs immutable table, growing prefix product vs fixed
  (`p/scan:83`: bounded per factor need not give a size-uniform product). Compare the actual range refusal
  and `unassumed` pass. At `p/feature_reduce:129` test a repeated logical dim with distinct physical occurrences:
  a set difference must not certify independence along the wrong copy. **Verify:** head_score_tails, claims_act_lower, claims_recurrence, provenance,
  norm_init_certificate, defn_axes and C4's controls.

## C · Research gates, not six matcher deletions

These six are in the budgets **once**. Research can start immediately using the current evaluators and
counterexamples; keep the overrides for now, without giving new generic credit. If a probe refutes a shipped
claim, narrow/refuse that domain explicitly with a regression and review it separately. Do not silently leave
a known unsound positive result active, or book refusal-only progress as a theorem.

- **R2·C2** (`p/mix:308–325`, `p/hyper_residual:232`, `copies.py`, `rules.py`, `solve.py`, `c/attainment.py`;
  proposed `d/centred_ein.py`, CentredEin). For yₖ = Σᵢ wᵢₖ xᵢ plus a possible stream write, derive both VJPs
  and their projections by I−mean on **each** source/target copy space. Prove the common and noise terms and
  their scaling/attainment assumptions, including shared target axes, a nearly constant stream, write gains
  and the quotient when a downstream loss ignores scale. Removing a common gradient needs orthogonality
  on the actual allowed variation space. A fixed sum may be slice-dependent, and eps drift breaks exact
  conservation. No core/unproved: keep the whole safe upper gradient, no centring or null-direction credit;
  refuse if no such upper row or a two-sided answer is needed. Plant through solve and attribution: unequal
  fixed sums / same constant, nonempty / empty targets, eps defect / exact projection, compare centred
  autograd VJPs. Verify copies, copy_ties, copy_sum, claims_streammix, claims_hyper_depth, derivation_certificate.
- **T·C4** (`p/shortconv:92`, `p/rope:48`, `p/delta_rule:292–310`, `p/norm:780–829`, `d/queries.py`;
  proposed SmallBall and `d/small_ball.py`). Need uniform upper bounds on P(‖y_S‖ ≤ r) for every queried
  n-entry subset, time, size and applicable centring/projection, with exponent sufficient for the required
  inverse moments. Control constants and logarithmic losses, condition on shared taps, and induct through
  decay, erasure and correlated recurrent sums. Full rotation preserves a norm, not arbitrary projections;
  first-position products prove nothing uniform over later positions. For delta_rule's exception prove
  ‖Dᵢy·h‖ ≤ C‖y‖‖h‖ on each dangerous event with sufficient integrability of C and justify the actual
  eps-free read. In particular check the inverse smallest singular value and division by beta in
  `p/delta_rule:295–310`, not just dimension inequalities. No core/unproved: order unknown, radial set empty, preserve the fixed-eps alternative or
  refuse affected gradients, never widen a centred exception. Plant first vs later tap cancellation, split
  vs full rotation pair, centred vs uncentred state, aliased vs fresh keys, thresholds **equal to** vs
  strictly above 4/8, via the TP gradient guard. Verify tp_norm_tail, tp_clamped_norm, recurrence and vanish.

## Integration and order

**First clear the in-review tree.** These are review boundaries for the existing commits, not four new
implementations. If either review fails, fix the corresponding slice on its branch; V0 applies.

|Slice|Files and acceptance test|
|---|---|
|B1 27|`d/slots.py`, Slots/SlotPolynomial, graph, roles, seeded, score_clip. Prove actual additive/linear effects, complete factor coverage, score identity, scoped coherence pass and loss-preserving permutation, not just syntax. Unknown: no symmetry, linearity or sign pass; consider all possible gates or refuse, never skip needed clipping. Plant cancelling and nested products / live product, mixed-loss transpose / terminal positive control, reused sign and seeded pair_path. Run seeded, contract, roles and core:479.|
|B2 22|Same core, `measurable.py`, `d/writes.py`. Prove simultaneous and individual action on values and slices, not just projected oddness. Unknown: mixed, no cancellation. Plant even square / odd linear, joint flip / separate flips, centred vs uncentred norm. Run measurable including :195 and measurable_traps.|
|L1 25|`d/images.py`, `d/transport.py`, AxisImage/Projection/Transport, affine_lineage, roles. Prove actual digit map, repeat/crop, exact value/delta/VJP separately and scale independence. Unknown: spread, no cancellation or clip transport; retain stream obligations or refuse. Plant feature transpose / identity, position roll / singleton view, nearest repeat / bijection. Run recurrence:865, provenance, stream_map.|
|L2 22|`d/layout.py`, `d/extents.py`, `d/reads.py`, same core, graph, frontend, tp/program. Prove Cat coverage/disjointness, rounded slices, execution extents and reductions in actual and hypothetical layouts. Unknown: no join, refuse unchecked shape/tape or missing axis. Plant changed sliced batch / correct placement, expand and bias faults through validate, pointwise.inputs refusal. Run frontend:7937, defn_axes, defn_reads and plants.|

**Start protocol.** Freeze the consumer signatures, a reviewed wire for the incoming DAG and output types
with the two leads. Pin their base commits per worktree. Request refreshed HA, CA/DE/IP, CP, RS and NA ports
as separate reviewed prerequisites for *switching*, not a merge of old trees. Recheck HA against current
fallbacks: e.g. loss of a grouped zero must not make a gate read certain. CA needs a fan/digit theorem,
DE the normalised-axis and vector obligations, IP the distinction between own and finite flips. CP needs
the same verified verdict and evidence coverage as U; RS's pin fallback must be checked at clipping; NA must
pass the Y tests and remove its stale entries. If NA is abandoned, Q takes its 12 for **45**, not another
packet. For other returned work use these same contracts, not parallel replacement readers: V+CA = 44,
D+DE = 44, O+IP = 44, R2+RS = 36; CP's 26 stay a separate predecessor to U. HA can split into X +1,
Z +5, G +4. Always assign shared inherited removals together.

**File-safe parallelism.** Every packet can start on master. In the first pass each worker owns only the
following new files: its `d/` module, same-ID test and plant modules (`tests/test_hooks_<id>.py`,
`tests/plants/hooks_<id>.py`), its new Lean module/API and matching proof. These sets are pairwise disjoint:
all rows can run concurrently. Import existing code read-only and use local typed fixtures at unlanded
interfaces, never a shipping twin. The consumer files in the packet notes are integration work.

|Lane|Concurrent new Python module : Lean basename|Switch after|
|---|---|---|
|Movement|X read_image:ReadImage; V feature_arcs:CarryImage; E surface_bindings:SurfaceMatch|L/HA and actual layout contract for X; CA and verified arcs for V; L and checked surfaces for E|
|Analysis|Z value_order:ValueOrder; G gain_sites:GainSites; W norm_bounds:NormBounds|HA and stop/first semantics; D's count contract for G; L layout for W|
|Sources|D meet_obligations:MeetCoverage; O init_actions:InitActions; U capture_proof:CaptureLaw|DE, IP/recpar and CP respectively; consume X/V evidence where required, keep F write ports|
|Symmetry|R2 scale_actions:ScaleAction; Q operand_actions:OperandAction; P2 read_obligations:ReadObligations|RS; then Q with NA/Y and exact rescaling; P2 once active premise interfaces are stable|
|Statistics|T tail_transport:TailTransport; M2 stat_program:StatProgram; J stat_pullback:StatPullback|Z/V and draw evidence for T; D/O, G and lead enclosures for M2; reconciled M2 notes/profile contract before J|
|Research only|R2·C2 centred_ein:CentredEin; T·C4 small_ball:SmallBall|Separate mathematical review; C2 needs Q's quotient evidence, C4 the recurrence semantics|

**One integration owner** edits `p/base.py`, `p/<kind>.py` for exactly the table pairs (including
`p/linear.py` for MatrixUse and `p/bias.py` for AddedParameter), `tests/primitive_hooks.json` and dispatch
counts, shared plant keys/exemptions, `core.py`, Queries/Axioms, common term codecs, imports, release files,
lint/fallback registries and generators. Use per-packet commits combining its reader, consumers, proof,
deletions and plants; no permanently unwired module. Full switches are **not** file-disjoint (e.g. X/V/D/O
share concat and contract; G and V touch roles, Z and Q onset, M2 and G torch_model). Never fan
out edits to those common files. Even before glue lands, these **consumer** edit sets are disjoint within each
row (leave p/, B, tests with existing plant keys and other shared files to integration):

- X (reads/index_maps/frontend) ∥ Z (diff/step_damping/onset) ∥ O (provenance/stochastic) ∥ W (both lipschitz
  modules) ∥ J (linear_step/step_constants/along/use_kernels).
- V (roles/effective_positions/parts/stochastic) ∥ D (provenance/rules/measurable/torch_model) ∥ E
  (surface/frontend/validate) ∥ Q (copy/copies/onset/selected_updates/absorption).
- G (accumulate/structure/own_rows/roles/solve/precision/sde) ∥ P2 (rules transfer/premises/positivity/
  measurable) ∥ M2 (laws/constants/torch_model/liveness) ∥ T (assumptions). R2 needs roles, so pair it
  with the first row, not G or V.

A suggested serialized switch order after B/L and lead reconciliation:

1. X → Z → E → V. Keep missing-prerequisite consumers unchanged; no-core and mask probes before proceeding.
2. D → O → R2 (16) → Q → T (15) → U. Use existing conservative role/scale facts until switched.
3. G → W → M2 → J → P2. Each earlier switch must still state its own evidence; P2 consolidates, it
   does not retroactively fix an unsound gap. Land independent ready packets sooner if their prerequisites pass.
4. Only then count C as proofs land. After lead work, B/L and the 375 implementation entries, the target
   is **74** (68 TP + 6 C), not zero. Recount against the then-current master before every train.
