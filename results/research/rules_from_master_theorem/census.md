# Census: what is per-primitive today, and what a decomposition theorem could delete

Read-only census, master checkout at b544cda399. Nothing was run. All counts are grep/wc/awk over source (method
lengths: awk from `    def name(` to the next class-level statement). "≈" marks an estimate; `[inf]` marks an inference.

## 0. Findings in one screen

1. The decomposition already exists twice, per primitive, hand-written: `Primitive.limit` (43 of 44 kinds, 634 method
   lines, `tensor_engine/primitives/*.py`; composed from ~8 tape ops: `tape.bilinear` 25 uses, `scale` 16, `add` 15,
   `smooth` 8, `concat` 5, `reduce`, `detach`, `checkpoint`; `tp/tape.py`) and `Primitive.netsor` (7 kinds only: act,
   add, bias, linear, residual, scale, stream; instruction types `MatMul/Nonlin/Combine/Identity/Outside`,
   `netsor.py:19-54`). `tp/compare.py` already compares the engine's exponents against the limit row by row
   (agree / real / onset / unresolved) and `tests/test_tp_primitives.py` (137 tests) checks the limits against finite
   width. So "derive the rule from the decomposition" has a ready differential harness; what is missing is the
   exponent-level theorem and its Lean proof, not the decomposition data.
2. The rule language is already (max, +) on exponent vectors (section 3), so rules are a tropical algebra plus
   case analysis on structure and stated assumptions. Its Lean side proves the language once (`reads_sound`,
   `Proofs/RuleCheck/LangSound.lean`) with the claims' real-valued inequalities as leaves. The per-primitive burden
   is therefore the claims (real moment identities about executed ops) and their glue, not the exponent arithmetic.
3. Per-primitive exponent-rule text is small: ≈1.1k of 19.9k lines in the 44 kind modules (≈5.5%). Hooks a
   decomposition would also give mechanically are ≈1.5k lines (≈7.5%). ≈85% is not touched by an exponent theorem.
4. Per-primitive Lean is ≈46k of 655k lines (≈7%): the 586k in `Proofs/` is mostly TP / optimizer / limit theory
   (`Programs` 104k, `LearningRateTransfer` 39k, `Solver` 34k, `Blocks` 32k, `TP4bLimits` 32k ...), which is untouched.
5. The hard kinds are exactly where the decomposition is least available: 62% of rule-constructor hits sit in the 17
   kinds that need a Moment / normaliser / selection / recurrence, and those are the kinds with no AbsInt obligation.
6. Core fact checkers: none is per-primitive except `Lookup.selects` (linear). ≈16 vocabulary items the rules read
   are "decided by the engine" with no checker (`Core/Linear.lean:149-184`); most are per-family.

## 1. Sizes

| what | lines | source |
|---|---|---|
| `tensor_engine/primitives/` total | 22,831 | wc: 44 kind modules 19,922; `base.py` 2,909 (`class Primitive` from :450 to ~:1485, then helpers); `__init__` 173; `dependence.py` 185 and `gaussian_input.py` 86 are shared helpers |
| rule-language constructor lines in kind modules | 484 hits ≈ 1,000-1,200 lines | grep of constructors (`Sum(`, `Cat(`, `If(`, `claim(`, `Var(` ...) ×~2.2 (measured: linear rules 118 lines for 56 hits, `linear.py:37-154`; norm 50 lines for 21 hits, `norm.py:118-139,181-208`) |
| hook method lines in kind modules | 11,290 | awk over 1,476 methods; rest is module helpers, builders (`Graph` methods), constants |
| `rulelang/` (shared) | 1,792 | `__init__` 565, `semantics` 624, `vocabulary` 274, `lean` 312 |
| `Rules/Gen.lean` (generated rule sets) | 895 | 43 `RuleSet` defs (:542-836) + ~105 shared sub-expression defs; `score_bias` shares Bias's |
| `Rules/Claims/` (generated claim data) | 1,547 in 119 files | one `Claim` (name, `terms`, `constants`) each |
| claims in Python | 1,343 `Claim(...)` objects; 119 feed the rule model; 80 names read directly by primitives' rule sets | grep |
| Lean total | 655,673 | `Proofs` 585,692 (`RuleCheck` 21,313), `AbsInt` 18,063, `Generated` 24,196, `Rules` 4,807, `Core` 2,712, `Ops`+`OpsReal` 1,701, `PrimCheck` 584 |
| tests | 630 files | per-primitive-ish: `test_primitives` 66 tests, `test_tp_primitives` 137, `test_lean_differential*` 12 files / 63 tests, `test_rulecheck*` ~16 files, `test_conformance*` 189 tests (graph-level) |

## 2. (a) The 44 kinds

Columns. `rule hits`: rule-constructor lines (grep; ≈2.2× for lines; "id" = `rulelang.identity` / `linear_reduction`
helper, no bespoke rule). `claims`: distinct claim names read by the rule set (grep of `claim(`/`present(`/`Scale(` names;
`act` is table-driven, ≈ its Lean files). `Lean files`: `Rules/Claims/*.lean` named for the kind (shared ones
marked s). `case`: defines `conformance_case()` (graph-level conformance in `test_conformance*.py` is not per kind).
`limit`: has `Primitive.limit` (all but grouped). `plant hits`: kind-name hits in `tests/plants/` (noisy: plants are per
check, not per primitive; 1,107 `Plant` entries in 19,264 lines; no plant is kind-specific by design).
`PrimCheck ops`: differential ops in `formal/PrimCheck*.lean` for the kind. `obl i/s`: AbsInt obligations, init / step
(`claims/obligations.py`, 50 total; `id` = the shared `identity_exec/step`). `core`: per-kind Core fact checker
(`formal/TensorEngine/Core/`): none exists but `Lookup.selects`; the decided facts the rules read and no checker
covers are named (`Core/Linear.lean`).
Class: A structural (identity / regroup / fixed linear map), B coordinatewise or MatMul (NETSOR-like), C needs a Moment /
normaliser / selection / recurrence / mixing.

| kind | cls | rule hits | claims | Lean files | case | plant hits | PrimCheck ops | obl i/s | core (decided, unchecked) |
|---|---|---|---|---|---|---|---|---|---|
| linear | B | 56 (118 ln) | 10 | ~11 | - | 191 | 3 | 2/2 | `selects` checked; rank, structure, propagation share, init coherence, broadcast mean, read_share not |
| grouped | B | 13 | 2 | 1 (+linear's) | y | 11 | 0 | 2/0 | as linear |
| act | B | 15 (table) | ~24 | 24 | - | 43 | ~22 | 3/0 | subgaussian_input, nonpositive_input, activation alignment |
| add | B | 2 | 3 | 3 s | - | 24 | 0 | 2/0 | - |
| bias | B | 5 | 4 | 3 s | - | 36 | 2 | 2/0 | broadcast mean |
| score_bias | B | 0 (Bias's) | 4 | 0 | y | 7 | 0 | 2/0 | - |
| offset | B | 3 | 3 | 0 (Add's) | - | 14 | 1 | 1/0 | - |
| scale | B | 3 | 2 | 0 (Gain's) | - | 23 | 1 | 1/1 | - |
| gain | B | 5 | 4 | 4 | - | 15 | 3 | 1/1 | broadcast mean |
| lerp | B | 8 | 4 | 3 | - | 5 | 2 | 2/2 | - |
| mul | B | 3 | 3 | 3 | - | 4 | 1 | 1/0 | - |
| dropout | B | 10 | 2 | 2 | y | 14 | 0 | 0/0 | - |
| residual | B | 27 | 8 | 6 | - | 17 | 4 | 0/0 | depth tying, init coherence |
| norm | C | 21 (50 ln) | 9 | 5 | - | 66 | 6 | 1/0 | floor_bound; saturate replay rejected |
| softmax | C | 8 | 2 | 2 | - | 33 | 2 | 1/0 | - |
| sink_softmax | C | 10 | 3 | 1 +2 s | y | 6 | 2 | 0/0 | - |
| feature_softmax | C | 8 | 2 | 2 s | y | 10 | 0 | 0/0 | - |
| pool | C | 16 | 4 | 3 s | y | 11 | 2 | 1/0 | coherent_average |
| attend | C | 14 | 6 | 4 | - | 9 | 3 | 1/0 | across overlap |
| contract | C | 10 | 3 | 4 | - | 37 | 3 | 1/0 | same-input (self diagonal) |
| sinkhorn | C | 6 | 2 | 2 | y | 12 | 1 | 1/0 | - |
| route | C | 32 | 8 | 6 | y | 26 | 1 | 0/0 | private_input, held selection, across overlap |
| keymask | C | 4 | 2 | 2 | y | 13 | 0 | 1/1 | hidden_diagonal |
| delta_rule | C | 53 | 4 (+5 more files) | 9 | y | 7 | 1 | 0/0 | - |
| shortconv | C | 17 | 1 | 1 | y | 4 | 1 | 1/1 | - |
| scan | C | 4 | 0 | 0 | y | 4 | 0 | 0/0 | - |
| mix | C | 23 | 6 | 5 s | y | 11 | 0 | 0/0 | fixed sums, copy deviation |
| hyper_residual | C | 38 | 9 | 4 (+3 s) | y | 7 | 1 | 0/0 | fixed sums, depth tying |
| depth_read | C | 32 | 3 | 2 (+s) | y | 14 | 1 | 1/0 | stack depth, depth tying |
| stream_map | C | 6 | 0 | 0 | y | 6 | 0 | 0/0 | - |
| stream | A | id | 0 | 0 | - | 32 | 0 | id | - |
| stop_gradient | A | 0 | 0 | 0 | y | 3 | 0 | id | - |
| zero | A | 2 | 0 | 0 | y | 13 | 0 | 1/1 | - |
| unfold | A | id | 0 | 0 | y | 15 | 0 | id | - |
| spatial_pool | A | id | 0 | 0 | y | 6 | 0 | id | - |
| spatial_transform | A | 2 | 0 | 0 | y | 8 | 0 | 1/1 | inserts_constant |
| reshape | A | 5 | 2 | 2 | - | 52 | 2 | 1/1 | - |
| expand | A | 4 | 2 | 1 +1 s | - | 31 | 2 | 1/1 | - |
| concat | A | 7 | 2 | 1 (+Reshape's) | - | 23 | 1 | 1/1 | - |
| rope | A | 1 | 1 | 1 | - | 14 | 1 | 1/1 | - |
| position_reduce | A | 2 (linear_reduction) | 0 (+EQUICORRELATED_SUM) | 0 | - | 11 | 0 | 1/0 | init coherence |
| feature_reduce | A | 3 (linear_reduction) | 0 | 0 | y | 5 | 0 | 0/0 | init coherence |
| depth_stack | A | 0 | 0 | 0 | y | 7 | 0 | 0/0 | stack depth |
| depth_push | A | 6 | 0 | 0 | y | 5 | 0 | 1/0 | - |

Totals and by class (rule hits / kinds with claims / kinds with an obligation / kinds with PrimCheck ops):

| class | kinds | rule hits (share) | kinds with kind-specific Lean claim | kinds with obligation | kinds with PrimCheck op |
|---|---|---|---|---|---|
| A structural | 14 | 32 (7%) | 4 (reshape, expand, concat, rope) | 10 of 14 (4 via the shared identity one) | 5 |
| B coordinatewise / MatMul | 13 | 150 (31%) | 12 | 11 of 13 | 10 |
| C moment / selection / recurrence | 17 | 302 (62%) | 14 | 7 of 17 | 10 |

Reading: 12 kinds have no kind-specific claim (all class A or rule-only: stream, stop_gradient, zero, unfold,
spatial_pool, spatial_transform, depth_stack, depth_push, position_reduce, feature_reduce, scan, stream_map); 12 kinds have
no AbsInt obligation (residual, hyper_residual, mix, route, dropout, delta_rule, feature_softmax, sink_softmax,
feature_reduce, scan, stream_map, depth_stack): the obligations cover the easy classes, the open ones are prose in
`tools/absint_queue.py`. 19 kinds have no PrimCheck op. Hooks defined: `limit` 43, `lipschitz` 43, `predict` 43,
`first_step` 32 (12 state an exclusion: `first_step_excluded`), `netsor` 7, `jet` 6, `eps_moment` 3.

## 3. (c) What a rule says

Vocabulary (`rulelang/__init__.py:10-326`, `vocabulary.py`, `Rules/Lang.lean:19-120`): a value is a list of exponent
terms whose max is the scale; an exponent is a `Mono` (axis -> rational) or, in the solver, an `Envelope` (max of mins
over growth rays, `exponents.py:494`) or `Affine` (LP unknowns). Expression constructors: 34 (`Lang.lean:53-92`), 10
conditions. Mapping to a tropical algebra:

| rule construct | meaning |
|---|---|
| `Sum(a, b)` | tropical product: every pair of terms added (`Input`, `Change`, `Var("grad")`, `Var("factor")` are the leaves) |
| `Cat`, `MaxOf`, `Prune`, `Each` | tropical sum: max over terms |
| `Saturate`, `Sub`, `Times`, `Scale` | min, subtraction (one term), rational power / claim constant |
| `Claim(name, args)` | a tropical polynomial table: output = max over `terms` of Σ coef × arg exponent (`Rules/Claim.lean:10-47`); e.g. `LINEAR_BACKWARD_RANDOM` = one term σ + fan_out/2 + g + factor |
| `If`, `Case`, `Flag`, `StrIn`, `Absent` | case analysis on structure, attributes and stated assumptions (not tropical) |
| `Regime`, `Require`, `Fail`, `Under`, `Need` | side conditions / stated premises / refusals |
| `Emit`, `Acting`, `OnTestedInput` | routing of terms into noise / change channels (`shared`, `local`, `prop`, `prop_grown`) |
| `UpdateGains`, `SumGains`, `PropagationGain`, `EffectiveCount` | four opaque helper functions (`rules.py`) holding the coherence algebra (aligned vs CLT vs lookup vs rank caps); in Lean `Rules/Gains.lean` (101 lines) |

So yes: already (max, +) over exponent vectors, but not "pure": the language also carries ~30 `Var`s, 11 `Attr`s, 12
`StrVar`s, 24 `Flag`s read by name (`vocabulary.py:175-274`), and 16 of the 24 flags serve one family (zero_gain,
floor_bound, selects, transpose, normalized, normalize, erase, batched, inserts_constant, private_input, member_values,
selects_all, held_selection, subgaussian_input, nonpositive_input, same_inputs). `[inf]` This is the growth CLAUDE.md
calls a warning sign: per-family vocabulary lives in the language, not only in the rules.

Two rule sets read in full:
- `linear` (`linear.py:37-154`): forward = `If(Absent(sigma), LINEAR_ZERO_INIT_GROWN(grown, gain, x, factor),
  If(init_coherent, LINEAR_INIT_COHERENT, LINEAR_INIT_FORWARD(sigma, fan_in, x, factor)))`; backward = a CLT part
  (`LINEAR_BACKWARD_RANDOM`) `Cat` a grown part (`LINEAR_BACKWARD_ALIGNED` or `G + K + grown + transposed_gains(...)`,
  with a routed variant `SPARSE_ALIGNED_SUM` under stated `PER_BLOCK_ACTION`); delta = split into coherent / own /
  CLT parts per channel with `Acting` (init part acts on dx, grown part acts aligned); param_activation = x × factor ×
  broadcast sum (`BROADCAST_BACKWARD_SUM`, `broadcast_pick`). Of its ~118 lines, the CLT-vs-LLN part that a MatMul
  instruction gives is the first claim of forward and backward; the rest (gains by update structure, routing, lookup,
  tying, coherence, grown parts) comes from the optimizer's alignment and structure, not from a forward program.
- `norm` (`norm.py:118-208`): forward = `Do(Regime(input, divisor), through_floor(OUTPUT))`, `OUTPUT = RMS_NORM_OUTPUT +
  l2 shift`; delta = `Saturate(relative change, gain)` (needs the input scale exactly, not an upper bound) `Cat` the
  parameter update; backward = `Case(norm_kind)` over `L2_/LAYER_/RMS_NORM_BACKWARD`; each wrapped in `through_floor`
  (an eps branch decided by `floor_bound`). A Moment instruction (mean square) followed by a coordinatewise map gives the
  generic part; the floor branch, saturation and the radial-share assumption (`BOUNDED_RADIAL_SHARE`) are extra.

What Lean proves per rule (three layers, one per file family):
1. Language (once): `Rules/Lang.lean` `eval`; `Proofs/RuleCheck/LangSound.lean` `reads_sound`: the terms a rule
   evaluates to bound the real quantity q (a second moment, `Upper A r q e` along every ray), a claim being "its real
   identity on its arguments' quantities"; `Proofs/RuleCheck/Graph.lean` `graph_sound` composes per-node
   `LocalSound`. Quantities are expected mean squares of N-indexed random vectors; sizes are `SizeTheta` (c1 N^e <= n(N)
   <= c2 N^e), not exact powers.
2. Per claim: a real-valued statement about the executed op over a probability space (`lean_identity`, e.g.
   `LINEAR_BACKWARD_RANDOM`: `E[(linearT k W g)_j^2] = k^2 s^2 Σ_i E g_i^2` for `W : Fin m → Fin n → Ω → ℝ`,
   `claims/linear.py:215-237`), plus the glue lemma turning it into the rule's `ArgScaled` hypothesis for the op
   (`Proofs/RuleCheck/Link*.lean`, `PerOp*.lean`, `Forward*/Backward*/Delta*.lean`, `Bridge*`, `Concrete*`; ≈13.6k of the
   21.3k RuleCheck lines [inf]). `claims/rulecheck.py:120-188` lists which ops have hypothesis constructors and which are
   "not derived" (zero-init grown action, sign-like update action, attention change, normalized-residual change, residual
   depth sums, contraction / attention backward, expand / concat backward).
3. Per kind: AbsInt `KindSound` transfer obligations (`claims/obligations.py`, `AbsInt/Kinds` 10.7k lines, `Pre` 1.7k,
   `Obligations*`, `Stated`, `Draws` 0.7k), certificates carrying lo / hi constants and laws; plus executable ops
   (`Ops`, `OpsReal`, `PrimCheck`) checked against `torch_ops.py` by `tests/test_lean_differential*.py`.
Claims are about real-valued executed ops (finite-N moment identities); the exponent arithmetic is the generated rule
data. The only existing generic, instruction-level statement is `forward_homogeneity` (`RuleSet.forward_homogeneity`,
one theorem for the identity kinds: `forwardPrim_stream_homogeneous`).

## 4. (b) The `Primitive` hooks (`base.py:450-1485`, ~100 hooks)

Method lines are summed over the 44 kind modules (awk); "n" = kinds defining it.

| category | hooks (n, lines) | total ≈ | share of 11.3k method lines |
|---|---|---|---|
| (i) exponent rules | `forward/delta/backward/param_activation` are the rule set (module-level, not methods): ≈1.1k lines; `regime_reads`, `declared_regime_reads` | ≈1.1k | module-level, ≈5.5% of 19.9k |
| (ii) yielded mechanically by a decomposition (structure) | `rescaling` (32, 111), `linear_inputs` (11, 35), `odd_slots` (8, 25), `carried` (42, 129), `axis_links` (44, 259), `index_map` (43, 229), `local_along` (18, 85), `keeps_entries` (44, 130), `forward_zero` (42, 131), `backward_zero` (42, 139), `changes` (42, 145), `limit_fluctuation` (11, 54), `netsor` (7, 47) | ≈1.5k | 13% of methods, 7.5% of 19.9k |
| (ii') already the decomposition | `limit` (43, 634) | 0.6k | the TP instruction composition; input to a theorem, not output |
| (iii) coherence / copies / parity / invariance | `init_parity` (42, 290), `copy_backward` (14, 235), `dependence` (42, 180), `invariance` (25, 160), `lineage` (10, 120), `capture_law` (33, 144), `own_gains` (30, 118), `copy_flow`, `change_coherence`, `coherence_sign`, `law`, `capture_inputs` | ≈1.4k | |
| (iii) first-step constants | `first_step` (32, 1,121), `_features_first_step` | ≈1.2k | |
| (iii) execution / init / predict / frontend / tests | `run` (44, 331), `predict` (43, 317), `base_value` (14, 194), `base_gain`, `init`, `constants` (35, 231), `trace`+`traced` (16, 398), `conformance_case` (24, 247) | ≈1.7k | |
| (iii) Lipschitz / layout | `lipschitz` (43, 451), `lipschitz_layouts`, `output_layout` (13, 164), `layout_map` | ≈0.7k | |
| (iii) accumulation counts / positions | `sum_rule` (22, 300), `forward_sums` (25, 100), `base_counts`, `positions_law` | ≈0.5k | partly derivable: sums over fan-in are decomposition data; positions P_eff are not |
| (iii) eps / regime / floor reads | `eps_moment` (3, 36), `eps_statistic`, `eps_refused`, `floored`, `divisor_nonzero` (5, 60) | ≈0.2k | |
| (iii) key restrictions / hidden diagonals | `visible_keys`, `hidden_after`, `entry_floor/ceiling/tail` (123), `keymask` | ≈0.4k | |
| (iii) stated premises / certificates | `own_stated` (20, 139), `upstream_stated`, `post_solve_premises`, `certificates`, `param_stated` | ≈0.25k | claim → premise table is trusted by the certificate (`Generated/Rests.lean`) |
| (iii) depth rules, gradient support, capture laws, unit constants | `depth_share`, `gradient_support`, `capture_*`, `unit_l2_over`, `value_bounds` | ≈0.3k | |

Estimates. Exponent rule text ≈5.5% of per-primitive Python (≈1.1k of 19.9k), more precisely 5% (norm) to 13% (linear). The
mechanical structural hooks add ≈7.5%. Together a decomposition theorem can reach ≈13%; the other ≈87% (first-step
statistics, execution, frontend tracing, Lipschitz, coherence / copy / parity, key restrictions, premises) is per-op
knowledge with no exponent theorem behind it. `[inf]` Even in the 13%, the structural hooks need the decomposition to
carry index structure (which axes are summed, copied, shared), not only instruction types.

Per-primitive Lean (≈46k of 655k lines, ≈7%):

| part | lines | exponent-rule-specific? |
|---|---|---|
| `Rules/Claims/` data | 1.5k | generated mirror of claim `terms` |
| claim proofs for op identities (`Proofs/` Linear, Norm, Elementwise, Attention, Dropout, Recurrence, Routing, SinkhornSensitivity, Gelu, Hyper, Sums, Positivity, Outer) | ≈16k | real-valued identities; a theorem would subsume them only if it proves the same identities for instruction classes (MatMul, Nonlin class) |
| `Proofs/RuleCheck` per-op glue (Link*, PerOp*, Forward*/Backward*/Delta*, Bridge*, Concrete*, Lower*, Witness*) | ≈13.6k | yes: this is "rule instance of op X is sound under claim Y" |
| `AbsInt/Kinds` + `Pre` + obligations | ≈13.1k | yes: per-kind transfer of the generated rule |
| `Ops`/`OpsReal`/`PrimCheck` | ≈2.3k | executable op definitions (still needed to tie the decomposition to the executed op) |
Exponent-rule-specific per-primitive Lean ≈27k (4% of all Lean, ≈60% of per-primitive Lean); the claim proofs (≈16k) are
the moment identities and stay unless the theorem re-proves them.

## 5. (d) The certificate checker

What it checks (`docs/research/derivation_certificates.md`, `Core/Cert.lean:1-30`): one certificate per final LP solve.
Per row: (`rule var calls`) the row is a replayed term, in the variable's channel, of the named op's rule call;
(`rule A<c> calls`) as above with attained input parts; (`require calls`) a replayed `require_le`; (`bound var`) a
recipe cap; (`desideratum non_lazy`) rebuilt from the op's forward term and single own-change term; (`none`) masked.
A replay runs the generated rule model (`Rules/Model.lean`, `Gen.forwardRules/deltaRules op.kind`, `Cert.lean:252-269`)
on the branches the call takes under the linearity guard (`Core/Linear.lean`: no comparison may read a value that holds an
LP unknown); a claim whose premise is unstated or decided, a call key the op fixes, and the engine-decided items
(exact point, copy deviation, attained update, desideratum coverage) are rejected. The core also rebuilds the recipe's
rows from the bound graph (completeness), checks `x*` satisfies every row, and checks the lexicographic LP by dual
certificates (`Core/Lp.lean`, `Proofs/Core/Cert.lean`: `certified` = LexMax over the listed + rebuilt rows).

Trusted: the bound lines (graph IR, from `frontend.trace`, checked equal to the module in Python), the generated rule
sets, the claim → premise table, the op lines' `reads`, `budget`, `unit`, `mapped`, `split`. Unproved: replay through
`maxOf`, `prune`, `effectiveCount`, `saturate`, `updateGains`, `sumGains`, `propagationGain`, condition `le`
(`syntactic`, not `fragment`); the link from checked replay to `eval_subst`.

Per-primitive fact checkers: only `Core/Lookup.lean` (19 lines: `selects`, the linear lookup flag). `Core/Reads.lean`
(764) is the op-agnostic transfer of `index_maps`; `Core/Support.lean` (133) is P450's character-support certificate for
TP programs. Facts decided by Python and rejected by the strict check (`Core/Linear.lean:149-184`): read_share
(linear), hidden_diagonal (keymask), stack_depth (depth_stack/read), update rank, propagation share, broadcast mean,
across overlap (attend, route), coherent size / init_coherent / coherent_average (sums), update structure, activation
alignment, subgaussian_input and nonpositive_input (act), floor_bound (norm and other dividers), private_input (route),
depth tying, copy common part, fixed sums (mix, hyper_residual). todo R0 orders them: init coherence, desideratum
coverage, update attained / rank / structure + propagation share (together unlock 9 coefficients), floor bound + norm's
saturate replay (53), then frozen reads, `M`, depth tying (todo.md:36-51).

If rules came from decompositions the checker would check, per row, that the op's recorded decomposition (instruction DAG
with typed index structure) instantiates the generic theorem's rule, instead of replaying a hand-written expression
and naming a claim. Stays: the LP recipe (rows, caps, desiderata), duals, the graph binding and SHA, the stated-premise
table, the `frontend.trace` ↔ module equality, and every decided-fact checker (coherence, update structure / rank /
attained, floor, overlap, lookup) because those facts come from the optimizer descriptor, the assumptions and graph
structure, not from the decomposition. Goes: the per-kind rule expressions in the trusted base (`Rules/Gen.lean` 895
lines) and, if the theorem covers them, the claim → rule glue. New: the decomposition table itself (per primitive, small)
becomes the trusted per-op artefact; its faithfulness to the executed op needs its own differential
(`tests/test_lean_differential*`, `Ops` vs `torch_ops`) or a Lean `run`↔instruction proof. `[inf]` The `syntactic`
replays (`saturate`, gains, `effectiveCount`) would be replaced by whatever the theorem's min/saturation and gain rules
need to be proved once.

## 6. What a general theorem could delete, reduce or leave

| item | today | with a decomposition theorem | confidence |
|---|---|---|---|
| exponent rule expressions, class A (14 kinds) | ≈32 hits | delete (identity / regroup / fixed linear map are trivial instances); the 12 kinds with no claim already are | high |
| exponent rules, class B (13 kinds) forward / backward / delta, no optimizer terms | ≈150 hits; claims ≈45; Lean files ≈55 | reduce: MatMul / Nonlin / Combine rules generated; act's 24 per-φ facts remain as φ-class membership (Lipschitz, boundedness, growth) | medium |
| linear's update gains, grown parts, routing, lookup, tying | ≈60 of linear's 118 rule lines | stay: they come from optimizer alignment / structure | high |
| class C (17 kinds) | ≈302 hits, ≈58 Lean files | only the part expressible with a Moment instruction; selection (route, keymask), recurrence (delta_rule, shortconv, scan, mix), iterative (sinkhorn) need new instructions or stay hand-written | low-medium |
| `RuleCheck` per-op glue (≈13.6k), AbsInt Kinds / Pre (≈13k) | per kind | reduce by what the theorem covers; today's hard kinds are the least covered | medium |
| `netsor` / `limit` hooks | 7 / 43 kinds | become the primary data (the decomposition); `limit` needs lifting from series to exponents | high |
| conformance, plants, differential, first-step, Lipschitz, eps, frontend, init / predict, key restrictions | per kind | stay (they validate the decomposition and the executed op, or are outside the exponent rule) | high |
| vocabulary growth in the rule language (16 of 24 flags single-family) | grows per family | shrinks only if the decomposition removes the need for per-family flags | speculative |

Candid cautions. (1) The rule quantity is an expected mean-square upper bound with stated attainment (`Upper`, `Bounds.EXACT`
vs upper), not an a.s. limit order; a TP master theorem gives limits of (1/n)Σψ, so the target theorem must be stated for
the engine's quantity (or the lift stated and proved). (2) The existing 21k-line RuleCheck and 13k AbsInt Lean exist because
rules must be tied to finite-N real ops; a decomposition theorem removes work only to the extent its proof is also
finite-N and uniform in the stated assumptions. (3) The decomposition does not give the optimizer-side gains; the
coefficient work that dominates `linear` and the hard certificate families (update structure / rank / attained) is
outside it. (4) The easiest 27 kinds (A + B) already have obligations and mostly small rules; the benefit is concentrated
in not writing new ones, and in the C kinds the theorem would need new instruction types first.

Evidence anchors: `tensor_engine/primitives/__init__.py:55-60` (44 kinds), `base.py:450-1485`,
`rulelang/__init__.py:10-565`, `rulelang/vocabulary.py:175-274`, `Rules/Lang.lean:19-120`, `Rules/Claim.lean:10-67`,
`Proofs/RuleCheck/Graph.lean`, `LangSound.lean`, `claims/rulecheck.py:120-195`, `claims/obligations.py:1-200`,
`Core/Cert.lean:1-30,252-272`, `Core/Linear.lean:140-184`, `Core/Lookup.lean`, `netsor.py:19-54`, `tp/compare.py:1-25`,
`tests/test_tp_primitives.py:1-12`, `docs/research/derivation_certificates.md`, `docs/todo.md:36-51`.
