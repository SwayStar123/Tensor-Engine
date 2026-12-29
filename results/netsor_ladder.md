# Netsor refusal ladders — fixed-depth width probes

**What-if only.** On `16db8113a672eabc4f4b47c1e55399ce9db576bc` all 66 selected solves refuse. After the local, unsound compiler changes **six reach the decider**, 60 still stop structurally. Across all solves: **no delivered forward, backward or gradient marks**, before or after. The raw `Prog.limitOps` result is different: **one gradient op, `post_norm` → `b2`**, rejected by the rule-form tie in `limitOf`. The masks in `reach.py` are the latter, not the raw ones. Nothing here certifies an extension.

- **Cleanest next forward target:** `readout_stack_final_norm` on inner. Only the exact-gauge check on a fixed positive floor stands between the compiled `mid.up` and a forward mark. For `post_norm` there are four blocked projections, including two downstream of the offending instructions.
- **Cleanest next gradient target:** localize the rule-form tie to the actual live chain. On `post_norm`, the zero-start bias output `b2` already passes direct-seed support; the global syntactic tie fails. This is separate from lifting a backward LP row.
- **Breadth:** identifying proportional dims alone does not handle a three-label projection. The multi-index stop is reached on 17 graphs. Both release traces still need structural moves on W. DeepSeek also has **three** loss inputs (`keymask_1`, `keymask_4`, `head.weight`); treating it as one readout would lose objectives.
- **Scope:** 26 graphs; 23 width, 3 inner, 3 outer, 5 granularity and 32 remaining rays (8 unit diagonals and 24 unequal-rate diagnostics). No depth, seq, positions, experts, or ray containing them. The 24 unequal-rate solves are included for completeness, not asserted to be width limits. Solves repeat coefficients; the sum of counters is **65/2168 → 65/2168**, no per-solve count loss. A compiler stop need not prevent certification by other routes.

### Decider, not compiler

I inspected the actual `Prog.atInit` rows, `forwardOk`, `scaleTable` (grade, dependency path and floor reason), `forwardMarks`, `c.indep`, `gradientTable`, `gradTie` and the final masks of `limitOf`. The first diagnostic alone loses information. In the table **j** is the zero-based G instruction; moments occupy numbers too. These are only rows of the bypassed programs. There is no decider evidence for a stop.

|Program|G rows blocked only by the forward gauge, after the independence filter|Also already independent (suppressed even if gauge passed)|Backward|
|---|---|---|---|
|`pretrained_mlp` W|`W_h1` 0: a drawn input bias gives a sum, not a homogeneous chain|—|P|
|`hourglass` I+O|—|`W_a` 0, `merge` 1, `W_b` 2, `split` 3 all fail exact gauge too (tanh)|P|
|`readout_stack` I+O|`mid`, `mid.res` alias 1 (tanh); `mid.up` 3 (ε and prior path); `split` 4 passes locally but fails on path through 1|`W_a` 0 and `merge` 1|H|
|`readout_stack_final_norm` I+O|`mid`, `mid.res` alias 1; `mid.up` 3 (ε and prior path)|`W_a` 0 and `merge` 1|E|
|`readout_stack_final_norm` I|`mid.up` 1: ε **only**, prior path passes|—|E|
|`post_norm` W|`W_a1` 2, `W_a2` 6 fail locally with ε; `W_b1` 3, `W_b2` 7 pass locally but inherit their respective failure|—|E|

All the above pass the unshared and kink-free/pivot checks. A row outside the G grammar (e.g. a selected input column, a product, a standalone norm result or the readout) cannot win a forward mark merely by changing the floor test. The aliases are op outputs, not extra independent matrix products. Their status is particularly sensitive to the one-step and zero-writer approximations.

- **Forward:** the first four solves return `instruction 0: no homogeneous chain for the row's exact gauge`; final-norm I returns `instruction 1: no input-gauge invariance certificate for a map with a fixed positive floor`. Post-norm returns `instruction 2: no input-gauge invariance certificate for a map with a fixed positive floor`. It also contains centering and residual sums, which the generic homogeneity test does not treat as multiplicative. A floor flag does not say that changing ε alone would suffice.
- **Backward:** P = `the backward row's lift across the LP's feasible set is unproved (its gain bound allows order-one logits, whose seed is correlated with the readout)`; H = `no homogeneous chain for the row's exact gauge`; E = `no input-gauge invariance certificate for a map with a fixed positive floor`. This is not the gradient mask.
- **Gradient:** no program takes the homogeneous route (`plain && init.bwdGauge`). The first five return `no op with a matrix or vector parameter has a certified direct-seed cotangent`. A diffuse row exists, but not on an eligible registered output. In contrast, `post_norm` returns `no eligible init output cotangent is tied to its rules' form`. **`b2` is a raw gradient mark**: the output cotangent is diffuse, and its own row spine and downstream reads pass. Only the global `Prog.tie` veto prevents its delivery. No other raw forward or gradient mark was observed.
- **Support alone versus support plus tie:** only `pretrained_mlp` has the global tie. Its `W_in, b_in, W_h1, b_h1` all have gradient rows and individually pass the tie; direct-seed support fails on all four. On `hourglass` the registered `W_in, W_a, merge, W_b, split` lack both a direct certificate and the global tie. The joint stacks similarly have `W_in, W_a, merge` (and `split` without final norm); final-norm I has `merge`. In these stacks `mid.up` has no propagated cotangent after the zero writer; the writer itself isn't a Gaussian registration. On `post_norm`, `W_e, W_a1, W_b1, b1, W_a2, W_b2` lack both. Constant gains are not registered matrices/vectors.

As a mask-only what-if, granting **all** the failed forward grade and path checks would leave 13 op/solve entries in the second column, counting aliases, not 13 distinct matrix instructions. Granting only the missing tie would deliver one gradient row, `post_norm` → `b2`. Granting only missing gradient support with the other filters fixed would open the four tied rows of `pretrained_mlp`. These counts describe the logged filters, not additional checker verdicts.

Thus a floor-only forward extension has a particularly clean target: final-norm I, `mid.up`. On the joint solves the earlier nonhomogeneous chain also needs attention. A law making only the direct-seed test more permissive would not repair a failed global tie.

### How to read the ladder

The number preceding each quoted reason is the **first build returning it**, not an op number. Builds 0–12 retain earlier changes. A13–A15 are separate ordering controls, inserted at the point where a global bypass would otherwise hide the message. The last compiler message in a **stop** row was not bypassed. A **D** row reached the decider; its next exclusions are below. Only distinct first failures are shown, not every recurrence of an already disabled check. A rule disabled on one graph is already disabled when another reaches it. I checked for masked occurrences by logging the visited ops in the last builds.

|Build|Local probe in `Core/NetsorTermCompile.lean` (cumulative, unsound)|
|---:|---|
|0|Unmodified.|
|1|Skip `compile`’s nonempty-stream list check. No unrolling.|
|2|Skip shared-parameter veto. Read a zero-growth literal feature extent as fixed. Cut the fixed prefix: skip non-loss ops with only fixed/unsized labels and no compiled or readout inputs. Accept undrawn matrices on the Gaussian contraction path at their LP σ.|
|3|Skip `lossLaw` (including multiple losses). Treat fixed first inputs without rows as selected columns (including dense or computed data); treat undrawn width vectors as Gaussian.|
|4|Remove just the stream disjunct from the op layout check. Assume a raw width input is an initial Gaussian vector; map a scalar buffer leaf to 1. Treat the readout bias as zero.|
|5|Skip the term-evaluability check on folds; let the rsqrt recognizer see the same buffer as a positive literal 1. For a readout with a non-bias reader, expose one fixed component as a scalar moment of its Gaussian vector times the input, carrying its base constant. Allow this scalar through fixed one-label maps. Stop at operations needing the actual family.|
|6|Use the fold’s step once, propagating its cotangent only to that child. This is not a claim about all depths.|
|7|Identify feature dims with projected size exactly the axis, regardless of dim name. Do **not** erase a fixed index from a rank-three weight. Use a scalar 1 for the remaining fixed skip operand.|
|8|Skip the remaining `t.evaluable` gate to expose the node or function mismatch.|
|9|Ignore a nonzero row exponent when saving a forward row. Express sigmoid by scaled tanh; use tanh as a stand-in for sqrt_softplus and SiLU for GELU. These substitutions only test what lies downstream, not the true kernels.|
|10|A zero square writer returns a literal zero row and sends no input cotangent. Do not invent a σ, matrix draw or nonzero gradient. In particular no GELU VJP is tested through that dead branch.|
|11|Ignore the free-factor weight check; read a width buffer table as a row of ones.|
|12|Ignore the stopped-gradient veto; still route a fold only through its step.|

**Ordering controls** (refusals only): A13 removes the stream-list and loss checks and identifies proportional dims, retaining the lookup and op-layout checks. A14 starts from 7 but reinstates the undrawn checks and checks evaluability on consumers after an internal moment. A15 retains the undrawn matrix guard, leaves an internal readout as a readout, and uses the fold, free-factor, GELU and zero-writer bypasses to expose its next reader. A15 zeroes only the **forward** matrix action: on both I+O stacks and final-norm I its sweep then stops at `mid.down: mid.down has no init scale (an undrawn init)`. This is the extra rejection if one neglects the input VJP; build 10’s zero cotangent avoids it. These are not new endpoints.

A stop is structural, not a finding of zero limit. In particular, `is no matrix` means a non-pair of parameter labels at `einRow`, not another square-size test. One family index cannot be thrown away when subsequent ops mix members. `a contraction outside the program` here needs fixed-to-fixed mixing after a width-dependent moment; treating that data as an independent input would cut a real dependency. The outer stacks similarly need a reduction over a fixed family of moments. `stack` in AttnRes needs a move into an entries dimension *before* its fold; `view` in Llama is a radix split. Neither is the scalar fold bypass.

DeepSeek W and G+W have a broadcast move to four streams, not a radix view. On G its two auxiliary masked losses remain loss inputs even though the feature prefix does not grow: the first needs predicate/masked/where semantics (`keymask_1`). Kimi’s W and G+W stop on the entries move, like AttnRes. The fixed-prefix probe on G is intentionally aggressive: it cuts even complex width-free subgraphs, not a claim that the recurrence, masks or depth reads in those subgraphs have limit rules.

### Solve index

W = width, G = granularity, I = inner, O = outer. A plus joins equal unit rates. Indices are zero-based in the original solve order, not renumbered after filtering. DS = `replica:deepseek_v41:adam`; K3 = `replica:kimi_k3:adam`. The table gives certified/total **per solve**, before and after if different. No marks on any pass at baseline; D gives the reported forward/backward/gradient counts in the what-if. A stop has an empty mask because compilation failed, not because the decider rejected particular rows.

|ID|Graph(s), solve index:axis (counts)|Result|
|---|---|---|
|1|`transformer` 0:W (40/40)<br>`transformer_heads_qk_glu` 0:W (0/52)|stop|
|2|`deep` 1:W (0/29)<br>`deep_alpha_half` 1:W (0/27)<br>`deep_normalized_logit` 1:W (0/27)<br>`deep_biases_posembed` 1:W (0/32)<br>`deep_normalized_alpha_half` 1:W (0/25)|stop|
|3|`deep_modern_tied_pos` 2:W (0/30)|stop|
|4|`attn_plain` 1:W (11/17)<br>`attn_scaled` 1:W (0/18)<br>`attn_norm_unit` 1:W (0/17)|stop|
|5|`hdit` 2:W (0/94)|stop|
|6|`pretrained_mlp` 0:W (0/8)|D: 0/0/0|
|7|`pretrained_deep` 1:W (0/17)|stop|
|8|`pretrained_ngpt` 1:W (0/15)|stop|
|9|`moe` 1:G (0/20)<br>`moe_fixed_top` 1:G (0/20)|stop|
|10|`moe` 2:W (0/20)<br>`moe_fixed_top` 2:W (0/20)|stop|
|11|`moe` 5:G+W (0/20)<br>`moe_unnormalized` 5:G+W (0/20)<br>`moe_fixed_top` 5:G+W (0/20)|stop|
|12|`moe_unnormalized` 1:G (0/20)|stop|
|13|`moe_unnormalized` 2:W (0/20)|stop|
|14|`moe_fixed_top` 6, 7, 20, 21, 22, 25, 26, 27 (0/20)|stop|
|15|`moe_fixed_top` 8, 9, 10, 13, 14, 15, 18, 19 (0/20)|stop|
|16|`moe_fixed_top` 11, 12, 16, 17, 23, 24, 28, 29 (0/20)|stop|
|17|`hourglass` 0:I (12/12)|stop|
|18|`hourglass` 1:O (0/12)|stop|
|19|`hourglass` 2:I+O (0/12)|D: 0/0/0|
|20|`readout_stack` 1:I (0/14)|stop|
|21|`readout_stack` 2:O (0/14)<br>`readout_stack_final_norm` 2:O (0/12)|stop|
|22|`readout_stack` 5:I+O (1/14)<br>`readout_stack_final_norm` 5:I+O (1/12)|D: 0/0/0|
|23|`readout_stack_final_norm` 1:I (0/12)|D: 0/0/0|
|24|`attnres` 1:W (0/53)|stop|
|25|`post_norm` 1:W (0/20)|D: 0/0/0|
|26|`llama-dense` 0:W (0/78)|stop|
|27|`DS` 2:G (0/150)|stop|
|28|`DS` 3:W, 9:G+W (0/150)|stop|
|29|`K3` 2:G (0/115)|stop|
|30|`K3` 3:W, 9:G+W (0/115)|stop|

For `moe_fixed_top` 6–29, the following are additional diagnostics on rays free of excluded axes. They do **not** have a single common growing width: d_model and expert count have different powers, and ff has their difference. Renaming a label would not fix this. G alone is also diagnostic: the expert count grows but ff shrinks. Rates below are G:W in index order.

- `6=9/8:1`, `7=7/8:1`, `8=1:9/8`, `9=1:7/8`, `10=1:2`, `11=9/8:2`, `12=7/8:2`, `13=1:17/8`
- `14=1:15/8`, `15=1:4`, `16=9/8:4`, `17=7/8:4`, `18=1:33/8`, `19=1:31/8`, `20=2:1`, `21=17/8:1`
- `22=15/8:1`, `23=2:9/8`, `24=2:7/8`, `25=4:1`, `26=33/8:1`, `27=31/8:1`, `28=4:9/8`, `29=4:7/8`

### Ordered compiler refusals

**1.** 0 `W_q0: W_q0 is not square` → 7 `W_q0: W_q0 is no matrix` → **stop**

**2.** 0 `a repeated block (stream)` → 1 `stream: a stream, mapped, split or unit op` → 4 `stream: its term is outside the value semantics` → 5 `stream: a node outside the program` → 6 `W_q: W_q is not square` → 7 `W_q: W_q is no matrix` → **stop**

**3.** 0 `a repeated block (stream)` → 1 `a parameter read by two ops` → 2 `stream: a stream, mapped, split or unit op` → 4 `stream: its term is outside the value semantics` → 5 `stream: a node outside the program` → 6 `W_q: W_q is not square` → 7 `W_q: W_q is no matrix` → **stop**

**4.** 0 `W_q: W_q is not square` → 7 `W_q: W_q is no matrix` → **stop**

**5.** 0 `a repeated block (stream)` → 1 `a parameter read by two ops` → 2 `patch_out: loss law mse over 2 outputs has no proved continuity and nonzero gradient at zero` → 3 `time_in: input fourier is no compiled row` → 4 `gelu(map.gate): its term is outside the value semantics` → 8 `gelu(map.gate): map gelu outside the catalogue` → 9 `enc.attn_norm.one_plus: a node outside the program` → 11 `enc.wq: enc.wq is no matrix` → **stop**

**6.** 0 `W_h1: W_h1's init law undrawn is outside the program` → 2 `b_h1: b_h1's init law undrawn is outside the program` → 3 `b_out: a drawn readout bias` → **D**

**7.** 0 `a repeated block (stream)` → 1 `stream: a stream, mapped, split or unit op` → 4 `stream: its term is outside the value semantics` → 5 `stream: a node outside the program` → A14 `ln_attn: ln_attn's init law undrawn is outside the program` → 6 `W_q: W_q is not square` → A15 `W_q: W_q's init law undrawn is outside the program` → 7 `W_q: W_q is no matrix` → **stop**

**8.** 0 `a repeated block (stream)` → 1 `stream: a stream, mapped, split or unit op` → 4 `stream: its term is outside the value semantics` → 5 `stream: a node outside the program` → 6 `W_q: W_q is not square` → A14 `W_q: W_q's init law undrawn is outside the program` → 7 `W_q: W_q is no matrix` → **stop**

**9.** 0 `embed: embed is not an input layer` → 2 `W_router: a dense fixed fan-in input` → 3 `scores: a map outside the program at its operands' gauges` → 9 `W_gate: W_gate is not square` → **stop**

**10.** 0 `scores: an op after the readout` → 5 `scores: a map outside the program at its operands' gauges` → 9 `W_gate: W_gate is no matrix` → **stop**

**11.** 0 `W_router: W_router is not square` → 7 `W_router: a row off the O(1) gauge (n^-1/2)` → 9 `W_gate: W_gate is no matrix` → **stop**

**12.** 0 `embed: embed is not an input layer` → 2 `W_router: a dense fixed fan-in input` → 3 `scores: its term is outside the value semantics` → 8 `scores: map sqrt_softplus outside the catalogue` → 9 `W_gate: W_gate is not square` → **stop**

**13.** 0 `scores: an op after the readout` → 5 `scores: its term is outside the value semantics` → 8 `scores: map sqrt_softplus outside the catalogue` → 9 `W_gate: W_gate is no matrix` → **stop**

**14.** 0 `W_router: W_router is not square` → **stop**

**15.** 0 `embed: embed is not square` → **stop**

**16.** 0 `no width label` → **stop**

**17.** 0 `W_in: W_in is not an input layer` → 2 `merge: a dense fixed fan-in input` → 3 `skip: an op after the readout` → 5 `skip: a dense fixed fan-in input` → 7 `W_out: a contraction outside the program` → **stop**

**18.** 0 `tanh(merge): an op after the readout` → 5 `W_b: a contraction outside the program` → **stop**

**19.** 0 `merge: merge is not square` → **D**

**20.** 0 `a repeated block (stream)` → 1 `W_in: W_in is not an input layer` → 2 `merge: a dense fixed fan-in input` → 3 `mid: a stream, mapped, split or unit op` → 4 `mid: its term is outside the value semantics` → 5 `mid: a node outside the program` → 6 `mid.up: mid.up is not square` → 7 `gelu(mid.up): its term is outside the value semantics` → 8 `gelu(mid.up): map gelu outside the catalogue` → 9 `mid.down: mid.down's init law zero is outside the program` → 10 `mid.res: a free factor its base constant cannot carry off x*` → A15 `tanh(split): an op after the readout` → 11 `W_out: a contraction outside the program` → **stop**

**21.** 0 `a repeated block (stream)` → 1 `mid: a stream, mapped, split or unit op` → 4 `mid: an op after the readout` → A14 `mid: its term is outside the value semantics` → 5 `mid: a node outside the program` → 6 `mid.norm: a reduction of a constant` → **stop**

**22.** 0 `a repeated block (stream)` → 1 `merge: merge is not square` → A13 `mid: a stream, mapped, split or unit op` → 7 `gelu(mid.up): its term is outside the value semantics` → 8 `gelu(mid.up): map gelu outside the catalogue` → 9 `mid.down: mid.down's init law zero is outside the program` → 10 `mid.res: a free factor its base constant cannot carry off x*` → **D**

**23.** 0 `a repeated block (stream)` → 1 `W_in: W_in is not an input layer` → 2 `merge: a dense fixed fan-in input` → 3 `mid: a stream, mapped, split or unit op` → 4 `mid: its term is outside the value semantics` → 5 `mid: a node outside the program` → 6 `mid.up: mid.up is not square` → 7 `gelu(mid.up): its term is outside the value semantics` → 8 `gelu(mid.up): map gelu outside the catalogue` → 9 `mid.down: mid.down's init law zero is outside the program` → 10 `mid.res: a free factor its base constant cannot carry off x*` → **D**

**24.** 0 `a repeated block (stream)` → 1 `stack: a stream, mapped, split or unit op` → 4 `stack: its term is outside the value semantics` → 5 `stack: a node outside the program` → **stop**

**25.** 0 `a repeated block (stream)` → 1 `W_e: a dense fixed fan-in input` → 3 `stream: a stream, mapped, split or unit op` → 4 `stream: its term is outside the value semantics` → 5 `stream: a node outside the program` → 6 `W_a1: W_a1 is not square` → 7 `res1: a free factor its base constant cannot carry off x*` → 11 `map1: a stopped gradient` → **D**

**26.** 0 `tok.weight: input tok_ids is no compiled row` → 2 `blocks.0.attn_norm.weight: a buffer leaf` → 4 `blocks.0.attn_norm.weight: rsqrt without a positive floor over a non-negative sum` → 5 `view: a node outside the program` → **stop**

**27.** 0 `a repeated block (stream)` → 1 `several loss inputs` → A13 `embed.weight: input embed_ids is no compiled row` → 3 `enc.stream: a stream, mapped, split or unit op` → 4 `detach: a stopped gradient` → 12 `keymask_1: a node outside the program` → **stop**

**28.** 0 `a repeated block (stream)` → 1 `several loss inputs` → A13 `embed.weight: input embed_ids is no compiled row` → 3 `expand: a node outside the program` → **stop**

**29.** 0 `a repeated block (stream)` → 1 `embed.weight: input embed_ids is no compiled row` → 2 `depth_stack: a stream, mapped, split or unit op` → 4 `sigmoid_2: a map outside the program at its operands' gauges` → 9 `blocks.0.layers.0.moe.w_gate: blocks.0.layers.0.moe.w_gate is not square` → **stop**

**30.** 0 `a repeated block (stream)` → 1 `embed.weight: input embed_ids is no compiled row` → 2 `depth_stack: a stream, mapped, split or unit op` → 4 `depth_stack: its term is outside the value semantics` → 5 `depth_stack: a node outside the program` → **stop**

### Ranked compiler laws

Ranked by distinct graph count, then solve count; IDs identify every affected graph and axis above. This counts observed first failures, not speculative downstream uses. A row is counted once per solve per law. **0** means no reported forward/backward/gradient rows after that lift and all earlier ones; a remaining stop makes the eventual yield unknown. The sole raw exception before the reporting filters is `post_norm` gradient `b2`, first visible when the stopped-edge guard goes.

|Law|Graphs|Solves|IDs|Reported marks|
|---|---:|---:|---|---:|
|Distinct proportional dims|20|22|1, 2, 3, 4, 7, 8, 11, 19, 20, 22, 23, 25|0|
|Multi-index weight|17|20|1, 2, 3, 4, 5, 7, 8, 10, 11, 13|0|
|Stream list|15|23|2, 3, 5, 7, 8, 20, 21, 22, 23, 24, 25, 27, 28, 29, 30|0|
|Stream op flag|14|20|2, 3, 7, 8, 20, 21, 22, 23, 24, 25, 27, 29, 30|0|
|Fold term|13|16|2, 3, 7, 8, 20, 21, 23, 24, 25, 30|0|
|Fold step/VJP|11|13|2, 3, 7, 8, 20, 21, 23, 25|0|
|Dense fixed input|7|7|9, 12, 17, 20, 23, 25|0|
|Internal readout|6|8|10, 13, 17, 18, 20, 21|0|
|Fixed prefix|6|6|9, 12, 17, 20, 23|0|
|Unequal powers / shrinking dim|4|20|9, 12, 14, 15, 29|0|
|Literal extent / lookup|3|7|26, 27, 28, 29, 30|0|
|Free-factor homogeneity|3|5|20, 22, 23, 25|0|
|GELU kernel|3|5|5, 20, 22, 23|0|
|GELU term|3|5|5, 20, 22, 23|0|
|Sigmoid|3|5|9, 10, 29|0|
|Off-gauge row|3|3|11|0|
|Undrawn init|3|3|6, 7, 8|0|
|Zero matrix|2|4|20, 22, 23|0|
|Entries move|2|3|24, 30|0|
|Fixed matrix after moment|2|3|17, 18, 20|0|
|Zero writer VJP without σ (A15 only)|2|3|22, 23|0|
|Fixed reduction after moment|2|2|21|0|
|Shared parameter|2|2|3, 5|0|
|Stopped edge|2|2|25, 27|0|
|No unit-rate width|1|8|16|0|
|Multi-output loss|1|3|27, 28|0|
|Fixed-axis expansion|1|2|28|0|
|sqrt_softplus kernel|1|2|12, 13|0|
|sqrt_softplus term|1|2|12, 13|0|
|MSE loss seed|1|1|5|0|
|Mask predicate|1|1|27|0|
|Nonzero readout bias|1|1|6|0|
|Positive literal ε|1|1|26|0|
|Radix view|1|1|26|0|
|Scalar buffer|1|1|26|0|
|Width buffer table|1|1|5|0|
|Width data row|1|1|5|0|

### Already bypassed when reached

In addition to the first failures, the visited-term log and the terms themselves matter:

- `pretrained_mlp` also uses the matrix assumption at `W_out` before hitting the bias. `pretrained_deep` has an undrawn gain at `ln_attn`; both pretrained transformers have an undrawn `W_q` once the size test passes. The Gaussian stand-in ignores the grown part of every pretrained weight.
- Joint stacks still pass through `mid`’s stream flag and fold, as on I. Conversely on O the consumer test comes before the fold check. On I without final norm, `split` is another internal readout; its reader is `tanh(split)`. The first refusal after scalarizing is the fixed-to-fixed tail, not a missing width readout at the loss.
- HDiT also passes through `enc`’s fold and the skipped term check on `enc.attn_norm.one_plus`. In post-norm the fold and factor checks recur on the second branch. In MoE G+W the map is reached after the router row exponent is discarded; it uses the same activation bypass as on W.
- DeepSeek’s three losses mask the literal-input lookup also seen on Kimi. On G both replicas use the fixed-prefix assumption; DeepSeek stops at the auxiliary mask, before the router. A Kimi router can reach sigmoid only by assuming a dense projection of the width-free prefix.

### Method, evidence and limits

No shipped compiler or proof change. No new theorem or axiom, so no `#print axioms` obligation. The missing general result for a new representation is preservation of **both** valued passes through compilation (including the VJP and scaling at feasible points), not just term acceptance. For streams it must hold for every unroll and layer, not just the single step here. For multi-index weights one needs the fixed-family contraction and its transpose, including proportional dimensions; for later fixed maps one needs moment-dependent fixed features, not an independence assumption. The raw support and exact gauge obligations and the rule-form tie must still be discharged; the existing soundness statements cannot be applied to the bypasses.

- Environment: worktree `/home/user/wt/ladder`, `cl-netsor-reach-ladder`; activated `/home/user/venv` and `~/.elan/env`; `PYTHONPATH=$PWD LEAN_NUM_THREADS=4`. Heavy commands through `/home/user/cr/heavy.sh test` (including grouped shell commands under that throttle). Rebuild command at baseline, each numbered probe, the ordering controls and restoration: `python tools/build_core.py`. Last line each: `/home/user/wt/ladder/tensor_engine/_core/libtecore.so`. Cached unchanged leanc objects locally by source content and arguments. Only the report is for the branch.
- Ran a local copy of `/home/user/scratch/reach.py` with the same graph factories, Adam, `certificate.emit` and `certificate.check`, saving the emitted certificates and axis lines, retaining full reasons, reducing the process pool to four and replaying the selected indices on the rebuilt libraries. Inputs were held fixed, not re-optimized for the bypasses. `NetsorLimit` changes only log the checks; no mask was forced. On the unchanged library, `diff -u <(grep -v '^mlp' /home/user/scratch/base.tsv) .ladder/run0.tsv` was empty (327 records, all non-MLP-control entries). The supplied file has no replica rows.
- For the two reduced replicas I used separate processes and the same seeded traces and optimizer as `reach.py`. The full returned solves were captured first; only indices 2, 3, 9 were emitted, with the original axis scopes, using the engine’s provenance memo. The replica pair had finished before the reduced-concurrency instruction. All remaining controls used a single process sequentially. This omits other solves as possible pin justifications; replica counters compare the same three-solve slice, not an all-axis certificate. Full checks at both ends. For intermediate replica refusals and extra controls I replayed just the unchanged certificate bound lines (including graph, variables, pins and LP point) through the same checker, without LP row proofs. No certification counts are taken from those probes. The bound-only baseline reproduced the full first refusals; neither replica reached a program.
- Cross-check on build 12 without the cache or axis filter: `python /home/user/scratch/reach.py .ladder/check12.tsv pretrained_mlp hourglass readout_stack readout_stack_final_norm post_norm`. All 33 in-scope pass records agreed, including counts, and the same six decider traces occurred. Baseline `python -m pytest -q tests/test_derivation_certificate.py` (no tests edited):

```text
lean skips: 0
=========================== short test summary info ============================
FAILED tests/test_derivation_certificate.py::test_a_transformer_certifies_strictly_with_a_norms_exact_minimum_and_a_trained_witness
FAILED tests/test_derivation_certificate.py::test_an_added_zero_init_parameter_passes_its_input_exact_scale[None]
2 failed, 135 passed in 201.70s (0:03:21)
```

Self-review: zero names on every reported pass in every cumulative build; all 198 selected pass records matched baseline masks and counters at the endpoint. Confirmed the six raw decider traces against the fresh derivations and separated already-independent outputs from gauge-only targets. No missing solves or errors. Of the 180 pass records shared with the supplied baseline, 108 differ, **only in the reason field**. The different reasons are not certification gains. The two test failures above are the known baseline failures. After restoration the wrapper emitted `0: command not found` after the successful last build; I checked the result separately: `cmp` found the library byte-identical to baseline and `core.available()` returned `True`. No bypass remains in the source or active library.

<details>
<summary>Raw diff against base.tsv: common graphs and selected solves only (zero context)</summary>

```diff
--- base.tsv (selected)
+++ what-if 12 (same solves)
@@ -1,72 +1,72 @@
-transformer	0	forward	0		W_q0: W_q0 is not square	40/40
-transformer	0	backward	0		W_q0: W_q0 is not square	40/40
-transformer	0	gradient	0		W_q0: W_q0 is not square	40/40
-transformer_heads_qk_glu	0	forward	0		W_q0: W_q0 is not square	0/52
-transformer_heads_qk_glu	0	backward	0		W_q0: W_q0 is not square	0/52
-transformer_heads_qk_glu	0	gradient	0		W_q0: W_q0 is not square	0/52
-deep	1	forward	0		a repeated block (stream)	0/29
-deep	1	backward	0		a repeated block (stream)	0/29
-deep	1	gradient	0		a repeated block (stream)	0/29
-deep_alpha_half	1	forward	0		a repeated block (stream)	0/27
-deep_alpha_half	1	backward	0		a repeated block (stream)	0/27
-deep_alpha_half	1	gradient	0		a repeated block (stream)	0/27
-deep_modern_tied_pos	2	forward	0		a repeated block (stream)	0/30
-deep_modern_tied_pos	2	backward	0		a repeated block (stream)	0/30
-deep_modern_tied_pos	2	gradient	0		a repeated block (stream)	0/30
-deep_normalized_logit	1	forward	0		a repeated block (stream)	0/27
-deep_normalized_logit	1	backward	0		a repeated block (stream)	0/27
-deep_normalized_logit	1	gradient	0		a repeated block (stream)	0/27
-deep_biases_posembed	1	forward	0		a repeated block (stream)	0/32
-deep_biases_posembed	1	backward	0		a repeated block (stream)	0/32
-deep_biases_posembed	1	gradient	0		a repeated block (stream)	0/32
-attn_plain	1	forward	0		W_q: W_q is not square	11/17
-attn_plain	1	backward	0		W_q: W_q is not square	11/17
-attn_plain	1	gradient	0		W_q: W_q is not square	11/17
-attn_scaled	1	forward	0		W_q: W_q is not square	0/18
-attn_scaled	1	backward	0		W_q: W_q is not square	0/18
-attn_scaled	1	gradient	0		W_q: W_q is not square	0/18
-attn_norm_unit	1	forward	0		W_q: W_q is not square	0/17
-attn_norm_unit	1	backward	0		W_q: W_q is not square	0/17
-attn_norm_unit	1	gradient	0		W_q: W_q is not square	0/17
-hdit	2	forward	0		a repeated block (stream)	0/94
-hdit	2	backward	0		a repeated block (stream)	0/94
-hdit	2	gradient	0		a repeated block (stream)	0/94
-pretrained_mlp	0	forward	0		W_h1: W_h1's init law undrawn is outside the program	0/8
-pretrained_mlp	0	backward	0		W_h1: W_h1's init law undrawn is outside the program	0/8
-pretrained_mlp	0	gradient	0		W_h1: W_h1's init law undrawn is outside the program	0/8
-pretrained_deep	1	forward	0		a repeated block (stream)	0/17
-pretrained_deep	1	backward	0		a repeated block (stream)	0/17
-pretrained_deep	1	gradient	0		a repeated block (stream)	0/17
-pretrained_ngpt	1	forward	0		a repeated block (stream)	0/15
-pretrained_ngpt	1	backward	0		a repeated block (stream)	0/15
-pretrained_ngpt	1	gradient	0		a repeated block (stream)	0/15
-deep_normalized_alpha_half	1	forward	0		a repeated block (stream)	0/25
-deep_normalized_alpha_half	1	backward	0		a repeated block (stream)	0/25
-deep_normalized_alpha_half	1	gradient	0		a repeated block (stream)	0/25
-moe	1	forward	0		embed: embed is not an input layer	0/20
-moe	1	backward	0		embed: embed is not an input layer	0/20
-moe	1	gradient	0		embed: embed is not an input layer	0/20
-moe	2	forward	0		scores: an op after the readout	0/20
-moe	2	backward	0		scores: an op after the readout	0/20
-moe	2	gradient	0		scores: an op after the readout	0/20
-moe	5	forward	0		W_router: W_router is not square	0/20
-moe	5	backward	0		W_router: W_router is not square	0/20
-moe	5	gradient	0		W_router: W_router is not square	0/20
-moe_unnormalized	1	forward	0		embed: embed is not an input layer	0/20
-moe_unnormalized	1	backward	0		embed: embed is not an input layer	0/20
-moe_unnormalized	1	gradient	0		embed: embed is not an input layer	0/20
-moe_unnormalized	2	forward	0		scores: an op after the readout	0/20
-moe_unnormalized	2	backward	0		scores: an op after the readout	0/20
-moe_unnormalized	2	gradient	0		scores: an op after the readout	0/20
-moe_unnormalized	5	forward	0		W_router: W_router is not square	0/20
-moe_unnormalized	5	backward	0		W_router: W_router is not square	0/20
-moe_unnormalized	5	gradient	0		W_router: W_router is not square	0/20
-moe_fixed_top	1	forward	0		embed: embed is not an input layer	0/20
-moe_fixed_top	1	backward	0		embed: embed is not an input layer	0/20
-moe_fixed_top	1	gradient	0		embed: embed is not an input layer	0/20
-moe_fixed_top	2	forward	0		scores: an op after the readout	0/20
-moe_fixed_top	2	backward	0		scores: an op after the readout	0/20
-moe_fixed_top	2	gradient	0		scores: an op after the readout	0/20
-moe_fixed_top	5	forward	0		W_router: W_router is not square	0/20
-moe_fixed_top	5	backward	0		W_router: W_router is not square	0/20
-moe_fixed_top	5	gradient	0		W_router: W_router is not square	0/20
+transformer	0	forward	0		W_q0: W_q0 is no matrix	40/40
+transformer	0	backward	0		W_q0: W_q0 is no matrix	40/40
+transformer	0	gradient	0		W_q0: W_q0 is no matrix	40/40
+transformer_heads_qk_glu	0	forward	0		W_q0: W_q0 is no matrix	0/52
+transformer_heads_qk_glu	0	backward	0		W_q0: W_q0 is no matrix	0/52
+transformer_heads_qk_glu	0	gradient	0		W_q0: W_q0 is no matrix	0/52
+deep	1	forward	0		W_q: W_q is no matrix	0/29
+deep	1	backward	0		W_q: W_q is no matrix	0/29
+deep	1	gradient	0		W_q: W_q is no matrix	0/29
+deep_alpha_half	1	forward	0		W_q: W_q is no matrix	0/27
+deep_alpha_half	1	backward	0		W_q: W_q is no matrix	0/27
+deep_alpha_half	1	gradient	0		W_q: W_q is no matrix	0/27
+deep_modern_tied_pos	2	forward	0		W_q: W_q is no matrix	0/30
+deep_modern_tied_pos	2	backward	0		W_q: W_q is no matrix	0/30
+deep_modern_tied_pos	2	gradient	0		W_q: W_q is no matrix	0/30
+deep_normalized_logit	1	forward	0		W_q: W_q is no matrix	0/27
+deep_normalized_logit	1	backward	0		W_q: W_q is no matrix	0/27
+deep_normalized_logit	1	gradient	0		W_q: W_q is no matrix	0/27
+deep_biases_posembed	1	forward	0		W_q: W_q is no matrix	0/32
+deep_biases_posembed	1	backward	0		W_q: W_q is no matrix	0/32
+deep_biases_posembed	1	gradient	0		W_q: W_q is no matrix	0/32
+attn_plain	1	forward	0		W_q: W_q is no matrix	11/17
+attn_plain	1	backward	0		W_q: W_q is no matrix	11/17
+attn_plain	1	gradient	0		W_q: W_q is no matrix	11/17
+attn_scaled	1	forward	0		W_q: W_q is no matrix	0/18
+attn_scaled	1	backward	0		W_q: W_q is no matrix	0/18
+attn_scaled	1	gradient	0		W_q: W_q is no matrix	0/18
+attn_norm_unit	1	forward	0		W_q: W_q is no matrix	0/17
+attn_norm_unit	1	backward	0		W_q: W_q is no matrix	0/17
+attn_norm_unit	1	gradient	0		W_q: W_q is no matrix	0/17
+hdit	2	forward	0		enc.wq: enc.wq is no matrix	0/94
+hdit	2	backward	0		enc.wq: enc.wq is no matrix	0/94
+hdit	2	gradient	0		enc.wq: enc.wq is no matrix	0/94
+pretrained_mlp	0	forward	0		instruction 0: no homogeneous chain for the row's exact gauge	0/8
+pretrained_mlp	0	backward	0		the backward row's lift across the LP's feasible set is unproved (its gain bound allows order-one logits, whose seed is correlated with the readout)	0/8
+pretrained_mlp	0	gradient	0		no op with a matrix or vector parameter has a certified direct-seed cotangent	0/8
+pretrained_deep	1	forward	0		W_q: W_q is no matrix	0/17
+pretrained_deep	1	backward	0		W_q: W_q is no matrix	0/17
+pretrained_deep	1	gradient	0		W_q: W_q is no matrix	0/17
+pretrained_ngpt	1	forward	0		W_q: W_q is no matrix	0/15
+pretrained_ngpt	1	backward	0		W_q: W_q is no matrix	0/15
+pretrained_ngpt	1	gradient	0		W_q: W_q is no matrix	0/15
+deep_normalized_alpha_half	1	forward	0		W_q: W_q is no matrix	0/25
+deep_normalized_alpha_half	1	backward	0		W_q: W_q is no matrix	0/25
+deep_normalized_alpha_half	1	gradient	0		W_q: W_q is no matrix	0/25
+moe	1	forward	0		W_gate: W_gate is not square	0/20
+moe	1	backward	0		W_gate: W_gate is not square	0/20
+moe	1	gradient	0		W_gate: W_gate is not square	0/20
+moe	2	forward	0		W_gate: W_gate is no matrix	0/20
+moe	2	backward	0		W_gate: W_gate is no matrix	0/20
+moe	2	gradient	0		W_gate: W_gate is no matrix	0/20
+moe	5	forward	0		W_gate: W_gate is no matrix	0/20
+moe	5	backward	0		W_gate: W_gate is no matrix	0/20
+moe	5	gradient	0		W_gate: W_gate is no matrix	0/20
+moe_unnormalized	1	forward	0		W_gate: W_gate is not square	0/20
+moe_unnormalized	1	backward	0		W_gate: W_gate is not square	0/20
+moe_unnormalized	1	gradient	0		W_gate: W_gate is not square	0/20
+moe_unnormalized	2	forward	0		W_gate: W_gate is no matrix	0/20
+moe_unnormalized	2	backward	0		W_gate: W_gate is no matrix	0/20
+moe_unnormalized	2	gradient	0		W_gate: W_gate is no matrix	0/20
+moe_unnormalized	5	forward	0		W_gate: W_gate is no matrix	0/20
+moe_unnormalized	5	backward	0		W_gate: W_gate is no matrix	0/20
+moe_unnormalized	5	gradient	0		W_gate: W_gate is no matrix	0/20
+moe_fixed_top	1	forward	0		W_gate: W_gate is not square	0/20
+moe_fixed_top	1	backward	0		W_gate: W_gate is not square	0/20
+moe_fixed_top	1	gradient	0		W_gate: W_gate is not square	0/20
+moe_fixed_top	2	forward	0		W_gate: W_gate is no matrix	0/20
+moe_fixed_top	2	backward	0		W_gate: W_gate is no matrix	0/20
+moe_fixed_top	2	gradient	0		W_gate: W_gate is no matrix	0/20
+moe_fixed_top	5	forward	0		W_gate: W_gate is no matrix	0/20
+moe_fixed_top	5	backward	0		W_gate: W_gate is no matrix	0/20
+moe_fixed_top	5	gradient	0		W_gate: W_gate is no matrix	0/20
@@ -145,36 +145,36 @@
-hourglass	0	forward	0		W_in: W_in is not an input layer	12/12
-hourglass	0	backward	0		W_in: W_in is not an input layer	12/12
-hourglass	0	gradient	0		W_in: W_in is not an input layer	12/12
-hourglass	1	forward	0		tanh(merge): an op after the readout	0/12
-hourglass	1	backward	0		tanh(merge): an op after the readout	0/12
-hourglass	1	gradient	0		tanh(merge): an op after the readout	0/12
-hourglass	2	forward	0		merge: merge is not square	0/12
-hourglass	2	backward	0		merge: merge is not square	0/12
-hourglass	2	gradient	0		merge: merge is not square	0/12
-readout_stack	1	forward	0		a repeated block (stream)	0/14
-readout_stack	1	backward	0		a repeated block (stream)	0/14
-readout_stack	1	gradient	0		a repeated block (stream)	0/14
-readout_stack	2	forward	0		a repeated block (stream)	0/14
-readout_stack	2	backward	0		a repeated block (stream)	0/14
-readout_stack	2	gradient	0		a repeated block (stream)	0/14
-readout_stack	5	forward	0		a repeated block (stream)	1/14
-readout_stack	5	backward	0		a repeated block (stream)	1/14
-readout_stack	5	gradient	0		a repeated block (stream)	1/14
-readout_stack_final_norm	1	forward	0		a repeated block (stream)	0/12
-readout_stack_final_norm	1	backward	0		a repeated block (stream)	0/12
-readout_stack_final_norm	1	gradient	0		a repeated block (stream)	0/12
-readout_stack_final_norm	2	forward	0		a repeated block (stream)	0/12
-readout_stack_final_norm	2	backward	0		a repeated block (stream)	0/12
-readout_stack_final_norm	2	gradient	0		a repeated block (stream)	0/12
-readout_stack_final_norm	5	forward	0		a repeated block (stream)	1/12
-readout_stack_final_norm	5	backward	0		a repeated block (stream)	1/12
-readout_stack_final_norm	5	gradient	0		a repeated block (stream)	1/12
-attnres	1	forward	0		a repeated block (stream)	0/53
-attnres	1	backward	0		a repeated block (stream)	0/53
-attnres	1	gradient	0		a repeated block (stream)	0/53
-post_norm	1	forward	0		a repeated block (stream)	0/20
-post_norm	1	backward	0		a repeated block (stream)	0/20
-post_norm	1	gradient	0		a repeated block (stream)	0/20
-llama-dense	0	forward	0		tok.weight: input tok_ids is no compiled row	0/78
-llama-dense	0	backward	0		tok.weight: input tok_ids is no compiled row	0/78
-llama-dense	0	gradient	0		tok.weight: input tok_ids is no compiled row	0/78
+hourglass	0	forward	0		W_out: a contraction outside the program	12/12
+hourglass	0	backward	0		W_out: a contraction outside the program	12/12
+hourglass	0	gradient	0		W_out: a contraction outside the program	12/12
+hourglass	1	forward	0		W_b: a contraction outside the program	0/12
+hourglass	1	backward	0		W_b: a contraction outside the program	0/12
+hourglass	1	gradient	0		W_b: a contraction outside the program	0/12
+hourglass	2	forward	0		instruction 0: no homogeneous chain for the row's exact gauge	0/12
+hourglass	2	backward	0		the backward row's lift across the LP's feasible set is unproved (its gain bound allows order-one logits, whose seed is correlated with the readout)	0/12
+hourglass	2	gradient	0		no op with a matrix or vector parameter has a certified direct-seed cotangent	0/12
+readout_stack	1	forward	0		W_out: a contraction outside the program	0/14
+readout_stack	1	backward	0		W_out: a contraction outside the program	0/14
+readout_stack	1	gradient	0		W_out: a contraction outside the program	0/14
+readout_stack	2	forward	0		mid.norm: a reduction of a constant	0/14
+readout_stack	2	backward	0		mid.norm: a reduction of a constant	0/14
+readout_stack	2	gradient	0		mid.norm: a reduction of a constant	0/14
+readout_stack	5	forward	0		instruction 0: no homogeneous chain for the row's exact gauge	1/14
+readout_stack	5	backward	0		no homogeneous chain for the row's exact gauge	1/14
+readout_stack	5	gradient	0		no op with a matrix or vector parameter has a certified direct-seed cotangent	1/14
+readout_stack_final_norm	1	forward	0		instruction 1: no input-gauge invariance certificate for a map with a fixed positive floor	0/12
+readout_stack_final_norm	1	backward	0		no input-gauge invariance certificate for a map with a fixed positive floor	0/12
+readout_stack_final_norm	1	gradient	0		no op with a matrix or vector parameter has a certified direct-seed cotangent	0/12
+readout_stack_final_norm	2	forward	0		mid.norm: a reduction of a constant	0/12
+readout_stack_final_norm	2	backward	0		mid.norm: a reduction of a constant	0/12
+readout_stack_final_norm	2	gradient	0		mid.norm: a reduction of a constant	0/12
+readout_stack_final_norm	5	forward	0		instruction 0: no homogeneous chain for the row's exact gauge	1/12
+readout_stack_final_norm	5	backward	0		no input-gauge invariance certificate for a map with a fixed positive floor	1/12
+readout_stack_final_norm	5	gradient	0		no op with a matrix or vector parameter has a certified direct-seed cotangent	1/12
+attnres	1	forward	0		stack: a node outside the program	0/53
+attnres	1	backward	0		stack: a node outside the program	0/53
+attnres	1	gradient	0		stack: a node outside the program	0/53
+post_norm	1	forward	0		instruction 2: no input-gauge invariance certificate for a map with a fixed positive floor	0/20
+post_norm	1	backward	0		no input-gauge invariance certificate for a map with a fixed positive floor	0/20
+post_norm	1	gradient	0		no eligible init output cotangent is tied to its rules' form	0/20
+llama-dense	0	forward	0		view: a node outside the program	0/78
+llama-dense	0	backward	0		view: a node outside the program	0/78
+llama-dense	0	gradient	0		view: a node outside the program	0/78
```

</details>
