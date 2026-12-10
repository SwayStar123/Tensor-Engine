# Audit: structural and execution hooks (G1-G4), what an index-structured decomposition could derive (2026-12-10)

Read-only; nothing run. "(inf)" = inference. Paths are under `tensor_engine/` unless noted.

**How counts were measured.** awk over `primitives/*.py` minus `base.py` and `__init__.py`: a hook's lines run from its
`    def name(` to the next `    @`, `    def`, `class` or top-level line, so docstrings, comments and blank lines count. "Kinds" =
modules defining it. The totals reproduce census.md (run 331, predict 321, limit 636-643, lipschitz 451). Class splits
(a) index structure alone, (b) instruction-level bounds of scalar functions, (c) the torch execution or a mirror of it,
(d) op-specific knowledge or a stated assumption are by reading the bodies of the 12 named kinds plus size-bucket sampling
of the rest (inf, about +-15%). Only counts per hook are exact. (Script: scratchpad `aud_structure/m.awk`.)

## 0. Verdict
1. Class split of the 5,241 lines audited (a / b / c / d): G1 1,560 = 920 / 244 / 194 / 202; G2 529 = 246 / 0 / 0 / 283;
   G3 465 = 59 / 233 / 25 / 148; G4 2,687 = 607 / 217 / 761 / 1,102 (inf).
2. G1 and the "which sum / which axis" half of G2 are index structure: derivable from einsum labels with no new maths.
   G3's floors, `hidden_after` and divisor tests follow from evaluating a scalar function at {0, -inf, finite, range},
   which a decomposition with symbolic scalar functions gives. The coherence gains, tails, premises and the recurrence /
   routing / sink Lipschitz calculus are per-op knowledge (d) and stay.
3. In G4 the torch reference is not derived: it is the source. `run` (class c, 331 lines) would collapse into it;
   `limit` already mostly derives from `run` by autodiff (18 kinds call `model.fn(op)`, `tp/program.py:880`).
   `predict` is a genuine second hand-written decomposition (section 5).
4. Soundness: the key-restriction hooks (G3) feed coefficient-path decisions but have no `soundness.py` probe and no
   verified-core decider; of the audited hooks the probed ones are index_map, local_along, entry_floor/ceiling,
   forward_zero/backward_zero/changes (`soundness.py:1095-1102`, 34 facts). Lipschitz is checked by `tests/test_lipschitz.py`.

## 1. G1 Lipschitz / layout (1,560 lines)

Shared: `lipschitz.py` 799, `lipschitz_growth.py` 423, `index_maps.py` 680, `physical_layout.py` 112. `lipschitz.py:1-39`: a
diagnostic certificate (composed over the unrolled graph), not on the coefficient path (inf: it is imported by min_width /
validate, not by `solve`; grep). `index_maps.py:9-14`: the transfer of reads runs in the verified core
(`Core/Reads.lean`), so `index_map` is the *input* of a verified decider.

| hook (base.py) | contract | consumers | kinds / lines | a/b/c/d | role |
|---|---|---|---|---|---|
| `axis_links` :956 | which axes (input feature, output, param side, attr) index one coordinate space, positionally | `tp/spaces`, `provenance`, `solve`, `rules`, `roles` (grep) | 44 / 509 | 455/0/24/30 | feeds init coherence and the TP spaces; wrong = unsound (inf); default raises per kind |
| `index_map` :493 | per input how an output entry reads positions and features (`Map` kinds identity / prefix / all / window / gather / pick / slice) | `index_maps` (core Reads), `soundness` | 43 / 218 | 180/0/0/38 | soundness-critical: too small a read set = unsound, default `unknown` = top |
| `local_along` :499 | input coordinate reaches only same-coordinate outputs at one position or a fixed window | `soundness`, `measurable` | 18 / 102 | 85/0/0/17 | wrong True = unsound; None conservative |
| `lipschitz` :1430 | `OpBound`: norms read, per-input constants, output magnitude | `lipschitz.certify` | 43 / 451 | 90/244/0/117 | wrong = unsound certificate; `no_rule` conservative |
| `lipschitz_layouts` :1453 | bound holds on any executed feature axes | `lipschitz.layout_of` | 21 / 63 | 63/0/0/0 | conservative default False |
| `weight_norm` :1437 | the param's norm (default from `ParamNorm`) | `lipschitz` | 1 / 6 | 6/0/0/0 | diagnostic |
| `normalised_rms` :1443 | RMS of every normalised group, for the premise floor | `lipschitz.measured_floors` | 3 / 15 | 0/0/15/0 | diagnostic; mirrors the norm statistic |
| `spread_heads` :1448 | operand -> head dims of the `spread` premise | `lipschitz` | 2 / 8 | 8/0/0/0 | diagnostic |
| `output_layout` :475 | verified physical output axes (executed torch layout) | `graph` | 13 / 158 | 28/0/130/0 | conservative None |
| `layout_map` :483 | output physical layout from input's | `lipschitz.layout_of` | 3 / 30 | 5/0/25/0 | conservative None |
| **G1 total** | | | 1,560 | 920/244/194/202 | |

Reading the bodies:
- `axis_links` is `same_axes(op,[0])` plus param links in 35 of 44 modules (grep `same_axes`); the long ones are
  attribute-driven slot role maps (delta_rule.py:529-541 slots q/k/v/beta/decay; pool.py:128; hyper_residual.py:116) and
  reshape (169-199, 30 lines, "from the executed index map (`run`)": class c, derived by reading the executed layout).
- `index_map`: 28 of 43 bodies are at most 4 raw lines (`position_wise(op)`, `Map(...)`): exactly `Li(P)` data. The
  lattice values ("top", "regroup", `("window", True)`, reshape.py:233-258) are conventions the core reads.
- `lipschitz`: b = scalar-function / norm algebra (act.py, linear.py:524-539 `k*|W|*|x|`, contract.py:277-285
  Cauchy-Schwarz, norm.py:611-626 floor premise `normaliser`). a = layout kinds (concat.py:298-321, reshape.py:530-549:
  RMS scales by sqrt(touched n_in/n_out), a pure index-map count). d = attend.py:242-252 (keys_l1 mass argument),
  delta_rule.py:767-795 (a 28-line operator-norm recurrence bound with `G = sum rho^i`), depth_read, route, pool,
  sinkhorn, hyper_residual: no instruction-level shortcut.
- `output_layout` / `layout_map` exist because the frontend sees the executed torch layout (`physical_layout`), an artifact
  of the torch reference (c). A decomposition whose reference is the torch function gets it by running the reference on
  axis-tagged shapes (probe, refutation-grade only) or by a declared signature.
- `lipschitz_layouts` (21 kinds, 63 lines, all `return True`) restates `elementwise` / `layout_preserving`
  (base.py:458,462) once more.

## 2. G2 accumulation counts / positions (529 lines)

Shared: `counts.py` 280, `effective_positions.py` 766 (P_eff numerics, `bdtrc`, Chebyshev tables), `crossover.py` 651.
`sum_rule` is read only by `precision/accumulation.py:71` (rounding of low-precision accumulators): a diagnostic.
`forward_sums` also feeds `feature_softmax.joint_growth` refusals (base.py:1621-1626, feature_softmax.py:306-317).

| hook | contract | consumers | kinds / lines | a/b/c/d | role |
|---|---|---|---|---|---|
| `forward_sums` :1052 | per-output-entry sums: (what, length, bounded) | `forward_accumulation`, `joint_growth` | 25 / 110 | 100/0/0/10 | refusal on undeclared (`undeclared`); mild coefficient role |
| `sum_rule` :1356 (`accumulations` :1340 is base-only) | `Accumulation(what, count, gain, stated, forward)` for forward, backward, weight gradient | `precision` | 22 / 322 | 100/0/0/222 | diagnostic |
| `base_counts` :576 | `BaseCount(name, expr, base value)` for crossover location | `solve`, `finite_width`, `effective_positions` | 4 / 51 | 35/0/0/16 | missing count = crossover "unlocated" (conservative) |
| `update_fan_in` :583 | the one `fan_in` base count | `finite_width` | 1 (+default) / 5 | 5/0/0/0 | conservative |
| `positions_law` :590 | P_eff law of the sign read | `finite_width` | 1 / 15 | 0/0/0/15 | P_eff wrong = coefficient-adjacent (sign-read crossover) |
| `gradient_positions` :1351, `refreshed_positions` :852 | the weight gradient's P_eff; attrs after coherent-prefix removal | `solve` | 2 / 6, 1 / 17 | 3/0/0/20 | coefficient-adjacent (`USE_EFFECTIVE_POSITIONS` stated) |
| `count_dims` :1045 | counts averaged or summed | `rules`, `graph`, `provenance`, `assumptions` | 1 / 3 | 3/0/0/0 | decides init-coherence reads |
| **G2 total** | | | 529 | 246/0/0/283 | |

Reading the bodies:
- Counts are read from labels already: `semantics.quantity(FEATURES|TAPS|SIZE, op)` (depth_read.py:100-110, shortconv.py:111,
  norm.py:357-362); linear's `forward_sums` (linear.py:460-462), `sum_rule` forward line (:464-492) and `base_counts` (:494-520)
  all re-derive the same fan-in via `read_fans` (F4). Class (a) = the length of each ForwardSum and each base value.
- The gains are class (d): aligned vs CLT vs trained (`TRAINED_GAIN_READING`, `ALIGNED_MEMBERS`, norm.py:363-383
  "mean square aligned, LayerNorm mean uncorrelated"), claim-named. They are statements about the data, not index facts.
- `base_counts` is defined for 4 of 44 kinds (linear, depth_read, route, shortconv); contract, softmax, attend, delta_rule,
  mix, pool sum over growing axes with no base count (F3). `positions_law` and `update_fan_in` have one override each
  (depth_read.py:100-116, 90).

## 3. G3 key restrictions, eps / floor (465 lines)

Shared: `overlap.py` 150, `crossover.py` 651. The walk `visible_keys(t)` is `base.py:2401-2424` (Python, memoised, inputs first).
Not in the verified core: `Core/Linear.lean:151` lists `hidden_diagonal` among facts "decided by Python"; Core has no key
lattice (grep `hidden|visible` in `Core/*.lean`).

| hook | contract | consumers | kinds / lines | a/b/c/d | role |
|---|---|---|---|---|---|
| `visible_keys` :1136 | `KeyRestriction(pairs, hidden, why, empty)` of a pairwise output | `Graph.softmax`, `attend`, keymask readers | 5 / 38 | 25/0/0/13 | unsound if over-restricted; None / `why` conservative |
| `pair_restriction` :1114, `visible_key_extent` :1118 | a mask's own pairs; finite visible-key cap | same | 1 / 8 | 8/0/0/0 | the mask pattern itself |
| `hidden_after` :1127 | what the op does to entries held at `ZERO` or `MASKED(-inf)`: KEPT / RELEASED / None | the default `visible_keys` | 13 / 61 | 0/55/0/6 | wrong KEPT = unsound counts; default None conservative |
| `key_inputs` :1098, `pairwise_key_inputs` :1104, `key_consumed` :1109 | which inputs keep / lose the key axis | layout readers | 5+1+2 / 26 | 26/0/0/0 | conservative defaults |
| `entry_floor` :977, `entry_ceiling` :983 | POSITIVE / NONNEGATIVE floor; NONPOSITIVE ceiling at every size and step | `assumptions`, `activations`, probed | 10 / 56, 6 / 29 | 0/85/0/0 | wrong POSITIVE = unsound (divisor nonzero, lower bounds) |
| `entry_tail` :969 | sub-Gaussian / bounded / `NORMALISED` tail law per entry | `assumptions.subgaussian_input`, `frontend` | 11 / 130 | 0/50/0/80 | wrong = unsound (growing-sum premise) |
| `floored` :618, `divisor_nonzero` :1306, `eps_dominated` :1313, `renormalises_output` :622 | divisor bounded below; nonzero from zero flags or executed values; eps sets a zero input; output is c x / sqrt(m+eps) | `onset`, `claims/attainment`, `roles`, `tp/limits` | 1, 5, 2, 2 / 5, 60, 8, 8 | 0/43/25/13 | default False / not proven = conservative |
| `eps_refused` (route.py:491, a `@staticmethod` of `route`, not a base hook), `declared_regime_reads` :516, `regime_reads` :529 (base-only) | refusal of an unread eps branch; diagnostic reads | `upstream_stated`, `solve` | 1+1 / 24+12 | 0/0/0/36 | diagnostic / refusal |
| **G3 total** | | | 465 | 59/233/25/148 | |

Reading the bodies:
- `hidden_after` is a table of scalar-function facts at 0 and -inf: add "-inf + finite = -inf" (add.py:95), act
  `phi(0)=0` (act.py:431), scale needs a positive finite factor for MASKED (scale.py:127-134), gain / mul / dropout 0*y=0
  (gain.py:135, mul.py:117, dropout.py:126), offset (offset.py:98-105). Each is `f(-inf, finite...)` and `f(0, finite...)`
  evaluated on the instruction's scalar function: class (b). The base contract assumes "finite activations and
  parameters" (base.py:1131-1132), which no check tests.
- `entry_floor` / `entry_ceiling` are range analysis of the scalar function (act.py:352-361 via the `ACTIVATIONS` table;
  mul.py:59-76 sign / even-power; feature_reduce.py:192-209): (b). `entry_tail` is partly (b) (bounded entries,
  `|phi| <= a + b|x|`) and mostly (d): linear.py:306-325 is a 19-line subgaussian argument (Gaussian W, bounded x,
  tied W excluded, product of three Gaussians excluded).
- `divisor_nonzero`: softmax, feature_softmax, pool = "not all logits -inf" (b); norm's step path (norm.py:427-448)
  mirrors torch's mean kernel ("assuming a two-pass or Welford kernel", norm.py:429-430): class c, fragile.
- Mask patterns: keymask counts (keymask.py:278-290) and softmax's `PairCounts` (softmax.py:146-148) are the mask
  predicate's cardinalities: (a) if a mask is an index predicate in the decomposition.

## 4. G4 execution / predict / init / trace / conformance / premises (2,687 lines)

Shared: `torch_ops.py` 636 (41 functions), `frontend.py` 10,287, `fx_ops.py` 266, `fx_rewrites.py` 835, `torch_bridge.py` 283,
`codegen.py` 173, `netsor.py` 142, `soundness.py` 1,109, `validate.py` 6,587.

| hook | contract | consumers | kinds / lines | a/b/c/d | role |
|---|---|---|---|---|---|
| `run` :1367 | the executed output | `GraphModel`, `tp.program.fn`, `soundness` | 44 / 331 | 0/0/331/0 | the semantics every probe tests against |
| `predict` :1371 | init (RMS, rho) from the inputs' | `torch_model.py:352`, `step_constants.py:1809`, `own_rows.py:80` | 43 / 321 | 0/140/0/181 | coefficient path: unit-scaling op constants and first-step `y` |
| `init`, `base_gain` | param at init (default `draw`) | `GraphModel` | 5 / 28 | 0/0/0/28 | constant starts only |
| `traced` :1466, `trace` :1472 | engine-defined torch fns kept as fx nodes; fx node -> `Graph` op | `frontend.call_function` (frontend.py:7041-7054) | 16 / 54 + 343 | 80/0/280/37 | refusal on mismatch (conservative) |
| `conformance_case` :1479 | `ConformanceCase(graph builder, allowance, axes, optimizers, kwargs, deviations, misses)` (`validate.py:562-575`) | `tests/test_conformance*` | 24 / 247 | 0/0/0/247 | test data |
| `limit` :1397 | the op as a TP tape node | `tp.program` | 43 / 636 | 150/0/150/336 | validation, not on the coefficient path |
| `netsor` :1460 | `MatMul` / `Nonlin` / `Combine` instruction or `Outside(why)` | `min_width`, `gaussian_input` | 7 / 47 | 30/0/0/17 | diagnostic width theorem |
| `forward_zero` :1159, `backward_zero` :1296, `changes` :1301, `forward_value` :1163 | structural zero / change propagation | `onset`, `solve`, `soundness`, `input_set`, `tp/compare` | 42 / 131, 42 / 139, 42 / 146, 2 / 17 | 300/77/0/56 (zero trio + value) | wrong "zero" = unsound (probed) |
| `own_stated` :554, `upstream_stated` :661, `post_solve_premises` :672, `certificates` :563, `param_stated` :657 | the premises a result rests on | `Derivation.stated`, `solve` | 20+5+4+2+1 / 247 | 47/0/0/200 | wrong omission = a silent premise (unsound disclosure) |
| **G4 total** | | | 2,687 | 607/217/761/1,102 (limit counted 150 a, 150 c, 336 d) | |


Findings per hook:
- `run`: 16 kinds delegate to `torch_ops` (119 raw lines of calls); 27 of 44 bodies are at most 4 lines. The only large ones:
  reshape.py:550-605 (56), spatial_transform (21), residual (17). `torch_ops.py:1-10` states the intent that differential
  tests run the same functions as Lean: it is already the reference. The frontend verifies graph-equals-model
  (CLAUDE.md), so `run` must mirror what the user's torch does.
- `predict` (section 5) is hand-written per kind except act, which calls `constants.act_rms` (Gaussian quadrature over the
  `ACTIVATIONS` entry, `constants.py:114`), i.e. derived from the same scalar function `run` executes.
- `trace` per op does: axis-role validation (`[a.role for a in x.axes[:2]] == ["batch","pos"]`, shortconv.py:252-253;
  delta_rule.py:941-945), reading literals from the fx node (`builder.literal`), creating new `Dim`s from observed shapes
  across builds (`builder.dim`), recording parameters (`record_param`), and calling the `Graph` builder. The roles check is
  class a (a labeled signature gives it); literal / param / dim plumbing is class c (the shape of the torch call).
  Crucially these 16 hooks only cover kinds whose torch function the engine defines (`short_conv`, `delta_rule`, `keymask`,
  ...). Torch-native ops (linear, softmax, norm, SDPA, pooling, reshape) are matched by hand in `frontend.py` (10,287 lines;
  95 `.kind ==` / `.kind in` comparisons, grep; if-chain `call_function` frontend.py:7041-7140: activations, pools, unfold,
  detach, neg, pow, lerp, group_norm, rms/layer_norm...). A decomposition DSL could generate the engine-function `trace`
  (signature + labels) and a table torch-function -> decomposition for torch-native ops, but the layout / broadcast / shape
  inference in `frontend.py` (mostly not per-kind) is untouched.
- `conformance_case`: a `() -> Graph` builder (8 modules define `conformance_graph`, 123 raw lines not counted above), `allowance`
  (SMALL_SIZES = 0.25, `validate.py:186`; "a stated margin ... not derived", :591-594), base sizes, ratios, seeds, `deviations`,
  `misses` (`validate.py:562-575`). The graph (the op between two linears along width, shortconv.py:278) could be generated from
  labels (~70%); the expected quantities are already enumerated from the graph (:582-587); allowance / deviations / misses stay
  hand data. Only 24 of 44 kinds define one (the rest: model_zoo graphs, inf).
- `forward_zero` / `backward_zero` / `changes`: linear `z[0] or pz`, `[bool(pz)], z[0]`, `(dp and not z1[0]) or (not pz0 and
  d[0])` (linear.py:400-409). Sparsity of a multilinear expression: derivable (a); norm adds `divisor_nonzero` and
  `_centred_single` (norm.py:449-468): (b) + (d). The existing probes (`soundness.py:836-969`) already test these against
  autograd of `run`.
- Premises: `own_stated` (linear.py:282-294) builds from structural conditions (`zero_at_init`, `_selects`, `common_part`,
  `span_rank`) a list of named assumptions; the conditions are (a), the claim-to-premise attachment is (d) data. Each
  `rule_set.claims()` already lists claims (rulelang), so attachment by instruction type is plausible (inf, ~40%).

## 5. The 4-way comparison: linear, norm, softmax

| | `run` | `predict` | `limit` | `netsor` |
|---|---|---|---|---|
| linear | linear.py:720-732: conv / embedding / plain dispatch to `torch_ops.linear` | :555-559 `weight_std * x * sqrt(fan_in) * factor`, rho kept | :578-582 `_product` + `tape.scale` | :738-750 `MatMul(std, fan_in)` after a 6-clause refusal list |
| norm | :634 -> `_normalise` | :648-668 hand `sqrt(ms/(ms+eps))`, clamp branch, centred ms claim, gain product | :818-875, 58 lines: `model.smooth(normalise)` = autodiff of `run` + `radial` closed form + degeneracy / tail guards | none (`Outside`) |
| softmax | :206 `softmax(x, mask)` | :209-213 stores scores' RMS and mask in `ctx.notes`, returns NaN (no moment) | :225-241 `model.smooth(fn)` with `masked_fill(-inf)` for key masks | none |

The same fact is stated in several places, but it is not the same computation four times:
- `run` is the only executable semantics. `limit` is **derived from it** for 18 kinds (`model.fn(op)`, `tp/program.py:880-887`,
  `symmetry` probes homogeneity and oddness of the result, `program.py:170-180`); the hand part is mask / layout /
  degeneracy handling. So `limit` is already half of the single-source story.
- `predict` is a separate hand transfer function for the same op. Linear's `sigma*sqrt(fan_in)*x` is also `MatMul.std` /
  `fan_in` in netsor and the particle product in `limit`; norm's attenuation is re-derived in `predict` rather than computed
  from `_normalise`. Softmax's moment propagation is not in `softmax.predict` at all: it lives in `attend.predict`
  (attend.py:266-268 -> `attend_out`, attend.py:439-445, `RowLaw` / `softmax_moments.py`). So yes: `predict` is a second
  hand-written decomposition (moments with rho), 321 lines, beside the exponent rule sets and the TP tape.
- `netsor` is a third, declarative one, 47 lines for 7 kinds, with the refusal list that says which variants are outside.
- For linear the contraction is also declared in `axis_links` :624, `forward_sums` :460, `sum_rule` :464, `base_counts`
  :494, `lipschitz` :524, `local_along` :279, `index_map` :254, `weight_norm`'s `ParamNorm`: 9 declarations of one
  `W x` (counts: awk starts above, lines 14, 4, 30, 27, 16, 3, 5): the strongest duplication argument for a labeled source.

## 6. Candidate findings (bugs, inconsistencies, duplication)

F1 **Key restrictions are unprobed.** `hidden_after`, `visible_keys`, `pair_restriction`, `visible_key_extent`,
`key_inputs`, `key_consumed` are absent from `CHECKS` (`soundness.py:1095-1102`; grep finds no `hidden_after` in
`soundness.py`) and have no core decider (`Core/Linear.lean:151`). 13 kinds hand-assert -inf / 0 behaviour under an
unchecked "finite activations" assumption (base.py:1131-1132). A direct probe (evaluate `run` with scores at 0, -inf, finite)
would refute a wrong KEPT; a derived rule would not need it. Tests exist only for chosen cases (`tests/test_compression.py:582,898,1016`).
F2 **dtype-blind eps floor in the no-step path (inf).** `norm.divisor_nonzero(op, z)` with `step=None` returns `self.floored(op)`
(norm.py:432-433), and `floored` is `default_eps or eps != 0` with eps defaulting to 1e-12 when absent (norm.py:507-510);
only the step path checks that eps survives the executed dtype (norm.py:434-436). `forward_zero` / `backward_zero` /
`changes` call it without a step (norm.py:450,455,462) so an explicit eps = 1e-12 in fp16 (underflows to 0) reads as floored in
the zero analysis (inf: depends on whether `onset` ever runs at a dtype where it underflows). Route repeats the pattern
(route.py:650-663).
F3 **`base_counts` is 4 of 44 kinds**, base.py:576-581 "no base count leaves a crossover's base value unknown"; contract,
softmax, attend, delta_rule, mix, pool sum over growing axes with no base count. A label-derived count would be defined
everywhere.
F4 **One contraction, nine declarations** (section 5), `read_fans` called from three hooks in linear.py (460, 464, 494);
`_selects(op)` appears 15 times in linear.py, `couples_slots(op)` 8 times in norm.py. Drift risk; no test ties them.
F5 **`norm.predict` duplicates `_normalise`'s arithmetic** (norm.py:648-668 vs :634), including the clamp branch; `normalised_rms`
(:628-633) and `divisor_nonzero` (:437-446) re-implement the per-statistic mean three more times. The conformance run catches
drift only at its statistical allowance.
F7 **A fixed-seed numeric probe decides the TP tape node's class**: `tp/program.py:170-180` `symmetry()` uses
`torch.randn` with seed 0 and `allclose(rtol=1e-9)` to decide homogeneity degree and oddness of every `smooth` map. Not the
coefficient path (inf: tp is validation), but a numeric probe where the instruction's scalar function gives the answer
exactly; a one-sided failure (a function odd except at a measure-zero set) is possible in principle.
F8 **Frontend knowledge outside the primitives.** `frontend.py` has 95 `.kind ==` / `.kind in` comparisons and a 100+ line
`call_function` if-chain, against "knowledge lives only in per-primitive rules" (CLAUDE.md design principles); only 16 kinds
use `trace`. The per-op line count of "trace" in the census (398) understates the frontend's per-op knowledge.

## 7. Derivable fraction from an index-structured decomposition plus the torch reference

Scoring: (a) fully; (b) with symbolic scalar functions evaluated exactly (range, 0, -inf); (c) only if the torch reference is the source.

| group | lines | derivable (a) | + (b) | + (c) as reference | residual (d) | calibrated estimate |
|---|---|---|---|---|---|---|
| G1 Lipschitz / layout | 1,560 | 59% | 75% | 87% | 13% | **60-70%** derived: the layout (c) half needs reference introspection, grade refutation only; keep the lipschitz hand rules for recurrences, routing, softmax l1 |
| G2 counts / positions | 529 | 47% | 47% | 47% | 53% | **40-45%**: lengths and base values, not gains / coherence / P_eff |
| G3 key restrictions, eps / floor | 465 | 13% | 63% | 68% | 32% | **50-60%**: `hidden_after`, floors, ceilings, divisor tests, mask counts; tails (80 lines) and eps refusals stay |
| G4 execution etc. | 2,687 | 23% | 31% | 59% | 41% | **~35%** removed as lines: `run` is the reference (not saved), `trace` / `limit` boilerplate and the zero trio shrink, `predict` partly (act only today), conformance graph, premises attachment ~40%; d stays: delta_rule / route / keymask `limit`, `predict` of attend / depth, allowances |

Caveats: labels give counts and links, never coherence or alignment (G2 gains, `own_stated`: data-law statements, kept explicit).
- Derived does not mean verified. G1-G3 hooks are soundness-critical decisions (`hidden_after`, floors, `index_map`,
  `local_along`); a derived rule must be a decider written once in Lean core (as `Reads`, `Support`) with a checker, or the
  decomposition must be validated by the existing probes (`soundness.py`) against `run`, which only refutes. The existing
  `Core/Support.lean` IR (gen, const, num, lin, mul, bil, odd, even, map, wrap; lines 4-27) is a precedent for an instruction
  set with a verified decider.
