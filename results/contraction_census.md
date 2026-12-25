# Contraction census: one contraction law + one degree law as the single interpreter?

Read-only measurement on master `bbf02df8` (2026-12-25). No code changed, nothing run but `wc`/`grep`/AST counts.
Counts are from the files. **(J)** marks a judgement or estimate.

**Prior inputs.** `results/moonshots2/` (lead_B, w01, w02, w10) is in no branch: `results/` is gitignored. This report
therefore builds on the code and on two notes: `docs/research/certified_autop.md` (`origin/cl-research-certified-autop`:
coincidence theorem T1/T2, eps as the lowered step's read) and `docs/research/beat_autop.md`
(`origin/cl-research-beat-autop`). Not re-proposed: max-plus as the only source, float search, numeric proposer.

**Question.** Could ONE contraction transfer law C (a sum over n^E entries; aligned vs independent decided by the core)
plus ONE elementwise degree law D be the single interpreter? It would replace the defn/ shape readers and the
remaining per-op rules while still feeding the exact LP and the certificates.

## 0. The finding that reframes the question

**C already exists, as a rule-language combinator.** `rules.sum_gains(size, how)` (`tensor_engine/rules.py:279-305`)
is AutoP's `max(E + mean, E/2 + s)`, written `max(K − K_eff/2, K/2)`. It is backed by claim `EQUICORRELATED_SUM` and is
more general than AutoP's two-way split, because K_eff can be fractional (β) or a P_eff. The rule language wraps it
four ways:

- `SumGains`, `aligned_gain` and `activation_gain` (`rulelang/__init__.py:310, 461-480`);
- `coherent_split`, which is aligned over the core/provenance-coherent dims and CLT over the rest (`:549`);
- `linear_reduction` (`:555`);
- `trained_common`, which is aligned in training and reads its init verdict otherwise (`:455`).

13 primitive modules call these. The hand rule sets do not hold a different law: each holds an **instantiation**,
meaning which sum, its size, and which `how` and premise apply.

**D also exists as a decision.** `Core/Degree.lean` decides positive homogeneity per slot (`core.degrees`). 19
primitive kinds already have no hand rule: act, add, bias, delta_rule, dropout, gain, lerp, mul, norm, offset,
pointwise, residual, route, scale, step, stop_gradient, stream, stream_map, zero. Their rule sets come from their term
through `exponents.arithmetic/edge` / `rules.declare`.

**So the real question is narrower.** Can the instantiation (size, coherence, premise) be read off a term's `Ein`/`Red`
nodes by one generic visitor, instead of by about 75 shape readers and 26 hand rule sets? That is the part this census
counts.

## 1. Census of per-op rules

### 1a. Primitives (46 kinds, 15,246 lines outside `base.py` 3,645)

Hook surface:

- `Primitive` has 180 hook methods. Primitive classes override them in 4,700 lines.
- Largest override bodies: `defn` 737, `first_step` 710, `limit` 573, `lipschitz` 292, `trace` 268, `init_parity`
  262, `sum_rule` 230, `index_map` 184, `invariance` 144, `dependence` 140.
- Rule-bearing lines (the rule set, `defn` and scaling methods) are about 1,353 of the 15,246 (J, AST split by method
  name). The rest is moment statistics, execution, tracing and builders.

| class | kinds | module lines | members |
|---|---|---|---|
| (a) C and/or D alone | 15 | 2,937 | add, mul, lerp, gain, scale, offset, zero, stop_gradient, stream (D); grouped (C); reshape, unfold, spatial_transform, spatial_pool, rope (index maps, no scale law) |
| (b) C/D plus one named fact | 27 | 9,658 | see the fact table below |
| (c) own rule | 4 | 2,378 | route (top-k count, flip/margin law, exposure), delta_rule (matrix-state memory, erasure β‖k‖² ≤ 2), sinkhorn (iteration-uniform bounds), hyper_residual (mixing products over depth) |

(J) for the class of every row. Module lines are not deletable lines (section 3).

Extra facts for (b), and whether the core decides them today:

| fact | kinds | decided in the core? |
|---|---|---|
| scale invariance (degree 0) + normaliser eps floor | norm | invariance: yes (`Degree`). Eps floor / inverse moments: no (claims + Stated) |
| simplex (rows sum to 1) + visible-key count | softmax, feature_softmax, sink_softmax, pool, depth_read, attend | no core decision (J). The master head commit reads softmax rows as products. Spread is Stated (`SPREAD_*`) |
| mask extent / visible count | keymask, concat (extent share), scan (prefix) | extents: `Reads` and the defn extent algebra, partly. Selection fixedness is Stated |
| saturation / range regime | act, step, pointwise | yes (`Chart`, `ScalarBounds`, `Scalar`) |
| depth count L^-α, depth coherence | residual, stream_map, depth_push, depth_stack | count: `Fold` scope. Trained coherence: Stated (`DEPTH_COHERENCE`) |
| operand independence at init (two activations) | contract, mix, attend, linear (tied) | **Python** (`provenance.py` parity/lineage, `base.independent_operands`). The core only checks it at replay |
| trained alignment of a summed operand | linear, contract, mix, feature_reduce, position_reduce, shortconv, bias, expand | no: Stated (section 4) |
| fresh noise draw law | dropout | dependence (fresh draw): yes. Variance p/q: claim |

### 1b. defn/ (53 modules, 14,831 lines)

- **Dispatch sites:** 1,019 by AST (763 `isinstance` + 256 match patterns, nested included) and 571 by text grep. A
  further 146 sites compare `.fn` or `.how`. The prior "~669" lies between the two counts.
- **Shape readers:** 75 found (J, two methods). The prior figure was about 50.

| class | readers | lines | examples |
|---|---|---|---|
| (a) C or D alone | 13 | 178 | `matrix.contracts/slots`, `rules._contraction`, `laws._ein`, `laws._clt` (needs a constant), `contractions.tap_counts`, `accumulate._entry/_value/product_gain`, `structure._bilinear/_broadcast_source/plain_sum`, `pointwise.carries` |
| (b) plus a fact | 33 | 601 | normalise.parts/applies, structure.core/projection (degree 0: in core); softmax_parts, mixture_axis, init._coindexed (simplex: not in core); selection.parts (k + order: `Selection` decides only injectivity); scan.rank_one (memory/decay: not in core); fold.residual_ports (depth: `Fold`); structure.parameter/_linear/_product/_factor, matrix.window, key_sum.over_keys/score_sizes (geometry: fan sides, windows, lookup, key counts; `ParamUse` covers adjoint support only) |
| (c) stay | 29 | 1,080 | moments/constants (`laws._polynomial/_uneven/_expand/evaluate/matrix`, `init._pool/_mixture/base_value`), `queries.*`, quadrature charts (`regions.cuts/registry_paths`), the worst-case Lipschitz walk (`lipschitz._Walk`, 256), exact first-step coefficients (`linear_step`, 274) |

Modules by role:

| role | lines | modules | under a C/D collapse |
|---|---|---|---|
| plumbing | 4,022 | 19, e.g. term, run, program, layout, diff | survives |
| fact providers | 3,269 | 12, e.g. reads, scalar, constants (entry kinds, not unit constants), bounds, copy, counts | survives |
| constants / other laws | 3,329 | 9: laws, regions, linear_step, lipschitz, queries, init, alternating, retention, rec | survives |
| transfer modules | 4,211 | 13: rules, structure, normalise, scan, fold, selection, pointwise, accumulate, contract_premises, matrix, selected_updates, key_sum, mask | collapse candidates |

Only about 650 lines of the transfer modules (J) are rule-language transfer text: rules 175, matrix 128, scan 122, fold
70, selection 57, normalise 54, key_sum 35, mask 15. The rest is premises, issue text and domain (`applies`) checks.

### 1c. Refusal sites

| place | count | theory, C/D would derive | theory, extra fact | theory, no | reach (not theory) |
|---|---|---|---|---|---|
| frontend.py raises | 543 | ~10: division, reciprocal, pow, add of different features | ~45: matmul patterns, batch reductions, fixed/-inf tables, pad/crop, parameter maps | ~20: data-dependent gather, segment ops, non-normal draws | ~470 |
| fx_rewrites.py | 26 | 4: clamp (saturation) | | | 22 |
| aten_lowering.py | 15 | central site `:417, :429` "has no scalar law": D for homogeneous and registered transcendentals | 2: variance correction (extent) | 1: max over a varying count (order statistic) | rest |
| primitives raises | 85 (theory 53) | 8 (incl. `base.py:2095/2098` "no derived rule applies") | 25: cross-part / gradient correlation, profiles, shared draws, exchangeability, mask law | 20: norm eps / Jensen, score-row covariance, correlated keys, Sinkhorn moments, missing loss kernel | 32 config/shape |
| defn/rules.py `require(False` | 8 | `:470` other coordinatewise fn (D), `:512` sum/mean (C), `:514` Ein arity ≠ 2 (C by iteration) | `:395` other Ein "Gram law" (C + operand independence), `:455` quotient (denominator floor) | `:516` Sel, `:518` Draw, max | |

All counts except the first column are (J), classified by hand from the messages.

Refused models and probes:

- **Community corpus** (`tests/test_community_model_corpus.py:372-426`): 26 models, 5 refused. All 5 are frontend reach
  and none would become a derivation:
  - histc in top-k dispatch (Mixtral, Qwen3-MoE): the index algebra;
  - runtime padding mask (2);
  - LayerDrop control flow.
- **`tests/generality_known_failures.txt`:** 17 probes. About 15 would plausibly derive under C + D (J), with facts:
  - 8 softmax/temperature variants (simplex + denominator floor);
  - 3 Ein score forms (operand independence);
  - mean_abs_norm, powermean4, rms_pool (concentration + nonzero);
  - softsign (D).

  `abs_max` stays refused (order statistic). `cumsum_mixer` needs a recurrence fact. These give exponents only, no
  constants.

## 2. What our rules carry that a max-plus record does not

| carried item | where | can the universal law carry it? |
|---|---|---|
| Unit-scaling constants (quadrature over the input law) | `constants.py`, `gauss_quad`, `defn/regions.py` (certified quadrature, tol 1e-3), `defn/laws.py`, `Core/Gauss`, `Core/Moment` | **Partly.** C can take a constant factor E[uv] (E[φ(Z)²], one Gaussian) from the existing one-variable quadrature: a scalar per Ein node. Grams, coordinate profiles (`laws.Coords`), radial laws (`Iso`), order-statistic energies and signed first-step coefficients (`linear_step`) cannot: `laws` + `linear_step` (1,223 lines) stay |
| Second moments / covariances | `laws` Gram ρ and fluctuations ((κ−1)/n, (1+ρ²)/n), `gaussian_input` covariance moments, softmax `RowLaw`/`ScoreRows`, first_step/predict/limit (~1,470 lines) | **No** as a max-plus record. A moment calculus is a separate evaluator (the w02 direction): an output of the coherence decision, not a law it replaces |
| Stated premises per row | 425 `Stated(` definitions in total, 76 of them alignment/independence. Certificate `Source{premise, site, claim}` (`CertData.lean:104`) | **Yes, if** C emits its `how` as the premise at the node: `coherent` → core proof; `aligned in training` → `ACTIVATION_ALIGNMENT`; and so on. That replaces about 14 per-module alignment premises (contract, mix, shortconv, feature_reduce, depth_push, delta_rule ×4, route, softmax ×2, depth_read, hyper_residual) with one premise per generic site |
| Certificate row kinds | `Why = rule(var, calls) \| require \| bound \| desideratum \| none` (`CertData.lean:37-42`). A `rule` row is a term of a call's replay of the generated rule set (121 claim files in `Rules/Claims/`, `Rules/Gen.lean` 925 lines) | **Yes, structurally.** C becomes one rule-set family (`sum` with size/how fields) and its rows stay `rule` rows. Cost: the Lean replay of a generic sum must read size and coherence from the term, and every claim credited to a per-op forward/backward/change claim must be re-credited to `EQUICORRELATED_SUM` + Degree. A per-op claim survives where it holds a constant or moment |

## 3. Lines

**Deletable by the collapse (J, upper bounds):**

| what | lines |
|---|---|
| primitives: hand rule sets + their scaling methods in (a)/(b) kinds | ≤ ~1,350, realistically 400-700 (the `defn` bodies stay: they are the input) |
| defn/: transfer text ~650 + (a)/(b) reader bodies 779 (overlapping) | ~900-1,100 |
| domain checks (`applies`/`matches`) going with their readers | ~100 |
| per-op Lean claim files for the subsumed forward/backward/change claims | ~40 of 121 files (J); their proofs are re-pointed, not deleted, where a constant hangs on them |
| **total** | **~1,500-2,500** of ~34,000 rule-side lines |

**New code needed (J):**

| what | lines |
|---|---|
| generic `Ein`/`Red` visitor emitting `SumGains(size_from_labels, how_from_decision)` + premise, replacing `rules._contraction`'s four shape branches | 300-500 Python |
| core: `Coherence`/`Slices` extended from "parameter-paired sum" to "two-activation operands with disjoint fresh-draw cones" (`Product.lean` already holds the two-cone case) and made the **source** of `init_coherent` | 300-600 Lean + proofs |
| deleting `provenance.py`'s parity/lineage coherence path (2,630 lines in total; the init-coherence part ~800, J) after that | net minus |
| D: the degree visitor from `core.degrees` exists. What's missing is a transcendental "scale 1 on a certified range" rule, which `Chart`/`ScalarBounds` already decide | ~100 |

**Refusals that would become derivations (J):**

| where | count |
|---|---|
| defn/rules.py | 3 sites (other coordinatewise fn, Ein arity ≠ 2, other Ein given operand independence) |
| aten_lowering | 1 central site (no scalar law, homogeneous part) |
| frontend.py | ~10 raises |
| fx_rewrites.py | 4 clamp sites |
| primitives | ~8 raises |
| generality probes | ~15 of 17 |
| community corpus | 0 of 5 |

## 4. Where aligned vs independent needs information the core lacks

1. **Init coherence is not decided by the core today.**
   - `init_coherent` is derived by `provenance.coherent_reads` (`provenance.py:1248`), Python parity/lineage algebra.
   - `Core/Coherence.decide` (29 lines; `cltAt` needs a parameter axis on every summed coordinate, or slice facts) runs
     only in certificate replay (`CertData.lean:395, 428`).
   - So "decided by the core's draw-independence analysis" would first need the core to be the source. That is a
     verified-core single-source gap in its own right, independent of AutoP.
   - Also, "not CLT" is not a proof of LLN: the aligned side comes from Python parity or from premises.
2. **Trained updates (ΔW against the inputs it acts on).**
   - No core decision exists. Every coherence decider is at init.
   - `Structure` classifies update structure from the optimizer descriptor, not from whether a read input is related to
     the update's input side.
   - The relation is Stated: `UPDATE_INPUT_ALIGNMENT` (`assumptions.py:1764`), `ACTIVATION_ALIGNMENT` (:746),
     `BACKWARD_ALIGNMENT` (:956), `VALUE_CHANGE_COHERENCE` (:754), `TRAINED_RANDOM_BACKWARD_INDEPENDENCE` (:837),
     `UNBUILT_CHANGE_INDEPENDENCE` (:787), the gradient-independence family (:991, :998, :1149), `non_lazy`.
   - **C must state here, never decide.** This is the CLAUDE.md position ("alignment is a stated assumption") and what
     AutoP silently assumes ("increments as one term").
3. **Weight tying.**
   - The core's `Dependence` refuses freshness when a use's input depends on the draw (`Dependence.lean:64-83`). That
     yields "no CLT", not "aligned".
   - The LLN reading of a tied readout on a stream holding its own columns comes from provenance parity.
   - Netsor refuses a matrix drawn twice (`netsor.py:106-142`).
   - C would refuse or state at tied reads until the core's slice facts carry "same draw, same coordinates", which is
     an LLN proof.
4. **Attention over keys.**
   - Softmax weights and values are not independent draws.
   - Init: `Overlap.averages` covers one recognised score/value Gram shape. The parameter-free `contract(q, k)` gets
     CLT only via slice facts.
   - Trained: query/key alignment and value independence are Stated (`VALUE_INDEPENDENCE`, `SPREAD_ATTENTION`,
     `SCORE_ROWS`, `QUERY_CORRELATION_UNCONFIRMED`).
   - C plus the simplex fact gives the exponent of Σp·v. The row-law constants and covariances (`softmax.RowLaw`,
     `contract` score-row covariance: 4 "no" refusals) stay outside.
5. **Recurrences and depth.**
   - Repeated blocks are streams with fresh copies (`Dependence`). Trained depth coherence is Stated.
   - `Rec` is read only via `scan.rank_one`. Memory and decay are not core facts.
   - C applies to each increment, but the count of coherent increments (memory) is a separate fact. This is where
     delta_rule and hyper_residual stay (c).
6. **Data / position independence.**
   - `INDEPENDENT_POSITIONS`, `INDEPENDENT_TOKENS`, `INDEPENDENT_DATA` are premises on the input law.
   - Beat-AutoP row B is exactly where AutoP decides this wrongly and silently. C must state it.

## 5. Recommendation: **go in stages, narrowly. No-go on "the single interpreter".**

**Why not the single interpreter.**

- C and D already exist. A collapse deletes the instantiation layer (~1.5-2.5k lines, J), not the knowledge.
- The bulk of per-op code is not exponent law, and stays:
  - constants, moments, first-step coefficients and Lipschitz walks: about 4,500 lines;
  - four genuinely own-rule kinds: 2,378 lines;
  - plumbing.
- The decisive alignment information is either Stated by design (trained alignment, data independence) or decided in
  Python rather than the core (init coherence). An interpreter "decided by the core" would refuse more than today until
  the core is extended.

**Worth doing, as single-source and calculus-first work:**

**Stage 1: init coherence from the core, one generic contraction transfer.**

- Make `Core/Coherence` (extended with `Product.lean`'s two-cone case) the source of `init_coherent`, replacing
  `provenance.coherent_at_init`.
- Replace `rules._contraction`'s matrix, key_sum and mix branches and its "Gram law" refusal with one `Ein` visitor:
  - size from the summed labels;
  - `how` from the core verdict at init, and from the named Stated premise in training;
  - emits `SumGains`/`coherent_split` and its premise into the existing rule-set and certificate path.
- Scope: `linear`, `grouped`, `contract`, `mix`, `feature_reduce`, `position_reduce` and the defn readers
  `matrix.contracts/slots`, `key_sum.over_keys`, `laws._ein`. Delete those readers and the per-kind forward/change
  claims they subsume in the same change.
- **Kill conditions (any one):**
  - (i) any derivation-golden coefficient changes, or any currently certified coefficient becomes uncertified, on the
    release models and the grid;
  - (ii) the core verdict disagrees with `provenance.coherent_at_init` on any grid graph in a way that the provenance
    path proves is LLN (that means the core needs an LLN proof it lacks; stop and scope that first);
  - (iii) the visitor needs a new per-shape reader or a base-class hook;
  - (iv) net lines don't go down.
- Size (J): ~600-1,100 lines added (half Lean), ~1,000-1,500 removed (provenance coherence path included).

**Stage 2 (only if stage 1 passes): the D rule at the aten `no scalar law` site and `defn/rules.py:470`.**

- Homogeneous coordinatewise maps by `core.degrees`, and transcendentals on a `Chart`-certified range as scale 1, with
  a quadrature constant where unit scaling asks for one.
- Target: the ~15 generality probes and ~20 frontend/fx sites above.
- Kill if a probe derives without a certified row, or needs a fact other than degree, range or nonzero-denominator.

**Not staged:**

- Simplex, mask-extent and memory facts as core decisions. Each is its own small core fact, worth doing only when a
  refusal asks for it.
- Moments and constants: the w02 moment evaluator, a separate track.
- route, delta_rule, sinkhorn, hyper_residual: these stay (c).
