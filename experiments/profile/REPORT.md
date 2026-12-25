# Where verification time goes (master bbf02df)

**Answer: no C/C++ library.** The large costs are repeated work and list lookups, not Python's speed.

- Derivations are about 90% pure Python, and about 40–50% of that is recomputation a cache removes (measured).
- Certificate emit on a replica runs outside the term memo and costs hours.
- The Lean checker indexes linked lists. Changing three lookups makes replay 5× faster.
- About half of the 15 slowest units' time is the same Lean quadratures, missing from `quad_table.json`.

## Method

4-core, 16 GB cloud VM; py-spy `--native --idle` at 20–50 Hz; `analyze.py` charges a sample to its innermost
identifying frame. "measured" below is a timed run; "estimate" is arithmetic on profile shares. Timings are inflated
where jobs ran side by side (Kimi/Adam shard: 132 s alone, 180–270 s loaded). "other engine" includes the engine's
torch executor (`torch_ops`, `validate`, `calculus`), so it holds real torch compute.

## 1. Release derivations (golden shards, Adam)

`replica_deepseek_v41_adam` 860 s, `replica_kimi_k3_adam` 132 s (unprofiled; both match their goldens).

| % of wall | DeepSeek-V4.1 | Kimi-K3 |
|---|---|---|
| rule evaluation (defn / rulelang / primitives) | 68 | 45 |
| other engine modules | 11 | 11 |
| exponent algebra | 5 | 8 |
| solve.py itself | 4 | 6 |
| LP: HiGHS (already C++) | 5 | 10 |
| LP: exact rational (lp.py) | 2 | 3 |
| frontend trace | 2 | 9 |
| verified core | 2 | 4 |
| torch | 0 | 0 |
| (any frame in `fractions.py`) | 2 | 2 |

Top 20 by self time (innermost Python frame, seconds; native children are included):

| # | DeepSeek (976 s sampled) | s | Kimi (198 s sampled) | s |
|---|---|---|---|---|
| 1 | term._walk | 71 | lp.highs_status (HiGHS) | 17 |
| 2 | lp.highs_status (HiGHS) | 43 | term._walk | 8 |
| 3 | term.co | 39 | torch OpOverload call | 7 |
| 4 | scalar._list | 26 | core.request | 5 |
| 5 | scalar._encode | 25 | scalar._encode | 5 |
| 6 | term.children | 24 | scalar._list | 5 |
| 7 | term.bind_axes | 17 | term.co | 4 |
| 8 | term.feature | 16 | torch backward | 4 |
| 9 | memo fact lookup | 15 | scalar._encode.axis | 3 |
| 10 | memo.term_for | 15 | term.children | 3 |
| 11 | linear.MatrixUse.defn | 15 | memo fact lookup | 3 |
| 12 | scalar._encode.axis | 13 | scalar._encode.instruction | 3 |
| 13 | reshape._reshape | 13 | linear.MatrixUse.defn | 2 |
| 14 | norm._labels | 12 | exponents cached hash | 2 |
| 15 | scalar._encode.instruction | 11 | exponents._positive_ray | 2 |
| 16 | exponents cached hash | 10 | scalar._encode genexpr | 2 |
| 17 | torch OpOverload call | 10 | solve._lexicographic_solve | 2 |
| 18 | dataclasses.replace | 10 | term.feature | 2 |
| 19 | scalar._encode genexpr | 10 | memo.term_for | 2 |
| 20 | term.positions | 9 | norm._labels | 2 |

Inclusive, DeepSeek: `parameterize` 393 s (the golden renders 8 settings), `derive_for` 323 s, `trace` 247 s.
- `structure_mismatch` is 212 s of `parameterize`, and `parameter_roles` 143 s. Both mostly rebuild `param_geometry`.
- `trace` spends 193 s of its 247 s resolving assumptions for its check graph (`_fill_derived`).

Repeats (Kimi, `repeats.py`):

| work | calls | input seen before | seconds (of 270) |
|---|---|---|---|
| encode term for the core | 376,586 | 374,878 | 60 |
| core request | 16,821 | 16,123 | 2 in repeats of 4 |
| HiGHS solve | 10,839 | 473 | 1 in repeats of 14 |

## 2. Derivation-golden regeneration

Weighted by `file_times.json` seconds over the shards profiled (89% of 4,695 unit-s; replicas are 75% of the total).
Profiles: DeepSeek/Adam, Kimi/Adam, Kimi/HyperP (first 900 s), moe, attnres, deep, transformer, mlp2_relu; other
replicas are assigned their model's profile. I did not rerun all 37 shards.

| rules | other engine | exponents | solve.py | HiGHS | frontend | core | LP exact | rest |
|---|---|---|---|---|---|---|---|---|
| 52% | 17% | 9% | 7% | 5% | 4% | 3% | 2% | 1% |

## 3. The 15 slowest suite units

`file s` is the recorded loaded time. Stopped before finishing, so later phases are unseen: * at 900 s, † at 3,700 s.

| unit | file s | sampled s | dominant cost |
|---|---|---|---|
| conformance: state_direction_bends | 4305 | 3718† | core quadrature 94% |
| spread_attention_check | 4303 | 3711† | core quadrature 91% |
| conformance_cases (unparametrised) | 3015 | 909* | core quadrature 90% |
| conformance: final_gain_bend | 2781 | 906* | core quadrature 91% |
| conformance_cases[feature_softmax] | 2671 | 892* | torch measurement ≥85% |
| primcheck_coverage_d | 1500 | 184 | Lean child 91% (the test failed here; not representative) |
| lean_cache | 1347 | 132 | test fixtures 74%, child processes 23% |
| claims | 1284 | 774 | child processes 49%, rules 13% |
| routing | 1232 | 902* | test's own coherence code, rules 25%, torch |
| attend_init_moments | 1218 | 888* | core quadrature 96% |
| golden replica_kimi_k3_hyperp | 1193 | 903* | rules 33%, other engine 23%, solve.py 12% |
| claims_positivity | 1147 | 897* | rules 84% (term walking) |
| frontend | 1100 | 903* | frontend 29%, engine 35%, rules 24% (corpus reqs, torch 2.14.1) |
| module_conformance | 1098 | 906* | torch forward / backward (84% "other engine") |
| feature_softmax | 1077 | 904* | core quadrature 95% |

**Repeated computation.** Every core quadrature above is `softmax_moments._laplace → gauss_quad.nested`, about 30 s
each, asked through `quad_table.ask` and not in the table. `quadlog.py` logged the misses of six units (each stopped
at 900 s): 129 computations, 97 distinct, 30 shared between units (`final_gain_bend` repeats `state_direction`'s);
3,802 s spent, 2,981 s if each ran once. Within one unit nothing repeats (`lru_cache`), so a table entry, not an
in-process cache, is what removes it: all of it, not just the duplicates.

`derive` / `derive_for` are already shared across workers (`tests/derive_cache.py`). I did not measure repetition in
the other nine units.

## 4. Derive-and-emit (certificate path)

The reported >70 min non-finishing run reproduces: Kimi as shipped was stopped 46 min in, on its second of 10
solves. Replica = golden trace, Adam, `certify.py`.

Kimi-K3, 10 solves, 2.4 h to the end of `emit` even with the memo fix:

| phase | as shipped | with memo held over emit |
|---|---|---|
| trace | 102 s | 88 s |
| derive | 114 s | 127 s |
| `graph_lines` | **1,523 s for solve 1**, solve 2 > 900 s | 256 s for all 10 |
| `sc.certify` | 6 s per solve | 93 s for all 10 |
| `redual` (two full core replays) | not reached | **8,236 s** |
| the caller's strict check (a third replay) | not reached | not measured (stopped) |

DeepSeek as shipped: trace 389 s, derive 618 s, then solve 1's `graph_lines` > 2,000 s (stopped).

- **Emit: unmemoised rule evaluation.** `emit` calls `graph_lines` after `derive_for` has left its memo scope, so
  `memo.term_for` rebuilds every term, recursively, per call (`graph_lines → _mean_parts → init_provenance →
  … → Norm.defn → rescaling → term_for`). Holding `rule_memo.scope()` after the derivation gives byte-identical
  certificates on mlp, transformer, gpt, attention_block, deep_transformer and prenorm_mlp_stack
  (`scope_equivalence.py`; deep_transformer 31 s → 17 s). Replica text was not compared.
- **Replay: list indexing in the checker.** 20 of 24 native samples are `List.get?`: `isVar` reads `c.vars[i]?`,
  `varOf` / `slot` scan all indices with it, `recipeCalls` reads `c.calls[k]?` per index. `cert_lookup.patch` (three
  lookups, scratch build) takes solve 1 (935 vars, 1,269 calls, 2,450 rows) from **305 s to 61 s** with an identical
  report. `List.get?` is still 60% of the remaining samples, so `Array` fields should give at least 2× more (estimate).
  `redual` replays everything twice, and `tools/derivation_certificate.py` then checks again.

## 5. The three Python hotspots, by remedy

| hotspot | (a) cache / dedupe | (b) algorithm | (c) verified core | (d) C++ |
|---|---|---|---|---|
| `param_geometry` rebuilt (parameterize, derive) | **measured** DeepSeek 860 → 528 s, Kimi 180 → 89 s, goldens identical | none needed | not needed | no |
| term building / walking / encoding (rules, `graph_lines`) | memo over emit: **measured** ~25 min → 26 s per solve; encode memo: ≤ 22% of a Kimi shard (estimate) | hash-consed terms would make encode and walk per node, not per call (unmeasured) | porting the rule engine is months, and caching removes most of the gain | forbidden for deciders |
| trace's check-graph `_fill_derived` | reuse the resolution `derive_for` does: ≤ 20% of DeepSeek (share; feasibility unchecked) | — | — | no |

LP: HiGHS plus exact arithmetic is 7–13% and 4% of solves repeat, so neither warm starts nor float pre-solve with
exact verification is worth building now. A plain C++ extension has no target: the numeric code that is not
soundness-critical already runs in HiGHS or torch.

`whatif.py`'s patches are measurement only. A real `param_geometry` cache must be dropped on graph edits (the
existing structural memo does this).

## 6. Ranked recommendation

A "train" is one full suite run; unit-s ÷ 14 approximates wall seconds, an optimistic reading of the scheduler.

| # | change | per train | per release derivation | effort |
|---|---|---|---|---|
| 1 | `rule_memo.scope()` over `certificate.emit` | certificate tests: 1.1–1.9× on six small models (measured) | Kimi emit: ~15,000 s → 256 s (first figure extrapolated from solve 1) | hours, plus review |
| 2 | add the missed softmax cells to `quad_table.json` (data only) | ~15,000 unit-s, ~18 min wall (estimate) | none for derivation | half a day; `quadlog.py` collects the requests |
| 3 | `Array` / single-pass lookups in `Core/Cert*` | certificate tests (not measured) | Kimi, three replays: ~12,000 s → ~2,500 s (estimate from solve 1's 5×) | 1–2 days: proofs follow, one statement and one code review |
| 4 | cache `param_geometry` (subsumes the `structure_mismatch` fix) | golden replicas ~1,400–1,700 unit-s, plus other derive / parameterize users (estimate) | DeepSeek −330 s, Kimi −50% (measured) | hours |
| 5 | memoise term encoding | ≤ 20% of derivation-heavy units (estimate) | ≤ 20% | 1–2 days |
| 6 | share the check graph's assumption resolution | unknown | ≤ 190 s on DeepSeek (share only) | investigate first |

Items 1 and 3 together take Kimi derive-and-emit plus the strict check from over 6 h to roughly 40–55 min (estimate); `redual`'s repeated
full replay is then the largest remaining cost and is worth an algorithmic look.

## Not done

- No DeepSeek certificate completed; no replica certificate verdicts are reported.
- Twelve of the unit profiles are of stopped runs; the slowest golden shards were not all rerun.
- `test_primcheck_coverage_d` failed building its replays on this VM; the cause was not chased.

## Reproducing

`run_shard.py`, `repeats.py`, `whatif.py`, `certify.py [--scope] [--save]`, `replay.py`, `scope_equivalence.py`,
`queue.py` (+ `unit_select.py`), `quadrun.py` (+ `quadlog.py`), then `analyze.py`, `table.py`, `under.py`,
`corecalls.py`. `cert_lookup.patch` applies to a copy of `formal/`; build it with `tools/build_core.py`.
