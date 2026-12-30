# Suite time audit (2026-12-30, origin/master b7a039b1a9; read-only, nothing run)

## Answer first
- **40 min needs <= 33.6 ks of unit time (2,400 s x 14). The cuts identified here reach about 73 ks (~87 min). The target is not reachable with test trimming alone.**
- `tests/file_times.json` is stale: the big rows are byte-identical to the 2026-12-17 run (40cc6599b8), before the speed bundle, certified numerics, d1/d2 and solver speed landed. Its total (106.7 ks, projected wall 8,119 s) overstates master.
- Cross-check: the train 1 report records a 7,101 s full-run wall (before d1/d2; worker count not recorded), consistent with the estimate below.
- **First action: one `--record-times` full run on current master.** Every number below marked as an estimate should be re-read against it.

## Totals (seconds of unit time)
| step | top 43 units | rest of suite | suite after |
|---|---|---|---|
| table today | 44719 | 61980 | 106.7 ks (~127 min at -n 14) |
| A. already on master, rows stale (no work) | -13287 | ~-5000 | 88.4 ks (~105 min at -n 14) |
| B. queued in the integration tip `origin/cl-r4-claims-text` (land it) | -6265 | ~-4000 | 78.1 ks (~93 min at -n 14) |
| C. new cuts proposed here | -5200 | 0 | 72.9 ks (~87 min at -n 14) |

Total projected saving: **~34 ks of the table's 106.7 ks**, of which only **5.2 ks is new work**; A is bookkeeping and B is landing.
Confidence: A rows with 'M' were measured on a box (d1/d2 per-file numbers in results/HANDOFF.md, applied as ratios to table rows); B corpus, positivity and formalization_map are smart-b measurements; other B and all C are estimates from reading code (no per-test timings exist locally). The tail figures are the softest (codex-tests was measured at 3.7 ks paired, 9.4 ks by its lead; the low one is used).

## The 43 most expensive units
Columns: table s | A | B | C (seconds saved) | left | class (a redundant, b repeats a rule, c recomputes, d cheaper exact method, M measured, keep).

| # | unit (`tests/test_` omitted) | table | A | B | C | left | class | what and surviving check |
|---|---|---|---|---|---|---|---|---|
| 1 | spread_attention_check | 4303 | 4228 | - | - | 75 | stale | Fixed on master by certified-numerics (quad table + `predicted_rms(through=)`, which `spread_attention` now passes). Row predates it (astra estimate 25-75 s). No cut: 400 trials/5 seeds are the calibrated power. |
| 2 | conformance_cases (params-less unit) | 3015 | 3000 | - | - | 15 | stale | The 3,015 s item was recorded at 40cc6599b8, where `test_primitive_case_misses_are_listed` read every case's measured deviations. It now reads `case.known` (static). Re-time only. |
| 3 | conformance_cases[feature_softmax] | 2671 | - | - | 1200 | 1471 | b | All four runs (width/experts x adam/muon) use powered_seeds(46), but the comment says 46 is needed only by the experts damped W_gate row. Size seeds per run from the closed-form `Check.power` (planted-tested in test_module_conformance::test_the_power_is_the_gates_simulated_rejection_rate...). Same gate, same level, same power target per row. Survivor: the same four runs. |
| 4 | primcheck_coverage_d | 1500 | - | 300 | 800 | 400 | c | Tip already drops lean_cache.py from the fixture and splits into 6 groups (same total work). New: (i) record replay cases during the normal test_lean_differential* run instead of re-running that suite in a child pytest (~430 s); (ii) one Lean process for all exes (namespaced `run`), not one Mathlib load per exe; (iii) try short queries whose dispatch reaches the op first, full list as fallback. Evidence identical. |
| 5 | lean_cache | 1347 | - | 900 | 350 | 97 | a | Tip cuts 190 -> 61 tests (-1,089 lines). New: seed `.lake/digests.json` from built_toy (~10 cold SHA-256 passes over the toolchain), call `compiler_files` once in `identity()`, in-process mock unpack in `project` (real leantar tests stay), module-scope the TLS server. |
| 6 | claims | 1284 | - | 900 | 200 | 184 | c | Tip batches the #print axioms into one elaboration (was one Lean process per area). New: record claims_used in derive_cache entries and replay on hit; today the ContextVar observer turns the cache off for ~33 regime derivations. Lean kernel check unchanged. |
| 7 | routing | 1232 | 335 | 300 | - | 597 | M/B | d2 (master) measured 945 -> 688; tip removes a further 645 lines (duplicates, survivors named in 7c0c6c4398: plants, derivation goldens, eps-row invariant). |
| 8 | attend_init_moments | 1218 | - | - | 1150 | 68 | d | `_measure` calls `model.predicted_rms(T, with_rho=True)` over the whole graph, including the causal attention after `scores` (the expensive quadrature). Pass `through=('W_q','q_rope','v_rope','scores')` (supported by torch_model.predicted_rms, same numbers). Survivor for the downstream moment: test_attention_block_grid. One line. |
| 9 | golden[kimi hyperp] | 1193 | 350 | - | - | 843 | keep | Sole freeze of the release replica's coefficients per optimizer: keep. Solver-speed (master) measured ~1.47x derivation speed-up with identical goldens; row predates it. Remaining cost is engine work (ray solves), not test work. |
| 10 | claims_positivity | 1147 | 748 | 200 | - | 199 | stale/B | 748 s of the row is a test moved to test_generality_audit_lean (d338f659e4). smart-b: 1,461 -> 489 measured. |
| 11 | frontend | 1100 | 150 | - | 100 | 850 | M/c | d1 (master) rewrote ~196 lines sharing traces and collapsing cases. New: share the identical fx traces across the frontend_cases modules via disk_cache. 1,515 distinct op cases remain the honest floor. |
| 12 | module_conformance | 1098 | - | - | 100 | 998 | c | Keep the 121 cases. New: one module fixture per (model, optimizer) `module_conformance` result for the read-only asserts (MLP/GPT cases repeat it). Row also has contention; re-time before more work. |
| 13 | feature_softmax | 1077 | 1035 | - | - | 42 | stale | d2 measured 1,515 -> 41 and master now computes weight correlations only when read (eda8818bd5). |
| 14 | formalization_map | 1063 | - | 610 | 250 | 203 | c | smart-b: 983 -> 414 measured. New: compile tools/lean_decl_deps.lean as an exe instead of elaborating it per use. |
| 15 | fused_slices | 1030 | 150 | - | 350 | 530 | d | d1 shares derivations. New: `test_slices_move_at_their_realised_steps` runs 32 full module_conformance calls (448 model executions) to assert one hidden-slice delta row; measure only that row through the same trace/optimizer/fit (keep 8 seed groups, widths, mean bands). Differential against full conformance once per regime. |
| 16 | hdit | 1028 | 754 | - | - | 274 | M | d2 measured 1,598 -> 426 (one shared declared-stacks derivation). |
| 17 | tp_parity | 910 | - | - | - | 910 | re-time | Solo time was 175 s vs a 910 s row; the module already runs one torch thread, so the cause of the blow-up is not known. d1 also edited it. Re-time before cutting; no cut claimed. |
| 18 | lint_demo | 884 | 288 | - | 150 | 446 | M/c | d2 measured 892 -> 601. New: share the HF traces with test_community_model_corpus via disk_cache. |
| 19 | conformance_coverage | 881 | - | 100 | - | 781 | B | Tip trims 84 lines; serial measure 781 s, mostly distinct module_conformance runs. No further safe cut identified without per-test times. |
| 20 | community_model_corpus | 822 | - | - | 100 | 722 | c | Only the trace sharing above; each case is a distinct architecture (sole tracing check). |
| 21 | uniqueness | 814 | 744 | - | - | 70 | M | d2 measured 1,430 -> 123 (rests on the verified uniqueOk/gaugeOk/lexOk). |
| 22 | pool_shared_gram | 798 | 755 | - | - | 43 | M | d1 measured 1,475 -> 80. |
| 23 | propagation | 788 | - | 100 | - | 688 | B | Tip trims 76 lines. Remaining tests each patch the solver (distinct failure modes of the share fixed point): keep. |
| 24 | coefficient_certificates | 785 | - | 100 | - | 685 | re-time/B | Solo 98 s vs a 785 s row; certification is already cached per run and workers already get one thread, so no new cut is claimed. Tip removes ~140 lines. Re-time. |
| 25 | propagation_prereg | 784 | - | - | 150 | 634 | b | `share_iteration_ends_at_one_fixed_point_from_every_start` runs cases x {sgd, adam}; run the second optimizer only where its share structure differs from the first (structure equality asserted, the d1 pattern). Survivor: the frozen-prediction tests, both optimizers. |
| 26 | conformance_cases[depth_stack] | 748 | - | - | - | 748 | keep | The only Muon depth run of the AttnRes case. Keep. |
| 27 | gauss_quad | 723 | - | - | 300 | 423 | c | The 30-digit reference integrals are recomputed every run; commit them as a golden keyed by (fn, p, r, rho). Keep every enclosure assert and the table-reproduction sample. Estimate unverified (no per-test times). |
| 28 | derivation_certificate | 718 | 560 | - | - | 158 | stale | 701 s of the row was a test deleted in 6e24dc3e08 (tip also adds certification tests here: re-time). |
| 29 | conformance final_gain[4] | 694 | - | 694 | - | 0 | B | Removed in the tip (no such test there). |
| 30 | conformance_cases[hyper_residual] | 690 | - | - | - | 690 | keep | Sole executed check of the primitive. Retires only when its claims are Lean-credited and primchecked. |
| 31 | copy_sum | 688 | - | 100 | - | 588 | B | Tip reuses gradient derivations. The executed cases are each a distinct copy-sum reading: keep. |
| 32 | conformance_cases[depth_push] | 679 | - | - | - | 679 | keep | The only Adam depth run of the AttnRes case. Keep. |
| 33 | rule_memo | 675 | - | 100 | - | 575 | B | Tip shares clean observations. It is the memo's sole transparency check: keep. |
| 34 | rulecheck corpus[2] | 672 | - | 262 | - | 410 | B | Corpus shard. smart-b keeps all 319 units and measured 5,698 -> 3,460 (all 11 shards). |
| 35 | soundness | 650 | - | - | - | 650 | keep | Sole oracle of every primitive's declared facts, with plants. Keep. |
| 36 | golden[deepseek headwise] | 634 | 190 | - | - | 444 | keep | As the Kimi golden. |
| 37 | rulecheck corpus[9] | 627 | - | 245 | - | 382 | B | Corpus shard. smart-b keeps all 319 units and measured 5,698 -> 3,460 (all 11 shards). |
| 38 | typed_refusals | 626 | - | - | - | 626 | keep | zoo x optimizers: refusals depend on the optimizer; no named survivor for dropping pairs. Keep. |
| 39 | rulecheck corpus[3] | 626 | - | 244 | - | 382 | B | Corpus shard. smart-b keeps all 319 units and measured 5,698 -> 3,460 (all 11 shards). |
| 40 | lint | 626 | - | - | - | 626 | keep | 111 distinct lint findings; d1 touched 4 lines. Keep. |
| 41 | conformance final_gain[16] | 624 | - | 624 | - | 0 | B | Removed in the tip. |
| 42 | rulecheck corpus[8] | 623 | - | 243 | - | 380 | B | Corpus shard. smart-b keeps all 319 units and measured 5,698 -> 3,460 (all 11 shards). |
| 43 | rulecheck corpus[10] | 622 | - | 243 | - | 378 | B | Corpus shard. smart-b keeps all 319 units and measured 5,698 -> 3,460 (all 11 shards). |

## New cuts in order of value
1. primcheck coverage replay (~800 s): stop re-running the differential suite and reloading Mathlib per exe.
2. feature_softmax conformance case: seeds per run from its closed-form power (~1,200 s).
3. attend_init_moments: add `through=` to one `predicted_rms` call (~1,150 s; one line; confirm on a box, the quad table may already have absorbed part of it).
4. coefficient slope test in fused_slices: measure only the asserted row (~350 s).
5. lean_cache (~350 s after the tip), gauss_quad reference golden (~300 s), formalization_map compiled dumper (~250 s), claims cache replay (~200 s).

No tolerance is changed and no sole check is deleted by any C item.

## What would close the rest of the gap (not test deletion)
The final top 43 still hold ~20 ks and the other ~3,100 units ~53 ks. Ranked by what I can support:
- **Engine derivation speed.** Derivations were measured at 42 % of tail work (docs/todo.md O37) and are nearly all distinct, so caching does not help. This is the only lever that scales across the tail.
- **Rulecheck corpus retirement** (~3.5 ks after B): needs a proof that the rulelang -> Gen.lean generator is sound, or an exhaustive arm-by-arm decision procedure (HANDOFF 07:20). A Lean project, not a trim.
- **Calculus port** deleting hand-written per-op rules and their tests (todo O37 table: ~10 ks).
- Contention: several rows were 2-12x their solo time (lean_cache 108 -> 1,347, claims 653 -> 1,284, tp_parity 175 -> 910). Workers already get one torch thread, so the cause is something else (subprocess Lean builds, hashing, page cache; unverified). A recorded run with per-unit CPU vs wall would show it.
- Even with all of these, 33.6 ks is doubtful. Say so to the owner rather than promise 40 min; a second xlarge box (sharding) is forbidden by CLAUDE.md today.

## Pre-merge (<= 15 min = 12.6 ks)
- **Today every pre-merge is the full suite**: there is no coverage map (the post-merge map run segfaults in map mode; fix on `origin/cl-map-crash`). Getting that landed matters more for the 15-minute goal than any trim above.
- With a map, `tools/premerge.py` selects per executed *file*. A function-body change in `tensor_engine/solve.py` selects every unit that executes solve.py, i.e. everything that derives: from the top list all of golden, routing, frontend, module_conformance, conformance(_cases/_coverage), fused_slices, hdit, tp_parity, lint/lint_demo/community corpus, uniqueness, propagation(+prereg), certificates, positivity, rule_memo, soundness, typed_refusals, attend_init, copy_sum. Likely not selected: lean_cache, gauss_quad, primcheck coverage, claims (Lean-only parts share its file, so it is selected if any test in it derives). So the floor for a solve.py change is close to the full suite (inference from the selector's rules; no map to measure it).
- A change to a widely used primitive (linear, attention, softmax) behaves the same, plus the rulecheck corpus (it runs the rules). A rarely used primitive selects only the units whose graphs contain it, and lint/claims-type units that read the changed file; these are the changes that can fit 15 min.
- So "most pre-merge runs <= 15 min" is realistic for docs, tools, Lean and single-rare-primitive changes, and **not** for solve.py or core primitives until the full suite itself is near 15 min. A finer (per-function) map would narrow primitives a little but not solve.py, whose core functions every derivation runs.
