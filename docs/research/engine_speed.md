# Engine and test speed: open work (todo P0.12)

Targets 5 / 15 / 5 min on 4 cores, no file over 3 min; task 66 left the full suite at 47 min, fast at 16 min,
Lean differential at 0.5 min (`docs/done.md` "Test runtime, part 2"). CPU-bound; the profile and estimates are in
PR #115.

## P0.12 Open work
Task 89 profiled the derivation golden (`tools/behaviour_dump.py derivation`, 4.6 min serial): `_couplings` 54 %
inclusive (`parametric_explore` 19 %, `certified` 21 %), the desiderata split 17 %, `_sweep` 16 %, rule evaluation 15 %.
- `_couplings`: the largest derive cost, not yet profiled finely.
- Rule closures: measured and not merged. Compiling the trees saved ~1 % (dispatch is ~6 % of runtime; the 15 % is the
  `Mono` / claim arithmetic the rules call). #115's 300–400 s estimate counted that leaf work.
- Case split: one-shot solves share a per-thread `Highs` (~3 %). A model per `enforce` with cold solves saves ~1 %;
  warm starts may return another optimal vertex, which steers the split. Superset pruning never fires (0 of 8075 nodes).
- Propagation re-sweeps: every `_sweep` settles its deviations in one round, and repeated stream passes cost ~5 s of
  ~290 CPU-s even with every rule a memo hit. The redundancy was the solver re-evaluating unchanged solutions (2.9k of
  5.7k evaluations, ~29 s): `_evaluated` now runs once per key within a `rule_memo` scope.
- `rule_memo.MAX_ONCE`: the largest once-memo is 47 entries (reduced DeepSeek-v4 / Kimi-k3 replicas), 22 (HDiT); the
  `_evaluated` memo adds 2-7 MB peak RSS there. `_TOKENS` holds 8 to 170 entries.
- DeepSeek's SP arm (`experiments/release/arms.predicted`, coord's CPU config): 61 min, peak 5.1 GB (the trace).
  `rule_memo.MAX_KEYS` stopped the memory growth: every pass keyed new stream exponents. The time is the SP
  `evaluate`'s stream. Its change gains n^1 per sweep and never settles, so each of the two `evaluate_resolved` calls runs
  200 rounds × 200 sweeps (~40k passes, ~30 min). A design choice is open. Stopping at a provably divergent cycle (a
  constant exponent increment) would change the issue's "last state" text, and an exact extrapolation of the 200th
  iterate needs the increment proved constant.
- Derivation memo: unsound as a library cache (tests patch engine rules; `derive` writes ContextVars); a dozen
  test call sites could share via `tests.cached.copied` (~515 CPU-s).
- The rulecheck corpus build (~900-1000 CPU-s) and `helper_only[contains]` (a witness search that can't succeed).
- `test_tp_particle_level`: 5440 `LimitModel` runs of series bookkeeping; `_radial` nests one jvp per Taylor degree.
- Files over 3 min (task 89 full suite, summed test durations under `-n 4`, 25 files). Causes are inferred from
  what each file runs, not profiled. Fuzzer: `fuzz_gate` 1535 s, `fuzz_clocks` 552, `fuzz` 538, `fuzz_optim` 380
  (random graphs, each derived and executed). Torch execution: `conformance` 805, `lipschitz` 497,
  `release_stage1` / `train` / `slurm` / `dryrun` 397 / 375 / 261 / 243, `rank_regime_measured` 370, `claims_blocks`
  249, `fused_slices` 216, `community_model_corpus` 208. Replica derivations: `deepseek_v41_muon` 461, `v41_adam` 236,
  `v4_muon` 229, `v4_dual_hyperp` 218, `kimi_k3` 234, `kimi_k3_muon` 194. Derivations: `rule_findings_grid` 440 (35),
  `behaviour_dump` 313 (the golden), `routing` 261, and `frontend` / `frontend_reach` 248 / 199 (tracing).
- `coord_check_axes`, `hdit_jupiter`, `damping_regime`: HDiT and replica derivation time (the items above).
- `--changed-since` selects nearly every file for an engine edit (imports inside functions).
- Harness: `_SharedCopies` detects changes one container level deep; the real `--shard` command line is run on one
  shard per selection (the rest through `select_shard`).

## Engine speed (roadmap, 2026-11-05)

From #115: compile rule trees to closures, reuse one HiGHS model across the case split, cut the re-sweeps (task 89
measured all three: see P0.12). Task 52 follow-up: the rulecheck branch-coverage tests that failed in the combined fast tier were
diagnosed as corpus-build timeouts (> 900 s under load), not isolation; #87's once-per-session parallel corpus should
fix them: confirm on a fast tier. Task 66's brief named the remaining targets as per-stage exact duals,
`test_lipschitz` and tp jvp / vjp.
