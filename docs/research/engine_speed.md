# Engine and test speed: open work (todo P0.12)

Targets 5 / 15 / 5 min on 4 cores, no file over 3 min; task 66 left the full suite at 47 min, fast at 16 min,
Lean differential at 0.5 min (`docs/done.md` "Test runtime, part 2"). CPU-bound; the profile and estimates are in
PR #115.

## P0.12 Open work
Task 89's derivation-golden profile: `_couplings` 54 % inclusive (`parametric_explore` 19 %, `certified` 21 %), the
desiderata split 17 %, `_sweep` 16 %, rule evaluation 15 %. Fast tier −3 %, derivation golden −5 %, DeepSeek SP 60 s
(master: killed at 10 GB after 29 min).
- `_couplings`: the largest derive cost, not yet profiled finely.
- Measured, not merged: rule closures (~1 %: the 15 % is the `Mono` / claim arithmetic rules call); a HiGHS model per
  case split (~1 %; warm starts can return another optimal vertex, which steers the split); superset pruning (fires on
  0 of 8075 nodes).
- Done: one-shot LPs share a per-thread `Highs`; the solver evaluates each solution once per `rule_memo` scope
  (2.9k of 5.7k evaluations repeated); both memos restart at a bound (an unsettled sweep keyed new entries per pass).
- DeepSeek V4 reduced, Adam 3x Muon (task 103): its coupled derivation floats crossed inits that fail at the returned
  rules, so `_derive` retries with them held, and those shares oscillate (4 propagations, ~20-30 s each) to the
  operator-norm fallback; Muon settles in two steps. Inherent; the restarted iterations' repeats are now reused
  (210 -> ~182 CPU-s). The rest is flat: HiGHS solves ~20 %, the parametric atlas ~25 %, rule evaluation ~25 %.
- Small graphs (task 103): `_couplings` 30-60 % of each derivation (sampled-fallback ray solves 26 % of `_solve`, the
  atlas 19 %), HiGHS ~12 % (~0.2 ms a solve; warm starts may change the vertex); conformance cases ~83 % derivation.
- Test-process costs found (task 103): fx's patch table grown by recompiles, leaked torch thread counts, GC walking
  earlier modules' survivors (~9 %), AST trees retained while parsing the repository (GC 70 % of `test_select.Graph`).
- Diverging sweeps stop at a proved constant growth (`solve._constant_growth`, `_jump`). Not covered: `copies.deviations`'
  own sweeps and the gradient / noise stream loops.
- Derivation memo: unsound as a library cache (tests patch engine rules; `derive` writes ContextVars).
- The rulecheck corpus build (~900-1000 CPU-s) and `helper_only[contains]` (a witness search that can't succeed).
- `test_tp_particle_level`: 5440 `LimitModel` runs of series bookkeeping; `_radial` nests one jvp per Taylor degree.
- Files over 3 min (task 89 full suite, summed durations under `-n 4`), each measured, none cheap to cut further:
  - fuzzer calibrations, one test each (`fuzz_gate` 1535 s: two calibration runs; `fuzz_clocks`, `fuzz`, `fuzz_optim`);
  - statistics at their powered seed counts (`conformance` 805, `lipschitz` 497, `rank_regime_measured` 370,
    `claims_blocks` 249);
  - real shell / subprocess runs (`release_slurm`, `release_dryrun`); DeepSeek derivations (`release_stage1` /
    `train`, the replica files: one or two 70-120 s derivations each, already shared);
  - `rule_findings_grid` (35 derivations, half patched), `behaviour_dump` (the golden), `routing` (flat).
- `coord_check_axes`, `hdit_jupiter`, `damping_regime`: HDiT and replica derivation time (the items above).
- `--changed-since` selects nearly every file for an engine edit (imports inside functions).
- Harness: `_SharedCopies` detects changes one container level deep; the real `--shard` command line is run on one
  shard per selection (the rest through `select_shard`).

## Engine speed (roadmap, 2026-11-05)

Task 52 follow-up: the rulecheck branch-coverage tests that failed in the combined fast tier were
diagnosed as corpus-build timeouts (> 900 s under load), not isolation; #87's once-per-session parallel corpus should
fix them: confirm on a fast tier. Task 66's brief named the remaining targets as per-stage exact duals,
`test_lipschitz` and tp jvp / vjp.
