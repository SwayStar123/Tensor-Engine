# Engine and test speed: open work (todo P0.12)

Targets 5 / 15 / 5 min on 4 cores, no file over 3 min; task 66 left the full suite at 47 min, fast at 16 min,
Lean differential at 0.5 min (`docs/done.md` "Test runtime, part 2"). CPU-bound; the profile and estimates are in
PR #115.

## P0.12 Open work
- Rule evaluation in `derive` (14 % of suite CPU): ~200k tree evaluations per derivation; compile rules to closures.
- The desiderata case split: a fresh `Highs` model and row forms per branch; reuse one, prune known-infeasible sets.
- `_couplings` (`parametric_explore`, `_components`): not yet profiled finely.
- Propagation re-sweeps (measured on the derivation golden): every `_sweep` settles its deviations in one round,
  2159 of 6982 need a second stream pass, and repeated passes cost ~5 s of ~290 CPU-s even with every rule a memo hit. The
  redundancy was the solver re-evaluating unchanged solutions (2.9k of 5.7k evaluations, ~29 s): `_evaluated` now
  runs once per key within a `rule_memo` scope. A per-op dirty set over the passes could save at most the ~5 s.
- `rule_memo.MAX_ONCE`: the largest once-memo is 47 entries (reduced DeepSeek-v4 / Kimi-k3 replicas), 22 (HDiT); the
  `_evaluated` memo adds 2-7 MB peak RSS there (~0.3 MB per held `Derivation`). `_TOKENS` holds 8 to 170 entries.
- Derivation memo: unsound as a library cache (tests patch engine rules; `derive` writes ContextVars); a dozen
  test call sites could share via `tests.cached.copied` (~515 CPU-s).
- The rulecheck corpus build (~900-1000 CPU-s) and `helper_only[contains]` (a witness search that can't succeed).
- `test_tp_particle_level`: 5440 `LimitModel` runs of series bookkeeping; `_radial` nests one jvp per Taylor degree.
- Files over 3 min: `test_lipschitz` and `test_conformance` (torch execution), `deepseek_v41_muon` (two replica
  derivations), `test_claims_blocks` (`torch.randn` draws); `test_rule_findings_grid` near it (35 derivations).
- `coord_check_axes`, `hdit_jupiter`, `damping_regime`: HDiT and replica derivation time (the items above).
- `--changed-since` selects nearly every file for an engine edit (imports inside functions).
- Harness: `_SharedCopies` detects changes one container level deep; the real `--shard` command line is run on one
  shard per selection (the rest through `select_shard`).

## Engine speed (roadmap, 2026-11-05)

From #115: compile rule trees to closures (~300–400 s), reuse one HiGHS model across the case split (~300–500 s), cut
the re-sweeps. Task 52 follow-up: the rulecheck branch-coverage tests that failed in the combined fast tier were
diagnosed as corpus-build timeouts (> 900 s under load), not isolation; #87's once-per-session parallel corpus should
fix them: confirm on a fast tier. Task 66's brief named the remaining targets as per-stage exact duals,
`test_lipschitz` and tp jvp / vjp.
