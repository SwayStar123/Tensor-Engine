# HARD_crossover_demo_2 referee: scripts

Independent of the authors' `verify/hard_crossover_demo_2/` (none of their code is imported). Nothing is fitted.
`REF_TOKENS`: 24M tokens of FineWeb-Edu `sample/100BT/005_00000` (`tok.py`; the authors used shard 000, round 1's
referee 007). `PR418` / `ENGINE_ROOT`: a checkout of PR #418 (96933f3). Raw outputs in `out/` (`tables.txt`: `summarize.py`'s print).
`fans.py` seed 1 ran at 4 sequences per chunk, seeds 2-3 at 2 (memory). `out/plateau_base256_first.out` is the base-256,
64-use run made before `plateau.py` printed PR #418's `predictions.plateau`.

| script | focus | what |
|---|---|---|
| `pair_engine.py`, `pair_curves.py` | 1 | the matched pair on the engine's rendering of the toy, EngineOptimizer(ADAM), float64, 8 seeds; frozen and trained embedding; control A2 |
| `adam_bound.py`, `collapse.py`, `collapse_laws.py` | 2 | c_A by Cauchy-Schwarz and direct maximisation; the shipped arm's collapse and rate bound; T2.3, T2.6, T2.7 |
| `estimand.py`, `token_level.py`, `w2_constants.py`, `fans.py` | 3 | T3.1 against PR #418's `gaussian`, MC and a sign step; the beta_v pair; demo-batch counts on real text; executed step-1 counts at 256 x 1024 |
| `joint_rows.py` | 4 | cross-group share of the first-order logits row, random-sign control |
| `separate.py`, `plateau.py` | 5 | planted exponent errors against finite-size drift; the optimum past the hard-uses plateau (EngineOptimizer on PR #418) |
| `common.py`, `summarize.py`, `run_*.sh` | | the shipped-arm harness (`experiments.release.arms.build`), tables, run lists |
