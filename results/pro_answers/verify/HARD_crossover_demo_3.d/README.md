# Scripts of the round-3 referee (`../HARD_crossover_demo_3.md`)

None imports the authors' code. The pair's parameters in `f2_identity.py` are read from their `S2/modes.out`, as the
object under test. `tok.py` is round 2's referee's tokeniser, unchanged. Raw outputs in `out/`.

| script | focus | what it runs |
|---|---|---|
| `tok.py` | 1 | 16M tokens of FineWeb-Edu `sample/100BT/003_00000` (a fourth shard), the release tokeniser and split |
| `f1_floor.py` | 1 | numpy: constants, the floor on an executed sign step, the heuristic map, the rate bound, a worst-case floor |
| `f1_exec.py`, `run_f1_exec.sh`, `f1_exec_an.py` | 1 | the shipped Engine arm (`plan.config`, `arms.build`, AdamW), float64, real text, 8 x 128: premise, bounds, control |
| `probe_read.py` | 1 | the demo-shape probe's JSON: floors and step factors |
| `f2_identity.py` | 2 | numpy: the identity and its controls, the pair, the four-run estimator's noise and stencil bias |
| `f2_exec.py`, `run_f2_exec.sh`, `f2_exec_an.py` | 2 | an engine-rendered three-group network (trace / derive_for / parameterize, EngineOptimizer(ADAM)), float64, 96 seeds: four-run weights against planted shifts |
| `gate_shipped.py`, `run_gate.sh` | 3 | the shipped demo gate (`power.runs`, `plan.look`, `plan.width_gate`) on model M |
| `f3_scan.py` | 3 | the proposed class scan, from its text: size and power in M; its statistic on non-cubic curves |
| `f3_curves.py` | 3 | class-conditional lr curves of the `f2_exec.py` network (EngineOptimizer; run as `f3_curves.py -3.375 48`), read by `f3_scan.py shape` |

Run from this directory with `PYTHONPATH=<repo root>` (`run_gate.sh` from the repo root); `REF_TOKENS` is `tok.py`'s output.
