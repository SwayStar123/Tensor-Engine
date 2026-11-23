# Referee scripts for HARD_crossover_demo

CPU, torch 2.15 (cpu), numpy, scipy; 4 threads, 15 GB. One job at a time.

**Setup the scripts assume** (paths at the top of `refcommon.py`, `tok.py`, `lr_optimum.py`, `pr418_collisions.py`):
- `/tmp/ref/engine`: a worktree of `origin/cl-train-v43`; `/tmp/ref/pr418`: a worktree of PR #418's head.
- `/tmp/ref/data/tokens7.npy`: `python tok.py shard7.parquet tokens7.npy 67109889` on FineWeb-Edu
  `sample/100BT/007_00003.parquet` with the `gpt2` `tokenizer.json` (the release pipeline's EOS and crc32 split).
  Training and probe windows come from all but the last 2M tokens.
- `TRACE_CHECK=1` keeps the trace's graph-equals-model check (run once, at 8 x 128: passed); at sequence 1024 it does
  not fit in 15 GB and the runs set `TRACE_CHECK=0`.

| script | what | log / result in `out/` |
|---|---|---|
| `fans.py` | executed first step of every `nn.Linear` of the Engine arm at any batch: `--law real`, `uniform`, `shuffled`, `unitarget`; `--variant dense`, `gdn`, `kda`; `--width` | `fans_*.json` |
| `trained.py` | CPU-shape training (8 x 128, 256 steps) with independent probes; `--law uniform` is the control | `trained_*.json` |
| `demo_steps.py` | the first 16 steps at the demo's own shape, counts from the training batch | `demo_steps_s1.json` |
| `big_probe.py` | `trained.py`'s seed-1 weights at step 128, probed on 2048 x 128 positions | `big_probe_s1_t128.json` |
| `stats.py` | corpus sums on the second shard; token-level estimand on real windows | `stats.json`, `stats.log` |
| `calibrate.py`, `calibrate_more.py` | the detector's null on a declared token law, and three failing controls | `calibrate.log` |
| `adam_constants.py` | section 3.3's constants by Monte Carlo | `adam_constants.log` |
| `drift.py` | section 5's arithmetic, the gate's OLS reading, Q by minimisation | `drift.log` |
| `lr_optimum.py` | the authors' `TRAIN/B.jsonl` re-read three ways, with a bootstrap | `lr_optimum.log` |
| `t3_mc.py` | T3.2 in the isotropic case | `t3_mc.log` |
| `pr418_collisions.py` | PR #418's collision law at the demo shape | `pr418_collisions.log` |
| `summarize.py`, `trained_summary.py` | every table of the report | `tables.md`, `trained_tables.md` |

The observable in `fans.py`, `trained.py`, `demo_steps.py` and `big_probe.py` is the step's own in-batch action,
Σ_i u_i C u_iᵀ against its diagonal part Σ_i Σ_j u_ij² C_jj, with C = XᵀX accumulated over chunks: P_eff is read from
their ratio by P300 (8). No kernel estimator and no 1/n correction enters it.
