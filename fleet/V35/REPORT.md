# F200-V35: demos protocol end to end at CPU shape (dense Llama), master bbf02df

Verdict: DONE. One launch blocker, three smaller harness defects, no mis-booked look, two parts not covered.

## What ran

- Setup: `pip install -e '.[torch,dev]'`, `libgmp-dev` (GMP 6.3.0) and `libuv1-dev`, elan + `tools/build_core.py`
  (built; `build_core.log`). The first smoke launch ran before the core finished building (`smoke.log`).
- `cpu_shape.py` (here): the shipped `vast.run.main`, `plan`, `release.train.main` and `analyze`, patched in memory
  only: widths 32/64/128/256 (proxy 32), head dim 8, vocab 64, seq 16, batch 8, 16 steps, EMA half-life 1, a bigram
  token corpus, a directory in place of R2, `register` skipped. Launched with `torchrun --standalone`, 2-4 ranks.
- Real training: smoke (1 run, 40 steps), P (54), Px (2 rounds of 4, then bracketed), W1 (63), Wx (4 + 2), W2's first
  look started (619 listed), stopped by my 400 s cap after 191 finished runs in all; 0 in `failed/`; the report then
  prints both sections as pending with the missing (lr, seed) list (`root1_analyze.log` is in the task output only;
  the phases' logs are `P.log`, `root1_*.log`).
- Look booking at the registered shape: `synthetic.py` drives the unpatched `plan.phase_configs` phase by phase with
  synthetic final records, relisting as `vast.run` does, then `analyze.report` (`synthetic.log`): SP stopped at look
  8 (PASS), at 24, ran to 40 (FAIL under no drift), and with divergences above the optimum; the Engine
  (undetermined) stopped at 8 each time; μP kept 3 seeds. Each look listed only its new seeds (240 / 240 / 480).

## Bugs (not patched)

1. **Blocker: the vast instance never builds the verified core, so no Engine run can start.**
   `experiments/demos/vast/README.md:29-36` and `vast/Dockerfile:1-14` install no elan, GMP/libuv headers or
   `tools/build_core.py`; `tensor_engine/_core/` is gitignored, and the clone is installed with `--no-deps`.
   Reproduced (`smoke.log`): `FrontendError: scaled_dot_product_attention: softmax ... its keys are restricted
   upstream (verified core unavailable)` at `release/arms.py:445`; the run lands in `failed/`.
   At launch it is worse: rank 0's `register` regenerates the predictions, and `predictions._variant`
   (`predictions.py:136`) catches only `arms.EngineRefusal` while `run.main` (`vast/run.py:146`) catches only
   `Unregistered`, so the `FrontendError` kills rank 0 with a traceback instead of a refusal (read, not run).
   Fix: add the core build to the Dockerfile/README and make `register` refuse when the core is not loaded.
2. **Every Engine trainer re-derives the engine; the cost model ignores it.** `arms._cached_engine`
   (`release/arms.py:441`) is per process and `vast/run.py:92` starts one process per run. Measured at CPU shape:
   19.7 s from `config.json` to `final.json` per Engine run (112 runs) against 0.7 s for SP (58). At the training
   sequence the README states minutes and more than 16 GB per derivation (`vast/README.md:10-11`), per run and on
   8 ranks at once, with the GPU idle; `plan.cost_table` (`plan.py:469`) counts none of it. Not measured at the
   training shape. Fix: cache the derivation on disk under ROOT keyed by `_engine_key` and commit, or price it.
3. **A failed trainer's error is not kept.** `vast/run.py:98-99` writes only the exit code and `run.py:172` points
   to the run's `log.jsonl`, which does not exist when the trainer dies before its start record (the smoke failure
   left only `config.json`). Fix: write the trainer's stderr to `ROOT/failed/NAME`.
4. **`python-flint` is a declared dependency missing from the image** (`pyproject.toml:14`,
   `release/slurm/requirements.txt`, `--no-deps` install). Imports of the trainer, runner and predictions pass
   without it; a derivation without it was not run.

## Not covered

- **Step-0 gate against the trainer.** At CPU shape the dense derivation has no premised site: none of the 115
  Engine runs logged a `premises` record, so `premises.gate` / `_require` never ran. Open risk, by reading only:
  `plan.py` registers no premise runs (`sweep.premise_runs` is unused and `plan.authorize` would refuse one), and
  evidence is per seed (`premises.py:124`); if the training-shape derivation has a premised site, a d512+ Engine run
  of seeds 4+ needs its seed's d256 record, which W2 lists in the same job file and runs in parallel.
  Check before spending: `arms.premised(arms.engine(predictions.proxy_config("dense"))[1])` at the training sequence.
- **The freeze.** `predictions --check` and rank 0's `register` (training sequence, more than 16 GB, clean
  checkout) were not run on this 15 GB box; whether `predictions.json` is current at bbf02df is unknown.
- No premise name was exercised for the same reason; R2 was a local directory; no GPU, bf16 or `compile` path.

## Driver notes (mine, not harness bugs)

- `plan.config` sizes a head-dim-64 Llama through `sweep.base_config`, so the driver builds at 8× the width and
  rewrites it. A fork-based trainer shortcut of mine deadlocked and was dropped; all recorded runs used subprocess
  trainers.
