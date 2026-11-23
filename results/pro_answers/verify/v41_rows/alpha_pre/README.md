# alpha_pre: scripts and rows

Run from this directory with `PYTHONPATH=<repo root>:.`, 2 threads. Report: `../alpha_pre.md`.

- `common.py`: the V4.1 CPU release and the check's gradient pass (`validate._module_measure`'s two passes).
- `sweep.py DEPTHS FIRST LAST OUT`: per-block gradient mean squares of the hyper-connection parameters.
  `analyze.py`, `block_profile.py`, `gate.py` read its rows (`data/init.jsonl`: `alpha_pre` only, 4 digits).
- `null.py`: both statistics on synthetic Gaussian scalars at a planted exponent, block 0 live or null.
- `decomp.py`, `analyze_decomp.py`: the gradient's factors (dev, g_h, gate spread) by hooks, float64.
- `train.py`, `analyze_train.py`: the same gradients after executed Adam steps.
- `engine.py`: the derivation's readings, rules and `block_null`.
