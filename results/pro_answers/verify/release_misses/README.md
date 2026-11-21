# Release misses diagnosis: scripts and data

Run from this directory with `PYTHONPATH=<repo root>` (torch, scipy, highspy). Report: `../release_misses_diagnosis.md`.

- `law.py`: P300's sign law (action, meeting, secant) and the 1/n kernel correction.
- `first_step.py`: each matrix stepped alone on the shipped path, with its init kernels' P_eff. `summary.py`,
  `analyze.py`, `logits.py` read its rows.
- `null.py`: the statistic's null and three wrong predictions it must reject.
- `watch.py`, `groups.py`: every group's step read at the logits and the KDA gate.
- `conformance.py`: `module_conformance` as the release check runs it, with lr, damping and gradient reading open.
- `init_scale.py`: a model's listed grad / param misses against the derivation's init reading.
- `release_shape.py`: P_eff at the demo's proxy shape.
- `data/`: the rows and logs the report's numbers come from.
