"""AutoP (Qiu et al., NeurIPS 2026; github.com/shikaiqiu/automatic-parameterization @ 20c9934) as an outside oracle.

Each `cases/<name>.py` writes one training program twice: `autop_program(sizes)` as AutoP's JAX program and
`engine_tables()` as the engine's torch model, traced and derived through the public API. `run.py <case>` puts both
exponent tables side by side and asks AutoP's own `check` whether the engine's table meets its principle (a table
that differs from AutoP's answer only along the program's exact symmetries meets it). AutoP runs in its own venv
(`AUTOP_PYTHON`, JAX on CPU); outputs go to `results/autop_differential/` (gitignored). Validation only: nothing here
feeds the engine.
"""
