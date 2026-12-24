"""AutoP (Qiu et al., NeurIPS 2026; github.com/shikaiqiu/automatic-parameterization @ 20c9934) as an outside oracle.

Each `cases/<name>.py` writes one training program twice: `autop_program(sizes)` as AutoP's JAX program and
`engine_tables()` as the engine's torch model, traced and derived through the public API. `run.py <case>` puts both
exponent tables side by side and asks AutoP's own `check` whether the engine's table meets AutoP's requirements (`sym`
in the table: outside AutoP's range, but the whole engine table passes `check`). AutoP runs in its own venv
(`--autop-python` or `AUTOP_PYTHON`, JAX 0.10.2 on CPU;
newer JAX breaks AutoP); outputs go to `results/autop_differential/` (gitignored).
Validation only: nothing here feeds the engine.
"""
