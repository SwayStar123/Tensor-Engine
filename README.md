# Tensor Engine

Derive μP-family hyperparameter scaling rules (init, multipliers, learning rates,
Adam ε) from a network's structure, instead of hand-deriving them per paper.
See `CLAUDE.md` for the project's goals and design.

## Status

Scaling axes: width, depth (residual streams), sequence length (attention),
batch size and token budget (SDE-matching rules).

- **Ops:** linear, bias, activations, norms (incl. per-head QK-norm with shared
  gains), residual streams, GLU products, attention (scaled QK contraction,
  softmax, value mixing), and free multipliers the engine derives (attention's
  1/d, the residual branch scale).
- **Optimizers:** SGD, Adam, sign-descent, Muon, and `Sphere(...)` (fixed-radius
  weights with relative steps: MuonH/AdamH). Each declares its update's spectral
  structure. Gauges: multiplier-free (μP) or unit-init (u-μP).
- **Reproduces from first principles:** μP (TP5 Table 3), u-μP, Muon's
  √(fan_out/fan_in), CompleteP (α = 1 derived), Complete(d)P's width, depth, batch
  and duration rules, HyperP's width/depth rules, and μS's need for a norm on
  attention output under unit scaling.
- **Disagreements and findings:** recorded in `tests/references.py` and
  `docs/findings.md`.

## Usage

```python
from tensor_engine import Graph, derive, parameterize, Adam, format_table

g = Graph()
d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "relu")
h = g.act(g.linear(h, n, "W_h"), "relu")
g.loss(g.linear(h, d_out, "W_out"))

d = derive(g)                      # gauge-invariant exponents + diagnostics
print(format_table(parameterize(d, Adam())))
```

`evaluate(graph, scales)` audits a hand-written parameterization (for example a
paper's table) against the same stability and maximal-update checks.

## Tests and experiments

```bash
python -m pytest
```

Validation experiments (small, single GPU) live in `experiments/`; each module's
docstring says what it tests. For example:

```bash
python -m experiments.coord_check --axis depth
```
