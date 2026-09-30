# Tensor Engine

Derive μP-family hyperparameter scaling rules (init, multipliers, learning rates,
Adam ε) from a network's structure, instead of hand-deriving them per paper.
See `CLAUDE.md` for the project's goals and design.

## Status

Width scaling for MLPs and pre-norm transformers: linear, bias, activations,
norms (incl. per-head QK-norm with gains shared across heads), residual adds,
GLU products, attention (scaled QK contraction, softmax, value mixing), and
free multipliers the engine derives (e.g. attention's 1/d). Optimizers: SGD,
Adam, sign-descent, Muon; gauges: multiplier-free (μP) or unit-init (u-μP).
Reproduces μP (TP5 Table 3), u-μP, Muon's √(fan_out/fan_in) and Complete(d)P's
width rules from first principles, with one recorded disagreement (final-norm ε).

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

```bash
python -m experiments.coord_check_mlp --optimizer adam
```
