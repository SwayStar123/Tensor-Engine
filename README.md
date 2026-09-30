# Tensor Engine

Derive μP-family hyperparameter scaling rules (init, multipliers, learning rates,
Adam ε) from a network's structure, instead of hand-deriving them per paper.
See `CLAUDE.md` for the project's goals and design.

## Status

Width scaling for MLP-style graphs (linear, bias, activations, norms, residual
adds, fixed scalings) with SGD, Adam, sign-descent and Muon, in either the
multiplier-free (μP) or unit-init (u-μP) gauge. Reproduces μP (TP5 Table 3),
the Complete(d)P epsilon rule and Muon's √(fan_out/fan_in) from first
principles; verified empirically by coordinate checks.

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
