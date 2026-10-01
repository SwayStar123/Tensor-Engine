# Tensor Engine

Derive μP-family hyperparameter scaling rules (init, multipliers, learning rates,
Adam ε) from a network's structure, instead of hand-deriving them per paper.
See `CLAUDE.md` for the project's goals and design.

## Status

The engine is a compiler: frontend (trace an `nn.Module`, or build a `Graph`) -> IR -> per-op rules
and a solver -> param groups, inits, multipliers, lr / eps / wd rules.

- **Axes:** width, depth (residual streams, independent per stack), sequence length, batch size and
  token budget (SDE-matching), and any declared quantity (e.g. P_eff). Rules that are not a single
  power law come out as min/max envelopes (e.g. Adam's lr ~ min(n^-1/2, sqrt(P_eff)/n)), extracted
  jointly over coupled axes, including gradient-derived rules such as eps.
- **Ops:** linear/conv, bias, activations, norms (incl. QK-norm), RoPE, SwiGLU, attention, residual
  and nGPT-normalised streams, gains, free multipliers the engine derives.
- **Optimizers:** every optimizer is a gradient transform in the optimizer calculus
  (`calculus.py`): SGD, ADAM, LION, ADAFACTOR, MUON, SHAMPOO, SOAP, blocking, grafting; rules follow
  from the transform. It reproduces Qiu et al. 2025's width, depth and blocking tables. `Sphere(...)` puts
  any of them on a hypersphere (HyperP / nGPT).
- **Geometry presets** (`geometry.py`): muP, unit scaling, HyperP, nGPT, and their synthesis.
  Unit-scaling constants (activation gains, attention averaging, cross-position correlation) are
  computed by quadrature, not fitted (`constants.py`).
- **Training** (`torch_model.GraphModel`, `torch_optim.EngineOptimizer`, `torch_precond`):
  any geometry, schedule-free averaging (also on the sphere), and lr-free training in angle
  units (`EngineOptimizer(lr_free=True)`).
- **Reproduces from first principles:** muP, u-muP, Muon, CompleteP (alpha = 1 derived),
  Complete(d)P, HyperP, muS's attention norm, nGPT's alpha ~ 1/L.
- **Findings and disagreements with papers:** `docs/findings.md`, `tests/references.py`.
  Priorities: `docs/todo.md`.

## Usage

```python
from tensor_engine import Graph, derive, parameterize, Adam, format_table

g = Graph()
d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "relu")
h = g.act(g.linear(h, n, "W_h"), "relu")
g.loss(g.linear(h, d_out, "W_out"))

d = derive(g)                      # gauge-invariant exponents + diagnostics
print(format_table(parameterize(d, ADAM)))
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
