# F200-D09: dynamic soundness hunt over geometry choices

Master bbf02df, verified core built (`libtecore.so`), CPU, float32. Verdict: **NEGATIVE** on the three stated
invariants; one low-severity executor finding (F1). No engine, test or doc edits.

## What ran

| Script | Invariant | Coverage | Result |
|---|---|---|---|
| `h1_gauge.py <model> <preset>` | function-space scales agree across gauges | `mlp`/Adam, `deep_transformer` prenorm/Adam, normalized/NGPT, prenorm/HYPERP, normalized/SYNTHESIS; widths 1x, 4x, 16x; muP vs `UnitInit` (`unit=True`); init RMS and 32-step change of every recorded tensor | width slopes (log4 of 16x/4x) agree across gauges: max gap 0.02 (init), 0.06 (32-step change, one seed) |
| `h2_radius.py` | sphere radii hold over 32 steps | 7 model x preset pairs x 2 gauges x lr 1e-2 and 1.0; 2 to 14 sphere groups each, per-matrix normalised and per-row raw, both sides | worst relative radius drift 2.0e-7 (float32 rounding), while weights moved 9% to 139% |
| `h3_unit_constants.py` | unit constants = closed form / quadrature | 16 activations (2 refused by the derivation: `exp`, `sqrt`), independent `scipy.integrate.quad` of sqrt(E f(z)^2) | constants agree to <= 2e-6 relative; executed init RMS within 2% of 1 on a dense unit-RMS input (one init) |
| `h4_edges.py` | edges | zero row on a per-row sphere; tied embedding under the sphere presets | F1; tied radii hold (ngpt 9e-8, synthesis 1e-8); tied + normalized stream + unit gauge is refused loudly |

## F1 (low): a zero vector on a sphere is frozen silently

```python
w = torch.nn.Parameter(torch.randn(4, 6)); w.data[0].zero_()
o = EngineOptimizer([dict(params=[w], lr=0.1, eps=1e-12, betas=(0.9, 0.99), optimizer=ADAM, direction="adam",
                          sphere=True, per="row", step="raw", name="w")])
# 32 steps of a loss with a nonzero gradient on row 0
```

Got: row norms `[0.0, 2.64, 1.81, 3.26]`: row 0 has a gradient every step and never moves. Expected: a refusal, as the
Stiefel path gives for the same input (`torch_optim.py:290`, "stiefel needs a nonzero init").
Where: `tensor_engine/torch_optim.py:448` records radius 0 as the init norm; the retraction `_onto`
(`torch_optim.py:50-60`, zero-norm guard at 53) then scales every later step by 0 / norm.
General fix: in `_step_matrix`, refuse any sphere vector (matrix, or row / column on its side) whose init norm is zero,
with `UnsupportedMeasurementError`, for every constraint, not only Stiefel. Reached here only by a hand-built group; no
preset in this run put a zero-init parameter on a sphere (not searched exhaustively).

## Not findings

- HYPERP / SYNTHESIS 32-step changes grow about n^0.1 to n^0.2 between widths 64 and 256 where the rules say Θ(1);
  identical in both gauges, so not a gauge disagreement. One seed, small widths: unexplained, not investigated.
- `GraphModel.forward(inputs=...)` accepts dense data for a one-hot input (documented); my first `h3` run did that
  and read RMS sqrt(fan_in). The rerun declares the input `DENSE`.

## Limits

One seed per cell, widths <= 256, depth ratio 1, CPU float32 only. Batch, duration and depth axes, Stiefel,
spectral-ball, tangent steps, QK-clip and half precision were not exercised. Slope bands are eyeballed (0.25 flag),
not calibrated nulls.
