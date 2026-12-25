# F200-V23d: GCN / GAT width (and node-count) exponents, blind vs engine

Master bbf02df, verified core built (GMP 6.3). Blind table committed first (`blind.md`, commit before any engine run).
Engine: `derive.py` (tables in `engine_output.txt` (GCN), `engine_output_gat.txt`). Check: `run_checks.sh` ->
`coord_results.jsonl`, `coord_plant.json` (exact-SVD Muon, signSGD = engine LION, 10 full-batch steps, 64 nodes,
widths 64..1024, 3 seeds; slope of log RMS(Δ layer output) vs log n).

## Width exponents (init std / lr; multiplier 1 everywhere): blind = engine in every cell

| param | init | SGD | AdamW | sign | Muon |
|---|---|---|---|---|---|
| fc1 (d_in→n) | 0 | +1 | 0 | 0 | +1/2 |
| fc2 (n→n) | -1/2 | 0 | -1 | -1 | 0 |
| head (n→c) | -1 | -1 | -1 | -1 | -1/2 |
| GAT score readouts att_src/att_dst (n→2) | -1 | -1 | -1 | -1 | -1/2 |

No disagreement, so there was nothing to adjudicate. The coordinate check validates the shared rule:
- GCN, all 4 optimizers: every layer's slope is in [-0.14, +0.04] (3/3 seeds). Planted fault (AdamW hidden lr n^0):
  fc2 slope +0.76..+0.79, so the check sees a wrong exponent.
- GAT AdamW / sign / Muon: slopes -0.43..+0.32 and seed-dependent, with no consistent ±0.5 or ±1. Consistent with the rule
  but noisy (attention at 64 nodes).
- GAT SGD: every layer drifts negative (-0.10..-0.75, growing across seeds). Inconclusive and open: not
  the -1 of a wrong integer exponent, and not flat. Not investigated (time).

## Engine refusals (findings)
- Node count as an axis: refused ("the index table grows with a scaling axis; its row counts' (degrees') law would
  set the exponent, and no rule reads it"). Blind node exponents (all 0 under mean loss with normalised aggregation)
  are untested.
- GAT as written (segment softmax by index_add): `exp` of an unbounded score refused (sound). Dense masked softmax:
  only full / causal / windowed masks are read, so a general adjacency is refused. GAT's additive score d_i + s_j
  (size-1 transpose, constant-feature cat or pad) is not expressible either. What was derived is therefore a GAT-like
  layer: a causal-window graph and a rank-2 bilinear score leaky(q_i·k_j) with q, k read from width to 2.
- Global `max` (softmax shift) on a non-token layout refused.
