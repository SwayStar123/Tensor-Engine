# F200-D05: permutation-invariant models, dynamic soundness hunt

Master `bbf02df`, verified core built (`tools/build_core.py`), Adam, MSE, width probes (8, 16). No engine, test or doc
edits. One finding; everything else was "equal table or refusal". Raw outputs: `out/`.

## Finding 1: a pool written as a constant-weight Linear is derived as a zero-mean draw (sqrt(fan_in) under-read)

`repro_const_linear.py` (output `out/repro_const_linear.txt`): `relu(phi(x))` pooled over the width axis, then a
trained `out`.

| spelling | derived forward of the pooled value | executed (64 -> 1024) | `out.weight` eps |
|---|---|---|---|
| `h.mean(-1, keepdim=True)` | `1` | n^-0.02 | `1` |
| `nn.Linear(width, 1)`, weight `1/width`, frozen | `n^(-1/2)` | n^-0.02 | `n^(-1/2)` |
| same, trainable | `n^(-1/2)` | n^-0.02 | `n^(-1/2)` |

- Got: the two spellings of one function give different tables, and the Linear spelling's forward exponent is wrong
  by n^(1/2) at init. `init_` keeps the weight constant (std 0, mean 1/n), so the executed model is the mean pool.
- Expected: equal tables, or a refusal.
- Not silent: the trace classifies the weight (`init_law` = `const`) and the derivation states `undrawn init read as a
  draw` (`tensor_engine/assumptions.py:803`), which names this sqrt(fan_in) excess. But the premise is false here by
  facts the engine already holds: the weight is a constant, and its input `relu(...)` has a derived nonzero shared
  mean (the `mean` spelling records `feature-reduction init mean`).
- Where: `tensor_engine/defn/matrix.py:209-211` adds the premise for every undrawn weight and keeps the random-matrix
  (CLT) forward reading regardless of the input's mean.
- General fix: where `init_law` is `const`, read the contraction as the feature reduction it is (the coherent /
  zero-mean verdict of `provenance.feature_mean` on its input, as `feature_reduce` does) instead of the CLT reading;
  keep `undrawn init read as a draw` only where that verdict is zero-mean or the law is a kept non-constant tensor.
  No new case: a constant row is a one-row table over features.
- Impact seen: Adam eps of the downstream weight is n^(1/2) too small relative to the gradient it is added to. The
  same reading applies to any constant-init weight on a nonzero-mean input (a sum/mean pool as a Linear, 1x1 conv).

## Set size premise (centred vs shared mean): stated

`count_premise.py` (Graph API, growing count `seq`; `out/count_premise.txt`):

- mean of `x` or `tanh(x)`: derived N^-1/2, executed N^-0.50 centred, N^0 with input mean 1. The derivation states
  `independent data coordinates` (`tensor_engine/provenance.py:838`: dense data is sign-symmetric). Premise stated;
  the shifted run violates it.
- mean of `relu(x)`: derived N^0 (coherent), executed N^0 either way.
- sum with no free factor: refused (`Infeasible`, out must be O(1)).
- With a trainable weight upstream or downstream of a growing-count pool, every spelling refuses ("parameter-gradient
  position counts are not represented"), so the trained non-centred case cannot be mis-derived through `trace`.
- Nit: the frozen-encoder run (`requires_grad_(False)`) gets the same "upstream trainable parameters phi.weight"
  message.

## Spelling grids (equal or refused)

| script | model | spellings | tables | result |
|---|---|---|---|---|
| `deepsets.py` | DeepSets, fixed N | 36 | 1 | sum, torch.sum, loop add, cumsum[-1], mean, sum/6 equal; 30 refused |
| `gnn.py` | GNN, fixed graph | 23 | 1 | index_add (3 forms), scatter_add, one-hot matmul, degree and GCN normalisations equal; rest refused |
| `dense_and_pma.py` | dense adjacency as buffers | 5 | 1 | `A @ h`, row-normalised, `/deg`, GCN, index_add equal, and equal to `gnn.py`'s |
| `growing_set.py` | N = width, trainable or frozen phi | 13 | 0 | all refused |
| `raw_and_feature.py raw` | pool raw data over N = width | 11 | 0 | all refused, centred and shifted |
| `raw_and_feature.py feat` | pool over width | 11 | see below | Finding 1 |

`raw_and_feature.py feat`: `sum` and `mean` differ only by the gauge the sum forces (relu: phi std n^-1, lr n^-1;
tanh: phi std n^-1/2), consistent.

Refused throughout: every max form (amax, max, max_pool, topk, sort, argmax-gather, masked amax), logsumexp (fixed N:
"non-finite literal inf"; growing: order statistic), scatter_reduce, einsum/matmul with ones over positions.

## Not covered

- Max pooling (PointNet) and logsumexp: no table to compare, every spelling refuses.
- Set-transformer pooling: all 12 spellings refused at the seed query (`nn.Linear on a constant`, `matmul with a
  parameter used directly`, MultiheadAttention layouts). No derived table was obtained, so PMA is untested.
- SGD, depth, and trained-model execution were not run. `gnn.py`'s first-pass dense-adjacency refusals were my
  harness (a global float32 table); `dense_and_pma.py` redoes them.
