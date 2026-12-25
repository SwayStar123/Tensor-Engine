## Coverage

108 (graph, optimizer) pairs: 96 compared, 12 not answered by the limit. Rows: agree 20543, convention 408, refused 204, onset 57, real 30, nondegeneracy 21.

Not answered (both optimizers each):

- `lookup_mlp`: input 'tokens' has a width-growing dim
- `readout_into_stack`: MissingBaseDepth: 'mid'
- `two_stage_stack`: MissingBaseDepth: 'a'
- `cat_norm`: concat cat along features is not executed
- `prenorm_attention_block`: input 'x' has a width-growing dim
- `attention_heads_and_dim`: a sum over ['head_dim', 'heads'] reads one source through ['W_k__0', 'W_k__0@heads']: the correlation of a CLT fluctuation with its own summands is no

## Real rows and the width sweep

Slope: log-log fit of the 3-seed RMS over widths 64..1024 (top3: the three largest). meas/TP: measured RMS at width 1024 over the limit's `coef * r^e`.

| graph | opt | row | engine | TP | slope (top3) | per-seed | meas/TP | right |
|---|---|---|---|---|---|---|---|---|
| transformer_plain | sgd | delta scores0 @1 | 0 | -1/2 | -0.55 (-0.60) | -0.57, -0.39, -0.65 | 0.74 | TP |
| transformer_plain | sgd | delta probs0 @1 | 0 | -1/2 | -0.52 (-0.63) | -0.58, -0.32, -0.65 | 0.69 | TP |
| attention_block_head_dim | sgd | delta scores @1 | 0 | -1/2 | -0.39 (-0.22) | -0.39, -0.38, -0.41 | 1.23 | TP |
| attention_block_head_dim | sgd | delta probs @1 | 0 | -1/2 | -0.41 (-0.25) | -0.41, -0.34, -0.45 | 1.36 | TP |
| transformer_glu | sgd | delta scores0 @1 | 0 | -1/2 | -0.59 (-0.61) | -0.66, -0.50, -0.62 | 0.73 | TP |
| transformer_glu | sgd | delta probs0 @1 | 0 | -1/2 | -0.61 (-0.64) | -0.72, -0.50, -0.64 | 0.63 | TP |
| attention_head_dim | sgd | delta scores @1 | 0 | -1/2 | -0.45 (-0.44) | -0.52, -0.23, -0.50 | 0.90 | TP |
| attention_head_dim | sgd | delta probs @1 | 0 | -1/2 | -0.42 (-0.47) | -0.55, -0.19, -0.41 | 1.00 | TP |
| shared_kv_attention | sgd | delta W_k @1 | 0 | -1/2 | -1.01 (-0.90) | -1.08, -0.91, -0.94 | 1.45 | TP |
| shared_kv_attention | sgd | delta k_shared @1 | 0 | -1/2 | -1.01 (-0.90) | -1.08, -0.91, -0.94 | 1.45 | TP |
| shared_kv_attention | sgd | delta v_shared @1 | 0 | -1/2 | -0.52 (-0.79) | -0.47, -0.43, -0.61 | 0.74 | TP |
| shared_kv_attention | sgd | delta scores @1 | 0 | -1/2 | -1.09 (-0.93) | -1.17, -0.97, -1.01 | 1.23 | TP |
| shared_kv_attention | sgd | delta probs @1 | 0 | -1/2 | -1.16 (-1.05) | -1.27, -1.04, -1.07 | 1.37 | TP |
| shared_kv_attention | sgd | delta attn @1 | 0 | -1/2 | -0.53 (-0.80) | -0.48, -0.45, -0.62 | 0.71 | TP |
| shared_kv_attention | sgd | delta merge @1 | 0 | -1/2 | -0.53 (-0.80) | -0.48, -0.45, -0.62 | 0.71 | TP |
| shared_kv_attention | sgd | deviation scores@heads @1 | 0 | -1/2 | not measured | | | undecided |
| shared_kv_attention | sgd | deviation scores@heads @2 | 0 | -1/2 | not measured | | | undecided |
| shared_kv_attention | sgd | deviation scores@heads @3 | 0 | -1/2 | not measured | | | undecided |
| shared_kv_attention | sgd | deviation attn@heads @1 | 0 | zero | not measured | | | undecided |
| shared_kv_attention | sgd | deviation attn@heads @2 | 0 | zero | not measured | | | undecided |
| shared_kv_attention | sgd | deviation attn@heads @3 | 0 | zero | not measured | | | undecided |
| parallel_block | sgd | delta W_k @1 | 0 | -1/2 | -0.94 (-0.77) | -0.97, -0.99, -0.87 | 1.10 | TP |
| parallel_block | sgd | delta k_rope @1 | 0 | -1/2 | -0.94 (-0.77) | -0.97, -0.99, -0.87 | 1.10 | TP |
| parallel_block | sgd | delta k_rep @1 | 0 | -1/2 | -0.94 (-0.77) | -0.97, -0.99, -0.87 | 1.10 | TP |
| parallel_block | sgd | delta v_rep @1 | 0 | -1/2 | -0.49 (-0.49) | -0.52, -0.54, -0.39 | 0.91 | TP |
| parallel_block | sgd | delta scores @1 | 0 | -1/2 | -1.03 (-0.80) | -1.07, -1.09, -0.89 | 1.05 | TP |
| parallel_block | sgd | delta window @1 | 0 | -1/2 | not measured | | | undecided |
| parallel_block | sgd | delta probs @1 | 0 | -1/2 | -1.15 (-0.96) | -1.21, -1.17, -1.03 | 1.21 | TP |
| parallel_block | sgd | delta attn @1 | 0 | -1/2 | -0.50 (-0.48) | -0.57, -0.56, -0.39 | 0.87 | TP |
| parallel_block | sgd | delta merge @1 | 0 | -1/2 | -0.50 (-0.48) | -0.57, -0.56, -0.39 | 0.87 | TP |

## Open rows (`nondegeneracy`: the limit run did not tell a stated training-built mean from zero)

| graph | opt | row | engine | TP | slope (top3) | meas/TP |
|---|---|---|---|---|---|---|
| shared_kv_attention | adam | grad W_k @1 | 0 | -1/2 | -1.11 (-1.13) | 10.67 |
| shared_kv_attention | adam | grad W_k @2 | 0 | -1/2 | -1.10 (-1.12) | 1.16 |
| shared_kv_attention | sgd | delta W_k @2 | 0 | -1/2 | -0.98 (-0.92) | 1.47 |
| shared_kv_attention | sgd | delta k_shared @2 | 0 | -1/2 | -0.98 (-0.92) | 1.47 |
| shared_kv_attention | sgd | delta v_shared @2 | 0 | -1/2 | -0.47 (-0.77) | 0.74 |
| shared_kv_attention | sgd | delta scores @2 | 0 | -1/2 | -1.06 (-0.96) | 1.24 |
| shared_kv_attention | sgd | delta probs @2 | 0 | -1/2 | -1.11 (-1.07) | 1.39 |
| shared_kv_attention | sgd | delta attn @2 | 0 | -1/2 | -0.49 (-0.79) | 0.71 |
| shared_kv_attention | sgd | delta merge @2 | 0 | -1/2 | -0.49 (-0.79) | 0.71 |
| shared_kv_attention | sgd | delta W_k @3 | 0 | -1/2 | -0.96 (-0.96) | 1.46 |
| shared_kv_attention | sgd | delta k_shared @3 | 0 | -1/2 | -0.96 (-0.96) | 1.46 |
| shared_kv_attention | sgd | delta v_shared @3 | 0 | -1/2 | -0.43 (-0.70) | 0.79 |
| shared_kv_attention | sgd | delta scores @3 | 0 | -1/2 | -1.06 (-1.00) | 1.23 |
| shared_kv_attention | sgd | delta probs @3 | 0 | -1/2 | -1.05 (-1.10) | 1.45 |
| shared_kv_attention | sgd | delta attn @3 | 0 | -1/2 | -0.46 (-0.73) | 0.73 |
| shared_kv_attention | sgd | delta merge @3 | 0 | -1/2 | -0.46 (-0.73) | 0.73 |
| parallel_block | adam | grad W_k @2 | 0 | -1/2 | -1.00 (-0.95) | 1.85 |
| parallel_block | adam | grad k_rope @2 | 0 | -1/2 | -1.00 (-0.95) | 1.85 |
| parallel_block | sgd | grad W_k @2 | 0 | -1/2 | -1.26 (-1.16) | 3.60 |
| parallel_block | sgd | grad k_rope @2 | 0 | -1/2 | -1.26 (-1.16) | 3.60 |
| parallel_block | sgd | update W_k @3 | -1 | -3/2 | -2.02 (-2.03) | 40.33 |
