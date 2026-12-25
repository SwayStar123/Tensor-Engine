# F200-V13: context length T — NEGATIVE (2 of 6 sub-predictions pass their preregistered bands)

Setup as in `PREREG.md` (written and pushed before any run). Width-64, 2-block pre-norm causal LM at init, plain torch
(the engine has no T derivation to execute, see the last section), T = 8..1024, V in {16, 64}, 3 seeds.
Tables: `tables.md` (preregistered Markov data), `tables_iid.md` (exploratory, i.i.d. uniform ids, run after seeing
the first tables). Scripts: `measure.py`, `analyse.py`, `engine_reading.py`. Every number is a slope in log2 T at
init or of one sign step; nothing here is a trained-model or tuned-lr result.

## Verdicts (preregistered data, bands unchanged)

| # | prediction | verdict | evidence |
|---|---|---|---|
| 1 | lr exponent in T is 0 past T ~ 1/pi | **partly: holds off the query/key maps, misses on them** | sign-step slope on T >= 4/pi within +-0.10 for emb, pos, v, fc1, fc2, readout in all 4 conditions (e.g. fc1 -0.33 -> -0.01, readout -0.21..-0.31 -> 0.00). Misses: b0_q (-0.12, both V), b0_o at V = 64 (-0.11+-0.16 and +0.11+-0.08: inside seed noise). Below 1/pi the slope is clearly nonzero (q/k -0.5..-0.8, fc1 -0.2..-0.3), so the saturation is real. |
| 2a | P_eff exponent = min(1, beta_g + beta_x) | **miss** | outside +-0.15 for 6/13 (V = 16) and 7/13 (V = 64) maps. The joint count is not the capped sum of the marginals: where one factor is coherent (value: beta_g ~ 0) the joint still grows (0.2..0.8); where both are half-coherent (fc1, V = 64: 0.52 + 0.74) the joint is 0.80, not 1. Constant-level correlations (collisions at pi) are not power-law kernels, the case the additive rule is exact for. |
| 2b | causal value: T^0 uses | **miss as registered** | the participation count of the value map grows as T^0.5..0.76 (band <= 0.15); position-wise maps are T^1.0 (pass, except b0_o at V = 64: 0.70). Keys read the same causal side and sit at 0.6..0.68. What is T^0 for the value is its *cotangent's* coherence count (beta_g = -0.09..+0.07 in all 8 cases): a post-hoc reading, not the registered statistic. |
| 2c | positional row gradient T^-1 | **pass** | -0.99+-0.04 (V = 16), -1.00+-0.01 (V = 64). |
| 3 | sum-pool: N^1 with a shared mean | **pass** | raw post-ReLU 0.93..1.00; raw embedding crosses 0.60..0.74 (N <= 1/pi) -> 0.98..0.99 (N >= 4/pi), as expected. |
| 3 | sum-pool: N^1/2 centred | **miss by band on the registered data** | centred embedding 0.34..0.35 on N <= 1/pi (band 0.4..0.6); centred ReLU 0.47..0.54 at small N but 0.30..0.34 at N >= 4/pi. With i.i.d. ids (exploratory) the embedding gives 0.51..0.53 and 0.48: the miss there is my chain's anticorrelation (cur + {1,2,3} mod V sweeps the vocabulary, so short windows hold nearly no repeats). The centred ReLU stays at 0.34..0.42 at large N with i.i.d. ids too: unexplained (the mean is a held-out estimate; not investigated). |

Control (RoPE, no table): non-query/key verdicts are unchanged (same passes, same 2a/2b misses). Queries and keys do
not saturate: slope -0.16..-0.26 on T >= 4/pi for all four q/k maps at both V (learned positions: -0.05..-0.12), and
the key's beta_g rises to 0.8..1.0 (learned: 0.4..0.5). Consistent with a per-position rotation removing the shared
component across positions; so prediction 1 as stated ("every parameter") fails under RoPE.

Deviations from the preregistration: (i) the centred ReLU uses a held-out batch's mean; the registered per-sequence
centring pins the N = T sum to zero (reported as `relu_centred_per_sequence`, slopes meaningless past N ~ T/4).
(ii) pi = 1/V holds for the chain's stationary law only; its collisions at lags below ~V/2 are near zero, which
weakens every "T <= 1/pi" column. The i.i.d. rerun is exploratory and changes no verdict above; with it, 2a misses
drop (29 -> 15 `NO` cells overall) and the RoPE q/k miss on prediction 1 stays.

Not tested: trained models, tuned-lr transfer across T, Adam with eps > 0, widths other than 64, heads > 1,
batch other than 4. Slopes over 3..8 octaves at one width cannot separate T^0 from logs.

## The engine's current reading of the T axis (master bbf02df)

T is not a derived axis (`AXIS_SYMBOLS`: width, depth, batch, tokens). It enters as three *declared* growths of
`Graph(seq=, positions=, uses=)`: `seq` (key positions attention mixes over), `positions` (P_eff of a weight
gradient) and `uses` (hard per-step count); `effective_positions.collisions` computes a P_eff number at one shape but
no exponent. `engine_reading.txt` (Adam, one pre-norm attention block):

- nothing declared, or P_eff fixed with uses = seq: every lr is seq^0; eps carries seq^-1/2 on ln, W_q, W_k, W_v.
  This matches prediction 1's saturated regime, by declaration.
- P_eff = uses = seq: lr = min(seq^1/2 n^-1, n^-1/2) on every matrix, the same for W_v as for the position-wise
  maps, and the engine reports that the branch is undecided by the declared inputs.

So the engine has no rule for where P_eff saturates (1/pi), none that distinguishes the causal value or the
query/key side from position-wise maps, and no positional-row count; the measured q/k behaviour under RoPE and the
value's intermediate count (T^0.5..0.76) are not expressible by one graph-wide `positions`.
