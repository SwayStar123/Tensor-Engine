# P170: per-primitive blind differential (engine at master 9ca8e43e5, `D:/wt/base-blind4`)

Method as P157 (pipeline `results/blind/pipeline/`, `BLIND_P=P170`):
- 36 probe networks in 12 groups (`models/prim_<group>.py`, cases `cases_prim.py`, setups `setups_prim.py`, coverage
  `prim_coverage.md`): embedding (256 ids) -> the primitive (between two n x n linears when it has no parameters) ->
  untied readout; width (256, 512), 8 x 16 tokens; streams group adds depth (1, 2); vision group 8x8 images.
- Originals call the engine's traced functions where the frontend needs them (`prim_originals.py`); copies inline
  them as plain torch; `equiv.py` exact on all 36 (dropout: same class, masks differ, init/shapes checked).
- Engine answers frozen first (AdamW + SGD + per-op forward / gradient / change exponents); astra and sol at xhigh,
  sandboxed (canary 4/4 blocked; every log 0 exec attempts); blind Opus normaliser + blind Opus referee with probes.
- Table T (per-tensor exponents): the engine's gradient column is its training-scale gradient, not the init value
  the prompt asked for (combine D1, routing D2/D3, streams Hyper D3). A prompt/convention defect, not an engine loss.

## Results per group (cells after canonicalisation; engine label in `pipeline/briefs/P170-<g>-mapping.txt`)

| group | probes | cells | AGREE | DIFF | disputed -> winner (unblinded) |
|---|---|---|---|---|---|
| linear | Linear(+bias), Grouped (Conv1d groups) | 158 | 156 | 2 | b.bias σ: engine 1 vs default n^-1/2: both valid (free choice) |
| affine | Gain, Scale, Offset | 200 | 200 | 0 | none (no referee) |
| norm | RMSNorm, LayerNorm, head RMSNorm, FeatureMean | 358 | 311 | 14 | **FeatureMean: engine loses** SGD η tok/a/b, AdamW b η, Table T grad (high); out init (medium) |
| elementwise | Act x4, Mul, Add, Lerp (scalar w) | 400 | 398 | 2 | Lerp w SGD η: fixed rate (engine = astra) vs sol's two-phase; same class as routing D1 |
| combine | Concat, Dropout, Detach, Mix | 299 | 298 | 1 | Mix gate Table T grad: engine shows trained scale (convention) |
| attention | written-out, causal SDPA, window mask | 294 | 294 | 0 | none |
| scores | ScoreBias (T5 table), SinkSoftmax, Rope | 331 | 331 | 0 | none |
| sequence | Scan (cumsum), ShortConv, DeltaRule | 251 | 251 | 0 | none |
| pooling | PositionReduce, Pool | 155 | 155 | 0 | none |
| routing | MoE (Route+FeatureSoftmax+Grouped), group softmax | 156 | 152 | 4 | router SGD η: engine's fixed n^-1 correct as one exponent (sol/astra two-phase); Table T convention |
| streams | Residual, Hyper (Sinkhorn mHC), DepthRead | 322 | 273 (incl. n-only) | 48 (+1 n/c) | **DepthRead: engine loses** depth factors, ε depth factors, Table T (high); blocks.0.query and Hyper mixing.weight at L=1 have zero gradient but are sized (P157 class) |
| vision | MaxPool, Upsample, Unfold | 363 | 345 | 18 | bias σ free choice (engine 1, others default) |

## Engine losses (routed to HoE a4d21154dcaabf76b and AFTER_TRAIN)
1. **Feature-mean backward** (norm/FeatureMean, high): engine reads ∂ℓ/∂m n^(1/2) (truth Θ(1)); SGD η tok/a/b n^(1/2),
   n^(-1/2), n^(1/2) -> n, 1, 1 (engine rates degenerate: m slope -0.42); AdamW b η 1 -> n^-1/2; out init -> n^-1
   (medium). `feature_reduce.py:22` ALIGNED_CHANGES, `:61` coherent=True + linear backward alignment.
2. **Depth read** (streams/DepthRead, high): zero-query reads are Θ(1/k); engine gives no depth factors (logit change
   per step ~1/K, slope -0.8; winners flat); ε depth factors wrong; SGD query η n^-1 -> L n^-1 (medium-high).
3. **Zero-gradient parameters sized** (P157 class, new instances): DepthRead blocks.0.query, Hyper mixing.weight at
   L = 1 (gradient ~1e-27).

## Frontend findings (no coefficient)
- `nn.Conv1d(groups=4)` on a transposed token sequence fails the graph check (transpose dropped); per-token reshape
  traces. `torch.lerp` with a length-n weight refused ("scalar parameter storage shape varies"). ALiBi-style fixed
  bias refused (`frontend.py:4499`). Zero has no plain-torch probe.

## Files
Prompts `results/pro_prompts/P170_blind_<group>.md`; answers `results/pro_answers/P170-<group>-{engine,astra,sol}.txt`
(per-probe engine files `P170-prim-<group>-<probe>-engine.txt`); `results/blind/P170_<group>_{cells,mapping_and_notes,
verdicts}.md` (verdicts for linear, norm, combine, routing, streams).
