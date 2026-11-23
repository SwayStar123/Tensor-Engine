# P420 neox: author notes (not shown to blind agents)

Engine commit: 10bb50fd5e38 (origin/cl-train-v43). Trace: `axes={"width": (32, 64), "depth": (1, 2)}`, ids (2, 16),
`derive_for(graph, ADAM)`, `parameterize(d, ADAM)`, default assumptions, multiplier-free gauge.

## Status: partially frozen

`engine/table.txt` (and rules.json, stated.txt, lint.txt, names.json) is written and covers every parameter of case.md
(names.json maps torch names 1:1, blocks to `layers.0.*`). `freeze.py` then exits 1: computing
`derivation.undetermined` (the uniqueness report) raises

    ValueError: cannot capture final desiderata: variables absent from solver call: Dlocal[layers.0.attention.key.bias],
    Dlocal[layers.0.attention.key.weight], Dlocal[layers.0.attention.query.bias], Dlocal[layers.0.attention.query.weight],
    Dlocal[view], Dlocal[view_1], Dshared[...same...], F[...same...], mu[...q/k weight and bias...],
    sigma[layers.0.attention.key.weight], sigma[layers.0.attention.query.weight]

(`uniqueness.report` -> `claims/solver_certificates.capture`). So `undetermined.txt` is missing. Probe (through the
queue): the same model with rotary removed (plain q, k into SDPA) derives the same "exchange midpoint" q/k trade and
`undetermined()` succeeds; so the crash needs rope (here partial rope: slice, rotate, cat). `view`/`view_1` are the
q/k head reshapes. Full rotary (ROTARY_PCT = 1) could not be probed: its empty pass-through slice is refused at trace
(`getitem_4: dimension 'f0': base_size must be a positive integer`), a second, minor frontend gap (Pythia's own
rotary_pct is 0.25, so the case is unaffected). Repro: this directory's model.py + engine_case.py.

## Concessions for traceability (each numerically identical or a standard equivalent form)

1. **RoPE tables computed in forward** from an `inv_freq` buffer (`outer(arange(T), inv_freq)`, `cat`, `cos`, `sin`),
   as current HF GPTNeoXRotaryEmbedding does. Cached cos/sin buffers are refused: "x * cos + rotate_half(x) * sin
   with growing tables is not rope: its tables are not computed as cos and sin of an angle law".
2. **Causal mask via `F.scaled_dot_product_attention(..., is_causal=True, scale=1/sqrt(head_dim))`** (HF's sdpa path)
   instead of HF eager's `masked_fill` on a `bias` buffer: `masked_fill` is an unsupported op.
3. **Separate q/k/v Linears instead of NeoX's fused `query_key_value`.** Two engine failures with the fused weight:
   - NeoX's real layout (per-head interleaved: `qkv.view(B, T, heads, 3*head_dim)`, then `split(head_dim)`) breaks
     the frontend's graph check with an internal error instead of a refusal or a correct trace:
     `FrontendError("graph check could not run an engine op: The size of tensor a (4) must match the size of tensor b
     (16) at non-singleton dimension 3")` (with rope; without rope: `shape '[2, 4, 32]' is invalid for input of size
     1024`). Likely an engine bug (the reshape regrouping of the interleaved slices).
   - A blocked fused layout (GPT-2 c_attn style: `split(C)` then per-tensor view) traces; table kept in
     `fused_qkv_run/table.txt`. The engine gives the one fused tensor one rule: q/k's (init n^-3/4, lr n^-5/4) for all
     three slices including v, and `attention.dense` compensates (init L^-1 n^-1/4, lr L^-1 n^-3/4, wd L n^3/4).
     Self-consistent under a one-rule-per-tensor constraint, but it makes the blind comparison ill-posed, so the case
     uses separate projections. Same uniqueness crash there.
   The distinguishing feature (parallel residual, two LayerNorms on the same stream) is kept exactly.
4. HF GPTNeoX init (normal std 0.02 for Linear/Embedding, zero biases, LayerNorm 1/0) written explicitly; Pythia's
   small_init / wang_init schemes not used (base init is just a base constant here).

## Engine answer notes

- No knobs: `derivation.factors` empty, every multiplier column 1, no `free=`. The 1/sqrt(head_dim) score scale is a
  fixed traced multiplier n^-1/2 against a derived n^-1; lint: "fixed multipliers 'scaled_dot_product_attention_scores'
  = n^(-1/2) (derived n^-1) carried by query.weight by n^(-1/4) ..." — the extra n^-1/2 split evenly over q and k
  ("exchange midpoint": q and k trade exactly; each at the mean of its maximal points). Hence q/k init n^-3/4, lr
  n^-5/4, bias lr n^-1/4, wd n^5/4. A blind solver should report this as an open q/k trade family with midpoint pick.
- value, dense, MLP: standard muP + depth (out projections L^-1 init/lr, wd L n), eps n^-1 with L^-1 on block inputs.
- lint: liveness unchecked because the graph loads the module buffer `inv_freq` ("liveness of a graph that loads module
  buffers is open").
- Suspicious to check in the comparison: bias wd exponents (e.g. q/k bias wd n^1/4, dense bias wd L) and q/k eps
  L^-1 n^-5/4.
