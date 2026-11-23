# P420_llama_soap_default: author notes — STATUS: FROZEN

Runnable SOAP companion of the refused declared-spread case (P420_llama_soap/REFUSED.md). Descriptor: the shipped
`tensor_engine.SOAP` = `Chain(Rotated(True, True), "soap")` unchanged (rank "full" = the flat reading U V^T; the
traced counts make the engine read the rank off the graph, `declared_rank`: r = min(64 tokens, fans), a fixed
count). case.md states the executed `Rotated.execute` update (L, R EMAs with beta2, eigh(L + eps I) every 10 steps,
v in rotated coordinates, eps on sqrt(v), bias corrections; vectors run Adam) and the premises the stated.txt reading
rests on, translated to neutral words without exponents: `rank reading` (r = min(tokens, fans), inputs spanning
it), `orthogonal_flat_spectrum` + `spectrum_sized_eps` (r comparable singular values, eps sized at one),
`eigenbasis_diagonal_gradient`, `damping_above_roundoff` + `degenerate eigenbasis` (numerics).

## A spread at a multi-token step

No route found through `trace`. `Rotated` reads a spread / decay only at rank "one" (`__post_init__`), and
`check_rank_one` refuses rank one wherever the counts are declared and the base count exceeds 1; a traced graph
always declares its uses (the example's batch x positions). Counts left undeclared leave rank one stated instead,
which only a hand-built graph without `base_uses` gives, not the user's traced module; a 1-token step degenerates
attention. Not chased with a queue run. The engine-side change would be letting a spread sit on a fixed-count rank
(`ExactRank` of exponent 0) rather than only at base count 1.

## Engine output worth a look (not fixed)

- Hidden matrices (q/k aside) get lr width-independent (1), o/down L^-1; tok_emb lr n^1/2 (wd n^-1/2), lm_head
  lr n^-1/2 (wd n^1/2, eps n^1/2). Flat SOAP on a fixed rank-64 gradient: a spectral-type update.
- q / k: init n^-3/4, lr n^-1/4, eps L^-1 n^-1/4: the fixed 1/sqrt(head_dim) score scale split n^-1/4 onto each
  ("exchange midpoint"), same gauge choice as the other P420 Llama cases.
- eps: o/down 1, v/gate/up L^-1, gains L^-1 n^-1 (final n^-1).
- `eps below the trained gradient` stated: eps sized at an onset reading below the trained gradient falls relative
  to it along width; the engine flags that a base eps may not transfer.
- `damping_above_roundoff`: the derivation reports the roundoff floor as a width crossover (rules.json crossovers
  at ~2).
- undetermined.txt: the same sigma[attn_norm] / mu[attn.v] width and depth tradeoffs as the other cases.
- lr * wd = 1 everywhere.

## Model and trace (identical model.py to P420_llama_soap / _adafactor / _lion)

- Llama-style: pre-RMSNorm (gain), RoPE, bias-free linears, SwiGLU (hidden floor(8n/3)), untied embedding / head,
  final RMSNorm. Width axis: 4 heads fixed, head_dim = n/4 grows. Trace axes width (32, 64) (+ third build 128),
  depth (1, 2); step 4 x 16 = 64 tokens (`{"idx": "BT"}`).
- Traceability concession: the first version kept RoPE's cos / sin tables as cached buffers (the model_zoo Llama's
  style). With a growing head_dim the frontend refuses that verbatim:
  `FrontendError: add: x * cos + rotate_half(x) * sin with growing tables is not rope: its tables are not computed as
  cos and sin of an angle law (e.g. they are read from cached buffers)`. The frozen model computes the tables in
  forward from `arange(seq)` x the `inv_freq` buffer (same values, standard HF style), so the architecture is
  unchanged.
- Attention uses `F.scaled_dot_product_attention(..., is_causal=True, scale=1/sqrt(head_dim))`: Llama's fixed
  1/sqrt(d_head) scale is kept, not made free.
- Knobs: the engine exercised none (no `factors.txt`, every multiplier 1, no `free=`). `ATTN_RESIDUAL` /
  `MLP_RESIDUAL` (= 1) were added as named scalars in case the engine derived branch factors; it put depth into
  o / down init and lr (L^-1) instead, so they stay fixed and case.md lists no knobs.
- Torch names equal engine names (`names.json`).

## Engine output worth a look (not fixed)

- q / k: init n^-3/4, lr n^-5/4, wd n^5/4. The lint says the fixed score multiplier n^-1/2 (derived n^-1) is
  carried by q and k by n^-1/4 each ("exchange midpoint" stated: q and k trade exactly, the engine takes the midpoint).
  A blind solver may split the missing n^-1/2 differently (all on one of q / k): an exact gauge, not a bug, but it
  will show as a q / k mismatch.
- undetermined.txt: a depth and a width `Tradeoff` between sigma[attn_norm] and mu[attn.v] (engine pick 0; the
  alternative moves the scores by -2), i.e. a degenerate direction the engine resolved by its own choice.
- lint: `[unchecked] liveness: the graph loads module buffers ['blocks.0.attn.inv_freq']` (open item, docs/todo.md);
  stated `declared P_eff = 1` for sign-like updates although each step has 64 tokens (a fixed count, no exponent
  effect).
- wd is the inverse of lr everywhere (lr * wd = 1, the engine's "update" decay radius), incl. the norm gains (wd 1).
