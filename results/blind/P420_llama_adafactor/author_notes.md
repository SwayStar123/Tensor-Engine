# P420_llama_adafactor: author notes — STATUS: FROZEN

Engine descriptor: `tensor_engine.ADAFACTOR` = `Chain(Clipped(Elementwise(power=2, moment="factored"), 1.0),
"adafactor")` (update_norms.py): factored V = r c^T / sum r from EMAs of row / column sums of g^2 + eps (eps1 on g^2,
power 2), beta1 momentum before the normalisation, update clip U / max(1, RMS(U)/1), absolute lr (the relative step
is a separate `relative.Relative` wrapper, not used), no scale_parameter, no eps2, constant beta2 with Adam's bias
correction (not 1 - t^-0.8). Vectors run the same rule as a 1 x n row. case.md writes this out. The clip is stated
as inactive (`update clipping changes no exponent`). eps in the table is eps1 (tracks g^2: e.g. lm_head 1,
tok_emb n^-2, in-block matrices L^-2 n^-2 (q/k L^-2 n^-5/2), o/down n^-2).

## Model and trace (shared by P420_llama_soap / _adafactor / _lion; identical model.py)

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
