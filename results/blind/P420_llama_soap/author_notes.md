# P420_llama_soap: author notes — STATUS: REFUSED (declared spread on a multi-token step)

Engine descriptor attempted (engine_case.py): `Chain(Rotated(True, True, rank="one", spread=(3/4, 1/4)), "soap")`,
spread (output side, input side) = (3/4, 1/4), the measured split the `Rotated` docstring cites (~0.75 / ~0.2).
The engine accepts a spread (or a decay) only at rank "one" (`Rotated.__post_init__`), and checks a declared rank one
against the traced counts (`calculus.check_rank_one`), which refuse any step with more than one token per use.

1. rank="one" (engine/rank_one_refusal.log, verbatim):
   `ValueError: parameter tok_emb.weight: rank 'one' (rank_one_gradient): the declared counts read a gradient of rank
   32 at the base and, in the limit, its uses per step (batch x positions, summed over its uses) (base 64, exponents
   1); give rank='auto' (read off the graph) or the rank`
2. rank="auto" as that message suggests (engine/rank_auto_refusal.log, = engine/freeze.log, verbatim):
   `tensor_engine.errors.DerivationError: parameter tok_emb.weight: Rotated rank ExactRank(r=1, read=True): two-sided
   SOAP reads a spread or decay only at rank 'one'`
   The read rank is a fixed count (exponent 0, base 64), printed as `r=1` (the exponent Mono), which reads like rank
   one in the message although it is rejected as not "one" (`read_rank` returns "one" only when the base count is 1).

Smallest reproducer: any traced model whose step has >1 token, e.g. this case's engine_case.py; the refusal fires on
the first parameter (tok_emb.weight) before any architecture-specific rule is read, so it is not Llama-specific.
The only way through is a 1-token training step (batch 1 x seq 1), which degenerates attention (one key, q / k get
no gradient): not done, since it would water the case down. So a declared spread is unusable for any LM trained with
a realistic step; spread 0 / the flat full-rank SOAP (`SOAP`) would trace, but that is not the requested case.
The rank-one premise itself is in tension with an O(1)-but->1 token count: in exponent terms a fixed rank is rank one,
yet the engine requires the base count to be 1.

case.md is written for the declared-spread task (premise stated as a given) in case the engine later accepts it;
do not dispatch it while the refusal stands (no table.txt).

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
