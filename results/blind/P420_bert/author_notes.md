# P420 bert: author notes (not shown to blind agents)

Frozen at origin/cl-train-v43 (`engine/commit.txt`). `freeze()`: `trace(Model, example, None, {"tokens": "BT",
"token_types": "BT"}, axes={"width": (32, 64), "depth": (1, 2)})`, `derive_for(graph, ADAM)`, `parameterize(.., ADAM)`.
Default `Assumptions()`; no geometry, no `free=`. Stack found: `blocks` along depth.

## Traceability

- Tied decoder traces: `head.decoder.weight` is `tok_emb.weight` (one parameter; `names.json` has no separate decoder
  row). Token-type embedding traces as a second integer input.
- Concession: the first version read positions from a registered buffer (`self.pos_emb(self.position_ids)`, HF BERT's
  pattern). The engine refused it:
  `FrontendError: add: a parameter table read at a fixed index table (e.g. relative-position buckets) enters the
  network only added to attention scores, as a learned score bias; it is added to a tensor without (query, key)
  axes`. Positions are now `torch.arange(0, tokens.shape[1])` in `forward` (nanoGPT's pattern), which is the same
  function (MAX_POSITIONS == SEQ). The refusal itself looks like a frontend gap: a learned absolute position table
  gathered at a buffer `arange` is read as a relative-bias table. Smallest reproduction: this model.py with the buffer
  lookup.
- Attention is written out (matmul, `/ sqrt(head_dim)`, softmax, matmul); it traces.

## Knobs

None: `derivation.factors` is empty, the multiplier column is 1 everywhere, no `free=`. The fixed `1/sqrt(head_dim)`
against the derived 1/head_dim is placed by lint ("gauge") on q.weight, q.bias, k.weight at n^(-1/4) each; the tied
head's derived multiplier n^-1 is placed on `head.norm.weight` / `head.norm.bias` (init std and lr n^-1).

## Things that look suspicious (not fixed)

- Depth asymmetry: `blocks.*.attn.o.weight` / `.bias` get L^-1 (init and lr), but `blocks.*.ffn.fc2.*` get no depth
  factor. In a post-norm block the attention branch is scaled 1/L against its stream while the FFN branch is not
  (lint's gauge (attn_norm gain, fc1^-1, fc2) shows the FFN branch's ratio to its stream is depth-free). Also
  q/k/v eps carry L^-1 while o's eps does not (o's lr does). Whether post-norm wants any 1/L branch scaling at all
  (each LN re-normalises the stream, so the stream does not accumulate L branch writes) is the question this case
  probes.
- `blocks.*.attn.k.bias`: lint "dead" (softmax is invariant to it), table gives init 0 and '-' elsewhere: correct.
- `q.bias` lr n^(-1/4), wd n^(1/4): follows from the score-scale placement on q.
- Pipeline artifact: `engine/undetermined.txt` holds the repr of a bound method (`freeze.py` writes
  `getattr(derivation, "undetermined")`, which is a method on `Derivation`), not undetermined coefficients. Every
  table entry is determined except k.bias's.
