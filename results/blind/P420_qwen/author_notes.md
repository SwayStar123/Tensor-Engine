# P420 `qwen`: author notes (not shown to blind agents)

- Status: frozen, nothing refused. Growing head count at fixed head dim traced directly (head dim 8, query heads
  n/8, kv heads n/16, group 2; builds at width 32, 64, 128 and depth 1, 2). No fallback to growing head dim needed.
- Engine commit (engine/commit.txt): 3fbcfef (the P420 pipeline commit on top of origin/cl-train-v43 10bb50f).
- Trace: `trace(..., None, {"idx": "BT"}, axes={"width": (32, 64), "depth": (1, 2)})`, example (2, 16) token ids;
  `derive_for(graph, ADAM)`, `parameterize(d, ADAM)` with the default gauge (MultiplierFree). Engine names equal
  torch names (names.json).
- Faithfulness concessions: RoPE tables are fixed buffers over the full sequence (inputs must be SEQ long; torch.fx
  cannot slice a buffer by a traced length), as in `model_zoo.torch_models.Llama`. GQA sharing by
  `repeat_interleave` (HF Qwen3's `repeat_kv` is expand + reshape, same order). Untied head (Qwen3 >= 4B; small
  Qwen3 ties). MLP hidden 3n rather than Qwen3's ~3.4n ratio. Explicit `scale=1/sqrt(HEAD_DIM)` (= sdpa default,
  Qwen3's `head_dim**-0.5`).
- Knobs: none. derivation.factors is empty (rules.json `factors: {}`), every table multiplier is 1, no `free=`.
- Table highlights to compare against the blind answer:
  - k / v (n/2 x n, kv heads grow) get hidden rules (init n^-1/2, lr n^-1), like q.
  - q_norm / k_norm gains (length 8, fixed): init 1, lr 1, eps L^-1 n^-1/2 (vs L^-1 n^-1 for the width-sized
    attn/mlp norm gains). Rests on the stated "broadcast gradient mean at blocks.0.attn.q_norm.weight" (training
    mean over heads "at most O(1)", an upper bound). Worth a look in the differential.
  - wd column: n for matrices (lr*wd = Theta(1)), L n for o / down (lr L^-1 n^-1); 1 for embed and gains.
  - eps: matrices inside a block L^-1 n^-1, o / down n^-1 (no L), head 1, embed n^-1.
- Lint (engine/lint.txt): gauge findings only. q.weight and k.weight are each scale-invariant through QK-norm (drift
  O(n^-1/2) per step, no restoring force without wd); q_norm / k_norm gains trade a scale c / c^-1 (drift O(1) per
  step); the usual stream / head-norm gauges.
- Pipeline issue (not this case): `engine/undetermined.txt` holds the repr of the bound method
  `DesiderataReport.undetermined` (freeze.py writes `getattr(derivation, "undetermined")` without calling it), 419 KB
  of Derivation repr, not the undetermined list.
