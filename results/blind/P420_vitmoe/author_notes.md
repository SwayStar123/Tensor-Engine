# vitmoe author notes (not shown to blind agents)

Frozen at origin/cl-train-v43 (`engine/commit.txt`), one runner job, exit=0.

## Trace

- `trace(build, example, None, {"image": "BCHW"}, axes={"width": (32, 64), "depth": (1, 2), "experts": (4, 8)})`,
  example batch 2 x 3 x 8 x 8; `derive_for(graph, ADAM)`, `parameterize(derivation, ADAM)`; default assumptions,
  no geometry, no `free=`.
- The class token traces (`torch.cat` of the expanded parameter, head reads `[:, 0]`); no mean pooling needed.
- The experts axis traced from the builds (no refusal): the dispatch (softmax router -> topk -> renormalise ->
  `repeat_interleave` + gathered `up[ids]` / `down[ids]` + `bmm`, = `tests/test_frontend_moe.py`'s batched dispatch)
  becomes one `route` over `grouped` members per block. Axis name `experts` (the frontend test calls it `members`).
- torch names = engine names (`engine/names.json` identity).

## Concessions

- Experts have no biases: per-member biases are refused by the frontend ("a tensor gathered by member is not a
  (members, out, in) parameter (per-member biases and computed member tensors have no grouped rule)",
  test_frontend_moe). V-MoE's expert MLPs do have biases; the routed computation is otherwise faithful.
- "Softmax over the selected experts" is written as softmax over all N, top-k, renormalise (identical function;
  the form the tracer recognises).
- Expert hidden = 2 x width (ViT uses 4x) to keep the trace small.

## Knobs

None: `derivation.factors` is empty and every multiplier column is 1. The engine's derived multipliers are carried by
parameters (lint `gauge`): the score multiplier n^-1 vs the source's fixed 1/sqrt(head_dim) = n^-1/2 is carried by
q / k (init n^-3/4, lr n^-5/4, eps n^-5/4 — the sqrt(head_dim) reparameterisation of `test_sqrt_d_attention_...`),
and the route's L^-1 residual factor by `moe.down` (init/lr L^-1), as for `attn.proj`.

## Engine output worth a look

- `attn.k.bias`: `-` everywhere (dead: softmax-invariant). Kept in the source on purpose (standard ViT).
- `moe.router.weight*`: init held at n^-1 (`not_maximal`, issue): the coupled derivation's residual-stream gradient
  fixed point diverges on joint width x experts rays ("s[blocks.stream] = max(...) has no finite least solution: on
  rays such as experts=2, width=3 ..."); maximality not checked (table asterisk). Its eps is
  L^-1 experts^(-1/2) n^(-1/2) while the head (also a readout, init n^-1, lr n^-1) has eps 1 — worth checking the
  router's width eps against the blind answer.
- Experts axis: no lr / init dependence on N anywhere; only eps carries experts^-1/2 (router, up, down: exposure k/N),
  and the dense parameters are N-independent. Lint `starved` notes the exposure falls as 1/N.
- `vanishing` lints: q/k scores' head-specific init part and the router's selection margin vanish as n^-1/2 (training
  dominates; diagnostic).
- Pipeline: `engine/undetermined.txt` holds a bound method's repr (freeze.py writes `derivation.undetermined`, a
  method, not its value) — a freeze.py bug, not a case result.
