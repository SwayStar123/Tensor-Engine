# Scaling rules for the V-MoE ViT under per-tensor AdamW (width n, depth L, experts N)

This is a pure derivation; I did not run a numerical check. Exponent triples below are (width, depth, experts).

## (a) Derivation

**Rules used throughout.**
- **Update size:** Adam's step is about `lr` per entry and sign-aligned with the input, so one step on a matrix with fan-in `f` and Θ(1) inputs moves its output by `lr · f`.
- **Gradient size:** a gradient entry is (backprop signal at the layer output) × (input coordinate); `eps` tracks that product.
- **Weight decay:** one step of decay moves the layer output by `lr · wd · (P's contribution to the output)`. In the maximal-update regime that contribution equals the per-step update effect, so `wd ∝ 1/lr` for every tensor.
- **Backprop scales:** the stream gradient is `dL/dx ~ n^-1` (the head has entries ~1/n), with depth exponent 0. Anything behind a branch-output matrix picks up an extra `L^-1`.

**Stream-level parameters (`patch.*`, `cls_token`, `pos_embed`).**
- These are input-like: fan-in is fixed (48) or the parameter is the coordinate itself.
- Init is Θ(1) and lr is Θ(1) on every axis, so wd is Θ(1).
- Gradient is `dL/dx`, so eps is (-1, 0, 0).

**LayerNorm gains and biases.**
- They act coordinate-wise on Θ(1) quantities, so lr and wd are (0, 0, 0).
- Inside a block the gradient is `n^-1 L^-1`, so eps is (-1, -1, 0).
- For `ln_f` the gradient is `n^-1`, so eps is (-1, 0, 0).

**Depth, with no branch multiplier.**
- The Θ(1/L) branch scale has to live in the last linear map of each branch: `proj.weight` and `down`.
- Their init is `n^-1/2 L^-1`, and their lr is `n^-1 L^-1` so one step moves the branch by Θ(1/L).
- `proj.bias` adds straight to the stream, so its lr is `L^-1`.
- Everything upstream in the block (ln1/ln2, q, k, v, `up`, router) keeps depth exponent 0 in init and lr. Its features move Θ(1) per step, so no block goes lazy, and the effect on the stream is automatically Θ(1/L).
- Adam hides the 1/L in those upstream gradients, so their eps carries `L^-1`.
- `proj` and `down` see `dL/dx` directly, so their eps has depth exponent 0.

**`v.weight`, `up` (hidden matrices).**
- Init `n^-1/2`, lr `n^-1`, wd `n^+1`.
- Gradient is `(n^-1 L^-1) × Θ(1)`, so eps is (-1, -1, ·).
- `v.bias` has lr and wd Θ(1) and the same eps as `v.weight`.

**`q`, `k`.**
- The source fixes the logit as `q·k / sqrt(n/2)`. Once queries align with keys, `q·k ~ (n/2)·|q||k|`, so Θ(1) coordinates would give logits ~`sqrt(n)`.
- With no knob, the fix must be in the coordinates: `|q|·|k| ~ n^-1/2`. The symmetric choice is `n^-1/4` each.
- That gives init `n^-3/4`, lr `n^-5/4`, wd `n^+5/4`; biases get lr `n^-1/4`, wd `n^+1/4`.
- Init logits are ~`n^-1/2`, so attention starts uniform. This is the one place where "hidden coordinates Θ(1)" cannot hold.
- Gradient: `dL/dlogit ~ L^-1` (aligned), times `k / sqrt(d) ~ n^-3/4`, times a Θ(1) input, so eps is (-3/4, -1, 0).

**`head.weight`.**
- Feature updates align with head rows, so `W·Δh ~ n · std` and init must be `n^-1` or smaller. I pick `n^-1`.
- lr `n^-1`, wd `n^+1`. Gradient is Θ(1), so eps is (0, 0, 0). `head.bias` is all zeros.

**`router.weight`.**
- This is output-like for the same reason: its backward signal aligns the stream with its rows. Init `n^-1`, lr `n^-1`, wd `n^+1`.
- Top-k depends only on the order of the logits, so routing at init is unaffected by the smaller scale.
- Depth exponent is 0, because gate logits must move Θ(1).
- Gradient: `δ_r ~ L^-1` (difference of the two expert outputs dotted with `dL/dx`), times a Θ(1) input, times the k/N token share, so eps is (0, -1, -1).

**Experts axis.**
- The forward pass is N-independent: each token gets a convex combination of two experts, and the renormalised gate is a softmax over two logits. All init exponents are 0 in N.
- Adam is entrywise and scale-invariant, so lr and wd are 0 in N.
- Only the gradient magnitude of `router.weight`, `up` and `down` shrinks with the k/N share, so only their eps carries `N^-1`.
- Under SGD this would instead be lr ∝ N.

## (b) Assumptions and open directions

**Assumptions.**
1. Worst-case alignment after training: updates correlate with their inputs, queries with keys, features with head and router rows.
2. `dL/dlogits` is Θ(1), and the loss is a mean over a fixed batch.
3. eps is matched to the aligned (trained) gradient scale. At exact init some gradients are smaller by `n^-1/2` (q, k, router).
4. Expert gradients are read in the dense, balanced sense given in the case: gradient ∝ k/N share, direction coherent.
5. `wd ∝ 1/lr` relies on each trained tensor's contribution to its layer output being the same order as its per-step update effect.

**Open directions.**
- **q/k split:** q coordinates `n^-a`, k coordinates `n^-(1/2-a)`, with a in [0, 1/2]. I picked a = 1/4.
- **`k.bias`:** its gradient is exactly zero, because a per-head shift of all keys cancels in the softmax. Any exponents work; I mirrored `q.bias`.
- **v/proj depth split:** there is no nonlinearity between `v` and `proj`, so the `L^-1` could be shared between them. I put it all on `proj` so v's outputs stay Θ(1).
- **`head.weight` and `router.weight` init:** any width exponent ≤ -1, including zero init, is valid. I picked -1.
- **Sparse routing (N much larger than 20 slots):** an expert then gets a gradient in only ~1/N of steps while decay acts every step. Per-event gradients are N-independent, which would give eps `N^-1/2` or `N^0` rather than `N^-1`, and criterion 5 becomes ambiguous. I used the dense reading.

## (c) JSON

```json
{"axes": ["width", "depth", "experts"],
 "knobs": {},
 "params": {
  "patch.weight": {"init_std": {"width": "0", "depth": "0", "experts": "0"}, "lr": {"width": "0", "depth": "0", "experts": "0"}, "eps": {"width": "-1", "depth": "0", "experts": "0"}, "wd": {"width": "0", "depth": "0", "experts": "0"}},
  "patch.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0", "experts": "0"}, "eps": {"width": "-1", "depth": "0", "experts": "0"}, "wd": {"width": "0", "depth": "0", "experts": "0"}},
  "cls_token": {"init_std": {"width": "0", "depth": "0", "experts": "0"}, "lr": {"width": "0", "depth": "0", "experts": "0"}, "eps": {"width": "-1", "depth": "0", "experts": "0"}, "wd": {"width": "0", "depth": "0", "experts": "0"}},
  "pos_embed": {"init_std": {"width": "0", "depth": "0", "experts": "0"}, "lr": {"width": "0", "depth": "0", "experts": "0"}, "eps": {"width": "-1", "depth": "0", "experts": "0"}, "wd": {"width": "0", "depth": "0", "experts": "0"}},
  "blocks.*.ln1.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0", "experts": "0"}, "eps": {"width": "-1", "depth": "-1", "experts": "0"}, "wd": {"width": "0", "depth": "0", "experts": "0"}},
  "blocks.*.ln1.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0", "experts": "0"}, "eps": {"width": "-1", "depth": "-1", "experts": "0"}, "wd": {"width": "0", "depth": "0", "experts": "0"}},
  "blocks.*.attn.q.weight": {"init_std": {"width": "-3/4", "depth": "0", "experts": "0"}, "lr": {"width": "-5/4", "depth": "0", "experts": "0"}, "eps": {"width": "-3/4", "depth": "-1", "experts": "0"}, "wd": {"width": "5/4", "depth": "0", "experts": "0"}},
  "blocks.*.attn.k.weight": {"init_std": {"width": "-3/4", "depth": "0", "experts": "0"}, "lr": {"width": "-5/4", "depth": "0", "experts": "0"}, "eps": {"width": "-3/4", "depth": "-1", "experts": "0"}, "wd": {"width": "5/4", "depth": "0", "experts": "0"}},
  "blocks.*.attn.v.weight": {"init_std": {"width": "-1/2", "depth": "0", "experts": "0"}, "lr": {"width": "-1", "depth": "0", "experts": "0"}, "eps": {"width": "-1", "depth": "-1", "experts": "0"}, "wd": {"width": "1", "depth": "0", "experts": "0"}},
  "blocks.*.attn.q.bias": {"init_std": "zero", "lr": {"width": "-1/4", "depth": "0", "experts": "0"}, "eps": {"width": "-3/4", "depth": "-1", "experts": "0"}, "wd": {"width": "1/4", "depth": "0", "experts": "0"}},
  "blocks.*.attn.k.bias": {"init_std": "zero", "lr": {"width": "-1/4", "depth": "0", "experts": "0"}, "eps": {"width": "-3/4", "depth": "-1", "experts": "0"}, "wd": {"width": "1/4", "depth": "0", "experts": "0"}},
  "blocks.*.attn.v.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0", "experts": "0"}, "eps": {"width": "-1", "depth": "-1", "experts": "0"}, "wd": {"width": "0", "depth": "0", "experts": "0"}},
  "blocks.*.attn.proj.weight": {"init_std": {"width": "-1/2", "depth": "-1", "experts": "0"}, "lr": {"width": "-1", "depth": "-1", "experts": "0"}, "eps": {"width": "-1", "depth": "0", "experts": "0"}, "wd": {"width": "1", "depth": "1", "experts": "0"}},
  "blocks.*.attn.proj.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "-1", "experts": "0"}, "eps": {"width": "-1", "depth": "0", "experts": "0"}, "wd": {"width": "0", "depth": "1", "experts": "0"}},
  "blocks.*.ln2.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0", "experts": "0"}, "eps": {"width": "-1", "depth": "-1", "experts": "0"}, "wd": {"width": "0", "depth": "0", "experts": "0"}},
  "blocks.*.ln2.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0", "experts": "0"}, "eps": {"width": "-1", "depth": "-1", "experts": "0"}, "wd": {"width": "0", "depth": "0", "experts": "0"}},
  "blocks.*.moe.router.weight": {"init_std": {"width": "-1", "depth": "0", "experts": "0"}, "lr": {"width": "-1", "depth": "0", "experts": "0"}, "eps": {"width": "0", "depth": "-1", "experts": "-1"}, "wd": {"width": "1", "depth": "0", "experts": "0"}},
  "blocks.*.moe.up": {"init_std": {"width": "-1/2", "depth": "0", "experts": "0"}, "lr": {"width": "-1", "depth": "0", "experts": "0"}, "eps": {"width": "-1", "depth": "-1", "experts": "-1"}, "wd": {"width": "1", "depth": "0", "experts": "0"}},
  "blocks.*.moe.down": {"init_std": {"width": "-1/2", "depth": "-1", "experts": "0"}, "lr": {"width": "-1", "depth": "-1", "experts": "0"}, "eps": {"width": "-1", "depth": "0", "experts": "-1"}, "wd": {"width": "1", "depth": "1", "experts": "0"}},
  "ln_f.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0", "experts": "0"}, "eps": {"width": "-1", "depth": "0", "experts": "0"}, "wd": {"width": "0", "depth": "0", "experts": "0"}},
  "ln_f.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0", "experts": "0"}, "eps": {"width": "-1", "depth": "0", "experts": "0"}, "wd": {"width": "0", "depth": "0", "experts": "0"}},
  "head.weight": {"init_std": {"width": "-1", "depth": "0", "experts": "0"}, "lr": {"width": "-1", "depth": "0", "experts": "0"}, "eps": {"width": "0", "depth": "0", "experts": "0"}, "wd": {"width": "1", "depth": "0", "experts": "0"}},
  "head.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0", "experts": "0"}, "eps": {"width": "0", "depth": "0", "experts": "0"}, "wd": {"width": "0", "depth": "0", "experts": "0"}}
 },
 "open": [
  {"what": "Split of the n^-1/2 attention-logit correction between q and k", "family": "q coords n^-a, k coords n^-(1/2-a), a in [0,1/2]: q.weight init -1/2-a, lr -1-a, wd 1+a, eps -1+a; k.weight init -1+a, lr -3/2+a, wd 3/2-a, eps -1/2-a (width exponents); picked a=1/4"},
  {"what": "blocks.*.attn.k.bias has exactly zero gradient (softmax shift invariance per head)", "family": "any lr/eps/wd; picked the same as q.bias; it stays at zero"},
  {"what": "Depth factor L^-1 of the attention branch can be shared between v and proj (no nonlinearity between them)", "family": "v init L^-b, proj init L^-(1-b), lr following init, b in [0,1]; picked b=0 so v outputs stay Theta(1)"},
  {"what": "Init of head.weight and router.weight", "family": "any width exponent <= -1 (including zero init); picked -1"},
  {"what": "Experts exponent of eps (and the wd criterion) for router/up/down when N exceeds the slots per step, so gradients are intermittent", "family": "eps experts exponent between -1 (dense, share-proportional gradient; picked) and 0 (per-event gradient), -1/2 for the steady-state sqrt(v); wd experts exponent 0 per step"}
 ],
 "assumptions": [
  "Worst-case alignment after training: updates correlated with inputs, queries with keys, features with head/router rows",
  "dL/dlogits is Theta(1); loss is a mean over a fixed batch; fixed number of steps",
  "Adam update is Theta(lr) per entry, so eps must track the gradient entry scale (backprop signal times input coordinate), taken in the aligned regime",
  "Balanced routing with expert gradients proportional to the k/N token share (dense reading)",
  "Weight decay: each trained tensor's contribution to its layer output is the same order as its per-step update effect, hence wd proportional to 1/lr",
  "Top-k selection depends only on logit order, so router init scale does not affect routing at init; log N factors ignored",
  "q/k coordinates are allowed to be n^-1/4 (attention uniform at init) because the fixed 1/sqrt(head_dim) scale leaves no other way to keep aligned logits O(1)"
 ]}
```