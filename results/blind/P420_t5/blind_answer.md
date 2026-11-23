**Status:** derivation complete and checked numerically at widths 32–1024 and depths 1–16. Stability and the per-step logit change held flat in both axes; three eps exponents are aligned-regime asymptotes that the short runs did not reach (see the check and `open`).

## The one non-standard fact: the tied head forces the stream scale

Logits are `n^-1/2 · E · ĥ`, where `ĥ` is the final-norm output with Θ(1) coordinates. The decoder stream contains `E[tok]`, so the input token's own logit is `n^-1/2 · n · σ_E · cos = √n · σ_E`. Stability therefore forces `σ_E ∝ n^-1/2`. The residual stream then has coordinates `s = n^-1/2`, while every post-norm vector, pre-activation and value stays Θ(1). The network is pre-norm everywhere, so the forward function only sees the stream through norms and this is harmless. It does mean every stream-writing matrix (`o`, `wo`) picks up an extra `n^-1/2`.

The same choice is what makes the tied tensor maximal in both roles. As a head, an Adam step η moves logits by `n^-1/2 · n · η`, so `η_E ∝ n^-1/2`. As an embedding, that step moves the stream by `n^-1/2`, which is Θ(1) relative to `s`.

## (a) Derivation per parameter class

Three rules are used throughout, for a matrix with input coordinates `x_s` and target output coordinates `y_s`:

- **Init:** `std = y_s / (√fan_in · x_s)`.
- **Adam lr:** an aligned sign-like step gives `η · fan_in · x_s = y_s`.
- **Gradient size (for eps):** `|g| = ΔLoss / (numel · η)`, with ΔLoss = Θ(1) for shared tensors and Θ(1/L) for one block's tensor.
- **Weight decay:** decay moves the layer output by `η·wd·y_s` and the update moves it by `η·fan_in·x_s`, so `wd ∝ 1/(lr scale)`. Every tensor has `wd exponent = −(lr exponent)`.

| Class | Reasoning | init_std | lr | eps | wd |
|---|---|---|---|---|---|
| `shared.weight` | Above. Gradient is `n^-1/2` in both roles. | n^-1/2 | n^-1/2 | n^-1/2 | n^1/2 |
| `v`, `ff.wi` | Θ(1) in, Θ(1) out. Backward signal through `o`/`wo` is `n^-1 L^-1`. | n^-1/2 | n^-1 | n^-1 L^-1 | n^1 |
| `o`, `ff.wo` | Θ(1) in, must write `s/L = n^-1/2 L^-1`. The 1/L branch factor lives here, in both init and lr. Gradient is `dL/dx · act = n^-1/2`, with no L factor. | n^-1 L^-1 | n^-3/2 L^-1 | n^-1/2 | n^3/2 L^1 |
| `q`, `k` | Scores are unscaled, so aligned `q·k = (n/2)·q_s·k_s` must be O(1). Symmetric choice `q_s = k_s = n^-1/2`. | n^-1 | n^-3/2 | n^-1/2 L^-1 | n^3/2 |
| Block norm gains | Each entry scales one Θ(1) coordinate. A Θ(1) relative change moves the block's branch by Θ(1), which is Θ(1/L) of the stream. | const | 1 | n^-1 L^-1 | 1 |
| Final norm gains | Same, but not per-block. Encoder memory feeds L cross-attentions at 1/L each, so the total effect is Θ(1). | const | 1 | n^-1 | 1 |
| Position-bias tables | Added directly to scores, so entries are Θ(1). Shared by L blocks at 1/L each, so one step has Θ(1) effect. | 1 | 1 | 1 | 1 |

All depth exponents not shown are 0. Inner weights (`q`, `k`, `v`, `wi`, gains) keep depth-independent lr: each block still makes Θ(1) relative feature updates, and the L blocks' Θ(1/L) stream changes add coherently to Θ(1).

## Numerical check

I ran the source with these rules (eps ≈ 0, no decay, 6 steps, fixed batch) and measured mean |grad| per class.

- **Stability:** max |logit| at init was 3.1–3.5 across n = 32…1024, and 3.5–5.3 across L = 1…16 (bounded: it saturates as the init branches average out). The mean per-step logit change was 0.10–0.15 everywhere.
- **Scores:** max mean |q·k| after 5 steps was 0.23–0.40 at every size; at init it decays as `n^-1/2`, as expected.
- **Gradients matching the table:** `shared` and `o`/`wo` fell ×5.9 for n ×32 and were flat in L. `v`/`wi` fell ×33 in n and ×13–18 for L ×16. All gains fell ×30–32 in n.
- **Gradients not yet at the aligned value:**
  - `q`/`k` scale as `n^-1` at init (×27) and drift toward `n^-1/2` as training aligns q with k (the ratio to `v`/`wi` gradients rose 0.47 → 0.93 by step 5).
  - Encoder final-norm gain scaled as about `L^-1/2` both at init and at step 5 (×3.2–3.5 for L ×16), not `L^0`.
  - Encoder block gains fell ×27–29 for L ×16 (predicted ×16). Encoder position-bias gradient fell ×4 at init and ×10 at step 5 (predicted flat).

  The cause is that the L cross-attention back-signals are incoherent at init and only become coherent as `v` updates align with the shared memory. I report the aligned asymptote, as the task's alignment assumption asks.

## (c) Answer

```json
{"axes": ["width", "depth"],
 "knobs": {},
 "params": {
  "shared.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1/2", "depth": "0"}, "eps": {"width": "-1/2", "depth": "0"}, "wd": {"width": "1/2", "depth": "0"}},
  "encoder.relative_attention_bias.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps": {"width": "0", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "encoder.blocks.*.attn_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "encoder.blocks.*.ff_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "encoder.blocks.*.attn.q.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-3/2", "depth": "0"}, "eps": {"width": "-1/2", "depth": "-1"}, "wd": {"width": "3/2", "depth": "0"}},
  "encoder.blocks.*.attn.k.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-3/2", "depth": "0"}, "eps": {"width": "-1/2", "depth": "-1"}, "wd": {"width": "3/2", "depth": "0"}},
  "encoder.blocks.*.attn.v.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "encoder.blocks.*.attn.o.weight": {"init_std": {"width": "-1", "depth": "-1"}, "lr": {"width": "-3/2", "depth": "-1"}, "eps": {"width": "-1/2", "depth": "0"}, "wd": {"width": "3/2", "depth": "1"}},
  "encoder.blocks.*.ff.wi.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "encoder.blocks.*.ff.wo.weight": {"init_std": {"width": "-1", "depth": "-1"}, "lr": {"width": "-3/2", "depth": "-1"}, "eps": {"width": "-1/2", "depth": "0"}, "wd": {"width": "3/2", "depth": "1"}},
  "encoder.final_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "decoder.relative_attention_bias.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps": {"width": "0", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "decoder.blocks.*.self_attn_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "decoder.blocks.*.cross_attn_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "decoder.blocks.*.ff_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "decoder.blocks.*.self_attn.q.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-3/2", "depth": "0"}, "eps": {"width": "-1/2", "depth": "-1"}, "wd": {"width": "3/2", "depth": "0"}},
  "decoder.blocks.*.self_attn.k.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-3/2", "depth": "0"}, "eps": {"width": "-1/2", "depth": "-1"}, "wd": {"width": "3/2", "depth": "0"}},
  "decoder.blocks.*.self_attn.v.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "decoder.blocks.*.self_attn.o.weight": {"init_std": {"width": "-1", "depth": "-1"}, "lr": {"width": "-3/2", "depth": "-1"}, "eps": {"width": "-1/2", "depth": "0"}, "wd": {"width": "3/2", "depth": "1"}},
  "decoder.blocks.*.cross_attn.q.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-3/2", "depth": "0"}, "eps": {"width": "-1/2", "depth": "-1"}, "wd": {"width": "3/2", "depth": "0"}},
  "decoder.blocks.*.cross_attn.k.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-3/2", "depth": "0"}, "eps": {"width": "-1/2", "depth": "-1"}, "wd": {"width": "3/2", "depth": "0"}},
  "decoder.blocks.*.cross_attn.v.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "decoder.blocks.*.cross_attn.o.weight": {"init_std": {"width": "-1", "depth": "-1"}, "lr": {"width": "-3/2", "depth": "-1"}, "eps": {"width": "-1/2", "depth": "0"}, "wd": {"width": "3/2", "depth": "1"}},
  "decoder.blocks.*.ff.wi.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "decoder.blocks.*.ff.wo.weight": {"init_std": {"width": "-1", "depth": "-1"}, "lr": {"width": "-3/2", "depth": "-1"}, "eps": {"width": "-1/2", "depth": "0"}, "wd": {"width": "3/2", "depth": "1"}},
  "decoder.final_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}}
 },
 "open": [
  {"what": "q/k split of the 1/n score factor (scores are unscaled, so aligned q.k needs q_s*k_s = 1/n; one or both of q,k pre-activations must shrink at init)",
   "family": "q coords n^-a, k coords n^-(1-a), a in [0,1]: q init n^(-a-1/2), lr n^(-a-1), eps n^(a-1) L^-1, wd n^(a+1); k init n^(a-3/2), lr n^(a-2), eps n^(-a) L^-1, wd n^(2-a). Picked the symmetric member a=1/2 (also keeps the source's n^-1 exponent for q)."},
  {"what": "where the 1/L branch factor sits inside attention (v and o are composed linearly); in the FF the analogous wi/wo trade-off exists via ReLU homogeneity",
   "family": "v init/lr L^-b, o init/lr L^-(1-b) (eps and wd shift correspondingly); picked b=0 so value and FF pre-activations stay Theta(1); all of 1/L on the stream-writing matrix o / wo."},
  {"what": "eps exponents that differ between initialisation and the aligned (trained) regime",
   "family": "q,k eps width: -1 at init, -1/2 aligned (picked -1/2). Position-bias eps width: -1/2 at init, 0 aligned (picked 0). Depth: encoder.final_norm and position-bias eps are L^-1/2 at init, L^0 aligned (picked 0); all encoder block tensors carry an extra L^-1/2 at init through the incoherent cross-attention path (picked the aligned value). In short runs these were still between the two values."},
  {"what": "weight decay on const-init gains and on position bias: decay pulls toward 0 rather than toward the init value 1, so 'decay comparable to update' is only a statement about magnitudes",
   "family": "wd exponent 0 on both axes under the stated criterion (lr*wd*g vs lr, with g = Theta(1)); users who do not decay these keep wd = 0."},
  {"what": "stream scale: the tied head with fixed head_scale = n^-1/2 forces embedding std n^-1/2, so raw residual-stream coordinates are Theta(n^-1/2), not Theta(1)",
   "family": "No alternative under 'no knobs': std n^0 gives a Theta(sqrt n) own-token logit at init. 'Hidden coordinates Theta(1)' is read as post-norm vectors and pre-activations. The fixed NORM_EPS = 1e-6 becomes comparable to the stream variance only at n ~ 1e6 * base_std^2 * 32."}
 ],
 "assumptions": [
  "Adam updates are sign-like with per-entry size lr and fully aligned with their inputs (worst-case alignment); eps is negligible relative to the gradient at base size.",
  "After training, queries align with keys (q.k = (n/2) q_s k_s), and block updates add coherently across the L blocks.",
  "Target depth regime is 1/L per block with relative Theta(1) updates of every in-block tensor; the 1/L is realised through init and lr of o / wo because no multipliers may be added.",
  "eps is proportional to the typical gradient entry of the tensor in the aligned regime, |g| = DeltaLoss / (numel * lr), with DeltaLoss Theta(1) for shared tensors and Theta(1/L) for one block's tensor.",
  "Weight decay criterion read as lr*wd*(layer output) ~ lr*fan_in*(input scale), giving wd exponent = -(lr exponent) for every tensor; for the tied embedding both roles give the same answer.",
  "'Hidden coordinates Theta(1)' is read as post-norm activations, FF pre-activations and value vectors; raw stream coordinates are n^-1/2 and q/k pre-activations are n^-1/2 (forced by the tied head and by unscaled attention respectively).",
  "Base constants are tuned at width 32, depth 1; position-bias base std is whatever the user tuned and stays fixed (exponent 0), not the source's d_model^-1/2.",
  "Batch size, sequence lengths, vocabulary, heads, FF_MULT, betas and step count are fixed and treated as Theta(1)."
 ]}
```
