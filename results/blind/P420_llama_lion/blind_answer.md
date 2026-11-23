# Scaling rules for the Llama-style decoder under Lion (width n, depth L)

These exponents are derived from theory only; I did not run a numerical check.

## (a) Derivation

**Lion's update geometry.** Every entry of P moves by exactly `lr` per step, whatever the gradient scale. For a matrix with fan-in m acting on an input with coordinates of size x, the aligned update moves each output coordinate by `lr · m · x`. For a vector parameter (a gain) the output coordinate moves by `lr · x`. Gradient magnitudes never matter, only signs, so there is no eps.

**Residual stream and `tok_emb`.** The embedding is a lookup, so stream coordinates equal the entries: init std n^0, and a step moves them by `lr`, so lr n^0. Depth does not enter: a Θ(1) relative change of the stream is a Θ(1) function change.

**Ordinary hidden matrices (`v`, `gate`, `up`).** Fan-in is n and inputs are RMSNorm outputs with Θ(1) coordinates. Θ(1) pre-activations need init std n^-1/2. A Θ(1) feature change per step needs `lr · n = 1`, so lr n^-1. Depth exponent is 0: these must keep learning Θ(1) features inside the block.

**Branch outputs (`o`, `down`).** The residual multipliers are fixed at 1, so the 1/L per-block contribution has to live in these weights.
- Init std n^-1/2 · L^-1 gives a branch of Θ(1/L) per coordinate.
- Lr n^-1 · L^-1 gives `lr · fan_in · Θ(1) = Θ(1/L)` stream change per block per step, which sums coherently to Θ(1) over L blocks.
- L^-1 rather than L^-1/2 is needed for non-lazy blocks. A Θ(1) feature update Δy inside the block is correlated with oᵀg, so it reaches the stream as √n · σ_o · Θ(1). With σ_o = n^-1/2 L^-1 that is Θ(1/L) per block and Θ(1) in total. With L^-1/2 the total would be √L, forcing the inner lr down by L^-1/2 and linearising each block.
- The MLP hidden size floor(8n/3) is proportional to n, so `down` has the same exponents as `o`.

**Query and key (`q`, `k`).** The source fixes the logit scale at 1/√d with d = n/4. Once queries align with keys, q·k is d·|q||k|, so the logit is √d·|q||k|. For O(1) logits the coordinate sizes must satisfy |q||k| = n^-1/2; the symmetric choice is n^-1/4 each.
- Init std n^-1/2 · n^-1/4 = n^-3/4. Logits are Θ(n^-1/2) at init, so attention starts uniform.
- Lr n^-1 · n^-1/4 = n^-5/4. One step on q alone gives Δq coordinates of n^-1/4 aligned with k, so the logit moves by d^-1/2 · d · n^-1/2 = Θ(1).
- Depth exponent is 0.
- This necessarily breaks "hidden coordinates Θ(1) at init" for the q/k vectors only; the fixed 1/√d scale forces it.

**`lm_head`.** Fan-in is n with Θ(1) inputs. Lr n^-1 gives Θ(1) logit change per step. Init std n^-1 is the canonical maximal-update choice (logits Θ(n^-1/2) at init). Depth exponent is 0.

**RMSNorm gains.** Init is constant 1. A step moves the normalised output coordinate by `lr · Θ(1)`, so lr n^0. A block's gain perturbs the branch input by Θ(lr), hence the stream by Θ(lr/L), which is already the right per-block size, so depth exponent is 0. The same holds for `final_norm`.

**Weight decay.** I used this reading: the decay effect on the layer output is `lr · wd · (P x)`, with P x the layer's output in the trained regime, and it is matched to the per-step update effect.
- For every tensor above, one maximal step changes the output by the same order as the output itself: Θ(1), Θ(1/L) for `o`/`down`, n^-1/4 for `q`/`k`.
- So `lr · wd` must be size-independent, and wd has the opposite exponents to lr for every parameter.
- For gains, decay pulls toward 0 rather than toward the init value 1. The criterion still gives wd n^0 L^0, but most users would not decay them.

## (b) Assumptions

1. Worst-case alignment: updates are fully correlated with their inputs, and queries align with keys after training.
2. Lion's sign update moves every entry by `lr`; the 64-token batch is fixed, so the sign pattern is effectively low-rank and aligned.
3. Number of heads, vocabulary, sequence length, batch size, step count and betas are fixed.
4. Stream coordinates are kept at Θ(1) in both axes.
5. Weight decay is measured on the layer output in the trained regime, as described above.

## (c) Answer

```json
{"axes": ["width", "depth"],
 "knobs": {},
 "params": {
  "tok_emb.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps": "n/a", "wd": {"width": "0", "depth": "0"}},
  "blocks.*.attn_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": "n/a", "wd": {"width": "0", "depth": "0"}},
  "blocks.*.attn.q.weight": {"init_std": {"width": "-3/4", "depth": "0"}, "lr": {"width": "-5/4", "depth": "0"}, "eps": "n/a", "wd": {"width": "5/4", "depth": "0"}},
  "blocks.*.attn.k.weight": {"init_std": {"width": "-3/4", "depth": "0"}, "lr": {"width": "-5/4", "depth": "0"}, "eps": "n/a", "wd": {"width": "5/4", "depth": "0"}},
  "blocks.*.attn.v.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": "n/a", "wd": {"width": "1", "depth": "0"}},
  "blocks.*.attn.o.weight": {"init_std": {"width": "-1/2", "depth": "-1"}, "lr": {"width": "-1", "depth": "-1"}, "eps": "n/a", "wd": {"width": "1", "depth": "1"}},
  "blocks.*.mlp_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": "n/a", "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mlp.gate.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": "n/a", "wd": {"width": "1", "depth": "0"}},
  "blocks.*.mlp.up.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": "n/a", "wd": {"width": "1", "depth": "0"}},
  "blocks.*.mlp.down.weight": {"init_std": {"width": "-1/2", "depth": "-1"}, "lr": {"width": "-1", "depth": "-1"}, "eps": "n/a", "wd": {"width": "1", "depth": "1"}},
  "final_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": "n/a", "wd": {"width": "0", "depth": "0"}},
  "lm_head.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": "n/a", "wd": {"width": "1", "depth": "0"}}
 },
 "open": [
  {"what": "q/k split: only the product of query and key coordinate scales is fixed by the 1/sqrt(head_dim) logit scale", "family": "q init n^(-1/2-a), lr n^(-1-a), wd n^(1+a); k init n^(-1/2-b), lr n^(-1-b), wd n^(1+b); a+b=1/2, a,b>=0. Picked a=b=1/4. A lazier alternative (init n^-1/2, lr n^-3/2 for both) keeps Theta(1) q/k coordinates and O(1) logit moves but has smaller lr and breaks under full q-k alignment, so it is not maximal."},
  {"what": "lm_head init: a sign optimizer ignores backprop gradient scale, so any init with O(1) logits is stable and feature-learning", "family": "init_std width exponent <= -1/2 (or zero init); lr and wd unchanged. Picked -1 (canonical mu-P, logits vanish at init)."},
  {"what": "residual-stream scale: every reader of the stream is an RMSNorm, so the stream scale is a symmetry", "family": "multiply tok_emb init and lr, and o/down init and lr, by a common n^c L^c'; wd unchanged. Picked c=c'=0 (Theta(1) stream coordinates)."},
  {"what": "linear-pair rescaling v<->o and up<->down (the branch is degree-1 homogeneous in v and in up)", "family": "v (or up) init and lr times s, o (or down) init and lr times 1/s, wd inverse to lr. Pinned to s=1 by requiring Theta(1) hidden coordinates."},
  {"what": "o/down init depth exponent", "family": "any exponent <= -1 (or zero init) keeps each block at Theta(1/L) once trained; picked -1 so init and trained parts are the same order. -1/2 is stable at init but makes blocks lazy."},
  {"what": "weight decay on RMSNorm gains (decay pulls toward 0, not toward the init value 1) and wd reading in general", "family": "used lr*wd*(layer output) ~ per-step update of the layer output, giving wd = 1/lr exponents for all tensors; gains get 0/0 but are normally left undecayed."}
 ],
 "assumptions": [
  "Worst-case alignment: updates fully correlated with their inputs; queries align with keys after training.",
  "Lion sign update moves every entry by lr regardless of gradient scale; the fixed 64-token batch makes the sign pattern effectively low-rank/aligned.",
  "Heads fixed at 4 so head_dim is proportional to n; MLP hidden floor(8n/3) is proportional to n.",
  "Vocabulary, sequence length, batch size, number of steps and betas are fixed.",
  "Stream coordinates are kept Theta(1) in both axes; q/k vector coordinates necessarily shrink as n^-1/4 because attn_scale is fixed at 1/sqrt(head_dim).",
  "Weight decay is compared on the layer output in the trained regime, so lr*wd is size-independent for every tensor.",
  "Derived from theory only; not numerically verified."
 ]}
```
