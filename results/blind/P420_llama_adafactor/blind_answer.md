No experiments were run; this is a derivation only. Notation: n = width, L = depth, "coords" = typical entry size.

## (a) Derivation

**Optimizer geometry.** With eps held at a fixed ratio to G², the update U = m̂/√V̂ has Θ(1) entries whatever the gradient's scale, and RMS(U) = Θ(1), so the clip at d = 1 is size-independent. Each step therefore moves every entry of P by Θ(lr), correlated with (backprop signal) ⊗ (input), as with Adam. A weight with n aligned inputs of Θ(1) coords changes its output by lr·n per coordinate.

**Backward scales (needed for eps).** Output-logit gradients are Θ(1) (64 tokens, fixed). The head has entries Θ(1/n), so the stream gradient dL/dx is Θ(1/n) per coordinate at every depth. Branch outputs are scaled 1/L by `o`/`down`, so the gradient at any point inside a branch (before `o`/`down`) is Θ(1/(nL)). This holds both for the random init part and for the aligned trained part.

**Per parameter class.**

- **`tok_emb`** (fan-in is the fixed vocab):
  - init and lr: stream coords must be Θ(1), so std ∝ 1; one step moves a coordinate by lr, so lr ∝ 1.
  - eps: gradient = dL/dx ~ 1/n, so eps ∝ n⁻².
- **`v`, `gate`, `up`** (hidden n→Θ(n) weights):
  - init: std ∝ n^(-1/2) gives Θ(1) pre-activations.
  - lr: Δ(pre-activation) = lr·n, so lr ∝ n⁻¹. No L factor: a Θ(1) feature change inside the block reaches the stream as Θ(1/L) via `o`/`down`, which is condition 3 without laziness.
  - eps: gradient = (1/(nL)) ⊗ Θ(1), so eps ∝ n⁻²L⁻².
- **`o`, `down`** (branch writers; the residual multiplier is pinned at 1, so they must carry the 1/L):
  - init: std ∝ n^(-1/2)·L⁻¹ gives branch output Θ(1/L). L blocks sum to at most Θ(1), and to Θ(L^(-1/2)) at init.
  - lr: Δ(branch) = lr·n must be Θ(1/L), so lr ∝ n⁻¹L⁻¹.
  - eps: gradient = dL/dx ⊗ (Θ(1) features) ~ 1/n with no L, so eps ∝ n⁻²L⁰.
- **`q`, `k`** (`attn_scale` = 1/√d_head is pinned, but aligned q·k grows like d·|q||k|):
  - init: logit = d·q_c·k_c/√d must be O(1) when aligned, so q_c·k_c ∝ n^(-1/2). Symmetric choice q_c = k_c ∝ n^(-1/4) gives std ∝ n^(-3/4). Logits at init are Θ(n^(-1/2)), i.e. uniform attention; this is stable.
  - lr: Δq_c = lr·n must be Θ(n^(-1/4)), so lr ∝ n^(-5/4). Check: Δq is built from the k_j, so Δlogit = √d·n^(-1/4)·n^(-1/4) = Θ(1).
  - eps: aligned dL/dlogit ~ 1/L, so dL/dq coords = (1/L)·k_c/√d ~ n^(-3/4)/L and eps ∝ n^(-3/2)L⁻².
  - depth: none in init or lr.
- **`attn_norm`, `mlp_norm` gains**:
  - init and lr: init 1 (const); output is g⊙x̂, so Δ = lr and lr ∝ 1.
  - eps: gradient = x̂ᵢ·(in-branch gradient) ~ 1/(nL), so eps ∝ n⁻²L⁻².
- **`final_norm` gain**:
  - init and lr: const, lr ∝ 1.
  - eps: gradient ~ dL/dx ~ 1/n, so eps ∝ n⁻².
- **`lm_head`**:
  - init: std ∝ n⁻¹ (the μP output layer; logits vanish at init).
  - lr: Δlogit = lr·n, so lr ∝ n⁻¹.
  - eps: gradient = δ ⊗ h = Θ(1), so eps ∝ 1.

**Weight decay.** One step of decay changes the layer output by lr·wd·(Px), where Px is the trained output scale s. The aligned gradient step changes it by lr·(fan-in alignment), which maximal update has already set to Θ(s) per unit base lr. So the balance is size-independent exactly when lr·wd is size-independent, giving wd ∝ 1/lr for every tensor:

| Parameter | wd scaling |
|---|---|
| hidden weights, `lm_head` | n |
| `o`, `down` | nL |
| `q`, `k` | n^(5/4) |
| `tok_emb`, gains | 1 |

Example for `o`: decay = (1/(nL))·wd·(1/L) and update = 1/L, so wd = nL.

## (b) Assumptions

Listed in the JSON `assumptions` field. The three that most affect the answer:

- eps for `q`/`k` uses the aligned (trained) gradient scale. At init their gradients are smaller by n^(-1/2), so eps is relatively n times larger there; this is harmless only if base eps is far below G².
- `q`/`k` coordinates are Θ(n^(-1/4)), not Θ(1). This is forced by the pinned 1/√d scale.
- Gains decay toward 0, not toward their init of 1, so criterion 5 is applied formally; most users would not decay them.

## (c) Answer

```json
{"axes": ["width", "depth"],
 "knobs": {},
 "params": {
  "tok_emb.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-2", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.attn_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-2", "depth": "-2"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.attn.q.weight": {"init_std": {"width": "-3/4", "depth": "0"}, "lr": {"width": "-5/4", "depth": "0"}, "eps": {"width": "-3/2", "depth": "-2"}, "wd": {"width": "5/4", "depth": "0"}},
  "blocks.*.attn.k.weight": {"init_std": {"width": "-3/4", "depth": "0"}, "lr": {"width": "-5/4", "depth": "0"}, "eps": {"width": "-3/2", "depth": "-2"}, "wd": {"width": "5/4", "depth": "0"}},
  "blocks.*.attn.v.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-2", "depth": "-2"}, "wd": {"width": "1", "depth": "0"}},
  "blocks.*.attn.o.weight": {"init_std": {"width": "-1/2", "depth": "-1"}, "lr": {"width": "-1", "depth": "-1"}, "eps": {"width": "-2", "depth": "0"}, "wd": {"width": "1", "depth": "1"}},
  "blocks.*.mlp_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-2", "depth": "-2"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mlp.gate.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-2", "depth": "-2"}, "wd": {"width": "1", "depth": "0"}},
  "blocks.*.mlp.up.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-2", "depth": "-2"}, "wd": {"width": "1", "depth": "0"}},
  "blocks.*.mlp.down.weight": {"init_std": {"width": "-1/2", "depth": "-1"}, "lr": {"width": "-1", "depth": "-1"}, "eps": {"width": "-2", "depth": "0"}, "wd": {"width": "1", "depth": "1"}},
  "final_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-2", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "lm_head.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "0", "depth": "0"}, "wd": {"width": "1", "depth": "0"}}
 },
 "open": [
  {"what": "q/k split: only the product of q and k coordinate scales is fixed by the pinned 1/sqrt(head_dim) attention scale",
   "family": "for a in [0,1/2]: q init n^(-1/2-a), lr n^(-1-a), eps n^(-2+2a) L^-2, wd n^(1+a); k init n^(-1+a), lr n^(-3/2+a), eps n^(-1-2a) L^-2, wd n^(3/2-a). Picked the symmetric member a=1/4."},
  {"what": "q/k eps: gradient scale differs between init (unaligned dL/dlogit ~ n^(-1/2)/L) and the trained regime (~1/L)",
   "family": "width exponent -3/2 (aligned, chosen) or -5/2 (matched to the init gradient); depth -2 either way"},
  {"what": "lm_head init: any std at or below n^(-1/2) is stable under the final RMSNorm",
   "family": "width exponent in (-inf, -1/2], including zero init; picked -1 (muP: vanishing logits at init, and init and trained stream-gradient scales agree at 1/n, so all eps exponents are unambiguous). With -1/2 the backward scale at init would be n^(-1/2) and upstream eps exponents at init would shift by +1."},
  {"what": "Depth of branch init: the 1/L branch scale is fixed by the task's condition 3; a zero init of o/down is also admissible",
   "family": "o/down init depth exponent -1 (chosen) or zero init; lr depth exponent -1 in both cases"},
  {"what": "Weight decay on RMSNorm gains (decay pulls toward 0, not toward the init of 1) and on tok_emb rows with no gradient in the batch",
   "family": "criterion 5 read formally as lr*wd*P versus lr*U at the layer output, giving exponent 0; not decaying the gains is equally consistent"}
 ],
 "assumptions": [
  "eps is kept at a fixed ratio to G^2, so Adafactor's normalised update has Theta(1) entries and RMS, and the d=1 clip is size-independent; each step moves entries by Theta(lr)",
  "Updates are aligned with their inputs (full fan-in alignment: an n-input weight changes its output by lr*n per coordinate); trained queries align with keys, and head/o/down weights align with the features they read",
  "Fixed along both axes: batch 4x16 tokens, vocabulary 64, 4 heads (head_dim = n/4 proportional to n), MLP hidden proportional to n, number of steps; O(1) factors from these are ignored",
  "RMSNorm inputs have Theta(1) coordinates, so the norm's Jacobian preserves scale; RoPE is an orthogonal rotation and does not affect scales",
  "Branch outputs are Theta(1/L) per block with the residual multipliers pinned at 1, realised entirely through o/down init and lr; stream gradient is Theta(1/n) per coordinate at every depth, in-branch gradients are Theta(1/(nL))",
  "eps exponents use the trained (aligned) gradient scale; this coincides with the init scale for every parameter except q and k",
  "q/k coordinates are Theta(n^(-1/4)) rather than Theta(1): unavoidable with attn_scale = 1/sqrt(head_dim) fixed and no multipliers; attention logits are Theta(n^(-1/2)) at init and O(1) after training",
  "Weight decay criterion: the trained output scale of each layer equals the scale maximal update is tuned to, so wd is proportional to 1/lr for every tensor",
  "No numerical experiments were run; exponents are derived, not fitted"
 ]}
```
