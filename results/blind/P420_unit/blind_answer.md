# Scaling rules for the unit-scaled pre-norm transformer (AdamW, width n, depth L)

This is a derivation only; I did not run any numerical checks.

## Setup

Every stored tensor has Θ(1) entries, and the effective weight is `m·W`. One AdamW step moves each stored entry by about `lr`, so the effective weight moves by `m·lr` per entry. For a layer with fan-in `f` and Θ(1) input coordinates:

- **Init output per coordinate:** `m·√f`, because the stored weights are random.
- **One-step output change:** `m·lr·f`, because the update is aligned with its input.
- **Stored gradient per entry:** `m · (input coordinate) · (dLoss/d output coordinate)`.

## (a) Derivation per parameter class

**Backward scale of the residual stream.** The error on the logits is Θ(1). The head must have `m_head ∝ 1/n` (shown below), so dLoss/dx is Θ(1/n) per stream coordinate at every layer. The identity path carries it, and the L branch Jacobians of size 1/L add O(1).

**Embeddings (`wte`, `wpe`).**
- The stream coordinate is `m·W[row]`, which is Θ(1) only if the knob exponent is 0.
- The input is one-hot, so the one-step change is `m·lr`, giving lr exponent 0.
- The gradient is `m · dLoss/dx ≈ 1/n`, so eps scales as n⁻¹.
- Nothing depends on depth.

**Hidden matrices (`q`, `k`, `v`, `fc1`), fan-in n.**
- Init needs `m·√n = Θ(1)`, so the knob scales as n^(-1/2).
- Maximal update needs `m·lr·n = Θ(1)`, so lr scales as n^(-1/2).
- Depth: requirement 3 asks for Θ(1) feature change inside each block. That change reaches the stream multiplied by 1/L and adds coherently over L blocks to Θ(1). So knob and lr have depth exponent 0.
- Attention logits are a sum over `HEAD_DIM = 16` Θ(1) products times a fixed scale, so they are Θ(1) at init and after alignment. No 1/d correction is needed because the head dimension is fixed.
- The gradient at the branch's internal activations is `m_out·Wᵀ·(dLoss/dx)`, which is n⁻¹L⁻¹ per coordinate. The random-init part gives `n^(-1/2)L⁻¹ · √n · n⁻¹`, and the aligned-update part gives the same order.
- The stored gradient is therefore `n^(-1/2) · 1 · n⁻¹L⁻¹`, so eps scales as n^(-3/2)·L⁻¹.

**Branch-output matrices (`o` with fan-in n, `fc2` with fan-in 4n).**
- The init branch must be Θ(1/L), so `m·√n = 1/L` and the knob scales as n^(-1/2)·L⁻¹.
- The one-step stream change must be Θ(1/L), so `m·lr·n = 1/L` and lr scales as n^(-1/2) with depth exponent 0. The L blocks' updates add coherently to Θ(1).
- The gradient is `m · act · dLoss/dx = n^(-1/2)L⁻¹ · n⁻¹`, so eps scales as n^(-3/2)·L⁻¹.

**Block gains (`ln_1`, `ln_2`).**
- The normalised stream is already Θ(1), so the knob exponent is 0.
- A Θ(1) change of the gain is a Θ(1) change of the block input, so lr exponent is 0 on both axes.
- The gradient is `x̂ · dLoss/d(block input)`, and the block-input gradient is n⁻¹L⁻¹ (back through `q`/`k`/`v`/`fc1`). So eps scales as n⁻¹·L⁻¹.

**Final gain (`ln_f`).** Knob 0 and lr 0. The gradient is `x̂ · m_head · Wᵀ·err ≈ n⁻¹`, so eps scales as n⁻¹ with depth exponent 0.

**Head.**
- Training moves the stream by Θ(1) per coordinate in a direction aligned with `W_headᵀ`.
- The logit change from that movement is `m_head · n · Θ(1)`, which forces `m_head ∝ n⁻¹`. With n^(-1/2) the logits would blow up as √n after one step.
- Init logits are then n^(-1/2), which is allowed (O(1)).
- The head's own update gives `m·lr·n = Θ(1)`, so lr exponent is 0.
- The gradient is `m · err · h ≈ n⁻¹`, so eps scales as n⁻¹.
- Nothing depends on depth.

**Weight decay.**
- One step of decay changes the layer output by `lr·wd·(m·P·x)`.
- In the trained regime, `m·P·x` has the same order as the layer's full output: Θ(1) for hidden layers and the head, Θ(1/L) for branch outputs.
- That is also the order of one aligned gradient step.
- So the criterion reduces to `lr·wd = Θ(1)`, meaning the wd exponent is minus the lr exponent.
- Result: wd scales as n^(+1/2) for all n×n-type matrices, and exponent 0 for embeddings, gains and head. Depth exponent is 0 everywhere.

## (b) Assumptions

1. Adam's step is about `lr` per stored entry, with eps kept in fixed ratio to the gradient RMS.
2. Updates are fully aligned with their inputs, and stream changes are aligned with `W_headᵀ`.
3. Stream gradients add coherently across blocks.
4. `HEAD_DIM`, sequence length, vocabulary, batch and step count are fixed.
5. Depth uses the 1/L branch scaling that requirement 3 specifies, not 1/√L.
6. Weight decay is evaluated in the aligned, trained regime, where `P·x` for the head is of order n rather than √n.

## (c) Answer

```json
{"axes": ["width", "depth"],
 "knobs": {
  "m_wte": {"width": "0", "depth": "0"},
  "m_wpe": {"width": "0", "depth": "0"},
  "blocks.*.m_ln_1": {"width": "0", "depth": "0"},
  "blocks.*.attn.m_q": {"width": "-1/2", "depth": "0"},
  "blocks.*.attn.m_k": {"width": "-1/2", "depth": "0"},
  "blocks.*.attn.m_v": {"width": "-1/2", "depth": "0"},
  "blocks.*.attn.m_o": {"width": "-1/2", "depth": "-1"},
  "blocks.*.m_ln_2": {"width": "0", "depth": "0"},
  "blocks.*.mlp.m_fc1": {"width": "-1/2", "depth": "0"},
  "blocks.*.mlp.m_fc2": {"width": "-1/2", "depth": "-1"},
  "m_ln_f": {"width": "0", "depth": "0"},
  "m_head": {"width": "-1", "depth": "0"}},
 "params": {
  "wte.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "wpe.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.ln_1.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.attn.q.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "-1/2", "depth": "0"}, "eps": {"width": "-3/2", "depth": "-1"}, "wd": {"width": "1/2", "depth": "0"}},
  "blocks.*.attn.k.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "-1/2", "depth": "0"}, "eps": {"width": "-3/2", "depth": "-1"}, "wd": {"width": "1/2", "depth": "0"}},
  "blocks.*.attn.v.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "-1/2", "depth": "0"}, "eps": {"width": "-3/2", "depth": "-1"}, "wd": {"width": "1/2", "depth": "0"}},
  "blocks.*.attn.o.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "-1/2", "depth": "0"}, "eps": {"width": "-3/2", "depth": "-1"}, "wd": {"width": "1/2", "depth": "0"}},
  "blocks.*.ln_2.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mlp.fc1.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "-1/2", "depth": "0"}, "eps": {"width": "-3/2", "depth": "-1"}, "wd": {"width": "1/2", "depth": "0"}},
  "blocks.*.mlp.fc2.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "-1/2", "depth": "0"}, "eps": {"width": "-3/2", "depth": "-1"}, "wd": {"width": "1/2", "depth": "0"}},
  "ln_f.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "head.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}}},
 "open": [
  {"what": "q/k balance: only the product m_q*m_k enters the logits", "family": "m_q ~ n^(-1/2+c), m_k ~ n^(-1/2-c), with lr_q ~ n^(-1/2-c), lr_k ~ n^(-1/2+c) and eps/wd following; picked c=0 so q and k coordinates are both Theta(1)"},
  {"what": "Pre-norm gain knob versus the knobs it feeds", "family": "m_ln_1 ~ n^c with m_q, m_k, m_v ~ n^(-1/2-c) (likewise m_ln_2 with m_fc1; m_ln_f with m_head); gain lr stays n^0, gain eps shifts by n^(-c), the fed matrices' lr by n^(+c), their eps by n^(-c) and their wd by n^(-c); picked c=0 so the normalised stream is Theta(1)"},
  {"what": "Global stream scale: RMSNorm makes the function invariant (up to NORM_EPS) to a common factor on everything written to the stream", "family": "m_wte, m_wpe, m_o, m_fc2 all times n^c L^d, lr unchanged, eps of every parameter shifted by the corresponding gradient factor; picked c=d=0 because requirement 1 asks for Theta(1) stream coordinates"},
  {"what": "Weight decay of head.weight depends on whether P·x is taken as aligned (order n) or random (order sqrt(n))", "family": "wd width exponent 0 (aligned, trained regime, picked) or 1/2 (init-like, unaligned)"},
  {"what": "Weight decay of the norm gains: the criterion is degenerate because decay pulls the gain toward 0, not toward its init of 1", "family": "wd exponent 0 on both axes by the lr*wd = Theta(1) reading; in practice the user may set base wd = 0 for gains"}],
 "assumptions": [
  "Adam step is ~lr per stored entry; eps kept in fixed ratio to the gradient RMS of the stored tensor",
  "Worst-case alignment: updates aligned with their inputs, stream changes aligned with W_head^T, per-block contributions add coherently over depth",
  "m_head ~ 1/n is forced by stability after one step of feature movement; init logits then vanish as n^(-1/2), which is allowed",
  "Depth regime is 1/L branches (m_o, m_fc2 ~ 1/L) with Theta(1) in-block feature updates, as requirement 3 specifies, so every lr has depth exponent 0 and block-internal gradients carry a 1/L factor",
  "HEAD_DIM, sequence length, vocabulary, batch size and step count are fixed, so attention logits and softmax averages contribute only O(1) constants",
  "Weight decay is balanced in the trained regime, where each layer's output is the same order as its one-step aligned update, giving lr*wd = Theta(1)",
  "No numerical experiment was run; the exponents are derived, not fitted"]}
```