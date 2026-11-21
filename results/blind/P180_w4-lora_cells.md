# P180 w4-lora (LoRA adapters on a frozen pretrained GPT, AdamW): canonical cell comparison

Three answers, R1, R2 and R3. Every value is the scaling of a quantity relative to its tuned value at the reference point
n = 64, L = 1, written as a monomial in the question's n and L (`1` = no scaling, `0` = zero init, `const Θ(1)` =
deterministic constant init of order one). The question has one optimizer table (AdamW on the adapters); there is no
Muon table. Scored rows are the eight trainable adapter matrices `h.*.{c_attn,c_proj,c_fc,c_out}.{A,B}.weight` (every
answer gives every block index the same rule, so `h.*` covers all blocks). The 17 frozen base rows take no step; the
init each answer states for the pretraining run that produced the checkpoint is listed in an unscored context table at
the end.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, the forward pass as written in the source;
  frozen base weights used exactly as stored.
- **Adam ε:** the question's convention, added to √v̂ (`m̂ / (√v̂ + ε)`). If a parameter's gradient entries have scale s,
  an ε tracking it scales as s.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`.
- **β:** 1 − β1 and 1 − β2 exponents; `1` = fixed betas.
- **Update:** the question assigns AdamW to every adapter matrix; the "update" table checks each answer used it.

## Conversion rules

### 1. No reparametrisation was needed

Each canonical convention was checked against each answer:

- **μ and residual multipliers.** All three answers report μ = 1 for all eight rows and introduce no residual-branch or
  adapter-output multiplier. The factor 1/L on the terminal projections (`c_proj`, `c_out`) sits, in all three, in
  the stored pretrained weights and biases of the checkpoint (the question's "used exactly as stored") and, during
  fine-tuning, in the terminal `B.weight` learning rate. There is therefore no multiplier on a matrix output to map, and
  no forward multiplier on a residual sum or inside a nonlinearity.
- **ε convention.** All three state ε added to √v̂, the question's convention. Their values sit at gradient scale (for
  example every `A.weight` has a gradient of scale 1/L once active and ε L^-1 in all three), so no exponent was halved or
  doubled.
- **Weight decay.** In every answer and every row the λ exponent is minus the η exponent (ηλ per step fixed), decoupled as
  in the question. No conversion.
- **Reference point.** One answer writes `(n/64)^a L^b`, another `n^p L^q` relative to n = 64, L = 1, the third plain
  monomials; these differ by constant factors only, so the exponents carry over unchanged.
- **Constant 1/L vs 1/(2L).** One answer remarks that 1/L in place of 1/(2L) (for 2L branches) keeps the reference value at
  L = 1; a constant factor, no exponent change.

### 2. Equivalent notations unified

Exponent pairs `(a, b)` over (n, L) written as monomials `n^a L^b`; "Zero" / "exactly zero" → `0`; "keep β1 = 0.9,
β2 = 0.95", "(0,0)" and "1" for the β entries → `1`; a frozen row's missing step quantities → `N/A`.

No answer's parameterisation failed to map to the canonical gauge.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | init σ of the four `A.weight` rows (4 cells) | n^-1, data-dependent: each of the r = 8 rows is a frozen-checkpoint input activation of that adapter on a fixed set of calibration inputs, divided by d_in; B = 0 | n^-1, independent centred (the source's Kaiming draw multiplied by √(64/n)); B = 0 | n^-1, independent random; B = 0 | Substantive: the init law of `A` (the std exponent agrees). All three move the source's Kaiming std n^-1/2 to n^-1. R1 and R2 both argue that the n^-1/2 independent init lets a later bottleneck activation grow like √n after order-one adapter steps, already at L = 1. R1 argues that with an independent `A` the first adapter output update vanishes like n^-1/2, so it takes the data-aligned init and gives iid n^-1 as a delayed alternative. R2 takes the independent n^-1 init, says it gives the full feature update from the second optimizer step on, and gives a data-dependent `A_0 = C X / d_in` as the alternative for a full first-step response. R3 gives the independent init without discussing a data-dependent one; its listed assumptions record that a gradient exactly zero at init because a zero-initialised factor multiplies it is read from the first step where it is nonzero. |
| 2 | Adam ε of the four `B.weight` rows (4 cells) | inner (`c_attn`, `c_fc`) n^-1 L^-1; terminal (`c_proj`, `c_out`) n^-1 | n^-3/2 L^-1; n^-3/2 | n^-3/2 L^-1; n^-3/2 | Substantive, a direct consequence of #1: the `B` gradient is δ (Ax)^T, and at the first step Ax has scale 1 under the data-dependent `A` and n^-1/2 under the independent `A`. R1 states that under its independent alternative ε_B must be smaller by n^-1/2 (giving R2's and R3's values); R2 states that under its data-dependent alternative the `B.weight` ε becomes n^-1 L^-1 (inner) and n^-1 (terminal) (R1's values). R1 and R2 both say a smaller ε also permits maximal updates. R2 says its ε preserves a tuned ε's effect on each factor's first active update; R1 says its ε follows the gradient scales at fixed step count and Adam coefficients; R3's listed assumptions note that an ε sized at a gradient scale below the later trained gradient falls relative to that gradient along n. |

Conditional on the init law of `A`, the three answers agree on every one of the 56 scored cells. Every learning rate,
multiplier, weight decay, β and update assignment, every `A.weight` ε, and every `B.weight` init agree.

## AGREE counts (8 trainable rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| AdamW | update | 8 | 0 | 0 |
| AdamW | init std σ | 4 | 4 | 0 |
| AdamW | forward multiplier μ | 8 | 0 | 0 |
| AdamW | learning rate η | 8 | 0 | 0 |
| AdamW | Adam ε (added to √v̂) | 4 | 4 | 0 |
| AdamW | weight decay λ | 8 | 0 | 0 |
| AdamW | 1-β1 | 8 | 0 | 0 |
| AdamW | 1-β2 | 8 | 0 | 0 |

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| AdamW | `h.*.c_attn.A.weight` | init std σ | n^-1 (data-dependent) | n^-1 (independent) | n^-1 (independent) |
| AdamW | `h.*.c_proj.A.weight` | init std σ | n^-1 (data-dependent) | n^-1 (independent) | n^-1 (independent) |
| AdamW | `h.*.c_fc.A.weight` | init std σ | n^-1 (data-dependent) | n^-1 (independent) | n^-1 (independent) |
| AdamW | `h.*.c_out.A.weight` | init std σ | n^-1 (data-dependent) | n^-1 (independent) | n^-1 (independent) |
| AdamW | `h.*.c_attn.B.weight` | Adam ε | n^-1 L^-1 | n^-3/2 L^-1 | n^-3/2 L^-1 |
| AdamW | `h.*.c_proj.B.weight` | Adam ε | n^-1 | n^-3/2 | n^-3/2 |
| AdamW | `h.*.c_fc.B.weight` | Adam ε | n^-1 L^-1 | n^-3/2 L^-1 | n^-3/2 L^-1 |
| AdamW | `h.*.c_out.B.weight` | Adam ε | n^-1 | n^-3/2 | n^-3/2 |

## Full canonical cell tables

### AdamW: update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `h.*.c_attn.A.weight` | AdamW | AdamW | AdamW | AGREE |
| `h.*.c_attn.B.weight` | AdamW | AdamW | AdamW | AGREE |
| `h.*.c_proj.A.weight` | AdamW | AdamW | AdamW | AGREE |
| `h.*.c_proj.B.weight` | AdamW | AdamW | AdamW | AGREE |
| `h.*.c_fc.A.weight` | AdamW | AdamW | AdamW | AGREE |
| `h.*.c_fc.B.weight` | AdamW | AdamW | AdamW | AGREE |
| `h.*.c_out.A.weight` | AdamW | AdamW | AdamW | AGREE |
| `h.*.c_out.B.weight` | AdamW | AdamW | AdamW | AGREE |

### AdamW: init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `h.*.c_attn.A.weight` | n^-1 (data-dependent) | n^-1 (independent) | n^-1 (independent) | DIFF |
| `h.*.c_attn.B.weight` | 0 | 0 | 0 | AGREE |
| `h.*.c_proj.A.weight` | n^-1 (data-dependent) | n^-1 (independent) | n^-1 (independent) | DIFF |
| `h.*.c_proj.B.weight` | 0 | 0 | 0 | AGREE |
| `h.*.c_fc.A.weight` | n^-1 (data-dependent) | n^-1 (independent) | n^-1 (independent) | DIFF |
| `h.*.c_fc.B.weight` | 0 | 0 | 0 | AGREE |
| `h.*.c_out.A.weight` | n^-1 (data-dependent) | n^-1 (independent) | n^-1 (independent) | DIFF |
| `h.*.c_out.B.weight` | 0 | 0 | 0 | AGREE |

### AdamW: forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `h.*.c_attn.A.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_attn.B.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_proj.A.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_proj.B.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_fc.A.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_fc.B.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_out.A.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_out.B.weight` | 1 | 1 | 1 | AGREE |

### AdamW: learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `h.*.c_attn.A.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `h.*.c_attn.B.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_proj.A.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `h.*.c_proj.B.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `h.*.c_fc.A.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `h.*.c_fc.B.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_out.A.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `h.*.c_out.B.weight` | L^-1 | L^-1 | L^-1 | AGREE |

### AdamW: Adam ε (added to √v̂)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `h.*.c_attn.A.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `h.*.c_attn.B.weight` | n^-1 L^-1 | n^-3/2 L^-1 | n^-3/2 L^-1 | DIFF |
| `h.*.c_proj.A.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `h.*.c_proj.B.weight` | n^-1 | n^-3/2 | n^-3/2 | DIFF |
| `h.*.c_fc.A.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `h.*.c_fc.B.weight` | n^-1 L^-1 | n^-3/2 L^-1 | n^-3/2 L^-1 | DIFF |
| `h.*.c_out.A.weight` | L^-1 | L^-1 | L^-1 | AGREE |
| `h.*.c_out.B.weight` | n^-1 | n^-3/2 | n^-3/2 | DIFF |

### AdamW: weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `h.*.c_attn.A.weight` | n | n | n | AGREE |
| `h.*.c_attn.B.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_proj.A.weight` | n | n | n | AGREE |
| `h.*.c_proj.B.weight` | L | L | L | AGREE |
| `h.*.c_fc.A.weight` | n | n | n | AGREE |
| `h.*.c_fc.B.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_out.A.weight` | n | n | n | AGREE |
| `h.*.c_out.B.weight` | L | L | L | AGREE |

### AdamW: 1-β1

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `h.*.c_attn.A.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_attn.B.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_proj.A.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_proj.B.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_fc.A.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_fc.B.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_out.A.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_out.B.weight` | 1 | 1 | 1 | AGREE |

### AdamW: 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `h.*.c_attn.A.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_attn.B.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_proj.A.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_proj.B.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_fc.A.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_fc.B.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_out.A.weight` | 1 | 1 | 1 | AGREE |
| `h.*.c_out.B.weight` | 1 | 1 | 1 | AGREE |

## Context (unscored): frozen base rows

The question asks for no rows for the frozen weights; they take no step (η, ε, λ, β `N/A` in all three answers) and
μ = 1 in all three. The column below is the init of the pretraining run that produced the checkpoint, as each answer
states it (in a table, or in prose). `not stated` = the answer gives no scale for that tensor. Not counted above.

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `wte.weight` | 1 | not stated | 1 | agree where stated |
| `wpe.weight` | 1 | not stated | 1 | agree where stated |
| `h.*.ln_1.weight` | const Θ(1) (default) | not stated | const Θ(1) | agree where stated |
| `h.*.ln_1.bias` | 0 (default) | not stated | 0 | agree where stated |
| `h.*.c_attn.base.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `h.*.c_attn.base.bias` | n^-1/2 (the source's default, stated as sufficient) | not stated | 1 | DIFF |
| `h.*.c_proj.base.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `h.*.c_proj.base.bias` | n^-1/2 L^-1 (the source's default times L^-1) | carries L^-1; n scale not stated | L^-1 | DIFF |
| `h.*.ln_2.weight` | const Θ(1) (default) | not stated | const Θ(1) | agree where stated |
| `h.*.ln_2.bias` | 0 (default) | not stated | 0 | agree where stated |
| `h.*.c_fc.base.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `h.*.c_fc.base.bias` | n^-1/2 (the source's default, stated as sufficient) | not stated | 1 | DIFF |
| `h.*.c_out.base.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `h.*.c_out.base.bias` | n^-1/2 L^-1 (the source's default times L^-1) | carries L^-1; n scale not stated | L^-1 | DIFF |
| `ln_f.weight` | const Θ(1) (default) | not stated | const Θ(1) | agree where stated |
| `ln_f.bias` | 0 (default) | not stated | 0 | agree where stated |
| `lm_head.weight` | n^-1 | n^-1 | n^-1 | AGREE |

Context counts: 5 AGREE, 8 agree where stated (one answer silent), 4 DIFF (the n exponent of the four base biases'
pretraining init; every answer that states an L factor on the terminal biases gives L^-1).
