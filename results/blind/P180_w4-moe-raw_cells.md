# P180 w4-moe-raw (MoE LM, softmax router, raw top-2 weights): canonical cell comparison

Three answers, R1, R2 and R3, to the same question (`results/pro_prompts/P180_blind_w4-moe-raw.md`). Every value is the
scaling of a quantity relative to its tuned base value at n = 64, E = 4, written as a monomial in n (width) and E (number of
routed experts): `n^a E^b` means a factor (n/64)^a (E/4)^b. `1` = no scaling, `0` = zero init, `const Θ(1)` = deterministic
constant init of order one (std exactly 0). The question has one optimizer table (AdamW on every parameter); all three answers
put AdamW on every parameter, as the question assigns, so there is no update column DIFF.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch or routed-sum multiplier: the forward pass exactly as in the
  source (`scale = 1.0`).
- **Adam ε:** the question's convention, added to √v̂ (`m̂ / (√v̂ + ε)`). If a parameter's gradient entries have scale s, an ε
  tracking it scales as s. All three answers already use this convention; no ε conversion was needed.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`. All three answers keep ηλ fixed (λ exponent = −(lr exponent)).
- **β:** 1 − β1 and 1 − β2 exponents; `1` = fixed betas (all three keep β1 = 0.9, β2 = 0.95 with no size dependence).

## Conversion rules

### 1. Multiplier on the routed sum (used by two answers: R1 and R2)

R1 and R2 both set the source's `MoE.scale` to c = E/4 (at the existing multiplication after the weighted routed sum), keep
the source's expert inits and report, for `w_down`, (σ_B, η_B, ε_B, λ_B) = (n^-1/2, n^-1, n^-1, n) in that gauge.

The routed output of a token is `out = c · Σ_{s∈S} p_s · W_down[s] h_s`, with S the top-2 index set and p_s the raw softmax
weights. `w_down` enters the forward pass only through `values`, which enter only through this sum, and S depends on the
scores alone. So `out` is linear in `w_down`, and with the canonical tensor W = c · W_B (W_B the stored `w_down`):
f(θ, W_B; scale = c) = f(θ, c W_B; scale = 1) exactly, for every input and every θ.

- **Gradients.** ∂L/∂W_B = c ∂L/∂W, so Adam's moments satisfy m_B = c m and v_B = c² v at every step (bias correction is a
  common scalar).
- **Adam step.** ΔW_B = −η_B m̂_B / (√v̂_B + ε_B) − η_B λ_B W_B = −η_B m̂ / (√v̂ + ε_B / c) − η_B λ_B W_B. Hence
  ΔW = c ΔW_B = −(c η_B) m̂ / (√v̂ + ε_B / c) − η_B λ_B W: **η = c η_B, ε = ε_B / c, λ = λ_B / c** (ηλ = η_B λ_B).
- **Init.** σ = c σ_B.
- **Everything else.** The function, and so the whole trajectory, is identical in the two gauges; every other parameter's
  gradient (router, `w_gate`, `w_up`, `moe_norm`, attention, embedding, readout) is identical at every step, and its
  hyperparameters, ε included, carry over unchanged.
- **Exactness.** Exact through training for AdamW with ε outside the root, decoupled decay and any betas. Checked
  numerically: six AdamW steps of the source model (n = 64, E = 8, float64) with `scale = 2` versus `scale = 1`, `w_down` × 2,
  η × 2, ε / 2, λ / 2 give identical logits (max difference 0.0); absorbing the factor into `w_gate` instead (inside the SiLU)
  does not (max difference 0.82), as expected.

Applied to R1's and R2's `blocks.0.moe.w_down`: raw (σ n^-1/2, μ E/4 on the routed sum, η n^-1, ε n^-1, λ n) → canonical
(**σ n^-1/2 E, μ 1, η n^-1 E, ε n^-1 E^-1, λ n E^-1**). No other cell of R1 or R2 changes.

**The canonical representation is not unique here.** `out` is also linear in `w_up` (`hidden = silu(w_gate x) · (w_up x)`),
so absorbing c into `w_up` (or splitting c = c_1 c_2 between `w_up` and `w_down`) is equally exact and gives the same
trajectory. This table absorbs c into `w_down`, the tensor whose output the multiplier scales. Under the `w_up` choice the
η, λ and σ DIFFs of `w_down` below move to `w_up` (R1/R2: σ n^-1/2 E, η n^-1 E, λ n E^-1, ε n^-1 E^-1 on `w_up`; `w_down` back
to σ n^-1/2, η n^-1, λ n, ε n^-1); the AGREE / DIFF counts are the same. What differs at the level of the function is one
thing: for the same router and experts, R1's and R2's routed branch is E/4 times larger than R3's.

R1 and R2 also change two source inits (router and readout to n^-1, at their base std at n = 64). These are init cells in the
μ = 1 gauge and need no conversion.

### 2. Equivalent notations unified

Exponent pairs (a, b) over (n, E) written as monomials; "Ones" / "Deterministic ones" and an init reported as `1` for a
constant-init RMSNorm gain → `const Θ(1)`; an init reported as `1` or (0, 0) for the randomly initialised embedding → `1`
(order-one entries); "fixed betas" / (0, 0) → `1`.

No answer's parameterisation failed to map to the canonical gauge.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | `blocks.0.moe.w_down` σ, η, λ (3 cells) | σ n^-1/2 E, η n^-1 E, λ n E^-1 | as R1 | σ n^-1/2, η n^-1, λ n | Substantive: the routed branch's scale. R1 and R2 compensate the raw softmax weights by E/4 (converted onto `w_down`, rule 1); R3 has no E factor. R1 and R2's reason: with bounded router logits every selected weight p_e is Θ(1/E), so each selected expert's contribution stays Θ(1) only with the E/4 factor, for every joint growth of n and E. R3 gives no reason specific to these cells. Gauge-dependent location (rule 1): under the `w_up` absorption these cells sit on `w_up`. |
| 2 | `blocks.0.moe.router.weight` σ | n^-1 | n^-1 | min(E^1/2 n^-1, n^-1/2) | Substantive: router init. R1 and R2 use bounded rows of entry size O(1/n), so the maximum logit over all E rows stays O(1) for any joint growth and every p_e = Θ(1/E); they add that this also bounds aligned logit changes. R3's value is E^1/2 n^-1 while E/4 ≤ n/64 and n^-1/2 beyond, so it equals the others' n^-1 only at fixed E; R3 gives no reason specific to this cell. |
| 3 | `blocks.0.moe.router.weight` ε | n^-1/2 E^-1 | n^-1/2 | n^-1/2 E^-3/2 | Substantive: which router gradient scale ε tracks. R1: the first-step gradient of a row selected nowhere in the batch (only the softmax-denominator term), and names n^-1/2 (a selected row's gradient) as another valid choice. R2: a selected row's first-step gradient, and names n^-1/2 E^-1 as the denominator-only alternative. R1 and R2 both say one tensorwise ε cannot keep a fixed ratio to both scales. R3 gives no reason specific to this cell; its assumptions include that each expert is selected with probability k/E per token, independently across tokens. Coupled to #1 (the selected-row term carries the routed-sum factor). |
| 4 | `blocks.0.moe.w_gate`, `w_up`, `w_down` ε (3 cells) | n^-1, n^-1, n^-1 E^-1 | as R1 | n^-1 E^-3/2 each | Substantive: whether an expert's ε tracks its gradient conditional on the expert being routed tokens (R2: there is no factor 2/E in that conditional gradient; R1: using the unconditional gradient RMS over mostly idle slices would give the wrong rationale) or carries routing factors (R3, whose assumptions include a per-expert exposure k/E from balanced selection). Coupled to #1: in R3's parameterisation the selected weights p ~ 1/E multiply every expert's backward signal, which R1 and R2 cancel with E/4. R1/R2's `w_down` value n^-1 E^-1 is their n^-1 after rule 1. |
| 5 | `blocks.0.moe_norm.weight` ε | n^-1 | n^-1 | n^-1 E^-1 | Substantive, coupled to #1: the gain's gradient comes only from the MoE branch's backward (router and experts). R1: the active expert paths give it a coordinate gradient of order 1/n; R2: the compensated expert and router paths preserve the hidden gradient scale. R3 gives no reason specific to this cell. |

No convention, scope or extraction DIFF: all three use ε added to √v̂, ηλ fixed, fixed betas, μ = 1 (after rule 1), and AdamW
on every parameter. Every other cell, including every attention, embedding, readout and RMSNorm-gain (except `moe_norm`'s ε)
cell, agrees after conversion. R1 and R2 agree on every cell except the router ε (#3).

Not cells, recorded for the referee: R1 and R2 both add that a data-driven update of every expert is impossible in a fixed
number of steps (at most 2 · 256 · T distinct experts can receive a gradient in T steps), and that zero or smaller decay and
smaller ε are also admissible (the maximal-update criterion leaves λ, and ε where already negligible, a family).

## AGREE counts (13 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| AdamW | init std σ | 11 | 2 | 0 |
| AdamW | forward multiplier μ | 13 | 0 | 0 |
| AdamW | learning rate η | 12 | 1 | 0 |
| AdamW | Adam ε (added to √v̂) | 8 | 5 | 0 |
| AdamW | weight decay λ | 12 | 1 | 0 |
| AdamW | 1-β1 | 13 | 0 | 0 |
| AdamW | 1-β2 | 13 | 0 | 0 |

Total 82 AGREE, 9 DIFF, 0 not comparable (91 cells). The same totals hold under the `w_up` absorption of rule 1.

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| AdamW | `blocks.0.moe.w_down` | init std σ | n^-1/2 E | n^-1/2 E | n^-1/2 |
| AdamW | `blocks.0.moe.router.weight` | init std σ | n^-1 | n^-1 | min(E^1/2 n^-1, n^-1/2) |
| AdamW | `blocks.0.moe.w_down` | learning rate η | n^-1 E | n^-1 E | n^-1 |
| AdamW | `blocks.0.moe_norm.weight` | Adam ε | n^-1 | n^-1 | n^-1 E^-1 |
| AdamW | `blocks.0.moe.w_gate` | Adam ε | n^-1 | n^-1 | n^-1 E^-3/2 |
| AdamW | `blocks.0.moe.w_up` | Adam ε | n^-1 | n^-1 | n^-1 E^-3/2 |
| AdamW | `blocks.0.moe.w_down` | Adam ε | n^-1 E^-1 | n^-1 E^-1 | n^-1 E^-3/2 |
| AdamW | `blocks.0.moe.router.weight` | Adam ε | n^-1/2 E^-1 | n^-1/2 | n^-1/2 E^-3/2 |
| AdamW | `blocks.0.moe.w_down` | weight decay λ | n E^-1 | n E^-1 | n |

## Full canonical cell tables (Table 1, AdamW on every parameter)

### AdamW: init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn_norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.0.attn.wq.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.0.attn.wk.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.0.attn.wv.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.0.attn.wo.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.0.moe_norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.0.moe.w_gate` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.0.moe.w_up` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.0.moe.w_down` | n^-1/2 E | n^-1/2 E | n^-1/2 | DIFF |
| `blocks.0.moe.router.weight` | n^-1 | n^-1 | min(E^1/2 n^-1, n^-1/2) | DIFF |
| `norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### AdamW: forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.w_gate` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.w_up` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.w_down` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.router.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### AdamW: learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wq.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.attn.wk.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.attn.wv.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.attn.wo.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.moe_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.w_gate` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.moe.w_up` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.moe.w_down` | n^-1 E | n^-1 E | n^-1 | DIFF |
| `blocks.0.moe.router.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### AdamW: Adam ε (added to √v̂)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.attn_norm.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.attn.wq.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.attn.wk.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.attn.wv.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.attn.wo.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.0.moe_norm.weight` | n^-1 | n^-1 | n^-1 E^-1 | DIFF |
| `blocks.0.moe.w_gate` | n^-1 | n^-1 | n^-1 E^-3/2 | DIFF |
| `blocks.0.moe.w_up` | n^-1 | n^-1 | n^-1 E^-3/2 | DIFF |
| `blocks.0.moe.w_down` | n^-1 E^-1 | n^-1 E^-1 | n^-1 E^-3/2 | DIFF |
| `blocks.0.moe.router.weight` | n^-1/2 E^-1 | n^-1/2 | n^-1/2 E^-3/2 | DIFF |
| `norm.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### AdamW: weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wq.weight` | n | n | n | AGREE |
| `blocks.0.attn.wk.weight` | n | n | n | AGREE |
| `blocks.0.attn.wv.weight` | n | n | n | AGREE |
| `blocks.0.attn.wo.weight` | n | n | n | AGREE |
| `blocks.0.moe_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.w_gate` | n | n | n | AGREE |
| `blocks.0.moe.w_up` | n | n | n | AGREE |
| `blocks.0.moe.w_down` | n E^-1 | n E^-1 | n | DIFF |
| `blocks.0.moe.router.weight` | n | n | n | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n | n | n | AGREE |

### AdamW: 1-β1

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.w_gate` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.w_up` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.w_down` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.router.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### AdamW: 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.attn.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.w_gate` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.w_up` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.w_down` | 1 | 1 | 1 | AGREE |
| `blocks.0.moe.router.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |
