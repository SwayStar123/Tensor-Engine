# P170 (attention-score probes): canonical cell comparison

Three answers, R1, R2 and R3, for three independent networks (`ProbeScoreBias`, `ProbeSink`, `ProbeRope`). Every value is the
scaling of a quantity relative to its tuned value at the reference size n = 256, written as a monomial in n (`1` = no scaling,
`0` = zero init, `N/A` = the quantity does not exist for that optimizer). Rows are each network's `named_parameters()` names in
registration order (Tables 1 and 2) and the source's `# [tN]` tags (Table T). There are no repeated blocks, so no index
wildcards.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch or other multiplier, the forward pass exactly as in the source
  (score scale 1/√32 kept as written).
- **Adam ε:** the question's convention, ε added to √v̂ (`m̂ / (√v̂ + ε)`). An ε tracking a gradient of entry scale s scales as s.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`, for both tables.
- **β:** exponents of 1 − β1 and 1 − β2 (Table 1) and of 1 − β for the heavy-ball momentum (Table 2, row "1−β (momentum)");
  `1` = fixed. The question's SGD has no second-moment coefficient and no ε, so its `1−β2` and `ε` rows are `N/A` for every
  answer (a reported `1`, a dash, "irrelevant", or silence all read as `N/A`).
- **Init:** exponent of the init standard deviation; `0` = deterministic zero init (`sink`, which no answer gives a power law).
  `tok.weight` and `rel.weight` are random N(0, 1) tables, so `1` there means order-one random entries.
- **Table T:** exponents of n of (a) the tagged tensor's typical entry RMS at init, (b) the typical entry RMS of ∂ℓ/∂t at init,
  (c) the typical entry RMS of its per-step change under Table 1's rules.

## Conversion rules

No reparametrisation was needed. All three answers already use the canonical gauge:

- **Multipliers.** Every answer sets μ = 1 on every parameter and introduces no branch multiplier (R1: "the gauge μ=1 for every
  parameter … none of the probes needs a branch multiplier"; R2: "the μ=1 gauge for every parameter"; R3: μ = 1 on every
  row). The trajectory is therefore the source's own, and no other parameter's hyperparameters (ε included) are affected.
- **ε.** Every answer places ε added to √v̂ and sizes it at the gradient's entry scale (R1: ε "like √v̂"; R2: ε(n) = r^g ε(256)
  with g the gradient exponent, "the relative size of the two terms in the denominator"; R3: ε at the gradient's entry scale,
  e.g. ε = 1 on `out.weight`, whose gradient is order one, and n^-1 on the n × n matrices, whose gradients are Θ(n^-1)).
  No halving or doubling was applied.
- **Weight decay.** Every answer keeps ηλ fixed (λ exponent = −η exponent in both tables), the question's decoupled convention.
- **Notation only.** Exponent p → n^p (`0` → `1`, `1` → `n`, `−1/2` → `n^-1/2`); `n^(-1/2)` → `n^-1/2`; "Exactly zero" → `0`;
  "betas exponent 0" / "momentum coefficient exponent 0" / "0, 0" → `1`; `—`, `-`, "SGD has no ε" → `N/A`.

Every answer mapped to the canonical gauge; nothing is `not convertible`.

## DIFF list (classified, not judged)

No value, scope or convention DIFF: all 331 cells agree after notation unification. Recorded for completeness (none is a cell
disagreement):

| # | item | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | Table 2 `1−β2` (no such coefficient in the question's SGD) | not reported | not reported | reports `1` | convention: read `N/A` for all; no exponent at stake |
| 2 | `sink` init | "Exactly zero" | "Exactly zero" | `0` | notation: same zero init |
| 3 | Qualifications beside the cells | masked entries of `ProbeSink`'s [t4] have exactly zero gradient; masked [t5] entries have zero value and change but nonzero gradient as inputs to `probs @ v`; `ProbeRope`'s first query has zero gradient; a common offset over a head's 8 buckets is a softmax null direction; degenerate data (a sequence repeating one token) zero the q/k gradients; a coefficient tuned to zero stays zero, and stability alone needs no nonzero ε damping or decay | the same structural-zero, null-direction and degenerate-data remarks; also admits a smaller positive readout init under Adam, other ε laws with a compensating η (exponent u + max(0, e − g)), and zero or vanishing decay | assumes attention weights stay within constant factors of uniform (bounded score range), every gradient coordinate receives signal, gradient contributions across uses and positions do not cancel, and random backward products are at their CLT size; the readout init is maximal only while the readout's coherence with its input change stays bounded away from zero | not cells; the tables are the generic, non-degenerate case in all three |

## AGREE count summary

| table | quantity | rows (3 networks) | AGREE | DIFF | n/c |
|---|---|---|---|---|---|
| Table 1 (AdamW) | each of σ, μ, η, ε, λ, 1−β1, 1−β2 | 20 | 20 | 0 | 0 |
| Table 2 (SGD) | each of σ, μ, η, ε (N/A), λ, 1−β (momentum), 1−β2 (N/A) | 20 | 20 | 0 | 0 |
| Table T | each of (a), (b), (c) | 17 | 17 | 0 | 0 |
| **all** | | **331** | **331** | **0** | **0** |

## AGREE counts per network × table × quantity

| network | table | quantity | rows | AGREE | DIFF | n/c |
|---|---|---|---|---|---|---|
| ProbeScoreBias | Table 1 (AdamW) | init std σ | 7 | 7 | 0 | 0 |
| ProbeScoreBias | Table 1 (AdamW) | forward multiplier μ | 7 | 7 | 0 | 0 |
| ProbeScoreBias | Table 1 (AdamW) | learning rate η | 7 | 7 | 0 | 0 |
| ProbeScoreBias | Table 1 (AdamW) | Adam ε (added to √v̂) | 7 | 7 | 0 | 0 |
| ProbeScoreBias | Table 1 (AdamW) | weight decay λ | 7 | 7 | 0 | 0 |
| ProbeScoreBias | Table 1 (AdamW) | 1−β1 | 7 | 7 | 0 | 0 |
| ProbeScoreBias | Table 1 (AdamW) | 1−β2 | 7 | 7 | 0 | 0 |
| ProbeScoreBias | Table 2 (SGD) | init std σ | 7 | 7 | 0 | 0 |
| ProbeScoreBias | Table 2 (SGD) | forward multiplier μ | 7 | 7 | 0 | 0 |
| ProbeScoreBias | Table 2 (SGD) | learning rate η | 7 | 7 | 0 | 0 |
| ProbeScoreBias | Table 2 (SGD) | ε | 7 | 7 | 0 | 0 |
| ProbeScoreBias | Table 2 (SGD) | weight decay λ | 7 | 7 | 0 | 0 |
| ProbeScoreBias | Table 2 (SGD) | 1−β (momentum) | 7 | 7 | 0 | 0 |
| ProbeScoreBias | Table 2 (SGD) | 1−β2 | 7 | 7 | 0 | 0 |
| ProbeScoreBias | Table T | (a) init entry RMS | 6 | 6 | 0 | 0 |
| ProbeScoreBias | Table T | (b) init loss-gradient RMS | 6 | 6 | 0 | 0 |
| ProbeScoreBias | Table T | (c) per-step change RMS | 6 | 6 | 0 | 0 |
| ProbeSink | Table 1 (AdamW) | init std σ | 7 | 7 | 0 | 0 |
| ProbeSink | Table 1 (AdamW) | forward multiplier μ | 7 | 7 | 0 | 0 |
| ProbeSink | Table 1 (AdamW) | learning rate η | 7 | 7 | 0 | 0 |
| ProbeSink | Table 1 (AdamW) | Adam ε (added to √v̂) | 7 | 7 | 0 | 0 |
| ProbeSink | Table 1 (AdamW) | weight decay λ | 7 | 7 | 0 | 0 |
| ProbeSink | Table 1 (AdamW) | 1−β1 | 7 | 7 | 0 | 0 |
| ProbeSink | Table 1 (AdamW) | 1−β2 | 7 | 7 | 0 | 0 |
| ProbeSink | Table 2 (SGD) | init std σ | 7 | 7 | 0 | 0 |
| ProbeSink | Table 2 (SGD) | forward multiplier μ | 7 | 7 | 0 | 0 |
| ProbeSink | Table 2 (SGD) | learning rate η | 7 | 7 | 0 | 0 |
| ProbeSink | Table 2 (SGD) | ε | 7 | 7 | 0 | 0 |
| ProbeSink | Table 2 (SGD) | weight decay λ | 7 | 7 | 0 | 0 |
| ProbeSink | Table 2 (SGD) | 1−β (momentum) | 7 | 7 | 0 | 0 |
| ProbeSink | Table 2 (SGD) | 1−β2 | 7 | 7 | 0 | 0 |
| ProbeSink | Table T | (a) init entry RMS | 6 | 6 | 0 | 0 |
| ProbeSink | Table T | (b) init loss-gradient RMS | 6 | 6 | 0 | 0 |
| ProbeSink | Table T | (c) per-step change RMS | 6 | 6 | 0 | 0 |
| ProbeRope | Table 1 (AdamW) | init std σ | 6 | 6 | 0 | 0 |
| ProbeRope | Table 1 (AdamW) | forward multiplier μ | 6 | 6 | 0 | 0 |
| ProbeRope | Table 1 (AdamW) | learning rate η | 6 | 6 | 0 | 0 |
| ProbeRope | Table 1 (AdamW) | Adam ε (added to √v̂) | 6 | 6 | 0 | 0 |
| ProbeRope | Table 1 (AdamW) | weight decay λ | 6 | 6 | 0 | 0 |
| ProbeRope | Table 1 (AdamW) | 1−β1 | 6 | 6 | 0 | 0 |
| ProbeRope | Table 1 (AdamW) | 1−β2 | 6 | 6 | 0 | 0 |
| ProbeRope | Table 2 (SGD) | init std σ | 6 | 6 | 0 | 0 |
| ProbeRope | Table 2 (SGD) | forward multiplier μ | 6 | 6 | 0 | 0 |
| ProbeRope | Table 2 (SGD) | learning rate η | 6 | 6 | 0 | 0 |
| ProbeRope | Table 2 (SGD) | ε | 6 | 6 | 0 | 0 |
| ProbeRope | Table 2 (SGD) | weight decay λ | 6 | 6 | 0 | 0 |
| ProbeRope | Table 2 (SGD) | 1−β (momentum) | 6 | 6 | 0 | 0 |
| ProbeRope | Table 2 (SGD) | 1−β2 | 6 | 6 | 0 | 0 |
| ProbeRope | Table T | (a) init entry RMS | 5 | 5 | 0 | 0 |
| ProbeRope | Table T | (b) init loss-gradient RMS | 5 | 5 | 0 | 0 |
| ProbeRope | Table T | (c) per-step change RMS | 5 | 5 | 0 | 0 |
| **all** | | | **331** | **331** | **0** | **0** |

## Raw DIFF cells

None. Every cell agrees after the notation unification above.

## Full canonical cell tables


### ProbeScoreBias: Table 1 (AdamW)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init std σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | learning rate η | 1 | 1 | 1 | AGREE |
| `tok.weight` | Adam ε (added to √v̂) | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | weight decay λ | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

### ProbeScoreBias: Table 2 (SGD)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init std σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | learning rate η | n | n | n | AGREE |
| `tok.weight` | ε | N/A | N/A | N/A | AGREE |
| `tok.weight` | weight decay λ | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

### ProbeScoreBias: Table 1 (AdamW)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `q.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `q.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `q.weight` | learning rate η | n^-1 | n^-1 | n^-1 | AGREE |
| `q.weight` | Adam ε (added to √v̂) | n^-1 | n^-1 | n^-1 | AGREE |
| `q.weight` | weight decay λ | n | n | n | AGREE |
| `q.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `q.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

### ProbeScoreBias: Table 2 (SGD)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `q.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `q.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `q.weight` | learning rate η | 1 | 1 | 1 | AGREE |
| `q.weight` | ε | N/A | N/A | N/A | AGREE |
| `q.weight` | weight decay λ | 1 | 1 | 1 | AGREE |
| `q.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `q.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

### ProbeScoreBias: Table 1 (AdamW)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `k.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `k.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `k.weight` | learning rate η | n^-1 | n^-1 | n^-1 | AGREE |
| `k.weight` | Adam ε (added to √v̂) | n^-1 | n^-1 | n^-1 | AGREE |
| `k.weight` | weight decay λ | n | n | n | AGREE |
| `k.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `k.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

### ProbeScoreBias: Table 2 (SGD)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `k.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `k.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `k.weight` | learning rate η | 1 | 1 | 1 | AGREE |
| `k.weight` | ε | N/A | N/A | N/A | AGREE |
| `k.weight` | weight decay λ | 1 | 1 | 1 | AGREE |
| `k.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `k.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

### ProbeScoreBias: Table 1 (AdamW)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `v.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `v.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `v.weight` | learning rate η | n^-1 | n^-1 | n^-1 | AGREE |
| `v.weight` | Adam ε (added to √v̂) | n^-1 | n^-1 | n^-1 | AGREE |
| `v.weight` | weight decay λ | n | n | n | AGREE |
| `v.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `v.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

### ProbeScoreBias: Table 2 (SGD)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `v.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `v.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `v.weight` | learning rate η | 1 | 1 | 1 | AGREE |
| `v.weight` | ε | N/A | N/A | N/A | AGREE |
| `v.weight` | weight decay λ | 1 | 1 | 1 | AGREE |
| `v.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `v.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

### ProbeScoreBias: Table 1 (AdamW)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `o.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `o.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `o.weight` | learning rate η | n^-1 | n^-1 | n^-1 | AGREE |
| `o.weight` | Adam ε (added to √v̂) | n^-1 | n^-1 | n^-1 | AGREE |
| `o.weight` | weight decay λ | n | n | n | AGREE |
| `o.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `o.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

### ProbeScoreBias: Table 2 (SGD)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `o.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `o.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `o.weight` | learning rate η | 1 | 1 | 1 | AGREE |
| `o.weight` | ε | N/A | N/A | N/A | AGREE |
| `o.weight` | weight decay λ | 1 | 1 | 1 | AGREE |
| `o.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `o.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

### ProbeScoreBias: Table 1 (AdamW)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `out.weight` | init std σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `out.weight` | learning rate η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | Adam ε (added to √v̂) | 1 | 1 | 1 | AGREE |
| `out.weight` | weight decay λ | n | n | n | AGREE |
| `out.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

### ProbeScoreBias: Table 2 (SGD)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `out.weight` | init std σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `out.weight` | learning rate η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | N/A | N/A | N/A | AGREE |
| `out.weight` | weight decay λ | n | n | n | AGREE |
| `out.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

### ProbeScoreBias: Table 1 (AdamW)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `rel.weight` | init std σ | 1 | 1 | 1 | AGREE |
| `rel.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `rel.weight` | learning rate η | 1 | 1 | 1 | AGREE |
| `rel.weight` | Adam ε (added to √v̂) | n^-1 | n^-1 | n^-1 | AGREE |
| `rel.weight` | weight decay λ | 1 | 1 | 1 | AGREE |
| `rel.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `rel.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

### ProbeScoreBias: Table 2 (SGD)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `rel.weight` | init std σ | 1 | 1 | 1 | AGREE |
| `rel.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `rel.weight` | learning rate η | n | n | n | AGREE |
| `rel.weight` | ε | N/A | N/A | N/A | AGREE |
| `rel.weight` | weight decay λ | n^-1 | n^-1 | n^-1 | AGREE |
| `rel.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `rel.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

### ProbeScoreBias: Table T

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| [t1] q | (a) init entry RMS | 1 | 1 | 1 | AGREE |
| [t1] q | (b) init loss-gradient RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] q | (c) per-step change RMS | 1 | 1 | 1 | AGREE |
| [t2] k | (a) init entry RMS | 1 | 1 | 1 | AGREE |
| [t2] k | (b) init loss-gradient RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] k | (c) per-step change RMS | 1 | 1 | 1 | AGREE |
| [t3] v | (a) init entry RMS | 1 | 1 | 1 | AGREE |
| [t3] v | (b) init loss-gradient RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t3] v | (c) per-step change RMS | 1 | 1 | 1 | AGREE |
| [t4] scores = q k^T / √32 | (a) init entry RMS | 1 | 1 | 1 | AGREE |
| [t4] scores = q k^T / √32 | (b) init loss-gradient RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t4] scores = q k^T / √32 | (c) per-step change RMS | 1 | 1 | 1 | AGREE |
| [t5] biased = scores + bias | (a) init entry RMS | 1 | 1 | 1 | AGREE |
| [t5] biased = scores + bias | (b) init loss-gradient RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t5] biased = scores + bias | (c) per-step change RMS | 1 | 1 | 1 | AGREE |
| [t6] y = softmax(biased) @ v | (a) init entry RMS | 1 | 1 | 1 | AGREE |
| [t6] y = softmax(biased) @ v | (b) init loss-gradient RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t6] y = softmax(biased) @ v | (c) per-step change RMS | 1 | 1 | 1 | AGREE |

### ProbeSink: Table 1 (AdamW)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init std σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | learning rate η | 1 | 1 | 1 | AGREE |
| `tok.weight` | Adam ε (added to √v̂) | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | weight decay λ | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

### ProbeSink: Table 2 (SGD)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init std σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | learning rate η | n | n | n | AGREE |
| `tok.weight` | ε | N/A | N/A | N/A | AGREE |
| `tok.weight` | weight decay λ | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

### ProbeSink: Table 1 (AdamW)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `q.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `q.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `q.weight` | learning rate η | n^-1 | n^-1 | n^-1 | AGREE |
| `q.weight` | Adam ε (added to √v̂) | n^-1 | n^-1 | n^-1 | AGREE |
| `q.weight` | weight decay λ | n | n | n | AGREE |
| `q.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `q.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

### ProbeSink: Table 2 (SGD)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `q.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `q.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `q.weight` | learning rate η | 1 | 1 | 1 | AGREE |
| `q.weight` | ε | N/A | N/A | N/A | AGREE |
| `q.weight` | weight decay λ | 1 | 1 | 1 | AGREE |
| `q.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `q.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

### ProbeSink: Table 1 (AdamW)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `k.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `k.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `k.weight` | learning rate η | n^-1 | n^-1 | n^-1 | AGREE |
| `k.weight` | Adam ε (added to √v̂) | n^-1 | n^-1 | n^-1 | AGREE |
| `k.weight` | weight decay λ | n | n | n | AGREE |
| `k.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `k.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

### ProbeSink: Table 2 (SGD)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `k.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `k.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `k.weight` | learning rate η | 1 | 1 | 1 | AGREE |
| `k.weight` | ε | N/A | N/A | N/A | AGREE |
| `k.weight` | weight decay λ | 1 | 1 | 1 | AGREE |
| `k.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `k.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

### ProbeSink: Table 1 (AdamW)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `v.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `v.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `v.weight` | learning rate η | n^-1 | n^-1 | n^-1 | AGREE |
| `v.weight` | Adam ε (added to √v̂) | n^-1 | n^-1 | n^-1 | AGREE |
| `v.weight` | weight decay λ | n | n | n | AGREE |
| `v.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `v.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

### ProbeSink: Table 2 (SGD)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `v.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `v.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `v.weight` | learning rate η | 1 | 1 | 1 | AGREE |
| `v.weight` | ε | N/A | N/A | N/A | AGREE |
| `v.weight` | weight decay λ | 1 | 1 | 1 | AGREE |
| `v.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `v.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

### ProbeSink: Table 1 (AdamW)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `o.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `o.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `o.weight` | learning rate η | n^-1 | n^-1 | n^-1 | AGREE |
| `o.weight` | Adam ε (added to √v̂) | n^-1 | n^-1 | n^-1 | AGREE |
| `o.weight` | weight decay λ | n | n | n | AGREE |
| `o.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `o.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

### ProbeSink: Table 2 (SGD)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `o.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `o.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `o.weight` | learning rate η | 1 | 1 | 1 | AGREE |
| `o.weight` | ε | N/A | N/A | N/A | AGREE |
| `o.weight` | weight decay λ | 1 | 1 | 1 | AGREE |
| `o.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `o.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

### ProbeSink: Table 1 (AdamW)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `out.weight` | init std σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `out.weight` | learning rate η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | Adam ε (added to √v̂) | 1 | 1 | 1 | AGREE |
| `out.weight` | weight decay λ | n | n | n | AGREE |
| `out.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

### ProbeSink: Table 2 (SGD)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `out.weight` | init std σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `out.weight` | learning rate η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | N/A | N/A | N/A | AGREE |
| `out.weight` | weight decay λ | n | n | n | AGREE |
| `out.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

### ProbeSink: Table 1 (AdamW)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `sink` | init std σ | 0 | 0 | 0 | AGREE |
| `sink` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `sink` | learning rate η | 1 | 1 | 1 | AGREE |
| `sink` | Adam ε (added to √v̂) | n^-1 | n^-1 | n^-1 | AGREE |
| `sink` | weight decay λ | 1 | 1 | 1 | AGREE |
| `sink` | 1−β1 | 1 | 1 | 1 | AGREE |
| `sink` | 1−β2 | 1 | 1 | 1 | AGREE |

### ProbeSink: Table 2 (SGD)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `sink` | init std σ | 0 | 0 | 0 | AGREE |
| `sink` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `sink` | learning rate η | n | n | n | AGREE |
| `sink` | ε | N/A | N/A | N/A | AGREE |
| `sink` | weight decay λ | n^-1 | n^-1 | n^-1 | AGREE |
| `sink` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `sink` | 1−β2 | N/A | N/A | N/A | AGREE |

### ProbeSink: Table T

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| [t1] q | (a) init entry RMS | 1 | 1 | 1 | AGREE |
| [t1] q | (b) init loss-gradient RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] q | (c) per-step change RMS | 1 | 1 | 1 | AGREE |
| [t2] k | (a) init entry RMS | 1 | 1 | 1 | AGREE |
| [t2] k | (b) init loss-gradient RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] k | (c) per-step change RMS | 1 | 1 | 1 | AGREE |
| [t3] v | (a) init entry RMS | 1 | 1 | 1 | AGREE |
| [t3] v | (b) init loss-gradient RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t3] v | (c) per-step change RMS | 1 | 1 | 1 | AGREE |
| [t4] scores = q k^T / √32 | (a) init entry RMS | 1 | 1 | 1 | AGREE |
| [t4] scores = q k^T / √32 | (b) init loss-gradient RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t4] scores = q k^T / √32 | (c) per-step change RMS | 1 | 1 | 1 | AGREE |
| [t5] probs = sink_softmax(scores, sink) | (a) init entry RMS | 1 | 1 | 1 | AGREE |
| [t5] probs = sink_softmax(scores, sink) | (b) init loss-gradient RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t5] probs = sink_softmax(scores, sink) | (c) per-step change RMS | 1 | 1 | 1 | AGREE |
| [t6] y = probs @ v | (a) init entry RMS | 1 | 1 | 1 | AGREE |
| [t6] y = probs @ v | (b) init loss-gradient RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t6] y = probs @ v | (c) per-step change RMS | 1 | 1 | 1 | AGREE |

### ProbeRope: Table 1 (AdamW)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init std σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | learning rate η | 1 | 1 | 1 | AGREE |
| `tok.weight` | Adam ε (added to √v̂) | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | weight decay λ | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

### ProbeRope: Table 2 (SGD)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init std σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | learning rate η | n | n | n | AGREE |
| `tok.weight` | ε | N/A | N/A | N/A | AGREE |
| `tok.weight` | weight decay λ | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

### ProbeRope: Table 1 (AdamW)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `q.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `q.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `q.weight` | learning rate η | n^-1 | n^-1 | n^-1 | AGREE |
| `q.weight` | Adam ε (added to √v̂) | n^-1 | n^-1 | n^-1 | AGREE |
| `q.weight` | weight decay λ | n | n | n | AGREE |
| `q.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `q.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

### ProbeRope: Table 2 (SGD)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `q.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `q.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `q.weight` | learning rate η | 1 | 1 | 1 | AGREE |
| `q.weight` | ε | N/A | N/A | N/A | AGREE |
| `q.weight` | weight decay λ | 1 | 1 | 1 | AGREE |
| `q.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `q.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

### ProbeRope: Table 1 (AdamW)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `k.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `k.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `k.weight` | learning rate η | n^-1 | n^-1 | n^-1 | AGREE |
| `k.weight` | Adam ε (added to √v̂) | n^-1 | n^-1 | n^-1 | AGREE |
| `k.weight` | weight decay λ | n | n | n | AGREE |
| `k.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `k.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

### ProbeRope: Table 2 (SGD)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `k.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `k.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `k.weight` | learning rate η | 1 | 1 | 1 | AGREE |
| `k.weight` | ε | N/A | N/A | N/A | AGREE |
| `k.weight` | weight decay λ | 1 | 1 | 1 | AGREE |
| `k.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `k.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

### ProbeRope: Table 1 (AdamW)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `v.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `v.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `v.weight` | learning rate η | n^-1 | n^-1 | n^-1 | AGREE |
| `v.weight` | Adam ε (added to √v̂) | n^-1 | n^-1 | n^-1 | AGREE |
| `v.weight` | weight decay λ | n | n | n | AGREE |
| `v.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `v.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

### ProbeRope: Table 2 (SGD)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `v.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `v.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `v.weight` | learning rate η | 1 | 1 | 1 | AGREE |
| `v.weight` | ε | N/A | N/A | N/A | AGREE |
| `v.weight` | weight decay λ | 1 | 1 | 1 | AGREE |
| `v.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `v.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

### ProbeRope: Table 1 (AdamW)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `o.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `o.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `o.weight` | learning rate η | n^-1 | n^-1 | n^-1 | AGREE |
| `o.weight` | Adam ε (added to √v̂) | n^-1 | n^-1 | n^-1 | AGREE |
| `o.weight` | weight decay λ | n | n | n | AGREE |
| `o.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `o.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

### ProbeRope: Table 2 (SGD)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `o.weight` | init std σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `o.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `o.weight` | learning rate η | 1 | 1 | 1 | AGREE |
| `o.weight` | ε | N/A | N/A | N/A | AGREE |
| `o.weight` | weight decay λ | 1 | 1 | 1 | AGREE |
| `o.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `o.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

### ProbeRope: Table 1 (AdamW)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `out.weight` | init std σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `out.weight` | learning rate η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | Adam ε (added to √v̂) | 1 | 1 | 1 | AGREE |
| `out.weight` | weight decay λ | n | n | n | AGREE |
| `out.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

### ProbeRope: Table 2 (SGD)

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `out.weight` | init std σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | forward multiplier μ | 1 | 1 | 1 | AGREE |
| `out.weight` | learning rate η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | N/A | N/A | N/A | AGREE |
| `out.weight` | weight decay λ | n | n | n | AGREE |
| `out.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

### ProbeRope: Table T

| row | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| [t1] q (before rotary) | (a) init entry RMS | 1 | 1 | 1 | AGREE |
| [t1] q (before rotary) | (b) init loss-gradient RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] q (before rotary) | (c) per-step change RMS | 1 | 1 | 1 | AGREE |
| [t2] k (before rotary) | (a) init entry RMS | 1 | 1 | 1 | AGREE |
| [t2] k (before rotary) | (b) init loss-gradient RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] k (before rotary) | (c) per-step change RMS | 1 | 1 | 1 | AGREE |
| [t3] rotary(q) | (a) init entry RMS | 1 | 1 | 1 | AGREE |
| [t3] rotary(q) | (b) init loss-gradient RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t3] rotary(q) | (c) per-step change RMS | 1 | 1 | 1 | AGREE |
| [t4] rotary(k) | (a) init entry RMS | 1 | 1 | 1 | AGREE |
| [t4] rotary(k) | (b) init loss-gradient RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t4] rotary(k) | (c) per-step change RMS | 1 | 1 | 1 | AGREE |
| [t5] attention output y (before merge) | (a) init entry RMS | 1 | 1 | 1 | AGREE |
| [t5] attention output y (before merge) | (b) init loss-gradient RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t5] attention output y (before merge) | (c) per-step change RMS | 1 | 1 | 1 | AGREE |
