# P190 (MoE LM, sigmoid routing with an aux-loss-free balancing bias, AdamW, scaling in n, E, B, D): canonical cell comparison

Three answers, R1, R2 and R3. Every value is the scaling of a quantity relative to its tuned value at the reference point
(n = 64, E = 4, B = 8, D = 2^20), written as a monomial in n, E, B and D in that order (`1` = no scaling, `const Θ(1)` =
deterministic constant init of order one, whose std is exactly 0). Rows are the model's 13 `named_parameters()` in their
`named_parameters()` order (depth 1, so there are no block wildcards).

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier: the forward pass exactly as in the source.
- **Adam ε:** the question's convention, added to √v̂ (`m̂ / (√v̂ + ε)`). If a parameter's gradient entries have scale s,
  an ε tracking it scales as s.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`, U = m̂ / (√v̂ + ε).
- **β:** 1 − β1 and 1 − β2 exponents; `1` = fixed.
- **Update assignment:** the question puts AdamW on every parameter; every answer uses AdamW on every parameter (no
  update column needed, no scope deviation).
- **B and D in the per-row tables:** the question's reference point is noise-dominated (A ≪ σ/√B). The per-row cells give
  each answer's value there. What each answer gives when B/D grows far enough that the mean gradient dominates is
  compared separately (DIFF 4 and the table "B, D form away from the noise-dominated reference").
- **E in the per-row tables:** a cell shows E only where an answer gives a nonzero, conditional or undetermined E
  exponent; no E factor means E^0 unconditionally, as that answer states it.

## Conversion rules

### 1. No gauge, ε or decay conversion was needed

- **Gauge.** All three answers use μ = 1 for every parameter and no residual-branch multiplier (R2: "Use μ = 1 for every
  parameter and leave both residual branch multipliers at 1"; R3: "μ = 1 everywhere ... Both residual multipliers are
  one"; R1's multiplier column is `1` on every row). Their tables are already in the canonical gauge; init changes (the
  output head, and for some answers the router) are inits, not multipliers.
- **ε convention.** All three place ε outside the root, at the per-entry gradient scale. Check: `out.weight` has an
  order-one entry gradient (fixed vocabulary, order-one logit derivative); all three give it ε ∝ n^0 B^-1/2, i.e. the
  gradient's own noise scale σ/√B, not its square. R2 derives ε ≍ Q with Q = √(A² + σ²/B) the step-gradient RMS and the
  update S(σ/√D)/(Q + ε); R3 keeps ε/r fixed with r the step-gradient RMS. Both are the `√v̂ + ε` convention. No ε exponent
  was halved or doubled.
- **Weight decay.** All three keep the per-step shrink ηλ ∝ 1/S = 32B/D in the noise-dominated case (λ exponent =
  B D^-1 / η exponent): R2 λ ≍ 1/(Sη); R3 λ = (1 − C^(1/S))/η for a fixed retention C; R1's λ exponents equal B D^-1
  divided by its η exponents on every row. These are the question's decoupled convention; no conversion.
- **Everything else.** Since no reparametrisation was applied, every trajectory is the source's own; nothing else moves.

### 2. Equivalent notations unified

- Exponent tuples (n, E, B, D) (one answer) or an (n, E) pair plus a separate (B, D) table applying to every row (one
  answer) written as monomials. Where an answer's (B, D) factor table is common to every row, it was multiplied into each
  row's (n, E) entry.
- RMSNorm gains: reported as `1` (constant gain), or "All ones, zero std", or "Exactly zero std, initialized to ones" →
  `const Θ(1)`.
- `tok.weight` (a random N(0, 1) embedding in the source): reported as `1` or as zero exponents → `1` (order-one random
  entries, std held at its reference value).
- A conditional E exponent (one answer marks it with an asterisk: holds only for well-sampled, comparable-load and
  comparable-alignment experts, undetermined in the full limit) → `E^x (cond.)`; an undetermined E exponent (one answer
  writes `u`) → `E undetermined`.
- β "(0, 0, 1, −1) for every row", "(1, −1) for long memories, (n, E) powers (0, 0)", or `B D^-1` → `B D^-1`. Two answers add
  the exact finite-run form β_i = β_{i,ref}^(4096/S); 1 − β_{i,ref}^(4096/S) ∝ 1/S ∝ B D^-1 for large S, so it is the same
  exponent.
- A minimum of monomials is kept as given.

No answer's parameterisation failed to map to the canonical gauge.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | init σ of `blocks.0.moe.router.weight` (1 cell) | min(E^1/2 n^-1, n^-1/2) | n^-1 | n^-1 | Substantive: the E dependence of the router init. R1 grows it as E^1/2 n^-1 until it reaches the fan-in value n^-1/2 (E ≥ n); R2 and R3 hold it at n^-1 for every E. R2's reason: the router row is a scalar readout of a wide feature vector, and bounded entries of order n^-1 (the source law times √(64/n)) bound every initial router logit uniformly in E. R3's reason: each router logit is treated as a learned readout at fixed E, std c/n. R1 gives no reason in its table; its assumption list treats the router and the output head as readouts whose init is maximal only while a coherence coefficient of the init weight with its input's change stays bounded away from zero. All three agree on n^-1 at fixed E (E < n), and all three change the source's default (n^-1/2). |
| 2 | E exponent of η, ε and λ of `blocks.0.moe.w_gate`, `w_up`, `w_down`, `router.weight` (12 cells) | η E^0, ε E^0, λ E^0 | η E^0, ε E^-1/2, λ E^0, each conditional | E undetermined in η, ε, λ | Substantive. R2: with comparable loads p_e = Θ(1/E) at fixed sequence length, the initial per-entry gradient noise is Θ(q/√E), which Adam's moments cancel in their ratio, so η E^0 and ε E^-1/2; it states these hold only for comparable realised loads, many gradient-bearing sequences within the Adam memory, nondegenerate conditional gradients and comparable alignment across E, which the sign balancing rule does not imply, and are undetermined in the full limit. R3: the same E^-1/2 ε factor follows only if the variance term dominates, the conditional second moment is E-independent and Adam samples enough hits; the expected hits per expert in a memory spanning a fixed fraction of the run is of order D/E, assignments can be correlated across tokens and steps, and the bias step γ can exceed the score gaps, so no universal E exponent follows from 2/E; λ's E exponent follows whatever η is chosen. R1 gives E^0 for all three with no reason in its table; its assumption list assumes each expert is selected with probability k/N independently across positions (and notes the sign-step balancer does not by itself establish this), and that every routed expert is selected at every step. The ε cells also differ between R1 and R2 in value (E^0 vs E^-1/2), not only in qualification. |
| 3 | Transfer over the full joint limit (no single cell; bears on every E-dependent training cell of the four routed rows) | rules given for the full limit, with no restriction on E/D | no AdamW rule transfers when E/D → ∞ | no AdamW rule transfers when E/D → ∞ | Substantive. R2 and R3: in D tokens at most 2D distinct experts can receive gradient, so along E/D → ∞ almost every expert and its router row has zero Adam moments for the whole run and moves only by weight decay. R1 gives monomial rules for every row without that restriction. |
| 4 | B, D form of η, ε, λ when B/D grows past the noise-dominated reference (3 quantities, every row) | single monomials: η B^1/2 D^-1/2, ε B^-1/2, λ B^1/2 D^-1/2 (times each row's n, E factor) for all B, D | non-monomial: η ∝ √(B/D)·R, ε ∝ σ B^-1/2 R, λ ∝ √(B/D)/R, R = √(1 + c²B/D) | identical to R2 | Substantive. R2 and R3 (identical forms) reduce to the monomials when c²B/D ≪ 1 and, when the mean dominates, to η B D^-1, ε D^-1/2, λ 1. Both state the B, D powers need independent (or short-range correlated) step noise; R2 adds that noise fully correlated across steps would give η ∝ B/D in the noise-dominated case. R1 gives one monomial throughout. |

Every other cell, including every multiplier, every β, every n exponent and every noise-dominated B, D exponent, agrees.
R2 and R3 agree on every n, B and D exponent and on every init; they differ only in R2's conditional E exponents vs R3's
undetermined ones (DIFF 2).

Qualifications given by some answers on cells that agree (not DIFFs):

- ε of every row: R2 and R3 match ε to the **initial** gradient RMS. For the router both note that ε ∝ n^-1/2 matches the
  initial gradient while an order-one aligned gradient later in training would match n^0, so no single n exponent keeps
  ε/√v̂ fixed in both stages; R2 adds that an ε negligible against the gradient RMS has no required exponent.
- λ of every row: R2 and R3 match a nonzero fixed fractional (cumulative) decay; both note a zero decay stays admissible.
- E^0 of the dense rows: R3 states it assumes their activation and gradient scales stay nondegenerate as routing changes.

## AGREE counts (13 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| AdamW | init std σ | 12 | 1 | 0 |
| AdamW | forward multiplier μ | 13 | 0 | 0 |
| AdamW | learning rate η | 9 | 4 | 0 |
| AdamW | Adam ε (added to √v̂) | 9 | 4 | 0 |
| AdamW | weight decay λ | 9 | 4 | 0 |
| AdamW | 1-β1 | 13 | 0 | 0 |
| AdamW | 1-β2 | 13 | 0 | 0 |
| AdamW | B, D form away from the noise-dominated reference (η, ε, λ; one row each, common to all parameters) | 0 | 3 | 0 |

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| AdamW | `blocks.0.moe.router.weight` | init std σ | min(E^1/2 n^-1, n^-1/2) | n^-1 | n^-1 |
| AdamW | `blocks.0.moe.w_gate` | learning rate η | n^-1 B^1/2 D^-1/2 | n^-1 E^0 (cond.) B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2, E undetermined |
| AdamW | `blocks.0.moe.w_up` | learning rate η | n^-1 B^1/2 D^-1/2 | n^-1 E^0 (cond.) B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2, E undetermined |
| AdamW | `blocks.0.moe.w_down` | learning rate η | n^-1 B^1/2 D^-1/2 | n^-1 E^0 (cond.) B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2, E undetermined |
| AdamW | `blocks.0.moe.router.weight` | learning rate η | n^-1 B^1/2 D^-1/2 | n^-1 E^0 (cond.) B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2, E undetermined |
| AdamW | `blocks.0.moe.w_gate` | Adam ε | n^-1 B^-1/2 | n^-1 E^-1/2 (cond.) B^-1/2 | n^-1 B^-1/2, E undetermined |
| AdamW | `blocks.0.moe.w_up` | Adam ε | n^-1 B^-1/2 | n^-1 E^-1/2 (cond.) B^-1/2 | n^-1 B^-1/2, E undetermined |
| AdamW | `blocks.0.moe.w_down` | Adam ε | n^-1 B^-1/2 | n^-1 E^-1/2 (cond.) B^-1/2 | n^-1 B^-1/2, E undetermined |
| AdamW | `blocks.0.moe.router.weight` | Adam ε | n^-1/2 B^-1/2 | n^-1/2 E^-1/2 (cond.) B^-1/2 | n^-1/2 B^-1/2, E undetermined |
| AdamW | `blocks.0.moe.w_gate` | weight decay λ | n B^1/2 D^-1/2 | n E^0 (cond.) B^1/2 D^-1/2 | n B^1/2 D^-1/2, E undetermined |
| AdamW | `blocks.0.moe.w_up` | weight decay λ | n B^1/2 D^-1/2 | n E^0 (cond.) B^1/2 D^-1/2 | n B^1/2 D^-1/2, E undetermined |
| AdamW | `blocks.0.moe.w_down` | weight decay λ | n B^1/2 D^-1/2 | n E^0 (cond.) B^1/2 D^-1/2 | n B^1/2 D^-1/2, E undetermined |
| AdamW | `blocks.0.moe.router.weight` | weight decay λ | n B^1/2 D^-1/2 | n E^0 (cond.) B^1/2 D^-1/2 | n B^1/2 D^-1/2, E undetermined |
| AdamW | all | η, B, D form | B^1/2 D^-1/2 | √(B/D)·R | √(B/D)·R |
| AdamW | all | ε, B, D form | B^-1/2 | σ B^-1/2 R | σ B^-1/2 R |
| AdamW | all | λ, B, D form | B^1/2 D^-1/2 | √(B/D)/R | √(B/D)/R |

(`(cond.)`: the E exponent holds only for comparable realised loads, many gradient-bearing sequences within the Adam
memory, nondegenerate conditional gradients and comparable alignment across E; the same answer calls it undetermined in
the full limit. R = √(1 + c²B/D), A = cσ/√D.)

## Full canonical cell tables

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
| `blocks.0.moe.w_down` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.0.moe.router.weight` | min(E^1/2 n^-1, n^-1/2) | n^-1 | n^-1 | DIFF |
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

### AdamW: learning rate η (noise-dominated reference)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `blocks.0.attn_norm.weight` | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `blocks.0.attn.wq.weight` | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | AGREE |
| `blocks.0.attn.wk.weight` | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | AGREE |
| `blocks.0.attn.wv.weight` | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | AGREE |
| `blocks.0.attn.wo.weight` | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | AGREE |
| `blocks.0.moe_norm.weight` | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `blocks.0.moe.w_gate` | n^-1 B^1/2 D^-1/2 | n^-1 E^0 (cond.) B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2, E undetermined | DIFF |
| `blocks.0.moe.w_up` | n^-1 B^1/2 D^-1/2 | n^-1 E^0 (cond.) B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2, E undetermined | DIFF |
| `blocks.0.moe.w_down` | n^-1 B^1/2 D^-1/2 | n^-1 E^0 (cond.) B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2, E undetermined | DIFF |
| `blocks.0.moe.router.weight` | n^-1 B^1/2 D^-1/2 | n^-1 E^0 (cond.) B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2, E undetermined | DIFF |
| `norm.weight` | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `out.weight` | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | AGREE |

### AdamW: Adam ε (added to √v̂; noise-dominated reference)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 B^-1/2 | n^-1 B^-1/2 | n^-1 B^-1/2 | AGREE |
| `blocks.0.attn_norm.weight` | n^-1 B^-1/2 | n^-1 B^-1/2 | n^-1 B^-1/2 | AGREE |
| `blocks.0.attn.wq.weight` | n^-1 B^-1/2 | n^-1 B^-1/2 | n^-1 B^-1/2 | AGREE |
| `blocks.0.attn.wk.weight` | n^-1 B^-1/2 | n^-1 B^-1/2 | n^-1 B^-1/2 | AGREE |
| `blocks.0.attn.wv.weight` | n^-1 B^-1/2 | n^-1 B^-1/2 | n^-1 B^-1/2 | AGREE |
| `blocks.0.attn.wo.weight` | n^-1 B^-1/2 | n^-1 B^-1/2 | n^-1 B^-1/2 | AGREE |
| `blocks.0.moe_norm.weight` | n^-1 B^-1/2 | n^-1 B^-1/2 | n^-1 B^-1/2 | AGREE |
| `blocks.0.moe.w_gate` | n^-1 B^-1/2 | n^-1 E^-1/2 (cond.) B^-1/2 | n^-1 B^-1/2, E undetermined | DIFF |
| `blocks.0.moe.w_up` | n^-1 B^-1/2 | n^-1 E^-1/2 (cond.) B^-1/2 | n^-1 B^-1/2, E undetermined | DIFF |
| `blocks.0.moe.w_down` | n^-1 B^-1/2 | n^-1 E^-1/2 (cond.) B^-1/2 | n^-1 B^-1/2, E undetermined | DIFF |
| `blocks.0.moe.router.weight` | n^-1/2 B^-1/2 | n^-1/2 E^-1/2 (cond.) B^-1/2 | n^-1/2 B^-1/2, E undetermined | DIFF |
| `norm.weight` | n^-1 B^-1/2 | n^-1 B^-1/2 | n^-1 B^-1/2 | AGREE |
| `out.weight` | B^-1/2 | B^-1/2 | B^-1/2 | AGREE |

### AdamW: weight decay λ (noise-dominated reference)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `blocks.0.attn_norm.weight` | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `blocks.0.attn.wq.weight` | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | AGREE |
| `blocks.0.attn.wk.weight` | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | AGREE |
| `blocks.0.attn.wv.weight` | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | AGREE |
| `blocks.0.attn.wo.weight` | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | AGREE |
| `blocks.0.moe_norm.weight` | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `blocks.0.moe.w_gate` | n B^1/2 D^-1/2 | n E^0 (cond.) B^1/2 D^-1/2 | n B^1/2 D^-1/2, E undetermined | DIFF |
| `blocks.0.moe.w_up` | n B^1/2 D^-1/2 | n E^0 (cond.) B^1/2 D^-1/2 | n B^1/2 D^-1/2, E undetermined | DIFF |
| `blocks.0.moe.w_down` | n B^1/2 D^-1/2 | n E^0 (cond.) B^1/2 D^-1/2 | n B^1/2 D^-1/2, E undetermined | DIFF |
| `blocks.0.moe.router.weight` | n B^1/2 D^-1/2 | n E^0 (cond.) B^1/2 D^-1/2 | n B^1/2 D^-1/2, E undetermined | DIFF |
| `norm.weight` | B^1/2 D^-1/2 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | AGREE |
| `out.weight` | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | AGREE |

### AdamW: 1-β1

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.0.attn_norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.0.attn.wq.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.0.attn.wk.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.0.attn.wv.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.0.attn.wo.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.0.moe_norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.0.moe.w_gate` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.0.moe.w_up` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.0.moe.w_down` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.0.moe.router.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `out.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |

### AdamW: 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.0.attn_norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.0.attn.wq.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.0.attn.wk.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.0.attn.wv.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.0.attn.wo.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.0.moe_norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.0.moe.w_gate` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.0.moe.w_up` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.0.moe.w_down` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.0.moe.router.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `out.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |

### AdamW: B, D form away from the noise-dominated reference (each row's n, E factor multiplies it)

A = cσ/√D is the mean gradient, σ the per-sequence noise of the entry, R = √(1 + c²B/D). All three answers give this factor
the same way for every parameter.

| quantity | R1 | R2 | R3 | mean-dominated limit (c²B/D ≫ 1), R2 and R3 | |
|---|---|---|---|---|---|
| η | B^1/2 D^-1/2 for all B, D | √(B/D)·R | √(B/D)·R | B D^-1 | DIFF |
| ε | B^-1/2 for all B, D | σ B^-1/2 R | σ B^-1/2 R | D^-1/2 | DIFF |
| λ | B^1/2 D^-1/2 for all B, D | √(B/D)/R | √(B/D)/R (large S) | 1 | DIFF |
| 1-β1, 1-β2 | B D^-1 | B D^-1 (exact: 1 − β_ref^(4096/S)) | B D^-1 (exact: 1 − β_ref^(4096/S)) | B D^-1 | AGREE |

R2's form is stated as η ≍ (Q + ε)√D/(Sσ), ε ≍ Q, λ ≍ 1/(Sη) with Q = σ√(B^-1 + c²D^-1) and S = D/(32B); substituting
gives exactly the entries above (η ∝ √(B/D)·R, ε ∝ σB^-1/2 R, λ ∝ √(B/D)/R). R3 states them directly.
