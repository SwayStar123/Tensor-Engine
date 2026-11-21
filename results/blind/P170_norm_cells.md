# P170-norm (normalisation probe networks): canonical cell comparison

Three answers, R1, R2 and R3, to the same question: four independent probe networks, each embedding 256 token ids into
width n (`tok`), a hidden width-n layer `a`, the operation under study, a hidden layer `b` and an untied readout `out` to
256 logits. `ProbeRMSNorm`: RMSNorm over n channels with a learned length-n gain. `ProbeLayerNorm`: LayerNorm over n
channels with a learned length-n gain and bias. `ProbeHeadNorm`: n/32 heads of 32 channels, each head RMS-normalised, one
learned length-32 gain shared by every head. `ProbeFeatureMean`: n/32 heads of 32 channels averaged over the heads,
leaving 32 channels, so `b.weight` is n × 32. n → ∞ with vocabulary 256, 16 positions, head size 32, batch 8, step count
and norm ε fixed. Reference point n = 256. Every value is the scaling of a quantity relative to its tuned base value,
written as a monomial in n (`1` = no scaling, `0` = zero init, `const Θ(1)` = deterministic order-one init, std exactly 0,
`N/A` = the quantity does not exist for that optimizer, `—` = the answer gives no value for that row). Rows are the
`named_parameters()` of each network; Table T rows are the source's `[tN]` tags.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, the forward pass exactly as in the source (the
  head mean's 1/(n/32) and the norms' normalisation are part of the source's forward pass, not parameter multipliers).
- **Adam ε:** the question's convention, ε added to √v̂ (outside the root), `m̂ / (√v̂ + ε)`. If a parameter's gradient
  entries have scale s, an ε tracking it scales as s.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`.
- **β:** Table 1 reports 1 − β1 and 1 − β2; Table 2 reports 1 − β for the heavy-ball momentum coefficient, and 1 − β2 and
  ε as `N/A` (SGD has neither). `1` = fixed coefficient.
- **Table T:** exponents of n of the typical entry RMS of (a) the tagged tensor at init, (b) the loss gradient ∂ℓ/∂t at
  init, (c) its change per training step under the Table 1 (AdamW) rules.

## Conversion rules

### 1. No reparametrisation was needed

All three answers already use μ = 1 for every parameter, introduce no residual-branch or other multiplier, report ε added
to √v̂ (each tracks a gradient entry scale, e.g. ε ∝ 1 for the readout of the three norm probes, whose gradient is order
one), use decoupled decay with ηλ the per-step shrink (every table satisfies λ exponent = −η exponent), and report
exponents for the raw source parameters. No cell was rescaled, so no equivalence map (and no induced change to any other
parameter's hyperparameters or to Adam's ε) applies. Where an answer changes an init it states the new std directly; this
is an init statement, not a multiplier.

### 2. `ProbeFeatureMean`: init configurations

For `ProbeFeatureMean` the answers tabulate rules for different inits of `b.weight` and `out.weight`, and the other
cells depend on that choice. The comparison is therefore keyed by init configuration (exponents relative to the PyTorch
default std at n = 256; `b.weight` has fixed fan-in 32, so its default std is order one, `1`; `out.weight`'s default std
is ∝ n^-1/2):

| config | `b.weight` σ | `out.weight` σ | offered in Table 1 (AdamW) by | offered in Table 2 (SGD) by |
|---|---|---|---|---|
| D | 1 (default) | n^-1/2 (default) | R2, R3 | R1, R2, R3 |
| R | 1 (default) | n^-1 | R1, R3 | R3 in prose only, as a case with a start-up obstruction (rates only, no λ) |
| B | n^1/2 | n^-1 | R1 | R1 |

`tok.weight` (1) and `a.weight` (n^-1/2) have the same init in every configuration of every answer. The `init σ` rows of
`ProbeFeatureMean` list the set of values each answer offers, with the configurations in brackets, and are compared as
sets. The η, ε and λ rows are compared within a configuration: `AGREE` = all three give the value, `AGREE-2` = the two
answers that tabulate this configuration agree and the third gives none, `n/c` = only one answer gives the
configuration. μ and β are the same in every configuration of every answer and have one row per parameter. Table T (a)
depends only on the forward pass up to `self.b(m)`, so on `b.weight`'s init and not on the readout's: configurations D
and R share one row ([D/R]).

### 3. Equivalent notations unified

Exponent p → monomial n^p (0 → `1`, 1 → `n`); `n^(-1/2)` → `n^-1/2`. Init exponent 0, or a `1`, on a random tensor
(`tok.weight`, N(0, 1) default; `ProbeFeatureMean`'s `b.weight`, fan-in 32) → `1` (order-one entries). The norm gains'
init "deterministic 1", "ones" or a `1` → `const Θ(1)`; the LayerNorm bias's "deterministic 0", "zeros" or a `0` → `0`.
"All β / momentum exponents are zero", "the momentum coefficient stays at 0.9, exponent 0" and a `1` in a β column → `1`.
SGD ε given as "no ε", "irrelevant", or `-` → `N/A`. SGD 1 − β2: the question's SGD has a single coefficient; a `1` in
such a column, or no entry, → `N/A`.

No answer's parameterisation failed to map to the canonical gauge. Nothing was marked not convertible.

## DIFF list (classified, not judged)

All 14 DIFF cells are in `ProbeFeatureMean`. In `ProbeRMSNorm`, `ProbeLayerNorm` and `ProbeHeadNorm` every cell of
Tables 1, 2 and T agrees across all three answers (including the shared head gain's ε, n^-1/2, and its SGD rate, 1).

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | `ProbeFeatureMean` Table 1 `out.weight` init σ (1 cell) | n^-1 (configs R, B) | n^-1/2 (D) | n^-1/2 (D) or n^-1 (R) | Substantive (readout init under AdamW). R1: with the n^-1 readout the gradient into the mean starts at n^-1/2 and becomes order one after the readout's first update, and its rates let the mean, `h` and `b`'s output all move by order one on the first step. R3: the default readout works with fixed rates under both optimizers; the n^-1 readout also works under AdamW and allows order-one changes of individual `b.weight` entries; the two give different rules. R2 gives the default readout with no alternative. |
| 2 | `ProbeFeatureMean` `b.weight` init σ, Tables 1 and 2, and Table 2 `out.weight` init σ (3 cells) | adds config B: `b.weight` σ n^1/2 with `out.weight` σ n^-1 | default only | default only | Scope (reading of the init-stability requirement). R1 offers B under the reading that `b`'s output must already be order one at init (its default-init output is n^-1/2); it says that then the largest task-driven change of `h` is n^-1/2. R2 and R3 give only the default `b.weight` init. Both other answers' rows for B are `—`. |
| 3 | `ProbeFeatureMean` Table 1, config D, `b.weight` η and λ (2 cells) | — | η 1, λ 1 | η n^-1/2, λ n^1/2 | Substantive (Adam step size of `b.weight` under the default readout). R3: `b`'s learned change aligns with the readout and acts through R·ΔB, so its Adam entry update can be as large as 1/(n s_R) with s_R the readout std: n^-1/2 for the default readout, 1 for the n^-1 readout. R2 gives no reason for this row. R1 gives no config-D AdamW rules. At config R, R1 and R3 agree on η 1, λ 1. ε (n^-1) agrees. |
| 4 | `ProbeFeatureMean` Table 2, config D, `tok.weight`, `a.weight`, `b.weight` η and λ (6 cells) | η n, 1, 1; λ n^-1, 1, 1 | η n^1/2, n^-1/2, n^1/2; λ n^-1/2, n^1/2, n^-1/2 | as R1 | Substantive (SGD rates with the default readout). R1: `tok` turns an n^-1 gradient into an order-one embedding step; an n^-1 entry step of `a` moves the mean by order one; `b`'s later n^-1/2 step gives an order-one change through the readout. R3: with the default readout the effective map from the mean to the logits and the gradient into the mean are order one at init, so `tok` and `a` move the mean by order one immediately; an SGD update of `b` changes that map through R Rᵀ (order one), giving rate 1 once the mean is order one. R2 gives no reason per row. `out.weight` (η n^-1, λ n) agrees. Same network and configuration as item 5. |
| 5 | `ProbeFeatureMean` Table T, config D, init gradient RMS of [t1] `h` and [t2] `m` (2 cells) | — | [t1] n^-1/2, [t2] n^1/2 | [t1] n^-1, [t2] 1 | Substantive (size of the init gradient into the head mean, ∂ℓ/∂m = bᵀ(outᵀ δ), a sum over b's n output coordinates). R3: an entry of out·b has RMS √n · s_R, order one for the default readout (a CLT-sized sum). R2's value is n^1/2 above that (the size of a coherent sum); R2 gives no reason for this tensor. In both answers [t1]'s gradient is [t2]'s divided by the head count n/32. [t3]'s gradient (n^-1/2), every init RMS and every per-step change agree. |

Qualifications stated next to the tables (not cells, not compared):

- `ProbeHeadNorm`, SGD, shared gain: R1 and R3 both say the gain's gradient is n^-1/2 at init (its n/32 head
  contributions are centred and add incoherently) and order one once the readout has learned, so at the tabulated fixed
  rate (exponent 0) its first loss-driven update is n^-1/2; an order-one first gain step would need exponent 1/2 on the
  first step and 0 after, and a fixed exponent 1/2 overshoots later. R2's assumptions read the shared gain's training-time
  mean gradient over the heads as at most order one (its largest order, an upper bound).
- ε in groups whose gradient exponent changes during training (`ProbeHeadNorm`'s gain; `ProbeFeatureMean`'s groups):
  R1 and R3 size ε by the initial gradient and say no single fixed ε exponent tracks the gradient in both phases; a
  smaller ε also gives maximal updates when its effect is negligible. R2's assumptions say an ε sized below the trained
  gradient falls relative to it along n (`ProbeHeadNorm`, `ProbeFeatureMean`).
- `ProbeFeatureMean`, SGD, first steps: R1, config D: order-one first-step changes of the mean-to-logits map from `b` or
  `out` alone would need first-step rates n^1/2 larger, then the table's rates; config B: `tok`, `a` need first-step rate
  exponents 1/2, −1/2, then 0, −1. R3, config R (prose): fixed rates (1, 0, 1, −1) for (`tok`, `a`, `b`, `out`) leave the
  mean and the effective map at n^-1/2 for any fixed number of steps; first-step exponents (3/2, 1/2, 3/2, −1/2) followed
  by (1, 0, 1, −1) give a non-degenerate start.
- `ProbeFeatureMean`, AdamW, config B, [t1] change: R1 gives n^-1/2 from the task, and 1 if a nonzero fixed fractional
  decay acts on `a.weight` or `tok.weight`.
- Decay: R1 and R3 keep the tuned shrink ηλ fixed and say a decay tuned to zero stays zero.
- Assumption lists. All three assume centred, independent init tensors whose backward products have CLT size, updates
  aligned with the inputs and backward signals that produced them without systematic cancellation, zero initial optimizer
  state, and a fixed step count. R1 and R3 add that the init logits vanish with n so the init cross-entropy residual is
  (uniform − target), and that the learned readout correlates with the hidden features (used for the later gain and mean
  gradients); R3 adds that `a.weight`'s gradient is exactly equal across heads in the mean probe. R2 adds: the norms'
  second moments stay above the norm ε at init and in training; the norm gradient's radial share (LayerNorm: its share in
  the span of the constant and the normalised output) stays below a constant below one; LayerNorm input coordinates
  uncorrelated, so centring multiplies the mean square by 1 − 1/n; dense gradient support with uniformly distributed
  token ids; sums of backward contributions neither cancelling nor adding coherently beyond a constant; gradient
  contributions of a parameter's repeated uses (positions, heads) keeping a coherent fraction; the trained changes summed
  by the head mean read as adding coherently (an upper bound); an SGD step sized by the largest gradient over the run; and
  the n^-1 readout init being maximal only while the readout's coherence with its input's change stays bounded away from
  zero (assumed for generic base constants).

## AGREE counts

Rows per quantity, Tables 1 and 2: `ProbeRMSNorm` 5, `ProbeLayerNorm` 6, `ProbeHeadNorm` 5, `ProbeFeatureMean` 4 for init
σ, μ, β and (Table 2) ε, and one row per parameter and configuration for η, ε (Table 1) and λ. Table T: 2 tags per norm
probe; `ProbeFeatureMean` 3 tags per configuration. Per network: `ProbeRMSNorm` 76 cells, `ProbeLayerNorm` 90 and
`ProbeHeadNorm` 76, all AGREE; `ProbeFeatureMean` 116 cells: 37 AGREE, 32 AGREE-2, 14 DIFF, 33 n/c.

| table | quantity | AGREE | AGREE-2 | DIFF | n/c |
|---|---|---|---|---|---|
| 1 (AdamW) | init σ | 18 | 0 | 2 | 0 |
| 1 (AdamW) | μ | 20 | 0 | 0 | 0 |
| 1 (AdamW) | η | 16 | 7 | 1 | 4 |
| 1 (AdamW) | ε (added to √v̂) | 16 | 8 | 0 | 4 |
| 1 (AdamW) | λ | 16 | 7 | 1 | 4 |
| 1 (AdamW) | 1−β1 | 20 | 0 | 0 | 0 |
| 1 (AdamW) | 1−β2 | 20 | 0 | 0 | 0 |
| 2 (SGD) | init σ | 18 | 0 | 2 | 0 |
| 2 (SGD) | μ | 20 | 0 | 0 | 0 |
| 2 (SGD) | η | 17 | 0 | 3 | 8 |
| 2 (SGD) | ε (N/A) | 20 | 0 | 0 | 0 |
| 2 (SGD) | λ | 17 | 0 | 3 | 4 |
| 2 (SGD) | 1−β (momentum) | 20 | 0 | 0 | 0 |
| 2 (SGD) | 1−β2 (N/A) | 20 | 0 | 0 | 0 |
| T (tensors) | init RMS | 9 | 0 | 0 | 3 |
| T (tensors) | init grad RMS | 6 | 4 | 2 | 3 |
| T (tensors) | per-step change RMS | 6 | 6 | 0 | 3 |
| all | | 279 | 32 | 14 | 33 |

`ProbeFeatureMean` alone (included above):

| table | quantity | AGREE | AGREE-2 | DIFF | n/c |
|---|---|---|---|---|---|
| 1 | init σ | 2 | 0 | 2 | 0 |
| 1 | μ, 1−β1, 1−β2 (each) | 4 | 0 | 0 | 0 |
| 1 | η | 0 | 7 | 1 | 4 |
| 1 | ε | 0 | 8 | 0 | 4 |
| 1 | λ | 0 | 7 | 1 | 4 |
| 2 | init σ | 2 | 0 | 2 | 0 |
| 2 | μ, ε, 1−β, 1−β2 (each) | 4 | 0 | 0 | 0 |
| 2 | η | 1 | 0 | 3 | 8 |
| 2 | λ | 1 | 0 | 3 | 4 |
| T | init RMS | 3 | 0 | 0 | 3 |
| T | init grad RMS | 0 | 4 | 2 | 3 |
| T | per-step change RMS | 0 | 6 | 0 | 3 |

## Raw DIFF cells

| network | table | parameter / tag [config] | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|---|
| ProbeFeatureMean | 1 | `b.weight` [offered] | init σ | 1 [R]; n^1/2 [B] | 1 [D] | 1 [D, R] |
| ProbeFeatureMean | 1 | `out.weight` [offered] | init σ | n^-1 [R, B] | n^-1/2 [D] | n^-1/2 [D]; n^-1 [R] |
| ProbeFeatureMean | 1 | `b.weight` [D] | η | — | 1 | n^-1/2 |
| ProbeFeatureMean | 1 | `b.weight` [D] | λ | — | 1 | n^1/2 |
| ProbeFeatureMean | 2 | `b.weight` [offered] | init σ | 1 [D]; n^1/2 [B] | 1 [D] | 1 [D] |
| ProbeFeatureMean | 2 | `out.weight` [offered] | init σ | n^-1/2 [D]; n^-1 [B] | n^-1/2 [D] | n^-1/2 [D] |
| ProbeFeatureMean | 2 | `tok.weight` [D] | η | n | n^1/2 | n |
| ProbeFeatureMean | 2 | `tok.weight` [D] | λ | n^-1 | n^-1/2 | n^-1 |
| ProbeFeatureMean | 2 | `a.weight` [D] | η | 1 | n^-1/2 | 1 |
| ProbeFeatureMean | 2 | `a.weight` [D] | λ | 1 | n^1/2 | 1 |
| ProbeFeatureMean | 2 | `b.weight` [D] | η | 1 | n^1/2 | 1 |
| ProbeFeatureMean | 2 | `b.weight` [D] | λ | 1 | n^-1/2 | 1 |
| ProbeFeatureMean | T | [t1] `h` [D] | init grad RMS | — | n^-1/2 | n^-1 |
| ProbeFeatureMean | T | [t2] `m` [D] | init grad RMS | — | n^1/2 | 1 |

## Full canonical cell tables

### ProbeRMSNorm

#### ProbeRMSNorm, Table 1 (AdamW)

| parameter [config] | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | η | 1 | 1 | 1 | AGREE |
| `tok.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | λ | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `a.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `a.weight` | μ | 1 | 1 | 1 | AGREE |
| `a.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | λ | n | n | n | AGREE |
| `a.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `norm.weight` | init σ | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `norm.weight` | μ | 1 | 1 | 1 | AGREE |
| `norm.weight` | η | 1 | 1 | 1 | AGREE |
| `norm.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `norm.weight` | λ | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `b.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | μ | 1 | 1 | 1 | AGREE |
| `b.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | λ | n | n | n | AGREE |
| `b.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | 1 | 1 | 1 | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

#### ProbeRMSNorm, Table 2 (SGD with heavy-ball momentum)

| parameter [config] | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | η | n | n | n | AGREE |
| `tok.weight` | ε | N/A | N/A | N/A | AGREE |
| `tok.weight` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `a.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `a.weight` | μ | 1 | 1 | 1 | AGREE |
| `a.weight` | η | 1 | 1 | 1 | AGREE |
| `a.weight` | ε | N/A | N/A | N/A | AGREE |
| `a.weight` | λ | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `norm.weight` | init σ | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `norm.weight` | μ | 1 | 1 | 1 | AGREE |
| `norm.weight` | η | n | n | n | AGREE |
| `norm.weight` | ε | N/A | N/A | N/A | AGREE |
| `norm.weight` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `norm.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `b.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | μ | 1 | 1 | 1 | AGREE |
| `b.weight` | η | 1 | 1 | 1 | AGREE |
| `b.weight` | ε | N/A | N/A | N/A | AGREE |
| `b.weight` | λ | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | N/A | N/A | N/A | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

#### ProbeRMSNorm, Table T (tagged tensors, Table 1 rules)

| tag [config] | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `h = self.a(self.tok(idx))` | init RMS | 1 | 1 | 1 | AGREE |
| [t1] | `h = self.a(self.tok(idx))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `h = self.a(self.tok(idx))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t2] | `z = self.norm(h)` | init RMS | 1 | 1 | 1 | AGREE |
| [t2] | `z = self.norm(h)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] | `z = self.norm(h)` | per-step change RMS | 1 | 1 | 1 | AGREE |

### ProbeLayerNorm

#### ProbeLayerNorm, Table 1 (AdamW)

| parameter [config] | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | η | 1 | 1 | 1 | AGREE |
| `tok.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | λ | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `a.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `a.weight` | μ | 1 | 1 | 1 | AGREE |
| `a.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | λ | n | n | n | AGREE |
| `a.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `norm.weight` | init σ | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `norm.weight` | μ | 1 | 1 | 1 | AGREE |
| `norm.weight` | η | 1 | 1 | 1 | AGREE |
| `norm.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `norm.weight` | λ | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `norm.bias` | init σ | 0 | 0 | 0 | AGREE |
| `norm.bias` | μ | 1 | 1 | 1 | AGREE |
| `norm.bias` | η | 1 | 1 | 1 | AGREE |
| `norm.bias` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `norm.bias` | λ | 1 | 1 | 1 | AGREE |
| `norm.bias` | 1−β1 | 1 | 1 | 1 | AGREE |
| `norm.bias` | 1−β2 | 1 | 1 | 1 | AGREE |
| `b.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | μ | 1 | 1 | 1 | AGREE |
| `b.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | λ | n | n | n | AGREE |
| `b.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | 1 | 1 | 1 | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

#### ProbeLayerNorm, Table 2 (SGD with heavy-ball momentum)

| parameter [config] | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | η | n | n | n | AGREE |
| `tok.weight` | ε | N/A | N/A | N/A | AGREE |
| `tok.weight` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `a.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `a.weight` | μ | 1 | 1 | 1 | AGREE |
| `a.weight` | η | 1 | 1 | 1 | AGREE |
| `a.weight` | ε | N/A | N/A | N/A | AGREE |
| `a.weight` | λ | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `norm.weight` | init σ | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `norm.weight` | μ | 1 | 1 | 1 | AGREE |
| `norm.weight` | η | n | n | n | AGREE |
| `norm.weight` | ε | N/A | N/A | N/A | AGREE |
| `norm.weight` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `norm.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `norm.bias` | init σ | 0 | 0 | 0 | AGREE |
| `norm.bias` | μ | 1 | 1 | 1 | AGREE |
| `norm.bias` | η | n | n | n | AGREE |
| `norm.bias` | ε | N/A | N/A | N/A | AGREE |
| `norm.bias` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `norm.bias` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `norm.bias` | 1−β2 | N/A | N/A | N/A | AGREE |
| `b.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | μ | 1 | 1 | 1 | AGREE |
| `b.weight` | η | 1 | 1 | 1 | AGREE |
| `b.weight` | ε | N/A | N/A | N/A | AGREE |
| `b.weight` | λ | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | N/A | N/A | N/A | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

#### ProbeLayerNorm, Table T (tagged tensors, Table 1 rules)

| tag [config] | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `h = self.a(self.tok(idx))` | init RMS | 1 | 1 | 1 | AGREE |
| [t1] | `h = self.a(self.tok(idx))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `h = self.a(self.tok(idx))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t2] | `z = self.norm(h)` | init RMS | 1 | 1 | 1 | AGREE |
| [t2] | `z = self.norm(h)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] | `z = self.norm(h)` | per-step change RMS | 1 | 1 | 1 | AGREE |

### ProbeHeadNorm

#### ProbeHeadNorm, Table 1 (AdamW)

| parameter [config] | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | η | 1 | 1 | 1 | AGREE |
| `tok.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | λ | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `a.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `a.weight` | μ | 1 | 1 | 1 | AGREE |
| `a.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `a.weight` | λ | n | n | n | AGREE |
| `a.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `norm.weight` | init σ | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `norm.weight` | μ | 1 | 1 | 1 | AGREE |
| `norm.weight` | η | 1 | 1 | 1 | AGREE |
| `norm.weight` | ε | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `norm.weight` | λ | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `b.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | μ | 1 | 1 | 1 | AGREE |
| `b.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `b.weight` | λ | n | n | n | AGREE |
| `b.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | 1 | 1 | 1 | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

#### ProbeHeadNorm, Table 2 (SGD with heavy-ball momentum)

| parameter [config] | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | η | n | n | n | AGREE |
| `tok.weight` | ε | N/A | N/A | N/A | AGREE |
| `tok.weight` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `a.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `a.weight` | μ | 1 | 1 | 1 | AGREE |
| `a.weight` | η | 1 | 1 | 1 | AGREE |
| `a.weight` | ε | N/A | N/A | N/A | AGREE |
| `a.weight` | λ | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `norm.weight` | init σ | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `norm.weight` | μ | 1 | 1 | 1 | AGREE |
| `norm.weight` | η | 1 | 1 | 1 | AGREE |
| `norm.weight` | ε | N/A | N/A | N/A | AGREE |
| `norm.weight` | λ | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `b.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `b.weight` | μ | 1 | 1 | 1 | AGREE |
| `b.weight` | η | 1 | 1 | 1 | AGREE |
| `b.weight` | ε | N/A | N/A | N/A | AGREE |
| `b.weight` | λ | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | N/A | N/A | N/A | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

#### ProbeHeadNorm, Table T (tagged tensors, Table 1 rules)

| tag [config] | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `h = self.a(self.tok(idx))` | init RMS | 1 | 1 | 1 | AGREE |
| [t1] | `h = self.a(self.tok(idx))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `h = self.a(self.tok(idx))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t2] | `z = self.norm(h.view(B, T, self.heads, HEAD))` | init RMS | 1 | 1 | 1 | AGREE |
| [t2] | `z = self.norm(h.view(B, T, self.heads, HEAD))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] | `z = self.norm(h.view(B, T, self.heads, HEAD))` | per-step change RMS | 1 | 1 | 1 | AGREE |

### ProbeFeatureMean

#### ProbeFeatureMean, Table 1 (AdamW)

| parameter [config] | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` [offered] | init σ | 1 [R, B] | 1 [D] | 1 [D, R] | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `a.weight` [offered] | init σ | n^-1/2 [R, B] | n^-1/2 [D] | n^-1/2 [D, R] | AGREE |
| `a.weight` | μ | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `b.weight` [offered] | init σ | 1 [R]; n^1/2 [B] | 1 [D] | 1 [D, R] | DIFF |
| `b.weight` | μ | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `out.weight` [offered] | init σ | n^-1 [R, B] | n^-1/2 [D] | n^-1/2 [D]; n^-1 [R] | DIFF |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `tok.weight` [D] | η | — | 1 | 1 | AGREE-2 |
| `tok.weight` [D] | ε | — | n^-1 | n^-1 | AGREE-2 |
| `tok.weight` [D] | λ | — | 1 | 1 | AGREE-2 |
| `a.weight` [D] | η | — | n^-1 | n^-1 | AGREE-2 |
| `a.weight` [D] | ε | — | n^-1 | n^-1 | AGREE-2 |
| `a.weight` [D] | λ | — | n | n | AGREE-2 |
| `b.weight` [D] | η | — | 1 | n^-1/2 | DIFF |
| `b.weight` [D] | ε | — | n^-1 | n^-1 | AGREE-2 |
| `b.weight` [D] | λ | — | 1 | n^1/2 | DIFF |
| `out.weight` [D] | η | — | n^-1 | n^-1 | AGREE-2 |
| `out.weight` [D] | ε | — | n^-1/2 | n^-1/2 | AGREE-2 |
| `out.weight` [D] | λ | — | n | n | AGREE-2 |
| `tok.weight` [R] | η | 1 | — | 1 | AGREE-2 |
| `tok.weight` [R] | ε | n^-3/2 | — | n^-3/2 | AGREE-2 |
| `tok.weight` [R] | λ | 1 | — | 1 | AGREE-2 |
| `a.weight` [R] | η | n^-1 | — | n^-1 | AGREE-2 |
| `a.weight` [R] | ε | n^-3/2 | — | n^-3/2 | AGREE-2 |
| `a.weight` [R] | λ | n | — | n | AGREE-2 |
| `b.weight` [R] | η | 1 | — | 1 | AGREE-2 |
| `b.weight` [R] | ε | n^-3/2 | — | n^-3/2 | AGREE-2 |
| `b.weight` [R] | λ | 1 | — | 1 | AGREE-2 |
| `out.weight` [R] | η | n^-1 | — | n^-1 | AGREE-2 |
| `out.weight` [R] | ε | n^-1/2 | — | n^-1/2 | AGREE-2 |
| `out.weight` [R] | λ | n | — | n | AGREE-2 |
| `tok.weight` [B] | η | n^-1/2 | — | — | n/c |
| `tok.weight` [B] | ε | n^-1 | — | — | n/c |
| `tok.weight` [B] | λ | n^1/2 | — | — | n/c |
| `a.weight` [B] | η | n^-3/2 | — | — | n/c |
| `a.weight` [B] | ε | n^-1 | — | — | n/c |
| `a.weight` [B] | λ | n^3/2 | — | — | n/c |
| `b.weight` [B] | η | n^1/2 | — | — | n/c |
| `b.weight` [B] | ε | n^-3/2 | — | — | n/c |
| `b.weight` [B] | λ | n^-1/2 | — | — | n/c |
| `out.weight` [B] | η | n^-1 | — | — | n/c |
| `out.weight` [B] | ε | 1 | — | — | n/c |
| `out.weight` [B] | λ | n | — | — | n/c |

#### ProbeFeatureMean, Table 2 (SGD with heavy-ball momentum)

| parameter [config] | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` [offered] | init σ | 1 [D, B] | 1 [D] | 1 [D] | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `tok.weight` | ε | N/A | N/A | N/A | AGREE |
| `a.weight` [offered] | init σ | n^-1/2 [D, B] | n^-1/2 [D] | n^-1/2 [D] | AGREE |
| `a.weight` | μ | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `a.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `a.weight` | ε | N/A | N/A | N/A | AGREE |
| `b.weight` [offered] | init σ | 1 [D]; n^1/2 [B] | 1 [D] | 1 [D] | DIFF |
| `b.weight` | μ | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `b.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `b.weight` | ε | N/A | N/A | N/A | AGREE |
| `out.weight` [offered] | init σ | n^-1/2 [D]; n^-1 [B] | n^-1/2 [D] | n^-1/2 [D] | DIFF |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `out.weight` | ε | N/A | N/A | N/A | AGREE |
| `tok.weight` [D] | η | n | n^1/2 | n | DIFF |
| `tok.weight` [D] | λ | n^-1 | n^-1/2 | n^-1 | DIFF |
| `a.weight` [D] | η | 1 | n^-1/2 | 1 | DIFF |
| `a.weight` [D] | λ | 1 | n^1/2 | 1 | DIFF |
| `b.weight` [D] | η | 1 | n^1/2 | 1 | DIFF |
| `b.weight` [D] | λ | 1 | n^-1/2 | 1 | DIFF |
| `out.weight` [D] | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` [D] | λ | n | n | n | AGREE |
| `tok.weight` [R] | η | — | — | n (prose) | n/c |
| `a.weight` [R] | η | — | — | 1 (prose) | n/c |
| `b.weight` [R] | η | — | — | n (prose) | n/c |
| `out.weight` [R] | η | — | — | n^-1 (prose) | n/c |
| `tok.weight` [B] | η | 1 | — | — | n/c |
| `tok.weight` [B] | λ | 1 | — | — | n/c |
| `a.weight` [B] | η | n^-1 | — | — | n/c |
| `a.weight` [B] | λ | n | — | — | n/c |
| `b.weight` [B] | η | n^2 | — | — | n/c |
| `b.weight` [B] | λ | n^-2 | — | — | n/c |
| `out.weight` [B] | η | n^-1 | — | — | n/c |
| `out.weight` [B] | λ | n | — | — | n/c |

#### ProbeFeatureMean, Table T (tagged tensors, Table 1 rules)

| tag [config] | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] [D/R] | `h = self.a(self.tok(idx))` | init RMS | 1 | 1 | 1 | AGREE |
| [t2] [D/R] | `m = h.view(B, T, self.heads, HEAD).mean(2)` | init RMS | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| [t3] [D/R] | `self.b(m)` | init RMS | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| [t1] [B] | `h = self.a(self.tok(idx))` | init RMS | 1 | — | — | n/c |
| [t2] [B] | `m = h.view(B, T, self.heads, HEAD).mean(2)` | init RMS | n^-1/2 | — | — | n/c |
| [t3] [B] | `self.b(m)` | init RMS | 1 | — | — | n/c |
| [t1] [D] | `h = self.a(self.tok(idx))` | init grad RMS | — | n^-1/2 | n^-1 | DIFF |
| [t2] [D] | `m = h.view(B, T, self.heads, HEAD).mean(2)` | init grad RMS | — | n^1/2 | 1 | DIFF |
| [t3] [D] | `self.b(m)` | init grad RMS | — | n^-1/2 | n^-1/2 | AGREE-2 |
| [t1] [R] | `h = self.a(self.tok(idx))` | init grad RMS | n^-3/2 | — | n^-3/2 | AGREE-2 |
| [t2] [R] | `m = h.view(B, T, self.heads, HEAD).mean(2)` | init grad RMS | n^-1/2 | — | n^-1/2 | AGREE-2 |
| [t3] [R] | `self.b(m)` | init grad RMS | n^-1 | — | n^-1 | AGREE-2 |
| [t1] [B] | `h = self.a(self.tok(idx))` | init grad RMS | n^-1 | — | — | n/c |
| [t2] [B] | `m = h.view(B, T, self.heads, HEAD).mean(2)` | init grad RMS | 1 | — | — | n/c |
| [t3] [B] | `self.b(m)` | init grad RMS | n^-1 | — | — | n/c |
| [t1] [D] | `h = self.a(self.tok(idx))` | per-step change RMS | — | 1 | 1 | AGREE-2 |
| [t2] [D] | `m = h.view(B, T, self.heads, HEAD).mean(2)` | per-step change RMS | — | 1 | 1 | AGREE-2 |
| [t3] [D] | `self.b(m)` | per-step change RMS | — | 1 | 1 | AGREE-2 |
| [t1] [R] | `h = self.a(self.tok(idx))` | per-step change RMS | 1 | — | 1 | AGREE-2 |
| [t2] [R] | `m = h.view(B, T, self.heads, HEAD).mean(2)` | per-step change RMS | 1 | — | 1 | AGREE-2 |
| [t3] [R] | `self.b(m)` | per-step change RMS | 1 | — | 1 | AGREE-2 |
| [t1] [B] | `h = self.a(self.tok(idx))` | per-step change RMS | n^-1/2 from the task; 1 with a nonzero fixed fractional decay on `a.weight` or `tok.weight` | — | — | n/c |
| [t2] [B] | `m = h.view(B, T, self.heads, HEAD).mean(2)` | per-step change RMS | n^-1/2 | — | — | n/c |
| [t3] [B] | `self.b(m)` | per-step change RMS | 1 | — | — | n/c |
