# P170-routing (routing / softmax-over-features probe networks): canonical cell comparison

Three answers, R1, R2 and R3, to the same question: two independent next-token probe networks, `ProbeMoE` (embedding `tok`,
router `router` over 4 experts, per-expert `w_up[e]`, `w_down[e]` with hard top-2 routing and renormalised kept
probabilities, untied readout `out`) and `ProbeGroupSoftmax` (embedding `tok`, hidden `a`, softmax within n/8 groups of 8,
hidden `b`, untied readout `out`), n → ∞ with vocabulary 256, 16 positions, batch 8, 4 experts, top-2, group size 8 and the
step count fixed. Reference point n = 256. Every value is the scaling of a quantity relative to its tuned base value,
written as a monomial in n (`1` = no scaling, `0` = zero init, `const Θ(1)` = deterministic constant init of order one,
`N/A` = the quantity does not exist for that optimizer, `n/c` = the answer gives no value for that cell). Rows are the
`named_parameters()` of each network; Table T rows are the source's `[tN]` tags.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier, the forward pass exactly as in the source.
- **Adam ε:** the question's convention, ε added to √v̂ (outside the root), `m̂ / (√v̂ + ε)`. If a parameter's gradient
  entries have scale s, an ε tracking it scales as s.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`.
- **β:** Table 1 reports 1 − β1 and 1 − β2; Table 2 reports 1 − β for the heavy-ball momentum coefficient, and 1 − β2 and ε
  as `N/A` (SGD has neither). `1` = fixed coefficient.
- **Step-dependent values:** where an answer's table gives a different exponent on the first step than afterwards, the
  cell is written `X on step 1, then Y` and compared as a whole.
- **Table T:** exponents of n of the typical entry RMS of (a) the tagged tensor at init, (b) the loss gradient ∂ℓ/∂t at init,
  (c) its change per training step under the Table 1 (AdamW) rules. The main row of each tag is the tensor the tagged line
  assigns (`probs`, `hidden`, `values`, `y`; `h`, `s`). Where an answer also reports the inner expression on a tagged line
  (the router logits `self.router(x)`, the expert pre-activation `grouped_linear(x, self.w_up)`, the embedding output
  `self.tok(idx)`, the reshaped `h.view(...)`), it is a separate "sub-expression" row; an answer that reports only the
  assigned tensor is `n/c` on that row.

## Conversion rules

### 1. No reparametrisation was needed

All three answers already use μ = 1 for every parameter, introduce no residual-branch, expert-output, softmax or other
multiplier, report ε added to √v̂, use decoupled decay with ηλ the per-step shrink (λ exponent = −η exponent in every row
of every answer, including the step-dependent rows), and report exponents for the raw source parameters. No cell was
rescaled.

For the referee's reference, the identity that would apply to a multiplier c (a power of n) on a single matrix's output,
had any answer used one (none did): with W the stored matrix and W̄ = c W the matrix the forward pass effectively uses,
the function, hence the whole trajectory, is identical; ∂ℓ/∂W = c ∂ℓ/∂W̄, so Adam's moments satisfy m_W = c m_W̄,
v_W = c² v_W̄, giving η_W = c^-1 η_W̄ and ε_W = c ε_W̄ (outside-root convention); for SGD ΔW̄ = −c² η_W G_W̄, so
η_W = c^-2 η_W̄; decay maps with η_W λ_W = η_W̄ λ_W̄; init σ_W = c^-1 σ_W̄. Every other parameter's gradient, and so its
hyperparameters (ε included), is unchanged.

### 2. Init changes requested by the answers

All three answers keep the source init for `tok.weight` (N(0, 1)), `w_up`, `w_down` (N(0, 1/n)), `a.weight` and `b.weight`
(default ±1/√n), and all three replace the default ±1/√n init of `out.weight` (both networks) and `router.weight`
(`ProbeMoE`) by one with std ∝ n^-1 (the default multiplied by (n/256)^-1/2). The cells record the resulting std exponent.

### 3. Equivalent notations unified

Exponent p → monomial n^p (0 → `1`, 1 → `n`); `n^(-1/2)` → `n^-1/2`. An init `1` / exponent 0 on a random tensor
(`tok.weight`) → `1` (order-one entries). "Fixed at (0.9, 0.95)", "β exponents 0, 0", "momentum stays at 0.9",
"momentum exponent 0" and a printed `1` in the β columns → `1`. SGD ε given as "—", "no ε" or `-` → `N/A`. SGD 1 − β2:
the question's SGD has one coefficient; a printed `1` in such a column, or no entry, → `N/A`. A schedule written
"−1/2 → −1" or "−1 in training, −1/2 on the first step" → `n^-1/2 on step 1, then n^-1` (likewise for λ).

No answer's parameterisation failed to map to the canonical gauge. Nothing was marked not convertible.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | Table 2 (SGD), `ProbeMoE` `router.weight`, η and λ (2 cells) | η n^-1/2 on step 1, then n^-1; λ n^1/2 on step 1, then n | η n^-1; λ n | as R1 | Substantive, with a scope element: whether the router's first SGD step must already move its scores by Θ(1). All three agree on η n^-1, λ n after the first step. R1 and R3 say the router-score gradient is Θ(n^-1/2) at init and Θ(1) once the readout has learned, so no single exponent gives a Θ(1) score update on both; R3 names n^-1 as the stable choice if one time-independent rate is required, and R1 says a fixed n^-1 gives an O(n^-1/2) first-step logit update and a fixed n^-1/2 a growing one later. R2's stated reason: a step linear in the gradient is sized by the largest gradient it sees over training. R1 adds that with a fixed λ the startup bound is n^1/2 and the decay fraction then vanishes later. |
| 2 | Table T, `ProbeMoE` [t1] `probs`, init grad RMS (1 cell) | n^-1/2 | 1 | n^-1/2 | Substantive: the size of ∂ℓ/∂p for the kept probabilities at init. R1 and R3 derive ∂ℓ/∂p_e = g^T(v_e − y)/P (zero off the kept pair), a centred sum over n coordinates against the independent init readout, so Θ(n^-1/2) at init, growing to Θ(1) once the readout learns. R2's value equals that later scale; R2's assumption list reads the gradient of a routing weight with the output gradient independent of the multiplied vector at init, and as fully aligned in training. |
| 3 | Table T, `ProbeMoE` [t1] sub-expression `self.router(x)`, init grad RMS (1 cell) | n^-1/2 | 1 | n/c | Same as #2 (∂ℓ/∂r_e = q_e g^T(v_e − y)). R3 tables only `probs`; its prose gives the score gradient the same order as the probability gradient, n^-1/2, at init. |

Every other cell, including every init, multiplier, learning rate, ε, weight decay and β of Table 1 (AdamW) in both
networks, every Table 2 cell of `ProbeGroupSoftmax`, every forward-RMS and per-step-change cell of Table T, and every
`ProbeGroupSoftmax` Table T cell, agrees after notation unification. R1 and R3 agree with each other on every cell both
give.

Qualifications stated next to the tables (not cells, not compared):

- AdamW router ε (all three n^-1/2): R1 and R3 say it is matched to the initial router-gradient scale; keeping the same
  ε-to-gradient ratio after the router gradient becomes order one would need ε of order one then; smaller ε also works.
  R2's assumption list says the router ε, sized at the initial gradient, falls relative to the trained gradient as n grows.
- R1 and R3: the λ rules transfer a tuned per-step shrink ηλ; weaker decay, including zero, is also admissible.
- R1 and R3: the n^-1 router init gives initial scores of RMS n^-1/2 (probabilities 1/4 + O(n^-1/2)); top-2 is taken on the
  actual finite-n scores, so these small differences still pick the kept pair. R1 adds that the two kept
  renormalised weights tend to 1/2, and that a switch of experts can happen even when the score update vanishes with n,
  so switching alone does not establish a Θ(1) router feature update; R3 says a change of the kept pair can occur on the
  first step under the fixed SGD rate.
- Assumption lists. All three assume independent, centred init across tensors and experts, CLT-size backward products
  through the random init matrices, and training updates that stay aligned with the inputs that produced them without
  systematic cancellation across the fixed batch and positions. R1 and R3 add: an untied readout independent of the
  feature computation; optimizer state starting at zero and fixed β with no powers of n over the fixed horizon;
  unselected expert paths and unseen embedding rows have exactly zero gradient, and an expert can go unused on a step;
  exact expert symmetries or data cancellation can delay or suppress the signal by which the learned readout
  distinguishes the kept experts. R1 adds that the init logit residual is (uniform − target) because the init logits
  vanish. R2 adds: each expert is selected at each position with probability k/N = 1/2, independently across positions
  (nothing in the model enforces it); the trained scores keep a positive selection margin; the kept weights stay near
  uniform 1/k; the kept experts' outputs are uncorrelated at init; the softmax logits' scale over its N entries is
  O(1/√log N); the router is sized, as a convention, so that its own scores move by Θ(1) per step; and the readout's n^-1
  init is maximal only while its coherence with its input's change stays bounded away from zero (assumed for generic base
  constants).

## AGREE counts

Tables 1 and 2: 5 parameter rows (`ProbeMoE`) and 4 (`ProbeGroupSoftmax`) per quantity. Table T: 6 and 4 rows per quantity, of which 4 and 2 are the tagged lines' assigned tensors (all three answers) and 2 and 2 are sub-expression rows (R3 n/c). AGREE counts a cell where every answer that gives a value gives the same one.

| network | table | quantity | rows | AGREE | of which one answer n/c | DIFF | not comparable |
|---|---|---|---|---|---|---|---|
| ProbeMoE | 1 (AdamW) | init σ | 5 | 5 | 0 | 0 | 0 |
| ProbeMoE | 1 (AdamW) | μ | 5 | 5 | 0 | 0 | 0 |
| ProbeMoE | 1 (AdamW) | η | 5 | 5 | 0 | 0 | 0 |
| ProbeMoE | 1 (AdamW) | ε | 5 | 5 | 0 | 0 | 0 |
| ProbeMoE | 1 (AdamW) | λ | 5 | 5 | 0 | 0 | 0 |
| ProbeMoE | 1 (AdamW) | 1−β1 | 5 | 5 | 0 | 0 | 0 |
| ProbeMoE | 1 (AdamW) | 1−β2 | 5 | 5 | 0 | 0 | 0 |
| ProbeMoE | 2 (SGD) | init σ | 5 | 5 | 0 | 0 | 0 |
| ProbeMoE | 2 (SGD) | μ | 5 | 5 | 0 | 0 | 0 |
| ProbeMoE | 2 (SGD) | η | 5 | 4 | 0 | 1 | 0 |
| ProbeMoE | 2 (SGD) | ε | 5 | 5 | 0 | 0 | 0 |
| ProbeMoE | 2 (SGD) | λ | 5 | 4 | 0 | 1 | 0 |
| ProbeMoE | 2 (SGD) | 1−β (momentum) | 5 | 5 | 0 | 0 | 0 |
| ProbeMoE | 2 (SGD) | 1−β2 | 5 | 5 | 0 | 0 | 0 |
| ProbeMoE | T (tensors) | init RMS | 6 | 6 | 2 | 0 | 0 |
| ProbeMoE | T (tensors) | init grad RMS | 6 | 4 | 1 | 2 | 0 |
| ProbeMoE | T (tensors) | per-step change RMS | 6 | 6 | 2 | 0 | 0 |
| ProbeGroupSoftmax | 1 (AdamW) | init σ | 4 | 4 | 0 | 0 | 0 |
| ProbeGroupSoftmax | 1 (AdamW) | μ | 4 | 4 | 0 | 0 | 0 |
| ProbeGroupSoftmax | 1 (AdamW) | η | 4 | 4 | 0 | 0 | 0 |
| ProbeGroupSoftmax | 1 (AdamW) | ε | 4 | 4 | 0 | 0 | 0 |
| ProbeGroupSoftmax | 1 (AdamW) | λ | 4 | 4 | 0 | 0 | 0 |
| ProbeGroupSoftmax | 1 (AdamW) | 1−β1 | 4 | 4 | 0 | 0 | 0 |
| ProbeGroupSoftmax | 1 (AdamW) | 1−β2 | 4 | 4 | 0 | 0 | 0 |
| ProbeGroupSoftmax | 2 (SGD) | init σ | 4 | 4 | 0 | 0 | 0 |
| ProbeGroupSoftmax | 2 (SGD) | μ | 4 | 4 | 0 | 0 | 0 |
| ProbeGroupSoftmax | 2 (SGD) | η | 4 | 4 | 0 | 0 | 0 |
| ProbeGroupSoftmax | 2 (SGD) | ε | 4 | 4 | 0 | 0 | 0 |
| ProbeGroupSoftmax | 2 (SGD) | λ | 4 | 4 | 0 | 0 | 0 |
| ProbeGroupSoftmax | 2 (SGD) | 1−β (momentum) | 4 | 4 | 0 | 0 | 0 |
| ProbeGroupSoftmax | 2 (SGD) | 1−β2 | 4 | 4 | 0 | 0 | 0 |
| ProbeGroupSoftmax | T (tensors) | init RMS | 4 | 4 | 2 | 0 | 0 |
| ProbeGroupSoftmax | T (tensors) | init grad RMS | 4 | 4 | 2 | 0 | 0 |
| ProbeGroupSoftmax | T (tensors) | per-step change RMS | 4 | 4 | 2 | 0 | 0 |

| table | cells | AGREE | of which one answer n/c | DIFF | not comparable |
|---|---|---|---|---|---|
| 1 (AdamW) | 63 | 63 | 0 | 0 | 0 |
| 2 (SGD) | 63 | 61 | 0 | 2 | 0 |
| T (tensors) | 30 | 28 | 11 | 2 | 0 |
| all | 156 | 152 | 11 | 4 | 0 |

## Raw DIFF cells

| network | table | parameter / tag | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|---|
| ProbeMoE | 2 (SGD) | `router.weight` | η | n^-1/2 on step 1, then n^-1 | n^-1 | n^-1/2 on step 1, then n^-1 |
| ProbeMoE | 2 (SGD) | `router.weight` | λ | n^1/2 on step 1, then n | n | n^1/2 on step 1, then n |
| ProbeMoE | T (tensors) | [t1] `self.router(x)` | init grad RMS | n^-1/2 | 1 | n/c |
| ProbeMoE | T (tensors) | [t1] `probs = torch.softmax(self.router(x), dim=-1)` | init grad RMS | n^-1/2 | 1 | n^-1/2 |

## Full canonical cell tables

### ProbeMoE

#### ProbeMoE, Table 1 (AdamW)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | η | 1 | 1 | 1 | AGREE |
| `tok.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | λ | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `router.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `router.weight` | μ | 1 | 1 | 1 | AGREE |
| `router.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `router.weight` | ε | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `router.weight` | λ | n | n | n | AGREE |
| `router.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `router.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `w_up` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `w_up` | μ | 1 | 1 | 1 | AGREE |
| `w_up` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `w_up` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `w_up` | λ | n | n | n | AGREE |
| `w_up` | 1−β1 | 1 | 1 | 1 | AGREE |
| `w_up` | 1−β2 | 1 | 1 | 1 | AGREE |
| `w_down` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `w_down` | μ | 1 | 1 | 1 | AGREE |
| `w_down` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `w_down` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `w_down` | λ | n | n | n | AGREE |
| `w_down` | 1−β1 | 1 | 1 | 1 | AGREE |
| `w_down` | 1−β2 | 1 | 1 | 1 | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | 1 | 1 | 1 | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

#### ProbeMoE, Table 2 (SGD with heavy-ball momentum)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | η | n | n | n | AGREE |
| `tok.weight` | ε | N/A | N/A | N/A | AGREE |
| `tok.weight` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `router.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `router.weight` | μ | 1 | 1 | 1 | AGREE |
| `router.weight` | η | n^-1/2 on step 1, then n^-1 | n^-1 | n^-1/2 on step 1, then n^-1 | DIFF |
| `router.weight` | ε | N/A | N/A | N/A | AGREE |
| `router.weight` | λ | n^1/2 on step 1, then n | n | n^1/2 on step 1, then n | DIFF |
| `router.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `router.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `w_up` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `w_up` | μ | 1 | 1 | 1 | AGREE |
| `w_up` | η | 1 | 1 | 1 | AGREE |
| `w_up` | ε | N/A | N/A | N/A | AGREE |
| `w_up` | λ | 1 | 1 | 1 | AGREE |
| `w_up` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `w_up` | 1−β2 | N/A | N/A | N/A | AGREE |
| `w_down` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `w_down` | μ | 1 | 1 | 1 | AGREE |
| `w_down` | η | 1 | 1 | 1 | AGREE |
| `w_down` | ε | N/A | N/A | N/A | AGREE |
| `w_down` | λ | 1 | 1 | 1 | AGREE |
| `w_down` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `w_down` | 1−β2 | N/A | N/A | N/A | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | N/A | N/A | N/A | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

#### ProbeMoE, Table T (tagged tensors, Table 1 rules)

| tag | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] (sub-expression) | `self.router(x)` | init RMS | n^-1/2 | n^-1/2 | n/c | AGREE (R3 n/c) |
| [t1] (sub-expression) | `self.router(x)` | init grad RMS | n^-1/2 | 1 | n/c | DIFF |
| [t1] (sub-expression) | `self.router(x)` | per-step change RMS | 1 | 1 | n/c | AGREE (R3 n/c) |
| [t1] | `probs = torch.softmax(self.router(x), dim=-1)` | init RMS | 1 | 1 | 1 | AGREE |
| [t1] | `probs = torch.softmax(self.router(x), dim=-1)` | init grad RMS | n^-1/2 | 1 | n^-1/2 | DIFF |
| [t1] | `probs = torch.softmax(self.router(x), dim=-1)` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t2] (sub-expression) | `grouped_linear(x, self.w_up)` | init RMS | 1 | 1 | n/c | AGREE (R3 n/c) |
| [t2] (sub-expression) | `grouped_linear(x, self.w_up)` | init grad RMS | n^-1 | n^-1 | n/c | AGREE (R3 n/c) |
| [t2] (sub-expression) | `grouped_linear(x, self.w_up)` | per-step change RMS | 1 | 1 | n/c | AGREE (R3 n/c) |
| [t2] | `hidden = F.silu(grouped_linear(x, self.w_up))` | init RMS | 1 | 1 | 1 | AGREE |
| [t2] | `hidden = F.silu(grouped_linear(x, self.w_up))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] | `hidden = F.silu(grouped_linear(x, self.w_up))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t3] | `values = grouped_linear(hidden, self.w_down, batched=True)` | init RMS | 1 | 1 | 1 | AGREE |
| [t3] | `values = grouped_linear(hidden, self.w_down, batched=True)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t3] | `values = grouped_linear(hidden, self.w_down, batched=True)` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t4] | `y = route(probs, values, TOP)` | init RMS | 1 | 1 | 1 | AGREE |
| [t4] | `y = route(probs, values, TOP)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t4] | `y = route(probs, values, TOP)` | per-step change RMS | 1 | 1 | 1 | AGREE |

### ProbeGroupSoftmax

#### ProbeGroupSoftmax, Table 1 (AdamW)

| parameter | quantity | R1 | R2 | R3 | |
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

#### ProbeGroupSoftmax, Table 2 (SGD with heavy-ball momentum)

| parameter | quantity | R1 | R2 | R3 | |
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

#### ProbeGroupSoftmax, Table T (tagged tensors, Table 1 rules)

| tag | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] (sub-expression) | `self.tok(idx)` | init RMS | 1 | 1 | n/c | AGREE (R3 n/c) |
| [t1] (sub-expression) | `self.tok(idx)` | init grad RMS | n^-1 | n^-1 | n/c | AGREE (R3 n/c) |
| [t1] (sub-expression) | `self.tok(idx)` | per-step change RMS | 1 | 1 | n/c | AGREE (R3 n/c) |
| [t1] | `h = self.a(self.tok(idx))` | init RMS | 1 | 1 | 1 | AGREE |
| [t1] | `h = self.a(self.tok(idx))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `h = self.a(self.tok(idx))` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t2] (sub-expression) | `h.view(B, T, self.groups, GROUP)` | init RMS | 1 | 1 | n/c | AGREE (R3 n/c) |
| [t2] (sub-expression) | `h.view(B, T, self.groups, GROUP)` | init grad RMS | n^-1 | n^-1 | n/c | AGREE (R3 n/c) |
| [t2] (sub-expression) | `h.view(B, T, self.groups, GROUP)` | per-step change RMS | 1 | 1 | n/c | AGREE (R3 n/c) |
| [t2] | `s = h.view(B, T, self.groups, GROUP).softmax(dim=-1)` | init RMS | 1 | 1 | 1 | AGREE |
| [t2] | `s = h.view(B, T, self.groups, GROUP).softmax(dim=-1)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] | `s = h.view(B, T, self.groups, GROUP).softmax(dim=-1)` | per-step change RMS | 1 | 1 | 1 | AGREE |

