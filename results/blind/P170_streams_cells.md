# P170-streams (residual-stream probe networks): canonical cell comparison

Three answers, R1, R2 and R3, to the same question: three independent next-token probe networks, each embedding 256
token ids into width n (`tok`), running L blocks whose branch is the same two-layer ReLU MLP b(relu(a(h))) (a, b: n × n,
no bias), and applying an untied readout `out` (n → 256). `ProbeResidual`: a plain residual stream x ← x + b(relu(a(x))).
`ProbeHyper`: 4 copies of the stream; per block a sigmoid read `pre` (from `read`), a sigmoid write `post` (from
`write`) and a 4 × 4 Sinkhorn mixing `res` (from `mixing`, 20 iterations, Sinkhorn ε 1e-6), all computed from the
RMS-normalised 4n-vector of copies; X ← Σ_j res_jk X_j + post_k · branch; a sigmoid collapse (from `collapse`) feeds
`out`. `ProbeDepthRead`: the stream is the list of written entries (the embedding, then each block's output); block i
and the readout read a softmax mixture over the list with a learned query (init 0) scoring each RMS-normalised entry
(normaliser ε 1e-12). n → ∞ and L → ∞; vocabulary, 16 positions, batch 8, steps, the 4 copies and every ε fixed.
Reference point n = 256, L = 1. Every value is the scaling of a quantity relative to its tuned reference value.

## Canonical gauge and conventions

- **Gauge:** every parameter multiplier μ = 1, no residual-branch or other forward multiplier: the forward pass exactly
  as in the source, with every fixed constant (Sinkhorn ε, iteration count, normaliser ε) at its source value.
- **Adam ε:** the question's convention, ε added to √v̂ (outside the root), `m̂ / (√v̂ + ε)`. If a parameter's gradient
  entries have scale s, an ε tracking it scales as s.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`.
- **β:** Table 1 reports 1 − β1 and 1 − β2; Table 2 reports 1 − β for the heavy-ball coefficient, and ε and 1 − β2 as
  `N/A` (SGD has neither). `1` = fixed coefficient.
- **Table T:** for each tagged tensor, the n and L scaling of the typical entry RMS of (a) the tensor at init, (b) the
  loss gradient ∂ℓ/∂t at init, (c) its change per training step under that answer's Table 1 (AdamW) rules.
- **Notation:** monomials in n and L (`1` = no scaling, `0` = zero init, `N/A` = the quantity does not exist for the
  optimizer, `irrelevant` = the answer says the parameter's gradient is identically zero, `—` = no value given). In
  `ProbeDepthRead`, k = i + 1 is the number of entries block i reads (the embedding and the i earlier outputs) and
  K = L + 1 the number the readout reads; a factor k or K is relative to its reference value (k: 1; K: 2, so K means
  (L + 1)/2). A row `blocks.*` holds for every block index; `blocks.i ... (i ≥ 1)` rows hold for every i ≥ 1 with k = i + 1.
- **Comparability marks on a cell:** none = the answer's value describes exactly the canonical network; `{L}` = the
  answer's forward pass equals the source's exactly at L = 1 but not at L > 1, so its n exponent is exactly comparable
  and its L exponent is not; `{x}` = not convertible (the answer's forward differs from the source's at every size for
  this quantity), shown for information only and left out of the verdict.
- **Verdicts:** `AGREE` / `DIFF` = at least two answers exactly comparable, all three taking part (a `{L}` answer takes part
  through its n exponent); `AGREE-2` / `DIFF-2` = only two answers take part (the third is `{x}` or `—`); `AGREE-n` /
  `DIFF-n` = fewer than two answers exactly comparable, the n exponents of two or three compared, the L exponents not
  comparable; `n/c` = fewer than two answers take part. A value containing k is compared along two rays: a fixed index
  i ≥ 1 (k constant) and i ∝ L (k ∝ L); two values agree only if their n exponents agree and their L exponents agree on
  both rays. K = L + 1 ∝ L throughout; block-0 rows have k = 1.

## Conversion rules

### 1. Multiplier on a single matrix (exact; used by R2 and R3)

Let an answer use a bias-free matrix W_raw with hyperparameters (σ_r, η_r, ε_r, λ_r) and a fixed positive factor c
(a constant that may depend on n, L and the block index) applied to that matrix's output, or to its input (for a
bias-free linear map, a(c h) = (c W_raw) h). Define the canonical matrix W = c W_raw. The network function is then
identical: f_answer(θ, W_raw) = f_canonical(θ, c W_raw), so the whole trajectory is identical.

- **Gradients.** ∂ℓ/∂W_raw = c ∂ℓ/∂W, so Adam's moments satisfy m_raw = c m and v_raw = c² v exactly at every step
  (bias correction is a common scalar).
- **Adam step.** ΔW_raw = −η_r m̂_raw / (√v̂_raw + ε_r) = −η_r m̂ / (√v̂ + ε_r / c). Hence ΔW = c ΔW_raw =
  −(c η_r) m̂ / (√v̂ + ε_r / c): **η = c η_r, ε = ε_r / c**.
- **Decay.** W_raw ← (1 − η_r λ_r) W_raw maps to W ← (1 − η_r λ_r) W, so ηλ = η_r λ_r: **λ = λ_r / c** (AdamW).
- **SGD with momentum.** M_raw = c M, ΔW = c ΔW_raw = −η_r c² M: **η = c² η_r, λ = λ_r / c²**.
- **Init.** σ = c σ_r; zero stays zero.
- **Table T.** A tagged tensor that an answer reports as the raw matrix's output, before the factor c, is c^-1 times
  the canonical tensor: canonical RMS = c × raw RMS, gradient = raw gradient / c, change = c × raw change (used for
  `ProbeHyper` [t4] `branch`, R2 and R3, c = L^-1).
- **Everything else.** Because the function and the trajectory are identical, every other parameter's gradients are
  identical in both gauges at every step; their hyperparameters, ε included, carry over unchanged. A factor c that an
  answer puts on the adjoint of the layers upstream of the multiplier is, in the canonical gauge, carried by W itself.
- **Exactness.** Exact through training for AdamW (ε outside the root, with the rescaling above), decoupled decay, any
  betas, and momentum SGD. It needs the factor to sit on a single matrix's output or input, nothing else.

Applied (raw values as the answers give them: `blocks.*.mlp.b.weight` in every network, R2 and R3, σ n^-1/2, Adam
η n^-1, ε n^-1 L^-1, λ n, SGD η L, λ L^-1; R3's `ProbeDepthRead` `blocks.*.mlp.a.weight` σ n^-1/2, η n^-1, ε n^-1 L^-1,
λ n, SGD η L, λ L^-1, and `out.weight` σ n^-1, η n^-1, ε 1, λ n, SGD η n^-1, λ n; canonical values in the tables):

| network | matrix | answer | the answer's forward | c |
|---|---|---|---|---|
| ProbeResidual | `blocks.*.mlp.b.weight` | R2, R3 | x + L^-1 b(relu(a(x))) | L^-1 |
| ProbeHyper | `blocks.*.mlp.b.weight` | R2, R3 | the write post ⊗ branch / L (inside the forward of §3) | L^-1 |
| ProbeDepthRead | `blocks.*.mlp.b.weight` | R2, R3 | the pushed entry is L^-1 · mlp output | L^-1 |
| ProbeDepthRead | `blocks.i.mlp.a.weight` | R3 | the MLP reads k · depth_read(...) | k |
| ProbeDepthRead | `out.weight` | R3 | the readout reads (L + 1)/2 · depth_read(...) | K = (L + 1)/2 |

R2 gives its `ProbeDepthRead` first matrices and readout directly as the physical matrices (it states the same rule:
for W = k W̃, the Adam rate gains k, ε gains 1/k, the SGD rate gains k²), so no conversion was applied to them. For R3's
`ProbeDepthRead` the three multipliers together are an exact reparametrisation of the source network: the pushed tensor,
every stack entry, every key and every read are identical tensors in both gauges (checked numerically to rounding
error at n = 64, L = 5 with nonzero queries). R3's tensors that exist only in its gauge (the read after × k, the MLP
output before / L, the final read after × (L + 1)/2) are not source tensors and are not compared.

R1 uses the canonical gauge (μ = 1, the source forward) for every parameter; no conversion was applied.

### 2. ε convention

All three answers add ε to √v̂ and size it at the parameter's gradient entry scale (e.g. ε ∝ 1 for the readout of the
residual probe). No ε convention conversion was needed.

### 3. Forward changes that are not convertible

Each of these changes the forward pass in a way no parameter rescaling reproduces, so the affected exponents are not
converted. Where the changed forward equals the source's exactly at L = 1, the answer's n exponent (its rule at L = 1)
is exactly comparable, and only its L exponent is not (`{L}`).

- **`ProbeHyper`, transport relaxed by 1/L (R2, R3).** Both use X ← X + (H(X) − X)/L, H(X) = Σ_j res_jk X_j +
  post_k · branch: the transport becomes (1 − 1/L) I + res/L and the write post ⊗ branch / L. No rescaling of
  `mixing.weight` turns `res` into (1 − 1/L) I + res/L (a parameter scale only rescales the Sinkhorn logits). At L = 1 the
  forward is exactly the source's. R3: `{L}` on every cell.
- **`ProbeHyper`, collapse constants (R2).** R2 also multiplies the four collapse weights by fixed unequal positive
  constants (its example: 3/4, 1, 1, 5/4) at every size. A sigmoid output times a constant above 1 cannot be produced by
  any `collapse.weight`, and the change is present at L = 1. R2: `{x}` on every `ProbeHyper` cell.
- **`ProbeHyper`, Sinkhorn ε transferred with depth (R1).** R1's assumption list says the Sinkhorn ε is transferred with
  ε × L fixed (ε ∝ L^-1, so that the per-block leakage composed over L blocks stays bounded); the question fixes it at
  1e-6. At L = 1 it is the source value. R1: `{L}` on every `ProbeHyper` cell. (Read instead as exact, R1's cells would
  have no mark; every `ProbeHyper` verdict would be the same, since R2 and R3 remain unconvertible in L.)
- **`ProbeDepthRead`, keys of the written entries (R2).** R2 stores u_i = L^-1 · mlp output (converted by §1) but
  computes the key of a branch entry as RMSNorm(L u_i), with the source's normaliser ε 1e-12; the source normalises u_i.
  The two are equal when L = 1, and would be equal for every L if the normaliser ε were 0, but not otherwise. With every
  query at zero (the init), the logits are zero whatever the keys and no gradient except the queries' own passes
  through a key, so R2's init-time values for every non-query parameter (init σ, ε sized by the initial gradient, Table T
  (a) and (b)) describe the canonical network exactly. Training-time values (η, λ, β, query ε, Table T (c)) are `{L}`
  for rows that exist at L = 1 (`tok`, `blocks.0.*`, `blocks.*.mlp.b`, `query`, `out`, and the matching tensors) and `{x}`
  for rows that exist only at L ≥ 2 (`blocks.i.query`, i ≥ 1; `blocks.i.mlp.a`, i ≥ 1; the block-i ≥ 1 tensors).
  `blocks.0.query` is exact: its softmax has one entry in both forwards.

Consequences: in `ProbeHyper` every L exponent is not comparable and R2's cells are informational, so the network is
compared on the n exponents of R1 and R3. In `ProbeResidual` every cell of every answer is exact. In `ProbeDepthRead`
R1 and R3 are exact on every cell; R2 is exact, n-comparable or informational as listed above.

### 4. Equivalent notations unified

Exponent pairs (a, b) → n^a L^b; `n^(-1/2)` → `n^-1/2`. Init `1` on `tok.weight` (random N(0, 1)) → `1` (order-one
entries). Queries: "0", "Exactly zero", "0 exactly" → `0`. "Irrelevant" / "irrelevant" (the block-0 query) → `irrelevant`.
"(β1, β2) = (0.9, 0.95) throughout", "All optimizer momentum coefficients stay fixed", "All β's stay fixed",
"Momentum is 0.9 throughout", and a `1` in a β column → `1`. SGD ε given as `-`, "irrelevant for every row" or
"SGD has no ε" → `N/A`; SGD 1 − β2 → `N/A`. A k or K factor written outside an exponent pair is multiplied in.
"1 in powers, subject to the mixing qualification" → `1 (qualified)`.

## DIFF list (classified, not judged)

`ProbeResidual`: every cell of Tables 1, 2 and T agrees across all three answers (all exact). Item 1 is a scope
difference that makes every L exponent of `ProbeHyper` not comparable; items 2 to 8 are the 48 DIFF cells.

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | `ProbeHyper`, every cell's L exponent (scope, no DIFF cell) | source forward; Sinkhorn ε transferred with ε × L fixed (ε ∝ L^-1) | X ← X + (H(X) − X)/L, and fixed unequal collapse constants | X ← X + (H(X) − X)/L | Scope: three different depth behaviours of the network for L > 1. All three say the fixed Sinkhorn ε makes the transport leak with depth. R2 and R3: the returned column sum is s/(s + 10^-6) with s ≤ 4, so each block's transport shrinks the copies by a factor at most 4/(4 + 10^-6) and the common stream can decay exponentially in L; R3 says its Hyper tables do not apply if the transport must stay exactly `res`. R2 adds the collapse constants so that the loss has different sensitivities to the four copies (it says a learned mixing update needs this symmetry breaking). R1: its assumption list bounds a block's retention of identical copies between 1 − ε/(m + ε) and 4/(4 + ε) (m the pre-final column-sum floor) and says the loss over L blocks stays small only if L ε does. |
| 2 | `ProbeHyper` Table 1 `blocks.*.mixing.weight` ε (1 cell, DIFF-n) | n^-1/2 (L^-1) | n^-1/2 L^-1 {x} | n^-1 (L^-1) | Substantive: the size of the mixing-logit gradient at init, when the copies start identical, through the finite-ε Sinkhorn. R3: equal copies and a nearly symmetric collapse cancel the leading common-mode gradient; at the uniform matrix only a column-contrast direction has a nonzero column-sum derivative (through the positive ε), giving n^-1/L for generic contrasts, with an extremely small prefactor; with exact column normalisation the first block's mixing gradient would be zero. R2: the mixer has the gates' block gradient scale n^-1/2/L given its unequal collapse constants and the positive ε (each column normalisation passes a zero-sum column perturbation with a derivative ∝ ε); with the source's symmetric collapse a learned mixing update needs another source of symmetry breaking. R1 gives no per-row reason; its assumption list reads the mixing's parameters as reaching the copies' consensus only through the column and row sums' defects, and a coefficient's gradient with the output gradient independent of the multiplied vector at init. η, init σ and λ of the row agree in n. |
| 3 | `ProbeHyper` Table T init gradient of [t2] `res` and [t3] `post` (2 cells, DIFF-n) | 1 and L^-1 | n^-1/2 L^-1 both {x} | n^-1/2 L^-1 both | Substantive (the init gradient of the Sinkhorn output and of the write gate). R3: ∂ℓ/∂res_jk = ⟨X_j, d_k⟩/L with d_k the output-copy adjoint, a width-n projection against the independent readout (square-root cancellation at init); the write-gate gradient is the projection of a copy adjoint onto the branch. R2: a scalar gate gradient is a dot product of a width-n feature with a random readout-derived adjoint, n^-1/2 at collapse and n^-1/2/L inside a block. R1 gives no reason for these tensors; its assumption list reads coefficient gradients (mix weights, mixing and write entries) as independent of the multiplied vector at init and fully aligned in training, and reads gradients and changes from the second step on at the training scale. All other `ProbeHyper` tensor cells agree in n. |
| 4 | `ProbeDepthRead` depth and prefix factors of the MLPs and readout: `blocks.i.mlp.a` (i ≥ 1) σ, η, λ (Tables 1, 2); `blocks.0.mlp.a` SGD η, λ; `blocks.*.mlp.b` and `out.weight` σ, η, λ (Tables 1, 2) (20 cells) | default inits, no depth or prefix factor: a, b σ n^-1/2, Adam η n^-1, λ n, SGD η 1, λ 1; out σ n^-1, η n^-1, λ n | b: σ L^-1 n^-1/2, Adam η L^-1 n^-1, λ L n, SGD η L^-1, λ L; block-i a: σ k n^-1/2, Adam η k n^-1, λ k^-1 n, SGD η k² L, λ k^-2 L^-1; out: σ K n^-1, Adam η K n^-1, λ K^-1 n, SGD η K² n^-1, λ K^-2 n | as R2 | Substantive (how the uniform depth read scales at init and how the writes add over depth). R2: with zero queries and the default inits the read averages the entries; S_{k+1} = S_k (1 + c/k²) (c the MLP's second-moment gain), so the read and the late writes have RMS of order 1/k; it writes each branch with 1/L and compensates the read by k (block i) and K (readout), so that k h_k = u_0 + L^-1 Σ v_s is order one and the scaled writes can change it coherently by order one. R3: the same recurrence Q_{m+1} = Q_m (1 + 1/(18 m²)) under the default inits (block read and fresh output Θ(1/m), final read Θ(1/(L + 1))), and says a 1/√m estimate for the reads misses the shrinking writes; its factors give S_{m+1} = S_m + B_m(S_m)/L exactly, a residual stream. R1: its assumption list reads the entries a depth read mixes as pairwise uncorrelated at init, an entry's init gradient by the recursion H_s² = A² + Σ_{l>s} share_l² H_l² over later reads, the pushed entries as sitting below the first entry on some ray, and every key's normalising second moment as at least its ε; its Table T gives L^-1/2 for the reads. Every n exponent agrees. |
| 5 | `ProbeDepthRead` Table 1 ε of `tok.weight`, `blocks.0.mlp.a`, `blocks.i.mlp.a` (i ≥ 1), `blocks.*.mlp.b`, `blocks.i.query` (i ≥ 1), `query`, `out.weight` (7 cells) | n^-1 L^-1; n^-1 L^-3/2; n^-1 L^-3/2; n^-1 L^-3/2; n^-1/2 L^-3/2; n^-1/2 L^-1/2; L^-1/2 | n^-1; n^-1 L^-1; k^-1 n^-1 L^-1; n^-1; n^-1/2 L^-1 {x}; n^-1/2 {L}; K^-1 | n^-1; n^-1 L^-1; k^-1 n^-1 L^-1; n^-1; n^-1/2 L^-1; n^-1/2; K^-1 | Substantive (the initial gradient sizes in the depth-read network: all three size ε at the gradient). R2 and R3 size ε at the initial entry gradient; for a query, R3: ∇_q ℓ = (1/m) Σ_s k_s dᵀ(v_s − v̄), an order-n^-1/2 contrast against the independent readout, with the branch factor L^-1 inside a block; R2: the embedding term is of order n^-1/2/L in an internal read and n^-1/2 in the final read. R1 gives no per-row reason (see item 4 for its depth-read assumptions). Every n exponent agrees; the cells differ in L, k or K. |
| 6 | `ProbeDepthRead` `blocks.0.query` η, ε, λ (Table 1) and η, λ (Table 2) (5 cells) | η n^-1, ε n^-1/2 L^-3/2, λ n; SGD η n^-1, λ n | irrelevant | irrelevant | Substantive / extraction: R2 and R3 say block 0's softmax has a single entry, so its query's gradient is identically zero at every step. R1 gives one row per block parameter, written for block 0 (the only block at the reference L = 1), with no index distinction; it is read here as the rule for every block index, so R1's values stand in both query rows. Init σ (0) agrees. |
| 7 | `ProbeDepthRead` Table 2 `blocks.i.query` (i ≥ 1) η, λ (2 cells, DIFF-2) | η n^-1, λ n | η L n^-1, λ n L^-1 {x} | η L n^-1, λ n L^-1 | Substantive (SGD rate of an internal query). R3: a trained scalar gate inside a block can have entry gradient 1/L, so its rate is L/n; R2: internal scalar-score gradients after alignment are of order 1/L. R1 gives no reason; its assumption list sizes a step linear in the gradient by the run's largest gradient. Table 1 η and λ agree. |
| 8 | `ProbeDepthRead` Table T: [t2] block 0 (a), (b); [t2] block i ≥ 1 (a), (b), (c); [t3] entry (a), (c); [t3] concat block i ≥ 1 (a); [t4] (a), (b), (c) (11 cells) | [t2] (a) L^-1/2, (b) n^-1, (c) 1; [t3] entry (a) L^-1/2, (c) 1; concat (a) 1; [t4] (a) L^-1/2, (b) n^-1, (c) 1 | [t2] (a) k^-1, (b) k n^-1 L^-1, (c) k^-1 (block 0: 1, n^-1 L^-1, 1); [t3] entry (a) L^-1, (c) L^-1; concat (a) √((1 + k L^-2)/(k + 1)); [t4] (a) K^-1, (b) K n^-1, (c) K^-1 | as R2 (no concat value) | Substantive. Each answer evaluates the tensors under its own Table 1 rules, which differ (item 4: R1 writes entries with the default init, R2 and R3 with 1/L). Separately, R2 and R3 state the init values under the default MLP inits (R1's setting): RMS of order 1/k for a block's read (R3: Θ(1/m)) and Θ(1/(L + 1)) for the final read, where R1 gives L^-1/2. The [t3] entry's init gradient (n^-1), [t1] and the block-0 concatenation agree. |

Qualifications stated next to the tables (not cells, not compared):

- SGD and the scalar gates / queries (R2, R3): at the tabled constant rates the first SGD step changes a gate or query
  score by order n^-1/2 (their gradients start at the size of a projection against the independent readout and grow
  once the readout learns); a rate raised by √n for the first step would overshoot later. Both say an order-one first
  step for every gate and query is incompatible with constant rates. R3 notes the readout's query already shows this at
  fixed depth. R1's assumption list sizes an SGD step by the run's largest gradient.
- ε in groups whose gradient grows in training (R2, R3): sized at the initial gradient; R2 says the scalar-score
  gradients can grow by √n as the readout and features align, which Adam absorbs at the same rate; R3 says smaller ε
  floors give the same maximal-update powers, so no ε exponent is uniquely necessary. R1's assumption list says an ε sized
  below the trained gradient falls relative to it along n.
- `ProbeHyper` mixing under SGD (R3): L n^-1 is a stable conditional choice without a non-degeneracy guarantee; in the
  symmetric n → ∞ limit the copies, gates and collapse adjoints stay equal and the mixing-logit derivative at the uniform
  matrix is zero. R2: with the source's symmetric collapse the n → ∞ SGD dynamics keep the identical copies and
  vanishing gate logits symmetric. R2 and R3: the mixing gradient through column-sum changes may be too small to resolve
  in floating point.
- `ProbeDepthRead`: R2 and R3 say the internal queries are inactive at the reference L = 1, so their constants cannot be
  tuned there (R2: sharing the readout query's constants is one choice the gradient scaling does not determine). R3: a
  configuration tuned at L = 1 gives no observation of a live block query.
- Decay (R2, R3): λ ∝ 1/η keeps the per-step decay fraction; stability alone does not fix λ; zero decay stays zero.
- `ProbeResidual` (R3): the stream's per-step change includes the embedding's; one branch's contribution is O(1/L).
- Assumption lists. All three assume independent centred init tensors (the readout independent of the embedding),
  updates aligned with the inputs and backward signals that produced them, no systematic cancellation across the batch,
  zero initial optimizer state and a fixed number of steps; the four Hyper copies start identical. R2 and R3 add: real
  arithmetic with the fixed positive Sinkhorn ε; trained branch changes adding coherently over depth; the readout
  adjoint aligning with features after training (giving the later gate and query gradient sizes); bounded gate and
  query scores (attention weights O(1/k)); R3 keeps the key normaliser's positive floor (small entries can have small
  keys) and uses the embedding key for the query estimates. R1 adds: backward products of random init matrices of CLT
  size over fan-out at init and in training; summed backward contributions neither cancelling nor adding coherently
  beyond a constant; uniformly distributed token ids and dense gradient support; norm second moments above their ε at
  init and in training and a bounded radial share of the norm gradient; bounded Sinkhorn logits; the copies read as
  identical at every step, the mixing independent of the writes, and the copies' disagreement bounded by one block's
  write; the entries a depth read mixes pairwise uncorrelated at init; coefficient gradients independent at init and
  aligned in training; gradients and changes read from the second step on at the training scale; an SGD step sized by
  the run's largest gradient; each block's map within a constant over L of the identity; and an n^-1 readout init being
  maximal only while the readout's coherence with its input's change stays bounded away from zero (assumed for generic
  constants).

## AGREE counts

Rows per quantity: `ProbeResidual` 4, `ProbeHyper` 8, `ProbeDepthRead` 8 (Tables 1 and 2); Table T 2, 5 and 7 tagged-tensor rows. Verdict categories as defined under Canonical gauge and conventions.

| network | table | quantity | rows | AGREE | AGREE-2 | DIFF | DIFF-2 | AGREE-n | DIFF-n | n/c |
|---|---|---|---|---|---|---|---|---|---|---|
| ProbeResidual | 1 (AdamW) | init σ | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeResidual | 1 (AdamW) | μ | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeResidual | 1 (AdamW) | η | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeResidual | 1 (AdamW) | ε | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeResidual | 1 (AdamW) | λ | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeResidual | 1 (AdamW) | 1−β1 | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeResidual | 1 (AdamW) | 1−β2 | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeResidual | 2 (SGD) | init σ | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeResidual | 2 (SGD) | μ | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeResidual | 2 (SGD) | η | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeResidual | 2 (SGD) | ε | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeResidual | 2 (SGD) | λ | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeResidual | 2 (SGD) | 1−β (momentum) | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeResidual | 2 (SGD) | 1−β2 | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeResidual | T (tensors) | init RMS | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeResidual | T (tensors) | init grad RMS | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeResidual | T (tensors) | per-step change RMS | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeHyper | 1 (AdamW) | init σ | 8 | 0 | 0 | 0 | 0 | 8 | 0 | 0 |
| ProbeHyper | 1 (AdamW) | μ | 8 | 0 | 0 | 0 | 0 | 8 | 0 | 0 |
| ProbeHyper | 1 (AdamW) | η | 8 | 0 | 0 | 0 | 0 | 8 | 0 | 0 |
| ProbeHyper | 1 (AdamW) | ε | 8 | 0 | 0 | 0 | 0 | 7 | 1 | 0 |
| ProbeHyper | 1 (AdamW) | λ | 8 | 0 | 0 | 0 | 0 | 8 | 0 | 0 |
| ProbeHyper | 1 (AdamW) | 1−β1 | 8 | 0 | 0 | 0 | 0 | 8 | 0 | 0 |
| ProbeHyper | 1 (AdamW) | 1−β2 | 8 | 0 | 0 | 0 | 0 | 8 | 0 | 0 |
| ProbeHyper | 2 (SGD) | init σ | 8 | 0 | 0 | 0 | 0 | 8 | 0 | 0 |
| ProbeHyper | 2 (SGD) | μ | 8 | 0 | 0 | 0 | 0 | 8 | 0 | 0 |
| ProbeHyper | 2 (SGD) | η | 8 | 0 | 0 | 0 | 0 | 8 | 0 | 0 |
| ProbeHyper | 2 (SGD) | ε | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeHyper | 2 (SGD) | λ | 8 | 0 | 0 | 0 | 0 | 8 | 0 | 0 |
| ProbeHyper | 2 (SGD) | 1−β (momentum) | 8 | 0 | 0 | 0 | 0 | 8 | 0 | 0 |
| ProbeHyper | 2 (SGD) | 1−β2 | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeHyper | T (tensors) | init RMS | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 0 |
| ProbeHyper | T (tensors) | init grad RMS | 5 | 0 | 0 | 0 | 0 | 3 | 2 | 0 |
| ProbeHyper | T (tensors) | per-step change RMS | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 0 |
| ProbeDepthRead | 1 (AdamW) | init σ | 8 | 5 | 0 | 3 | 0 | 0 | 0 | 0 |
| ProbeDepthRead | 1 (AdamW) | μ | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeDepthRead | 1 (AdamW) | η | 8 | 3 | 1 | 3 | 1 | 0 | 0 | 0 |
| ProbeDepthRead | 1 (AdamW) | ε | 8 | 0 | 0 | 7 | 1 | 0 | 0 | 0 |
| ProbeDepthRead | 1 (AdamW) | λ | 8 | 3 | 1 | 3 | 1 | 0 | 0 | 0 |
| ProbeDepthRead | 1 (AdamW) | 1−β1 | 8 | 6 | 2 | 0 | 0 | 0 | 0 | 0 |
| ProbeDepthRead | 1 (AdamW) | 1−β2 | 8 | 6 | 2 | 0 | 0 | 0 | 0 | 0 |
| ProbeDepthRead | 2 (SGD) | init σ | 8 | 5 | 0 | 3 | 0 | 0 | 0 | 0 |
| ProbeDepthRead | 2 (SGD) | μ | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeDepthRead | 2 (SGD) | η | 8 | 2 | 0 | 4 | 2 | 0 | 0 | 0 |
| ProbeDepthRead | 2 (SGD) | ε | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeDepthRead | 2 (SGD) | λ | 8 | 2 | 0 | 4 | 2 | 0 | 0 | 0 |
| ProbeDepthRead | 2 (SGD) | 1−β (momentum) | 8 | 6 | 2 | 0 | 0 | 0 | 0 | 0 |
| ProbeDepthRead | 2 (SGD) | 1−β2 | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeDepthRead | T (tensors) | init RMS | 7 | 1 | 1 | 4 | 1 | 0 | 0 | 0 |
| ProbeDepthRead | T (tensors) | init grad RMS | 7 | 2 | 2 | 3 | 0 | 0 | 0 | 0 |
| ProbeDepthRead | T (tensors) | per-step change RMS | 7 | 2 | 0 | 2 | 1 | 1 | 0 | 1 |

| network | table | cells | AGREE | AGREE-2 | DIFF | DIFF-2 | AGREE-n | DIFF-n | n/c |
|---|---|---|---|---|---|---|---|---|---|
| ProbeResidual | 1 (AdamW) | 28 | 28 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeResidual | 2 (SGD) | 28 | 28 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeResidual | T (tensors) | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 |
| ProbeHyper | 1 (AdamW) | 56 | 0 | 0 | 0 | 0 | 55 | 1 | 0 |
| ProbeHyper | 2 (SGD) | 56 | 16 | 0 | 0 | 0 | 40 | 0 | 0 |
| ProbeHyper | T (tensors) | 15 | 0 | 0 | 0 | 0 | 13 | 2 | 0 |
| ProbeDepthRead | 1 (AdamW) | 56 | 31 | 6 | 16 | 3 | 0 | 0 | 0 |
| ProbeDepthRead | 2 (SGD) | 56 | 39 | 2 | 11 | 4 | 0 | 0 | 0 |
| ProbeDepthRead | T (tensors) | 21 | 5 | 3 | 9 | 2 | 1 | 0 | 1 |
| all | | 322 | 153 | 11 | 36 | 9 | 109 | 3 | 1 |

## Raw DIFF cells

| network | table | parameter / tag | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|---|
| ProbeHyper | 1 (AdamW) | `blocks.*.mixing.weight` | ε | L^-1 n^-1/2 {L} | L^-1 n^-1/2 {x} | L^-1 n^-1 {L} | DIFF-n |
| ProbeHyper | T (tensors) | [t2] | init grad RMS | 1 {L} | L^-1 n^-1/2 {x} | L^-1 n^-1/2 {L} | DIFF-n |
| ProbeHyper | T (tensors) | [t3] | init grad RMS | L^-1 {L} | L^-1 n^-1/2 {x} | L^-1 n^-1/2 {L} | DIFF-n |
| ProbeDepthRead | 1 (AdamW) | `tok.weight` | ε | L^-1 n^-1 | n^-1 | n^-1 | DIFF |
| ProbeDepthRead | 1 (AdamW) | `blocks.0.query` | η | n^-1 | irrelevant | irrelevant | DIFF |
| ProbeDepthRead | 1 (AdamW) | `blocks.0.query` | ε | L^-3/2 n^-1/2 | irrelevant | irrelevant | DIFF |
| ProbeDepthRead | 1 (AdamW) | `blocks.0.query` | λ | n | irrelevant | irrelevant | DIFF |
| ProbeDepthRead | 2 (SGD) | `blocks.0.query` | η | n^-1 | irrelevant | irrelevant | DIFF |
| ProbeDepthRead | 2 (SGD) | `blocks.0.query` | λ | n | irrelevant | irrelevant | DIFF |
| ProbeDepthRead | 1 (AdamW) | `blocks.i.query (i ≥ 1)` | ε | L^-3/2 n^-1/2 | L^-1 n^-1/2 {x} | L^-1 n^-1/2 | DIFF-2 |
| ProbeDepthRead | 2 (SGD) | `blocks.i.query (i ≥ 1)` | η | n^-1 | L n^-1 {x} | L n^-1 | DIFF-2 |
| ProbeDepthRead | 2 (SGD) | `blocks.i.query (i ≥ 1)` | λ | n | L^-1 n {x} | L^-1 n | DIFF-2 |
| ProbeDepthRead | 1 (AdamW) | `blocks.0.mlp.a.weight` | ε | L^-3/2 n^-1 | L^-1 n^-1 | L^-1 n^-1 | DIFF |
| ProbeDepthRead | 2 (SGD) | `blocks.0.mlp.a.weight` | η | 1 | L {L} | L | DIFF |
| ProbeDepthRead | 2 (SGD) | `blocks.0.mlp.a.weight` | λ | 1 | L^-1 {L} | L^-1 | DIFF |
| ProbeDepthRead | 1 (AdamW) | `blocks.i.mlp.a.weight (i ≥ 1)` | init σ | n^-1/2 | k n^-1/2 | k n^-1/2 | DIFF |
| ProbeDepthRead | 1 (AdamW) | `blocks.i.mlp.a.weight (i ≥ 1)` | η | n^-1 | k n^-1 {x} | k n^-1 | DIFF-2 |
| ProbeDepthRead | 1 (AdamW) | `blocks.i.mlp.a.weight (i ≥ 1)` | ε | L^-3/2 n^-1 | k^-1 L^-1 n^-1 | k^-1 L^-1 n^-1 | DIFF |
| ProbeDepthRead | 1 (AdamW) | `blocks.i.mlp.a.weight (i ≥ 1)` | λ | n | k^-1 n {x} | k^-1 n | DIFF-2 |
| ProbeDepthRead | 2 (SGD) | `blocks.i.mlp.a.weight (i ≥ 1)` | init σ | n^-1/2 | k n^-1/2 | k n^-1/2 | DIFF |
| ProbeDepthRead | 2 (SGD) | `blocks.i.mlp.a.weight (i ≥ 1)` | η | 1 | k^2 L {x} | k^2 L | DIFF-2 |
| ProbeDepthRead | 2 (SGD) | `blocks.i.mlp.a.weight (i ≥ 1)` | λ | 1 | k^-2 L^-1 {x} | k^-2 L^-1 | DIFF-2 |
| ProbeDepthRead | 1 (AdamW) | `blocks.*.mlp.b.weight` | init σ | n^-1/2 | L^-1 n^-1/2 | L^-1 n^-1/2 | DIFF |
| ProbeDepthRead | 1 (AdamW) | `blocks.*.mlp.b.weight` | η | n^-1 | L^-1 n^-1 {L} | L^-1 n^-1 | DIFF |
| ProbeDepthRead | 1 (AdamW) | `blocks.*.mlp.b.weight` | ε | L^-3/2 n^-1 | n^-1 | n^-1 | DIFF |
| ProbeDepthRead | 1 (AdamW) | `blocks.*.mlp.b.weight` | λ | n | L n {L} | L n | DIFF |
| ProbeDepthRead | 2 (SGD) | `blocks.*.mlp.b.weight` | init σ | n^-1/2 | L^-1 n^-1/2 | L^-1 n^-1/2 | DIFF |
| ProbeDepthRead | 2 (SGD) | `blocks.*.mlp.b.weight` | η | 1 | L^-1 {L} | L^-1 | DIFF |
| ProbeDepthRead | 2 (SGD) | `blocks.*.mlp.b.weight` | λ | 1 | L {L} | L | DIFF |
| ProbeDepthRead | 1 (AdamW) | `query` | ε | L^-1/2 n^-1/2 | n^-1/2 {L} | n^-1/2 | DIFF |
| ProbeDepthRead | 1 (AdamW) | `out.weight` | init σ | n^-1 | K n^-1 | K n^-1 | DIFF |
| ProbeDepthRead | 1 (AdamW) | `out.weight` | η | n^-1 | K n^-1 {L} | K n^-1 | DIFF |
| ProbeDepthRead | 1 (AdamW) | `out.weight` | ε | L^-1/2 | K^-1 | K^-1 | DIFF |
| ProbeDepthRead | 1 (AdamW) | `out.weight` | λ | n | K^-1 n {L} | K^-1 n | DIFF |
| ProbeDepthRead | 2 (SGD) | `out.weight` | init σ | n^-1 | K n^-1 | K n^-1 | DIFF |
| ProbeDepthRead | 2 (SGD) | `out.weight` | η | n^-1 | K^2 n^-1 {L} | K^2 n^-1 | DIFF |
| ProbeDepthRead | 2 (SGD) | `out.weight` | λ | n | K^-2 n {L} | K^-2 n | DIFF |
| ProbeDepthRead | T (tensors) | [t2] block 0 | init RMS | L^-1/2 | 1 | 1 | DIFF |
| ProbeDepthRead | T (tensors) | [t2] block 0 | init grad RMS | n^-1 | L^-1 n^-1 | L^-1 n^-1 | DIFF |
| ProbeDepthRead | T (tensors) | [t2] block i ≥ 1 | init RMS | L^-1/2 | k^-1 | k^-1 | DIFF |
| ProbeDepthRead | T (tensors) | [t2] block i ≥ 1 | init grad RMS | n^-1 | k L^-1 n^-1 | k L^-1 n^-1 | DIFF |
| ProbeDepthRead | T (tensors) | [t2] block i ≥ 1 | per-step change RMS | 1 | k^-1 {x} | k^-1 | DIFF-2 |
| ProbeDepthRead | T (tensors) | [t3] entry | init RMS | L^-1/2 | L^-1 | L^-1 | DIFF |
| ProbeDepthRead | T (tensors) | [t3] entry | per-step change RMS | 1 | L^-1 {L} | L^-1 | DIFF |
| ProbeDepthRead | T (tensors) | [t3] concat, block i ≥ 1 | init RMS | 1 | √((1 + k L^-2)/(k + 1)) | — | DIFF-2 |
| ProbeDepthRead | T (tensors) | [t4] | init RMS | L^-1/2 | K^-1 | K^-1 | DIFF |
| ProbeDepthRead | T (tensors) | [t4] | init grad RMS | n^-1 | K n^-1 | K n^-1 | DIFF |
| ProbeDepthRead | T (tensors) | [t4] | per-step change RMS | 1 | K^-1 {L} | K^-1 | DIFF |

## Full canonical cell tables

### ProbeResidual

#### ProbeResidual, Table 1 (AdamW)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | η | 1 | 1 | 1 | AGREE |
| `tok.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | λ | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.a.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp.a.weight` | μ | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.a.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mlp.a.weight` | ε | L^-1 n^-1 | L^-1 n^-1 | L^-1 n^-1 | AGREE |
| `blocks.*.mlp.a.weight` | λ | n | n | n | AGREE |
| `blocks.*.mlp.a.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.a.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.b.weight` | init σ | L^-1 n^-1/2 | L^-1 n^-1/2 | L^-1 n^-1/2 | AGREE |
| `blocks.*.mlp.b.weight` | μ | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.b.weight` | η | L^-1 n^-1 | L^-1 n^-1 | L^-1 n^-1 | AGREE |
| `blocks.*.mlp.b.weight` | ε | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mlp.b.weight` | λ | L n | L n | L n | AGREE |
| `blocks.*.mlp.b.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.b.weight` | 1−β2 | 1 | 1 | 1 | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | 1 | 1 | 1 | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β1 | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | 1 | 1 | 1 | AGREE |

#### ProbeResidual, Table 2 (SGD with heavy-ball momentum)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | η | n | n | n | AGREE |
| `tok.weight` | ε | N/A | N/A | N/A | AGREE |
| `tok.weight` | λ | n^-1 | n^-1 | n^-1 | AGREE |
| `tok.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `tok.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.a.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp.a.weight` | μ | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.a.weight` | η | L | L | L | AGREE |
| `blocks.*.mlp.a.weight` | ε | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.a.weight` | λ | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.mlp.a.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.a.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.b.weight` | init σ | L^-1 n^-1/2 | L^-1 n^-1/2 | L^-1 n^-1/2 | AGREE |
| `blocks.*.mlp.b.weight` | μ | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.b.weight` | η | L^-1 | L^-1 | L^-1 | AGREE |
| `blocks.*.mlp.b.weight` | ε | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.b.weight` | λ | L | L | L | AGREE |
| `blocks.*.mlp.b.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.b.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `out.weight` | init σ | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | ε | N/A | N/A | N/A | AGREE |
| `out.weight` | λ | n | n | n | AGREE |
| `out.weight` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `out.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

#### ProbeResidual, Table T (tagged tensors, Table 1 rules)

| tag | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `x = self.tok(idx)` | init RMS | 1 | 1 | 1 | AGREE |
| [t1] | `x = self.tok(idx)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `x = self.tok(idx)` | per-step change RMS | 1 | 1 | 1 | AGREE |
| [t2] | `x + self.mlp(x) (the stream after a block)` | init RMS | 1 | 1 | 1 | AGREE |
| [t2] | `x + self.mlp(x) (the stream after a block)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t2] | `x + self.mlp(x) (the stream after a block)` | per-step change RMS | 1 | 1 | 1 | AGREE |

### ProbeHyper

#### ProbeHyper, Table 1 (AdamW)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `tok.weight` | μ | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `tok.weight` | η | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `tok.weight` | ε | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| `tok.weight` | λ | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `tok.weight` | 1−β1 | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `tok.weight` | 1−β2 | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.read.weight` | init σ | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| `blocks.*.read.weight` | μ | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.read.weight` | η | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| `blocks.*.read.weight` | ε | L^-1 n^-1/2 {L} | L^-1 n^-1/2 {x} | L^-1 n^-1/2 {L} | AGREE-n |
| `blocks.*.read.weight` | λ | n {L} | n {x} | n {L} | AGREE-n |
| `blocks.*.read.weight` | 1−β1 | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.read.weight` | 1−β2 | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.write.weight` | init σ | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| `blocks.*.write.weight` | μ | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.write.weight` | η | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| `blocks.*.write.weight` | ε | L^-1 n^-1/2 {L} | L^-1 n^-1/2 {x} | L^-1 n^-1/2 {L} | AGREE-n |
| `blocks.*.write.weight` | λ | n {L} | n {x} | n {L} | AGREE-n |
| `blocks.*.write.weight` | 1−β1 | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.write.weight` | 1−β2 | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.mixing.weight` | init σ | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| `blocks.*.mixing.weight` | μ | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.mixing.weight` | η | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| `blocks.*.mixing.weight` | ε | L^-1 n^-1/2 {L} | L^-1 n^-1/2 {x} | L^-1 n^-1 {L} | DIFF-n |
| `blocks.*.mixing.weight` | λ | n {L} | n {x} | n {L} | AGREE-n |
| `blocks.*.mixing.weight` | 1−β1 | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.mixing.weight` | 1−β2 | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.mlp.a.weight` | init σ | n^-1/2 {L} | n^-1/2 {x} | n^-1/2 {L} | AGREE-n |
| `blocks.*.mlp.a.weight` | μ | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.mlp.a.weight` | η | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| `blocks.*.mlp.a.weight` | ε | L^-1 n^-1 {L} | L^-1 n^-1 {x} | L^-1 n^-1 {L} | AGREE-n |
| `blocks.*.mlp.a.weight` | λ | n {L} | n {x} | n {L} | AGREE-n |
| `blocks.*.mlp.a.weight` | 1−β1 | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.mlp.a.weight` | 1−β2 | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.mlp.b.weight` | init σ | L^-1 n^-1/2 {L} | L^-1 n^-1/2 {x} | L^-1 n^-1/2 {L} | AGREE-n |
| `blocks.*.mlp.b.weight` | μ | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.mlp.b.weight` | η | L^-1 n^-1 {L} | L^-1 n^-1 {x} | L^-1 n^-1 {L} | AGREE-n |
| `blocks.*.mlp.b.weight` | ε | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| `blocks.*.mlp.b.weight` | λ | L n {L} | L n {x} | L n {L} | AGREE-n |
| `blocks.*.mlp.b.weight` | 1−β1 | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.mlp.b.weight` | 1−β2 | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `collapse.weight` | init σ | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| `collapse.weight` | μ | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `collapse.weight` | η | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| `collapse.weight` | ε | n^-1/2 {L} | n^-1/2 {x} | n^-1/2 {L} | AGREE-n |
| `collapse.weight` | λ | n {L} | n {x} | n {L} | AGREE-n |
| `collapse.weight` | 1−β1 | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `collapse.weight` | 1−β2 | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `out.weight` | init σ | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| `out.weight` | μ | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `out.weight` | η | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| `out.weight` | ε | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `out.weight` | λ | n {L} | n {x} | n {L} | AGREE-n |
| `out.weight` | 1−β1 | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `out.weight` | 1−β2 | 1 {L} | 1 {x} | 1 {L} | AGREE-n |

#### ProbeHyper, Table 2 (SGD with heavy-ball momentum)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `tok.weight` | μ | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `tok.weight` | η | n {L} | n {x} | n {L} | AGREE-n |
| `tok.weight` | ε | N/A | N/A | N/A | AGREE |
| `tok.weight` | λ | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| `tok.weight` | 1−β (momentum) | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `tok.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `blocks.*.read.weight` | init σ | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| `blocks.*.read.weight` | μ | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.read.weight` | η | L n^-1 {L} | L n^-1 {x} | L n^-1 {L} | AGREE-n |
| `blocks.*.read.weight` | ε | N/A | N/A | N/A | AGREE |
| `blocks.*.read.weight` | λ | L^-1 n {L} | L^-1 n {x} | L^-1 n {L} | AGREE-n |
| `blocks.*.read.weight` | 1−β (momentum) | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.read.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `blocks.*.write.weight` | init σ | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| `blocks.*.write.weight` | μ | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.write.weight` | η | L n^-1 {L} | L n^-1 {x} | L n^-1 {L} | AGREE-n |
| `blocks.*.write.weight` | ε | N/A | N/A | N/A | AGREE |
| `blocks.*.write.weight` | λ | L^-1 n {L} | L^-1 n {x} | L^-1 n {L} | AGREE-n |
| `blocks.*.write.weight` | 1−β (momentum) | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.write.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `blocks.*.mixing.weight` | init σ | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| `blocks.*.mixing.weight` | μ | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.mixing.weight` | η | L n^-1 {L} | L n^-1 {x} | L n^-1 {L} | AGREE-n |
| `blocks.*.mixing.weight` | ε | N/A | N/A | N/A | AGREE |
| `blocks.*.mixing.weight` | λ | L^-1 n {L} | L^-1 n {x} | L^-1 n {L} | AGREE-n |
| `blocks.*.mixing.weight` | 1−β (momentum) | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.mixing.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.a.weight` | init σ | n^-1/2 {L} | n^-1/2 {x} | n^-1/2 {L} | AGREE-n |
| `blocks.*.mlp.a.weight` | μ | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.mlp.a.weight` | η | L {L} | L {x} | L {L} | AGREE-n |
| `blocks.*.mlp.a.weight` | ε | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.a.weight` | λ | L^-1 {L} | L^-1 {x} | L^-1 {L} | AGREE-n |
| `blocks.*.mlp.a.weight` | 1−β (momentum) | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.mlp.a.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.b.weight` | init σ | L^-1 n^-1/2 {L} | L^-1 n^-1/2 {x} | L^-1 n^-1/2 {L} | AGREE-n |
| `blocks.*.mlp.b.weight` | μ | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.mlp.b.weight` | η | L^-1 {L} | L^-1 {x} | L^-1 {L} | AGREE-n |
| `blocks.*.mlp.b.weight` | ε | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.b.weight` | λ | L {L} | L {x} | L {L} | AGREE-n |
| `blocks.*.mlp.b.weight` | 1−β (momentum) | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `blocks.*.mlp.b.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `collapse.weight` | init σ | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| `collapse.weight` | μ | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `collapse.weight` | η | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| `collapse.weight` | ε | N/A | N/A | N/A | AGREE |
| `collapse.weight` | λ | n {L} | n {x} | n {L} | AGREE-n |
| `collapse.weight` | 1−β (momentum) | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `collapse.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `out.weight` | init σ | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| `out.weight` | μ | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `out.weight` | η | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| `out.weight` | ε | N/A | N/A | N/A | AGREE |
| `out.weight` | λ | n {L} | n {x} | n {L} | AGREE-n |
| `out.weight` | 1−β (momentum) | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| `out.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

#### ProbeHyper, Table T (tagged tensors, Table 1 rules)

| tag | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `X = self.tok(idx).unsqueeze(2).expand(...)` | init RMS | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| [t1] | `X = self.tok(idx).unsqueeze(2).expand(...)` | init grad RMS | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| [t1] | `X = self.tok(idx).unsqueeze(2).expand(...)` | per-step change RMS | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| [t2] | `res = sinkhorn(...)` | init RMS | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| [t2] | `res = sinkhorn(...)` | init grad RMS | 1 {L} | L^-1 n^-1/2 {x} | L^-1 n^-1/2 {L} | DIFF-n |
| [t2] | `res = sinkhorn(...)` | per-step change RMS | 1 {L} | 1 {x} | 1 (qualified) {L} | AGREE-n |
| [t3] | `post = torch.sigmoid(self.write(z))` | init RMS | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| [t3] | `post = torch.sigmoid(self.write(z))` | init grad RMS | L^-1 {L} | L^-1 n^-1/2 {x} | L^-1 n^-1/2 {L} | DIFF-n |
| [t3] | `post = torch.sigmoid(self.write(z))` | per-step change RMS | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| [t4] | `branch = self.mlp(mix(pre, X))` | init RMS | L^-1 {L} | L^-1 {x} | L^-1 {L} | AGREE-n |
| [t4] | `branch = self.mlp(mix(pre, X))` | init grad RMS | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| [t4] | `branch = self.mlp(mix(pre, X))` | per-step change RMS | L^-1 {L} | L^-1 {x} | L^-1 {L} | AGREE-n |
| [t5] | `hyper_residual(X, res, post, branch) (the copies after a block)` | init RMS | 1 {L} | 1 {x} | 1 {L} | AGREE-n |
| [t5] | `hyper_residual(X, res, post, branch) (the copies after a block)` | init grad RMS | n^-1 {L} | n^-1 {x} | n^-1 {L} | AGREE-n |
| [t5] | `hyper_residual(X, res, post, branch) (the copies after a block)` | per-step change RMS | 1 {L} | 1 {x} | 1 {L} | AGREE-n |

### ProbeDepthRead

#### ProbeDepthRead, Table 1 (AdamW)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | η | 1 | 1 {L} | 1 | AGREE |
| `tok.weight` | ε | L^-1 n^-1 | n^-1 | n^-1 | DIFF |
| `tok.weight` | λ | 1 | 1 {L} | 1 | AGREE |
| `tok.weight` | 1−β1 | 1 | 1 {L} | 1 | AGREE |
| `tok.weight` | 1−β2 | 1 | 1 {L} | 1 | AGREE |
| `blocks.0.query` | init σ | 0 | 0 | 0 | AGREE |
| `blocks.0.query` | μ | 1 | 1 | 1 | AGREE |
| `blocks.0.query` | η | n^-1 | irrelevant | irrelevant | DIFF |
| `blocks.0.query` | ε | L^-3/2 n^-1/2 | irrelevant | irrelevant | DIFF |
| `blocks.0.query` | λ | n | irrelevant | irrelevant | DIFF |
| `blocks.0.query` | 1−β1 | 1 | 1 | 1 | AGREE |
| `blocks.0.query` | 1−β2 | 1 | 1 | 1 | AGREE |
| `blocks.i.query (i ≥ 1)` | init σ | 0 | 0 | 0 | AGREE |
| `blocks.i.query (i ≥ 1)` | μ | 1 | 1 | 1 | AGREE |
| `blocks.i.query (i ≥ 1)` | η | n^-1 | n^-1 {x} | n^-1 | AGREE-2 |
| `blocks.i.query (i ≥ 1)` | ε | L^-3/2 n^-1/2 | L^-1 n^-1/2 {x} | L^-1 n^-1/2 | DIFF-2 |
| `blocks.i.query (i ≥ 1)` | λ | n | n {x} | n | AGREE-2 |
| `blocks.i.query (i ≥ 1)` | 1−β1 | 1 | 1 {x} | 1 | AGREE-2 |
| `blocks.i.query (i ≥ 1)` | 1−β2 | 1 | 1 {x} | 1 | AGREE-2 |
| `blocks.0.mlp.a.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.0.mlp.a.weight` | μ | 1 | 1 | 1 | AGREE |
| `blocks.0.mlp.a.weight` | η | n^-1 | n^-1 {L} | n^-1 | AGREE |
| `blocks.0.mlp.a.weight` | ε | L^-3/2 n^-1 | L^-1 n^-1 | L^-1 n^-1 | DIFF |
| `blocks.0.mlp.a.weight` | λ | n | n {L} | n | AGREE |
| `blocks.0.mlp.a.weight` | 1−β1 | 1 | 1 {L} | 1 | AGREE |
| `blocks.0.mlp.a.weight` | 1−β2 | 1 | 1 {L} | 1 | AGREE |
| `blocks.i.mlp.a.weight (i ≥ 1)` | init σ | n^-1/2 | k n^-1/2 | k n^-1/2 | DIFF |
| `blocks.i.mlp.a.weight (i ≥ 1)` | μ | 1 | 1 | 1 | AGREE |
| `blocks.i.mlp.a.weight (i ≥ 1)` | η | n^-1 | k n^-1 {x} | k n^-1 | DIFF-2 |
| `blocks.i.mlp.a.weight (i ≥ 1)` | ε | L^-3/2 n^-1 | k^-1 L^-1 n^-1 | k^-1 L^-1 n^-1 | DIFF |
| `blocks.i.mlp.a.weight (i ≥ 1)` | λ | n | k^-1 n {x} | k^-1 n | DIFF-2 |
| `blocks.i.mlp.a.weight (i ≥ 1)` | 1−β1 | 1 | 1 {x} | 1 | AGREE-2 |
| `blocks.i.mlp.a.weight (i ≥ 1)` | 1−β2 | 1 | 1 {x} | 1 | AGREE-2 |
| `blocks.*.mlp.b.weight` | init σ | n^-1/2 | L^-1 n^-1/2 | L^-1 n^-1/2 | DIFF |
| `blocks.*.mlp.b.weight` | μ | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.b.weight` | η | n^-1 | L^-1 n^-1 {L} | L^-1 n^-1 | DIFF |
| `blocks.*.mlp.b.weight` | ε | L^-3/2 n^-1 | n^-1 | n^-1 | DIFF |
| `blocks.*.mlp.b.weight` | λ | n | L n {L} | L n | DIFF |
| `blocks.*.mlp.b.weight` | 1−β1 | 1 | 1 {L} | 1 | AGREE |
| `blocks.*.mlp.b.weight` | 1−β2 | 1 | 1 {L} | 1 | AGREE |
| `query` | init σ | 0 | 0 | 0 | AGREE |
| `query` | μ | 1 | 1 | 1 | AGREE |
| `query` | η | n^-1 | n^-1 {L} | n^-1 | AGREE |
| `query` | ε | L^-1/2 n^-1/2 | n^-1/2 {L} | n^-1/2 | DIFF |
| `query` | λ | n | n {L} | n | AGREE |
| `query` | 1−β1 | 1 | 1 {L} | 1 | AGREE |
| `query` | 1−β2 | 1 | 1 {L} | 1 | AGREE |
| `out.weight` | init σ | n^-1 | K n^-1 | K n^-1 | DIFF |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | K n^-1 {L} | K n^-1 | DIFF |
| `out.weight` | ε | L^-1/2 | K^-1 | K^-1 | DIFF |
| `out.weight` | λ | n | K^-1 n {L} | K^-1 n | DIFF |
| `out.weight` | 1−β1 | 1 | 1 {L} | 1 | AGREE |
| `out.weight` | 1−β2 | 1 | 1 {L} | 1 | AGREE |

#### ProbeDepthRead, Table 2 (SGD with heavy-ball momentum)

| parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|
| `tok.weight` | init σ | 1 | 1 | 1 | AGREE |
| `tok.weight` | μ | 1 | 1 | 1 | AGREE |
| `tok.weight` | η | n | n {L} | n | AGREE |
| `tok.weight` | ε | N/A | N/A | N/A | AGREE |
| `tok.weight` | λ | n^-1 | n^-1 {L} | n^-1 | AGREE |
| `tok.weight` | 1−β (momentum) | 1 | 1 {L} | 1 | AGREE |
| `tok.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `blocks.0.query` | init σ | 0 | 0 | 0 | AGREE |
| `blocks.0.query` | μ | 1 | 1 | 1 | AGREE |
| `blocks.0.query` | η | n^-1 | irrelevant | irrelevant | DIFF |
| `blocks.0.query` | ε | N/A | N/A | N/A | AGREE |
| `blocks.0.query` | λ | n | irrelevant | irrelevant | DIFF |
| `blocks.0.query` | 1−β (momentum) | 1 | 1 | 1 | AGREE |
| `blocks.0.query` | 1−β2 | N/A | N/A | N/A | AGREE |
| `blocks.i.query (i ≥ 1)` | init σ | 0 | 0 | 0 | AGREE |
| `blocks.i.query (i ≥ 1)` | μ | 1 | 1 | 1 | AGREE |
| `blocks.i.query (i ≥ 1)` | η | n^-1 | L n^-1 {x} | L n^-1 | DIFF-2 |
| `blocks.i.query (i ≥ 1)` | ε | N/A | N/A | N/A | AGREE |
| `blocks.i.query (i ≥ 1)` | λ | n | L^-1 n {x} | L^-1 n | DIFF-2 |
| `blocks.i.query (i ≥ 1)` | 1−β (momentum) | 1 | 1 {x} | 1 | AGREE-2 |
| `blocks.i.query (i ≥ 1)` | 1−β2 | N/A | N/A | N/A | AGREE |
| `blocks.0.mlp.a.weight` | init σ | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.0.mlp.a.weight` | μ | 1 | 1 | 1 | AGREE |
| `blocks.0.mlp.a.weight` | η | 1 | L {L} | L | DIFF |
| `blocks.0.mlp.a.weight` | ε | N/A | N/A | N/A | AGREE |
| `blocks.0.mlp.a.weight` | λ | 1 | L^-1 {L} | L^-1 | DIFF |
| `blocks.0.mlp.a.weight` | 1−β (momentum) | 1 | 1 {L} | 1 | AGREE |
| `blocks.0.mlp.a.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `blocks.i.mlp.a.weight (i ≥ 1)` | init σ | n^-1/2 | k n^-1/2 | k n^-1/2 | DIFF |
| `blocks.i.mlp.a.weight (i ≥ 1)` | μ | 1 | 1 | 1 | AGREE |
| `blocks.i.mlp.a.weight (i ≥ 1)` | η | 1 | k^2 L {x} | k^2 L | DIFF-2 |
| `blocks.i.mlp.a.weight (i ≥ 1)` | ε | N/A | N/A | N/A | AGREE |
| `blocks.i.mlp.a.weight (i ≥ 1)` | λ | 1 | k^-2 L^-1 {x} | k^-2 L^-1 | DIFF-2 |
| `blocks.i.mlp.a.weight (i ≥ 1)` | 1−β (momentum) | 1 | 1 {x} | 1 | AGREE-2 |
| `blocks.i.mlp.a.weight (i ≥ 1)` | 1−β2 | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.b.weight` | init σ | n^-1/2 | L^-1 n^-1/2 | L^-1 n^-1/2 | DIFF |
| `blocks.*.mlp.b.weight` | μ | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.b.weight` | η | 1 | L^-1 {L} | L^-1 | DIFF |
| `blocks.*.mlp.b.weight` | ε | N/A | N/A | N/A | AGREE |
| `blocks.*.mlp.b.weight` | λ | 1 | L {L} | L | DIFF |
| `blocks.*.mlp.b.weight` | 1−β (momentum) | 1 | 1 {L} | 1 | AGREE |
| `blocks.*.mlp.b.weight` | 1−β2 | N/A | N/A | N/A | AGREE |
| `query` | init σ | 0 | 0 | 0 | AGREE |
| `query` | μ | 1 | 1 | 1 | AGREE |
| `query` | η | n^-1 | n^-1 {L} | n^-1 | AGREE |
| `query` | ε | N/A | N/A | N/A | AGREE |
| `query` | λ | n | n {L} | n | AGREE |
| `query` | 1−β (momentum) | 1 | 1 {L} | 1 | AGREE |
| `query` | 1−β2 | N/A | N/A | N/A | AGREE |
| `out.weight` | init σ | n^-1 | K n^-1 | K n^-1 | DIFF |
| `out.weight` | μ | 1 | 1 | 1 | AGREE |
| `out.weight` | η | n^-1 | K^2 n^-1 {L} | K^2 n^-1 | DIFF |
| `out.weight` | ε | N/A | N/A | N/A | AGREE |
| `out.weight` | λ | n | K^-2 n {L} | K^-2 n | DIFF |
| `out.weight` | 1−β (momentum) | 1 | 1 {L} | 1 | AGREE |
| `out.weight` | 1−β2 | N/A | N/A | N/A | AGREE |

#### ProbeDepthRead, Table T (tagged tensors, Table 1 rules)

| tag | expression | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| [t1] | `depth_stack(self.tok(idx))` | init RMS | 1 | 1 | 1 | AGREE |
| [t1] | `depth_stack(self.tok(idx))` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t1] | `depth_stack(self.tok(idx))` | per-step change RMS | 1 | 1 {L} | 1 | AGREE |
| [t2] block 0 | `h = depth_read(stack, self.query), block 0 (k = 1)` | init RMS | L^-1/2 | 1 | 1 | DIFF |
| [t2] block 0 | `h = depth_read(stack, self.query), block 0 (k = 1)` | init grad RMS | n^-1 | L^-1 n^-1 | L^-1 n^-1 | DIFF |
| [t2] block 0 | `h = depth_read(stack, self.query), block 0 (k = 1)` | per-step change RMS | 1 | 1 {L} | 1 | AGREE |
| [t2] block i ≥ 1 | `h = depth_read(stack, self.query), block i ≥ 1` | init RMS | L^-1/2 | k^-1 | k^-1 | DIFF |
| [t2] block i ≥ 1 | `h = depth_read(stack, self.query), block i ≥ 1` | init grad RMS | n^-1 | k L^-1 n^-1 | k L^-1 n^-1 | DIFF |
| [t2] block i ≥ 1 | `h = depth_read(stack, self.query), block i ≥ 1` | per-step change RMS | 1 | k^-1 {x} | k^-1 | DIFF-2 |
| [t3] entry | `self.mlp(h) (the entry pushed)` | init RMS | L^-1/2 | L^-1 | L^-1 | DIFF |
| [t3] entry | `self.mlp(h) (the entry pushed)` | init grad RMS | n^-1 | n^-1 | n^-1 | AGREE |
| [t3] entry | `self.mlp(h) (the entry pushed)` | per-step change RMS | 1 | L^-1 {L} | L^-1 | DIFF |
| [t3] concat, block 0 | `depth_push(stack, self.mlp(h)) (the whole returned stack), block 0` | init RMS | 1 | √((1 + L^-2)/2) | — | AGREE-2 |
| [t3] concat, block 0 | `depth_push(stack, self.mlp(h)) (the whole returned stack), block 0` | init grad RMS | n^-1 | n^-1 | — | AGREE-2 |
| [t3] concat, block 0 | `depth_push(stack, self.mlp(h)) (the whole returned stack), block 0` | per-step change RMS | 1 | √((1 + L^-2)/2) {L} | — | AGREE-n |
| [t3] concat, block i ≥ 1 | `depth_push(stack, self.mlp(h)), block i ≥ 1` | init RMS | 1 | √((1 + k L^-2)/(k + 1)) | — | DIFF-2 |
| [t3] concat, block i ≥ 1 | `depth_push(stack, self.mlp(h)), block i ≥ 1` | init grad RMS | n^-1 | n^-1 | — | AGREE-2 |
| [t3] concat, block i ≥ 1 | `depth_push(stack, self.mlp(h)), block i ≥ 1` | per-step change RMS | 1 | √((1 + k L^-2)/(k + 1)) {x} | — | n/c |
| [t4] | `depth_read(stack, self.query) at the output` | init RMS | L^-1/2 | K^-1 | K^-1 | DIFF |
| [t4] | `depth_read(stack, self.query) at the output` | init grad RMS | n^-1 | K n^-1 | K n^-1 | DIFF |
| [t4] | `depth_read(stack, self.query) at the output` | per-step change RMS | 1 | K^-1 {L} | K^-1 | DIFF |

