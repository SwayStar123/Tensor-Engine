# P170-streams blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | engine | `results/pro_answers/P170-streams-engine.txt` |
| R2 | sol | `results/pro_answers/P170-streams-sol.txt` |
| R3 | astra | `results/pro_answers/P170-streams-astra.txt` |

Cells were transcribed independently per source (R1's printed monomials, R2/R3's exponent pairs and prose factors)
into `C:/blind/p170-normaliser-streams/gen.py`, converted there and compared mechanically: 322 cells; 153 AGREE,
11 AGREE-2, 36 DIFF, 9 DIFF-2, 109 AGREE-n, 3 DIFF-n, 1 n/c. `ProbeResidual` 62/62 AGREE.
`C:/blind/p170-normaliser-streams/check.py` checks the depth-read equivalences numerically (below).

## Conversions applied

- **R1 (engine):** none. Multiplier column all `1`, ε added to √v̂, decoupled decay (λ = −η in every row). Its
  `blocks.0.*` rows (the only block at the base build L = 1) are read as the rule for every block index (`blocks.*`), and
  for `ProbeDepthRead` stand in both the block-0 and the block-i ≥ 1 rows.
- **R2 (sol):**
  - `ProbeResidual`, `ProbeHyper`, `ProbeDepthRead` `blocks.*.mlp.b.weight`: its forward writes L^-1 · b(·) (multiplier
    gauge; its b rows carry the branch factor in ε, (−1, −1)). Converted with c = L^-1: raw (σ n^-1/2, η n^-1,
    ε n^-1 L^-1, λ n; SGD η L, λ L^-1) → canonical (σ L^-1 n^-1/2, η L^-1 n^-1, ε n^-1, λ L n; SGD η L^-1, λ L).
  - `ProbeDepthRead` `blocks.i.mlp.a.weight` (σ k n^-1/2, η k n^-1, ε k^-1 n^-1 L^-1, λ k^-1 n; SGD η k² L, λ k^-2 L^-1)
    and `out.weight` (σ K n^-1, η K n^-1, ε K^-1, λ K^-1 n; SGD η K² n^-1, λ K^-2 n): already physical ("There is no extra
    forward multiplication by k or K on top of the table"); K normalised by its reference value 2 ("normalized by their
    reference value when transferring a tuned constant"). No conversion.
  - `ProbeHyper` Table T [t4] "`branch`, before multiplication by 1/L" (1, n^-1 L^-1, 1) → canonical `branch`
    (L^-1, n^-1, L^-1).
  - `ProbeDepthRead` Table T [t3] "appended entry after the 1/L write" is the canonical `self.mlp(h)`; no conversion.
- **R3 (astra):**
  - `blocks.*.mlp.b.weight` in all three networks: c = L^-1, same numbers as R2.
  - `ProbeDepthRead` `blocks.*.mlp.a.weight` (raw σ n^-1/2, η n^-1, ε n^-1 L^-1, λ n; SGD η L, λ L^-1), multiplier m = i + 1
    on its input: c = k → σ k n^-1/2, η k n^-1, ε k^-1 n^-1 L^-1, λ k^-1 n; SGD η k² L, λ k^-2 L^-1 (block 0: c = 1).
  - `ProbeDepthRead` `out.weight` (raw σ n^-1, η n^-1, ε 1, λ n; SGD η n^-1, λ n), multiplier (L + 1)/2 on its input:
    c = K → σ K n^-1, η K n^-1, ε K^-1, λ K^-1 n; SGD η K² n^-1, λ K^-2 n.
  - Table T: `ProbeHyper` [t4] converted as R2's. `ProbeDepthRead`: kept the source tensors (raw block read → [t2],
    "fresh entry actually pushed" → [t3] entry, raw final read → [t4]); dropped its gauge-only rows ([t2] after × m,
    [t3] raw `self.mlp(h_MLP)`, [t4] after × (L + 1)/2). R3 gives no value for the whole concatenated stack ([t3] concat).
  - After conversion R2 and R3 agree on every `ProbeDepthRead` cell where both give a value.

## Forward changes not convertible, and their status per cell

- `ProbeHyper`, R2 and R3: X ← X + (H(X) − X)/L (R2's displayed equation and R3's "whole block increment divided by
  L"); equal to the source at L = 1 → R3 `{L}` everywhere. R2 also multiplies the collapse weights by fixed unequal
  constants (3/4, 1, 1, 5/4) at every size → R2 `{x}` everywhere in `ProbeHyper` (N/A cells excepted).
- `ProbeHyper`, R1: its stated list has "positive sinkhorn epsilon transfer" (ε × composed depth fixed, mean retention
  exp(−Θ(ε L)) Θ(1)), "Sinkhorn leakage over depth" ("the transfer keeps eps times the composed depth fixed") and "finite
  Sinkhorn mixing with eps" ("the numeric eps has scale L^-1"). Read as the Sinkhorn ε scaling as L^-1 for L > 1, a
  change of a constant the question fixes → R1 `{L}` in `ProbeHyper`. Reading it as exact changes no verdict.
- `ProbeDepthRead`, R2: keys from RMSNorm(L u_i) with KEY_EPS; differs from the source only through KEY_EPS for L > 1.
  Status: exact for init σ, μ, ε of non-query rows, everything of `blocks.0.query`, Table T (a) and (b); `{L}` for η, λ, β,
  `query` ε and Table T (c) of rows that exist at L = 1; `{x}` for `blocks.i.query` (i ≥ 1) ε, η, λ, β, `blocks.i.mlp.a`
  (i ≥ 1) η, λ, β and Table T (c) of the block-i ≥ 1 tensors.
- Numerical check (`check.py`, float64, n = 64, L = 5, every query drawn N(0, 1)): R3's three depth-read multipliers vs
  the source with the matching canonical weights, max |Δ logits| 1.6e-15 (exact). R2's key change: 1.3e-8 at KEY_EPS =
  1e-12 and 1.4 at KEY_EPS = 1e-2 (so it is not exact, and the difference runs through the normaliser ε only).

## Extraction ambiguities and readings

- R1 init `1` on `tok.weight` (random N(0, 1)): order-one entries. `0` on the queries: zero init. No constant-init gains
  in these networks.
- β: R1 prints `1` in both columns of both tables; R2 "(β1, β2) = (0.9, 0.95) throughout", "All optimizer momentum
  coefficients stay fixed", "Momentum is 0.9 throughout"; R3 "All β's stay fixed as in the question". All `1`. SGD
  1 − β2 and ε `N/A` for all (R1 `1` / `-`, R2 "Epsilon is irrelevant for every row", R3 "SGD has no ε").
- R2/R3 `blocks.0.query` "Irrelevant"/"irrelevant" for η, ε, λ: kept as a value `irrelevant`; R1's rule for the block
  row differs (DIFF item 6). β of that row recorded `1` for all.
- R2/R3 μ (0,0)/1 recorded `1`; their branch factors are forward multipliers converted above, not parameter μ.
- R3 `ProbeHyper` mixing ε footnote (*) and SGD "L/n, stable conditional choice" / "n/L for that choice": values taken,
  qualifications recorded in the cells file. R3 [t2] change "1 in powers, subject to the mixing qualification" → `1
  (qualified)`.
- R2 `ProbeDepthRead` [t3]: two readings given ("appended entry" and "entire returned depth_push tensor, if the tag
  denotes the concatenation"); both kept, as [t3] entry and [t3] concat. R2's concat value √((1 + k/L²)/(k + 1)): block 0
  (k = 1) √((1 + L^-2)/2), Θ(1); block i ∝ L, ∝ L^-1/2.
- k-dependent rows are split into block 0 (k = 1) and i ≥ 1 because R2 and R3 distinguish indices through k; R1's single
  row is used for both. The k ∝ L vs fixed-i two-ray rule makes `[t2] block i ≥ 1` init gradient a DIFF (R1 n^-1 vs
  k n^-1 L^-1: same exponent along k ∝ L, different at fixed i).
- R1's `ProbeHyper` tensor-block gradients for `sigmoid_1` (L^-1) and `sinkhorn` (1) taken at face value as the init
  gradients. Possible reading: its stated list includes "attainment step undetermined" (gradients from step 2 at the
  training scale) and "coefficient-gradient independence" (aligned reading in training), and its own ε for the
  read/write/mixing weights is L^-1 n^-1/2, the init-gradient scale R2 and R3 give for those logits. Not used to change
  any cell (precedent: P170-routing).
- R1's `stated:` lists summarised neutrally in the cells file; left out as identifying: "traced power laws along width",
  sign-update coherence items, Lean / claims / file references, gpt-pro / task references, tool identifiers.
  `unresolved: []` in every section; no `undetermined` cells.
- No source's table and prose disagreed. R2's "Two limitations" and R3's first-step obstruction are qualifications.

## Table T tag → traced tensor (R1, AdamW `--- tensor scales` blocks)

| network | tag | expression | traced op line | traced tensor | forward / gradient / change |
|---|---|---|---|---|---|
| ProbeResidual | [t1] | `self.tok(idx)` | `linear [tok.weight]: tok_ids -> tok.weight` | `tok.weight` | 1 / n^-1 / 1 |
| ProbeResidual | [t2] | `x + self.mlp(x)` | `residual: blocks.stream, blocks.0.mlp.b.weight -> add` | `add` | 1 / n^-1 / 1 |
| ProbeHyper | [t1] | `self.tok(idx).unsqueeze(2).expand(...)` | `expand: tok.weight -> expand` | `expand` | 1 / n^-1 / 1 |
| ProbeHyper | [t2] | `res = sinkhorn(...)` | `sinkhorn: view -> sinkhorn` | `sinkhorn` | 1 / 1 / 1 |
| ProbeHyper | [t3] | `post = torch.sigmoid(self.write(z))` | `act: blocks.0.write.weight -> sigmoid_1` | `sigmoid_1` | 1 / L^-1 / 1 |
| ProbeHyper | [t4] | `branch = self.mlp(mix(pre, X))` | `linear [blocks.0.mlp.b.weight]: relu -> blocks.0.mlp.b.weight` | `blocks.0.mlp.b.weight` | L^-1 / n^-1 / L^-1 |
| ProbeHyper | [t5] | `hyper_residual(X, res, post, branch)` | `hyper_residual: blocks.stream, sinkhorn, sigmoid_1, blocks.0.mlp.b.weight -> hyper_residual` | `hyper_residual` | 1 / n^-1 / 1 |
| ProbeDepthRead | [t1] | `depth_stack(self.tok(idx))` | `depth_stack: tok.weight -> depth_stack` | `depth_stack` | 1 / n^-1 / 1 |
| ProbeDepthRead | [t2] | `h = depth_read(stack, self.query)` | `depth_read [blocks.0.query]: depth_stack -> depth_read` | `depth_read` | L^-1/2 / n^-1 / 1 |
| ProbeDepthRead | [t3] entry | `self.mlp(h)` | `linear [blocks.0.mlp.b.weight]: relu -> blocks.0.mlp.b.weight` | `blocks.0.mlp.b.weight` | L^-1/2 / n^-1 / 1 |
| ProbeDepthRead | [t3] concat | `depth_push(stack, self.mlp(h))` | `depth_push: depth_stack, blocks.0.mlp.b.weight -> depth_push` | `depth_push` | 1 / n^-1 / 1 |
| ProbeDepthRead | [t4] | `depth_read(stack, self.query)` (output) | `depth_read [query]: depth_push -> depth_read_1` | `depth_read_1` | L^-1/2 / n^-1 / 1 |

Every tag has a traced tensor; no fused-kernel tags. `ProbeHyper`'s `stream` / `reshape` lines carry the same numbers
as the tensors around them. R1's SGD tensor blocks (identical numbers) were not used, per brief.

## Not convertible / not comparable

- Not convertible: every L exponent in `ProbeHyper` (all three answers change the depth behaviour; R2 also at L = 1, so
  its `ProbeHyper` cells are informational only); R2's `ProbeDepthRead` training-time cells as listed above (`{L}` / `{x}`).
- Not comparable: `ProbeDepthRead` [t3] concat block i ≥ 1 change (R2 `{x}`, R3 none; 1 cell `n/c`); R3 gives no
  [t3] concat values (those rows compare R1 and R2 only).
