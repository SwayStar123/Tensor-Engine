# P310 hybrid Gated DeltaNet / attention model — canonical cell comparison

## Canonical gauge and conventions

- **Optimizer and rows.** Table 1 is AdamW with bias correction on every named parameter. All three answers use this assignment. Blocks 0–2 use Gated DeltaNet and block 3 uses GQA. `blocks.*` covers all four blocks and `blocks.[0-2]` covers only the three Gated DeltaNet blocks. Each wildcard covers identical cells for its named suffix.
- **Axes and notation.** The axes are model width `n`, sequences per step `B`, and total training tokens `D`. Depth is fixed. Write `S = D/(32 B)`, with reference `(n0, B0, D0, S0) = (256, 8, 2^20, 4096)`. Omitted axes have exponent zero. `1` denotes no scaling, `0` denotes zero initialization, and `const Θ(1)` denotes a deterministic order-one initialization whose std is exactly zero. For the latter, the gain is initialized to `1` and the decay bias to `−4`.
- **Forward gauge.** Every parameter multiplier and residual-branch coefficient is `1`. The forward pass uses the model as written.
- **Adam ε.** The update is `U = m̂/(√v̂ + ε)`, with ε in gradient units. An ε that tracks a gradient entry's scale `s` scales as `s`. This column concerns the optimizer.
- **Decay and memories.** The step is `W ← (1 − ηλ)W − ηU`. The memory columns give `1−β1` and `1−β2`, referenced to β values `0.9` and `0.95`. In those columns, `1` would mean a fixed beta.

## Conversion rules

1. **Forward gauge and AdamW units.** All entries already use the canonical gauge and outside-root ε. The parameter map is the identity on every tensor, so the forward function, each gradient, and both Adam moments are identical at corresponding states. The same ε enters the same denominator and the same ηλ multiplies the stored parameter in the shrink step. With matched initial states, this preserves every step of every parameter. No multiplier absorption, shape-factor change, or ε exponent conversion was applied.
2. **Initialization and exponent notation.** An exponent zero on a random initialization means `1`. The three init prescriptions give `out.weight` std proportional to `n^-1`. An order-one deterministic value and its identically zero std describe the same initialization. The cells use `const Θ(1)` with the listed constants. Exponent triples are written as monomials in `n, B, D`. Reference normalization changes only the constant multiplying a monomial.
3. **Joint factors.** Write `b = B/8`, `d = D/2^20`, and `x = b/d = S0/S`. For a given parameter, let `s(n)` denote its per-sequence gradient noise std, `A` its mean gradient, `c = abs(A) sqrt(D)/s(n)` and `r0 = c sqrt(B0/D0)`. The raw forms use `H = sqrt(B^-1 + c² D^-1)` and `F = sqrt((1+r0² x)/(1+r0²))`. With the same reference mean-to-noise ratio, `r0² x = c² B/D`, so `H/H0 = b^-1/2 F`. Likewise `sqrt(B/D) sqrt(1+c² B/D)`, divided by its reference value, is `sqrt(x) F`. These identities put the reported matched-ε joint factors in common notation. They leave the width powers and all other cells intact. The η factor is a scaling prescription for movement, with a reference calibration.
4. **Exact finite-run formulas.** In the tables, `Λ(η) = [1 − (1 − η0 λ0)^x]/η` is the exact λ prescription reported for constant per-step η and λ and a positive reference shrink factor. It is the same formula as `1−ηλ = (1−η0 λ0)^x` and preserves `(1−ηλ)^S = (1−η0 λ0)^S0`. The separate monomial times `1/F` is the small-step or long-run scaling. `Ei = [1−(βi,0)^x]/(1−βi,0)` is the relative factor for `1−βi` under the e-folding choice, with the power applied to the reference `βi,0). The e-folding formula gives `S log(βi) = S0 log(βi,0)`. The reciprocal-memory choice preserves a fraction of the run using `1/(1−βi)` and gives the exact relative factor `x` where the slow beta is valid. Both choices have the same long-run powers. The comparison retains each reported choice since changing β or the per-step shrink factor can change the AdamW trajectory.

## DIFF list

The matches on `n` and on the long-run `B,D` powers are exact. The list below classifies differences in the complete prescriptions, including conditional and finite-run statements. Counts use the matched-floor and tuned nonzero decay prescriptions.

| ID | Classification | Cells and reading |
|---|---|---|
| D1 | Substantive joint-rule form | Every η, ε and λ cell. R1 gives a single monomial for each. R2 and R3 include the mean-gradient term in the second-moment scale, giving an extra `F` for matched ε and η and `1/F` for the leading λ scaling. All three have the same powers when step noise dominates and `S` grows. R2 gives separate powers if the mean dominates. R3 gives the joint factor and the long-run powers. |
| D2 | Scope of finite-run prescription | Every λ cell. R2 and R3 give `Λ(η)` for exact cumulative shrinkage, along with the leading scaling. R1 gives a monomial. The finite-run formula is an additional prescription for the same decoupled decay. |
| D3 | Convention and scope of finite-run prescription | Both memory cells on every row. R1 gives `B D^-1`. R2 and R3 give the same e-folding formula. R2 also gives `B D^-1` as the exact factor if memory length means `1/(1−βi)` and the resulting beta is valid. R1 specifies the powers and leaves the finite-run memory definition implicit. |
| D4 | Scope of conditional prescriptions | R2 and R3 qualify ε and λ as undetermined when their effects are irrelevant. R2 and R3 preserve zero reference decay, and R3 explicitly preserves zero reference ε in its matched rule. R3 separately gives a coupled η rule for a freely chosen ε, `η ∝ n^-p (B/√D) [H + ε/s(n)]`, with `p = 1` for dense weights and `p = 0` otherwise. That coupling is an additional conditional claim outside the matched-floor comparison. |

D1 and D2 overlap on λ. Each differing quantity is counted once per parameter. D4 has no separate primary cells. The exact-zero std and deterministic order-one initialization labels are reconciled by the initialization rule above.

For the mean-dominated case, if reached, R2 gives `(B,D)` powers `(1,−1)` for η, `(0,−1/2)` for ε, and `(0,0)` for leading λ. The slow-memory powers stay `(1,−1)`. The joint factor in R3 includes the same `B/D` dependence. Both answers require `S ≥ 1` for a run. Their long-run limit uses `S → ∞` with fixed mean/noise proportionality.

## AGREE counts

Each quantity has 19 displayed rows covering 60 named parameters. The first count compares complete reported prescriptions. The last column compares the shared long-run powers alone. A DIFF is a difference in the reported prescription or its coverage.

| Table | Quantity | AGREE displayed | DIFF displayed | n/c displayed | AGREE expanded | DIFF expanded | AGREE long-run expanded |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Table 1 | Init std σ | 19 | 0 | 0 | 60 | 0 | 60 |
| Table 1 | Forward multiplier μ | 19 | 0 | 0 | 60 | 0 | 60 |
| Table 1 | Learning rate η | 0 | 19 | 0 | 0 | 60 | 60 |
| Table 1 | Adam ε | 0 | 19 | 0 | 0 | 60 | 60 |
| Table 1 | Decoupled weight decay λ | 0 | 19 | 0 | 0 | 60 | 60 |
| Table 1 | 1−β1 | 0 | 19 | 0 | 0 | 60 | 60 |
| Table 1 | 1−β2 | 0 | 19 | 0 | 0 | 60 | 60 |

Across Table 1 there are **38 AGREE, 95 DIFF and 0 n/c** displayed cells, or **120 AGREE, 300 DIFF and 0 n/c** expanded cells. The long-run comparison has **133/133** displayed and **420/420** expanded agreements.

## Raw DIFF cells

Each row identifies a differing cell before unifying the joint factors. All axes use the question’s symbols. The R2 and R3 ε forms shown are relative to tuned values, with reference constants suppressed. R3 also supplies the common long-run monomials for η and ε. The R2 and R3 memory entries `E1` and `E2` denote the corresponding e-folding formulas above.

| Parameter | Quantity | R1 | R2 | R3 | DIFF |
| --- | --- | --- | --- | --- | --- |
| `tok.weight` | Learning rate η | `B^1/2 D^-1/2` | `sqrt(b/d) F` | `B^1/2 D^-1/2 sqrt(1+c²B/D)` | D1 |
| `tok.weight` | Adam ε | `n^-1 B^-1/2` | `n^-1 b^-1/2 F` | `n^-1 H` | D1 |
| `tok.weight` | Decoupled weight decay λ | `B^1/2 D^-1/2` | `sqrt(b/d)/F (small step shrink); Λ(η) exact` | `B^1/2 D^-1/2 (long run); Λ(η) exact` | D1, D2 |
| `tok.weight` | 1−β1 | `B D^-1` | `B D^-1 while slow; E1 for e-folding` | `B D^-1 for long runs; E1` | D3 |
| `tok.weight` | 1−β2 | `B D^-1` | `B D^-1 while slow; E2 for e-folding` | `B D^-1 for long runs; E2` | D3 |
| `blocks.*.attn_norm.weight` | Learning rate η | `B^1/2 D^-1/2` | `sqrt(b/d) F` | `B^1/2 D^-1/2 sqrt(1+c²B/D)` | D1 |
| `blocks.*.attn_norm.weight` | Adam ε | `n^-1 B^-1/2` | `n^-1 b^-1/2 F` | `n^-1 H` | D1 |
| `blocks.*.attn_norm.weight` | Decoupled weight decay λ | `B^1/2 D^-1/2` | `sqrt(b/d)/F (small step shrink); Λ(η) exact` | `B^1/2 D^-1/2 (long run); Λ(η) exact` | D1, D2 |
| `blocks.*.attn_norm.weight` | 1−β1 | `B D^-1` | `B D^-1 while slow; E1 for e-folding` | `B D^-1 for long runs; E1` | D3 |
| `blocks.*.attn_norm.weight` | 1−β2 | `B D^-1` | `B D^-1 while slow; E2 for e-folding` | `B D^-1 for long runs; E2` | D3 |
| `blocks.*.mixer.wq.weight` | Learning rate η | `n^-1 B^1/2 D^-1/2` | `n^-1 sqrt(b/d) F` | `n^-1 B^1/2 D^-1/2 sqrt(1+c²B/D)` | D1 |
| `blocks.*.mixer.wq.weight` | Adam ε | `n^-1 B^-1/2` | `n^-1 b^-1/2 F` | `n^-1 H` | D1 |
| `blocks.*.mixer.wq.weight` | Decoupled weight decay λ | `n B^1/2 D^-1/2` | `n sqrt(b/d)/F (small step shrink); Λ(η) exact` | `n B^1/2 D^-1/2 (long run); Λ(η) exact` | D1, D2 |
| `blocks.*.mixer.wq.weight` | 1−β1 | `B D^-1` | `B D^-1 while slow; E1 for e-folding` | `B D^-1 for long runs; E1` | D3 |
| `blocks.*.mixer.wq.weight` | 1−β2 | `B D^-1` | `B D^-1 while slow; E2 for e-folding` | `B D^-1 for long runs; E2` | D3 |
| `blocks.[0-2].mixer.q_conv` | Learning rate η | `B^1/2 D^-1/2` | `sqrt(b/d) F` | `B^1/2 D^-1/2 sqrt(1+c²B/D)` | D1 |
| `blocks.[0-2].mixer.q_conv` | Adam ε | `n^-1 B^-1/2` | `n^-1 b^-1/2 F` | `n^-1 H` | D1 |
| `blocks.[0-2].mixer.q_conv` | Decoupled weight decay λ | `B^1/2 D^-1/2` | `sqrt(b/d)/F (small step shrink); Λ(η) exact` | `B^1/2 D^-1/2 (long run); Λ(η) exact` | D1, D2 |
| `blocks.[0-2].mixer.q_conv` | 1−β1 | `B D^-1` | `B D^-1 while slow; E1 for e-folding` | `B D^-1 for long runs; E1` | D3 |
| `blocks.[0-2].mixer.q_conv` | 1−β2 | `B D^-1` | `B D^-1 while slow; E2 for e-folding` | `B D^-1 for long runs; E2` | D3 |
| `blocks.*.mixer.wk.weight` | Learning rate η | `n^-1 B^1/2 D^-1/2` | `n^-1 sqrt(b/d) F` | `n^-1 B^1/2 D^-1/2 sqrt(1+c²B/D)` | D1 |
| `blocks.*.mixer.wk.weight` | Adam ε | `n^-1 B^-1/2` | `n^-1 b^-1/2 F` | `n^-1 H` | D1 |
| `blocks.*.mixer.wk.weight` | Decoupled weight decay λ | `n B^1/2 D^-1/2` | `n sqrt(b/d)/F (small step shrink); Λ(η) exact` | `n B^1/2 D^-1/2 (long run); Λ(η) exact` | D1, D2 |
| `blocks.*.mixer.wk.weight` | 1−β1 | `B D^-1` | `B D^-1 while slow; E1 for e-folding` | `B D^-1 for long runs; E1` | D3 |
| `blocks.*.mixer.wk.weight` | 1−β2 | `B D^-1` | `B D^-1 while slow; E2 for e-folding` | `B D^-1 for long runs; E2` | D3 |
| `blocks.[0-2].mixer.k_conv` | Learning rate η | `B^1/2 D^-1/2` | `sqrt(b/d) F` | `B^1/2 D^-1/2 sqrt(1+c²B/D)` | D1 |
| `blocks.[0-2].mixer.k_conv` | Adam ε | `n^-1 B^-1/2` | `n^-1 b^-1/2 F` | `n^-1 H` | D1 |
| `blocks.[0-2].mixer.k_conv` | Decoupled weight decay λ | `B^1/2 D^-1/2` | `sqrt(b/d)/F (small step shrink); Λ(η) exact` | `B^1/2 D^-1/2 (long run); Λ(η) exact` | D1, D2 |
| `blocks.[0-2].mixer.k_conv` | 1−β1 | `B D^-1` | `B D^-1 while slow; E1 for e-folding` | `B D^-1 for long runs; E1` | D3 |
| `blocks.[0-2].mixer.k_conv` | 1−β2 | `B D^-1` | `B D^-1 while slow; E2 for e-folding` | `B D^-1 for long runs; E2` | D3 |
| `blocks.*.mixer.wv.weight` | Learning rate η | `n^-1 B^1/2 D^-1/2` | `n^-1 sqrt(b/d) F` | `n^-1 B^1/2 D^-1/2 sqrt(1+c²B/D)` | D1 |
| `blocks.*.mixer.wv.weight` | Adam ε | `n^-1 B^-1/2` | `n^-1 b^-1/2 F` | `n^-1 H` | D1 |
| `blocks.*.mixer.wv.weight` | Decoupled weight decay λ | `n B^1/2 D^-1/2` | `n sqrt(b/d)/F (small step shrink); Λ(η) exact` | `n B^1/2 D^-1/2 (long run); Λ(η) exact` | D1, D2 |
| `blocks.*.mixer.wv.weight` | 1−β1 | `B D^-1` | `B D^-1 while slow; E1 for e-folding` | `B D^-1 for long runs; E1` | D3 |
| `blocks.*.mixer.wv.weight` | 1−β2 | `B D^-1` | `B D^-1 while slow; E2 for e-folding` | `B D^-1 for long runs; E2` | D3 |
| `blocks.[0-2].mixer.v_conv` | Learning rate η | `B^1/2 D^-1/2` | `sqrt(b/d) F` | `B^1/2 D^-1/2 sqrt(1+c²B/D)` | D1 |
| `blocks.[0-2].mixer.v_conv` | Adam ε | `n^-1 B^-1/2` | `n^-1 b^-1/2 F` | `n^-1 H` | D1 |
| `blocks.[0-2].mixer.v_conv` | Decoupled weight decay λ | `B^1/2 D^-1/2` | `sqrt(b/d)/F (small step shrink); Λ(η) exact` | `B^1/2 D^-1/2 (long run); Λ(η) exact` | D1, D2 |
| `blocks.[0-2].mixer.v_conv` | 1−β1 | `B D^-1` | `B D^-1 while slow; E1 for e-folding` | `B D^-1 for long runs; E1` | D3 |
| `blocks.[0-2].mixer.v_conv` | 1−β2 | `B D^-1` | `B D^-1 while slow; E2 for e-folding` | `B D^-1 for long runs; E2` | D3 |
| `blocks.[0-2].mixer.b_proj.weight` | Learning rate η | `n^-1 B^1/2 D^-1/2` | `n^-1 sqrt(b/d) F` | `n^-1 B^1/2 D^-1/2 sqrt(1+c²B/D)` | D1 |
| `blocks.[0-2].mixer.b_proj.weight` | Adam ε | `n^-1 B^-1/2` | `n^-1 b^-1/2 F` | `n^-1 H` | D1 |
| `blocks.[0-2].mixer.b_proj.weight` | Decoupled weight decay λ | `n B^1/2 D^-1/2` | `n sqrt(b/d)/F (small step shrink); Λ(η) exact` | `n B^1/2 D^-1/2 (long run); Λ(η) exact` | D1, D2 |
| `blocks.[0-2].mixer.b_proj.weight` | 1−β1 | `B D^-1` | `B D^-1 while slow; E1 for e-folding` | `B D^-1 for long runs; E1` | D3 |
| `blocks.[0-2].mixer.b_proj.weight` | 1−β2 | `B D^-1` | `B D^-1 while slow; E2 for e-folding` | `B D^-1 for long runs; E2` | D3 |
| `blocks.[0-2].mixer.a_proj.weight` | Learning rate η | `n^-1 B^1/2 D^-1/2` | `n^-1 sqrt(b/d) F` | `n^-1 B^1/2 D^-1/2 sqrt(1+c²B/D)` | D1 |
| `blocks.[0-2].mixer.a_proj.weight` | Adam ε | `n^-1 B^-1/2` | `n^-1 b^-1/2 F` | `n^-1 H` | D1 |
| `blocks.[0-2].mixer.a_proj.weight` | Decoupled weight decay λ | `n B^1/2 D^-1/2` | `n sqrt(b/d)/F (small step shrink); Λ(η) exact` | `n B^1/2 D^-1/2 (long run); Λ(η) exact` | D1, D2 |
| `blocks.[0-2].mixer.a_proj.weight` | 1−β1 | `B D^-1` | `B D^-1 while slow; E1 for e-folding` | `B D^-1 for long runs; E1` | D3 |
| `blocks.[0-2].mixer.a_proj.weight` | 1−β2 | `B D^-1` | `B D^-1 while slow; E2 for e-folding` | `B D^-1 for long runs; E2` | D3 |
| `blocks.[0-2].mixer.decay_bias` | Learning rate η | `B^1/2 D^-1/2` | `sqrt(b/d) F` | `B^1/2 D^-1/2 sqrt(1+c²B/D)` | D1 |
| `blocks.[0-2].mixer.decay_bias` | Adam ε | `n^-1 B^-1/2` | `n^-1 b^-1/2 F` | `n^-1 H` | D1 |
| `blocks.[0-2].mixer.decay_bias` | Decoupled weight decay λ | `B^1/2 D^-1/2` | `sqrt(b/d)/F (small step shrink); Λ(η) exact` | `B^1/2 D^-1/2 (long run); Λ(η) exact` | D1, D2 |
| `blocks.[0-2].mixer.decay_bias` | 1−β1 | `B D^-1` | `B D^-1 while slow; E1 for e-folding` | `B D^-1 for long runs; E1` | D3 |
| `blocks.[0-2].mixer.decay_bias` | 1−β2 | `B D^-1` | `B D^-1 while slow; E2 for e-folding` | `B D^-1 for long runs; E2` | D3 |
| `blocks.[0-2].mixer.g_proj.weight` | Learning rate η | `n^-1 B^1/2 D^-1/2` | `n^-1 sqrt(b/d) F` | `n^-1 B^1/2 D^-1/2 sqrt(1+c²B/D)` | D1 |
| `blocks.[0-2].mixer.g_proj.weight` | Adam ε | `n^-1 B^-1/2` | `n^-1 b^-1/2 F` | `n^-1 H` | D1 |
| `blocks.[0-2].mixer.g_proj.weight` | Decoupled weight decay λ | `n B^1/2 D^-1/2` | `n sqrt(b/d)/F (small step shrink); Λ(η) exact` | `n B^1/2 D^-1/2 (long run); Λ(η) exact` | D1, D2 |
| `blocks.[0-2].mixer.g_proj.weight` | 1−β1 | `B D^-1` | `B D^-1 while slow; E1 for e-folding` | `B D^-1 for long runs; E1` | D3 |
| `blocks.[0-2].mixer.g_proj.weight` | 1−β2 | `B D^-1` | `B D^-1 while slow; E2 for e-folding` | `B D^-1 for long runs; E2` | D3 |
| `blocks.*.mixer.wo.weight` | Learning rate η | `n^-1 B^1/2 D^-1/2` | `n^-1 sqrt(b/d) F` | `n^-1 B^1/2 D^-1/2 sqrt(1+c²B/D)` | D1 |
| `blocks.*.mixer.wo.weight` | Adam ε | `n^-1 B^-1/2` | `n^-1 b^-1/2 F` | `n^-1 H` | D1 |
| `blocks.*.mixer.wo.weight` | Decoupled weight decay λ | `n B^1/2 D^-1/2` | `n sqrt(b/d)/F (small step shrink); Λ(η) exact` | `n B^1/2 D^-1/2 (long run); Λ(η) exact` | D1, D2 |
| `blocks.*.mixer.wo.weight` | 1−β1 | `B D^-1` | `B D^-1 while slow; E1 for e-folding` | `B D^-1 for long runs; E1` | D3 |
| `blocks.*.mixer.wo.weight` | 1−β2 | `B D^-1` | `B D^-1 while slow; E2 for e-folding` | `B D^-1 for long runs; E2` | D3 |
| `blocks.*.mlp_norm.weight` | Learning rate η | `B^1/2 D^-1/2` | `sqrt(b/d) F` | `B^1/2 D^-1/2 sqrt(1+c²B/D)` | D1 |
| `blocks.*.mlp_norm.weight` | Adam ε | `n^-1 B^-1/2` | `n^-1 b^-1/2 F` | `n^-1 H` | D1 |
| `blocks.*.mlp_norm.weight` | Decoupled weight decay λ | `B^1/2 D^-1/2` | `sqrt(b/d)/F (small step shrink); Λ(η) exact` | `B^1/2 D^-1/2 (long run); Λ(η) exact` | D1, D2 |
| `blocks.*.mlp_norm.weight` | 1−β1 | `B D^-1` | `B D^-1 while slow; E1 for e-folding` | `B D^-1 for long runs; E1` | D3 |
| `blocks.*.mlp_norm.weight` | 1−β2 | `B D^-1` | `B D^-1 while slow; E2 for e-folding` | `B D^-1 for long runs; E2` | D3 |
| `blocks.*.mlp.w1.weight` | Learning rate η | `n^-1 B^1/2 D^-1/2` | `n^-1 sqrt(b/d) F` | `n^-1 B^1/2 D^-1/2 sqrt(1+c²B/D)` | D1 |
| `blocks.*.mlp.w1.weight` | Adam ε | `n^-1 B^-1/2` | `n^-1 b^-1/2 F` | `n^-1 H` | D1 |
| `blocks.*.mlp.w1.weight` | Decoupled weight decay λ | `n B^1/2 D^-1/2` | `n sqrt(b/d)/F (small step shrink); Λ(η) exact` | `n B^1/2 D^-1/2 (long run); Λ(η) exact` | D1, D2 |
| `blocks.*.mlp.w1.weight` | 1−β1 | `B D^-1` | `B D^-1 while slow; E1 for e-folding` | `B D^-1 for long runs; E1` | D3 |
| `blocks.*.mlp.w1.weight` | 1−β2 | `B D^-1` | `B D^-1 while slow; E2 for e-folding` | `B D^-1 for long runs; E2` | D3 |
| `blocks.*.mlp.w3.weight` | Learning rate η | `n^-1 B^1/2 D^-1/2` | `n^-1 sqrt(b/d) F` | `n^-1 B^1/2 D^-1/2 sqrt(1+c²B/D)` | D1 |
| `blocks.*.mlp.w3.weight` | Adam ε | `n^-1 B^-1/2` | `n^-1 b^-1/2 F` | `n^-1 H` | D1 |
| `blocks.*.mlp.w3.weight` | Decoupled weight decay λ | `n B^1/2 D^-1/2` | `n sqrt(b/d)/F (small step shrink); Λ(η) exact` | `n B^1/2 D^-1/2 (long run); Λ(η) exact` | D1, D2 |
| `blocks.*.mlp.w3.weight` | 1−β1 | `B D^-1` | `B D^-1 while slow; E1 for e-folding` | `B D^-1 for long runs; E1` | D3 |
| `blocks.*.mlp.w3.weight` | 1−β2 | `B D^-1` | `B D^-1 while slow; E2 for e-folding` | `B D^-1 for long runs; E2` | D3 |
| `blocks.*.mlp.w2.weight` | Learning rate η | `n^-1 B^1/2 D^-1/2` | `n^-1 sqrt(b/d) F` | `n^-1 B^1/2 D^-1/2 sqrt(1+c²B/D)` | D1 |
| `blocks.*.mlp.w2.weight` | Adam ε | `n^-1 B^-1/2` | `n^-1 b^-1/2 F` | `n^-1 H` | D1 |
| `blocks.*.mlp.w2.weight` | Decoupled weight decay λ | `n B^1/2 D^-1/2` | `n sqrt(b/d)/F (small step shrink); Λ(η) exact` | `n B^1/2 D^-1/2 (long run); Λ(η) exact` | D1, D2 |
| `blocks.*.mlp.w2.weight` | 1−β1 | `B D^-1` | `B D^-1 while slow; E1 for e-folding` | `B D^-1 for long runs; E1` | D3 |
| `blocks.*.mlp.w2.weight` | 1−β2 | `B D^-1` | `B D^-1 while slow; E2 for e-folding` | `B D^-1 for long runs; E2` | D3 |
| `norm.weight` | Learning rate η | `B^1/2 D^-1/2` | `sqrt(b/d) F` | `B^1/2 D^-1/2 sqrt(1+c²B/D)` | D1 |
| `norm.weight` | Adam ε | `n^-1 B^-1/2` | `n^-1 b^-1/2 F` | `n^-1 H` | D1 |
| `norm.weight` | Decoupled weight decay λ | `B^1/2 D^-1/2` | `sqrt(b/d)/F (small step shrink); Λ(η) exact` | `B^1/2 D^-1/2 (long run); Λ(η) exact` | D1, D2 |
| `norm.weight` | 1−β1 | `B D^-1` | `B D^-1 while slow; E1 for e-folding` | `B D^-1 for long runs; E1` | D3 |
| `norm.weight` | 1−β2 | `B D^-1` | `B D^-1 while slow; E2 for e-folding` | `B D^-1 for long runs; E2` | D3 |
| `out.weight` | Learning rate η | `n^-1 B^1/2 D^-1/2` | `n^-1 sqrt(b/d) F` | `n^-1 B^1/2 D^-1/2 sqrt(1+c²B/D)` | D1 |
| `out.weight` | Adam ε | `B^-1/2` | `b^-1/2 F` | `H` | D1 |
| `out.weight` | Decoupled weight decay λ | `n B^1/2 D^-1/2` | `n sqrt(b/d)/F (small step shrink); Λ(η) exact` | `n B^1/2 D^-1/2 (long run); Λ(η) exact` | D1, D2 |
| `out.weight` | 1−β1 | `B D^-1` | `B D^-1 while slow; E1 for e-folding` | `B D^-1 for long runs; E1` | D3 |
| `out.weight` | 1−β2 | `B D^-1` | `B D^-1 while slow; E2 for e-folding` | `B D^-1 for long runs; E2` | D3 |

## Full canonical cell tables

### Table 1 — AdamW on every parameter

The tables compare complete prescriptions. The relative η and ε factors use the common `F` notation. For λ, the leading scaling and the exact finite-run choice `Λ(η)` appear together where both are reported. `E1` and `E2` are relative factors. The reciprocal-memory qualification in D3 applies where that choice defines a valid slow beta.

#### Init std σ

| Parameter | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- |
| `tok.weight` | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `blocks.*.mixer.wq.weight` | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.[0-2].mixer.q_conv` | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wk.weight` | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.[0-2].mixer.k_conv` | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wv.weight` | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.[0-2].mixer.v_conv` | `1` | `1` | `1` | AGREE |
| `blocks.[0-2].mixer.b_proj.weight` | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.[0-2].mixer.a_proj.weight` | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.[0-2].mixer.decay_bias` | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `blocks.[0-2].mixer.g_proj.weight` | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mixer.wo.weight` | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mlp_norm.weight` | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `blocks.*.mlp.w1.weight` | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mlp.w3.weight` | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `blocks.*.mlp.w2.weight` | `n^-1/2` | `n^-1/2` | `n^-1/2` | AGREE |
| `norm.weight` | `const Θ(1)` | `const Θ(1)` | `const Θ(1)` | AGREE |
| `out.weight` | `n^-1` | `n^-1` | `n^-1` | AGREE |

#### Forward multiplier μ

| Parameter | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- |
| `tok.weight` | `1` | `1` | `1` | AGREE |
| `blocks.*.attn_norm.weight` | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wq.weight` | `1` | `1` | `1` | AGREE |
| `blocks.[0-2].mixer.q_conv` | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wk.weight` | `1` | `1` | `1` | AGREE |
| `blocks.[0-2].mixer.k_conv` | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wv.weight` | `1` | `1` | `1` | AGREE |
| `blocks.[0-2].mixer.v_conv` | `1` | `1` | `1` | AGREE |
| `blocks.[0-2].mixer.b_proj.weight` | `1` | `1` | `1` | AGREE |
| `blocks.[0-2].mixer.a_proj.weight` | `1` | `1` | `1` | AGREE |
| `blocks.[0-2].mixer.decay_bias` | `1` | `1` | `1` | AGREE |
| `blocks.[0-2].mixer.g_proj.weight` | `1` | `1` | `1` | AGREE |
| `blocks.*.mixer.wo.weight` | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp_norm.weight` | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w1.weight` | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w3.weight` | `1` | `1` | `1` | AGREE |
| `blocks.*.mlp.w2.weight` | `1` | `1` | `1` | AGREE |
| `norm.weight` | `1` | `1` | `1` | AGREE |
| `out.weight` | `1` | `1` | `1` | AGREE |

#### Learning rate η

| Parameter | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- |
| `tok.weight` | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 · F` | `B^1/2 D^-1/2 · F` | DIFF |
| `blocks.*.attn_norm.weight` | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 · F` | `B^1/2 D^-1/2 · F` | DIFF |
| `blocks.*.mixer.wq.weight` | `n^-1 B^1/2 D^-1/2` | `n^-1 B^1/2 D^-1/2 · F` | `n^-1 B^1/2 D^-1/2 · F` | DIFF |
| `blocks.[0-2].mixer.q_conv` | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 · F` | `B^1/2 D^-1/2 · F` | DIFF |
| `blocks.*.mixer.wk.weight` | `n^-1 B^1/2 D^-1/2` | `n^-1 B^1/2 D^-1/2 · F` | `n^-1 B^1/2 D^-1/2 · F` | DIFF |
| `blocks.[0-2].mixer.k_conv` | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 · F` | `B^1/2 D^-1/2 · F` | DIFF |
| `blocks.*.mixer.wv.weight` | `n^-1 B^1/2 D^-1/2` | `n^-1 B^1/2 D^-1/2 · F` | `n^-1 B^1/2 D^-1/2 · F` | DIFF |
| `blocks.[0-2].mixer.v_conv` | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 · F` | `B^1/2 D^-1/2 · F` | DIFF |
| `blocks.[0-2].mixer.b_proj.weight` | `n^-1 B^1/2 D^-1/2` | `n^-1 B^1/2 D^-1/2 · F` | `n^-1 B^1/2 D^-1/2 · F` | DIFF |
| `blocks.[0-2].mixer.a_proj.weight` | `n^-1 B^1/2 D^-1/2` | `n^-1 B^1/2 D^-1/2 · F` | `n^-1 B^1/2 D^-1/2 · F` | DIFF |
| `blocks.[0-2].mixer.decay_bias` | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 · F` | `B^1/2 D^-1/2 · F` | DIFF |
| `blocks.[0-2].mixer.g_proj.weight` | `n^-1 B^1/2 D^-1/2` | `n^-1 B^1/2 D^-1/2 · F` | `n^-1 B^1/2 D^-1/2 · F` | DIFF |
| `blocks.*.mixer.wo.weight` | `n^-1 B^1/2 D^-1/2` | `n^-1 B^1/2 D^-1/2 · F` | `n^-1 B^1/2 D^-1/2 · F` | DIFF |
| `blocks.*.mlp_norm.weight` | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 · F` | `B^1/2 D^-1/2 · F` | DIFF |
| `blocks.*.mlp.w1.weight` | `n^-1 B^1/2 D^-1/2` | `n^-1 B^1/2 D^-1/2 · F` | `n^-1 B^1/2 D^-1/2 · F` | DIFF |
| `blocks.*.mlp.w3.weight` | `n^-1 B^1/2 D^-1/2` | `n^-1 B^1/2 D^-1/2 · F` | `n^-1 B^1/2 D^-1/2 · F` | DIFF |
| `blocks.*.mlp.w2.weight` | `n^-1 B^1/2 D^-1/2` | `n^-1 B^1/2 D^-1/2 · F` | `n^-1 B^1/2 D^-1/2 · F` | DIFF |
| `norm.weight` | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 · F` | `B^1/2 D^-1/2 · F` | DIFF |
| `out.weight` | `n^-1 B^1/2 D^-1/2` | `n^-1 B^1/2 D^-1/2 · F` | `n^-1 B^1/2 D^-1/2 · F` | DIFF |

#### Adam ε

| Parameter | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- |
| `tok.weight` | `n^-1 B^-1/2` | `n^-1 B^-1/2 · F` | `n^-1 B^-1/2 · F` | DIFF |
| `blocks.*.attn_norm.weight` | `n^-1 B^-1/2` | `n^-1 B^-1/2 · F` | `n^-1 B^-1/2 · F` | DIFF |
| `blocks.*.mixer.wq.weight` | `n^-1 B^-1/2` | `n^-1 B^-1/2 · F` | `n^-1 B^-1/2 · F` | DIFF |
| `blocks.[0-2].mixer.q_conv` | `n^-1 B^-1/2` | `n^-1 B^-1/2 · F` | `n^-1 B^-1/2 · F` | DIFF |
| `blocks.*.mixer.wk.weight` | `n^-1 B^-1/2` | `n^-1 B^-1/2 · F` | `n^-1 B^-1/2 · F` | DIFF |
| `blocks.[0-2].mixer.k_conv` | `n^-1 B^-1/2` | `n^-1 B^-1/2 · F` | `n^-1 B^-1/2 · F` | DIFF |
| `blocks.*.mixer.wv.weight` | `n^-1 B^-1/2` | `n^-1 B^-1/2 · F` | `n^-1 B^-1/2 · F` | DIFF |
| `blocks.[0-2].mixer.v_conv` | `n^-1 B^-1/2` | `n^-1 B^-1/2 · F` | `n^-1 B^-1/2 · F` | DIFF |
| `blocks.[0-2].mixer.b_proj.weight` | `n^-1 B^-1/2` | `n^-1 B^-1/2 · F` | `n^-1 B^-1/2 · F` | DIFF |
| `blocks.[0-2].mixer.a_proj.weight` | `n^-1 B^-1/2` | `n^-1 B^-1/2 · F` | `n^-1 B^-1/2 · F` | DIFF |
| `blocks.[0-2].mixer.decay_bias` | `n^-1 B^-1/2` | `n^-1 B^-1/2 · F` | `n^-1 B^-1/2 · F` | DIFF |
| `blocks.[0-2].mixer.g_proj.weight` | `n^-1 B^-1/2` | `n^-1 B^-1/2 · F` | `n^-1 B^-1/2 · F` | DIFF |
| `blocks.*.mixer.wo.weight` | `n^-1 B^-1/2` | `n^-1 B^-1/2 · F` | `n^-1 B^-1/2 · F` | DIFF |
| `blocks.*.mlp_norm.weight` | `n^-1 B^-1/2` | `n^-1 B^-1/2 · F` | `n^-1 B^-1/2 · F` | DIFF |
| `blocks.*.mlp.w1.weight` | `n^-1 B^-1/2` | `n^-1 B^-1/2 · F` | `n^-1 B^-1/2 · F` | DIFF |
| `blocks.*.mlp.w3.weight` | `n^-1 B^-1/2` | `n^-1 B^-1/2 · F` | `n^-1 B^-1/2 · F` | DIFF |
| `blocks.*.mlp.w2.weight` | `n^-1 B^-1/2` | `n^-1 B^-1/2 · F` | `n^-1 B^-1/2 · F` | DIFF |
| `norm.weight` | `n^-1 B^-1/2` | `n^-1 B^-1/2 · F` | `n^-1 B^-1/2 · F` | DIFF |
| `out.weight` | `B^-1/2` | `B^-1/2 · F` | `B^-1/2 · F` | DIFF |

#### Decoupled weight decay λ

| Parameter | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- |
| `tok.weight` | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 / F; Λ(η)` | `B^1/2 D^-1/2 / F; Λ(η)` | DIFF |
| `blocks.*.attn_norm.weight` | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 / F; Λ(η)` | `B^1/2 D^-1/2 / F; Λ(η)` | DIFF |
| `blocks.*.mixer.wq.weight` | `n B^1/2 D^-1/2` | `n B^1/2 D^-1/2 / F; Λ(η)` | `n B^1/2 D^-1/2 / F; Λ(η)` | DIFF |
| `blocks.[0-2].mixer.q_conv` | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 / F; Λ(η)` | `B^1/2 D^-1/2 / F; Λ(η)` | DIFF |
| `blocks.*.mixer.wk.weight` | `n B^1/2 D^-1/2` | `n B^1/2 D^-1/2 / F; Λ(η)` | `n B^1/2 D^-1/2 / F; Λ(η)` | DIFF |
| `blocks.[0-2].mixer.k_conv` | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 / F; Λ(η)` | `B^1/2 D^-1/2 / F; Λ(η)` | DIFF |
| `blocks.*.mixer.wv.weight` | `n B^1/2 D^-1/2` | `n B^1/2 D^-1/2 / F; Λ(η)` | `n B^1/2 D^-1/2 / F; Λ(η)` | DIFF |
| `blocks.[0-2].mixer.v_conv` | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 / F; Λ(η)` | `B^1/2 D^-1/2 / F; Λ(η)` | DIFF |
| `blocks.[0-2].mixer.b_proj.weight` | `n B^1/2 D^-1/2` | `n B^1/2 D^-1/2 / F; Λ(η)` | `n B^1/2 D^-1/2 / F; Λ(η)` | DIFF |
| `blocks.[0-2].mixer.a_proj.weight` | `n B^1/2 D^-1/2` | `n B^1/2 D^-1/2 / F; Λ(η)` | `n B^1/2 D^-1/2 / F; Λ(η)` | DIFF |
| `blocks.[0-2].mixer.decay_bias` | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 / F; Λ(η)` | `B^1/2 D^-1/2 / F; Λ(η)` | DIFF |
| `blocks.[0-2].mixer.g_proj.weight` | `n B^1/2 D^-1/2` | `n B^1/2 D^-1/2 / F; Λ(η)` | `n B^1/2 D^-1/2 / F; Λ(η)` | DIFF |
| `blocks.*.mixer.wo.weight` | `n B^1/2 D^-1/2` | `n B^1/2 D^-1/2 / F; Λ(η)` | `n B^1/2 D^-1/2 / F; Λ(η)` | DIFF |
| `blocks.*.mlp_norm.weight` | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 / F; Λ(η)` | `B^1/2 D^-1/2 / F; Λ(η)` | DIFF |
| `blocks.*.mlp.w1.weight` | `n B^1/2 D^-1/2` | `n B^1/2 D^-1/2 / F; Λ(η)` | `n B^1/2 D^-1/2 / F; Λ(η)` | DIFF |
| `blocks.*.mlp.w3.weight` | `n B^1/2 D^-1/2` | `n B^1/2 D^-1/2 / F; Λ(η)` | `n B^1/2 D^-1/2 / F; Λ(η)` | DIFF |
| `blocks.*.mlp.w2.weight` | `n B^1/2 D^-1/2` | `n B^1/2 D^-1/2 / F; Λ(η)` | `n B^1/2 D^-1/2 / F; Λ(η)` | DIFF |
| `norm.weight` | `B^1/2 D^-1/2` | `B^1/2 D^-1/2 / F; Λ(η)` | `B^1/2 D^-1/2 / F; Λ(η)` | DIFF |
| `out.weight` | `n B^1/2 D^-1/2` | `n B^1/2 D^-1/2 / F; Λ(η)` | `n B^1/2 D^-1/2 / F; Λ(η)` | DIFF |

#### 1−β1

| Parameter | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- |
| `tok.weight` | `B D^-1` | `E1; B D^-1 with reciprocal memory` | `E1` | DIFF |
| `blocks.*.attn_norm.weight` | `B D^-1` | `E1; B D^-1 with reciprocal memory` | `E1` | DIFF |
| `blocks.*.mixer.wq.weight` | `B D^-1` | `E1; B D^-1 with reciprocal memory` | `E1` | DIFF |
| `blocks.[0-2].mixer.q_conv` | `B D^-1` | `E1; B D^-1 with reciprocal memory` | `E1` | DIFF |
| `blocks.*.mixer.wk.weight` | `B D^-1` | `E1; B D^-1 with reciprocal memory` | `E1` | DIFF |
| `blocks.[0-2].mixer.k_conv` | `B D^-1` | `E1; B D^-1 with reciprocal memory` | `E1` | DIFF |
| `blocks.*.mixer.wv.weight` | `B D^-1` | `E1; B D^-1 with reciprocal memory` | `E1` | DIFF |
| `blocks.[0-2].mixer.v_conv` | `B D^-1` | `E1; B D^-1 with reciprocal memory` | `E1` | DIFF |
| `blocks.[0-2].mixer.b_proj.weight` | `B D^-1` | `E1; B D^-1 with reciprocal memory` | `E1` | DIFF |
| `blocks.[0-2].mixer.a_proj.weight` | `B D^-1` | `E1; B D^-1 with reciprocal memory` | `E1` | DIFF |
| `blocks.[0-2].mixer.decay_bias` | `B D^-1` | `E1; B D^-1 with reciprocal memory` | `E1` | DIFF |
| `blocks.[0-2].mixer.g_proj.weight` | `B D^-1` | `E1; B D^-1 with reciprocal memory` | `E1` | DIFF |
| `blocks.*.mixer.wo.weight` | `B D^-1` | `E1; B D^-1 with reciprocal memory` | `E1` | DIFF |
| `blocks.*.mlp_norm.weight` | `B D^-1` | `E1; B D^-1 with reciprocal memory` | `E1` | DIFF |
| `blocks.*.mlp.w1.weight` | `B D^-1` | `E1; B D^-1 with reciprocal memory` | `E1` | DIFF |
| `blocks.*.mlp.w3.weight` | `B D^-1` | `E1; B D^-1 with reciprocal memory` | `E1` | DIFF |
| `blocks.*.mlp.w2.weight` | `B D^-1` | `E1; B D^-1 with reciprocal memory` | `E1` | DIFF |
| `norm.weight` | `B D^-1` | `E1; B D^-1 with reciprocal memory` | `E1` | DIFF |
| `out.weight` | `B D^-1` | `E1; B D^-1 with reciprocal memory` | `E1` | DIFF |

#### 1−β2

| Parameter | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- |
| `tok.weight` | `B D^-1` | `E2; B D^-1 with reciprocal memory` | `E2` | DIFF |
| `blocks.*.attn_norm.weight` | `B D^-1` | `E2; B D^-1 with reciprocal memory` | `E2` | DIFF |
| `blocks.*.mixer.wq.weight` | `B D^-1` | `E2; B D^-1 with reciprocal memory` | `E2` | DIFF |
| `blocks.[0-2].mixer.q_conv` | `B D^-1` | `E2; B D^-1 with reciprocal memory` | `E2` | DIFF |
| `blocks.*.mixer.wk.weight` | `B D^-1` | `E2; B D^-1 with reciprocal memory` | `E2` | DIFF |
| `blocks.[0-2].mixer.k_conv` | `B D^-1` | `E2; B D^-1 with reciprocal memory` | `E2` | DIFF |
| `blocks.*.mixer.wv.weight` | `B D^-1` | `E2; B D^-1 with reciprocal memory` | `E2` | DIFF |
| `blocks.[0-2].mixer.v_conv` | `B D^-1` | `E2; B D^-1 with reciprocal memory` | `E2` | DIFF |
| `blocks.[0-2].mixer.b_proj.weight` | `B D^-1` | `E2; B D^-1 with reciprocal memory` | `E2` | DIFF |
| `blocks.[0-2].mixer.a_proj.weight` | `B D^-1` | `E2; B D^-1 with reciprocal memory` | `E2` | DIFF |
| `blocks.[0-2].mixer.decay_bias` | `B D^-1` | `E2; B D^-1 with reciprocal memory` | `E2` | DIFF |
| `blocks.[0-2].mixer.g_proj.weight` | `B D^-1` | `E2; B D^-1 with reciprocal memory` | `E2` | DIFF |
| `blocks.*.mixer.wo.weight` | `B D^-1` | `E2; B D^-1 with reciprocal memory` | `E2` | DIFF |
| `blocks.*.mlp_norm.weight` | `B D^-1` | `E2; B D^-1 with reciprocal memory` | `E2` | DIFF |
| `blocks.*.mlp.w1.weight` | `B D^-1` | `E2; B D^-1 with reciprocal memory` | `E2` | DIFF |
| `blocks.*.mlp.w3.weight` | `B D^-1` | `E2; B D^-1 with reciprocal memory` | `E2` | DIFF |
| `blocks.*.mlp.w2.weight` | `B D^-1` | `E2; B D^-1 with reciprocal memory` | `E2` | DIFF |
| `norm.weight` | `B D^-1` | `E2; B D^-1 with reciprocal memory` | `E2` | DIFF |
| `out.weight` | `B D^-1` | `E2; B D^-1 with reciprocal memory` | `E2` | DIFF |
